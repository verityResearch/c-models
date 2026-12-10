#!/usr/bin/env python3
"""Inspect the planned private5B profile without allocating weights or training."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import tomllib
from typing import Any


PROFILE = Path(__file__).resolve().parent / "configs/private_5b.toml"
DEEPSPEED_VERSION = "0.19.6+cmodels.1"


def load_profile(path: Path = PROFILE) -> dict[str, Any]:
    """Read the opt-in design profile; existing trainers do not consume it."""
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _positive_int(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("expected positive integer")
    return value


def _finite_number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected finite number, not boolean")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("expected finite number") from error
    if not math.isfinite(number):
        raise ValueError("expected finite number")
    return number


def _validate_offload_window(profile: dict[str, Any]) -> None:
    """Check the planned caller/library division of work, without loading either."""
    training, ds = profile["training"], profile["deepspeed"]
    if training["micro_batch_size"] != 1 or training["world_size"] != 1:
        raise ValueError("window replay is planned for one row on one rank")
    if (training.get("objective_window") != "full_window_token_loss_replay"
            or training.get("backward_scale_wrt_gas") is not False
            or training.get("partial_window") != "normalize_actual_window"
            or training.get("empty_window") != "skip_without_optimizer_step"
            or ds.get("managed_gradient_accumulation") is not False):
        raise ValueError("profile must preserve caller-controlled full-window updates")
    integration = profile["integration"]
    if (integration.get("backend_library") != "deepspeed"
            or integration.get("backend_version") != DEEPSPEED_VERSION):
        raise ValueError("offload backend version requires separate qualification")
    if (training["precision"] != "bf16_compute_fp32_optimizer"
            or ds["bf16"].get("enabled") is not True
            or ds["bf16"].get("bf16_master_weights_and_grads") is not False
            or ds["bf16"].get("bf16_optimizer_states") is not False):
        raise ValueError("planned precision requires FP32 master weights and optimizer state")
    zero = ds["zero_optimization"]
    if (_positive_int(zero["stage"]) != 3 or zero.get("overlap_comm") is not False
            or zero.get("stage3_gather_16bit_weights_on_model_save") is not False
            or zero["offload_optimizer"]["device"] != "cpu"
            or zero["offload_param"]["device"] not in ("cpu", "none")
            or (zero["offload_param"]["device"] == "none"
                and zero["offload_param"].get("pin_memory", False) is not False)):
        raise ValueError("window replay requires the planned non-overlapping CPU ZeRO-3 path")
    lr = _finite_number(training["learning_rate"])
    epsilon = _finite_number(training["adam_epsilon"])
    decay = _finite_number(training["weight_decay"])
    clip = _finite_number(training["gradient_clip_norm"])
    if lr <= 0 or epsilon <= 0 or decay < 0 or clip <= 0:
        raise ValueError("invalid planned optimizer rate, epsilon, decay or clipping")
    betas = training["adam_betas"]
    if (not isinstance(betas, list) or len(betas) != 2
            or any(not 0 <= _finite_number(beta) < 1 for beta in betas)):
        raise ValueError("Adam requires two finite beta values in [0,1)")
    optimizer = ds.get("optimizer", {})
    params = optimizer.get("params", {})
    expected = {"lr": lr, "eps": epsilon, "weight_decay": decay}
    if (optimizer.get("type") != "AdamW"
            or set(params) != {*expected, "betas", "torch_adam", "fp32_optimizer_states"}
            or params.get("torch_adam") is not False
            or params.get("fp32_optimizer_states") is not True):
        raise ValueError("profile requires explicit FP32-state DeepSpeedCPUAdam settings")
    if (any(_finite_number(params[key]) != value for key, value in expected.items())
            or not isinstance(params["betas"], list) or len(params["betas"]) != 2
            or any(_finite_number(a) != _finite_number(b) for a, b in zip(params["betas"], betas))
            or _finite_number(ds["gradient_clipping"]) != clip):
        raise ValueError("optimizer settings differ between training and DeepSpeed")


def summarize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Account for the current dense GEM tensors, not measured memory or speed."""
    if profile.get("launch_ready") is not False or profile["integration"]["backend_implemented"] is not False:
        raise ValueError("this profile cannot grant launch authority")
    arch = profile["architecture"]
    if arch.get("use_mla") is not False or arch.get("use_moe") is not False or arch.get("num_experts") != 0:
        raise ValueError("only the existing dense Llama export shape is accounted")
    v, d, heads, kv, layers, ff, seq = (
        _positive_int(arch[name]) for name in
        ("vocab_size", "d_model", "num_heads", "n_kv_heads", "n_layers", "d_ff", "seq_len"))
    if d % heads or heads % kv or (d // heads) % 2:
        raise ValueError("invalid GQA/RoPE dimensions")
    # GEM has untied embedding/output matrices, bias-free projections and RMS norms.
    attention = 2 * d * d + 2 * d * (d // heads) * kv
    block = attention + 3 * d * ff + 2 * d
    parameters = 2 * v * d + layers * block + d
    if parameters != _positive_int(profile["expected_parameters"]):
        raise ValueError("profile parameter count drift")
    target = _positive_int(profile["target_parameters"])
    if abs(parameters - target) > target // 100:
        raise ValueError("profile is outside the one-percent target band")
    training = profile["training"]
    buckets = training.get("seq_len_buckets")
    if (not isinstance(buckets, list) or len(buckets) < 2
            or any(type(bucket) is not int or bucket <= 0 for bucket in buckets)
            or buckets != sorted(set(buckets)) or buckets[-1] != seq):
        raise ValueError("sequence buckets must increase strictly and end at the full context")
    maximum_padding = max(right - left - 1
                          for left, right in zip([0, *buckets[:-1]], buckets))
    if (type(training.get("row_token_cache")) is not bool
            or type(training.get("doxastele_mask_cache")) is not bool
            or (training["row_token_cache"] and training["doxastele_mask_cache"])):
        raise ValueError("row-token and Doxastele-mask caches must be exclusive boolean options")
    micro, accum, world = (_positive_int(training[name]) for name in
                           ("micro_batch_size", "gradient_accumulation_steps", "world_size"))
    ds = profile["deepspeed"]
    if (_positive_int(ds["train_micro_batch_size_per_gpu"]) != micro
            or _positive_int(ds["gradient_accumulation_steps"]) != accum
            or _positive_int(ds["train_batch_size"]) != micro * accum * world):
        raise ValueError("inconsistent planned batching")
    _validate_offload_window(profile)
    if training["require_verification"] is not True or training["allow_truncation"] is not False:
        raise ValueError("profile must preserve admission and complete sequences")
    host = profile["host"]
    data = profile["data"]
    token_target = _positive_int(data["planning_target_admitted_tokens"])
    if token_target != target * _positive_int(data["planning_tokens_per_target_parameter"]):
        raise ValueError("inconsistent data sizing target")
    if data["count_repeated_epochs_as_new_data"] is not False:
        raise ValueError("repeated epochs are not new admitted data")
    available_budget = (_positive_int(host["primary_gpu_mib"]) - _positive_int(host["gpu_reserve_mib"])) * 2**20
    resident_parameters = ds["zero_optimization"]["offload_param"]["device"] == "none"
    largest_matrix = max(v * d, d * ff, d * d)
    model_state_estimate = 4 * largest_matrix + (2 * parameters if resident_parameters else 0)
    return {
        "status": profile["status"], "launch_ready": False, "parameters": parameters,
        "target_parameters": target, "parameter_delta": parameters - target,
        "parameters_per_block": block,
        "current_fp32_parameter_bytes": 4 * parameters,
        "current_fp32_adamw_state_floor_bytes": 16 * parameters,
        "bf16_parameter_bytes": 2 * parameters,
        "planned_tokens_per_update_upper_bound": micro * accum * world * seq,
        "tokens_per_full_window_by_bucket": {
            str(bucket): micro * accum * world * bucket for bucket in buckets},
        "maximum_bucket_padding_tokens_per_row": maximum_padding,
        "optimizer_update_boundary": "caller_full_objective_window",
        "backward_scale_wrt_gas": False,
        "optimizer_name": "DeepSpeedCPUAdam",
        "backend_version": DEEPSPEED_VERSION,
        "primary_gpu_budget_bytes": available_budget,
        "parameter_placement": "gpu_candidate" if resident_parameters else "cpu_offload",
        "gpu_model_state_estimate_bytes": model_state_estimate,
        "remaining_gpu_budget_before_activations_bytes": available_budget - model_state_estimate,
        "host_model_state_estimate_with_buffer_bytes": parameters * (24 if resident_parameters else 27),
        "memory_estimate_scope": "single-rank ZeRO analytical model states; excludes activations, temporary buffers and application memory",
        "current_trainer_weights_fit_primary_gpu": 4 * parameters <= available_budget,
        "gpu_memory_estimate_complete": False, "throughput_measured": False,
        "planning_target_admitted_tokens": token_target,
        "corpus_size_sufficiency_established": False,
        "example_rows_if_1024_admitted_tokens_each": (token_target + 1023) // 1024,
        "required_integration": profile["integration"]["required"],
    }


def build_tuning_plan(profile: dict[str, Any]) -> dict[str, Any]:
    """Produce independent one-factor screening candidates, never launch jobs."""
    summarize_profile(profile)
    candidates = []
    variations = [
        ("baseline", {}),
        ("optimizer_only_offload", {"resident": True}),
        ("lr_5e-5", {"learning_rate": 5e-5}),
        ("lr_2e-4", {"learning_rate": 2e-4}),
        ("lr_3e-4", {"learning_rate": 3e-4}),
        ("beta2_0.95", {"adam_betas": [0.9, 0.95]}),
        ("decay_0.1", {"weight_decay": 0.1}),
        ("accumulation_16", {"gradient_accumulation_steps": 16}),
        ("accumulation_64", {"gradient_accumulation_steps": 64}),
    ]
    for name, changes in variations:
        candidate = copy.deepcopy(profile)
        training, ds = candidate["training"], candidate["deepspeed"]
        for key, value in changes.items():
            if key == "resident":
                ds["zero_optimization"]["offload_param"] = {"device": "none", "pin_memory": False}
            elif key == "gradient_accumulation_steps":
                training[key] = value
                ds[key] = value
                ds["train_batch_size"] = value
            else:
                training[key] = value
                optimizer_key = {"learning_rate": "lr", "adam_betas": "betas", "weight_decay": "weight_decay"}[key]
                ds["optimizer"]["params"][optimizer_key] = value
        candidates.append({"name": name, "profile": candidate, "summary": summarize_profile(candidate)})
    return {
        "kind": "private_5b_one_factor_screening_plan",
        "baseline_sha256": hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "launch_ready": False,
        "comparison": "matched admitted nonpadding token budgets and independent validation; record time, peaks and overflow",
        "limitations": "not ranked winners; interactions require confirmation, accumulation changes SFT-GO grouping",
        "candidates": candidates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--tuning-plan", action="store_true", help="emit non-launching one-factor candidates")
    args = parser.parse_args(argv)
    profile = load_profile(args.profile)
    print(json.dumps(build_tuning_plan(profile) if args.tuning_plan else summarize_profile(profile), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
