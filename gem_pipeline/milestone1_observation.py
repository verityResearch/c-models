"""Shared, bounded producer observation for canonical milestone-1 training."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

import torch

try:
    from .normalized_metric import (
        normalize_metric_value as _normalize_metric_value_shared,
        validate_normalized_metric as _validate_normalized_metric_shared,
    )
except ImportError:  # Direct script execution from the repository root.
    from normalized_metric import (
        normalize_metric_value as _normalize_metric_value_shared,
        validate_normalized_metric as _validate_normalized_metric_shared,
    )


MILESTONE1_STAGE_OBSERVATION_SCHEMA = "milestone1-stage-observation-v1"
MILESTONE1_OBSERVATION_FIELD = "milestone1_stage_observation"
MILESTONE1_OBSERVATION_SHA256_FIELD = (
    "milestone1_stage_observation_sha256")
MILESTONE1_SYNTHETIC_EPOCHS = 1
MILESTONE1_SYNTHETIC_LEARNING_RATE = 2e-4
MILESTONE1_SFT_NUM_GROUPS = 4
MILESTONE1_RESERVED_METRIC_KEYS = frozenset({"loss"})
MILESTONE1_UNSYNCED_NULL_METRIC_KEYS = frozenset({
    "worst_group_id",
    "num_active_groups",
})
MAX_MILESTONE1_METRIC_TENSOR_ELEMENTS = 4096
MAX_MILESTONE1_SEED = 2**64 - 1
MAX_MILESTONE1_NUMPY_SEED_WORD = 2**32 - 1

_PRODUCERS = {"train_synthetic_weights", "train_scaled"}
_SOURCE_SEED_ALIASES = (
    "python_random_seed",
    "numpy_random_seed",
    "torch_seed",
    "cuda_seed_all",
)
_UPDATE_KEYS = {
    "index",
    "epoch",
    "batch",
    "source_batch_index",
    "step",
    "learning_rate",
    "loss",
    "metrics",
    "metrics_sha256",
}
_SEGMENT_KEYS = {
    "kind",
    "start_epoch",
    "end_epoch",
    "start_step",
    "end_step",
    "update_start_index",
    "update_end_index",
    "runtime",
}
_OBSERVATION_KEYS = {
    "schema",
    "stage",
    "producer",
    "tokenizer_sha256",
    "inputs",
    "initialization",
    "execution",
    "settings",
    "producer_run_config_sha256",
    "update_count",
    "updates",
    "updates_sha256",
    "segments",
    "raw_training_rows_recorded",
    "producer_observation",
    "independent_receipt",
    "cross_device_determinism_attested",
    "parameter_deltas_attested",
    "training_process_attested",
    "corpus_causality_attested",
    "quality_authority",
    "capability_authority",
    "benchmark_authority",
    "promotion_authority",
    "checkpoint_sha256",
    "observation_sha256",
}


def canonical_json_sha256(value: object) -> str:
    """Hash one finite canonical-JSON value without writing scratch bytes."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "milestone-1 observation must be finite canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def _canonical_json_copy(value: object, label: str) -> Any:
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite canonical JSON") from exc
    return json.loads(payload)


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}")


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_milestone1_seed_value(value: object, label: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (0 <= value <= MAX_MILESTONE1_SEED)
    ):
        raise ValueError(
            f"{label} must be an integer in "
            f"[0, {MAX_MILESTONE1_SEED}], got {value!r}")
    return value


def require_milestone1_seed(value: object) -> int:
    """Require the exact nonnegative seed range accepted by Torch."""
    return _require_milestone1_seed_value(value, "milestone-1 seed")


def _require_source_seed_identity(execution: Mapping[str, Any]) -> int:
    seed = require_milestone1_seed(execution.get("seed"))
    for field in _SOURCE_SEED_ALIASES:
        alias = _require_milestone1_seed_value(
            execution.get(field),
            f"milestone-1 source seed execution.{field}",
        )
        if alias != seed:
            raise ValueError(
                f"milestone-1 source seed execution.{field} "
                "must match execution.seed"
            )
    return seed


def _require_synthetic_shuffle_seed(
    value: object,
    field: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != 0:
        raise ValueError(
            f"milestone-1 synthetic {field} must be the non-boolean integer 0")
    return value


def _require_synthetic_shuffle_seed_identity(
    execution: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> None:
    if "shuffle_seed" not in execution:
        raise ValueError(
            "milestone-1 synthetic execution.shuffle_seed is required")
    execution_seed = _require_synthetic_shuffle_seed(
        execution["shuffle_seed"], "execution.shuffle_seed")

    data_order = settings.get("data_order")
    if not isinstance(data_order, Mapping) or "shuffle_seed" not in data_order:
        raise ValueError(
            "milestone-1 synthetic settings.data_order.shuffle_seed is required")
    settings_seed = _require_synthetic_shuffle_seed(
        data_order["shuffle_seed"], "settings.data_order.shuffle_seed")
    if settings_seed != execution_seed:
        raise ValueError(
            "milestone-1 synthetic settings.data_order.shuffle_seed must "
            "match execution.shuffle_seed")


def milestone1_numpy_seed_words(value: object) -> list[int]:
    """Expand one milestone seed into exact legacy-NumPy seed material."""
    seed = require_milestone1_seed(value)
    low_word = seed & MAX_MILESTONE1_NUMPY_SEED_WORD
    high_word = seed >> 32
    if high_word == 0:
        return [low_word]
    return [low_word, high_word]


def _require_integer(
    value: object, label: str, *, minimum: int = 0,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _finite_scalar(value: object, label: str) -> float:
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.numel() != 1 or tensor.is_complex():
            raise ValueError(f"{label} must be one real scalar")
        value = tensor.to(device="cpu").item()
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be one finite real scalar")
    return float(value)


def _nonnegative_finite_scalar(value: object, label: str) -> float:
    normalized = _finite_scalar(value, label)
    if normalized < 0:
        raise ValueError(f"{label} must be one finite nonnegative real scalar")
    return normalized


def _normalize_metric_value(value: object, label: str) -> object:
    return _normalize_metric_value_shared(
        value,
        label,
        max_tensor_elements=MAX_MILESTONE1_METRIC_TENSOR_ELEMENTS,
    )


def _require_unsynced_null_metrics(
    metrics: Mapping[str, Any], label: str,
) -> None:
    known_keys = MILESTONE1_UNSYNCED_NULL_METRIC_KEYS.intersection(metrics)
    for key in sorted(known_keys):
        if metrics[key] is not None:
            raise ValueError(
                f"{label} metric {key} must remain null when "
                "sync_metrics=false")


def _validate_normalized_metric(value: object, label: str) -> None:
    _validate_normalized_metric_shared(
        value,
        label,
        max_tensor_elements=MAX_MILESTONE1_METRIC_TENSOR_ELEMENTS,
    )


def normalize_milestone1_update(
    raw: Mapping[str, Any],
    *,
    index: int,
    epoch: int,
    batch: int,
    source_batch_index: int,
    step: int,
    learning_rate: object,
) -> dict[str, Any]:
    """Normalize one successful optimizer update without retaining training text."""
    if not isinstance(raw, Mapping):
        raise ValueError("milestone-1 update must be a mapping")
    if "loss" not in raw:
        raise ValueError("milestone-1 update must record loss")
    for key in raw:
        if not isinstance(key, str) or not key:
            raise ValueError("milestone-1 metric keys must be nonempty text")
    _require_unsynced_null_metrics(raw, f"milestone-1 update {index}")
    metrics = {
        key: _normalize_metric_value(
            raw[key], f"milestone-1 update {index} metric {key}")
        for key in sorted(raw)
        if key not in MILESTONE1_RESERVED_METRIC_KEYS
    }
    return {
        "index": _require_integer(index, "update index"),
        "epoch": _require_integer(epoch, "update epoch", minimum=1),
        "batch": _require_integer(batch, "update batch", minimum=1),
        "source_batch_index": _require_integer(
            source_batch_index, "source batch index"),
        "step": _require_integer(step, "update step", minimum=1),
        "learning_rate": _finite_scalar(learning_rate, "update learning rate"),
        "loss": _nonnegative_finite_scalar(raw["loss"], "update loss"),
        "metrics": metrics,
        "metrics_sha256": canonical_json_sha256(metrics),
    }


def _validate_update(value: object, expected_index: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"milestone-1 update {expected_index} must be a mapping")
    _require_exact_keys(value, _UPDATE_KEYS, f"milestone-1 update {expected_index}")
    if _require_integer(value["index"], "update index") != expected_index:
        raise ValueError("milestone-1 update indices must be contiguous")
    _require_integer(value["epoch"], "update epoch", minimum=1)
    _require_integer(value["batch"], "update batch", minimum=1)
    _require_integer(value["source_batch_index"], "source batch index")
    if _require_integer(value["step"], "update step", minimum=1) != expected_index + 1:
        raise ValueError("milestone-1 update steps must be contiguous")
    _finite_scalar(value["learning_rate"], "update learning rate")
    _nonnegative_finite_scalar(value["loss"], "update loss")
    metrics = value["metrics"]
    if not isinstance(metrics, Mapping):
        raise ValueError("milestone-1 update metrics must be a mapping")
    for key in metrics:
        if not isinstance(key, str) or not key:
            raise ValueError("milestone-1 metric keys must be nonempty text")
    reserved_metric_keys = MILESTONE1_RESERVED_METRIC_KEYS.intersection(
        metrics)
    if reserved_metric_keys:
        raise ValueError(
            "milestone-1 update metrics contain reserved metric keys: "
            f"{sorted(reserved_metric_keys)}")
    _require_unsynced_null_metrics(
        metrics, f"milestone-1 update {expected_index}")
    for key, metric in metrics.items():
        _validate_normalized_metric(metric, f"milestone-1 metric {key}")
    if _require_sha256(
        value["metrics_sha256"], "milestone-1 metrics digest"
    ) != canonical_json_sha256(metrics):
        raise ValueError("milestone-1 metrics digest mismatch")
    return _canonical_json_copy(value, "milestone-1 update")


def _require_milestone1_synthetic_update_learning_rates(
    updates: list[dict[str, Any]],
) -> None:
    for index, update in enumerate(updates):
        learning_rate = _finite_scalar(
            update["learning_rate"],
            f"milestone-1 synthetic update {index} learning rate",
        )
        if learning_rate != MILESTONE1_SYNTHETIC_LEARNING_RATE:
            raise ValueError(
                f"milestone-1 synthetic update {index} learning rate must "
                f"equal {MILESTONE1_SYNTHETIC_LEARNING_RATE}")


def _require_milestone1_synthetic_update_coordinates(
    updates: list[dict[str, Any]],
) -> None:
    for index, update in enumerate(updates):
        batch = _require_integer(
            update["batch"],
            f"milestone-1 synthetic update {index} batch",
            minimum=1,
        )
        source_batch_index = _require_integer(
            update["source_batch_index"],
            f"milestone-1 synthetic update {index} source_batch_index",
        )
        if batch != index + 1 or source_batch_index != index:
            raise ValueError(
                f"milestone-1 synthetic update {index} coordinates must "
                "match list position")


def _require_milestone1_cudnn_posture(
    runtime: Mapping[str, Any], label: str,
) -> None:
    if runtime.get("cudnn_benchmark") is not False:
        raise ValueError(f"{label} cudnn_benchmark must be false")
    if runtime.get("cudnn_deterministic") is not True:
        raise ValueError(f"{label} cudnn_deterministic must be true")


def _require_milestone1_deterministic_implication(
    runtime: Mapping[str, Any], label: str,
) -> None:
    if (
        runtime.get("requested_deterministic_algorithms") is True
        and runtime.get("deterministic_algorithms") is not True
    ):
        raise ValueError(
            f"{label} requested deterministic algorithms require "
            "deterministic_algorithms=true")


def _require_milestone1_segment_update_epoch_ownership(
    updates: list[dict[str, Any]],
    *,
    segment_index: int,
    start_epoch: int,
    end_epoch: int,
    update_start: int,
    update_end: int,
) -> None:
    expected_epoch = start_epoch + 1
    previous_epoch: int | None = None
    for update_index, update in enumerate(
        updates[update_start:update_end], start=update_start,
    ):
        epoch = _require_integer(
            update["epoch"], f"milestone-1 update {update_index} epoch",
            minimum=1,
        )
        if epoch == previous_epoch:
            continue
        if epoch != expected_epoch:
            raise ValueError(
                f"milestone-1 segment {segment_index} update epochs must "
                f"cover exactly {start_epoch + 1}..{end_epoch}")
        previous_epoch = epoch
        expected_epoch += 1
    if expected_epoch != end_epoch + 1:
        raise ValueError(
            f"milestone-1 segment {segment_index} update epochs must "
            f"cover exactly {start_epoch + 1}..{end_epoch}")


def _require_milestone1_synthetic_segment_topology(
    execution: Mapping[str, Any],
    segments: list[dict[str, Any]],
    update_count: int,
) -> None:
    epochs = _require_integer(
        execution.get("epochs"),
        "milestone-1 synthetic execution epochs",
        minimum=1,
    )
    if epochs != MILESTONE1_SYNTHETIC_EPOCHS or len(segments) != 1:
        raise ValueError(
            "milestone-1 synthetic observation requires exactly one fresh "
            "0->1 segment")
    segment = segments[0]
    if (
        segment["kind"] != "fresh"
        or segment["start_epoch"] != 0
        or segment["end_epoch"] != MILESTONE1_SYNTHETIC_EPOCHS
        or segment["start_step"] != 0
        or segment["end_step"] != update_count
        or segment["update_start_index"] != 0
        or segment["update_end_index"] != update_count
    ):
        raise ValueError(
            "milestone-1 synthetic observation requires exactly one fresh "
            "0->1 segment")


def _validate_segments(
    segments: object, updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not isinstance(segments, list) or not segments:
        raise ValueError("milestone-1 observation requires runtime segments")
    clean: list[dict[str, Any]] = []
    expected_update_start = 0
    expected_step_start = 0
    expected_epoch_start = 0
    for index, raw in enumerate(segments):
        if not isinstance(raw, Mapping):
            raise ValueError(f"milestone-1 segment {index} must be a mapping")
        _require_exact_keys(raw, _SEGMENT_KEYS, f"milestone-1 segment {index}")
        expected_kind = "fresh" if index == 0 else "resume"
        if raw["kind"] != expected_kind:
            raise ValueError(
                f"milestone-1 segment {index} must have kind {expected_kind!r}")
        start_epoch = _require_integer(
            raw["start_epoch"], "segment start_epoch")
        end_epoch = _require_integer(
            raw["end_epoch"], "segment end_epoch", minimum=1)
        start_step = _require_integer(raw["start_step"], "segment start_step")
        end_step = _require_integer(
            raw["end_step"], "segment end_step", minimum=1)
        update_start = _require_integer(
            raw["update_start_index"], "segment update_start_index")
        update_end = _require_integer(
            raw["update_end_index"], "segment update_end_index", minimum=1)
        if (
            start_epoch != expected_epoch_start
            or start_step != expected_step_start
            or update_start != expected_update_start
        ):
            raise ValueError("milestone-1 runtime segments must be contiguous")
        if end_epoch <= start_epoch or end_step <= start_step or update_end <= update_start:
            raise ValueError("milestone-1 runtime segments must make progress")
        if start_step != update_start or end_step != update_end:
            raise ValueError("milestone-1 segment steps must match update coverage")
        _require_milestone1_segment_update_epoch_ownership(
            updates,
            segment_index=index,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            update_start=update_start,
            update_end=update_end,
        )
        runtime = raw["runtime"]
        if not isinstance(runtime, Mapping) or not runtime:
            raise ValueError("milestone-1 segment runtime must be nonempty")
        _require_milestone1_cudnn_posture(
            runtime, f"milestone-1 segment {index} runtime")
        _require_milestone1_deterministic_implication(
            runtime, f"milestone-1 segment {index} runtime")
        clean.append(_canonical_json_copy(raw, "milestone-1 segment"))
        expected_epoch_start = end_epoch
        expected_step_start = end_step
        expected_update_start = update_end
    if expected_update_start != len(updates):
        raise ValueError("milestone-1 segments do not cover every update")
    return clean


def _observation_free_run_config(run_config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(run_config, Mapping):
        raise ValueError("milestone-1 producer run_config must be a mapping")
    clean = dict(run_config)
    clean.pop(MILESTONE1_OBSERVATION_FIELD, None)
    clean.pop(MILESTONE1_OBSERVATION_SHA256_FIELD, None)
    if clean.get("stage") != "milestone1":
        raise ValueError("milestone-1 producer run_config must record stage 'milestone1'")
    return _canonical_json_copy(clean, "milestone-1 producer run_config")


def _validate_initialization(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("milestone-1 initialization must be a mapping")
    _require_exact_keys(
        value,
        {"mode", "checkpoint_sha256", "sidecar_sha256"},
        "milestone-1 initialization",
    )
    mode = value["mode"]
    checkpoint = value["checkpoint_sha256"]
    sidecar = value["sidecar_sha256"]
    if mode == "scratch":
        if checkpoint is not None or sidecar is not None:
            raise ValueError("scratch initialization cannot name parent artifacts")
    elif mode == "warm_start":
        _require_sha256(checkpoint, "warm-start checkpoint digest")
        _require_sha256(sidecar, "warm-start sidecar digest")
    else:
        raise ValueError("milestone-1 initialization mode is invalid")
    return _canonical_json_copy(value, "milestone-1 initialization")


def _require_milestone1_synthetic_initialization(
    initialization: Mapping[str, Any],
) -> None:
    if (
        initialization.get("mode") != "scratch"
        or initialization.get("checkpoint_sha256") is not None
        or initialization.get("sidecar_sha256") is not None
    ):
        raise ValueError(
            "milestone-1 synthetic initialization must be scratch with null "
            "parent digests")


def _require_milestone1_synthetic_run_config_mode(value: object) -> None:
    if value != "scratch":
        raise ValueError(
            "milestone-1 synthetic run_config mode must be 'scratch'")


def prepare_milestone1_stage_observation(
    *,
    producer: str,
    updates: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    tokenizer_sha256: str,
    training_jsonl_sha256: str,
    reasoning_format: str,
    initialization: Mapping[str, Any],
    execution: Mapping[str, Any],
    settings: Mapping[str, Any],
    run_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build and validate the checkpoint-independent part of one observation."""
    if producer not in _PRODUCERS:
        raise ValueError(f"unsupported milestone-1 producer {producer!r}")
    if not isinstance(reasoning_format, str) or not reasoning_format:
        raise ValueError("milestone-1 reasoning format must be nonempty text")
    if not isinstance(updates, list) or not updates:
        raise ValueError("milestone-1 observation requires successful updates")
    clean_updates = [
        _validate_update(update, index) for index, update in enumerate(updates)
    ]
    if producer == "train_synthetic_weights":
        _require_milestone1_synthetic_update_learning_rates(clean_updates)
        _require_milestone1_synthetic_update_coordinates(clean_updates)
    clean_segments = _validate_segments(segments, clean_updates)
    if not isinstance(execution, Mapping) or not execution:
        raise ValueError("milestone-1 execution must be a nonempty mapping")
    if not isinstance(settings, Mapping) or not settings:
        raise ValueError("milestone-1 settings must be a nonempty mapping")
    clean_initialization = _validate_initialization(initialization)
    clean_execution = _canonical_json_copy(execution, "milestone-1 execution")
    execution_seed = _require_source_seed_identity(clean_execution)
    clean_settings = _canonical_json_copy(settings, "milestone-1 settings")
    if producer == "train_synthetic_weights":
        _require_milestone1_synthetic_initialization(clean_initialization)
        _require_milestone1_synthetic_segment_topology(
            clean_execution, clean_segments, len(clean_updates))
        _require_milestone1_cudnn_posture(
            clean_execution, "milestone-1 synthetic execution")
        _require_milestone1_deterministic_implication(
            clean_execution, "milestone-1 synthetic execution")
        _require_synthetic_shuffle_seed_identity(
            clean_execution, clean_settings)
    clean_run_config = _observation_free_run_config(run_config)
    if producer == "train_synthetic_weights":
        _require_milestone1_synthetic_run_config_mode(
            clean_run_config.get("mode"))
    run_config_seed = _require_milestone1_seed_value(
        clean_run_config.get("seed"),
        "milestone-1 source seed run_config.seed",
    )
    tokenizer_sha256 = _require_sha256(
        tokenizer_sha256, "milestone-1 tokenizer digest")
    training_jsonl_sha256 = _require_sha256(
        training_jsonl_sha256, "milestone-1 training JSONL digest")
    if clean_run_config.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError("milestone-1 tokenizer digest does not match run_config")
    if clean_run_config.get("jsonl_sha256") != training_jsonl_sha256:
        raise ValueError("milestone-1 JSONL digest does not match run_config")
    if clean_run_config.get("reasoning_format") != reasoning_format:
        raise ValueError("milestone-1 reasoning format does not match run_config")
    if run_config_seed != execution_seed:
        raise ValueError(
            "milestone-1 source seed run_config.seed must match execution.seed")
    observation = {
        "schema": MILESTONE1_STAGE_OBSERVATION_SCHEMA,
        "stage": "milestone1",
        "producer": producer,
        "tokenizer_sha256": tokenizer_sha256,
        "inputs": {
            "training_jsonl_sha256": training_jsonl_sha256,
            "reasoning_format": reasoning_format,
        },
        "initialization": clean_initialization,
        "execution": clean_execution,
        "settings": clean_settings,
        "producer_run_config_sha256": canonical_json_sha256(clean_run_config),
        "update_count": len(clean_updates),
        "updates": clean_updates,
        "updates_sha256": canonical_json_sha256(clean_updates),
        "segments": clean_segments,
        "raw_training_rows_recorded": False,
        "producer_observation": True,
        "independent_receipt": False,
        "cross_device_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "corpus_causality_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
    }
    canonical_json_sha256(observation)
    return observation


def finalize_milestone1_stage_observation(
    prepared: Mapping[str, Any], checkpoint_sha256: str,
) -> dict[str, Any]:
    observation = _canonical_json_copy(prepared, "milestone-1 observation")
    observation["checkpoint_sha256"] = _require_sha256(
        checkpoint_sha256, "milestone-1 output checkpoint digest")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    _validate_complete_observation(observation)
    return observation


def _validate_complete_observation(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("milestone-1 observation must be a mapping")
    _require_exact_keys(value, _OBSERVATION_KEYS, "milestone-1 observation")
    if value["schema"] != MILESTONE1_STAGE_OBSERVATION_SCHEMA:
        raise ValueError("milestone-1 observation schema mismatch")
    if value["stage"] != "milestone1" or value["producer"] not in _PRODUCERS:
        raise ValueError("milestone-1 observation stage or producer is invalid")
    _require_sha256(value["tokenizer_sha256"], "milestone-1 tokenizer digest")
    inputs = value["inputs"]
    if not isinstance(inputs, Mapping):
        raise ValueError("milestone-1 inputs must be a mapping")
    _require_exact_keys(
        inputs,
        {"training_jsonl_sha256", "reasoning_format"},
        "milestone-1 inputs",
    )
    _require_sha256(inputs["training_jsonl_sha256"], "training JSONL digest")
    if not isinstance(inputs["reasoning_format"], str) or not inputs["reasoning_format"]:
        raise ValueError("milestone-1 reasoning format must be nonempty")
    clean_initialization = _validate_initialization(value["initialization"])
    if not isinstance(value["execution"], Mapping) or not value["execution"]:
        raise ValueError("milestone-1 execution must be nonempty")
    _require_source_seed_identity(value["execution"])
    if not isinstance(value["settings"], Mapping) or not value["settings"]:
        raise ValueError("milestone-1 settings must be nonempty")
    if value["producer"] == "train_synthetic_weights":
        _require_milestone1_synthetic_initialization(clean_initialization)
        _require_milestone1_cudnn_posture(
            value["execution"], "milestone-1 synthetic execution")
        _require_milestone1_deterministic_implication(
            value["execution"], "milestone-1 synthetic execution")
        _require_synthetic_shuffle_seed_identity(
            value["execution"], value["settings"])
    canonical_json_sha256(value["execution"])
    canonical_json_sha256(value["settings"])
    _require_sha256(
        value["producer_run_config_sha256"], "producer run-config digest")
    update_count = _require_integer(value["update_count"], "update_count", minimum=1)
    updates = value["updates"]
    if not isinstance(updates, list) or len(updates) != update_count:
        raise ValueError("milestone-1 update_count mismatch")
    clean_updates = [
        _validate_update(update, index) for index, update in enumerate(updates)
    ]
    if value["producer"] == "train_synthetic_weights":
        _require_milestone1_synthetic_update_learning_rates(clean_updates)
        _require_milestone1_synthetic_update_coordinates(clean_updates)
    if _require_sha256(
        value["updates_sha256"], "milestone-1 updates digest"
    ) != canonical_json_sha256(clean_updates):
        raise ValueError("milestone-1 updates digest mismatch")
    clean_segments = _validate_segments(value["segments"], clean_updates)
    if value["producer"] == "train_synthetic_weights":
        _require_milestone1_synthetic_segment_topology(
            value["execution"], clean_segments, update_count)
    for field in (
        "raw_training_rows_recorded",
        "independent_receipt",
        "cross_device_determinism_attested",
        "parameter_deltas_attested",
        "training_process_attested",
        "corpus_causality_attested",
        "quality_authority",
        "capability_authority",
        "benchmark_authority",
        "promotion_authority",
    ):
        if value[field] is not False:
            raise ValueError(f"milestone-1 observation must record {field}=false")
    if value["producer_observation"] is not True:
        raise ValueError("milestone-1 observation must identify producer self-report")
    _require_sha256(value["checkpoint_sha256"], "output checkpoint digest")
    observation_sha256 = _require_sha256(
        value["observation_sha256"], "milestone-1 observation digest")
    digest_payload = dict(value)
    digest_payload.pop("observation_sha256")
    if observation_sha256 != canonical_json_sha256(digest_payload):
        raise ValueError("milestone-1 observation digest mismatch")
    return _canonical_json_copy(value, "milestone-1 observation")


def validate_milestone1_stage_observation(
    value: object,
) -> dict[str, Any]:
    """Validate and detach one complete published milestone-1 observation."""
    return _validate_complete_observation(value)


def restore_milestone1_stage_observation(
    run_config: Mapping[str, Any],
    *,
    producer: str,
    checkpoint_sha256: str,
    tokenizer_sha256: str,
    training_jsonl_sha256: str,
) -> dict[str, Any]:
    """Validate and detach a prior observation before an optimizer resume."""
    if not isinstance(run_config, Mapping):
        raise ValueError("resume run_config must be a mapping")
    observation = run_config.get(MILESTONE1_OBSERVATION_FIELD)
    outer_digest = _require_sha256(
        run_config.get(MILESTONE1_OBSERVATION_SHA256_FIELD),
        "milestone-1 sidecar observation digest",
    )
    clean = _validate_complete_observation(observation)
    if clean["observation_sha256"] != outer_digest:
        raise ValueError("milestone-1 sidecar observation digest mismatch")
    if clean["producer"] != producer:
        raise ValueError("milestone-1 resume producer mismatch")
    if clean["checkpoint_sha256"] != _require_sha256(
        checkpoint_sha256, "resume checkpoint digest"
    ):
        raise ValueError("milestone-1 resume checkpoint digest mismatch")
    if clean["tokenizer_sha256"] != _require_sha256(
        tokenizer_sha256, "resume tokenizer digest"
    ):
        raise ValueError("milestone-1 resume tokenizer digest mismatch")
    if clean["inputs"]["training_jsonl_sha256"] != _require_sha256(
        training_jsonl_sha256, "resume training JSONL digest"
    ):
        raise ValueError("milestone-1 resume JSONL digest mismatch")
    clean_run_config = _observation_free_run_config(run_config)
    if clean["producer"] == "train_synthetic_weights":
        _require_milestone1_synthetic_run_config_mode(
            clean_run_config.get("mode"))
    expected_run_config_sha256 = canonical_json_sha256(clean_run_config)
    if clean["producer_run_config_sha256"] != expected_run_config_sha256:
        raise ValueError("milestone-1 producer run-config digest mismatch")
    run_config_seed = _require_milestone1_seed_value(
        clean_run_config.get("seed"),
        "milestone-1 source seed run_config.seed",
    )
    if run_config_seed != clean["execution"]["seed"]:
        raise ValueError(
            "milestone-1 source seed run_config.seed must match execution.seed")
    return clean
