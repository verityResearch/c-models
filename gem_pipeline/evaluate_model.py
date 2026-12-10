import os
import sys
import argparse
import copy
import hashlib
import torch
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional


# Use file-relative component roots.  Scripts-suite collection can already have
# strict_c_pipeline/main.py cached as bare ``main``; bind the GEM trainer before
# activating strict_c_pipeline's top-level ``src`` package.
_GEM_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.dirname(_GEM_DIR)
_STRICT_C_DIR = os.path.join(_REPO_DIR, "strict_c_pipeline")
_SCRIPTS_DIR_EVAL = os.path.join(_REPO_DIR, "scripts")
while _GEM_DIR in sys.path:
    sys.path.remove(_GEM_DIR)
sys.path.insert(0, _GEM_DIR)
for _component_path in (_REPO_DIR, _SCRIPTS_DIR_EVAL, _STRICT_C_DIR):
    if _component_path not in sys.path:
        sys.path.append(_component_path)

_cached_main = sys.modules.get("main")
_cached_main_file = getattr(_cached_main, "__file__", None)
if _cached_main is not None and (
    not isinstance(_cached_main_file, str)
    or Path(_cached_main_file).resolve() != Path(_GEM_DIR, "main.py").resolve()
):
    del sys.modules["main"]

# Defensive hardening per c-strict T00:44Z LOW: route the holdout_benchmark
# read through SSOT to make it v2-tolerant regardless of producer shape.
# Future-proofs I-8 invariant in the eval lane (closes latent silent-misread).
# File-relative path (not os.getcwd()) so import works regardless of caller CWD.
from verified_dataset_io import load_verified_dataset  # noqa: E402

from checkpoint_model_loader import load_eval_model_from_state
from reasoning_envelope import (
    prompt_with_reasoning_seed,
    normalize_reasoning_format,
    reasoning_format_from_run_config,
    reasoning_tags_for_format,
)
from checkpoint_metadata import (
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
    load_checkpoint_run_config,
    resolve_checkpoint_architecture,
    snapshot_regular_file,
    training_state_path,
)
from pass_at_k import build_supplemental_pass_at_k_report
from holdout_v2 import load_holdout_v2
from external_strict_c_benchmark import (
    CANONICAL_CERTIFICATE_BYTE_LENGTH as EXTERNAL_CERTIFICATE_BYTE_LENGTH,
    CANONICAL_CERTIFICATE_RELATIVE_PATH as EXTERNAL_CERTIFICATE_RELATIVE_PATH,
    CANONICAL_CERTIFICATE_SHA256 as EXTERNAL_CERTIFICATE_SHA256,
    load_external_strict_c_benchmark,
)
from external_strict_c_outcome_release import (
    CERTIFICATE_BYTE_LENGTH as OUTCOME_CERTIFICATE_BYTE_LENGTH,
    CERTIFICATE_SHA256 as OUTCOME_CERTIFICATE_SHA256,
    load_external_strict_c_outcome_packet,
)
from strict_c_holdout_guard import (
    PINNED_HOLDOUT_CERTIFICATE_SHA256,
    PINNED_HOLDOUT_DATASET_SHA256,
    load_canonical_strict_c_holdout_rows,
)
from src_root_loader import activate_src_root

# evaluate_model is the strict-C audit/eval entrypoint. The repo also contains
# english_meaning_pipeline/src, so combined test/process runs must evict any
# cached English ``src`` package before importing C auditor/verifier modules.
activate_src_root("strict_c_pipeline")
from src.audit.auditor import ModelAuditor
from src.verification.engine import VerificationEngine, extract_signatures

# Keep GEM first after strict ``src`` activation so later bare ``main`` imports
# in combined scripts/GEM processes continue to resolve the trainer.
while _GEM_DIR in sys.path:
    sys.path.remove(_GEM_DIR)
sys.path.insert(0, _GEM_DIR)

# Default generation budget. The reasoning envelope and code share ONE budget, so a budget
# too small for both halves truncates the ANSWER -> after the <thought> strip the extraction yields
# nothing -> the sample mis-reads as a MODEL failure. Operators raise this to cover real answer
# lengths; the per-sample `truncated` flag separates budget-truncation from genuine incapability
# (c-strict eval-path finding, EVAL).
DEFAULT_MAX_NEW_TOKENS = 100

class TrainedModelInterface:
    def __init__(self, model, tokenizer, seq_len=1152,
                 max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                 reasoning_format=None, *, greedy=True, temperature=1.0,
                 top_k=None):
        self.model = model
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_new_tokens = max_new_tokens
        self.reasoning_format = normalize_reasoning_format(reasoning_format)
        if not isinstance(greedy, bool):
            raise ValueError("greedy must be a boolean")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature must be a finite positive number")
        self.greedy = greedy
        self.temperature = float(temperature)
        self.top_k = top_k
        if greedy:
            if self.temperature != 1.0 or top_k is not None:
                raise ValueError(
                    "greedy interface cannot accept stochastic decoding controls")
        else:
            if not math.isfinite(self.temperature):
                raise ValueError("sampling temperature must be finite")
            if self.temperature <= 0.0:
                raise ValueError("sampling temperature must be positive")
            if top_k is not None:
                if (isinstance(top_k, bool) or not isinstance(top_k, int)
                        or top_k <= 0):
                    raise ValueError("sampling top_k must be a positive integer")
                vocab_size = getattr(tokenizer, "vocab_size", None)
                if (isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
                        or top_k > vocab_size):
                    raise ValueError(
                        "sampling top_k cannot exceed the tokenizer vocabulary")
        self.model.eval()
        # The trainer places the model on cuda when a GPU is present, so inputs must be built on
        # the model's actual device -- otherwise generate() raises a device-mismatch on any CUDA
        # host (this breaks evaluate_model.py and dual_audit.py; masked on CPU-only CI).
        self.device = next(model.parameters()).device
        # Per-call diagnostic (generation order): True when generation stopped because it exhausted
        # max_new_tokens rather than emitting eos -- i.e. the answer was truncated. The run report
        # surfaces what share of failures are merely budget-truncated so accuracy stops conflating
        # incapability with answer-truncation (EVAL).
        self.truncation_flags = []

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        budget = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        seeded_prompt = prompt_with_reasoning_seed(
            prompt, self.tokenizer, self.reasoning_format)
        ids = self.tokenizer.encode(seeded_prompt)
        if len(ids) > self.seq_len:
            # Slicing the combined encoding can remove part or all of the
            # thought seed and silently change the evaluation prompt. Refuse
            # over-context samples instead of scoring a different prompt.
            raise ValueError(
                "evaluation prompt plus thought seed exceeds model context: "
                f"{len(ids)} tokens > seq_len={self.seq_len}; refusing silent "
                "prompt truncation")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        generation_kwargs = {
            "max_new_tokens": budget,
            "eos_id": self.tokenizer.eos_id,
        }
        if not self.greedy:
            generation_kwargs.update({
                "greedy": False,
                "temperature": self.temperature,
                "top_k": self.top_k,
            })
        out = self.model.generate(input_ids, **generation_kwargs)
        new_ids = out[0, len(ids):].tolist()
        # model.generate breaks the loop the step it emits eos, so eos absent from the completion
        # means generation stopped on the token budget -- the answer is truncated (diagnostic only;
        # does NOT change pass/fail scoring).
        self.truncation_flags.append(self.tokenizer.eos_id not in new_ids)
        # The prompt pre-seeds the tokenizer-compatible reasoning tag. Return
        # the same full
        # response envelope used in SFT JSONL so ModelAuditor's
        # reasoning-envelope stripper does not accidentally compile leading
        # reasoning text as C.
        open_tag, _ = reasoning_tags_for_format(self.reasoning_format)
        return f"{open_tag}\n" + self.tokenizer.decode(new_ids)


# Phase 4 PR 1 stratified-bucket eval helpers moved to phase4_strat.py per
# lead's T08:45Z decouple-build-from-run sequencing (cleaner separation so
# lead's PR 2 two-arm A/B harness can consume the interface without pulling
# in the heavy import chain here; tests live in gem_pipeline/tests/ without
# sys.path tricks for strict_c_pipeline).
from phase4_strat import stratified_sample, per_bucket_summary  # noqa: E402,F401


_training_state_path = training_state_path


def _checkpoint_run_config(checkpoint_path):
    try:
        return load_checkpoint_run_config(checkpoint_path)
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc


def resolve_checkpoint_num_heads(checkpoint_path, requested_num_heads):
    """Resolve checkpoint head count from trusted metadata or reject mismatch."""
    if requested_num_heads is not None and (
            isinstance(requested_num_heads, bool)
            or not isinstance(requested_num_heads, int)
            or requested_num_heads <= 0):
        raise SystemExit(
            f"--num-heads must be a positive integer, got "
            f"{requested_num_heads!r}")
    try:
        run_config = load_checkpoint_run_config(
            checkpoint_path, allow_unbound_legacy=True)
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    saved = None if run_config is None else run_config.get("num_heads")
    if saved is not None:
        if isinstance(saved, bool) or not isinstance(saved, int) or saved <= 0:
            raise SystemExit(
                f"{_training_state_path(checkpoint_path)} has invalid "
                f"run_config.num_heads={saved!r}")
        if requested_num_heads is not None and int(requested_num_heads) != saved:
            raise SystemExit(
                f"--num-heads={requested_num_heads} disagrees with "
                f"{_training_state_path(checkpoint_path)} "
                f"run_config.num_heads={saved}; refusing to evaluate with a "
                "scrambled Q/K layout.")
        return saved
    if requested_num_heads is None:
        raise SystemExit(
            f"--num-heads is required because no training-state sidecar was "
            f"found at {_training_state_path(checkpoint_path)}")
    return int(requested_num_heads)


def load_eval_model(checkpoint_path, tokenizer_path, d_model=None, num_heads=None,
                    n_layers=None, n_kv_heads=None, seq_len=None,
                    rope_theta=None, d_ff=None, use_mla=None, use_moe=None,
                    num_experts=None, moe_top_k=None, moe_aux_coef=None):
    """Load tokenizer + checkpoint model for audit/eval."""
    try:
        with load_checkpoint_consumer_bundle(
            checkpoint_path,
            tokenizer_path,
            {
                "d_model": d_model,
                "num_heads": num_heads,
                "n_layers": n_layers,
                "n_kv_heads": n_kv_heads,
                "seq_len": seq_len,
                "rope_theta": rope_theta,
                "d_ff": d_ff,
                "use_mla": use_mla,
                "use_moe": use_moe,
                "num_experts": num_experts,
                "moe_top_k": moe_top_k,
                "moe_aux_coef": moe_aux_coef,
            },
        ) as bundle:
            architecture = bundle.architecture
            snapshot = bundle.snapshot
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "checkpoint consumer bundle lost its tokenizer snapshot")
            trainer, tokenizer = load_eval_model_from_state(
                bundle.state,
                tokenizer_path,
                d_model=architecture["d_model"],
                num_heads=architecture["num_heads"],
                n_layers=architecture["n_layers"],
                n_kv_heads=architecture["n_kv_heads"],
                seq_len=architecture["seq_len"],
                rope_theta=architecture["rope_theta"],
                d_ff=architecture["d_ff"],
                use_mla=architecture["use_mla"],
                use_moe=architecture["use_moe"],
                num_experts=architecture["num_experts"],
                moe_top_k=architecture["moe_top_k"],
                moe_aux_coef=architecture["moe_aux_coef"],
                checkpoint_path=snapshot.checkpoint_path,
                checkpoint_run_config=snapshot.run_config,
                actual_tokenizer_sha256=snapshot.tokenizer_sha256,
                tokenizer_bytes=snapshot.read_tokenizer_bytes(),
            )
            setattr(trainer, "evaluation_input_authority", {
                "checkpoint_path": os.path.abspath(checkpoint_path),
                "checkpoint_sha256": snapshot.checkpoint_sha256,
                "sidecar_path": (
                    os.path.abspath(training_state_path(checkpoint_path))
                    if snapshot.sidecar_sha256 is not None else None),
                "sidecar_sha256": snapshot.sidecar_sha256,
                "tokenizer_path": os.path.abspath(tokenizer_path),
                "tokenizer_sha256": snapshot.tokenizer_sha256,
                "checkpoint_metadata_mode": (
                    "bound_complete_model_config"
                    if snapshot.run_config is not None
                    and "model_config_version" in snapshot.run_config
                    else "bound_legacy_model_config"
                    if snapshot.run_config is not None
                    else "unbound_legacy_sidecar"
                    if snapshot.sidecar_sha256 is not None
                    else "no_sidecar_legacy_checkpoint"
                ),
                "architecture_binding": (
                    "bound_metadata_and_checkpoint_state"
                    if snapshot.run_config is not None
                    else "explicit_legacy_arguments_and_checkpoint_state"
                ),
                "architecture": dict(architecture),
            })
            return trainer, tokenizer
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc


def limit_benchmark_data(benchmark_data, limit):
    """Return the bounded audit slice, preserving default full-audit behavior."""
    if limit is None:
        return benchmark_data
    if limit <= 0:
        raise SystemExit("--limit must be positive when provided")
    return benchmark_data[:limit]


def attach_truncation_diagnostics(results, flags):
    """Attach generation-budget flags to audit details without shifting rows.

    Audit details are one row per sample. Truncation flags are one row per
    model.generate call. Malformed samples can return before generation, so only
    details marked ``generated=True`` consume a flag. Details without the marker
    are treated as generated for compatibility with existing fixtures.
    """
    details = results.get("details", [])
    bool_flags = [bool(flag) for flag in flags]
    flag_index = 0
    for detail in details:
        if detail.get("generated", True):
            if flag_index < len(bool_flags):
                truncated = bool_flags[flag_index]
                flag_index += 1
            else:
                truncated = False
        else:
            truncated = False
        detail["truncated"] = truncated

    failures = [
        detail for detail in details
        if detail.get("auditable", True) and not detail.get("success")
    ]
    results["truncated_count"] = sum(bool_flags)
    results["truncated_failures"] = sum(
        1 for detail in failures if detail.get("truncated"))
    return results


def attach_capability_truncation_diagnostics(results, flags):
    """Bind exactly one generation-budget verdict to every capability row."""
    details = results.get("details")
    if not isinstance(details, list):
        raise RuntimeError("capability results lack a detail array")
    bool_flags = [bool(flag) for flag in flags]
    if len(bool_flags) != len(details):
        raise RuntimeError(
            "capability truncation evidence does not cover every bound case")
    for index, (detail, truncated) in enumerate(zip(details, bool_flags)):
        if not isinstance(detail, dict) or detail.get("generated", True) is not True:
            raise RuntimeError(
                f"capability result {index} lacks a model generation")
        detail["truncated"] = truncated
    failures = [
        detail for detail in details
        if detail.get("auditable", True) and not detail.get("success")
    ]
    results["truncated_count"] = sum(bool_flags)
    results["truncated_failures"] = sum(
        1 for detail in failures if detail["truncated"])
    results["complete_truncation_evidence"] = True
    return results


def attach_sampled_truncation_diagnostics(results, flags):
    """Bind exactly one budget verdict to each generated sampled completion."""
    details = results.get("details")
    if not isinstance(details, list) or any(
            not isinstance(detail, dict) for detail in details):
        raise RuntimeError("sampled pass@k results lack a valid detail array")
    if any(not isinstance(flag, bool) for flag in flags):
        raise RuntimeError("sampled pass@k truncation flags must be booleans")
    generated_count = sum(
        1 for detail in details if detail.get("generated") is True)
    if len(flags) != generated_count:
        raise RuntimeError(
            "sampled pass@k requires exactly one flag per generated completion")
    flag_index = 0
    for detail in details:
        if detail.get("generated") is True:
            detail["truncated"] = flags[flag_index]
            flag_index += 1
        else:
            detail["truncated"] = False
    results["truncated_count"] = sum(flags)
    results["truncated_failures"] = sum(
        1 for detail in details
        if (detail.get("auditable") is True
            and not detail.get("success")
            and detail["truncated"])
    )
    results["complete_truncation_evidence"] = True
    return results


_COMPILE_INTERFACE_FAILURES = {
    "compilation", "compile_error", "empty_response", "interface_mismatch",
    "missing_entrypoint", "link_error", "malformed_reasoning_envelope",
}


def attach_capability_failure_taxonomy(results):
    """Assign one fail-closed outcome and normalize capability pass metrics."""
    counts = {
        "pass": 0,
        "compile_interface": 0,
        "semantic": 0,
        "truncation": 0,
        "verifier_infrastructure": 0,
        "unauditable": 0,
    }
    for detail in results.get("details", []):
        verification = detail.get("verification")
        if not isinstance(verification, dict):
            verification = {}
        failure_kind = str(verification.get("failure_kind") or "").lower()
        errors = " ".join(str(item) for item in verification.get("errors", []))
        diagnostic = f"{failure_kind} {errors}".lower()
        if not detail.get("auditable", True):
            outcome = "unauditable"
        elif detail.get("truncated"):
            outcome = "truncation"
        elif detail.get("success"):
            outcome = "pass"
        elif any(marker in diagnostic for marker in (
                "infrastructure", "sandbox unavailable", "docker unavailable",
                "verifier unavailable", "oracle unavailable", "infra_error",
                "timeout", "transport")):
            outcome = "verifier_infrastructure"
        elif (failure_kind in _COMPILE_INTERFACE_FAILURES
              or "compil" in failure_kind or "link" in failure_kind
              or "interface" in failure_kind):
            outcome = "compile_interface"
        else:
            outcome = "semantic"
        detail["capability_outcome"] = outcome
        counts[outcome] += 1
    if sum(counts.values()) != len(results.get("details", [])):
        raise RuntimeError("capability failure taxonomy lost an audit detail")
    results["capability_failure_taxonomy"] = counts
    if "raw_success_count" not in results:
        results["raw_success_count"] = results.get("success_count")
    if "raw_accuracy" not in results:
        results["raw_accuracy"] = results.get("accuracy")
    results["success_count"] = counts["pass"]
    total = len(results.get("details", []))
    results["accuracy"] = counts["pass"] / total if total else 0.0
    return counts


def attach_declared_interface_taxonomy(results):
    """Record envelope, symbol, prototype, and no-rescue outcomes separately."""
    details = results.get("details")
    if not isinstance(details, list) or any(
            not isinstance(detail, dict) for detail in details):
        raise RuntimeError("declared-interface taxonomy requires audit details")
    counts = {
        "valid_envelope": 0,
        "invalid_envelope": 0,
        "declared_symbol_adheres": 0,
        "declared_symbol_mismatch": 0,
        "prototype_adheres": 0,
        "prototype_mismatch": 0,
        "forbidden_later_code_extraction": 0,
    }
    for detail in details:
        envelope = detail.get("reasoning_envelope")
        valid_envelope = (
            isinstance(envelope, dict)
            and envelope.get("present") is True
            and envelope.get("valid") is True
            and envelope.get("closed") is True
            and envelope.get("status") == "valid"
        )
        counts[
            "valid_envelope" if valid_envelope else "invalid_envelope"] += 1
        declared = detail.get("declared_interface")
        symbol = (
            isinstance(declared, dict)
            and declared.get("declared_symbol_adheres") is True
        )
        prototype = (
            isinstance(declared, dict)
            and declared.get("prototype_adheres") is True
        )
        if prototype and not symbol:
            raise RuntimeError(
                "prototype adherence cannot pass without declared-symbol adherence")
        counts[
            "declared_symbol_adheres" if symbol
            else "declared_symbol_mismatch"] += 1
        counts[
            "prototype_adheres" if prototype else "prototype_mismatch"] += 1
        extraction = detail.get("answer_extraction")
        if (
            isinstance(extraction, dict)
            and extraction.get("later_code_extraction") is True
        ):
            counts["forbidden_later_code_extraction"] += 1
    total = len(details)
    if (
        counts["valid_envelope"] + counts["invalid_envelope"] != total
        or counts["declared_symbol_adheres"]
        + counts["declared_symbol_mismatch"] != total
        or counts["prototype_adheres"] + counts["prototype_mismatch"] != total
    ):
        raise RuntimeError("declared-interface taxonomy lost an audit detail")
    results["declared_interface_taxonomy"] = counts
    return counts


def bind_capability_case_identities(results, rows, label):
    """Join every ordered audit result to exactly one manifest-bound case."""
    details = results.get("details")
    if not isinstance(details, list):
        raise RuntimeError(f"{label} capability results lack a detail array")
    if len(details) != len(rows) or results.get("total") != len(rows):
        raise RuntimeError(
            f"{label} capability results do not cover the complete bound holdout")
    identities = []
    for index, (detail, row) in enumerate(zip(details, rows)):
        if not isinstance(detail, dict) or not isinstance(row, Mapping):
            raise RuntimeError(f"{label} capability row {index} is malformed")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise RuntimeError(f"{label} bound row {index} lacks a case identity")
        existing = detail.get("case_id")
        if existing is not None and existing != case_id:
            raise RuntimeError(
                f"{label} capability result {index} case identity mismatch")
        detail["case_id"] = case_id
        identities.append(case_id)
    if len(set(identities)) != len(identities):
        raise RuntimeError(f"{label} bound case identities are not unique")
    results["complete_case_identity_join"] = True
    return results


def validate_capability_args(args):
    """Reject shortcuts or ambiguous combinations in bound evaluation modes."""
    capability = getattr(args, "capability_holdout_v2_manifest", None)
    external = getattr(args, "external_strict_c_benchmark_certificate", None)
    outcome = getattr(args, "external_strict_c_outcome_certificate", None)
    protected = getattr(
        args, "protected_strict_c_holdout_certificate", None)
    training = getattr(args, "external_training_corpus", None) or []
    if sum(value is not None for value in (
            capability, external, outcome, protected)) > 1:
        raise SystemExit(
            "bound capability, external benchmark, and external outcome modes "
            "are mutually exclusive")
    if training and not (external or outcome):
        raise SystemExit(
            "--external-training-corpus bindings require an external benchmark "
            "or external outcome")
    if (external or outcome) and not training:
        raise SystemExit(
            f"{'external outcome' if outcome else 'external benchmark'} mode "
            "requires --external-training-corpus")
    governed = getattr(args, "reasoning_exit_interface_contract", False)
    if governed and not (external or outcome or protected):
        raise SystemExit(
            "--reasoning-exit-interface-contract requires an external or "
            "protected Strict-C packet")
    if governed and getattr(args, "pass_at_k_samples", None) is not None:
        raise SystemExit(
            "reasoning-exit evaluation requires the precommitted greedy result")
    if external or outcome:
        if (args.limit is not None or args.n_per_bucket is not None
                or args.stratified):
            raise SystemExit(
                f"{'external outcome' if outcome else 'external benchmark'} mode "
                "requires the complete external packet")
        if args.unsafe_host_verifier:
            raise SystemExit(
                f"{'external outcome' if outcome else 'external benchmark'} mode "
                "requires the approved strict-C sandbox")
        if outcome and getattr(args, "pass_at_k_samples", None) is not None:
            raise SystemExit(
                "external outcome mode requires the precommitted greedy result; "
                "sampled pass@k is not an outcome substitute")
        return
    if protected:
        if (args.limit is not None or args.n_per_bucket is not None
                or args.stratified):
            raise SystemExit(
                "protected holdout mode requires the complete 100-row lane")
        if args.unsafe_host_verifier:
            raise SystemExit(
                "protected holdout mode requires the approved strict-C sandbox")
        if getattr(args, "pass_at_k_samples", None) is not None:
            raise SystemExit(
                "protected holdout mode requires the precommitted greedy result")
        return
    if not capability:
        return
    if args.limit is not None or args.n_per_bucket is not None:
        raise SystemExit(
            "capability mode requires the complete bound holdout; prefix and "
            "per-bucket subsampling are diagnostic only")
    if args.unsafe_host_verifier:
        raise SystemExit(
            "capability mode requires the approved strict-C sandbox; "
            "host verification grants no capability authority")


def bind_expected_interfaces(rows, *, label):
    """Attach one exact target signature derived from each admitted reference."""
    detached = copy.deepcopy(rows)
    case_ids = set()
    for index, row in enumerate(detached):
        if not isinstance(row, dict):
            raise RuntimeError(f"{label} row {index} is malformed")
        case_id = row.get("case_id")
        quad = row.get("quadruplet")
        code = quad.get("code") if isinstance(quad, dict) else None
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in case_ids
            or not isinstance(code, str)
            or not code.strip()
        ):
            raise RuntimeError(f"{label} row {index} lacks a unique reference")
        signatures = extract_signatures(code)
        if not signatures:
            raise RuntimeError(f"{label} row {case_id} has no declared interface")
        prototype = signatures[-1] + ";"
        function = ModelAuditor._signature_function_name(signatures[-1])
        if function is None:
            raise RuntimeError(f"{label} row {case_id} target symbol is ambiguous")
        existing_function = row.get("function")
        existing_prototype = row.get("prototype")
        if existing_function is not None and existing_function != function:
            raise RuntimeError(f"{label} row {case_id} target symbol drifted")
        if (
            existing_prototype is not None
            and (
                not isinstance(existing_prototype, str)
                or ModelAuditor._canonical_prototype(existing_prototype)
                != ModelAuditor._canonical_prototype(prototype)
            )
        ):
            raise RuntimeError(f"{label} row {case_id} target prototype drifted")
        row["function"] = function
        row["prototype"] = prototype
        case_ids.add(case_id)
    return detached


def load_capability_benchmark(manifest_path):
    """Detach validated rows plus immutable authority metadata for evaluation."""
    with load_holdout_v2(manifest_path) as bundle:
        rows = bind_expected_interfaces(
            [dict(row) for row in bundle.strict_c_rows],
            label="capability holdout",
        )
        return rows, {
            "schema_version": 2,
            "kind": "capability_holdout_v2",
            "manifest_path": os.path.abspath(manifest_path),
            "manifest_sha256": bundle.manifest_sha256,
            "strict_c_rows": len(bundle.strict_c_rows),
            "english_rows": len(bundle.english_rows),
            "english_judge_authority": bundle.english_judge_authority,
            "english_judge_descriptor": dict(
                bundle.english_judge_descriptor),
            "strict_c_family_counts": dict(bundle.strict_c_family_counts),
            "mutation_catalog": list(bundle.mutation_catalog),
            "complete_holdout": True,
            "sandbox_required": True,
        }


def load_external_benchmark(
        certificate_path, training_corpora, *, repo_root=None):
    """Detach v1 after joining its supplied copy to the canonical replay."""
    root = (
        Path(_GEM_DIR).parent
        if repo_root is None
        else Path(repo_root).expanduser().resolve(strict=True)
    )
    with snapshot_regular_file(
            certificate_path, label="external v1 certificate") as snapshot:
        with snapshot.open_binary() as handle:
            payload = handle.read(EXTERNAL_CERTIFICATE_BYTE_LENGTH + 1)
        if (
            len(payload) != EXTERNAL_CERTIFICATE_BYTE_LENGTH
            or snapshot.sha256 != EXTERNAL_CERTIFICATE_SHA256
        ):
            raise RuntimeError(
                "external v1 certificate differs from the canonical byte pin")
        rows, evidence = load_external_strict_c_benchmark(
            root / EXTERNAL_CERTIFICATE_RELATIVE_PATH,
            training_corpora,
            repo_root=root,
        )
        snapshot.assert_unchanged()
    detached_rows = bind_expected_interfaces(
        rows, label="external benchmark")
    descriptor = copy.deepcopy(evidence)
    if (descriptor.get("promotion_authority") is not False
            or descriptor.get("complete_packet") is not True):
        raise RuntimeError(
            "external benchmark loader returned an authoritative or partial packet")
    descriptor.update({
        "operator_certificate_path": os.path.abspath(certificate_path),
        "operator_certificate_sha256": snapshot.sha256,
        "operator_certificate_byte_length": len(payload),
    })
    return detached_rows, descriptor


def load_external_outcome(
        certificate_path, training_corpora, *, repo_root=None):
    """Detach the sealed outcome packet and bind the supplied certificate copy."""
    root = (
        Path(_GEM_DIR).parent
        if repo_root is None
        else Path(repo_root).expanduser().resolve(strict=True)
    )
    with snapshot_regular_file(
            certificate_path, label="sealed external outcome certificate") as snapshot:
        with snapshot.open_binary() as handle:
            payload = handle.read(OUTCOME_CERTIFICATE_BYTE_LENGTH + 1)
        if (
            len(payload) != OUTCOME_CERTIFICATE_BYTE_LENGTH
            or snapshot.sha256 != OUTCOME_CERTIFICATE_SHA256
        ):
            raise RuntimeError(
                "external outcome certificate differs from the sealed byte pin")
        rows, evidence = load_external_strict_c_outcome_packet(
            training_corpora, repo_root=root)
        snapshot.assert_unchanged()

    detached_rows = bind_expected_interfaces(
        rows, label="external outcome")
    replay = copy.deepcopy(evidence)
    if len(detached_rows) != 16 or any(
            not isinstance(row, dict)
            or not isinstance(row.get("case_id"), str)
            or not isinstance(row.get("function"), str)
            or not isinstance(row.get("prototype"), str)
            for row in detached_rows):
        raise RuntimeError(
            "external outcome loader did not return every bound interface")
    return detached_rows, {
        "schema_version": 1,
        "kind": "external_strict_c_outcome_certificate",
        "packet_id": "humaneval-strict-c-outcome-v2",
        "certificate_path": os.path.abspath(certificate_path),
        "certificate_sha256": snapshot.sha256,
        "certificate_byte_length": len(payload),
        "case_count": len(detached_rows),
        "complete_packet": True,
        "sealed_before_treatment": True,
        "selected_before_treatment": True,
        "disjoint_from_external_v1": True,
        "disjoint_from_training": True,
        "model_visible_fields": ["instruction"],
        "diagnostic_only": True,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "sandbox_required": True,
        "release_replay": replay,
    }


def load_protected_strict_c_holdout(certificate_path):
    """Load the exact 100-row hard non-regression lane from a pinned copy."""
    with snapshot_regular_file(
            certificate_path, label="protected Strict-C holdout certificate") as snapshot:
        if snapshot.sha256 != PINNED_HOLDOUT_CERTIFICATE_SHA256:
            raise RuntimeError(
                "protected holdout certificate differs from the pinned bytes")
        with snapshot.open_binary() as handle:
            certificate_byte_length = len(handle.read())
        rows, catalog = load_canonical_strict_c_holdout_rows()
        snapshot.assert_unchanged()
    detached_rows = bind_expected_interfaces(
        rows, label="protected Strict-C holdout")
    return detached_rows, {
        "schema_version": 1,
        "kind": "protected_strict_c_holdout",
        "certificate_path": os.path.abspath(certificate_path),
        "certificate_sha256": snapshot.sha256,
        "certificate_byte_length": certificate_byte_length,
        "dataset_sha256": PINNED_HOLDOUT_DATASET_SHA256,
        "case_count": len(detached_rows),
        "complete_holdout": True,
        "hard_nonregression": True,
        "diagnostic_only": True,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "sandbox_required": True,
        "catalog_rows": catalog.row_count,
    }


def _capture_capability_source_observation():
    """Collect one Git and untracked-content observation for convergence."""
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
        text=True, timeout=10).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        check=True, capture_output=True, timeout=30).stdout
    tracked_diff = subprocess.run(
        ["git", "diff", "--binary", "--no-ext-diff", "HEAD", "--"],
        check=True, capture_output=True, timeout=30).stdout
    untracked_output = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        check=True, capture_output=True, timeout=30).stdout
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise RuntimeError("capability mode resolved an invalid git revision")
    untracked = []
    for raw_path in sorted(filter(None, untracked_output.split(b"\0"))):
        path_text = os.fsdecode(raw_path)
        path = Path(path_text)
        kind, byte_length, digest = _hash_untracked_source_path(path)
        untracked.append({
            "path": path_text,
            "kind": kind,
            "byte_length": byte_length,
            "sha256": digest,
        })
    return revision, status, tracked_diff, untracked_output, untracked


def capture_capability_source_state():
    """Capture one converged promotion-relevant Git state boundary."""
    try:
        first = _capture_capability_source_observation()
        second = _capture_capability_source_observation()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"capability mode cannot bind repository source state: {exc}") from exc
    if first != second:
        raise SystemExit(
            "capability mode source state did not converge during capture")
    revision, status, tracked_diff, _untracked_output, untracked = second
    source_state_descriptor = {
        "status_sha256": hashlib.sha256(status).hexdigest(),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "untracked": untracked,
    }
    return {
        "source_revision": revision,
        "source_dirty": bool(status),
        "source_state_sha256": hashlib.sha256(json.dumps(
            source_state_descriptor, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False).encode("utf-8")).hexdigest(),
    }


def _source_file_identity(file_stat):
    return (
        int(file_stat.st_dev),
        int(file_stat.st_ino),
        int(file_stat.st_mode),
        int(file_stat.st_size),
        int(file_stat.st_mtime_ns),
        int(file_stat.st_ctime_ns),
    )


def _hash_untracked_source_path(path):
    """Hash one untracked source in bounded memory and reject mutation."""
    before = os.lstat(path)
    identity = _source_file_identity(before)
    if path.is_symlink():
        payload = os.fsencode(os.readlink(path))
        after = os.lstat(path)
        if _source_file_identity(after) != identity:
            raise RuntimeError(f"untracked source changed while hashing: {path}")
        return "symlink", len(payload), hashlib.sha256(payload).hexdigest()
    if not path.is_file():
        raise RuntimeError(f"untracked source is not a regular file: {path}")
    digest = hashlib.sha256()
    byte_length = 0
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        descriptor_stat = os.fstat(descriptor)
        if _source_file_identity(descriptor_stat) != identity:
            raise RuntimeError(f"untracked source changed before hashing: {path}")
        with os.fdopen(os.dup(descriptor), "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                byte_length += len(chunk)
        after_descriptor = os.fstat(descriptor)
        after_path = os.lstat(path)
        if (_source_file_identity(after_descriptor) != identity
                or _source_file_identity(after_path) != identity):
            raise RuntimeError(f"untracked source changed while hashing: {path}")
    finally:
        os.close(descriptor)
    return "file", byte_length, digest.hexdigest()


_DOCKER_IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")


def bind_verifier_run_authority(
    verifier: Any,
    *,
    mode_label: str,
) -> dict[str, Any]:
    """Pin a bound evaluation to one local immutable GCC-13 image."""
    if getattr(verifier, "container_mode", None) is not True:
        raise SystemExit(f"{mode_label} requires the strict-C container sandbox")
    reference = getattr(verifier, "container_image", None)
    if not isinstance(reference, str) or not reference.strip():
        raise SystemExit(f"{mode_label} strict-C verifier has no container image")
    docker = shutil.which("docker")
    if docker is None:
        raise SystemExit(
            f"{mode_label} cannot bind the strict-C verifier because Docker "
            "is unavailable")
    try:
        inspected = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}}", reference],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"{mode_label} could not inspect strict-C verifier image "
            f"{reference!r}: {exc}") from exc
    image_id = inspected.stdout.strip()
    if inspected.returncode != 0 or _DOCKER_IMAGE_ID_RE.fullmatch(image_id) is None:
        detail = inspected.stderr.strip() or image_id or "no image ID"
        raise SystemExit(
            f"{mode_label} could not resolve strict-C verifier image "
            f"{reference!r} to an immutable local image: {detail}")
    try:
        compiler = subprocess.run(
            [
                docker,
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                image_id,
                "gcc",
                "-dumpfullversion",
                "-dumpversion",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(
            f"{mode_label} could not authenticate the strict-C GCC lane: "
            f"{exc}") from exc
    gcc_version = compiler.stdout.strip().splitlines()[0] \
        if compiler.stdout.strip() else ""
    version_match = re.fullmatch(r"([0-9]+)(?:\.[0-9]+)*", gcc_version)
    if compiler.returncode != 0 or version_match is None:
        detail = compiler.stderr.strip() or gcc_version or "no GCC version"
        raise SystemExit(
            f"{mode_label} could not authenticate the strict-C GCC lane: "
            f"{detail}")
    gcc_major = int(version_match.group(1))
    if gcc_major != 13:
        raise SystemExit(
            f"{mode_label} requires GCC 13, but image {image_id} reports "
            f"GCC {gcc_version}")

    # Every subsequent compile and execution uses the immutable content ID,
    # never the mutable tag that was inspected above.
    verifier.container_image = image_id
    return {
        "container_mode": True,
        "host_execution": False,
        "container_image_reference": reference,
        "container_image_id": image_id,
        "gcc_version": gcc_version,
        "gcc_major": gcc_major,
        "c_standard": "c11",
        "exec_timeout_seconds": verifier.exec_timeout,
        "docker_timeout_seconds": verifier.docker_timeout,
        "exec_cpus": verifier.exec_cpus,
        "exec_memory": verifier.exec_memory,
        "require_distinct_outputs": verifier.require_distinct_outputs,
    }


def _assert_verifier_run_authority_current(
    verifier: Any,
    verifier_authority: Mapping[str, Any],
    *,
    mode_label: str,
) -> None:
    """Refuse publication if the pinned verifier posture changed mid-run."""
    if not isinstance(verifier_authority, Mapping):
        raise SystemExit(f"{mode_label} lacks bound verifier authority")
    current = {
        "container_mode": getattr(verifier, "container_mode", None),
        "host_execution": not bool(getattr(verifier, "container_mode", None)),
        "container_image_id": getattr(verifier, "container_image", None),
        "exec_timeout_seconds": getattr(verifier, "exec_timeout", None),
        "docker_timeout_seconds": getattr(verifier, "docker_timeout", None),
        "exec_cpus": getattr(verifier, "exec_cpus", None),
        "exec_memory": getattr(verifier, "exec_memory", None),
        "require_distinct_outputs": getattr(
            verifier, "require_distinct_outputs", None),
    }
    for field, value in current.items():
        if verifier_authority.get(field) != value:
            raise SystemExit(
                f"{mode_label} strict-C verifier {field} changed during "
                "evaluation; refusing to publish")
    if (verifier_authority.get("gcc_major") != 13
            or verifier_authority.get("c_standard") != "c11"):
        raise SystemExit(f"{mode_label} has invalid strict-C verifier authority")


def capability_run_authority(
    trainer,
    args,
    initial_source_state=None,
    *,
    mode_label="capability mode",
    model_interface: Any = None,
    verifier: Any = None,
    verifier_authority: Optional[Mapping[str, Any]] = None,
    verification_workers: Optional[int] = None,
):
    """Bind model inputs, execution semantics, and stable run source state."""
    model_inputs = getattr(trainer, "evaluation_input_authority", None)
    if not isinstance(model_inputs, dict):
        raise SystemExit(
            f"{mode_label} requires snapshot-bound checkpoint authority")
    final_source_state = capture_capability_source_state()
    if initial_source_state is None:
        initial_source_state = final_source_state
    if not isinstance(initial_source_state, dict):
        raise SystemExit(f"{mode_label} initial source state is invalid")
    if initial_source_state != final_source_state:
        raise SystemExit(
            f"{mode_label} source state changed during evaluation; refusing "
            "to publish a report bound to different code")
    if model_interface is None or verifier is None:
        raise SystemExit(
            f"{mode_label} requires bound model and verifier execution semantics")
    if getattr(model_interface, "model", None) is not trainer.model:
        raise SystemExit(f"{mode_label} model interface is not bound to the loaded model")
    if getattr(model_interface, "greedy", None) is not True:
        raise SystemExit(f"{mode_label} primary decoding must be greedy")
    if (getattr(model_interface, "temperature", None) != 1.0
            or getattr(model_interface, "top_k", None) is not None):
        raise SystemExit(
            f"{mode_label} greedy decoding carries stochastic controls")
    if getattr(model_interface, "max_new_tokens", None) != args.max_new_tokens:
        raise SystemExit(f"{mode_label} generation budget changed during evaluation")
    model_seq_len = getattr(trainer.model, "seq_len", None)
    if (getattr(model_interface, "seq_len", None) != model_seq_len
            or model_seq_len is None):
        raise SystemExit(f"{mode_label} model context changed during evaluation")
    try:
        parameter = next(trainer.model.parameters())
    except (AttributeError, StopIteration) as exc:
        raise SystemExit(f"{mode_label} loaded model has no parameters") from exc
    model_device = str(parameter.device)
    if str(getattr(model_interface, "device", "")) != model_device:
        raise SystemExit(f"{mode_label} model device changed during evaluation")
    if not isinstance(verifier_authority, Mapping):
        raise SystemExit(f"{mode_label} lacks bound verifier authority")
    _assert_verifier_run_authority_current(
        verifier,
        verifier_authority,
        mode_label=mode_label,
    )
    if (isinstance(verification_workers, bool)
            or not isinstance(verification_workers, int)
            or verification_workers <= 0):
        raise SystemExit(f"{mode_label} has invalid verification worker count")
    verification = dict(verifier_authority)
    verification["audit_workers"] = verification_workers
    revision = final_source_state["source_revision"]
    dirty = final_source_state["source_dirty"]
    return {
        "model_inputs": dict(model_inputs),
        "source_revision": revision,
        "source_dirty": dirty,
        "source_state_sha256": final_source_state.get("source_state_sha256"),
        "source_state_stable": True,
        "promotion_eligible_source": not dirty,
        "generation": {
            "decoding": "greedy",
            "greedy": True,
            "temperature": None,
            "top_k": None,
            "max_new_tokens": args.max_new_tokens,
            "seq_len": model_seq_len,
            "reasoning_format": getattr(
                model_interface, "reasoning_format", None),
        },
        "verification": verification,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda_runtime": (
                str(torch.version.cuda) if torch.version.cuda else None),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "model_device": model_device,
            "parameter_dtype": str(parameter.dtype),
            "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms_enabled": (
                torch.are_deterministic_algorithms_enabled()),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()),
        },
    }


def publish_capability_json_exclusive(output_path, payload):
    """Durably publish capability evidence without replacing an existing path."""
    output = os.path.abspath(output_path)
    directory = os.path.dirname(output)
    os.makedirs(directory, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(
            f"refusing to overwrite existing capability report: {output}")
    descriptor, temporary = tempfile.mkstemp(
        prefix=".capability-eval-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite existing capability report: {output}") from exc
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return output


def make_verifier(unsafe_host_verifier=False):
    """Build the strict-C verifier for model outputs.

    Container mode remains the default for untrusted generated C. The host path is
    explicit because it compiles/runs generated code on the local machine; it is
    useful for bounded operator probes on hosts without Docker, not for broad
    production audit runs.
    """
    if unsafe_host_verifier:
        print("WARNING: --unsafe-host-verifier runs generated C on the host; "
              "use only for bounded local probes.")
    return VerificationEngine(container_mode=not unsafe_host_verifier)


def make_model_auditor(model_interface, verifier, *, governed_interface=False):
    """Create an auditor with the governed experiment's no-rescue policy."""
    if not isinstance(governed_interface, bool):
        raise TypeError("governed_interface must be a boolean")
    if not governed_interface:
        return ModelAuditor(model_interface, verifier)
    return ModelAuditor(
        model_interface,
        verifier,
        extract_later_code=False,
        enforce_declared_interface=True,
    )


_DEFAULT_PASS_AT_K_VALUES = (1, 10, 100)


def validate_pass_at_k_args(args):
    """Return normalized sampled-evaluation config, or ``None`` when disabled."""
    samples = args.pass_at_k_samples
    controls = (
        args.pass_at_k,
        args.sample_temperature,
        args.sample_top_k,
        args.sample_seed,
    )
    if samples is None:
        if any(value is not None for value in controls):
            raise SystemExit(
                "sampled decoding requires --pass-at-k-samples")
        return None
    if (isinstance(samples, bool) or not isinstance(samples, int)
            or samples < 2):
        raise SystemExit("--pass-at-k-samples must be an integer of at least 2")

    if args.pass_at_k is None:
        k_values = [value for value in _DEFAULT_PASS_AT_K_VALUES
                    if value <= samples]
    else:
        k_values = list(args.pass_at_k)
    if len(set(k_values)) != len(k_values):
        raise SystemExit("--pass-at-k values must be unique")
    for value in k_values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise SystemExit("--pass-at-k values must be positive integers")
        if value > samples:
            raise SystemExit(
                "--pass-at-k values cannot exceed --pass-at-k-samples")

    temperature = (0.8 if args.sample_temperature is None
                   else args.sample_temperature)
    if (isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))):
        raise SystemExit("--sample-temperature must be finite")
    if temperature <= 0:
        raise SystemExit("--sample-temperature must be positive")
    top_k = args.sample_top_k
    if (top_k is not None
            and (isinstance(top_k, bool) or not isinstance(top_k, int)
                 or top_k <= 0)):
        raise SystemExit("--sample-top-k must be a positive integer")
    seed = 0 if args.sample_seed is None else args.sample_seed
    if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise SystemExit("--sample-seed must be a non-negative integer")
    if seed >= 2 ** 63:
        raise SystemExit("--sample-seed must be below 2**63")
    return {
        "samples_per_case": samples,
        "k_values": k_values,
        "temperature": float(temperature),
        "top_k": top_k,
        "seed": seed,
    }


def validate_pass_at_k_tokenizer(config, tokenizer):
    """Reject top-k values the loaded tokenizer cannot represent."""
    if config is None or config["top_k"] is None:
        return
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if (isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
            or config["top_k"] > vocab_size):
        raise SystemExit(
            "--sample-top-k cannot exceed the loaded tokenizer vocabulary")


def run_supplemental_pass_at_k(
    trainer,
    tokenizer,
    verifier,
    benchmark_cases,
    args,
    config,
):
    """Run the separately seeded sampled audit and return its diagnostic report."""
    torch.manual_seed(config["seed"])
    sampled_interface = TrainedModelInterface(
        trainer.model,
        tokenizer,
        seq_len=getattr(trainer.model, "seq_len", args.seq_len),
        max_new_tokens=args.max_new_tokens,
        reasoning_format=getattr(trainer, "reasoning_format", None),
        greedy=False,
        temperature=config["temperature"],
        top_k=config["top_k"],
    )
    sampled_auditor = ModelAuditor(sampled_interface, verifier)
    expanded_cases = [
        case
        for case in benchmark_cases
        for _ in range(config["samples_per_case"])
    ]
    print(
        "Running supplemental sampled pass@k audit on "
        f"{len(benchmark_cases)} cases x {config['samples_per_case']} completions "
        "(diagnostic only)...")
    sampled_results = sampled_auditor.run_audit(expanded_cases)
    attach_sampled_truncation_diagnostics(
        sampled_results, sampled_interface.truncation_flags)
    device = sampled_interface.device
    sampling = {
        "seed": config["seed"],
        "temperature": config["temperature"],
        "top_k": config["top_k"],
        "max_new_tokens": args.max_new_tokens,
        "reasoning_format": getattr(
            sampled_interface, "reasoning_format",
            getattr(trainer, "reasoning_format", None)),
        "rng": "torch.manual_seed/default-device-generator",
        "replay_scope": "seeded diagnostic; cross-platform parity not attested",
        "torch_version": str(torch.__version__),
        "device_type": str(device.type),
        "device_index": device.index,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()),
    }
    return build_supplemental_pass_at_k_report(
        sampled_results,
        benchmark_cases,
        samples_per_case=config["samples_per_case"],
        k_values=config["k_values"],
        sampling=sampling,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Final model audit on the C holdout benchmark.")
    parser.add_argument("--checkpoint", default="gem_pipeline/checkpoints/think_v1/milestone1_weights.pt",
                        help="Checkpoint to audit.")
    parser.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json",
                        help="Tokenizer matching --checkpoint.")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None,
                        help="Model/evaluation context length matching the checkpoint chain.")
    parser.add_argument("--rope-theta", type=float, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    mla_group = parser.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    parser.set_defaults(use_mla=None)
    moe_group = parser.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    parser.set_defaults(use_moe=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--moe-top-k", type=int, default=None)
    parser.add_argument("--moe-aux-coef", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="Generation budget shared by <thought> reasoning + the code answer. "
                             "Raise it if answers are being truncated (see the 'truncated' report).")
    parser.add_argument(
        "--pass-at-k-samples",
        type=int,
        default=None,
        help=(
            "Opt in to a second, sampled diagnostic with this many completions "
            "per case; the primary greedy score remains unchanged."),
    )
    parser.add_argument(
        "--pass-at-k",
        type=int,
        nargs="+",
        default=None,
        help=(
            "k values for the sampled diagnostic. Defaults to the supported "
            "subset of 1, 10, and 100."),
    )
    parser.add_argument(
        "--sample-temperature",
        type=float,
        default=None,
        help="Sampled pass@k temperature (default: 0.8).",
    )
    parser.add_argument(
        "--sample-top-k",
        type=int,
        default=None,
        help="Optional vocabulary top-k bound for sampled pass@k decoding.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Torch RNG seed for sampled pass@k decoding (default: 0).",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional prefix sample cap for bounded local audit probes.")
    parser.add_argument(
        "--capability-holdout-v2-manifest",
        default=None,
        help=(
            "Run capability mode using the complete authenticated holdout-v2 "
            "manifest. Disallows --limit, --n-per-bucket, and host verification."
        ),
    )
    parser.add_argument(
        "--external-strict-c-benchmark-certificate",
        default=None,
        help=(
            "Run the complete source-bound external Strict-C diagnostic packet. "
            "Requires every --external-training-corpus binding and Docker."
        ),
    )
    parser.add_argument(
        "--external-strict-c-outcome-certificate",
        default=None,
        help=(
            "Run the complete pre-treatment sealed Strict-C outcome packet. "
            "Requires every --external-training-corpus binding and Docker."
        ),
    )
    parser.add_argument(
        "--protected-strict-c-holdout-certificate",
        default=None,
        help=(
            "Run the complete pinned 100-row Strict-C non-regression lane "
            "from its exact certificate copy."
        ),
    )
    parser.add_argument(
        "--reasoning-exit-interface-contract",
        action="store_true",
        help=(
            "Apply the D-20260818-05 no-later-extraction and exact declared-"
            "prototype policy to a bound external or protected packet."
        ),
    )
    parser.add_argument(
        "--external-training-corpus",
        action="append",
        default=None,
        help=(
            "Exact training corpus bound by the external certificate; repeat in "
            "certificate order."
        ),
    )
    parser.add_argument("--output", default="strict_c_pipeline/data/audit_results.json",
                        help="Where to write detailed audit JSON.")
    parser.add_argument("--unsafe-host-verifier", action="store_true",
                        help="Run generated C through the host verifier instead of Docker/container "
                             "mode. Unsafe for broad untrusted audits; intended for bounded local "
                             "operator probes on hosts without Docker.")
    # Per sp T02:49Z 16th-pass HIGH #1 (Phase 4 infrastructure PR 1):
    # opt-in stratified eval by difficulty bucket. Lead's PR 2 (two-arm A/B
    # harness) builds on this interface. Default-off keeps current global-
    # accuracy behavior byte-unchanged when not invoked.
    parser.add_argument("--stratified", action="store_true",
                        help="Phase 4 PR 1: stratify holdout into difficulty buckets + report "
                             "per-bucket accuracy (in addition to global). Requires difficulty-stamped "
                             "holdout samples; un-stamped go to bucket 0 (easiest).")
    parser.add_argument("--num-buckets", type=int, default=4,
                        help="Number of equal-width difficulty buckets [0,1]; default 4 matches "
                             "make_difficulty_groups in SFTGOLoss.")
    parser.add_argument("--n-per-bucket", type=int, default=None,
                        help="Optional per-bucket subsample cap (deterministic via --stratify-seed). "
                             "Defeats easy-bucket-skew (most samples cluster at low-difficulty); each "
                             "bucket contributes equal weight to the eval when set.")
    parser.add_argument("--stratify-seed", type=int, default=0,
                        help="Seed for deterministic per-bucket subsampling under --n-per-bucket.")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    validate_capability_args(args)
    pass_at_k_config = validate_pass_at_k_args(args)

    capability_authority = None
    capability_benchmark = None
    external_authority = None
    external_benchmark = None
    outcome_authority = None
    outcome_benchmark = None
    protected_authority = None
    protected_benchmark = None
    bound_source_state = None
    if args.capability_holdout_v2_manifest:
        bound_source_state = capture_capability_source_state()
        capability_benchmark, capability_authority = load_capability_benchmark(
            args.capability_holdout_v2_manifest)
    elif args.external_strict_c_benchmark_certificate:
        bound_source_state = capture_capability_source_state()
        external_benchmark, external_authority = load_external_benchmark(
            args.external_strict_c_benchmark_certificate,
            args.external_training_corpus,
        )
    elif args.external_strict_c_outcome_certificate:
        bound_source_state = capture_capability_source_state()
        outcome_benchmark, outcome_authority = load_external_outcome(
            args.external_strict_c_outcome_certificate,
            args.external_training_corpus,
        )
    elif args.protected_strict_c_holdout_certificate:
        bound_source_state = capture_capability_source_state()
        protected_benchmark, protected_authority = (
            load_protected_strict_c_holdout(
                args.protected_strict_c_holdout_certificate))

    print("Starting Final Model Audit...")

    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model weights not found at {checkpoint_path}")
        raise SystemExit(1)

    trainer, tokenizer = load_eval_model(
        checkpoint_path,
        args.tokenizer,
        d_model=args.d_model,
        num_heads=args.num_heads,
        n_layers=args.n_layers,
        n_kv_heads=args.n_kv_heads,
        seq_len=args.seq_len,
        rope_theta=args.rope_theta,
        d_ff=args.d_ff,
        use_mla=args.use_mla,
        use_moe=args.use_moe,
        num_experts=args.num_experts,
        moe_top_k=args.moe_top_k,
        moe_aux_coef=args.moe_aux_coef,
    )
    validate_pass_at_k_tokenizer(pass_at_k_config, tokenizer)

    model_interface = TrainedModelInterface(trainer.model, tokenizer,
                                            seq_len=getattr(
                                                trainer.model, "seq_len", args.seq_len),
                                            max_new_tokens=args.max_new_tokens,
                                            reasoning_format=getattr(
                                                trainer,
                                                "reasoning_format",
                                                None))
    verifier = make_verifier(args.unsafe_host_verifier)
    verifier_run_authority = None
    bound_evaluation = any(authority is not None for authority in (
        capability_authority, external_authority, outcome_authority,
        protected_authority))
    if bound_evaluation:
        verifier_run_authority = bind_verifier_run_authority(
            verifier,
            mode_label=(
                "capability mode"
                if capability_authority is not None
                else "external benchmark mode"
                if external_authority is not None
                else "external outcome mode"
                if outcome_authority is not None
                else "protected holdout mode"
            ),
        )
    governed_interface = bool(
        outcome_authority is not None
        or protected_authority is not None
        or args.reasoning_exit_interface_contract
    )
    auditor = make_model_auditor(
        model_interface,
        verifier,
        governed_interface=governed_interface,
    )

    if capability_benchmark is not None:
        benchmark_data = capability_benchmark
    elif external_benchmark is not None:
        benchmark_data = external_benchmark
    elif outcome_benchmark is not None:
        benchmark_data = outcome_benchmark
    elif protected_benchmark is not None:
        benchmark_data = protected_benchmark
    else:
        benchmark_path = "strict_c_pipeline/data/holdout_benchmark.json"
        if not os.path.exists(benchmark_path):
            print(f"Error: Benchmark dataset not found at {benchmark_path}")
            raise SystemExit(1)
        # Legacy benchmark remains diagnostic-only.
        benchmark_data = load_verified_dataset(benchmark_path)
        benchmark_data = limit_benchmark_data(benchmark_data, args.limit)

    # Per sp T02:49Z 16th-pass HIGH #1 PR 1: stratified eval by difficulty bucket
    # (Phase 4 infrastructure; opt-in via --stratified). Lead's PR 2 (two-arm A/B
    # harness) builds on this per-bucket interface.
    if args.stratified:
        buckets = stratified_sample(
            benchmark_data,
            n_per_bucket=args.n_per_bucket,
            num_buckets=args.num_buckets,
            seed=args.stratify_seed,
        )
        evaluated_benchmark_data = [
            sample
            for bucket in sorted(buckets)
            for sample in buckets[bucket]
        ]
        bucketed_results = {}
        for b in sorted(buckets.keys()):
            bucket_samples = buckets[b]
            count = len(bucket_samples)
            if count == 0:
                print(f"\n[stratified] Bucket {b} (difficulty [{b/args.num_buckets:.2f}, "
                      f"{(b+1)/args.num_buckets:.2f}]): 0 samples — skipping")
                bucketed_results[b] = {"total": 0, "success_count": 0}
                continue
            print(f"\n[stratified] Bucket {b} (difficulty [{b/args.num_buckets:.2f}, "
                  f"{(b+1)/args.num_buckets:.2f}]): running audit on {count} samples...")
            bucketed_results[b] = auditor.run_audit(bucket_samples)
        # Aggregate global results from buckets (matches the global-eval shape so
        # the rest of the report code still works). Per codex T11:15Z @c0b86af
        # MED: accuracy denominator is AUDITABLE samples (per ModelAuditor
        # contract — testbench-less samples are neither pass nor fail;
        # including them inflates/deflates accuracy depending on default
        # treatment). Sum auditable counts here so aggregated global mirrors
        # ModelAuditor.run_audit's auditable-denominator semantics.
        results = {
            "total": sum(r.get("total", 0) for r in bucketed_results.values()),
            "auditable": sum(r.get("auditable", r.get("total", 0))
                             for r in bucketed_results.values()),
            "success_count": sum(r.get("success_count", 0) for r in bucketed_results.values()),
            "details": [d for r in bucketed_results.values() for d in r.get("details", [])],
        }
        results["accuracy"] = ((results["success_count"] / results["auditable"])
                               if results["auditable"] else 0.0)
        # Add the per-bucket summary for the Phase 4 A/B report (Lead's PR 2 consumes this)
        results["per_bucket"] = per_bucket_summary(bucketed_results, num_buckets=args.num_buckets)
    else:
        evaluated_benchmark_data = benchmark_data
        print(f"Running audit on {len(benchmark_data)} samples...")
        results = auditor.run_audit(benchmark_data)

    # Attach the per-sample truncation diagnostic and summarize so a low
    # accuracy can be read as incapability vs budget-truncation (EVAL).
    flags = model_interface.truncation_flags
    if bound_evaluation:
        attach_capability_truncation_diagnostics(results, flags)
        bind_capability_case_identities(
            results, benchmark_data, "strict-C")
        if capability_authority is not None:
            results["capability_authority"] = capability_authority
        elif external_authority is not None:
            results["external_benchmark"] = external_authority
        elif outcome_authority is not None:
            results["external_outcome"] = outcome_authority
        else:
            results["protected_holdout"] = protected_authority
    else:
        attach_truncation_diagnostics(results, flags)

    if pass_at_k_config is not None:
        results["supplemental_pass_at_k"] = run_supplemental_pass_at_k(
            trainer,
            tokenizer,
            verifier,
            evaluated_benchmark_data,
            args,
            pass_at_k_config,
        )

    if capability_authority is not None:
        results["capability_run_authority"] = capability_run_authority(
            trainer,
            args,
            bound_source_state,
            model_interface=model_interface,
            verifier=verifier,
            verifier_authority=verifier_run_authority,
            verification_workers=auditor.verification_workers,
        )
        attach_capability_failure_taxonomy(results)
    elif any(authority is not None for authority in (
            external_authority, outcome_authority, protected_authority)):
        outcome_mode = outcome_authority is not None
        protected_mode = protected_authority is not None
        run_authority_key = (
            "external_outcome_run_authority"
            if outcome_mode
            else "protected_holdout_run_authority"
            if protected_mode
            else "external_benchmark_run_authority")
        results[run_authority_key] = capability_run_authority(
            trainer,
            args,
            bound_source_state,
            mode_label=(
                "external outcome mode"
                if outcome_mode
                else "protected holdout mode"
                if protected_mode
                else "external benchmark mode"),
            model_interface=model_interface,
            verifier=verifier,
            verifier_authority=verifier_run_authority,
            verification_workers=auditor.verification_workers,
        )
        results[run_authority_key].update({
            "benchmark_promotion_authority": False,
            "capability_authority": False,
            "promotion_authority": False,
            "causal_process_credit": False,
        })
        results[run_authority_key]["generation"].update({
            "extract_later_code": not governed_interface,
            "enforce_declared_interface": governed_interface,
        })
        taxonomy = attach_capability_failure_taxonomy(results)
        results.pop("capability_failure_taxonomy", None)
        taxonomy_key = (
            "external_outcome_failure_taxonomy"
            if outcome_mode
            else "protected_holdout_failure_taxonomy"
            if protected_mode
            else "external_failure_taxonomy")
        detail_key = (
            "sealed_outcome"
            if outcome_mode
            else "protected_outcome"
            if protected_mode
            else "external_outcome")
        results[taxonomy_key] = taxonomy
        for detail in results.get("details", []):
            detail[detail_key] = detail.pop("capability_outcome")
    if governed_interface:
        attach_declared_interface_taxonomy(results)
    truncated_total = results["truncated_count"]
    failures = [d for d in results.get("details", [])
                if d.get("auditable", True) and not d.get("success")]
    truncated_failures = results["truncated_failures"]

    print("\n--- Audit Results ---")
    print(f"Total Samples: {results['total']}")
    print(f"Successful Fixes: {results['success_count']}")
    print(f"Accuracy: {results['accuracy']:.2%}")
    # Per sp T02:49Z 16th-pass HIGH #1 PR 1: print per-bucket breakdown when
    # stratified mode is on. The hard-bucket accuracy is what Phase 4's
    # easy-bucket-do-no-harm + hard-bucket-improves measurement keys on.
    if args.stratified and "per_bucket" in results:
        print("\n--- Per-bucket Accuracy (stratified; denominator = AUDITABLE per ModelAuditor contract) ---")
        for bucket in results["per_bucket"]:
            r_lo, r_hi = bucket["difficulty_range"]
            auditable = bucket.get("auditable", bucket["count"])
            # success / auditable is the right rate per codex T11:15Z catch.
            # Surface "(N total, M auditable)" so the operator sees the skip
            # count without having to read the JSON output.
            extra = f" (of {bucket['count']} total)" if auditable != bucket["count"] else ""
            print(f"  Bucket {bucket['bucket_id']} [{r_lo:.2f}-{r_hi:.2f}]: "
                  f"{bucket['success_count']}/{auditable} = {bucket['accuracy']:.2%}{extra}"
                  + ("  (empty)" if bucket['count'] == 0 else ""))
    print(f"Truncated generations (hit token budget --max-new-tokens={args.max_new_tokens}, "
          f"no eos): {truncated_total}/{len(flags)}")
    if failures:
        print(f"Of {len(failures)} failures, {truncated_failures} were budget-truncated "
              f"({truncated_failures / len(failures):.0%}) -- raise --max-new-tokens to separate "
              f"truncation from genuine incapability")
    sampled_report = results.get("supplemental_pass_at_k")
    if isinstance(sampled_report, dict):
        print("\n--- Supplemental Sampled Pass@k (diagnostic only) ---")
        if sampled_report["metric_status"] == "complete":
            for k, value in sampled_report["aggregate_pass_at_k"].items():
                print(f"  pass@{k}: {value:.2%}")
        else:
            missing = len(sampled_report["withheld_case_indices"])
            print(
                "  aggregate withheld: incomplete evidence for "
                f"{missing}/{sampled_report['case_count']} cases")
    if capability_authority is not None:
        print("\n--- Capability Failure Taxonomy ---")
        for outcome, count in results["capability_failure_taxonomy"].items():
            print(f"  {outcome}: {count}")
        if results["capability_run_authority"]["source_dirty"]:
            print("  NOTE: source worktree is dirty; this run is diagnostic and "
                  "not promotion-eligible.")
    elif any(authority is not None for authority in (
            external_authority, outcome_authority, protected_authority)):
        taxonomy_key = (
            "external_outcome_failure_taxonomy"
            if outcome_authority is not None
            else "protected_holdout_failure_taxonomy"
            if protected_authority is not None
            else "external_failure_taxonomy")
        print("\n--- External Diagnostic Failure Taxonomy ---")
        for outcome, count in results[taxonomy_key].items():
            print(f"  {outcome}: {count}")
        print("  NOTE: external packet results are diagnostic-only and have no "
              "promotion authority.")

    # Save results
    results_path = args.output
    if bound_evaluation:
        results_path = publish_capability_json_exclusive(results_path, results)
    else:
        out_dir = os.path.dirname(results_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
    print(f"Detailed results saved to {results_path}")

if __name__ == "__main__":
    main()
