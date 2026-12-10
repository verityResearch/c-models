"""Strict schema-v2 contract for checkpoint-error harvest profiles."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping


PROFILE_CATEGORIES = frozenset({
    "compile_error", "sanitizer", "wrong_output",
})
TARGETABLE_CATEGORIES = ("sanitizer", "wrong_output")
ARCHITECTURE_FIELDS = frozenset({
    "d_model", "num_heads", "n_layers", "n_kv_heads", "seq_len",
    "rope_theta", "d_ff", "use_mla", "use_moe", "num_experts",
    "moe_top_k", "moe_aux_coef",
})
_HASH_FIELDS = (
    "checkpoint_sha256", "checkpoint_training_state_sha256",
    "tokenizer_sha256", "tokenizer_manifest_sha256",
    "dataset_sha256", "jsonl_sha256", "selected_case_sha256",
    "result_sha256",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative int")
    return value


def _positive_int(value: object, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be positive")
    return result


def validate_checkpoint_error_profile(
    document: object,
    *,
    source: str = "checkpoint-error profile",
) -> dict[str, Any]:
    """Validate complete harvester output and return a detached clean document."""
    if not isinstance(document, dict):
        raise ValueError(f"{source}: profile must be a JSON object")
    if document.get("schema_version") != 2:
        raise ValueError(f"{source}: schema_version must be 2")
    if document.get("generated_by") != \
            "gem_pipeline/harvest_checkpoint_errors.py":
        raise ValueError(f"{source}: generated_by is not the canonical harvester")

    histogram = document.get("histogram")
    if not isinstance(histogram, dict) or not histogram:
        raise ValueError(f"{source}: histogram must be a non-empty object")
    clean_histogram: dict[str, int] = {}
    for category, count in histogram.items():
        if category not in PROFILE_CATEGORIES:
            raise ValueError(f"{source}: unknown histogram category {category!r}")
        clean_histogram[str(category)] = _nonnegative_int(
            count, f"{source}: histogram[{category!r}]")

    provenance = document.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{source}: provenance must be an object")
    if (not isinstance(provenance.get("source_revision"), str)
            or not re.fullmatch(r"[0-9a-f]{40,64}",
                                provenance["source_revision"])):
        raise ValueError(f"{source}: provenance.source_revision must be a Git SHA")
    for field in _HASH_FIELDS:
        value = provenance.get(field)
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            raise ValueError(f"{source}: provenance.{field} must be lowercase SHA-256")
    for field in ("checkpoint", "tokenizer", "tokenizer_manifest", "dataset"):
        if not isinstance(provenance.get(field), str) or not provenance[field]:
            raise ValueError(f"{source}: provenance.{field} must be a non-empty path")
    dataset_rows = _positive_int(
        provenance.get("dataset_rows"), f"{source}: provenance.dataset_rows")
    if not isinstance(provenance.get("reasoning_format"), str) \
            or not provenance["reasoning_format"]:
        raise ValueError(f"{source}: provenance.reasoning_format must be non-empty")

    architecture = provenance.get("architecture")
    if not isinstance(architecture, dict) \
            or not ARCHITECTURE_FIELDS <= set(architecture):
        missing = sorted(ARCHITECTURE_FIELDS - set(architecture or {})) \
            if isinstance(architecture, dict) else sorted(ARCHITECTURE_FIELDS)
        raise ValueError(
            f"{source}: provenance.architecture is incomplete; missing {missing}")
    for field in (
        "d_model", "num_heads", "n_layers", "n_kv_heads", "seq_len", "d_ff",
    ):
        _positive_int(architecture.get(field), f"{source}: architecture.{field}")
    for field in ("num_experts", "moe_top_k"):
        _nonnegative_int(
            architecture.get(field), f"{source}: architecture.{field}")
    if (architecture["d_model"] % architecture["num_heads"] != 0
            or architecture["num_heads"] % architecture["n_kv_heads"] != 0):
        raise ValueError(f"{source}: architecture head geometry is incompatible")
    for field in ("rope_theta", "moe_aux_coef"):
        value = architecture.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (field == "rope_theta" and value == 0)):
            raise ValueError(
                f"{source}: architecture.{field} must be finite and valid")
    for field in ("use_mla", "use_moe"):
        if not isinstance(architecture.get(field), bool):
            raise ValueError(f"{source}: architecture.{field} must be bool")
    if architecture["use_moe"]:
        if (architecture["num_experts"] < 2
                or not 1 <= architecture["moe_top_k"]
                <= architecture["num_experts"]):
            raise ValueError(f"{source}: MoE architecture is incompatible")
    elif architecture["num_experts"] != 0:
        raise ValueError(f"{source}: dense architecture must have num_experts=0")

    sampling = provenance.get("sampling")
    if not isinstance(sampling, dict):
        raise ValueError(f"{source}: provenance.sampling must be an object")
    sample_count = _positive_int(
        sampling.get("sample_count"), f"{source}: sampling.sample_count")
    group_size = _positive_int(
        sampling.get("group_size"), f"{source}: sampling.group_size")
    if group_size < 2:
        raise ValueError(f"{source}: sampling.group_size must be at least 2")
    _positive_int(sampling.get("max_new_tokens"),
                  f"{source}: sampling.max_new_tokens")
    sampling_seed = _nonnegative_int(
        sampling.get("seed"), f"{source}: sampling.seed")
    if sampling_seed > 2**64 - 1:
        raise ValueError(f"{source}: sampling.seed exceeds torch seed range")
    _positive_int(sampling.get("top_k"), f"{source}: sampling.top_k")
    sampling_seq_len = _positive_int(
        sampling.get("seq_len"), f"{source}: sampling.seq_len")
    if sampling_seq_len != architecture["seq_len"]:
        raise ValueError(f"{source}: sampling/model seq_len mismatch")
    temperature = sampling.get("temperature")
    if (isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError(f"{source}: sampling.temperature must be finite and positive")
    if sampling.get("greedy") is not False:
        raise ValueError(f"{source}: sampling.greedy must be false")

    verifier = provenance.get("verifier")
    if not isinstance(verifier, dict):
        raise ValueError(f"{source}: provenance.verifier must be an object")
    for field in ("container_mode", "link", "require_distinct_outputs"):
        if verifier.get(field) is not True:
            raise ValueError(f"{source}: verifier.{field} must be true")
    image_id = verifier.get("container_image")
    if (not isinstance(image_id, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id)):
        raise ValueError(
            f"{source}: verifier.container_image must be an immutable image ID")
    for field in ("container_image_reference", "gcc_version"):
        if not isinstance(verifier.get(field), str) or not verifier[field]:
            raise ValueError(f"{source}: verifier.{field} must be non-empty")
    for field in ("exec_timeout", "docker_timeout"):
        _positive_int(verifier.get(field), f"{source}: verifier.{field}")
    for field in ("exec_cpus", "exec_memory"):
        if not isinstance(verifier.get(field), str) or not verifier[field]:
            raise ValueError(f"{source}: verifier.{field} must be non-empty")

    runtime = provenance.get("runtime")
    if not isinstance(runtime, dict) or runtime.get("deterministic_algorithms") is not True:
        raise ValueError(
            f"{source}: runtime must bind deterministic_algorithms=true")
    for field in ("python", "torch", "device"):
        if not isinstance(runtime.get(field), str) or not runtime[field]:
            raise ValueError(f"{source}: runtime.{field} must be non-empty")

    stats = provenance.get("stats")
    if not isinstance(stats, dict):
        raise ValueError(f"{source}: provenance.stats must be an object")
    cases = _positive_int(stats.get("cases"), f"{source}: stats.cases")
    rollouts = _positive_int(stats.get("rollouts"), f"{source}: stats.rollouts")
    classified = _nonnegative_int(
        stats.get("classified"), f"{source}: stats.classified")
    excluded = _nonnegative_int(stats.get("excluded"), f"{source}: stats.excluded")
    passed = _nonnegative_int(stats.get("passed"), f"{source}: stats.passed")
    raw_kinds = stats.get("raw_failure_kinds")
    if not isinstance(raw_kinds, dict) or any(
            not isinstance(kind, str) or not kind
            for kind in raw_kinds):
        raise ValueError(f"{source}: stats.raw_failure_kinds must be an object")
    raw_total = sum(
        _nonnegative_int(count, f"{source}: raw failure count")
        for count in raw_kinds.values())
    if cases != sample_count or sample_count > dataset_rows:
        raise ValueError(f"{source}: selected case counts are inconsistent")
    if rollouts != cases * group_size \
            or rollouts != classified + excluded + passed:
        raise ValueError(f"{source}: rollout accounting is inconsistent")
    if classified != sum(clean_histogram.values()):
        raise ValueError(f"{source}: histogram does not match classified count")
    if raw_total != classified + excluded:
        raise ValueError(f"{source}: raw failure kinds do not match failed rollouts")

    return {
        "schema_version": 2,
        "generated_by": document["generated_by"],
        "histogram": clean_histogram,
        "provenance": dict(provenance),
    }


def require_targetable_profile_signal(
    histogram: Mapping[str, object],
    *,
    min_targetable_total: int = 30,
    min_per_targeted_category: int = 5,
) -> dict[str, Any]:
    """Refuse an O1 run whose profile cannot drive current mutation operators."""
    min_total = _positive_int(
        min_targetable_total, "min_targetable_total")
    min_per_category = _positive_int(
        min_per_targeted_category, "min_per_targeted_category")
    targeted = {
        category: count
        for category in TARGETABLE_CATEGORIES
        if (isinstance((count := histogram.get(category, 0)), int)
            and not isinstance(count, bool) and count >= min_per_category)
    }
    targetable_total = sum(targeted.values())
    if targetable_total < min_total:
        raise RuntimeError(
            "checkpoint mutation A/B is uninterpretable: harvested profile has "
            f"only {targetable_total} targetable errors in "
            f"{list(TARGETABLE_CATEGORIES)} (< {min_total}).")
    return {
        "targeted_categories": targeted,
        "targetable_total": targetable_total,
        "min_targetable_total": min_total,
        "min_per_targeted_category": min_per_category,
    }
