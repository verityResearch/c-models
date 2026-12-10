"""A/B harness for checkpoint-error-weighted mutation data.

This Phase 4 harness compares two debugging datasets at a fixed size:

* baseline: uniform ``run_mutation`` output
* treatment: ``run_mutation`` output generated with a committed checkpoint-error
  profile via ``STRICT_C_MUTATION_ERROR_PROFILE``

The heavy steps are injectable for unit tests. The CLI wires the same
train/evaluate surfaces used by the existing Phase 4 A/B harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import stat
import sys
import tempfile
from contextlib import ExitStack
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    from .authority_json import strict_json_loads
except ImportError:  # Direct execution from the component directory.
    from authority_json import strict_json_loads
from phase4_ab_harness import ab_delta_report
from checkpoint_metadata import (
    load_checkpoint_consumer_bundle,
    snapshot_regular_file,
    training_state_path,
)
from continuation_inputs import reject_path_aliases
from train_tokenizer import validate_canonical_tokenizer_manifest

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.append(_SCRIPTS_DIR)
from checkpoint_error_profile import (  # noqa: E402
    PROFILE_CATEGORIES,
    require_targetable_profile_signal,
    validate_checkpoint_error_profile,
)
from source_revision import (  # noqa: E402
    recheck_source_revision,
    require_clean_source_revision,
)
from bound_verifier import make_bound_verifier  # noqa: E402


TARGETABLE_CATEGORIES = ("sanitizer", "wrong_output")
_MAX_TORCH_SEED = 2**64 - 1


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int in [0, 2**64-1], got {seed!r}")
    if not 0 <= seed <= _MAX_TORCH_SEED:
        raise ValueError(f"seed must be in [0, 2**64-1], got {seed!r}")


def _validate_training_seeds(seeds: object) -> List[int]:
    if not isinstance(seeds, list) or len(seeds) < 6:
        raise ValueError("O1 requires at least 6 training seeds")
    for seed in seeds:
        _validate_seed(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("O1 training seeds must be unique")
    return list(seeds)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _load_error_profile_bytes(raw: bytes, path: str) -> Dict[str, Any]:
    """Validate one exact immutable profile payload."""
    try:
        doc = strict_json_loads(raw, label=f"error profile {path!r}")
        clean = validate_checkpoint_error_profile(doc, source=path)
    except ValueError as exc:
        raise SystemExit(f"could not read error profile {path!r}: {exc}")
    return {
        "path": path,
        "histogram": clean["histogram"],
        "provenance": clean["provenance"],
    }


def load_error_profile(path: str) -> Dict[str, Any]:
    """Load one strict schema-v2 profile from a held regular-file snapshot."""
    with snapshot_regular_file(path, label="O1 error profile") as snapshot:
        with snapshot.open_binary() as handle:
            return _load_error_profile_bytes(handle.read(), path)


def check_profile_signal(
    error_profile: Dict[str, Any],
    *,
    min_targetable_total: int = 30,
    min_per_targeted_category: int = 5,
    targetable_categories: Sequence[str] = TARGETABLE_CATEGORIES,
) -> Dict[str, Any]:
    """Require enough harvested mass in categories mutation can actually target."""
    if tuple(targetable_categories) != TARGETABLE_CATEGORIES:
        raise ValueError(
            "targetable_categories is fixed by the current mutation operators")
    return require_targetable_profile_signal(
        error_profile,
        min_targetable_total=min_targetable_total,
        min_per_targeted_category=min_per_targeted_category,
    )


def _bucket_map(per_bucket: Iterable[Dict[str, Any]], arm: str) -> Dict[int, Dict[str, Any]]:
    mapped = {}
    for bucket in per_bucket:
        bid = bucket.get("bucket_id")
        if isinstance(bid, bool) or not isinstance(bid, int):
            raise ValueError(f"{arm} bucket has invalid bucket_id {bid!r}")
        if bid in mapped:
            raise ValueError(f"{arm} bucket {bid} appears more than once")
        mapped[bid] = bucket
    return mapped


def _auditable(bucket: Dict[str, Any]) -> int:
    val = bucket.get("auditable", bucket.get("count", 0))
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"bucket {bucket.get('bucket_id')!r} has invalid auditable count {val!r}")
    return val


def check_eval_signal(
    baseline_per_bucket: List[Dict[str, Any]],
    treatment_per_bucket: List[Dict[str, Any]],
    *,
    min_auditable_per_bucket: int = 20,
    min_nontruncated_per_bucket: int = 20,
) -> Dict[str, Any]:
    """Require enough eval samples in each compared bucket before trusting a verdict."""
    _validate_positive_int("min_auditable_per_bucket", min_auditable_per_bucket)
    _validate_positive_int(
        "min_nontruncated_per_bucket", min_nontruncated_per_bucket)
    baseline = _bucket_map(baseline_per_bucket, "baseline")
    treatment = _bucket_map(treatment_per_bucket, "treatment")
    if set(baseline) != set(treatment):
        raise RuntimeError(
            "checkpoint mutation A/B compared different eval buckets: "
            f"baseline={sorted(baseline)} treatment={sorted(treatment)}"
        )
    checked = []
    for bid in sorted(baseline):
        base_auditable = _auditable(baseline[bid])
        treat_auditable = _auditable(treatment[bid])
        base_truncated = baseline[bid].get("truncated_count", 0)
        treat_truncated = treatment[bid].get("truncated_count", 0)
        for arm, truncated, auditable in (
            ("baseline", base_truncated, base_auditable),
            ("treatment", treat_truncated, treat_auditable),
        ):
            if (isinstance(truncated, bool) or not isinstance(truncated, int)
                    or not 0 <= truncated <= auditable):
                raise ValueError(
                    f"bucket {bid} has invalid {arm} truncated_count={truncated}")
        if (base_auditable < min_auditable_per_bucket
                or treat_auditable < min_auditable_per_bucket):
            raise RuntimeError(
                f"checkpoint mutation A/B bucket {bid} has too little eval "
                f"signal: baseline auditable={base_auditable}, treatment "
                f"auditable={treat_auditable}, need >= "
                f"{min_auditable_per_bucket} in both arms."
            )
        if (base_auditable - base_truncated < min_nontruncated_per_bucket
                or treat_auditable - treat_truncated
                < min_nontruncated_per_bucket):
            raise RuntimeError(
                f"checkpoint mutation A/B bucket {bid} has too little "
                "non-truncated eval signal: "
                f"baseline={base_auditable - base_truncated}, "
                f"treatment={treat_auditable - treat_truncated}, need >= "
                f"{min_nontruncated_per_bucket} in both arms.")
        checked.append(bid)
    return {
        "checked_buckets": checked,
        "min_auditable_per_bucket": min_auditable_per_bucket,
        "min_nontruncated_per_bucket": min_nontruncated_per_bucket,
    }


def _dataset_count(dataset: Any) -> Optional[int]:
    if isinstance(dataset, int) and not isinstance(dataset, bool):
        return dataset
    if isinstance(dataset, list):
        return len(dataset)
    if isinstance(dataset, dict):
        for key in ("count", "size", "n_samples", "samples"):
            value = dataset.get(key)
            if key == "samples" and isinstance(value, list):
                return len(value)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _require_dataset_size(arm: str, dataset: Any, target_size: int) -> None:
    count = _dataset_count(dataset)
    if count != target_size:
        raise RuntimeError(
            "checkpoint mutation A/B requires a fixed dataset size: "
            f"{arm} produced {count!r}, expected {target_size}."
        )


def _require_paired_source_set(
    uniform_dataset: Any,
    weighted_dataset: Any,
    target_size: int,
) -> List[str]:
    if not isinstance(uniform_dataset, dict) or not isinstance(weighted_dataset, dict):
        raise RuntimeError(
            "checkpoint mutation A/B datasets must expose ordered source_sha256 provenance")
    uniform_sources = uniform_dataset.get("source_sha256")
    weighted_sources = weighted_dataset.get("source_sha256")
    if (not isinstance(uniform_sources, list)
            or not isinstance(weighted_sources, list)):
        raise RuntimeError(
            "checkpoint mutation A/B datasets are missing ordered source_sha256 provenance")
    if uniform_sources != weighted_sources:
        raise RuntimeError(
            "checkpoint mutation A/B arms have different ordered source sets")
    if len(uniform_sources) != target_size or len(set(uniform_sources)) != target_size:
        raise RuntimeError(
            "checkpoint mutation A/B ordered source set must contain exactly "
            f"{target_size} unique entries")
    return list(uniform_sources)


def run_checkpoint_mutation_ab(
    build_dataset_fn: Callable[..., Any],
    train_fn: Callable[..., Any],
    eval_fn: Callable[[Any], List[Dict[str, Any]]],
    *,
    error_profile: Dict[str, Any],
    profile_path: str,
    target_size: int,
    seed: int = 0,
    min_targetable_total: int = 30,
    min_per_targeted_category: int = 5,
    min_eval_auditable_per_bucket: int = 20,
    min_eval_nontruncated_per_bucket: int = 20,
    easy_regression_tol: float = 0.01,
    hard_gain_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Run the paired uniform-vs-weighted mutation A/B orchestration."""
    _validate_positive_int("target_size", target_size)
    _validate_seed(seed)
    profile_signal = check_profile_signal(
        error_profile,
        min_targetable_total=min_targetable_total,
        min_per_targeted_category=min_per_targeted_category,
    )
    uniform_dataset = build_dataset_fn(
        "uniform", target_size=target_size, seed=seed, profile_path=None)
    weighted_dataset = build_dataset_fn(
        "weighted", target_size=target_size, seed=seed,
        profile_path=profile_path)
    _require_dataset_size("uniform", uniform_dataset, target_size)
    _require_dataset_size("weighted", weighted_dataset, target_size)
    paired_sources = _require_paired_source_set(
        uniform_dataset, weighted_dataset, target_size)

    uniform_ckpt = train_fn(uniform_dataset, seed=seed)
    weighted_ckpt = train_fn(weighted_dataset, seed=seed)
    baseline = eval_fn(uniform_ckpt)
    treatment = eval_fn(weighted_ckpt)
    eval_signal = check_eval_signal(
        baseline, treatment,
        min_auditable_per_bucket=min_eval_auditable_per_bucket,
        min_nontruncated_per_bucket=min_eval_nontruncated_per_bucket)
    report = ab_delta_report(
        baseline, treatment,
        easy_regression_tol=easy_regression_tol,
        hard_gain_threshold=hard_gain_threshold,
    )
    report["baseline"] = baseline
    report["treatment"] = treatment
    report["profile_signal"] = profile_signal
    report["eval_signal"] = eval_signal
    report["paired_source_sha256"] = paired_sources
    resolved_hard_gain = (hard_gain_threshold if hard_gain_threshold is not None
                          else easy_regression_tol)
    report["config"] = {
        "profile_path": profile_path,
        "target_size": target_size,
        "seed": seed,
        "min_targetable_total": min_targetable_total,
        "min_per_targeted_category": min_per_targeted_category,
        "min_eval_auditable_per_bucket": min_eval_auditable_per_bucket,
        "min_eval_nontruncated_per_bucket": min_eval_nontruncated_per_bucket,
        "easy_regression_tol": easy_regression_tol,
        "hard_gain_threshold": resolved_hard_gain,
    }
    return report


def _import_symbol(module_name: str, symbol: str) -> Any:
    import importlib

    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"could not import {module_name!r}: {exc}") from exc
    try:
        return getattr(module, symbol)
    except AttributeError as exc:
        raise SystemExit(
            f"module {module_name!r} has no symbol {symbol!r}") from exc


def _count_dataset_file(path: str) -> int:
    load_verified_dataset = _import_symbol(
        "verified_dataset_io", "load_verified_dataset")
    return len(load_verified_dataset(path))


def _load_dataset_rows_bytes(
    raw: bytes, path: str,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    try:
        payload = strict_json_loads(
            raw, label=f"generated mutation dataset {path!r}")
    except ValueError as exc:
        raise RuntimeError(f"could not read generated mutation dataset {path!r}: {exc}") from exc
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        rows = payload["samples"]
    else:
        raise RuntimeError(
            f"generated mutation dataset {path!r} lacks the schema-v2 wrapper")
    if payload.get("schema_version") != 2:
        raise RuntimeError(
            f"generated mutation dataset {path!r} is not schema v2")
    if not all(isinstance(row, dict) for row in rows):
        raise RuntimeError(
            f"generated mutation dataset {path!r} contains non-object rows")
    return payload, rows


def _load_verified_holdout_bytes(
    raw: bytes, path: str,
) -> List[Dict[str, Any]]:
    """Decode one held verified holdout without parser ambiguity."""
    try:
        payload = strict_json_loads(
            raw, label=f"verified holdout {path!r}")
        unwrap_verified_payload = _import_symbol(
            "verified_dataset_io", "unwrap_verified_payload")
        rows = unwrap_verified_payload(payload, source=path)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"could not read verified holdout {path!r}: {exc}") from exc
    return rows


def _validated_arm_sources(
    rows: List[Dict[str, Any]], arm: str, *, expected_seed: int,
) -> tuple[List[str], List[str], List[str], List[str]]:
    sources = []
    oracle_sources = []
    codes = []
    categories = []
    for index, row in enumerate(rows):
        verification = row.get("verification")
        provenance = row.get("mutation_provenance")
        quad = row.get("quadruplet")
        if (not isinstance(verification, dict)
                or verification.get("success") is not True
                or verification.get("original_passes") is not True
                or verification.get("buggy_fails") is not True
                or verification.get("execution_attempted") is not True):
            raise RuntimeError(
                f"{arm} mutation row {index} lacks complete two-sided execution proof")
        if (not isinstance(provenance, dict)
                or provenance.get("arm") != arm):
            raise RuntimeError(
                f"{arm} mutation row {index} has wrong/missing arm provenance")
        if provenance.get("seed") != expected_seed:
            raise RuntimeError(
                f"{arm} mutation row {index} seed disagrees with manifest")
        source_sha = provenance.get("source_sha256")
        if (not isinstance(source_sha, str) or len(source_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in source_sha.lower())):
            raise RuntimeError(
                f"{arm} mutation row {index} has invalid source_sha256")
        oracle_sha = provenance.get("source_oracle_sha256")
        if (not isinstance(oracle_sha, str) or len(oracle_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in oracle_sha.lower())):
            raise RuntimeError(
                f"{arm} mutation row {index} has invalid source_oracle_sha256")
        category = provenance.get("mutation_category")
        if category not in PROFILE_CATEGORIES:
            raise RuntimeError(
                f"{arm} mutation row {index} has invalid mutation category")
        if not isinstance(quad, dict) or not isinstance(quad.get("code"), str):
            raise RuntimeError(f"{arm} mutation row {index} has no buggy code")
        if (not isinstance(quad.get("original_code"), str)
                or not isinstance(quad.get("testbench"), str)
                or _source_oracle_sha256(
                    quad["original_code"], quad["testbench"]) != oracle_sha):
            raise RuntimeError(
                f"{arm} mutation row {index} source oracle identity drifted")
        sources.append(source_sha)
        oracle_sources.append(oracle_sha)
        codes.append(quad["code"])
        categories.append(category)
    return sources, oracle_sources, codes, categories


def validate_generation_manifest(
    manifest_path: str,
    *,
    uniform_path: str,
    weighted_path: str,
    profile_path: str,
    target_size: int,
    min_category_interventions: int = 1,
    min_category_intervention_rate: float = 0.0,
    min_category_distribution_tv: float = 0.0,
    min_profile_distance_improvement: float = 0.0,
) -> Dict[str, Any]:
    """Bind both generated arms to one complete same-source production transaction."""
    _validate_positive_int("target_size", target_size)
    _validate_positive_int(
        "min_category_interventions", min_category_interventions)
    for name, value in (
        ("min_category_intervention_rate", min_category_intervention_rate),
        ("min_category_distribution_tv", min_category_distribution_tv),
        ("min_profile_distance_improvement", min_profile_distance_improvement),
    ):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"{name} must be finite in [0, 1]")
    reject_path_aliases((
        ("O1 generation manifest", manifest_path),
        ("O1 uniform dataset", uniform_path),
        ("O1 weighted dataset", weighted_path),
        ("O1 error profile", profile_path),
    ))
    with ExitStack() as stack:
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            manifest_path, label="O1 generation manifest"))
        uniform_snapshot = stack.enter_context(snapshot_regular_file(
            uniform_path, label="O1 uniform dataset"))
        weighted_snapshot = stack.enter_context(snapshot_regular_file(
            weighted_path, label="O1 weighted dataset"))
        profile_snapshot = stack.enter_context(snapshot_regular_file(
            profile_path, label="O1 error profile"))
        with manifest_snapshot.open_binary() as handle:
            manifest_raw = handle.read()
        with uniform_snapshot.open_binary() as handle:
            uniform_raw = handle.read()
        with weighted_snapshot.open_binary() as handle:
            weighted_raw = handle.read()
        with profile_snapshot.open_binary() as handle:
            profile_raw = handle.read()
        try:
            manifest = strict_json_loads(
                manifest_raw,
                label=f"checkpoint mutation generation manifest {manifest_path!r}",
            )
        except ValueError as exc:
            raise RuntimeError(
                f"could not parse checkpoint mutation generation manifest "
                f"{manifest_path!r}: {exc}") from exc
        if (not isinstance(manifest, dict)
                or manifest.get("schema_version") != 1
                or manifest.get("kind") != "checkpoint_mutation_ab_generation"
                or manifest.get("status") != "complete"):
            raise RuntimeError(
                "checkpoint mutation generation manifest is not complete schema v1")
        source_revision = manifest.get("source_revision")
        if (not isinstance(source_revision, str)
                or len(source_revision) not in (40, 64)
                or any(char not in "0123456789abcdef"
                       for char in source_revision)):
            raise RuntimeError(
                "checkpoint mutation generation manifest has invalid source revision")
        generation_runtime = manifest.get("runtime")
        expected_runtime_keys = {"python", "platform", "machine"}
        if (not isinstance(generation_runtime, dict)
                or set(generation_runtime) != expected_runtime_keys
                or any(not isinstance(generation_runtime.get(key), str)
                       or not generation_runtime[key]
                       for key in expected_runtime_keys)):
            raise RuntimeError(
                "checkpoint mutation generation manifest has invalid runtime identity")
        actual_hashes = {
            "uniform": uniform_snapshot.sha256,
            "weighted": weighted_snapshot.sha256,
            "profile": profile_snapshot.sha256,
        }
        for label, actual in actual_hashes.items():
            expected = manifest.get(f"{label}_sha256")
            if expected != actual:
                raise RuntimeError(
                    f"checkpoint mutation {label} SHA mismatch: "
                    f"expected {expected}, got {actual}")
        if manifest.get("target_size") != target_size:
            raise RuntimeError(
                "checkpoint mutation manifest target_size disagrees with the requested A/B")
        expected_paths = {
            "uniform_path": os.path.abspath(uniform_path),
            "weighted_path": os.path.abspath(weighted_path),
            "profile_path": os.path.abspath(profile_path),
        }
        path_drift = {
            field: (expected, manifest.get(field))
            for field, expected in expected_paths.items()
            if manifest.get(field) != expected
        }
        input_path = manifest.get("input_path")
        if path_drift or not isinstance(input_path, str) or not os.path.isabs(
                input_path):
            raise RuntimeError(
                "checkpoint mutation generation paths drifted: "
                f"{path_drift or {'input_path': input_path}}")
        try:
            profile_document = strict_json_loads(
                profile_raw,
                label=f"bound checkpoint-error profile {profile_path!r}",
            )
            clean_profile = validate_checkpoint_error_profile(
                profile_document, source=profile_path)
        except ValueError as exc:
            raise RuntimeError(f"invalid bound checkpoint-error profile: {exc}") from exc
        if manifest.get("profile_provenance") != clean_profile["provenance"]:
            raise RuntimeError(
                "checkpoint mutation manifest profile provenance drifted")
        if manifest.get("input_sha256") != clean_profile["provenance"]["dataset_sha256"]:
            raise RuntimeError(
                "checkpoint mutation source dataset is not the profile-bound dataset")
        uniform_payload, uniform_rows = _load_dataset_rows_bytes(
            uniform_raw, uniform_path)
        weighted_payload, weighted_rows = _load_dataset_rows_bytes(
            weighted_raw, weighted_path)
    if len(uniform_rows) != target_size or len(weighted_rows) != target_size:
        raise RuntimeError("checkpoint mutation generated arms do not match target_size")
    transaction_sha = manifest.get("generation_transaction_sha256")
    if (not isinstance(transaction_sha, str) or len(transaction_sha) != 64
            or uniform_payload.get("generation_transaction_sha256") != transaction_sha
            or weighted_payload.get("generation_transaction_sha256") != transaction_sha):
        raise RuntimeError(
            "checkpoint mutation transaction identity disagrees across manifest/arms")
    generation_seed_raw = manifest.get("seed")
    if isinstance(generation_seed_raw, bool) or not isinstance(
            generation_seed_raw, int):
        raise RuntimeError(
            "checkpoint mutation generation manifest has invalid seed")
    generation_seed = generation_seed_raw
    try:
        _validate_seed(generation_seed)
    except ValueError as exc:
        raise RuntimeError(
            "checkpoint mutation generation manifest has invalid seed") from exc
    uniform_sources, uniform_oracle_sources, uniform_codes, uniform_categories = \
        _validated_arm_sources(
        uniform_rows, "uniform", expected_seed=generation_seed)
    weighted_sources, weighted_oracle_sources, weighted_codes, weighted_categories = \
        _validated_arm_sources(
        weighted_rows, "weighted", expected_seed=generation_seed)
    manifest_sources = manifest.get("source_sha256")
    if (uniform_sources != weighted_sources or uniform_sources != manifest_sources):
        raise RuntimeError(
            "checkpoint mutation manifest/arms have different ordered source sets")
    if len(set(uniform_sources)) != target_size:
        raise RuntimeError("checkpoint mutation generation contains duplicate sources")
    manifest_oracle_sources = manifest.get("source_oracle_sha256")
    if (uniform_oracle_sources != weighted_oracle_sources
            or uniform_oracle_sources != manifest_oracle_sources
            or len(set(uniform_oracle_sources)) != target_size):
        raise RuntimeError(
            "checkpoint mutation manifest/arms have different oracle source sets")
    different = sum(
        uniform_code != weighted_code
        for uniform_code, weighted_code in zip(uniform_codes, weighted_codes)
    )
    if different <= 0 or manifest.get("different_mutations") != different:
        raise RuntimeError(
            "checkpoint mutation generation has no intervention or a drifted intervention count")
    if manifest.get("accepted_pairs") != target_size:
        raise RuntimeError("checkpoint mutation manifest has incomplete paired proof count")
    different_categories = sum(
        uniform != weighted
        for uniform, weighted in zip(uniform_categories, weighted_categories)
    )
    intervention_rate = different_categories / target_size
    arm_histograms = {}
    for arm, categories in (
        ("uniform", uniform_categories), ("weighted", weighted_categories),
    ):
        histogram: Dict[str, int] = {}
        for category in categories:
            histogram[category] = histogram.get(category, 0) + 1
        arm_histograms[arm] = dict(sorted(histogram.items()))
    category_tv = 0.5 * sum(
        abs(arm_histograms["uniform"].get(category, 0)
            - arm_histograms["weighted"].get(category, 0)) / target_size
        for category in PROFILE_CATEGORIES
    )
    if (manifest.get("different_categories") != different_categories
            or manifest.get("category_intervention_rate") != intervention_rate
            or manifest.get("category_distribution_tv") != category_tv
            or manifest.get("arm_category_histograms") != arm_histograms):
        raise RuntimeError(
            "checkpoint mutation manifest category intervention accounting drifted")
    if (different_categories < min_category_interventions
            or intervention_rate < min_category_intervention_rate
            or category_tv <= 0
            or category_tv < min_category_distribution_tv):
        raise RuntimeError(
            "checkpoint mutation realized treatment is too weak: "
            f"category_changes={different_categories}, rate={intervention_rate:.6f}, "
            f"distribution_tv={category_tv:.6f}")
    profile_counts = clean_profile["histogram"]
    profile_total = sum(
        profile_counts.get(category, 0) for category in TARGETABLE_CATEGORIES)
    profile_distribution = {
        category: profile_counts.get(category, 0) / profile_total
        if profile_total else 0.0
        for category in TARGETABLE_CATEGORIES
    }
    profile_distance = {}
    for arm in ("uniform", "weighted"):
        profile_distance[arm] = 0.5 * sum(abs(
            arm_histograms[arm].get(category, 0) / target_size
            - profile_distribution[category]
        ) for category in TARGETABLE_CATEGORIES)
    profile_improvement = (
        profile_distance["uniform"] - profile_distance["weighted"])
    if (manifest.get("profile_target_distribution") != profile_distribution
            or manifest.get("arm_profile_distance_tv") != profile_distance
            or manifest.get("profile_distance_improvement") != profile_improvement):
        raise RuntimeError(
            "checkpoint mutation profile-distance accounting drifted")
    if profile_improvement < min_profile_distance_improvement:
        raise RuntimeError(
            "checkpoint mutation treatment did not move toward the harvested "
            f"profile by {min_profile_distance_improvement}: "
            f"got {profile_improvement}")
    drops = manifest.get("drops")
    if (not isinstance(drops, dict)
            or any(not isinstance(key, str)
                   or isinstance(value, bool)
                   or not isinstance(value, int)
                   or value < 0
                   for key, value in drops.items())):
        raise RuntimeError(
            "checkpoint mutation generation drops accounting is invalid")
    transaction_provenance = {
        key: manifest.get(key)
        for key in (
            "input_path", "input_sha256", "profile_path", "profile_sha256",
            "profile_provenance", "source_revision", "runtime", "seed",
            "target_size",
        )
    }
    transaction_summary = {
        key: manifest.get(key)
        for key in (
            "source_sha256", "source_oracle_sha256", "accepted_pairs",
            "different_mutations", "different_categories",
            "category_intervention_rate", "category_distribution_tv",
            "arm_category_histograms", "profile_target_distribution",
            "arm_profile_distance_tv", "profile_distance_improvement", "drops",
        )
    }
    expected_transaction_sha256 = _canonical_sha256({
        "kind": "checkpoint_mutation_ab_generation",
        "provenance": transaction_provenance,
        "uniform_path": os.path.abspath(uniform_path),
        "weighted_path": os.path.abspath(weighted_path),
        "manifest_path": os.path.abspath(manifest_path),
        "summary": transaction_summary,
    })
    if transaction_sha != expected_transaction_sha256:
        raise RuntimeError(
            "checkpoint mutation generation transaction SHA is not reproducible")
    return {
        **manifest,
        "source_sha256": list(uniform_sources),
        "source_oracle_sha256": list(uniform_oracle_sources),
        "different_mutations": different,
        "different_categories": different_categories,
        "category_intervention_rate": intervention_rate,
        "category_distribution_tv": category_tv,
        "arm_category_histograms": arm_histograms,
        "profile_target_distribution": profile_distribution,
        "arm_profile_distance_tv": profile_distance,
        "profile_distance_improvement": profile_improvement,
        "_manifest_sha256": manifest_snapshot.sha256,
        "_uniform_bytes": bytes(uniform_raw),
        "_weighted_bytes": bytes(weighted_raw),
        "_profile_bytes": bytes(profile_raw),
        "_profile_document": clean_profile,
    }


def _write_private_bytes(path: str, payload: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)


def _publish_exact_bytes(path: str, payload: bytes, *, label: str) -> str:
    """No-clobber publish, while allowing exact crash-recovery remnants."""
    expected = hashlib.sha256(payload).hexdigest()
    if os.path.lexists(path):
        existing, actual = _snapshot_bytes(path, label)
        if actual != expected or existing != payload:
            raise FileExistsError(
                f"{label} exists with different bytes: {path}")
        return actual
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    descriptor, staged = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".stage", dir=parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(staged, path)
    finally:
        try:
            os.unlink(staged)
        except FileNotFoundError:
            pass
    return expected


def _jsonl_row_count(raw: bytes, source: str) -> int:
    count = 0
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = strict_json_loads(
                line, label=f"{source}:{line_number}")
        except ValueError as exc:
            raise RuntimeError(
                f"{source}:{line_number}: malformed JSONL: {exc}") from exc
        if not isinstance(value, dict):
            raise RuntimeError(f"{source}:{line_number}: row must be an object")
        count += 1
    if count == 0:
        raise RuntimeError(f"{source}: JSONL is empty")
    return count


def _derive_tokenizer_manifest(
    tokenizer_raw: bytes,
    tokenizer_sha256: str,
    base_manifest_raw: bytes,
    arm_jsonl: Mapping[str, tuple[str, bytes, str]],
) -> bytes:
    """Reuse exact checkpoint token IDs while binding both new arm corpora."""
    from tokenizer import ReasoningTokenizer

    tokenizer = ReasoningTokenizer.from_bytes(
        tokenizer_raw, source="O1 profile-bound tokenizer")
    base = validate_canonical_tokenizer_manifest(
        base_manifest_raw,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        source_label="O1 profile-bound tokenizer manifest",
    )
    sources = list(base["sources"])
    compatible_sources = list(base.get("compatible_sources", []))
    source_hashes = {
        source["sha256"] for source in (*sources, *compatible_sources)}
    source_paths = {
        source["path"] for source in (*sources, *compatible_sources)}
    for arm in ("uniform", "weighted"):
        path, raw, sha256 = arm_jsonl[arm]
        if sha256 in source_hashes:
            continue
        if path in source_paths:
            raise RuntimeError(
                f"O1 {arm} JSONL path collides with tokenizer provenance: {path}")
        compatible_sources.append({
            "path": path,
            "sha256": sha256,
            "row_count": _jsonl_row_count(raw, path),
        })
        source_hashes.add(sha256)
        source_paths.add(path)
    derived = {
        **base,
        "schema_version": 2,
        "sources": sources,
        "compatible_sources": compatible_sources,
    }
    payload = (json.dumps(
        derived, indent=2, sort_keys=True, ensure_ascii=False,
        allow_nan=False) + "\n").encode("utf-8")
    for arm in ("uniform", "weighted"):
        validate_canonical_tokenizer_manifest(
            payload,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            required_source_sha256=arm_jsonl[arm][2],
            source_label="O1 derived tokenizer manifest",
        )
    return payload


def _source_oracle_sha256(code: str, testbench: str) -> str:
    payload = json.dumps(
        {"code": code, "testbench": testbench},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _prepare_debugging_holdout(
    rows: object, source: str,
) -> tuple[List[Dict[str, Any]], List[str], str]:
    """Validate debugging rows and render the converter-equivalent repair prompt."""
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"{source}: holdout is empty")
    identities = []
    prepared = []
    membership = []
    for index, row in enumerate(rows):
        quad = row.get("quadruplet") if isinstance(row, dict) else None
        verification = row.get("verification") if isinstance(row, dict) else None
        if (not isinstance(quad, dict) or not isinstance(verification, dict)
                or verification.get("success") is not True
                or verification.get("original_passes") is not True
                or verification.get("buggy_fails") is not True
                or verification.get("execution_attempted") is not True
                or quad.get("is_buggy") is not True
                or not isinstance(quad.get("instruction"), str)
                or not isinstance(quad.get("code"), str) or not quad["code"].strip()
                or not isinstance(quad.get("original_code"), str)
                or not quad["original_code"].strip()
                or quad["code"] == quad["original_code"]
                or not isinstance(quad.get("testbench"), str)
                or not quad["testbench"].strip()):
            raise RuntimeError(
                f"{source}: holdout row {index} is not a verified debugging pair")
        difficulty = row.get("difficulty")
        scalar = difficulty.get("scalar") if isinstance(difficulty, dict) else difficulty
        if (isinstance(scalar, bool) or not isinstance(scalar, (int, float))
                or not math.isfinite(scalar) or not 0 <= scalar <= 1):
            raise RuntimeError(
                f"{source}: holdout row {index} lacks finite difficulty.scalar in [0,1]")
        source_identity = _source_oracle_sha256(
            quad["original_code"], quad["testbench"])
        evaluation_id = hashlib.sha256(json.dumps(
            {"index": index, "quadruplet": quad, "difficulty": difficulty},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest()
        prepared_quad = dict(quad)
        prepared_quad["instruction"] = (
            f"{quad['instruction']}\n\n```c\n{quad['code']}\n```")
        prepared_row = dict(row)
        prepared_row["quadruplet"] = prepared_quad
        prepared_row["o1_evaluation_id_sha256"] = evaluation_id
        prepared.append(prepared_row)
        identities.append(source_identity)
        membership.append({
            "evaluation_id_sha256": evaluation_id,
            "source_oracle_sha256": source_identity,
            "difficulty": float(scalar),
        })
    membership_digest = hashlib.sha256(json.dumps(
        membership, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    if len(set(identities)) != len(identities):
        raise RuntimeError(
            f"{source}: debugging holdout contains duplicate source identities")
    return prepared, identities, membership_digest


def _verify_debugging_holdout(
    rows: Sequence[Mapping[str, Any]], verifier: Any,
) -> str:
    """Re-prove every evaluation repair pair under the profile-bound oracle."""
    proofs = []
    for index, row in enumerate(rows):
        quad = row["quadruplet"]
        original = verifier.verify_c_code(
            quad["original_code"], quad["testbench"])
        buggy = verifier.verify_c_code(quad["code"], quad["testbench"])
        if (not isinstance(original, dict) or original.get("success") is not True
                or original.get("execution_attempted") is not True
                or not isinstance(buggy, dict) or buggy.get("success") is not False
                or buggy.get("failure_kind") != "testbench_rejection"
                or buggy.get("execution_attempted") is not True):
            raise RuntimeError(
                f"O1 debugging holdout row {index} failed fresh two-sided proof")
        proofs.append({
            "evaluation_id_sha256": row["o1_evaluation_id_sha256"],
            "original_sha256": hashlib.sha256(json.dumps(
                original, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode()).hexdigest(),
            "buggy_sha256": hashlib.sha256(json.dumps(
                buggy, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode()).hexdigest(),
        })
    return hashlib.sha256(json.dumps(
        proofs, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _require_disjoint_oracle_sources(
    training_sources: Iterable[str], holdout_sources: Iterable[str],
) -> None:
    overlap = set(training_sources) & set(holdout_sources)
    if overlap:
        raise RuntimeError(
            "checkpoint mutation holdout overlaps training sources: "
            f"{len(overlap)} oracle identities")


def _evaluation_outcome(
    detail: Mapping[str, Any],
    *,
    evaluation_id: str,
    bucket_id: int,
    seed: int,
    arm: str,
) -> Dict[str, Any]:
    verification = detail.get("verification")
    if not isinstance(verification, Mapping):
        verification = {}
    failure_kind = verification.get("failure_kind")
    if isinstance(failure_kind, str) and "infrastructure" in failure_kind:
        raise RuntimeError(
            "O1 evaluation encountered verifier infrastructure failure: "
            f"seed={seed}, arm={arm}, evaluation={evaluation_id}, "
            f"failure_kind={failure_kind}")
    return {
        "evaluation_id_sha256": evaluation_id,
        "bucket_id": bucket_id,
        "success": detail.get("success") is True,
        "auditable": detail.get("auditable", True) is True,
        "truncated": detail.get("truncated") is True,
        "failure_kind": failure_kind,
        "execution_attempted": verification.get("execution_attempted"),
    }


def _mcnemar_exact_pvalue(baseline_only: int, treatment_only: int) -> float:
    discordant = baseline_only + treatment_only
    if discordant == 0:
        return 1.0
    tail = min(baseline_only, treatment_only)
    probability = sum(
        math.comb(discordant, index) for index in range(tail + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a quantile of no values")
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _paired_statistical_inference(
    replicate_reports: Sequence[Mapping[str, Any]],
    outcomes: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    seeds: Sequence[int],
    *,
    min_paired_per_bucket: int,
    easy_regression_tol: float,
    hard_gain_threshold: float,
    bootstrap_samples: int = 5000,
    bootstrap_seed: int = 0,
) -> Dict[str, Any]:
    """Infer bucket-specific lift with a crossed training-seed/item design."""
    _validate_training_seeds(list(seeds))
    _validate_positive_int("min_paired_per_bucket", min_paired_per_bucket)
    _validate_positive_int("bootstrap_samples", bootstrap_samples)
    _validate_seed(bootstrap_seed)
    for name, value in (
        ("easy_regression_tol", easy_regression_tol),
        ("hard_gain_threshold", hard_gain_threshold),
    ):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be finite in [0,1], got {value!r}")

    seed_reports = {int(report["config"]["seed"]): report
                    for report in replicate_reports}
    if len(seed_reports) != len(replicate_reports) \
            or set(seed_reports) != set(seeds):
        raise RuntimeError("O1 replicate reports do not match requested seeds")

    paired_rows: Dict[int, Dict[str, Dict[str, Any]]] = {}
    bucket_ids_by_seed: Dict[int, Dict[int, set[str]]] = {}
    complete_outcomes = []
    evaluation_buckets: Dict[str, int] = {}
    for seed in seeds:
        baseline_rows = list(outcomes.get((seed, "uniform"), []))
        treatment_rows = list(outcomes.get((seed, "weighted"), []))
        baseline_ids = [str(row["evaluation_id_sha256"])
                        for row in baseline_rows]
        treatment_ids = [str(row["evaluation_id_sha256"])
                         for row in treatment_rows]
        if not baseline_ids or baseline_ids != treatment_ids \
                or len(set(baseline_ids)) != len(baseline_ids):
            raise RuntimeError(
                f"O1 seed {seed} has mismatched ordered evaluation outcomes")
        seed_pairs: Dict[str, Dict[str, Any]] = {}
        seed_buckets: Dict[int, set[str]] = {}
        for order_index, (evaluation_id, base, treat) in enumerate(zip(
                baseline_ids, baseline_rows, treatment_rows)):
            base_bucket = base.get("bucket_id")
            treat_bucket = treat.get("bucket_id")
            if (isinstance(base_bucket, bool) or not isinstance(base_bucket, int)
                    or treat_bucket != base_bucket):
                raise RuntimeError(
                    f"O1 seed {seed} evaluation {evaluation_id!r} has "
                    "mismatched or invalid bucket membership")
            prior_bucket = evaluation_buckets.setdefault(
                evaluation_id, base_bucket)
            if prior_bucket != base_bucket:
                raise RuntimeError(
                    f"O1 evaluation {evaluation_id!r} changes bucket across seeds")
            for arm, row in (("baseline", base), ("treatment", treat)):
                for field in ("success", "auditable", "truncated"):
                    if not isinstance(row.get(field), bool):
                        raise RuntimeError(
                            f"O1 {arm} outcome {evaluation_id!r} seed {seed} "
                            f"has invalid {field}")
                failure_kind = row.get("failure_kind")
                execution_attempted = row.get("execution_attempted")
                if failure_kind is not None and not isinstance(failure_kind, str):
                    raise RuntimeError(
                        f"O1 {arm} outcome {evaluation_id!r} seed {seed} "
                        "has invalid failure_kind")
                if (execution_attempted is not None
                        and not isinstance(execution_attempted, bool)):
                    raise RuntimeError(
                        f"O1 {arm} outcome {evaluation_id!r} seed {seed} "
                        "has invalid execution_attempted")
            pair = {
                "seed": seed,
                "order_index": order_index,
                "evaluation_id_sha256": evaluation_id,
                "bucket_id": base_bucket,
                "baseline_success": base["success"],
                "baseline_auditable": base["auditable"],
                "baseline_truncated": base["truncated"],
                "baseline_failure_kind": base.get("failure_kind"),
                "baseline_execution_attempted": base.get(
                    "execution_attempted"),
                "treatment_success": treat["success"],
                "treatment_auditable": treat["auditable"],
                "treatment_truncated": treat["truncated"],
                "treatment_failure_kind": treat.get("failure_kind"),
                "treatment_execution_attempted": treat.get(
                    "execution_attempted"),
            }
            seed_pairs[evaluation_id] = pair
            seed_buckets.setdefault(base_bucket, set()).add(evaluation_id)
            complete_outcomes.append(dict(pair))
        paired_rows[seed] = seed_pairs
        bucket_ids_by_seed[seed] = seed_buckets

    all_bucket_ids = sorted({
        bucket_id
        for seed_buckets in bucket_ids_by_seed.values()
        for bucket_id in seed_buckets
    })
    if not all_bucket_ids:
        raise RuntimeError("O1 has no evaluation buckets")

    rng = random.Random(bootstrap_seed)
    seed_list = list(seeds)
    bucket_inference = []
    for bucket_id in all_bucket_ids:
        ids_per_seed = [
            bucket_ids_by_seed[seed].get(bucket_id, set()) for seed in seeds
        ]
        union_ids = set().union(*ids_per_seed)
        common_ids = set.intersection(*ids_per_seed)
        not_auditable = {
            evaluation_id for evaluation_id in common_ids
            if any(not paired_rows[seed][evaluation_id][field]
                   for seed in seeds
                   for field in ("baseline_auditable", "treatment_auditable"))
        }
        truncated = {
            evaluation_id for evaluation_id in common_ids
            if any(paired_rows[seed][evaluation_id][field]
                   for seed in seeds
                   for field in ("baseline_truncated", "treatment_truncated"))
        }
        estimand_ids = sorted(common_ids - not_auditable - truncated)
        if len(estimand_ids) < min_paired_per_bucket:
            raise RuntimeError(
                f"O1 bucket {bucket_id} has only {len(estimand_ids)} common "
                "auditable non-truncated evaluation IDs across all seeds "
                f"(< {min_paired_per_bucket})")

        differences = {
            seed: {
                evaluation_id: (
                    int(paired_rows[seed][evaluation_id]["treatment_success"])
                    - int(paired_rows[seed][evaluation_id]["baseline_success"]))
                for evaluation_id in estimand_ids
            }
            for seed in seeds
        }
        per_seed = []
        seed_deltas = []
        for seed in seeds:
            values = list(differences[seed].values())
            baseline_only = sum(value < 0 for value in values)
            treatment_only = sum(value > 0 for value in values)
            delta = sum(values) / len(values)
            seed_deltas.append(delta)
            per_seed.append({
                "seed": seed,
                "paired_count": len(values),
                "observed_paired_accuracy_delta": delta,
                "mcnemar": {
                    "baseline_only": baseline_only,
                    "treatment_only": treatment_only,
                    "exact_two_sided_pvalue": _mcnemar_exact_pvalue(
                        baseline_only, treatment_only),
                },
            })

        bootstrap_deltas = []
        for _ in range(bootstrap_samples):
            sampled_seeds = [rng.choice(seed_list) for _ in seed_list]
            # One shared item resample preserves the crossed seed/item structure.
            sampled_ids = [rng.choice(estimand_ids) for _ in estimand_ids]
            sampled = [
                differences[seed][evaluation_id]
                for seed in sampled_seeds
                for evaluation_id in sampled_ids
            ]
            bootstrap_deltas.append(sum(sampled) / len(sampled))
        observed = sum(seed_deltas) / len(seed_deltas)
        negative_seeds = sum(delta < 0 for delta in seed_deltas)
        positive_seeds = sum(delta > 0 for delta in seed_deltas)
        bucket_inference.append({
            "bucket_id": bucket_id,
            "observed_paired_accuracy_delta": observed,
            "crossed_bootstrap_ci95": [
                _quantile(bootstrap_deltas, 0.025),
                _quantile(bootstrap_deltas, 0.975),
            ],
            "estimand_evaluation_ids": estimand_ids,
            "estimand_evaluation_ids_sha256": hashlib.sha256(json.dumps(
                estimand_ids, separators=(",", ":"),
                allow_nan=False).encode("utf-8")).hexdigest(),
            "estimand_paired_per_seed": len(estimand_ids),
            "exclusions": {
                "union_evaluation_ids": len(union_ids),
                "missing_from_one_or_more_seeds": len(union_ids - common_ids),
                "not_auditable_in_one_or_more_arms_or_seeds": len(not_auditable),
                "truncated_in_one_or_more_arms_or_seeds": len(truncated),
                "excluded_unique_total": len(union_ids) - len(estimand_ids),
            },
            "per_seed": per_seed,
            "seed_sign_test": {
                "negative": negative_seeds,
                "positive": positive_seeds,
                "ties": len(seed_deltas) - negative_seeds - positive_seeds,
                "exact_two_sided_pvalue": _mcnemar_exact_pvalue(
                    negative_seeds, positive_seeds),
            },
        })

    inference_by_bucket = {
        item["bucket_id"]: item for item in bucket_inference
    }
    easy_bucket_id = all_bucket_ids[0]
    hard_bucket_id = all_bucket_ids[-1]
    easy = inference_by_bucket[easy_bucket_id]
    hard = inference_by_bucket[hard_bucket_id]
    mean_hard_delta = sum(
        float(report["hard_bucket_delta"]) for report in replicate_reports
    ) / len(replicate_reports)
    no_easy_harm = all(
        bool(report["do_no_harm_pass"]) for report in replicate_reports)
    helps_gates = {
        "hard_ci_lower_above_gain_threshold": (
            hard["crossed_bootstrap_ci95"][0] > hard_gain_threshold),
        "hard_seed_sign_p_le_0_05": (
            hard["seed_sign_test"]["exact_two_sided_pvalue"] <= 0.05),
        "easy_ci_lower_within_regression_tolerance": (
            easy["crossed_bootstrap_ci95"][0] >= -easy_regression_tol),
        "all_replicates_no_easy_harm": no_easy_harm,
    }
    harms_gates = {
        "easy_ci_upper_below_regression_tolerance": (
            easy["crossed_bootstrap_ci95"][1] < -easy_regression_tol),
        "easy_seed_sign_p_le_0_05": (
            easy["seed_sign_test"]["exact_two_sided_pvalue"] <= 0.05),
        "hard_ci_upper_below_negative_gain_threshold": (
            hard["crossed_bootstrap_ci95"][1] < -hard_gain_threshold),
        "hard_seed_sign_p_le_0_05": (
            hard["seed_sign_test"]["exact_two_sided_pvalue"] <= 0.05),
    }
    if all(helps_gates.values()):
        verdict = "treatment_helps"
    elif ((harms_gates["easy_ci_upper_below_regression_tolerance"]
           and harms_gates["easy_seed_sign_p_le_0_05"])
          or (harms_gates["hard_ci_upper_below_negative_gain_threshold"]
              and harms_gates["hard_seed_sign_p_le_0_05"])):
        verdict = "treatment_harms"
    else:
        verdict = "inconclusive"
    complete_outcomes_sha256 = hashlib.sha256(json.dumps(
        complete_outcomes, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    return {
        "verdict": verdict,
        "training_seeds": list(seeds),
        "easy_bucket_id": easy_bucket_id,
        "hard_bucket_id": hard_bucket_id,
        "per_bucket": bucket_inference,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "mean_hard_bucket_delta": mean_hard_delta,
        "hard_gain_threshold": hard_gain_threshold,
        "easy_regression_tol": easy_regression_tol,
        "all_replicates_no_easy_harm": no_easy_harm,
        "claim_gates": {
            "treatment_helps": helps_gates,
            "treatment_harms": harms_gates,
        },
        "complete_ordered_outcomes": complete_outcomes,
        "complete_ordered_outcomes_sha256": complete_outcomes_sha256,
    }


def _preflight_output_paths(args: argparse.Namespace) -> Dict[str, Any]:
    arm_jsonl = {
        "uniform": f"{args.out_prefix}_uniform.jsonl",
        "weighted": f"{args.out_prefix}_weighted.jsonl",
    }
    checkpoints = {
        seed: {
            "uniform": f"{args.out_prefix}_seed{seed}_uniform.pt",
            "weighted": f"{args.out_prefix}_seed{seed}_weighted.pt",
        }
        for seed in args.seeds
    }
    tokenizer = f"{args.out_prefix}_tokenizer.json"
    run_intent = f"{args.out_prefix}.intent.json"
    run_manifest = f"{args.out_prefix}.run_manifest.json"
    outputs = [
        *arm_jsonl.values(), tokenizer, tokenizer + ".manifest.json",
        *(path for arms in checkpoints.values() for path in arms.values()),
        *(training_state_path(path)
          for arms in checkpoints.values() for path in arms.values()),
        run_intent, run_manifest,
    ]
    if args.report:
        outputs.append(args.report)
    inputs = [
        args.generation_manifest, args.uniform_dataset, args.weighted_dataset,
        args.profile, args.holdout, args.init_checkpoint,
        training_state_path(args.init_checkpoint), args.tokenizer,
        args.tokenizer + ".manifest.json",
    ]
    reject_path_aliases(tuple(
        [(f"O1 input {index}", path) for index, path in enumerate(inputs)]
        + [(f"O1 output {index}", path) for index, path in enumerate(outputs)]
    ))
    return {
        "arm_jsonl": arm_jsonl,
        "checkpoints": checkpoints,
        "tokenizer": tokenizer,
        "run_intent": run_intent,
        "run_manifest": run_manifest,
        "report": args.report,
    }


def _snapshot_bytes(path: str, label: str) -> tuple[bytes, str]:
    with snapshot_regular_file(path, label=label) as snapshot:
        with snapshot.open_binary() as handle:
            return handle.read(), snapshot.sha256


def _evaluation_runtime_identity() -> Dict[str, Any]:
    import platform
    import torch

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    requested_device = os.environ.get("C_MODELS_DEVICE")
    if requested_device:
        selected = torch.device(requested_device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "C_MODELS_DEVICE requests CUDA, but CUDA is unavailable")
        if selected.type == "mps" and not (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()):
            raise RuntimeError(
                "C_MODELS_DEVICE requests MPS, but MPS is unavailable")
    elif torch.cuda.is_available():
        selected = torch.device("cuda:0")
    elif (hasattr(torch.backends, "mps")
          and torch.backends.mps.is_available()):
        selected = torch.device("mps")
    else:
        selected = torch.device("cpu")
    if selected.type == "cuda":
        selected = torch.device("cuda", 0 if selected.index is None else selected.index)
    identity: Dict[str, Any] = {
        "python": platform.python_version(),
        "system": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available()
            else None),
        "mps_available": bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "requested_device": requested_device,
        "selected_device": str(selected),
    }
    if selected.type == "cuda":
        index = 0 if selected.index is None else selected.index
        identity["cuda_device"] = torch.cuda.get_device_name(index)
        identity["cuda_capability"] = list(
            torch.cuda.get_device_capability(index))
    return identity


def _audit_worker_count() -> int:
    raw = os.environ.get("STRICT_C_AUDIT_WORKERS", "4")
    try:
        workers = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            "STRICT_C_AUDIT_WORKERS must be a positive integer") from exc
    if workers <= 0:
        raise RuntimeError("STRICT_C_AUDIT_WORKERS must be a positive integer")
    return workers


def _recover_completed_arm(
    checkpoint_path: str,
    *,
    tokenizer_path: str,
    architecture: Mapping[str, Any],
    expected_run_config: Mapping[str, Any],
    recover_reserved_partial: bool = False,
) -> tuple[bytes, bytes, str, str] | None:
    """Load a complete exact prior arm or refuse a partial/drifted remnant."""
    state_path = training_state_path(checkpoint_path)
    checkpoint_exists = os.path.lexists(checkpoint_path)
    state_exists = os.path.lexists(state_path)
    if not checkpoint_exists and not state_exists:
        return None
    if checkpoint_exists != state_exists:
        if recover_reserved_partial and state_exists and not checkpoint_exists:
            state_info = os.lstat(state_path)
            if not stat.S_ISREG(state_info.st_mode):
                raise RuntimeError(
                    f"O1 partial state is not a direct regular file: {state_path}")
            os.unlink(state_path)
            return None
        raise RuntimeError(
            f"O1 arm recovery found a partial checkpoint pair: {checkpoint_path}")
    with load_checkpoint_consumer_bundle(
            checkpoint_path, tokenizer_path, dict(architecture)) as bundle:
        run_config = dict(bundle.snapshot.run_config or {})
        mismatches = {
            key: (expected, run_config.get(key))
            for key, expected in expected_run_config.items()
            if run_config.get(key) != expected
        }
        sidecar = bundle.snapshot.sidecar_payload
        if mismatches:
            raise RuntimeError(
                f"O1 arm recovery run_config mismatch: {mismatches}")
        if (not isinstance(sidecar, Mapping)
                or sidecar.get("completed_epochs") != expected_run_config["epochs"]):
            raise RuntimeError(
                f"O1 arm recovery checkpoint is not complete: {checkpoint_path}")
        with bundle.snapshot.open_checkpoint() as handle:
            checkpoint_raw = handle.read()
        state_raw, state_sha256 = _snapshot_bytes(
            state_path, "O1 recoverable training state")
        if state_sha256 != bundle.snapshot.sidecar_sha256:
            raise RuntimeError(
                "O1 recoverable training state changed after bundle validation")
        checkpoint_sha256 = bundle.snapshot.checkpoint_sha256
        if not isinstance(checkpoint_sha256, str):
            raise RuntimeError("O1 recovered checkpoint lost its SHA-256")
        return checkpoint_raw, state_raw, checkpoint_sha256, state_sha256


def _cli_train_eval(args: argparse.Namespace) -> Dict[str, Any]:
    from train_scaled import _load_c_converter, run as train_run
    from evaluate_model import (
        TrainedModelInterface,
        attach_truncation_diagnostics,
        load_eval_model,
    )
    from phase4_strat import stratified_sample, per_bucket_summary

    ModelAuditor = _import_symbol("src.audit.auditor", "ModelAuditor")
    VerificationEngine = _import_symbol(
        "src.verification.engine", "VerificationEngine")

    training_seeds = _validate_training_seeds(args.seeds)
    source_revision = require_clean_source_revision(
        purpose="O1 train/evaluation conclusion")
    training_runtime = _evaluation_runtime_identity()
    training_runtime_sha256 = _canonical_sha256(training_runtime)
    audit_workers = _audit_worker_count()
    outputs = _preflight_output_paths(args)
    generation = validate_generation_manifest(
        args.generation_manifest,
        uniform_path=args.uniform_dataset,
        weighted_path=args.weighted_dataset,
        profile_path=args.profile,
        target_size=args.target_size,
        min_category_interventions=args.min_category_interventions,
        min_category_intervention_rate=args.min_category_intervention_rate,
        min_category_distribution_tv=args.min_category_distribution_tv,
        min_profile_distance_improvement=(
            args.min_profile_distance_improvement),
    )
    profile_doc = {
        "path": args.profile,
        "histogram": generation["_profile_document"]["histogram"],
        "provenance": generation["_profile_document"]["provenance"],
    }
    holdout_raw, holdout_sha256 = _snapshot_bytes(
        args.holdout, "O1 verified holdout")
    init_checkpoint_raw, init_checkpoint_sha256 = _snapshot_bytes(
        args.init_checkpoint, "O1 profile checkpoint")
    init_state_raw, init_state_sha256 = _snapshot_bytes(
        training_state_path(args.init_checkpoint),
        "O1 profile checkpoint training state")
    tokenizer_raw, tokenizer_sha256 = _snapshot_bytes(
        args.tokenizer, "O1 profile tokenizer")
    base_manifest_raw, base_manifest_sha256 = _snapshot_bytes(
        args.tokenizer + ".manifest.json", "O1 profile tokenizer manifest")
    expected_inputs = {
        "checkpoint_sha256": init_checkpoint_sha256,
        "checkpoint_training_state_sha256": init_state_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "tokenizer_manifest_sha256": base_manifest_sha256,
    }
    for field, actual in expected_inputs.items():
        expected = profile_doc["provenance"][field]
        if actual != expected:
            raise RuntimeError(
                f"O1 {field} disagrees with harvested profile: "
                f"expected {expected}, got {actual}")
    architecture = dict(profile_doc["provenance"]["architecture"])
    resolved_hard_gain_threshold = (
        args.hard_gain_threshold
        if args.hard_gain_threshold is not None
        else args.easy_regression_tol)
    experiment_config = {
        "target_size": args.target_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "architecture": architecture,
        "training_seeds": training_seeds,
        "max_new_tokens": args.max_new_tokens,
        "num_buckets": args.num_buckets,
        "n_per_bucket": args.n_per_bucket,
        "stratify_seed": args.stratify_seed,
        "min_targetable_total": args.min_targetable_total,
        "min_per_targeted_category": args.min_per_targeted_category,
        "min_eval_auditable_per_bucket": (
            args.min_eval_auditable_per_bucket),
        "min_eval_nontruncated_per_bucket": (
            args.min_eval_nontruncated_per_bucket),
        "min_category_interventions": args.min_category_interventions,
        "min_category_intervention_rate": (
            args.min_category_intervention_rate),
        "min_category_distribution_tv": args.min_category_distribution_tv,
        "min_profile_distance_improvement": (
            args.min_profile_distance_improvement),
        "easy_regression_tol": args.easy_regression_tol,
        "hard_gain_threshold": resolved_hard_gain_threshold,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "audit_workers": audit_workers,
    }
    output_paths = {
        "arm_jsonl": outputs["arm_jsonl"],
        "tokenizer": outputs["tokenizer"],
        "tokenizer_manifest": outputs["tokenizer"] + ".manifest.json",
        "checkpoints": outputs["checkpoints"],
        "training_states": {
            seed: {
                arm: training_state_path(path)
                for arm, path in arms.items()
            }
            for seed, arms in outputs["checkpoints"].items()
        },
        "run_intent": outputs["run_intent"],
        "completion_manifest": outputs["run_manifest"],
        "report": outputs["report"],
    }
    intent_document = {
        "schema_version": 1,
        "kind": "checkpoint_mutation_ab_intent",
        "status": "in_progress",
        "source_revision": source_revision,
        "training_runtime": training_runtime,
        "training_runtime_sha256": training_runtime_sha256,
        "generation_manifest_sha256": generation["_manifest_sha256"],
        "generation_source_revision": generation["source_revision"],
        "generation_runtime": generation["runtime"],
        "profile_sha256": generation["profile_sha256"],
        "holdout_sha256": holdout_sha256,
        "init_checkpoint_sha256": init_checkpoint_sha256,
        "init_checkpoint_training_state_sha256": init_state_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "base_tokenizer_manifest_sha256": base_manifest_sha256,
        "verifier_container_image": profile_doc["provenance"]["verifier"][
            "container_image"],
        "config": experiment_config,
        "output_paths": output_paths,
    }
    intent_raw = (json.dumps(
        intent_document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    intent_preexisting = os.path.lexists(outputs["run_intent"])
    if not intent_preexisting:
        arm_outputs = [
            path for arms in outputs["checkpoints"].values()
            for path in arms.values()
        ]
        partials = [
            candidate for checkpoint_output in arm_outputs
            for candidate in (
                checkpoint_output, training_state_path(checkpoint_output))
            if os.path.lexists(candidate)
        ]
        if partials:
            raise RuntimeError(
                "O1 checkpoint outputs exist without the matching run intent: "
                + ", ".join(partials))
    intent_sha256 = _publish_exact_bytes(
        outputs["run_intent"], intent_raw, label="O1 run intent")

    with tempfile.TemporaryDirectory(prefix="cmodels-o1-ab-") as temporary:
        datasets = {
            "uniform": os.path.join(temporary, "uniform.json"),
            "weighted": os.path.join(temporary, "weighted.json"),
        }
        for arm in ("uniform", "weighted"):
            _write_private_bytes(
                datasets[arm], generation[f"_{arm}_bytes"])
        raw_holdout_rows = _load_verified_holdout_bytes(
            holdout_raw, args.holdout)
        holdout_rows, holdout_sources, holdout_membership_sha256 = \
            _prepare_debugging_holdout(raw_holdout_rows, args.holdout)
        _require_disjoint_oracle_sources(
            generation["source_oracle_sha256"], holdout_sources)
        holdout_proof_sha256 = _verify_debugging_holdout(
            holdout_rows,
            make_bound_verifier(
                VerificationEngine,
                profile_doc["provenance"]["verifier"],
                purpose="O1 holdout",
            ),
        )

        private_init_checkpoint = os.path.join(temporary, "init.pt")
        _write_private_bytes(private_init_checkpoint, init_checkpoint_raw)
        _write_private_bytes(
            training_state_path(private_init_checkpoint), init_state_raw)

        convert_to_jsonl = _load_c_converter()
        private_jsonl = {}
        jsonl_hashes = {}
        arm_jsonl_inputs = {}
        for arm, dataset_path in datasets.items():
            private_jsonl[arm] = os.path.join(temporary, f"{arm}.jsonl")
            convert_to_jsonl(
                dataset_path,
                private_jsonl[arm],
                require_verification=True,
            )
            raw, sha256 = _snapshot_bytes(
                private_jsonl[arm], f"private O1 {arm} JSONL")
            _publish_exact_bytes(
                outputs["arm_jsonl"][arm], raw, label=f"O1 {arm} JSONL")
            jsonl_hashes[arm] = sha256
            arm_jsonl_inputs[arm] = (
                outputs["arm_jsonl"][arm], raw, sha256)
        manifest_raw = _derive_tokenizer_manifest(
            tokenizer_raw,
            tokenizer_sha256,
            base_manifest_raw,
            arm_jsonl_inputs,
        )
        tokenizer_manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
        _publish_exact_bytes(
            outputs["tokenizer"], tokenizer_raw,
            label="O1 profile-bound tokenizer")
        _publish_exact_bytes(
            outputs["tokenizer"] + ".manifest.json", manifest_raw,
            label="O1 derived tokenizer manifest")
        private_tokenizer = os.path.join(temporary, "tokenizer.json")
        _write_private_bytes(private_tokenizer, tokenizer_raw)
        _write_private_bytes(private_tokenizer + ".manifest.json", manifest_raw)
        checkpoint_hashes = {seed: {} for seed in training_seeds}
        training_state_hashes = {seed: {} for seed in training_seeds}
        checkpoint_labels = {}
        evaluation_outcomes = {}

        def build_dataset(arm, *, target_size, seed, profile_path=None):
            del seed, profile_path
            path = datasets[arm]
            return {
                "arm": arm,
                "path": path,
                "count": _count_dataset_file(path),
                "source_sha256": list(generation["source_sha256"]),
            }

        def train_dataset(dataset, *, seed):
            arm = dataset["arm"]
            out = os.path.join(temporary, f"trained-seed{seed}-{arm}.pt")
            public_checkpoint = outputs["checkpoints"][seed][arm]
            arm_experiment_provenance = {
                "kind": "checkpoint_mutation_ab_arm",
                "source_revision": source_revision,
                "intent_sha256": intent_sha256,
                "training_runtime_sha256": training_runtime_sha256,
                "seed": seed,
                "arm": arm,
            }
            expected_run_config = {
                "jsonl_sha256": jsonl_hashes[arm],
                "tokenizer_sha256": tokenizer_sha256,
                "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "prebuilt_jsonl": True,
                "seed": seed,
                "deterministic_algorithms": True,
                "device": training_runtime["selected_device"],
                "init_checkpoint_sha256": init_checkpoint_sha256,
                "init_checkpoint_training_state_sha256": init_state_sha256,
                "experiment_provenance": arm_experiment_provenance,
            }
            recovered = _recover_completed_arm(
                public_checkpoint,
                tokenizer_path=outputs["tokenizer"],
                architecture=architecture,
                expected_run_config=expected_run_config,
                recover_reserved_partial=True,
            )
            if recovered is None:
                train_run(
                    dataset["path"],
                    private_jsonl[arm],
                    private_tokenizer,
                    out,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seq_len=architecture["seq_len"],
                    d_model=architecture["d_model"],
                    num_heads=architecture["num_heads"],
                    n_layers=architecture["n_layers"],
                    n_kv_heads=architecture["n_kv_heads"],
                    rope_theta=architecture["rope_theta"],
                    d_ff=architecture["d_ff"],
                    use_mla=architecture["use_mla"],
                    use_moe=architecture["use_moe"],
                    num_experts=architecture["num_experts"],
                    moe_top_k=architecture["moe_top_k"],
                    moe_aux_coef=architecture["moe_aux_coef"],
                    lr=args.lr,
                    rebuild_tokenizer=False,
                    prebuilt_jsonl=True,
                    seed=seed,
                    deterministic_algorithms=True,
                    device=training_runtime["selected_device"],
                    require_verification=True,
                    init_checkpoint_path=private_init_checkpoint,
                    experiment_provenance=arm_experiment_provenance,
                )
                checkpoint_raw, checkpoint_hashes[seed][arm] = _snapshot_bytes(
                    out, f"O1 {arm} checkpoint")
                state_path = training_state_path(out)
                state_raw, training_state_hashes[seed][arm] = _snapshot_bytes(
                    state_path, f"O1 {arm} training state")
            else:
                (checkpoint_raw, state_raw,
                 checkpoint_hashes[seed][arm],
                 training_state_hashes[seed][arm]) = recovered
                _write_private_bytes(out, checkpoint_raw)
                _write_private_bytes(training_state_path(out), state_raw)
            _publish_exact_bytes(
                training_state_path(public_checkpoint), state_raw,
                label=f"O1 {arm} training state")
            _publish_exact_bytes(
                public_checkpoint, checkpoint_raw,
                label=f"O1 {arm} checkpoint")
            checkpoint_labels[out] = (seed, arm)
            return out

        def eval_checkpoint(checkpoint):
            seed, arm = checkpoint_labels[checkpoint]
            trainer, tok = load_eval_model(
                checkpoint, private_tokenizer,
                **architecture)
            model_interface = TrainedModelInterface(
                trainer.model, tok, seq_len=architecture["seq_len"],
                max_new_tokens=args.max_new_tokens,
                reasoning_format=getattr(trainer, "reasoning_format", None),
            )
            auditor = ModelAuditor(
                model_interface,
                make_bound_verifier(
                    VerificationEngine,
                    profile_doc["provenance"]["verifier"],
                    purpose="O1 evaluation",
                ),
                verification_workers=audit_workers,
            )
            buckets = stratified_sample(
                holdout_rows,
                n_per_bucket=args.n_per_bucket,
                num_buckets=args.num_buckets,
                seed=args.stratify_seed,
            )
            bucketed = {}
            arm_outcomes = []
            for bucket_id, samples in buckets.items():
                if not samples:
                    bucketed[bucket_id] = {
                        "total": 0, "auditable": 0, "success_count": 0,
                        "details": [], "truncated_count": 0,
                        "truncated_failures": 0,
                    }
                    continue
                flag_start = len(model_interface.truncation_flags)
                result = auditor.run_audit(samples)
                attach_truncation_diagnostics(
                    result, model_interface.truncation_flags[flag_start:])
                bucketed[bucket_id] = result
                details = result.get("details", [])
                if len(details) != len(samples):
                    raise RuntimeError("O1 audit details lost holdout row alignment")
                for sample, detail in zip(samples, details):
                    arm_outcomes.append(_evaluation_outcome(
                        detail,
                        evaluation_id=sample["o1_evaluation_id_sha256"],
                        bucket_id=bucket_id,
                        seed=seed,
                        arm=arm,
                    ))
            evaluation_outcomes[(seed, arm)] = arm_outcomes
            return per_bucket_summary(bucketed, num_buckets=args.num_buckets)

        replicate_reports = []
        for seed in training_seeds:
            replicate_reports.append(run_checkpoint_mutation_ab(
                build_dataset,
                train_dataset,
                eval_checkpoint,
                error_profile=profile_doc["histogram"],
                profile_path=args.profile,
                target_size=args.target_size,
                seed=seed,
                min_targetable_total=args.min_targetable_total,
                min_per_targeted_category=args.min_per_targeted_category,
                min_eval_auditable_per_bucket=(
                    args.min_eval_auditable_per_bucket),
                min_eval_nontruncated_per_bucket=(
                    args.min_eval_nontruncated_per_bucket),
                easy_regression_tol=args.easy_regression_tol,
                hard_gain_threshold=args.hard_gain_threshold,
            ))
        inference = _paired_statistical_inference(
            replicate_reports,
            evaluation_outcomes,
            training_seeds,
            min_paired_per_bucket=args.min_eval_nontruncated_per_bucket,
            easy_regression_tol=args.easy_regression_tol,
            hard_gain_threshold=resolved_hard_gain_threshold,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        report = {
            "schema_version": 1,
            "kind": "checkpoint_mutation_ab",
            "verdict": inference["verdict"],
            "inference": inference,
            "replicates": replicate_reports,
            "config": experiment_config,
        }
        report["generation_signal"] = {
            "different_categories": generation["different_categories"],
            "category_intervention_rate": generation["category_intervention_rate"],
            "category_distribution_tv": generation["category_distribution_tv"],
            "arm_category_histograms": generation["arm_category_histograms"],
            "profile_target_distribution": (
                generation["profile_target_distribution"]),
            "arm_profile_distance_tv": generation["arm_profile_distance_tv"],
            "profile_distance_improvement": (
                generation["profile_distance_improvement"]),
        }
        report["evidence"] = {
            "generation_manifest_sha256": generation["_manifest_sha256"],
            "profile_sha256": generation["profile_sha256"],
            "uniform_dataset_sha256": generation["uniform_sha256"],
            "weighted_dataset_sha256": generation["weighted_sha256"],
            "source_dataset_sha256": profile_doc["provenance"]["dataset_sha256"],
            "harvest_checkpoint_sha256": profile_doc["provenance"]["checkpoint_sha256"],
            "harvest_checkpoint_training_state_sha256": (
                profile_doc["provenance"][
                    "checkpoint_training_state_sha256"]),
            "holdout_sha256": holdout_sha256,
            "holdout_membership_sha256": holdout_membership_sha256,
            "holdout_two_sided_proof_sha256": holdout_proof_sha256,
            "jsonl_sha256": jsonl_hashes,
            "tokenizer_sha256": tokenizer_sha256,
            "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
            "base_tokenizer_manifest_sha256": base_manifest_sha256,
            "checkpoint_sha256": checkpoint_hashes,
            "training_state_sha256": training_state_hashes,
            "generation_seed": generation["seed"],
            "harvest_source_revision": profile_doc["provenance"][
                "source_revision"],
            "generation_source_revision": generation["source_revision"],
            "generation_runtime": generation["runtime"],
            "training_seeds": training_seeds,
            "stratify_seed": args.stratify_seed,
            "deterministic_algorithms": training_runtime[
                "deterministic_algorithms"],
            "audit_workers": audit_workers,
            "source_revision": source_revision,
            "training_evaluation_runtime": training_runtime,
            "training_evaluation_runtime_sha256": training_runtime_sha256,
            "verifier": dict(profile_doc["provenance"]["verifier"]),
        }
        report["evidence"]["run_intent_sha256"] = intent_sha256
        report["completion_manifest_path"] = outputs["run_manifest"]
        recheck_source_revision(
            source_revision, purpose="O1 report/completion publication")
        report_raw = (json.dumps(
            report,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n").encode("utf-8")
        report = json.loads(report_raw)
        report_artifact = None
        if outputs["report"] is not None:
            report_artifact = {
                "path": outputs["report"],
                "sha256": _publish_exact_bytes(
                    outputs["report"], report_raw, label="O1 report"),
            }
        completion_document = {
            "schema_version": 1,
            "kind": "checkpoint_mutation_ab_run",
            "status": "complete",
            "intent_sha256": intent_sha256,
            "verdict": report["verdict"],
            "inference": report["inference"],
            "config": report["config"],
            "generation_signal": report["generation_signal"],
            "evidence": report["evidence"],
            "report": report_artifact,
        }
        completion_raw = (json.dumps(
            completion_document,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n").encode("utf-8")
        _publish_exact_bytes(
            outputs["run_manifest"], completion_raw,
            label="O1 completion manifest")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A/B uniform vs checkpoint-error-weighted mutation datasets.")
    parser.add_argument("--uniform-dataset", required=True)
    parser.add_argument("--weighted-dataset", required=True)
    parser.add_argument("--profile", required=True,
                        help="Committed harvest_checkpoint_errors profile JSON.")
    parser.add_argument("--generation-manifest", required=True,
                        help="Complete same-source paired-generation manifest from run_mutation.py ab.")
    parser.add_argument("--target-size", type=int, required=True)
    parser.add_argument("--holdout", required=True,
                        help="Debugging holdout for stratified model eval.")
    parser.add_argument("--init-checkpoint", required=True,
                        help="Exact checkpoint bound by the harvested profile.")
    parser.add_argument("--tokenizer", required=True,
                        help="Exact tokenizer bound by the harvested profile.")
    parser.add_argument("--out-prefix",
                        default="gem_pipeline/checkpoints/checkpoint_mutation_ab")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--num-buckets", type=int, default=4)
    parser.add_argument("--n-per-bucket", type=int, default=None)
    parser.add_argument("--stratify-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[0, 1, 2, 3, 4, 5],
                        help="At least six unique paired training seeds.")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--min-targetable-total", type=int, default=30)
    parser.add_argument("--min-per-targeted-category", type=int, default=5)
    parser.add_argument("--min-eval-auditable-per-bucket", type=int, default=20)
    parser.add_argument("--min-eval-nontruncated-per-bucket", type=int,
                        default=20)
    parser.add_argument("--min-category-interventions", type=int, default=30)
    parser.add_argument("--min-category-intervention-rate", type=float, default=0.10)
    parser.add_argument("--min-category-distribution-tv", type=float, default=0.05)
    parser.add_argument("--min-profile-distance-improvement", type=float,
                        default=0.05)
    parser.add_argument("--easy-regression-tol", type=float, default=0.01)
    parser.add_argument("--hard-gain-threshold", type=float, default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    report = _cli_train_eval(args)
    out = json.dumps(
        report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    print(out)


if __name__ == "__main__":
    main()
