"""Shared authority contract for materialized Axis-B parent manifests."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping


MANIFEST_SCHEMA_VERSION = 3
REFERENCE_ADMISSION_CONTRACT = "admit_c_quad(require_citation=False)"
NEGATIVE_ADMISSION_CONTRACT = (
    "family.gen_negatives(require_admit_c_quad=True)"
)
ADMISSION_CONTRACT = {
    "reference": REFERENCE_ADMISSION_CONTRACT,
    "negative": NEGATIVE_ADMISSION_CONTRACT,
}
REQUIRED_GCC_FLAGS = (
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-pedantic",
    "-fanalyzer",
)
REQUIRED_SANITIZERS = ("address", "undefined")

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REFERENCE_BINDING_KEYS = {
    "contract",
    "all_admitted",
    "task_count",
    "admitted_task_count",
    "verifier",
    "evidence",
    "evidence_sha256",
}
_REFERENCE_EVIDENCE_KEYS = {
    "topic",
    "idx",
    "tier",
    "quad_sha256",
    "admission_result_sha256",
    "verification_sha256",
    "admitted",
    "verification_success",
}
_VERIFIER_KEYS = {
    "container_mode",
    "host_execution",
    "docker_image_digest",
    "gcc_major",
    "c_standard",
    "compile_flags",
    "sanitizers",
    "bound_execution_checks",
}
REFERENCE_RECONCILIATION_PROFILE = \
    "verifier-infrastructure-serial-retry-v3"
WORKER_QUAD_PRECOMMIT_PROFILE = "axis-b-worker-quad-precommit-v1"
REFERENCE_RETRYABLE_FAILURE_KINDS = frozenset({
    "forced_edge_infrastructure_error",
    "infrastructure_timeout",
})
_RECONCILIATION_KEYS = {
    "profile",
    "max_rounds",
    "serial",
    "initial_failure_count",
    "reconciled_count",
    "entries",
    "evidence_sha256",
}
_RECONCILIATION_ENTRY_KEYS = {
    "topic",
    "idx",
    "tier",
    "quad",
    "quad_sha256",
    "initial_failure_kind",
    "initial_admitted",
    "initial_verification_success",
    "initial_admission",
    "initial_admission_result_sha256",
    "initial_verification_sha256",
    "attempts",
}
_RECONCILIATION_ATTEMPT_KEYS = {
    "round",
    "quad",
    "quad_sha256",
    "failure_kind",
    "admitted",
    "verification_success",
    "admission",
    "admission_result_sha256",
    "verification_sha256",
}
_OUTER_TASK_TIMEOUT_KEYS = {
    "profile",
    "task",
    "timeout_seconds",
    "quad_sha256",
    "cleanup",
}


def canonical_sha256(value: Any) -> str:
    """Hash one type-preserving canonical JSON value."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _task(value: Iterable[Any], label: str) -> tuple[int, int, int]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a three-integer task")
    values = tuple(value)
    if len(values) != 3 or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in values
    ):
        raise ValueError(f"{label} must be a three-integer task")
    topic, sample_index, tier = values
    if tier > 3:
        raise ValueError(f"{label} tier must be in 0..3")
    return topic, sample_index, tier


def _validate_outer_task_timeout(
    verification: Mapping[str, Any],
    coordinate: tuple[int, int, int],
    quad_sha256: str,
    label: str,
) -> None:
    """Open producer-normalized outer-deadline evidence when present."""
    evidence = verification.get("outer_task_timeout")
    if evidence is None:
        return
    if not isinstance(evidence, dict):
        raise ValueError(f"{label} outer task timeout must be an object")
    _exact_keys(evidence, _OUTER_TASK_TIMEOUT_KEYS,
                f"{label} outer task timeout")
    if verification.get("success") is not False \
            or verification.get("failure_kind") != "infrastructure_timeout":
        raise ValueError(f"{label} outer task timeout has a stale verdict")
    if evidence.get("profile") != WORKER_QUAD_PRECOMMIT_PROFILE:
        raise ValueError(f"{label} outer task timeout profile is stale")
    timeout_seconds = evidence.get("timeout_seconds")
    if isinstance(timeout_seconds, bool) \
            or not isinstance(timeout_seconds, int) \
            or timeout_seconds <= 0:
        raise ValueError(f"{label} outer task timeout bound is invalid")
    if not isinstance(evidence.get("task"), list) \
            or _task(evidence.get("task", ()),
                     f"{label} outer task timeout task") \
            != coordinate:
        raise ValueError(f"{label} outer task timeout task is stale")
    if evidence.get("quad_sha256") != quad_sha256:
        raise ValueError(f"{label} outer task timeout quad is stale")
    if evidence.get("cleanup") != "graceful":
        raise ValueError(f"{label} outer task timeout cleanup is invalid")


def validate_verifier_posture(value: Any) -> dict[str, Any]:
    """Require the immutable calibrated Docker lane used for reference admission."""
    if not isinstance(value, dict):
        raise ValueError("Axis-B reference verifier must be an object")
    _exact_keys(value, _VERIFIER_KEYS, "Axis-B reference verifier")
    if value.get("container_mode") is not True \
            or value.get("host_execution") is not False \
            or value.get("bound_execution_checks") is not True:
        raise ValueError("Axis-B reference verifier is not fail-closed Docker")
    if _IMAGE_RE.fullmatch(str(value.get("docker_image_digest", ""))) is None:
        raise ValueError("Axis-B reference verifier image is not immutable")
    if value.get("gcc_major") != 13 or isinstance(value.get("gcc_major"), bool):
        raise ValueError("Axis-B reference verifier is not calibrated GCC-13")
    if value.get("c_standard") != "c11" \
            or value.get("compile_flags") != list(REQUIRED_GCC_FLAGS) \
            or value.get("sanitizers") != list(REQUIRED_SANITIZERS):
        raise ValueError("Axis-B reference verifier policy is stale")
    return dict(value)


def build_reference_admission_binding(
    evidence: list[dict[str, Any]],
    verifier: Mapping[str, Any],
) -> dict[str, Any]:
    """Build and self-validate an all-admitted exact-task binding."""
    tasks = [
        (record.get("topic"), record.get("idx"), record.get("tier"))
        for record in evidence
    ]
    binding = {
        "contract": REFERENCE_ADMISSION_CONTRACT,
        "all_admitted": True,
        "task_count": len(evidence),
        "admitted_task_count": len(evidence),
        "verifier": dict(verifier),
        "evidence": evidence,
        "evidence_sha256": canonical_sha256(evidence),
    }
    validate_reference_admission_binding(binding, tasks)
    return binding


def validate_reference_admission_binding(
    value: Any,
    tasks: Iterable[Iterable[Any]],
) -> dict[str, Any]:
    """Validate complete positive authority for the exact requested task set."""
    if not isinstance(value, dict):
        raise ValueError("Axis-B manifest has no reference-admission binding")
    _exact_keys(value, _REFERENCE_BINDING_KEYS, "Axis-B reference admission")
    expected_tasks = tuple(
        _task(task, f"Axis-B requested task {index}")
        for index, task in enumerate(tasks)
    )
    if not expected_tasks or tuple(sorted(expected_tasks)) != expected_tasks \
            or len(set(expected_tasks)) != len(expected_tasks):
        raise ValueError("Axis-B requested tasks are empty or noncanonical")
    if value.get("contract") != REFERENCE_ADMISSION_CONTRACT \
            or value.get("all_admitted") is not True:
        raise ValueError("Axis-B references do not bind full current admission")
    task_count = value.get("task_count")
    admitted_count = value.get("admitted_task_count")
    if any(
        isinstance(count, bool) or not isinstance(count, int)
        for count in (task_count, admitted_count)
    ) or task_count != len(expected_tasks) or admitted_count != len(expected_tasks):
        raise ValueError("Axis-B reference-admission task count is stale")
    validate_verifier_posture(value.get("verifier"))
    evidence = value.get("evidence")
    if not isinstance(evidence, list) or len(evidence) != len(expected_tasks):
        raise ValueError("Axis-B reference-admission evidence is incomplete")
    evidence_tasks: list[tuple[int, int, int]] = []
    for index, record in enumerate(evidence):
        if not isinstance(record, dict):
            raise ValueError(f"Axis-B reference evidence {index} is malformed")
        _exact_keys(record, _REFERENCE_EVIDENCE_KEYS,
                    f"Axis-B reference evidence {index}")
        coordinate = _task(
            (record.get("topic"), record.get("idx"), record.get("tier")),
            f"Axis-B reference evidence {index}",
        )
        evidence_tasks.append(coordinate)
        for field in (
            "quad_sha256", "admission_result_sha256", "verification_sha256"
        ):
            if _SHA256_RE.fullmatch(str(record.get(field, ""))) is None:
                raise ValueError(
                    f"Axis-B reference evidence {index}.{field} is malformed"
                )
        if record.get("admitted") is not True \
                or record.get("verification_success") is not True:
            raise ValueError(f"Axis-B reference evidence {index} is not admitted")
    if tuple(evidence_tasks) != expected_tasks:
        raise ValueError("Axis-B reference evidence does not equal requested scope")
    digest = value.get("evidence_sha256")
    if _SHA256_RE.fullmatch(str(digest or "")) is None \
            or digest != canonical_sha256(evidence):
        raise ValueError("Axis-B reference-admission evidence digest is stale")
    return dict(value)


def validate_reference_reconciliation(
    value: Any,
    tasks: Iterable[Iterable[Any]],
    reference_evidence: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate bounded serial replacement of infrastructure-only failures."""
    if not isinstance(value, dict):
        raise ValueError("Axis-B reference reconciliation must be an object")
    _exact_keys(value, _RECONCILIATION_KEYS,
                "Axis-B reference reconciliation")
    if value.get("profile") != REFERENCE_RECONCILIATION_PROFILE \
            or value.get("serial") is not True:
        raise ValueError("Axis-B reference reconciliation profile is stale")
    max_rounds = value.get("max_rounds")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) \
            or max_rounds < 0:
        raise ValueError("Axis-B reference reconciliation round cap is invalid")
    expected_tasks = {
        _task(task, f"Axis-B requested task {index}")
        for index, task in enumerate(tasks)
    }
    final_evidence: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    for index, record in enumerate(reference_evidence):
        coordinate = _task(
            (record.get("topic"), record.get("idx"), record.get("tier")),
            f"Axis-B final reference evidence {index}",
        )
        if coordinate in final_evidence:
            raise ValueError("Axis-B final reference evidence is repeated")
        final_evidence[coordinate] = record
    if set(final_evidence) != expected_tasks:
        raise ValueError("Axis-B final reference evidence does not match scope")
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Axis-B reference reconciliation entries are malformed")
    initial_count = value.get("initial_failure_count")
    reconciled_count = value.get("reconciled_count")
    if any(isinstance(count, bool) or not isinstance(count, int)
           for count in (initial_count, reconciled_count)) \
            or initial_count != len(entries) \
            or reconciled_count != len(entries):
        raise ValueError("Axis-B reference reconciliation counts are stale")
    seen: set[tuple[int, int, int]] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Axis-B reference reconciliation entry {index} is malformed")
        _exact_keys(entry, _RECONCILIATION_ENTRY_KEYS,
                    f"Axis-B reference reconciliation entry {index}")
        coordinate = _task(
            (entry.get("topic"), entry.get("idx"), entry.get("tier")),
            f"Axis-B reference reconciliation entry {index}",
        )
        if coordinate not in expected_tasks or coordinate in seen:
            raise ValueError(
                "Axis-B reference reconciliation coordinate is stale or repeated")
        seen.add(coordinate)
        initial_quad = entry.get("quad")
        if not isinstance(initial_quad, dict) \
                or entry.get("quad_sha256") != canonical_sha256(initial_quad):
            raise ValueError(
                "Axis-B reference reconciliation initial quad is stale")
        initial_admission = entry.get("initial_admission")
        initial_verification = (
            initial_admission.get("verification")
            if isinstance(initial_admission, dict) else None
        )
        if not isinstance(initial_admission, dict) \
                or not isinstance(initial_verification, dict) \
                or initial_admission.get("admitted") is not False \
                or initial_verification.get("success") is not False \
                or initial_verification.get("failure_kind") not in \
                REFERENCE_RETRYABLE_FAILURE_KINDS \
                or entry.get("initial_failure_kind") != \
                initial_verification.get("failure_kind") \
                or entry.get("initial_admitted") is not False \
                or entry.get("initial_verification_success") is not False:
            raise ValueError(
                "Axis-B reference reconciliation retried a non-infrastructure failure")
        for field in (
            "quad_sha256",
            "initial_admission_result_sha256",
            "initial_verification_sha256",
        ):
            if _SHA256_RE.fullmatch(str(entry.get(field, ""))) is None:
                raise ValueError(
                    f"Axis-B reference reconciliation entry {index}.{field} "
                    "is malformed")
        if entry.get("initial_admission_result_sha256") != \
                canonical_sha256(initial_admission) \
                or entry.get("initial_verification_sha256") != \
                canonical_sha256(initial_verification):
            raise ValueError(
                "Axis-B reference reconciliation initial evidence is stale")
        _validate_outer_task_timeout(
            initial_verification,
            coordinate,
            entry["quad_sha256"],
            f"Axis-B reference reconciliation entry {index}",
        )
        attempts = entry.get("attempts")
        if not isinstance(attempts, list) or not 1 <= len(attempts) <= max_rounds:
            raise ValueError(
                "Axis-B reference reconciliation attempts exceed their bound")
        for attempt_index, attempt in enumerate(attempts, start=1):
            if not isinstance(attempt, dict):
                raise ValueError(
                    "Axis-B reference reconciliation attempt is malformed")
            _exact_keys(attempt, _RECONCILIATION_ATTEMPT_KEYS,
                        "Axis-B reference reconciliation attempt")
            if attempt.get("round") != attempt_index:
                raise ValueError(
                    "Axis-B reference reconciliation attempt order is stale")
            for field in (
                "quad_sha256", "admission_result_sha256", "verification_sha256"
            ):
                if _SHA256_RE.fullmatch(str(attempt.get(field, ""))) is None:
                    raise ValueError(
                        "Axis-B reference reconciliation attempt digest is malformed")
            attempt_quad = attempt.get("quad")
            if not isinstance(attempt_quad, dict) \
                    or attempt.get("quad_sha256") != canonical_sha256(attempt_quad) \
                    or attempt.get("quad_sha256") != entry.get("quad_sha256"):
                raise ValueError(
                    "Axis-B reference reconciliation attempt quad is stale")
            attempt_admission = attempt.get("admission")
            attempt_verification = (
                attempt_admission.get("verification")
                if isinstance(attempt_admission, dict) else None
            )
            if not isinstance(attempt_admission, dict) \
                    or not isinstance(attempt_verification, dict) \
                    or attempt.get("admission_result_sha256") != \
                    canonical_sha256(attempt_admission) \
                    or attempt.get("verification_sha256") != \
                    canonical_sha256(attempt_verification) \
                    or attempt.get("admitted") is not \
                    attempt_admission.get("admitted") \
                    or attempt.get("verification_success") is not \
                    attempt_verification.get("success") \
                    or attempt.get("failure_kind") != \
                    attempt_verification.get("failure_kind"):
                raise ValueError(
                    "Axis-B reference reconciliation attempt evidence is stale")
            _validate_outer_task_timeout(
                attempt_verification,
                coordinate,
                attempt["quad_sha256"],
                "Axis-B reference reconciliation attempt",
            )
            final = attempt_index == len(attempts)
            admitted = attempt.get("admitted") is True \
                and attempt.get("verification_success") is True \
                and attempt.get("failure_kind") is None
            if final and not admitted:
                raise ValueError(
                    "Axis-B reference reconciliation did not end in admission")
            if not final and (
                attempt.get("admitted") is not False
                or attempt.get("verification_success") is not False
                or attempt.get("failure_kind") not in
                    REFERENCE_RETRYABLE_FAILURE_KINDS
            ):
                raise ValueError(
                    "Axis-B reference reconciliation continued after a "
                    "non-infrastructure verdict")
        final_attempt = attempts[-1]
        admitted_record = final_evidence[coordinate]
        if entry.get("quad_sha256") != admitted_record.get("quad_sha256") \
                or final_attempt.get("admission_result_sha256") != \
                admitted_record.get("admission_result_sha256") \
                or final_attempt.get("verification_sha256") != \
                admitted_record.get("verification_sha256"):
            raise ValueError(
                "Axis-B reference reconciliation does not join final admission")
    digest = value.get("evidence_sha256")
    if _SHA256_RE.fullmatch(str(digest or "")) is None \
            or digest != canonical_sha256(entries):
        raise ValueError("Axis-B reference reconciliation digest is stale")
    return dict(value)


def validate_manifest_authority(
    manifest: Any,
    tasks: Iterable[Iterable[Any]],
) -> dict[str, Any]:
    """Require the schema-v3 two-sided producer contract for one parent."""
    if not isinstance(manifest, dict) \
            or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION \
            or isinstance(manifest.get("schema_version"), bool):
        raise ValueError("Axis-B manifest must be a schema-v3 object")
    if manifest.get("admission") != ADMISSION_CONTRACT:
        raise ValueError("Axis-B manifest admission contract is stale")
    parsed_tasks = tuple(
        _task(task, f"Axis-B requested task {index}")
        for index, task in enumerate(tasks)
    )
    positive_count = manifest.get("positive_sample_count")
    if isinstance(positive_count, bool) or positive_count != len(parsed_tasks):
        raise ValueError("Axis-B positive sample count is stale")
    reference_binding = validate_reference_admission_binding(
        manifest.get("reference_admission"), parsed_tasks)
    validate_reference_reconciliation(
        manifest.get("reference_reconciliation"), parsed_tasks,
        reference_binding["evidence"])
    return manifest
