"""Fail-closed reporting for supplemental sampled strict-C evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any, Dict, Mapping, Sequence


_OUTCOMES = (
    "pass",
    "model_failure",
    "truncation",
    "verifier_infrastructure",
    "unauditable",
    "missing_generation",
    "inconsistent_evidence",
)
_INCOMPLETE_OUTCOMES = {
    "verifier_infrastructure",
    "unauditable",
    "missing_generation",
    "inconsistent_evidence",
}


def _plain_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Return the unbiased pass@k estimator for ``c`` successes among ``n``.

    This is the numerically stable product form of
    ``1 - comb(n - c, k) / comb(n, k)`` used by the HumanEval evaluator.
    """
    n = _plain_int(num_samples, "num_samples")
    c = _plain_int(num_correct, "num_correct")
    requested_k = _plain_int(k, "k")
    if n <= 0:
        raise ValueError("num_samples must be positive")
    if not 0 <= c <= n:
        raise ValueError("num_correct must be in [0, num_samples]")
    if not 1 <= requested_k <= n:
        raise ValueError("k must be in [1, num_samples]")
    if c == 0:
        return 0.0
    if n - c < requested_k:
        return 1.0
    miss_probability = math.prod(
        1.0 - requested_k / denominator
        for denominator in range(n - c + 1, n + 1)
    )
    return 1.0 - miss_probability


def _case_sha256(case: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            case,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("pass@k benchmark case is not canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def _case_id(case: Mapping[str, Any]) -> Any:
    case_id = case.get("case_id")
    if case_id is None:
        nested = case.get("quadruplet")
        if isinstance(nested, Mapping):
            case_id = nested.get("case_id")
    if isinstance(case_id, str) and case_id:
        return case_id
    return None


def _is_infrastructure_failure(verification: Mapping[str, Any]) -> bool:
    failure_kind = str(verification.get("failure_kind") or "").lower()
    errors = verification.get("errors", [])
    if not isinstance(errors, list):
        errors = [errors]
    diagnostic = f"{failure_kind} {' '.join(str(item) for item in errors)}".lower()
    return any(marker in diagnostic for marker in (
        "infrastructure",
        "sandbox unavailable",
        "docker unavailable",
        "verifier unavailable",
        "oracle unavailable",
        "infra_error",
        "timeout",
        "transport",
    ))


def _completion_outcome(detail: Mapping[str, Any]) -> str:
    if detail.get("generated") is not True:
        return "missing_generation"
    if detail.get("auditable") is not True:
        return "unauditable"
    if not isinstance(detail.get("truncated"), bool):
        return "inconsistent_evidence"
    verification = detail.get("verification")
    if not isinstance(verification, Mapping):
        return "inconsistent_evidence"
    success = detail.get("success")
    verification_success = verification.get("success")
    if (not isinstance(success, bool)
            or not isinstance(verification_success, bool)
            or success is not verification_success):
        return "inconsistent_evidence"
    if not success and _is_infrastructure_failure(verification):
        return "verifier_infrastructure"
    if detail["truncated"]:
        return "truncation"
    return "pass" if success else "model_failure"


def _validate_report_inputs(
    benchmark_cases: Sequence[Mapping[str, Any]],
    samples_per_case: int,
    k_values: Sequence[int],
) -> tuple[int, list[int]]:
    n = _plain_int(samples_per_case, "samples_per_case")
    if n <= 0:
        raise ValueError("samples_per_case must be positive")
    if not benchmark_cases:
        raise ValueError("pass@k requires at least one benchmark case")
    values = list(k_values)
    if not values:
        raise ValueError("pass@k requires at least one k value")
    if len(set(values)) != len(values):
        raise ValueError("pass@k values must be unique")
    for value in values:
        requested_k = _plain_int(value, "k")
        if not 1 <= requested_k <= n:
            raise ValueError("each k must be in [1, samples_per_case]")
    return n, values


def build_supplemental_pass_at_k_report(
    audit_results: Mapping[str, Any],
    benchmark_cases: Sequence[Mapping[str, Any]],
    *,
    samples_per_case: int,
    k_values: Sequence[int],
    sampling: Mapping[str, Any],
) -> Dict[str, Any]:
    """Group case-major completion verdicts and compute pass@k when complete.

    Infrastructure, missing-generation, unauditable, or internally inconsistent
    rows withhold the aggregate instead of being scored as model failures.
    Truncation is a complete model outcome, but never a pass.
    """
    n, values = _validate_report_inputs(
        benchmark_cases, samples_per_case, k_values)
    expected = len(benchmark_cases) * n
    details = audit_results.get("details")
    reported_total = audit_results.get("total")
    if (not isinstance(details, list)
            or len(details) != expected
            or reported_total != expected):
        actual_details = len(details) if isinstance(details, list) else None
        raise ValueError(
            f"pass@k requires exactly {expected} audit details; "
            f"got total={reported_total!r}, details={actual_details!r}")
    try:
        json.dumps(sampling, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("pass@k sampling descriptor is not finite JSON") from exc

    case_results = []
    global_counts: Counter[str] = Counter()
    complete_case_count = 0
    for case_index, case in enumerate(benchmark_cases):
        if not isinstance(case, Mapping):
            raise ValueError("pass@k benchmark cases must be mappings")
        start = case_index * n
        case_details = []
        counts: Counter[str] = Counter()
        for sample_index, raw_detail in enumerate(details[start:start + n]):
            if not isinstance(raw_detail, Mapping):
                detail: Dict[str, Any] = {}
            else:
                detail = dict(raw_detail)
            outcome = _completion_outcome(detail)
            detail["case_index"] = case_index
            detail["sample_index"] = sample_index
            detail["sampled_outcome"] = outcome
            counts[outcome] += 1
            global_counts[outcome] += 1
            case_details.append(detail)

        evaluable = n - sum(counts[name] for name in _INCOMPLETE_OUTCOMES)
        correct = counts["pass"]
        complete = evaluable == n
        case_metrics = {}
        if complete:
            complete_case_count += 1
            case_metrics = {
                str(k): estimate_pass_at_k(n, correct, k)
                for k in values
            }
        row: Dict[str, Any] = {
            "case_index": case_index,
            "case_sha256": _case_sha256(case),
            "requested_completions": n,
            "generated_completions": n - counts["missing_generation"],
            "evaluable_completions": evaluable,
            "correct_completions": correct,
            "complete_evidence": complete,
            "outcome_counts": {name: counts[name] for name in _OUTCOMES},
            "pass_at_k": case_metrics,
            "details": case_details,
        }
        identity = _case_id(case)
        if identity is not None:
            row["case_id"] = identity
        case_results.append(row)

    complete = complete_case_count == len(benchmark_cases)
    aggregate = {}
    if complete:
        aggregate = {
            str(k): sum(
                row["pass_at_k"][str(k)] for row in case_results
            ) / len(case_results)
            for k in values
        }
    return {
        "kind": "strict-c-supplemental-pass-at-k-v1",
        "schema_version": 1,
        "promotion_authority": False,
        "primary_greedy_authority_unchanged": True,
        "metric_status": (
            "complete" if complete else "withheld_incomplete_evidence"),
        "estimator": "1 - C(n-c,k) / C(n,k)",
        "generation_order": "case-major-sample-minor",
        "case_count": len(benchmark_cases),
        "complete_case_count": complete_case_count,
        "samples_per_case": n,
        "k_values": values,
        "requested_completions": expected,
        "generated_completions": expected - global_counts["missing_generation"],
        "evaluable_completions": expected - sum(
            global_counts[name] for name in _INCOMPLETE_OUTCOMES),
        "correct_completions": global_counts["pass"],
        "truncated_completions": global_counts["truncation"],
        "outcome_counts": {name: global_counts[name] for name in _OUTCOMES},
        "sampling": dict(sampling),
        "aggregate_pass_at_k": aggregate,
        "withheld_case_indices": [
            row["case_index"] for row in case_results
            if not row["complete_evidence"]
        ],
        "case_results": case_results,
    }
