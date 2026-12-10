"""Fail-closed consumer for validity-constrained-breadth execution reports.

The producer supplies immutable checkpoint, runtime, and per-case evidence.
This module trusts no producer summary: it joins every case to the held matrix,
recomputes exact prompt budgets and outcome classes, derives breadth and repair
metrics, and evaluates both matched-order non-regression guardrails. It does
not load a model, run a verifier, train, or promote a checkpoint.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

try:
    from . import holdout_v2 as _holdout
    from . import validity_breadth_matrix as _matrix
    from .checkpoint_metadata import RegularFileSnapshot, snapshot_regular_file
    from .reasoning_envelope import (
        prompt_with_reasoning_seed,
        split_seeded_reasoning_completion,
    )
    from .tokenizer import ReasoningTokenizer
except ImportError:  # Repository entry points also import from gem_pipeline/.
    import holdout_v2 as _holdout
    import validity_breadth_matrix as _matrix
    from checkpoint_metadata import RegularFileSnapshot, snapshot_regular_file
    from reasoning_envelope import (
        prompt_with_reasoning_seed,
        split_seeded_reasoning_completion,
    )
    from tokenizer import ReasoningTokenizer


SCHEMA_VERSION = 1
MANIFEST_KIND = "validity_constrained_breadth_report"
RUNTIME_SCHEMA_VERSION = 1
RUNTIME_KIND = "validity_breadth_runtime_attestation"
GENERATION_ROWS = (
    _matrix.AXIS_B_ROWS
    + _matrix.TRANSFER_ROWS
    + _matrix.PARAPHRASE_ANCHORS * _matrix.PARAPHRASES_PER_ANCHOR
)

LAYER_ORDER = (
    "interface",
    "static_analysis",
    "compile",
    "sanitizer",
    "execution",
    "semantic",
)
LAYER_FAILURE_OUTCOME = {
    "interface": "interface_mismatch",
    "static_analysis": "static_analysis_failure",
    "compile": "compile_error",
    "sanitizer": "sanitizer_failure",
    "execution": "execution_failure",
    "semantic": "semantic_wrong_output",
}
LAYER_STATUSES = frozenset({"pass", "fail", "not_run"})
RUN_SPECS = (
    ("unchanged_base", "unchanged_base", None, None),
    ("seed7_control", "control", 7, 0),
    ("seed7_treatment", "treatment", 7, 1),
    ("seed11_treatment", "treatment", 11, 0),
    ("seed11_control", "control", 11, 1),
)


@dataclass(frozen=True)
class ValidityBreadthRunSummary:
    """Metrics independently derived from one complete run's raw evidence."""

    run_id: str
    outcome_counts: Mapping[str, int]
    validity_rates: Mapping[str, float]
    breadth_floor: float
    valid_output_count: int
    valid_strategy_count: int
    valid_novel_strategy_rate: float
    largest_valid_strategy_cluster_share: float
    defect_class_accuracy: float
    diagnosis_span_overlap_rate: float
    fresh_validated_repair_rate: float
    validated_repair_distance_p50: float | None
    validated_repair_distance_p90: float | None
    validated_excess_distance_p50: float | None
    validated_excess_distance_p90: float | None
    validated_off_site_hunk_count: int


@dataclass(frozen=True)
class ValidityBreadthReportBundle:
    """Held execution evidence and independently recomputed comparison state."""

    manifest_sha256: str
    matrix_sha256: str
    runtime_sha256: str
    run_summaries: Mapping[str, ValidityBreadthRunSummary]
    replicate_guardrails: Mapping[int, Mapping[str, bool]]
    promotion_guardrails_pass: bool
    automatic_promotion: bool


@dataclass(frozen=True)
class _GenerationCase:
    case_id: str
    prompt: str
    prompt_sha256: str
    family: str
    stratum: str
    reference_code: str


@dataclass(frozen=True)
class _GenerationObservation:
    case: _GenerationCase
    outcome: str
    generated_code: str | None


@dataclass(frozen=True)
class _RepairCase:
    case_id: str
    prompt: str
    prompt_sha256: str
    mode: str
    rejected_code: str
    reference_code: str
    mutation_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _RepairObservation:
    case: _RepairCase
    outcome: str
    defect_class: str | None
    diagnosis_start: int | None
    diagnosis_end: int | None
    repaired_code: str | None


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}")


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _nullable_sha256(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _holdout._sha256(value, label)


def _bound_string(row: Mapping[str, Any], field: str, label: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError(f"{label}.{field} must be NUL-free text")
    expected = _holdout._sha256(
        row.get(f"{field}_sha256"), f"{label}.{field}_sha256")
    actual = hashlib.sha256(value.encode("utf-8")).hexdigest()
    if actual != expected:
        raise ValueError(f"{label}.{field} digest mismatch")
    return value


def _binding(value: Any, label: str, *, row_count: int | None = None) -> Mapping[str, Any]:
    binding = _holdout._object(value, label)
    expected = {"path", "sha256", "byte_length"}
    if row_count is not None:
        expected.add("row_count")
    _exact_keys(binding, expected, label)
    if row_count is not None and binding.get("row_count") != row_count:
        raise ValueError(f"{label}.row_count must be exactly {row_count}")
    return binding


def _evidence(
    value: Any,
    digest: Any,
    label: str,
    *,
    required: bool,
) -> Mapping[str, Any] | None:
    expected = _nullable_sha256(digest, f"{label}.evidence_sha256")
    if not required:
        if value is not None or expected is not None:
            raise ValueError(f"{label} not-run evidence must be null")
        return None
    evidence = _holdout._object(value, f"{label}.evidence")
    if not evidence or expected is None:
        raise ValueError(f"{label} executed evidence must be nonempty and bound")
    if _holdout._canonical_sha256(evidence) != expected:
        raise ValueError(f"{label} evidence digest mismatch")
    return evidence


def _validate_runtime(value: Any, matrix: _matrix.ValidityBreadthMatrixBundle) -> None:
    runtime = _holdout._object(value, "runtime attestation")
    _exact_keys(runtime, {
        "schema_version", "kind", "host_identity_sha256", "python_version",
        "torch_version", "cuda_version", "gpu_inventory",
        "evaluation_device_index", "verifier_image_digest", "gcc_major",
        "deterministic_algorithms", "cublas_workspace_config",
        "cudnn_benchmark",
    }, "runtime attestation")
    if runtime.get("schema_version") != RUNTIME_SCHEMA_VERSION \
            or runtime.get("kind") != RUNTIME_KIND:
        raise ValueError("runtime attestation identity is invalid")
    _holdout._sha256(runtime.get("host_identity_sha256"),
                     "runtime attestation host identity")
    for field in ("python_version", "torch_version", "cuda_version"):
        _holdout._text(runtime.get(field), f"runtime attestation {field}")
    inventory = _holdout._array(runtime.get("gpu_inventory"),
                                "runtime attestation gpu_inventory")
    if len(inventory) != 2:
        raise ValueError("runtime attestation must bind Slate's two V100 GPUs")
    indices: set[int] = set()
    for offset, raw in enumerate(inventory):
        label = f"runtime attestation gpu_inventory[{offset}]"
        gpu = _holdout._object(raw, label)
        _exact_keys(gpu, {"index", "name", "uuid_sha256"}, label)
        index = _nonnegative_int(gpu.get("index"), f"{label}.index")
        if index in indices:
            raise ValueError("runtime attestation GPU indices must be unique")
        indices.add(index)
        name = _holdout._text(gpu.get("name"), f"{label}.name")
        if "V100" not in name.upper():
            raise ValueError("runtime attestation must bind V100 GPUs")
        _holdout._sha256(gpu.get("uuid_sha256"), f"{label}.uuid_sha256")
    device_index = _nonnegative_int(
        runtime.get("evaluation_device_index"),
        "runtime attestation evaluation_device_index")
    if device_index not in indices:
        raise ValueError("runtime evaluation device is absent from GPU inventory")
    if runtime.get("verifier_image_digest") != matrix.verifier_image_digest \
            or runtime.get("gcc_major") != 13:
        raise ValueError("runtime verifier does not match the held GCC-13 image")
    if runtime.get("deterministic_algorithms") is not True \
            or runtime.get("cublas_workspace_config") != ":4096:8" \
            or runtime.get("cudnn_benchmark") is not False:
        raise ValueError("runtime deterministic CUDA posture is incomplete")


def _generation_cases(
    matrix: _matrix.ValidityBreadthMatrixBundle,
) -> tuple[_GenerationCase, ...]:
    cases: list[_GenerationCase] = []
    for row in matrix.axis_b_rows:
        cases.append(_GenerationCase(
            case_id=str(row["case_id"]),
            prompt=str(row["prompt"]),
            prompt_sha256=str(row["prompt_sha256"]),
            family=str(row["family"]),
            stratum="axis_b_in_family_grouped",
            reference_code=str(row["reference_code"]),
        ))
    transfer = {str(row["case_id"]): row for row in matrix.transfer_rows}
    for row in matrix.transfer_rows:
        cases.append(_GenerationCase(
            case_id=str(row["case_id"]),
            prompt=str(row["prompt"]),
            prompt_sha256=str(row["prompt_sha256"]),
            family=str(row["family"]),
            stratum=str(row["stratum"]),
            reference_code=str(row["reference_code"]),
        ))
    for paraphrase in matrix.paraphrase_rows:
        anchor = transfer[str(paraphrase["anchor_case_id"])]
        for variant in paraphrase["variants"]:
            cases.append(_GenerationCase(
                case_id=str(variant["variant_id"]),
                prompt=str(variant["prompt"]),
                prompt_sha256=str(variant["prompt_sha256"]),
                family=str(paraphrase["family"]),
                stratum="paraphrase_variant",
                reference_code=str(anchor["reference_code"]),
            ))
    if _holdout._canonical_sha256([case.case_id for case in cases]) != \
            matrix.generation_case_order_sha256:
        raise ValueError("matrix generation case projection changed")
    return tuple(cases)


def _repair_cases(
    matrix: _matrix.ValidityBreadthMatrixBundle,
) -> tuple[_RepairCase, ...]:
    axis = {str(row["case_id"]): row for row in matrix.axis_b_rows}
    cases: list[_RepairCase] = []
    for row in matrix.repair_rows:
        source = axis[str(row["source_case_id"])]
        spans = tuple(
            (
                int(_holdout._object(span, "repair mutation span")["start_byte"]),
                int(_holdout._object(span, "repair mutation span")["end_byte"]),
            )
            for span in _holdout._array(
                row["mutation_spans"], "repair mutation spans")
        )
        cases.append(_RepairCase(
            case_id=str(row["case_id"]),
            prompt=str(row["repair_prompt"]),
            prompt_sha256=str(row["repair_prompt_sha256"]),
            mode=str(row["mode"]),
            rejected_code=str(source["rejected_code"]),
            reference_code=str(source["reference_code"]),
            mutation_spans=spans,
        ))
    if _holdout._canonical_sha256([case.case_id for case in cases]) != \
            matrix.repair_case_order_sha256:
        raise ValueError("matrix repair case projection changed")
    return tuple(cases)


def _validate_layers(value: Any, label: str) -> tuple[str | None, bool]:
    layers = _holdout._object(value, f"{label}.layers")
    _exact_keys(layers, set(LAYER_ORDER), f"{label}.layers")
    failed_outcome: str | None = None
    complete = True
    stopped = False
    for layer_name in LAYER_ORDER:
        layer_label = f"{label}.layers.{layer_name}"
        layer = _holdout._object(layers.get(layer_name), layer_label)
        _exact_keys(layer, {"status", "evidence", "evidence_sha256"}, layer_label)
        status = layer.get("status")
        if status not in LAYER_STATUSES:
            raise ValueError(f"{layer_label}.status is invalid")
        _evidence(
            layer.get("evidence"), layer.get("evidence_sha256"), layer_label,
            required=status != "not_run")
        if stopped and status != "not_run":
            raise ValueError(f"{label} verifier layers are not causally ordered")
        if status == "fail":
            failed_outcome = LAYER_FAILURE_OUTCOME[layer_name]
            stopped = True
            complete = False
        elif status == "not_run":
            stopped = True
            complete = False
    return failed_outcome, complete


def _all_layers_not_run(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return all(
        isinstance(value.get(name), Mapping)
        and value[name].get("status") == "not_run"
        for name in LAYER_ORDER
    )


def _validate_infrastructure(value: Any, label: str) -> bool:
    infrastructure = _holdout._object(value, f"{label}.infrastructure")
    _exact_keys(
        infrastructure, {"failed", "evidence", "evidence_sha256"},
        f"{label}.infrastructure")
    failed = infrastructure.get("failed")
    if not isinstance(failed, bool):
        raise ValueError(f"{label}.infrastructure.failed must be boolean")
    _evidence(
        infrastructure.get("evidence"),
        infrastructure.get("evidence_sha256"),
        f"{label}.infrastructure", required=failed)
    return failed


def _completion(
    row: Mapping[str, Any],
    case_id: str,
    prompt: str,
    prompt_sha256: str,
    tokenizer: ReasoningTokenizer,
    matrix: _matrix.ValidityBreadthMatrixBundle,
    label: str,
) -> tuple[str, str, bool, str | None, bool, bool]:
    if row.get("case_id") != case_id:
        raise ValueError(f"{label}.case_id does not match matrix case order")
    if row.get("prompt_sha256") != prompt_sha256:
        raise ValueError(f"{label}.prompt_sha256 does not match the held matrix")
    seeded_prompt = prompt_with_reasoning_seed(
        prompt, tokenizer, matrix.reasoning_format)
    seeded_sha = hashlib.sha256(seeded_prompt.encode("utf-8")).hexdigest()
    if row.get("seeded_prompt_sha256") != seeded_sha:
        raise ValueError(f"{label}.seeded_prompt_sha256 is stale")
    prompt_tokens = len(tokenizer.encode(seeded_prompt))
    if prompt_tokens >= matrix.seq_len:
        raise ValueError(f"{label} prompt leaves no generation budget")
    max_new_tokens = matrix.seq_len - prompt_tokens
    if row.get("prompt_tokens") != prompt_tokens \
            or row.get("max_new_tokens") != max_new_tokens:
        raise ValueError(f"{label} exact remaining-context budget is stale")

    raw_ids = _holdout._array(
        row.get("completion_token_ids"), f"{label}.completion_token_ids")
    ids: list[int] = []
    for index, raw_id in enumerate(raw_ids):
        token_id = _nonnegative_int(raw_id, f"{label}.completion_token_ids[{index}]")
        if token_id >= tokenizer.vocab_size:
            raise ValueError(f"{label}.completion_token_ids[{index}] is out of range")
        ids.append(token_id)
    if len(ids) > max_new_tokens:
        raise ValueError(f"{label} completion exceeds exact remaining-context budget")
    if _holdout._canonical_sha256(ids) != row.get("completion_token_ids_sha256"):
        raise ValueError(f"{label}.completion_token_ids digest mismatch")
    eos_positions = [index for index, token_id in enumerate(ids)
                     if token_id == tokenizer.eos_id]
    if eos_positions and eos_positions != [len(ids) - 1]:
        raise ValueError(f"{label} EOS must occur exactly once at completion end")
    eos_emitted = bool(eos_positions)
    decoded = tokenizer.decode(ids)
    if _bound_string(row, "decoded_completion", label) != decoded:
        raise ValueError(f"{label}.decoded_completion does not match held token IDs")
    _thought, answer, closed = split_seeded_reasoning_completion(decoded)
    answer = answer.strip()
    infrastructure_failed = _validate_infrastructure(
        row.get("infrastructure"), label)
    failed_outcome, layers_complete = _validate_layers(row.get("layers"), label)

    if infrastructure_failed:
        if failed_outcome is not None:
            raise ValueError(f"{label} cannot mix verifier failure and infrastructure failure")
        outcome = "infrastructure_failure"
    elif not eos_emitted:
        if len(ids) != max_new_tokens:
            raise ValueError(f"{label} non-EOS completion must exhaust its exact budget")
        if not _all_layers_not_run(row.get("layers")):
            raise ValueError(f"{label} truncation requires verifier layers to be not_run")
        outcome = "truncation"
    elif not closed or not answer:
        if not _all_layers_not_run(row.get("layers")):
            raise ValueError(f"{label} unauditable completion cannot carry verifier verdicts")
        outcome = "unauditable"
    elif failed_outcome is not None:
        outcome = failed_outcome
    elif layers_complete:
        outcome = "pass"
    else:
        outcome = "unauditable"
    if row.get("outcome") != outcome:
        raise ValueError(
            f"{label}.outcome does not match independently classified outcome {outcome}")
    return decoded, answer, closed, failed_outcome, layers_complete, infrastructure_failed


def _result_rows(
    snapshot: RegularFileSnapshot,
    label: str,
    expected: int,
) -> list[Mapping[str, Any]]:
    value = _holdout._json(snapshot, label)
    rows = _holdout._array(value, label)
    if len(rows) != expected:
        raise ValueError(f"{label} must contain exactly {expected} result rows")
    return [_holdout._object(row, f"{label}[{index}]")
            for index, row in enumerate(rows)]


def _validate_generation_results(
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[_GenerationCase],
    tokenizer: ReasoningTokenizer,
    matrix: _matrix.ValidityBreadthMatrixBundle,
    run_id: str,
) -> tuple[_GenerationObservation, ...]:
    expected_keys = {
        "case_id", "prompt_sha256", "seeded_prompt_sha256", "prompt_tokens",
        "max_new_tokens", "completion_token_ids", "completion_token_ids_sha256",
        "decoded_completion", "decoded_completion_sha256", "infrastructure",
        "layers", "outcome",
    }
    observations: list[_GenerationObservation] = []
    for index, (row, case) in enumerate(zip(rows, cases)):
        label = f"{run_id}.generation_results[{index}]"
        _exact_keys(row, expected_keys, label)
        _decoded, answer, closed, _failed, _complete, infrastructure = _completion(
            row, case.case_id, case.prompt, case.prompt_sha256,
            tokenizer, matrix, label)
        outcome = str(row["outcome"])
        code = answer if closed and answer and not infrastructure else None
        observations.append(_GenerationObservation(case, outcome, code))
    return tuple(observations)


def _parse_repair_answer(answer: str) -> tuple[str, int, int, str] | None:
    try:
        value = json.loads(
            answer,
            object_pairs_hook=lambda pairs: _holdout._reject_duplicate_object_pairs(
                pairs, "repair model payload"),
            parse_constant=lambda item: _holdout._reject_nonfinite_json_constant(
                item, "repair model payload"),
            parse_float=lambda item: _holdout._parse_finite_json_float(
                item, "repair model payload"),
        )
        payload = _holdout._object(value, "repair model payload")
        _exact_keys(payload, {"diagnosis", "repaired_code"}, "repair model payload")
        diagnosis = _holdout._object(payload.get("diagnosis"),
                                    "repair model payload diagnosis")
        _exact_keys(diagnosis, {"defect_class", "start_byte", "end_byte"},
                    "repair model payload diagnosis")
        defect_class = _holdout._text(
            diagnosis.get("defect_class"), "repair model payload defect_class")
        start = _nonnegative_int(
            diagnosis.get("start_byte"), "repair model payload start_byte")
        end = _nonnegative_int(
            diagnosis.get("end_byte"), "repair model payload end_byte")
        repaired = _holdout._text(
            payload.get("repaired_code"), "repair model payload repaired_code")
        if start >= end:
            raise ValueError("repair model payload diagnosis span is empty")
        return defect_class, start, end, repaired
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _validate_repair_results(
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[_RepairCase],
    tokenizer: ReasoningTokenizer,
    matrix: _matrix.ValidityBreadthMatrixBundle,
    run_id: str,
) -> tuple[_RepairObservation, ...]:
    expected_keys = {
        "case_id", "prompt_sha256", "seeded_prompt_sha256", "prompt_tokens",
        "max_new_tokens", "completion_token_ids", "completion_token_ids_sha256",
        "decoded_completion", "decoded_completion_sha256", "infrastructure",
        "layers", "outcome",
    }
    observations: list[_RepairObservation] = []
    for index, (row, case) in enumerate(zip(rows, cases)):
        label = f"{run_id}.repair_results[{index}]"
        _exact_keys(row, expected_keys, label)
        _decoded, answer, closed, _failed, _complete, infrastructure = _completion(
            row, case.case_id, case.prompt, case.prompt_sha256,
            tokenizer, matrix, label)
        parsed = _parse_repair_answer(answer) if closed and not infrastructure else None
        if parsed is None:
            defect_class = None
            start = None
            end = None
            repaired = None
            if row.get("outcome") not in {
                    "truncation", "infrastructure_failure", "unauditable"}:
                raise ValueError(f"{label} auditable verifier outcome lacks repair JSON")
            if row.get("outcome") == "pass":
                raise ValueError(f"{label} invalid repair payload cannot pass")
        else:
            defect_class, start, end, repaired = parsed
            if end > len(case.rejected_code.encode("utf-8")):
                raise ValueError(f"{label} diagnosis span is outside rejected code")
        observations.append(_RepairObservation(
            case=case,
            outcome=str(row["outcome"]),
            defect_class=defect_class,
            diagnosis_start=start,
            diagnosis_end=end,
            repaired_code=repaired,
        ))
    return tuple(observations)


def _family_balanced_rate(rows: Sequence[tuple[str, bool]]) -> float:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for family, passed in rows:
        grouped[family].append(passed)
    if not grouped:
        return 0.0
    return sum(
        sum(values) / len(values) for values in grouped.values()
    ) / len(grouped)


def _levenshtein(left: Sequence[str], right: Sequence[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (left_item != right_item),
            ))
        previous = current
    return previous[-1]


def _normalized_edit_distance(source: str, candidate: str) -> float:
    source_tokens = _matrix.normalized_c_strategy_tokens(source)
    candidate_tokens = _matrix.normalized_c_strategy_tokens(candidate)
    return _levenshtein(source_tokens, candidate_tokens) / max(1, len(source_tokens))


def _off_site_hunks(case: _RepairCase, repaired_code: str) -> int:
    source = case.rejected_code.encode("utf-8")
    candidate = repaired_code.encode("utf-8")
    matcher = difflib.SequenceMatcher(a=source, b=candidate, autojunk=False)
    off_site = 0
    for tag, start, end, _candidate_start, _candidate_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        on_site = any(
            _edit_touches_span(start, end, site_start, site_end)
            for site_start, site_end in case.mutation_spans
        )
        if not on_site:
            off_site += 1
    return off_site


def _edit_touches_span(
    edit_start: int,
    edit_end: int,
    site_start: int,
    site_end: int,
) -> bool:
    """Return whether one rejected-source edit touches one bound target site."""
    if edit_start == edit_end:
        if site_start == site_end:
            return edit_start == site_start
        return site_start <= edit_start <= site_end
    if site_start == site_end:
        return edit_start <= site_start <= edit_end
    return max(edit_start, site_start) < min(edit_end, site_end)


def _diagnosis_overlaps_sites(
    diagnosis_start: int,
    diagnosis_end: int,
    sites: Sequence[tuple[int, int]],
) -> bool:
    """Score one non-empty diagnosis against any canonical mutation site."""
    return any(
        diagnosis_start <= site_start <= diagnosis_end
        if site_start == site_end
        else max(diagnosis_start, site_start) < min(diagnosis_end, site_end)
        for site_start, site_end in sites
    )


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _summarize_run(
    run_id: str,
    generation: Sequence[_GenerationObservation],
    repairs: Sequence[_RepairObservation],
    matrix: _matrix.ValidityBreadthMatrixBundle,
) -> ValidityBreadthRunSummary:
    outcomes = Counter(observation.outcome for observation in generation)
    for outcome in _matrix.OUTCOME_TAXONOMY:
        outcomes.setdefault(outcome, 0)

    primary_rows: dict[str, list[tuple[str, bool]]] = {
        stratum: [] for stratum in _matrix.PRIMARY_VALIDITY_STRATA
    }
    by_case = {observation.case.case_id: observation for observation in generation}
    for observation in generation:
        if observation.case.stratum in {
                "axis_b_in_family_grouped", "unseen_family", "unseen_composition"}:
            primary_rows[observation.case.stratum].append((
                observation.case.family, observation.outcome == "pass"))
    for paraphrase in matrix.paraphrase_rows:
        anchor_id = str(paraphrase["anchor_case_id"])
        variant_ids = [str(variant["variant_id"])
                       for variant in paraphrase["variants"]]
        all_forms_pass = by_case[anchor_id].outcome == "pass" and all(
            by_case[variant_id].outcome == "pass" for variant_id in variant_ids)
        primary_rows["paraphrase_all_forms"].append((
            str(paraphrase["family"]), all_forms_pass))
    validity_rates = {
        stratum: _family_balanced_rate(primary_rows[stratum])
        for stratum in _matrix.PRIMARY_VALIDITY_STRATA
    }

    valid_codes = [
        observation.generated_code
        for observation in generation
        if observation.outcome == "pass" and observation.generated_code is not None
    ]
    fingerprints = [_matrix.strategy_fingerprint(code) for code in valid_codes]
    fingerprint_counts = Counter(fingerprints)
    if fingerprints:
        novel_rate = sum(
            fingerprint not in matrix.training_strategy_fingerprints
            for fingerprint in fingerprints
        ) / len(fingerprints)
        largest_share = max(fingerprint_counts.values()) / len(fingerprints)
    else:
        novel_rate = 0.0
        largest_share = 1.0

    defect_correct = 0
    span_overlap = 0
    repair_passes = 0
    distances: list[float] = []
    excess_distances: list[float] = []
    off_site_hunks = 0
    for observation in repairs:
        case = observation.case
        if observation.defect_class == case.mode:
            defect_correct += 1
        if observation.diagnosis_start is not None \
                and observation.diagnosis_end is not None \
                and _diagnosis_overlaps_sites(
                    observation.diagnosis_start,
                    observation.diagnosis_end,
                    case.mutation_spans):
            span_overlap += 1
        if observation.outcome == "pass" and observation.repaired_code is not None:
            repair_passes += 1
            distance = _normalized_edit_distance(
                case.rejected_code, observation.repaired_code)
            reference_distance = _normalized_edit_distance(
                case.rejected_code, case.reference_code)
            distances.append(distance)
            excess_distances.append(max(0.0, distance - reference_distance))
            off_site_hunks += _off_site_hunks(case, observation.repaired_code)

    repair_count = len(repairs)
    return ValidityBreadthRunSummary(
        run_id=run_id,
        outcome_counts=MappingProxyType(dict(outcomes)),
        validity_rates=MappingProxyType(validity_rates),
        breadth_floor=min(validity_rates.values()),
        valid_output_count=len(fingerprints),
        valid_strategy_count=len(fingerprint_counts),
        valid_novel_strategy_rate=novel_rate,
        largest_valid_strategy_cluster_share=largest_share,
        defect_class_accuracy=defect_correct / repair_count,
        diagnosis_span_overlap_rate=span_overlap / repair_count,
        fresh_validated_repair_rate=repair_passes / repair_count,
        validated_repair_distance_p50=_percentile(distances, 0.50),
        validated_repair_distance_p90=_percentile(distances, 0.90),
        validated_excess_distance_p50=_percentile(excess_distances, 0.50),
        validated_excess_distance_p90=_percentile(excess_distances, 0.90),
        validated_off_site_hunk_count=off_site_hunks,
    )


def _guardrail_checks(
    treatment: ValidityBreadthRunSummary,
    comparison: ValidityBreadthRunSummary,
    prefix: str,
) -> dict[str, bool]:
    checks = {
        f"{prefix}_{stratum}": (
            treatment.validity_rates[stratum] >= comparison.validity_rates[stratum])
        for stratum in _matrix.PRIMARY_VALIDITY_STRATA
    }
    checks[f"{prefix}_breadth_floor"] = (
        treatment.breadth_floor >= comparison.breadth_floor)
    checks[f"{prefix}_novel_strategy_rate"] = (
        treatment.valid_novel_strategy_rate >= comparison.valid_novel_strategy_rate)
    checks[f"{prefix}_largest_strategy_cluster"] = (
        treatment.largest_valid_strategy_cluster_share
        <= comparison.largest_valid_strategy_cluster_share)
    return checks


def _promotion_guardrails(
    summaries: Mapping[str, ValidityBreadthRunSummary],
) -> tuple[Mapping[int, Mapping[str, bool]], bool]:
    base = summaries["unchanged_base"]
    replicates: dict[int, Mapping[str, bool]] = {}
    for seed in _matrix.REQUIRED_TRAINING_SEEDS:
        treatment = summaries[f"seed{seed}_treatment"]
        control = summaries[f"seed{seed}_control"]
        checks = {
            **_guardrail_checks(treatment, control, "vs_control"),
            **_guardrail_checks(treatment, base, "vs_unchanged_base"),
        }
        replicates[seed] = MappingProxyType(checks)
    passed = all(all(checks.values()) for checks in replicates.values())
    return MappingProxyType(replicates), passed


def _run_record(
    value: Any,
    label: str,
    expected: tuple[str, str, int | None, int | None],
    runtime_sha256: str,
    matrix: _matrix.ValidityBreadthMatrixBundle,
) -> Mapping[str, Any]:
    run = _holdout._object(value, label)
    _exact_keys(run, {
        "run_id", "role", "training_seed", "order_position", "checkpoint",
        "sidecar", "tokenizer_sha256", "runtime_sha256",
        "generation_results", "repair_results",
    }, label)
    run_id, role, seed, order_position = expected
    if run.get("run_id") != run_id or run.get("role") != role \
            or run.get("training_seed") != seed \
            or run.get("order_position") != order_position:
        raise ValueError(f"{label} does not match the required counterbalanced run order")
    if run.get("tokenizer_sha256") != matrix.tokenizer_sha256:
        raise ValueError(f"{label} tokenizer does not match the held matrix")
    if run.get("runtime_sha256") != runtime_sha256:
        raise ValueError(f"{label} runtime does not match the held attestation")
    _binding(run.get("checkpoint"), f"{label}.checkpoint")
    _binding(run.get("sidecar"), f"{label}.sidecar")
    _binding(
        run.get("generation_results"), f"{label}.generation_results",
        row_count=GENERATION_ROWS)
    _binding(
        run.get("repair_results"), f"{label}.repair_results",
        row_count=_matrix.REPAIR_ROWS)
    return run


@contextmanager
def load_validity_breadth_report(
    manifest_path: str | os.PathLike[str],
    matrix: _matrix.ValidityBreadthMatrixBundle,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Iterator[ValidityBreadthReportBundle]:
    """Snapshot and consume one complete five-run execution report."""
    root = Path(repo_root if repo_root is not None else os.getcwd()).resolve()
    manifest_abs = Path(os.path.abspath(manifest_path))
    try:
        if os.path.commonpath((str(root), str(manifest_abs))) != str(root):
            raise ValueError("execution report manifest must be inside repository root")
    except ValueError as exc:
        raise ValueError("execution report manifest must be inside repository root") from exc
    if manifest_abs.resolve(strict=False) != manifest_abs:
        raise ValueError("execution report manifest must not traverse symlinks")

    tokenizer = ReasoningTokenizer.from_bytes(
        matrix.tokenizer_bytes, source=matrix.tokenizer_path)
    generation_cases = _generation_cases(matrix)
    repair_cases = _repair_cases(matrix)

    with ExitStack() as stack:
        report_snapshot = stack.enter_context(snapshot_regular_file(
            manifest_abs, label="validity-breadth execution report"))
        _holdout._require_singly_linked(
            report_snapshot, "validity-breadth execution report")
        report = _holdout._object(
            _holdout._json(report_snapshot, "validity-breadth execution report"),
            "validity-breadth execution report")
        _exact_keys(report, {
            "schema_version", "kind", "matrix_sha256", "source_state_sha256",
            "generation_case_order_sha256", "repair_case_order_sha256",
            "runtime", "runs", "automatic_promotion",
        }, "validity-breadth execution report")
        if report.get("schema_version") != SCHEMA_VERSION \
                or report.get("kind") != MANIFEST_KIND:
            raise ValueError("validity-breadth execution report identity is invalid")
        if report.get("matrix_sha256") != matrix.manifest_sha256 \
                or report.get("source_state_sha256") != matrix.source_state_sha256:
            raise ValueError("execution report does not bind the held matrix/source state")
        if report.get("generation_case_order_sha256") != \
                matrix.generation_case_order_sha256 \
                or report.get("repair_case_order_sha256") != \
                matrix.repair_case_order_sha256:
            raise ValueError("execution report case-order binding is stale")
        if report.get("automatic_promotion") is not False:
            raise ValueError("execution reports may not automatically promote a checkpoint")

        runtime_binding = _binding(report.get("runtime"), "runtime")
        runtime_snapshot, _ = _holdout._snapshot_binding(
            stack, root, runtime_binding, "runtime")
        _validate_runtime(_holdout._json(runtime_snapshot, "runtime"), matrix)

        raw_runs = _holdout._array(report.get("runs"), "runs")
        if len(raw_runs) != len(RUN_SPECS):
            raise ValueError("execution report requires exactly five bound runs")
        runs = [
            _run_record(raw, f"runs[{index}]", expected,
                        runtime_snapshot.sha256, matrix)
            for index, (raw, expected) in enumerate(zip(raw_runs, RUN_SPECS))
        ]

        held: list[RegularFileSnapshot] = [runtime_snapshot]
        paths = {manifest_abs, Path(runtime_snapshot.source_path)}
        summaries: dict[str, ValidityBreadthRunSummary] = {}
        for index, run in enumerate(runs):
            run_id = str(run["run_id"])
            snapshots: dict[str, RegularFileSnapshot] = {}
            for field in ("checkpoint", "sidecar", "generation_results", "repair_results"):
                label = f"runs[{index}].{field}"
                snapshot, _ = _holdout._snapshot_binding(
                    stack, root, run[field], label)
                snapshots[field] = snapshot
                held.append(snapshot)
                path = Path(snapshot.source_path)
                if path in paths:
                    raise ValueError("report manifest and every bound artifact must be distinct files")
                paths.add(path)
            if run_id == "unchanged_base":
                if os.path.abspath(snapshots["checkpoint"].source_path) != \
                        os.path.abspath(matrix.base_checkpoint_path) \
                        or snapshots["checkpoint"].sha256 != matrix.base_checkpoint_sha256:
                    raise ValueError("unchanged-base checkpoint does not match the held matrix")
                if os.path.abspath(snapshots["sidecar"].source_path) != \
                        os.path.abspath(matrix.base_sidecar_path) \
                        or snapshots["sidecar"].sha256 != matrix.base_sidecar_sha256:
                    raise ValueError("unchanged-base sidecar does not match the held matrix")

            generation_rows = _result_rows(
                snapshots["generation_results"],
                f"{run_id}.generation_results", GENERATION_ROWS)
            repair_rows = _result_rows(
                snapshots["repair_results"],
                f"{run_id}.repair_results", _matrix.REPAIR_ROWS)
            generation = _validate_generation_results(
                generation_rows, generation_cases, tokenizer, matrix, run_id)
            repairs = _validate_repair_results(
                repair_rows, repair_cases, tokenizer, matrix, run_id)
            summaries[run_id] = _summarize_run(run_id, generation, repairs, matrix)

        replicate_checks, promotion_pass = _promotion_guardrails(summaries)
        yield ValidityBreadthReportBundle(
            manifest_sha256=report_snapshot.sha256,
            matrix_sha256=matrix.manifest_sha256,
            runtime_sha256=runtime_snapshot.sha256,
            run_summaries=MappingProxyType(summaries),
            replicate_guardrails=replicate_checks,
            promotion_guardrails_pass=promotion_pass,
            automatic_promotion=False,
        )

        report_snapshot.assert_unchanged()
        for snapshot in held:
            snapshot.assert_unchanged()
