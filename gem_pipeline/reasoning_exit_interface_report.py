"""Fail-closed raw report consumer for the reasoning-exit/interface factorial.

The consumer never promotes a model.  It joins one frozen experiment definition,
both complete training reports, nine exact model lanes, and all three complete
evaluation packets.  Raw completions remain load-bearing; aggregate counters are
recomputed rather than trusted.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Iterator, Mapping, Sequence

import reasoning_exit_interface_ab as contract
from checkpoint_metadata import (
    CheckpointMetadataError,
    snapshot_checkpoint_bundle,
    snapshot_regular_file,
    training_state_path,
)
from evaluate_model import (
    ModelAuditor,
    load_external_benchmark,
    load_external_outcome,
    load_protected_strict_c_holdout,
)
from run_reasoning_exit_interface_ab import pair_order_sha256


SCHEMA_VERSION = 1
MANIFEST_KIND = "reasoning_exit_interface_raw_report_manifest"
REPORT_STATUS = "raw_evidence"
BENCHMARKS = ("external_v1", "fresh_external", "protected_holdout")
CASE_COUNTS = {
    "external_v1": 16,
    "fresh_external": 16,
    "protected_holdout": 100,
}
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_TRAINING_REPORT_BYTES = 64 * 1024 * 1024
_MAX_EVALUATION_REPORT_BYTES = 256 * 1024 * 1024
_MAX_JSON_INTEGER_DIGITS = 4096


@dataclass(frozen=True)
class EvaluationSummary:
    total: int
    passes: int
    valid_envelopes: int
    declared_symbols: int
    prototype_adherence: int
    taxonomy: Mapping[str, int]


@dataclass(frozen=True)
class ReasoningExitInterfaceReport:
    manifest_sha256: str
    definition_sha256: str
    source_revision: str
    summaries: Mapping[str, Mapping[str, EvaluationSummary]]
    automatic_promotion: bool
    capability_authority: bool
    promotion_authority: bool
    causal_process_credit: bool
    verifier_image_id: str


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _bounded_int(value: str) -> int:
    if len(value.lstrip("-")) > _MAX_JSON_INTEGER_DIGITS:
        raise ValueError("JSON integer exceeds the parser digit bound")
    return int(value)


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite JSON number {value}")
    return result


def _loads(payload: bytes, *, label: str) -> Any:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be UTF-8 JSON") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_bounded_int,
            parse_float=_finite_float,
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} is malformed JSON: {exc}") from exc


def _object(value: Any, *, label: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        got = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{label} keys must be exactly {sorted(keys)}; got {got}")
    return value


def _sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _binding(value: Any, *, label: str) -> dict[str, Any]:
    record = _object(
        value, label=label, keys={"path", "byte_length", "sha256"})
    path = record["path"]
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"{label}.path must be nonempty text")
    if not os.path.isabs(os.path.expanduser(path)):
        raise ValueError(f"{label}.path must be absolute")
    byte_length = record["byte_length"]
    if (
        isinstance(byte_length, bool)
        or not isinstance(byte_length, int)
        or byte_length < 1
    ):
        raise ValueError(f"{label}.byte_length must be a positive integer")
    _sha256(record["sha256"], label=f"{label}.sha256")
    return record


def _expected_run_specs(
    definition: Mapping[str, Any],
) -> list[tuple[str, int | None, str, int | None]]:
    specs: list[tuple[str, int | None, str, int | None]] = [
        ("unchanged_base", None, "unchanged_base", None),
    ]
    experiment = definition["experiment"]
    for seed in experiment["seeds"]:
        for position, arm in enumerate(experiment["arm_orders"][str(seed)]):
            specs.append((f"seed{seed}-{arm}", seed, arm, position))
    return specs


def validate_manifest_document(
    document: Any,
    definition: Mapping[str, Any],
    *,
    definition_file_sha256: str,
) -> dict[str, Any]:
    """Validate and detach one exact 9-run, 27-report evidence manifest."""
    manifest = copy.deepcopy(_object(
        document,
        label="raw report manifest",
        keys={
            "schema_version", "kind", "status", "authority", "source",
            "definition", "definition_sha256", "training_reports", "runs",
        },
    ))
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("raw report manifest schema_version must equal 1")
    if manifest["kind"] != MANIFEST_KIND or manifest["status"] != REPORT_STATUS:
        raise ValueError("raw report manifest kind or status is invalid")
    authority = _object(
        manifest["authority"],
        label="authority",
        keys={
            "diagnostic_only", "automatic_promotion", "capability_authority",
            "promotion_authority", "causal_process_credit",
        },
    )
    expected_authority = {
        "diagnostic_only": True,
        "automatic_promotion": False,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
    }
    if authority != expected_authority:
        raise ValueError("raw report manifest must remain diagnostic and non-authoritative")
    source = _object(
        manifest["source"], label="source", keys={"revision", "clean"})
    if (
        not isinstance(source["revision"], str)
        or _REVISION_RE.fullmatch(source["revision"]) is None
        or source["clean"] is not True
    ):
        raise ValueError("raw report source must bind one clean Git revision")
    definition_binding = _binding(manifest["definition"], label="definition")
    if definition_binding["sha256"] != definition_file_sha256:
        raise ValueError("raw report definition file digest is stale")
    expected_definition_sha256 = contract.definition_sha256(definition)
    if manifest["definition_sha256"] != expected_definition_sha256:
        raise ValueError("raw report canonical definition digest is stale")

    training_reports = _object(
        manifest["training_reports"],
        label="training_reports",
        keys={"7", "11"},
    )
    for seed in ("7", "11"):
        _binding(training_reports[seed], label=f"training_reports.{seed}")

    runs = manifest["runs"]
    expected_specs = _expected_run_specs(definition)
    if not isinstance(runs, list) or len(runs) != len(expected_specs):
        raise ValueError("raw report manifest must contain exactly nine model lanes")
    seen_ids: set[str] = set()
    generated_paths: set[str] = set()
    trained_checkpoint_sha256: set[str] = set()
    for index, (run, expected) in enumerate(zip(runs, expected_specs)):
        record = _object(
            run,
            label=f"runs[{index}]",
            keys={
                "run_id", "seed", "arm", "order_position", "checkpoint",
                "sidecar", "evaluations",
            },
        )
        run_id, seed, arm, position = expected
        if (
            record["run_id"] != run_id
            or record["seed"] != seed
            or record["arm"] != arm
            or record["order_position"] != position
        ):
            raise ValueError(f"runs[{index}] differs from the fixed lane topology")
        if run_id in seen_ids:
            raise ValueError(f"raw report repeats run_id {run_id}")
        seen_ids.add(run_id)
        checkpoint = _binding(record["checkpoint"], label=f"{run_id}.checkpoint")
        sidecar = _binding(record["sidecar"], label=f"{run_id}.sidecar")
        if sidecar["path"] != training_state_path(checkpoint["path"]):
            raise ValueError(f"{run_id} sidecar path is not checkpoint-derived")
        if run_id == "unchanged_base":
            if (
                checkpoint != definition["base"]["checkpoint"]
                or sidecar != definition["base"]["sidecar"]
            ):
                raise ValueError("unchanged base lane differs from the definition")
        else:
            if checkpoint["sha256"] == definition["base"]["checkpoint"]["sha256"]:
                raise ValueError(f"{run_id} checkpoint is byte-identical to the base")
            if checkpoint["sha256"] in trained_checkpoint_sha256:
                raise ValueError("trained lanes reuse one checkpoint digest")
            trained_checkpoint_sha256.add(checkpoint["sha256"])
        evaluations = _object(
            record["evaluations"],
            label=f"{run_id}.evaluations",
            keys=set(BENCHMARKS),
        )
        for benchmark in BENCHMARKS:
            binding = _binding(
                evaluations[benchmark],
                label=f"{run_id}.evaluations.{benchmark}",
            )
            normalized = os.path.normcase(os.path.realpath(binding["path"]))
            if normalized in generated_paths:
                raise ValueError("raw report paths must not alias across lanes")
            generated_paths.add(normalized)
    for seed in ("7", "11"):
        path = os.path.normcase(os.path.realpath(training_reports[seed]["path"]))
        if path in generated_paths:
            raise ValueError("training and evaluation report paths must be distinct")
        generated_paths.add(path)
    return manifest


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _load_jsonl_pair_ids(
    snapshot: Any,
    *,
    label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with snapshot.open_text() as handle:
        for line_number, line in enumerate(handle, start=1):
            if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                raise ValueError(f"{label}:{line_number} exceeds the line bound")
            if not line.strip():
                continue
            row = contract._loads_strict_json(
                line, source=f"{label}:{line_number}")
            contract._paired_row_identity(
                row, label=f"{label}:{line_number}")
            rows.append(row)
    return rows


def validate_training_report(
    report: Any,
    *,
    seed: int,
    definition: Mapping[str, Any],
    definition_file_sha256: str,
    runs_by_id: Mapping[str, Mapping[str, Any]],
    datasets: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Replay one complete four-arm training report."""
    value = copy.deepcopy(_object(
        report,
        label=f"seed-{seed} training report",
        keys={
            "arm_order", "arms", "base_state_sha256", "definition_sha256",
            "dry_run", "seed", "authority", "definition_file_sha256",
            "device", "mode", "source_revision", "verified_precommit",
        },
    ))
    experiment = definition["experiment"]
    expected_order = experiment["arm_orders"][str(seed)]
    if value["seed"] != seed or value["arm_order"] != expected_order:
        raise ValueError(f"seed-{seed} training report has the wrong arm order")
    if (
        value["dry_run"] is not False
        or value["mode"] != "train"
        or value["authority"] != "diagnostic_only"
        or value["verified_precommit"] is not True
        or not isinstance(value["device"], str)
        or not value["device"].startswith("cuda")
    ):
        raise ValueError(f"seed-{seed} training report is not a real CUDA run")
    if (
        value["definition_sha256"] != contract.definition_sha256(definition)
        or value["definition_file_sha256"] != definition_file_sha256
        or value["source_revision"] != definition["source"]["revision"]
    ):
        raise ValueError(f"seed-{seed} training report definition binding drifted")
    _sha256(value["base_state_sha256"], label="base_state_sha256")
    arms = value["arms"]
    if not isinstance(arms, list) or len(arms) != 4:
        raise ValueError(f"seed-{seed} training report must contain four arms")
    initial_states: set[str] = set()
    final_states: set[str] = set()
    training = experiment["training"]
    batch_size = training["batch_size"]
    epochs = training["epochs"]
    updates = training["updates"]
    batches_per_epoch = updates // epochs
    if updates != epochs * batches_per_epoch:
        raise ValueError("definition updates do not divide across epochs")
    for position, (arm_record, arm) in enumerate(zip(arms, expected_order)):
        record = _object(
            arm_record,
            label=f"seed-{seed}.{arm}",
            keys={
                "arm", "completed_updates", "dataset", "dry_run",
                "final_state_sha256", "initial_state_sha256", "loss_profile",
                "order_sha256_by_epoch", "seed", "steps", "checkpoint",
                "checkpoint_sha256", "sidecar", "sidecar_sha256",
            },
        )
        arm_spec = experiment["arms"][arm]
        if (
            record["arm"] != arm
            or record["seed"] != seed
            or record["dataset"] != arm_spec["dataset"]
            or record["loss_profile"] != arm_spec["loss_profile"]
            or record["dry_run"] is not False
            or record["completed_updates"] != updates
        ):
            raise ValueError(f"seed-{seed}.{arm} training geometry drifted")
        initial = _sha256(
            record["initial_state_sha256"],
            label=f"seed-{seed}.{arm}.initial_state_sha256",
        )
        final = _sha256(
            record["final_state_sha256"],
            label=f"seed-{seed}.{arm}.final_state_sha256",
        )
        if final == initial:
            raise ValueError(f"seed-{seed}.{arm} did not change model state")
        initial_states.add(initial)
        final_states.add(final)
        run = runs_by_id[f"seed{seed}-{arm}"]
        if (
            record["checkpoint"] != run["checkpoint"]["path"]
            or record["checkpoint_sha256"] != run["checkpoint"]["sha256"]
            or record["sidecar"] != run["sidecar"]["path"]
            or record["sidecar_sha256"] != run["sidecar"]["sha256"]
        ):
            raise ValueError(f"seed-{seed}.{arm} published artifacts drifted")
        rows = datasets[arm_spec["dataset"]]
        expected_order_digests = [
            pair_order_sha256(rows, seed=seed, epoch=epoch)
            for epoch in range(epochs)
        ]
        if record["order_sha256_by_epoch"] != expected_order_digests:
            raise ValueError(f"seed-{seed}.{arm} pair order digests drifted")
        steps = record["steps"]
        if not isinstance(steps, list) or len(steps) != updates:
            raise ValueError(f"seed-{seed}.{arm} step evidence is incomplete")
        observed_coordinates: set[tuple[int, int]] = set()
        for step_index, step in enumerate(steps):
            step_record = _object(
                step,
                label=f"seed-{seed}.{arm}.steps[{step_index}]",
                keys={
                    "active_width", "batch", "epoch", "gradient_norm",
                    "loss", "pair_ids",
                },
            )
            epoch = step_record["epoch"]
            batch = step_record["batch"]
            active_width = step_record["active_width"]
            if (
                isinstance(epoch, bool)
                or not isinstance(epoch, int)
                or not 0 <= epoch < epochs
                or isinstance(batch, bool)
                or not isinstance(batch, int)
                or not 0 <= batch < batches_per_epoch
                or isinstance(active_width, bool)
                or not isinstance(active_width, int)
                or not 0 < active_width <= definition["base"]["architecture"]["seq_len"]
                or (epoch, batch) in observed_coordinates
            ):
                raise ValueError(f"seed-{seed}.{arm} has invalid step coordinates")
            observed_coordinates.add((epoch, batch))
            _finite_number(
                step_record["gradient_norm"],
                label=f"seed-{seed}.{arm}.gradient_norm",
            )
            _finite_number(step_record["loss"], label=f"seed-{seed}.{arm}.loss")
            pair_ids = step_record["pair_ids"]
            if (
                not isinstance(pair_ids, list)
                or not pair_ids
                or len(pair_ids) > batch_size
                or any(not isinstance(item, str) or not item for item in pair_ids)
            ):
                raise ValueError(f"seed-{seed}.{arm} has invalid step pair IDs")
        expected_coordinates = {
            (epoch, batch)
            for epoch in range(epochs)
            for batch in range(batches_per_epoch)
        }
        if observed_coordinates != expected_coordinates:
            raise ValueError(f"seed-{seed}.{arm} step coordinates are incomplete")
        for epoch in range(epochs):
            observed_pair_ids = [
                pair_id
                for step in steps
                if step["epoch"] == epoch
                for pair_id in step["pair_ids"]
            ]
            expected_indices = sorted(
                range(len(rows)),
                key=lambda index: (
                    hashlib.sha256(
                        f"{seed}:{epoch}:{rows[index]['pair_id']}".encode("utf-8")
                    ).digest(),
                    rows[index]["pair_id"],
                    index,
                ),
            )
            expected_pair_ids = [rows[index]["pair_id"] for index in expected_indices]
            if observed_pair_ids != expected_pair_ids:
                raise ValueError(f"seed-{seed}.{arm} step pair order drifted")
    if initial_states != {value["base_state_sha256"]}:
        raise ValueError(f"seed-{seed} arms did not initialize from one base state")
    if len(final_states) != 4:
        raise ValueError(f"seed-{seed} arms do not contain four distinct final states")
    return value


def validate_training_report_cohort(
    reports: Mapping[int, Mapping[str, Any]],
) -> None:
    """Require both seeds to share one base and produce eight distinct states."""
    if set(reports) != {7, 11}:
        raise ValueError("training report cohort must contain exactly seeds 7 and 11")
    base_states = {str(value["base_state_sha256"]) for value in reports.values()}
    final_states = [
        str(arm["final_state_sha256"])
        for value in reports.values()
        for arm in value["arms"]
    ]
    if len(base_states) != 1:
        raise ValueError("training reports do not share one exact base model state")
    if len(set(final_states)) != 8 or any(
            state in base_states for state in final_states):
        raise ValueError("training cohort does not contain eight distinct trained states")


_COMPILE_INTERFACE_FAILURES = {
    "compilation", "compile_error", "empty_response", "interface_mismatch",
    "missing_entrypoint", "link_error", "malformed_reasoning_envelope",
}


def _outcome_for_detail(detail: Mapping[str, Any]) -> str:
    verification = detail.get("verification")
    if not isinstance(verification, dict):
        verification = {}
    failure_kind = str(verification.get("failure_kind") or "").lower()
    errors = verification.get("errors")
    error_items = errors if isinstance(errors, list) else []
    diagnostic = " ".join(str(item) for item in error_items).lower()
    combined = f"{failure_kind} {diagnostic}"
    if detail.get("auditable") is not True:
        return "unauditable"
    if detail.get("truncated") is True:
        return "truncation"
    if detail.get("success") is True:
        return "pass"
    if any(marker in combined for marker in (
            "infrastructure", "sandbox unavailable", "docker unavailable",
            "verifier unavailable", "oracle unavailable", "infra_error",
            "timeout", "transport")):
        return "verifier_infrastructure"
    if (
        failure_kind in _COMPILE_INTERFACE_FAILURES
        or "compil" in failure_kind
        or "link" in failure_kind
        or "interface" in failure_kind
    ):
        return "compile_interface"
    return "semantic"


def _interface_taxonomy(details: Sequence[Mapping[str, Any]]) -> dict[str, int]:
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
        valid = (
            isinstance(envelope, dict)
            and envelope.get("present") is True
            and envelope.get("valid") is True
            and envelope.get("closed") is True
            and envelope.get("status") == "valid"
        )
        counts["valid_envelope" if valid else "invalid_envelope"] += 1
        interface = detail.get("declared_interface")
        symbol = (
            isinstance(interface, dict)
            and interface.get("declared_symbol_adheres") is True
        )
        prototype = (
            isinstance(interface, dict)
            and interface.get("prototype_adheres") is True
        )
        if prototype and not symbol:
            raise ValueError("prototype adherence passed without symbol adherence")
        counts[
            "declared_symbol_adheres" if symbol
            else "declared_symbol_mismatch"] += 1
        counts["prototype_adheres" if prototype else "prototype_mismatch"] += 1
        extraction = detail.get("answer_extraction")
        if (
            isinstance(extraction, dict)
            and extraction.get("later_code_extraction") is True
        ):
            counts["forbidden_later_code_extraction"] += 1
    return counts


def _recompute_raw_annotations(
    response: str,
    expected_row: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Derive governed envelope, extraction, and ABI evidence from raw text."""
    body, envelope = ModelAuditor._split_response_envelope(response)
    if envelope["valid"] is not True:
        return envelope, None, None
    code, extraction = ModelAuditor._extract_answer_code_with_policy(
        body, extract_later_code=False)
    declared = (
        None
        if code is None
        else ModelAuditor._declared_interface(code, dict(expected_row))
    )
    return envelope, extraction, declared


def _expected_report_fields(benchmark: str) -> tuple[str, str, str, str]:
    if benchmark == "external_v1":
        return (
            "external_benchmark",
            "external_benchmark_run_authority",
            "external_failure_taxonomy",
            "external_outcome",
        )
    if benchmark == "fresh_external":
        return (
            "external_outcome",
            "external_outcome_run_authority",
            "external_outcome_failure_taxonomy",
            "sealed_outcome",
        )
    if benchmark == "protected_holdout":
        return (
            "protected_holdout",
            "protected_holdout_run_authority",
            "protected_holdout_failure_taxonomy",
            "protected_outcome",
        )
    raise ValueError(f"unknown reasoning-exit benchmark {benchmark!r}")


def validate_evaluation_report(
    report: Any,
    *,
    benchmark: str,
    run: Mapping[str, Any],
    definition: Mapping[str, Any],
    expected_rows: Sequence[Mapping[str, Any]],
    source_revision: str,
) -> tuple[dict[str, Any], EvaluationSummary, str]:
    """Recompute one complete raw evaluator report and its authority joins."""
    if not isinstance(report, dict):
        raise ValueError(f"{run['run_id']}.{benchmark} report must be an object")
    if "supplemental_pass_at_k" in report:
        raise ValueError("sampled pass@k cannot substitute for the frozen greedy result")
    descriptor_key, authority_key, taxonomy_key, detail_outcome_key = (
        _expected_report_fields(benchmark))
    required = {
        "accuracy", "auditable", "complete_case_identity_join",
        "complete_truncation_evidence", "details", descriptor_key,
        authority_key, taxonomy_key, "raw_accuracy", "raw_success_count",
        "reasoning_envelope_summary", "skipped_no_testbench", "success_count",
        "total", "truncated_count", "truncated_failures",
        "declared_interface_taxonomy",
    }
    if not required.issubset(report) or any(
            key in report for key in (
                "automatic_promotion", "capability_authority",
                "capability_run_authority", "capability_failure_taxonomy",
                "promotion_authority", "causal_process_credit")):
        raise ValueError(
            f"{run['run_id']}.{benchmark} lacks the diagnostic report schema")
    value = copy.deepcopy(report)
    expected_count = CASE_COUNTS[benchmark]
    if len(expected_rows) != expected_count:
        raise ValueError(f"{benchmark} expected row inventory is incomplete")
    if (
        value["total"] != expected_count
        or value["auditable"] != expected_count
        or value["skipped_no_testbench"] != 0
        or value["complete_case_identity_join"] is not True
        or value["complete_truncation_evidence"] is not True
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} is partial or unauditable")
    details = value["details"]
    if not isinstance(details, list) or len(details) != expected_count:
        raise ValueError(f"{run['run_id']}.{benchmark} detail coverage is incomplete")
    expected_case_ids = [row["case_id"] for row in expected_rows]
    observed_case_ids: list[str] = []
    outcomes = {
        "pass": 0,
        "compile_interface": 0,
        "semantic": 0,
        "truncation": 0,
        "verifier_infrastructure": 0,
        "unauditable": 0,
    }
    truncated_count = 0
    truncated_failures = 0
    raw_success_count = 0
    envelope_statuses: dict[str, int] = {}
    envelope_present = 0
    envelope_malformed = 0
    for index, (detail, expected_case_id, expected_row) in enumerate(
            zip(details, expected_case_ids, expected_rows)):
        if not isinstance(detail, dict):
            raise ValueError(f"{run['run_id']}.{benchmark} detail {index} is malformed")
        case_id = detail.get("case_id")
        if not isinstance(case_id, str) or case_id != expected_case_id:
            raise ValueError(f"{run['run_id']}.{benchmark} case order drifted")
        observed_case_ids.append(case_id)
        if (
            detail.get("generated") is not True
            or detail.get("auditable") is not True
            or not isinstance(detail.get("success"), bool)
            or not isinstance(detail.get("truncated"), bool)
            or not isinstance(detail.get("model_response"), str)
            or not isinstance(detail.get("verification"), dict)
            or detail["verification"].get("success") is not detail["success"]
        ):
            raise ValueError(f"{run['run_id']}.{benchmark} detail {case_id} is incomplete")
        envelope, extraction, declared = _recompute_raw_annotations(
            detail["model_response"], expected_row)
        if detail.get("reasoning_envelope") != envelope:
            raise ValueError(
                f"{run['run_id']}.{benchmark} raw reasoning envelope drifted")
        if detail.get("answer_extraction") != extraction:
            raise ValueError(
                f"{run['run_id']}.{benchmark} raw answer extraction drifted")
        if detail.get("declared_interface") != declared:
            raise ValueError(
                f"{run['run_id']}.{benchmark} raw declared interface drifted")
        outcome = _outcome_for_detail(detail)
        if detail.get(detail_outcome_key) != outcome:
            raise ValueError(f"{run['run_id']}.{benchmark} outcome taxonomy drifted")
        outcomes[outcome] += 1
        if detail["success"]:
            raw_success_count += 1
        if detail["truncated"]:
            truncated_count += 1
            if not detail["success"]:
                truncated_failures += 1
        envelope = detail.get("reasoning_envelope")
        status = (
            str(envelope.get("status"))
            if isinstance(envelope, dict) else "not_generated")
        envelope_statuses[status] = envelope_statuses.get(status, 0) + 1
        if isinstance(envelope, dict) and envelope.get("present") is True:
            envelope_present += 1
        if isinstance(envelope, dict) and envelope.get("valid") is False:
            envelope_malformed += 1
        extraction = detail.get("answer_extraction")
        if (
            isinstance(extraction, dict)
            and extraction.get("later_code_extraction") is True
            and outcome != "compile_interface"
        ):
            raise ValueError("forbidden later-code extraction did not fail interface")
    if len(set(observed_case_ids)) != expected_count:
        raise ValueError(f"{run['run_id']}.{benchmark} repeats a case identity")
    if value[taxonomy_key] != outcomes:
        raise ValueError(f"{run['run_id']}.{benchmark} aggregate taxonomy drifted")
    interfaces = _interface_taxonomy(details)
    if (
        value["declared_interface_taxonomy"] != interfaces
        or interfaces["forbidden_later_code_extraction"] != 0
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} interface taxonomy drifted")
    envelope_summary = {
        "present": envelope_present,
        "malformed": envelope_malformed,
        "status_counts": dict(sorted(envelope_statuses.items())),
    }
    if value["reasoning_envelope_summary"] != envelope_summary:
        raise ValueError(f"{run['run_id']}.{benchmark} envelope summary drifted")
    if (
        value["success_count"] != outcomes["pass"]
        or _finite_number(value["accuracy"], label="accuracy")
        != outcomes["pass"] / expected_count
        or value["raw_success_count"] != raw_success_count
        or _finite_number(value["raw_accuracy"], label="raw_accuracy")
        != raw_success_count / expected_count
        or value["truncated_count"] != truncated_count
        or value["truncated_failures"] != truncated_failures
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} aggregate counts drifted")

    descriptor = value[descriptor_key]
    if not isinstance(descriptor, dict):
        raise ValueError(f"{run['run_id']}.{benchmark} packet descriptor is malformed")
    definition_evaluation = definition["evaluation"]
    if benchmark == "external_v1":
        expected_certificate = definition_evaluation["external_v1"]["certificate"]
        if (
            descriptor.get("operator_certificate_sha256")
            != expected_certificate["sha256"]
            or descriptor.get("operator_certificate_byte_length")
            != expected_certificate["byte_length"]
            or descriptor.get("case_count") != expected_count
            or descriptor.get("complete_packet") is not True
            or descriptor.get("promotion_authority") is not False
        ):
            raise ValueError("external-v1 report packet binding drifted")
    elif benchmark == "fresh_external":
        expected_certificate = definition_evaluation["fresh_external"]["certificate"]
        if (
            descriptor.get("certificate_sha256") != expected_certificate["sha256"]
            or descriptor.get("certificate_byte_length")
            != expected_certificate["byte_length"]
            or descriptor.get("case_count") != expected_count
            or descriptor.get("complete_packet") is not True
            or descriptor.get("capability_authority") is not False
            or descriptor.get("promotion_authority") is not False
            or descriptor.get("causal_process_credit") is not False
        ):
            raise ValueError("fresh-external report packet binding drifted")
    else:
        expected_certificate = definition_evaluation["protected_holdout"]["manifest"]
        if (
            descriptor.get("certificate_sha256") != expected_certificate["sha256"]
            or descriptor.get("certificate_byte_length")
            != expected_certificate["byte_length"]
            or descriptor.get("case_count") != expected_count
            or descriptor.get("complete_holdout") is not True
            or descriptor.get("capability_authority") is not False
            or descriptor.get("promotion_authority") is not False
            or descriptor.get("causal_process_credit") is not False
        ):
            raise ValueError("protected-holdout report packet binding drifted")

    authority = value[authority_key]
    if not isinstance(authority, dict):
        raise ValueError(f"{run['run_id']}.{benchmark} run authority is malformed")
    if any(authority.get(field) is not False for field in (
            "benchmark_promotion_authority", "capability_authority",
            "promotion_authority", "causal_process_credit")):
        raise ValueError(f"{run['run_id']}.{benchmark} claims forbidden authority")
    if (
        authority.get("source_revision") != source_revision
        or authority.get("source_dirty") is not False
        or authority.get("source_state_stable") is not True
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} source state drifted")
    model_inputs = authority.get("model_inputs")
    if not isinstance(model_inputs, dict) or (
        model_inputs.get("checkpoint_sha256") != run["checkpoint"]["sha256"]
        or model_inputs.get("sidecar_sha256") != run["sidecar"]["sha256"]
        or model_inputs.get("tokenizer_sha256")
        != definition["base"]["tokenizer"]["sha256"]
        or model_inputs.get("architecture") != definition["base"]["architecture"]
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} model inputs drifted")
    generation = authority.get("generation")
    decoding = definition_evaluation["decoding"]
    if not isinstance(generation, dict) or any((
        generation.get("greedy") is not True,
        generation.get("temperature") is not None,
        generation.get("top_k") is not None,
        generation.get("max_new_tokens") != decoding["max_new_tokens"],
        generation.get("seq_len") != definition["base"]["architecture"]["seq_len"],
        generation.get("reasoning_format") != "think-v1",
        generation.get("extract_later_code") is not False,
        generation.get("enforce_declared_interface") is not True,
    )):
        raise ValueError(f"{run['run_id']}.{benchmark} generation contract drifted")
    verification = authority.get("verification")
    if not isinstance(verification, dict) or any((
        verification.get("container_mode") is not True,
        verification.get("host_execution") is not False,
        verification.get("gcc_major") != 13,
        verification.get("c_standard") != "c11",
    )):
        raise ValueError(f"{run['run_id']}.{benchmark} verifier authority drifted")
    image_id = verification.get("container_image_id")
    if (
        not isinstance(image_id, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None
    ):
        raise ValueError(f"{run['run_id']}.{benchmark} verifier image is unbound")
    return value, EvaluationSummary(
        total=expected_count,
        passes=outcomes["pass"],
        valid_envelopes=interfaces["valid_envelope"],
        declared_symbols=interfaces["declared_symbol_adheres"],
        prototype_adherence=interfaces["prototype_adheres"],
        taxonomy=outcomes,
    ), image_id


def _hold_binding(
    stack: ExitStack,
    binding: Mapping[str, Any],
    *,
    label: str,
    max_bytes: int | None = None,
) -> Any:
    path = Path(os.path.expanduser(str(binding["path"])))
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} could not be inspected: {exc}") from exc
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or path.resolve(strict=True) != path
    ):
        raise ValueError(f"{label} must be a direct singly linked regular file")
    if before.st_size != binding["byte_length"]:
        raise ValueError(f"{label} byte length differs from its binding")
    if max_bytes is not None and before.st_size > max_bytes:
        raise ValueError(f"{label} exceeds its byte bound")
    try:
        snapshot = stack.enter_context(snapshot_regular_file(path, label=label))
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} could not be held: {exc}") from exc
    if snapshot.sha256 != binding["sha256"]:
        raise ValueError(f"{label} digest differs from its binding")
    snapshot.assert_unchanged()
    return snapshot


def _read_json_snapshot(snapshot: Any, *, label: str, max_bytes: int) -> Any:
    with snapshot.open_binary() as handle:
        payload = handle.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"{label} exceeds its JSON byte bound")
    return _loads(payload, label=label)


def _assert_source_revision_available(repo_root: Path, revision: str) -> None:
    try:
        exists = subprocess.run(
            ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("raw report source revision is unavailable") from exc
    if exists.returncode != 0 or ancestor.returncode != 0:
        raise ValueError("raw report source revision is not an ancestor of HEAD")


def _assert_definition_precedes_report_source(
    repo_root: Path,
    *,
    definition_revision: str,
    report_revision: str,
) -> None:
    """Require the evaluator revision to descend from the frozen definition."""
    try:
        definition_exists = subprocess.run(
            ["git", "cat-file", "-e", f"{definition_revision}^{{commit}}"],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        report_exists = subprocess.run(
            ["git", "cat-file", "-e", f"{report_revision}^{{commit}}"],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        ancestor = subprocess.run(
            [
                "git", "merge-base", "--is-ancestor",
                definition_revision, report_revision,
            ],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("definition-to-report source lineage is unavailable") from exc
    if definition_exists.returncode != 0 or report_exists.returncode != 0:
        raise ValueError("definition-to-report source revision is unavailable")
    if ancestor.returncode != 0:
        raise ValueError(
            "raw report source revision does not descend from the definition source"
        )


def _validate_checkpoint_sidecar(
    run: Mapping[str, Any],
    *,
    definition: Mapping[str, Any],
) -> None:
    checkpoint = run["checkpoint"]
    sidecar = run["sidecar"]
    try:
        with snapshot_checkpoint_bundle(checkpoint["path"]) as bundle:
            if (
                bundle.checkpoint_sha256 != checkpoint["sha256"]
                or bundle.sidecar_sha256 != sidecar["sha256"]
                or bundle.run_config is None
            ):
                raise ValueError(f"{run['run_id']} checkpoint bundle is stale")
            config = dict(bundle.run_config)
    except CheckpointMetadataError as exc:
        raise ValueError(f"{run['run_id']} checkpoint bundle is invalid: {exc}") from exc
    architecture = definition["base"]["architecture"]
    for field, expected in architecture.items():
        if config.get(field) != expected:
            raise ValueError(f"{run['run_id']} sidecar architecture drifted at {field}")
    if run["run_id"] == "unchanged_base":
        if (
            config.get("tokenizer_sha256")
            != definition["base"]["tokenizer"]["sha256"]
            or config.get("reasoning_format") != "think-v1"
        ):
            raise ValueError("unchanged base sidecar semantics drifted")
        return
    arm = run["arm"]
    seed = run["seed"]
    arm_spec = definition["experiment"]["arms"][arm]
    dataset = definition["datasets"][arm_spec["dataset"]]
    training = definition["experiment"]["training"]
    expected = {
        "mode": "reasoning_exit_interface_ab",
        "stage": "reasoning_exit_interface_ab",
        "experiment_definition_sha256": contract.definition_sha256(definition),
        "experiment_source_revision": definition["source"]["revision"],
        "base_checkpoint_sha256": definition["base"]["checkpoint"]["sha256"],
        "arm": arm,
        "seed": seed,
        "dataset": dataset["jsonl"]["path"],
        "jsonl_sha256": dataset["jsonl"]["sha256"],
        "tokenizer": definition["base"]["tokenizer"]["path"],
        "tokenizer_manifest": definition["base"]["tokenizer_manifest"]["path"],
        "tokenizer_manifest_sha256": (
            definition["base"]["tokenizer_manifest"]["sha256"]),
        "tokenizer_sha256": definition["base"]["tokenizer"]["sha256"],
        "reasoning_format": "think-v1",
        "optimizer": "adamw-v1",
        "adamw_weight_decay": 0.01,
        "adamw_betas": [0.9, 0.999],
        "adamw_eps": 1e-8,
        "gradient_clip_norm": 1.0,
        "epochs": training["epochs"],
        "batch_size": training["batch_size"],
        "updates": training["updates"],
        "learning_rate": training["learning_rate"],
        "loss_profile": arm_spec["loss_profile"],
        "boundary_multiplier": (
            definition["experiment"]["boundary_loss"]["multiplier"]
            if arm_spec["loss_profile"] == "boundary-v1" else None),
        "deterministic_algorithms": True,
    }
    for field, expected_value in expected.items():
        if config.get(field) != expected_value:
            raise ValueError(f"{run['run_id']} sidecar drifted at {field}")


def _run_map(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(run["run_id"]): run for run in manifest["runs"]}


@contextmanager
def load_reasoning_exit_interface_report(
    manifest_path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None = None,
    definition_repo_root: str | os.PathLike[str] | None = None,
) -> Iterator[ReasoningExitInterfaceReport]:
    """Load, replay, and hold one complete factorial evidence packet.

    ``repo_root`` supplies the report-consumer Git lineage.  A distinct
    ``definition_repo_root`` may name the exact clean worktree frozen by the
    experiment definition when the evaluator was added in a later commit.
    """
    root = (
        Path(__file__).resolve().parent.parent
        if repo_root is None
        else Path(repo_root).expanduser().resolve(strict=True)
    )
    definition_root = (
        root
        if definition_repo_root is None
        else Path(definition_repo_root).expanduser().resolve(strict=True)
    )
    manifest_absolute = Path(os.path.abspath(os.path.expanduser(
        os.fspath(manifest_path))))
    with ExitStack() as stack:
        manifest_stat = os.lstat(manifest_absolute)
        manifest_binding = {
            "path": os.fspath(manifest_absolute),
            "byte_length": manifest_stat.st_size,
            "sha256": "0" * 64,
        }
        if (
            not stat.S_ISREG(manifest_stat.st_mode)
            or manifest_stat.st_nlink != 1
            or manifest_stat.st_size > _MAX_MANIFEST_BYTES
            or manifest_absolute.resolve(strict=True) != manifest_absolute
        ):
            raise ValueError("raw report manifest must be a bounded singly linked file")
        manifest_snapshot = stack.enter_context(snapshot_regular_file(
            manifest_absolute, label="raw report manifest"))
        manifest_binding["sha256"] = manifest_snapshot.sha256
        manifest_document = _read_json_snapshot(
            manifest_snapshot,
            label="raw report manifest",
            max_bytes=_MAX_MANIFEST_BYTES,
        )
        if not isinstance(manifest_document, dict):
            raise ValueError("raw report manifest must be an object")
        definition_binding = _binding(
            manifest_document.get("definition"), label="definition")
        definition_snapshot = _hold_binding(
            stack,
            definition_binding,
            label="experiment definition",
            max_bytes=1024 * 1024,
        )
        definition = contract.load_definition(
            definition_binding["path"], repo_root=definition_root)
        manifest = validate_manifest_document(
            manifest_document,
            definition,
            definition_file_sha256=definition_snapshot.sha256,
        )
        _assert_source_revision_available(root, manifest["source"]["revision"])
        _assert_definition_precedes_report_source(
            root,
            definition_revision=definition["source"]["revision"],
            report_revision=manifest["source"]["revision"],
        )
        runs = _run_map(manifest)

        dataset_rows: dict[str, list[dict[str, Any]]] = {}
        for dataset_name in ("canonical", "diverse_interface"):
            binding = definition["datasets"][dataset_name]["jsonl"]
            snapshot = _hold_binding(
                stack,
                binding,
                label=f"{dataset_name} treatment dataset",
            )
            rows = _load_jsonl_pair_ids(
                snapshot, label=f"{dataset_name} treatment dataset")
            if len(rows) != definition["datasets"][dataset_name]["row_count"]:
                raise ValueError(f"{dataset_name} treatment row count drifted")
            dataset_rows[dataset_name] = rows

        legacy = definition["datasets"]["legacy_exclusion"]["path"]
        evaluation = definition["evaluation"]
        external_v1_rows, _ = load_external_benchmark(
            evaluation["external_v1"]["certificate"]["path"],
            [legacy],
            repo_root=root,
        )
        fresh_rows, _ = load_external_outcome(
            evaluation["fresh_external"]["certificate"]["path"],
            [legacy],
            repo_root=root,
        )
        protected_rows, _ = load_protected_strict_c_holdout(
            evaluation["protected_holdout"]["manifest"]["path"])
        benchmark_rows = {
            "external_v1": external_v1_rows,
            "fresh_external": fresh_rows,
            "protected_holdout": protected_rows,
        }

        training_reports: dict[int, dict[str, Any]] = {}
        for seed in (7, 11):
            binding = manifest["training_reports"][str(seed)]
            snapshot = _hold_binding(
                stack,
                binding,
                label=f"seed-{seed} training report",
                max_bytes=_MAX_TRAINING_REPORT_BYTES,
            )
            report = _read_json_snapshot(
                snapshot,
                label=f"seed-{seed} training report",
                max_bytes=_MAX_TRAINING_REPORT_BYTES,
            )
            training_reports[seed] = validate_training_report(
                report,
                seed=seed,
                definition=definition,
                definition_file_sha256=definition_snapshot.sha256,
                runs_by_id=runs,
                datasets=dataset_rows,
            )
        validate_training_report_cohort(training_reports)

        for run in manifest["runs"]:
            _hold_binding(
                stack, run["checkpoint"], label=f"{run['run_id']} checkpoint")
            _hold_binding(
                stack, run["sidecar"], label=f"{run['run_id']} sidecar")
            _validate_checkpoint_sidecar(run, definition=definition)

        summaries: dict[str, dict[str, EvaluationSummary]] = {}
        verifier_images: set[str] = set()
        for run in manifest["runs"]:
            run_summaries: dict[str, EvaluationSummary] = {}
            for benchmark in BENCHMARKS:
                binding = run["evaluations"][benchmark]
                snapshot = _hold_binding(
                    stack,
                    binding,
                    label=f"{run['run_id']}.{benchmark} report",
                    max_bytes=_MAX_EVALUATION_REPORT_BYTES,
                )
                report = _read_json_snapshot(
                    snapshot,
                    label=f"{run['run_id']}.{benchmark} report",
                    max_bytes=_MAX_EVALUATION_REPORT_BYTES,
                )
                _validated, summary, image_id = validate_evaluation_report(
                    report,
                    benchmark=benchmark,
                    run=run,
                    definition=definition,
                    expected_rows=benchmark_rows[benchmark],
                    source_revision=manifest["source"]["revision"],
                )
                run_summaries[benchmark] = summary
                verifier_images.add(image_id)
            summaries[run["run_id"]] = run_summaries
        if len(verifier_images) != 1:
            raise ValueError("raw reports do not share one immutable verifier image")
        for snapshot in (
                manifest_snapshot, definition_snapshot):
            snapshot.assert_unchanged()
        yield ReasoningExitInterfaceReport(
            manifest_sha256=manifest_binding["sha256"],
            definition_sha256=manifest["definition_sha256"],
            source_revision=manifest["source"]["revision"],
            summaries=summaries,
            automatic_promotion=False,
            capability_authority=False,
            promotion_authority=False,
            causal_process_credit=False,
            verifier_image_id=next(iter(verifier_images)),
        )


def _summary_document(report: ReasoningExitInterfaceReport) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "reasoning_exit_interface_raw_report_replay",
        "manifest_sha256": report.manifest_sha256,
        "definition_sha256": report.definition_sha256,
        "source_revision": report.source_revision,
        "verifier_image_id": report.verifier_image_id,
        "automatic_promotion": report.automatic_promotion,
        "capability_authority": report.capability_authority,
        "promotion_authority": report.promotion_authority,
        "causal_process_credit": report.causal_process_credit,
        "runs": {
            run_id: {
                benchmark: {
                    "total": summary.total,
                    "passes": summary.passes,
                    "valid_envelopes": summary.valid_envelopes,
                    "declared_symbols": summary.declared_symbols,
                    "prototype_adherence": summary.prototype_adherence,
                    "taxonomy": dict(summary.taxonomy),
                }
                for benchmark, summary in benchmarks.items()
            }
            for run_id, benchmarks in report.summaries.items()
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--repo-root")
    parser.add_argument(
        "--definition-repo-root",
        help="Exact clean Git worktree bound by the frozen definition.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        with load_reasoning_exit_interface_report(
                args.manifest,
                repo_root=args.repo_root,
                definition_repo_root=args.definition_repo_root,
        ) as report:
            output = _summary_document(report)
    except (CheckpointMetadataError, OSError, ValueError) as exc:
        raise SystemExit(f"reasoning-exit report refused: {exc}") from exc
    print(json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
