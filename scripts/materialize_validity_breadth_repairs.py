#!/usr/bin/env python3
"""Build the authenticated Axis-B and repair cases for D-20260808-62.

Audit mode only inspects an existing grouped holdout.  Publication additionally
requires its current-source parent, live source bindings, reconstructed hidden
family testbenches, and a fresh two-sided GCC-13 sandbox certificate.  This
entry point never invokes a verifier, model, generator, or training command.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
GEM_ROOT = ROOT / "gem_pipeline"
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(GEM_ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import holdout_v2 as holdout  # noqa: E402
import axis_b_phase5_ab as axis_split  # noqa: E402
import axis_b_manifest as axis_b_manifest_contract  # noqa: E402
import validity_breadth_matrix as matrix  # noqa: E402
from axis_b_phase5_ab import select_repair_ready_grouped_holdout  # noqa: E402
from checkpoint_metadata import snapshot_regular_file  # noqa: E402
from python_source_closure import (  # noqa: E402
    SOURCE_BINDING_PROFILE,
    axis_b_scope_tasks,
    axis_b_source_paths,
    validate_axis_b_source_bindings,
)
from axis_b_manifest import validate_manifest_authority  # noqa: E402
from tokenizer import ReasoningTokenizer  # noqa: E402


ARTIFACT_SCHEMA = "validity-breadth-axis-b-repairs-v3"
CERTIFICATE_SCHEMA = "validity-breadth-axis-b-certificate-v4"
CERTIFICATION_CONTEXT_SCHEMA = \
    "validity-breadth-axis-b-certification-context-v2"
CERTIFICATION_RECONCILIATION_PROFILE = \
    "axis-b-certificate-complete-two-sided-retry-v1"
CERTIFICATION_RETRYABLE_FAILURE_KINDS = \
    axis_b_manifest_contract.REFERENCE_RETRYABLE_FAILURE_KINDS
CERTIFICATION_MAX_RETRIES_AFTER_INITIAL = 2
DIAGNOSIS_CONTRACT = matrix.REPAIR_DIAGNOSIS_CONTRACT
DIAGNOSIS_CONTRACT_SHA256 = matrix.REPAIR_DIAGNOSIS_CONTRACT_SHA256
CONCLUSIVE_REPAIR_FAILURE_KIND = "testbench_rejection"
_ADMISSION_REQUIRED_KEYS = {
    "admitted", "verification", "reasoning", "adequacy", "discrimination",
}
_ADMISSION_OPTIONAL_KEYS = {
    "discrimination_strength", "spec_evidence", "spec_judge_verdict",
    "thought_verdict", "test_evolution",
}
_VERIFICATION_PUBLIC_KEYS = {
    "success", "failure_kind", "execution_attempted", "layers", "errors",
}
_VERIFICATION_PRIVATE_KEYS = {
    "_completion_nonce", "_binding_proof_binary",
    "_binding_completion_nonce",
}
_F6_BOUNDARY_KEYS = {
    ("int", "add"), ("int", "mul"), ("int", "cube"),
    ("int", "factorial"), ("int", "shl"), ("long", "mul"),
    ("long", "factorial"), ("int", "neg"), ("long", "neg"),
    ("int", "div"), ("long", "div"),
}
_DISCRIMINATION_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_DISCRIMINATION_LINE_COMMENT = re.compile(r"//[^\n]*")
_DISCRIMINATION_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')
_DISCRIMINATION_CHAR_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'")
_DISCRIMINATION_EXPECTED_RE = re.compile(
    r"assert\s*\([^;]*?==\s*(?:\(\s*\w[\w\s]*\)\s*)?"
    r"(-?\s*(?:0[xX][0-9a-fA-F]+|\d+))")
_TEST_EVOLUTION_BASE_COUNTER_FIELDS = {
    "requested", "clear", "findings", "inconclusive", "unassessed",
}
_TEST_EVOLUTION_GATE_COUNTER_FIELDS = {
    "coverage_gaps", "rounds_truncated", "seed_literals_truncated",
    "signature_type_mismatch", "unresolved_reachable_helper_edges",
    "unresolved_reachable_helper_profiles",
    "ignored_nonoverflow_division_expressions",
    "unresolved_division_operand_roles", "unresolved_division_expressions",
    "unprofiled_division_controls", "division_control_profiles_truncated",
    "unrendered_division_rows", "division_rows_truncated",
    "required_type_inputs_missing", "round_inputs_truncated",
}
_TEST_EVOLUTION_GATE_GAP_FIELDS = (
    _TEST_EVOLUTION_GATE_COUNTER_FIELDS
    - {"coverage_gaps", "ignored_nonoverflow_division_expressions",
       "rounds_truncated"}
)
_TEST_EVOLUTION_PROBE_COUNTER_FIELDS = {
    "active_source_failures", "active_source_policy_blocks",
    "compile_failures", "compile_groups", "completion_failures",
    "execution_attempts", "execution_failures",
    "external_tracer_boundary_authenticated",
    "external_tracer_build_failures", "external_tracer_marker_authenticated",
    "external_tracer_requested", "external_tracer_shstk_locked",
    "external_tracer_symbol_failures",
    "external_tracer_threaded_conclusive_probes",
    "external_tracer_threaded_marker_authenticated",
    "launcher_failures", "link_failures", "link_groups", "split_fallbacks",
    "unrelated_findings",
}
_TEST_EVOLUTION_TRACER_INITIAL_COUNTER_FIELDS = {
    "external_tracer_requested", "external_tracer_marker_authenticated",
    "external_tracer_shstk_locked", "external_tracer_boundary_authenticated",
    "external_tracer_threaded_marker_authenticated",
    "external_tracer_threaded_conclusive_probes",
}
_TEST_EVOLUTION_TRACER_COUNTER_FIELDS = {
    field for field in _TEST_EVOLUTION_PROBE_COUNTER_FIELDS
    if field.startswith("external_tracer_")
}
_TEST_EVOLUTION_TELEMETRY_COUNTER_FIELDS = (
    _TEST_EVOLUTION_BASE_COUNTER_FIELDS
    | _TEST_EVOLUTION_GATE_COUNTER_FIELDS
    | _TEST_EVOLUTION_PROBE_COUNTER_FIELDS
)
_TEST_EVOLUTION_TELEMETRY_BOOL_FIELDS = {
    "deadline_exhausted", "round_materialization_deadline",
    "stopped_conclusively",
}
_TEST_EVOLUTION_TELEMETRY_TEXT_FIELDS = {
    "external_tracer_backend", "process_topology_surface",
}
_RESULT_PREFIX = "__CMODELS_AXIS_B_QUAD__="
_QUAD_WORKER = r"""
import importlib, json, sys
topic, idx, tier = map(int, sys.argv[1:4])
module = importlib.import_module(f"scripts.topic_families.family_topic_{topic}")
family = getattr(module, f"family_topic_{topic}")
print("__CMODELS_AXIS_B_QUAD__=" + json.dumps(family(idx, tier), sort_keys=True))
"""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _parse_c_int_literal(raw: str) -> int | None:
    """Parse the exact integer-literal subset used by admission strength."""
    core = (raw or "").replace(" ", "").rstrip("uUlL")
    if not core:
        return None
    negative = core.startswith("-")
    body = core[1:] if negative else core
    try:
        value = int(body, 8) if re.fullmatch(r"0[0-7]+", body) else int(body, 0)
    except ValueError:
        return None
    return -value if negative else value


def _expected_discrimination_strength(testbench: str) -> int:
    """Independently replay ``admit_c_quad``'s sealed-testbench strength."""
    visible = _DISCRIMINATION_BLOCK_COMMENT.sub(" ", testbench or "")
    visible = _DISCRIMINATION_LINE_COMMENT.sub(" ", visible)
    visible = _DISCRIMINATION_STRING_LITERAL.sub('""', visible)
    visible = _DISCRIMINATION_CHAR_LITERAL.sub("''", visible)
    values = {
        parsed
        for match in _DISCRIMINATION_EXPECTED_RE.finditer(visible)
        if (parsed := _parse_c_int_literal(match.group(1))) is not None
    }
    return len(values)


def _implementation_paths() -> dict[str, Path]:
    return {
        "materializer_sha256": Path(__file__).absolute(),
        "axis_b_manifest_validator_sha256":
            Path(axis_b_manifest_contract.__file__).absolute(),
        "holdout_validator_sha256": Path(holdout.__file__).absolute(),
        "matrix_validator_sha256": Path(matrix.__file__).absolute(),
        "split_selector_sha256": Path(axis_split.__file__).absolute(),
    }


def _certificate_implementation_paths() -> dict[str, Path]:
    """Return every implementation whose bytes a D68 certificate authorizes."""
    return {
        "certificate_builder_sha256":
            Path(__file__).absolute().with_name(
                "build_validity_breadth_axis_b_certificate.py"),
        **_implementation_paths(),
    }


def _validate_certificate_implementation(
    certificate: Mapping[str, Any],
    current: Mapping[str, str],
) -> dict[str, str]:
    """Require a certificate minted under the exact live authority code."""
    implementation = holdout._object(
        certificate.get("implementation"),
        "Axis-B certificate implementation",
    )
    expected_fields = set(_certificate_implementation_paths())
    _exact_keys(
        implementation, expected_fields, "Axis-B certificate implementation")
    validated = {
        field: holdout._sha256(
            implementation.get(field),
            f"Axis-B certificate implementation.{field}",
        )
        for field in sorted(expected_fields)
    }
    if validated != dict(sorted(current.items())):
        raise ValueError("Axis-B certificate implementation binding is stale")
    return validated


def _certification_context(
    *,
    parent_output_sha256: str,
    parent_manifest_sha256: str,
    holdout_sha256: str,
    holdout_manifest_sha256: str,
    implementation: Mapping[str, Any],
    verifier: Mapping[str, Any],
    reconciliation_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive the exact authority context present during entry certification."""
    implementation_value = holdout._object(
        implementation, "Axis-B certification-context implementation")
    expected_implementation = set(_certificate_implementation_paths())
    _exact_keys(
        implementation_value,
        expected_implementation,
        "Axis-B certification-context implementation",
    )
    validated_implementation = {
        field: holdout._sha256(
            implementation_value.get(field),
            f"Axis-B certification-context implementation.{field}",
        )
        for field in sorted(expected_implementation)
    }
    policy = holdout._object(
        reconciliation_policy,
        "Axis-B certification-context reconciliation policy",
    )
    _exact_keys(policy, {
        "profile", "allowed_reference_failure_kinds",
        "max_retries_after_initial", "serial_retries",
        "precommit_aggregate_sha256",
    }, "Axis-B certification-context reconciliation policy")
    if policy.get("profile") != CERTIFICATION_RECONCILIATION_PROFILE \
            or policy.get("allowed_reference_failure_kinds") != sorted(
                CERTIFICATION_RETRYABLE_FAILURE_KINDS) \
            or policy.get("max_retries_after_initial") != \
                CERTIFICATION_MAX_RETRIES_AFTER_INITIAL \
            or policy.get("serial_retries") is not True:
        raise ValueError(
            "Axis-B certification-context reconciliation policy is stale")
    validated_policy = {
        **dict(policy),
        "precommit_aggregate_sha256": holdout._sha256(
            policy.get("precommit_aggregate_sha256"),
            "Axis-B certification-context precommit aggregate",
        ),
    }
    return {
        "schema": CERTIFICATION_CONTEXT_SCHEMA,
        "parent_output_sha256": holdout._sha256(
            parent_output_sha256, "Axis-B certification-context parent output"),
        "parent_manifest_sha256": holdout._sha256(
            parent_manifest_sha256,
            "Axis-B certification-context parent manifest",
        ),
        "holdout_sha256": holdout._sha256(
            holdout_sha256, "Axis-B certification-context holdout"),
        "holdout_manifest_sha256": holdout._sha256(
            holdout_manifest_sha256,
            "Axis-B certification-context holdout manifest",
        ),
        "implementation": validated_implementation,
        "verifier": dict(_validate_verifier(verifier)),
        "reconciliation_policy": validated_policy,
    }


def _validate_certification_context(
    certificate: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> str:
    """Require the certificate context to equal the held minting inputs."""
    context = holdout._object(
        certificate.get("certification_context"),
        "Axis-B certificate certification context",
    )
    _exact_keys(
        context, set(expected), "Axis-B certificate certification context")
    declared = holdout._sha256(
        certificate.get("certification_context_sha256"),
        "Axis-B certificate certification context digest",
    )
    actual = holdout._canonical_sha256(context)
    expected_digest = holdout._canonical_sha256(expected)
    if declared != actual:
        raise ValueError("Axis-B certificate certification context digest is stale")
    if actual != expected_digest:
        raise ValueError("Axis-B certificate certification context binding is stale")
    return declared


def _quad_sha256(value: Mapping[str, Any]) -> str:
    """Hash the complete exact mapping consumed by ``admit_c_quad``."""
    return holdout._canonical_sha256(dict(value))


def _case_quads(
    row: Mapping[str, Any],
    quad: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct the exact reference and negative admission mappings."""
    provenance = holdout._object(
        row.get("provenance"), "Axis-B certification row provenance")
    case_id = _case_id(provenance)
    prompt = str(row.get("prompt", ""))
    reference = str(row.get("reference_code", ""))
    rejected = str(row.get("rejected_code", ""))
    testbench = str(quad.get("testbench", ""))
    if quad.get("instruction") != prompt or quad.get("code") != reference \
            or not prompt.strip() or not reference.strip() \
            or not rejected.strip() or not testbench.strip():
        raise ValueError(
            f"Axis-B case {case_id} does not replay its family quadruplet")
    reference_quad = {
        **dict(quad),
        "instruction": prompt,
        "code": reference,
        "testbench": testbench,
    }
    rejected_quad = {
        **dict(quad),
        "instruction": prompt,
        "code": rejected,
        "testbench": testbench,
    }
    return reference_quad, rejected_quad


def _certification_precommit(
    rows: Sequence[Mapping[str, Any]],
    quads: Mapping[tuple[int, int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """Seal every ordered full admission mapping before verifier activation."""
    entries = []
    seen = set()
    for index, row in enumerate(rows):
        provenance = dict(holdout._object(
            row.get("provenance"),
            f"Axis-B certification precommit row {index} provenance",
        ))
        case_id = _case_id(provenance)
        if case_id in seen:
            raise ValueError("Axis-B certification precommit repeats a case")
        seen.add(case_id)
        group = (
            int(provenance["topic"]), int(provenance["idx"]),
            int(provenance["tier"]),
        )
        if group not in quads:
            raise ValueError(
                f"Axis-B certification precommit lacks quad for {case_id}")
        reference_quad, rejected_quad = _case_quads(row, quads[group])
        entries.append({
            "case_id": case_id,
            "provenance": provenance,
            "reference_quad": reference_quad,
            "reference_quad_sha256": _quad_sha256(reference_quad),
            "rejected_quad": rejected_quad,
            "rejected_quad_sha256": _quad_sha256(rejected_quad),
        })
    return {
        "entries": entries,
        "aggregate_sha256": holdout._canonical_sha256(entries),
    }


def _certification_reconciliation_policy(
    precommit_aggregate_sha256: str,
) -> dict[str, Any]:
    """Return the immutable D68-v4 retry policy bound before execution."""
    return {
        "profile": CERTIFICATION_RECONCILIATION_PROFILE,
        "allowed_reference_failure_kinds": sorted(
            CERTIFICATION_RETRYABLE_FAILURE_KINDS),
        "max_retries_after_initial": CERTIFICATION_MAX_RETRIES_AFTER_INITIAL,
        "serial_retries": True,
        "precommit_aggregate_sha256": holdout._sha256(
            precommit_aggregate_sha256,
            "Axis-B certification precommit aggregate",
        ),
    }


def _snapshot_bytes(snapshot: Any) -> bytes:
    with snapshot.open_binary() as handle:
        return handle.read()


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}")


def _case_id(provenance: Mapping[str, Any]) -> str:
    return (
        f"axis-b-t{provenance['topic']}-i{provenance['idx']}-"
        f"c{provenance['tier']}-{provenance['mode']}"
    )


def _response_code(value: Any, label: str) -> str:
    response = holdout._text(value, label)
    marker = "</think>\n"
    if response.count(marker) != 1:
        raise ValueError(f"{label} must contain one closed think-v1 envelope")
    code = response.split(marker, 1)[1]
    if not code.strip() or "<think>" in code or "</think>" in code:
        raise ValueError(f"{label} has an invalid strict-C response body")
    return code


def _jsonl_records(value: bytes, label: str) -> list[Mapping[str, Any]]:
    try:
        rows = [
            json.loads(
                line,
                object_pairs_hook=lambda pairs: holdout._reject_duplicate_object_pairs(
                    pairs, label),
                parse_constant=lambda item: holdout._reject_nonfinite_json_constant(
                    item, label),
                parse_float=lambda item: holdout._parse_finite_json_float(item, label),
            )
            for line in value.decode("utf-8").splitlines() if line.strip()
        ]
    except (UnicodeDecodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} JSONL is malformed") from exc
    return [holdout._object(row, f"{label}[{index}]")
            for index, row in enumerate(rows)]


def _holdout_rows(
    pair_bytes: bytes,
    manifest: Mapping[str, Any],
    *,
    require_repair_ready: bool = False,
) -> list[dict[str, Any]]:
    if manifest.get("schema") != "axis-b-phase5-holdout-v1":
        raise ValueError("Axis-B holdout manifest schema is invalid")
    rows = _jsonl_records(pair_bytes, "Axis-B holdout")
    if len(rows) != matrix.AXIS_B_ROWS:
        raise ValueError(f"Axis-B holdout must contain {matrix.AXIS_B_ROWS} rows")
    if manifest.get("output_sha256") != _sha256_bytes(pair_bytes) \
            or manifest.get("pair_count") != len(rows):
        raise ValueError("Axis-B holdout output binding is stale")
    provenance = holdout._array(
        manifest.get("accepted_provenance"), "Axis-B holdout provenance")
    if len(provenance) != len(rows):
        raise ValueError("Axis-B holdout provenance count is stale")

    seen: set[tuple[int, int, int, str]] = set()
    groups: set[tuple[int, int, int]] = set()
    modes: Counter[str] = Counter()
    validated = []
    for index, (raw_row, raw_identity) in enumerate(zip(rows, provenance)):
        label = f"Axis-B holdout[{index}]"
        row = holdout._object(raw_row, label)
        _exact_keys(row, {"prompt", "chosen", "rejected"}, label)
        identity = holdout._object(raw_identity, f"{label}.provenance")
        _exact_keys(identity, {"topic", "idx", "tier", "mode"},
                    f"{label}.provenance")
        topic = matrix._nonnegative_int(identity.get("topic"), f"{label}.topic")
        sample_index = matrix._nonnegative_int(identity.get("idx"), f"{label}.idx")
        tier = matrix._nonnegative_int(identity.get("tier"), f"{label}.tier")
        mode = holdout._text(identity.get("mode"), f"{label}.mode")
        if tier > 3 or mode not in matrix.FAILURE_MODES:
            raise ValueError(f"{label} provenance is outside the Axis-B contract")
        identity_key = (topic, sample_index, tier, mode)
        if identity_key in seen:
            raise ValueError("Axis-B holdout contains duplicate provenance")
        seen.add(identity_key)
        groups.add(identity_key[:3])
        modes[mode] += 1
        prompt = holdout._text(row.get("prompt"), f"{label}.prompt")
        reference = _response_code(row.get("chosen"), f"{label}.chosen")
        rejected = _response_code(row.get("rejected"), f"{label}.rejected")
        if reference == rejected:
            raise ValueError(f"{label} valid and rejected code are identical")
        validated.append({
            "prompt": prompt,
            "reference_code": reference,
            "rejected_code": rejected,
            "provenance": dict(identity),
        })
    if len(groups) != matrix.AXIS_B_GROUPS or set(modes) != set(matrix.FAILURE_MODES):
        raise ValueError("Axis-B holdout group or failure-mode coverage is stale")
    derivation = holdout._object(manifest.get("derivation"), "Axis-B derivation")
    kind = derivation.get("kind")
    if kind not in {
            "axis_b_phase5_grouped_split_v1",
            "axis_b_phase5_grouped_split_v2"}:
        raise ValueError("Axis-B holdout derivation is invalid")
    if require_repair_ready and kind != "axis_b_phase5_grouped_split_v2":
        raise ValueError("Axis-B publication requires a repair-ready v2 held split")
    split = holdout._object(derivation.get("split"), "Axis-B grouped split")
    if split.get("seed") != 0 or split.get("holdout_rows") != len(rows) \
            or split.get("holdout_groups") != len(groups):
        raise ValueError("Axis-B grouped split binding is stale")
    declared_counts = split.get("holdout_mode_counts")
    if declared_counts != dict(sorted(modes.items())):
        raise ValueError("Axis-B grouped split mode counts are stale")
    if kind == "axis_b_phase5_grouped_split_v2":
        if split.get("schema") != matrix.REPAIR_READY_SPLIT_SCHEMA \
                or split.get("selection_contract") != \
                    matrix.REPAIR_READY_SPLIT_CONTRACT \
                or split.get("requested_holdout_fraction") != 0.2 \
                or split.get("target_holdout_rows") != matrix.AXIS_B_ROWS \
                or split.get("target_holdout_groups") != matrix.AXIS_B_GROUPS:
            raise ValueError("Axis-B repair-ready split contract is stale")
        selection = holdout._object(
            split.get("repair_selection"), "Axis-B repair selection")
        _exact_keys(selection, {
            "contract", "preference_contract", "baseline_split_sha256",
            "baseline_pool_audit", "churn_initial_lower_bound",
            "infeasible_churn_levels", "churn_proved_minimum",
            "churn_optimal",
            "baseline_holdout_groups", "retained_baseline_groups",
            "added_groups", "removed_groups", "tokenizer_sha256", "seq_len",
            "reasoning_headroom",
            "selected_case_ids", "selected_group_ids", "selected_mode_counts",
            "parent_pool_audit",
        }, "Axis-B repair selection")
        case_ids = [
            holdout._text(value, f"Axis-B selected repair cases[{index}]")
            for index, value in enumerate(holdout._array(
                selection.get("selected_case_ids"),
                "Axis-B selected repair cases"))
        ]
        group_ids = [
            holdout._sha256(value, f"Axis-B selected repair groups[{index}]")
            for index, value in enumerate(holdout._array(
                selection.get("selected_group_ids"),
                "Axis-B selected repair groups"))
        ]
        pool = holdout._object(
            selection.get("parent_pool_audit"), "Axis-B parent repair pool")
        baseline_pool = holdout._object(
            selection.get("baseline_pool_audit"), "Axis-B baseline repair pool")
        actual_case_ids = {_case_id(row["provenance"]) for row in validated}
        actual_group_ids = {
            matrix.source_group_id(topic, sample_index, tier)
            for topic, sample_index, tier in groups
        }
        if selection.get("contract") != matrix.REPAIR_READY_SPLIT_CONTRACT \
                or selection.get("preference_contract") != \
                    matrix.REPAIR_READY_PREFERENCE_CONTRACT \
                or selection.get("churn_optimal") is not True \
                or selection.get("seq_len") != 3072 \
                or selection.get("reasoning_headroom") != \
                    matrix.REPAIR_REASONING_HEADROOM \
                or len(case_ids) != matrix.REPAIR_ROWS \
                or len(set(case_ids)) != matrix.REPAIR_ROWS \
                or not set(case_ids) <= actual_case_ids \
                or len(group_ids) != matrix.REPAIR_ROWS \
                or len(set(group_ids)) != matrix.REPAIR_ROWS \
                or not set(group_ids) <= actual_group_ids \
                or selection.get("selected_mode_counts") != {
                    mode: matrix.REPAIRS_PER_MODE
                    for mode in matrix.FAILURE_MODES
                } \
                or pool.get("matrix_ready") is not True \
                or pool.get("maximum_distinct_group_matches") != \
                    matrix.REPAIR_ROWS \
                or pool.get("distinct_group_match_deficit") != 0:
            raise ValueError("Axis-B repair selection binding is stale")
        for field in (
                "churn_initial_lower_bound", "churn_proved_minimum",
                "baseline_holdout_groups", "retained_baseline_groups",
                "added_groups", "removed_groups"):
            matrix._nonnegative_int(
                selection.get(field), f"Axis-B repair selection.{field}")
        initial_churn = int(selection["churn_initial_lower_bound"])
        proved_minimum = int(selection["churn_proved_minimum"])
        infeasible_churn_levels = [
            matrix._nonnegative_int(
                value, f"Axis-B infeasible churn levels[{index}]")
            for index, value in enumerate(holdout._array(
                selection.get("infeasible_churn_levels"),
                "Axis-B infeasible churn levels"))
        ]
        if int(selection["retained_baseline_groups"]) + \
                int(selection["added_groups"]) != matrix.AXIS_B_GROUPS \
                or int(selection["retained_baseline_groups"]) + \
                int(selection["removed_groups"]) != \
                int(selection["baseline_holdout_groups"]) \
                or int(selection["added_groups"]) != \
                proved_minimum \
                or infeasible_churn_levels != list(range(
                    initial_churn, proved_minimum)):
            raise ValueError("Axis-B repair selection churn accounting is stale")
        if initial_churn != max(
                matrix._nonnegative_int(
                    baseline_pool.get("distinct_group_match_deficit"),
                    "Axis-B baseline repair pool deficit"),
                matrix.AXIS_B_GROUPS - int(selection["baseline_holdout_groups"]),
                0):
            raise ValueError("Axis-B repair selection lower bound is stale")
        holdout._sha256(
            selection.get("baseline_split_sha256"),
            "Axis-B repair selection baseline_split_sha256")
        holdout._sha256(
            selection.get("tokenizer_sha256"),
            "Axis-B repair selection tokenizer_sha256")
    return validated


def audit_holdout(
    pair_bytes: bytes,
    manifest: Mapping[str, Any],
    *,
    tokenizer: Any | None = None,
    tokenizer_sha256: str | None = None,
    seq_len: int | None = None,
) -> dict[str, Any]:
    rows = _holdout_rows(pair_bytes, manifest)
    span_counts: dict[str, Counter[str]] = defaultdict(Counter)
    zero_width: Counter[str] = Counter()
    for row in rows:
        mode = str(row["provenance"]["mode"])
        spans = matrix.rejected_mutation_spans(
            str(row["rejected_code"]), str(row["reference_code"]))
        span_counts[mode][str(len(spans))] += 1
        if any(span["start_byte"] == span["end_byte"] for span in spans):
            zero_width[mode] += 1
    audit = {
        "schema": ARTIFACT_SCHEMA,
        "holdout_sha256": _sha256_bytes(pair_bytes),
        "rows": len(rows),
        "groups": len({
            (row["provenance"]["topic"], row["provenance"]["idx"],
             row["provenance"]["tier"])
            for row in rows
        }),
        "mode_counts": dict(sorted(Counter(
            str(row["provenance"]["mode"]) for row in rows).items())),
        "span_count_histograms": {
            mode: dict(sorted(counts.items(), key=lambda item: int(item[0])))
            for mode, counts in sorted(span_counts.items())
        },
        "rows_with_zero_width_sites": dict(sorted(zero_width.items())),
        "structurally_selectable": True,
        "authority_ready": False,
    }
    if tokenizer is not None and tokenizer_sha256 is not None and seq_len is not None:
        axis = []
        for row in rows:
            provenance = row["provenance"]
            axis.append({
                "case_id": _case_id(provenance),
                "mode": provenance["mode"],
                "group_id": matrix.source_group_id(
                    int(provenance["topic"]), int(provenance["idx"]),
                    int(provenance["tier"])),
                "reference_code": row["reference_code"],
                "rejected_code": row["rejected_code"],
                "rejected_failure_evidence_sha256": "0" * 64,
                "reference_admission_evidence_sha256": "0" * 64,
            })
        pool = audit_repair_pool(
            axis, tokenizer=tokenizer, tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len)
        audit["token_budget"] = pool
        audit["budget_selectable"] = pool["matrix_ready"]
        if pool["matrix_ready"]:
            selected = _repair_rows(
                axis, tokenizer=tokenizer, tokenizer_sha256=tokenizer_sha256,
                seq_len=seq_len)
            audit["selected_rows"] = len(selected)
            audit["selected_groups"] = len({
                str(row["source_case_id"]) for row in selected})
            audit["selected_mode_counts"] = dict(sorted(Counter(
                str(row["mode"]) for row in selected).items()))
            audit["selected_maximum_minimum_roundtrip_tokens"] = max(
                int(row["token_budget"]["minimum_roundtrip_tokens"])
                for row in selected)
    return audit


def _token_budget_binding(value: Any, label: str) -> Mapping[str, Any]:
    budget = holdout._object(value, label)
    _exact_keys(budget, {
        "tokenizer", "tokenizer_sha256", "counting", "seq_len", "headroom",
        "max_tokens", "max_accepted_tokens",
    }, label)
    tokenizer_path = holdout._text(budget.get("tokenizer"), f"{label}.tokenizer")
    holdout._sha256(budget.get("tokenizer_sha256"), f"{label}.tokenizer_sha256")
    if budget.get("counting") != \
            "ReasoningTokenizer.encode(prompt)+encode(response)" \
            or budget.get("seq_len") != 3072 \
            or budget.get("headroom") != 32 \
            or budget.get("max_tokens") != 3040 \
            or isinstance(budget.get("max_accepted_tokens"), bool) \
            or not isinstance(budget.get("max_accepted_tokens"), int) \
            or not 0 < int(budget["max_accepted_tokens"]) <= 3040:
        raise ValueError(f"{label} is outside the Axis-B token contract")
    if Path(tokenizer_path).is_absolute():
        raise ValueError(f"{label}.tokenizer must be repository-relative")
    return budget


def _repair_candidate_rows(
    pairs: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
    label: str,
) -> list[dict[str, Any]]:
    if len(pairs) != len(provenance):
        raise ValueError(f"{label} pair/provenance counts differ")
    candidates = []
    seen: set[tuple[int, int, int, str]] = set()
    for index, (raw_pair, raw_identity) in enumerate(zip(pairs, provenance)):
        row_label = f"{label}[{index}]"
        pair = holdout._object(raw_pair, row_label)
        _exact_keys(pair, {"prompt", "chosen", "rejected"}, row_label)
        identity = holdout._object(raw_identity, f"{row_label}.provenance")
        _exact_keys(identity, {"topic", "idx", "tier", "mode"},
                    f"{row_label}.provenance")
        topic = matrix._nonnegative_int(identity.get("topic"), f"{row_label}.topic")
        sample_index = matrix._nonnegative_int(
            identity.get("idx"), f"{row_label}.idx")
        tier = matrix._nonnegative_int(identity.get("tier"), f"{row_label}.tier")
        mode = holdout._text(identity.get("mode"), f"{row_label}.mode")
        if tier > 3 or mode not in matrix.FAILURE_MODES:
            raise ValueError(f"{row_label} provenance is outside the Axis-B contract")
        key = (topic, sample_index, tier, mode)
        if key in seen:
            raise ValueError(f"{label} contains duplicate group/mode provenance")
        seen.add(key)
        candidates.append({
            "case_id": _case_id(identity),
            "mode": mode,
            "group_id": matrix.source_group_id(topic, sample_index, tier),
            "reference_code": _response_code(
                pair.get("chosen"), f"{row_label}.chosen"),
            "rejected_code": _response_code(
                pair.get("rejected"), f"{row_label}.rejected"),
            "parent_index": index,
        })
    return candidates


def _validate_source_bindings(
    parent_manifest: Mapping[str, Any],
    *,
    stack: ExitStack | None = None,
) -> list[Any]:
    bindings = holdout._object(
        parent_manifest.get("source_bindings"), "Axis-B parent source bindings")
    scope = holdout._object(
        parent_manifest.get("scope"), "Axis-B parent task scope")
    try:
        tasks = axis_b_scope_tasks(scope)
    except ValueError as exc:
        raise ValueError(f"Axis-B parent {exc}") from exc
    provenance = holdout._array(
        parent_manifest.get("accepted_provenance"),
        "Axis-B parent accepted provenance")
    accepted_tasks = set()
    for index, raw_row in enumerate(provenance):
        row = holdout._object(raw_row, f"Axis-B parent provenance[{index}]")
        accepted_tasks.add(tuple(
            matrix._nonnegative_int(
                row.get(field), f"Axis-B parent provenance[{index}].{field}")
            for field in ("topic", "idx", "tier")))
    if not accepted_tasks <= set(tasks):
        raise ValueError("Axis-B parent accepted provenance escapes requested scope")
    try:
        validate_axis_b_source_bindings(
            ROOT, (topic for topic, _idx, _tier in tasks), bindings)
    except ValueError as exc:
        raise ValueError(f"Axis-B parent {exc}") from exc
    snapshots = []
    if stack is not None:
        files = holdout._object(
            bindings.get("files"), "Axis-B parent source files")
        for path in axis_b_source_paths(
                ROOT, (topic for topic, _idx, _tier in tasks)):
            relative = str(path.relative_to(ROOT))
            snapshot = stack.enter_context(snapshot_regular_file(
                path, label=f"Axis-B parent source {relative}"))
            holdout._require_singly_linked(
                snapshot, f"Axis-B parent source {relative}")
            if snapshot.sha256 != files.get(relative):
                raise ValueError(
                    f"Axis-B parent source changed before capture: {relative}")
            snapshots.append(snapshot)
    return snapshots


def _reconstruct_quad(identity: tuple[int, int, int], timeout: int = 30) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(SCRIPTS), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", _QUAD_WORKER, *(str(value) for value in identity)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Axis-B family reconstruction {identity} failed: "
            f"{result.stderr.strip() or result.stdout.strip()}")
    payloads = [line[len(_RESULT_PREFIX):] for line in result.stdout.splitlines()
                if line.startswith(_RESULT_PREFIX)]
    if len(payloads) != 1:
        raise RuntimeError(
            f"Axis-B family reconstruction {identity} emitted {len(payloads)} results")
    value = json.loads(payloads[0])
    return dict(holdout._object(value, f"Axis-B family reconstruction {identity}"))


def _canonical_evidence(value: Any, digest: Any, label: str) -> Mapping[str, Any]:
    evidence = holdout._object(value, f"{label}.evidence")
    if holdout._canonical_sha256(evidence) != holdout._sha256(
            digest, f"{label}.evidence_sha256"):
        raise ValueError(f"{label} evidence digest is stale")
    return evidence


def _validate_behavioral_verification(
    value: Mapping[str, Any], *, admitted: bool, label: str,
) -> None:
    """Require the current GCC oracle's completed behavioral result shape."""
    layers = _validate_verification_shape(value, label)
    errors = value.get("errors")
    if not isinstance(errors, list) \
            or any(not isinstance(item, str) or not item for item in errors):
        raise ValueError(f"{label}.errors is malformed")
    expected_execution = admitted
    expected_failure_kind = None if admitted else CONCLUSIVE_REPAIR_FAILURE_KIND
    if value.get("success") is not admitted \
            or value.get("failure_kind") != expected_failure_kind \
            or value.get("execution_attempted") is not True \
            or layers.get("static_analysis") is not True \
            or layers.get("compilation") is not True \
            or layers.get("execution") is not expected_execution \
            or layers.get("fuzzing") is not None \
            or (admitted and errors) \
            or (not admitted and not errors):
        outcome = "admission" if admitted else "behavioral rejection"
        raise ValueError(f"{label} lacks a completed {outcome} result")


def _validate_verification_shape(
    value: Mapping[str, Any], label: str,
) -> Mapping[str, Any]:
    """Open the exact current non-fuzz ``verify_c_code`` result envelope."""
    actual_keys = set(value)
    private_keys = actual_keys & _VERIFICATION_PRIVATE_KEYS
    if not _VERIFICATION_PUBLIC_KEYS <= actual_keys \
            or actual_keys - _VERIFICATION_PUBLIC_KEYS \
                - _VERIFICATION_PRIVATE_KEYS \
            or private_keys not in (set(), _VERIFICATION_PRIVATE_KEYS):
        raise ValueError(f"{label} verification keys are stale")
    layers = holdout._object(value.get("layers"), f"{label}.layers")
    _exact_keys(
        layers,
        {"static_analysis", "compilation", "execution", "fuzzing"},
        f"{label}.layers",
    )
    has_binding_proof = private_keys == _VERIFICATION_PRIVATE_KEYS
    compilation = layers.get("compilation")
    execution = layers.get("execution")
    execution_attempted = value.get("execution_attempted")
    if has_binding_proof:
        completion_nonce = value.get("_completion_nonce")
        binding_nonce = value.get("_binding_completion_nonce")
        binding_binary = value.get("_binding_proof_binary")
        if any(
                not isinstance(nonce, str)
                or len(nonce) != 32
                or any(char not in "0123456789abcdef" for char in nonce)
                for nonce in (completion_nonce, binding_nonce)) \
                or not isinstance(binding_binary, str) \
                or not Path(binding_binary).is_absolute() \
                or Path(binding_binary).name != "binding_solution":
            raise ValueError(f"{label} binding proof metadata is malformed")
    if (compilation is True) is not has_binding_proof \
            or execution_attempted is True and not has_binding_proof \
            or execution is True and not has_binding_proof \
            or compilation is False and (
                execution is not False
                or execution_attempted is not False
                or has_binding_proof):
        raise ValueError(f"{label} binding proof state is incoherent")
    return layers


def _string_list(value: Any, label: str, *, nonempty: bool = False) -> list[str]:
    """Open a JSON string list without accepting truthy lookalikes."""
    if not isinstance(value, list) \
            or any(not isinstance(item, str) for item in value) \
            or nonempty and not value:
        raise ValueError(f"{label} is malformed")
    return value


def _validate_forced_edge_evidence(
    value: Any,
    *,
    infrastructure: bool,
    label: str,
) -> None:
    """Open the current F6 finding shape and its outcome-bearing fields."""
    findings = holdout._array(value, label)
    if len(findings) != 1:
        raise ValueError(f"{label} is not a singleton current finding")
    for index, raw_finding in enumerate(findings):
        finding_label = f"{label}[{index}]"
        finding = holdout._object(raw_finding, finding_label)
        _exact_keys(finding, {
            "fired", "function", "input", "boundary_key", "ub_kind",
        }, finding_label)
        function = finding.get("function")
        boundary_key = finding.get("boundary_key")
        if finding.get("fired") is not True \
                or not isinstance(finding.get("input"), str) \
                or not finding.get("input") \
                or not isinstance(finding.get("ub_kind"), str) \
                or not finding.get("ub_kind"):
            raise ValueError(f"{finding_label} is malformed")
        if infrastructure:
            if function is not None \
                    or boundary_key != "forced_edge_infrastructure_error":
                raise ValueError(
                    f"{finding_label} is not infrastructure evidence")
        else:
            boundary = (
                tuple(boundary_key)
                if isinstance(boundary_key, list) else boundary_key
            )
            if not isinstance(function, str) or not function \
                    or boundary is not None and boundary not in _F6_BOUNDARY_KEYS:
                raise ValueError(f"{finding_label} is not spec evidence")


def _validate_spec_judge_verdict(value: Any, label: str) -> None:
    """Require the only current spec-judge verdict that can produce an admit."""
    verdict = holdout._object(value, label)
    _exact_keys(
        verdict, {"task_justified", "evidence", "verdict", "errors"}, label)
    evidence = _string_list(
        verdict.get("evidence"), f"{label}.evidence", nonempty=True)
    errors = _string_list(verdict.get("errors"), f"{label}.errors")
    if verdict.get("task_justified") is not True \
            or verdict.get("verdict") != "admit" \
            or not evidence or errors:
        raise ValueError(f"{label} cannot authorize an admission")


def _validate_thought_verdict(value: Any, label: str) -> None:
    """Open the current thought marker and replay its reject-only disposition."""
    verdict = holdout._object(value, label)
    _exact_keys(verdict, {
        "verdict", "deterministic_rejected", "deterministic_reasons",
        "judge_verdict", "judge_flaws", "judge_errors",
    }, label)
    reasons = _string_list(
        verdict.get("deterministic_reasons"),
        f"{label}.deterministic_reasons",
    )
    flaws = _string_list(verdict.get("judge_flaws"), f"{label}.judge_flaws")
    judge_errors = _string_list(
        verdict.get("judge_errors"), f"{label}.judge_errors")
    deterministic_rejected = verdict.get("deterministic_rejected")
    judge_verdict = verdict.get("judge_verdict")
    if not isinstance(deterministic_rejected, bool) \
            or deterministic_rejected is not bool(reasons) \
            or judge_verdict not in {"not_run", "pass", "reject", "inconclusive"}:
        raise ValueError(f"{label} is malformed")
    if deterministic_rejected and (
            judge_verdict != "not_run" or flaws or judge_errors):
        raise ValueError(f"{label} ran a judge after deterministic rejection")
    if judge_verdict == "not_run" and (flaws or judge_errors):
        raise ValueError(f"{label} has evidence for a judge that did not run")
    expected = (
        "reject"
        if deterministic_rejected or judge_verdict == "reject"
        else "pass"
    )
    if verdict.get("verdict") != expected or expected != "pass":
        raise ValueError(f"{label} contradicts an admitted result")


def _validate_test_evolution(value: Any, label: str) -> None:
    """Open a current non-discriminating test-evolution marker."""
    marker = holdout._object(value, label)
    _exact_keys(marker, {
        "applicable", "applicability_mode", "skip_reason", "evidence_kind",
        "discriminated", "evolved_input", "ub_kind", "rounds_run",
        "coverage_complete", "probe_telemetry",
    }, label)
    applicable = marker.get("applicable")
    rounds_run = marker.get("rounds_run")
    if not isinstance(applicable, bool) \
            or marker.get("discriminated") is not False \
            or marker.get("evolved_input") is not None \
            or marker.get("ub_kind") is not None \
            or marker.get("evidence_kind") is not None \
            or isinstance(rounds_run, bool) \
            or not isinstance(rounds_run, int) or rounds_run < 0 \
            or not isinstance(marker.get("coverage_complete"), bool):
        raise ValueError(f"{label} contradicts an admitted result")
    telemetry = holdout._object(
        marker.get("probe_telemetry"), f"{label}.probe_telemetry")
    numeric_fields = _TEST_EVOLUTION_TELEMETRY_COUNTER_FIELDS
    allowed_fields = (
        numeric_fields
        | _TEST_EVOLUTION_TELEMETRY_BOOL_FIELDS
        | _TEST_EVOLUTION_TELEMETRY_TEXT_FIELDS
    )
    if set(telemetry) - allowed_fields:
        raise ValueError(f"{label}.probe_telemetry keys are stale")
    for field in numeric_fields & set(telemetry):
        item = telemetry[field]
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{label}.probe_telemetry.{field} is malformed")
        if (field in _TEST_EVOLUTION_GATE_COUNTER_FIELDS
                or field in _TEST_EVOLUTION_PROBE_COUNTER_FIELDS
                - _TEST_EVOLUTION_TRACER_INITIAL_COUNTER_FIELDS) \
                and item == 0:
            raise ValueError(f"{label}.probe_telemetry.{field} is stale")
    tracer_backend_present = "external_tracer_backend" in telemetry
    tracer_counters_present = (
        set(telemetry) & _TEST_EVOLUTION_TRACER_COUNTER_FIELDS)
    if tracer_backend_present != bool(tracer_counters_present) \
            or tracer_backend_present and not \
                _TEST_EVOLUTION_TRACER_INITIAL_COUNTER_FIELDS <= set(telemetry):
        raise ValueError(f"{label}.probe_telemetry tracer state is stale")
    if "process_topology_surface" in telemetry \
            and (not isinstance(telemetry["process_topology_surface"], str)
                 or not telemetry["process_topology_surface"]):
        raise ValueError(f"{label}.probe_telemetry process topology is malformed")
    if "round_materialization_deadline" in telemetry \
            and telemetry["round_materialization_deadline"] is not True:
        raise ValueError(
            f"{label}.probe_telemetry.round_materialization_deadline is malformed")
    if "deadline_exhausted" in telemetry \
            and telemetry["deadline_exhausted"] is not True:
        raise ValueError(
            f"{label}.probe_telemetry.deadline_exhausted is malformed")
    if "stopped_conclusively" in telemetry:
        raise ValueError(
            f"{label}.probe_telemetry contradicts non-discrimination")
    if "external_tracer_backend" in telemetry and telemetry[
            "external_tracer_backend"] != \
            "linux-ptrace-all-thread-shstk-boundary-x86_64-v3":
        raise ValueError(
            f"{label}.probe_telemetry external tracer backend is stale")
    requested = int(telemetry.get("requested", 0))
    clear = int(telemetry.get("clear", 0))
    findings = int(telemetry.get("findings", 0))
    execution_attempts = int(telemetry.get("execution_attempts", 0))
    unassessed = int(telemetry.get("unassessed", 0))
    accounted = sum(int(telemetry.get(field, 0)) for field in (
        "clear", "findings", "inconclusive", "unassessed"))
    if requested != accounted or findings != 0 \
            or clear + findings > execution_attempts \
            or execution_attempts > requested - unassessed:
        raise ValueError(f"{label}.probe_telemetry accounting is stale")
    if execution_attempts > 0 and (
            int(telemetry.get("compile_groups", 0)) < 1
            or int(telemetry.get("link_groups", 0)) < 1):
        raise ValueError(f"{label}.probe_telemetry execution path is stale")
    if tracer_backend_present and (
            int(telemetry["external_tracer_requested"])
                != execution_attempts
            or int(telemetry["external_tracer_marker_authenticated"])
                != clear
            or int(telemetry["external_tracer_shstk_locked"]) != clear
            or int(telemetry["external_tracer_boundary_authenticated"])
                != clear
            or int(telemetry[
                "external_tracer_threaded_conclusive_probes"])
                != int(telemetry[
                    "external_tracer_threaded_marker_authenticated"])):
        raise ValueError(f"{label}.probe_telemetry tracer accounting is stale")
    has_gap_detail = (
        any(field in telemetry for field in _TEST_EVOLUTION_GATE_GAP_FIELDS)
        or "process_topology_surface" in telemetry
        or "round_materialization_deadline" in telemetry
    )
    if (int(telemetry.get("coverage_gaps", 0)) > 0) is not has_gap_detail:
        raise ValueError(f"{label}.probe_telemetry gap accounting is stale")
    if not applicable:
        expected_telemetry = {
            "clear": 0, "findings": 0, "inconclusive": 0,
            "requested": 0, "unassessed": 0,
        }
        if marker.get("applicability_mode") is not None \
                or marker.get("skip_reason") not in {
                    "unsupported_generic_signature",
                    "unresolved_target_signature",
                } \
                or rounds_run != 0 \
                or marker.get("coverage_complete") is not False \
                or dict(telemetry) != expected_telemetry:
            raise ValueError(f"{label} inapplicable marker is stale")
    elif marker.get("applicability_mode") not in {
            "generic_numeric", "signed_division_only"} \
            or marker.get("skip_reason") is not None:
        raise ValueError(f"{label} applicability is malformed")
    elif (
            marker.get("applicability_mode") == "signed_division_only"
            and rounds_run != 0
    ) or (
            marker.get("applicability_mode") == "generic_numeric"
            and rounds_run > 4
    ):
        raise ValueError(f"{label} round accounting is stale")
    if marker.get("coverage_complete") is True and (
            int(telemetry.get("coverage_gaps", 0)) != 0
            or int(telemetry.get("rounds_truncated", 0)) != 0
            or requested < 1
            or int(telemetry.get("inconclusive", 0)) != 0
            or unassessed != 0
            or marker.get("applicability_mode") == "generic_numeric"
            and rounds_run < 1):
        raise ValueError(f"{label} coverage claim is stale")


def _validate_admission_payload(
    value: Any,
    *,
    outcome: str,
    label: str,
    expected_discrimination_strength: int | None = None,
) -> Mapping[str, Any]:
    """Open the complete current ``admit_c_quad`` result contract."""
    result = holdout._object(value, label)
    actual_keys = set(result)
    if not _ADMISSION_REQUIRED_KEYS <= actual_keys \
            or actual_keys - _ADMISSION_REQUIRED_KEYS - \
                _ADMISSION_OPTIONAL_KEYS:
        raise ValueError(f"{label} admission payload keys are stale")
    verification = holdout._object(
        result.get("verification"), f"{label}.verification")
    layers = _validate_verification_shape(
        verification, f"{label}.verification")
    if not isinstance(verification.get("success"), bool) \
            or not isinstance(verification.get("execution_attempted"), bool) \
            or any(not isinstance(layers.get(key), bool)
                   for key in ("static_analysis", "compilation", "execution")) \
            or layers.get("fuzzing") is not None:
        raise ValueError(f"{label} verification shape is malformed")
    errors = verification.get("errors")
    if not isinstance(errors, list) \
            or any(not isinstance(item, str) or not item for item in errors):
        raise ValueError(f"{label}.verification.errors is malformed")

    def validate_reasoning(raw: Any) -> None:
        reasoning = holdout._object(raw, f"{label}.reasoning")
        _exact_keys(
            reasoning, {"passed", "errors", "citations"},
            f"{label}.reasoning")
        if reasoning.get("passed") is not True \
                or reasoning.get("errors") != [] \
                or not isinstance(reasoning.get("citations"), list) \
                or any(not isinstance(item, str)
                       for item in reasoning.get("citations", [])):
            raise ValueError(f"{label}.reasoning is malformed")

    def validate_adequacy(raw: Any) -> None:
        adequacy = holdout._object(raw, f"{label}.adequacy")
        _exact_keys(adequacy, {"passed", "errors"}, f"{label}.adequacy")
        if adequacy.get("passed") is not True or adequacy.get("errors") != []:
            raise ValueError(f"{label}.adequacy is malformed")

    def validate_discrimination(raw: Any) -> None:
        discrimination = holdout._object(
            raw, f"{label}.discrimination")
        required = {"discriminates", "conclusive", "errors"}
        allowed = required | {"unprobeable_target"}
        if not required <= set(discrimination) \
                or set(discrimination) - allowed \
                or discrimination.get("discriminates") is not True \
                or not isinstance(discrimination.get("conclusive"), bool) \
                or discrimination.get("errors") != [] \
                or "unprobeable_target" in discrimination \
                and not isinstance(discrimination["unprobeable_target"], bool):
            raise ValueError(f"{label}.discrimination is malformed")

    def validate_completed_primary_verification() -> None:
        if verification.get("execution_attempted") is not True \
                or any(layers.get(field) is not True for field in (
                    "static_analysis", "compilation", "execution")):
            raise ValueError(
                f"{label} lacks completed primary verification evidence")

    if outcome in {"reference_success", "negative_success"}:
        _validate_behavioral_verification(
            verification,
            admitted=outcome == "reference_success",
            label=f"{label}.verification",
        )
        if outcome == "reference_success":
            validate_reasoning(result.get("reasoning"))
            validate_adequacy(result.get("adequacy"))
            validate_discrimination(result.get("discrimination"))
            if result.get("admitted") is not True \
                    or isinstance(expected_discrimination_strength, bool) \
                    or not isinstance(expected_discrimination_strength, int) \
                    or result.get("discrimination_strength") != \
                        expected_discrimination_strength:
                raise ValueError(f"{label} reference admission payload is malformed")
            if result["discrimination"].get("unprobeable_target") is True:
                raise ValueError(
                    f"{label} cannot admit an unprobeable target")
            has_spec_evidence = "spec_evidence" in result
            has_spec_judge = "spec_judge_verdict" in result
            if has_spec_evidence != has_spec_judge:
                raise ValueError(
                    f"{label} spec evidence and judge verdict must be paired")
            if has_spec_evidence:
                _validate_forced_edge_evidence(
                    result.get("spec_evidence"),
                    infrastructure=False,
                    label=f"{label}.spec_evidence",
                )
                _validate_spec_judge_verdict(
                    result.get("spec_judge_verdict"),
                    f"{label}.spec_judge_verdict",
                )
            if "thought_verdict" in result:
                _validate_thought_verdict(
                    result.get("thought_verdict"),
                    f"{label}.thought_verdict",
                )
            if "test_evolution" in result:
                _validate_test_evolution(
                    result.get("test_evolution"),
                    f"{label}.test_evolution",
                )
        elif result.get("admitted") is not False \
                or result.get("reasoning") is not None \
                or result.get("adequacy") is not None \
                or result.get("discrimination") is not None \
                or actual_keys != _ADMISSION_REQUIRED_KEYS:
            raise ValueError(f"{label} negative admission payload is malformed")
        return result

    if outcome != "retryable_reference_infrastructure":
        raise ValueError(f"{label} admission outcome is unknown")
    failure_kind = verification.get("failure_kind")
    if result.get("admitted") is not False \
            or verification.get("success") is not False \
            or failure_kind not in CERTIFICATION_RETRYABLE_FAILURE_KINDS \
            or not errors:
        raise ValueError(f"{label} infrastructure verdict is malformed")
    # Retryable failures may arise before adequacy, inside a discrimination
    # probe, or at the later F6 audit. The universal keys always exist; the
    # values must match one of those current gate positions.
    adequacy = result.get("adequacy")
    discrimination = result.get("discrimination")
    reasoning = result.get("reasoning")
    if adequacy is not None and not isinstance(adequacy, Mapping) \
            or discrimination is not None and not isinstance(
                discrimination, Mapping) \
            or reasoning is not None and not isinstance(reasoning, Mapping):
        raise ValueError(f"{label} infrastructure gate evidence is malformed")
    if failure_kind == "forced_edge_infrastructure_error":
        validate_completed_primary_verification()
        validate_reasoning(reasoning)
        validate_adequacy(adequacy)
        validate_discrimination(discrimination)
        if discrimination.get("unprobeable_target") is True:
            raise ValueError(
                f"{label} cannot reach F6 with an unprobeable target")
        if actual_keys != _ADMISSION_REQUIRED_KEYS | {"spec_evidence"} \
                or not isinstance(result.get("spec_evidence"), list):
            raise ValueError(f"{label} F6 infrastructure evidence is malformed")
        _validate_forced_edge_evidence(
            result.get("spec_evidence"),
            infrastructure=True,
            label=f"{label}.spec_evidence",
        )
    elif reasoning is not None \
            or (adequacy is None) != (discrimination is None) \
            or actual_keys != _ADMISSION_REQUIRED_KEYS:
        raise ValueError(f"{label} timeout gate evidence is malformed")
    elif adequacy is None and all(
            layers.get(field) is True
            for field in ("static_analysis", "compilation", "execution")):
        raise ValueError(f"{label} early timeout completed the primary oracle")
    elif adequacy is None and layers.get("compilation") is True \
            and verification.get("execution_attempted") is not True:
        raise ValueError(f"{label} compiled timeout did not attempt execution")
    elif adequacy is not None:
        validate_completed_primary_verification()
        validate_adequacy(adequacy)
        probe = holdout._object(discrimination, f"{label}.discrimination")
        if "failure_kind" in probe:
            _exact_keys(probe, {
                "discriminates", "conclusive", "errors", "failure_kind",
            }, f"{label}.discrimination")
            if probe.get("discriminates") is not True \
                    or probe.get("conclusive") is not False \
                    or probe.get("failure_kind") != "infrastructure_timeout" \
                    or not isinstance(probe.get("errors"), list) \
                    or not probe.get("errors") \
                    or any(
                        not isinstance(item, str) or not item
                        for item in probe["errors"]):
                raise ValueError(
                    f"{label} timeout discrimination is malformed")
        else:
            # A timeout in the later collapse trap retains the already
            # completed primary discrimination result in ``discrimination``.
            # It is therefore a legitimate retryable timeout even though the
            # retained object itself has no failure_kind.
            validate_discrimination(probe)
    return result


def _validate_verifier(value: Any) -> Mapping[str, Any]:
    verifier = holdout._object(value, "Axis-B certificate verifier")
    _exact_keys(verifier, {
        "container_mode", "host_execution", "docker_image_digest", "gcc_major",
        "c_standard", "compile_flags", "sanitizers", "bound_execution_checks",
    }, "Axis-B certificate verifier")
    image = holdout._text(
        verifier.get("docker_image_digest"), "Axis-B verifier image")
    if verifier.get("container_mode") is not True \
            or verifier.get("host_execution") is not False \
            or verifier.get("bound_execution_checks") is not True \
            or verifier.get("gcc_major") != 13 \
            or verifier.get("c_standard") != "c11" \
            or tuple(verifier.get("compile_flags", ())) != matrix.REQUIRED_GCC_FLAGS \
            or tuple(verifier.get("sanitizers", ())) != ("address", "undefined") \
            or not image.startswith("sha256:") \
            or len(image) != 71:
        raise ValueError("Axis-B certificate lacks the calibrated sandbox verifier")
    holdout._sha256(image[7:], "Axis-B verifier image digest")
    return verifier


def _certificate_entries(
    certificate: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    quads: Mapping[tuple[int, int, int], Mapping[str, Any]],
    *,
    certification_context_sha256: str,
) -> dict[str, Mapping[str, Any]]:
    certification_context_sha256 = holdout._sha256(
        certification_context_sha256,
        "Axis-B certificate entry certification context",
    )
    entries = holdout._array(certificate.get("entries"), "Axis-B certificate entries")
    if len(entries) != len(rows):
        raise ValueError("Axis-B certificate entry count is stale")
    indexed: dict[str, Mapping[str, Any]] = {}
    expected_keys = {
        "case_id", "provenance", "prompt_sha256", "reference_code_sha256",
        "rejected_code_sha256", "testbench_sha256", "oracle",
        "reference_admission", "rejected_verification",
        "certification_context_sha256",
    }
    for index, (raw_entry, row) in enumerate(zip(entries, rows)):
        label = f"Axis-B certificate.entries[{index}]"
        entry = holdout._object(raw_entry, label)
        if entry.get("certification_context_sha256") != \
                certification_context_sha256:
            raise ValueError(f"{label} certification context is stale")
        _exact_keys(entry, expected_keys, label)
        provenance = dict(row["provenance"])
        case_id = _case_id(provenance)
        if entry.get("case_id") != case_id or entry.get("provenance") != provenance:
            raise ValueError(f"{label} identity is stale")
        group = (int(provenance["topic"]), int(provenance["idx"]),
                 int(provenance["tier"]))
        quad = quads[group]
        reference_quad, rejected_quad = _case_quads(row, quad)
        expected_hashes = {
            "prompt_sha256": _sha256_text(str(row["prompt"])),
            "reference_code_sha256": _sha256_text(str(row["reference_code"])),
            "rejected_code_sha256": _sha256_text(str(row["rejected_code"])),
            "testbench_sha256": _sha256_text(str(quad["testbench"])),
        }
        if any(entry.get(field) != digest for field, digest in expected_hashes.items()):
            raise ValueError(f"{label} content binding is stale")

        oracle = holdout._object(entry.get("oracle"), f"{label}.oracle")
        _exact_keys(oracle, {"kind", "evidence", "evidence_sha256"},
                    f"{label}.oracle")
        if oracle.get("kind") != "hidden_deterministic":
            raise ValueError(f"{label} oracle kind is invalid")
        oracle_evidence = _canonical_evidence(
            oracle.get("evidence"), oracle.get("evidence_sha256"), f"{label}.oracle")
        _exact_keys(oracle_evidence, {
            "case_id", "certification_context_sha256", "testbench_sha256",
            "testbench_byte_length", "model_visible_fields",
        }, f"{label}.oracle.evidence")
        if oracle_evidence.get("certification_context_sha256") != \
                certification_context_sha256:
            raise ValueError(f"{label}.oracle certification context is stale")
        if oracle_evidence.get("case_id") != case_id \
                or oracle_evidence.get("testbench_sha256") != expected_hashes[
                    "testbench_sha256"] \
                or oracle_evidence.get("testbench_byte_length") != len(
                    str(quad["testbench"]).encode("utf-8")) \
                or oracle_evidence.get("model_visible_fields") != ["prompt"]:
            raise ValueError(f"{label} oracle evidence is stale")

        admission = holdout._object(
            entry.get("reference_admission"), f"{label}.reference_admission")
        _exact_keys(admission, {"admitted", "contract", "evidence", "evidence_sha256"},
                    f"{label}.reference_admission")
        admitted_evidence = _canonical_evidence(
            admission.get("evidence"), admission.get("evidence_sha256"),
            f"{label}.reference_admission")
        _exact_keys(admitted_evidence, {
            "case_id", "certification_context_sha256", "quad_sha256",
            "admitted", "verification", "verification_sha256",
            "admission_result_sha256",
        }, f"{label}.reference_admission.evidence")
        if admitted_evidence.get("certification_context_sha256") != \
                certification_context_sha256:
            raise ValueError(
                f"{label}.reference_admission certification context is stale")
        admitted_verification = holdout._object(
            admitted_evidence.get("verification"),
            f"{label}.reference_admission.verification")
        if admitted_evidence.get("verification_sha256") != \
                holdout._canonical_sha256(admitted_verification):
            raise ValueError(
                f"{label}.reference_admission verification digest is stale")
        holdout._sha256(
            admitted_evidence.get("admission_result_sha256"),
            f"{label}.reference_admission admission-result digest")
        try:
            _validate_behavioral_verification(
                admitted_verification,
                admitted=True,
                label=f"{label}.reference_admission.verification",
            )
        except ValueError as exc:
            raise ValueError(f"{label} reference was not freshly admitted") from exc
        if admission.get("admitted") is not True \
                or admission.get("contract") != "admit_c_quad_current" \
                or admitted_evidence.get("case_id") != case_id \
                or admitted_evidence.get("quad_sha256") != \
                    _quad_sha256(reference_quad) \
                or admitted_evidence.get("admitted") is not True:
            raise ValueError(f"{label} reference was not freshly admitted")

        rejection = holdout._object(
            entry.get("rejected_verification"), f"{label}.rejected_verification")
        _exact_keys(rejection, {
            "admitted", "conclusive", "contract", "failure_kind", "evidence",
            "evidence_sha256",
        }, f"{label}.rejected_verification")
        rejected_evidence = _canonical_evidence(
            rejection.get("evidence"), rejection.get("evidence_sha256"),
            f"{label}.rejected_verification")
        _exact_keys(rejected_evidence, {
            "case_id", "certification_context_sha256", "quad_sha256",
            "admitted", "verification", "verification_sha256",
            "admission_result_sha256",
        }, f"{label}.rejected_verification.evidence")
        if rejected_evidence.get("certification_context_sha256") != \
                certification_context_sha256:
            raise ValueError(
                f"{label}.rejected_verification certification context is stale")
        rejected_verification = holdout._object(
            rejected_evidence.get("verification"),
            f"{label}.rejected_verification.verification")
        if rejected_evidence.get("verification_sha256") != \
                holdout._canonical_sha256(rejected_verification):
            raise ValueError(
                f"{label}.rejected_verification digest is stale")
        holdout._sha256(
            rejected_evidence.get("admission_result_sha256"),
            f"{label}.rejected_verification admission-result digest")
        failure_kind = holdout._text(
            rejection.get("failure_kind"), f"{label}.failure_kind")
        try:
            _validate_behavioral_verification(
                rejected_verification,
                admitted=False,
                label=f"{label}.rejected_verification.verification",
            )
        except ValueError as exc:
            raise ValueError(
                f"{label} rejected program lacks fresh failure evidence") from exc
        if rejection.get("admitted") is not False \
                or rejection.get("conclusive") is not True \
                or rejection.get("contract") != "admit_c_quad_current" \
                or rejected_evidence.get("case_id") != case_id \
                or rejected_evidence.get("quad_sha256") != \
                    _quad_sha256(rejected_quad) \
                or rejected_evidence.get("admitted") is not False \
                or failure_kind != CONCLUSIVE_REPAIR_FAILURE_KIND \
                or rejected_verification.get("failure_kind") != failure_kind:
            raise ValueError(f"{label} rejected program lacks fresh failure evidence")
        indexed[case_id] = entry
    if len(indexed) != len(rows):
        raise ValueError("Axis-B certificate contains duplicate case identities")
    return indexed


def _validate_certification_attempt(
    value: Any,
    *,
    expected_round: int,
    expected_retry_sequence: int | None,
    case_id: str,
    certification_context_sha256: str,
    reference_quad_sha256: str,
    rejected_quad_sha256: str,
    expected_discrimination_strength: int,
    label: str,
) -> str:
    """Open one full two-sided attempt and return its exact outcome."""
    attempt = holdout._object(value, label)
    _exact_keys(attempt, {
        "round", "retry_sequence", "case_id", "reference_quad_sha256",
        "rejected_quad_sha256", "reference_result",
        "reference_result_sha256", "reference_verification_sha256",
        "rejected_result", "rejected_result_sha256",
        "rejected_verification_sha256", "outcome",
        "reference_failure_kind", "certification_context_sha256",
    }, label)
    if attempt.get("certification_context_sha256") != \
            certification_context_sha256:
        raise ValueError(f"{label} certification context is stale")
    if isinstance(attempt.get("round"), bool) \
            or not isinstance(attempt.get("round"), int) \
            or attempt.get("round") != expected_round \
            or attempt.get("retry_sequence") != expected_retry_sequence \
            or attempt.get("case_id") != case_id \
            or attempt.get("reference_quad_sha256") != reference_quad_sha256 \
            or attempt.get("rejected_quad_sha256") != rejected_quad_sha256:
        raise ValueError(f"{label} identity or quad precommit is stale")
    if expected_retry_sequence is not None and (
            isinstance(attempt.get("retry_sequence"), bool)
            or not isinstance(attempt.get("retry_sequence"), int)
            or attempt.get("retry_sequence") < 1):
        raise ValueError(f"{label} retry sequence is malformed")

    reference_result = holdout._object(
        attempt.get("reference_result"), f"{label}.reference_result")
    if holdout._canonical_sha256(reference_result) != holdout._sha256(
            attempt.get("reference_result_sha256"),
            f"{label}.reference_result_sha256"):
        raise ValueError(f"{label} reference result digest is stale")
    reference_verification = holdout._object(
        reference_result.get("verification"),
        f"{label}.reference_result.verification")
    if holdout._canonical_sha256(reference_verification) != holdout._sha256(
            attempt.get("reference_verification_sha256"),
            f"{label}.reference_verification_sha256"):
        raise ValueError(f"{label} reference verification digest is stale")

    rejected_result = holdout._object(
        attempt.get("rejected_result"), f"{label}.rejected_result")
    if holdout._canonical_sha256(rejected_result) != holdout._sha256(
            attempt.get("rejected_result_sha256"),
            f"{label}.rejected_result_sha256"):
        raise ValueError(f"{label} rejected result digest is stale")
    rejected_verification = holdout._object(
        rejected_result.get("verification"),
        f"{label}.rejected_result.verification")
    if holdout._canonical_sha256(rejected_verification) != holdout._sha256(
            attempt.get("rejected_verification_sha256"),
            f"{label}.rejected_verification_sha256"):
        raise ValueError(f"{label} rejected verification digest is stale")
    try:
        _validate_admission_payload(
            rejected_result,
            outcome="negative_success",
            label=f"{label}.rejected_result",
        )
    except ValueError as exc:
        raise ValueError(
            f"{label} negative lane is not freshly conclusive") from exc

    outcome = attempt.get("outcome")
    failure_kind = attempt.get("reference_failure_kind")
    if reference_result.get("admitted") is True:
        _validate_admission_payload(
            reference_result,
            outcome="reference_success",
            label=f"{label}.reference_result",
            expected_discrimination_strength=expected_discrimination_strength,
        )
        if outcome != "success" or failure_kind is not None:
            raise ValueError(f"{label} successful outcome is malformed")
        return "success"
    if outcome != "retryable_reference_infrastructure" \
            or failure_kind != reference_verification.get("failure_kind"):
        raise ValueError(f"{label} contains a non-retryable reference outcome")
    _validate_admission_payload(
        reference_result,
        outcome="retryable_reference_infrastructure",
        label=f"{label}.reference_result",
    )
    return "retryable_reference_infrastructure"


def _validate_certificate_reconciliation(
    value: Any,
    rows: Sequence[Mapping[str, Any]],
    quads: Mapping[tuple[int, int, int], Mapping[str, Any]],
    entries: Mapping[str, Mapping[str, Any]],
    *,
    certification_context_sha256: str,
) -> Mapping[str, Any]:
    """Validate exact D68 infrastructure retry history and final joins."""
    reconciliation = holdout._object(
        value, "Axis-B certificate infrastructure reconciliation")
    certification_context_sha256 = holdout._sha256(
        certification_context_sha256,
        "Axis-B certificate reconciliation certification context",
    )
    expected_keys = {
        "profile", "allowed_reference_failure_kinds",
        "max_retries_after_initial", "serial_retries",
        "initial_case_count", "precommit", "initial_attempts",
        "retried_case_ids", "retries", "final_joins", "evidence_sha256",
    }
    _exact_keys(
        reconciliation, expected_keys,
        "Axis-B certificate infrastructure reconciliation")
    max_retries = reconciliation.get("max_retries_after_initial")
    initial_count = reconciliation.get("initial_case_count")
    if reconciliation.get("profile") != CERTIFICATION_RECONCILIATION_PROFILE \
            or reconciliation.get("allowed_reference_failure_kinds") != \
                sorted(CERTIFICATION_RETRYABLE_FAILURE_KINDS) \
            or isinstance(max_retries, bool) \
            or not isinstance(max_retries, int) \
            or max_retries != CERTIFICATION_MAX_RETRIES_AFTER_INITIAL \
            or reconciliation.get("serial_retries") is not True \
            or isinstance(initial_count, bool) \
            or not isinstance(initial_count, int) \
            or initial_count != len(rows):
        raise ValueError(
            "Axis-B certificate infrastructure reconciliation contract is stale")
    reconciliation_payload = {
        key: reconciliation[key]
        for key in sorted(expected_keys - {"evidence_sha256"})
    }
    if holdout._canonical_sha256(reconciliation_payload) != holdout._sha256(
            reconciliation.get("evidence_sha256"),
            "Axis-B certificate infrastructure reconciliation digest"):
        raise ValueError(
            "Axis-B certificate infrastructure reconciliation digest is stale")

    expected_precommit = _certification_precommit(rows, quads)
    precommit = holdout._object(
        reconciliation.get("precommit"),
        "Axis-B certificate infrastructure precommit")
    _exact_keys(
        precommit, {"entries", "aggregate_sha256"},
        "Axis-B certificate infrastructure precommit")
    if dict(precommit) != expected_precommit:
        raise ValueError("Axis-B certificate full-quad precommit is stale")
    precommit_entries = holdout._array(
        precommit.get("entries"), "Axis-B certificate precommit entries")

    initial_attempts = holdout._array(
        reconciliation.get("initial_attempts"),
        "Axis-B certificate initial attempts")
    if len(initial_attempts) != len(rows):
        raise ValueError("Axis-B certificate initial-attempt scope is stale")
    row_index: dict[str, int] = {}
    initial_by_case: dict[str, Mapping[str, Any]] = {}
    initial_outcomes: dict[str, str] = {}
    for index, (row, precommit_entry, attempt) in enumerate(zip(
            rows, precommit_entries, initial_attempts)):
        case_id = _case_id(dict(row["provenance"]))
        if case_id in row_index or case_id not in entries:
            raise ValueError("Axis-B certificate initial identity is duplicated")
        row_index[case_id] = index
        outcome = _validate_certification_attempt(
            attempt,
            expected_round=0,
            expected_retry_sequence=None,
            case_id=case_id,
            certification_context_sha256=certification_context_sha256,
            reference_quad_sha256=str(
                precommit_entry["reference_quad_sha256"]),
            rejected_quad_sha256=str(
                precommit_entry["rejected_quad_sha256"]),
            expected_discrimination_strength=_expected_discrimination_strength(
                holdout._text(
                    holdout._object(
                        precommit_entry.get("reference_quad"),
                        f"Axis-B certificate precommit[{index}].reference_quad",
                    ).get("testbench"),
                    f"Axis-B certificate precommit[{index}].testbench",
                )),
            label=f"Axis-B certificate initial_attempts[{index}]",
        )
        initial_by_case[case_id] = holdout._object(
            attempt, f"Axis-B certificate initial_attempts[{index}]")
        initial_outcomes[case_id] = outcome

    expected_retried = [
        _case_id(dict(row["provenance"]))
        for row in rows
        if initial_outcomes[_case_id(dict(row["provenance"]))] ==
            "retryable_reference_infrastructure"
    ]
    retried_case_ids = holdout._array(
        reconciliation.get("retried_case_ids"),
        "Axis-B certificate retried case identities")
    if retried_case_ids != expected_retried \
            or any(not isinstance(value, str) for value in retried_case_ids):
        raise ValueError(
            "Axis-B certificate retried-case ordering or scope is stale")

    retries = holdout._array(
        reconciliation.get("retries"), "Axis-B certificate retries")
    retries_by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    retry_outcomes: dict[str, list[str]] = defaultdict(list)
    previous_row_index = -1
    for retry_index, raw_attempt in enumerate(retries):
        attempt = holdout._object(
            raw_attempt, f"Axis-B certificate retries[{retry_index}]")
        case_id = holdout._text(
            attempt.get("case_id"),
            f"Axis-B certificate retries[{retry_index}].case_id")
        if case_id not in expected_retried:
            raise ValueError(
                "Axis-B certificate retried an initially successful case")
        current_row_index = row_index[case_id]
        if current_row_index < previous_row_index:
            raise ValueError("Axis-B certificate retries are not in held-row order")
        previous_row_index = current_row_index
        prior_outcomes = retry_outcomes[case_id]
        if prior_outcomes and prior_outcomes[-1] == "success":
            raise ValueError("Axis-B certificate continued after retry success")
        expected_round = len(retries_by_case[case_id]) + 1
        if expected_round > CERTIFICATION_MAX_RETRIES_AFTER_INITIAL:
            raise ValueError("Axis-B certificate retry count exceeds its hard cap")
        precommit_entry = precommit_entries[current_row_index]
        outcome = _validate_certification_attempt(
            attempt,
            expected_round=expected_round,
            expected_retry_sequence=retry_index + 1,
            case_id=case_id,
            certification_context_sha256=certification_context_sha256,
            reference_quad_sha256=str(
                precommit_entry["reference_quad_sha256"]),
            rejected_quad_sha256=str(
                precommit_entry["rejected_quad_sha256"]),
            expected_discrimination_strength=_expected_discrimination_strength(
                holdout._text(
                    holdout._object(
                        precommit_entry.get("reference_quad"),
                        f"Axis-B certificate precommit[{current_row_index}]"
                        ".reference_quad",
                    ).get("testbench"),
                    f"Axis-B certificate precommit[{current_row_index}]"
                    ".testbench",
                )),
            label=f"Axis-B certificate retries[{retry_index}]",
        )
        retries_by_case[case_id].append(attempt)
        prior_outcomes.append(outcome)
    if list(retries_by_case) != expected_retried:
        raise ValueError("Axis-B certificate omitted or reordered a retry case")
    for case_id in expected_retried:
        outcomes = retry_outcomes[case_id]
        if not outcomes or len(outcomes) > CERTIFICATION_MAX_RETRIES_AFTER_INITIAL \
                or outcomes[-1] != "success" \
                or any(value != "retryable_reference_infrastructure"
                       for value in outcomes[:-1]):
            raise ValueError(
                f"Axis-B certificate retry history for {case_id} is incomplete")

    final_joins = holdout._array(
        reconciliation.get("final_joins"), "Axis-B certificate final joins")
    if len(final_joins) != len(rows):
        raise ValueError("Axis-B certificate final-join scope is stale")
    for index, (row, raw_join) in enumerate(zip(rows, final_joins)):
        case_id = _case_id(dict(row["provenance"]))
        final_attempt = (
            retries_by_case[case_id][-1]
            if case_id in retries_by_case else initial_by_case[case_id]
        )
        entry = entries[case_id]
        reference_admission = holdout._object(
            entry.get("reference_admission"),
            f"Axis-B certificate final entry {case_id} reference admission")
        reference_evidence = holdout._object(
            reference_admission.get("evidence"),
            f"Axis-B certificate final entry {case_id} reference evidence")
        rejected_verification = holdout._object(
            entry.get("rejected_verification"),
            f"Axis-B certificate final entry {case_id} rejected verification")
        rejected_evidence = holdout._object(
            rejected_verification.get("evidence"),
            f"Axis-B certificate final entry {case_id} rejected evidence")
        if reference_evidence.get("admission_result_sha256") != \
                final_attempt.get("reference_result_sha256") \
                or reference_evidence.get("verification_sha256") != \
                    final_attempt.get("reference_verification_sha256") \
                or rejected_evidence.get("admission_result_sha256") != \
                    final_attempt.get("rejected_result_sha256") \
                or rejected_evidence.get("verification_sha256") != \
                    final_attempt.get("rejected_verification_sha256"):
            raise ValueError(
                f"Axis-B certificate final evidence for {case_id} is stale")
        expected_join = {
            "case_id": case_id,
            "source": "initial" if final_attempt.get("round") == 0 else "retry",
            "round": final_attempt.get("round"),
            "retry_sequence": final_attempt.get("retry_sequence"),
            "attempt_sha256": holdout._canonical_sha256(final_attempt),
            "reference_result_sha256":
                final_attempt.get("reference_result_sha256"),
            "rejected_result_sha256":
                final_attempt.get("rejected_result_sha256"),
            "reference_admission_evidence_sha256":
                reference_admission.get("evidence_sha256"),
            "rejected_verification_evidence_sha256":
                rejected_verification.get("evidence_sha256"),
        }
        join = holdout._object(
            raw_join, f"Axis-B certificate final_joins[{index}]")
        _exact_keys(
            join, set(expected_join),
            f"Axis-B certificate final_joins[{index}]")
        if dict(join) != expected_join:
            raise ValueError(
                f"Axis-B certificate final join for {case_id} is stale")
    return reconciliation


def _repair_prompt(rejected_code: str) -> str:
    return matrix.repair_prompt(rejected_code)


def _feasible_repair_candidates(
    axis_rows: Sequence[Mapping[str, Any]],
    *, tokenizer: Any, tokenizer_sha256: str, seq_len: int,
) -> tuple[
    dict[str, dict[str, Mapping[str, Any]]],
    dict[tuple[str, str], tuple[Any, ...]],
]:
    return matrix.repair_pool_candidates(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )


def _match_repair_groups(
    candidates: Mapping[str, Mapping[str, Mapping[str, Any]]],
    ranks: Mapping[tuple[str, str], tuple[Any, ...]],
) -> tuple[dict[tuple[str, int], str], list[tuple[str, int]]]:
    return matrix.match_repair_groups(candidates, ranks)


def audit_repair_pool(
    axis_rows: Sequence[Mapping[str, Any]],
    *, tokenizer: Any, tokenizer_sha256: str, seq_len: int,
) -> dict[str, Any]:
    return matrix.audit_repair_pool(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )


def _select_repair_sources(
    axis_rows: Sequence[Mapping[str, Any]],
    *, tokenizer: Any, tokenizer_sha256: str, seq_len: int,
) -> list[Mapping[str, Any]]:
    return matrix.select_repair_sources(
        axis_rows,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
    )


def _declared_repair_sources(
    axis_rows: Sequence[Mapping[str, Any]],
    selected_case_ids: Sequence[str],
) -> list[Mapping[str, Any]]:
    """Resolve one authenticated repair selection without reselecting it."""
    if isinstance(selected_case_ids, (str, bytes)):
        raise ValueError("declared repair selection must be a case-id sequence")
    case_ids = [
        holdout._text(value, f"declared repair case_ids[{index}]")
        for index, value in enumerate(selected_case_ids)
    ]
    if len(case_ids) != matrix.REPAIR_ROWS \
            or len(set(case_ids)) != matrix.REPAIR_ROWS:
        raise ValueError(
            "declared repair selection must contain exactly 36 unique case IDs")

    indexed: dict[str, Mapping[str, Any]] = {}
    for index, row in enumerate(axis_rows):
        identity = holdout._text(
            row.get("case_id"), f"Axis-B repair source[{index}].case_id")
        if identity in indexed:
            raise ValueError(f"Axis-B repair sources duplicate case_id: {identity}")
        indexed[identity] = row
    missing = [identity for identity in case_ids if identity not in indexed]
    if missing:
        raise ValueError(
            "declared repair selection is absent from Axis-B: "
            + ", ".join(missing))

    selected = [indexed[identity] for identity in case_ids]
    groups = [
        holdout._sha256(
            row.get("group_id"), f"declared repair source[{index}].group_id")
        for index, row in enumerate(selected)
    ]
    if len(set(groups)) != matrix.REPAIR_ROWS:
        raise ValueError("declared repair selection reuses an Axis-B source group")
    modes = Counter(
        holdout._text(
            row.get("mode"), f"declared repair source[{index}].mode")
        for index, row in enumerate(selected)
    )
    if dict(modes) != {
            mode: matrix.REPAIRS_PER_MODE for mode in matrix.FAILURE_MODES}:
        raise ValueError(
            "declared repair selection must contain exactly six cases per mode")
    return selected


def _repair_rows(
    axis_rows: Sequence[Mapping[str, Any]],
    *, tokenizer: Any, tokenizer_sha256: str, seq_len: int,
    selected_case_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    repairs = []
    sources = _select_repair_sources(
        axis_rows, tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256, seq_len=seq_len,
    ) if selected_case_ids is None else _declared_repair_sources(
        axis_rows, selected_case_ids)
    for source in sources:
        rejected = str(source["rejected_code"])
        reference = str(source["reference_code"])
        prompt = _repair_prompt(rejected)
        spans = matrix.rejected_mutation_spans(rejected, reference)
        budget = matrix.repair_token_budget(
            prompt=prompt,
            mode=str(source["mode"]),
            spans=spans,
            rejected_code=rejected,
            reference_code=reference,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
            seq_len=seq_len,
        )
        if budget["fits_with_reasoning_headroom"] is not True:
            raise ValueError(
                f"repair source exceeds exact token budget: {source['case_id']}")
        repairs.append({
            "case_id": "repair-" + str(source["case_id"]),
            "source_case_id": source["case_id"],
            "mode": source["mode"],
            "repair_prompt": prompt,
            "repair_prompt_sha256": _sha256_text(prompt),
            "mutation_span_profile": matrix.MUTATION_SPAN_PROFILE,
            "mutation_spans": spans,
            "reference_diff_sha256": matrix.reference_diff_sha256(rejected, reference),
            "diagnosis_contract_sha256": DIAGNOSIS_CONTRACT_SHA256,
            "original_rejection_evidence_sha256":
                source["rejected_failure_evidence_sha256"],
            "reference_admission_evidence_sha256":
                source["reference_admission_evidence_sha256"],
            "token_budget": budget,
            "model_visible_fields": ["repair_prompt"],
        })
    return repairs


def _axis_rows(
    held_rows: Sequence[Mapping[str, Any]],
    quads: Mapping[tuple[int, int, int], Mapping[str, Any]],
    entries: Mapping[str, Mapping[str, Any]],
    source_authority: Mapping[str, Any],
) -> list[dict[str, Any]]:
    axis = []
    for row in held_rows:
        provenance = dict(row["provenance"])
        group = (int(provenance["topic"]), int(provenance["idx"]),
                 int(provenance["tier"]))
        quad = quads[group]
        for field in ("instruction", "code", "testbench"):
            holdout._text(quad.get(field), f"Axis-B reconstructed {group}.{field}")
        if quad["instruction"] != row["prompt"] or quad["code"] != row["reference_code"]:
            raise ValueError(f"Axis-B holdout row {group} is stale against family source")
        case_id = _case_id(provenance)
        entry = entries[case_id]
        oracle = holdout._object(entry["oracle"], f"{case_id}.oracle")
        admission = holdout._object(
            entry["reference_admission"], f"{case_id}.reference_admission")
        rejection = holdout._object(
            entry["rejected_verification"], f"{case_id}.rejected_verification")
        prompt = str(row["prompt"])
        reference = str(row["reference_code"])
        rejected = str(row["rejected_code"])
        testbench = str(quad["testbench"])
        axis.append({
            "case_id": case_id,
            "family": f"topic-{provenance['topic']}",
            "group_id": matrix.source_group_id(*group),
            "mode": provenance["mode"],
            "prompt": prompt,
            "prompt_sha256": _sha256_text(prompt),
            "reference_code": reference,
            "reference_code_sha256": _sha256_text(reference),
            "rejected_code": rejected,
            "rejected_code_sha256": _sha256_text(rejected),
            "testbench": testbench,
            "testbench_sha256": _sha256_text(testbench),
            "interface_sha256": matrix.strict_c_interface_sha256(
                prompt, reference, testbench),
            "oracle_sha256": oracle["evidence_sha256"],
            "reference_admission_evidence_sha256": admission["evidence_sha256"],
            "rejected_failure_evidence_sha256": rejection["evidence_sha256"],
            "provenance": provenance,
            "source_authority": {
                **dict(source_authority),
                "certificate_entry_sha256": holdout._canonical_sha256(entry),
            },
            "model_visible_fields": ["prompt"],
        })
    matrix._validate_axis_rows(axis)
    return axis


def _publish_directory(output_dir: Path, values: Mapping[str, Any]) -> None:
    output_dir = output_dir.resolve(strict=False)
    try:
        if os.path.commonpath((str(ROOT.resolve()), str(output_dir))) != \
                str(ROOT.resolve()):
            raise ValueError("output directory must be inside the repository")
    except ValueError as exc:
        raise ValueError("output directory must be inside the repository") from exc
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        for name, value in values.items():
            payload = (json.dumps(
                value, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            path = staging / name
            with path.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        try:
            os.mkdir(output_dir, mode=0o700)
        except FileExistsError as exc:
            raise FileExistsError(
                f"output directory already exists: {output_dir}") from exc
        # The completion manifest is installed last.  A process interruption
        # can leave a visibly incomplete directory, but can never replace an
        # existing artifact or expose a completion manifest before its rows.
        ordered_names = [
            *(name for name in values if name != "manifest.json"),
            *(name for name in values if name == "manifest.json"),
        ]
        for name in ordered_names:
            os.rename(staging / name, output_dir / name)
        directory_fd = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def materialize(
    *,
    holdout_path: Path,
    holdout_manifest_path: Path,
    parent_output_path: Path,
    parent_manifest_path: Path,
    certificate_path: Path,
    output_dir: Path,
    reconstruct: Callable[[tuple[int, int, int]], Mapping[str, Any]] = _reconstruct_quad,
) -> dict[str, Any]:
    paths = [holdout_path, holdout_manifest_path, parent_output_path,
             parent_manifest_path, certificate_path]
    if len({path.resolve(strict=False) for path in paths}) != len(paths):
        raise ValueError("Axis-B repair authority inputs must be distinct files")
    with ExitStack() as stack:
        snapshots = [stack.enter_context(snapshot_regular_file(path, label=path.name))
                     for path in paths]
        for snapshot in snapshots:
            holdout._require_singly_linked(snapshot, snapshot.label)
        held_snapshot, held_manifest_snapshot, parent_snapshot, \
            parent_manifest_snapshot, certificate_snapshot = snapshots
        certificate_implementation_sha256 = {}
        for field, path in _certificate_implementation_paths().items():
            snapshot = stack.enter_context(snapshot_regular_file(
                path, label=f"Axis-B repair {field}"))
            holdout._require_singly_linked(
                snapshot, f"Axis-B repair {field}")
            snapshots.append(snapshot)
            certificate_implementation_sha256[field] = snapshot.sha256
        implementation_sha256 = {
            field: certificate_implementation_sha256[field]
            for field in _implementation_paths()
        }
        held_manifest = holdout._object(
            holdout._json(held_manifest_snapshot, "Axis-B holdout manifest"),
            "Axis-B holdout manifest")
        parent_manifest = holdout._object(
            holdout._json(parent_manifest_snapshot, "Axis-B parent manifest"),
            "Axis-B parent manifest")
        certificate = holdout._object(
            holdout._json(certificate_snapshot, "Axis-B repair certificate"),
            "Axis-B repair certificate")
        held_bytes = _snapshot_bytes(held_snapshot)
        parent_bytes = _snapshot_bytes(parent_snapshot)
        held_rows = _holdout_rows(
            held_bytes, held_manifest, require_repair_ready=True)
        held_raw_rows = _jsonl_records(held_bytes, "Axis-B holdout")
        parent_rows = _jsonl_records(parent_bytes, "Axis-B parent")
        derivation = holdout._object(held_manifest["derivation"], "Axis-B derivation")
        parent_scope = holdout._object(
            parent_manifest.get("scope"), "Axis-B parent task scope")
        validate_manifest_authority(
            parent_manifest, axis_b_scope_tasks(parent_scope))
        if parent_manifest.get("generator_skips") != {} \
                or parent_manifest.get("output_sha256") != parent_snapshot.sha256 \
                or parent_manifest.get("pair_count") != len(parent_rows) \
                or derivation.get("parent_manifest_sha256") != parent_manifest_snapshot.sha256 \
                or derivation.get("parent_output_sha256") != parent_snapshot.sha256:
            raise ValueError("Axis-B parent/holdout derivation binding is stale")
        parent_provenance = holdout._array(
            parent_manifest.get("accepted_provenance"),
            "Axis-B parent accepted provenance")
        held_provenance = holdout._array(
            held_manifest.get("accepted_provenance"),
            "Axis-B holdout accepted provenance")
        if len(parent_provenance) != len(parent_rows):
            raise ValueError("Axis-B parent provenance count is stale")
        parent_candidates = _repair_candidate_rows(
            parent_rows, parent_provenance, "Axis-B parent")
        split = holdout._object(derivation.get("split"), "Axis-B grouped split")
        indices = holdout._array(
            split.get("holdout_indices"), "Axis-B grouped holdout indices")
        if len(indices) != len(held_raw_rows) or any(
                isinstance(index, bool) or not isinstance(index, int)
                or index < 0 or index >= len(parent_rows) for index in indices) \
                or len(set(indices)) != len(indices):
            raise ValueError("Axis-B grouped holdout indices are stale")
        if [parent_rows[index] for index in indices] != held_raw_rows \
                or [parent_provenance[index] for index in indices] != held_provenance:
            raise ValueError("Axis-B holdout is not the exact bound parent projection")
        train_indices = holdout._array(
            split.get("train_indices"), "Axis-B grouped training indices")
        if any(isinstance(index, bool) or not isinstance(index, int)
               or index < 0 or index >= len(parent_rows) for index in train_indices) \
                or len(set(train_indices)) != len(train_indices) \
                or set(train_indices) & set(indices) \
                or set(train_indices) | set(indices) != set(range(len(parent_rows))):
            raise ValueError("Axis-B grouped split is not an exact parent partition")
        train_groups = {
            str(parent_candidates[index]["group_id"])
            for index in train_indices
        }
        train_modes = Counter(
            str(parent_candidates[index]["mode"]) for index in train_indices)
        if split.get("train_rows") != len(train_indices) \
                or split.get("train_groups") != len(train_groups) \
                or split.get("train_mode_counts") != dict(sorted(train_modes.items())) \
                or set(train_modes) != set(matrix.FAILURE_MODES):
            raise ValueError("Axis-B grouped training split binding is stale")
        snapshots.extend(_validate_source_bindings(
            parent_manifest, stack=stack))
        parent_budget = _token_budget_binding(
            parent_manifest.get("token_budget_binding"),
            "Axis-B parent token budget")
        held_budget = _token_budget_binding(
            held_manifest.get("token_budget_binding"),
            "Axis-B holdout token budget")
        for field in (
                "tokenizer", "tokenizer_sha256", "counting", "seq_len",
                "headroom", "max_tokens"):
            if held_budget.get(field) != parent_budget.get(field):
                raise ValueError("Axis-B parent/holdout token binding is stale")
        tokenizer_path = Path(os.path.abspath(ROOT / str(parent_budget["tokenizer"])))
        try:
            if os.path.commonpath((str(ROOT.resolve()), str(tokenizer_path))) != \
                    str(ROOT.resolve()):
                raise ValueError("Axis-B tokenizer path escapes the repository")
        except ValueError as exc:
            raise ValueError("Axis-B tokenizer path is invalid") from exc
        if tokenizer_path.resolve(strict=False) != tokenizer_path \
                or tokenizer_path in {path.resolve(strict=False) for path in paths}:
            raise ValueError("Axis-B tokenizer path is invalid or aliases authority input")
        tokenizer_snapshot = stack.enter_context(snapshot_regular_file(
            tokenizer_path, label="Axis-B repair tokenizer"))
        snapshots.append(tokenizer_snapshot)
        holdout._require_singly_linked(tokenizer_snapshot, "Axis-B repair tokenizer")
        if tokenizer_snapshot.sha256 != parent_budget["tokenizer_sha256"]:
            raise ValueError("Axis-B parent tokenizer digest is stale")
        tokenizer_bytes = _snapshot_bytes(tokenizer_snapshot)
        repair_tokenizer = ReasoningTokenizer.from_bytes(
            tokenizer_bytes, source=tokenizer_snapshot.source_path)

        expected_split = select_repair_ready_grouped_holdout(
            parent_rows,
            parent_provenance,
            tokenizer=repair_tokenizer,
            tokenizer_sha256=tokenizer_snapshot.sha256,
            seq_len=int(parent_budget["seq_len"]),
            fraction=float(split["requested_holdout_fraction"]),
            seed=int(split["seed"]),
        )
        if json.dumps(
                dict(split), sort_keys=True, separators=(",", ":"),
                ensure_ascii=False) != json.dumps(
                    expected_split, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False):
            raise ValueError("Axis-B repair-ready parent selection is stale")
        declared_repair_case_ids = [
            holdout._text(value, f"Axis-B selected repair cases[{index}]")
            for index, value in enumerate(holdout._array(
                holdout._object(
                    split.get("repair_selection"),
                    "Axis-B repair selection").get("selected_case_ids"),
                "Axis-B selected repair cases"))
        ]

        _exact_keys(certificate, {
            "schema", "holdout_sha256", "holdout_manifest_sha256",
            "parent_output_sha256", "parent_manifest_sha256",
            "implementation", "verifier", "certification_context",
            "certification_context_sha256", "infrastructure_reconciliation",
            "entries",
        }, "Axis-B repair certificate")
        if certificate.get("schema") != CERTIFICATE_SCHEMA \
                or certificate.get("holdout_sha256") != held_snapshot.sha256 \
                or certificate.get("holdout_manifest_sha256") != \
                    held_manifest_snapshot.sha256 \
                or certificate.get("parent_output_sha256") != parent_snapshot.sha256 \
                or certificate.get("parent_manifest_sha256") != \
                    parent_manifest_snapshot.sha256:
            raise ValueError("Axis-B repair certificate source binding is stale")
        validated_certificate_implementation = _validate_certificate_implementation(
            certificate, certificate_implementation_sha256)
        verifier = _validate_verifier(certificate.get("verifier"))
        groups = sorted({
            (int(row["provenance"]["topic"]), int(row["provenance"]["idx"]),
             int(row["provenance"]["tier"]))
            for row in held_rows
        })
        quads = {group: dict(reconstruct(group)) for group in groups}
        precommit = _certification_precommit(held_rows, quads)
        reconciliation_policy = _certification_reconciliation_policy(
            str(precommit["aggregate_sha256"]))
        expected_certification_context = _certification_context(
            parent_output_sha256=parent_snapshot.sha256,
            parent_manifest_sha256=parent_manifest_snapshot.sha256,
            holdout_sha256=held_snapshot.sha256,
            holdout_manifest_sha256=held_manifest_snapshot.sha256,
            implementation=validated_certificate_implementation,
            verifier=verifier,
            reconciliation_policy=reconciliation_policy,
        )
        certification_context_sha256 = _validate_certification_context(
            certificate, expected_certification_context)

        entries = _certificate_entries(
            certificate,
            held_rows,
            quads,
            certification_context_sha256=certification_context_sha256,
        )
        _validate_certificate_reconciliation(
            certificate.get("infrastructure_reconciliation"),
            held_rows,
            quads,
            entries,
            certification_context_sha256=certification_context_sha256,
        )
        parent_bindings = holdout._object(
            parent_manifest["source_bindings"], "Axis-B parent source bindings")
        source_authority = {
            "schema": matrix.AXIS_B_AUTHORITY_SCHEMA,
            "parent_output_sha256": parent_snapshot.sha256,
            "parent_manifest_sha256": parent_manifest_snapshot.sha256,
            "holdout_sha256": held_snapshot.sha256,
            "holdout_manifest_sha256": held_manifest_snapshot.sha256,
            "certificate_sha256": certificate_snapshot.sha256,
            "source_binding_profile": SOURCE_BINDING_PROFILE,
            "source_binding_aggregate_sha256": parent_bindings["aggregate_sha256"],
            **implementation_sha256,
        }
        axis = _axis_rows(held_rows, quads, entries, source_authority)
        repairs = _repair_rows(
            axis,
            tokenizer=repair_tokenizer,
            tokenizer_sha256=tokenizer_snapshot.sha256,
            seq_len=int(parent_budget["seq_len"]),
            selected_case_ids=declared_repair_case_ids,
        )
        matrix._validate_repairs(
            repairs, {str(row["case_id"]): row for row in axis},
            tokenizer=repair_tokenizer,
            tokenizer_sha256=tokenizer_snapshot.sha256,
            seq_len=int(parent_budget["seq_len"]),
        )
        if [str(row["source_case_id"]) for row in repairs] != \
                declared_repair_case_ids:
            raise RuntimeError(
                "repair publication lost its declared source-case ordering")

        axis_payload = json.dumps(
            axis, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
        repair_payload = json.dumps(
            repairs, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
        manifest = {
            "schema": ARTIFACT_SCHEMA,
            "implementation": {
                **certificate_implementation_sha256,
                "mutation_span_profile": matrix.MUTATION_SPAN_PROFILE,
            },
            "source": {
                "holdout_sha256": held_snapshot.sha256,
                "holdout_manifest_sha256": held_manifest_snapshot.sha256,
                "parent_output_sha256": parent_snapshot.sha256,
                "parent_manifest_sha256": parent_manifest_snapshot.sha256,
                "certificate_sha256": certificate_snapshot.sha256,
                "certification_context_sha256": certification_context_sha256,
                "source_binding_profile": SOURCE_BINDING_PROFILE,
                "tokenizer_sha256": tokenizer_snapshot.sha256,
            },
            "verifier": dict(verifier),
            "axis_b_generation": {
                "path": "axis_b_generation.json",
                "sha256": _sha256_bytes(axis_payload),
                "row_count": len(axis),
                "group_count": len({str(row["group_id"]) for row in axis}),
            },
            "repairs": {
                "path": "repairs.json",
                "sha256": _sha256_bytes(repair_payload),
                "row_count": len(repairs),
                "group_count": len({
                    str(row["group_id"]) for row in axis
                    if str(row["case_id"]) in {
                        str(repair["source_case_id"]) for repair in repairs
                    }
                }),
                "mode_counts": dict(sorted(Counter(
                    str(row["mode"]) for row in repairs).items())),
                "mutation_span_profile": matrix.MUTATION_SPAN_PROFILE,
                "diagnosis_contract": DIAGNOSIS_CONTRACT,
                "diagnosis_contract_sha256": DIAGNOSIS_CONTRACT_SHA256,
                "maximum_minimum_roundtrip_tokens": max(
                    int(row["token_budget"]["minimum_roundtrip_tokens"])
                    for row in repairs),
                "reasoning_headroom": matrix.REPAIR_REASONING_HEADROOM,
            },
        }
        publication = {
            "axis_b_generation.json": axis,
            "repairs.json": repairs,
            "manifest.json": manifest,
        }
        for snapshot in snapshots:
            snapshot.assert_unchanged()
    _publish_directory(output_dir, publication)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit or materialize authenticated D62 Axis-B repair cases.")
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--parent-output", type=Path)
    parser.add_argument("--parent-manifest", type=Path)
    parser.add_argument("--certificate", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.audit_only:
        if any(value is not None for value in (
                args.parent_output, args.parent_manifest, args.certificate,
                args.output_dir)):
            parser.error("--audit-only does not accept publication arguments")
        pair_bytes = args.holdout.read_bytes()
        manifest = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
        budget = _token_budget_binding(
            manifest.get("token_budget_binding"), "Axis-B audit token budget")
        tokenizer_path = Path(os.path.abspath(ROOT / str(budget["tokenizer"])))
        tokenizer_bytes = tokenizer_path.read_bytes()
        if _sha256_bytes(tokenizer_bytes) != budget["tokenizer_sha256"]:
            raise ValueError("Axis-B audit tokenizer digest is stale")
        tokenizer = ReasoningTokenizer.from_bytes(
            tokenizer_bytes, source=str(tokenizer_path))
        print(json.dumps(audit_holdout(
            pair_bytes, manifest,
            tokenizer=tokenizer,
            tokenizer_sha256=str(budget["tokenizer_sha256"]),
            seq_len=int(budget["seq_len"]),
        ), indent=2, sort_keys=True))
        return
    if any(value is None for value in (
            args.parent_output, args.parent_manifest, args.certificate,
            args.output_dir)):
        parser.error(
            "publication requires --parent-output, --parent-manifest, "
            "--certificate, and --output-dir")
    result = materialize(
        holdout_path=args.holdout,
        holdout_manifest_path=args.holdout_manifest,
        parent_output_path=args.parent_output,
        parent_manifest_path=args.parent_manifest,
        certificate_path=args.certificate,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
