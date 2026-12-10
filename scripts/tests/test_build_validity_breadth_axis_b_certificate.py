from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import threading
import time
from unittest import mock

import pytest

import build_validity_breadth_axis_b_certificate as builder
from src.verification import engine as admission_engine
from src.generation import overflow_taxonomy


_CONTEXT_SHA256 = "c" * 64


def _row() -> dict:
    return {
        "prompt": "Implement int f_6(int x).",
        "reference_code": "int f_6(int x) { return x + 1; }\n",
        "rejected_code": "int f_6(int x) { return x; }\n",
        "provenance": {
            "topic": 56,
            "idx": 0,
            "tier": 0,
            "mode": "off_by_one",
        },
    }


def _quad() -> dict:
    row = _row()
    return {
        "instruction": row["prompt"],
        "code": row["reference_code"],
        "testbench": (
            "int f_6(int); int main(void) { return f_6(1) == 2 ? 0 : 1; }\n"
        ),
    }


def _row_at(index: int) -> dict:
    row = _row()
    row["prompt"] = f"Implement int f_{6 + index}(int x)."
    row["reference_code"] = (
        f"int f_{6 + index}(int x) {{ return x + {index + 1}; }}\n")
    row["rejected_code"] = f"int f_{6 + index}(int x) {{ return x; }}\n"
    row["provenance"] = {**row["provenance"], "idx": index}
    return row


def _quad_for(row: dict) -> dict:
    function_name = row["reference_code"].split("(", 1)[0].split()[-1]
    return {
        "instruction": row["prompt"],
        "code": row["reference_code"],
        "testbench": (
            f"int {function_name}(int); int main(void) {{ return "
            f"{function_name}(1) == 2 ? 0 : 1; }}\n"
        ),
    }


def _verification(*, admitted: bool, failure_kind=None) -> dict:
    return {
        "success": admitted,
        "failure_kind": failure_kind,
        "execution_attempted": True,
        "layers": {
            "static_analysis": True,
            "compilation": True,
            "execution": admitted,
            "fuzzing": None,
        },
        "errors": [] if admitted else ["Runtime Error: testbench rejected candidate"],
        "_completion_nonce": "1" * 32,
        "_binding_proof_binary": "/tmp/cmodels-test/binding_solution",
        "_binding_completion_nonce": "2" * 32,
    }


def _admission(_verifier, quad, *, require_citation):
    assert require_citation is False
    admitted = quad["code"] == _row()["reference_code"]
    return _result(
        admitted=admitted,
        failure_kind=(
            None if admitted else builder.repairs.CONCLUSIVE_REPAIR_FAILURE_KIND),
    )


def _result(*, admitted: bool, failure_kind=None) -> dict:
    value = {
        "admitted": admitted,
        "verification": _verification(
            admitted=admitted, failure_kind=failure_kind),
        "reasoning": None,
        "adequacy": None,
        "discrimination": None,
    }
    if admitted:
        value.update({
            "reasoning": {"passed": True, "errors": [], "citations": []},
            "adequacy": {"passed": True, "errors": []},
            "discrimination": {
                "discriminates": True, "conclusive": True, "errors": []},
            "discrimination_strength": 0,
        })
    elif failure_kind == "forced_edge_infrastructure_error":
        value["verification"]["layers"]["execution"] = True
        value.update({
            "reasoning": {"passed": True, "errors": [], "citations": []},
            "adequacy": {"passed": True, "errors": []},
            "discrimination": {
                "discriminates": True, "conclusive": True, "errors": []},
            "spec_evidence": [{
                "boundary_key": "forced_edge_infrastructure_error",
                "fired": True,
                "function": None,
                "input": "forced-edge-completeness",
                "ub_kind": "forced-edge audit incomplete: timeout",
            }],
        })
    return value


def _run_certification(reference_results, rejected_results=None):
    row = _row()
    quad = _quad()
    quads = {(56, 0, 0): quad}
    precommit = builder.repairs._certification_precommit([row], quads)
    references = [copy.deepcopy(value) for value in reference_results]
    rejected = [copy.deepcopy(value) for value in (
        rejected_results or [_result(
            admitted=False,
            failure_kind=builder.repairs.CONCLUSIVE_REPAIR_FAILURE_KIND,
        ) for _ in references]
    )]
    calls = []

    def admission(_verifier, candidate, *, require_citation):
        assert require_citation is False
        is_reference = candidate["code"] == row["reference_code"]
        calls.append("reference" if is_reference else "rejected")
        source = references if is_reference else rejected
        if not source:
            raise AssertionError("unexpected extra admission call")
        return source.pop(0)

    entries, reconciliation = builder._certify_rows(
        [row],
        quads,
        certification_context_sha256=_CONTEXT_SHA256,
        verifier_factory=object,
        admission_fn=admission,
        workers=1,
        precommit=precommit,
    )
    indexed = builder.repairs._certificate_entries(
        {"entries": entries},
        [row],
        quads,
        certification_context_sha256=_CONTEXT_SHA256,
    )
    builder.repairs._validate_certificate_reconciliation(
        reconciliation, [row], quads, indexed,
        certification_context_sha256=_CONTEXT_SHA256)
    return entries, reconciliation, calls, indexed


def _restamp_reconciliation(value):
    payload = {
        key: item for key, item in value.items()
        if key != "evidence_sha256"
    }
    value["evidence_sha256"] = builder.holdout._canonical_sha256(payload)


def _trap_timeout_result() -> dict:
    """Exact live admit_c_quad shape when the later collapse trap times out."""
    value = _result(admitted=False, failure_kind="infrastructure_timeout")
    value["verification"]["layers"]["execution"] = True
    value["verification"]["errors"] = ["trap timed out"]
    value["adequacy"] = {"passed": True, "errors": []}
    value["discrimination"] = {
        "discriminates": True, "conclusive": True, "errors": [],
    }
    return value


def _restamp_success_result_attack(entries, reconciliation, mutation):
    """Restamp every public digest after mutating one successful raw result."""
    hostile_entries = copy.deepcopy(entries)
    hostile = copy.deepcopy(reconciliation)
    attempt = hostile["initial_attempts"][0]
    mutation(attempt["reference_result"])
    attempt["reference_result_sha256"] = \
        builder.holdout._canonical_sha256(attempt["reference_result"])
    attempt["reference_verification_sha256"] = \
        builder.holdout._canonical_sha256(
            attempt["reference_result"]["verification"])
    evidence = hostile_entries[0]["reference_admission"]["evidence"]
    evidence["verification"] = copy.deepcopy(
        attempt["reference_result"]["verification"])
    evidence["verification_sha256"] = \
        attempt["reference_verification_sha256"]
    evidence["admission_result_sha256"] = attempt["reference_result_sha256"]
    hostile_entries[0]["reference_admission"]["evidence_sha256"] = \
        builder.holdout._canonical_sha256(evidence)
    join = hostile["final_joins"][0]
    join["attempt_sha256"] = builder.holdout._canonical_sha256(attempt)
    join["reference_result_sha256"] = attempt["reference_result_sha256"]
    join["reference_admission_evidence_sha256"] = \
        hostile_entries[0]["reference_admission"]["evidence_sha256"]
    _restamp_reconciliation(hostile)
    indexed = builder.repairs._certificate_entries(
        {"entries": hostile_entries},
        [_row()],
        {(56, 0, 0): _quad()},
        certification_context_sha256=_CONTEXT_SHA256,
    )
    return hostile, indexed


def test_certify_entry_emits_validator_accepted_behavioral_evidence():
    row = _row()
    quad = _quad()
    entry = builder._certify_entry(
        row,
        quad,
        certification_context_sha256=_CONTEXT_SHA256,
        verifier_factory=object,
        admission_fn=_admission,
    )
    indexed = builder.repairs._certificate_entries(
        {"entries": [entry]},
        [row],
        {(56, 0, 0): quad},
        certification_context_sha256=_CONTEXT_SHA256,
    )
    assert list(indexed) == ["axis-b-t56-i0-c0-off_by_one"]
    assert entry["reference_admission"]["admitted"] is True
    assert entry["rejected_verification"]["conclusive"] is True
    assert entry["certification_context_sha256"] == _CONTEXT_SHA256
    assert entry["oracle"]["evidence"][
        "certification_context_sha256"] == _CONTEXT_SHA256


@pytest.mark.parametrize("surface", [
    "legacy_entry",
    "oracle",
    "reference_admission",
    "rejected_verification",
])
def test_certificate_entries_reject_top_level_or_nested_context_restamping(
        surface):
    row = _row()
    quad = _quad()
    entry = builder._certify_entry(
        row,
        quad,
        certification_context_sha256=_CONTEXT_SHA256,
        verifier_factory=object,
        admission_fn=_admission,
    )
    if surface == "legacy_entry":
        entry.pop("certification_context_sha256")
        for evidence_surface in (
                "oracle", "reference_admission", "rejected_verification"):
            evidence = entry[evidence_surface]["evidence"]
            evidence.pop("certification_context_sha256")
            entry[evidence_surface]["evidence_sha256"] = \
                builder.holdout._canonical_sha256(evidence)
    else:
        evidence = entry[surface]["evidence"]
        evidence["certification_context_sha256"] = "d" * 64
        entry[surface]["evidence_sha256"] = \
            builder.holdout._canonical_sha256(evidence)

    with pytest.raises(ValueError, match="certification context"):
        builder.repairs._certificate_entries(
            {
                "certification_context_sha256": _CONTEXT_SHA256,
                "entries": [entry],
            },
            [row],
            {(56, 0, 0): quad},
            certification_context_sha256=_CONTEXT_SHA256,
        )


def test_certify_entry_rejects_inconclusive_negative():
    def inconclusive(_verifier, quad, *, require_citation):
        admitted = quad["code"] == _row()["reference_code"]
        return _result(
            admitted=admitted,
            failure_kind=None if admitted else "testbench_incomplete",
        )

    with pytest.raises(ValueError, match="completed behavioral rejection"):
        builder._certify_entry(
            _row(),
            _quad(),
            certification_context_sha256=_CONTEXT_SHA256,
            verifier_factory=object,
            admission_fn=inconclusive,
        )


def test_certify_entry_rejects_partial_reference_execution():
    def partial(_verifier, quad, *, require_citation):
        admitted = quad["code"] == _row()["reference_code"]
        verification = _verification(
            admitted=admitted,
            failure_kind=None if admitted else builder.repairs.CONCLUSIVE_REPAIR_FAILURE_KIND,
        )
        if admitted:
            verification["execution_attempted"] = False
        value = _result(
            admitted=admitted,
            failure_kind=None if admitted else builder.repairs.CONCLUSIVE_REPAIR_FAILURE_KIND,
        )
        value["verification"] = verification
        return value

    with pytest.raises(ValueError, match="completed admission result"):
        builder._certify_entry(
            _row(),
            _quad(),
            certification_context_sha256=_CONTEXT_SHA256,
            verifier_factory=object,
            admission_fn=partial,
        )


def test_certify_rows_preserves_all_initial_results_and_cross_kind_retries():
    entries, reconciliation, calls, _indexed = _run_certification([
        _result(admitted=False, failure_kind="infrastructure_timeout"),
        _result(
            admitted=False,
            failure_kind="forced_edge_infrastructure_error"),
        _result(admitted=True),
    ])
    assert calls == ["reference", "rejected"] * 3
    assert reconciliation["initial_case_count"] == 1
    assert len(reconciliation["initial_attempts"]) == 1
    assert reconciliation["retried_case_ids"] == [
        "axis-b-t56-i0-c0-off_by_one"]
    assert [attempt["retry_sequence"] for attempt in reconciliation["retries"]] \
        == [1, 2]
    assert [attempt["round"] for attempt in reconciliation["retries"]] == [1, 2]
    assert [attempt["reference_failure_kind"] for attempt in (
        reconciliation["initial_attempts"] + reconciliation["retries"]
    )] == [
        "infrastructure_timeout", "forced_edge_infrastructure_error", None]
    final_attempt = reconciliation["retries"][-1]
    reference_evidence = entries[0]["reference_admission"]["evidence"]
    rejected_evidence = entries[0]["rejected_verification"]["evidence"]
    assert reference_evidence["admission_result_sha256"] == \
        final_attempt["reference_result_sha256"]
    assert rejected_evidence["admission_result_sha256"] == \
        final_attempt["rejected_result_sha256"]


def test_certify_rows_accepts_live_trap_timeout_shape_then_fresh_success():
    entries, reconciliation, calls, _indexed = _run_certification([
        _trap_timeout_result(),
        _result(admitted=True),
    ])
    assert calls == ["reference", "rejected"] * 2
    assert reconciliation["initial_attempts"][0][
        "reference_failure_kind"] == "infrastructure_timeout"
    assert reconciliation["retries"][0]["outcome"] == "success"
    assert entries[0]["reference_admission"]["admitted"] is True


def test_certify_rows_accepts_analyzer_timeout_after_completed_execution():
    timeout = _result(
        admitted=False, failure_kind="infrastructure_timeout")
    timeout["verification"]["layers"].update({
        "static_analysis": False,
        "compilation": True,
        "execution": True,
    })
    timeout["verification"]["errors"] = ["Static Analysis Error: gcc timed out"]
    entries, reconciliation, calls, _indexed = _run_certification([
        timeout,
        _result(admitted=True),
    ])
    assert calls == ["reference", "rejected"] * 2
    assert reconciliation["initial_attempts"][0]["reference_failure_kind"] \
        == "infrastructure_timeout"
    assert entries[0]["reference_admission"]["admitted"] is True


def test_early_compiled_timeout_requires_an_execution_attempt():
    malformed = _result(
        admitted=False, failure_kind="infrastructure_timeout")
    malformed["verification"]["layers"]["static_analysis"] = False
    malformed["verification"]["execution_attempted"] = False
    malformed["verification"]["errors"] = ["Static Analysis Error: timeout"]
    with pytest.raises(ValueError, match="did not attempt execution"):
        _run_certification([malformed])


@pytest.mark.parametrize("field", ["verification", "discrimination"])
def test_retryable_timeout_rejects_empty_diagnostics(field):
    malformed = _trap_timeout_result()
    malformed[field]["errors"] = [""]
    with pytest.raises(ValueError, match="errors|discrimination"):
        _run_certification([malformed])


def test_consumer_accepts_actual_admit_c_quad_trap_timeout_shape():
    class TrapTimeoutVerifier:
        require_distinct_outputs = False

        def verify_c_code(self, _code, _testbench):
            value = _verification(admitted=True)
            value["layers"]["execution"] = True
            return value

        def verify_testbench_discriminates(self, _code, _testbench):
            return {
                "discriminates": True, "conclusive": True, "errors": [],
            }

        def verify_testbench_discriminates_trap(self, _code, _testbench):
            return {
                "discriminates": True,
                "conclusive": False,
                "errors": ["trap timed out"],
                "failure_kind": "infrastructure_timeout",
            }

    with mock.patch.object(
            admission_engine,
            "verify_testbench_adequacy",
            return_value={"passed": True, "errors": []}):
        result = builder.admit_c_quad(
            TrapTimeoutVerifier(),
            {"code": "int f_6(int x){return x+1;}",
             "testbench": "int main(void){return 0;}",
             "reasoning": "complete reasoning"},
            require_citation=False,
        )

    assert result == _trap_timeout_result()
    builder.repairs._validate_admission_payload(
        result,
        outcome="retryable_reference_infrastructure",
        label="actual trap timeout",
    )


@pytest.mark.parametrize("optional_fields", [
    {
        "thought_verdict": {
            "verdict": "pass",
            "deterministic_rejected": False,
            "deterministic_reasons": [],
            "judge_verdict": "not_run",
            "judge_flaws": [],
            "judge_errors": [],
        },
    },
    {
        "test_evolution": {
            "applicable": False,
            "applicability_mode": None,
            "skip_reason": "unresolved_target_signature",
            "evidence_kind": None,
            "discriminated": False,
            "evolved_input": None,
            "ub_kind": None,
            "rounds_run": 0,
            "coverage_complete": False,
            "probe_telemetry": {
                "clear": 0,
                "findings": 0,
                "inconclusive": 0,
                "requested": 0,
                "unassessed": 0,
            },
        },
    },
    {
        "test_evolution": {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "evidence_kind": None,
            "discriminated": False,
            "evolved_input": None,
            "ub_kind": None,
            "rounds_run": 1,
            "coverage_complete": False,
            "probe_telemetry": {
                "clear": 1,
                "compile_groups": 1,
                "execution_attempts": 1,
                "findings": 0,
                "inconclusive": 0,
                "link_groups": 1,
                "requested": 1,
                "unassessed": 0,
            },
        },
    },
    {
        "test_evolution": {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "evidence_kind": None,
            "discriminated": False,
            "evolved_input": None,
            "ub_kind": None,
            "rounds_run": 1,
            "coverage_complete": True,
            "probe_telemetry": {
                "clear": 9,
                "compile_groups": 2,
                "execution_attempts": 9,
                "findings": 0,
                "inconclusive": 0,
                "link_groups": 2,
                "requested": 9,
                "unassessed": 0,
            },
        },
    },
    {
        "spec_evidence": [{
            "fired": True,
            "function": "f_6",
            "input": "46341",
            "boundary_key": ["int", "mul"],
            "ub_kind": "signed integer overflow",
        }],
        "spec_judge_verdict": {
            "task_justified": True,
            "evidence": ["instruction requires this input bound"],
            "verdict": "admit",
            "errors": [],
        },
    },
    {
        "spec_evidence": [{
            "fired": True,
            "function": "f_6",
            "input": "2",
            "boundary_key": None,
            "ub_kind": "signed integer overflow",
        }],
        "spec_judge_verdict": {
            "task_justified": True,
            "evidence": ["instruction requires this input bound"],
            "verdict": "admit",
            "errors": [],
        },
    },
])
def test_certificate_accepts_coherent_current_optional_gate_payloads(
        optional_fields):
    result = _result(admitted=True)
    result.update(optional_fields)
    entries, reconciliation, calls, _indexed = _run_certification([result])
    assert calls == ["reference", "rejected"]
    assert reconciliation["initial_attempts"][0]["outcome"] == "success"
    assert entries[0]["reference_admission"]["admitted"] is True


def test_test_evolution_telemetry_allowlist_covers_current_producer_source():
    """Fail when either producer adds a literal telemetry field unseen here."""
    strict_verification = Path(admission_engine.__file__).resolve().parent
    sources = (
        (strict_verification / "forced_edge_audit.py", "_probe_many",
         {"telemetry"}),
        (strict_verification / "test_evolution.py", "evolve_and_discriminate",
         {"probe_telemetry"}),
    )
    observed = set()
    for source_path, function_name, mapping_names in sources:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function_name
        )
        for node in ast.walk(function):
            if isinstance(node, ast.Subscript) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id in mapping_names \
                    and isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str):
                observed.add(node.slice.value)
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id in mapping_names \
                    and node.func.attr in {"get", "setdefault"} \
                    and node.args \
                    and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                observed.add(node.args[0].value)
            if isinstance(node.func, ast.Name) and node.args:
                key_index = 1 if node.func.id == "split_or_mark" else 0
                if node.func.id in {"note", "split_or_mark"} \
                        and len(node.args) > key_index \
                        and isinstance(node.args[key_index], ast.Constant) \
                        and isinstance(node.args[key_index].value, str):
                    observed.add(node.args[key_index].value)
    allowed = (
        builder.repairs._TEST_EVOLUTION_TELEMETRY_COUNTER_FIELDS
        | builder.repairs._TEST_EVOLUTION_TELEMETRY_BOOL_FIELDS
        | builder.repairs._TEST_EVOLUTION_TELEMETRY_TEXT_FIELDS
    )
    assert observed == allowed, {
        "unvalidated": sorted(observed - allowed),
        "stale": sorted(allowed - observed),
    }


@pytest.mark.parametrize("testbench", [
    "int main(void){assert(f(1)==2);assert(f(2)==0x3);}",
    "int main(void){assert(f(1)==(unsigned int) 02);}",
    "int main(void){/* assert(f(1)==99); */ assert(f(1)==-2);}",
    'int main(void){const char *s="assert(f(1)==99)";return s[0];}',
])
def test_discrimination_strength_replay_matches_current_producer(testbench):
    assert builder.repairs._DISCRIMINATION_EXPECTED_RE.pattern == \
        admission_engine._ASSERT_EXPECTED_RE.pattern
    assert builder.repairs._expected_discrimination_strength(testbench) == \
        admission_engine._distinct_expected_outputs(testbench)


def test_f6_boundary_allowlist_matches_current_taxonomy():
    expected = (
        set(overflow_taxonomy.RESULT_OVERFLOW_BOUNDARIES)
        | set(overflow_taxonomy.NEGATIVE_EDGE_BOUNDARIES)
        | set(overflow_taxonomy.SIGNED_DIVISION_OVERFLOW_PAIRS)
    )
    assert builder.repairs._F6_BOUNDARY_KEYS == expected


def test_certify_rows_finishes_all_initials_then_retries_serially_in_order():
    rows = [_row_at(0), _row_at(1)]
    quads = {
        (56, index, 0): _quad_for(row)
        for index, row in enumerate(rows)
    }
    precommit = builder.repairs._certification_precommit(rows, quads)
    initial_reference_barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    reference_calls = {row["reference_code"]: 0 for row in rows}
    initial_negatives = set()
    retry_order = []
    retry_active = 0
    max_retry_active = 0

    def admission(_verifier, quad, *, require_citation):
        nonlocal retry_active, max_retry_active
        assert require_citation is False
        code = quad["code"]
        if code in reference_calls:
            with lock:
                reference_calls[code] += 1
                attempt_number = reference_calls[code]
            if attempt_number == 1:
                initial_reference_barrier.wait()
                return _result(
                    admitted=False, failure_kind="infrastructure_timeout")
            with lock:
                assert len(initial_negatives) == len(rows)
                retry_order.append(code)
                retry_active += 1
                max_retry_active = max(max_retry_active, retry_active)
            time.sleep(0.01)
            with lock:
                retry_active -= 1
            return _result(admitted=True)
        with lock:
            reference_code = next(
                row["reference_code"] for row in rows
                if row["rejected_code"] == code)
            if reference_calls[reference_code] == 1:
                initial_negatives.add(reference_code)
        return _result(
            admitted=False,
            failure_kind=builder.repairs.CONCLUSIVE_REPAIR_FAILURE_KIND,
        )

    entries, reconciliation = builder._certify_rows(
        rows,
        quads,
        certification_context_sha256=_CONTEXT_SHA256,
        verifier_factory=object,
        admission_fn=admission,
        workers=2,
        precommit=precommit,
    )
    indexed = builder.repairs._certificate_entries(
        {"entries": entries}, rows, quads,
        certification_context_sha256=_CONTEXT_SHA256)
    builder.repairs._validate_certificate_reconciliation(
        reconciliation, rows, quads, indexed,
        certification_context_sha256=_CONTEXT_SHA256)
    assert retry_order == [row["reference_code"] for row in rows]
    assert max_retry_active == 1
    assert [attempt["retry_sequence"] for attempt in reconciliation["retries"]] \
        == [1, 2]
    assert reconciliation["retried_case_ids"] == [
        builder.repairs._case_id(row["provenance"]) for row in rows]


def test_certify_rows_does_not_retry_an_initial_success():
    _entries, reconciliation, calls, _indexed = _run_certification([
        _result(admitted=True),
    ])
    assert calls == ["reference", "rejected"]
    assert reconciliation["retried_case_ids"] == []
    assert reconciliation["retries"] == []
    assert reconciliation["final_joins"][0]["source"] == "initial"


@pytest.mark.parametrize("failure_kind", [
    "infrastructure_error",
    "testbench_inadequate",
    "compilation_error",
])
def test_certify_rows_never_retries_nonclosed_reference_failures(failure_kind):
    with pytest.raises(ValueError, match="reference was not admitted"):
        _run_certification([
            _result(admitted=False, failure_kind=failure_kind),
        ])


def test_certify_rows_never_retries_negative_lane_infrastructure():
    negative = _result(
        admitted=False, failure_kind="infrastructure_timeout")
    with pytest.raises(ValueError, match="completed behavioral rejection"):
        _run_certification([
            _result(admitted=False, failure_kind="infrastructure_timeout"),
        ], [negative])


@pytest.mark.parametrize("malformed", [
    {},
    {"admitted": False},
    {"admitted": False, "verification": "timeout"},
    {
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "infrastructure_timeout",
        },
        "reasoning": None,
        "adequacy": None,
        "discrimination": None,
    },
    {
        "admitted": True,
        "verification": _verification(
            admitted=False, failure_kind="infrastructure_timeout"),
    },
])
def test_certify_rows_never_retries_malformed_reference_results(malformed):
    with pytest.raises(ValueError):
        _run_certification([malformed])


def test_certify_rows_process_exception_is_terminal():
    row = _row()
    quad = _quad()
    quads = {(56, 0, 0): quad}
    precommit = builder.repairs._certification_precommit([row], quads)
    calls = []

    def raising(_verifier, _quad_value, *, require_citation):
        calls.append(require_citation)
        raise OSError("verifier process vanished")

    with pytest.raises(OSError, match="process vanished"):
        builder._certify_rows(
            [row],
            quads,
            certification_context_sha256=_CONTEXT_SHA256,
            verifier_factory=object,
            admission_fn=raising,
            workers=1,
            precommit=precommit,
        )
    assert calls == [False]


def test_certify_rows_hard_fails_after_exactly_two_retries():
    with pytest.raises(RuntimeError, match="exhausted 2 complete two-sided"):
        _run_certification([
            _result(admitted=False, failure_kind="infrastructure_timeout"),
            _result(
                admitted=False,
                failure_kind="forced_edge_infrastructure_error"),
            _result(admitted=False, failure_kind="infrastructure_timeout"),
        ])


def test_full_quad_precommit_binds_reasoning_and_topic_fields():
    row = _row()
    first_quad = {**_quad(), "reasoning": "first", "topic": {"id": 56}}
    second_quad = {**first_quad, "reasoning": "second"}
    first = builder.repairs._certification_precommit(
        [row], {(56, 0, 0): first_quad})
    second = builder.repairs._certification_precommit(
        [row], {(56, 0, 0): second_quad})
    assert first["aggregate_sha256"] != second["aggregate_sha256"]
    assert first["entries"][0]["reference_quad_sha256"] != \
        second["entries"][0]["reference_quad_sha256"]


def test_admission_cannot_mutate_a_sealed_full_quad():
    row = _row()
    quad = {**_quad(), "reasoning": {"trace": ["sealed"]}}
    precommit = builder.repairs._certification_precommit(
        [row], {(56, 0, 0): quad})

    def mutating(_verifier, candidate, *, require_citation):
        candidate["reasoning"]["trace"].append("mutated")
        return _result(admitted=True)

    with pytest.raises(RuntimeError, match="mutated its sealed quad"):
        builder._run_certification_attempt(
            row,
            quad,
            precommit_entry=precommit["entries"][0],
            certification_context_sha256=_CONTEXT_SHA256,
            verifier_factory=object,
            admission_fn=mutating,
        )


@pytest.mark.parametrize("mutation", [
    "retry_sequence",
    "retry_after_success",
    "final_join",
    "precommit",
    "allowed_kind",
    "hard_cap",
])
def test_reconciliation_rejects_restamped_hostile_mutations(mutation):
    entries, reconciliation, _calls, indexed = _run_certification([
        _result(admitted=False, failure_kind="infrastructure_timeout"),
        _result(admitted=True),
    ])
    hostile = copy.deepcopy(reconciliation)
    if mutation == "retry_sequence":
        hostile["retries"][0]["retry_sequence"] = 2
    elif mutation == "retry_after_success":
        extra = copy.deepcopy(hostile["retries"][-1])
        extra["round"] = 2
        extra["retry_sequence"] = 2
        hostile["retries"].append(extra)
    elif mutation == "final_join":
        hostile["final_joins"][0]["reference_result_sha256"] = "0" * 64
    elif mutation == "precommit":
        hostile["precommit"]["entries"][0]["reference_quad"][
            "reasoning"] = "forged"
        hostile["precommit"]["entries"][0]["reference_quad_sha256"] = \
            builder.repairs._quad_sha256(
                hostile["precommit"]["entries"][0]["reference_quad"])
        hostile["precommit"]["aggregate_sha256"] = \
            builder.holdout._canonical_sha256(
                hostile["precommit"]["entries"])
    elif mutation == "allowed_kind":
        hostile["allowed_reference_failure_kinds"].append(
            "infrastructure_error")
    elif mutation == "hard_cap":
        hostile["max_retries_after_initial"] = 3
    _restamp_reconciliation(hostile)
    with pytest.raises(ValueError):
        builder.repairs._validate_certificate_reconciliation(
            hostile,
            [_row()],
            {(56, 0, 0): _quad()},
            indexed,
            certification_context_sha256=_CONTEXT_SHA256,
        )


def test_reconciliation_rejects_v3_style_subset_raw_result_after_restamp():
    _entries, reconciliation, _calls, indexed = _run_certification([
        _result(admitted=False, failure_kind="infrastructure_timeout"),
        _result(admitted=True),
    ])
    hostile = copy.deepcopy(reconciliation)
    attempt = hostile["initial_attempts"][0]
    attempt["reference_result"] = {
        "admitted": attempt["reference_result"]["admitted"],
        "verification": attempt["reference_result"]["verification"],
    }
    attempt["reference_result_sha256"] = \
        builder.holdout._canonical_sha256(attempt["reference_result"])
    _restamp_reconciliation(hostile)
    with pytest.raises(ValueError, match="admission payload keys are stale"):
        builder.repairs._validate_certificate_reconciliation(
            hostile, [_row()], {(56, 0, 0): _quad()}, indexed,
            certification_context_sha256=_CONTEXT_SHA256)


@pytest.mark.parametrize("mutation", [
    lambda result: result.__setitem__("discrimination_strength", 999),
    lambda result: result["discrimination"].__setitem__(
        "unprobeable_target", True),
    lambda result: result.__setitem__("thought_verdict", {
        "verdict": "reject",
        "deterministic_rejected": True,
        "deterministic_reasons": ["contradiction"],
        "judge_verdict": "not_run",
        "judge_flaws": [],
        "judge_errors": [],
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": "generic_ubsan",
        "discriminated": True,
        "evolved_input": [46341],
        "ub_kind": "signed integer overflow",
        "rounds_run": 1,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 0,
            "findings": 1,
            "inconclusive": 0,
            "unassessed": 0,
            "stopped_conclusively": True,
        },
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 1,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 1,
            "execution_attempts": 1,
            "findings": 0,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 1,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 1,
            "compile_groups": 1,
            "execution_attempts": 1,
            "external_tracer_backend":
                "linux-ptrace-all-thread-shstk-boundary-x86_64-v3",
            "external_tracer_requested": 0,
            "external_tracer_marker_authenticated": 0,
            "external_tracer_shstk_locked": 0,
            "external_tracer_boundary_authenticated": 0,
            "external_tracer_threaded_marker_authenticated": 0,
            "external_tracer_threaded_conclusive_probes": 0,
            "findings": 0,
            "inconclusive": 0,
            "link_groups": 1,
            "unassessed": 0,
        },
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 0,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 1,
            "execution_attempts": 1,
            "findings": 0,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 1,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 1,
            "execution_attempts": 0,
            "findings": 0,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }),
    lambda result: result.__setitem__("test_evolution", {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 1,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 0,
            "findings": 1,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }),
    lambda result: result.update({
        "spec_evidence": [{
            "fired": True,
            "function": "f_6",
            "input": "46341",
            "boundary_key": ["int", "mul"],
            "ub_kind": "signed integer overflow",
        }],
        "spec_judge_verdict": {
            "task_justified": False,
            "evidence": [],
            "verdict": "reject",
            "errors": [],
        },
    }),
    lambda result: result.update({
        "spec_evidence": [{
            "fired": True,
            "function": "f_6",
            "input": "46341",
            "boundary_key": ["bogus", "bogus"],
            "ub_kind": "signed integer overflow",
        }],
        "spec_judge_verdict": {
            "task_justified": True,
            "evidence": ["forged taxonomy"],
            "verdict": "admit",
            "errors": [],
        },
    }),
    lambda result: result.update({
        "spec_evidence": [{
            "fired": True,
            "function": "f_6",
            "input": "46341",
            "boundary_key": ["int", "mul"],
            "ub_kind": "signed integer overflow",
        }] * 2,
        "spec_judge_verdict": {
            "task_justified": True,
            "evidence": ["duplicated evidence"],
            "verdict": "admit",
            "errors": [],
        },
    }),
])
def test_reconciliation_rejects_restamped_optional_gate_contradictions(mutation):
    entries, reconciliation, _calls, _indexed = _run_certification([
        _result(admitted=True),
    ])
    hostile, indexed = _restamp_success_result_attack(
        entries, reconciliation, mutation)
    with pytest.raises(ValueError):
        builder.repairs._validate_certificate_reconciliation(
            hostile, [_row()], {(56, 0, 0): _quad()}, indexed,
            certification_context_sha256=_CONTEXT_SHA256)


def test_certificate_rejects_restamped_unknown_verification_key():
    entries, reconciliation, _calls, _indexed = _run_certification([
        _result(admitted=True),
    ])
    with pytest.raises(ValueError, match="reference was not freshly admitted"):
        _restamp_success_result_attack(
            entries,
            reconciliation,
            lambda result: result["verification"].__setitem__(
                "forged_terminal_claim", True),
        )


def test_retryable_f6_requires_complete_current_finding_shape():
    malformed = _result(
        admitted=False, failure_kind="forced_edge_infrastructure_error")
    malformed["spec_evidence"] = ["forged"]
    with pytest.raises(ValueError, match="spec_evidence"):
        _run_certification([malformed])


def test_retryable_f6_rejects_duplicate_current_findings():
    malformed = _result(
        admitted=False, failure_kind="forced_edge_infrastructure_error")
    malformed["spec_evidence"] *= 2
    with pytest.raises(ValueError, match="singleton current finding"):
        _run_certification([malformed])


@pytest.mark.parametrize("malformed", [
    _trap_timeout_result(),
    _result(admitted=False, failure_kind="forced_edge_infrastructure_error"),
])
def test_late_retryable_results_require_completed_primary_verification(malformed):
    malformed = copy.deepcopy(malformed)
    malformed["verification"]["layers"]["static_analysis"] = False
    with pytest.raises(ValueError, match="completed primary verification"):
        _run_certification([malformed])


def test_reconciliation_rejects_raw_attempt_context_transplant():
    entries, reconciliation, _calls, _indexed = _run_certification([
        _result(admitted=True),
    ])
    transplanted_context = "d" * 64
    transplanted_entries = copy.deepcopy(entries)
    for entry in transplanted_entries:
        entry["certification_context_sha256"] = transplanted_context
        for surface in (
                "oracle", "reference_admission", "rejected_verification"):
            evidence = entry[surface]["evidence"]
            evidence["certification_context_sha256"] = transplanted_context
            entry[surface]["evidence_sha256"] = \
                builder.holdout._canonical_sha256(evidence)
    indexed = builder.repairs._certificate_entries(
        {"entries": transplanted_entries},
        [_row()],
        {(56, 0, 0): _quad()},
        certification_context_sha256=transplanted_context,
    )
    hostile = copy.deepcopy(reconciliation)
    join = hostile["final_joins"][0]
    join["reference_admission_evidence_sha256"] = \
        transplanted_entries[0]["reference_admission"]["evidence_sha256"]
    join["rejected_verification_evidence_sha256"] = \
        transplanted_entries[0]["rejected_verification"]["evidence_sha256"]
    _restamp_reconciliation(hostile)
    with pytest.raises(ValueError, match="certification context"):
        builder.repairs._validate_certificate_reconciliation(
            hostile, [_row()], {(56, 0, 0): _quad()}, indexed,
            certification_context_sha256=transplanted_context)


@pytest.mark.parametrize("mutation", [
    "missing_initial",
    "duplicate_initial",
    "missing_retry",
    "duplicate_retry",
])
def test_reconciliation_rejects_omitted_or_duplicate_attempts(mutation):
    _entries, reconciliation, _calls, indexed = _run_certification([
        _result(admitted=False, failure_kind="infrastructure_timeout"),
        _result(admitted=True),
    ])
    hostile = copy.deepcopy(reconciliation)
    if mutation == "missing_initial":
        hostile["initial_attempts"] = []
    elif mutation == "duplicate_initial":
        hostile["initial_attempts"].append(copy.deepcopy(
            hostile["initial_attempts"][0]))
    elif mutation == "missing_retry":
        hostile["retries"] = []
    else:
        duplicate = copy.deepcopy(hostile["retries"][0])
        duplicate["round"] = 2
        duplicate["retry_sequence"] = 2
        hostile["retries"].append(duplicate)
    _restamp_reconciliation(hostile)
    with pytest.raises(ValueError):
        builder.repairs._validate_certificate_reconciliation(
            hostile, [_row()], {(56, 0, 0): _quad()}, indexed,
            certification_context_sha256=_CONTEXT_SHA256)


def test_publish_directory_is_exclusive_and_manifest_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    output = tmp_path / "bundle"
    payloads = {
        "axis_b.holdout.jsonl": b"{}\n",
        "manifest.json": b'{"schema":"test"}\n',
    }
    builder._publish_directory(output, payloads)
    assert (output / "axis_b.holdout.jsonl").read_bytes() == b"{}\n"
    assert json.loads((output / "manifest.json").read_text()) == {"schema": "test"}
    with pytest.raises(FileExistsError, match="already exists"):
        builder._publish_directory(output, payloads)


def test_publish_directory_rejects_escape(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(builder, "ROOT", root)
    with pytest.raises(ValueError, match="inside the repository"):
        builder._publish_directory(
            tmp_path / "outside",
            {"manifest.json": b"{}\n"},
        )


def test_build_bundle_rejects_boolean_worker_count(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        builder.build_bundle(
            parent_output_path=tmp_path / "parent.jsonl",
            parent_manifest_path=tmp_path / "parent.manifest.json",
            output_dir=tmp_path / "bundle",
            workers=True,
        )
