"""Hermetic tests for the bound test-evolution yield measurement."""

import json
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from audits import evolvecoder_yield_delta as yd


def test_corpus_loader_dependencies_are_source_bound():
    assert {
        "scripts/strict_c_holdout_guard.py",
        "scripts/strict_c_admission_envelope.py",
    } <= set(yd.SOURCE_PATHS)


def _report(total, reject_ids, rejects=None, sample_ids=None):
    report = {
        "total": total,
        "rejected": len(reject_ids),
        "reject_ids": list(reject_ids),
        "rejects": rejects or [],
    }
    if sample_ids is not None:
        report["sample_ids"] = list(sample_ids)
    return report


def _result(admitted, failure_kind=None):
    return {
        "admitted": admitted,
        "verification_success": admitted,
        "failure_kind": failure_kind,
        "errors": [],
        "valid_shape": True,
    }


def _clear_marker(rounds=2, requested=1):
    return {
        "applicable": True,
        "applicability_mode": "generic_numeric",
        "skip_reason": None,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": rounds,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": requested,
            "clear": requested,
            "findings": 0,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }


def _finding_marker(
    rounds_run=1,
    evolved_input=(1,),
    ub_kind="runtime error",
    evidence_kind="generic_ubsan",
    applicability_mode="generic_numeric",
):
    return {
        "applicable": True,
        "applicability_mode": applicability_mode,
        "skip_reason": None,
        "evidence_kind": evidence_kind,
        "discriminated": True,
        "evolved_input": evolved_input,
        "ub_kind": ub_kind,
        "rounds_run": rounds_run,
        "coverage_complete": True,
        "probe_telemetry": {
            "requested": 1,
            "clear": 0,
            "findings": 1,
            "inconclusive": 0,
            "unassessed": 0,
            "stopped_conclusively": True,
        },
    }


def _inapplicable_marker(reason="unsupported_generic_signature"):
    return {
        "applicable": False,
        "applicability_mode": None,
        "skip_reason": reason,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 0,
        "coverage_complete": False,
        "probe_telemetry": {
            "requested": 0,
            "clear": 0,
            "findings": 0,
            "inconclusive": 0,
            "unassessed": 0,
        },
    }


def _trace_marker(marker, *, threaded=0, threaded_findings=0):
    traced = json.loads(json.dumps(marker))
    telemetry = traced["probe_telemetry"]
    telemetry["external_tracer_backend"] = yd.EXTERNAL_TRACER_BACKEND
    telemetry["external_tracer_requested"] = (
        telemetry["clear"] + telemetry["findings"]
    )
    telemetry["external_tracer_marker_authenticated"] = telemetry["clear"]
    telemetry["external_tracer_shstk_locked"] = telemetry["clear"]
    telemetry["external_tracer_boundary_authenticated"] = telemetry["clear"]
    telemetry["external_tracer_threaded_marker_authenticated"] = threaded
    telemetry["external_tracer_threaded_conclusive_probes"] = (
        threaded + threaded_findings
    )
    return traced


def _row(
    key,
    *,
    off_admitted=True,
    on_admitted=True,
    off_kind=None,
    on_kind=None,
    evolution=None,
    thread_capable=False,
):
    return {
        "index": int(key.rsplit("_", 1)[-1]) if key.rsplit("_", 1)[-1].isdigit() else 0,
        "key": key,
        "sample_sha256": "a" * 64,
        "thread_capable": thread_capable,
        "off": _result(off_admitted, off_kind),
        "on": _result(on_admitted, on_kind),
        "evolution": evolution,
        "new_reject": off_admitted and not on_admitted,
        "audit_quad": {"code": "int f(void){return 0;}"},
        "worker_error": None,
        "timing_seconds": {"off": 1.0, "evolution": 1.0, "total": 2.0},
    }


def test_new_rejects_are_the_spot_audit_set():
    off = _report(4, ["weak"])
    on = _report(4, ["weak", "overflow_a", "overflow_b"])
    delta = yd.compute_yield_delta(off, on)
    assert delta["new_rejects"] == ["overflow_a", "overflow_b"]
    assert delta["new_reject_count"] == 2
    assert delta["off_rejected"] == 1
    assert delta["on_rejected"] == 3
    assert delta["reject_delta_pct"] == 50.0
    assert delta["reject_only_ok"] is True


def test_reject_only_violation_is_flagged():
    delta = yd.compute_yield_delta(
        _report(3, ["a", "b"]),
        _report(3, ["a"]),
    )
    assert delta["reject_only_ok"] is False
    assert delta["reject_only_violations"] == ["b"]


def test_no_delta_when_loop_finds_nothing():
    delta = yd.compute_yield_delta(_report(5, ["x"]), _report(5, ["x"]))
    assert delta["new_rejects"] == []
    assert delta["reject_delta_pct"] == 0.0
    assert delta["reject_only_ok"] is True


@pytest.mark.parametrize(
    ("off", "on", "message"),
    [
        (_report(0, []), _report(0, []), "positive integer"),
        (_report(2, []), _report(3, []), "totals differ"),
        (_report(3, ["dup", "dup"]), _report(3, []), "duplicate"),
        (
            _report(1, ["a", "b"]),
            _report(1, []),
            "within total",
        ),
        (
            _report(1, [], sample_ids=["a"]),
            _report(1, ["foreign"], sample_ids=["a"]),
            "outside the sample universe",
        ),
        (
            {**_report(2, ["a"]), "admitted": 2},
            _report(2, ["a"]),
            "sum to total",
        ),
        (
            _report(2, [], sample_ids=["a", "b"]),
            _report(2, [], sample_ids=["a", "c"]),
            "identities differ",
        ),
    ],
)
def test_legacy_diff_rejects_invalid_measurement_shapes(off, on, message):
    with pytest.raises(ValueError, match=message):
        yd.compute_yield_delta(off, on)


def test_hash_selection_is_deterministic_bound_and_seeded():
    samples = [{"quadruplet": {"code": f"int f{i}(void){{return {i};}}"}} for i in range(20)]
    first, meta = yd._select_rows(samples, sample_size=5, sample_seed="alpha")
    second, second_meta = yd._select_rows(samples, sample_size=5, sample_seed="alpha")
    other, _ = yd._select_rows(samples, sample_size=5, sample_seed="beta")

    assert [row["key"] for row in first] == [row["key"] for row in second]
    assert meta == second_meta
    assert len(first) == 5
    assert meta["full_corpus"] is False
    assert meta["selected_keys_sha256"] == yd._digest_value(
        [row["key"] for row in first]
    )
    assert [row["key"] for row in first] != [row["key"] for row in other]


def test_source_rehash_detects_mid_run_change():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.py"
        source.write_text("before\n", encoding="utf-8")
        expected = {"source.py": yd._sha256_file(source)}

        observed, changed = yd._rehash_sources(root, expected)
        assert observed == expected
        assert changed == []

        source.write_text("after\n", encoding="utf-8")
        observed, changed = yd._rehash_sources(root, expected)
        assert observed["source.py"] != expected["source.py"]
        assert changed == ["source.py"]


def test_dataset_snapshot_detects_same_byte_inode_replacement():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dataset = root / "dataset.json"
        replacement = root / "replacement.json"
        dataset.write_text("[]\n", encoding="utf-8")
        replacement.write_text("[]\n", encoding="utf-8")
        before = yd._dataset_snapshot(str(dataset.resolve()))

        os.replace(replacement, dataset)
        after = yd._dataset_snapshot(str(dataset.resolve()))
        changed = yd._dataset_snapshot_changes(before, after)

        assert before["sha256"] == after["sha256"]
        assert "inode" in changed


@pytest.mark.parametrize(
    ("admitted", "success", "failure_kind", "valid_shape"),
    [
        (True, True, None, True),
        (False, False, "compilation", True),
        (False, False, None, False),
        (False, False, "  ", False),
        (True, True, "compilation", False),
        (True, False, None, False),
        (False, True, "compilation", False),
        (True, 1, None, False),
        (False, None, "compilation", False),
    ],
)
def test_result_summary_requires_matching_boolean_verification_success(
    admitted,
    success,
    failure_kind,
    valid_shape,
):
    summary = yd._result_summary({
        "admitted": admitted,
        "verification": {
            "success": success,
            "failure_kind": failure_kind,
            "errors": [],
        },
    })

    assert summary["admitted"] is admitted
    assert summary["failure_kind"] == failure_kind
    assert summary["verification_success"] == (
        success if isinstance(success, bool) else None
    )
    assert summary["valid_shape"] is valid_shape


def test_result_summary_rejects_malformed_error_collection():
    summary = yd._result_summary({
        "admitted": False,
        "verification": {
            "success": False,
            "failure_kind": "compilation",
            "errors": "must-be-a-list",
        },
    })

    assert summary["errors"] == ["must-be-a-list"]
    assert summary["valid_shape"] is False


def test_all_infrastructure_rejects_are_invalid_not_false_green():
    rows = [
        _row(
            f"row_{index}",
            off_admitted=False,
            on_admitted=False,
            off_kind="infrastructure_error",
            on_kind="infrastructure_error",
        )
        for index in range(3)
    ]
    summary = yd.summarize_rows(rows, rounds=2, corpus_rows=3)

    assert summary["measurement_valid"] is False
    assert summary["infrastructure_failure_count"] == 3
    assert summary["new_reject_count"] == 0
    assert any("infrastructure" in error for error in summary["validity_errors"])


def test_missing_or_short_evolution_marker_invalidates_coverage():
    missing = _row("row_0", evolution=None)
    short = _row(
        "row_1",
        evolution={
            "discriminated": False,
            "evolved_input": None,
            "ub_kind": None,
            "rounds_run": 1,
            "coverage_complete": False,
        },
    )
    summary = yd.summarize_rows([missing, short], rounds=2, corpus_rows=2)

    assert summary["measurement_valid"] is False
    assert summary["evolution_eligible_count"] == 2
    assert summary["evolution_instrumented_count"] == 0
    assert summary["evolution_complete_count"] == 0
    assert len(summary["evolution_incomplete_rows"]) == 2


def test_only_test_evolution_failure_can_be_a_new_reject():
    bad = _row(
        "row_0",
        on_admitted=False,
        on_kind="infrastructure_timeout",
        evolution={
            "discriminated": False,
            "evolved_input": None,
            "ub_kind": None,
            "rounds_run": 0,
            "coverage_complete": False,
        },
    )
    summary = yd.summarize_rows([bad], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is False
    assert summary["new_reject_count"] == 1
    assert summary["rollout_evidence_status"] == "invalid"
    assert any("not attributed" in error for error in summary["validity_errors"])


def test_complete_clear_marker_is_a_valid_pilot():
    clear = _row("row_0", evolution=_clear_marker())
    summary = yd.summarize_rows([clear], rounds=2, corpus_rows=10)

    assert summary["measurement_valid"] is True
    assert summary["evolution_complete_count"] == 1
    assert summary["rollout_evidence_status"] == "pilot_valid"


def test_complete_signed_division_only_marker_needs_no_generic_rounds():
    marker = _clear_marker(rounds=0)
    marker["applicability_mode"] = "signed_division_only"

    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)], rounds=2, corpus_rows=10
    )

    assert summary["measurement_valid"] is True
    assert summary["evolution_eligible_count"] == 1
    assert summary["evolution_instrumented_count"] == 1
    assert summary["evolution_complete_count"] == 1


def test_valid_inapplicable_marker_is_counted_but_excluded_from_coverage():
    rows = [
        _row("row_0", evolution=_inapplicable_marker()),
        _row("row_1", evolution=_clear_marker()),
    ]

    summary = yd.summarize_rows(rows, rounds=2, corpus_rows=10)

    assert summary["measurement_valid"] is True
    assert summary["off_admitted"] == 2
    assert summary["evolution_eligible_count"] == 1
    assert summary["evolution_inapplicable_count"] == 1
    assert summary["evolution_inapplicable_rows"] == ["row_0"]
    assert summary["evolution_inapplicable_reasons"] == {
        "row_0": "unsupported_generic_signature"
    }
    assert summary["evolution_complete_count"] == 1
    assert summary["evolution_instrumented_count"] == 1
    assert summary["evolution_incomplete_rows"] == []


def test_unresolved_target_fault_is_incomplete_beside_complete_row():
    rows = [
        _row(
            "row_0",
            evolution=_inapplicable_marker("unresolved_target_signature"),
        ),
        _row("row_1", evolution=_clear_marker()),
    ]

    summary = yd.summarize_rows(rows, rounds=2, corpus_rows=2)

    assert summary["measurement_valid"] is False
    assert summary["evolution_eligible_count"] == 2
    assert summary["evolution_inapplicable_count"] == 0
    assert summary["evolution_instrumented_count"] == 1
    assert summary["evolution_complete_count"] == 1
    assert summary["evolution_incomplete_rows"] == ["row_0"]
    assert any(
        "binding, or preprocessing remained unresolved" in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


@pytest.mark.parametrize(
    ("mutate", "error_fragment"),
    [
        (lambda marker: marker.pop("skip_reason"), "invalid skip_reason"),
        (
            lambda marker: marker.update({"applicability_mode": "generic_numeric"}),
            "carries an applicability_mode",
        ),
        (
            lambda marker: marker.update({"discriminated": True}),
            "claims discrimination",
        ),
        (
            lambda marker: marker.update({"coverage_complete": True}),
            "claims complete coverage",
        ),
        (
            lambda marker: marker["probe_telemetry"].update({"requested": 1}),
            "nonzero requested probes",
        ),
    ],
)
def test_malformed_or_contradictory_skip_marker_fails_closed(
    mutate,
    error_fragment,
):
    marker = _inapplicable_marker()
    mutate(marker)

    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)], rounds=2, corpus_rows=1
    )

    assert summary["measurement_valid"] is False
    assert summary["evolution_eligible_count"] == 1
    assert summary["evolution_inapplicable_count"] == 0
    assert summary["evolution_complete_count"] == 0
    assert any(
        error_fragment in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


def test_inapplicable_marker_cannot_accompany_new_rejection():
    row = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=_inapplicable_marker(),
    )

    summary = yd.summarize_rows([row], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is False
    assert summary["evolution_eligible_count"] == 1
    assert summary["evolution_inapplicable_count"] == 0
    assert any(
        "contradicts the paired rejection" in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


@pytest.mark.parametrize(
    ("marker", "error_fragment"),
    [
        (_clear_marker(requested=0), "must be positive"),
        (
            {
                **_clear_marker(),
                "probe_telemetry": {
                    "requested": 1,
                    "findings": 1,
                },
            },
            "reports probe findings",
        ),
        (
            {
                **_clear_marker(),
                "probe_telemetry": {
                    "requested": 1,
                    "inconclusive": 1,
                },
            },
            "inconclusive or unassessed",
        ),
        (
            {
                **_clear_marker(),
                "probe_telemetry": {
                    "requested": 1,
                    "clear": 1,
                    "coverage_gaps": 1,
                },
            },
            "coverage gaps",
        ),
        (_clear_marker(rounds=1), "does not equal requested rounds"),
        (
            {
                **_clear_marker(),
                "probe_telemetry": {
                    "requested": 1,
                    "clear": 1,
                    "stopped_conclusively": True,
                },
            },
            "contradictory stop marker",
        ),
    ],
)
def test_clear_marker_telemetry_is_recomputed_despite_coverage_claim(
    marker,
    error_fragment,
):
    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)],
        rounds=2,
        corpus_rows=1,
    )

    assert summary["measurement_valid"] is False
    assert summary["evolution_complete_count"] == 0
    assert any(
        error_fragment in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


@pytest.mark.parametrize(
    "missing",
    ["requested", "clear", "findings", "inconclusive", "unassessed"],
)
def test_all_probe_outcome_counters_are_required(missing):
    marker = _clear_marker()
    marker["probe_telemetry"].pop(missing)

    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)], rounds=2, corpus_rows=1
    )

    assert summary["measurement_valid"] is False
    assert any(
        f"probe_telemetry.{missing} is missing" in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


def test_discriminated_marker_requires_bound_conclusive_probe_evidence():
    good = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=_finding_marker(),
    )
    summary = yd.summarize_rows([good], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is True
    assert summary["new_reject_count"] == 1
    assert summary["evolution_complete_count"] == 1

    bad_markers = [
        _finding_marker(evolved_input=None),
        _finding_marker(ub_kind=""),
        {
            **_finding_marker(),
            "probe_telemetry": {
                "requested": 1,
                "clear": 1,
                "stopped_conclusively": True,
            },
        },
        {
            **_finding_marker(),
            "probe_telemetry": {
                "requested": 1,
                "findings": 1,
            },
        },
    ]
    for index, marker in enumerate(bad_markers, start=1):
        bad = _row(
            f"row_{index}",
            on_admitted=False,
            on_kind="test_evolution_discriminated",
            evolution=marker,
        )
        bad_summary = yd.summarize_rows([bad], rounds=2, corpus_rows=1)
        assert bad_summary["measurement_valid"] is False
        assert bad_summary["evolution_complete_count"] == 0


@pytest.mark.parametrize(
    ("mutate", "error_fragment"),
    [
        (
            lambda marker: marker.update({"evolved_input": []}),
            "valid evolved input",
        ),
        (
            lambda marker: marker["probe_telemetry"].update(
                {"coverage_gaps": 1}
            ),
            "coverage gaps",
        ),
    ],
)
def test_discriminated_marker_rejects_incomplete_probe_evidence(
    mutate,
    error_fragment,
):
    marker = _finding_marker()
    mutate(marker)
    row = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=marker,
    )

    summary = yd.summarize_rows([row], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is False
    assert summary["evolution_complete_count"] == 0
    assert any(
        error_fragment in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


def test_division_only_marker_requires_matching_structured_evidence():
    diagnostic = (
        "division of -2147483648 by -1 cannot be represented in type 'int'"
    )
    good = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=_finding_marker(
            rounds_run=0,
            ub_kind=diagnostic,
            evidence_kind="signed_division_overflow",
            applicability_mode="signed_division_only",
        ),
    )

    summary = yd.summarize_rows([good], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is True

    for index, evidence_kind in enumerate(
        ("generic_ubsan", "signed_division_overflow"), start=1
    ):
        bad = _row(
            f"row_{index}",
            on_admitted=False,
            on_kind="test_evolution_discriminated",
            evolution=_finding_marker(
                rounds_run=0,
                ub_kind="shift exponent 64 is too large for 32-bit type 'int'",
                evidence_kind=evidence_kind,
                applicability_mode="signed_division_only",
            ),
        )
        bad_summary = yd.summarize_rows([bad], rounds=2, corpus_rows=1)

        assert bad_summary["measurement_valid"] is False
        assert any(
            "evidence_kind" in problem
            for problem in bad_summary["evolution_incomplete_details"][f"row_{index}"]
        )


@pytest.mark.parametrize(
    "diagnostic",
    [
        (
            "signed integer overflow: -2147483648 * -1 cannot be represented "
            "in type 'int'"
        ),
        (
            "signed integer overflow: 1 - -2147483647 cannot be represented "
            "in type 'int'"
        ),
        (
            "signed integer overflow: 1 - -9223372036854775807 cannot be "
            "represented in type 'long int'"
        ),
    ],
)
def test_negation_marker_accepts_verifier_owned_evidence(diagnostic):
    row = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=_finding_marker(
            ub_kind=diagnostic,
            evidence_kind="signed_negation_overflow",
        ),
    )

    summary = yd.summarize_rows([row], rounds=2, corpus_rows=1)

    assert summary["measurement_valid"] is True


def test_curated_and_dirty_diagnostics_are_not_promotable():
    clear = _row("row_0", evolution=_clear_marker())

    curated = yd.summarize_rows([clear], rounds=2, corpus_rows=1)
    yd._classify_rollout_evidence(
        curated,
        dataset_mode=False,
        source_tree_clean=True,
        dataset_anchor_present=False,
        image_anchor_present=False,
    )
    assert curated["measurement_valid"] is True
    assert curated["promotable"] is False
    assert curated["measurement_scope"] == "curated_smoke"
    assert curated["rollout_evidence_status"] == "curated_smoke_only"
    assert curated["non_promotable_reasons"] == ["curated_smoke"]

    dirty = yd.summarize_rows([clear], rounds=2, corpus_rows=1)
    yd._classify_rollout_evidence(
        dirty,
        dataset_mode=True,
        source_tree_clean=False,
        dataset_anchor_present=True,
        image_anchor_present=True,
    )
    assert dirty["measurement_valid"] is True
    assert dirty["promotable"] is False
    assert dirty["measurement_scope"] == "real_corpus"
    assert dirty["rollout_evidence_status"] == "dirty_source_diagnostic_only"
    assert dirty["non_promotable_reasons"] == [
        "dirty_sources",
        "completion_auth_tracer_pending",
    ]


def test_clean_full_real_corpus_waits_for_complete_external_control_boundary():
    clear = _row("row_0", evolution=_clear_marker())
    summary = yd.summarize_rows([clear], rounds=2, corpus_rows=1)
    yd._classify_rollout_evidence(
        summary,
        dataset_mode=True,
        source_tree_clean=True,
        dataset_anchor_present=True,
        image_anchor_present=True,
    )
    assert summary["promotable"] is False
    assert summary["non_promotable_reasons"] == [
        "completion_auth_tracer_pending"
    ]
    assert summary["rollout_evidence_status"] == (
        "full_valid_completion_auth_pending"
    )


def test_external_marker_trace_is_checked_but_not_promotion_authority():
    clear = _row("row_0", evolution=_trace_marker(_clear_marker(), threaded=1))
    summary = yd.summarize_rows(
        [clear],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is True
    assert summary["external_completion_tracer_required"] is True
    assert yd.EXTERNAL_TRACER_BACKEND == (
        "linux-ptrace-all-thread-shstk-boundary-x86_64-v3"
    )
    assert summary["external_tracer_shstk_locked"] == 1
    assert summary["external_tracer_boundary_authenticated"] == 1
    assert summary["external_tracer_threaded_marker_authenticated"] == 1
    assert summary["external_tracer_threaded_conclusive_probes"] == 1
    yd._classify_rollout_evidence(
        summary,
        dataset_mode=True,
        source_tree_clean=True,
        dataset_anchor_present=True,
        image_anchor_present=True,
    )
    assert summary["promotable"] is False
    assert summary["non_promotable_reasons"] == [
        "completion_auth_tracer_pending"
    ]


@pytest.mark.parametrize(
    ("field", "value", "error_fragment"),
    [
        ("external_tracer_backend", "wrong", "backend"),
        ("external_tracer_requested", 0, "attempts"),
        ("external_tracer_marker_authenticated", 0, "authentication"),
        (
            "external_tracer_threaded_marker_authenticated",
            2,
            "threaded tracer authentication",
        ),
    ],
)
def test_external_marker_trace_mismatch_invalidates_measurement(
    field,
    value,
    error_fragment,
):
    marker = _trace_marker(_clear_marker())
    marker["probe_telemetry"][field] = value
    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is False
    assert any(
        error_fragment in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


@pytest.mark.parametrize(
    ("field", "value", "error_fragment"),
    [
        ("external_tracer_shstk_locked", None, "shstk_locked is missing"),
        (
            "external_tracer_boundary_authenticated",
            None,
            "boundary_authenticated is missing",
        ),
        (
            "external_tracer_shstk_locked",
            False,
            "shstk_locked must be a non-negative integer",
        ),
        (
            "external_tracer_boundary_authenticated",
            "1",
            "boundary_authenticated must be a non-negative integer",
        ),
        (
            "external_tracer_shstk_locked",
            0,
            "SHSTK lock does not cover every authenticated clear probe",
        ),
        (
            "external_tracer_boundary_authenticated",
            0,
            "harness-boundary authentication does not cover every clear probe",
        ),
    ],
)
def test_external_marker_security_attestations_fail_closed(
    field,
    value,
    error_fragment,
):
    marker = _trace_marker(_clear_marker())
    if value is None:
        del marker["probe_telemetry"][field]
    else:
        marker["probe_telemetry"][field] = value

    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is False
    assert any(
        error_fragment in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


def test_external_marker_security_attestations_aggregate_clear_probes():
    summary = yd.summarize_rows(
        [
            _row("row_0", evolution=_trace_marker(_clear_marker())),
            _row("row_1", evolution=_trace_marker(_clear_marker())),
        ],
        rounds=2,
        corpus_rows=2,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is True
    assert summary["external_tracer_shstk_locked"] == 2
    assert summary["external_tracer_boundary_authenticated"] == 2


def test_external_marker_trace_allows_finding_without_false_completion():
    marker = _trace_marker(_finding_marker())
    row = _row(
        "row_0",
        on_admitted=False,
        on_kind="test_evolution_discriminated",
        evolution=marker,
    )
    summary = yd.summarize_rows(
        [row],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is True


def test_threaded_conclusive_count_requires_a_bound_threaded_outcome():
    marker = _trace_marker(_clear_marker())
    marker["probe_telemetry"][
        "external_tracer_threaded_conclusive_probes"
    ] = 1

    summary = yd.summarize_rows(
        [_row("row_0", evolution=marker)],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is False
    assert any(
        "bound threaded outcome" in problem
        for problem in summary["evolution_incomplete_details"]["row_0"]
    )


def test_thread_capable_row_requires_observed_threaded_probe():
    marker = _trace_marker(_clear_marker())
    summary = yd.summarize_rows(
        [_row(
            "row_0",
            evolution=marker,
            thread_capable=True,
        )],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is False
    assert summary["thread_capable_coverage_missing_rows"] == ["row_0"]


def test_thread_capable_row_without_marker_reports_missing_coverage():
    summary = yd.summarize_rows(
        [_row("row_0", thread_capable=True)],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is False
    assert summary["thread_capable_eligible_count"] == 1
    assert summary["thread_capable_coverage_missing_count"] == 1
    assert summary["thread_capable_coverage_missing_rows"] == ["row_0"]


def test_threaded_finding_satisfies_thread_capable_coverage():
    marker = _trace_marker(_finding_marker(), threaded_findings=1)
    summary = yd.summarize_rows(
        [_row(
            "row_0",
            on_admitted=False,
            on_kind="test_evolution_discriminated",
            evolution=marker,
            thread_capable=True,
        )],
        rounds=2,
        corpus_rows=1,
        require_external_tracer=True,
    )

    assert summary["measurement_valid"] is True
    assert summary["external_tracer_threaded_conclusive_probes"] == 1
    assert summary["thread_capable_coverage_missing_count"] == 0


@pytest.mark.parametrize(
    "code",
    [
        "int f(void){return (pthread_create)(0,0,0,0);}",
        "#define START pthread_create\nint f(void){return START(0,0,0,0);}",
        "int (*start)(void)=pthread_create;",
        "int f(void){return thrd_create(0,0,0);}",
        "int f(void){return pthread_cr\\\neate(0,0,0,0);}",
        (
            "#define JOIN_(a,b) a##b\n#define JOIN(a,b) JOIN_(a,b)\n"
            "int f(void){return JOIN(pthread_,create)(0,0,0,0); }"
        ),
        (
            "#define J3(a,b,c) a##b##c\n"
            "int f(void){return J3(p,thread_,create)(0,0,0,0); }"
        ),
        "#include <pthread.h>\nint f(void){return 0;}",
    ],
)
def test_thread_capability_detector_covers_indirect_api_spellings(code):
    assert yd._thread_capable_code(code, lambda source: source) is True


def test_thread_capability_detector_uses_noncode_blanking():
    code = '/* pthread_create */ const char *s="thrd_create";'
    assert yd._thread_capable_code(code, lambda _source: "") is False


@pytest.mark.parametrize(
    ("dataset_anchor_present", "image_anchor_present", "expected_reasons"),
    [
        (False, False, [
            "missing_expected_dataset_sha256",
            "missing_expected_image_id",
        ]),
        (False, True, ["missing_expected_dataset_sha256"]),
        (True, False, ["missing_expected_image_id"]),
    ],
)
def test_unanchored_full_real_corpus_stays_valid_but_non_promotable(
    dataset_anchor_present,
    image_anchor_present,
    expected_reasons,
):
    summary = yd.summarize_rows(
        [_row("row_0", evolution=_clear_marker())],
        rounds=2,
        corpus_rows=1,
    )
    yd._classify_rollout_evidence(
        summary,
        dataset_mode=True,
        source_tree_clean=True,
        dataset_anchor_present=dataset_anchor_present,
        image_anchor_present=image_anchor_present,
    )

    assert summary["measurement_valid"] is True
    assert summary["promotable"] is False
    assert summary["non_promotable_reasons"] == expected_reasons + [
        "completion_auth_tracer_pending"
    ]
    assert summary["rollout_evidence_status"] == (
        "unanchored_real_corpus_diagnostic_only"
    )


def test_measure_row_runs_base_once_disables_judges_and_restores_environment():
    calls = {"admit": 0, "apply": 0}

    class FakeVerifier:
        def __init__(self, **_kwargs):
            pass

    def admit(_verifier, _quad):
        calls["admit"] += 1
        assert "STRICT_C_TEST_EVOLUTION" not in os.environ
        assert "STRICT_C_SPEC_JUDGE_URL" not in os.environ
        assert "STRICT_C_THOUGHT_TRACE" not in os.environ
        assert "STRICT_C_F6_EXTERNAL_TRACER" not in os.environ
        return {
            "admitted": True,
            "verification": {"success": True, "errors": []},
        }

    def apply(_quad, _code, _testbench, result, _verifier):
        calls["apply"] += 1
        assert os.environ["STRICT_C_TEST_EVOLUTION"] == "1"
        assert os.environ["STRICT_C_TEST_EVOLUTION_ROUNDS"] == "2"
        assert "STRICT_C_SPEC_JUDGE_URL" not in os.environ
        assert os.environ["STRICT_C_F6_EXTERNAL_TRACER"] == "1"
        return {
            **result,
            "test_evolution": _clear_marker(),
        }

    harness = {
        "quad": lambda sample: sample["quadruplet"],
        "VerificationEngine": FakeVerifier,
        "admit": admit,
        "apply_evolution": apply,
    }
    task = {
        "index": 0,
        "key": "row_0",
        "sample_sha256": "a" * 64,
        "thread_capable": False,
        "sample": {
            "quadruplet": {
                "instruction": "x",
                "reasoning": "r",
                "code": "int f(void){return 0;}",
                "testbench": "int main(void){return 0;}",
            }
        },
        "rounds": 2,
        "trusted": False,
        "container_image": "sha256:abc",
        "exec_timeout": 5,
        "docker_timeout": 60,
        "exec_cpus": "1",
        "exec_memory": "512m",
        "require_external_tracer": True,
    }
    original = {
        "STRICT_C_SPEC_JUDGE_URL": "http://judge.invalid",
        "STRICT_C_THOUGHT_TRACE": "1",
        "STRICT_C_TEST_EVOLUTION": "old",
        "STRICT_C_F6_EXTERNAL_TRACER": "old",
    }
    with mock.patch.object(yd, "_load_harness", return_value=harness), \
         mock.patch.dict(os.environ, original, clear=False):
        row = yd._measure_row_task(task)
        assert {key: os.environ[key] for key in original} == original

    assert calls == {"admit": 1, "apply": 1}
    assert row["off"]["admitted"] is True
    assert row["on"]["admitted"] is True
    assert row["evolution"]["rounds_run"] == 2


def test_measure_row_baseline_only_skips_evolution_and_captures_reject():
    calls = {"admit": 0, "apply": 0}

    class FakeVerifier:
        def __init__(self, **_kwargs):
            pass

    def admit(_verifier, _quad):
        calls["admit"] += 1
        return {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "forced_edge_infrastructure_error",
                "errors": ["unresolved helper provenance"],
            },
        }

    def apply(*_args):
        calls["apply"] += 1
        raise AssertionError("baseline-only task applied evolution")

    task = {
        "index": 0,
        "key": "row_0",
        "sample_sha256": "a" * 64,
        "thread_capable": False,
        "sample": {
            "quadruplet": {
                "instruction": "x",
                "reasoning": "r",
                "code": "int f(int x){return x*x;}",
                "testbench": "int main(void){return 0;}",
            }
        },
        "rounds": 1,
        "run_evolution": False,
        "capture_rejected_quad": True,
        "trusted": False,
        "container_image": "sha256:abc",
        "exec_timeout": 5,
        "docker_timeout": 60,
        "exec_cpus": "1",
        "exec_memory": "512m",
    }
    harness = {
        "quad": lambda sample: sample["quadruplet"],
        "VerificationEngine": FakeVerifier,
        "admit": admit,
        "apply_evolution": apply,
    }

    with mock.patch.object(yd, "_load_harness", return_value=harness):
        row = yd._measure_row_task(task)

    assert calls == {"admit": 1, "apply": 0}
    assert row["off"] == row["on"]
    assert row["evolution"] is None
    assert row["audit_quad"]["code"] == "int f(int x){return x*x;}"


def test_container_provenance_binds_numeric_gcc_13_and_rejects_other_major():
    class FakeVerifier:
        container_image = "strict-c:test"
        exec_timeout = 5
        docker_timeout = 60
        exec_cpus = "1"
        exec_memory = "512m"

        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def _verdict_toolchain():
            return "container", None

    dataset = {
        "path": "/tmp/dataset.json",
        "sha256": "dataset-sha",
        "size_bytes": 10,
        "device": 1,
        "inode": 2,
    }

    def run_text(numeric_version):
        def fake(command, *, cwd=None):
            del cwd
            if command[:3] == ["docker", "image", "inspect"]:
                return "sha256:image"
            if "-dumpfullversion" in command:
                return numeric_version
            if command[:2] == ["docker", "run"]:
                return f"gcc (GCC) {numeric_version}"
            if command[:3] == ["git", "rev-parse", "HEAD"]:
                return "a" * 40
            raise AssertionError(command)

        return fake

    common = (
        mock.patch.object(
            yd,
            "_load_harness",
            return_value={
                "VerificationEngine": FakeVerifier,
                "CALIBRATED_GCC_MAJOR": "13",
            },
        ),
        mock.patch.object(yd, "SOURCE_PATHS", ()),
        mock.patch.object(yd, "_dataset_snapshot", return_value=dataset),
        mock.patch.object(
            yd.subprocess,
            "run",
            return_value=mock.Mock(returncode=0),
        ),
    )
    with common[0], common[1], common[2], common[3], mock.patch.object(
        yd, "_run_text", side_effect=run_text("13.3.0")
    ):
        provenance = yd._runtime_provenance(
            dataset=dataset["path"],
            expected_dataset_sha256="dataset-sha",
            expected_image_id="sha256:image",
            allow_dirty_sources=False,
        )

    assert provenance["verifier"]["gcc_numeric_version"] == "13.3.0"
    assert provenance["verifier"]["gcc_major"] == 13
    assert provenance["verifier"]["calibrated_gcc_major"] == "13"

    with common[0], common[1], common[2], common[3], mock.patch.object(
        yd, "_run_text", side_effect=run_text("12.4.0")
    ), pytest.raises(RuntimeError, match="must use calibrated GCC 13"):
        yd._runtime_provenance(
            dataset=dataset["path"],
            expected_dataset_sha256="dataset-sha",
            expected_image_id="sha256:image",
            allow_dirty_sources=False,
        )


def test_atomic_output_and_destination_alias_guards():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dataset = root / "dataset.json"
        dataset.write_text("[]", encoding="utf-8")
        output = root / "report.json"

        yd._atomic_write_json(str(output), {"ok": True})
        assert json.loads(output.read_text(encoding="utf-8")) == {"ok": True}
        assert not list(root.glob(".report.json.*.tmp"))

        with pytest.raises(ValueError, match="aliases protected"):
            yd._validate_destinations(
                dataset=str(dataset),
                output=str(dataset),
                checkpoint=None,
                resume=False,
                overwrite_output=False,
            )

        hardlink = root / "dataset-hardlink.json"
        os.link(dataset, hardlink)
        with pytest.raises(ValueError, match="aliases protected"):
            yd._validate_destinations(
                dataset=str(dataset),
                output=str(hardlink),
                checkpoint=None,
                resume=False,
                overwrite_output=False,
            )


def test_destination_reservations_exclude_same_path_and_hardlink_alias():
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "report.json"
        alias = Path(directory) / "report-hardlink.json"
        destination.write_text("{}", encoding="utf-8")
        os.link(destination, alias)

        with yd._destination_reservations([str(destination)]):
            with pytest.raises(RuntimeError, match="reserved by another run"):
                with yd._destination_reservations([str(destination)]):
                    pass
            with pytest.raises(RuntimeError, match="reserved by another run"):
                with yd._destination_reservations([str(alias)]):
                    pass

        # Release is deterministic: a later run can acquire the reservation.
        with yd._destination_reservations([str(alias)]):
            pass


def test_checkpoint_requires_exact_run_key_and_bound_result():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.json"
        row = _row("row_0")
        expected = {
            "row_0": {
                "index": 0,
                "sample_sha256": "a" * 64,
                "thread_capable": False,
            },
        }
        yd._atomic_write_json(str(path), {
            "schema": yd.CHECKPOINT_SCHEMA,
            "run_key": "bound",
            "rows": yd._checkpoint_records([row], "bound"),
        })
        assert list(yd._load_checkpoint(str(path), "bound", expected)) == ["row_0"]
        with pytest.raises(ValueError, match="exact measurement"):
            yd._load_checkpoint(str(path), "different", expected)


def test_checkpoint_loader_accepts_an_explicit_bound_schema():
    schema = "test-bound-checkpoint-v1"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.json"
        row = _row("row_0")
        expected = {
            "row_0": {
                "index": 0,
                "sample_sha256": "a" * 64,
                "thread_capable": False,
            },
        }
        yd._atomic_write_json(str(path), {
            "schema": schema,
            "run_key": "bound",
            "rows": yd._checkpoint_records([row], "bound"),
        })

        loaded = yd._load_checkpoint(
            str(path),
            "bound",
            expected,
            schema=schema,
        )
        assert list(loaded) == ["row_0"]
        with pytest.raises(ValueError, match="schema mismatch"):
            yd._load_checkpoint(str(path), "bound", expected)


def test_checkpoint_rejects_result_and_identity_tampering():
    row = _row("row_0")
    expected = {
        "row_0": {
            "index": 0,
            "sample_sha256": "a" * 64,
            "thread_capable": False,
        }
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.json"
        payload = {
            "schema": yd.CHECKPOINT_SCHEMA,
            "run_key": "bound",
            "rows": yd._checkpoint_records([row], "bound"),
        }

        payload["rows"][0]["result"]["off"]["admitted"] = False
        yd._atomic_write_json(str(path), payload)
        with pytest.raises(ValueError, match="result digest mismatch"):
            yd._load_checkpoint(str(path), "bound", expected)

        payload["rows"] = yd._checkpoint_records([row], "bound")
        payload["rows"][0]["index"] = 99
        yd._atomic_write_json(str(path), payload)
        with pytest.raises(ValueError, match="identity does not match"):
            yd._load_checkpoint(str(path), "bound", expected)

        payload["rows"] = yd._checkpoint_records([row], "bound")
        payload["rows"][0]["result"]["sample_sha256"] = "b" * 64
        payload["rows"][0]["result_sha256"] = yd._checkpoint_record(
            payload["rows"][0]["result"], "bound"
        )["result_sha256"]
        yd._atomic_write_json(str(path), payload)
        with pytest.raises(ValueError, match="result identity mismatch"):
            yd._load_checkpoint(str(path), "bound", expected)


@pytest.mark.parametrize(
    "field",
    [
        "external_tracer_shstk_locked",
        "external_tracer_boundary_authenticated",
    ],
)
def test_checkpoint_digest_binds_external_security_attestations(field):
    row = _row("row_0", evolution=_trace_marker(_clear_marker()))
    before = yd._checkpoint_record(row, "bound")["result_sha256"]

    row["evolution"]["probe_telemetry"][field] = 0

    after = yd._checkpoint_record(row, "bound")["result_sha256"]
    assert after != before


@pytest.mark.parametrize(
    ("field", "tampered"),
    (
        ("key", "foreign"),
        ("key", b"row_0"),
        ("index", 99),
        ("index", True),
        ("sample_sha256", "b" * 64),
        ("sample_sha256", b"a" * 64),
        ("thread_capable", True),
    ),
)
def test_collect_rows_rejects_fresh_worker_identity_tampering(
    field, tampered
):
    task = {
        "index": 0,
        "key": "row_0",
        "sample_sha256": "a" * 64,
        "thread_capable": False,
    }
    worker_row = _row("row_0")
    worker_row[field] = tampered

    with mock.patch.object(yd, "_measure_row_task", return_value=worker_row):
        rows = yd._collect_rows(
            [task],
            workers=1,
            completed={},
            progress_every=100,
            on_result=None,
        )

    assert len(rows) == 1
    assert rows[0]["key"] == task["key"]
    assert rows[0]["index"] == task["index"]
    assert rows[0]["sample_sha256"] == task["sample_sha256"]
    assert rows[0]["thread_capable"] is task["thread_capable"]
    assert rows[0]["off"]["failure_kind"] == "measurement_worker_error"
    assert "worker result identity mismatch" in rows[0]["worker_error"]
    assert field in rows[0]["worker_error"]


def test_collect_rows_batches_checkpoint_callbacks_and_flushes_tail(capsys):
    tasks = [
        {
            "index": index,
            "key": f"row_{index}",
            "sample_sha256": "a" * 64,
            "thread_capable": False,
        }
        for index in range(5)
    ]
    callback_counts = []

    with mock.patch.object(
        yd,
        "_measure_row_task",
        side_effect=lambda task: _row(task["key"]),
    ):
        rows = yd._collect_rows(
            tasks,
            workers=1,
            completed={},
            progress_every=100,
            on_result=lambda completed: callback_counts.append(len(completed)),
            on_result_every=2,
            progress_label="current-baseline",
        )

    assert len(rows) == 5
    assert callback_counts == [2, 4, 5]
    assert "current-baseline progress 1/5" in capsys.readouterr().err


class _RecordingExecutor:
    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.submitted = []
        self.shutdown_calls = []
        self._processes = {}

    def submit(self, _function, task):
        future = yd.concurrent.futures.Future()
        future.set_result(_row(task["key"]))
        self.submitted.append(future)
        return future

    def shutdown(self, *, wait, cancel_futures=False):
        self.shutdown_calls.append((wait, cancel_futures))


def test_collect_rows_bounds_in_flight_futures(monkeypatch):
    tasks = [
        {
            "index": index,
            "key": f"row_{index}",
            "sample_sha256": "a" * 64,
            "thread_capable": False,
        }
        for index in range(17)
    ]
    executor = _RecordingExecutor()
    observed_sizes = []

    def wait_one(futures, *, return_when):
        assert return_when == yd.concurrent.futures.FIRST_COMPLETED
        observed_sizes.append(len(futures))
        first = next(iter(futures))
        return {first}, set(futures) - {first}

    monkeypatch.setattr(
        yd.concurrent.futures, "ProcessPoolExecutor", lambda **_kwargs: executor
    )
    monkeypatch.setattr(yd.concurrent.futures, "wait", wait_one)

    rows = yd._collect_rows(
        tasks,
        workers=2,
        completed={},
        progress_every=100,
        on_result=None,
    )

    assert len(rows) == len(tasks)
    assert len(executor.submitted) == len(tasks)
    assert max(observed_sizes) <= 2 * yd.MAX_IN_FLIGHT_MULTIPLIER
    assert executor.shutdown_calls == [(True, False)]


def test_collect_rows_callback_error_aborts_without_erasing_prior_checkpoint(
    monkeypatch, tmp_path
):
    tasks = [
        {
            "index": index,
            "key": f"row_{index}",
            "sample_sha256": "a" * 64,
            "thread_capable": False,
        }
        for index in range(8)
    ]
    executor = _RecordingExecutor()
    checkpoint = tmp_path / "checkpoint.json"

    def wait_one(futures, *, return_when):
        del return_when
        first = next(iter(futures))
        return {first}, set(futures) - {first}

    def checkpoint_callback(completed):
        if len(completed) == 1:
            yd._atomic_write_json(str(checkpoint), {"completed": 1})
            return
        raise KeyboardInterrupt("stop audit")

    monkeypatch.setattr(
        yd.concurrent.futures, "ProcessPoolExecutor", lambda **_kwargs: executor
    )
    monkeypatch.setattr(yd.concurrent.futures, "wait", wait_one)

    with pytest.raises(KeyboardInterrupt, match="stop audit"):
        yd._collect_rows(
            tasks,
            workers=2,
            completed={},
            progress_every=100,
            on_result=checkpoint_callback,
            on_result_every=1,
        )

    assert json.loads(checkpoint.read_text(encoding="utf-8")) == {"completed": 1}
    assert executor.shutdown_calls == [(False, True)]


def test_run_yield_delta_binds_thread_capability_at_integration_seam(monkeypatch):
    samples = [
        {
            "quadruplet": {
                "code": (
                    "#include <pthread.h>\n"
                    "int f(void){pthread_t t;"
                    "return pthread_create(&t, 0, 0, 0);}"
                )
            }
        },
        {"quadruplet": {"code": "int f(void){return 0;}"}},
    ]
    observed_tasks = []
    harness = {
        "curated": lambda: samples,
        "load_samples": lambda _path: pytest.fail("unexpected dataset load"),
        "quad": lambda sample: sample["quadruplet"],
        "blank_noncode": lambda code: code,
    }
    provenance = {
        "git_head": "a" * 40,
        "source_tree_clean": True,
        "source_sha256": {},
        "dataset": None,
        "expected_anchors": {
            "dataset_sha256": None,
            "image_id": None,
        },
        "verifier": {
            "exec_timeout_seconds": 2,
            "docker_timeout_seconds": 3,
            "exec_cpus": "1",
            "exec_memory": "64m",
            "completion_authentication": "bounded_same_address_source_policy",
        },
        "worker_container_image": "strict-c:test",
    }

    def collect(tasks, **_kwargs):
        observed_tasks.extend(tasks)
        rows = []
        for task in tasks:
            row = _row(
                task["key"],
                evolution=_clear_marker(),
                thread_capable=task["thread_capable"],
            )
            row["index"] = task["index"]
            row["sample_sha256"] = task["sample_sha256"]
            rows.append(row)
        return rows

    monkeypatch.setattr(yd, "_load_harness", lambda: harness)
    monkeypatch.setattr(yd, "_runtime_provenance", lambda **_kwargs: provenance)
    monkeypatch.setattr(yd, "_collect_rows", collect)
    monkeypatch.setattr(yd, "_rehash_sources", lambda *_args: ({}, []))

    report = yd.run_yield_delta(dataset=None, rounds=2)

    selection = report["configuration"]["selection"]
    threaded_keys = [
        task["key"] for task in observed_tasks if task["thread_capable"]
    ]
    assert [task["thread_capable"] for task in observed_tasks] == [True, False]
    assert [row["thread_capable"] for row in report["rows"]] == [True, False]
    assert selection["thread_capability_algorithm"] == (
        yd.THREAD_CAPABILITY_ALGORITHM
    )
    assert selection["thread_capable_rows"] == 1
    assert selection["thread_capable_keys_sha256"] == yd._digest_value(
        threaded_keys
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "worker_error",
        "worker_error_missing",
        "off_missing",
        "off_invalid",
        "on_missing",
        "on_invalid",
        "evolution_missing",
        "new_reject_invalid",
        "timing_missing",
    ],
)
def test_retryable_checkpoint_row_rejects_transient_or_malformed_results(
    mutation,
):
    row = _row("row_0", evolution=_clear_marker())
    if mutation == "worker_error":
        row["worker_error"] = "transient"
    elif mutation == "worker_error_missing":
        del row["worker_error"]
    elif mutation == "off_missing":
        row["off"] = None
    elif mutation == "off_invalid":
        row["off"]["valid_shape"] = False
    elif mutation == "on_missing":
        row["on"] = None
    elif mutation == "on_invalid":
        row["on"]["valid_shape"] = False
    elif mutation == "evolution_missing":
        row["evolution"] = None
    elif mutation == "new_reject_invalid":
        row["new_reject"] = "false"
    else:
        row["timing_seconds"] = None
    assert yd._retryable_checkpoint_row(
        row, rounds=2, require_external_tracer=False
    ) is True


def test_complete_checkpoint_row_is_not_retryable():
    row = _row("row_0", evolution=_clear_marker())
    assert yd._retryable_checkpoint_row(
        row, rounds=2, require_external_tracer=False
    ) is False


def test_retry_worker_errors_authenticates_then_reruns_only_bad_rows(monkeypatch):
    samples = [
        {"quadruplet": {"code": "int f0(void){return 0;}"}},
        {"quadruplet": {"code": "int f1(void){return 1;}"}},
    ]
    harness = {
        "curated": lambda: samples,
        "load_samples": lambda _path: pytest.fail("unexpected dataset load"),
        "quad": lambda sample: sample["quadruplet"],
        "blank_noncode": lambda code: code,
    }
    provenance = {
        "git_head": "a" * 40,
        "source_tree_clean": True,
        "source_sha256": {},
        "dataset": None,
        "expected_anchors": {"dataset_sha256": None, "image_id": None},
        "verifier": {
            "exec_timeout_seconds": 2,
            "docker_timeout_seconds": 3,
            "exec_cpus": "1",
            "exec_memory": "64m",
            "completion_authentication": "bounded_same_address_source_policy",
        },
        "worker_container_image": "strict-c:test",
    }
    observed_completed = []
    writes = []
    prior_history = None

    def completed_rows(expected):
        rows = {}
        for key, identity in expected.items():
            row = _row(key, evolution=_clear_marker())
            row.update(identity)
            rows[key] = row
        first = next(iter(rows.values()))
        first["worker_error"] = "transient worker crash"
        first["off"]["valid_shape"] = False
        first["on"]["valid_shape"] = False
        return rows

    def collect(tasks, *, completed, **_kwargs):
        observed_completed.append(set(completed))
        current = dict(completed)
        for task in tasks:
            if task["key"] in current:
                continue
            row = _row(task["key"], evolution=_clear_marker())
            row["index"] = task["index"]
            row["sample_sha256"] = task["sample_sha256"]
            row["thread_capable"] = task["thread_capable"]
            current[task["key"]] = row
        return sorted(current.values(), key=lambda row: row["index"])

    monkeypatch.setattr(yd, "_load_harness", lambda: harness)
    monkeypatch.setattr(yd, "_runtime_provenance", lambda **_kwargs: provenance)
    monkeypatch.setattr(yd, "_rehash_sources", lambda *_args: ({}, []))
    monkeypatch.setattr(yd, "_collect_rows", collect)
    monkeypatch.setattr(
        yd,
        "_load_checkpoint",
        lambda _path, _run_key, expected: completed_rows(expected),
    )

    def load_history(_path, _run_key, expected):
        nonlocal prior_history
        prior_key = next(iter(expected))
        prior_history = yd._retry_history([[prior_key]])
        return prior_history

    monkeypatch.setattr(yd, "_load_checkpoint_retry_history", load_history)
    monkeypatch.setattr(
        yd,
        "_atomic_write_json",
        lambda path, payload: writes.append((path, payload)),
    )

    ordinary = yd.run_yield_delta(dataset=None, rounds=2)
    retried = yd.run_yield_delta(
        dataset=None,
        rounds=2,
        checkpoint="/tmp/yield.checkpoint.json",
        resume=True,
        retry_worker_errors=True,
        _checkpoint_reserved=True,
    )

    assert ordinary["run_key"] == retried["run_key"]
    assert observed_completed[0] == set()
    assert len(observed_completed[1]) == 1
    assert retried["configuration"]["retry_worker_errors"] is True
    assert retried["configuration"]["retried_checkpoint_rows"] == 1
    history = retried["configuration"]["retry_history"]
    assert history["invocations"] == 2
    assert history["retried_checkpoint_rows_total"] == 2
    assert history["retried_keys_sha256"] != prior_history["retried_keys_sha256"]
    assert writes[-1][1]["retry_history"]["events"][0] == prior_history["events"][0]
    assert retried["status"] == "valid"


def test_retry_worker_errors_requires_resume():
    with pytest.raises(ValueError, match="requires --resume"):
        yd.run_yield_delta(retry_worker_errors=True)


def test_retry_history_round_trip_and_foreign_key_rejection(tmp_path):
    path = tmp_path / "checkpoint.json"
    history = yd._retry_history([["row_0"], [], ["row_0", "row_1"]])
    yd._atomic_write_json(str(path), {
        "schema": yd.CHECKPOINT_SCHEMA,
        "run_key": "bound",
        "retry_history": history,
        "rows": [],
    })

    assert yd._load_checkpoint_retry_history(
        str(path), "bound", {"row_0", "row_1"}
    ) == history
    with pytest.raises(ValueError, match="keys are malformed"):
        yd._load_checkpoint_retry_history(str(path), "bound", {"row_0"})
