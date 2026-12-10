"""Tests for the direct-live G6H report builder."""

from __future__ import annotations

import hashlib
import json

import pytest

from audits import build_forward_edge_runtime_resolver_candidate_report as report


def _capture() -> dict[str, object]:
    digest = "a" * 64
    dispositions = []
    for index in range(report.EXPECTED_DISPOSITION_COUNT):
        outcome = (
            "runtime_zero"
            if index >= (
                report.EXPECTED_DISPOSITION_COUNT
                - report.EXPECTED_RUNTIME_ZERO_COUNT
            )
            else "root_observed_target_candidate"
        )
        dispositions.append([
            (
                "ifunc_definition"
                if index < report.EXPECTED_IFUNC_SITE_COUNT
                else "irelative_addend"
            ),
            0,
            index,
            digest,
            [0, 1],
            None if outcome == "runtime_zero" else [0, index + 1],
            None if outcome == "runtime_zero" else "call_indirect",
            outcome,
            None if outcome == "runtime_zero" else [0, index + 2],
        ])
    candidates = [
        [[0, index + 1], "call_indirect", index, digest,
         (
             "ifunc_definition"
             if index < report.EXPECTED_IFUNC_SITE_COUNT
             else "irelative_addend"
         ), [0, 1], digest, [0, index + 2],
         index + 2, digest, index + 2, 16, digest, None]
        for index in range(report.EXPECTED_CANDIDATE_COUNT)
    ]
    evidence = {
        "backend": report.INVENTORY_BACKEND,
        "boundary_index_sha256": digest,
        "candidate_count": report.EXPECTED_CANDIDATE_COUNT,
        "candidates": candidates,
        "complete_decoder_graph": False,
        "confinement_bound": False,
        "control_target_policy_sha256": digest,
        "decoder_root_environment_bound": True,
        "disposition_count": report.EXPECTED_DISPOSITION_COUNT,
        "dispositions": dispositions,
        "exact_g6f_i3g_lineage_retained": True,
        "g6f_ifunc_sites_and_irelative_rows_scan_complete": True,
        "g6f_inventory_sha256": report.G6F_INVENTORY_SHA256,
        "ifunc_candidate_count": report.EXPECTED_IFUNC_SITE_COUNT,
        "independent_indirect_rules_complete": False,
        "irelative_candidate_count": report.EXPECTED_IRELATIVE_SITE_COUNT,
        "non_authoritative": True,
        "plan_sha256": digest,
        "resolver_causality_bound": False,
        "rollout_authority": False,
        "root_stopped_control_values_bound": True,
        "runtime_environment_seal_sha256": digest,
        "runtime_history_bound": False,
        "runtime_object_seal_sha256": digest,
        "runtime_relocation_state_sha256": digest,
        "runtime_zero_count": report.EXPECTED_RUNTIME_ZERO_COUNT,
        "schema_version": 1,
        "slot_immutability_bound": False,
        "test_evolution_authority": False,
        "verifier_authority": False,
    }
    inventory_sha256 = hashlib.sha256(
        json.dumps(
            evidence,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    lineage = {
        "plan_sha256": digest,
        "runtime_relocation_state_sha256": digest,
        "decoder_root_object_seal_sha256": digest,
        "decoder_root_environment_seal_sha256": digest,
    }
    return {
        "supported": True,
        "non_authoritative": True,
        "loader_profile": "confined-eager",
        "elapsed_seconds": 1.25,
        "candidate_graph_complete": True,
        "candidate_indirect_targets_bound": True,
        **lineage,
        "trace": {
            "schema": report.TRACE_SCHEMA,
            "backend": report.TRACE_BACKEND,
            "non_authoritative": True,
            "candidate_graph_complete": True,
            "candidate_indirect_targets_bound": True,
            "cleanup_evidence": {
                "container_removed": True,
                "pidfd_kill_used": True,
                "proc_absent": True,
                "tracee_reaped": True,
                "waitable_tracees_drained": True,
            },
            "runtime_resolver_candidate_inventory_sha256": inventory_sha256,
            "runtime_resolver_candidate_inventory_evidence": evidence,
            **lineage,
            "verifier_authority": False,
            "rollout_authority": False,
        },
    }


def _reseal_inventory(capture: dict[str, object]) -> None:
    trace = capture["trace"]
    evidence = trace["runtime_resolver_candidate_inventory_evidence"]
    trace["runtime_resolver_candidate_inventory_sha256"] = hashlib.sha256(
        json.dumps(
            evidence,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()


def test_validate_capture_derives_narrow_non_authoritative_report() -> None:
    result = report._validate_capture(_capture())

    assert result["schema"] == report.REPORT_SCHEMA
    assert result["candidate_count"] == 71
    assert result["disposition_count"] == 73
    assert result["runtime_zero_count"] == 2
    assert result["authority"]["resolver_causality_bound"] is False
    assert result["authority"]["rollout_authority"] is False


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        (lambda value: value["trace"].update({"reward": 1}), "verdict"),
        (
            lambda value: value["trace"][
                "runtime_resolver_candidate_inventory_evidence"
            ].update({"resolver_causality_bound": True}),
            "malformed|digest",
        ),
        (
            lambda value: value["trace"]["cleanup_evidence"].update(
                {"container_removed": False}
            ),
            "cleanup",
        ),
    ],
)
def test_validate_capture_rejects_authority_mutation(
    mutation,
    pattern: str,
) -> None:
    capture = _capture()
    mutation(capture)
    with pytest.raises(report.RuntimeResolverCandidateReportError, match=pattern):
        report._validate_capture(capture)


def test_write_new_report_is_no_clobber(tmp_path) -> None:
    path = tmp_path / "report.json"
    derived = report._validate_capture(_capture())
    digest = report._write_new_report(path, derived)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        report._write_new_report(path, derived)


def test_validate_capture_rejects_resealed_inventory_overclaim() -> None:
    capture = _capture()
    evidence = capture["trace"][
        "runtime_resolver_candidate_inventory_evidence"
    ]
    evidence["independent_indirect_rules_complete"] = True
    _reseal_inventory(capture)
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="overclaims",
    ):
        report._validate_capture(capture)


@pytest.mark.parametrize(
    "field",
    (
        "test_evolution_authority",
        "confinement_complete",
        "gap_free_history",
    ),
)
@pytest.mark.parametrize("layer", ("trace", "outer"))
def test_validate_capture_rejects_trace_or_outer_overclaim(
    field: str,
    layer: str,
) -> None:
    capture = _capture()
    target = capture["trace"] if layer == "trace" else capture
    target[field] = True
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="authority boundary",
    ):
        report._validate_capture(capture)


def test_validate_capture_requires_exact_cleanup_shape() -> None:
    capture = _capture()
    capture["trace"]["cleanup_evidence"] = {"proc_absent": True}
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="cleanup",
    ):
        report._validate_capture(capture)


def test_validate_capture_requires_exact_lower_candidate_graph_echo() -> None:
    capture = _capture()
    capture["trace"]["candidate_indirect_targets_bound"] = False
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="lower-layer candidate graph",
    ):
        report._validate_capture(capture)


def test_validate_capture_rejects_resealed_family_census_morph() -> None:
    capture = _capture()
    evidence = capture["trace"][
        "runtime_resolver_candidate_inventory_evidence"
    ]
    evidence["candidates"][0][4] = "irelative_addend"
    _reseal_inventory(capture)
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="row census",
    ):
        report._validate_capture(capture)


def test_validate_capture_rejects_resealed_lineage_morph() -> None:
    capture = _capture()
    evidence = capture["trace"][
        "runtime_resolver_candidate_inventory_evidence"
    ]
    evidence["plan_sha256"] = "b" * 64
    _reseal_inventory(capture)
    with pytest.raises(
        report.RuntimeResolverCandidateReportError,
        match="lineage",
    ):
        report._validate_capture(capture)
