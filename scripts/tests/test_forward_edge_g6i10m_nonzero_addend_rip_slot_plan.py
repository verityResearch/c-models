"""Contracts for the G6I10M live/replay terminal-slot plan audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audits import forward_edge_g6i10m_nonzero_addend_rip_slot_plan as audit


def _sources(tmp_path: Path) -> dict[str, object]:
    return {
        "history_capture": tmp_path / "history.gz",
        "history_capture_sha256": "1" * 64,
        "coverage_captures": (tmp_path / "coverage.gz",),
        "coverage_capture_sha256s": ("2" * 64,),
        "evidence_carrier": tmp_path / "carrier.gz",
        "evidence_carrier_sha256": "3" * 64,
        "timeout": 2400,
        "replay_timeout": 600,
        "container_image": "image",
        "cc": "gcc",
    }


def _evidence(*, selected: int = 8) -> dict[str, object]:
    return {
        "backend": audit.PLAN_BACKEND,
        "counts": {
            "unresolved_sites": 50,
            "selected_sites": selected,
            "relocation_present_unsupported_sites": 3,
            "relocation_absent_sites": 39,
            "unresolved_unique_slots": 42,
            "selected_unique_slots": 8,
            "unresolved_shared_groups": 6,
        },
        "flags": {
            "exact_g6i10l_frontier_retained": True,
            "exact_g6h_root_lineage_retained": True,
            "every_unresolved_site_classified": True,
            "frontier_slot_alias_groups_retained": True,
            "selected_root_values_bound": True,
            "selected_exact_targets_bound": True,
            "selected_slots_root_read_only": True,
            "selected_slots_declared_gnu_relro": True,
            "terminal_pre_revalidation_required": True,
            "terminal_post_revalidation_required": True,
            "terminal_pre_revalidation_observed": False,
            "terminal_post_revalidation_observed": False,
            "post_root_slot_immutability_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
        },
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    evidence: dict[str, object],
):
    bridge = object.__new__(audit.NonzeroAddendFrontierSessionBridge)
    calls: list[dict[str, object]] = []

    def upstream(*_args: object, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        kwargs["frontier_session_consumer"](bridge)  # type: ignore[operator]
        return {
            "schema": audit.g6i10l.SCHEMA,
            "evidence_sha256": "4" * 64,
            "non_authoritative": True,
        }

    raw = json.dumps(
        evidence,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    result = object.__new__(audit.NonzeroAddendRipSlotMonitorPlan)
    object.__setattr__(result, "backend", audit.PLAN_BACKEND)
    monkeypatch.setattr(audit.g6i10l, "run", upstream)
    monkeypatch.setattr(
        audit,
        "_bind_nonzero_addend_rip_slot_monitor_plan_from_validated_session_bridge",
        lambda observed_bridge, observed_state, **_kwargs: (
            result
            if observed_bridge is bridge and observed_state == b"bridge-state"
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendFrontierSessionBridge,
        "_state_bytes",
        lambda self: (
            b"bridge-state"
            if self is bridge
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "_state_bytes",
        lambda self, _deadline=None: (
            raw
            if self is result
            else (_ for _ in ()).throw(AssertionError())
        ),
    )
    monkeypatch.setattr(
        audit.NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        lambda self, _deadline=None: pytest.fail(
            "freshly minted plan was recanonicalized"
        ),
    )
    return calls


def test_run_retains_frontier_and_emits_only_planning_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install(monkeypatch, _evidence())

    result = audit.run(**_sources(tmp_path))  # type: ignore[arg-type]

    assert callable(calls[0]["frontier_session_consumer"])
    assert result["schema"] == audit.SCHEMA
    assert result["post_root_slot_immutability_bound"] is False
    assert result["independent_rules_emitted"] is False
    assert result["target_inference_performed"] is False
    assert result["verifier_authority"] is False


def test_run_rejects_count_or_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install(monkeypatch, _evidence(selected=7))
    with pytest.raises(
        audit.G6I10MNonzeroAddendRipSlotPlanError,
        match="authority boundary",
    ):
        audit.run(**_sources(tmp_path))  # type: ignore[arg-type]


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda *_args, **_kwargs: payload)
    output = tmp_path / "result.json"
    args = [
        "--history-capture", str(tmp_path / "history.gz"),
        "--history-capture-sha256", "1" * 64,
        "--coverage-capture", str(tmp_path / "coverage.gz"),
        "--coverage-capture-sha256", "2" * 64,
        "--evidence-carrier", str(tmp_path / "carrier.gz"),
        "--evidence-carrier-sha256", "3" * 64,
        "--output", str(output),
    ]
    assert audit.main(args) == 0
    assert json.loads(output.read_text()) == payload
