"""Adapter tests for the exact G6I10F terminal audit."""

from __future__ import annotations

import pytest

from scripts.audits import forward_edge_g6i10f_resolver_terminal as audit


def _live() -> dict[str, object]:
    return {
        "complete_decoder_graph": False,
        "confinement_complete": False,
        "ordinary_plt_mprotect_call_count": 2,
        "resolver_causality_bound": False,
        "resolver_extra_mprotect_call_count": 0,
        "resolver_slot_immutability_bound": True,
        "resolver_terminal_immutability_evidence": {
            "monitored_slot_count": 34,
        },
        "resolver_terminal_immutability_sha256": "1" * 64,
        "resolver_terminal_monitor_plan_evidence": {
            "counts": [34, 32, 2, 1, 0],
        },
        "resolver_terminal_monitor_plan_sha256": "2" * 64,
        "rollout_authority": False,
        "supported": True,
        "verifier_authority": False,
    }


def test_audit_selects_exact_current_root_terminal_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}

    def run_probe(**kwargs):
        observed.update(kwargs)
        return _live()

    monkeypatch.setattr(audit.f6_probe, "run_probe", run_probe)

    result = audit.run_audit(timeout=123.0)

    assert observed == {
        "cc": "gcc",
        "container_image": "cmodels-strict-c-verifier:ubuntu24",
        "dynamic_plt_interposition_capture": True,
        "dynamic_plt_live_capture": True,
        "ordinary_plt_slot_protection_live_capture": True,
        "ordinary_plt_slot_protection_plan_capture": True,
        "profile": "confined-eager",
        "resolver_terminal_monitor_capture": True,
        "runtime_resolver_candidate_capture": True,
        "timeout": 123.0,
    }
    assert result["schema"] == audit.SCHEMA
    assert result["slot_immutability_bound"] is True
    assert result["resolver_causality_bound"] is False
    assert result["extra_mprotect_call_count"] == 0


def test_audit_rejects_incomplete_or_authoritative_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hostile = _live()
    hostile["verifier_authority"] = True
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: hostile)

    with pytest.raises(
        audit.G6I10FResolverTerminalError,
        match="authority boundary",
    ):
        audit.run_audit()

    with pytest.raises(ValueError, match="configuration"):
        audit.run_audit(timeout=True)  # type: ignore[arg-type]
