"""Contracts for the G6I10G resolver-causality trace-plan audit."""

from __future__ import annotations

import json
import hashlib
import inspect

import pytest

from audits import forward_edge_g6i10g_resolver_causality_plan as audit


def _live() -> dict[str, object]:
    terminal = {
        "backend": "terminal",
        "result_sha256": "1" * 64,
    }
    terminal_bytes = json.dumps(
        terminal,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    plan = {
        "backend": audit.PLAN_BACKEND,
        "schema_version": audit.PLAN_SCHEMA_VERSION,
        "terminal_immutability_sha256": terminal["result_sha256"],
        "monitor_plan_sha256": "3" * 64,
        "plan_sha256": "4" * 64,
        "rows": [],
        "counts": [34, 32, 2, 31, 2, 2, 4, 1, 32, 4096],
        "flags": {
            "terminal_immutability_retained": True,
            "debug_register_schedule_fits": True,
            "root_entry_software_breakpoint_required": True,
            "resolver_causality_bound": False,
            "independent_rules_emitted": False,
            "target_inference_performed": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
        },
    }
    plan_bytes = json.dumps(
        plan,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return {
        "supported": True,
        "resolver_causality_plan_complete": True,
        "resolver_causality_bound": False,
        "resolver_slot_immutability_bound": True,
        "complete_decoder_graph": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
        "resolver_terminal_immutability_sha256": hashlib.sha256(
            terminal_bytes
        ).hexdigest(),
        "resolver_terminal_immutability_evidence": terminal,
        "resolver_causality_trace_plan_sha256": hashlib.sha256(
            plan_bytes
        ).hexdigest(),
        "resolver_causality_trace_plan_evidence": plan,
    }


def test_run_requests_exact_terminal_plan_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_run_probe(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return _live()

    monkeypatch.setattr(audit.f6_probe, "run_probe", fake_run_probe)

    result = audit.run(timeout=600, container_image="image", cc="gcc")

    assert calls == [{
        "timeout": 600.0,
        "container_image": "image",
        "cc": "gcc",
        "profile": "confined-eager",
        "runtime_resolver_candidate_capture": True,
        "dynamic_plt_live_capture": True,
        "dynamic_plt_interposition_capture": True,
        "ordinary_plt_slot_protection_plan_capture": True,
        "ordinary_plt_slot_protection_live_capture": True,
        "resolver_terminal_monitor_capture": True,
        "resolver_causality_plan_capture": True,
    }]
    assert result["resolver_causality_bound"] is False
    assert result["slot_immutability_bound"] is True


def test_f6_adapter_declares_causality_callback_hop() -> None:
    assert "resolver_causality_plan_consumer" in inspect.signature(
        audit.f6_probe._run_held_trace
    ).parameters


def test_run_rejects_false_causality_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _live()
    live["resolver_causality_bound"] = True
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)

    with pytest.raises(
        audit.G6I10GResolverCausalityPlanError,
        match="authority boundary",
    ):
        audit.run(timeout=600, container_image="image", cc="gcc")


@pytest.mark.parametrize(
    ("mutation", "value"),
    [
        ("test_evolution_authority", True),
        ("resolver_causality_trace_plan_sha256", "2" * 64),
        ("resolver_terminal_immutability_sha256", "5" * 64),
    ],
)
def test_run_rejects_authority_or_digest_splice(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    value: object,
) -> None:
    live = _live()
    live[mutation] = value
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)

    with pytest.raises(
        audit.G6I10GResolverCausalityPlanError,
        match="authority boundary",
    ):
        audit.run(timeout=600, container_image="image", cc="gcc")


def test_run_rejects_coherently_rehashed_terminal_lineage_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _live()
    terminal = live["resolver_terminal_immutability_evidence"]
    assert isinstance(terminal, dict)
    terminal["result_sha256"] = "6" * 64
    live["resolver_terminal_immutability_sha256"] = hashlib.sha256(
        json.dumps(
            terminal,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)

    with pytest.raises(
        audit.G6I10GResolverCausalityPlanError,
        match="authority boundary",
    ):
        audit.run(timeout=600, container_image="image", cc="gcc")


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda **_kwargs: payload)
    output = tmp_path / "result.json"

    assert audit.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text()) == payload
