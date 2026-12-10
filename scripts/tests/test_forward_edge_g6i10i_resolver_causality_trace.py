"""Contracts for the G6I10I live resolver-causality audit."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from audits import forward_edge_g6i10i_resolver_causality_trace as audit


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")).hexdigest()


def _live() -> dict[str, object]:
    boundary = {"result_sha256": "1" * 64}
    flags = {
        "pre_relocation_boundary_retained": True,
        "all_irelative_resolver_entries_observed": True,
        "all_irelative_returns_singleblock_traced": True,
        "all_irelative_return_values_bound": True,
        "all_selected_slot_writes_observed": True,
        "ifunc_interposition_selection_retained": True,
        "all_patch_bytes_restored": True,
        "root_process_bytes_reattested": True,
        "single_task_topology_bound": True,
        "resolver_causality_bound": True,
        "independent_rules_emitted": False,
        "target_inference_performed": False,
        "complete_decoder_graph": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
    }
    evidence = {
        "backend": audit.EVIDENCE_BACKEND,
        "schema_version": audit.EVIDENCE_SCHEMA_VERSION,
        "boundary_evidence_sha256": boundary["result_sha256"],
        "counts": [32, 2, 32, 32],
        "irelative": [[index] for index in range(32)],
        "interposition": [[32], [33]],
        "flags": flags,
    }
    return {
        "supported": True,
        "resolver_causality_trace_complete": True,
        "resolver_causality_bound": True,
        "resolver_causality_trace_evidence": evidence,
        "resolver_causality_trace_sha256": _digest(evidence),
        "pre_relocation_boundary_evidence": boundary,
        "resolver_causality_irelative_count": 32,
        "resolver_causality_interposition_count": 2,
        "resolver_causality_write_count": 34,
        "independent_rules_emitted": False,
        "target_inference_performed": False,
        "complete_decoder_graph": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
    }


def test_run_requests_exact_live_causality_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        audit.f6_probe,
        "run_probe",
        lambda **kwargs: calls.append(kwargs) or _live(),
    )

    result = audit.run(timeout=1200, container_image="image", cc="gcc")

    assert calls == [{
        "timeout": 1200.0,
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
        "pre_relocation_boundary_capture": True,
        "resolver_causality_trace_capture": True,
    }]
    assert result["resolver_causality_bound"] is True
    assert result["independent_rules_emitted"] is False


def test_adapter_exposes_live_causality_hop() -> None:
    assert "resolver_causality_trace" in inspect.signature(
        audit.f6_probe._run_held_trace
    ).parameters


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("resolver_causality_bound", False),
        ("resolver_causality_trace_sha256", "f" * 64),
        ("verifier_authority", True),
    ],
)
def test_run_rejects_causality_digest_or_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    value: object,
) -> None:
    live = _live()
    live[path] = value
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)
    with pytest.raises(
        audit.G6I10IResolverCausalityTraceError,
        match="authority boundary",
    ):
        audit.run(timeout=1200, container_image="image", cc="gcc")


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda **_kwargs: payload)
    output = tmp_path / "result.json"
    assert audit.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text()) == payload
