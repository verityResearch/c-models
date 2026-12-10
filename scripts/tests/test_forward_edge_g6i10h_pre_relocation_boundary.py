"""Contracts for the G6I10H pre-relocation boundary audit."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from audits import forward_edge_g6i10h_pre_relocation_boundary as audit


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")).hexdigest()


def _live() -> dict[str, object]:
    plan = {
        "backend": audit.PLAN_BACKEND,
        "schema_version": audit.PLAN_SCHEMA_VERSION,
        "counts": [5, 34, 32],
        "causality_plan_sha256": "1" * 64,
        "plan_sha256": "2" * 64,
        "flags": {
            "two_run_lineage_required": True,
            "pre_relocation_stop_required": True,
            "boundary_live_observed": False,
            "resolver_causality_bound": False,
        },
    }
    evidence = {
        "backend": audit.EVIDENCE_BACKEND,
        "boundary_plan_sha256": plan["plan_sha256"],
        "causality_plan_sha256": plan["causality_plan_sha256"],
        "load_biases": [[index] for index in range(5)],
        "slots": [[index] for index in range(34)],
        "patches": [[index] for index in range(32)],
        "flags": {
            "two_run_lineage_bound": True,
            "pre_relocation_boundary_live_observed": True,
            "exact_loader_entry_restored": True,
            "all_object_load_biases_bound": True,
            "all_selected_slot_prevalues_bound": True,
            "all_software_patch_bytes_bound": True,
            "software_patch_words_nonoverlapping": True,
            "resolver_causality_bound": False,
            "verifier_authority": False,
        },
    }
    return {
        "supported": True,
        "pre_relocation_boundary_complete": True,
        "pre_relocation_boundary_live_observed": True,
        "pre_relocation_boundary_plan_evidence": plan,
        "pre_relocation_boundary_plan_sha256": _digest(plan),
        "pre_relocation_boundary_evidence": evidence,
        "pre_relocation_boundary_evidence_sha256": _digest(evidence),
        "pre_relocation_load_bias_count": 5,
        "pre_relocation_slot_prevalue_count": 34,
        "pre_relocation_patch_byte_count": 32,
        "resolver_causality_bound": False,
        "complete_decoder_graph": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
    }


def test_run_requests_exact_two_run_boundary_lane(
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
    }]
    assert result["pre_relocation_boundary_live_observed"] is True
    assert result["resolver_causality_bound"] is False


def test_adapter_exposes_boundary_plan_hop() -> None:
    assert "pre_relocation_boundary_plan" in inspect.signature(
        audit.f6_probe._run_held_trace
    ).parameters


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("resolver_causality_bound", True),
        ("pre_relocation_boundary_plan_sha256", "f" * 64),
        ("pre_relocation_boundary_evidence_sha256", "e" * 64),
    ],
)
def test_run_rejects_authority_or_digest_splice(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    value: object,
) -> None:
    live = _live()
    live[path] = value
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)
    with pytest.raises(
        audit.G6I10HPreRelocationBoundaryError,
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
