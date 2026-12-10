"""Contracts for the G6I10J live resolver-rule audit."""

from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from audits import forward_edge_g6i10j_resolver_rules as audit


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")).hexdigest()


def _live() -> dict[str, object]:
    binding = {"rules": list(range(34))}
    reachability = {
        "flags": {
            "resolver_causality_bound": True,
            "every_resolver_rule_retained": True,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
        }
    }
    return {
        "supported": True,
        "resolver_rule_count": 34,
        "independent_rules_emitted": True,
        "target_inference_performed": False,
        "missing_rip_resolver_g6i10j_evidence": {
            "schema": "forward-edge-missing-rip-resolver-g6i10j-evidence-v1",
            "backend": "held-g6i10j-resolver-rule-reachability-x86_64-v1",
            "rule_binding_sha256": _digest(binding),
            "rule_binding_evidence": binding,
            "reachability_sha256": _digest(reachability),
            "reachability_evidence": reachability,
            "resolver_rule_count": 34,
            "newly_bound_indirect_site_count": 34,
            "newly_reached_row_count": 12,
            "resolver_causality_bound": True,
            "independent_rules_emitted": True,
            "target_inference_performed": False,
            "independent_indirect_rules_complete": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
        },
    }


def test_run_requests_exact_live_rule_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        audit.f6_probe,
        "run_probe",
        lambda **kwargs: calls.append(kwargs) or _live(),
    )
    result = audit.run(timeout=2400, container_image="image", cc="gcc")
    assert calls[0]["resolver_rule_reachability_capture"] is True
    assert calls[0]["ordinary_plt_reachability_capture"] is True
    assert calls[0]["resolver_causality_trace_capture"] is True
    assert result["independent_rules_emitted"] is True
    assert result["verifier_authority"] is False


def test_adapter_exposes_exact_rule_hops() -> None:
    assert "resolver_rule_binding_consumer" in inspect.signature(
        audit.f6_probe._run_held_trace
    ).parameters
    assert "resolver_rule_reachability_capture" in inspect.signature(
        audit.f6_probe.run_probe
    ).parameters


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("resolver_rule_count", 33),
        ("rule_binding_sha256", "f" * 64),
        ("verifier_authority", True),
    ],
)
def test_run_rejects_rule_digest_or_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    value: object,
) -> None:
    live = _live()
    live["missing_rip_resolver_g6i10j_evidence"][path] = value  # type: ignore[index]
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)
    with pytest.raises(
        audit.G6I10JResolverRulesError,
        match="authority boundary",
    ):
        audit.run(timeout=2400, container_image="image", cc="gcc")


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda **_kwargs: payload)
    output = tmp_path / "result.json"
    assert audit.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text()) == payload
