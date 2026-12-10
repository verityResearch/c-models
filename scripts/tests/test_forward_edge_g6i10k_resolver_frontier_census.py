"""Contracts for the G6I10K live resolver-frontier census."""

from __future__ import annotations

import hashlib
import json

import pytest

from audits import forward_edge_g6i10k_resolver_frontier_census as audit


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")).hexdigest()


def _live() -> dict[str, object]:
    partition = {
        "schema_version": audit.partition_module.RESOLVER_RULE_SCHEMA_VERSION,
        "backend": audit.partition_module.RESOLVER_RULE_BACKEND,
        "flags": {
            "resolver_causality_bound": True,
            "every_resolver_rule_retained": True,
            "target_inference_performed": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
        },
    }
    census = {
        "schema_version": audit.census_module.RESOLVER_RULE_SCHEMA_VERSION,
        "backend": audit.census_module.RESOLVER_RULE_BACKEND,
        "flags": {
            "exact_gap_census_complete": True,
            "resolver_causality_bound": True,
            "every_resolver_rule_retained": True,
            "target_inference_performed": False,
            "independent_rules_emitted": False,
            "complete_decoder_graph": False,
            "verifier_authority": False,
        },
    }
    evidence = {
        "schema": "forward-edge-missing-rip-resolver-g6i10k-frontier-census-v1",
        "backend": "held-g6i10k-resolver-frontier-census-x86_64-v1",
        "source_reachability_sha256": "a" * 64,
        "partition_sha256": _digest(partition),
        "partition_evidence": partition,
        "census_sha256": _digest(census),
        "census_evidence": census,
        "missing_site_count": 544,
        "register_operand_count": 250,
        "base_index_memory_operand_count": 200,
        "rip_relative_memory_operand_count": 94,
        "object_family_counts": [
            [0, 60, 40, 27],
            [1, 10, 10, 3],
            [2, 1, 1, 0],
            [3, 170, 144, 63],
            [4, 9, 5, 1],
        ],
        "resolver_causality_bound": True,
        "every_resolver_rule_retained": True,
        "target_inference_performed": False,
        "independent_indirect_rules_complete": False,
        "complete_decoder_graph": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "test_evolution_authority": False,
        "non_authoritative": True,
    }
    return {
        "supported": True,
        "missing_rip_resolver_g6i10j_evidence": {
            "reachability_sha256": "a" * 64,
        },
        "missing_rip_resolver_g6i10k_evidence": evidence,
    }


def test_run_requests_exact_frontier_census_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    live = _live()
    monkeypatch.setattr(
        audit.f6_probe,
        "run_probe",
        lambda **kwargs: calls.append(kwargs) or live,
    )

    result = audit.run(timeout=2400, container_image="image", cc="gcc")

    assert calls[0]["resolver_frontier_census_capture"] is True
    assert calls[0]["resolver_rule_reachability_capture"] is True
    assert result["independent_indirect_rules_complete"] is False
    assert result["verifier_authority"] is False


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("missing_site_count", 543),
        ("partition_sha256", "f" * 64),
        ("verifier_authority", True),
    ],
)
def test_run_rejects_count_digest_or_authority_splice(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    value: object,
) -> None:
    live = _live()
    evidence = live["missing_rip_resolver_g6i10k_evidence"]
    evidence[path] = value  # type: ignore[index]
    monkeypatch.setattr(audit.f6_probe, "run_probe", lambda **_kwargs: live)
    with pytest.raises(
        audit.G6I10KResolverFrontierCensusError,
        match="authority boundary",
    ):
        audit.run(timeout=2400, container_image="image", cc="gcc")


def test_main_writes_canonical_json_atomically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    payload = {"schema": audit.SCHEMA, "value": 1}
    monkeypatch.setattr(audit, "run", lambda **_kwargs: payload)
    output = tmp_path / "result.json"
    assert audit.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text()) == payload
