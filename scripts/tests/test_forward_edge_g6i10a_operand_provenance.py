"""Contract tests for the one-process G6I10A audit entrypoint."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.audits import forward_edge_g6i10a_operand_provenance as audit
from strict_c_pipeline.src.verification.forward_edge_missing_operand_census import (
    MissingOperandCensus,
)


def test_audit_retains_exact_census_through_saved_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = tmp_path / "history.json.gz"
    coverage = tmp_path / "coverage.json.gz"
    carrier = tmp_path / "carrier.json.gz"
    census = object.__new__(MissingOperandCensus)
    resolver_inventory = object()
    registry = object()
    binding = object()
    inventory_payload = {
        "inventory_sha256": "4" * 64,
        "flags": {"independent_rules_emitted": False},
    }
    inventory_bytes = json.dumps(
        inventory_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    inventory = SimpleNamespace(
        inventory_sha256="4" * 64,
        canonical_bytes=lambda: inventory_bytes,
    )
    observability_payload = {
        "census_sha256": "7" * 64,
        "counts": {
            "observed_history_bound": 2,
            "registry_planned_unobserved": 1,
            "absent_from_registry": 3,
        },
    }
    observability_bytes = json.dumps(
        observability_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    observability_census = SimpleNamespace(
        census_sha256="7" * 64,
        canonical_bytes=lambda: observability_bytes,
        canonical_bundle_bytes=lambda: (inventory_bytes, observability_bytes),
    )
    closure_payload = {
        "closure_sha256": "8" * 64,
        "flags": {"current_registry_gap_observation_complete": True},
    }
    closure_bytes = json.dumps(
        closure_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    closure = SimpleNamespace(
        closure_sha256="8" * 64,
        canonical_chain_bytes=lambda: (
            inventory_bytes,
            observability_bytes,
            closure_bytes,
        ),
    )
    rip_provenance_payload = {
        "inventory_sha256": "9" * 64,
        "counts": {"absent_rip_sites": 4, "unmatched": 1},
        "flags": {
            "root_resolver_provenance_bound": True,
            "resolver_causality_bound": False,
        },
    }
    rip_provenance_bytes = json.dumps(
        rip_provenance_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    rip_provenance = SimpleNamespace(
        inventory_sha256="9" * 64,
        canonical_bytes=lambda: rip_provenance_bytes,
    )
    slot_plan_payload = {
        "plan_sha256": "a" * 64,
        "counts": {
            "already_read_only": 1,
            "writable_slots": 0,
        },
        "flags": {
            "slot_immutability_bound": False,
            "resolver_causality_bound": False,
        },
    }
    slot_plan_bytes = json.dumps(
        slot_plan_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    resolver_slot_plan = SimpleNamespace(
        plan_sha256="a" * 64,
        canonical_bytes=lambda: slot_plan_bytes,
    )
    observed: dict[str, Any] = {}

    def run_probe(**kwargs: Any) -> dict[str, object]:
        observed["probe"] = kwargs
        kwargs["missing_operand_census_consumer"](census)
        resolver_consumer = kwargs.get(
            "runtime_resolver_candidate_consumer"
        )
        if resolver_consumer is not None:
            resolver_consumer(resolver_inventory)
        return {
            "supported": True,
            "ordinary_plt_g6i9c_evidence": {
                "census_sha256": "5" * 64,
            },
        }

    def run_census(_history: Path, **kwargs: Any) -> dict[str, object]:
        observed["replay"] = (_history, kwargs)
        payload = kwargs["observed_operand_provenance_consumer"](
            registry, binding
        )
        return {
            "live_indirect_target_binding": {"binding_sha256": "6" * 64},
            "observed_operand_provenance": payload,
        }

    def bind(observed_census: object, observed_registry: object, observed_binding: object):
        assert observed_census is census
        assert observed_registry is registry
        assert observed_binding is binding
        return inventory

    monkeypatch.setattr(audit.f6_probe, "run_probe", run_probe)
    monkeypatch.setattr(audit.decoder_census, "run_census", run_census)
    monkeypatch.setattr(audit, "bind_observed_operand_provenance", bind)
    monkeypatch.setattr(
        audit,
        "bind_missing_operand_observability",
        lambda observed_inventory: (
            observability_census
            if observed_inventory is inventory
            else pytest.fail("wrong observability inventory")
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_registry_observation_closure",
        lambda observed_census: (
            closure
            if observed_census is observability_census
            else pytest.fail("wrong observability census")
        ),
    )
    monkeypatch.setattr(
        audit,
        "bind_missing_rip_resolver_provenance",
        lambda observed_closure, observed_resolvers: (
            rip_provenance
            if observed_closure is closure
            and observed_resolvers is resolver_inventory
            else pytest.fail("wrong G6I10D sources")
        ),
    )
    monkeypatch.setattr(
        audit,
        "plan_missing_rip_resolver_slot_protection",
        lambda observed_provenance: (
            resolver_slot_plan
            if observed_provenance is rip_provenance
            else pytest.fail("wrong G6I10E source")
        ),
    )

    result = audit.run_audit(
        history,
        history_capture_sha256="1" * 64,
        coverage_captures=(coverage,),
        coverage_capture_sha256s=("2" * 64,),
        evidence_carrier=carrier,
        evidence_carrier_sha256="3" * 64,
    )

    assert observed["probe"]["profile"] == "confined-eager"
    assert observed["probe"]["ordinary_plt_reachability_capture"] is True
    replay_history, replay_kwargs = observed["replay"]
    assert replay_history == history
    assert replay_kwargs["bind_runner_paths"] is True
    assert replay_kwargs["transform_capture_input"] == carrier
    assert result["inventory"] == inventory_payload
    assert result["inventory_sha256"] == "4" * 64
    assert result["schema"] == audit.SCHEMA
    assert result["backend"] == audit.BACKEND
    assert result["independent_rules_emitted"] is False
    assert result["target_inference_performed"] is False
    assert result["verifier_authority"] is False
    assert "observability_census" not in result

    classified = audit.run_audit(
        history,
        history_capture_sha256="1" * 64,
        coverage_captures=(coverage,),
        coverage_capture_sha256s=("2" * 64,),
        evidence_carrier=carrier,
        evidence_carrier_sha256="3" * 64,
        classify_observability=True,
    )

    assert classified["schema"] == audit.OBSERVABILITY_SCHEMA
    assert classified["backend"] == audit.OBSERVABILITY_BACKEND
    assert classified["inventory"] == inventory_payload
    assert classified["observability_census"] == observability_payload
    assert classified["observability_census_sha256"] == "7" * 64
    assert classified["independent_rules_emitted"] is False
    assert classified["target_inference_performed"] is False
    assert classified["verifier_authority"] is False

    closed = audit.run_audit(
        history,
        history_capture_sha256="1" * 64,
        coverage_captures=(coverage,),
        coverage_capture_sha256s=("2" * 64,),
        evidence_carrier=carrier,
        evidence_carrier_sha256="3" * 64,
        classify_observability=True,
        require_registry_observation_closure=True,
    )

    assert closed["schema"] == audit.REGISTRY_CLOSURE_SCHEMA
    assert closed["backend"] == audit.REGISTRY_CLOSURE_BACKEND
    assert closed["inventory"] == inventory_payload
    assert closed["observability_census"] == observability_payload
    assert closed["registry_observation_closure"] == closure_payload
    assert closed["registry_observation_closure_sha256"] == "8" * 64

    resolver_classified = audit.run_audit(
        history,
        history_capture_sha256="1" * 64,
        coverage_captures=(coverage,),
        coverage_capture_sha256s=("2" * 64,),
        evidence_carrier=carrier,
        evidence_carrier_sha256="3" * 64,
        classify_observability=True,
        require_registry_observation_closure=True,
        classify_rip_resolver_provenance=True,
    )

    assert resolver_classified["schema"] == (
        audit.RIP_RESOLVER_PROVENANCE_SCHEMA
    )
    assert resolver_classified["backend"] == (
        audit.RIP_RESOLVER_PROVENANCE_BACKEND
    )
    assert resolver_classified["registry_observation_closure"] == closure_payload
    assert resolver_classified["missing_rip_resolver_provenance"] == (
        rip_provenance_payload
    )
    assert resolver_classified[
        "missing_rip_resolver_provenance_sha256"
    ] == "9" * 64

    planned = audit.run_audit(
        history,
        history_capture_sha256="1" * 64,
        coverage_captures=(coverage,),
        coverage_capture_sha256s=("2" * 64,),
        evidence_carrier=carrier,
        evidence_carrier_sha256="3" * 64,
        classify_observability=True,
        require_registry_observation_closure=True,
        classify_rip_resolver_provenance=True,
        plan_rip_resolver_slot_protection=True,
    )

    assert planned["schema"] == audit.RIP_RESOLVER_SLOT_PLAN_SCHEMA
    assert planned["backend"] == audit.RIP_RESOLVER_SLOT_PLAN_BACKEND
    assert planned["missing_rip_resolver_slot_protection_plan"] == (
        slot_plan_payload
    )
    assert planned[
        "missing_rip_resolver_slot_protection_plan_sha256"
    ] == "a" * 64


def test_audit_rejects_non_distinct_sources() -> None:
    path = Path("same.json.gz")
    with pytest.raises(ValueError, match="distinct exact paths"):
        audit.run_audit(
            path,
            history_capture_sha256="1" * 64,
            coverage_captures=(path,),
            coverage_capture_sha256s=("2" * 64,),
            evidence_carrier=Path("carrier.json.gz"),
            evidence_carrier_sha256="3" * 64,
        )

    with pytest.raises(ValueError, match="closure requires classification"):
        audit.run_audit(
            Path("history.json.gz"),
            history_capture_sha256="1" * 64,
            coverage_captures=(Path("coverage.json.gz"),),
            coverage_capture_sha256s=("2" * 64,),
            evidence_carrier=Path("carrier.json.gz"),
            evidence_carrier_sha256="3" * 64,
            require_registry_observation_closure=True,
        )

    with pytest.raises(
        ValueError, match="requires registry observation closure"
    ):
        audit.run_audit(
            Path("history.json.gz"),
            history_capture_sha256="1" * 64,
            coverage_captures=(Path("coverage.json.gz"),),
            coverage_capture_sha256s=("2" * 64,),
            evidence_carrier=Path("carrier.json.gz"),
            evidence_carrier_sha256="3" * 64,
            classify_observability=True,
            classify_rip_resolver_provenance=True,
        )

    with pytest.raises(ValueError, match="requires resolver provenance"):
        audit.run_audit(
            Path("history.json.gz"),
            history_capture_sha256="1" * 64,
            coverage_captures=(Path("coverage.json.gz"),),
            coverage_capture_sha256s=("2" * 64,),
            evidence_carrier=Path("carrier.json.gz"),
            evidence_carrier_sha256="3" * 64,
            classify_observability=True,
            require_registry_observation_closure=True,
            plan_rip_resolver_slot_protection=True,
        )


def test_cli_requires_all_authenticated_sources() -> None:
    with pytest.raises(SystemExit):
        audit.parse_args([])
