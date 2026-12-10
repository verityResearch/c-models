"""Hostile tests for observed-history G6I10A operand provenance."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_missing_operand_observability as observability
from src.verification import forward_edge_observed_operand_provenance as provenance
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_missing_operand_census import (
    MissingOperandCensus,
    MissingOperandDisposition,
)
from src.verification.forward_edge_pre_root_indirect import (
    ExactIndirectOperand,
    PreRootIndirectCaptureRegistry,
    PreRootIndirectTargetBinding,
)


def _inputs(monkeypatch: pytest.MonkeyPatch):
    identities = (
        (0, "/fixture/app", "1" * 64),
        (1, "/fixture/lib.so", "2" * 64),
    )
    register = ExactIndirectOperand(
        "call_indirect", "register", 0, None, None, 1, 0, False, 2
    )
    base = ExactIndirectOperand(
        "jump_indirect", "memory", None, 0, None, 1, 8, False, 3
    )
    rip = ExactIndirectOperand(
        "jump_indirect", "memory", None, None, None, 1, 16, True, 6
    )
    dispositions = (
        MissingOperandDisposition(
            ObjectRelativeLocation(0, 0x1010),
            "call_indirect",
            "register_operand",
            register,
        ),
        MissingOperandDisposition(
            ObjectRelativeLocation(0, 0x1020),
            "jump_indirect",
            "base_index_memory_operand",
            base,
        ),
        MissingOperandDisposition(
            ObjectRelativeLocation(1, 0x2010),
            "jump_indirect",
            "rip_relative_memory_operand",
            rip,
        ),
    )
    census = object.__new__(MissingOperandCensus)
    for name, value in {
        "_source": SimpleNamespace(_snapshots=tuple(
            SimpleNamespace(
                object_index=index,
                canonical_path=path,
                elf_sha256=digest,
            )
            for index, path, digest in identities
        )),
        "census_sha256": "a" * 64,
        "dispositions": dispositions,
        "missing_site_count": 3,
        "register_operand_count": 1,
        "base_index_memory_operand_count": 1,
        "rip_relative_memory_operand_count": 1,
    }.items():
        object.__setattr__(census, name, value)

    sites = tuple(
        SimpleNamespace(location=row.site, operand=row.operand)
        for row in dispositions
    )
    routes = (
        SimpleNamespace(
            path_id=3,
            indirect_site_id=0,
            source_location=ObjectRelativeLocation(0, 0x1000),
            target_location=ObjectRelativeLocation(1, 0x3000),
        ),
        SimpleNamespace(
            path_id=4,
            indirect_site_id=1,
            source_location=ObjectRelativeLocation(0, 0x1008),
            target_location=ObjectRelativeLocation(0, 0x1100),
        ),
        SimpleNamespace(
            path_id=5,
            indirect_site_id=2,
            source_location=ObjectRelativeLocation(1, 0x2000),
            target_location=ObjectRelativeLocation(1, 0x3100),
        ),
    )
    registry = object.__new__(PreRootIndirectCaptureRegistry)
    for name, value in {
        "object_identities": identities,
        "sites": sites,
        "routes": routes,
        "registry_sha256": "b" * 64,
        "site_graph_sha256": "c" * 64,
        "path_binding_sha256": "d" * 64,
    }.items():
        object.__setattr__(registry, name, value)

    binding = object.__new__(PreRootIndirectTargetBinding)
    for name, value in {
        "registry_sha256": registry.registry_sha256,
        "site_graph_sha256": registry.site_graph_sha256,
        "path_binding_sha256": registry.path_binding_sha256,
        "binding_sha256": "e" * 64,
        "indirect_site_ids": (0, 1),
        "indirect_path_ids": (3, 4),
        "runtime_operand_values_observed": True,
        "exact_operand_values_bound": True,
        "indirect_target_history_bound": True,
        "live_collector_provenance_bound": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "non_authoritative": True,
    }.items():
        object.__setattr__(binding, name, value)

    monkeypatch.setattr(
        MissingOperandCensus,
        "canonical_bytes",
        lambda self, _deadline=None: b"census" if self is census else b"wrong",
    )
    monkeypatch.setattr(
        PreRootIndirectCaptureRegistry,
        "canonical_bytes",
        lambda self: b"registry" if self is registry else b"wrong",
    )
    monkeypatch.setattr(
        PreRootIndirectTargetBinding,
        "canonical_payload",
        lambda self: {"binding": self.binding_sha256},
    )
    return census, registry, binding


def test_inventory_binds_only_observed_gap_routes_without_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)

    result = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )

    assert result.observed_gap_count == 2
    assert result.remaining_gap_count == 1
    assert result.observed_register_operand_count == 1
    assert result.observed_base_index_memory_operand_count == 1
    assert result.observed_rip_relative_memory_operand_count == 0
    assert result.remaining_rip_relative_memory_operand_count == 1
    assert tuple(row.observed_path_ids for row in result.dispositions) == ((3,), (4,))
    assert result.exact_operand_values_bound is True
    assert result.observed_history_subset_bound is True
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.registry_coverage_complete is False
    assert result.global_history_bound is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_inventory_rejects_object_lineage_and_observed_path_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    object.__setattr__(registry, "object_identities", (
        (0, "/fixture/app", "f" * 64),
        *registry.object_identities[1:],
    ))
    with pytest.raises(provenance.ObservedOperandProvenanceError, match="lineage"):
        provenance.bind_observed_operand_provenance(census, registry, binding)

    census, registry, binding = _inputs(monkeypatch)
    object.__setattr__(binding, "indirect_path_ids", (3,))
    with pytest.raises(
        provenance.ObservedOperandProvenanceError,
        match="site and path coverage",
    ):
        provenance.bind_observed_operand_provenance(census, registry, binding)


def test_inventory_rejects_wrong_types_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    with pytest.raises(TypeError, match="exact MissingOperandCensus"):
        provenance.bind_observed_operand_provenance(
            object(), registry, binding  # type: ignore[arg-type]
        )

    result = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    object.__setattr__(result, "observed_gap_count", 99)
    with pytest.raises(
        provenance.ObservedOperandProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    result = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    object.__setattr__(result, "observed_register_operand_count", 0)
    object.__setattr__(
        result,
        "inventory_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        provenance.ObservedOperandProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    result = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    object.__setattr__(result, "registry_sha256", "f" * 64)
    object.__setattr__(
        result,
        "inventory_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        provenance.ObservedOperandProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_inventory_is_builder_minted() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        provenance.ObservedOperandProvenanceInventory(
            object(), object(), object(), object(), ()  # type: ignore[arg-type]
        )


def test_observability_census_partitions_observed_and_planned_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    inventory = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )

    result = observability.bind_missing_operand_observability(inventory)

    assert result.missing_site_count == 3
    assert result.observed_history_bound_count == 2
    assert result.registry_planned_unobserved_count == 1
    assert result.absent_from_registry_count == 0
    assert tuple(row.status for row in result.dispositions) == (
        observability.OBSERVED,
        observability.OBSERVED,
        observability.PLANNED_UNOBSERVED,
    )
    assert result.status_family_counts == (
        (observability.OBSERVED, 1, 1, 0),
        (observability.PLANNED_UNOBSERVED, 0, 0, 1),
        (observability.ABSENT, 0, 0, 0),
    )
    assert result.exact_observability_census_complete is True
    assert result.registry_site_plan_bound is True
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.registry_coverage_complete is False
    assert result.verifier_authority is False
    inventory_bytes, census_bytes = result.canonical_bundle_bytes()
    assert inventory_bytes == inventory.canonical_bytes()
    assert census_bytes == result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_observability_census_records_registry_absence_and_rejects_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    absent_operand = ExactIndirectOperand(
        "call_indirect", "register", 1, None, None, 1, 0, False, 2
    )
    absent = MissingOperandDisposition(
        ObjectRelativeLocation(1, 0x2020),
        "call_indirect",
        "register_operand",
        absent_operand,
    )
    object.__setattr__(census, "dispositions", (*census.dispositions, absent))
    object.__setattr__(census, "missing_site_count", 4)
    object.__setattr__(census, "register_operand_count", 2)
    inventory = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    result = observability.bind_missing_operand_observability(inventory)

    assert result.observed_history_bound_count == 2
    assert result.registry_planned_unobserved_count == 1
    assert result.absent_from_registry_count == 1
    assert result.dispositions[-1].site == absent.site
    assert result.dispositions[-1].status == observability.ABSENT
    assert result.dispositions[-1].registry_site_id is None

    object.__setattr__(result, "absent_from_registry_count", 2)
    with pytest.raises(
        observability.MissingOperandObservabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    result = observability.bind_missing_operand_observability(inventory)
    object.__setattr__(result, "status_family_counts", (
        (observability.OBSERVED, 2, 0, 0),
        (observability.PLANNED_UNOBSERVED, 0, 1, 0),
        (observability.ABSENT, 0, 0, 1),
    ))
    object.__setattr__(
        result,
        "census_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        observability.MissingOperandObservabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_observability_census_rejects_wrong_type_and_direct_mint() -> None:
    with pytest.raises(TypeError, match="exact ObservedOperandProvenanceInventory"):
        observability.bind_missing_operand_observability(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="builder-minted"):
        observability.MissingOperandObservabilityCensus(
            object(), object(), ()  # type: ignore[arg-type]
        )


def test_registry_observation_closure_requires_zero_planned_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    inventory = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    partial = observability.bind_missing_operand_observability(inventory)
    with pytest.raises(
        observability.MissingOperandObservabilityError,
        match="still has unobserved planned gaps",
    ):
        observability.bind_registry_observation_closure(partial)

    object.__setattr__(binding, "indirect_site_ids", (0, 1, 2))
    object.__setattr__(binding, "indirect_path_ids", (3, 4, 5))
    inventory = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    complete = observability.bind_missing_operand_observability(inventory)
    result = observability.bind_registry_observation_closure(complete)

    assert result.missing_site_count == 3
    assert result.observed_history_bound_count == 3
    assert result.absent_from_registry_count == 0
    assert result.current_registry_gap_observation_complete is True
    assert result.registry_absence_bound is True
    assert result.registry_coverage_complete is False
    assert result.independent_rules_emitted is False
    inventory_bytes, census_bytes, closure_bytes = (
        result.canonical_chain_bytes()
    )
    assert inventory_bytes == inventory.canonical_bytes()
    assert census_bytes == complete.canonical_bytes()
    assert closure_bytes == result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_registry_observation_closure_rejects_rehashed_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census, registry, binding = _inputs(monkeypatch)
    object.__setattr__(binding, "indirect_site_ids", (0, 1, 2))
    object.__setattr__(binding, "indirect_path_ids", (3, 4, 5))
    inventory = provenance.bind_observed_operand_provenance(
        census, registry, binding
    )
    complete = observability.bind_missing_operand_observability(inventory)
    result = observability.bind_registry_observation_closure(complete)

    object.__setattr__(result, "observed_history_bound_count", 2)
    object.__setattr__(
        result,
        "closure_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        observability.MissingOperandObservabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    with pytest.raises(TypeError, match="exact MissingOperandObservabilityCensus"):
        observability.bind_registry_observation_closure(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="builder-minted"):
        observability.MissingOperandRegistryObservationClosure(
            object(), object(), b""  # type: ignore[arg-type]
        )
