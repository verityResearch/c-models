"""Hostile tests for the diagnostic G6I10D resolver-provenance join."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_missing_rip_resolver_provenance as provenance
from src.verification import forward_edge_missing_rip_resolver_slot_plan as slot_plan
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_missing_operand_observability import (
    ABSENT,
    MissingOperandObservabilityCensus,
    MissingOperandObservabilityDisposition,
    MissingOperandRegistryObservationClosure,
)
from src.verification.forward_edge_pre_root_indirect import ExactIndirectOperand
from src.verification.forward_edge_runtime_resolver_candidates import (
    RuntimeResolverCandidate,
    RuntimeResolverCandidateInventory,
    RuntimeResolverDisposition,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeObjectMap,
    RuntimeObjectSeal,
)


def _rip(terminator: str, displacement: int, size: int = 6) -> ExactIndirectOperand:
    return ExactIndirectOperand(
        terminator,
        "memory",
        None,
        None,
        None,
        1,
        displacement,
        True,
        size,
    )


def _fixture(monkeypatch: pytest.MonkeyPatch):
    exact_site = ObjectRelativeLocation(0, 0x20)
    same_slot_site = ObjectRelativeLocation(0, 0x40)
    source_absent_site = ObjectRelativeLocation(1, 0x50)
    unmatched_site = ObjectRelativeLocation(1, 0x300)
    rows = (
        MissingOperandObservabilityDisposition(
            exact_site,
            "call_indirect",
            "rip_relative_memory_operand",
            _rip("call_indirect", 0xDA),
            ABSENT,
            None,
        ),
        MissingOperandObservabilityDisposition(
            same_slot_site,
            "jump_indirect",
            "rip_relative_memory_operand",
            _rip("jump_indirect", 0xBA),
            ABSENT,
            None,
        ),
        MissingOperandObservabilityDisposition(
            source_absent_site,
            "call_indirect",
            "rip_relative_memory_operand",
            _rip("call_indirect", 0x1AA),
            ABSENT,
            None,
        ),
        MissingOperandObservabilityDisposition(
            unmatched_site,
            "jump_indirect",
            "rip_relative_memory_operand",
            _rip("jump_indirect", -0xFE),
            ABSENT,
            None,
        ),
        MissingOperandObservabilityDisposition(
            ObjectRelativeLocation(1, 0x400),
            "call_indirect",
            "register_operand",
            ExactIndirectOperand(
                "call_indirect", "register", 0, None, None, 1, 0, False, 2
            ),
            ABSENT,
            None,
        ),
    )
    boundary_sha256 = "1" * 64
    observability = object.__new__(MissingOperandObservabilityCensus)
    for name, value in {
        "_source": SimpleNamespace(
            _census=SimpleNamespace(boundary_index_sha256=boundary_sha256)
        ),
        "dispositions": rows,
        "registry_planned_unobserved_count": 0,
        "absent_from_registry_count": len(rows),
    }.items():
        object.__setattr__(observability, name, value)
    closure = object.__new__(MissingOperandRegistryObservationClosure)
    for name, value in {
        "_source": observability,
        "current_registry_gap_observation_complete": True,
        "non_authoritative": True,
        "absent_from_registry_count": len(rows),
    }.items():
        object.__setattr__(closure, name, value)

    runtime_value = 0x100600
    candidate = RuntimeResolverCandidate(
        exact_site,
        "call_indirect",
        0x100,
        "2" * 64,
        "irelative_addend",
        ObjectRelativeLocation(0, 0x500),
        "3" * 64,
        ObjectRelativeLocation(0, 0x600),
        runtime_value,
        hashlib.sha256(runtime_value.to_bytes(8, "little")).hexdigest(),
        0x600,
        16,
        "5" * 64,
        None,
    )
    dispositions = (
        RuntimeResolverDisposition(
            "irelative_addend",
            0,
            0x100,
            "2" * 64,
            ObjectRelativeLocation(0, 0x500),
            exact_site,
            "call_indirect",
            "root_observed_target_candidate",
            ObjectRelativeLocation(0, 0x600),
        ),
        RuntimeResolverDisposition(
            "irelative_addend",
            1,
            0x200,
            "6" * 64,
            ObjectRelativeLocation(1, 0x700),
            None,
            None,
            "source_site_absent",
            ObjectRelativeLocation(1, 0x800),
        ),
    )
    resolver_inventory = object.__new__(RuntimeResolverCandidateInventory)
    for name, value in {
        "boundary_index_sha256": boundary_sha256,
        "root_stopped_control_values_bound": True,
        "resolver_causality_bound": False,
        "slot_immutability_bound": False,
        "candidates": (candidate,),
        "dispositions": dispositions,
    }.items():
        object.__setattr__(resolver_inventory, name, value)

    monkeypatch.setattr(
        MissingOperandRegistryObservationClosure,
        "canonical_chain_bytes",
        lambda self, _deadline=None: (
            b"inventory",
            b"observability",
            b"closure",
        ) if self is closure else pytest.fail("wrong closure"),
    )
    monkeypatch.setattr(
        RuntimeResolverCandidateInventory,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"resolvers"
            if self is resolver_inventory
            else pytest.fail("wrong resolver inventory")
        ),
    )
    return closure, resolver_inventory


def _slot_plan_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    permissions: str,
):
    closure, resolver_inventory = _fixture(monkeypatch)
    root_seal = object.__new__(RuntimeObjectSeal)
    runtime_map = RuntimeObjectMap(
        0x100000,
        0x101000,
        permissions,
        0,
        "00:00",
        0,
    )
    for name, value in {
        "maps": (runtime_map,),
        "load_biases": ((0, 0x100000), (1, 0x200000)),
        "snapshot_only": True,
    }.items():
        object.__setattr__(root_seal, name, value)
    object.__setattr__(resolver_inventory, "_root_seal", root_seal)
    source = provenance.bind_missing_rip_resolver_provenance(
        closure, resolver_inventory
    )
    return source, root_seal


def test_inventory_classifies_exact_same_slot_absent_and_unmatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closure, resolver_inventory = _fixture(monkeypatch)

    result = provenance.bind_missing_rip_resolver_provenance(
        closure, resolver_inventory
    )

    assert result.absent_rip_site_count == 4
    assert result.exact_site_candidate_count == 1
    assert result.same_slot_candidate_count == 1
    assert result.source_site_absent_candidate_count == 1
    assert result.unmatched_count == 1
    assert result.irelative_candidate_count == 3
    assert result.root_observed_target_count == 3
    assert [row.match_kind for row in result.dispositions] == [
        "exact_site_candidate",
        "same_slot_candidate",
        "source_site_absent_candidate",
        "unmatched",
    ]
    assert result.dispositions[-1].slot_virtual_address == 0x208
    assert result.root_resolver_provenance_bound is True
    assert result.resolver_causality_bound is False
    assert result.slot_immutability_bound is False
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_inventory_rejects_rip_underflow_and_lineage_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closure, resolver_inventory = _fixture(monkeypatch)
    census = closure._source
    row = census.dispositions[-2]
    object.__setattr__(census, "dispositions", (
        *census.dispositions[:-2],
        replace(
            row,
            site=ObjectRelativeLocation(1, 1),
            operand=_rip("jump_indirect", -4, 2),
        ),
        census.dispositions[-1],
    ))
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="malformed operand geometry",
    ):
        provenance.bind_missing_rip_resolver_provenance(
            closure, resolver_inventory
        )

    closure, resolver_inventory = _fixture(monkeypatch)
    object.__setattr__(
        resolver_inventory.candidates[0],
        "terminator",
        "jump_indirect",
    )
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="exact-site resolver candidate differs",
    ):
        provenance.bind_missing_rip_resolver_provenance(
            closure, resolver_inventory
        )

    closure, resolver_inventory = _fixture(monkeypatch)
    object.__setattr__(resolver_inventory, "boundary_index_sha256", "f" * 64)
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="lineage or authority boundary",
    ):
        provenance.bind_missing_rip_resolver_provenance(
            closure, resolver_inventory
        )


def test_inventory_rejects_wrong_types_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closure, resolver_inventory = _fixture(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10C closure"):
        provenance.bind_missing_rip_resolver_provenance(
            object(), resolver_inventory  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="exact G6H inventory"):
        provenance.bind_missing_rip_resolver_provenance(
            closure, object()  # type: ignore[arg-type]
        )

    result = provenance.bind_missing_rip_resolver_provenance(
        closure, resolver_inventory
    )
    object.__setattr__(result, "unmatched_count", 9)
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    result = provenance.bind_missing_rip_resolver_provenance(
        closure, resolver_inventory
    )
    object.__setattr__(result, "exact_site_candidate_count", True)
    object.__setattr__(
        result,
        "inventory_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    result = provenance.bind_missing_rip_resolver_provenance(
        closure, resolver_inventory
    )
    object.__setattr__(result, "resolver_causality_bound", True)
    object.__setattr__(
        result,
        "inventory_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        provenance.MissingRipResolverProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_inventory_is_factory_minted() -> None:
    with pytest.raises(TypeError, match="factory-minted"):
        provenance.MissingRipResolverProvenanceInventory(
            object(), object(), object(), ()  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("permissions", "read_only", "writable", "pages", "calls"),
    (
        ("r--p", 1, 0, 0, 0),
        ("rw-p", 0, 1, 1, 1),
    ),
)
def test_slot_plan_classifies_exact_root_mapping_without_claiming_authority(
    monkeypatch: pytest.MonkeyPatch,
    permissions: str,
    read_only: int,
    writable: int,
    pages: int,
    calls: int,
) -> None:
    source, _root_seal = _slot_plan_fixture(
        monkeypatch, permissions=permissions
    )

    result = slot_plan.plan_missing_rip_resolver_slot_protection(source)

    assert result.slot_count == 1
    assert result.already_read_only_count == read_only
    assert result.writable_slot_count == writable
    assert result.page_count == pages
    assert result.mprotect_call_count == calls
    assert result.read_only_mprotect_required is (writable == 1)
    assert result.dispositions[0].runtime_address == 0x100100
    assert result.dispositions[0].expected_value == 0x100600
    assert result.every_exact_candidate_covered is True
    assert result.terminal_slot_revalidation_required is True
    assert result.root_state_restoration_required is True
    assert result.kill_all_filter_required_after_protection is True
    assert result.resolver_causality_bound is False
    assert result.slot_immutability_bound is False
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_slot_plan_rejects_unsupported_or_ambiguous_root_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, root_seal = _slot_plan_fixture(monkeypatch, permissions="r-xp")
    with pytest.raises(
        slot_plan.MissingRipResolverSlotPlanError,
        match="unsupported permissions",
    ):
        slot_plan.plan_missing_rip_resolver_slot_protection(source)

    source, root_seal = _slot_plan_fixture(monkeypatch, permissions="r--p")
    object.__setattr__(root_seal, "maps", (*root_seal.maps, root_seal.maps[0]))
    with pytest.raises(
        slot_plan.MissingRipResolverSlotPlanError,
        match="one exact stopped-root mapping",
    ):
        slot_plan.plan_missing_rip_resolver_slot_protection(source)


def test_slot_plan_rejects_target_geometry_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _root_seal = _slot_plan_fixture(monkeypatch, permissions="rw-p")
    candidate = source._resolver_inventory.candidates[0]
    object.__setattr__(candidate, "runtime_value", candidate.runtime_value + 1)
    with pytest.raises(
        slot_plan.MissingRipResolverSlotPlanError,
        match="stopped value differs",
    ):
        slot_plan.plan_missing_rip_resolver_slot_protection(source)

    source, _root_seal = _slot_plan_fixture(monkeypatch, permissions="rw-p")
    result = slot_plan.plan_missing_rip_resolver_slot_protection(source)
    object.__setattr__(result, "slot_immutability_bound", True)
    with pytest.raises(
        slot_plan.MissingRipResolverSlotPlanError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_slot_plan_rejects_wrong_type_and_direct_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(TypeError, match="exact G6I10D"):
        slot_plan.plan_missing_rip_resolver_slot_protection(
            object()  # type: ignore[arg-type]
        )
    source, _root_seal = _slot_plan_fixture(monkeypatch, permissions="r--p")
    with pytest.raises(TypeError, match="factory-minted"):
        slot_plan.MissingRipResolverSlotProtectionPlan(
            object(), source, ()
        )


def test_slot_plan_factory_avoids_duplicate_recursive_source_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _root_seal = _slot_plan_fixture(monkeypatch, permissions="r--p")
    original = provenance.MissingRipResolverProvenanceInventory.canonical_bytes
    calls = 0

    def counted(self, deadline_monotonic=None):
        nonlocal calls
        calls += 1
        return original(self, deadline_monotonic)

    monkeypatch.setattr(
        provenance.MissingRipResolverProvenanceInventory,
        "canonical_bytes",
        counted,
    )

    result = slot_plan.plan_missing_rip_resolver_slot_protection(source)
    assert calls == 1

    result.canonical_bytes()
    assert calls == 2
