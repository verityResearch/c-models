"""Hostile tests for exact G6I10L RIP-frontier provenance."""

from __future__ import annotations

import hashlib
import pickle

import pytest

from src.verification import forward_edge_resolver_rip_frontier_provenance as frontier
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_missing_operand_census import (
    MissingOperandCensus,
    MissingOperandDisposition,
)
from src.verification.forward_edge_missing_operand_observability import (
    ABSENT,
    OBSERVED,
    MissingOperandObservabilityCensus,
    MissingOperandObservabilityDisposition,
    MissingOperandRegistryObservationClosure,
)
from src.verification.forward_edge_missing_rip_resolver_independent_rules import (
    MissingRipResolverIndependentRuleBinding,
)
from src.verification.forward_edge_missing_rip_resolver_rule_reachability import (
    MissingRipResolverRuleReachabilityInventory,
)
from src.verification.forward_edge_observed_operand_provenance import (
    ObservedOperandProvenanceDisposition,
    ObservedOperandProvenanceInventory,
)
from src.verification.forward_edge_ordinary_plt_rule_reachability import (
    OrdinaryPltRuleReachabilityInventory,
)
from src.verification.forward_edge_partitioned_reachability import (
    PartitionedReachabilityContract,
)
from src.verification.forward_edge_pre_root_indirect import ExactIndirectOperand


def _operand(site: int, slot: int, terminator: str = "jump_indirect"):
    return ExactIndirectOperand(
        terminator,
        "memory",
        None,
        None,
        None,
        1,
        slot - site - 6,
        True,
        6,
    )


def _gap(site: int, slot: int) -> MissingOperandDisposition:
    operand = _operand(site, slot)
    return MissingOperandDisposition(
        ObjectRelativeLocation(0, site),
        "jump_indirect",
        "rip_relative_memory_operand",
        operand,
    )


def _rule(site: int) -> IndirectSiteRule:
    location = ObjectRelativeLocation(0, site)
    targets = (ObjectRelativeLocation(0, 0x400),)
    source = "a" * 64
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=location,
        terminator="jump_indirect",
        allowed_targets=targets,
        authority_kind="independent_trusted",
    )
    return IndirectSiteRule(
        location,
        "jump_indirect",
        targets,
        "independent_trusted",
        source,
        pin,
    )


def _inputs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(frontier, "EXPECTED_PRIOR_RIP_SITE_COUNT", 3)
    monkeypatch.setattr(frontier, "EXPECTED_CURRENT_RIP_SITE_COUNT", 3)
    monkeypatch.setattr(frontier, "EXPECTED_PROMOTED_RIP_SITE_COUNT", 1)
    monkeypatch.setattr(frontier, "EXPECTED_RETAINED_OBSERVED_COUNT", 1)
    monkeypatch.setattr(frontier, "EXPECTED_RETAINED_ABSENT_COUNT", 1)
    monkeypatch.setattr(frontier, "EXPECTED_NEWLY_REACHED_COUNT", 1)

    observed_gap = _gap(0x100, 0x200)
    absent_gap = _gap(0x110, 0x200)
    promoted_gap = _gap(0x120, 0x210)
    new_gap = _gap(0x130, 0x220)

    previous = object.__new__(OrdinaryPltRuleReachabilityInventory)
    prior_partition = object.__new__(PartitionedReachabilityContract)
    object.__setattr__(prior_partition, "_inventory", previous)
    prior = object.__new__(MissingOperandCensus)
    for name, value in {
        "_source": prior_partition,
        "dispositions": (observed_gap, absent_gap, promoted_gap),
        "census_sha256": "1" * 64,
    }.items():
        object.__setattr__(prior, name, value)

    promoted_rule = _rule(0x120)
    binding = object.__new__(MissingRipResolverIndependentRuleBinding)
    object.__setattr__(binding, "indirect_site_rules", (promoted_rule,))
    resolver = object.__new__(MissingRipResolverRuleReachabilityInventory)
    for name, value in {
        "_previous": previous,
        "_binding": binding,
        "inventory_sha256": "2" * 64,
        "resolver_rule_binding_sha256": "3" * 64,
    }.items():
        object.__setattr__(resolver, name, value)
    current_partition = object.__new__(PartitionedReachabilityContract)
    object.__setattr__(current_partition, "_inventory", resolver)
    current = object.__new__(MissingOperandCensus)
    for name, value in {
        "_source": current_partition,
        "dispositions": (observed_gap, absent_gap, new_gap),
        "census_sha256": "4" * 64,
        "resolver_causality_bound": True,
        "every_resolver_rule_retained": True,
        "target_inference_performed": False,
    }.items():
        object.__setattr__(current, name, value)

    target = ObjectRelativeLocation(0, 0x500)
    observed_row = ObservedOperandProvenanceDisposition(
        observed_gap.site,
        observed_gap.terminator,
        observed_gap.family,
        observed_gap.operand,
        (target,),
        (7,),
    )
    observed = object.__new__(ObservedOperandProvenanceInventory)
    object.__setattr__(observed, "_census", prior)
    object.__setattr__(
        observed,
        "_source_states",
        (b"prior", b"registry", b"binding"),
    )
    object.__setattr__(observed, "dispositions", (observed_row,))

    statuses = (
        MissingOperandObservabilityDisposition(
            observed_gap.site,
            observed_gap.terminator,
            observed_gap.family,
            observed_gap.operand,
            OBSERVED,
            0,
        ),
        MissingOperandObservabilityDisposition(
            absent_gap.site,
            absent_gap.terminator,
            absent_gap.family,
            absent_gap.operand,
            ABSENT,
            None,
        ),
        MissingOperandObservabilityDisposition(
            promoted_gap.site,
            promoted_gap.terminator,
            promoted_gap.family,
            promoted_gap.operand,
            ABSENT,
            None,
        ),
    )
    observability = object.__new__(MissingOperandObservabilityCensus)
    object.__setattr__(observability, "_source", observed)
    object.__setattr__(observability, "dispositions", statuses)
    closure = object.__new__(MissingOperandRegistryObservationClosure)
    for name, value in {
        "_source": observability,
        "current_registry_gap_observation_complete": True,
        "registry_absence_bound": True,
        "non_authoritative": True,
    }.items():
        object.__setattr__(closure, name, value)

    monkeypatch.setattr(
        MissingOperandCensus,
        "canonical_bytes",
        lambda self, _deadline=None: (
            b"current" if self is current else b"prior"
            if self is prior
            else (_ for _ in ()).throw(AssertionError("cross-spliced census"))
        ),
    )
    monkeypatch.setattr(
        MissingOperandRegistryObservationClosure,
        "canonical_chain_bytes",
        lambda self, _deadline=None: (
            (b"inventory", b"observability", b"closure")
            if self is closure
            else (_ for _ in ()).throw(AssertionError("cross-spliced closure"))
        ),
    )
    return current, closure, prior_partition


def test_frontier_binds_exact_transition_routes_and_slot_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current, closure, _prior_partition = _inputs(monkeypatch)

    result = frontier.bind_resolver_rip_frontier_provenance(current, closure)

    assert result.prior_rip_site_count == 3
    assert result.current_rip_site_count == 3
    assert result.promoted_rip_site_count == 1
    assert result.retained_observed_history_count == 1
    assert result.retained_registry_absent_count == 1
    assert result.newly_reached_count == 1
    assert result.unique_slot_count == 2
    assert result.shared_slot_count == 1
    assert result.mixed_provenance_slot_count == 1
    assert tuple(row.provenance_kind for row in result.dispositions) == (
        frontier.RETAINED_OBSERVED,
        frontier.RETAINED_ABSENT,
        frontier.NEWLY_REACHED,
    )
    assert result.dispositions[0].observed_path_ids == (7,)
    assert result.dispositions[0].observed_targets == (
        ObjectRelativeLocation(0, 0x500),
    )
    assert result.exact_frontier_transition_bound is True
    assert result.per_site_reachability_predecessor_bound is False
    assert result.independent_rules_emitted is False
    assert result.target_inference_performed is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_frontier_rejects_cross_spliced_prior_and_wrong_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current, closure, prior_partition = _inputs(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10K"):
        frontier.bind_resolver_rip_frontier_provenance(
            object(), closure  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="exact G6I10C"):
        frontier.bind_resolver_rip_frontier_provenance(
            current, object()  # type: ignore[arg-type]
        )

    object.__setattr__(prior_partition, "_inventory", object())
    with pytest.raises(
        frontier.ResolverRipFrontierProvenanceError,
        match="lineage",
    ):
        frontier.bind_resolver_rip_frontier_provenance(current, closure)


def test_frontier_rejects_transition_and_post_mint_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current, closure, _prior_partition = _inputs(monkeypatch)
    object.__setattr__(current, "dispositions", (
        _gap(0x100, 0x201),
        *current.dispositions[1:],
    ))
    with pytest.raises(
        frontier.ResolverRipFrontierProvenanceError,
        match="observed-history provenance differs",
    ):
        frontier.bind_resolver_rip_frontier_provenance(current, closure)

    current, closure, _prior_partition = _inputs(monkeypatch)
    result = frontier.bind_resolver_rip_frontier_provenance(current, closure)
    object.__setattr__(result, "newly_reached_count", 2)
    object.__setattr__(
        result,
        "inventory_sha256",
        hashlib.sha256(result._unsigned_bytes()).hexdigest(),
    )
    with pytest.raises(
        frontier.ResolverRipFrontierProvenanceError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_frontier_inventory_is_builder_minted() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        frontier.ResolverRipFrontierProvenanceInventory(
            object(), object(), object(), ()  # type: ignore[arg-type]
        )
