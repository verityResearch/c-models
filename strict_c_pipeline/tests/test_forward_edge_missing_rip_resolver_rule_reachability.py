"""Hostile contracts for G6I10J resolver-rule reachability."""

from __future__ import annotations

import pickle

import pytest

from src.verification import (
    forward_edge_missing_rip_resolver_rule_reachability as reach,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_ordinary_plt_rule_reachability import (
    OrdinaryPltRuleReachabilityInventory,
)
from test_forward_edge_missing_rip_resolver_independent_rules import _binding


def _sources(monkeypatch: pytest.MonkeyPatch):
    _boundary, _trace, binding = _binding(monkeypatch)
    previous = object.__new__(OrdinaryPltRuleReachabilityInventory)
    values = {
        "inventory_sha256": "b" * 64,
        "_rules": (),
        "bound_indirect_site_count": 0,
        "reachable_row_count": 189_688,
        "post_root_slot_immutability_bound": True,
        "independent_indirect_rules_complete": False,
        "non_authoritative": True,
    }
    for name, value in values.items():
        object.__setattr__(previous, name, value)
    monkeypatch.setattr(
        OrdinaryPltRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous"
        if self is previous
        else (_ for _ in ()).throw(AssertionError()),
    )
    dispositions = tuple(
        IndirectSiteDisposition(
            rule.site,
            rule.terminator,
            "bound",
            rule.digest(),
        )
        for rule in binding.indirect_site_rules
    ) + (
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x7FFF0000),
            "jump_indirect",
            "missing_family",
            None,
        ),
    )
    components = (
        binding.indirect_site_rules,
        dispositions,
        (189_700,),
        binding.rule_sha256s,
        (),
        b"previous",
        binding.canonical_bytes(),
    )
    monkeypatch.setattr(
        reach,
        "_components",
        lambda observed_previous, observed_binding, _deadline: components
        if observed_previous is previous and observed_binding is binding
        else (_ for _ in ()).throw(AssertionError()),
    )
    return previous, binding


def test_records_exact_rule_union_and_open_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    result = reach.extend_missing_rip_resolver_rule_reachability(
        previous,
        binding,
    )

    assert result._previous is previous
    assert result._binding is binding
    assert result.resolver_rule_count == 34
    assert result.reachable_row_count == 189_700
    assert result.newly_reached_row_count == 12
    assert result.bound_indirect_site_count == 34
    assert result.missing_independent_rule_count == 1
    assert result.newly_bound_indirect_site_count == 34
    assert result.resolver_causality_bound is True
    assert result.target_inference_performed is False
    assert result.every_resolver_rule_retained is True
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()


def test_rejects_wrong_sources_mutation_and_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I9C"):
        reach.extend_missing_rip_resolver_rule_reachability(  # type: ignore[arg-type]
            object(), binding
        )
    with pytest.raises(TypeError, match="exact G6I10J"):
        reach.extend_missing_rip_resolver_rule_reachability(  # type: ignore[arg-type]
            previous, object()
        )

    result = reach.extend_missing_rip_resolver_rule_reachability(
        previous,
        binding,
    )
    object.__setattr__(result, "resolver_causality_bound", False)
    with pytest.raises(
        reach.MissingRipResolverRuleReachabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    previous, binding = _sources(monkeypatch)
    result = reach.extend_missing_rip_resolver_rule_reachability(
        previous,
        binding,
    )
    with pytest.raises(TypeError, match="factory-minted"):
        reach.MissingRipResolverRuleReachabilityInventory(
            object(), previous, binding, ()
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
