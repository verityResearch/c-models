"""Hostile tests for additive G6I9C reachability."""

from __future__ import annotations

import pickle

import pytest

from src.verification import forward_edge_ordinary_plt_rule_reachability as reach
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_local_guarded_reachability import (
    LocalGuardedReachabilityInventory,
)
from test_forward_edge_ordinary_plt_independent_rules import _binding


def _sources(monkeypatch: pytest.MonkeyPatch):
    _immutability, binding = _binding(monkeypatch)
    previous = object.__new__(LocalGuardedReachabilityInventory)
    values = {
        "inventory_sha256": "b" * 64,
        "_rules": (),
        "bound_indirect_site_count": 0,
        "reachable_row_count": 110_000,
        "production_capacity_satisfied": False,
        "non_authoritative": True,
    }
    for name, value in values.items():
        object.__setattr__(previous, name, value)
    monkeypatch.setattr(
        LocalGuardedReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous"
        if self is previous
        else (_ for _ in ()).throw(AssertionError()),
    )
    rule = binding.indirect_site_rules[0]
    disposition = IndirectSiteDisposition(
        rule.site,
        rule.terminator,
        "bound",
        rule.digest(),
    )
    components = (
        (rule,),
        (disposition,),
        (110_001,),
        (rule.digest(),),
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
    return previous, binding, disposition


def test_rule_union_records_new_fixed_point_without_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _disposition = _sources(monkeypatch)
    result = reach.extend_ordinary_plt_rule_reachability(previous, binding)

    assert result._previous is previous
    assert result._binding is binding
    assert result.ordinary_plt_rule_count == 1
    assert result.reachable_row_count == 110_001
    assert result.production_capacity_excess == 10_001
    assert result.diagnostic_row_capacity_headroom == 139_999
    assert result.bound_indirect_site_count == 1
    assert result.missing_independent_rule_count == 0
    assert result.newly_bound_indirect_site_count == 1
    assert result.newly_reached_row_count == 1
    assert result.post_root_slot_immutability_bound is True
    assert result.every_ordinary_plt_rule_retained is True
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.canonical_bytes()


def test_canonical_state_reuses_one_exact_payload_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _disposition = _sources(monkeypatch)
    result = reach.extend_ordinary_plt_rule_reachability(previous, binding)
    expected_unsigned = reach._canonical(result._payload())
    expected_state = reach._canonical({
        "inventory_sha256": result.inventory_sha256,
        "payload": result._payload(),
    })
    calls = 0
    canonical = reach._canonical

    def observe(payload: object, deadline: float | None = None) -> bytes:
        nonlocal calls
        if type(payload) is dict and "dispositions" in payload:
            calls += 1
        return canonical(payload, deadline)

    monkeypatch.setattr(reach, "_canonical", observe)

    assert result.canonical_bytes() == expected_unsigned
    assert result._state == expected_state
    assert calls == 1


def test_canonical_state_retains_combined_byte_capacity() -> None:
    with pytest.raises(
        reach.OrdinaryPltRuleReachabilityError,
        match="exceeds byte capacity",
    ):
        reach._canonical_state(
            "a" * 64,
            b"x" * reach.MAX_CANONICAL_BYTES,
        )


def test_wrong_sources_and_public_morphs_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _disposition = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I6"):
        reach.extend_ordinary_plt_rule_reachability(  # type: ignore[arg-type]
            object(), binding
        )
    with pytest.raises(TypeError, match="exact G6I9C"):
        reach.extend_ordinary_plt_rule_reachability(  # type: ignore[arg-type]
            previous, object()
        )

    result = reach.extend_ordinary_plt_rule_reachability(previous, binding)
    object.__setattr__(result, "post_root_slot_immutability_bound", False)
    with pytest.raises(
        reach.OrdinaryPltRuleReachabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_inventory_is_factory_only_and_not_pickleable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _disposition = _sources(monkeypatch)
    result = reach.extend_ordinary_plt_rule_reachability(previous, binding)
    with pytest.raises(TypeError, match="factory-minted"):
        reach.OrdinaryPltRuleReachabilityInventory(
            object(),
            previous,
            binding,
            (),
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
