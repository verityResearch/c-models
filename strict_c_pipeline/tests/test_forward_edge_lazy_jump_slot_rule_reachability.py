"""Contracts for the exact 168-to-178 G6I10R fixed point."""

from __future__ import annotations

import inspect
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_lazy_jump_slot_rule_reachability as reach
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_lazy_jump_slot_independent_rules import (
    LazyJumpSlotIndependentRuleBinding,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_startup_singleton_rule_reachability import (
    StartupSingletonRuleReachabilityInventory,
)


def _rule(ordinal: int, *, startup: bool = False) -> IndirectSiteRule:
    site = ObjectRelativeLocation(0, 0x10000 + ordinal * 2)
    targets = (ObjectRelativeLocation(3, 0x2000 + ordinal * 16),)
    source = f"{ordinal + 1:064x}"
    kind = "root_startup_singleton" if startup else "independent_trusted"
    terminator = "call_indirect" if startup else "jump_indirect"
    return IndirectSiteRule(
        site,
        terminator,
        targets,
        kind,
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator=terminator,
            allowed_targets=targets,
            authority_kind=kind,
        ),
    )


def _sources(monkeypatch: pytest.MonkeyPatch):
    prior = tuple(
        _rule(ordinal, startup=ordinal == 167) for ordinal in range(168)
    )
    added = tuple(_rule(1000 + ordinal) for ordinal in range(10))
    previous = object.__new__(StartupSingletonRuleReachabilityInventory)
    source = SimpleNamespace(
        snapshots=(object(),),
        roots=(object(),),
        combined_forbidden=frozenset(),
    )
    chain: object = SimpleNamespace(_source=source)
    for _ in range(5):
        chain = SimpleNamespace(_previous=chain)
    for name, value in {
        "_previous": chain._previous,
        "_rules": prior,
        "rule_sha256s": tuple(rule.digest() for rule in prior),
        "dispositions": tuple(
            IndirectSiteDisposition(
                rule.site, rule.terminator, "missing_family", None
            )
            for rule in added
        ),
        "bound_indirect_site_count": 86,
        "reachable_row_count": 196_081,
        "independent_indirect_rules_complete": False,
        "non_authoritative": True,
        "inventory_sha256": "a" * 64,
    }.items():
        object.__setattr__(previous, name, value)
    binding = object.__new__(LazyJumpSlotIndependentRuleBinding)
    for name, value in {
        "_previous": previous,
        "indirect_site_rules": added,
        "rule_sha256s": tuple(rule.digest() for rule in added),
        "rule_count": 10,
        "binding_sha256": "b" * 64,
        "every_selected_slot_post_root_immutable": True,
        "every_selected_target_bound": True,
        "every_selected_site_missing_family_retained": True,
        "ten_local_rules_emitted": True,
        "independent_rules_emitted": True,
        "target_inference_performed": False,
    }.items():
        object.__setattr__(binding, name, value)
    monkeypatch.setattr(
        StartupSingletonRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        LazyJumpSlotIndependentRuleBinding,
        "canonical_bytes",
        lambda self: b"binding",
    )
    combined = tuple(sorted((*prior, *added)))
    bound_rules = (*prior[:86], *added)
    unused_rules = prior[86:]
    dispositions = tuple(
        IndirectSiteDisposition(
            rule.site, rule.terminator, "bound", rule.digest()
        )
        for rule in bound_rules
    ) + tuple(
        IndirectSiteDisposition(
            rule.site, rule.terminator, "missing_family", None
        )
        for rule in unused_rules
    ) + (
        IndirectSiteDisposition(
            ObjectRelativeLocation(0, 0x7FFF0000),
            "jump_indirect",
            "missing_family",
            None,
        ),
    )

    def derive(snapshots, roots, rules, **kwargs):
        assert snapshots is source.snapshots
        assert roots is source.roots
        assert rules == combined
        assert kwargs["allowed_authority_kinds"] == frozenset({
            "independent_trusted",
            "root_startup_singleton",
        })
        return (
            dispositions,
            (),
            (196_181,),
            (),
            tuple(rule.digest() for rule in bound_rules),
            tuple(rule.digest() for rule in unused_rules),
        )

    monkeypatch.setattr(reach, "_derive_components_with_capacity", derive)
    return previous, binding, source


def test_extends_exactly_168_to_178_and_uses_all_ten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    result = reach.extend_lazy_jump_slot_rule_reachability(previous, binding)
    assert len(result.rule_sha256s) == 178
    assert result.bound_indirect_site_count == 96
    assert result.newly_bound_indirect_site_count == 10
    assert result.newly_reached_row_count == 100
    assert result.missing_independent_rule_count == 83
    assert result.lazy_jump_slot_rule_count == 10
    assert set(binding.rule_sha256s) <= set(result.used_rule_sha256s)
    assert result.every_lazy_jump_slot_rule_used is True
    assert result.complete_decoder_graph is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_public_from_binding_snapshot_returns_final_canonical_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    calls = {"previous": 0, "binding": 0}

    def previous_bytes(
        _self: StartupSingletonRuleReachabilityInventory,
        _deadline: float | None = None,
    ) -> bytes:
        calls["previous"] += 1
        return b"previous"

    def binding_bytes(_self: LazyJumpSlotIndependentRuleBinding) -> bytes:
        calls["binding"] += 1
        return b"binding"

    monkeypatch.setattr(
        StartupSingletonRuleReachabilityInventory,
        "canonical_bytes",
        previous_bytes,
    )
    monkeypatch.setattr(
        LazyJumpSlotIndependentRuleBinding,
        "canonical_bytes",
        binding_bytes,
    )
    result, publication = (
        reach.extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding(
            binding
        )
    )
    assert result._previous is previous
    assert result._binding is binding
    assert publication == result._unsigned_bytes()
    assert calls == {"previous": 2, "binding": 2}
    assert (
        "extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding"
        in reach.__all__
    )
    assert tuple(
        inspect.signature(
            reach.extend_lazy_jump_slot_rule_reachability_with_canonical_bytes_from_binding
        ).parameters
    ) == ("binding", "deadline_monotonic")


def test_rejects_collisions_unused_rules_and_forgery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    object.__setattr__(
        binding,
        "indirect_site_rules",
        (previous._rules[0], *binding.indirect_site_rules[1:]),
    )
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError, match="source boundary|collides"
    ):
        reach.extend_lazy_jump_slot_rule_reachability(previous, binding)

    previous, binding, _source = _sources(monkeypatch)
    object.__setattr__(previous, "bound_indirect_site_count", 168)
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError, match="source boundary"
    ):
        reach.extend_lazy_jump_slot_rule_reachability(previous, binding)

    previous, binding, source = _sources(monkeypatch)
    source.combined_forbidden = frozenset({
        binding.indirect_site_rules[0].authority_pin_sha256
    })
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError, match="forbidden"
    ):
        reach.extend_lazy_jump_slot_rule_reachability(previous, binding)

    previous, binding, _source = _sources(monkeypatch)
    result = reach.extend_lazy_jump_slot_rule_reachability(previous, binding)
    object.__setattr__(result, "every_lazy_jump_slot_rule_used", False)
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError, match="stale or forged"
    ):
        result.canonical_bytes()


def test_rejects_wrong_exact_types_and_expired_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10Q"):
        reach.extend_lazy_jump_slot_rule_reachability(object(), binding)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact G6I10R"):
        reach.extend_lazy_jump_slot_rule_reachability(previous, object())  # type: ignore[arg-type]
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError, match="deadline expired"
    ):
        reach.extend_lazy_jump_slot_rule_reachability(
            previous, binding, deadline_monotonic=0.0
        )


def test_validated_source_path_runs_only_new_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    monkeypatch.setattr(
        StartupSingletonRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        LazyJumpSlotIndependentRuleBinding,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        LazyJumpSlotIndependentRuleBinding,
        "_state_bytes",
        lambda self: b"binding",
    )
    result, publication = (
        reach._extend_lazy_jump_slot_rule_reachability_from_validated_sources(
            binding,
            previous_state=b"previous",
            binding_state=b"binding",
        )
    )
    assert result._fast_validate()
    assert publication == result._unsigned_bytes()
    assert result.newly_bound_indirect_site_count == 10
    with pytest.raises(
        reach.LazyJumpSlotRuleReachabilityError,
        match="source bytes differ",
    ):
        reach._extend_lazy_jump_slot_rule_reachability_from_validated_sources(
            binding,
            previous_state=b"wrong",
            binding_state=b"binding",
        )
