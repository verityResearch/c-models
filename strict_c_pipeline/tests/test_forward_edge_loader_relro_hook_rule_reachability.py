"""Contracts for the exact 178-to-185 G6I10S1 fixed point."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest

from src.verification import (
    forward_edge_loader_relro_hook_rule_reachability as reach,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_lazy_jump_slot_rule_reachability import (
    LazyJumpSlotRuleReachabilityInventory,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_loader_relro_hook_plan import (
    LoaderRelroHookRuleBinding,
)


def _rule(ordinal: int, *, startup: bool = False) -> IndirectSiteRule:
    site = ObjectRelativeLocation(0, 0x10000 + ordinal * 2)
    targets = (ObjectRelativeLocation(1, 0x2000 + ordinal * 16),)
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
        _rule(ordinal, startup=ordinal == 167) for ordinal in range(178)
    )
    added = tuple(_rule(2000 + ordinal) for ordinal in range(7))
    previous = object.__new__(LazyJumpSlotRuleReachabilityInventory)
    source = SimpleNamespace(
        snapshots=(object(),),
        roots=(object(),),
        combined_forbidden=frozenset(),
    )
    startup = SimpleNamespace()
    chain: object = SimpleNamespace(_source=source)
    for _ in range(5):
        chain = SimpleNamespace(_previous=chain)
    startup._previous = chain._previous
    for name, value in {
        "_previous": startup,
        "_rules": prior,
        "rule_sha256s": tuple(rule.digest() for rule in prior),
        "dispositions": tuple(
            IndirectSiteDisposition(
                rule.site, rule.terminator, "missing_family", None
            )
            for rule in added
        ),
        "bound_indirect_site_count": 96,
        "reachable_row_count": 196_606,
        "independent_indirect_rules_complete": False,
        "non_authoritative": True,
        "inventory_sha256": "a" * 64,
    }.items():
        object.__setattr__(previous, name, value)
    binding = object.__new__(LoaderRelroHookRuleBinding)
    for name, value in {
        "indirect_site_rules": added,
        "rule_sha256s": tuple(rule.digest() for rule in added),
        "rule_count": 7,
        "binding_sha256": "b" * 64,
        "exact_terminal_immutability_retained": True,
        "every_site_target_bound": True,
        "seven_local_rules_emitted": True,
        "independent_rules_emitted": True,
        "initializer_branch_observed": False,
        "target_inference_performed": False,
    }.items():
        object.__setattr__(binding, name, value)
    monkeypatch.setattr(
        LazyJumpSlotRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        LoaderRelroHookRuleBinding,
        "canonical_bytes",
        lambda self: b"binding",
    )
    combined = tuple(sorted((*prior, *added)))
    bound_rules = (*prior[:96], *added)
    unused_rules = prior[96:]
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
            (196_613,),
            (),
            tuple(rule.digest() for rule in bound_rules),
            tuple(rule.digest() for rule in unused_rules),
        )

    monkeypatch.setattr(reach, "_derive_components_with_capacity", derive)
    return previous, binding, source


def test_extends_exactly_178_to_185_and_uses_all_seven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    result = reach.extend_loader_relro_hook_rule_reachability(
        previous, binding
    )
    assert len(result.rule_sha256s) == 185
    assert result.bound_indirect_site_count == 103
    assert result.newly_bound_indirect_site_count == 7
    assert result.newly_reached_row_count == 7
    assert result.loader_relro_rule_count == 7
    assert set(binding.rule_sha256s) <= set(result.used_rule_sha256s)
    assert result.every_loader_relro_rule_used is True
    assert result.complete_decoder_graph is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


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
        reach.LoaderRelroHookRuleReachabilityError,
        match="source boundary|collides",
    ):
        reach.extend_loader_relro_hook_rule_reachability(previous, binding)

    previous, binding, source = _sources(monkeypatch)
    source.combined_forbidden = frozenset({
        binding.indirect_site_rules[0].authority_pin_sha256
    })
    with pytest.raises(
        reach.LoaderRelroHookRuleReachabilityError, match="forbidden"
    ):
        reach.extend_loader_relro_hook_rule_reachability(previous, binding)

    previous, binding, _source = _sources(monkeypatch)
    result = reach.extend_loader_relro_hook_rule_reachability(
        previous, binding
    )
    object.__setattr__(result, "every_loader_relro_rule_used", False)
    with pytest.raises(
        reach.LoaderRelroHookRuleReachabilityError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_rejects_wrong_types_bound_count_and_expired_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10R"):
        reach.extend_loader_relro_hook_rule_reachability(
            object(), binding  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="exact G6I10S1"):
        reach.extend_loader_relro_hook_rule_reachability(
            previous, object()  # type: ignore[arg-type]
        )
    object.__setattr__(previous, "bound_indirect_site_count", 95)
    with pytest.raises(
        reach.LoaderRelroHookRuleReachabilityError, match="source boundary"
    ):
        reach.extend_loader_relro_hook_rule_reachability(previous, binding)
    with pytest.raises(
        reach.LoaderRelroHookRuleReachabilityError, match="deadline expired"
    ):
        reach.extend_loader_relro_hook_rule_reachability(
            previous, binding, deadline_monotonic=0.0
        )


def test_validated_source_path_runs_only_new_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, binding, _source = _sources(monkeypatch)
    monkeypatch.setattr(
        LazyJumpSlotRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(reach, "_binding_fast_validate", lambda observed: True)
    object.__setattr__(binding, "_state", b"binding")
    result, publication = (
        reach._extend_loader_relro_hook_rule_reachability_from_validated_sources(
            previous,
            binding,
            previous_state=b"previous",
            binding_state=b"binding",
        )
    )
    assert result._fast_validate()
    assert publication == result._unsigned_bytes()
    assert result.newly_bound_indirect_site_count == 7
    with pytest.raises(
        reach.LoaderRelroHookRuleReachabilityError,
        match="source bytes differ",
    ):
        reach._extend_loader_relro_hook_rule_reachability_from_validated_sources(
            previous,
            binding,
            previous_state=b"wrong",
            binding_state=b"binding",
        )
