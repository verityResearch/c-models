"""Hostile tests for G6I5 guarded jump-table rules and reachability."""

from __future__ import annotations

import pickle

import pytest

from src.verification import forward_edge_guarded_jump_tables as guarded_binder
from src.verification import forward_edge_guarded_rule_reachability as reachability
from src.verification.forward_edge_guarded_jump_tables import (
    GuardedJumpTableBinding,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndependentRuleReachabilityInventory,
    IndirectSiteDisposition,
)
from src.verification.forward_edge_libgcc_jump_tables import (
    LibgccJumpTableBinding,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_startup_relocations import (
    ResolvedGuardedJumpTable,
    StartupRelocationManifest,
)


def _rule(ordinal: int, source: str = "c" * 64) -> IndirectSiteRule:
    site = ObjectRelativeLocation(0, 0x5000 + ordinal * 0x20)
    targets = (ObjectRelativeLocation(0, 0x7000 + ordinal * 0x20),)
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=site,
        terminator="jump_indirect",
        allowed_targets=targets,
        authority_kind="independent_trusted",
    )
    return IndirectSiteRule(
        site,
        "jump_indirect",
        targets,
        "independent_trusted",
        source,
        pin,
    )


def _resolved(ordinal: int) -> ResolvedGuardedJumpTable:
    site = 0x5000 + ordinal * 0x20
    return ResolvedGuardedJumpTable(
        0,
        site,
        site - 22,
        25,
        f"{ordinal + 1:064x}",
        site + 3,
        0x9000 + ordinal * 0x20,
        1,
        f"{ordinal + 101:064x}",
        (0x7000 + ordinal * 0x20,),
    )


def _binding(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[GuardedJumpTableBinding, tuple[IndirectSiteRule, ...]]:
    manifest = object.__new__(StartupRelocationManifest)
    libgcc = object.__new__(LibgccJumpTableBinding)
    monkeypatch.setattr(
        StartupRelocationManifest, "canonical_bytes", lambda _self: b"manifest"
    )
    monkeypatch.setattr(StartupRelocationManifest, "digest", lambda _self: "a" * 64)
    monkeypatch.setattr(
        LibgccJumpTableBinding, "canonical_bytes", lambda _self: b"libgcc"
    )
    monkeypatch.setattr(LibgccJumpTableBinding, "digest", lambda _self: "b" * 64)
    rows = tuple(_resolved(ordinal) for ordinal in range(10))
    rules = tuple(_rule(ordinal) for ordinal in range(3, 10))
    components = (rows, rows[:3], rules, "c" * 64, b"manifest", b"libgcc")
    monkeypatch.setattr(
        guarded_binder,
        "_components",
        lambda observed_manifest, observed_libgcc, _deadline: components
        if observed_manifest is manifest and observed_libgcc is libgcc
        else (_ for _ in ()).throw(AssertionError()),
    )
    return guarded_binder.bind_guarded_jump_tables(manifest, libgcc), rules


def test_guarded_binding_retains_exact_subset_without_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, rules = _binding(monkeypatch)

    assert result.resolved_count == 10
    assert result.calibration_count == 3
    assert result.new_rule_count == 7
    assert result.indirect_site_rules == rules
    assert result.held_semantics_bound is True
    assert result.libgcc_cross_calibration_bound is True
    assert result.all_indirect_families_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes() == result._state
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_guarded_binding_rejects_mutation_and_bad_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _rules = _binding(monkeypatch)
    object.__setattr__(result.indirect_site_rules[0], "authority_source_sha256", "d" * 64)
    with pytest.raises((ValueError, guarded_binder.GuardedJumpTableError)):
        result.canonical_bytes()
    with pytest.raises(ValueError, match="finite"):
        guarded_binder.bind_guarded_jump_tables(  # type: ignore[arg-type]
            object(), object(), deadline_monotonic=float("nan")
        )
    with pytest.raises(guarded_binder.GuardedJumpTableError, match="expired"):
        guarded_binder.bind_guarded_jump_tables(  # type: ignore[arg-type]
            object(), object(), deadline_monotonic=0.0
        )


def test_guarded_reachability_extension_tracks_delta_and_false_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guarded, guarded_rules = _binding(monkeypatch)
    previous = object.__new__(IndependentRuleReachabilityInventory)
    object.__setattr__(previous, "inventory_sha256", "d" * 64)
    object.__setattr__(previous, "reachable_row_capacity", 100_000)
    object.__setattr__(previous, "reachable_row_count", 100)
    object.__setattr__(previous, "bound_indirect_site_count", 3)
    monkeypatch.setattr(
        IndependentRuleReachabilityInventory,
        "canonical_bytes",
        lambda _self, _deadline=None: b"previous",
    )
    combined = tuple(_rule(ordinal) for ordinal in range(3)) + guarded_rules
    dispositions = tuple(
        IndirectSiteDisposition(
            rule.site,
            "jump_indirect",
            "bound" if ordinal < 4 else "missing_family",
            rule.digest() if ordinal < 4 else None,
        )
        for ordinal, rule in enumerate(combined[:5])
    )
    used = tuple(rule.digest() for rule in combined[:4])
    unused = tuple(rule.digest() for rule in combined[4:])
    components = (
        combined,
        dispositions,
        (112,),
        used,
        unused,
        b"previous",
        guarded.canonical_bytes(),
    )
    component_calls = 0

    def retained_components(
        observed_previous: object,
        observed_guarded: object,
        _deadline: float | None,
    ) -> tuple[object, ...]:
        nonlocal component_calls
        if observed_previous is not previous or observed_guarded is not guarded:
            raise AssertionError
        component_calls += 1
        return components

    monkeypatch.setattr(reachability, "_components", retained_components)
    monkeypatch.setattr(
        reachability,
        "_validate_retained_sources",
        lambda observed, _deadline: (b"previous", guarded.canonical_bytes())
        if observed._previous is previous and observed._guarded is guarded
        else (_ for _ in ()).throw(AssertionError()),
    )

    result = reachability.extend_guarded_rule_reachability(previous, guarded)

    assert result.reachable_row_count == 112
    assert result.newly_reached_row_count == 12
    assert result.bound_indirect_site_count == 4
    assert result.newly_bound_indirect_site_count == 1
    assert result.missing_independent_rule_count == 1
    assert result.boundary_reachability_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    result.canonical_bytes()
    result.canonical_bytes()
    assert component_calls == 1
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
    object.__setattr__(result.dispositions[-1], "status", "bound")
    with pytest.raises((ValueError, reachability.GuardedRuleReachabilityError)):
        result.canonical_bytes()
