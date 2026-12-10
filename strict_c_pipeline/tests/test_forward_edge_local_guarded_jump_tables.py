"""Hostile tests for G6I6 local guarded tables and capacity audit."""

from __future__ import annotations

import pickle

import pytest

from src.verification import forward_edge_independent_rule_reachability as g6i
from src.verification import forward_edge_local_guarded_jump_tables as binder
from src.verification import forward_edge_local_guarded_reachability as audit
from src.verification.forward_edge_guarded_jump_tables import GuardedJumpTableBinding
from src.verification.forward_edge_guarded_rule_reachability import (
    GuardedRuleReachabilityInventory,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    MAX_DECODED_INSTRUCTIONS,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_startup_relocations import (
    ResolvedLocallyGuardedJumpTable,
    StartupRelocationManifest,
    _parse_locally_guarded_jump_table_dispatch,
)


def _rule(ordinal: int, source: str = "c" * 64) -> IndirectSiteRule:
    site = ObjectRelativeLocation(0, 0x5000 + ordinal * 0x20)
    targets = (ObjectRelativeLocation(0, 0x9000 + ordinal * 0x20),)
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=source,
        site=site,
        terminator="jump_indirect",
        allowed_targets=targets,
        authority_kind="independent_trusted",
    )
    return IndirectSiteRule(
        site, "jump_indirect", targets, "independent_trusted", source, pin
    )


def _resolved(ordinal: int) -> ResolvedLocallyGuardedJumpTable:
    site = 0x5000 + ordinal * 0x20
    return ResolvedLocallyGuardedJumpTable(
        0,
        site,
        3,
        site - 20,
        23,
        f"{ordinal + 1:064x}",
        site + 3,
        0x7000 + ordinal * 0x20,
        1,
        f"{ordinal + 101:064x}",
        (0x9000 + ordinal * 0x20,),
    )


def _binding(
    monkeypatch: pytest.MonkeyPatch,
) -> binder.LocalGuardedJumpTableBinding:
    manifest = object.__new__(StartupRelocationManifest)
    guarded = object.__new__(GuardedJumpTableBinding)
    monkeypatch.setattr(StartupRelocationManifest, "digest", lambda _self: "a" * 64)
    monkeypatch.setattr(GuardedJumpTableBinding, "digest", lambda _self, _d=None: "b" * 64)
    rows = tuple(_resolved(ordinal) for ordinal in range(70))
    rules = tuple(_rule(ordinal) for ordinal in range(10, 70))
    components = (rows, rows[:10], rules, "c" * 64, b"manifest", b"guarded")
    monkeypatch.setattr(
        binder,
        "_components",
        lambda observed_manifest, observed_guarded, _deadline: components
        if observed_manifest is manifest and observed_guarded is guarded
        else (_ for _ in ()).throw(AssertionError()),
    )
    monkeypatch.setattr(
        binder,
        "_components_from_resolved",
        lambda observed_manifest, observed_guarded, observed_rows, _deadline: components
        if (
            observed_manifest is manifest
            and observed_guarded is guarded
            and observed_rows is rows
        )
        else (_ for _ in ()).throw(AssertionError()),
    )
    return binder.bind_local_guarded_jump_tables(manifest, guarded)


def test_local_cmp_ja_parser_accepts_register_and_byte_selector() -> None:
    register = bytes.fromhex(
        "83f802" "7713" "488d1500000000" "89c0" "48630482"
        "4801d0" "3effe0"
    )
    byte_selector = bytes.fromhex(
        "80fb02" "7716" "488d1500000000" "0fb6db" "4863049a"
        "4801d0" "3effe0"
    )

    assert _parse_locally_guarded_jump_table_dispatch(register, 0x1000) == (
        0x1018,
        0x100C,
        3,
        3,
    )
    parsed = _parse_locally_guarded_jump_table_dispatch(byte_selector, 0x2000)
    assert parsed == (0x201B, 0x200C, 3, 3)

    wrong_add = register[:-6] + bytes.fromhex("4801c0") + register[-3:]
    wrong_jump = register[:-1] + b"\xe3"
    stale_upper = bytes.fromhex(
        "83f802" "7713" "488d1500000000" "48630482" "4801d0" "3effe0"
    )
    negative_sign_extended_bound = bytes.fromhex(
        "83f8ff" "7713" "488d1500000000" "89c0" "48630482"
        "4801d0" "3effe0"
    )
    assert _parse_locally_guarded_jump_table_dispatch(wrong_add, 0x1000) is None
    assert _parse_locally_guarded_jump_table_dispatch(wrong_jump, 0x1000) is None
    assert _parse_locally_guarded_jump_table_dispatch(stale_upper, 0x1000) is None
    assert (
        _parse_locally_guarded_jump_table_dispatch(
            negative_sign_extended_bound, 0x1000
        )
        is None
    )


def test_local_binding_cross_calibrates_and_retains_false_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _binding(monkeypatch)

    assert result.resolved_count == 70
    assert result.calibration_count == 10
    assert result.new_rule_count == 60
    assert result.g6i5_cross_calibration_bound is True
    assert result.all_indirect_families_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    monkeypatch.setattr(
        binder,
        "_components",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("canonical access repeated the held-byte resolver")
        ),
    )
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
    object.__setattr__(result.indirect_site_rules[0], "authority_source_sha256", "d" * 64)
    with pytest.raises((ValueError, binder.LocalGuardedJumpTableError)):
        result.canonical_bytes()


def test_capacity_audit_records_overflow_without_promoting_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = _binding(monkeypatch)
    previous = object.__new__(GuardedRuleReachabilityInventory)
    object.__setattr__(previous, "inventory_sha256", "d" * 64)
    object.__setattr__(previous, "bound_indirect_site_count", 4)
    object.__setattr__(previous, "reachable_row_count", 94_851)
    object.__setattr__(previous, "_rules", ())
    object.__setattr__(previous, "_guarded", local._guarded)
    monkeypatch.setattr(
        GuardedRuleReachabilityInventory,
        "canonical_bytes",
        lambda _self, _deadline=None: b"previous",
    )
    rules = local.indirect_site_rules
    dispositions = tuple(
        IndirectSiteDisposition(
            rule.site,
            "jump_indirect",
            "bound" if ordinal < 5 else "missing_family",
            rule.digest() if ordinal < 5 else None,
        )
        for ordinal, rule in enumerate(rules[:6])
    )
    components = (
        rules,
        dispositions,
        (110_000,),
        tuple(rule.digest() for rule in rules[:5]),
        tuple(rule.digest() for rule in rules[5:]),
        b"previous",
        local.canonical_bytes(),
    )
    monkeypatch.setattr(
        audit,
        "_components",
        lambda observed_previous, observed_local, _deadline: components
        if observed_previous is previous and observed_local is local
        else (_ for _ in ()).throw(AssertionError()),
    )

    result = audit.audit_local_guarded_reachability(previous, local)

    assert result.reachable_row_count == 110_000
    assert result.production_row_capacity == 100_000
    assert result.production_capacity_excess == 10_000
    assert result.diagnostic_row_capacity == 250_000
    assert result.diagnostic_row_capacity_headroom == 140_000
    assert result.production_capacity_satisfied is False
    assert result.boundary_reachability_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    result.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
    object.__setattr__(result.dispositions[-1], "status", "bound")
    with pytest.raises((ValueError, audit.LocalGuardedReachabilityError)):
        result.canonical_bytes()


def test_historical_derive_wrapper_keeps_exact_production_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[int] = []

    def fake(*_args: object, **kwargs: object):
        observed.append(kwargs["max_decoded_instructions"])
        return ((), (), (), (), (), ())

    monkeypatch.setattr(g6i, "_derive_components_with_capacity", fake)
    g6i._derive_components(
        (),
        (),
        (),
        forbidden_authority_sha256s=frozenset(),
        deadline_monotonic=None,
    )
    assert observed == [MAX_DECODED_INSTRUCTIONS]
