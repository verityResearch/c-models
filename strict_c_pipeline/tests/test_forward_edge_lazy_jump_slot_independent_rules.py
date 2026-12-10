"""Hostile contracts for the ten local G6I10R rule binding."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_lazy_jump_slot_independent_rules as rules
from src.verification.forward_edge_lazy_jump_slot_selector import (
    load_lazy_jump_slot_selector,
)
from src.verification.forward_edge_lazy_jump_slot_terminal_immutability import (
    LazyJumpSlotTerminalImmutabilityEvidence,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_startup_singleton_rule_reachability import (
    StartupSingletonRuleReachabilityInventory,
)


def _rule(address: int) -> IndirectSiteRule:
    site = ObjectRelativeLocation(0, address)
    targets = (ObjectRelativeLocation(0, address + 1),)
    source = f"{address:064x}"
    return IndirectSiteRule(
        site,
        "jump_indirect",
        targets,
        "independent_trusted",
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator="jump_indirect",
            allowed_targets=targets,
            authority_kind="independent_trusted",
        ),
    )


def _sources(monkeypatch: pytest.MonkeyPatch):
    selected = load_lazy_jump_slot_selector().selectors
    ordinary = SimpleNamespace(canonical_bytes=lambda: b"ordinary")
    g6i10m = object()
    words = tuple(
        SimpleNamespace(
            selector=row,
            target=ObjectRelativeLocation(3, 0x1000 + ordinal * 16),
            target_window_sha256=f"{ordinal + 1:064x}",
        )
        for ordinal, row in enumerate(selected)
    )
    planning = SimpleNamespace(_g6i10m_plan=g6i10m, words=words)
    terminal = object.__new__(LazyJumpSlotTerminalImmutabilityEvidence)
    terminal_source_states = (b"live", b"planning", b"ordinary")
    for name, value in {
        "_planning_plan": planning,
        "_ordinary": ordinary,
        "_source_states": terminal_source_states,
        "session_sha256": "a" * 64,
        "result_sha256": "b" * 64,
        "monitored_slot_count": 10,
        "extra_mprotect_call_count": 0,
        "post_root_slot_immutability_bound": True,
        "independent_rules_emitted": False,
        "target_inference_performed": False,
    }.items():
        object.__setattr__(terminal, name, value)
    monkeypatch.setattr(
        LazyJumpSlotTerminalImmutabilityEvidence,
        "canonical_bytes",
        lambda self: b"terminal",
    )
    previous = object.__new__(StartupSingletonRuleReachabilityInventory)
    prior_rules = tuple(_rule(0x10000 + ordinal * 2) for ordinal in range(168))
    for name, value in {
        "_rules": prior_rules,
        "rule_sha256s": tuple(rule.digest() for rule in prior_rules),
        "bound_indirect_site_count": 86,
        "dispositions": tuple(
            IndirectSiteDisposition(
                row.site, "jump_indirect", "missing_family", None
            )
            for row in selected
        ),
        "independent_indirect_rules_complete": False,
        "non_authoritative": True,
        "inventory_sha256": "c" * 64,
        "_binding": SimpleNamespace(
            _glob=SimpleNamespace(_source=g6i10m),
            _frontier=SimpleNamespace(
                session_sha256="a" * 64,
                _terminal=SimpleNamespace(
                    _ordinary=ordinary,
                    _source_states=(
                        b"census",
                        b"monitor",
                        b"ordinary",
                        b"pre",
                        b"post",
                    ),
                ),
            ),
        ),
    }.items():
        object.__setattr__(previous, name, value)
    monkeypatch.setattr(
        StartupSingletonRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"previous",
    )
    return previous, terminal


def test_binds_exact_ten_local_rules_without_broad_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, terminal = _sources(monkeypatch)
    binding = rules.bind_lazy_jump_slot_independent_rules(previous, terminal)
    assert binding.rule_count == 10
    assert len(binding.rule_sha256s) == 10
    assert len({rule.site for rule in binding.indirect_site_rules}) == 10
    assert {rule.authority_kind for rule in binding.indirect_site_rules} == {
        "independent_trusted"
    }
    assert binding.ten_local_rules_emitted is True
    assert binding.target_inference_performed is False
    assert binding.complete_decoder_graph is False
    assert binding.verifier_authority is False
    assert binding.rollout_authority is False
    assert binding.canonical_bytes()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(binding)


def test_rejects_nonmissing_site_cross_session_and_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, terminal = _sources(monkeypatch)
    object.__setattr__(previous, "dispositions", previous.dispositions[1:])
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError, match="source boundary"
    ):
        rules.bind_lazy_jump_slot_independent_rules(previous, terminal)

    previous, terminal = _sources(monkeypatch)
    object.__setattr__(previous, "bound_indirect_site_count", 168)
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError, match="source boundary"
    ):
        rules.bind_lazy_jump_slot_independent_rules(previous, terminal)

    previous, terminal = _sources(monkeypatch)
    previous._binding._frontier.session_sha256 = "d" * 64
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError, match="source boundary"
    ):
        rules.bind_lazy_jump_slot_independent_rules(previous, terminal)

    previous, terminal = _sources(monkeypatch)
    binding = rules.bind_lazy_jump_slot_independent_rules(previous, terminal)
    object.__setattr__(binding, "ten_local_rules_emitted", False)
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError, match="stale or forged"
    ):
        binding.canonical_bytes()


def test_rejects_wrong_exact_types(monkeypatch: pytest.MonkeyPatch) -> None:
    previous, terminal = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact G6I10Q"):
        rules.bind_lazy_jump_slot_independent_rules(object(), terminal)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact lazy"):
        rules.bind_lazy_jump_slot_independent_rules(previous, object())  # type: ignore[arg-type]


def test_public_path_binds_equal_sibling_ordinary_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, terminal = _sources(monkeypatch)
    previous._binding._frontier._terminal._ordinary = SimpleNamespace(
        canonical_bytes=lambda: b"ordinary"
    )
    object.__setattr__(
        terminal,
        "_ordinary",
        SimpleNamespace(canonical_bytes=lambda: b"ordinary"),
    )
    assert rules.bind_lazy_jump_slot_independent_rules(
        previous,
        terminal,
    ).rule_count == 10

    previous._binding._frontier._terminal._ordinary = SimpleNamespace(
        canonical_bytes=lambda: b"different"
    )
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError,
        match="source boundary",
    ):
        rules.bind_lazy_jump_slot_independent_rules(previous, terminal)


def test_validated_source_path_emits_rules_without_deep_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, terminal = _sources(monkeypatch)
    previous._binding._frontier._terminal._ordinary = SimpleNamespace(
        canonical_bytes=lambda: (_ for _ in ()).throw(
            AssertionError("startup ordinary deep replay")
        )
    )
    object.__setattr__(
        terminal,
        "_ordinary",
        SimpleNamespace(
            canonical_bytes=lambda: (_ for _ in ()).throw(
                AssertionError("terminal ordinary deep replay")
            )
        ),
    )
    monkeypatch.setattr(
        StartupSingletonRuleReachabilityInventory,
        "_unsigned_bytes",
        lambda self, _deadline=None: b"previous",
    )
    monkeypatch.setattr(
        LazyJumpSlotTerminalImmutabilityEvidence,
        "_fast_validate",
        lambda self: True,
    )
    monkeypatch.setattr(
        LazyJumpSlotTerminalImmutabilityEvidence,
        "_state_bytes",
        lambda self: b"terminal",
    )
    binding, state = (
        rules._bind_lazy_jump_slot_independent_rules_from_validated_sources(
            previous,
            terminal,
            previous_state=b"previous",
            terminal_state=b"terminal",
            ordinary_state=b"ordinary",
        )
    )
    assert binding._fast_validate()
    assert state == binding._state_bytes()
    assert binding.rule_count == 10
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError,
        match="source bytes differ",
    ):
        rules._bind_lazy_jump_slot_independent_rules_from_validated_sources(
            previous,
            terminal,
            previous_state=b"wrong",
            terminal_state=b"terminal",
            ordinary_state=b"ordinary",
        )

    previous, terminal = _sources(monkeypatch)
    object.__setattr__(
        terminal,
        "_source_states",
        (b"live", b"planning", b"different"),
    )
    with pytest.raises(
        rules.LazyJumpSlotIndependentRuleError,
        match="source bytes differ",
    ):
        rules._bind_lazy_jump_slot_independent_rules_from_validated_sources(
            previous,
            terminal,
            previous_state=b"previous",
            terminal_state=b"terminal",
            ordinary_state=b"ordinary",
        )
