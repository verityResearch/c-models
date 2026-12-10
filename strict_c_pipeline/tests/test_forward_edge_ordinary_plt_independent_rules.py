"""Hostile tests for G6I9C ordinary-PLT independent-rule promotion."""

from __future__ import annotations

import hashlib
import pickle

import pytest

from src.verification import forward_edge_ordinary_plt_independent_rules as rules
from test_forward_edge_ordinary_plt_slot_immutability import _bind


def _binding(monkeypatch: pytest.MonkeyPatch):
    _plan, _runtime, _observation, immutability = _bind(monkeypatch)
    return immutability, rules.bind_ordinary_plt_independent_rules(immutability)


def test_exact_terminal_carrier_promotes_one_rule_per_protected_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, result = _binding(monkeypatch)
    dynamic = source._plan._source.plans[0]
    rule = result.indirect_site_rules[0]

    assert result._source is source
    assert result.source_immutability_sha256 == hashlib.sha256(
        source.canonical_bytes()
    ).hexdigest()
    assert result.rule_count == source.slot_count == 1
    assert rule.site == dynamic.site
    assert rule.terminator == dynamic.terminator
    assert rule.allowed_targets == (dynamic.expected_target,)
    assert rule.authority_kind == "independent_trusted"
    assert rule.authority_source_sha256 == result.source_immutability_sha256
    assert result.post_root_slot_immutability_bound is True
    assert result.every_protected_slot_has_one_rule is True
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes()


def test_non_terminal_or_wrong_source_type_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _result = _binding(monkeypatch)
    object.__setattr__(source, "kill_all_filter_installed_last", False)
    with pytest.raises(RuntimeError, match="stale or forged"):
        rules.bind_ordinary_plt_independent_rules(source)
    with pytest.raises(TypeError, match="exact G6I9B"):
        rules.bind_ordinary_plt_independent_rules(object())  # type: ignore[arg-type]


def test_rule_and_public_flag_morphs_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _source, result = _binding(monkeypatch)
    object.__setattr__(result.indirect_site_rules[0], "authority_pin_sha256", "0" * 64)
    with pytest.raises(
        rules.OrdinaryPltIndependentRuleError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    _source, result = _binding(monkeypatch)
    object.__setattr__(result, "verifier_authority", True)
    with pytest.raises(
        rules.OrdinaryPltIndependentRuleError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_binding_is_factory_only_and_not_pickleable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, result = _binding(monkeypatch)
    with pytest.raises(TypeError, match="factory-minted"):
        rules.OrdinaryPltIndependentRuleBinding(
            object(),
            source,
            source.canonical_bytes(),
            result.indirect_site_rules,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)
