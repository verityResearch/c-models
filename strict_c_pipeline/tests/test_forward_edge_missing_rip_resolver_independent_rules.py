"""Contracts for G6I10J resolver-causal independent rules."""

from __future__ import annotations

import copy
import pickle

import pytest

from src.verification import (
    forward_edge_missing_rip_resolver_independent_rules as rules,
)
from src.verification.forward_edge_missing_rip_resolver_causality_trace import (
    MissingRipResolverCausalityTraceError,
)
from test_forward_edge_missing_rip_resolver_terminal import (
    _resolver_causality_trace_evidence,
)


def _binding(monkeypatch: pytest.MonkeyPatch):
    source_boundary, source = _resolver_causality_trace_evidence(monkeypatch)
    return source_boundary, source, rules.bind_missing_rip_resolver_independent_rules(
        source
    )


def test_binds_all_exact_causal_sites_without_global_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, source, result = _binding(monkeypatch)

    assert result._source is source
    assert result.rule_count == 34
    assert len({rule.site for rule in result.indirect_site_rules}) == 34
    assert all(
        len(rule.allowed_targets) == 1
        and rule.authority_kind == "independent_trusted"
        for rule in result.indirect_site_rules
    )
    assert result.resolver_causality_bound is True
    assert result.independent_rules_emitted is True
    assert result.target_inference_performed is False
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.verifier_authority is False
    assert result.canonical_bytes()


def test_rejects_detached_source_and_direct_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, source, result = _binding(monkeypatch)
    with pytest.raises(TypeError, match="factory-minted"):
        rules.MissingRipResolverIndependentRuleBinding(  # type: ignore[arg-type]
            object(), source, source.canonical_bytes(), ()
        )
    with pytest.raises(TypeError, match="exact G6I10I"):
        rules.bind_missing_rip_resolver_independent_rules(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        copy.copy(result)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_rejects_rule_target_source_and_authority_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, _source, result = _binding(monkeypatch)
    object.__setattr__(
        result.indirect_site_rules[0],
        "allowed_targets",
        result.indirect_site_rules[1].allowed_targets,
    )
    with pytest.raises(
        rules.MissingRipResolverIndependentRuleError,
        match="stale",
    ):
        result.canonical_bytes()

    _boundary, _source, result = _binding(monkeypatch)
    object.__setattr__(result, "source_causality_sha256", "0" * 64)
    with pytest.raises(
        rules.MissingRipResolverIndependentRuleError,
        match="stale or forged",
    ):
        result.canonical_bytes()

    _boundary, _source, result = _binding(monkeypatch)
    object.__setattr__(result, "verifier_authority", True)
    with pytest.raises(
        rules.MissingRipResolverIndependentRuleError,
        match="stale or forged",
    ):
        result.canonical_bytes()


def test_rejects_mutated_causality_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _boundary, source, result = _binding(monkeypatch)
    object.__setattr__(source.irelative[0], "written_value", 1)
    with pytest.raises(
        MissingRipResolverCausalityTraceError,
        match="stale|forged",
    ):
        result.canonical_bytes()
