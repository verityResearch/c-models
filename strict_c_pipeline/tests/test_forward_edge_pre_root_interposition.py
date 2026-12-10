"""Hostile tests for exact pre-root executable interposition causality."""

from __future__ import annotations

import hashlib
import pickle
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_ordinary_plt_slot_census as census_binder
from src.verification import forward_edge_pre_root_interposition as binder
from src.verification import forward_edge_dynamic_plt_slot_trace as dynamic_binder
from src.verification.forward_edge_live_parent import RuntimeEnvironmentSeal
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_runtime_object_bijection import RuntimeObjectMap
from src.verification.forward_edge_startup_relocations import (
    ResolvedExecutableInterposition,
    StartupRelocationManifest,
)
from test_forward_edge_ordinary_plt_slot_census import _fixture


def _mismatch_census(monkeypatch: pytest.MonkeyPatch):
    source, _held, observed, root = _fixture(monkeypatch)
    object.__setattr__(root, "maps", (RuntimeObjectMap(
        0x102000, 0x103000, "rw-p", 0x2000, "00:01", 1
    ),))
    object.__setattr__(observed, "target_object_index", 0)
    object.__setattr__(observed, "target_virtual_address", 0x3000)
    object.__setattr__(observed, "runtime_value", 0x103000)
    object.__setattr__(
        observed,
        "value_sha256",
        hashlib.sha256((0x103000).to_bytes(8, "little")).hexdigest(),
    )
    object.__setattr__(observed, "target_file_offset", 0x3000)
    object.__setattr__(observed, "target_window_sha256", "374708fff7719dd5"
                       "979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb")
    return census_binder.census_ordinary_plt_slots(source)


def _causal_inputs(monkeypatch: pytest.MonkeyPatch, census):
    monkeypatch.setattr(binder, "EXPECTED_INTERPOSITION_COUNT", 1)
    manifest = SimpleNamespace(
        objects=(SimpleNamespace(sha256="1" * 64), SimpleNamespace(sha256="2" * 64)),
        digest=lambda: binder.PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    )
    startup = object.__new__(StartupRelocationManifest)
    object.__setattr__(startup, "_startup", SimpleNamespace(_object_manifest=manifest))
    object.__setattr__(startup, "lookup_scope", binder.EXPECTED_LOOKUP_SCOPE)
    monkeypatch.setattr(StartupRelocationManifest, "digest", lambda _self: "3" * 64)
    monkeypatch.setattr(
        StartupRelocationManifest,
        "require_held_closure",
        lambda _self: (manifest, ()),
    )
    environment = object.__new__(RuntimeEnvironmentSeal)
    object.__setattr__(environment, "seal_sha256", "4" * 64)
    monkeypatch.setattr(RuntimeEnvironmentSeal, "digest", lambda _self: "4" * 64)
    source_row = census.evidence[0]
    definition = ResolvedExecutableInterposition(
        source_row.symbol.requester_object_index,
        source_row.symbol.reference_symbol_index,
        source_row.symbol.name,
        "5" * 64,
        source_row.symbol.version_name,
        source_row.symbol.version_hash,
        source_row.symbol.version_hidden,
        0,
        11,
        2,
        2,
        0,
        source_row.observed_target.virtual_address,
        "6" * 64,
        1,
        False,
    )
    evidence = (binder.PreRootInterpositionEvidence(
        source_row.site,
        source_row.relocation_sha256,
        source_row.target,
        source_row.observed_target,
        definition,
        "main_executable_default_version_weak_first_definition",
    ),)
    monkeypatch.setattr(
        binder,
        "_derive",
        lambda source, _deadline: (
            evidence,
            startup,
            environment,
        ) if source is census else (_ for _ in ()).throw(AssertionError()),
    )
    return startup, environment, evidence


def test_inventory_binds_cause_without_broader_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census = _mismatch_census(monkeypatch)
    startup, environment, evidence = _causal_inputs(monkeypatch, census)

    result = binder.bind_pre_root_interpositions(census)

    assert result._source is census
    assert result._startup is startup
    assert result._environment_seal is environment
    assert result.evidence == evidence
    assert result.interposition_count == 1
    assert result.pre_root_interposition_causality_bound is True
    assert result.default_version_fallback_bound is True
    assert result.dynamic_weak_absence_bound is True
    assert result.weak_first_definition_termination_bound is True
    assert result.runtime_history_bound is False
    assert result.post_root_slot_immutability_bound is False
    assert result.independent_indirect_rules_complete is False
    assert result.complete_decoder_graph is False
    assert result.confinement_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
    assert result.non_authoritative is True
    assert result.canonical_bytes() == result._state
    plans = dynamic_binder.bind_dynamic_plt_slot_plans(
        census,
        interposition=result,
    )
    assert plans._interposition is result
    assert plans.matching_writable_plan_count == 1
    assert plans.causality_blocked_count == 0
    assert plans.interposition_causality_bound is True
    assert plans.plans[0].root_outcome == "runtime_target_mismatch"
    assert plans.plans[0].expected_target == ObjectRelativeLocation(0, 0x3000)
    assert plans.plans[0].expected_runtime_target == 0x103000
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_inventory_rejects_mutation_and_wrong_source_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    census = _mismatch_census(monkeypatch)
    _causal_inputs(monkeypatch, census)
    result = binder.bind_pre_root_interpositions(census)

    object.__setattr__(result.evidence[0], "observed_target", ObjectRelativeLocation(0, 1))
    with pytest.raises((ValueError, binder.PreRootInterpositionError)):
        result.canonical_bytes()
    with pytest.raises(TypeError, match="exact G6I1"):
        binder.bind_pre_root_interpositions(object())  # type: ignore[arg-type]


def test_deadline_and_constructor_are_fail_closed() -> None:
    with pytest.raises(ValueError, match="finite"):
        binder.bind_pre_root_interpositions(  # type: ignore[arg-type]
            object(), deadline_monotonic=float("nan")
        )
    with pytest.raises(binder.PreRootInterpositionError, match="expired"):
        binder.bind_pre_root_interpositions(  # type: ignore[arg-type]
            object(), deadline_monotonic=0.0
        )
    with pytest.raises(TypeError, match="builder-minted"):
        binder.PreRootInterpositionInventory(  # type: ignore[call-arg]
            object(), object(), "a" * 64, (), object(), object()
        )
