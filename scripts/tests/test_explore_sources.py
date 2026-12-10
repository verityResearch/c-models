import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

import composition.engine as composition_engine
import explore.sources as explore_sources
from explore.sources import (
    CompositionSource,
    LegacyFamilySource,
    MaskedCompositionDiverseSource,
)


def test_composition_source_marks_unverified_and_records_depth():
    source = CompositionSource(depths=(2,))
    built = source.build(0)

    assert built.source == "composition"
    assert built.quad["candidate"] is True
    assert built.quad["verified"] is False
    assert built.meta["depth"] == 2
    assert built.meta["primitive_sequence"]
    assert "_meta" not in built.quad


def test_composition_source_reuses_one_pool_object():
    source = CompositionSource(depths=(2, 3))
    first_pool_id = id(source.pool)
    source.build(0)
    source.build(1)

    assert id(source.pool) == first_pool_id


def test_composition_source_settles_once_per_build(monkeypatch):
    calls = 0
    original_settle = composition_engine._settle

    def counting_settle(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_settle(*args, **kwargs)

    monkeypatch.setattr(explore_sources, "_settle", counting_settle)
    monkeypatch.setattr(composition_engine, "_settle", counting_settle)

    source = CompositionSource(depths=(2,))
    source.build(0)

    assert calls == 1


def test_masked_diverse_source_runs_structural_audit_and_moves_meta():
    source = MaskedCompositionDiverseSource()
    built = source.build(0)

    assert built.source == "masked_composition_diverse"
    assert built.quad["candidate"] is True
    assert built.quad["verified"] is False
    assert built.meta["structural_audit"] == "passed"
    assert built.meta["op_sequence"]
    assert "_meta" not in built.quad


def test_masked_diverse_source_fails_closed_on_structural_audit(monkeypatch):
    monkeypatch.setattr(
        explore_sources,
        "validate_masked_composition_sample",
        lambda raw: (False, "bad"),
    )

    with pytest.raises(ValueError, match="bad"):
        MaskedCompositionDiverseSource().build(0)


def test_legacy_source_builds_background_candidate():
    source = LegacyFamilySource()
    built = source.build(0)

    assert built.source == "legacy_all_families"
    assert built.quad["candidate"] is True
    assert built.quad["verified"] is False
    assert "topic" in built.quad


def test_legacy_source_records_stable_family_local_and_complexity(monkeypatch):
    calls = []

    def fake_build_candidate(local_index, family_index, complexity):
        calls.append((local_index, family_index, complexity))
        return {"topic": "fake legacy"}

    monkeypatch.setattr(explore_sources, "ALL_FAMILIES", ("a", "b", "c"))
    monkeypatch.setattr(explore_sources, "build_candidate", fake_build_candidate)

    built = LegacyFamilySource().build(5)

    assert calls == [(1, 2, 1)]
    assert built.meta["family_index"] == 2
    assert built.meta["local_index"] == 1
    assert built.meta["complexity"] == 1
