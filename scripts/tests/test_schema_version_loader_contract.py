"""I-8 BINDING PIN — dataset-level schema_version + loader contract.

Per iter-3 axis-C spec.md §4 I-8 (c-strict T22:54Z): dataset-level
schema_version stamp; loaders ASSERT they understand the version;
LOUD-REJECT unknown-NEWER. Cheap forward-compat insurance — the 3rd
additive field (difficulty after spec_evidence + TestEntry.code) finally
justifies it.

Test coverage:
  - Legacy bare-array shape (iter-1/iter-2 corpora) → accepted as v0/v1
  - Versioned dict with schema_version <= EXPECTED → samples returned
  - Versioned dict with schema_version > EXPECTED → LOUD-REJECT raises
  - Malformed shapes (non-list, non-dict, missing samples key) → raise
  - write_dataset_atomic produces versioned dict with EXPECTED stamp
  - round-trip: write then load produces same samples
  - EXPECTED_SCHEMA_VERSION constant is 2 (iter-3 axis-C)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

# Wire strict_c_pipeline so admit_output_candidates imports work
_STRICT_C_ROOT = os.path.join(os.path.dirname(_SCRIPTS), "strict_c_pipeline")
if _STRICT_C_ROOT not in sys.path:
    sys.path.insert(0, _STRICT_C_ROOT)

from admit_output_candidates import (
    EXPECTED_SCHEMA_VERSION, load_dataset, write_dataset_atomic,
)


# --------------------------------------------------------------------------- #
# Constant value — iter-3 axis-C lands schema v2                              #
# --------------------------------------------------------------------------- #
def test_expected_schema_version_is_2():
    """iter-3 axis-C = v2; spec_evidence (iter-1) + TestEntry.code (iter-2)
    + difficulty (iter-3 axis-C) = 3 additive fields → schema v2 stamp."""
    assert EXPECTED_SCHEMA_VERSION == 2


# --------------------------------------------------------------------------- #
# Legacy bare-array shape (back-compat)                                       #
# --------------------------------------------------------------------------- #
def test_load_dataset_accepts_legacy_bare_array(tmp_path):
    """Pre-iter-3 corpora are bare JSON arrays; loader treats as schema v0/v1."""
    path = tmp_path / "legacy_dataset.json"
    legacy_samples = [
        {"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True},
        {"quadruplet": {"code": "int g(int x){return x*2;}"}, "verified": True},
    ]
    with path.open("w") as f:
        json.dump(legacy_samples, f)
    loaded = load_dataset(path)
    assert loaded == legacy_samples


def test_load_dataset_handles_empty_legacy_array(tmp_path):
    path = tmp_path / "empty_legacy.json"
    with path.open("w") as f:
        json.dump([], f)
    assert load_dataset(path) == []


# --------------------------------------------------------------------------- #
# Versioned dict shape                                                         #
# --------------------------------------------------------------------------- #
def test_load_dataset_accepts_versioned_v2(tmp_path):
    """v2 dataset: {schema_version: 2, samples: [...]} → returns samples list."""
    path = tmp_path / "v2_dataset.json"
    samples = [{"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True}]
    versioned = {"schema_version": 2, "samples": samples}
    with path.open("w") as f:
        json.dump(versioned, f)
    assert load_dataset(path) == samples


def test_load_dataset_accepts_versioned_v0_explicit(tmp_path):
    """Explicit v0 stamp (rather than missing) → still accepted."""
    path = tmp_path / "v0_dataset.json"
    samples = [{"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True}]
    with path.open("w") as f:
        json.dump({"schema_version": 0, "samples": samples}, f)
    assert load_dataset(path) == samples


def test_load_dataset_accepts_versioned_v1_explicit(tmp_path):
    """Explicit v1 stamp (iter-2 axis-B corpus) → still accepted (≤ EXPECTED)."""
    path = tmp_path / "v1_dataset.json"
    samples = [{"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True}]
    with path.open("w") as f:
        json.dump({"schema_version": 1, "samples": samples}, f)
    assert load_dataset(path) == samples


# --------------------------------------------------------------------------- #
# LOUD-REJECT contract for unknown-NEWER                                       #
# --------------------------------------------------------------------------- #
def test_load_dataset_loud_rejects_unknown_newer_schema(tmp_path):
    """Per I-8 (c-strict T22:54Z): unknown-newer schema MUST loud-reject;
    silent mis-read of future-schema fields would corrupt training-data
    integrity. v3 (iter-4 future) on a v2-aware loader → raise.

    Post-migration regex matches the SSOT's error message
    ("schema_version=N is NEWER than this loader"); previously matched
    agent's pre-migration message ("LOUD-REJECT...NEWER")."""
    path = tmp_path / "v3_future_dataset.json"
    with path.open("w") as f:
        json.dump({"schema_version": 3, "samples": [{"quadruplet": {}}]}, f)
    with pytest.raises(ValueError, match="schema_version=3.*NEWER"):
        load_dataset(path)


def test_load_dataset_loud_rejects_very_far_future_schema(tmp_path):
    """Same shape for v99 (defensive against absurd future bumps)."""
    path = tmp_path / "v99_dataset.json"
    with path.open("w") as f:
        json.dump({"schema_version": 99, "samples": []}, f)
    with pytest.raises(ValueError, match="schema_version=99.*NEWER"):
        load_dataset(path)


# --------------------------------------------------------------------------- #
# Malformed-shape rejection                                                    #
# --------------------------------------------------------------------------- #
def test_load_dataset_raises_on_dict_without_samples_key(tmp_path):
    """A dict that has schema_version but no samples key is malformed.
    Post-migration matches SSOT's wording (`expected a JSON array (legacy)
    or a {schema_version, samples} dict`)."""
    path = tmp_path / "malformed.json"
    with path.open("w") as f:
        json.dump({"schema_version": 2, "not_samples": []}, f)
    with pytest.raises(ValueError, match="expected a JSON array.*or a .*dict"):
        load_dataset(path)


def test_load_dataset_raises_on_top_level_string(tmp_path):
    """A string at top-level isn't a dataset shape we recognize."""
    path = tmp_path / "string.json"
    with path.open("w") as f:
        json.dump("just a string", f)
    with pytest.raises(ValueError, match="expected a JSON array.*or a .*dict"):
        load_dataset(path)


def test_load_dataset_raises_on_negative_version(tmp_path):
    """schema_version must be non-negative."""
    path = tmp_path / "negative.json"
    with path.open("w") as f:
        json.dump({"schema_version": -1, "samples": []}, f)
    with pytest.raises(ValueError, match="non-negative int"):
        load_dataset(path)


def test_load_dataset_raises_on_string_version(tmp_path):
    """schema_version must be an int, not a string."""
    path = tmp_path / "str_version.json"
    with path.open("w") as f:
        json.dump({"schema_version": "2", "samples": []}, f)
    with pytest.raises(ValueError, match="non-negative int"):
        load_dataset(path)


def test_load_dataset_returns_empty_for_missing_file(tmp_path):
    """Missing file = empty corpus (existing convention; unchanged by I-8)."""
    path = tmp_path / "does_not_exist.json"
    assert load_dataset(path) == []


# --------------------------------------------------------------------------- #
# write_dataset_atomic — produces versioned shape                              #
# --------------------------------------------------------------------------- #
def test_write_dataset_atomic_produces_versioned_dict(tmp_path):
    """Per I-8: writes the {schema_version: 2, samples: [...]} dict shape."""
    path = tmp_path / "out.json"
    samples = [{"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True}]
    write_dataset_atomic(path, samples)
    with path.open() as f:
        raw = json.load(f)
    assert isinstance(raw, dict)
    assert raw["schema_version"] == EXPECTED_SCHEMA_VERSION
    assert raw["samples"] == samples


def test_write_dataset_atomic_handles_empty_samples(tmp_path):
    """Empty corpus still gets the version stamp."""
    path = tmp_path / "empty_out.json"
    write_dataset_atomic(path, [])
    with path.open() as f:
        raw = json.load(f)
    assert raw == {"schema_version": EXPECTED_SCHEMA_VERSION, "samples": []}


# --------------------------------------------------------------------------- #
# Round-trip: write then load returns same samples                            #
# --------------------------------------------------------------------------- #
def test_write_then_load_roundtrip(tmp_path):
    """End-to-end: write versioned dataset, load it, recover same samples."""
    path = tmp_path / "roundtrip.json"
    samples = [
        {"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True,
         "difficulty": {"scalar": 0.42, "signals": {}, "confidence": 0.8}},
        {"quadruplet": {"code": "int g(int y){return y*2;}"}, "verified": True,
         "difficulty": {"scalar": 0.3, "signals": {}, "confidence": 0.9}},
    ]
    write_dataset_atomic(path, samples)
    loaded = load_dataset(path)
    assert loaded == samples


def test_write_then_load_preserves_difficulty_field(tmp_path):
    """Specifically: the schema_version wrapper doesn't strip difficulty."""
    path = tmp_path / "with_difficulty.json"
    samples = [{
        "quadruplet": {"code": "int f(int x){return x;}"},
        "verified": True,
        "difficulty": {
            "scalar": 0.42,
            "signals": {
                "discrimination_conclusiveness": 0.6,
                "misra_rule_count": 0.3,
                "signature_complexity": 0.2,
                "composition_depth": 0.0,
            },
            "confidence": 0.85,
        },
    }]
    write_dataset_atomic(path, samples)
    loaded = load_dataset(path)
    assert loaded[0]["difficulty"]["scalar"] == 0.42
    assert loaded[0]["difficulty"]["confidence"] == 0.85
    assert loaded[0]["difficulty"]["signals"]["discrimination_conclusiveness"] == 0.6


# --------------------------------------------------------------------------- #
# Cross-version: legacy READS still work after v2 write conversion             #
# --------------------------------------------------------------------------- #
def test_loader_back_compat_for_iter1_iter2_corpora(tmp_path):
    """Per c-strict's framing: 'covers existing corpora.' A pre-iter-3 corpus
    written as a bare array should still load correctly via the v2-aware
    loader; the loader treats missing-version as v0/v1 fallback."""
    path = tmp_path / "pre_iter3_corpus.json"
    legacy_samples = [
        {"quadruplet": {"code": "int f(int x){return x;}"}, "verified": True,
         "verification": {"success": True, "spec_evidence": {"verdict": "ok"}}},
    ]
    with path.open("w") as f:
        json.dump(legacy_samples, f)
    # Loader should accept without raising; treat as legacy
    loaded = load_dataset(path)
    assert loaded == legacy_samples
