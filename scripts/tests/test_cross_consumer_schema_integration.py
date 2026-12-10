"""Cross-consumer integration tests for I-8 schema_version contract — covers
the gap that my Phase 1d shipping audit missed.

Per codex F2 HIGH escalation: my Phase 1d (ec7f49f) shape-flipped
admit_output_candidates' on-disk format to {schema_version, samples} WITHOUT
auditing downstream consumers. Result: scripts/merge_verified_samples.py
raised "does not contain a JSON array" on v2 inputs; strict_c_pipeline +
english_meaning_pipeline writers still produced bare arrays. The Phase 1d
commit had 18 contract pins for the WRITE+LOAD on the file I touched + ZERO
tests for "all consumers of the dataset format accept v2."

This test file closes that gap with MATRIX coverage: every dataset-touching
producer/consumer can read/write across schema versions without breaking the
chain. Catches the regression that my Phase 1d shipping audit missed.

Producer→consumer matrix:
  - admit_output_candidates (writer) → merge_verified_samples (reader)
  - strict_c_pipeline (writer) → merge_verified_samples (reader)
  - strict_c_pipeline (writer) → admit_output_candidates (reader)
  - english_meaning_pipeline (writer) → admit_output_candidates (reader)
  - SSOT (writer) → any consumer (reader)
"""
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

_STRICT_C_ROOT = os.path.join(os.path.dirname(_SCRIPTS), "strict_c_pipeline")
if _STRICT_C_ROOT not in sys.path:
    sys.path.insert(0, _STRICT_C_ROOT)

from verified_dataset_io import (
    EXPECTED_SCHEMA_VERSION, load_verified_dataset, write_verified_dataset_atomic,
    unwrap_verified_payload,
)

# Re-imports from the migrated wrappers; ensures they delegate to the SSOT
from admit_output_candidates import (
    load_dataset as admit_load, write_dataset_atomic as admit_write,
)
from merge_verified_samples import (
    load_dataset as merge_load, write_dataset_atomic as merge_write,
)


_SAMPLE_WITH_DIFFICULTY = {
    "quadruplet": {"instruction": "f", "code": "int f(int x){return x;}",
                    "testbench": "assert(f(1)==1);"},
    "verified": True,
    "verification": {"success": True},
    "difficulty": {"scalar": 0.42, "signals": {}, "confidence": 0.8},
}

_SAMPLE_LEGACY = {
    "quadruplet": {"instruction": "g", "code": "int g(int y){return y*2;}",
                    "testbench": "assert(g(1)==2);"},
    "verified": True,
}


# --------------------------------------------------------------------------- #
# Producer→consumer: admit_output_candidates → merge_verified_samples         #
# THIS is the codex F2 HIGH break path (was: v2 admit output → merge raises)  #
# --------------------------------------------------------------------------- #
def test_admit_write_then_merge_read_v2_roundtrip(tmp_path):
    """The codex F2 escalation case: admit_output_candidates writes v2 via the
    SSOT; merge_verified_samples reads it back as a list. Pre-migration this
    failed with "does not contain a JSON array"; post-migration it works."""
    path = tmp_path / "admit_output.json"
    admit_write(path, [_SAMPLE_WITH_DIFFICULTY, _SAMPLE_LEGACY])
    # Read back via merge's load (now delegates to SSOT load_verified_dataset)
    samples = merge_load(path)
    assert samples == [_SAMPLE_WITH_DIFFICULTY, _SAMPLE_LEGACY]


def test_admit_write_preserves_difficulty_field_for_merge(tmp_path):
    """The whole point of axis-C: difficulty stamps survive the producer→
    consumer chain. If the schema wrapper accidentally stripped difficulty,
    the curriculum signal would be lost. Pin both writer and reader."""
    path = tmp_path / "admit_with_difficulty.json"
    admit_write(path, [_SAMPLE_WITH_DIFFICULTY])
    samples = merge_load(path)
    assert samples[0]["difficulty"]["scalar"] == 0.42
    assert samples[0]["difficulty"]["confidence"] == 0.8


# --------------------------------------------------------------------------- #
# Producer→consumer: merge_verified_samples → admit_output_candidates         #
# --------------------------------------------------------------------------- #
def test_merge_write_then_admit_read_v2_roundtrip(tmp_path):
    """Merge writes back a merged dataset; admit can ingest it for incremental
    admission. Cross-direction of the same SSOT contract."""
    path = tmp_path / "merge_output.json"
    merge_write(path, [_SAMPLE_WITH_DIFFICULTY])
    samples = admit_load(path)
    assert samples == [_SAMPLE_WITH_DIFFICULTY]


# --------------------------------------------------------------------------- #
# Legacy compatibility: bare-array inputs from iter-1/iter-2 corpora           #
# --------------------------------------------------------------------------- #
def test_admit_load_accepts_legacy_bare_array_from_iter1_iter2(tmp_path):
    """Pre-iter-3 corpora are bare arrays. Production data continuity requires
    these still load via the SSOT's load_verified_dataset back-compat path."""
    path = tmp_path / "legacy_iter1_iter2.json"
    with path.open("w") as f:
        json.dump([_SAMPLE_LEGACY, _SAMPLE_LEGACY], f)
    samples = admit_load(path)
    assert samples == [_SAMPLE_LEGACY, _SAMPLE_LEGACY]


def test_merge_load_accepts_legacy_bare_array_from_iter1_iter2(tmp_path):
    """Same back-compat path through merge's wrapper."""
    path = tmp_path / "legacy_for_merge.json"
    with path.open("w") as f:
        json.dump([_SAMPLE_LEGACY], f)
    samples = merge_load(path)
    assert samples == [_SAMPLE_LEGACY]


# --------------------------------------------------------------------------- #
# LOUD-REJECT contract still holds across migrated consumers                  #
# --------------------------------------------------------------------------- #
def test_admit_load_loud_rejects_unknown_newer_post_migration(tmp_path):
    """The migrated admit_load wrapper delegates to the SSOT; LOUD-REJECT
    for unknown-newer must still fire. Catches accidental wrapper bypassing
    of the contract."""
    path = tmp_path / "v3_future.json"
    with path.open("w") as f:
        json.dump({"schema_version": 3, "samples": []}, f)
    with pytest.raises(ValueError, match="schema_version=3.*NEWER"):
        admit_load(path)


def test_merge_load_loud_rejects_unknown_newer_post_migration(tmp_path):
    """Same for merge's wrapper. Pre-migration, merge had no version-check at
    all (just raised on non-list); post-migration it picks up LOUD-REJECT
    via the SSOT — strictly stronger, fail-loud on future schemas."""
    path = tmp_path / "v3_future_for_merge.json"
    with path.open("w") as f:
        json.dump({"schema_version": 3, "samples": []}, f)
    with pytest.raises(ValueError, match="schema_version=3.*NEWER"):
        merge_load(path)


def test_admit_load_strict_rejects_bool_schema_version_post_migration(tmp_path):
    """SSOT migration ALSO picks up the stricter bool-version rejection (codex
    flagged the divergence pre-migration; SSOT resolves stricter). My old
    Phase 1d code accepted `True` as int via `isinstance(v, int)` since
    bool subclasses int; SSOT rejects."""
    path = tmp_path / "bool_version.json"
    with path.open("w") as f:
        json.dump({"schema_version": True, "samples": []}, f)
    with pytest.raises(ValueError, match="non-negative int"):
        admit_load(path)


# --------------------------------------------------------------------------- #
# Wrapper-shape verification: migrated writers produce the v2 wrapper          #
# --------------------------------------------------------------------------- #
def test_admit_write_produces_v2_wrapper_post_migration(tmp_path):
    """Verify migrated admit_write produces the exact wrapper shape the SSOT
    contract specifies — covers the writer-side migration completeness."""
    path = tmp_path / "shape_check.json"
    admit_write(path, [_SAMPLE_LEGACY])
    with path.open() as f:
        raw = json.load(f)
    assert isinstance(raw, dict)
    assert raw["schema_version"] == EXPECTED_SCHEMA_VERSION
    assert raw["samples"] == [_SAMPLE_LEGACY]


def test_merge_write_produces_v2_wrapper_post_migration(tmp_path):
    """Same shape check for merge's writer wrapper."""
    path = tmp_path / "merge_shape_check.json"
    merge_write(path, [_SAMPLE_LEGACY])
    with path.open() as f:
        raw = json.load(f)
    assert isinstance(raw, dict)
    assert raw["schema_version"] == EXPECTED_SCHEMA_VERSION
    assert raw["samples"] == [_SAMPLE_LEGACY]


# --------------------------------------------------------------------------- #
# strict_c_pipeline + english_meaning_pipeline write-side                      #
# --------------------------------------------------------------------------- #
def test_strict_c_pipeline_main_uses_ssot_write():
    """The migrated strict_c_pipeline/main.py imports write_verified_dataset_
    atomic from the SSOT (codex F2 fix). Verify the import wires through."""
    import importlib.util
    main_path = os.path.join(_STRICT_C_ROOT, "main.py")
    # Source-level check that's robust to test environment (avoids running
    # main()'s side effects)
    with open(main_path) as f:
        source = f.read()
    assert "from verified_dataset_io import" in source, \
        "strict_c_pipeline/main.py must import from the SSOT post-migration"
    assert "write_verified_dataset_atomic" in source, \
        "strict_c_pipeline/main.py must use the SSOT writer"
    # The old bare json.dump pattern at line 56 must be retired
    assert "json.dump(samples, f, indent=2)" not in source, \
        "strict_c_pipeline/main.py still has the pre-migration json.dump pattern"


def test_english_meaning_pipeline_main_uses_ssot_write():
    """Same check for english_meaning_pipeline/main.py."""
    english_root = os.path.join(os.path.dirname(_SCRIPTS), "english_meaning_pipeline")
    main_path = os.path.join(english_root, "main.py")
    with open(main_path) as f:
        source = f.read()
    assert "from verified_dataset_io import" in source, \
        "english_meaning_pipeline/main.py must import from the SSOT post-migration"
    assert "write_verified_dataset_atomic" in source, \
        "english_meaning_pipeline/main.py must use the SSOT writer"
    # The old bare json.dump pattern must be retired
    assert "json.dump(verified_samples, f, indent=2)" not in source, \
        "english_meaning_pipeline/main.py still has the pre-migration json.dump"


def test_english_meaning_pipeline_main_uses_ssot_read():
    """Per codex F1 HIGH (T00:08Z): english main's load_existing_dataset must
    route through load_verified_dataset, NOT raw json.loads plus an in-memory
    unwrap.

    Pre-fix: load_existing_dataset returned `json.loads(content)` directly
    → a v2 wrapper written by THIS file's writer would be read back as a
    dict on the next run + verified_samples.extend(dict) would crash. The
    read-side migration missed by agent's initial Phase 1d follow-up commit;
    caught by codex's substrate-walk audit; fixed here."""
    english_root = os.path.join(os.path.dirname(_SCRIPTS), "english_meaning_pipeline")
    main_path = os.path.join(english_root, "main.py")
    with open(main_path) as f:
        source = f.read()
    assert "load_verified_dataset" in source, \
        "english_meaning_pipeline/main.py must import the SSOT loader"
    assert "return load_verified_dataset(" in source, \
        "english_meaning_pipeline/main.py must route existing corpora through " \
        "the byte-level SSOT parser"
    assert "unwrap_verified_payload(parsed" not in source


def test_english_meaning_pipeline_main_read_write_self_roundtrip(tmp_path):
    """Functional pin at the SSOT-helper layer: write_verified_dataset_atomic
    (what english main calls to WRITE) → load_verified_dataset (what english
    main's load_existing_dataset calls to READ) self-roundtrip on a
    v2 wrapper returns the same samples list.

    NOTE (per c-models lead T01:50Z): this is a HELPER-layer roundtrip pin,
    NOT a call-the-actual-english-loader behavior pin. The behavior-level
    test pins (3 of them) live at english_meaning_pipeline/tests/
    test_dataset_load.py because english main has heavy import deps (torch,
    APIs) that bog down scripts/tests/. The english test file calls
    load_existing_dataset() directly on v2 wrapper / unknown-newer / malformed
    inputs and asserts the v2-aware behavior + SystemExit fail-closed posture.

    Together: this test pins the SSOT-layer contract; the english-side tests
    pin the loader behavior. Both layers need coverage so a future regression
    in EITHER catches."""
    from verified_dataset_io import load_verified_dataset, write_verified_dataset_atomic
    path = tmp_path / "english_roundtrip.json"
    samples = [{"quadruplet": {"code": "test"}, "verified": True}]
    write_verified_dataset_atomic(str(path), samples)
    recovered = load_verified_dataset(path)
    assert recovered == samples, (
        "English read→write roundtrip failed: v2 wrapper not unwrapped correctly"
    )
