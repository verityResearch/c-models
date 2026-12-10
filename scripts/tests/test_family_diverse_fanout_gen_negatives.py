"""Phase 4 diverse-few fan-out tests per c-models lead T18:00Z cadence:
"~3-4 families of DIFFERENT shapes (you've got clamp + affine; add an
array-returning + a conditional/branchy one)."

Coverage:
  - family_arr_search: index-search shape with `-1` sentinel return (branchy)
  - family_sign_or_abs: sign-classification + multi-branch (conditional)

Each adoption ships with an empirical pin: when GCC is available, every family
known to emit at HEAD must retain at least one real negative across the sweep.
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available


# --------------------------------------------------------------------------- #
# family_arr_search (branchy: returns index or -1 sentinel)                    #
# --------------------------------------------------------------------------- #
def test_family_arr_search_gen_negatives_attribute_attached():
    import family_arr_search
    assert callable(getattr(family_arr_search.family_arr_search, "gen_negatives", None))


def test_family_arr_search_gen_negatives_with_mocked_gates_emits(monkeypatch):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    import family_arr_search
    entries = family_arr_search.family_arr_search.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
        assert e["verified_admitted"] is False


def test_family_arr_search_post_entry_scope_emits_real_negatives():
    """Empirical pin per feedback_empirical_pin_per_adoption: at least one
    (mode, complexity) emits, OR pytest.skip with full telemetry. Never silent.

    Note: arr_search has branchy structure with `-1` sentinel return + early-
    returns inside loops. Off_by_one on entry returns may produce non-uniform
    output (sentinel vs index returns shifted differently). The full sweep is
    empirically pinned to retain at least one real emission."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_arr_search
    all_telemetry = []
    all_entries = []
    for complexity in [0, 1, 2, 3]:
        telemetry = GenTelemetry()
        entries = family_arr_search.family_arr_search.gen_negatives(
            idx=0, complexity=complexity, telemetry=telemetry,
        )
        all_telemetry.append((complexity, telemetry))
        all_entries.extend(entries)
        if telemetry.emitted_by_mode:
            break
    total_emits = sum(sum(t.emitted_by_mode.values()) for _, t in all_telemetry)
    if total_emits == 0:
        skip_summary = "\n".join(
            f"  complexity={c}: {t.summary()}" for c, t in all_telemetry
        )
        pytest.fail(
            "family_arr_search regressed to zero real negative emissions "
            f"across complexities 0..3.\n{skip_summary}"
        )
    for e in all_entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None


# --------------------------------------------------------------------------- #
# family_sign_or_abs (conditional: sign branching)                             #
# --------------------------------------------------------------------------- #
def test_family_sign_or_abs_gen_negatives_attribute_attached():
    import family_sign_or_abs
    assert callable(getattr(family_sign_or_abs.family_sign_or_abs, "gen_negatives", None))


def test_family_sign_or_abs_gen_negatives_with_mocked_gates_emits(monkeypatch):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    import family_sign_or_abs
    entries = family_sign_or_abs.family_sign_or_abs.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
        assert e["verified_admitted"] is False


def test_family_sign_or_abs_post_entry_scope_emits_real_negatives():
    """Empirical pin: sign-classification + multi-branch shape; off_by_one on
    entry's `sign_sum * 100 + thresh` formula should emit reliably; WRONG_OP
    swap may emit or LOUD-skip per check-(2)."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_sign_or_abs
    all_telemetry = []
    all_entries = []
    for complexity in [0, 1, 2, 3]:
        telemetry = GenTelemetry()
        entries = family_sign_or_abs.family_sign_or_abs.gen_negatives(
            idx=0, complexity=complexity, telemetry=telemetry,
        )
        all_telemetry.append((complexity, telemetry))
        all_entries.extend(entries)
        if telemetry.emitted_by_mode:
            break
    total_emits = sum(sum(t.emitted_by_mode.values()) for _, t in all_telemetry)
    if total_emits == 0:
        skip_summary = "\n".join(
            f"  complexity={c}: {t.summary()}" for c, t in all_telemetry
        )
        pytest.fail(
            "family_sign_or_abs regressed to zero real negative emissions "
            f"across complexities 0..3.\n{skip_summary}"
        )
    for e in all_entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
