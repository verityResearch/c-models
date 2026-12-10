"""Phase 4 fan-out test: family_affine.gen_negatives via shared mutation_library.

Per c-models lead's iter-2 cadence Q4 binding + entry-function-scope concession:
each new family adoption requires a real-integration test exercising the chain
on that family's actual code (per agent's empirical-pin discipline emerging from
the family_clamp exercise). This test mirrors the family_clamp real-integration
shape for family_affine.
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available


def test_family_affine_gen_negatives_attribute_attached():
    import family_affine
    assert callable(getattr(family_affine.family_affine, "gen_negatives", None))


def test_family_affine_gen_negatives_with_mocked_gates_emits_entries(monkeypatch):
    """Family-side wiring: mocked check-(2)+check-(3) pass → produces negatives
    with code field via shared mutation lib. Tests applicability declaration +
    context threading, not the real gates."""
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    import family_affine
    entries = family_affine.family_affine.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["spec_failure_mode"] in {"off_by_one", "wrong_arithmetic_op"}
        assert e["code"] is not None
        assert e["verified_admitted"] is False


def test_family_affine_gen_negatives_real_gates_integration():
    """INTEGRATION TEST (slow; needs gcc + admit_c_quad). Validates the entry-
    function-scope fix works for family_affine end-to-end. Lenient: either
    real-emit OR LOUD-skip with named reason; silent-zero is forbidden."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_affine
    telemetry = GenTelemetry()
    entries = family_affine.family_affine.gen_negatives(
        idx=0, complexity=0, telemetry=telemetry,
    )
    if not entries:
        assert len(telemetry.skipped_by_mode_and_reason) > 0, \
            "no entries AND no telemetry skips = silent failure (forbidden)"
    else:
        for e in entries:
            assert e["polarity"] == "negative"
            assert e["spec_failure_mode"] in {"off_by_one", "wrong_arithmetic_op"}
            assert e["code"] is not None
            assert e["verified_admitted"] is False


def test_family_affine_gen_negatives_post_entry_scope_emits_real_negatives():
    """Empirical pin: after entry-function-scope fix, family_affine should
    produce real negatives via at least one of the implemented modes (off_by_one
    or wrong_arithmetic_op). Zero emissions are a regression because this
    family is empirically known to emit under the real gates."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_affine
    # Try idx=0 across all complexity tiers; at least ONE (mode, complexity)
    # combination must emit; zero is a hard empirical-pin failure.
    all_telemetry = []
    all_entries = []
    for complexity in [0, 1, 2, 3]:
        telemetry = GenTelemetry()
        entries = family_affine.family_affine.gen_negatives(
            idx=0, complexity=complexity, telemetry=telemetry,
        )
        all_telemetry.append((complexity, telemetry))
        all_entries.extend(entries)
    total_emits = sum(sum(t.emitted_by_mode.values()) for _, t in all_telemetry)
    if total_emits == 0:
        skip_summary = "\n".join(
            f"  complexity={c}: {t.summary()}" for c, t in all_telemetry
        )
        pytest.fail(
            "family_affine regressed to zero real negative emissions across "
            f"complexities 0..3. Skip reasons:\n{skip_summary}"
        )
    # At least one emit; validate shape
    assert len(all_entries) > 0
    for e in all_entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
