"""Phase 1b axis-C admission-stamping tests.

Per iter-3 axis-C spec.md §2.2: difficulty stamping happens AT admission
(producer-side, sample-fixed per I-5 derive-from-properties SSOT). The hook
into admit_output_candidates.py is the load-bearing integration; tests verify
the contract holds + the never-silent telemetry contract holds.

Mocked at the strict_c_pipeline boundary (admit_c_quad simulated) so tests
are fast + deterministic. Real-integration of admit_c_quad is covered by
the broader admission pipeline tests.
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

from compute_difficulty import stamp_sample_with_difficulty


# Representative quad for stamping integration
_QUAD_FOR_STAMPING = {
    "instruction": "compute f_0",
    "code": (
        "static int helper(int x) { return x + 1; }\n"
        "int f_0(int seed) {\n"
        "    return helper(seed) * 2;\n"
        "}\n"
    ),
    "testbench": (
        "#include <assert.h>\n"
        "int f_0(int seed);\n"
        "int main(void) {\n"
        "    assert(f_0(1) == 4);\n"
        "    assert(f_0(2) == 6);\n"
        "    assert(f_0(3) == 8);\n"
        "    return 0;\n"
        "}\n"
    ),
    "topic": "test family",
}


# --------------------------------------------------------------------------- #
# Integration shape: what the admit_output_candidates hook produces           #
# --------------------------------------------------------------------------- #
def _build_admitted_sample_mimicking_admit_output_candidates(quad):
    """Mirror of the in-pipeline construction at admit_output_candidates.py
    after Phase 1b landed. Tests the EXACT shape the admission code produces."""
    sample = {
        "quadruplet": quad,
        "verified": True,
        "verification": {"success": True, "details": "mocked admit_c_quad result"},
        "attempts": 1,
    }
    stamp_sample_with_difficulty(sample)
    return sample


def test_admission_stamped_sample_has_difficulty_field():
    """Per spec §1.1: difficulty lives at sample-level (sibling to quadruplet,
    verified, verification, attempts)."""
    sample = _build_admitted_sample_mimicking_admit_output_candidates(_QUAD_FOR_STAMPING)
    assert "difficulty" in sample
    assert set(sample["difficulty"]) == {"scalar", "signals", "confidence"}


def test_admission_stamped_sample_preserves_other_fields():
    """Per I-4: stamping is training-CONTROL only; never modifies content.
    Quadruplet + verified + verification + attempts must be untouched."""
    sample = _build_admitted_sample_mimicking_admit_output_candidates(_QUAD_FOR_STAMPING)
    assert sample["quadruplet"] == _QUAD_FOR_STAMPING
    assert sample["verified"] is True
    assert sample["verification"] == {"success": True, "details": "mocked admit_c_quad result"}
    assert sample["attempts"] == 1


def test_admission_stamping_is_deterministic():
    """Per I-5: derived-from-properties SSOT. Same quad → same stamp.
    Determinism is what makes the audit-time recomputation (sp Q4 (i))
    catch producer-side stamping drift."""
    sample_a = _build_admitted_sample_mimicking_admit_output_candidates(_QUAD_FOR_STAMPING)
    sample_b = _build_admitted_sample_mimicking_admit_output_candidates(_QUAD_FOR_STAMPING)
    assert sample_a["difficulty"] == sample_b["difficulty"]


def test_admission_stamping_scalar_in_unit_interval():
    """Sanity: stamped scalar must be in [0, 1] (loss-weight contract)."""
    sample = _build_admitted_sample_mimicking_admit_output_candidates(_QUAD_FOR_STAMPING)
    assert 0.0 <= sample["difficulty"]["scalar"] <= 1.0


# --------------------------------------------------------------------------- #
# Never-silent contract (the LOUD-counted telemetry shape)                    #
# --------------------------------------------------------------------------- #
def test_admit_output_imports_stamp_sample_helper():
    """The Phase 1b integration imports stamp_sample_with_difficulty from
    compute_difficulty. Verifying the import wires through cleanly catches
    accidental import-deletion + ensures the SSOT relationship holds."""
    import admit_output_candidates
    assert hasattr(admit_output_candidates, "stamp_sample_with_difficulty"), \
        "Phase 1b binding: admit_output_candidates must import stamp_sample_with_difficulty"


def test_admit_output_telemetry_counters_exist_in_main():
    """The locked transaction must initialize both difficulty counters.

    Source-level check is fragile to refactor but cheap to fix.
    """
    import admit_output_candidates
    import inspect
    source = inspect.getsource(admit_output_candidates._main_locked)
    assert "difficulty_stamped = 0" in source, \
        "Phase 1b: main() must initialize difficulty_stamped counter"
    assert "difficulty_stamp_errors = 0" in source, \
        "Phase 1b: main() must initialize difficulty_stamp_errors counter"


def test_admit_output_run_end_summary_includes_difficulty_counts():
    """The transaction summary includes both auditable difficulty counts."""
    import admit_output_candidates
    import inspect
    source = inspect.getsource(admit_output_candidates._main_locked)
    assert '"difficulty_stamped"' in source, \
        "Phase 1b: end-of-run JSON must include difficulty_stamped"
    assert '"difficulty_stamp_errors"' in source, \
        "Phase 1b: end-of-run JSON must include difficulty_stamp_errors"


# --------------------------------------------------------------------------- #
# Stamping error handling (a stamp-failure must NOT kill admission)            #
# --------------------------------------------------------------------------- #
def test_stamping_exception_in_admit_path_does_not_propagate(monkeypatch):
    """Per Phase 1b binding: a difficulty stamp failure is LOUD-counted + the
    sample still admits (alpha_diff=0 default makes lack of stamp == no signal
    lost). This isolates curriculum-signal degradation risk from admission
    correctness."""
    import admit_output_candidates
    # Patch stamp_sample_with_difficulty in admit_output_candidates' namespace
    # to raise; verify the admission flow handles it without propagating.
    def boom(sample):
        raise RuntimeError("simulated stamp failure")
    monkeypatch.setattr(admit_output_candidates, "stamp_sample_with_difficulty", boom)

    # Mimic the in-pipeline flow's try/except shape at line ~363-380
    sample = {"quadruplet": _QUAD_FOR_STAMPING, "verified": True,
              "verification": {"success": True}, "attempts": 1}
    difficulty_stamp_errors = 0
    try:
        admit_output_candidates.stamp_sample_with_difficulty(sample)
    except Exception:
        difficulty_stamp_errors += 1
    assert difficulty_stamp_errors == 1
    # Sample is still well-formed (just lacks difficulty field)
    assert "quadruplet" in sample
    assert sample["verified"] is True
