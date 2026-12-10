"""Tests for family_clamp's axis-A multi-test adoption (gen_clamp_tests).

The load-bearing assertion sp's binding parity-check guards (62c6c40):
the gen_clamp_tests oracle (_oracle_clamp in the family file) and the family's
own per-tier ref() oracles MUST produce the same int for the same (seed,
complexity). The duplication is intentional (per the comment in family_clamp:
the 400-LOC refactor cost is not worth it for one family); these tests are
the drift-detector that backstops sp's family-vet-time parity-check.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "topic_families"))

import pytest

from family_clamp import family_clamp, gen_clamp_tests
from sample_test_entry import TestEntry


# Re-extract expected values from the family's own testbench string; if these
# match what gen_clamp_tests's _oracle_clamp produces for the same seeds, the
# duplicated oracle is in sync with the family-internal one.


import re


_ASSERT_RE = re.compile(r"assert\(f_\d+\((-?\d+)\)\s*==\s*(-?\d+)\);")


def _extract_seed_expected_pairs(quad):
    """Pull (seed, expected) pairs from the family's own testbench asserts."""
    return [(int(s), int(e)) for s, e in _ASSERT_RE.findall(quad["testbench"])]


# ---- gen_clamp_tests basic contract ----


def test_gen_clamp_tests_returns_five_entries():
    """Spec-derived seed picks: 5 boundaries (0 / lo / hi / mod-1 / mod)."""
    tests = gen_clamp_tests(idx=0)
    assert len(tests) == 5


def test_gen_clamp_tests_entries_are_TestEntry():
    tests = gen_clamp_tests(idx=0)
    for t in tests:
        assert isinstance(t, TestEntry)
        assert t.polarity == "positive"
        assert t.spec_failure_mode is None
        assert "boundary:" in t.discriminates_because


def test_gen_clamp_tests_seed_wraparound_invariant():
    """seed=mod and seed=0 should produce the SAME expected (modular-map
    invariance) — a sanity check that the oracle handles wraparound right."""
    tests = gen_clamp_tests(idx=7, complexity=0)
    by_seed = {t.input: t.expected for t in tests}
    # The 5th testpoint is seed=mod; the 1st is seed=0; they must match.
    n, mul, add, mod, lo, hi, bias = (5+7%4, 1+7%7, 7%11, 40+7%30, 7%13, (7%13)+8+7%17, 1+7%5)
    assert by_seed[0] == by_seed[mod], (
        "modular-map invariance broken: seed=0 and seed=mod should produce "
        "the same f_idx(seed) result, but they didn't"
    )


# ---- Parity with the family's own per-tier oracle (the drift-detector) ----


@pytest.mark.parametrize("idx", [0, 1, 7, 42, 99])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_gen_tests_oracle_matches_family_testbench(idx, complexity):
    """For each (idx, complexity) the family BUILDS, gen_clamp_tests's oracle
    must agree with the family's own per-tier ref() on the SHARED seeds the
    family's testbench uses. If this drifts, sp's parity-check would catch it
    at family-vet time; THIS test catches it earlier, at unit-test time."""
    quad = family_clamp(idx, complexity)
    family_pairs = _extract_seed_expected_pairs(quad)
    # Run gen_clamp_tests's oracle on the SAME seeds the family's testbench uses
    # (these are the family's static seeds [3, 17, 42, 8]). Need to call the
    # oracle directly because gen_clamp_tests's spec-derived picks DON'T include
    # those seeds (intentional — testpoints are spec-derived, not teacher-shared).
    from family_clamp import _oracle_clamp, _params_for_idx
    n, mul, add, mod, lo, hi, bias = _params_for_idx(idx)
    for seed, expected_from_family in family_pairs:
        oracle_expected = _oracle_clamp(seed, complexity, n, mul, add, mod, lo, hi, bias)
        assert oracle_expected == expected_from_family, (
            f"oracle drift at idx={idx} complexity={complexity} seed={seed}: "
            f"_oracle_clamp={oracle_expected}, family ref()={expected_from_family}. "
            f"sp's parity-check (62c6c40) would catch this at family-vet time; "
            f"this unit test catches it earlier."
        )


# ---- Attachment to the family callable (dispatcher pickup) ----


def test_gen_tests_attached_to_family_callable():
    """The adoption pattern (spec.md §5.1): family_clamp.gen_tests is the
    callable attribute the generate_candidates dispatcher discovers via
    getattr(family, 'gen_tests', None). Without this, the dispatcher would
    fall back to single-test admit for this family."""
    assert hasattr(family_clamp, "gen_tests")
    assert callable(family_clamp.gen_tests)
    assert family_clamp.gen_tests is gen_clamp_tests


# ---- E2E through the dispatcher ----


def test_dispatcher_attaches_tests_field_for_family_clamp():
    """End-to-end smoke: build a candidate via generate_candidates.build_candidate
    routed to family_clamp; the tests field should be populated."""
    import generate_candidates as gc
    # Find family_clamp's index in ALL_FAMILIES (post-load):
    fam_idx = None
    for i, fam in enumerate(gc.FAMILIES):
        if getattr(fam, "__name__", None) == "family_clamp":
            fam_idx = i
            break
    assert fam_idx is not None, "family_clamp not in ALL_FAMILIES registry"

    # Reset dispatcher caches so the test sees the attached gen_tests:
    gc._HAS_GEN_TESTS.clear()
    gc._GEN_TESTS_ACCEPTS_CX.clear()

    candidate = gc.build_candidate(index=0, family_index=fam_idx, complexity=0)
    assert "tests" in candidate, "dispatcher did not attach tests field"
    assert len(candidate["tests"]) == 5
    # First spec-derived testpoint should be seed=0:
    assert candidate["tests"][0]["input"] == 0
    assert candidate["tests"][0]["polarity"] == "positive"


# ---- Sp's parity-check end-to-end ----


def test_parity_check_passes_for_family_clamp_idx_0():
    """sp's binding rule-9 (b) parity-check on real family_clamp (idx=0,
    complexity=0). This is what would gate the family for production-use."""
    from unittest.mock import patch
    from verify_testpoint_generators import verify_family_testpoint_generator
    from family_clamp import _oracle_clamp, _params_for_idx

    def oracle(seed):
        n, mul, add, mod, lo, hi, bias = _params_for_idx(0)
        return _oracle_clamp(seed, 0, n, mul, add, mod, lo, hi, bias)

    def build_for_vet(idx_):
        # Build the actual family quad (we'll mock the C run instead of compiling)
        return family_clamp(0, complexity=0)

    # Mock the C compile/run path so this test doesn't depend on gcc availability.
    # Real-GCC end-to-end vet runs via verify_testpoint_generators main() in CI.
    with patch("verify_testpoint_generators._run_c_with_input",
               side_effect=lambda src, fn, inp: oracle(inp)):
        result = verify_family_testpoint_generator(
            family_name="family_clamp",
            oracle=oracle,
            build_quad=build_for_vet,
            gen_tests=lambda idx_: gen_clamp_tests(0, complexity=0),
            idx_range=[0],
        )
    assert result.passed, (
        f"family_clamp failed parity-check: {result.failures}. "
        f"Either the duplicated _oracle_clamp drifted from the family's per-tier "
        f"ref() OR the spec-derived seed picks produced an unsound testpoint."
    )
    assert result.samples == 5  # 5 spec-derived testpoints all checked
