"""Tests for family_sum_n's axis-A multi-test adoption (first MULTI-ARG family).

This file does NOT extend the single-arg fan-out parametrized test module
(test_family_fanout_gen_tests.py) — that one's assert-regex parses single-arg
testbench format. Multi-arg families need a different parser shape; keeping
the multi-arg testing in its own module is cleaner.

Pins:
  - oracle-vs-family-testbench parity for the multi-arg testbench shape
  - gen_sum_n_tests returns 6 TestEntries with 3-int list inputs
  - end-to-end through admit_merge (multi-arg merge produces correct asserts)
  - dispatcher attaches tests to the candidate
"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "topic_families"))

import pytest

from sample_test_entry import TestEntry


# Multi-arg assert pattern: `assert(f_<idx>(a, b, c) == expected);`
_MULTI_ARG_ASSERT = re.compile(
    r"assert\(f_\d+\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*==\s*(-?\d+)\);"
)


def _extract_3arg_cases(quad):
    """Return list of ((a, b, c), expected) tuples from a multi-arg testbench."""
    return [
        ((int(a), int(b), int(c)), int(e))
        for a, b, c, e in _MULTI_ARG_ASSERT.findall(quad["testbench"])
    ]


def test_gen_sum_n_tests_attached():
    from family_sum_n import family_sum_n, gen_sum_n_tests
    assert hasattr(family_sum_n, "gen_tests")
    assert family_sum_n.gen_tests is gen_sum_n_tests


def test_gen_sum_n_tests_returns_six_TestEntries():
    from family_sum_n import gen_sum_n_tests
    tests = gen_sum_n_tests(idx=0, complexity=0)
    assert len(tests) == 6
    for t in tests:
        assert isinstance(t, TestEntry)
        assert t.polarity == "positive"


def test_gen_sum_n_tests_inputs_are_3int_lists():
    """B-extension: input is a list of 3 ints for a 3-arg signature."""
    from family_sum_n import gen_sum_n_tests
    tests = gen_sum_n_tests(idx=0, complexity=0)
    for t in tests:
        assert isinstance(t.input, list)
        assert len(t.input) == 3
        for x in t.input:
            assert isinstance(x, int) and not isinstance(x, bool)


@pytest.mark.parametrize("idx", [0, 1, 7, 42, 99])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_sum_n_oracle_parity(idx, complexity):
    """Drift detector: gen_sum_n_tests's oracle must agree with the family's
    own per-tier ref() on the family's static test cases."""
    from family_sum_n import (
        family_sum_n,
        _oracle_sum_n,
        _params_for_idx,
    )

    quad = family_sum_n(idx, complexity)
    family_pairs = _extract_3arg_cases(quad)

    mod, w0, w1, w2, add = _params_for_idx(idx)
    for (a, b, c), expected_from_family in family_pairs:
        oracle_expected = _oracle_sum_n(a, b, c, complexity, mod, w0, w1, w2, add)
        assert oracle_expected == expected_from_family, (
            f"oracle drift at idx={idx} complexity={complexity} "
            f"input=({a},{b},{c}): oracle={oracle_expected}, "
            f"family ref()={expected_from_family}"
        )


def test_admit_merge_e2e_for_sum_n():
    """E2E proof: family_sum_n's quad + gen_tests → admit_merge produces a
    well-formed merged testbench with `f_<idx>(a, b, c)` asserts. This is the
    multi-arg adoption end-to-end demonstration."""
    from family_sum_n import family_sum_n, gen_sum_n_tests
    from admit_merge import merge_tests_into_testbench, merged_assert_count

    quad = family_sum_n(0, complexity=0)
    tests = gen_sum_n_tests(0, complexity=0)
    merged = merge_tests_into_testbench(
        quad["testbench"],
        [t.to_dict() for t in tests],
    )
    # 6 new asserts added (the 6 spec-derived testpoints)
    assert merged_assert_count(quad["testbench"], merged) == 6
    # The merged testbench contains 3-arg call lines for each testpoint
    assert "f_0(0, 0, 0) ==" in merged
    assert "f_0(-1, -1, -1) ==" in merged


def test_dispatcher_routes_tests_field_for_sum_n():
    """End-to-end through generate_candidates.build_candidate."""
    import generate_candidates as gc
    fam_idx = None
    for i, fam in enumerate(gc.FAMILIES):
        if getattr(fam, "__name__", None) == "family_sum_n":
            fam_idx = i
            break
    assert fam_idx is not None, "family_sum_n not in ALL_FAMILIES registry"

    gc._HAS_GEN_TESTS.clear()
    gc._GEN_TESTS_ACCEPTS_CX.clear()

    candidate = gc.build_candidate(index=0, family_index=fam_idx, complexity=0)
    assert "tests" in candidate
    assert len(candidate["tests"]) == 6
    # Each test's input is a 3-element list (serialized via to_dict)
    for t in candidate["tests"]:
        assert isinstance(t["input"], list)
        assert len(t["input"]) == 3


# ---- family_median3 (second multi-arg adoption) ----


def test_gen_median3_tests_attached():
    from family_median3 import family_median3, gen_median3_tests
    assert hasattr(family_median3, "gen_tests")
    assert family_median3.gen_tests is gen_median3_tests


def test_gen_median3_returns_6_three_int_TestEntries():
    from family_median3 import gen_median3_tests
    tests = gen_median3_tests(idx=0, complexity=0)
    assert len(tests) == 6
    for t in tests:
        assert isinstance(t, TestEntry)
        assert isinstance(t.input, list)
        assert len(t.input) == 3


@pytest.mark.parametrize("idx", [0, 1, 7, 42, 99])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_median3_oracle_parity(idx, complexity):
    """Drift detector: median3 oracle vs family ref() on the family's
    static test triples [(3,17,42), (8,1,5), (100,100,7), (-5,-60,-40)]."""
    from family_median3 import (
        family_median3,
        _oracle_median3,
        _params_for_idx,
    )

    quad = family_median3(idx, complexity)
    family_pairs = _extract_3arg_cases(quad)

    mod, mul, add = _params_for_idx(idx)
    for (a, b, c), expected_from_family in family_pairs:
        oracle_expected = _oracle_median3(a, b, c, complexity, mod, mul, add)
        assert oracle_expected == expected_from_family, (
            f"oracle drift at idx={idx} complexity={complexity} "
            f"input=({a},{b},{c}): oracle={oracle_expected}, "
            f"family ref()={expected_from_family}"
        )


def test_admit_merge_e2e_for_median3():
    from family_median3 import family_median3, gen_median3_tests
    from admit_merge import merge_tests_into_testbench, merged_assert_count

    quad = family_median3(0, complexity=0)
    tests = gen_median3_tests(0, complexity=0)
    merged = merge_tests_into_testbench(
        quad["testbench"], [t.to_dict() for t in tests]
    )
    assert merged_assert_count(quad["testbench"], merged) == 6
    assert "f_0(-1, -1, -1) ==" in merged
    assert "f_0(0, 0, 0) ==" in merged


def test_dispatcher_routes_tests_field_for_median3():
    import generate_candidates as gc
    fam_idx = None
    for i, fam in enumerate(gc.FAMILIES):
        if getattr(fam, "__name__", None) == "family_median3":
            fam_idx = i
            break
    assert fam_idx is not None, "family_median3 not in ALL_FAMILIES registry"

    gc._HAS_GEN_TESTS.clear()
    gc._GEN_TESTS_ACCEPTS_CX.clear()

    candidate = gc.build_candidate(index=0, family_index=fam_idx, complexity=0)
    assert "tests" in candidate
    assert len(candidate["tests"]) == 6
    for t in candidate["tests"]:
        assert isinstance(t["input"], list)
        assert len(t["input"]) == 3
