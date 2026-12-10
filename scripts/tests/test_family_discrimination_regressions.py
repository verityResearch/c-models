"""Regression coverage for generator-side constant-testbench collapses."""

from math import gcd
import re

import pytest

from topic_families.family_arr_search import (
    family_arr_search,
    gen_arr_search_tests,
)
from topic_families.family_topic_45 import family_topic_45


_EXPECTED_RE = re.compile(r"==\s*(-?\d+)\s*\);")


def _testbench_expecteds(sample):
    return [int(value) for value in _EXPECTED_RE.findall(sample["testbench"])]


def _arr_search_attainable_parameter_indices():
    """One idx for every tuple attainable under family_arr_search._params."""
    base_period = 3_220  # lcm(4, 5, 7, 23), excluding target's variable divisor
    for residue in range(base_period):
        target_divisor = (17 + residue % 23) // 2
        orbit = target_divisor // gcd(target_divisor, base_period)
        for step in range(orbit):
            yield residue + step * base_period


_ARR_SEARCH_PARAMETER_INDICES = tuple(
    _arr_search_attainable_parameter_indices()
)


def test_arr_search_attainable_parameter_cover_is_complete():
    assert len(_ARR_SEARCH_PARAMETER_INDICES) == 25_480
    assert len(set(_ARR_SEARCH_PARAMETER_INDICES)) == 25_480


def test_arr_search_wrap_witness_breaks_observed_constant_403_case():
    idx = 4_000_000_600
    sample = family_arr_search(idx, complexity=2)
    expected = _testbench_expecteds(sample)
    generated_expected = [
        entry.expected for entry in gen_arr_search_tests(idx, complexity=2)
    ]

    assert len(set(expected)) >= 2
    assert len(set(generated_expected)) >= 2
    assert set(expected) == set(generated_expected)


@pytest.mark.parametrize("complexity", range(4))
def test_arr_search_all_attainable_parameter_tuples_stay_discriminating(
    complexity,
):
    for idx in _ARR_SEARCH_PARAMETER_INDICES:
        sample = family_arr_search(idx, complexity=complexity)
        assert len(set(_testbench_expecteds(sample))) >= 2, (idx, complexity)
        generated_expected = [
            entry.expected for entry in gen_arr_search_tests(idx, complexity)
        ]
        assert len(set(generated_expected)) >= 2, (idx, complexity)


def test_q3_audit_reuses_arr_search_spec_derived_witness():
    from audits import q3_admit_tightening as q3
    from topic_families import family_arr_search as arr_search_module

    idx = 4_000_000_600
    complexity = 2
    static_seeds = q3.current_static_seeds(
        "family_arr_search",
        idx,
        complexity=complexity,
    )
    spec_seeds = q3.spec_derived_seeds(
        "family_arr_search",
        arr_search_module._params,
        idx,
        complexity=complexity,
    )
    canonical = [
        entry.input for entry in gen_arr_search_tests(idx, complexity)
    ]
    audit_expected = q3.compute_expecteds(
        "family_arr_search",
        arr_search_module.family_arr_search,
        arr_search_module._oracle_arr_search,
        arr_search_module._params,
        "idx",
        idx,
        complexity,
        static_seeds,
    )
    emitted_expected = _testbench_expecteds(
        family_arr_search(idx, complexity=complexity)
    )

    assert static_seeds == canonical
    assert spec_seeds == canonical
    assert audit_expected == emitted_expected
    assert (len(set(audit_expected)) == 1) == (
        len(set(emitted_expected)) == 1
    )
    assert len(set(audit_expected)) >= 2


def test_static_assert_tier1_breaks_observed_constant_zero_case():
    sample = family_topic_45(75_000_000_500, complexity=1)
    assert len(set(_testbench_expecteds(sample))) >= 2
    assert "plus the reduced-a witness ra" in sample["instruction"]
    assert "return total + ra;" in sample["code"]


@pytest.mark.parametrize("complexity", range(4))
def test_static_assert_family_full_parameter_cycle_stays_discriminating(
    complexity,
):
    # lcm(4, 5, 7, 30): every idx-derived parameter tuple repeats here.
    for idx in range(420):
        sample = family_topic_45(idx, complexity=complexity)
        assert len(set(_testbench_expecteds(sample))) >= 2, (idx, complexity)
