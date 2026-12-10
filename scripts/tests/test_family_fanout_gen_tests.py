"""Tests for the axis-A fan-out batch: family_affine + family_digit_sum.

Pattern is the same shape as test_family_clamp_gen_tests (7008fe5) but
parametrized across families to keep the test file size proportional to the
batch. Each family upgrade adds:
  - oracle-vs-family-testbench parity (drift detector at unit-test time)
  - gen_tests attached to the family callable
  - end-to-end dispatcher routing produces a tests field
"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "topic_families"))

import pytest

from sample_test_entry import TestEntry


_ASSERT_RE = re.compile(r"assert\(f_\d+\((-?\d+)\)\s*==\s*(-?\d+)\);")


def _extract_seed_expected_pairs(quad):
    return [(int(s), int(e)) for s, e in _ASSERT_RE.findall(quad["testbench"])]


# Each entry: (family_module_name, family_callable_name, gen_tests_callable_name,
#              oracle_callable_name, params_callable_name, expected_n_testpoints)
_FAMILIES_UNDER_TEST = [
    ("family_affine", "family_affine", "gen_affine_tests", "_oracle_affine",
     "_params_for_idx", 5),
    ("family_digit_sum", "family_digit_sum", "gen_digit_sum_tests",
     "_oracle_digit_sum", "_params_for_idx", 5),
    ("family_gcd", "family_gcd", "gen_gcd_tests", "_oracle_gcd",
     "_params_for_idx", 5),
    ("family_sign_or_abs", "family_sign_or_abs", "gen_sign_or_abs_tests",
     "_oracle_sign_or_abs", "_params_for_idx", 5),
    ("family_arr_extremum", "family_arr_extremum", "gen_arr_extremum_tests",
     "_oracle_arr_extremum", "_params_for_idx", 5),
    ("family_arr_count_pred", "family_arr_count_pred", "gen_arr_count_pred_tests",
     "_oracle_arr_count_pred", "_params_for_idx", 5),
    ("family_in_range", "family_in_range", "gen_in_range_tests",
     "_oracle_in_range", "_params_for_idx", 5),
    ("family_extremum3", "family_extremum3", "gen_extremum3_tests",
     "_oracle_extremum3", "_params_for_idx", 5),
    ("family_arr_search", "family_arr_search", "gen_arr_search_tests",
     "_oracle_arr_search", "_params", 5),
    ("family_arr_count_val", "family_arr_count_val", "gen_arr_count_val_tests",
     "_oracle_arr_count_val", "_params_for_idx", 5),
]


def _load_family(mod_name):
    """Re-import to get fresh module references (the dispatcher caches across
    tests via id-keyed dicts; tests reset those caches explicitly)."""
    return __import__(mod_name)


@pytest.mark.parametrize("mod_name,fam_name,gen_name,_orac_name,_params_name,n_expected",
                         _FAMILIES_UNDER_TEST)
def test_gen_tests_attached_to_family(mod_name, fam_name, gen_name, _orac_name,
                                      _params_name, n_expected):
    """Adoption pattern: family_X.gen_tests is the callable the dispatcher
    discovers via getattr."""
    mod = _load_family(mod_name)
    family = getattr(mod, fam_name)
    gen = getattr(mod, gen_name)
    assert hasattr(family, "gen_tests")
    assert family.gen_tests is gen


@pytest.mark.parametrize("mod_name,fam_name,gen_name,_orac_name,_params_name,n_expected",
                         _FAMILIES_UNDER_TEST)
def test_gen_tests_returns_n_TestEntry_positives(mod_name, fam_name, gen_name,
                                                  _orac_name, _params_name,
                                                  n_expected):
    mod = _load_family(mod_name)
    gen = getattr(mod, gen_name)
    tests = gen(idx=0, complexity=0)
    assert len(tests) == n_expected
    for t in tests:
        assert isinstance(t, TestEntry)
        assert t.polarity == "positive"
        assert t.spec_failure_mode is None
        assert "boundary:" in t.discriminates_because or "interior:" in t.discriminates_because


@pytest.mark.parametrize("mod_name,fam_name,gen_name,_orac_name,_params_name,n_expected",
                         _FAMILIES_UNDER_TEST)
@pytest.mark.parametrize("idx", [0, 1, 7, 42, 99])
@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_oracle_parity_with_family_testbench(mod_name, fam_name, gen_name, _orac_name,
                                              _params_name, n_expected,
                                              idx, complexity):
    """Drift detector: for each (idx, complexity), the gen_X_tests oracle must
    agree with the family's own per-tier ref() on the SHARED seeds the
    family's testbench uses. Any divergence here = sp's parity-check would
    catch at family-vet time, but this catches at unit-test time."""
    mod = _load_family(mod_name)
    family = getattr(mod, fam_name)
    oracle = getattr(mod, _orac_name)
    params = getattr(mod, _params_name)

    quad = family(idx, complexity)
    family_pairs = _extract_seed_expected_pairs(quad)

    p = params(idx)
    for seed, expected_from_family in family_pairs:
        # Each family's oracle has its own signature shape:
        if mod_name == "family_affine":
            n, mod_, k0, c0, k1, c1 = p
            oracle_expected = oracle(seed, complexity, n, mod_, k0, c0, k1, c1)
        elif mod_name == "family_digit_sum":
            mod_, coeff = p
            oracle_expected = oracle(seed, complexity, mod_, coeff, idx)
        elif mod_name == "family_gcd":
            n, add, bmod, filt = p
            oracle_expected = oracle(seed, complexity, n, add, bmod, filt)
        elif mod_name == "family_sign_or_abs":
            n, mul, add, mod_, pivot = p
            oracle_expected = oracle(seed, complexity, n, mul, add, mod_, pivot)
        elif mod_name in ("family_arr_extremum", "family_arr_count_pred"):
            n, mul, add, mod_ = p
            oracle_expected = oracle(seed, complexity, n, mul, add, mod_)
        elif mod_name == "family_in_range":
            n, mul, add, mod_, lo, hi = p
            oracle_expected = oracle(seed, complexity, n, mul, add, mod_, lo, hi)
        elif mod_name == "family_extremum3":
            n, mul, add, mod_ = p
            oracle_expected = oracle(seed, complexity, n, mul, add, mod_)
        elif mod_name in ("family_arr_search", "family_arr_count_val"):
            # idx-aware oracle (passes idx directly; resolves params internally)
            oracle_expected = oracle(seed, complexity, idx)
        else:
            raise NotImplementedError(f"add params unpack for {mod_name!r}")
        assert oracle_expected == expected_from_family, (
            f"oracle drift at family={mod_name} idx={idx} complexity={complexity} "
            f"seed={seed}: oracle={oracle_expected}, "
            f"family ref()={expected_from_family}"
        )


@pytest.mark.parametrize("mod_name,fam_name,gen_name,_orac_name,_params_name,n_expected",
                         _FAMILIES_UNDER_TEST)
def test_dispatcher_routes_tests_field(mod_name, fam_name, gen_name, _orac_name,
                                       _params_name, n_expected):
    """E2E smoke: build_candidate routed to the family produces a tests field."""
    import generate_candidates as gc
    fam_idx = None
    for i, fam in enumerate(gc.FAMILIES):
        if getattr(fam, "__name__", None) == fam_name:
            fam_idx = i
            break
    assert fam_idx is not None, f"{fam_name} not in ALL_FAMILIES registry"

    # Reset dispatcher caches so the test sees the attached gen_tests.
    gc._HAS_GEN_TESTS.clear()
    gc._GEN_TESTS_ACCEPTS_CX.clear()

    candidate = gc.build_candidate(index=0, family_index=fam_idx, complexity=0)
    assert "tests" in candidate
    assert len(candidate["tests"]) == n_expected
    assert candidate["tests"][0]["polarity"] == "positive"
