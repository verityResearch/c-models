"""Tests for scripts/compute_difficulty.py — iter-3 axis-C Phase 1a SSOT.

Coverage:
  - DifficultyStamp shape: scalar [0,1] + signals dict + confidence [0,1]
  - Each of 4 signal derivers returns [0, 1] on representative inputs
  - Confidence high when signals agree; low when they scatter
  - Default equal-weights sum to 1.0
  - Invalid weights raise ValueError (unknown keys; non-summing-to-1)
  - sample dict OR quad-direct both accepted by compute_difficulty
  - stamp_sample_with_difficulty mutates in-place + refuses re-stamp (I-5)
  - I-5 contract: same sample → same stamp (deterministic; sample-fixed)
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

from compute_difficulty import (
    DEFAULT_SIGNAL_WEIGHTS, DifficultyStamp, SIGNAL_DERIVERS,
    compute_difficulty_from_structure, stamp_sample_with_difficulty,
    _confidence_from_signal_agreement,
)


# Representative quad shapes used across multiple tests
_SIMPLE_QUAD = {
    "instruction": "compute f_0",
    "code": (
        "int f_0(int seed) {\n"
        "    return seed * 2;\n"
        "}\n"
    ),
    "testbench": (
        "#include <assert.h>\n"
        "int f_0(int seed);\n"
        "int main(void) {\n"
        "    assert(f_0(1) == 2);\n"
        "    assert(f_0(2) == 4);\n"
        "    assert(f_0(3) == 6);\n"
        "    return 0;\n"
        "}\n"
    ),
}

_COMPLEX_QUAD = {
    "instruction": "compute f_42 with helpers + pointer args + malloc",
    "code": (
        "static int helper_42a(int *arr, size_t n) {\n"
        "    int *buf = malloc(sizeof(int) * n);\n"
        "    if (!buf) return -1;\n"
        "    free(buf);\n"
        "    return arr[0] << 2;\n"
        "}\n"
        "static int helper_42b(int x) {\n"
        "    return (int)(x >> 1);\n"
        "}\n"
        "int f_42(int seed) {\n"
        "    int arr[5] = {seed, seed+1, seed+2, seed+3, seed+4};\n"
        "    return helper_42a(arr, 5) + helper_42b(seed);\n"
        "}\n"
    ),
    "testbench": (
        "#include <assert.h>\n"
        "int f_42(int seed);\n"
        "int main(void) {\n"
        "    assert(f_42(1) == 5);\n"
        "    assert(f_42(2) == 9);\n"
        "    assert(f_42(3) == 13);\n"
        "    assert(f_42(4) == 17);\n"
        "    return 0;\n"
        "}\n"
    ),
}


# --------------------------------------------------------------------------- #
# DifficultyStamp shape + dataclass behavior                                  #
# --------------------------------------------------------------------------- #
def test_difficulty_stamp_to_dict_serializable():
    stamp = DifficultyStamp(scalar=0.42, signals={"a": 0.5, "b": 0.3}, confidence=0.8)
    d = stamp.to_dict()
    assert d == {"scalar": 0.42, "signals": {"a": 0.5, "b": 0.3}, "confidence": 0.8}


def test_default_signal_weights_sum_to_one():
    """Equal-weights baseline per spec §8 (pending orthogonality verification)."""
    assert abs(sum(DEFAULT_SIGNAL_WEIGHTS.values()) - 1.0) < 1e-6
    assert set(DEFAULT_SIGNAL_WEIGHTS) == set(SIGNAL_DERIVERS)


# --------------------------------------------------------------------------- #
# Per-signal derivers (each must return [0, 1] on representative inputs)      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("signal_name", SIGNAL_DERIVERS.keys())
def test_signal_returns_in_unit_interval_simple_quad(signal_name):
    val = SIGNAL_DERIVERS[signal_name](_SIMPLE_QUAD)
    assert 0.0 <= val <= 1.0, f"{signal_name} returned {val} outside [0, 1]"


@pytest.mark.parametrize("signal_name", SIGNAL_DERIVERS.keys())
def test_signal_returns_in_unit_interval_complex_quad(signal_name):
    val = SIGNAL_DERIVERS[signal_name](_COMPLEX_QUAD)
    assert 0.0 <= val <= 1.0, f"{signal_name} returned {val} outside [0, 1]"


def test_discrimination_signal_higher_on_distinct_expecteds():
    """3 distinct expecteds / 3 asserts = 1.0; 1 distinct / 3 = 0.33."""
    quad_distinct = {"testbench": (
        "assert(f(1) == 1);\n"
        "assert(f(2) == 2);\n"
        "assert(f(3) == 3);\n"
    )}
    quad_collapsed = {"testbench": (
        "assert(f(1) == 5);\n"
        "assert(f(2) == 5);\n"
        "assert(f(3) == 5);\n"
    )}
    val_distinct = SIGNAL_DERIVERS["discrimination_conclusiveness"](quad_distinct)
    val_collapsed = SIGNAL_DERIVERS["discrimination_conclusiveness"](quad_collapsed)
    assert val_distinct == 1.0
    assert val_collapsed == pytest.approx(1/3, abs=0.01)


def test_misra_signal_higher_on_risky_code():
    """Complex quad has malloc/free/cast/sizeof/shift; simple quad has none."""
    val_simple = SIGNAL_DERIVERS["misra_rule_count"](_SIMPLE_QUAD)
    val_complex = SIGNAL_DERIVERS["misra_rule_count"](_COMPLEX_QUAD)
    assert val_complex > val_simple


def test_signature_complexity_signal_distinguishes_signature_shapes():
    """Simple int→int signature << complex pointer+multi-arg signature."""
    quad_simple_sig = {"code": "int f_0(int seed) { return seed; }"}
    quad_multi_int = {"code": "int f_0(int a, int b, int c) { return a + b + c; }"}
    quad_pointer = {"code": "int f_0(int *arr, size_t n) { return arr[0]; }"}
    val_simple = SIGNAL_DERIVERS["signature_complexity"](quad_simple_sig)
    val_multi = SIGNAL_DERIVERS["signature_complexity"](quad_multi_int)
    val_ptr = SIGNAL_DERIVERS["signature_complexity"](quad_pointer)
    assert val_simple < val_multi < val_ptr


def test_composition_depth_signal_counts_helpers():
    """0 helpers (simple) → 0.0; 2 helpers (complex) → 0.2."""
    val_simple = SIGNAL_DERIVERS["composition_depth"](_SIMPLE_QUAD)
    val_complex = SIGNAL_DERIVERS["composition_depth"](_COMPLEX_QUAD)
    assert val_simple == 0.0
    assert val_complex == pytest.approx(0.2, abs=0.01)


# --------------------------------------------------------------------------- #
# Confidence computation                                                      #
# --------------------------------------------------------------------------- #
def test_confidence_high_when_signals_agree():
    """All signals at 0.5 → variance 0 → confidence 1.0."""
    signals = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}
    assert _confidence_from_signal_agreement(signals) == 1.0


def test_confidence_low_when_signals_scatter():
    """Signals spread evenly across [0, 1] → high variance → low confidence."""
    signals = {"a": 0.0, "b": 0.33, "c": 0.66, "d": 1.0}
    conf = _confidence_from_signal_agreement(signals)
    assert conf < 0.5  # scaled 4x; spread → near 0


def test_confidence_returns_unit_interval():
    """Edge case: empty signals or single-signal → confidence = 1.0."""
    assert _confidence_from_signal_agreement({}) == 1.0
    assert _confidence_from_signal_agreement({"a": 0.5}) == 1.0


# --------------------------------------------------------------------------- #
# compute_difficulty_from_structure — accepts sample OR quad                   #
# --------------------------------------------------------------------------- #
def test_compute_difficulty_from_sample_dict():
    sample = {"quadruplet": _SIMPLE_QUAD}
    stamp = compute_difficulty_from_structure(sample)
    assert isinstance(stamp, DifficultyStamp)
    assert 0.0 <= stamp.scalar <= 1.0
    assert set(stamp.signals) == set(SIGNAL_DERIVERS)
    assert 0.0 <= stamp.confidence <= 1.0


def test_compute_difficulty_from_quad_directly():
    """If sample dict has no 'quadruplet' key, treat as quad directly."""
    stamp = compute_difficulty_from_structure(_SIMPLE_QUAD)
    assert isinstance(stamp, DifficultyStamp)
    assert 0.0 <= stamp.scalar <= 1.0


def test_compute_difficulty_complex_higher_scalar_than_simple():
    """Complex sample (helpers + pointers + malloc) should score HIGHER than
    simple (single-line return). Caveat: scalar value isn't a perfect total
    ordering across all dimensions, but for these two structurally-distinct
    quads it should hold."""
    stamp_simple = compute_difficulty_from_structure(_SIMPLE_QUAD)
    stamp_complex = compute_difficulty_from_structure(_COMPLEX_QUAD)
    assert stamp_complex.scalar > stamp_simple.scalar


def test_compute_difficulty_deterministic():
    """I-5 binding: same sample → same stamp. Sample-fixed; never model-derived."""
    stamp_a = compute_difficulty_from_structure(_SIMPLE_QUAD)
    stamp_b = compute_difficulty_from_structure(_SIMPLE_QUAD)
    assert stamp_a == stamp_b


def test_compute_difficulty_raises_on_non_dict():
    with pytest.raises(ValueError, match="sample must be a dict"):
        compute_difficulty_from_structure("not a dict")
    with pytest.raises(ValueError, match="sample must be a dict"):
        compute_difficulty_from_structure([1, 2, 3])


# --------------------------------------------------------------------------- #
# Weight validation                                                            #
# --------------------------------------------------------------------------- #
def test_compute_difficulty_custom_weights_accepted():
    weights = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": 0.4,
        "misra_rule_count": 0.4,
        "signature_complexity": 0.1,
        "composition_depth": 0.1,
    }
    stamp = compute_difficulty_from_structure(_SIMPLE_QUAD, signal_weights=weights)
    assert 0.0 <= stamp.scalar <= 1.0


def test_compute_difficulty_raises_on_unknown_weight_key():
    """Per I-6: signal taxonomy is fixed at the SSOT. Unknown weight keys
    would shift mass away from real signals to fictional ones → reject."""
    bad_weights = {"fictional_signal": 1.0}
    with pytest.raises(ValueError, match="unknown signal weight keys"):
        compute_difficulty_from_structure(_SIMPLE_QUAD, signal_weights=bad_weights)


def test_compute_difficulty_raises_on_weights_not_summing_to_one():
    """Weights must sum to 1.0; otherwise scalar is mis-scaled."""
    bad_weights = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": 0.5,
        "misra_rule_count": 0.5,
        "signature_complexity": 0.5,  # sum=1.5
        "composition_depth": 0.0,
    }
    with pytest.raises(ValueError, match="must sum to 1.0"):
        compute_difficulty_from_structure(_SIMPLE_QUAD, signal_weights=bad_weights)


def test_compute_difficulty_raises_on_missing_weight_keys():
    """Per sp T05:04Z 30th-pass NEW MED via Pass B (Recorded-vs-Used): pre-fix
    validation only checked excess keys + sum, NOT missing. A partial-weight
    dict that summed to 1.0 + had no excess keys would bypass validation +
    fail at aggregation with `KeyError: '<missing_signal>'` instead of an
    actionable `ValueError` at validation time.

    The missing-keys validation raises at the validation layer with the same
    diagnostic shape as the excess-keys check. All known signals must be
    present in the weights dict (set weight=0.0 to exclude a signal from the
    aggregate)."""
    # 2-of-4 signals: sum=1.0, no excess, but missing signature_complexity + composition_depth
    partial_weights = {
        "discrimination_conclusiveness": 0.5,
        "misra_rule_count": 0.5,
    }
    with pytest.raises(ValueError, match="missing signal weight keys"):
        compute_difficulty_from_structure(_SIMPLE_QUAD, signal_weights=partial_weights)


def test_compute_difficulty_raises_on_single_missing_weight_key():
    """Defensive: 3-of-4 signals (one missing) also raises. Catches the
    "I added a new signal but forgot to update operator-supplied weights"
    regression class."""
    # Missing composition_depth (the just-added signal); sum=1.0
    weights_missing_one = {
        "discrimination_conclusiveness": 0.34,
        "signature_complexity":          0.33,
        "misra_rule_count":              0.33,
        # composition_depth absent
    }
    with pytest.raises(ValueError, match="missing signal weight keys") as exc_info:
        compute_difficulty_from_structure(_SIMPLE_QUAD, signal_weights=weights_missing_one)
    assert "composition_depth" in str(exc_info.value), (
        "Error message should name the specific missing signal for operator "
        "diagnostic; got: " + str(exc_info.value))


def test_compute_difficulty_accepts_explicit_zero_weight_for_excluded_signal():
    """Back-compat: weight=0.0 is the explicit way to EXCLUDE a signal from
    the aggregate (matches the DEFAULT_SIGNAL_WEIGHTS pattern where MISRA is
    POC-deprecated at weight=0.0). Validation must accept this, not require
    operators to delete the key."""
    weights_with_zeroed_signal = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": 0.5,
        "signature_complexity":          0.5,
        "composition_depth":             0.0,
        "misra_rule_count":              0.0,
    }
    # Should not raise; sum=1.0 + all keys present (zeros are valid)
    stamp = compute_difficulty_from_structure(_SIMPLE_QUAD,
                                              signal_weights=weights_with_zeroed_signal)
    assert isinstance(stamp.scalar, float)
    assert 0.0 <= stamp.scalar <= 1.0


def test_compute_difficulty_rejects_negative_weight():
    """Per codex T16:55Z LOW-MED (via lead relay): pre-fix validation accepted
    negative weights — sum-to-1.0 check (e.g., {a: 1.5, b: -0.5} sums to 1.0)
    would pass + produce semantically-nonsensical aggregate (subtracting
    signal mass)."""
    weights_with_negative = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": 1.5,
        "signature_complexity":         -0.5,  # negative
        "composition_depth":             0.0,
        "misra_rule_count":              0.0,
    }
    with pytest.raises(ValueError, match="must be nonnegative") as exc_info:
        compute_difficulty_from_structure(_SIMPLE_QUAD,
                                          signal_weights=weights_with_negative)
    assert "signature_complexity" in str(exc_info.value), (
        "Error message should name the specific negative-weighted signal")


def test_compute_difficulty_rejects_bool_weight():
    """Per codex T16:55Z LOW-MED (via lead relay): pre-fix accepted boolean
    weights — `bool` is a subtype of `int` in Python, so `weight=True`
    passes the numeric type-check + sums to 1.0 in the right combination but
    is semantically a gotcha (operator likely meant 1.0). Reject explicitly."""
    weights_with_bool = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": True,  # bool — gotcha
        "signature_complexity":          False,
        "composition_depth":             0.0,
        "misra_rule_count":              0.0,
    }
    with pytest.raises(ValueError, match="must be a real number") as exc_info:
        compute_difficulty_from_structure(_SIMPLE_QUAD,
                                          signal_weights=weights_with_bool)
    assert "bool" in str(exc_info.value), (
        "Error message should name the boolean type explicitly for diagnostic")


def test_compute_difficulty_rejects_non_numeric_weight():
    """Defensive: non-numeric (string, None, etc.) weight types raise with
    type-naming diagnostic."""
    weights_with_string = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": "0.5",  # string, not float
        "signature_complexity":          0.5,
        "composition_depth":             0.0,
        "misra_rule_count":              0.0,
    }
    with pytest.raises(ValueError, match="must be a real number") as exc_info:
        compute_difficulty_from_structure(_SIMPLE_QUAD,
                                          signal_weights=weights_with_string)
    assert "str" in str(exc_info.value)


def test_compute_difficulty_rejects_non_finite_weight_pass_e():
    """Per sp T07:10Z 42nd-pass Pass E Finding #1 (boundary-validation):
    pre-fix accepted NaN/inf weight values — `weight=NaN` passed bool /
    numeric / nonnegative checks, then `abs(NaN - 1.0) > 1e-6` evaluated
    False (NaN comparisons always False), bypassing sum-to-1.0 check + producing
    NaN scalar aggregate.

    Post-fix: math.isfinite check rejects NaN/inf/-inf with Pass E
    boundary-validation diagnostic."""
    for non_finite in [float("nan"), float("inf"), float("-inf")]:
        weights_with_nonfinite = {
            "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
            "discrimination_conclusiveness": non_finite,
            "signature_complexity":          0.5,
            "composition_depth":             0.5,
            "misra_rule_count":              0.0,
        }
        with pytest.raises(ValueError, match="must be finite") as exc_info:
            compute_difficulty_from_structure(_SIMPLE_QUAD,
                                              signal_weights=weights_with_nonfinite)
        # Error message must name the specific signal + reference Pass E
        assert "discrimination_conclusiveness" in str(exc_info.value)
        assert "Pass E" in str(exc_info.value), (
            "Per sp 42nd-pass: error message should reference Pass E "
            "boundary-validation discipline for operator-diagnostic context")


def test_confidence_returns_zero_on_non_finite_signal_pass_e():
    """Per sp T07:10Z 42nd-pass Pass E Finding #2 (boundary-validation):
    `statistics.variance([..., NaN, ...])` returns NaN, propagating to
    downstream consumer.

    Post-fix: if any signal value is non-finite, defensively return
    0.0 confidence (low confidence is the right default when signals
    are unreliable). Catches deriver bugs that emit NaN/inf despite
    documented [0,1] clamp contract."""
    from compute_difficulty import _confidence_from_signal_agreement
    # NaN signal value
    signals_with_nan = {"a": 0.5, "b": float("nan"), "c": 0.7}
    result = _confidence_from_signal_agreement(signals_with_nan)
    assert result == 0.0, (
        "Pass E boundary-validation: non-finite signal value → confidence=0.0 "
        "(conservative default); got " + repr(result))
    # inf signal value
    signals_with_inf = {"a": 0.5, "b": float("inf"), "c": 0.7}
    result = _confidence_from_signal_agreement(signals_with_inf)
    assert result == 0.0
    # Sound: finite signals → normal variance-based confidence
    signals_finite = {"a": 0.5, "b": 0.5, "c": 0.5}
    result = _confidence_from_signal_agreement(signals_finite)
    assert result == 1.0  # zero variance → max confidence


def test_signature_complexity_handles_non_f_n_entry_names():
    """Per codex T16:55Z MED (via lead relay): pre-fix regex only matched
    composition.engine's `int f_<digits>(...)` convention. Topic-family
    entries like `int count_even_42(const int *a, size_t n)` silently
    under-scored to 0.1 fallback, mis-bucketing harder samples into easier
    buckets in Phase 4.

    Post-fix: broad regex catches non-`f_<n>` entries with int-type return +
    non-static prefix. Helpers (static-prefixed) excluded."""
    # Topic-family-style entry: int count_even_42(const int *a, size_t n)
    quad_topic_family = {
        "code": ("int count_even_42(const int *a, size_t n) {\n"
                 "    int count = 0;\n"
                 "    for (size_t i = 0; i < n; i++) {\n"
                 "        if (a[i] % 2 == 0) count++;\n"
                 "    }\n"
                 "    return count;\n"
                 "}\n"),
    }
    val = SIGNAL_DERIVERS["signature_complexity"](quad_topic_family)
    # 2 args + pointer + size_t → 0.1*2 + 0.3 + 0.1 = 0.6 (not 0.1 fallback)
    assert val > 0.5, (
        "Non-`f_<n>` entry signatures must be scored on actual signature "
        "complexity, not the 0.1 fallback. Got: " + repr(val))


def test_signature_complexity_excludes_static_helpers_from_entry_detection():
    """Defensive: code with `static` helper functions AND a non-`f_<n>` entry
    must score on the ENTRY signature, not the helper. The broad-regex's
    negative lookbehind on `static ` excludes helpers."""
    code = ("static int helper(int x) { return x + 1; }\n"
            "int main_entry(int *arr, size_t n, struct config *cfg) {\n"
            "    return helper(arr[0]);\n"
            "}\n")
    quad = {"code": code}
    val = SIGNAL_DERIVERS["signature_complexity"](quad)
    # Should score the entry (3 args + pointer + size_t + struct = high)
    # NOT the helper (1 int arg = 0.1). Entry: 0.1*3 + 0.3 + 0.1 + 0.4 = clamp 1.0
    assert val > 0.5, (
        "Static helpers must be excluded from entry detection; got: " + repr(val))


def test_signature_complexity_back_compat_f_n_convention_unchanged():
    """Back-compat: composition.engine's `int f_<n>(int seed)` convention
    still scores the same as pre-fix (primary regex match takes precedence
    over broad regex)."""
    quad_f_n = {
        "code": "int f_1(int seed) { return seed * 2; }\n",
    }
    val = SIGNAL_DERIVERS["signature_complexity"](quad_f_n)
    # 1 int arg → 0.1 * 1 = 0.1 (back-compat with pre-fix)
    assert abs(val - 0.1) < 0.01, (
        "Back-compat: `int f_1(int seed)` should score 0.1 (single-int-arg). "
        "Got: " + repr(val))


# --------------------------------------------------------------------------- #
# stamp_sample_with_difficulty — I-5 mutation contract                         #
# --------------------------------------------------------------------------- #
def test_stamp_sample_adds_difficulty_field():
    sample = {"quadruplet": _SIMPLE_QUAD, "verification": {"success": True}}
    result = stamp_sample_with_difficulty(sample)
    assert result is sample  # in-place mutation
    assert "difficulty" in sample
    assert "scalar" in sample["difficulty"]
    assert "signals" in sample["difficulty"]
    assert "confidence" in sample["difficulty"]


def test_stamp_sample_refuses_restamp():
    """Per I-5: stamping is admission-time SSOT; re-stamping would silently
    overwrite an audited stamp. Reject explicit."""
    sample = {"quadruplet": _SIMPLE_QUAD}
    stamp_sample_with_difficulty(sample)
    with pytest.raises(ValueError, match="already has 'difficulty' field"):
        stamp_sample_with_difficulty(sample)


def test_stamp_sample_raises_on_non_dict():
    with pytest.raises(ValueError, match="sample must be a dict"):
        stamp_sample_with_difficulty(["not", "a", "dict"])


# --------------------------------------------------------------------------- #
# I-4 sanity: difficulty stamp is METADATA only; never appears in code/text   #
# --------------------------------------------------------------------------- #
def test_difficulty_stamp_does_not_modify_quadruplet():
    """I-4 binding: difficulty is training-CONTROL channel only; never
    enters CONTENT. Stamping a sample must NOT alter the quadruplet
    (code, testbench, instruction, reasoning) in any way."""
    sample = {"quadruplet": dict(_SIMPLE_QUAD), "verification": {"success": True}}
    original_quad = dict(sample["quadruplet"])
    stamp_sample_with_difficulty(sample)
    assert sample["quadruplet"] == original_quad, \
        "I-4 violated: stamp_sample_with_difficulty modified the quadruplet"


# --------------------------------------------------------------------------- #
# c-strict T00:14Z MED rewrite (agent queue #1; Phase 4 RUN-gate):            #
# verifier-bounded discrimination + topic-parsed composition + MISRA POC-     #
# deprecate. Pins the new hardened paths + back-compat fallback.              #
# --------------------------------------------------------------------------- #

def test_discrimination_verifier_bounded_conclusive_discriminates_to_one():
    """Per c-strict T00:14Z MED rewrite + 2cbe646 carry_spec_markers extension:
    when verification.discrimination is present and PROVED discrimination
    (conclusive=True + discriminates=True), the deriver returns 1.0 — the
    verifier-bounded max. Replaces the POC testbench-parse heuristic for
    samples that flowed through the production admit path."""
    sample = {
        "quadruplet": _SIMPLE_QUAD,
        "verification": {
            "success": True,
            "discrimination": {"conclusive": True, "discriminates": True, "errors": []},
        },
    }
    val = SIGNAL_DERIVERS["discrimination_conclusiveness"](sample)
    assert val == 1.0, (
        "Verifier-bounded path: conclusive=True + discriminates=True must "
        "return 1.0 (PROVED max discrimination). Got: " + repr(val))


def test_discrimination_verifier_bounded_inconclusive_to_half():
    """Per c-strict T00:14Z MED rewrite: when verification.discrimination is
    present but the probe was inconclusive (conclusive=False), the deriver
    returns 0.5 — moderate signal (the probe couldn't refute or confirm).
    Matches engine.py:826 inadequate=False branch (admitted under uncertainty)."""
    sample = {
        "quadruplet": _SIMPLE_QUAD,
        "verification": {
            "success": True,
            "discrimination": {"conclusive": False, "discriminates": True, "errors": []},
        },
    }
    val = SIGNAL_DERIVERS["discrimination_conclusiveness"](sample)
    assert val == 0.5, (
        "Verifier-bounded path: not conclusive must return 0.5 (moderate). "
        "Got: " + repr(val))


def test_discrimination_verifier_bounded_provably_non_discriminating_to_zero():
    """Defensive: conclusive=True + discriminates=False shouldn't appear in
    admitted samples (engine.py:826 would have rejected via failure_kind=
    testbench_inadequate), but if it somehow does propagate, deriver returns
    0.0 — the verifier-bounded min."""
    sample = {
        "quadruplet": _SIMPLE_QUAD,
        "verification": {
            "success": True,
            "discrimination": {"conclusive": True, "discriminates": False, "errors": []},
        },
    }
    val = SIGNAL_DERIVERS["discrimination_conclusiveness"](sample)
    assert val == 0.0, (
        "Verifier-bounded path: conclusive=True + discriminates=False must "
        "return 0.0 (defensive — should be rejected upstream). Got: " + repr(val))


def test_discrimination_falls_back_to_poc_when_no_verification():
    """Back-compat: raw quad (no verification context) → POC heuristic path.
    Pre-rewrite behavior preserved; existing tests calling SIGNAL_DERIVERS
    with raw quad still work."""
    quad_distinct = {
        "testbench": "assert(f_1(1) == 10); assert(f_1(2) == 20); assert(f_1(3) == 30);",
    }
    quad_collapsed = {
        "testbench": "assert(f_1(1) == 5); assert(f_1(2) == 5); assert(f_1(3) == 5);",
    }
    val_distinct = SIGNAL_DERIVERS["discrimination_conclusiveness"](quad_distinct)
    val_collapsed = SIGNAL_DERIVERS["discrimination_conclusiveness"](quad_collapsed)
    # Distinct expecteds: max-discriminating → POC returns 1.0
    assert val_distinct == 1.0
    # Collapsed expecteds: minimally-discriminating → POC returns 1/3
    assert abs(val_collapsed - 1/3) < 0.01


def test_composition_depth_detection_warn_silent_on_genuine_compose_sample():
    """Per lead T15:45Z executable detection: genuine compose() output has
    BOTH topic-K and structural carry_N → NO warning emitted. The detection
    only fires on the untrusted-composition-source case (topic-K without
    structural-K). Verifies the warn is targeted, not noisy."""
    import warnings as _warnings
    quad_genuine = {
        "topic": "Compositional Pipelines: depth-3 primitive composition",
        "code": ("int f_1(int seed) {\n"
                 "    int carry_0 = seed;\n"
                 "    int carry_1 = carry_0 + 1;\n"
                 "    int carry_2 = carry_1 * 2;\n"
                 "    int carry_3 = carry_2 - 3;\n"
                 "    return carry_3;\n"
                 "}\n"),
    }
    with _warnings.catch_warnings(record=True) as recwarn:
        _warnings.simplefilter("always")
        val = SIGNAL_DERIVERS["composition_depth"](quad_genuine)
    assert val == 0.3
    spoof_warns = [w for w in recwarn if "untrusted-composition-source" in str(w.message)]
    assert len(spoof_warns) == 0, (
        "Detection must NOT fire on genuine compose() output (both topic-K "
        "and structural carry_N present). Got: "
        + repr([str(w.message) for w in spoof_warns]))


def test_composition_depth_detection_warn_silent_on_non_composition_sample():
    """Per lead T15:45Z executable detection: non-composition samples (no
    topic-K + no structural carry_N) → NO warning emitted. POC fallback path
    is silent — only the explicit untrusted-source case (topic-K without
    structural) triggers detection."""
    import warnings as _warnings
    quad_non_composition = {
        "topic": "Sorting: Sorts and Searches",
        "code": ("static int helper1(int x) { return x; }\n"
                 "int f_1(int seed) { return helper1(seed); }\n"),
    }
    with _warnings.catch_warnings(record=True) as recwarn:
        _warnings.simplefilter("always")
        val = SIGNAL_DERIVERS["composition_depth"](quad_non_composition)
    assert val == 0.1  # 1 helper / 10
    spoof_warns = [w for w in recwarn if "untrusted-composition-source" in str(w.message)]
    assert len(spoof_warns) == 0, (
        "Detection must NOT fire on non-composition samples (no topic-K + "
        "no structural carry_N). Got: "
        + repr([str(w.message) for w in spoof_warns]))


def test_composition_depth_genuine_compose_sample_via_cross_verify():
    """Per c-strict T00:14Z MED rewrite + codex T04:42Z MED anti-spoof close
    (sp 28th-pass): genuine compose() samples emit BOTH topic + structural
    `carry_N` declarations. The MIN(topic_K, structural_K) cross-verify
    returns the verified depth.

    Emulates compose() output structure: topic "depth-K" + code with
    carry_0 ... carry_K threading."""
    # Synthetic compose-like K=3 sample (topic + structural both at K=3)
    quad_d3 = {
        "topic": "Compositional Pipelines: depth-3 primitive composition",
        "code": ("int f_1(int seed) {\n"
                 "    int carry_0 = seed;\n"
                 "    int carry_1 = carry_0 + 1;\n"
                 "    int carry_2 = carry_1 * 2;\n"
                 "    int carry_3 = carry_2 - 3;\n"
                 "    return carry_3;\n"
                 "}\n"),
    }
    val_d3 = SIGNAL_DERIVERS["composition_depth"](quad_d3)
    assert val_d3 == 0.3, "depth-3 cross-verified should yield 0.3; got " + repr(val_d3)

    # K=10+ clamps to 1.0; emulate carry_0..carry_10
    code_d10 = "int f_1(int seed) {\n"
    code_d10 += "    int carry_0 = seed;\n"
    for k in range(1, 11):
        code_d10 += f"    int carry_{k} = carry_{k-1} + 1;\n"
    code_d10 += "    return carry_10;\n}\n"
    quad_d10 = {
        "topic": "Compositional Pipelines: depth-10 primitive composition",
        "code": code_d10,
    }
    val_d10 = SIGNAL_DERIVERS["composition_depth"](quad_d10)
    assert val_d10 == 1.0, "depth-10 cross-verified should clamp to 1.0; got " + repr(val_d10)


def test_composition_depth_anti_spoof_rejects_faked_topic():
    """Per codex T04:42Z MED via sp 28th-pass + lead T15:45Z executable
    detection: a producer faking topic depth-K WITHOUT structural carry_N
    markers gets:
      (1) signal value = POC fallback (val=0.0 here; no helpers either)
      (2) a UserWarning emitted at stamp time — closes codex's "detection
          not executable" MED on 89defdc; makes the §10.3 detection
          criterion AUTOMATIC at stamp time rather than policy-only
    """
    # Spoofed topic claiming depth-10 BUT simple code with no carry_N + no helpers
    quad_spoofed = {
        "topic": "Compositional Pipelines: depth-10 primitive composition",
        "code": "int f_1(int seed) { return seed * 2; }",  # no carry_N, no helpers
    }
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as recwarn:
        _warnings.simplefilter("always")
        val = SIGNAL_DERIVERS["composition_depth"](quad_spoofed)
    # Value behavior unchanged (POC fallback = 0.0)
    assert val == 0.0, (
        "Anti-spoof: faked topic with no carry_N structure should NOT yield "
        "high depth. Got: " + repr(val))
    # Lead T15:45Z executable detection: WARN emitted at stamp time
    spoof_warns = [w for w in recwarn if "untrusted-composition-source" in str(w.message)]
    assert len(spoof_warns) >= 1, (
        "Lead T15:45Z: detection criterion must be CODE-ENFORCED — a "
        "depth-K topic without structural carry_N markers must emit a "
        "UserWarning identifying the §10.3 detection trigger. Got warns: "
        + repr([str(w.message) for w in recwarn]))
    assert "depth-10" in str(spoof_warns[0].message)
    assert "spec §10.3" in str(spoof_warns[0].message)


def test_composition_depth_cross_verify_takes_min_when_topic_inflated():
    """Defensive: when topic claims depth-K1 but structural shows depth-K2
    with K1 > K2 (producer over-claims), MIN forces the verified-bounded
    structural depth. Anti-spoof at the partial-inflation case."""
    # Topic claims depth-10 but only 3 carry_N declarations (genuine depth=3)
    code = ("int f_1(int seed) {\n"
            "    int carry_0 = seed;\n"
            "    int carry_1 = carry_0 + 1;\n"
            "    int carry_2 = carry_1 * 2;\n"
            "    int carry_3 = carry_2 - 3;\n"
            "    return carry_3;\n"
            "}\n")
    quad = {
        "topic": "Compositional Pipelines: depth-10 primitive composition",
        "code": code,
    }
    val = SIGNAL_DERIVERS["composition_depth"](quad)
    # MIN(10, 3) = 3 → 0.3
    assert val == 0.3, (
        "Cross-verify MIN: topic=10 + structural=3 → MIN=3 → 0.3; got " + repr(val))


def test_composition_depth_structural_only_when_topic_format_differs():
    """When code has carry_N markers but topic doesn't match the depth-K
    pattern (e.g., genuine compose() with a topic format change), the
    structural depth alone is used."""
    code = ("int f_1(int seed) {\n"
            "    int carry_0 = seed;\n"
            "    int carry_1 = carry_0 + 1;\n"
            "    int carry_2 = carry_1 * 2;\n"
            "    int carry_3 = carry_2 * 3;\n"
            "    int carry_4 = carry_3 - 4;\n"
            "    int carry_5 = carry_4 + 5;\n"
            "    return carry_5;\n"
            "}\n")
    quad = {
        "topic": "Different topic format without depth marker",
        "code": code,
    }
    val = SIGNAL_DERIVERS["composition_depth"](quad)
    # structural_K = 5; no topic_K → return 5/10 = 0.5
    assert val == 0.5, (
        "Structural-only path: no topic K + carry_5 → 0.5; got " + repr(val))


def test_composition_depth_falls_back_to_poc_when_no_compose_markers():
    """Non-composition topic + no carry_N markers → POC helper-function-
    count heuristic. Back-compat with existing non-composition samples."""
    quad = {
        "topic": "Sorting: Sorts and Searches",
        "code": ("static int helper1(int x) { return x; }\n"
                 "static int helper2(int x) { return x; }\n"
                 "int f_1(int seed) { return helper2(helper1(seed)); }\n"),
    }
    val = SIGNAL_DERIVERS["composition_depth"](quad)
    # No carry_N + no topic match → POC helper-count: 2/10 = 0.2
    assert val == 0.2, "POC fallback: 2 helpers → 0.2; got " + repr(val)


def test_misra_poc_deprecated_default_weight_is_zero():
    """Per lead T13:45Z MISRA disposition: misra_rule_count is POC-DEPRECATED;
    default weight is 0.0 so it contributes nothing to the aggregate scalar.
    Deriver still registered + still derives a value (back-compat for operators
    who explicitly weight it), but defaults zero it out."""
    assert DEFAULT_SIGNAL_WEIGHTS["misra_rule_count"] == 0.0, (
        "Per lead T13:45Z: misra default weight is 0.0 (POC-deprecated). "
        "Got: " + repr(DEFAULT_SIGNAL_WEIGHTS["misra_rule_count"]))


def test_misra_explicit_weight_still_consumed_back_compat():
    """Back-compat: operators who explicitly weight misra_rule_count get it
    consumed in the aggregate. Deriver still registered + functional."""
    explicit_weights = {
        "discrimination_strength": 0.0,
        "mutation_kill_rate": 0.0,
        "discrimination_conclusiveness": 0.25,
        "misra_rule_count":              0.25,
        "signature_complexity":          0.25,
        "composition_depth":             0.25,
    }
    stamp = compute_difficulty_from_structure(_COMPLEX_QUAD, signal_weights=explicit_weights)
    assert stamp.signals["misra_rule_count"] > 0.0


def test_three_core_signals_dominate_under_default_weights():
    """Under DEFAULT_SIGNAL_WEIGHTS (0.34 + 0.33 + 0.33 + 0.0), the aggregate
    scalar is computed from the 3 core signals only. The 3 core weights sum
    to 1.0 (MISRA at 0.0)."""
    core_weight_sum = (DEFAULT_SIGNAL_WEIGHTS["discrimination_conclusiveness"]
                       + DEFAULT_SIGNAL_WEIGHTS["signature_complexity"]
                       + DEFAULT_SIGNAL_WEIGHTS["composition_depth"])
    assert abs(core_weight_sum - 1.0) < 1e-6


# --------------------------------------------------------------------------- #
# discrimination_strength (Strategy 2, spec §8) — gate-emitted graded count    #
# --------------------------------------------------------------------------- #
def test_discrimination_strength_registered_and_default_zero():
    """The Strategy-2 axis is registered + defaults to weight 0.0 (opt-in; the
    default scalar is unchanged)."""
    assert "discrimination_strength" in SIGNAL_DERIVERS
    assert DEFAULT_SIGNAL_WEIGHTS["discrimination_strength"] == 0.0


def test_discrimination_strength_reads_gate_emitted_count():
    """Reads verification.discrimination_strength (the gate-emitted distinct-output
    count), normalized count-aligned min(count, 10)/10 — admitted floor 2 -> 0.2."""
    deriver = SIGNAL_DERIVERS["discrimination_strength"]
    base = {"quadruplet": {"testbench": ""}}
    assert deriver({**base, "verification": {"discrimination_strength": 2}}) == 0.2
    assert deriver({**base, "verification": {"discrimination_strength": 5}}) == 0.5
    assert deriver({**base, "verification": {"discrimination_strength": 10}}) == 1.0
    assert deriver({**base, "verification": {"discrimination_strength": 15}}) == 1.0  # capped


def test_discrimination_strength_strict_value_contract_falls_back():
    """A bool (int subclass, NOT a valid count) or a negative/non-int
    discrimination_strength is treated as ABSENT -> POC testbench-parse fallback,
    same discipline as discrimination_conclusiveness's strict-value contract."""
    deriver = SIGNAL_DERIVERS["discrimination_strength"]
    tb = "assert(f(0)==2); assert(f(1)==5); assert(f(2)==9);"   # 3 distinct expecteds
    quad = {"quadruplet": {"testbench": tb}}
    assert deriver({**quad, "verification": {"discrimination_strength": True}}) == 0.3   # bool -> fallback
    assert deriver({**quad, "verification": {"discrimination_strength": -1}}) == 0.3     # negative -> fallback
    assert deriver(quad) == 0.3                                                          # absent -> fallback


def test_discrimination_strength_as_strategy2_difficulty_axis():
    """Stamping under Strategy-2 weights {discrimination_strength: 1.0, others: 0}
    makes difficulty.scalar == the count-normalized discrimination strength — the
    gate-emitted, gate-null-space difficulty gradient (spec §8)."""
    weights = {"discrimination_strength": 1.0, "discrimination_conclusiveness": 0.0,
               "signature_complexity": 0.0, "composition_depth": 0.0, "misra_rule_count": 0.0,
               "mutation_kill_rate": 0.0}
    sample = {"quadruplet": {"testbench": "", "code": ""},
              "verification": {"discrimination_strength": 4}}
    stamp = compute_difficulty_from_structure(sample, signal_weights=weights)
    assert stamp.scalar == 0.4


def test_mutation_kill_rate_registered_and_default_zero():
    """The strong axis (spec §9) is registered + defaults to weight 0.0 (opt-in; default scalar unchanged)."""
    assert "mutation_kill_rate" in SIGNAL_DERIVERS
    assert DEFAULT_SIGNAL_WEIGHTS["mutation_kill_rate"] == 0.0


def test_mutation_kill_rate_reads_gate_value():
    """Reads verification.mutation_kill_rate (already a [0,1] ratio kills/attempts) verbatim — no rescale."""
    deriver = SIGNAL_DERIVERS["mutation_kill_rate"]
    base = {"quadruplet": {"testbench": "", "code": ""}}
    assert deriver({**base, "verification": {"mutation_kill_rate": 0.0}}) == 0.0
    assert deriver({**base, "verification": {"mutation_kill_rate": 0.25}}) == 0.25
    assert deriver({**base, "verification": {"mutation_kill_rate": 1.0}}) == 1.0


def test_mutation_kill_rate_strict_value_contract_floors_to_zero():
    """A bool (int subclass, NOT a valid rate), None, non-numeric, or out-of-range value is ABSENT -> 0.0
    floor (unstamped / inconclusive samples score at floor, don't disrupt the bucketer)."""
    deriver = SIGNAL_DERIVERS["mutation_kill_rate"]
    base = {"quadruplet": {"testbench": "", "code": ""}}
    assert deriver({**base, "verification": {"mutation_kill_rate": True}}) == 0.0   # bool -> floor
    assert deriver({**base, "verification": {"mutation_kill_rate": 1.5}}) == 0.0    # out-of-range -> floor
    assert deriver({**base, "verification": {"mutation_kill_rate": None}}) == 0.0   # None -> floor
    assert deriver(base) == 0.0                                                     # absent -> floor


def test_mutation_kill_rate_as_strong_difficulty_axis():
    """Stamping under strong-axis weights {mutation_kill_rate: 1.0, others: 0} makes difficulty.scalar ==
    the gate-fixed-mutant kill_rate — the producer-ungameable difficulty gradient (spec §9)."""
    weights = {k: 0.0 for k in SIGNAL_DERIVERS}
    weights["mutation_kill_rate"] = 1.0
    sample = {"quadruplet": {"testbench": "", "code": ""},
              "verification": {"mutation_kill_rate": 0.571}}
    stamp = compute_difficulty_from_structure(sample, signal_weights=weights)
    assert stamp.scalar == 0.571


def test_compute_difficulty_consumes_verification_discrimination_via_sample():
    """End-to-end: compute_difficulty_from_structure on a sample with
    verification.discrimination uses the verifier-bounded discrimination
    signal, not the POC testbench-parse path."""
    quad = {
        "code": "int f_1(int seed) { return seed * 2; }",
        "testbench": "assert(f_1(1) == 2); assert(f_1(2) == 4);",
        "topic": "arithmetic",
    }
    sample_conclusive = {
        "quadruplet": quad,
        "verification": {
            "success": True,
            "discrimination": {"conclusive": True, "discriminates": True, "errors": []},
        },
    }
    sample_inconclusive = {
        "quadruplet": quad,
        "verification": {
            "success": True,
            "discrimination": {"conclusive": False, "discriminates": True, "errors": []},
        },
    }
    stamp_conclusive = compute_difficulty_from_structure(sample_conclusive)
    stamp_inconclusive = compute_difficulty_from_structure(sample_inconclusive)
    assert stamp_conclusive.signals["discrimination_conclusiveness"] == 1.0
    assert stamp_inconclusive.signals["discrimination_conclusiveness"] == 0.5
    assert stamp_conclusive.scalar > stamp_inconclusive.scalar, (
        "Conclusive verification should produce higher aggregate scalar via "
        "the verifier-bounded discrimination_conclusiveness path")
