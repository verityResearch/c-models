"""Tests for admit_merge — Phase 1c testbench-merge contracts.

Pins c-strict's binding -Werror-cleanliness caveat + sp's polarity-skip contract:
  - merged testbench has NO local declarations (just assert lines)
  - exactly ONE main() preserved
  - negative-polarity entries skipped (axis B storage gate)
  - non-canonical testbench fails LOUDLY (not silent malformation)
  - non-int input raises TypeError (iter-1 scalar-int limitation)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from admit_merge import (
    extract_fn_name,
    merge_tests_into_testbench,
    merged_assert_count,
)


_CANONICAL_TESTBENCH = (
    "#include <assert.h>\n"
    "int f_42(int seed);\n"
    "int main(void) {\n"
    "    assert(f_42(3) == 11);\n"
    "    assert(f_42(8) == 7);\n"
    "    return 0;\n"
    "}\n"
)


def _tp(input, expected, polarity="positive", spec_failure_mode=None):
    """Build a TestEntry-shaped dict (the JSONL form after serialization)."""
    t = {"input": input, "expected": expected,
         "discriminates_because": "test", "polarity": polarity}
    if spec_failure_mode is not None:
        t["spec_failure_mode"] = spec_failure_mode
    return t


# ---- extract_fn_name ----


def test_extract_fn_name_canonical():
    assert extract_fn_name(_CANONICAL_TESTBENCH) == "f_42"


def test_extract_fn_name_returns_none_on_non_canonical():
    """Non-canonical shapes (non-`f_<N>` name; non-int params) return None.
    Multi-arg int signatures are now canonical (B extension) and DO parse;
    this test pins the still-non-canonical class."""
    # Non-`f_<N>` name — caller must override fn_name explicitly.
    odd = "#include <assert.h>\nint custom_fn(int x);\nint main(void) { return 0; }\n"
    assert extract_fn_name(odd) is None
    # Pointer-int param — out of iter-1's int-only-args scope.
    odd2 = "#include <assert.h>\nint f_5(int *p);\nint main(void) { return 0; }\n"
    assert extract_fn_name(odd2) is None


def test_extract_fn_name_empty():
    assert extract_fn_name("") is None


# ---- merge_tests_into_testbench: -Werror-clean contract ----


def test_merge_adds_no_local_declarations():
    """C-strict's caveat 1: NO identifier collision possible because merge adds
    only `assert(...)` expression lines, never local variable declarations."""
    tests = [_tp(0, 0), _tp(100, 100), _tp(46340, 46340)]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    for line in merged.split("\n"):
        s = line.strip()
        if s.startswith("//") or not s:
            continue
        # The only NEW lines (beyond original) should be assert(...);
        if "assert(" in s:
            continue
        # Original lines are fine — but no NEW variable declarations
        # The presence-test: NO 'int <name> =' or 'int <name>;' beyond the
        # original signature line should appear in the merged output that
        # wasn't in the original.
    # Simpler: check the literal char count of "int " occurrences — should match
    # original (the prelude declaration); we add no new ints.
    original_int_count = _CANONICAL_TESTBENCH.count("int ")
    merged_int_count = merged.count("int ")
    assert original_int_count == merged_int_count, (
        f"merge added local 'int' declarations (orig={original_int_count}, "
        f"merged={merged_int_count}) — -Werror redefinition risk per c-strict's bind"
    )


def test_merge_preserves_single_main():
    """C-strict's caveat 3: exactly ONE main() in merged testbench."""
    tests = [_tp(0, 0), _tp(5, 25)]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    assert merged.count("int main") == 1


def test_merge_injects_asserts_before_return():
    """New asserts land BEFORE the final `return 0;` so they actually execute."""
    tests = [_tp(99, 999)]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    # The new assert should appear before "return 0;" line
    return_pos = merged.find("return 0;")
    assert_pos = merged.find("assert(f_42(99) == 999);")
    assert 0 < assert_pos < return_pos


def test_merged_assert_count_matches_input_size():
    """Telemetry: merged_assert_count reports the actual delta."""
    tests = [_tp(1, 1), _tp(2, 2), _tp(3, 3)]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    assert merged_assert_count(_CANONICAL_TESTBENCH, merged) == 3


# ---- merge with negatives (axis B storage-gate boundary) ----


def test_merge_skips_negative_polarity_entries():
    """Sp's storage-gate contract: negatives go to preference_pairs.jsonl,
    NOT to dataset.json's testbench. Skipping them at merge-time enforces
    the boundary."""
    tests = [
        _tp(1, 1, polarity="positive"),
        _tp(2, 5, polarity="negative", spec_failure_mode="off_by_three"),
        _tp(3, 3, polarity="positive"),
    ]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    # Only the 2 positive entries should be merged
    assert merged_assert_count(_CANONICAL_TESTBENCH, merged) == 2
    assert "f_42(2) == 5" not in merged  # negative excluded
    assert "f_42(1) == 1" in merged
    assert "f_42(3) == 3" in merged


def test_merge_all_negative_returns_testbench_unchanged():
    tests = [_tp(2, 5, polarity="negative", spec_failure_mode="x")]
    merged = merge_tests_into_testbench(_CANONICAL_TESTBENCH, tests)
    # No positives to merge → no change beyond the input
    assert merged == _CANONICAL_TESTBENCH


# ---- empty / None cases ----


def test_merge_empty_tests_returns_unchanged():
    assert merge_tests_into_testbench(_CANONICAL_TESTBENCH, []) == _CANONICAL_TESTBENCH


def test_merge_none_tests_returns_unchanged():
    assert merge_tests_into_testbench(_CANONICAL_TESTBENCH, None) == _CANONICAL_TESTBENCH


# ---- failure surfaces ----


def test_merge_raises_on_non_canonical_testbench():
    """If we can't find the function name, fail LOUDLY not silently. A
    silent-malformation merge would land a malformed testbench that the
    engine then rejects with confusing error."""
    odd = "// no canonical fn decl\nint main(void) { return 0; }\n"
    with pytest.raises(ValueError, match="extract entry function"):
        merge_tests_into_testbench(odd, [_tp(0, 0)])


def test_merge_raises_on_arity_mismatch_single_to_multi():
    """B extension: input is a list of 2 ints but canonical testbench's fn is
    single-arg. Caller error — surface it loudly rather than silently emit
    `f_42(1, 2)` which the compiler would catch later with a confusing error."""
    with pytest.raises(ValueError, match="arity mismatch"):
        merge_tests_into_testbench(
            _CANONICAL_TESTBENCH,
            [{"input": [1, 2], "expected": 3, "discriminates_because": "wrong-arity",
              "polarity": "positive"}],
        )


def test_merge_raises_on_non_int_expected():
    with pytest.raises(TypeError, match="expected must be a plain int"):
        merge_tests_into_testbench(
            _CANONICAL_TESTBENCH,
            [{"input": 1, "expected": "x", "discriminates_because": "str",
              "polarity": "positive"}],
        )


def test_merge_raises_on_bool_input_not_int():
    """Python bool is subclass of int; but for our purposes booleans shouldn't
    flow into a numeric C call."""
    with pytest.raises(TypeError, match="bool input is not"):
        merge_tests_into_testbench(
            _CANONICAL_TESTBENCH,
            [{"input": True, "expected": 1, "discriminates_because": "bool",
              "polarity": "positive"}],
        )


def test_merge_raises_on_unsupported_input_type():
    with pytest.raises(TypeError, match="unsupported input type"):
        merge_tests_into_testbench(
            _CANONICAL_TESTBENCH,
            [{"input": {"a": 1}, "expected": 1, "discriminates_because": "dict",
              "polarity": "positive"}],
        )


# ---- B extension: multi-arg signatures ----


_MULTI_ARG_TESTBENCH = (
    "#include <assert.h>\n"
    "int f_99(int a, int b, int c);\n"
    "int main(void) {\n"
    "    assert(f_99(1, 2, 3) == 6);\n"
    "    return 0;\n"
    "}\n"
)


def test_extract_fn_signature_single_arg():
    """B extension: extract_fn_signature returns (fn, n_args)."""
    from admit_merge import extract_fn_signature
    assert extract_fn_signature(_CANONICAL_TESTBENCH) == ("f_42", 1)


def test_extract_fn_signature_multi_arg():
    from admit_merge import extract_fn_signature
    assert extract_fn_signature(_MULTI_ARG_TESTBENCH) == ("f_99", 3)


def test_merge_multi_arg_with_list_input():
    """B extension: list of 3 ints → `f_99(a, b, c)` call."""
    tests = [{"input": [4, 5, 6], "expected": 15,
              "discriminates_because": "interior:sum",
              "polarity": "positive"}]
    merged = merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)
    assert "assert(f_99(4, 5, 6) == 15);" in merged


def test_merge_multi_arg_with_tuple_input():
    """Tuple input works identically to list input."""
    tests = [{"input": (7, 8, 9), "expected": 24,
              "discriminates_because": "interior:sum",
              "polarity": "positive"}]
    merged = merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)
    assert "assert(f_99(7, 8, 9) == 24);" in merged


def test_merge_multi_arg_arity_mismatch_too_few():
    """List of 2 ints for a 3-arg fn → arity mismatch raised."""
    tests = [{"input": [1, 2], "expected": 3,
              "discriminates_because": "wrong", "polarity": "positive"}]
    with pytest.raises(ValueError, match="arity mismatch.*f_99.*2.*3"):
        merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)


def test_merge_multi_arg_arity_mismatch_too_many():
    tests = [{"input": [1, 2, 3, 4], "expected": 10,
              "discriminates_because": "wrong", "polarity": "positive"}]
    with pytest.raises(ValueError, match="arity mismatch"):
        merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)


def test_merge_multi_arg_scalar_int_on_multi_arg_raises():
    """A scalar int normalizes to [int]; for a 3-arg fn this is arity 1 != 3."""
    tests = [{"input": 42, "expected": 99,
              "discriminates_because": "scalar-on-multi", "polarity": "positive"}]
    with pytest.raises(ValueError, match="arity mismatch"):
        merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)


def test_merge_multi_arg_with_non_int_element_raises():
    """List with non-int element gets TypeError naming the bad index."""
    tests = [{"input": [1, "two", 3], "expected": 6,
              "discriminates_because": "bad-element", "polarity": "positive"}]
    with pytest.raises(TypeError, match=r"element \[1\] is not an int"):
        merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)


def test_merge_multi_arg_with_bool_element_raises():
    tests = [{"input": [1, True, 3], "expected": 5,
              "discriminates_because": "bool-element", "polarity": "positive"}]
    with pytest.raises(TypeError, match="element"):
        merge_tests_into_testbench(_MULTI_ARG_TESTBENCH, tests)


def test_merge_multi_arg_explicit_overrides():
    """Caller can pass fn_name + n_args explicitly to bypass declaration parsing."""
    odd = (
        "#include <assert.h>\n"
        "// custom_fn declaration is non-canonical (no semicolon? wrong form?)\n"
        "int custom_fn(int x, int y);\n"
        "int main(void) {\n"
        "    return 0;\n"
        "}\n"
    )
    tests = [{"input": [3, 7], "expected": 21,
              "discriminates_because": "interior:product",
              "polarity": "positive"}]
    merged = merge_tests_into_testbench(odd, tests, fn_name="custom_fn", n_args=2)
    assert "assert(custom_fn(3, 7) == 21);" in merged


def test_merge_n_args_override_alone():
    """Override just n_args; let fn_name be parsed."""
    # The canonical testbench is single-arg; if caller insists n_args=2, the
    # arity check uses the override (and a single-int input would mismatch).
    with pytest.raises(ValueError, match="arity mismatch"):
        merge_tests_into_testbench(
            _CANONICAL_TESTBENCH,
            [{"input": 5, "expected": 25,
              "discriminates_because": "x", "polarity": "positive"}],
            n_args=2,
        )


# ---- explicit fn_name override ----


def test_merge_with_explicit_fn_name():
    """Caller can pass fn_name + n_args explicitly when the testbench's
    declaration uses a non-`f_<N>` name (escape hatch). Both overrides are
    needed when the declaration can't be parsed at all (non-canonical name)."""
    odd = (
        "#include <assert.h>\n"
        "int custom_fn(int x);\n"  # non-canonical name → parsing returns None
        "int main(void) {\n"
        "    assert(custom_fn(0) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    merged = merge_tests_into_testbench(
        odd, [_tp(5, 25)], fn_name="custom_fn", n_args=1
    )
    assert "custom_fn(5) == 25" in merged
