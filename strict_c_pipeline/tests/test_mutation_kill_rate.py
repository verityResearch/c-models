"""Tests for compute_mutation_kill_rate (sp track iter_3 Phase 7).

Constructed synthetic code is benign and trusted -- host verification (no sandbox).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.verification.engine import VerificationEngine
from src.verification.mutation_kill_rate import compute_mutation_kill_rate, _extract_entry_fn


V = VerificationEngine(container_mode=False)


# -- discriminating sample: testbench pins TWO distinct outputs of an arithmetic function --
ADD_CODE = """\
#include <stdlib.h>

int add(int a, int b) {
    return a + b;
}
"""
ADD_TB = """\
#include <assert.h>
int add(int a, int b);
int main(void) {
    assert(add(2, 3) == 5);
    assert(add(0, 0) == 0);
    return 0;
}
"""


# -- tautological sample: testbench asserts only one pin of a constant function --
CONST_CODE = """\
int const_42(void) {
    return 42;
}
"""
CONST_TB = """\
#include <assert.h>
int const_42(void);
int main(void) {
    assert(const_42() == 42);
    return 0;
}
"""


# -- helpers --
def _is_toolchain_available():
    mode, _ = V._verdict_toolchain()
    return mode != "none"


pytestmark = pytest.mark.skipif(
    not _is_toolchain_available(),
    reason="no gcc/container toolchain available -- compute_mutation_kill_rate needs a real verdict toolchain",
)


# -- entry-fn extraction (regex-only, no toolchain) --
def test_extract_entry_fn_picks_first_non_stdlib_call():
    assert _extract_entry_fn(ADD_TB) == "add"
    assert _extract_entry_fn(CONST_TB) == "const_42"
    assert _extract_entry_fn("") == ""
    # main and assert are skipped
    assert _extract_entry_fn("int main(void){assert(foo()==1);return 0;}") == "foo"


# -- discriminating sample: every measurable mutation kills --
def test_discriminating_sample_full_kill():
    """add(2,3)==5 + add(0,0)==0 pins two distinct outputs. Expect:
    - trap: 1 target (add); --wrap returns the first-call constant (5); assert(add(0,0)==0)
      fails because the wrapped fn returns 5 -> trap_kill = 1
    - off_by_one: 'return a + b;' -> 'return (a + b) + 1;'; add(2,3) returns 6 != 5 -> kill
    - wrong_arith: '+' -> '*'; add(2,3) returns 6 != 5 -> kill
    Both mutators apply, both kill. kill_rate = (1 + 2) / (1 + 2) = 1.0.
    """
    result = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ADD_TB})
    assert result["conclusive"], result
    assert result["trap_attempts"] == 1
    assert result["trap_kills"] == 1
    assert result["mutators_applied"] == 2
    assert result["mutator_kills"] == 2
    assert result["mutator_no_ops"] == 0
    assert result["mutator_compile_fails"] == 0
    assert result["kill_rate"] == pytest.approx(1.0)
    assert result["mutation_outcomes"] == {
        "collapse_trap_all_targets": {
            "killed": True,
            "conclusive": True,
            "failure_kind": "testbench_rejection",
            "attempts": 1,
            "kills": 1,
        },
        "off_by_one": {
            "killed": True,
            "conclusive": True,
            "failure_kind": "testbench_rejection",
        },
        "wrong_arithmetic_op": {
            "killed": True,
            "conclusive": True,
            "failure_kind": "testbench_rejection",
        },
    }


# -- tautological sample: trap survives, only one mutator applies and kills --
def test_tautological_sample_partial_kill():
    """const_42()==42 pins only one output. Expect:
    - trap: 1 target (const_42); --wrap returns the first-call constant (42); assert(42==42)
      still passes -> trap_survive (trap_kills=0, trap_attempts=1)
    - off_by_one: 'return 42;' -> 'return (42) + 1;' returns 43 != 42 -> kill
    - wrong_arith: no '+' or '*' op -> mutate_code returns identical -> no-op
    kill_rate = (0 + 1) / (1 + 1) = 0.5.
    """
    result = compute_mutation_kill_rate(V, {"code": CONST_CODE, "testbench": CONST_TB})
    assert result["conclusive"], result
    assert result["trap_attempts"] == 1
    assert result["trap_kills"] == 0
    assert result["mutators_applied"] == 1
    assert result["mutator_kills"] == 1
    assert result["mutator_no_ops"] == 1
    assert result["kill_rate"] == pytest.approx(0.5)


# -- missing inputs are inconclusive --
def test_missing_testbench_inconclusive():
    result = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ""})
    assert result["conclusive"] is False
    assert result["kill_rate"] is None
    assert any("missing" in e for e in result["errors"])


def test_missing_code_inconclusive():
    result = compute_mutation_kill_rate(V, {"code": "", "testbench": ADD_TB})
    assert result["conclusive"] is False
    assert result["kill_rate"] is None


# -- ordering across two samples: discriminating > tautological --
def test_discrimination_orders_kill_rate():
    """The discriminating sample's kill_rate must exceed the tautological one's. This is the
    LOAD-BEARING invariant: kill_rate is the difficulty signal, so harder/more-discriminating
    testbenches must score higher."""
    add_r = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ADD_TB})
    const_r = compute_mutation_kill_rate(V, {"code": CONST_CODE, "testbench": CONST_TB})
    assert add_r["conclusive"] and const_r["conclusive"]
    assert add_r["kill_rate"] > const_r["kill_rate"], (add_r["kill_rate"], const_r["kill_rate"])


# -- codex HIGH 1 regression: prototype-declared-but-uncalled fn must NOT be a trap target --
def test_called_in_asserts_excludes_unused_prototypes():
    """A multi-fn testbench that declares f1+f2 as prototypes but asserts ONLY on f2 (skipping
    the composition entirely) should give trap targets = {f2}, NOT {f1, f2}. Pre-fix the
    whole-testbench regex saw both prototypes; asserts-scoped discovery sees only f2.
    """
    from src.verification.engine import _called_in_asserts
    tb_proto_only_f1 = """\
#include <assert.h>
int f1(int x);     /* declared but never called */
int f2(int y);
int main(void) {
    assert(f2(7) == 14);
    assert(f2(8) == 16);
    return 0;
}
"""
    called = _called_in_asserts(tb_proto_only_f1)
    assert "f2" in called, called
    assert "f1" not in called, called  # the regression: f1 must NOT be picked up


def test_called_in_asserts_preserves_nested_composition():
    """For a well-formed (C) sample with prototypes + a nested-composition assert, every nested
    call name appears in the called set (the trap should still target all K)."""
    from src.verification.engine import _called_in_asserts
    tb = """\
#include <assert.h>
int f1(int seed);
int f2(int s, int y);
int f3(int s, int y);
int main(void) {
    assert(f3(1, f2(1, f1(1))) == 10);
    return 0;
}
"""
    called = _called_in_asserts(tb)
    assert {"f1", "f2", "f3"} <= called, called


def test_called_in_executable_captures_pre_assert_calls():
    """codex MED-HIGH 1 @663ad1d regression: a fn called in main's body BEFORE the assert (e.g.,
    `int x = f1(5); assert(f2(x) == ...);`) must be in the called set. The initial asserts-only
    fix missed pre-assert calls; the function-body-scoped version captures them while still
    excluding prototype declarations."""
    from src.verification.engine import _called_in_executable
    tb_pre_assert_call = """\
#include <assert.h>
int f1(int seed);     /* prototype only */
int f2(int x);        /* prototype only */
int main(void) {
    int x = f1(5);            /* call in main's body, NOT in an assert */
    assert(f2(x) == 11);
    return 0;
}
"""
    called = _called_in_executable(tb_pre_assert_call)
    # Both f1 (pre-assert) and f2 (in-assert) must be in the called set.
    assert "f1" in called, called
    assert "f2" in called, called
    # Prototypes alone (top-level `;`-terminated decls) still don't pollute the set.
    # Build a control: an unused-prototype-only testbench should NOT include the unused name.
    tb_unused_proto = """\
#include <assert.h>
int unused_proto(int);    /* declared, never called */
int f2(int x);
int main(void) {
    assert(f2(1) == 2);
    return 0;
}
"""
    called2 = _called_in_executable(tb_unused_proto)
    assert "f2" in called2, called2
    assert "unused_proto" not in called2, called2


# -- codex HIGH 2 regression: MUTATORS target the INNERMOST call, not first prototype --
def test_innermost_assert_call_returns_deepest_nested():
    """For a K-chain composition assertion, _innermost_assert_call must return the deepest call
    name (f1 in our convention), regardless of prototype-declaration order at the top of the
    testbench. This is the codex HIGH 2 fix: pre-fix _extract_entry_fn returned f1 by accident
    of prototype-first ordering; post-fix it returns f1 deterministically by parsing."""
    from src.verification.mutation_kill_rate import _innermost_assert_call
    tb_prototype_order_reversed = """\
#include <assert.h>
int fK(int s, int y);       /* outermost in chain, FIRST in prototype list */
int f2(int s, int y);
int f1(int seed);           /* innermost in chain, LAST in prototype list */
int main(void) {
    assert(fK(1, f2(1, f1(1))) == 10);
    return 0;
}
"""
    name = _innermost_assert_call(tb_prototype_order_reversed)
    # Deepest in the assert LHS is f1 (depth 2: inside f2, inside fK).
    assert name == "f1", f"expected f1 (deepest in assert LHS), got {name!r}"


def test_innermost_assert_call_single_fn_unchanged():
    """For a single-fn testbench (existing corpus shape), innermost == only-call. No behavior
    change vs the prior _extract_entry_fn for single-fn samples."""
    from src.verification.mutation_kill_rate import _innermost_assert_call
    assert _innermost_assert_call(ADD_TB) == "add"
    assert _innermost_assert_call(CONST_TB) == "const_42"


# -- codex MED 3 regression: partial trap_inconclusive must NOT promote to conclusive --
def test_partial_inconclusive_does_not_promote_to_conclusive(monkeypatch):
    """If any trap target returned None (build/exec error), the whole result must be marked
    conclusive=False — a partial measurement is not a verdict. Pre-fix, total_attempts>0 was
    sufficient; post-fix, trap_inconclusive==0 is also required."""
    # Patch _collapse_trap_passes to return None (inconclusive) for the first target, True for
    # any subsequent (so we still get one scored attempt + one inconclusive).
    real_collapse = V._collapse_trap_passes
    call_count = {"n": 0}

    def patched(self, code, testbench, targets, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return None  # inconclusive on first target
        return real_collapse(code, testbench, targets, *args, **kwargs)

    # Use ADD_CODE which has 1 trap target; patch to make that one inconclusive
    # then add a second pseudo-target via a multi-target sample. Simpler: monkey-patch a 2-target
    # case via a custom code with two called fns.
    multi_code = """\
int add(int a, int b) { return a + b; }
int neg(int x) { return -x; }
"""
    multi_tb = """\
#include <assert.h>
int add(int a, int b);
int neg(int x);
int main(void) {
    assert(add(2, 3) == 5);
    assert(neg(4) == -4);
    return 0;
}
"""
    monkeypatch.setattr(type(V), "_collapse_trap_passes", patched)
    result = compute_mutation_kill_rate(V, {"code": multi_code, "testbench": multi_tb})
    assert result["trap_inconclusive"] >= 1, result
    # Must be non-conclusive even though some attempts scored
    assert result["conclusive"] is False, result


def test_runtime_infra_trap_result_is_not_counted_as_kill(monkeypatch):
    def patched(self, code, testbench, targets, *args, **kwargs):
        return "infra_error"

    monkeypatch.setattr(type(V), "_collapse_trap_passes", patched)
    result = compute_mutation_kill_rate(V, {"code": CONST_CODE, "testbench": CONST_TB})
    assert result["trap_attempts"] == 0, result
    assert result["trap_kills"] == 0, result
    assert result["trap_inconclusive"] == 1, result
    assert result["conclusive"] is False, result


# -- codex MED 2 (@f33bf48 audit) regression: mutator mutate_code exception must NOT promote to conclusive --
def test_mutator_exception_does_not_promote_to_conclusive(monkeypatch):
    """If a mutator's mutate_code raises (e.g., RuntimeError on malformed input), the prior code
    appended the exception to errors but the conclusive predicate's `_partial_signals` tuple
    didn't include 'raised', so a sample with a scored trap + a crashed mutator could return
    conclusive=True. The fix counts the exception in `mutator_exceptions` and gates conclusive on
    it being zero — a crashed mutator is a missing measurement, not a no-op or compile-fail."""
    from scripts.mutation_library import OffByOneMutator

    real_mutate_code = OffByOneMutator.mutate_code

    def raising_mutate_code(self, ctx, original_code):
        raise RuntimeError("boom")

    monkeypatch.setattr(OffByOneMutator, "mutate_code", raising_mutate_code)
    result = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ADD_TB})
    # The trap side still scores (1/1); the wrong_arith mutator still applies; the off_by_one
    # mutator raises. So total_attempts > 0 (trap + wrong_arith) AND mutator_exceptions == 1.
    assert result["trap_attempts"] >= 1, result
    assert result["mutator_exceptions"] >= 1, result
    # Must be non-conclusive despite the scored attempts.
    assert result["conclusive"] is False, result
    # The exception text is preserved in errors for diagnostic visibility.
    assert any("raised" in e for e in result["errors"]), result["errors"]
    # Restore (monkeypatch already does, but explicit for clarity)
    monkeypatch.setattr(OffByOneMutator, "mutate_code", real_mutate_code)


# -- sp audit @eea8bca (2026-07-03): static_analysis is NOT a compile-fail. A mutant that COMPILES but
#    trips -fanalyzer never reached the testbench, so the sample's testbench did not produce the kill;
#    counting it as mutator_compile_fails (dropped from the denominator) over-credits the testbench and
#    inflates kill_rate. The fix routes static_analysis to mutators_applied (a survivor in the denominator);
#    only genuine `compilation` failures (invalid C the mutator produced) stay in mutator_compile_fails.
def test_static_analysis_mutant_counts_as_survivor_not_compile_fail(monkeypatch):
    from src.verification import mutation_kill_rate as MKR

    real_verify = V.verify_c_code

    def sa_verify(code, testbench, *args, **kwargs):
        # original code compiles clean; any MUTATED code trips -fanalyzer (compiles, SA-flagged)
        if code.strip() == ADD_CODE.strip():
            return real_verify(code, testbench, *args, **kwargs)
        return {"success": False, "failure_kind": "static_analysis"}

    monkeypatch.setattr(V, "verify_c_code", sa_verify)
    result = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ADD_TB})
    assert result["mutator_compile_fails"] == 0, result           # SA is not a compile-fail
    assert result["mutators_applied"] >= 1, result                # SA-flagged mutant is a survivor (denominator)
    assert result["mutator_kills"] == 0, result                   # the testbench did not kill it
    # sp revisit-trigger instrument: SA survivors are counted separately (subset of mutators_applied)
    assert result["mutator_static_analysis_survivors"] == result["mutators_applied"], result
    assert result["mutator_static_analysis_survivors"] >= 1, result


def test_compilation_failure_mutant_still_dropped_as_compile_fail(monkeypatch):
    real_verify = V.verify_c_code

    def compile_fail_verify(code, testbench, *args, **kwargs):
        if code.strip() == ADD_CODE.strip():
            return real_verify(code, testbench, *args, **kwargs)
        return {"success": False, "failure_kind": "compilation"}   # genuine invalid C from the mutator

    monkeypatch.setattr(V, "verify_c_code", compile_fail_verify)
    result = compute_mutation_kill_rate(V, {"code": ADD_CODE, "testbench": ADD_TB})
    assert result["mutator_compile_fails"] >= 1, result            # invalid C stays dropped
    # the compile-failed mutant must NOT inflate the applied/survivor count
    assert result["mutator_kills"] == 0, result
