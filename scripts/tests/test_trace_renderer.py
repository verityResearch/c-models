"""Tests for trace_renderer — I-2 binding (trace-from-field SSOT) enforcement.

Pins:
  - byte-identity determinism (two renders of same inputs → identical output)
  - ONE <thought> block (no N-block emission for N tests)
  - testbench source NEVER appears in output (verification metadata gate)
  - producer_claim fields rendered when present, absent when missing
  - evidence ordering preserved (matches the field's list-order)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from trace_renderer import (
    assert_deterministic,
    render_thought,
)


def _se(verdict="admit", task_justified=True, evidence=("evidence A",),
        producer_claim=None):
    se = {
        "verdict": verdict,
        "task_justified": task_justified,
        "evidence": list(evidence),
        "errors": [],
    }
    if producer_claim is not None:
        se["producer_claim"] = dict(producer_claim)
    return se


def _t(input=1, expected=1, discriminates_because="interior:n=1", polarity="positive"):
    t = {"input": input, "expected": expected,
         "discriminates_because": discriminates_because, "polarity": polarity}
    return t


# ---- Determinism (the I-2 binding load-bearing test) ----


def test_render_thought_is_byte_deterministic():
    """Identical inputs MUST produce identical output bytes. Without this, the
    trace-from-field SSOT property doesn't hold (the SSOT-anchored derivation
    must be reproducible)."""
    se = _se(producer_claim={"type": "domain_narrowing",
                             "bound": "n <= 100", "rationale": "stays in range"})
    tests = [_t(0, 0, "boundary:n=0"), _t(50, 50, "interior:n=50"),
             _t(100, 100, "boundary:n=100")]
    a = render_thought(se, tests)
    b = render_thought(se, tests)
    assert a == b


def test_assert_deterministic_helper_passes_on_pure_renderer():
    se = _se()
    assert_deterministic(se, [_t()])  # no raise = ok


# ---- Single-block discipline (c-strict's §1b binding) ----


def test_single_thought_block_for_n_tests():
    """ONE pair of markers regardless of N tests. N blocks would muddy the
    'think-once-then-answer' structure the model learned."""
    se = _se()
    tests = [_t(input=i, expected=i, discriminates_because=f"i={i}") for i in range(10)]
    output = render_thought(se, tests)
    assert output.count("<think>") == 1
    assert output.count("</think>") == 1
    assert "<thought>" not in output


def test_markers_wrap_the_body():
    """The block starts with the open tag, ends with the close tag, and the
    body lives between them — no body outside the markers."""
    out = render_thought(_se(), [_t()])
    assert out.startswith("<think>\n")
    assert out.endswith("\n</think>")


# ---- Testbench source exclusion (spec.md §3.5) ----


def test_testbench_source_never_appears_in_output():
    """Even if a test entry carries a 'testbench' key (which it shouldn't —
    that's verification metadata), the renderer must NOT include it. Teaches
    the model NOT to reproduce testbench boilerplate."""
    se = _se()
    test_with_testbench_field = {
        **_t(),
        "testbench": "#include <assert.h>\nint main(void){assert(f(0)==0);return 0;}",
    }
    out = render_thought(se, [test_with_testbench_field])
    assert "#include" not in out
    assert "assert(" not in out
    assert "int main" not in out


# ---- spec_evidence body rendering ----


def test_evidence_ordering_preserved():
    """The trace's evidence list ordering must match the field's list-order
    exactly (SSOT invariant — trace = serialized view of field)."""
    se = _se(evidence=("first reason", "second reason", "third reason"))
    out = render_thought(se, None)
    first_pos = out.index("first reason")
    second_pos = out.index("second reason")
    third_pos = out.index("third reason")
    assert first_pos < second_pos < third_pos


def test_producer_claim_rendered_when_present():
    se = _se(producer_claim={
        "type": "domain_narrowing", "bound": "n <= 46340",
        "rationale": "INT_MAX/sqrt(2) ceiling",
    })
    out = render_thought(se, None)
    assert "domain_narrowing" in out
    assert "n <= 46340" in out
    assert "INT_MAX/sqrt(2) ceiling" in out


def test_producer_claim_absent_when_field_missing():
    se = _se()  # no producer_claim
    out = render_thought(se, None)
    assert "Producer claim" not in out


def test_verdict_and_task_justified_in_body():
    se = _se(verdict="admit", task_justified=True, evidence=["e"])
    out = render_thought(se, None)
    assert "admit" in out
    assert "task_justified=True" in out


# ---- Per-test rendering ----


def test_test_input_expected_rendered():
    se = _se()
    tests = [_t(input=42, expected=99, discriminates_because="interior:n=42")]
    out = render_thought(se, tests)
    assert "42" in out
    assert "99" in out
    assert "interior:n=42" in out


def test_per_test_count_singular_pluralized():
    """Cosmetic but visible: '1 test' vs '5 tests'."""
    out_one = render_thought(_se(), [_t()])
    assert "1 test" in out_one
    assert "1 tests" not in out_one
    out_many = render_thought(_se(), [_t(), _t(), _t(), _t(), _t()])
    assert "5 tests" in out_many


def test_negative_polarity_tagged_in_render():
    """B-side negatives (iter-2) carry polarity='negative'; if such an entry
    leaks into a trace render, surface it honestly rather than rendering it
    as if positive."""
    se = _se()
    negative_test = {
        "input": 5, "expected": 6,
        "discriminates_because": "off-by-one",
        "polarity": "negative",
        "spec_failure_mode": "off_by_one",
    }
    out = render_thought(se, [negative_test])
    assert "polarity=negative" in out


# ---- None / empty handling ----


def test_render_with_none_spec_evidence_only_tests():
    out = render_thought(None, [_t()])
    assert "<think>" in out
    assert "</think>" in out


def test_render_with_none_tests_only_spec_evidence():
    out = render_thought(_se(), None)
    assert "<think>" in out


def test_render_with_both_none_emits_empty_marker_block():
    """A no-evidence / no-tests sample still emits the marker pair so the
    consumer sees the contract is intact; body explains there's nothing to say."""
    out = render_thought(None, None)
    assert "<think>" in out
    assert "</think>" in out
    assert "(no producer reasoning field" in out
