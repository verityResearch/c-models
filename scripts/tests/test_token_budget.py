"""Tests for token_budget — producer-side I-1 prevention contract.

Pins the estimation envelope + budget-check semantics that family-vet relies on.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from token_budget import (
    DEFAULT_BUDGET_TOKENS,
    BudgetError,
    assert_within_budget,
    estimate_sample_tokens,
    estimate_text_tokens,
    within_budget,
)


def test_default_budget_under_seq_len_with_headroom():
    # The default budget must leave 32-token headroom under the active scale7000
    # seq_len lane, so budget = 3072 - 32 = 3040.
    assert DEFAULT_BUDGET_TOKENS == 3040


def test_empty_text_is_one_token():
    # The +1 in estimate_text_tokens accounts for the typical EOS/wrap token an
    # encoder appends; an empty string still counts as 1 conservatively.
    assert estimate_text_tokens("") == 1


def test_heuristic_within_envelope():
    # 300-char text at 3 chars/token + 1 wrap ≈ 101. Conservative overcount is fine;
    # under-counting would silently let over-budget samples through.
    text = "x" * 300
    estimated = estimate_text_tokens(text)
    assert estimated >= 100, f"heuristic should overcount (got {estimated})"
    assert estimated <= 110, f"heuristic should not wildly overcount (got {estimated})"


def test_tokenizer_overrides_heuristic_when_provided():
    class FakeTokenizer:
        def encode(self, text):
            return [0] * 42  # always 42 tokens regardless of text

    assert estimate_text_tokens("anything", tokenizer=FakeTokenizer()) == 42
    # Without tokenizer: heuristic.
    assert estimate_text_tokens("anything") != 42


def test_estimate_sample_tokens_matches_sft_instruction_response_text():
    class CharTokenizer:
        def encode(self, text):
            return list(text)

    quad = {
        "instruction": "i" * 30,
        "reasoning": "r" * 20,
        "code": "c" * 10,
        "testbench": "z" * 9000,  # verification metadata, not training target
        "topic": "ignored",
    }
    expected_text = (
        quad["instruction"]
        + "\n"
        + "<think>\n"
        + quad["reasoning"]
        + "\n</think>\n"
        + quad["code"]
    )

    estimated = estimate_sample_tokens(quad, tokenizer=CharTokenizer())

    assert estimated == len(expected_text)


def test_within_budget_passes_small_sample():
    quad = {"reasoning": "short", "code": "int f() { return 0; }"}
    assert within_budget(quad) is True


def test_within_budget_fails_giant_sample():
    quad = {"reasoning": "x" * 5000, "code": "y" * 5000}
    assert within_budget(quad) is False


def test_assert_within_budget_silent_on_pass():
    quad = {"reasoning": "ok", "code": "int f() { return 0; }"}
    assert_within_budget(quad, family_name="family_smoke")  # no raise


def test_assert_within_budget_raises_BudgetError_with_overage():
    quad = {"reasoning": "x" * 5000, "code": "y" * 5000}
    with pytest.raises(BudgetError, match="family_giant") as excinfo:
        assert_within_budget(quad, family_name="family_giant")
    msg = str(excinfo.value)
    # Error should name the family + the overage so the author can act.
    assert "over by" in msg
    assert "budget" in msg
    # Should also reference the consumer-side guard so the author understands the
    # full safety net (not just "shut up the catch at vet time").
    assert "bbbafc1" in msg or "consumer-side" in msg


def test_custom_budget_honored():
    # Allow per-call budget override (some families may have wider/tighter design space).
    quad = {"reasoning": "x" * 300, "code": "y" * 300}  # ≈ 200+ tokens
    assert within_budget(quad, budget=300) is True
    assert within_budget(quad, budget=100) is False
