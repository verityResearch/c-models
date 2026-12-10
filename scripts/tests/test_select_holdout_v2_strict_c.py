"""Tests for deterministic Strict-C holdout-v2 selection."""

from __future__ import annotations

import pytest

import select_holdout_v2_strict_c as selector


def _candidate(family, index, *, code=None):
    return {
        "topic": family,
        "instruction": f"Implement f_{family}_{index}.",
        "reasoning": "The bounded arithmetic is defined for every tested input.",
        "code": code or f"int f_{family}_{index}(int x) {{ return x + {index + 1}; }}",
        "testbench": (
            f"int f_{family}_{index}(int); int main(void) {{ "
            f"return f_{family}_{index}(1) != {index + 2}; }}"),
    }


def test_select_rows_is_balanced_deterministic_and_training_disjoint():
    candidates = [
        _candidate(family, index)
        for family in ("family-b", "family-a", "family-c")
        for index in range(4)
    ]
    training = [_candidate("training", 99)]

    first = selector.select_rows(
        candidates, training, family_count=2, cases_per_family=3)
    second = selector.select_rows(
        candidates, training, family_count=2, cases_per_family=3)

    assert first == second
    assert [row["family"] for row in first] == ["family-a"] * 3 + ["family-b"] * 3
    assert len({row["case_id"] for row in first}) == 6


def test_select_rows_rejects_insufficient_eligible_families():
    with pytest.raises(ValueError, match="only 1 families"):
        selector.select_rows(
            [_candidate("family-a", index) for index in range(3)],
            [_candidate("training", 99)],
            family_count=2,
            cases_per_family=3,
        )
