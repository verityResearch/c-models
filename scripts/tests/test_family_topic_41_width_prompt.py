"""Regression tests for UB Cartography shift-width prompt observability.

The family emits a hidden shift-bound constant in C. The training prompt must
state the same width so the model is not forced to memorize it from the answer.
"""
import os
import re
import sys


_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

import family_topic_41


def _code_width(sample):
    match = re.search(r"const int width = (\d+);", sample["code"])
    assert match is not None
    return int(match.group(1))


def _amount_formula(sample):
    match = re.search(
        r"int amount = \(s \+ \(int\)i \* (\d+) \+ (\d+)\) % (\d+);",
        sample["code"],
    )
    assert match is not None
    return tuple(int(part) for part in match.groups())


def test_shift_width_is_explicit_in_instruction_and_reasoning_all_tiers():
    """The prompt must expose the classifier width for every skeleton tier."""
    for complexity in range(4):
        sample = family_topic_41.family_topic_41(
            56000071559 + complexity, complexity=complexity)
        width = _code_width(sample)
        needle = f"{width}-bit"
        assert needle in sample["instruction"]
        assert needle in sample["reasoning"]


def test_descriptor_amount_formula_is_explicit_in_instruction_and_reasoning():
    """The amount multiplier/offset also caused residual topic41 drift."""
    sample = family_topic_41.family_topic_41(56000071595, complexity=0)
    mul, add, amod = _amount_formula(sample)
    needle = f"amount=(s+i*{mul}+{add}) mod {amod}"
    assert needle in sample["instruction"]
    assert needle in sample["reasoning"]


def test_shift_width_regression_matches_scale6144_failure_shape():
    """Level 0 was the scale6144 failure shape: only width drifted."""
    sample = family_topic_41.family_topic_41(56000071559, complexity=0)
    width = _code_width(sample)
    needle = f"{width}-bit"
    assert needle in sample["instruction"]
    assert needle in sample["reasoning"]
