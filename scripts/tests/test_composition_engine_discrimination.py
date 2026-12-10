import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from composition.engine import compose


def _expected_values(testbench):
    return [int(match) for match in re.findall(r"==\s*(-?\d+)\)", testbench)]


def test_deep_composition_settles_to_discriminating_testbench():
    """A collapsed deep chain must reroll until the emitted asserts vary."""
    quad = compose(59939, k=10)

    assert len(set(_expected_values(quad["testbench"]))) >= 2
