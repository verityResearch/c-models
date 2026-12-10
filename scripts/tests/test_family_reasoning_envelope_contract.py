"""Producer contract for body-only deterministic-family reasoning."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import generate_candidates as gc  # noqa: E402


TAGGED_FAMILY_REGRESSIONS = (55, 63, 67, 73, 77, 79, 82)


@pytest.mark.parametrize("topic", TAGGED_FAMILY_REGRESSIONS)
@pytest.mark.parametrize("complexity", range(4))
def test_regressed_topic_families_emit_body_only_reasoning(topic, complexity):
    module = importlib.import_module(f"topic_families.family_topic_{topic}")
    family = getattr(module, f"family_topic_{topic}")

    reasoning = family(12345, complexity)["reasoning"]

    assert isinstance(reasoning, str)
    assert "<thought>" not in reasoning.lower()
    assert "</thought>" not in reasoning.lower()
    assert "<think>" not in reasoning.lower()
    assert "</think>" not in reasoning.lower()


def test_candidate_builder_rejects_reserved_reasoning_envelopes():
    def tagged_family(index, complexity=0):
        del index, complexity
        return {
            "instruction": "Implement int f(void).",
            "reasoning": "<thought>Reserved wrappers belong to the converter.</thought>",
            "code": "int f(void) { return 0; }",
            "testbench": "int main(void) { return f(); }",
            "topic": "fixture",
        }

    with pytest.raises(ValueError, match="body-only reasoning"):
        gc.build_candidate(
            0,
            family_registry=(tagged_family,),
            fallback_policy=(),
        )
