"""Regression for the (C) masked-composition corpus builder's persisted-verification contract.

codex HIGH 1 (post-21cba20 audit): build_corpus.py persisted a `verification` object WITHOUT
`success: True`, so the strict-C converter's F1 admission (`verification.success is True`) fail-closed and
DROPPED every (C) row. These tests pin the contract: a builder-shaped sample survives convert_to_jsonl under
require_verification, and a sample missing the success marker is dropped (proving the marker is load-bearing).

No GCC needed: the quad comes from the pure generator; the verification dict mirrors build_one's persisted
shape exactly.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))            # scripts/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "strict_c_pipeline")))
from masked_composition.generate import generate_sample  # noqa: E402
from src.generation.converter import convert_to_jsonl  # noqa: E402


def _builder_shaped_sample(with_success=True):
    """A sample in build_one()'s exact persisted shape (quad from the pure generator + the verification
    dict build_corpus writes). `with_success=False` drops the load-bearing success marker."""
    q = generate_sample(0)
    ver = {"failure_kind": None, "errors": [],
           "mutation_kill_rate": 0.25, "trap_kills": 1, "trap_attempts": 2,
           "mutator_kills": 0, "mutators_applied": 2, "conclusive": True}
    if with_success:
        ver = {"success": True, **ver}
    return {
        "quadruplet": {"instruction": q["instruction"], "reasoning": q["reasoning"],
                       "code": q["code"], "testbench": q["testbench"], "topic": q["topic"]},
        "verification": ver,
        "difficulty": {"scalar": 0.25, "signals": {"mutation_kill_rate": 0.25}, "confidence": 1.0},
    }


def _emitted_rows(sample):
    d = tempfile.mkdtemp()
    src, out = os.path.join(d, "ds.json"), os.path.join(d, "out.jsonl")
    with open(src, "w") as f:
        json.dump([sample], f)
    convert_to_jsonl(src, out, require_verification=True)
    return sum(1 for _ in open(out)) if os.path.exists(out) else 0


def test_builder_sample_survives_converter_with_success_marker():
    """With success: True (the fix), the (C) row survives F1 admission -> 1 SFT row emitted."""
    assert _emitted_rows(_builder_shaped_sample(with_success=True)) == 1


def test_builder_sample_dropped_without_success_marker():
    """Without success: True (the bug), the converter fail-closes + drops the row -> 0 emitted. Proves the
    marker is load-bearing (guards the codex HIGH 1 regression class)."""
    assert _emitted_rows(_builder_shaped_sample(with_success=False)) == 0
