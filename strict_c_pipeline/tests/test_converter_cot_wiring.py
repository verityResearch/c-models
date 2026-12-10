"""gen-PR iter-1 CONSUMER WIRING (lead's lane): the converter renders the <thought> from the VERIFIED
spec_evidence + per-test `tests` fields via the SSOT trace_renderer (I-2 trace-from-field), keeps legacy
samples unchanged, and surfaces (counts, never silent) the CoT-depth floor + over-budget rows."""
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from src.generation.converter import convert_to_jsonl
import src.generation.converter as C


def _struct_sample():
    return {
        "quadruplet": {
            "instruction": "Implement clamp(x,lo,hi).",
            "reasoning": "raw reasoning that must NOT be used when structured fields are present",
            "code": "int clamp(int x,int lo,int hi){ return x<lo?lo:(x>hi?hi:x); }",
            "testbench": "int main(void){ return 0; }",
            "tests": [
                {"input": [5, 0, 10], "expected": 5, "discriminates_because": "interior passes", "polarity": "positive"},
                {"input": [-3, 0, 10], "expected": 0, "discriminates_because": "below-lo clamps", "polarity": "positive"},
            ],
        },
        "verification": {"success": True, "spec_evidence": {"verdict": "clear", "task_justified": True,
                         "evidence": ["no forced-edge overflow on clamp boundaries"]}},
    }


def _legacy_sample():
    return {"quadruplet": {"instruction": "Return zero.",
                           "reasoning": "The function returns zero exactly as the instruction requires.",
                           "code": "int f(void){ return 0; }"},
            "verification": {"success": True}}


def _convert(samples, **kw):
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
        json.dump(samples, open(ip, "w"))
        convert_to_jsonl(ip, op, **kw)
        return [json.loads(l) for l in open(op)]


class TestConverterCoTWiring(unittest.TestCase):
    def test_ssot_modules_importable(self):
        # The defensive import must resolve in-repo (scripts/ present) so structured traces ARE field-rendered.
        self.assertIsNotNone(C._render_thought)
        self.assertIsNotNone(C._estimate_tokens)

    def test_structured_thought_rendered_from_field(self):
        rows = _convert([_struct_sample()])
        resp = rows[0]["response"]
        self.assertIn("Spec evidence verdict: clear (task_justified=True).", resp)
        self.assertIn("Per-test discrimination (2 tests):", resp)
        self.assertIn("interior passes", resp)
        # the raw reasoning string must NOT leak in when structured fields drive the trace
        self.assertNotIn("raw reasoning that must NOT be used", resp)
        # testbench SOURCE never appears in the trace (spec.md 3.5)
        self.assertNotIn("int main(void)", resp.split("</thought>")[0])

    def test_legacy_sample_unchanged(self):
        rows = _convert([_legacy_sample()])
        resp = rows[0]["response"]
        self.assertIn("<think>\nThe function returns zero exactly", resp)
        self.assertNotIn("<thought>", resp)
        self.assertNotIn("Spec evidence verdict", resp)

    def test_cot_depth_floor_counts_not_drops(self):
        # min_cot_depth high: the shallow legacy sample is COUNTED but still EMITTED (non-breaking).
        rows = _convert([_legacy_sample(), _struct_sample()], min_cot_depth=3)
        self.assertEqual(len(rows), 2)  # nothing dropped by the floor

    def test_over_budget_counted_not_dropped(self):
        big = _struct_sample()
        big["quadruplet"]["code"] = "int clamp(){\n" + ("  // pad line\n" * 400) + "  return 0;\n}"
        rows = _convert([big])
        self.assertEqual(len(rows), 1)  # over-budget is surfaced via count, the row still converts

    def test_budget_diagnostic_counts_instruction_with_response(self):
        sample = _legacy_sample()
        sample["quadruplet"]["instruction"] = "x" * 100
        old_estimate, old_budget = C._estimate_tokens, C._BUDGET_TOKENS
        C._estimate_tokens = len
        C._BUDGET_TOKENS = 160
        try:
            out = StringIO()
            with redirect_stdout(out):
                rows = _convert([sample])
        finally:
            C._estimate_tokens, C._BUDGET_TOKENS = old_estimate, old_budget

        self.assertEqual(len(rows), 1)
        self.assertIn("[converter] BUDGET: 1 sample", out.getvalue())


if __name__ == "__main__":
    unittest.main()
