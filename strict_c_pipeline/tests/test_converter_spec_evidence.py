"""H6 (#17/#27 split): the converter must PERSIST a sample's spec_evidence marker onto the SFT JSONL line
so an F6 tier-(b) judge-admitted sample doesn't silently drop the narrowing it's only correct within. Read
is format-agnostic (top-level item OR inside the quadruplet) so the admit_c_quad write side can attach it
at either level without a retro-fit; emitted only when present (back-compatible)."""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_to_jsonl


class TestConverterSpecEvidencePersistence(unittest.TestCase):
    REASONING = ("Multiply n by itself; for n where n*n stays within the int domain this returns the "
                 "square, a substantive derivation of the intended algorithm and its valid bound.")
    BASE_QUAD = {"instruction": "Square the input n.", "code": "int sq(int n){return n*n;}"}

    def _convert(self, samples):
        with tempfile.TemporaryDirectory() as d:
            ip = os.path.join(d, "in.json")
            op = os.path.join(d, "out.jsonl")
            with open(ip, "w") as f:
                json.dump(samples, f)
            convert_to_jsonl(ip, op)
            with open(op) as f:
                return [json.loads(line) for line in f if line.strip()]

    def test_item_level_spec_evidence_persists(self):
        ev = [{"function": "sq", "input": "46341", "ub_kind": "signed integer overflow"}]
        rows = self._convert([{"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
                               "verification": {"success": True},
                               "spec_evidence": ev}])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["spec_evidence"], ev)
        self.assertIn("<think>", rows[0]["response"])   # row is otherwise the normal SFT shape

    def test_quad_level_spec_evidence_persists(self):
        ev = [{"function": "sq", "input": "46341", "ub_kind": "signed integer overflow"}]
        rows = self._convert([{"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING,
                                              "spec_evidence": ev},
                               "verification": {"success": True}}])
        self.assertEqual(rows[0]["spec_evidence"], ev)

    def test_no_spec_evidence_omits_the_field(self):
        rows = self._convert([{"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
                               "verification": {"success": True}}])
        self.assertEqual(len(rows), 1)
        self.assertNotIn("spec_evidence", rows[0])   # back-compatible: unchanged for ordinary samples
        self.assertNotIn("spec_judge_verdict", rows[0])

    def test_spec_judge_verdict_persists(self):
        # Full R6 audit trail: WHAT was narrowed (spec_evidence) AND WHY the judge admitted it.
        ev = [{"function": "sq", "input": "46341", "ub_kind": "signed integer overflow"}]
        sjv = {"task_justified": True, "evidence": ["instruction bounds n <= 46340"],
               "verdict": "admit", "errors": []}
        rows = self._convert([{"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
                               "verification": {"success": True},
                               "spec_evidence": ev, "spec_judge_verdict": sjv}])
        self.assertEqual(rows[0]["spec_evidence"], ev)
        self.assertEqual(rows[0]["spec_judge_verdict"], sjv)

    def test_verification_level_persists_orchestrator_shape(self):
        # END-TO-END shape regression: the orchestrator save path stores the markers under
        # item["verification"] (orchestrator.py:237-238), NOT at item/quad level. The converter MUST read
        # the verification level or the whole H6 chain silently drops at the orchestrator seam (the unit
        # tests above use synthetic item-level samples and missed this). Mirrors a real admitted sample.
        ev = [{"function": "sq", "input": "46341", "ub_kind": "signed integer overflow"}]
        sjv = {"task_justified": True, "evidence": ["bounds n <= 46340"], "verdict": "admit", "errors": []}
        sample = {"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
                  "verification": {"success": True, "spec_evidence": ev, "spec_judge_verdict": sjv},
                  "attempts": 1}
        rows = self._convert([sample])
        self.assertEqual(rows[0]["spec_evidence"], ev)
        self.assertEqual(rows[0]["spec_judge_verdict"], sjv)

    def test_thought_verdict_persists_from_item_quad_or_verification(self):
        tv = {
            "verdict": "pass",
            "deterministic_rejected": False,
            "deterministic_reasons": [],
            "judge_verdict": "not_run",
            "judge_flaws": [],
            "judge_errors": [],
        }
        samples = [
            {"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
             "verification": {"success": True},
             "thought_verdict": tv},
            {"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING,
                            "thought_verdict": tv},
             "verification": {"success": True}},
            {"quadruplet": {**self.BASE_QUAD, "reasoning": self.REASONING},
             "verification": {"success": True, "thought_verdict": tv}},
        ]

        rows = self._convert(samples)

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["thought_verdict"] == tv for row in rows))


if __name__ == "__main__":
    unittest.main()
