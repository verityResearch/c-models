"""axis-C iter-3 (lead lane): convert_english_to_jsonl carries the per-sample difficulty.scalar as an
I-4-respecting structured SIDECAR (sibling to instruction/response), NEVER into the rendered <thought>/response.

Mirrors the strict_c converter (371ec86) -- the English CONSUMER seam for axis-C 2b. Back-compatible: a sample
without a difficulty stamp emits no field, so alpha_diff=0 training stays byte-unchanged. The gem loader reads
row["difficulty"] -> SFTBatch.difficulty -> SFTGOLoss(group_importance=...) only when alpha_diff>0. This seam
is a no-op until the English PRODUCER stamps difficulty (agent lane); pinning it now keeps the consumer ready.
"""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_english_to_jsonl

SUBSTANTIVE = "If all men are mortal and Socrates is a man, then Socrates is mortal by valid inference."


def _convert(records):
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
        json.dump(records, open(inp, "w"))
        convert_english_to_jsonl(inp, out)
        return [json.loads(line) for line in open(out)] if os.path.exists(out) else []


def _rec(difficulty=None):
    r = {"sample": {"instruction": "Explain the syllogism", "thought": SUBSTANTIVE,
                    "response": "Socrates is mortal."}}
    if difficulty is not None:
        r["difficulty"] = difficulty  # item-level sibling, like the verification marker
    return r


class TestEnglishConverterDifficultySidecar(unittest.TestCase):
    def test_difficulty_scalar_emitted_as_sidecar_not_in_response(self):
        rows = _convert([_rec(difficulty={"scalar": 0.42, "signals": {}, "confidence": 0.8})])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["difficulty"], 0.42)               # sidecar carries the scalar
        # I-4: difficulty is a control channel -- it must NOT appear in the rendered training target.
        self.assertNotIn("0.42", rows[0]["response"])
        self.assertNotIn("difficulty", rows[0]["response"].lower())

    def test_sample_without_difficulty_emits_no_field(self):
        rows = _convert([_rec()])
        self.assertEqual(len(rows), 1)
        self.assertNotIn("difficulty", rows[0])                     # back-compat: byte-unchanged at alpha_diff=0

    def test_non_numeric_difficulty_scalar_ignored(self):
        # a malformed stamp (no/non-numeric scalar) emits no field rather than crashing or writing garbage.
        self.assertNotIn("difficulty", _convert([_rec(difficulty={"scalar": None})])[0])
        self.assertNotIn("difficulty", _convert([_rec(difficulty={"signals": {}})])[0])
        self.assertNotIn("difficulty", _convert([_rec(difficulty={"scalar": True})])[0])  # bool is not numeric

    def test_non_finite_difficulty_rejected_at_dataset_boundary(self):
        """Non-finite values are invalid JSON and never reach conversion."""
        for bad in [float("nan"), float("inf"), float("-inf")]:
            with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
                _convert([_rec(difficulty={"scalar": bad})])

    def test_out_of_range_difficulty_rejected_at_producer(self):
        """Per codex T23:15Z: out-of-range scalar (outside [0,1]) rejected at
        producer mirroring strict-C converter MED(b)."""
        for bad in [-0.1, 1.5, -1.0, 2.0, 100.0, 10**400, -(10**400)]:
            rows = _convert([_rec(difficulty={"scalar": bad})])
            self.assertEqual(len(rows), 1)
            self.assertNotIn("difficulty", rows[0],
                f"Per english converter MED-equiv: out-of-range scalar {bad} must be rejected at producer")


if __name__ == "__main__":
    unittest.main()
