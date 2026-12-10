"""axis-C iter-3 F5 (lead lane): convert_to_jsonl carries the per-sample difficulty.scalar as an
I-4-respecting structured SIDECAR (sibling to instruction/response), NEVER into the rendered
<thought>/response. The gem loader reads row["difficulty"] -> SFTBatch.difficulty ->
SFTGOLoss(group_importance=...) only when alpha_diff>0. Samples without a stamp emit no field
(back-compatible: alpha_diff=0 training stays byte-unchanged).
"""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_to_jsonl, convert_negatives_to_preference_jsonl


def _sample(difficulty=None):
    s = {"quadruplet": {"instruction": "Implement clamp(x,lo,hi).",
                        "reasoning": "Clamp returns lo if x<lo, hi if x>hi, else x.",
                        "code": "int clamp(int x,int lo,int hi){ return x<lo?lo:(x>hi?hi:x); }"},
         "verification": {"success": True}}
    if difficulty is not None:
        s["difficulty"] = difficulty
    return s


def _convert(samples):
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
        json.dump(samples, open(ip, "w"))
        convert_to_jsonl(ip, op)
        return [json.loads(line) for line in open(op)] if os.path.exists(op) else []


class TestConverterDifficultySidecar(unittest.TestCase):
    def test_difficulty_scalar_emitted_as_sidecar_not_in_response(self):
        rows = _convert([_sample(difficulty={"scalar": 0.42, "signals": {}, "confidence": 0.8})])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["difficulty"], 0.42)            # sidecar carries the scalar
        # I-4: difficulty is a control channel -- it must NOT appear in the rendered training target.
        self.assertNotIn("0.42", rows[0]["response"])
        self.assertNotIn("difficulty", rows[0]["response"].lower())

    def test_sample_without_difficulty_emits_no_field(self):
        rows = _convert([_sample()])
        self.assertEqual(len(rows), 1)
        self.assertNotIn("difficulty", rows[0])                  # back-compat: byte-unchanged at alpha_diff=0

    def test_non_numeric_difficulty_scalar_ignored(self):
        # a malformed stamp (no/non-numeric scalar) emits no field rather than crashing or writing garbage.
        self.assertNotIn("difficulty", _convert([_sample(difficulty={"scalar": None})])[0])
        self.assertNotIn("difficulty", _convert([_sample(difficulty={"signals": {}})])[0])


def _sample_with_neg(difficulty=None):
    s = {"quadruplet": {"instruction": "Implement clamp(x,lo,hi).",
                        "reasoning": "Clamp returns lo if x<lo, hi if x>hi, else x.",
                        "code": "int clamp(int x,int lo,int hi){ return x<lo?lo:(x>hi?hi:x); }",
                        "negatives": [{"input": 5, "expected": 6, "polarity": "negative",
                                       "spec_failure_mode": "off_by_one", "verified_admitted": False,
                                       "code": "int clamp(int x,int lo,int hi){ return (x<lo?lo:(x>hi?hi:x))+1; }"}]},
         "verification": {"success": True}}
    if difficulty is not None:
        s["difficulty"] = difficulty
    return s


class TestPreferenceConverterDifficultySidecar(unittest.TestCase):
    """axis-C 2b: the DPO preference converter emits the sample's difficulty.scalar as an I-4 sidecar."""
    def _convert_pref(self, samples):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "pref.jsonl")
            json.dump(samples, open(ip, "w"))
            convert_negatives_to_preference_jsonl(ip, op)
            return [json.loads(line) for line in open(op)] if os.path.exists(op) else []

    def test_preference_row_carries_difficulty_not_in_content(self):
        rows = self._convert_pref([_sample_with_neg(difficulty={"scalar": 0.42, "signals": {}})])
        self.assertTrue(rows)
        self.assertEqual(rows[0]["difficulty"], 0.42)            # sidecar carries the scalar
        self.assertNotIn("0.42", rows[0]["chosen"])              # I-4: not in chosen
        self.assertNotIn("0.42", rows[0]["rejected"])            # I-4: not in rejected

    def test_preference_no_difficulty_field_when_absent(self):
        rows = self._convert_pref([_sample_with_neg()])
        self.assertTrue(rows)
        self.assertNotIn("difficulty", rows[0])                  # back-compat

    def test_preference_carries_difficulty_from_verification_dict_per_med_a(self):
        """Per codex T22:40Z MED (a) via lead T22:40Z relay: preference converter
        DROPS verification.difficulty (asymmetry vs SFT converter which iterates
        (item, quad, verification)). Post-fix: preference converter iterates
        symmetric with SFT; difficulty under verification dict now carried."""
        s = _sample_with_neg()
        s["verification"] = {"success": True, "difficulty": {"scalar": 0.73, "signals": {}}}
        rows = self._convert_pref([s])
        self.assertTrue(rows)
        self.assertEqual(rows[0]["difficulty"], 0.73,
            "Per MED (a): preference converter must carry verification.difficulty "
            "symmetric with SFT converter; was DROPPING (asymmetric).")

    def test_preference_rejects_non_finite_dataset_before_conversion(self):
        """Non-finite values are invalid JSON and never reach conversion."""
        for bad in [float("nan"), float("inf"), float("-inf")]:
            with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
                self._convert_pref(
                    [_sample_with_neg(difficulty={"scalar": bad})]
                )

    def test_preference_rejects_out_of_range_difficulty_per_med_b(self):
        """Per codex T22:40Z MED (b): out-of-range scalar (outside [0,1])
        rejected at producer."""
        for bad in [-0.1, 1.5, -1.0, 2.0, 10**400, -(10**400)]:
            rows = self._convert_pref([_sample_with_neg(difficulty={"scalar": bad})])
            self.assertTrue(rows)
            self.assertNotIn("difficulty", rows[0],
                f"Per MED (b): out-of-range scalar {bad} must be rejected at producer")

    def test_sft_rejects_non_finite_dataset_before_conversion(self):
        """The SFT lane shares the strict verified-dataset boundary."""
        for bad in [float("nan"), float("inf")]:
            with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
                _convert([_sample(difficulty={"scalar": bad})])

    def test_sft_rejects_out_of_range_difficulty_per_med_b(self):
        """Per codex T22:40Z MED (b): SFT converter symmetric range guard."""
        for bad in [-0.5, 1.5, 100.0, 10**400, -(10**400)]:
            rows = _convert([_sample(difficulty={"scalar": bad})])
            self.assertTrue(rows)
            self.assertNotIn("difficulty", rows[0],
                f"Per MED (b): SFT converter must reject out-of-range scalar {bad}")


if __name__ == "__main__":
    unittest.main()
