"""axis-C I-8 (codex F1, HIGH): the converter must accept BOTH dataset shapes the pipeline now emits --
the legacy bare JSON array (v0/v1 corpora) AND the Phase-1d versioned wrapper {schema_version, samples}
that admit_output_candidates now writes. Iterating a wrapped dict directly yields its KEYS, not sample
dicts, which would silently drop every record -> empty/broken training JSONL. Mirrors the SSOT loader
contract (admit_output_candidates.load_dataset): unknown-NEWER schema_version is LOUD-REJECTed.
"""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_to_jsonl, convert_negatives_to_preference_jsonl


def _sample():
    return {
        "quadruplet": {
            "instruction": "Implement clamp(x,lo,hi).",
            "reasoning": "Clamp returns lo if x<lo, hi if x>hi, else x.",
            "code": "int clamp(int x,int lo,int hi){ return x<lo?lo:(x>hi?hi:x); }",
            "negatives": [{"input": 5, "expected": 6, "polarity": "negative",
                           "spec_failure_mode": "off_by_one", "verified_admitted": False,
                           "code": "int clamp(int x,int lo,int hi){ return (x<lo?lo:(x>hi?hi:x))+1; }"}],
        },
        "verification": {"success": True},
    }


class TestConverterSchemaVersion(unittest.TestCase):
    def _convert(self, payload, fn):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            json.dump(payload, open(ip, "w"))
            fn(ip, op)
            return [json.loads(l) for l in open(op)] if os.path.exists(op) else []

    def test_sft_v2_wrapper_equals_legacy_array(self):
        legacy = self._convert([_sample()], convert_to_jsonl)
        wrapped = self._convert({"schema_version": 2, "samples": [_sample()]}, convert_to_jsonl)
        self.assertTrue(legacy, "bare-array path should produce a row")
        self.assertEqual(legacy, wrapped)  # v2 wrapper yields IDENTICAL output (not silently empty)

    def test_preference_v2_wrapper_equals_legacy_array(self):
        legacy = self._convert([_sample()], convert_negatives_to_preference_jsonl)
        wrapped = self._convert({"schema_version": 2, "samples": [_sample()]},
                                convert_negatives_to_preference_jsonl)
        self.assertTrue(legacy, "bare-array path should produce a pair")
        self.assertEqual(legacy, wrapped)

    def test_unknown_newer_schema_loud_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            json.dump({"schema_version": 99, "samples": [_sample()]}, open(ip, "w"))
            with self.assertRaises(ValueError):
                convert_to_jsonl(ip, op)  # NEWER-than-understood must refuse, not silently mis-read


if __name__ == "__main__":
    unittest.main()
