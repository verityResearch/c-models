"""axis-C I-8 (codex F1, HIGH): the English converter must accept BOTH dataset shapes -- the legacy bare
JSON array AND the v2 {schema_version, samples} wrapper that english main now writes. Iterating a wrapped
dict directly walks its KEYS, not sample dicts, silently dropping every record -> empty JSONL. Twin of the
strict-C converter fix; both go through the shared SSOT (verified_dataset_io).
"""
import json
import os
import tempfile
import unittest

from src.generation import converter
from src.generation.converter import convert_english_to_jsonl

_THOUGHT = ("All ravens are black and this bird is a raven, therefore by universal instantiation and "
            "modus ponens this bird is black -- a substantive deductive derivation from the premises.")
_SAMPLE = {"instruction": "Is the bird black?", "thought": _THOUGHT, "response": "Yes, the bird is black."}


def _row():
    return {"sample": _SAMPLE, "verification": {"success": True}}


class TestEnglishConverterSchemaVersion(unittest.TestCase):
    def _convert(self, payload):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            json.dump(payload, open(ip, "w"))
            convert_english_to_jsonl(ip, op)
            return [json.loads(line) for line in open(op)] if os.path.exists(op) else []

    def test_v2_wrapper_equals_legacy_array(self):
        legacy = self._convert([_row()])
        wrapped = self._convert({"schema_version": 2, "samples": [_row()]})
        self.assertTrue(legacy, "bare-array path should produce a row")
        self.assertEqual(legacy, wrapped)  # v2 wrapper yields IDENTICAL output, not silently empty

    def test_unknown_newer_schema_loud_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            json.dump({"schema_version": 99, "samples": [_row()]}, open(ip, "w"))
            with self.assertRaises(ValueError):
                convert_english_to_jsonl(ip, op)

    def test_converter_uses_shared_dataset_loader(self):
        self.assertEqual(
            converter._load_verified_samples.__module__,
            "verified_dataset_io",
        )

    def test_parser_ambiguous_input_loud_rejected(self):
        row = json.dumps(_row(), sort_keys=True)
        hostile_rows = (
            row[:-1] + ',"metadata":NaN}',
            row[:-1] + ',"metadata":1e400}',
            row[:-1] + ',"metadata":1,"metadata":2}',
        )
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            for hostile in hostile_rows:
                with self.subTest(hostile=hostile):
                    with open(ip, "w") as handle:
                        handle.write(f"[{hostile}]")
                    with self.assertRaises(ValueError):
                        convert_english_to_jsonl(ip, op)


if __name__ == "__main__":
    unittest.main()
