"""codex audit Finding 4: the English main entrypoint must fail CLOSED on a corrupt non-empty corpus
rather than swallow the JSONDecodeError and atomic-overwrite it with only the run's new samples (the same
data-loss class fixed on the strict_c side in wave-1)."""
import json
import os
import tempfile
import unittest

from main import (
    _dedupe_english,
    _english_fingerprint,
    load_existing_dataset,
)


class TestEnglishDatasetLoad(unittest.TestCase):
    def test_fingerprint_normalizes_converter_thought_aliases(self):
        base = {
            "instruction": "Does P entail Q?",
            "thought": "P holds; P implies Q; by modus ponens Q follows.",
            "response": "Yes, Q follows.",
        }
        expected = _english_fingerprint(base)
        self.assertIsNotNone(expected)
        for alias in ("premise", "reasoning", "logic"):
            aliased = {
                "instruction": base["instruction"],
                alias: base["thought"],
                "response": base["response"],
            }
            self.assertEqual(_english_fingerprint(aliased), expected)

        empty_primary = {
            **base,
            "thought": "",
            "premise": base["thought"],
        }
        # An explicitly empty canonical field plus a non-empty alias is
        # ambiguous producer state, not a safe fallback.
        self.assertIsNone(_english_fingerprint(empty_primary))
        unique, duplicates = _dedupe_english(
            [{"sample": {
                "instruction": base["instruction"],
                "reasoning": base["thought"],
                "response": base["response"],
            }}],
            {expected},
        )
        self.assertEqual(unique, [])
        self.assertEqual(duplicates, 1)

    def test_missing_and_empty_are_fresh_start(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(load_existing_dataset(os.path.join(d, "nope.json")), [])
            p = os.path.join(d, "ds.json")
            open(p, "w").close()
            self.assertEqual(load_existing_dataset(p), [])
            with open(p, "w") as f:
                f.write("  \n\t ")
            self.assertEqual(load_existing_dataset(p), [])

    def test_valid_json_is_loaded(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            data = [{"instruction": "i", "response": "r"}]
            with open(p, "w") as f:
                json.dump(data, f)
            self.assertEqual(load_existing_dataset(p), data)

    def test_corrupt_nonempty_refuses_to_continue(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            with open(p, "w") as f:
                f.write('[{"instruction": "i", "response":')   # truncated JSON
            with self.assertRaises(SystemExit):
                load_existing_dataset(p)
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 0)  # left intact for recovery

    def test_parser_ambiguous_dataset_refuses_to_continue(self):
        raws = (
            '[{"value":NaN}]',
            '[{"value":1e400}]',
            '{"schema_version":2,"schema_version":2,"samples":[]}',
        )
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            for raw in raws:
                with self.subTest(raw=raw):
                    with open(p, "w") as f:
                        f.write(raw)
                    with self.assertRaises(SystemExit):
                        load_existing_dataset(p)
                    with open(p) as f:
                        self.assertEqual(f.read(), raw)

    # ─── codex T01:50Z findings: behavior-level v2-readback tests for load_existing_dataset ───
    # The prior cross_consumer_schema_integration.py test_english_meaning_pipeline_main_
    # read_write_self_roundtrip was HOLLOW — called write_verified_dataset_atomic +
    # unwrap_verified_payload directly, never load_existing_dataset, so a future regression
    # in the loader would pass. These 3 tests close the gap by calling the actual english
    # loader on each shape and asserting v2-aware behavior. Per F1 HIGH closure at 01e39cb.

    def test_v2_wrapper_loads_as_sample_list(self):
        """v2 {schema_version: 2, samples: [...]} written by english main's
        write_verified_dataset_atomic must be readable back by the SAME file's
        load_existing_dataset as the sample list. Catches the codex F1 HIGH
        break empirically (pre-fix: returned the dict, .extend(dict) crashed)."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            samples = [
                {"instruction": "i", "response": "r"},
                {"instruction": "i2", "response": "r2"},
            ]
            with open(p, "w") as f:
                json.dump({"schema_version": 2, "samples": samples}, f)
            self.assertEqual(load_existing_dataset(p), samples)

    def test_unknown_newer_schema_refuses_to_continue(self):
        """LOUD-REJECT contract preserved through english's fail-closed wrap:
        a v99 (future) schema raises SystemExit, not silently mis-read.
        Mirrors strict_c_pipeline/main.py's load_existing_dataset fail-closed shape."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            with open(p, "w") as f:
                json.dump({"schema_version": 99, "samples": []}, f)
            with self.assertRaises(SystemExit):
                load_existing_dataset(p)
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 0)  # left intact

    def test_malformed_wrapper_refuses_to_continue(self):
        """A dict with neither bare-array shape nor valid v2 wrapper (e.g., dict
        without 'samples' key) raises SystemExit via english's fail-closed wrap."""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            with open(p, "w") as f:
                json.dump({"schema_version": 2, "not_samples": []}, f)  # missing 'samples'
            with self.assertRaises(SystemExit):
                load_existing_dataset(p)
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 0)


if __name__ == "__main__":
    unittest.main()
