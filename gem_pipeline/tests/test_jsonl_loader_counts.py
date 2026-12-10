"""P2-F6 (codex audit): load_jsonl_data / load_jsonl_pairs must surface
silently-dropped rows instead of swallowing them.

- Mixed valid + malformed file: keeps the valid rows AND prints a WARNING
  with the skip count.
- NON-EMPTY all-invalid file: raises (fail closed) rather than returning [].
- Empty file: returns empty, no warning, no raise (backward compatible).
- All-valid file: no warning (backward compatible).
"""

import json
import os
import tempfile
import unittest

from main import ReasoningModelTrainer, TinyLanguageModel, load_preference_pairs


def _make_trainer():
    model = TinyLanguageModel(vocab_size=128, d_model=32, num_heads=4)
    return ReasoningModelTrainer(model)


def _write(lines):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines))
    return path


class JsonlLoaderCountsTest(unittest.TestCase):
    def setUp(self):
        self.trainer = _make_trainer()
        self._paths = []

    def tearDown(self):
        for p in self._paths:
            try:
                os.remove(p)
            except OSError:
                pass

    def _file(self, lines):
        path = _write(lines)
        self._paths.append(path)
        return path

    def test_mixed_valid_and_malformed_keeps_valid_and_warns(self):
        valid = json.dumps({"instruction": "a", "response": "b"})
        path = self._file([
            valid,
            "{not json}",                        # malformed JSON
            json.dumps({"instruction": "x"}),    # missing 'response' key
            valid,
        ])
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            data = self.trainer.load_jsonl_data(path)
        out = buf.getvalue()
        self.assertEqual(len(data), 2)               # both valid rows kept
        self.assertIn("WARNING", out)
        self.assertIn("skipped 2", out)

    def test_non_dict_and_non_string_rows_skipped(self):
        # codex MED: a non-dict JSON row (list/scalar) must NOT crash (item['instruction'] -> TypeError), and a
        # non-string instruction/response must be SKIPPED, not silently formatted into the text.
        valid = json.dumps({"instruction": "a", "response": "b"})
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            data = self.trainer.load_jsonl_data(self._file([
                valid,
                json.dumps([1, 2, 3]),                               # non-dict list -> skip, not crash
                json.dumps("a bare string"),                         # non-dict scalar -> skip
                json.dumps({"instruction": 5, "response": "b"}),     # non-string instruction -> skip
                json.dumps({"instruction": "a", "response": ["x"]}),  # non-string response -> skip
                valid,
            ]))
        self.assertEqual(len(data), 2)               # only the 2 valid rows; 4 malformed skipped, no crash
        self.assertIn("skipped 4", buf.getvalue())

    def test_mixed_pairs_keeps_valid_and_warns(self):
        valid = json.dumps({"instruction": "a", "response": "b"})
        path = self._file([valid, "garbage", valid])
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            pairs = self.trainer.load_jsonl_pairs(path)
        self.assertEqual(len(pairs), 2)
        self.assertIn("skipped 1", buf.getvalue())

    def test_nonempty_all_invalid_raises(self):
        path = self._file(["{bad}", json.dumps({"instruction": "only"})])
        with self.assertRaises(ValueError):
            self.trainer.load_jsonl_data(path)
        with self.assertRaises(ValueError):
            self.trainer.load_jsonl_pairs(path)

    def test_empty_file_returns_empty_no_raise(self):
        path = self._file([])  # writes nothing
        self.assertEqual(self.trainer.load_jsonl_data(path), [])
        self.assertEqual(self.trainer.load_jsonl_pairs(path), [])

    def test_all_valid_is_silent(self):
        valid = json.dumps({"instruction": "a", "response": "b"})
        path = self._file([valid, valid])
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            data = self.trainer.load_jsonl_data(path)
        self.assertEqual(len(data), 2)
        self.assertNotIn("WARNING", buf.getvalue())

    def test_caller_owned_stream_remains_open(self):
        import io

        source = io.StringIO(
            json.dumps({"instruction": "a", "response": "b"}) + "\n")
        pairs = self.trainer.load_jsonl_pairs_with_difficulty(source)

        self.assertEqual(pairs, [("a\nb", "a", None)])
        self.assertFalse(source.closed)

    def test_stream_error_can_retain_original_source_label(self):
        import io

        with self.assertRaisesRegex(ValueError, "original.jsonl"):
            self.trainer._load_jsonl_sft_rows(
                io.StringIO("{bad}\n"), source_label="original.jsonl")

    def test_preference_loader_keeps_caller_owned_stream_open(self):
        import io

        source = io.StringIO(json.dumps({
            "prompt": "q",
            "chosen": "good",
            "rejected": "bad",
            "difficulty": 0.5,
        }) + "\n")

        pairs = load_preference_pairs(source)

        self.assertEqual(pairs, [{
            "prompt": "q",
            "chosen": "good",
            "rejected": "bad",
            "difficulty": 0.5,
        }])
        self.assertFalse(source.closed)

    def test_default_preference_loader_remains_best_effort(self):
        import io

        source = io.StringIO(
            "{malformed\n"
            '{"prompt":"first","prompt":"last",'
            '"chosen":"good","rejected":"bad"}\n')

        self.assertEqual(load_preference_pairs(source), [{
            "prompt": "last",
            "chosen": "good",
            "rejected": "bad",
        }])
        self.assertFalse(source.closed)

    def test_strict_preference_stream_rejects_malformed_control_rows(self):
        import io

        bad_rows = (
            "{malformed",
            json.dumps({
                "prompt": " ", "chosen": "good", "rejected": "bad"}),
            json.dumps({
                "prompt": "q", "chosen": "same", "rejected": "same"}),
            json.dumps({
                "prompt": "q", "chosen": "good", "rejected": "bad",
                "difficulty": 2.0}),
            json.dumps({
                "prompt": "q", "chosen": "good", "rejected": "bad",
                "difficulty": True}),
        )
        for row in bad_rows:
            with self.subTest(row=row):
                source = io.StringIO(row + "\n")
                with self.assertRaises(ValueError):
                    load_preference_pairs(source, reject_invalid=True)
                self.assertFalse(source.closed)


if __name__ == "__main__":
    unittest.main()
