import unittest
import json
import os
import tempfile
# We will implement this in src/generation/converter.py
try:
    from src.generation.converter import convert_to_jsonl, convert_negatives_to_preference_jsonl
except ImportError:
    convert_to_jsonl = None
    convert_negatives_to_preference_jsonl = None

class TestConverter(unittest.TestCase):
    def test_converter_exists(self):
        self.assertIsNotNone(convert_to_jsonl, "convert_to_jsonl function should be implemented")

    def test_conversion_logic(self):
        if convert_to_jsonl is None:
            self.skipTest("Converter not implemented")
            
        sample_data = [
            {
                "quadruplet": {
                    "instruction": "Write a linked list",
                    "reasoning": "Per SEI CERT MEM35-C, allocate each node with the correct "
                                 "size and free it exactly once to avoid leaks.",
                    "code": "struct node { ... };",
                    "testbench": "int main(void) { ... }"
                }
            }
        ]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "output.jsonl")
            
            with open(input_file, "w") as f:
                json.dump(sample_data, f)
                
            convert_to_jsonl(input_file, output_file, require_verification=False)
            
            self.assertTrue(os.path.exists(output_file))
            with open(output_file, "r") as f:
                line = f.readline()
                data = json.loads(line)
                self.assertIn("instruction", data)
                self.assertIn("response", data)
                self.assertIn("Write a linked list", data["instruction"])
                self.assertIn("struct node", data["response"])
                self.assertIn("MEM35-C", data["response"])

    def test_atomic_write_no_tmp_left_behind(self):
        # CONVATOMIC (sp): the converter writes to output_path + ".tmp" then os.replace()s
        # it onto output_path. Assert the final JSONL exists with the expected row AND no
        # stray ".tmp" file remains after a successful conversion (a crash mid-write must
        # never leave a corrupt-but-complete-looking JSONL for the next stage to consume).
        if convert_to_jsonl is None:
            self.skipTest("Converter not implemented")

        sample_data = [
            {
                "quadruplet": {
                    "instruction": "Write a linked list",
                    "reasoning": "Per SEI CERT MEM35-C, allocate each node with the correct "
                                 "size and free it exactly once to avoid leaks.",
                    "code": "struct node { ... };",
                    "testbench": "int main(void) { ... }"
                }
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "output.jsonl")
            with open(input_file, "w") as f:
                json.dump(sample_data, f)

            convert_to_jsonl(input_file, output_file, require_verification=False)

            self.assertTrue(os.path.exists(output_file))
            self.assertFalse(os.path.exists(output_file + ".tmp"),
                             "atomic-write .tmp file must not survive a successful conversion")
            with open(output_file, "r") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            self.assertEqual(len(rows), 1)
            self.assertIn("MEM35-C", rows[0]["response"])

    def test_atomic_write_leaves_existing_output_intact_on_crash(self):
        # CONVATOMIC (sp): simulate a crash mid-write. The pre-existing output file must be
        # left byte-for-byte untouched -- the partial write lands in the .tmp sibling and the
        # os.replace() that would clobber the original is never reached.
        if convert_to_jsonl is None:
            self.skipTest("Converter not implemented")

        from unittest import mock

        sample_data = [
            {
                "quadruplet": {
                    "instruction": "Write a linked list",
                    "reasoning": "Per SEI CERT MEM35-C, allocate each node correctly.",
                    "code": "struct node { ... };",
                    "testbench": "int main(void) { ... }"
                }
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "output.jsonl")
            with open(input_file, "w") as f:
                json.dump(sample_data, f)
            with open(output_file, "w") as f:
                f.write("OLD-CONTENT\n")

            with mock.patch("src.generation.converter.json.dumps", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    convert_to_jsonl(
                        input_file,
                        output_file,
                        require_verification=False,
                    )

            with open(output_file, "r") as f:
                self.assertEqual(f.read(), "OLD-CONTENT\n",
                                 "original output must be untouched when the write crashes")

    def test_atomic_write_cleans_up_tmp_on_crash(self):
        # CONVATOMIC orphan-cleanup (batch item 2): a mid-loop crash must NOT leave the
        # output_path + ".tmp" sibling behind. os.replace only runs after the loop, so a crash
        # inside it orphaned the .tmp; the try/except unlinks it and re-raises.
        if convert_to_jsonl is None:
            self.skipTest("Converter not implemented")

        from unittest import mock

        sample_data = [
            {
                "quadruplet": {
                    "instruction": "Write a linked list",
                    "reasoning": "Per SEI CERT MEM35-C, allocate each node correctly.",
                    "code": "struct node { ... };",
                    "testbench": "int main(void) { ... }"
                }
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "output.jsonl")
            with open(input_file, "w") as f:
                json.dump(sample_data, f)

            with mock.patch("src.generation.converter.json.dumps", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    convert_to_jsonl(
                        input_file,
                        output_file,
                        require_verification=False,
                    )

            self.assertFalse(os.path.exists(output_file + ".tmp"),
                             "a mid-write crash must not orphan the .tmp sibling")
            self.assertFalse(os.path.exists(output_file),
                             "no output file should exist when the write crashed before replace")


class TestPreferenceConverterAtomic(unittest.TestCase):
    def test_preference_atomic_write_cleans_up_tmp_on_crash(self):
        # Same orphan-cleanup contract for convert_negatives_to_preference_jsonl (batch item 2,
        # second convert site).
        if convert_negatives_to_preference_jsonl is None:
            self.skipTest("Converter not implemented")

        from unittest import mock

        sample_data = [
            {
                "quadruplet": {
                    "instruction": "Add two ints",
                    "reasoning": "Per ISO C11 the sum of two in-range int operands is well defined.",
                    "code": "int add(int a,int b){return a+b;}",
                    "testbench": "int main(void){return 0;}",
                    "negatives": [
                        {"verified_admitted": False, "code": "int add(int a,int b){return a-b;}"}
                    ],
                },
                "verification": {"success": True},
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = os.path.join(tmpdir, "input.json")
            output_file = os.path.join(tmpdir, "pref.jsonl")
            with open(input_file, "w") as f:
                json.dump(sample_data, f)

            with mock.patch("src.generation.converter.json.dumps", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    convert_negatives_to_preference_jsonl(input_file, output_file)

            self.assertFalse(os.path.exists(output_file + ".tmp"),
                             "a mid-write crash must not orphan the preference .tmp sibling")


if __name__ == "__main__":
    unittest.main()
