"""F5 (codex audit): merge fingerprint must not collapse distinct FLAT verified rows. sample_key unwraps
with `item.get("quadruplet", item)`, so flat rows (no quadruplet wrapper) fingerprint on their own fields
instead of all hashing to the empty-fingerprint key (which made merge silently drop them as duplicates)."""
import importlib.util
import os
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "_merge", os.path.join(_REPO, "scripts", "merge_verified_samples.py"))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
sample_key = _m.sample_key


class TestMergeFingerprint(unittest.TestCase):
    def test_distinct_flat_rows_get_distinct_keys(self):
        a = {"instruction": "i", "code": "int f(void){return 1;}", "testbench": "t"}
        b = {"instruction": "i", "code": "int f(void){return 2;}", "testbench": "t"}
        self.assertNotEqual(sample_key(a), sample_key(b))   # was equal (both empty) before the fix

    def test_flat_and_wrapped_same_content_same_key(self):
        flat = {"instruction": "i", "code": "c", "testbench": "t", "verified": True}
        wrapped = {"quadruplet": {"instruction": "i", "code": "c", "testbench": "t"}, "verified": True}
        self.assertEqual(sample_key(flat), sample_key(wrapped))   # canonical fingerprint, wrapper-agnostic

    def test_distinct_wrapped_rows_still_distinct(self):
        a = {"quadruplet": {"instruction": "i", "code": "a", "testbench": "t"}}
        b = {"quadruplet": {"instruction": "i", "code": "b", "testbench": "t"}}
        self.assertNotEqual(sample_key(a), sample_key(b))

    def test_identical_flat_rows_still_collide(self):
        # F5: the unwrap fix must not weaken real dedup — identical rows still share one key.
        a = {"instruction": "i", "code": "int f(void){return 1;}", "testbench": "t"}
        b = {"instruction": "i", "code": "int f(void){return 1;}", "testbench": "t"}
        self.assertEqual(sample_key(a), sample_key(b))


if __name__ == "__main__":
    unittest.main()
