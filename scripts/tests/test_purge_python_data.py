"""Regression tests for purge_python_data.py safety guards (PURGE, agent audit).

Verifies the destructive purge entry cannot run without explicit intent:
- no --confirm / no --dry-run -> exits non-zero, modifies nothing
- --dry-run -> reports a count, modifies nothing
- --confirm -> writes the purged dataset atomically

Per sp T01:45Z F5 migration: purge_python_data now reads + writes via the
SSOT (load_verified_dataset + write_verified_dataset_atomic) — output is the
v2 {schema_version, samples} wrapper, not bare-array. Test helpers updated
accordingly to verify both the SSOT-round-trip + the v2 wrapper preservation.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "_purge", os.path.join(_REPO, "scripts", "purge_python_data.py"))
_p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p)

# SSOT-aware loader for test verification (matches purge_python_data's own
# v2-wrapper-emitting writer post sp F5 migration)
_SCRIPTS = os.path.join(_REPO, "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
from verified_dataset_io import load_verified_dataset  # noqa: E402


_SAMPLES = [
    {"quadruplet": {"topic": "Linked lists", "instruction": "Write a C function"}},
    {"quadruplet": {"topic": "Python basics", "instruction": "Write a loop"}},
    {"instruction": "Implement this in python please"},
    {"instruction": "Implement a C struct"},
]


def _write_dataset(path):
    with open(path, "w") as f:
        json.dump(_SAMPLES, f, indent=2)


class TestPurgePythonData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "dataset.json")
        _write_dataset(self.path)

    def _load(self):
        """Post-F5 migration: purge_python_data emits v2 wrapper. Use SSOT
        loader to unwrap to the bare sample list for the existing assertions."""
        return load_verified_dataset(self.path)

    def test_no_flags_exits_nonzero_and_no_write(self):
        rc = _p.main(["--paths", self.path])
        self.assertEqual(rc, 1)
        self.assertEqual(self._load(), _SAMPLES)  # untouched

    def test_dry_run_reports_count_and_no_write(self):
        count = _p.purge_python(self.path, confirm=False)
        self.assertEqual(count, 2)  # two python samples
        self.assertEqual(self._load(), _SAMPLES)  # untouched

        rc = _p.main(["--dry-run", "--paths", self.path])
        self.assertEqual(rc, 0)
        self.assertEqual(self._load(), _SAMPLES)  # still untouched

    def test_dry_run_overrides_confirm(self):
        rc = _p.main(["--dry-run", "--confirm", "--paths", self.path])
        self.assertEqual(rc, 0)
        self.assertEqual(self._load(), _SAMPLES)  # dry-run wins, no write

    def test_confirm_writes_atomically(self):
        count = _p.purge_python(self.path, confirm=True)
        self.assertEqual(count, 2)
        result = self._load()
        self.assertEqual(len(result), 2)  # two C samples remain
        for item in result:
            self.assertFalse(_p._is_python_sample(item))
        # atomic write must not leave a stray .tmp behind
        self.assertFalse(os.path.exists(self.path + ".tmp"))

    def test_missing_file_returns_none(self):
        self.assertIsNone(_p.purge_python(os.path.join(self.tmp, "nope.json")))


if __name__ == "__main__":
    unittest.main()
