"""Pin the single-point-admit measurement (Pass-1 #00 residual tool)."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "_measure", os.path.join(_REPO, "scripts", "measure_single_point_admits.py"))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)


class TestMeasureSinglePoint(unittest.TestCase):
    def test_classifies_single_multi_and_no_assert(self):
        data = [
            {"quadruplet": {"testbench": "int main(void){ assert(f(5)==25); return 0; }"}},   # single
            {"quadruplet": {"testbench": "int main(void){ assert(f(2,3)==5); assert(f(1,1)==2); }"}},  # multi
            {"quadruplet": {"testbench": "int main(void){ printf(\"%d\", f(3)); return 0; }"}},  # no assert
        ]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ds.json")
            with open(p, "w") as f:
                json.dump(data, f)
            r = _m.measure(p)
        self.assertEqual((r["single_point"], r["multi_point"], r["no_assert"], r["total"]), (1, 1, 1, 3))
        self.assertAlmostEqual(r["single_point_fraction"], 1 / 3, places=3)

    def test_missing_or_nonlist_returns_none(self):
        self.assertIsNone(_m.measure("/no/such/path.json"))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "obj.json")
            with open(p, "w") as f:
                json.dump({"not": "a list"}, f)
            self.assertIsNone(_m.measure(p))


if __name__ == "__main__":
    unittest.main()
