"""F4 (codex audit) regression: repair_bugfix must PROVE the original buggy code
fails the same testbench the fix passed before writing a bug->fix pair.

A weak/shifted testbench could pass BOTH the original buggy code and the fix; that
yields a "buggy" example whose own testbench never demonstrates the bug. repair_one
must reject such a pair (return a non-REPAIRED status, write nothing), and only emit
a REPAIRED pair when the buggy half provably FAILS the fix testbench for a real defect.

The verifier and the admission chokepoint are mocked, so no real gcc/Docker is needed
(mirrors how tests/test_reward.py patches verify_c_code).
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import repair_bugfix


def _rec():
    return {
        "quadruplet": {
            "topic": "arithmetic",
            "instruction": "This code has a defect. Find the root cause and fix it.",
            "code": "int add(int a, int b){ return a - b; }",   # the buggy input
            "testbench": "int main(void){ return 0; }",
            "defect": {"diagnostic": "wrong op", "tags": ["logic"]},
        }
    }


def _teacher(fix_code, fix_tb):
    t = MagicMock()
    t.generate_quadruplet = AsyncMock(return_value={
        "code": fix_code, "testbench": fix_tb, "reasoning": "use +",
    })
    return t


class RepairNegativeCheckTest(unittest.TestCase):
    def _run(self, teacher, verifier):
        sem = asyncio.Semaphore(1)
        return asyncio.run(repair_bugfix.repair_one(teacher, verifier, sem, _rec()))

    def test_pair_rejected_when_buggy_also_passes_testbench(self):
        """Fix is admitted, but the ORIGINAL buggy code ALSO passes the fix testbench
        -> the testbench cannot discriminate -> reject (do not write the pair)."""
        teacher = _teacher("int add(int a, int b){ return a + b; }",
                           "int main(void){ return 0; }")
        verifier = MagicMock()
        verifier.verify_c_code.return_value = {"success": True}   # buggy ALSO passes -> not proven buggy
        with patch.object(repair_bugfix, "admit_c_quad",
                          return_value={"admitted": True, "verification": {"success": True}}):
            status, payload, info = self._run(teacher, verifier)
        self.assertEqual(status, "NOT_DISCRIMINATED")
        self.assertNotEqual(status, "REPAIRED")
        verifier.verify_c_code.assert_called_once()   # the buggy half WAS re-checked

    def test_pair_admitted_when_buggy_fails_for_real_defect(self):
        """Fix admitted AND the buggy half fails the SAME testbench for a real defect
        -> REPAIRED, with the buggy-side failure evidence persisted."""
        teacher = _teacher("int add(int a, int b){ return a + b; }",
                           "int main(void){ return 0; }")
        verifier = MagicMock()
        verifier.verify_c_code.return_value = {
            "success": False, "failure_kind": "static_analysis", "errors": ["analyzer: wrong op"],
        }
        with patch.object(repair_bugfix, "admit_c_quad",
                          return_value={"admitted": True, "verification": {"success": True}}):
            status, payload, info = self._run(teacher, verifier)
        self.assertEqual(status, "REPAIRED")
        self.assertTrue(payload["buggy_verification"]["buggy_fails"])
        self.assertEqual(payload["buggy_verification"]["failure_kind"], "static_analysis")

    def test_pair_rejected_when_buggy_only_flakes(self):
        """An inconclusive infra failure (e.g. timeout) is NOT a proven defect -> reject,
        so we never manufacture a false 'buggy' finding from a flaky run."""
        teacher = _teacher("int add(int a, int b){ return a + b; }",
                           "int main(void){ return 0; }")
        verifier = MagicMock()
        verifier.verify_c_code.return_value = {
            "success": False, "failure_kind": "infrastructure_timeout", "errors": ["timeout"],
        }
        with patch.object(repair_bugfix, "admit_c_quad",
                          return_value={"admitted": True, "verification": {"success": True}}):
            status, payload, info = self._run(teacher, verifier)
        self.assertEqual(status, "NOT_DISCRIMINATED")


if __name__ == "__main__":
    unittest.main()
