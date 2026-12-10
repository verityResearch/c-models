"""F1 (codex audit): the strict-C converter must honor the verifier's REJECTION. A row carrying
verification.success != True must NOT become an SFT target just because its reasoning passes the CoT gate
-- the converter is the last bridge into training, so a false positive here becomes model behavior."""
import json
import os
import tempfile
import unittest

from src.generation.converter import convert_to_jsonl

_REASONING = ("Multiply n by itself; for n where n*n stays within the int domain this returns the square, "
              "a substantive derivation of the intended algorithm and its valid bound.")
_QUAD = {"instruction": "Square the input n.", "reasoning": _REASONING, "code": "int sq(int n){return n*n;}"}


class TestConverterAdmission(unittest.TestCase):
    def _convert(self, samples, **kw):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            with open(ip, "w") as f:
                json.dump(samples, f)
            convert_to_jsonl(ip, op, **kw)
            with open(op) as f:
                return [json.loads(line) for line in f if line.strip()]

    def test_rejected_verification_is_dropped(self):
        # success=False, reasoning passes -> still must NOT be emitted (the probe codex ran)
        rows = self._convert([{"quadruplet": _QUAD,
                               "verification": {"success": False, "failure_kind": "testbench_rejection"}}])
        self.assertEqual(rows, [])

    def test_successful_verification_is_admitted(self):
        rows = self._convert([{"quadruplet": _QUAD, "verification": {"success": True}}])
        self.assertEqual(len(rows), 1)

    def test_contradictory_or_malformed_pass_evidence_is_not_a_target(self):
        for extra in (
            {"errors": ["execution failed"]}, {"errors": "unavailable"},
            {"failure_kind": "infrastructure_error"},
            {"layers": {"execution": False}},
            {"layers": {"execution": "true"}}, {"layers": []},
        ):
            with self.subTest(extra=extra):
                rows = self._convert([{"quadruplet": _QUAD,
                                       "verification": {"success": True, **extra}}])
                self.assertEqual(rows, [])

    def test_legacy_partial_layers_preserve_consistent_pass(self):
        rows = self._convert([{"quadruplet": _QUAD, "verification": {
            "success": True, "errors": [], "failure_kind": None,
            "layers": {"compilation": True, "optional": None}}}])
        self.assertEqual(len(rows), 1)

    def test_verification_without_explicit_success_is_dropped(self):
        # a verification object that does not assert success is not proven-verified
        rows = self._convert([{"quadruplet": _QUAD, "verification": {"failure_kind": "x"}}])
        self.assertEqual(rows, [])

    def test_no_marker_dropped_by_default_but_legacy_mode_can_admit(self):
        sample = [{"quadruplet": _QUAD}]                                  # legacy: no verification marker
        self.assertEqual(self._convert(sample), [])                       # default: fail closed
        self.assertEqual(len(self._convert(sample, require_verification=False)), 1)

    def test_rejected_row_dropped_even_with_passing_reasoning_and_markers(self):
        rows = self._convert([{"quadruplet": _QUAD,
                               "verification": {"success": False},
                               "spec_evidence": [{"x": 1}]}])
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
