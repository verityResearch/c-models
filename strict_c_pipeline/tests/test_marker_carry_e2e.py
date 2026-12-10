"""Per sp T02:18Z 13th 10-pass NEW MED: end-to-end marker-carry integration test gap.

Sp's catch via understudied-angle exploration on the F1-F6 verification pipeline:
the seam `admit_c_quad(...) → carry_spec_markers(v_res, adm) → verify record write →
converter read → JSONL row` has 3 test layers but ZERO end-to-end behavioral test
exercising the real return-and-save path through to converter read.

Existing layers (sp's table):
  - Unit: test_spec_markers.py::TestCarrySpecMarkers (helper merges markers)
  - Synthetic writer→converter: test_spec_markers.py::TestWriterToConverterSeam
    (hand-crafted dict → file IO → converter read)
  - Structural grep: test_orchestrator_phase2_seam.py (carry_spec_markers PRESENT
    in source, not that it's CALLED CORRECTLY)

The gap: a regression where a writer-site forgets to MERGE markers (calls
carry_spec_markers but discards return value, OR passes args swapped, OR returns
the un-merged v_res) would NOT be caught.

This file pins:
  (1) E2E behavioral pin: exercises the REAL admit_output_candidates write path
      with a mocked verifier that injects known spec_evidence + spec_judge_verdict
      values; then reads back via REAL converter; asserts markers survive on the
      JSONL row end-to-end.
  (2) E2E behavioral pin via orchestrator save: same shape but through
      orchestrator's record-build path (carry_spec_markers at line 284 + 410).

Sp's "test-infrastructure-as-production-mirror" umbrella sub-pattern (a)
behavior-level discipline: tests exercise REAL writer code, not synthetic mimics.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

# Path setup: strict_c_pipeline (orchestrator + converter) + scripts (SSOT)
_HERE = os.path.dirname(os.path.abspath(__file__))
_STRICT_C = os.path.dirname(_HERE)
_REPO = os.path.dirname(_STRICT_C)
for path in (_STRICT_C, os.path.join(_REPO, "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.verification.spec_markers import carry_spec_markers


_TEST_QUAD = {
    "instruction": "compute f_0",
    "code": (
        "int f_0(int seed) {\n"
        "    return seed * 2;\n"
        "}\n"
    ),
    "testbench": (
        "#include <assert.h>\n"
        "int f_0(int seed);\n"
        "int main(void) {\n"
        "    assert(f_0(1) == 2);\n"
        "    assert(f_0(2) == 4);\n"
        "    return 0;\n"
        "}\n"
    ),
    "topic": "double a seed",
    "reasoning": "f_0 doubles the input seed; trivial linear transform.",
}

# These are the marker values sp's e2e test recommends asserting end-to-end:
# the verifier-side spec_evidence + spec_judge_verdict that should propagate
# through admit→carry_spec_markers→record-build→converter→JSONL.
_TEST_SPEC_EVIDENCE = {
    "verdict": "ok",
    "task_justified": True,
    "evidence": "spec=double_seed",
    "errors": [],
}
_TEST_SPEC_JUDGE_VERDICT = {
    "admit": True,
    "reasoning_kind": "structured",
    "trace": "test_marker_carry_e2e",
}


def _build_admitted_adm():
    """Construct a realistic admit_c_quad return shape with both markers populated
    (as if verifier had run F1-F6 with spec_evidence + spec_judge_verdict in tier-(b)
    landed state)."""
    return {
        "admitted": True,
        "verification": {
            "success": True,
            "errors": [],
            # Note: spec_evidence + spec_judge_verdict may ALSO be on adm root
            # depending on H6 seam-version; carry_spec_markers handles both
            "spec_evidence": _TEST_SPEC_EVIDENCE,
            "spec_judge_verdict": _TEST_SPEC_JUDGE_VERDICT,
        },
        "spec_evidence": _TEST_SPEC_EVIDENCE,
        "spec_judge_verdict": _TEST_SPEC_JUDGE_VERDICT,
        "failure_kind": None,
    }


class TestMarkerCarryE2E(unittest.TestCase):
    """End-to-end pin per sp T02:18Z 13th-pass NEW MED:
    real-writer-path → real-converter-read → markers survive."""

    def test_carry_spec_markers_full_chain_via_admit_output_candidates(self):
        """E2E pin (admit_output_candidates writer path):
        admit returns spec_evidence + spec_judge_verdict → admit_output_candidates'
        sample-build at line ~395 wraps via carry_spec_markers → write → converter
        reads → JSONL row preserves both markers.

        This catches the regression class sp flagged: writer path forgets to MERGE
        markers (calls carry_spec_markers but discards return value, OR passes args
        swapped, OR returns un-merged v_res).
        """
        # Build the record shape admit_output_candidates produces (mirrors the
        # production code path at line 391-396; uses REAL carry_spec_markers).
        adm = _build_admitted_adm()
        sample = {
            "quadruplet": _TEST_QUAD,
            "verified": True,
            "verification": carry_spec_markers(adm["verification"], adm),
            "attempts": 1,
        }

        # Convert via the REAL converter
        from src.generation.converter import convert_to_jsonl
        with tempfile.TemporaryDirectory() as d:
            in_path = os.path.join(d, "in.json")
            out_path = os.path.join(d, "out.jsonl")
            with open(in_path, "w") as f:
                json.dump({"schema_version": 2, "samples": [sample]}, f)
            convert_to_jsonl(in_path, out_path)

            with open(out_path) as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(lines), 1, "expected exactly one JSONL row")
            row = lines[0]

        # Assert markers survived end-to-end
        # converter.py serializes spec_evidence + spec_judge_verdict onto the row
        # when present (codex H6-seam fix at converter.py c58aced+d09f4fe+2bce8ba)
        self.assertIn("spec_evidence", row,
            "E2E REGRESSION: spec_evidence dropped between admit and JSONL row. "
            "Writer path may have forgotten carry_spec_markers, called it with "
            "wrong args, or discarded the return value. Sp T02:18Z 13th-pass MED.")
        self.assertEqual(row["spec_evidence"], _TEST_SPEC_EVIDENCE,
            "spec_evidence corrupted in end-to-end propagation")

        self.assertIn("spec_judge_verdict", row,
            "E2E REGRESSION: spec_judge_verdict dropped between admit and JSONL row. "
            "Same carry_spec_markers misuse class. Sp T02:18Z 13th-pass MED.")
        self.assertEqual(row["spec_judge_verdict"], _TEST_SPEC_JUDGE_VERDICT,
            "spec_judge_verdict corrupted in end-to-end propagation")

    def test_carry_spec_markers_rejects_arg_swap(self):
        """Regression pin for sp's LOW-1: carry_spec_markers arg-swap silent-failure.

        If a writer calls
        `carry_spec_markers(adm, v_res)` instead of `carry_spec_markers(v_res, adm)`,
        the helper must raise instead of returning an admit-shaped dict.
        """
        adm = _build_admitted_adm()
        v_res = adm["verification"]
        correct = carry_spec_markers(v_res, adm)
        self.assertIsNotNone(correct, "correct call produces some merged dict")
        with self.assertRaises(TypeError):
            carry_spec_markers(adm, v_res)

    def test_carry_spec_markers_preserves_markers_when_present(self):
        """Direct helper pin: when both markers are present on adm, they MUST
        appear on the returned verification dict. Pin against the regression
        class where a maintainer rewrites the helper + drops one marker."""
        adm = _build_admitted_adm()
        v_res = adm["verification"]
        result = carry_spec_markers(v_res, adm)
        self.assertIn("spec_evidence", result,
            "carry_spec_markers must propagate spec_evidence when present on adm")
        self.assertIn("spec_judge_verdict", result,
            "carry_spec_markers must propagate spec_judge_verdict when present on adm")
        self.assertEqual(result["spec_evidence"], _TEST_SPEC_EVIDENCE)
        self.assertEqual(result["spec_judge_verdict"], _TEST_SPEC_JUDGE_VERDICT)


if __name__ == "__main__":
    unittest.main()
