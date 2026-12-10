"""H6 seam SSOT: carry_spec_markers must move spec_evidence + spec_judge_verdict from an admit_c_quad
result onto the persisted verification, and the writer->converter chain must then surface both on the SFT
JSONL. This is the cross-component end-to-end check the per-side unit tests lacked (each side passed while
the orchestrator seam silently dropped the markers)."""
import json
import os
import tempfile
import unittest

from src.verification.spec_markers import carry_spec_markers
from src.generation.converter import convert_to_jsonl

_EV = [{"function": "sq", "input": "46341", "ub_kind": "signed integer overflow"}]
_SJV = {"task_justified": True, "evidence": ["bounds n <= 46340"], "verdict": "admit", "errors": []}
_TV = {"verdict": "pass", "deterministic_rejected": False, "deterministic_reasons": [],
       "judge_verdict": "not_run", "judge_flaws": [], "judge_errors": []}


class TestCarrySpecMarkers(unittest.TestCase):
    def test_merges_both_markers_when_present(self):
        adm = {"verification": {"success": True}, "spec_evidence": _EV, "spec_judge_verdict": _SJV}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertEqual(out["spec_evidence"], _EV)
        self.assertEqual(out["spec_judge_verdict"], _SJV)
        self.assertTrue(out["success"])

    def test_noop_when_absent_and_does_not_mutate(self):
        verification = {"success": True}
        adm = {"verification": verification}      # no markers
        out = carry_spec_markers(verification, adm)
        self.assertNotIn("spec_evidence", out)
        self.assertNotIn("spec_judge_verdict", out)
        self.assertNotIn("spec_evidence", verification)   # input untouched

    def test_rejects_swapped_arguments(self):
        adm = {"admitted": True, "verification": {"success": True}, "spec_evidence": _EV}
        with self.assertRaises(TypeError):
            carry_spec_markers(adm, adm["verification"])

    def test_carries_only_the_present_marker(self):
        adm = {"verification": {"success": True}, "spec_evidence": _EV}   # verdict absent
        out = carry_spec_markers(adm["verification"], adm)
        self.assertEqual(out["spec_evidence"], _EV)
        self.assertNotIn("spec_judge_verdict", out)

    def test_carries_discrimination_per_sp_26th_pass_new_high(self):
        """Per sp T04:27Z 26th-pass NEW HIGH: admit_c_quad produces `discrimination`
        (verify_testbench_discriminates probe result) alongside the spec markers,
        but the pre-fix helper carried only spec_evidence/spec_judge_verdict —
        leaving discrimination DROPPED at the save layer. compute_difficulty.py's
        discrimination_conclusiveness deriver (c-strict T00:14Z MED rewrite; Phase
        4 RUN-gate) cannot consume sample['verification']['discrimination'] if it
        isn't persisted there → upstream-fix prerequisite for the rewrite.

        This pin asserts discrimination is now carried via the SSOT helper (with
        the same back-compat shape as the spec markers)."""
        disc = {"conclusive": True, "discriminates": True, "errors": []}
        adm = {"verification": {"success": True}, "discrimination": disc}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertEqual(out["discrimination"], disc,
            "sp 26th-pass NEW HIGH: discrimination must be carried so the "
            "c-strict T00:14Z MED rewrite can consume sample['verification']"
            "['discrimination'] without an additional upstream-fix step")
        self.assertTrue(out["success"])  # verification baseline preserved

    def test_discrimination_carry_is_optional_back_compat(self):
        """Defensive: when discrimination is absent (e.g., rejected admits which
        return discrimination=None per admit_c_quad), helper is no-op — no
        regression to ordinary samples that don't carry discrimination."""
        # discrimination=None mirrors admit_c_quad's rejection-path return shape
        adm = {"verification": {"success": True}, "discrimination": None}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertNotIn("discrimination", out,
            "None-valued discrimination must be SKIPPED (no-op back-compat); "
            "rejected admits return discrimination=None per admit_c_quad")
        # Sample with no discrimination key at all (ordinary writer paths)
        adm = {"verification": {"success": True}}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertNotIn("discrimination", out)

    def test_carries_all_three_diagnostics_when_present(self):
        """All three carried-keys at once (spec_evidence + spec_judge_verdict +
        discrimination): full admit-time diagnostic propagation per the SSOT
        contract."""
        disc = {"conclusive": True, "discriminates": True, "errors": []}
        adm = {"verification": {"success": True},
               "spec_evidence": _EV, "spec_judge_verdict": _SJV,
               "discrimination": disc}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertEqual(out["spec_evidence"], _EV)
        self.assertEqual(out["spec_judge_verdict"], _SJV)
        self.assertEqual(out["discrimination"], disc)
        self.assertTrue(out["success"])

    def test_carries_thought_verdict_when_present(self):
        adm = {"verification": {"success": True}, "thought_verdict": _TV}
        out = carry_spec_markers(adm["verification"], adm)
        self.assertEqual(out["thought_verdict"], _TV)
        self.assertTrue(out["success"])


class TestWriterToConverterSeam(unittest.TestCase):
    """admit result -> carry_spec_markers (the writer step) -> saved-sample shape -> convert_to_jsonl ->
    both markers on the JSONL row. Mirrors what every writer seam now does."""

    def _admit_result(self):
        return {"admitted": True,
                "verification": {"success": True},
                "spec_evidence": _EV, "spec_judge_verdict": _SJV,
                "thought_verdict": _TV}

    def test_full_chain_persists_both_markers(self):
        adm = self._admit_result()
        quad = {"instruction": "Square the input n.",
                "reasoning": ("Multiply n by itself; for n where n*n stays within the int domain this "
                              "returns the square, a substantive derivation of the algorithm and its bound."),
                "code": "int sq(int n){return n*n;}"}
        # the writer step (every seam): merge markers into the persisted verification
        saved = {"quadruplet": quad, "verification": carry_spec_markers(adm["verification"], adm)}
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            with open(ip, "w") as f:
                json.dump([saved], f)
            convert_to_jsonl(ip, op)
            with open(op) as f:
                rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["spec_evidence"], _EV)
        self.assertEqual(rows[0]["spec_judge_verdict"], _SJV)
        self.assertEqual(rows[0]["thought_verdict"], _TV)


if __name__ == "__main__":
    unittest.main()
