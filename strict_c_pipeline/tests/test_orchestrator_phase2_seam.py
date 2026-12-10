"""Regression-pin for the Phase 2 orchestrator seam (the gap c-models caught at 4671617c).

The H6/R6 audit-trail flow requires admit_c_quad's tier-(b) admit-with-evidence return
(`spec_evidence` + `spec_judge_verdict` at top-level) to be propagated through orchestrator.py's
save layer into `v_res` (item["verification"]). Without this propagation, the converter's
verification-level read finds neither field and the JSONL line lacks the audit trail entirely.

Unit tests on admit_c_quad's wiring (f39492d) AND converter's persistence (c58aced/d09f4fe/2bce8ba)
ALL passed against assumed-format synthetic samples, but the orchestrator seam silently dropped
the verdict-half (and originally both halves, until c-models's 2bce8ba taught the converter to read
verification-level). This test pins the propagation against silent removal.

The behavioral test simulates the orchestrator's copy logic directly; the structural test asserts
the propagation lines are present at BOTH save sites (base + evolve).
"""
import pathlib
import unittest


class TestOrchestratorPhase2Seam(unittest.TestCase):

    def test_ssot_helper_is_one_object_via_both_import_paths(self):
        """Regression: engine.carry_spec_markers IS spec_markers.carry_spec_markers (same object).

        The 2026-06-28 reconcile (thread e001a84d) settled the parallel-implementation
        collision by making spec_markers.py canonical + engine.py a re-export. After the
        reconcile, both import paths MUST resolve to the same function object -- if they
        ever diverge (e.g., someone re-introduces a local def in engine.py), the SSOT
        invariant the codex finding aimed for is silently broken again.
        """
        from src.verification.engine import carry_spec_markers as via_engine
        from src.verification.spec_markers import carry_spec_markers as via_module
        self.assertIs(via_engine, via_module,
            "SSOT regression: engine.carry_spec_markers and spec_markers.carry_spec_markers "
            "are different objects. engine.py must re-export from spec_markers, not duplicate.")

    def test_orchestrator_uses_ssot_helper_at_both_save_sites(self):
        """Structural regression: BOTH orchestrator save sites use carry_spec_markers SSOT.

        Codex's H6-seam extension (thread 409c5148, 2026-06-28T06:10:55Z) showed that 6
        independent copy-lines drift -- the original orchestrator copied spec_evidence but
        the other 4 sites dropped both markers. The SSOT helper carry_spec_markers
        prevents this by giving every writer one call to make. The orchestrator was the
        first refactored; the other 4 writers (admit_output_candidates, run_induction,
        star_loop, repair_bugfix) are c-models's follow-up per the division.
        """
        orch_path = (pathlib.Path(__file__).parent.parent
                     / "src" / "generation" / "orchestrator.py")
        orch_text = orch_path.read_text()
        # Both save sites must use the SSOT helper
        helper_call = "carry_spec_markers(v_res, adm)"
        count = orch_text.count(helper_call)
        self.assertGreaterEqual(count, 2,
            f"Expected carry_spec_markers SSOT call at BOTH orchestrator save sites "
            f"(base + evolve); found {count}. Regression of the SSOT contract -- "
            f"silent-drop risk reintroduced.")
        # The import must be present too. Search by source-pattern (not by
        # hard-coded line number) so future imports added above don't
        # false-fail — caught when sp's 8th-pass twin-gap fix added a
        # difficulty-stamping import block ahead of the line-7 assertion.
        # Sp's "test-infrastructure-as-production-mirror" umbrella, sub-pattern
        # (b) test-helper-shape-audit: assertion was line-anchored when it
        # should have been pattern-anchored.
        for line in orch_text.splitlines():
            if line.startswith("from src.verification.engine import"):
                self.assertIn("carry_spec_markers", line,
                    "carry_spec_markers must be in the src.verification.engine "
                    "import. Found the import but the name was dropped.")
                break
        else:
            self.fail("No `from src.verification.engine import` line found.")

    def test_carry_spec_markers_helper_merges_both_markers(self):
        """Behavioral pin: carry_spec_markers SSOT helper merges both markers when present.

        Replaces six independent copy-lines with a single helper -- any change that breaks
        the merge contract (drops a field, mutates input, fails to spread) breaks the H6/R6
        chain across all 6 writer sites at once. Pin the contract.
        """
        from src.verification.engine import carry_spec_markers
        adm = {
            "admitted": True,
            "verification": {"success": True, "errors": [], "failure_kind": None},
            "spec_evidence": [{"function": "square", "input": "200",
                               "boundary_key": ("a", "b"), "ub_kind": "signed-overflow"}],
            "spec_judge_verdict": {"task_justified": True,
                                    "evidence": ["instruction quote: x in [0,100)"],
                                    "verdict": "admit", "errors": []},
        }
        record = {"success": True, "errors": [], "failure_kind": None}
        result = carry_spec_markers(record, adm)
        self.assertIn("spec_evidence", result)
        self.assertIn("spec_judge_verdict", result)
        self.assertEqual(result["spec_judge_verdict"]["verdict"], "admit")
        self.assertEqual(result["spec_evidence"][0]["ub_kind"], "signed-overflow")
        # Original verification fields preserved.
        self.assertTrue(result["success"])

    def test_carry_spec_markers_helper_no_op_when_absent(self):
        """When admit_c_quad returns no spec markers (common non-tier-(b) admit path),
        the helper returns the record byte-equivalent -- no spurious keys.
        Back-compat regression pin (matters for the 5 non-orchestrator writer sites)."""
        from src.verification.engine import carry_spec_markers
        adm = {
            "admitted": True,
            "verification": {"success": True, "errors": [], "failure_kind": None},
            # No spec_evidence, no spec_judge_verdict.
        }
        record = {"success": True, "errors": [], "failure_kind": None}
        result = carry_spec_markers(record, adm)
        self.assertNotIn("spec_evidence", result)
        self.assertNotIn("spec_judge_verdict", result)
        self.assertEqual(result, record)

    def test_carry_spec_markers_does_not_mutate_input(self):
        """Helper must return a new dict, not mutate the input record. The {**record, k: v}
        pattern preserves this; an in-place setdefault would not. Pin against future regression."""
        from src.verification.engine import carry_spec_markers
        adm = {"spec_evidence": [{"x": 1}], "spec_judge_verdict": {"verdict": "admit"}}
        record = {"success": True}
        original_record = dict(record)
        result = carry_spec_markers(record, adm)
        self.assertEqual(record, original_record,
            "carry_spec_markers must NOT mutate the input record.")
        self.assertIsNot(result, record, "Helper must return a new dict, not the input.")


if __name__ == "__main__":
    unittest.main()
