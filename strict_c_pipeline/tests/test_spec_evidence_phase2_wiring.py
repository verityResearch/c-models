"""Phase 2 wiring tests for spec_evidence-judge dispatch from admit_c_quad's tier-(b) branch.

Phase 1 (eeea618 + fdc0ec8) landed the `judge_spec_evidence` helper independently.
Phase 2 (this commit) wires it into engine.py's admit_c_quad: when STRICT_C_SPEC_JUDGE_URL
is set, an F6 tier-(b) quarantine is dispatched to the judge; only verdict=="admit"
transitions to admitted-with-evidence. Reject/inconclusive (or judge unwired) preserves
the quarantine. Tests cover the wiring's four states + the H6 persistence shape.
"""
import os
import unittest
from unittest.mock import patch, AsyncMock


class TestSpecEvidenceWiringDefaultOff(unittest.TestCase):
    """STRICT_C_SPEC_JUDGE_URL unset -> quarantine preserved exactly as before Phase 2."""

    def test_instruction_only_bounds_route_to_review_not_conviction(self):
        from src.verification.engine import _forced_edge_overflow_check
        finding = {"fired": True, "function": "f", "input": "50000",
                   "boundary_key": "overflow", "ub_kind": "signed-overflow"}
        with patch("src.verification.forced_edge_audit.forced_edge_audit",
                   return_value=[finding]):
            verdict, findings = _forced_edge_overflow_check(
                "int f(int a){return a*a;}", "Multiply the input by itself.",
                instruction="Return the square. Precondition: 0 <= a <= 100.")
        self.assertEqual(verdict, "evidence")
        self.assertEqual(findings, [finding])

    def test_unbounded_instruction_preserves_overflow_rejection(self):
        from src.verification.engine import _forced_edge_overflow_check
        finding = {"fired": True, "function": "f", "input": "50000",
                   "boundary_key": "overflow", "ub_kind": "signed-overflow"}
        with patch("src.verification.forced_edge_audit.forced_edge_audit",
                   return_value=[finding]):
            verdict, _ = _forced_edge_overflow_check(
                "int f(int a){return a*a;}", "Multiply the input by itself.",
                instruction="Return the square of any int.")
        self.assertEqual(verdict, "wrong_code")

    def test_instruction_bounds_cannot_mask_probe_infrastructure_failure(self):
        from src.verification.engine import _forced_edge_overflow_check
        finding = {"fired": True, "input": "probe",
                   "boundary_key": "forced_edge_infrastructure_error"}
        with patch("src.verification.forced_edge_audit.forced_edge_audit",
                   return_value=[finding]):
            verdict, _ = _forced_edge_overflow_check(
                "int f(int a){return a*a;}", "Multiply the input by itself.",
                instruction="Precondition: 0 <= a <= 100.")
        self.assertEqual(verdict, "infrastructure_error")

    def test_unset_judge_url_preserves_quarantine(self):
        # When the env var is unset, admit_c_quad's tier-(b) branch must NOT attempt to dispatch
        # to the judge -- the helper would short-circuit to inconclusive anyway, but a direct env
        # check avoids the import + the no-op call. The quarantine result matches the pre-Phase-2
        # shape (no spec_judge_verdict key in the result dict).
        from src.verification.engine import admit_c_quad
        # Simulate the tier-(b) code path by mocking _forced_edge_overflow_check to return
        # ("evidence", [findings]) so the wiring branch is exercised. The actual code/testbench
        # don't matter for this test -- the F6 stub forces the tier-(b) path.
        with patch.dict(os.environ, {}, clear=False):
            if "STRICT_C_SPEC_JUDGE_URL" in os.environ:
                del os.environ["STRICT_C_SPEC_JUDGE_URL"]
            with patch("src.verification.engine._forced_edge_overflow_check") as f6:
                f6.return_value = ("evidence", [{"function": "f", "input": "INT_MAX",
                                                  "boundary_key": ("a", "b"), "ub_kind": "signed-overflow"}])
                # Stub all the upstream gates so we reach the tier-(b) branch.
                with patch("src.verification.engine.verify_reasoning") as vr, \
                     patch("src.verification.engine.verify_testbench_adequacy") as ta:
                    vr.return_value = {"passed": True, "errors": []}
                    ta.return_value = {"passed": True, "errors": []}
                    verifier_stub = _StubVerifier()
                    res = admit_c_quad(verifier_stub, {"code": "int f(int a){return a;}",
                                                       "testbench": "x", "reasoning": "Return the input.",
                                                       "instruction": "Precondition: 0 <= a <= 100."})
                    self.assertEqual(f6.call_args.kwargs["instruction"],
                                     "Precondition: 0 <= a <= 100.")
                    self.assertFalse(res["admitted"])
                    self.assertEqual(res["verification"]["failure_kind"],
                                     "spec_overflow_narrowing_quarantined")
                    # H6 persistence: spec_evidence is attached even on quarantine (existing behavior);
                    # spec_judge_verdict is ABSENT when judge isn't wired.
                    self.assertIn("spec_evidence", res)
                    self.assertNotIn("spec_judge_verdict", res)


class TestSpecEvidenceWiringAdmitPath(unittest.TestCase):
    """STRICT_C_SPEC_JUDGE_URL set + judge returns admit -> tier-(b) -> admitted-with-evidence."""

    def test_judge_admit_transitions_to_admitted_with_evidence(self):
        from src.verification.engine import admit_c_quad
        verdict_dict = {"task_justified": True,
                        "evidence": ["instruction quote 1", "instruction quote 2"],
                        "verdict": "admit", "errors": []}
        with patch.dict(os.environ, {"STRICT_C_SPEC_JUDGE_URL": "http://judge.local"}):
            with patch("src.verification.engine._forced_edge_overflow_check") as f6, \
                 patch("src.verification.spec_evidence_judge.judge_spec_evidence",
                       new_callable=AsyncMock) as judge_mock, \
                 patch("src.verification.engine.verify_reasoning") as vr, \
                 patch("src.verification.engine.verify_testbench_adequacy") as ta:
                f6.return_value = ("evidence", [{"function": "f", "input": "200",
                                                  "boundary_key": ("a", "b"), "ub_kind": "signed-overflow"}])
                judge_mock.return_value = verdict_dict
                vr.return_value = {"passed": True, "errors": []}
                ta.return_value = {"passed": True, "errors": []}
                verifier_stub = _StubVerifier()
                res = admit_c_quad(verifier_stub, {"code": "int f(int a){return a*a;}",
                                                    "testbench": "x", "reasoning": "narrowed to [0,100)",
                                                    "instruction": "Write a square-of-int function."})
                self.assertTrue(res["admitted"], f"expected admit; got {res}")
                # H6 persistence: BOTH fields attached so the converter can serialize them to JSONL.
                self.assertEqual(res["spec_evidence"][0]["ub_kind"], "signed-overflow")
                self.assertEqual(res["spec_judge_verdict"]["verdict"], "admit")
                self.assertEqual(res["spec_judge_verdict"]["evidence"], verdict_dict["evidence"])


class TestSpecEvidenceWiringQuarantineConfirmedByJudge(unittest.TestCase):
    """Judge runs and returns reject OR inconclusive -> quarantine preserved + judge verdict attached."""

    def test_judge_reject_confirms_quarantine(self):
        from src.verification.engine import admit_c_quad
        verdict_dict = {"task_justified": False, "evidence": [],
                        "verdict": "reject", "errors": ["narrowing prose is a convenient dodge"]}
        with patch.dict(os.environ, {"STRICT_C_SPEC_JUDGE_URL": "http://judge.local"}):
            with patch("src.verification.engine._forced_edge_overflow_check") as f6, \
                 patch("src.verification.spec_evidence_judge.judge_spec_evidence",
                       new_callable=AsyncMock) as judge_mock, \
                 patch("src.verification.engine.verify_reasoning") as vr, \
                 patch("src.verification.engine.verify_testbench_adequacy") as ta:
                f6.return_value = ("evidence", [{"function": "f", "input": "200",
                                                  "boundary_key": ("a", "b"), "ub_kind": "signed-overflow"}])
                judge_mock.return_value = verdict_dict
                vr.return_value = {"passed": True, "errors": []}
                ta.return_value = {"passed": True, "errors": []}
                verifier_stub = _StubVerifier()
                res = admit_c_quad(verifier_stub, {"code": "int f(int a){return a*a;}",
                                                    "testbench": "x", "reasoning": "narrowed to [0,100)",
                                                    "instruction": "Write a square-of-int function."})
                self.assertFalse(res["admitted"])
                self.assertEqual(res["verification"]["failure_kind"],
                                 "spec_overflow_narrowing_quarantined")
                # H6 persistence on quarantine-confirmed: spec_judge_verdict IS attached so the
                # audit trail captures the judge's reject reason (not just the quarantine state).
                self.assertIn("spec_judge_verdict", res)
                self.assertEqual(res["spec_judge_verdict"]["verdict"], "reject")
                # The error message should name that the judge ran + the verdict.
                err_text = " ".join(res["verification"]["errors"])
                self.assertIn("'reject'", err_text)

    def test_judge_inconclusive_confirms_quarantine(self):
        from src.verification.engine import admit_c_quad
        verdict_dict = {"task_justified": False, "evidence": [],
                        "verdict": "inconclusive", "errors": ["judge unreachable: ConnectionError"]}
        with patch.dict(os.environ, {"STRICT_C_SPEC_JUDGE_URL": "http://judge.local"}):
            with patch("src.verification.engine._forced_edge_overflow_check") as f6, \
                 patch("src.verification.spec_evidence_judge.judge_spec_evidence",
                       new_callable=AsyncMock) as judge_mock, \
                 patch("src.verification.engine.verify_reasoning") as vr, \
                 patch("src.verification.engine.verify_testbench_adequacy") as ta:
                f6.return_value = ("evidence", [{"function": "f", "input": "200",
                                                  "boundary_key": ("a", "b"), "ub_kind": "signed-overflow"}])
                judge_mock.return_value = verdict_dict
                vr.return_value = {"passed": True, "errors": []}
                ta.return_value = {"passed": True, "errors": []}
                verifier_stub = _StubVerifier()
                res = admit_c_quad(verifier_stub, {"code": "int f(int a){return a*a;}",
                                                    "testbench": "x", "reasoning": "narrowed to [0,100)",
                                                    "instruction": "Write a square-of-int function."})
                self.assertFalse(res["admitted"])
                self.assertEqual(res["spec_judge_verdict"]["verdict"], "inconclusive")


class TestRunJudgeSyncRobustness(unittest.TestCase):
    """_run_judge_sync must work from no-loop sync context AND inside a running loop."""

    def test_no_loop_sync_call(self):
        from src.verification.engine import _run_judge_sync
        async def trivial():
            return {"verdict": "admit"}
        result = _run_judge_sync(trivial())
        self.assertEqual(result["verdict"], "admit")

    def test_inside_running_loop_call(self):
        # Simulate the rare case: admit_c_quad invoked from a thread with a running event loop.
        # _run_judge_sync detects this and runs the coro in a separate-thread fresh loop.
        import asyncio
        from src.verification.engine import _run_judge_sync

        async def trivial():
            return {"verdict": "admit"}

        async def caller():
            # Inside a running loop: _run_judge_sync must not raise "cannot be called from a
            # running event loop"; the defensive ThreadPoolExecutor branch handles it.
            return _run_judge_sync(trivial())

        result = asyncio.run(caller())
        self.assertEqual(result["verdict"], "admit")


class _StubVerifier:
    """Minimal VerificationEngine stub: success verify_c_code + discriminating testbench."""
    require_distinct_outputs = False

    def verify_c_code(self, code, testbench, link=True):
        return {"success": True, "errors": [],
                "layers": {"static_analysis": True, "compilation": True, "execution": True}}

    def verify_testbench_discriminates(self, code, testbench):
        return {"conclusive": True, "discriminates": True, "errors": [], "unprobeable_target": False}

    def verify_testbench_discriminates_trap(self, code, testbench):
        return {"conclusive": True, "discriminates": True, "errors": []}


if __name__ == "__main__":
    unittest.main()
