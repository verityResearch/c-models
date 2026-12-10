"""Phase 3 wiring tests for thought-trace checks in admit_c_quad."""

import os
import unittest
from unittest.mock import AsyncMock, patch


_QUAD = {
    "instruction": "Implement add.",
    "reasoning": "The code returns a + b and the testbench checks add(2, 3).",
    "code": "int add(int a, int b) { return a + b; }",
    "testbench": "int add(int,int); int main(void){ return add(2,3)==5 ? 0 : 1; }",
}


class _StubVerifier:
    require_distinct_outputs = False

    def __init__(self, success=True):
        self._success = success

    def verify_c_code(self, code, testbench, link=True):
        if not self._success:
            return {
                "success": False,
                "failure_kind": "testbench_rejection",
                "errors": ["wrong output"],
            }
        return {"success": True, "errors": [],
                "layers": {"static_analysis": True, "compilation": True, "execution": True}}

    def verify_testbench_discriminates(self, code, testbench):
        return {"conclusive": True, "discriminates": True, "errors": []}

    def verify_testbench_discriminates_trap(self, code, testbench):
        return {"conclusive": True, "discriminates": True, "errors": []}


class TestAdmitThoughtTraceWiring(unittest.TestCase):
    def _run_with_upstream_passes(self, verifier=None, env=None, det=None, judge=None):
        from src.verification.engine import admit_c_quad

        env = env or {}
        det = det or {"rejected": False, "reasons": []}
        judge = judge or {
            "sound": False,
            "flaws": [],
            "verdict": "inconclusive",
            "errors": [],
        }
        with patch.dict(os.environ, env, clear=True), \
                patch("src.verification.engine.verify_testbench_adequacy") as ta, \
                patch("src.verification.engine.verify_reasoning") as vr, \
                patch("src.verification.engine._forced_edge_overflow_check") as f6, \
                patch("src.verification.thought_trace.check_thought_trace") as det_mock, \
                patch("src.verification.thought_judge.judge_thought_soundness",
                      new_callable=AsyncMock) as judge_mock:
            ta.return_value = {"passed": True, "errors": []}
            vr.return_value = {"passed": True, "errors": []}
            f6.return_value = ("clear", [])
            det_mock.return_value = det
            judge_mock.return_value = judge

            result = admit_c_quad(verifier or _StubVerifier(), dict(_QUAD))
            return result, det_mock, judge_mock

    def test_default_off_keeps_admitted_sample_and_skips_thought_layer(self):
        result, det_mock, judge_mock = self._run_with_upstream_passes()

        self.assertTrue(result["admitted"], result)
        self.assertEqual(det_mock.call_count, 0)
        self.assertEqual(judge_mock.call_count, 0)
        self.assertNotIn("thought_verdict", result)

    def test_false_like_and_unknown_flags_skip_the_thought_layer(self):
        for flag in ("", "0", "false", "off", "no", " FALSE ", "\tOff\n", "typo", "2"):
            with self.subTest(flag=flag):
                result, deterministic, judge = self._run_with_upstream_passes(
                    env={"STRICT_C_THOUGHT_TRACE": flag},
                    det={"rejected": True, "reasons": ["must not run"]},
                )
                self.assertTrue(result["admitted"], result)
                self.assertNotIn("thought_verdict", result)
                deterministic.assert_not_called()
                judge.assert_not_called()

    def test_explicit_true_values_enable_the_thought_layer(self):
        for flag in ("1", "true", "yes", "on", " TRUE ", "\tOn\n"):
            with self.subTest(flag=flag):
                result, deterministic, judge = self._run_with_upstream_passes(
                    env={"STRICT_C_THOUGHT_TRACE": flag},
                    det={"rejected": True, "reasons": ["observed contradiction"]},
                )
                self.assertFalse(result["admitted"], result)
                deterministic.assert_called_once()
                judge.assert_not_called()

    def test_judge_url_remains_an_independent_explicit_opt_in(self):
        result, deterministic, judge = self._run_with_upstream_passes(
            env={"STRICT_C_THOUGHT_TRACE": "0",
                 "STRICT_C_THOUGHT_JUDGE_URL": "http://judge.local"},
            judge={"verdict": "reject", "flaws": ["unsupported step"]},
        )
        self.assertFalse(result["admitted"], result)
        deterministic.assert_called_once()
        judge.assert_called_once()

    def test_deterministic_reject_demotes_admitted_sample(self):
        result, _, judge_mock = self._run_with_upstream_passes(
            env={"STRICT_C_THOUGHT_TRACE": "1"},
            det={
                "rejected": True,
                "reasons": ["reasoning claims a property absent from the testbench"],
            },
        )

        self.assertFalse(result["admitted"])
        self.assertEqual(result["verification"]["failure_kind"], "thought_trace_rejected")
        self.assertIn("thought trace", " ".join(result["verification"]["errors"]).lower())
        self.assertEqual(result["thought_verdict"]["verdict"], "reject")
        self.assertEqual(result["thought_verdict"]["deterministic_reasons"], [
            "reasoning claims a property absent from the testbench"
        ])
        self.assertEqual(judge_mock.call_count, 0)

    def test_judge_reject_demotes_admitted_sample(self):
        result, _, judge_mock = self._run_with_upstream_passes(
            env={"STRICT_C_THOUGHT_JUDGE_URL": "http://judge.local"},
            judge={
                "sound": False,
                "flaws": ["step 2 does not follow from the code"],
                "verdict": "reject",
                "errors": [],
            },
        )

        self.assertFalse(result["admitted"])
        self.assertEqual(result["verification"]["failure_kind"], "thought_trace_rejected")
        self.assertEqual(result["thought_verdict"]["judge_verdict"], "reject")
        self.assertEqual(result["thought_verdict"]["judge_flaws"], [
            "step 2 does not follow from the code"
        ])
        self.assertEqual(judge_mock.call_count, 1)

    def test_judge_pass_or_inconclusive_never_changes_admit(self):
        cases = [
            {"sound": True, "flaws": [], "verdict": "pass", "errors": []},
            {"sound": False, "flaws": [], "verdict": "inconclusive",
             "errors": ["judge unreachable"]},
        ]
        for judge in cases:
            with self.subTest(verdict=judge["verdict"]):
                result, _, _ = self._run_with_upstream_passes(
                    env={"STRICT_C_THOUGHT_JUDGE_URL": "http://judge.local"},
                    judge=judge,
                )

            self.assertTrue(result["admitted"], result)
            self.assertEqual(result["thought_verdict"]["judge_verdict"], judge["verdict"])

    def test_thought_judge_cannot_rescue_oracle_rejected_sample(self):
        result, det_mock, judge_mock = self._run_with_upstream_passes(
            verifier=_StubVerifier(success=False),
            env={"STRICT_C_THOUGHT_JUDGE_URL": "http://judge.local"},
            judge={"sound": True, "flaws": [], "verdict": "pass", "errors": []},
        )

        self.assertFalse(result["admitted"])
        self.assertEqual(result["verification"]["failure_kind"], "testbench_rejection")
        self.assertNotIn("thought_verdict", result)
        self.assertEqual(det_mock.call_count, 0)
        self.assertEqual(judge_mock.call_count, 0)


if __name__ == "__main__":
    unittest.main()
