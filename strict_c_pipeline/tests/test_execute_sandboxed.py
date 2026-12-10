"""Pass-1 #25: pin the verdict branches of _execute_sandboxed -- the PRODUCTION untrusted-exec path
(container_mode). The existing nonce/oversized/timeout soundness tests exercise only the host path
(_execute_on_host); this mirrors them for the sandbox path. No real Docker -- subprocess.Popen and the
byte-capped drain are mocked, so the verdict logic is tested deterministically on any box."""
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.verification.engine import VerificationEngine


class TestExecuteSandboxedVerdicts(unittest.TestCase):
    def _run(self, *, returncode=0, out="", err="", timed_out=False, oversized=False,
             nonce=None, docker=True):
        e = VerificationEngine(container_mode=True)
        result = {"layers": {}, "errors": []}
        if nonce is not None:
            result["_completion_nonce"] = nonce
        proc = MagicMock()
        proc.returncode = returncode
        which = (lambda n: "/usr/bin/docker" if n == "docker" else None) if docker else (lambda n: None)
        with patch("src.verification.engine.shutil.which", side_effect=which), \
                patch("src.verification.engine.subprocess.Popen", return_value=proc), \
                patch.object(e, "_communicate_capped", return_value=(out, err, timed_out, oversized)), \
                patch.object(e, "_docker_kill"):
            e._execute_sandboxed("/tmp/app", result)
        return result

    def test_worker_interrupt_force_removes_named_container(self):
        e = VerificationEngine(container_mode=True)
        result = {"layers": {}, "errors": []}
        proc = MagicMock()
        with patch("src.verification.engine.shutil.which", return_value="/usr/bin/docker"), \
                patch("src.verification.engine.subprocess.Popen", return_value=proc), \
                patch.object(e, "_communicate_capped", side_effect=KeyboardInterrupt), \
                patch.object(e, "_docker_kill") as cleanup:
            with self.assertRaises(KeyboardInterrupt):
                e._execute_sandboxed("/tmp/app", result)

        cleanup.assert_called_once()
        name, = cleanup.call_args.args
        self.assertTrue(name.startswith("vrfx_"))
        self.assertEqual(cleanup.call_args.kwargs, {"timeout": 15})

    def test_guard_interrupt_force_removes_named_container(self):
        e = VerificationEngine(container_mode=True)
        proc = MagicMock()
        with patch("src.verification.engine.shutil.which", return_value="/usr/bin/docker"), \
                patch("src.verification.engine.subprocess.Popen", return_value=proc), \
                patch.object(e, "_communicate_capped", side_effect=KeyboardInterrupt), \
                patch.object(e, "_docker_kill") as cleanup:
            with self.assertRaises(KeyboardInterrupt):
                e._safe_run_binary("/tmp/app", in_container=True)

        cleanup.assert_called_once()
        name, = cleanup.call_args.args
        self.assertTrue(name.startswith("vrfg_"))
        self.assertEqual(cleanup.call_args.kwargs, {"timeout": 15})

    def test_docker_absent_fails_closed_without_executing(self):
        # The load-bearing sandbox invariant: container_mode + no docker -> never run untrusted code.
        r = self._run(docker=False)
        self.assertEqual(r["failure_kind"], "infrastructure_error")
        self.assertNotIn("execution", r["layers"])   # execution branch never reached

    def test_nonce_present_and_rc0_passes(self):
        r = self._run(returncode=0, out="prefix NONCE123 suffix", nonce="NONCE123")
        self.assertTrue(r["layers"]["execution"])

    def test_rc0_without_nonce_is_testbench_incomplete(self):
        # Early-exit / hijacked-main: exits 0 but the completion sentinel is absent.
        r = self._run(returncode=0, out="no sentinel", nonce="NONCE123")
        self.assertFalse(r["layers"]["execution"])
        self.assertEqual(r["failure_kind"], "testbench_incomplete")

    def test_oversized_output_is_rejected(self):
        r = self._run(returncode=0, out="NONCE123", nonce="NONCE123", oversized=True)
        self.assertFalse(r["layers"]["execution"])
        self.assertEqual(r["failure_kind"], "testbench_rejection")

    def test_capped_timeout_is_infrastructure_timeout(self):
        r = self._run(timed_out=True)
        self.assertEqual(r["failure_kind"], "infrastructure_timeout")

    def test_docker_exit_124_is_candidate_forge_not_infra(self):
        # Audit LOW#1: `timeout -s KILL` emits 137 on a real timeout, never 124 -- so a 124 on the
        # sandbox path can only be the candidate's own exit(124). It must NOT be honored as an
        # infrastructure_timeout (that would let a candidate escape a failure verdict into the
        # re-harvest bucket); it is a normal non-zero -> testbench_rejection.
        r = self._run(returncode=124, out="NONCE123", nonce="NONCE123", err="candidate exit 124")
        self.assertEqual(r["failure_kind"], "testbench_rejection")
        self.assertFalse(r["layers"].get("execution"))

    def test_guard_exit_124_is_completed_candidate_status(self):
        engine = VerificationEngine(container_mode=True)
        process = MagicMock()
        process.returncode = 124
        with patch(
            "src.verification.engine.shutil.which",
            return_value="/usr/bin/docker",
        ), patch(
            "src.verification.engine.subprocess.Popen",
            return_value=process,
        ), patch.object(
            engine,
            "_communicate_capped",
            return_value=("", "candidate exit 124", False, False),
        ), patch.object(engine, "_docker_kill"):
            result = engine._safe_run_binary(
                "/tmp/app", in_container=True, report_status=True
            )
        self.assertEqual(
            result, (124, "", "candidate exit 124", "completed")
        )

    def test_docker_exit_137_is_infrastructure_timeout(self):
        # Audit H1 (fable5 full-audit 2026-07-02): the sandbox runs `timeout -s KILL`, which
        # returns 137 (128+SIGKILL), NOT 124 — so a real in-container timeout fell through to
        # testbench_rejection with compilation=True and banked T2 reward for a non-terminating
        # rollout (defeating the while(1) reward-hack cap on the production GRPO path), and
        # diverged from host-mode classification (platform-divergence policy).
        r = self._run(returncode=137)
        self.assertEqual(r["failure_kind"], "infrastructure_timeout")

    def test_daemon_error_code_is_infrastructure_error(self):
        r = self._run(returncode=125, err="docker daemon down")
        self.assertEqual(r["failure_kind"], "infrastructure_error")

    def test_nonzero_exit_is_testbench_rejection(self):
        r = self._run(returncode=1, out="NONCE123", nonce="NONCE123", err="assert failed")
        self.assertFalse(r["layers"]["execution"])
        self.assertEqual(r["failure_kind"], "testbench_rejection")

    def test_lsan_runtime_abort_is_infrastructure_error(self):
        r = self._run(
            returncode=1,
            err="==17==LeakSanitizer has encountered a fatal error.\n"
                "==17==HINT: LeakSanitizer does not work under ptrace",
        )

        self.assertFalse(r["layers"]["execution"])
        self.assertEqual(r["failure_kind"], "infrastructure_error")
        self.assertIn("Sanitizer Infrastructure Error", r["errors"][0])

    def test_genuine_lsan_leak_remains_testbench_rejection(self):
        # The infrastructure regex is deliberately narrow. A real leak report
        # remains candidate evidence and must not be moved to the retry bucket.
        r = self._run(
            returncode=1,
            err="ERROR: LeakSanitizer: detected memory leaks\n"
                "Direct leak of 64 byte(s) in 1 object(s)",
        )

        self.assertFalse(r["layers"]["execution"])
        self.assertEqual(r["failure_kind"], "testbench_rejection")

    def test_signalled_client_is_infrastructure_and_requires_container_cleanup(self):
        for error in ("", "partial client output"):
            with self.subTest(error=error):
                engine = VerificationEngine(container_mode=True)
                result = {"layers": {}, "errors": []}
                process = MagicMock(returncode=-signal.SIGTERM)
                with patch("src.verification.engine.shutil.which", return_value="/usr/bin/docker"), \
                        patch("src.verification.engine.subprocess.Popen", return_value=process), \
                        patch.object(engine, "_communicate_capped", return_value=("", error, False, False)), \
                        patch.object(engine, "_docker_kill") as cleanup:
                    engine._execute_sandboxed("/unused/app", result)
                self.assertEqual(result["failure_kind"], "infrastructure_error", result)
                self.assertFalse(result["layers"].get("execution"))
                self.assertIn(str(signal.SIGTERM.value), result["errors"][0])
                self.assertIn("client", result["errors"][0].lower())
                cleanup.assert_called_once()
                self.assertTrue(cleanup.call_args.args[0].startswith("vrfx_"))


class TestHostSignalVerdicts(unittest.TestCase):
    def _run(self, returncode, error="", *, timed_out=False, oversized=False):
        engine = VerificationEngine(container_mode=False)
        result = {"layers": {}, "errors": []}
        process = MagicMock(returncode=returncode)
        with patch("src.verification.engine.subprocess.Popen", return_value=process), \
                patch.object(engine, "_communicate_capped", return_value=("", error, timed_out, oversized)):
            engine._execute_on_host("/unused/app", result)
        return result

    def test_empty_signal_deaths_are_not_semantic_verdicts(self):
        for number in (signal.SIGKILL, signal.SIGTERM, signal.SIGSEGV, signal.SIGABRT):
            with self.subTest(signal=number):
                result = self._run(-number, " \n")
                self.assertEqual(result["failure_kind"], "infrastructure_error", result)
                self.assertFalse(result["layers"]["execution"])
                self.assertIn(str(number.value), result["errors"][0])
                self.assertNotIn("oom", result["errors"][0].lower())

    def test_diagnostic_backed_failure_is_not_blanket_reclassified(self):
        for error in ("__TB_ASSERT_FAILED__", "ERROR: AddressSanitizer: heap-buffer-overflow",
                      "ERROR: LeakSanitizer: detected memory leaks"):
            with self.subTest(error=error):
                result = self._run(-signal.SIGABRT, error)
                self.assertEqual(result["failure_kind"], "testbench_rejection", result)

    def test_positive_candidate_exit_is_not_a_host_signal(self):
        for code in (1, 124, 137, 143):
            with self.subTest(code=code):
                self.assertEqual(self._run(code)["failure_kind"], "testbench_rejection")

    def test_timeout_and_output_cap_keep_precedence(self):
        self.assertEqual(self._run(-signal.SIGKILL, timed_out=True)["failure_kind"],
                         "infrastructure_timeout")
        self.assertEqual(self._run(-signal.SIGKILL, oversized=True)["failure_kind"],
                         "testbench_rejection")

    @unittest.skipUnless(Path("/bin/sh").is_file(), "requires a POSIX shell")
    def test_owned_self_terminating_process_records_signal(self):
        # Trusted fixture kills only its own isolated process, never another PID.
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "self-terminate"
            binary.write_text('#!/bin/sh\nkill -TERM "$$"\n', encoding="utf-8")
            binary.chmod(0o700)
            result = {"layers": {}, "errors": []}
            VerificationEngine(container_mode=False)._execute_on_host(str(binary), result)
        self.assertEqual(result["failure_kind"], "infrastructure_error", result)
        self.assertIn(str(signal.SIGTERM.value), result["errors"][0])


if __name__ == "__main__":
    unittest.main()
