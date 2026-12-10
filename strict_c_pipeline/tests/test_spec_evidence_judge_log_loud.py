"""Per sp T02:29Z 14th 10-pass HIGH #2 + MED #3:

H1 disposition log write was silent on I/O failures. Pre-fix:
  except Exception: pass  # disposition-log failures MUST NOT break verdict path

The 'verdict path must not break' part is right; the 'silently pass' part broke
the operational discipline: H1 calibration relies on disposition log integrity
for the spot-audit feedback loop (operator reads accumulated logs → calibrates
STRICT_C_SPEC_JUDGE_ADMITS_CALIBRATED). Silent write failures (disk full, NFS
hiccup, permission error) would let an operator calibrate based on a
non-representative sample of the disposition log.

Fix: keep verdict path unbroken BUT emit LOUD stderr signal on log write failure
so the operator sees the audit trail has gaps. Plus MED #3: atomic write
(tempfile + os.replace) prevents timestamp-collision truncation if two parallel
verdict calls produce the same `ts_str`.

This file pins both fixes via behavior-level tests with mocked log directory
that simulates permission failure.
"""
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_STRICT_C = os.path.dirname(_HERE)
sys.path.insert(0, _STRICT_C)

from src.verification.spec_evidence_judge import _log_disposition


class TestSpecEvidenceJudgeLogLoud(unittest.TestCase):
    """Sp T02:29Z 14th-pass HIGH #2: log write failures must emit LOUD stderr
    signal (was silent `pass`); verdict path unaffected."""

    def test_log_write_emits_loud_stderr_on_permission_error(self):
        """When the disposition log directory is read-only (simulates permission
        error / disk full / NFS hiccup), the log write MUST emit a LOUD stderr
        signal so the operator's H1 spot-audit can see the audit trail has gaps.
        Pre-fix: silent `pass` swallowed the failure → operator calibrated based
        on a non-representative sample without knowing."""
        with tempfile.TemporaryDirectory() as d:
            # Make the dir read-only to force mkdir/write failure inside the
            # _log_disposition try block. Use STRICT_C_SPEC_EVIDENCE_LOG_DIR
            # env var to point at a read-only path.
            ro_path = os.path.join(d, "readonly")
            os.makedirs(ro_path)
            os.chmod(ro_path, 0o500)  # read+execute, no write

            stderr_buf = io.StringIO()
            with mock.patch.dict(os.environ, {"STRICT_C_SPEC_EVIDENCE_LOG_DIR": ro_path}), \
                 mock.patch("sys.stderr", stderr_buf):
                # _log_disposition is the function with the log write
                # Call it directly; it MUST NOT raise (verdict path stays unbroken)
                # AND MUST emit a LOUD stderr message about the failure.
                _log_disposition(
                    judge_url="http://test",
                    inputs={"sample": "test"},
                    raw_response={"raw": "test"},
                    final_verdict="ok",
                    final_errors=[],
                )

            stderr_text = stderr_buf.getvalue()
            self.assertIn("H1_LOG_WRITE_FAILED", stderr_text,
                "REGRESSION: log write failure should emit LOUD stderr signal "
                "(was silent `pass`; sp T02:29Z 14th-pass HIGH #2).")
            self.assertIn("calibration spot-audit will be missing this entry",
                stderr_text,
                "stderr message should explicitly name the operational consequence "
                "(spot-audit gap) so the operator understands what to do")
            self.assertIn("Verdict path unaffected", stderr_text,
                "stderr message should reassure operator that the verdict path "
                "is unbroken (only the audit trail has a gap)")
            # Restore permissions for tempdir cleanup
            os.chmod(ro_path, 0o700)

    def test_log_write_atomic_via_tempfile_replace_pattern(self):
        """Sp T02:29Z 14th-pass MED #3: log writes use atomic tempfile+os.replace
        pattern, not bare `open(..., "w")`. Prevents timestamp-collision
        truncation if two parallel calls produce the same `ts_str`.

        Source-level pin: the implementation MUST use tempfile.mkstemp +
        os.replace, not bare open()."""
        source_path = os.path.join(_STRICT_C, "src", "verification", "spec_evidence_judge.py")
        with open(source_path) as f:
            source = f.read()
        # Confirm atomic-write pattern is present (impl uses local import
        # `import tempfile as _tf`, so check for either qualified name).
        self.assertTrue(
            "tempfile.mkstemp" in source or "_tf.mkstemp" in source,
            "MED #3 REGRESSION: _log_disposition must use tempfile.mkstemp "
            "for atomic write (sp T02:29Z 14th-pass)"
        )
        self.assertIn("os.replace(tmp, log_file)", source,
            "MED #3 REGRESSION: _log_disposition must atomically replace via "
            "os.replace (sp T02:29Z 14th-pass)")

    def test_log_write_does_not_raise_on_failure(self):
        """Critical invariant: _log_disposition NEVER raises, even when log
        write fails. The verdict path is load-bearing; the log is audit-trail.
        This is the ONE thing that must hold post-fix."""
        with tempfile.TemporaryDirectory() as d:
            ro_path = os.path.join(d, "readonly")
            os.makedirs(ro_path)
            os.chmod(ro_path, 0o500)

            with mock.patch.dict(os.environ, {"STRICT_C_SPEC_EVIDENCE_LOG_DIR": ro_path}):
                # Suppress stderr to keep test output clean
                with mock.patch("sys.stderr", io.StringIO()):
                    # MUST NOT RAISE
                    try:
                        _log_disposition(
                            judge_url="http://test",
                            inputs={"sample": "test"},
                            raw_response={"raw": "test"},
                            final_verdict="ok",
                            final_errors=[],
                        )
                    except Exception as exc:
                        self.fail(
                            f"_log_disposition raised on log write failure — "
                            f"verdict path MUST NOT break. Sp T02:29Z 14th-pass "
                            f"requires LOUD-stderr-but-not-raise. Got: {exc!r}"
                        )

            os.chmod(ro_path, 0o700)


if __name__ == "__main__":
    unittest.main()
