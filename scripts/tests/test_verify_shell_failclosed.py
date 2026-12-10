"""codex F2 (fail-open) regression: admit_shell must fail CLOSED when no POSIX shell
backend is available. Admitting a quad without any execution/parity check is the cardinal
fail-open sin. A valid quad with a real shell present still admits."""
import importlib.util
import os
import shutil
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPTS = os.path.join(_REPO, "scripts")
_spec = importlib.util.spec_from_file_location("_verify_shell", os.path.join(_SCRIPTS, "verify_shell.py"))
_vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vs)


class TestVerifyShellFailClosed(unittest.TestCase):
    def test_no_shell_backend_fails_closed(self):
        # _shells() returns [] on a stripped CI/container with no shell. Note the
        # default is `shells or _shells()`, so an explicit [] falls back to discovery;
        # the only way to surface the empty-backend case is _shells() itself returning [].
        quad = {"seeds": [1, 2], "expected": [3, 4], "script": 'echo "$1"'}
        orig = _vs._shells
        _vs._shells = lambda: []
        try:
            admitted, reason = _vs.admit_shell(quad)  # shells=None -> _shells() -> []
            self.assertFalse(admitted, "must NOT admit without a shell backend")
            self.assertIn("no POSIX shell backend", reason)
        finally:
            _vs._shells = orig

    @unittest.skipUnless(shutil.which("sh"), "needs a real POSIX sh")
    def test_valid_quad_still_admits_with_real_shell(self):
        # Script echoes seed+2; expected matches; >=2 distinct values -> admitted.
        quad = {"seeds": [1, 2], "expected": [3, 4],
                "script": 'echo $(( $1 + 2 ))'}
        admitted, reason = _vs.admit_shell(quad)
        self.assertTrue(admitted, reason)


if __name__ == "__main__":
    unittest.main()
