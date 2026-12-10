"""sp MATERIAL finding: resolve_gaps.py must NOT use os.system / a shell, and must NOT leak the api_key.
Regression: a malicious api_key is passed as a single argv element (no shell interpretation) and never
printed."""
import asyncio
import importlib.util
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCRIPT = os.path.join(_REPO, "scripts", "resolve_gaps.py")
_spec = importlib.util.spec_from_file_location("_resolve_gaps", _SCRIPT)
_rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rg)

_EVIL = "sk-foo; cat /etc/passwd > /tmp/leak.txt"


class TestResolveGapsNoShell(unittest.TestCase):
    def test_no_os_system_in_source(self):
        with open(_SCRIPT) as f:
            src = f.read()
        self.assertNotIn("os.system", src)

    def test_api_key_passed_via_env_not_argv_not_shell_and_not_printed(self):
        # Hardened (codex/fable5 LOW #16, 2026-07-02): the key is now handed to the child via
        # OPENAI_API_KEY in the ENV, NOT on argv -- an argv secret is ps/proc-visible to any
        # local user for the whole run. Assert: no shell, key in env, key NOT on argv, not printed.
        for fn in (_rg.resolve_c_gaps, _rg.resolve_eng_gaps):
            with patch("subprocess.run") as mock_run:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    asyncio.run(fn(_EVIL, "http://x"))
                argv = mock_run.call_args.args[0]
                self.assertIsInstance(argv, list)                     # argv LIST (no shell)
                self.assertNotIn("shell", mock_run.call_args.kwargs)  # no shell=True
                self.assertNotIn(_EVIL, argv)                         # secret NOT on the child argv
                # secret handed to the child via env only, intact
                self.assertEqual(mock_run.call_args.kwargs["env"]["OPENAI_API_KEY"], _EVIL)
                # the api-key is NOT in the printed diagnostic
                self.assertNotIn(_EVIL, buf.getvalue())

    def test_default_base_url_prefers_environment(self):
        with patch.dict(os.environ, {"RESOLVE_GAPS_BASE_URL": "http://runner"}, clear=True):
            self.assertEqual(_rg.default_base_url(), "http://runner")
        with patch.dict(os.environ, {"PROMPT_BASE_URL": "http://prompt"}, clear=True):
            self.assertEqual(_rg.default_base_url(), "http://prompt")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_rg.default_base_url(), "http://localhost:3000")

    def test_strict_c_target_is_current_dataset(self):
        self.assertTrue(
            _rg._GOLD_TARGETS[0].endswith(
                "strict_c_pipeline/data/verified/dataset.json"
            )
        )


if __name__ == "__main__":
    unittest.main()
