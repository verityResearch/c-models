"""codex F3 (LOW): scripts/verify_composition.py must reuse the production oracle's strict
real-GCC resolver (engine.py `_resolve_gcc`) rather than a local `which`-only probe, so this
parity gate rejects macOS's Apple-clang `gcc` shim identically to the main gate (cross-platform
fidelity). Regression: assert the module imports `_resolve_gcc` and that `_gcc()` delegates to it
(an Apple-clang env -- `_resolve_gcc` returns None -- must NOT silently resolve to a clang shim)."""
import importlib.util
import os
import sys
import unittest
from unittest.mock import patch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_STRICT_C = os.path.join(_REPO, "strict_c_pipeline")


def _activate_strict_c_src():
    sys.path[:] = [
        path
        for path in sys.path
        if os.path.abspath(path or ".") != os.path.abspath(_STRICT_C)
    ]
    sys.path.insert(0, _STRICT_C)
    strict_c_root = os.path.abspath(_STRICT_C)
    for name, module in list(sys.modules.items()):
        if name != "src" and not name.startswith("src."):
            continue
        module_file = getattr(module, "__file__", None)
        if not module_file or not os.path.abspath(module_file).startswith(
            strict_c_root + os.sep
        ):
            del sys.modules[name]


def _load_verify_composition():
    _activate_strict_c_src()
    path = os.path.join(_REPO, "scripts", "verify_composition.py")
    spec = importlib.util.spec_from_file_location("_verify_composition_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestVerifyCompositionGcc(unittest.TestCase):
    def test_imports_strict_resolver(self):
        # The strict resolver is the SSOT for "what counts as real GCC"; importing it (rather than
        # re-deriving a which-probe) is what makes this gate's verdict match the production gate.
        _activate_strict_c_src()
        from src.verification.engine import _resolve_gcc as engine_resolver
        mod = _load_verify_composition()
        self.assertIs(mod._resolve_gcc, engine_resolver)

    def test_gcc_delegates_to_resolver(self):
        mod = _load_verify_composition()
        with patch.object(mod, "_resolve_gcc", return_value="gcc-14") as spy:
            self.assertEqual(mod._gcc(), "gcc-14")
            spy.assert_called_once()

    def test_gcc_fails_closed_when_no_real_gcc(self):
        # codex 10-pass F1: _resolve_gcc returns None on an Apple-clang-only box (it rejects the
        # shim). The gate must FAIL CLOSED — NOT fall back to bare "gcc" (which IS the clang shim
        # the resolver just vetoed), which would re-open the very drift the AUXLOW/F3 fix closed.
        mod = _load_verify_composition()
        with patch.object(mod, "_resolve_gcc", return_value=None):
            with self.assertRaises(SystemExit):
                mod._gcc()


if __name__ == "__main__":
    unittest.main()
