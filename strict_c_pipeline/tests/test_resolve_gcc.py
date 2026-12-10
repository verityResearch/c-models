"""Pass-1 #08: pin _resolve_gcc's clang-rejection -- the cross-platform verdict-fidelity guard.

macOS's default `gcc` is an Apple-clang shim (no real -fanalyzer, different -Werror diagnostics), so the
oracle must REJECT it and fall back, else the same sample gets divergent verdicts on macOS vs Linux. This
guard is load-bearing for the platform-divergence policy.

CI fix 2026-07-07: candidate discovery remains version-agnostic, but `_resolve_gcc` is fail-closed
to the calibrated major by default (gcc-13 unless STRICT_C_GCC_MAJOR overrides it). A newer unpinned
gcc must not silently shift oracle diagnostics.
"""
import importlib
import unittest
from unittest.mock import MagicMock, patch


def _current_engine():
    """Return the active ``src`` generation at test-execution time.

    ``star_loop`` intentionally reactivates the strict-C source root while the
    suite is collected.  That replaces ``src.*`` modules, so collection-time
    direct function imports can otherwise retain a stale module generation
    while string-based patches and cache resets target the new one.
    """
    return importlib.import_module("src.verification.engine")


def _ver(stdout, rc=0):
    m = MagicMock()
    m.returncode = rc
    m.stdout = stdout
    return m


class TestResolveGcc(unittest.TestCase):
    def setUp(self):
        self.engine = _current_engine()
        self.engine._GCC_RESOLVED = False     # _resolve_gcc memoises per process; resolve fresh per test
        self.engine._GCC_BINARY_CACHE = None

    def tearDown(self):
        self.engine._GCC_RESOLVED = False
        self.engine._GCC_BINARY_CACHE = None

    def test_fixture_binds_the_active_src_generation(self):
        self.assertIs(self.engine, _current_engine())
        self.assertIs(
            self.engine._resolve_gcc.__globals__, self.engine.__dict__)

    def test_apple_clang_shim_is_rejected(self):
        # Only `gcc` exists and its --version says clang (the macOS shim) -> reject -> None, so the caller
        # falls back / fails closed instead of judging with a non-gcc toolchain.
        with patch.object(self.engine, "_gcc_candidate_names", return_value=["gcc"]), \
                patch.object(self.engine.shutil, "which",
                             side_effect=lambda n: "/usr/bin/gcc" if n == "gcc" else None), \
                patch.object(self.engine.subprocess, "run",
                             return_value=_ver("Apple clang version 15.0.0 (clang-1500.0.40.1)")):
            self.assertIsNone(self.engine._resolve_gcc())

    def test_real_gcc_is_accepted(self):
        with patch.object(self.engine, "_gcc_candidate_names", return_value=["gcc"]), \
                patch.object(self.engine.shutil, "which",
                             side_effect=lambda n: "/usr/bin/gcc" if n == "gcc" else None), \
                patch.object(self.engine.subprocess, "run",
                             return_value=_ver("gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0")):
            self.assertEqual(self.engine._resolve_gcc(), "gcc")

    def test_calibrated_major_preferred_when_all_present(self):
        # Version discovery can see newer compilers, but default oracle resolution stays on gcc-13.
        def run(cmd, *a, **k):
            major = cmd[0].split("-")[1] if "-" in cmd[0] else "13"
            return _ver(f"{cmd[0]} (GCC) {major}.1.0")

        with patch.object(
                self.engine, "_gcc_candidate_names",
                return_value=["gcc-16", "gcc-14", "gcc-13", "gcc"]), \
                patch.object(self.engine.shutil, "which",
                             side_effect=lambda n: f"/usr/bin/{n}"), \
                patch.object(self.engine.subprocess, "run", side_effect=run):
            self.assertEqual(self.engine._resolve_gcc(), "gcc-13")

    def test_newer_unpinned_gcc_is_rejected(self):
        with patch.object(
                self.engine, "_gcc_candidate_names",
                return_value=["gcc-16", "gcc"]), \
                patch.object(self.engine.shutil, "which",
                             side_effect=lambda n: f"/usr/bin/{n}"), \
                patch.object(self.engine.subprocess, "run",
                             return_value=_ver("gcc-16 (Homebrew GCC 16.1.0) 16.1.0")):
            self.assertIsNone(self.engine._resolve_gcc())

    def test_explicit_env_major_allows_override(self):
        with patch.dict(self.engine.os.environ, {"STRICT_C_GCC_MAJOR": "16"}), \
                patch.object(
                    self.engine, "_gcc_candidate_names",
                    return_value=["gcc-16", "gcc-13", "gcc"]), \
                patch.object(self.engine.shutil, "which",
                             side_effect=lambda n: f"/usr/bin/{n}"), \
                patch.object(self.engine.subprocess, "run",
                             return_value=_ver("gcc-16 (Homebrew GCC 16.1.0) 16.1.0")):
            self.assertEqual(self.engine._resolve_gcc(), "gcc-16")

    def test_clang_shim_in_preferred_slot_falls_through_to_real_gcc(self):
        # The newest slot is a clang shim; a real gcc later in the list wins.
        def run(cmd, *a, **k):
            return _ver("clang version 17.0.0" if cmd[0] == "gcc-16" else "gcc (GCC) 13.0.0")
        with patch.object(
                self.engine, "_gcc_candidate_names",
                return_value=["gcc-16", "gcc"]), \
                patch.object(
                    self.engine.shutil, "which",
                    side_effect=lambda n: f"/usr/bin/{n}" if n in ("gcc-16", "gcc") else None), \
                patch.object(self.engine.subprocess, "run", side_effect=run):
            self.assertEqual(self.engine._resolve_gcc(), "gcc")

    def test_no_gcc_present_returns_none(self):
        with patch.object(self.engine, "_gcc_candidate_names", return_value=["gcc"]), \
                patch.object(self.engine.shutil, "which", return_value=None):
            self.assertIsNone(self.engine._resolve_gcc())


class TestGccCandidateNames(unittest.TestCase):
    def setUp(self):
        self.engine = _current_engine()

    def test_discovers_versioned_gcc_newest_first(self):
        # PATH-discovery: any gcc-<N> on PATH is found, sorted newest major first, bare `gcc` appended last.
        # Order-independent across dirs; a non-numeric gcc-foo and unrelated bins are ignored.
        def listdir(d):
            return {"/a": ["gcc-13", "gcc-16", "gcc-foo", "clang"],
                    "/b": ["gcc-14", "gcc-ar-16"]}.get(d, [])
        with patch.dict(self.engine.os.environ, {"PATH": "/a:/b"}, clear=True), \
                patch.object(self.engine.os, "listdir", side_effect=listdir):
            self.assertEqual(
                self.engine._gcc_candidate_names(),
                ["gcc-16", "gcc-14", "gcc-13", "gcc"])

    def test_empty_path_yields_bare_gcc_only(self):
        with patch.dict(self.engine.os.environ, {"PATH": ""}, clear=True):
            self.assertEqual(self.engine._gcc_candidate_names(), ["gcc"])

    def test_preferred_major_pin_wins(self):
        # STRICT_C_GCC_MAJOR pins a major first (even over a newer one, and even if PATH-discovery
        # missed it) so both CI lanes can be forced onto the SAME calibrated gcc -- protecting the
        # Linux lane from a future gcc-14 install silently shifting diagnostics.
        def listdir(d):
            return {"/a": ["gcc-13", "gcc-16"]}.get(d, [])
        with patch.dict(self.engine.os.environ, {"PATH": "/a"}, clear=True), \
                patch.object(self.engine.os, "listdir", side_effect=listdir):
            self.assertEqual(self.engine._gcc_candidate_names("13"), ["gcc-13", "gcc-16", "gcc"])
            self.assertEqual(self.engine._gcc_candidate_names("15")[0], "gcc-15")
            self.assertEqual(self.engine._gcc_candidate_names(None), ["gcc-16", "gcc-13", "gcc"])


if __name__ == "__main__":
    unittest.main()
