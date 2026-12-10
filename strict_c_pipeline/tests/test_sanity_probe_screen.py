"""Audit H2 (fable5 full-audit 2026-07-02): the sanity_probe host-exec safety screen was an
incomplete blocklist -- `exec[lv]` matched only execl/execv, so execve/execvp/execvpe/execveat/
syscall/symlink/link/mkdir/creat/truncate/ftruncate all passed unscreened, and a teacher-authored
testbench could execute them on the host under PROBE_EXEC=1 + STRICT_C_SANDBOX=off. These pin the
hardened screen: the full exec* family + missed tokens are caught, and any #include outside the
arithmetic-assert allowlist is a drop regardless of what the token blocklist knows about."""
import unittest

from sanity_probe import _screen_testbench

_SAFE_BENCH = (
    "#include <assert.h>\n#include <stdio.h>\n"
    "int add(int, int);\n"
    "int main(void) { assert(add(1, 2) == 3); assert(add(-1, 1) == 0); return 0; }\n"
)


class TestSanityProbeScreen(unittest.TestCase):
    def test_clean_arithmetic_bench_passes(self):
        self.assertIsNone(_screen_testbench(_SAFE_BENCH))

    def test_exec_family_and_missed_tokens_are_dropped(self):
        # Every token the audit verified passed the old `exec[lv]`-only screen.
        for call in ("execve", "execvp", "execvpe", "execveat", "syscall", "symlink",
                     "link", "mkdir", "creat", "truncate", "ftruncate"):
            bench = _SAFE_BENCH.replace("return 0;", f'{call}("x", 0); return 0;')
            self.assertIsNotNone(_screen_testbench(bench), f"{call}() passed the screen")

    def test_legacy_tokens_still_dropped(self):
        for call in ("system", "popen", "execl", "execv", "fork", "getenv"):
            bench = _SAFE_BENCH.replace("return 0;", f'{call}("x"); return 0;')
            self.assertIsNotNone(_screen_testbench(bench), f"{call}() passed the screen")

    def test_inline_asm_is_dropped(self):
        bench = _SAFE_BENCH.replace(
            "return 0;",
            '__asm__ volatile("mov $60,%rax; syscall"); return 0;',
        )
        self.assertEqual(_screen_testbench(bench), "__asm__")

    def test_non_allowlisted_include_is_dropped(self):
        # Include-allowlist backstop: <unistd.h> gives access to the whole syscall surface,
        # so its mere presence is a drop even if no blocklisted token appears.
        bench = "#include <unistd.h>\n" + _SAFE_BENCH
        self.assertEqual(_screen_testbench(bench), "#include <unistd.h>")
        bench_q = '#include "evil.h"\n' + _SAFE_BENCH
        self.assertIsNotNone(_screen_testbench(bench_q))

    def test_allowlisted_includes_pass(self):
        bench = ("#include <assert.h>\n#include <stdint.h>\n#include <limits.h>\n"
                 "#include <stdbool.h>\n#include <math.h>\n" + _SAFE_BENCH)
        self.assertIsNone(_screen_testbench(bench))


if __name__ == "__main__":
    unittest.main()
