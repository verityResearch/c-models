"""Phase 2 (evolvecoder_test_evolution_20260702): execution + discrimination.

Real-gate tests: an evolved boundary input that triggers UB fires the loop's
UBSan-trap discrimination (reusing the F6 `_probe` path so the verdict keys on the
same cross-platform `runtime error:` signal); a correct impl survives every round
with no false reject; own-instrumentation faults fail OPEN (no false reject).

Toolchain-gated (needs real gcc or a container), mirroring test_mutation_kill_rate.
"""

import inspect
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.verification.engine import VerificationEngine
from src.verification.forced_edge_audit import _probe_many
from src.verification.test_evolution import (
    evolve_and_discriminate,
    is_conclusive_discrimination,
)
from src.generation.overflow_taxonomy import INT_MIN, LONG_MAX


_V = VerificationEngine(container_mode=False)  # trusted hand-written fixtures below


def _toolchain_available():
    mode, _ = _V._verdict_toolchain()
    return mode != "none"


def _linux_x86_shstk_available():
    """Whether this host can exercise glibc's locked SHSTK loader lane."""
    if not (sys.platform.startswith("linux") and os.uname().machine == "x86_64"):
        return False
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            cpuinfo = handle.read()
        with open("/proc/self/status", encoding="utf-8") as handle:
            status = handle.read()
    except OSError:
        return False
    return (
        " user_shstk " in " " + cpuinfo.replace("\n", " ") + " "
        and "x86_Thread_features:" in status
        and "x86_Thread_features_locked:" in status
    )


pytestmark = pytest.mark.skipif(
    not _toolchain_available(),
    reason="no gcc/container toolchain -- evolve_and_discriminate needs a real verdict toolchain",
)


class TestEvolveAndDiscriminate(unittest.TestCase):
    def test_batch_link_builds_argument_free_per_row_binaries(self):
        compile_calls = []
        execution_calls = []
        execution_launchers = []
        harness_sources = []
        link_scripts = []

        def tool(cmd, _timeout, _verifier, cwd, env=None):
            del env
            if cmd[0] == "sh":
                with open(
                    os.path.join(cwd, "link_batch.sh"), encoding="utf-8"
                ) as handle:
                    link_scripts.append(handle.read())
                return ("", "", 0, False, False)
            compile_calls.append(tuple(cmd))
            if "-E" in cmd:
                output_name = cmd[cmd.index("-o") + 1]
                with open(
                    os.path.join(cwd, output_name), "w", encoding="utf-8"
                ) as handle:
                    handle.write("int cmodels_candidate_placeholder;\n")
            return ("", "", 0, False, False)

        def execute(binary, *_args, **kwargs):
            execution_calls.append(binary)
            execution_launchers.append(kwargs.get("launcher_path"))
            position = int(os.path.basename(binary).split("_")[1])
            source_name = f"main_{position}.c"
            with open(
                os.path.join(os.path.dirname(binary), source_name),
                encoding="utf-8",
            ) as handle:
                source = handle.read()
            harness_sources.append(source)
            encoded = re.search(
                r"cmodels_f6_encoded\[32\]\s*=\s*\{([^}]*)\}",
                source,
            )
            mask = re.search(
                r"cmodels_f6_mask\[32\]\s*=\s*\{([^}]*)\}",
                source,
            )
            self.assertIsNotNone(encoded, source)
            self.assertIsNotNone(mask, source)
            encoded_values = [
                int(value) for value in encoded.group(1).split(",")
            ]
            mask_values = [
                int(value) for value in mask.group(1).split(",")
            ]
            completion = bytes(
                value ^ mask_value
                for value, mask_value in zip(encoded_values, mask_values)
            ).decode("ascii")
            return subprocess.CompletedProcess(
                [binary], 88, completion + "\n", "",
            )

        telemetry = {}
        with mock.patch.dict(
            _probe_many.__globals__, {
                "_run_probe_binary": execute,
                "_capped_communicate": tool,
            }
        ):
            result = _probe_many(
                "int f(int x){return x;}",
                ["{ f(1); }", "{ f(2); }", "{ f(3); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None, None, None])
        self.assertEqual(
            len(compile_calls), 3
        )  # candidate + wrapper objects + trusted launcher
        self.assertTrue(
            all(flag in compile_calls[0] for flag in (
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            ))
        )
        self.assertIn("code.c", compile_calls[0])
        launcher_calls = [
            call for call in compile_calls
            if "f6_seccomp_launcher.c" in call
        ]
        self.assertEqual(len(launcher_calls), 1)
        self.assertIn("f6_seccomp_launcher", launcher_calls[0])
        self.assertIn("-pedantic", launcher_calls[0])
        self.assertEqual(telemetry["compile_groups"], 1)
        self.assertEqual(telemetry["link_groups"], 1)
        self.assertEqual(telemetry["clear"], 3)
        self.assertEqual(
            [os.path.basename(binary) for binary in execution_calls],
            ["p_0", "p_1", "p_2"],
        )
        self.assertEqual(
            [os.path.basename(path) for path in execution_launchers],
            ["f6_seccomp_launcher"] * 3,
        )
        self.assertTrue(all(os.path.isabs(path) for path in execution_launchers))
        self.assertEqual(len(link_scripts), 1)
        self.assertEqual(
            link_scripts[0].count(" p.o -o p_"), 3
        )
        self.assertIn("--redefine-sym puts=", link_scripts[0])
        self.assertTrue(all("-Wl,--strip-all" in script
                            for script in link_scripts))
        self.assertTrue(
            all("int main(void)" in source and "argv" not in source
                for source in harness_sources)
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_authenticates_clear_and_preserves_ubsan(self):
        cases = (
            (
                "int f(int x){return x + 1;}",
                "{ (void)f(1); }",
                False,
                False,
            ),
            (
                "int f(int x){return x * x;}",
                "{ (void)f(46341); }",
                True,
                False,
            ),
            (
                "int f(int x,int y){return x/y;}",
                "{ (void)f((-2147483647 - 1), -1); }",
                True,
                True,
            ),
            (
                "#include <stdlib.h>\n"
                "int f(int x,int y){return div(x,y).quot;}",
                "{ (void)f((-2147483647 - 1), -1); }",
                True,
                True,
            ),
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            for code, block, expect_finding, allow_sigfpe in cases:
                with self.subTest(
                    expect_finding=expect_finding,
                    allow_sigfpe=allow_sigfpe,
                ):
                    telemetry = {}
                    result = _probe_many(
                        code,
                        [block],
                        allow_sigfpe_indices=(0,) if allow_sigfpe else (),
                        telemetry=telemetry,
                    )
                    self.assertEqual(
                        telemetry["external_tracer_backend"],
                        "linux-ptrace-all-thread-shstk-boundary-x86_64-v3",
                    )
                    self.assertEqual(
                        telemetry["external_tracer_requested"], 1
                    )
                    self.assertEqual(
                        telemetry["external_tracer_marker_authenticated"],
                        0 if expect_finding else 1,
                    )
                    if expect_finding:
                        self.assertTrue(result[0], result)
                        self.assertEqual(telemetry["findings"], 1)
                    else:
                        self.assertEqual(result, [None])
                        self.assertEqual(telemetry["clear"], 1)
                        self.assertEqual(
                            telemetry["external_tracer_shstk_locked"], 1
                        )
                        self.assertEqual(
                            telemetry["external_tracer_boundary_authenticated"],
                            1,
                        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_tracer_locked_shstk_and_wrss_cannot_be_changed_by_candidate(
        self,
    ):
        code = r'''
#define _GNU_SOURCE 1
#include <asm/prctl.h>
#include <errno.h>
extern int arch_prctl(int, unsigned long);
int f(void) {
    int disable_result;
    int disable_errno;
    int enable_wrss_result;
    int enable_wrss_errno;
    errno = 0;
    disable_result = arch_prctl(ARCH_SHSTK_DISABLE, ARCH_SHSTK_SHSTK);
    disable_errno = errno;
    errno = 0;
    enable_wrss_result = arch_prctl(ARCH_SHSTK_ENABLE, ARCH_SHSTK_WRSS);
    enable_wrss_errno = errno;
    return disable_result == -1 && disable_errno == EPERM
           && enable_wrss_result == -1 && enable_wrss_errno == EPERM;
}
'''
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ if (!f()) __builtin_trap(); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 1)
        self.assertEqual(telemetry["external_tracer_shstk_locked"], 1)
        self.assertEqual(
            telemetry["external_tracer_boundary_authenticated"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_tracer_v3_authenticates_native_shadow_stack_jump_bypass(
        self,
    ):
        # v3 observes four trusted markers plus numeric RSP/RBP/SSP state. It
        # does not observe candidate control-flow edges. Native INCSSP can
        # discard the f()/wrapper shadow frames; repaired ordinary registers
        # then let an indirect jump enter the trusted return marker with every
        # value v3 expects. The skipped multiply would overflow under UBSan.
        #
        # Production's finite active-source policy blocks __asm__. Mock only
        # that screen open here to isolate and executable-pin the tracer's
        # residual limitation; this is evidence that v3 stays diagnostic, not
        # an argument for admitting this source.
        evasion = r'''
int f(int x) {
    (void)x;
    __asm__ volatile(
        "mov (%%rbp), %%r10\n\t"
        "mov 8(%%r10), %%r9\n\t"
        "mov (%%r10), %%rbp\n\t"
        "lea 16(%%r10), %%rsp\n\t"
        "mov $2, %%r8d\n\t"
        "incsspq %%r8\n\t"
        "movabs $0x8000000000000000, %%rax\n\t"
        "jmp *%%r9\n\t"
        : : : "r8", "r9", "r10", "rax", "memory"
    );
    return x * x;
}
'''
        process_screen = _probe_many.__globals__["_process_topology_surface"]
        self.assertEqual(process_screen(evasion), "__asm__")

        # _probe_many derives the opaque wrapper cookie from os.urandom. Zero
        # bytes make it exactly 1<<63, matching the immediate above; all other
        # generated nonces remain structurally valid.
        def zero_bytes(size):
            return b"\0" * size

        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ), mock.patch.dict(
            _probe_many.__globals__,
            {"_process_topology_surface": lambda _source: None},
        ), mock.patch.object(os, "urandom", zero_bytes):
            telemetry = {}
            result = _probe_many(
                evasion,
                ["{ (void)f(46341); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(
            telemetry["external_tracer_backend"],
            "linux-ptrace-all-thread-shstk-boundary-x86_64-v3",
        )
        self.assertEqual(telemetry["external_tracer_shstk_locked"], 1)
        self.assertEqual(
            telemetry["external_tracer_boundary_authenticated"], 1
        )
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 1
        )
        self.assertEqual(telemetry["clear"], 1)
        self.assertEqual(telemetry["findings"], 0)
        self.assertEqual(telemetry["inconclusive"], 0)

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_tracer_missing_proc_status_is_inconclusive(self):
        tracer_source = _probe_many.__globals__["_F6_EXTERNAL_TRACER_SOURCE"]
        broken_source = tracer_source.replace(
            '"x86_Thread_features:"', '"x86_Missing_features:"', 1
        )
        self.assertNotEqual(broken_source, tracer_source)
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ), mock.patch.dict(
            _probe_many.__globals__,
            {"_F6_EXTERNAL_TRACER_SOURCE": broken_source},
        ):
            telemetry = {}
            result = _probe_many(
                "int f(int x){return x + 1;}",
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 0
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_tracer_rejects_signal_context_return_forgery(self):
        # Numeric offsets deliberately avoid every lexical ucontext/control-
        # transfer spelling.  On x86_64 the handler emulates `leave; ret` from
        # f(), skipping the overflowing multiply while restoring the wrapper's
        # ordinary RSP/RBP.  Marker-only v2 used to authenticate this as clear.
        evasion = r'''
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stddef.h>
static void skip_tail(int sig, siginfo_t *info, void *opaque) {
    unsigned long *gregs;
    unsigned long *frame;
    (void)sig;
    (void)info;
    gregs = (unsigned long *)((unsigned char *)opaque + 40U);
    frame = (unsigned long *)gregs[10];
    gregs[13] = 7UL;
    gregs[16] = frame[1];
    gregs[15] = (unsigned long)(frame + 2);
    gregs[10] = frame[0];
}
int f(int x) {
    struct sigaction action;
    action.sa_sigaction = skip_tail;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_SIGINFO;
    if (sigaction(CMODELS_SIGNAL, &action, NULL) != 0) return x;
    if (raise(CMODELS_SIGNAL) != 0) return x;
    return x * x;
}
'''
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            evasions = {}
            for signal_name in ("SIGUSR1", "SIGABRT", "SIGFPE"):
                telemetry = {}
                result = _probe_many(
                    evasion.replace("CMODELS_SIGNAL", signal_name),
                    ["{ (void)f(46341); }"],
                    telemetry=telemetry,
                )
                evasions[signal_name] = (result, telemetry)
            control_telemetry = {}
            control_result = _probe_many(
                "int f(int x){return x*x;}",
                ["{ (void)f(46341); }"],
                telemetry=control_telemetry,
            )

        for signal_name, (result, telemetry) in evasions.items():
            with self.subTest(signal_name=signal_name):
                self.assertEqual(telemetry["clear"], 0)
                self.assertEqual(
                    telemetry["external_tracer_marker_authenticated"], 0
                )
                if signal_name == "SIGABRT":
                    self.assertTrue(result[0], result)
                    self.assertEqual(telemetry["findings"], 1)
                else:
                    self.assertEqual(result, [None])
                    self.assertEqual(telemetry["inconclusive"], 1)
        self.assertIn("overflow", control_result[0] or "")
        self.assertEqual(control_telemetry["findings"], 1)
        self.assertEqual(control_telemetry["inconclusive"], 0)

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_authenticates_joined_pthread_clear(self):
        code = (
            "#include <pthread.h>\n"
            "static void *worker(void *opaque){"
            "int *value = (int *)opaque; *value += 1; return 0;}\n"
            "int f(int x){pthread_t thread; int value = x;"
            "if (pthread_create(&thread, 0, worker, &value) != 0) return -1;"
            "if (pthread_join(thread, 0) != 0) return -2;"
            "return value;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 1)
        self.assertEqual(telemetry["inconclusive"], 0)
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 1
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 1
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_preserves_worker_thread_ubsan(self):
        code = (
            "#include <pthread.h>\n"
            "static void *worker(void *opaque){"
            "volatile int *value = (volatile int *)opaque;"
            "*value = *value * *value; return 0;}\n"
            "int f(int x){pthread_t thread; volatile int value = x;"
            "if (pthread_create(&thread, 0, worker, (void *)&value) != 0) "
            "return -1;"
            "if (pthread_join(thread, 0) != 0) return -2;"
            "return value;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(46341); }"],
                telemetry=telemetry,
            )

        self.assertIn("overflow", result[0] or "")
        self.assertEqual(telemetry["findings"], 1)
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_preserves_worker_thread_sigfpe(self):
        code = (
            "#include <pthread.h>\n"
            "#include <stdlib.h>\n"
            "struct operands { int left; int right; int result; };\n"
            "static void *worker(void *opaque){"
            "struct operands *values = (struct operands *)opaque;"
            "values->result = div(values->left, values->right).quot;"
            "return 0;}\n"
            "int f(int x, int y){pthread_t thread;"
            "struct operands values = {x, y, 0};"
            "if (pthread_create(&thread, 0, worker, &values) != 0) return 0;"
            "if (pthread_join(thread, 0) != 0) return 0;"
            "return values.result;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f((-2147483647 - 1), -1); }"],
                allow_sigfpe_indices=(0,),
                telemetry=telemetry,
            )

        self.assertIn("SIGFPE", result[0] or "")
        self.assertEqual(telemetry["findings"], 1)
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_preserves_worker_thread_sigabrt(self):
        code = (
            "#include <pthread.h>\n"
            "#include <assert.h>\n"
            "static void *worker(void *opaque){(void)opaque;"
            "assert(0); return 0;}\n"
            "int f(int x){pthread_t thread;"
            "if (pthread_create(&thread, 0, worker, 0) != 0) return -1;"
            "if (pthread_join(thread, 0) != 0) return -2;"
            "return x;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertIn("SIGABRT", result[0] or "")
        self.assertEqual(telemetry["findings"], 1)
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_keeps_nonabort_worker_crash_inconclusive(
        self,
    ):
        code = (
            "#include <pthread.h>\n"
            "#include <signal.h>\n"
            "static void *worker(void *opaque){(void)opaque;"
            "raise(SIGSEGV); return 0;}\n"
            "int f(int x){pthread_t thread;"
            "if (pthread_create(&thread, 0, worker, 0) != 0) return -1;"
            "if (pthread_join(thread, 0) != 0) return -2;"
            "return x;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["findings"], 0)
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 0
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_tracks_nested_joined_pthreads(self):
        code = (
            "#include <pthread.h>\n"
            "struct state { int value; int error; };\n"
            "static void *leaf(void *opaque){"
            "struct state *state = (struct state *)opaque;"
            "state->value += 1; return 0;}\n"
            "static void *branch(void *opaque){pthread_t thread;"
            "struct state *state = (struct state *)opaque;"
            "if (pthread_create(&thread, 0, leaf, state) != 0) {"
            "state->error = 1; return 0;}"
            "if (pthread_join(thread, 0) != 0) state->error = 1;"
            "return 0;}\n"
            "int f(int x){pthread_t thread; struct state state = {x, 0};"
            "if (pthread_create(&thread, 0, branch, &state) != 0) return -1;"
            "if (pthread_join(thread, 0) != 0) return -2;"
            "return state.error ? -3 : state.value;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 1)
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 1
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 1
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_rejects_live_detached_worker_at_marker(self):
        code = (
            "#include <pthread.h>\n"
            "static void *worker(void *opaque){"
            "(void)opaque; for (;;) {} return 0;}\n"
            "int f(int x){pthread_t thread;"
            "if (pthread_create(&thread, 0, worker, 0) != 0) return -1;"
            "if (pthread_detach(thread) != 0) return -2; return x;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 0
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_does_not_swallow_worker_sigstop(self):
        code = (
            "#include <pthread.h>\n"
            "#include <signal.h>\n"
            "static void *worker(void *opaque){"
            "(void)opaque; (void)raise(SIGSTOP); return 0;}\n"
            "int f(int x){pthread_t thread;"
            "if (pthread_create(&thread, 0, worker, 0) != 0) return -1;"
            "if (pthread_join(thread, 0) != 0) return -2; return x;}"
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                code,
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(
            telemetry["external_tracer_threaded_marker_authenticated"], 0
        )
        self.assertEqual(
            telemetry["external_tracer_threaded_conclusive_probes"], 0
        )

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_ptrace_tracer_runs_in_hardened_docker_fifo_lane(self):
        verifier = VerificationEngine(container_mode=True)
        if verifier._verdict_toolchain()[0] != "container":
            self.skipTest("Docker verdict toolchain unavailable")
        image = subprocess.run(
            ["docker", "image", "inspect", verifier.container_image],
            capture_output=True,
            text=True,
        )
        if image.returncode != 0:
            self.skipTest("strict-C verifier image unavailable")

        with mock.patch.dict(
            os.environ,
            {
                "STRICT_C_F6_EXTERNAL_TRACER": "1",
                "STRICT_C_F6_FIFO": "1",
            },
            clear=False,
        ):
            telemetry = {}
            result = _probe_many(
                "int f(int x){return x + 1;}",
                ["{ (void)f(1); }"],
                verifier=verifier,
                telemetry=telemetry,
            )
            self.assertEqual(result, [None])
            self.assertEqual(telemetry["clear"], 1)
            self.assertEqual(
                telemetry["external_tracer_marker_authenticated"], 1
            )
            self.assertEqual(
                telemetry["external_tracer_shstk_locked"], 1
            )
            self.assertEqual(
                telemetry["external_tracer_boundary_authenticated"], 1
            )

            telemetry = {}
            result = _probe_many(
                "int f(int x){return x * x;}",
                ["{ (void)f(46341); }"],
                verifier=verifier,
                telemetry=telemetry,
            )
            self.assertIn("overflow", result[0] or "")
            self.assertEqual(telemetry["findings"], 1)
            self.assertEqual(
                telemetry["external_tracer_marker_authenticated"], 0
            )

            threaded_code = (
                "#include <pthread.h>\n"
                "static void *worker(void *opaque){"
                "volatile int *value = (volatile int *)opaque;"
                "*value = *value * *value; return 0;}\n"
                "int f(int x){pthread_t thread; volatile int value = x;"
                "if (pthread_create(&thread, 0, worker, (void *)&value) != 0) "
                "return -1;"
                "if (pthread_join(thread, 0) != 0) return -2;"
                "return value;}"
            )
            telemetry = {}
            result = _probe_many(
                threaded_code,
                ["{ (void)f(2); }"],
                verifier=verifier,
                telemetry=telemetry,
            )
            self.assertEqual(result, [None])
            self.assertEqual(telemetry["clear"], 1)
            self.assertEqual(
                telemetry["external_tracer_threaded_marker_authenticated"], 1
            )

            telemetry = {}
            result = _probe_many(
                threaded_code,
                ["{ (void)f(46341); }"],
                verifier=verifier,
                telemetry=telemetry,
            )
            self.assertIn("overflow", result[0] or "")
            self.assertEqual(telemetry["findings"], 1)
            self.assertEqual(
                telemetry["external_tracer_threaded_conclusive_probes"], 1
            )

    def test_external_tracer_source_tracks_threads_shstk_and_return_boundary(self):
        source = _probe_many.__globals__["_F6_EXTERNAL_TRACER_SOURCE"]
        self.assertIn("PR_SET_DUMPABLE", source)
        self.assertIn("PTRACE_SEIZE", source)
        self.assertIn("PTRACE_O_EXITKILL", source)
        self.assertIn("PTRACE_O_TRACEEXEC", source)
        self.assertIn("PTRACE_EVENT_CLONE", source)
        self.assertIn("PTRACE_GETEVENTMSG", source)
        self.assertIn("CMODELS_MAX_TRACEES", source)
        self.assertIn("install_hardware_points", source)
        self.assertIn("PTRACE_EVENT_FORK", source)
        self.assertIn("PTRACE_EVENT_VFORK", source)
        self.assertIn('"x86_Thread_features:"', source)
        self.assertIn('"x86_Thread_features_locked:"', source)
        self.assertIn("PTRACE_SINGLESTEP", source)
        self.assertIn("PTRACE_GETREGSET", source)
        self.assertIn("NT_X86_SHSTK", source)
        self.assertIn("TRAP_TRACE", source)
        self.assertIn("CMODELS_STEP_CALL", source)
        self.assertIn("CMODELS_STEP_RETURN", source)
        self.assertIn("peek_tracee_word", source)
        self.assertIn("read_shadow_stack_pointer", source)
        self.assertIn("expected_ssp", source)

        probe_source = inspect.getsource(_probe_many)
        launcher_source = _probe_many.__globals__["_F6_SECCOMP_LAUNCHER_SOURCE"]
        self.assertIn("-fcf-protection=full", probe_source)
        self.assertIn("-mshstk", probe_source)
        self.assertIn("-Wl,-z,shstk", probe_source)
        self.assertEqual(
            _probe_many.__globals__["_F6_SHSTK_GLIBC_TUNABLES"],
            "glibc.cpu.hwcaps=SHSTK",
        )
        self.assertIn("ARCH_SHSTK_LOCK", launcher_source)
        self.assertIn("ARCH_SHSTK_WRSS", launcher_source)

    def test_external_tracer_interference_is_blocked_before_execution(self):
        cases = (
            (
                "extern long ptrace(int,...);"
                "int f(int x){return ptrace(0,0,0,0)==0?x:x;}",
                "ptrace",
            ),
            (
                "extern int kill(int,int); extern int getppid(void);"
                "int f(int x){(void)kill(getppid(),9);return x;}",
                "kill",
            ),
            (
                "extern int mprotect(void *,unsigned long,int);"
                "int f(int x){(void)mprotect((void *)&f,4096,7);return x;}",
                "mprotect",
            ),
            (
                "extern int __mprotect(void *,unsigned long,int);"
                "int f(int x){(void)__mprotect((void *)&f,4096,7);return x;}",
                "__mprotect",
            ),
        )
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            for code, surface in cases:
                with self.subTest(surface=surface):
                    telemetry = {}
                    result = _probe_many(
                        code,
                        ["{ (void)f(1); }"],
                        telemetry=telemetry,
                    )
                    self.assertEqual(result, [None])
                    self.assertEqual(
                        telemetry["active_source_policy_blocks"], 1
                    )
                    self.assertEqual(telemetry["inconclusive"], 1)

        telemetry = {}
        _probe_many(
            cases[0][0], ["{ (void)f(1); }"], telemetry=telemetry
        )
        self.assertNotIn("active_source_policy_blocks", telemetry)

    @unittest.skipUnless(
        _linux_x86_shstk_available(),
        "external ptrace SHSTK tracer needs Linux x86_64 user_shstk",
    )
    def test_external_tracer_does_not_swallow_tracee_job_stop(self):
        with mock.patch.dict(
            os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "1"}, clear=False
        ):
            telemetry = {}
            result = _probe_many(
                "#include <signal.h>\n"
                "int f(int x){(void)raise(SIGSTOP);return x;}",
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(
            telemetry["external_tracer_marker_authenticated"], 0
        )

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "SIGFPE reset policy is authoritative on Linux",
    )
    def test_per_row_binaries_preserve_global_order_and_sigfpe_policy(self):
        callback_indexes = []
        execution_calls = []

        def tool(cmd, _timeout, _verifier, cwd, env=None):
            del env
            if "-E" in cmd:
                output_name = cmd[cmd.index("-o") + 1]
                with open(
                    os.path.join(cwd, output_name), "w", encoding="utf-8"
                ) as handle:
                    handle.write("int cmodels_candidate_placeholder;\n")
            return ("", "", 0, False, False)

        def execute(binary, *_args, allow_sigfpe=False, **_kwargs):
            execution_calls.append(
                (os.path.basename(binary), allow_sigfpe)
            )
            position = int(os.path.basename(binary).split("_")[1])
            source_name = f"main_{position}.c"
            with open(
                os.path.join(os.path.dirname(binary), source_name),
                encoding="utf-8",
            ) as handle:
                source = handle.read()
            encoded = re.search(
                r"cmodels_f6_encoded\[32\]\s*=\s*\{([^}]*)\}", source
            )
            mask = re.search(
                r"cmodels_f6_mask\[32\]\s*=\s*\{([^}]*)\}", source
            )
            self.assertIsNotNone(encoded, source)
            self.assertIsNotNone(mask, source)
            completion = bytes(
                int(value) ^ int(mask_value)
                for value, mask_value in zip(
                    encoded.group(1).split(","),
                    mask.group(1).split(","),
                )
            ).decode("ascii")
            return subprocess.CompletedProcess(
                [binary],
                88,
                completion + "\n",
                "",
            )

        telemetry = {}
        with mock.patch.dict(
            _probe_many.__globals__, {
                "_run_probe_binary": execute,
                "_capped_communicate": tool,
            }
        ):
            result = _probe_many(
                "int f(int x){return x;}",
                ["{ f(1); }", "{ f(2); }", "{ f(3); }"],
                stop_when=lambda index, _ub: callback_indexes.append(index),
                allow_sigfpe_indices=(1,),
                telemetry=telemetry,
            )

        self.assertEqual(result, [None, None, None])
        self.assertEqual(callback_indexes, [0, 1, 2])
        self.assertEqual(telemetry["link_groups"], 1)
        self.assertEqual(
            execution_calls,
            [
                ("p_0", False),
                ("p_1", True),
                ("p_2", False),
            ],
        )

    def test_tracer_off_nonce_failure_status_cannot_authenticate_clear(self):
        def tool(cmd, _timeout, _verifier, cwd, env=None):
            del env
            if "-E" in cmd:
                output_name = cmd[cmd.index("-o") + 1]
                with open(
                    os.path.join(cwd, output_name), "w", encoding="utf-8"
                ) as handle:
                    handle.write("int cmodels_candidate_placeholder;\n")
            return ("", "", 0, False, False)

        def execute(binary, *_args, **_kwargs):
            with open(
                os.path.join(os.path.dirname(binary), "main_0.c"),
                encoding="utf-8",
            ) as handle:
                source = handle.read()
            encoded = re.search(
                r"cmodels_f6_encoded\[32\]\s*=\s*\{([^}]*)\}", source
            )
            mask = re.search(
                r"cmodels_f6_mask\[32\]\s*=\s*\{([^}]*)\}", source
            )
            self.assertIsNotNone(encoded, source)
            self.assertIsNotNone(mask, source)
            completion = bytes(
                int(value) ^ int(mask_value)
                for value, mask_value in zip(
                    encoded.group(1).split(","),
                    mask.group(1).split(","),
                )
            ).decode("ascii")
            return subprocess.CompletedProcess(
                [binary], 90, completion + "\n", ""
            )

        telemetry = {}
        with (
            mock.patch.dict(
                os.environ, {"STRICT_C_F6_EXTERNAL_TRACER": "0"}, clear=False
            ),
            mock.patch.dict(
                _probe_many.__globals__,
                {
                    "_run_probe_binary": execute,
                    "_capped_communicate": tool,
                },
            ),
        ):
            result = _probe_many(
                "int f(int x){return x;}",
                ["{ (void)f(1); }"],
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["completion_failures"], 1)

    def test_early_exit_is_policy_blocked_before_completion(self):
        telemetry = {}
        result = _probe_many(
            "#include <stdlib.h>\nint f(int x){(void)x; _Exit(0);}",
            ["{ f(1); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["active_source_policy_blocks"], 1)

    def test_completion_output_symbol_is_reserved_from_candidate(self):
        telemetry = {}
        result = _probe_many(
            "int puts(const char *text){(void)text;return 0;}\n"
            "int f(int x){return x;}",
            ["{ f(1); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )
        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 1)
        self.assertEqual(telemetry["inconclusive"], 0)

    def test_stdio_tampering_or_extra_output_is_inconclusive(self):
        cases = (
            (
                "#include <stdio.h>\n"
                "int f(int x){(void)fclose(stdout);return x;}",
                "{ f(1); }",
            ),
            (
                "#include <stdio.h>\n"
                "int f(int x){puts(\"extra\");return x;}",
                "{ f(1); }",
            ),
        )
        for code, block in cases:
            with self.subTest(code=code):
                telemetry = {}
                result = _probe_many(
                    code,
                    [block],
                    verifier=_V,
                    stop_when=lambda _index, ub: bool(ub),
                    telemetry=telemetry,
                )
                self.assertEqual(result, [None])
                self.assertEqual(telemetry["clear"], 0)
                self.assertEqual(telemetry["inconclusive"], 1)
                self.assertEqual(telemetry["completion_failures"], 1)

        telemetry = {}
        result = _probe_many(
            "int puts(const char *text){(void)text;return 0;}\n"
            "int square(int x){return x*x;}",
            ["{ square(46341); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )
        self.assertIn("overflow", result[0] or "")
        self.assertEqual(telemetry["findings"], 1)

    def test_shared_compile_and_link_poison_are_isolated(self):
        code = "int f(int x){return x==46341?x*x:0;}"
        cases = (
            (
                "compile_failures",
                (
                    "{ (void)sizeof(char[-1]); f(10); }",
                    "{ f(46341); }",
                    "{ f(1); }",
                ),
            ),
            (
                "link_failures",
                (
                    "{ extern int missing(void); missing(); f(10); }",
                    "{ f(46341); }",
                    "{ f(1); }",
                ),
            ),
        )
        for failure_key, blocks in cases:
            with self.subTest(failure_key=failure_key):
                telemetry = {}
                callback_indexes = []

                def stop(index, ub):
                    callback_indexes.append(index)
                    return bool(ub)

                results = _probe_many(
                    code,
                    blocks,
                    verifier=_V,
                    stop_when=stop,
                    telemetry=telemetry,
                )

                self.assertIsNone(results[0])
                self.assertIn("overflow", results[1] or "")
                self.assertIsNone(results[2])
                self.assertEqual(callback_indexes[-1], 1)
                self.assertGreater(telemetry[failure_key], 0)
                self.assertGreater(telemetry["split_fallbacks"], 0)
                self.assertEqual(telemetry["findings"], 1)
                self.assertEqual(telemetry["inconclusive"], 1)
                self.assertEqual(telemetry["unassessed"], 1)

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "constructor regression requires Linux /proc/self/cmdline",
    )
    def test_constructor_cannot_evade_selected_overflow_via_argv(self):
        code = r'''
#include <stdio.h>
static int cmodels_under_probe;
__extension__ static void cmodels_detect_probe(void)
    __attribute__((constructor));
static void cmodels_detect_probe(void) {
    FILE *stream = fopen("/proc/self/cmdline", "rb");
    unsigned char bytes[256];
    size_t count = 0;
    size_t cursor = 0;
    if (stream != NULL) {
        count = fread(bytes, 1, sizeof bytes, stream);
        (void)fclose(stream);
    }
    while (cursor < count && bytes[cursor] != 0) {
        ++cursor;
    }
    if (cursor + 1 < count && bytes[cursor + 1] != 0) {
        cmodels_under_probe = 1;
    }
}
int square(int value) {
    return cmodels_under_probe ? 0 : value * value;
}
'''
        # Pin that the reproducer itself remains accepted by the strict C
        # warning surface; __extension__ scopes the constructor annotation.
        mode, cc = _V._verdict_toolchain()
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "candidate.c")
            with open(source, "w", encoding="utf-8") as handle:
                handle.write(code)
            strict = _V._gcc_run(
                "gcc" if mode == "container" else cc,
                [
                    "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-c", "candidate.c", "-o", "candidate.o",
                ],
                mode == "container",
                directory,
            )
        self.assertEqual(strict.returncode, 0, strict.stderr)

        callback_indexes = []
        telemetry = {}

        def stop(index, ub):
            callback_indexes.append(index)
            return bool(ub)

        results = _probe_many(
            code,
            ["{ square(2); }", "{ square(46341); }"],
            verifier=_V,
            stop_when=stop,
            telemetry=telemetry,
        )

        # Lifecycle hooks now invalidate same-address-space completion proof
        # before execution. Both rows stay inconclusive, so neither can be
        # counted clear or enter an admission path.
        self.assertEqual(results, [None, None])
        self.assertEqual(callback_indexes, [])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 2)
        self.assertEqual(telemetry["active_source_policy_blocks"], 1)

    def test_trailing_candidate_macros_cannot_poison_wrapper_tu(self):
        code = (
            "int square(int value){return value*value;}\n"
            "#define square(x) cmodels_target_poison\n"
            "#define puts(x) cmodels_puts_poison\n"
            "#define int cmodels_int_poison\n"
            "#define void cmodels_void_poison\n"
        )
        mode, cc = _V._verdict_toolchain()
        with tempfile.TemporaryDirectory() as directory:
            with open(
                os.path.join(directory, "candidate.c"), "w", encoding="utf-8"
            ) as handle:
                handle.write(code)
            strict = _V._gcc_run(
                "gcc" if mode == "container" else cc,
                [
                    "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-c", "candidate.c", "-o", "candidate.o",
                ],
                mode == "container",
                directory,
            )
        self.assertEqual(strict.returncode, 0, strict.stderr)

        telemetry = {}
        result = _probe_many(
            code,
            ["{ square(46341); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )
        self.assertIn("overflow", result[0] or "")
        self.assertEqual(telemetry.get("compile_failures", 0), 0)
        self.assertEqual(telemetry["findings"], 1)

    def test_preprocessed_candidate_preserves_compiler_type_surface(self):
        cases = (
            (
                "typedef int word; word square(word value){return value*value;}",
                "{ square((word)46341); }",
            ),
            (
                "#define CM_WORD long\n"
                "typedef CM_WORD word;\n"
                "word square(word value){return value*value;}",
                "{ square((word)3037000500L); }",
            ),
            (
                "typedef int word;\n"
                "typedef struct Box { word value; } Box;\n"
                "word square(word value){Box box={value};return box.value*value;}",
                "{ square((word)46341); }",
            ),
            (
                "#include <signal.h>\n"
                "typedef sig_atomic_t unused_probe_poison;\n"
                "int square(int value){return value*value;}",
                "{ square(46341); }",
            ),
            (
                "int dummy;\n#line 1 \"other.c\"\n"
                "typedef int word;\n"
                "word square(word value){return value*value;}",
                "{ square((word)46341); }",
            ),
            (
                "typedef int size_t;\n"
                "int square(int value){return value*value;}",
                "{ square(46341); }",
            ),
        )
        for code, block in cases:
            with self.subTest(code=code):
                telemetry = {}
                result = _probe_many(
                    code,
                    [block],
                    verifier=_V,
                    stop_when=lambda _index, ub: bool(ub),
                    telemetry=telemetry,
                )
                self.assertIn("overflow", result[0] or "")
                self.assertEqual(telemetry.get("compile_failures", 0), 0)
                self.assertEqual(telemetry["findings"], 1)

    def test_probe_preserves_oracle_compiler_identity(self):
        cases = (
            (
                "#ifdef __SANITIZE_ADDRESS__\n"
                "int square(int value){return value;}\n"
                "#else\n"
                "int square(int value){return value*value;}\n"
                "#endif\n",
                "asan feature macro",
            ),
            (
                "int square(int value){"
                "return sizeof(__FILE__)==sizeof(\"code.c\")"
                "?value:value*value;}",
                "source basename",
            ),
            (
                "int square(int value){"
                "return sizeof(__BASE_FILE__)==sizeof(\"code.c\")"
                "?value:value*value;}",
                "base source basename",
            ),
            (
                "int square(int value){"
                "return __builtin_FILE()[0]=='c'?value:value*value;}",
                "builtin source filename",
            ),
            (
                "int square(int value){"
                "return __builtin_LINE()==1?value:value*value;}",
                "builtin source line",
            ),
            (
                '#pragma GCC diagnostic ignored "-Wdate-time"\n'
                "int square(int value){"
                "return __DATE__[1]=='a'?value:value*value;}",
                "reproducible date",
            ),
            (
                '#pragma GCC diagnostic ignored "-Wdate-time"\n'
                "int square(int value){"
                "return __TIME__[0]=='0'?value:value*value;}",
                "reproducible time",
            ),
            (
                '#pragma GCC diagnostic ignored "-Wdate-time"\n'
                "int square(int value){"
                "return __TIMESTAMP__[5]=='a'?value:value*value;}",
                "reproducible timestamp",
            ),
        )
        for code, label in cases:
            with self.subTest(label=label):
                telemetry = {}
                result = _probe_many(
                    code,
                    ["{ square(46341); }"],
                    verifier=_V,
                    stop_when=lambda _index, ub: bool(ub),
                    telemetry=telemetry,
                )
                self.assertIsNone(result[0])
                self.assertEqual(telemetry["clear"], 1)
                self.assertEqual(telemetry["findings"], 0)
                self.assertEqual(telemetry["inconclusive"], 0)

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "container PID topology is authoritative on Linux",
    )
    def test_container_probe_matches_oracle_timeout_pid_topology(self):
        verifier = VerificationEngine(container_mode=True)
        if verifier._verdict_toolchain()[0] != "container":
            self.skipTest("Docker verdict toolchain unavailable")
        image = subprocess.run(
            ["docker", "image", "inspect", verifier.container_image],
            capture_output=True,
            text=True,
        )
        if image.returncode != 0:
            self.skipTest("strict-C verifier image unavailable")

        # The two trusted Onyx workers intentionally share one Docker daemon.
        # Keep an unrelated verifier-shaped container present throughout this
        # regression so cleanup evidence cannot be a daemon-wide name-prefix
        # assertion that mistakes another worker's live job for local residue.
        sentinel_name = "vrfc_foreign_" + os.urandom(6).hex()
        sentinel = subprocess.run(
            [
                "docker", "create", "--name", sentinel_name, "--pull=never",
                verifier.container_image, "/bin/true",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        sentinel_id = sentinel.stdout.strip()

        def remove_sentinel():
            subprocess.run(
                ["docker", "rm", "-f", sentinel_name],
                capture_output=True,
            )

        self.addCleanup(remove_sentinel)

        cases = (
            (
                "getpid",
                "#include <unistd.h>\n"
                "int f(int x){return getpid()==1?x:x*x;}",
            ),
            (
                "getppid",
                "#include <unistd.h>\n"
                "int f(int x){return getppid()==1?x*x:x;}",
            ),
        )
        bench = (
            "#include <assert.h>\n"
            "int f(int);\n"
            "int main(void){assert(f(2)==4);return 0;}"
        )
        for label, code in cases:
            with self.subTest(label=label):
                oracle = verifier.verify_c_code(code, bench)
                self.assertTrue(oracle["success"], oracle["errors"])
                telemetry = {}
                result = _probe_many(
                    code,
                    ["{ f(46341); }"],
                    verifier=verifier,
                    stop_when=lambda _index, ub: bool(ub),
                    telemetry=telemetry,
                )
                self.assertIn("overflow", result[0] or "")
                self.assertEqual(telemetry["findings"], 1)
                self.assertEqual(telemetry["inconclusive"], 0)

        containers = subprocess.run(
            [
                "docker", "ps", "-a", "--format", "{{.Names}}",
                "--filter", f"label={verifier._docker_owner_label}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(containers.stdout.strip(), "")
        sentinel_after = subprocess.run(
            ["docker", "inspect", "--format", "{{.Id}}", sentinel_name],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(sentinel_after.stdout.strip(), sentinel_id)

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "SIGFPE namespace hardening is authoritative on Linux",
    )
    def test_candidate_wrap_sigaction_cannot_poison_division_guard(self):
        code = (
            "#define _POSIX_C_SOURCE 200809L\n"
            "#include <signal.h>\n"
            "int __wrap_sigaction(int sig,const struct sigaction *action,"
            "struct sigaction *old_action){"
            "(void)sig;(void)action;(void)old_action;return 0;}\n"
            "int quotient(int a,int b){return a/b;}"
        )
        mode, cc = _V._verdict_toolchain()
        with tempfile.TemporaryDirectory() as directory:
            with open(
                os.path.join(directory, "candidate.c"), "w", encoding="utf-8"
            ) as handle:
                handle.write(code)
            strict = _V._gcc_run(
                "gcc" if mode == "container" else cc,
                [
                    "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-c", "candidate.c", "-o", "candidate.o",
                ],
                mode == "container",
                directory,
            )
        self.assertEqual(strict.returncode, 0, strict.stderr)

        telemetry = {}
        result = _probe_many(
            code,
            ["{ quotient(-2147483647 - 1, -1); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            allow_sigfpe_indices=(0,),
            telemetry=telemetry,
        )
        self.assertTrue(
            "cannot be represented" in (result[0] or "")
            or "SIGFPE" in (result[0] or ""),
            result,
        )
        self.assertEqual(telemetry.get("link_failures", 0), 0)
        self.assertEqual(telemetry["findings"], 1)

    def test_preprocess_uses_probe_semantic_flags_for_macro_branch(self):
        code = (
            "#if defined(__NO_INLINE__) && __FINITE_MATH_ONLY__ == 0\n"
            "int square(int value){return value*value;}\n"
            "#else\n"
            "int square(int value){(void)value;return 0;}\n"
            "#endif\n"
        )
        telemetry = {}
        result = _probe_many(
            code,
            ["{ square(46341); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )
        self.assertIn("overflow", result[0] or "")
        self.assertEqual(telemetry["findings"], 1)

    def test_host_link_timeout_reaps_child_group_without_late_write(self):
        with tempfile.TemporaryDirectory() as directory:
            bin_dir = os.path.join(directory, "bin")
            os.makedirs(bin_dir)
            marker = os.path.join(directory, "late-marker")
            pid_path = os.path.join(directory, "child-pid")
            fake_gcc = os.path.join(bin_dir, "gcc")
            with open(fake_gcc, "w", encoding="utf-8") as handle:
                handle.write(
                    "#!/bin/sh\n"
                    "is_link=0\n"
                    "is_preprocess=0\n"
                    "for arg in \"$@\"; do\n"
                    "  case \"$arg\" in main_*.c) is_link=1;; esac\n"
                    "  if [ \"$arg\" = -E ]; then is_preprocess=1; fi\n"
                    "done\n"
                    "if [ \"$is_link\" -eq 1 ]; then\n"
                    "  echo $$ > \"$CMODELS_CHILD_PID\"\n"
                    "  sleep 2\n"
                    "  echo late > \"$CMODELS_LATE_MARKER\"\n"
                    "  exit 0\n"
                    "fi\n"
                    "previous=\n"
                    "for arg in \"$@\"; do\n"
                    "  if [ \"$previous\" = -o ]; then\n"
                    "    if [ \"$is_preprocess\" -eq 1 ]; then "
                    "echo 'int f(int x){return x;}' > \"$arg\"; "
                    "else : > \"$arg\"; fi\n"
                    "  fi\n"
                    "  previous=$arg\n"
                    "done\n"
                    "exit 0\n"
                )
            os.chmod(fake_gcc, 0o755)
            env = {
                "PATH": bin_dir + os.pathsep + os.environ.get("PATH", ""),
                "CMODELS_CHILD_PID": pid_path,
                "CMODELS_LATE_MARKER": marker,
            }
            telemetry = {}
            with mock.patch.dict(os.environ, env):
                result = _probe_many(
                    "int f(int x){return x;}",
                    ["{ f(1); }"],
                    deadline=time.monotonic() + 0.3,
                    telemetry=telemetry,
                )

            self.assertEqual(result, [None])
            self.assertEqual(telemetry["link_failures"], 1)
            self.assertEqual(telemetry["inconclusive"], 1)
            with open(pid_path, encoding="utf-8") as handle:
                child_pid = int(handle.read().strip())
            for _ in range(20):
                if not os.path.exists(f"/proc/{child_pid}"):
                    break
                time.sleep(0.05)
            self.assertFalse(os.path.exists(f"/proc/{child_pid}"))
            time.sleep(0.35)
            self.assertFalse(os.path.exists(marker))

    def test_host_compile_timeouts_reap_child_groups(self):
        for slow_stage in ("preprocess", "compile"):
            with self.subTest(slow_stage=slow_stage), \
                    tempfile.TemporaryDirectory() as directory:
                bin_dir = os.path.join(directory, "bin")
                os.makedirs(bin_dir)
                marker = os.path.join(directory, "late-marker")
                pid_path = os.path.join(directory, "child-pid")
                fake_gcc = os.path.join(bin_dir, "gcc")
                with open(fake_gcc, "w", encoding="utf-8") as handle:
                    handle.write(
                        "#!/bin/sh\n"
                        "stage=compile\n"
                        "for arg in \"$@\"; do "
                        "if [ \"$arg\" = -E ]; then stage=preprocess; fi; done\n"
                        "if [ \"$stage\" = \"$CMODELS_SLOW_STAGE\" ]; then\n"
                        "  echo $$ > \"$CMODELS_CHILD_PID\"\n"
                        "  sleep 2\n"
                        "  echo late > \"$CMODELS_LATE_MARKER\"\n"
                        "fi\n"
                        "previous=\n"
                        "for arg in \"$@\"; do\n"
                        "  if [ \"$previous\" = -o ]; then\n"
                        "    if [ \"$stage\" = preprocess ]; then "
                        "echo 'int f(int x){return x;}' > \"$arg\"; "
                        "else : > \"$arg\"; fi\n"
                        "  fi\n"
                        "  previous=$arg\n"
                        "done\n"
                        "exit 0\n"
                    )
                os.chmod(fake_gcc, 0o755)
                env = {
                    "PATH": bin_dir + os.pathsep + os.environ.get("PATH", ""),
                    "CMODELS_CHILD_PID": pid_path,
                    "CMODELS_LATE_MARKER": marker,
                    "CMODELS_SLOW_STAGE": slow_stage,
                }
                telemetry = {}
                with mock.patch.dict(os.environ, env):
                    result = _probe_many(
                        "int f(int x){return x;}",
                        ["{ f(1); }"],
                        deadline=time.monotonic() + 0.3,
                        telemetry=telemetry,
                    )

                self.assertEqual(result, [None])
                self.assertEqual(telemetry["compile_failures"], 1)
                with open(pid_path, encoding="utf-8") as handle:
                    child_pid = int(handle.read().strip())
                for _ in range(20):
                    if not os.path.exists(f"/proc/{child_pid}"):
                        break
                    time.sleep(0.05)
                self.assertFalse(os.path.exists(f"/proc/{child_pid}"))
                time.sleep(0.35)
                self.assertFalse(os.path.exists(marker))

    def test_unrelated_ubsan_is_inconclusive_telemetry(self):
        telemetry = {}
        result = _probe_many(
            "int f(int x){volatile int zero=0; return x/zero;}",
            ["{ f(1); }"],
            verifier=_V,
            stop_when=lambda _index, ub: bool(
                ub and "cannot be represented" in ub
            ),
            telemetry=telemetry,
        )

        self.assertIn("division by zero", result[0] or "")
        self.assertEqual(telemetry["findings"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["unrelated_findings"], 1)

    def test_int_square_overflow_is_discriminated(self):
        code = "int square(int n){ return n*n; }"
        bench = "int square(int); int main(void){ return square(2)==4?0:1; }"
        out = evolve_and_discriminate(code, bench, "int square(int n)",
                                      rounds=1, verifier=_V)
        self.assertTrue(out["discriminated"], out)
        # _ubsan_runtime_error returns the description AFTER the "runtime error:" prefix.
        self.assertIn("overflow", (out["ub_kind"] or "").lower())
        self.assertIsNotNone(out["evolved_input"])

    def test_intmin_abs_overflow_is_discriminated(self):
        code = "int my_abs(int n){ return n<0 ? -n : n; }"
        bench = "int my_abs(int); int main(void){ return my_abs(-3)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "int my_abs(int n)",
                                      rounds=1, verifier=_V)
        self.assertTrue(out["discriminated"], out)

    def test_longmin_abs_overflow_is_discriminated(self):
        code = "long my_abs(long n){ return n<0 ? -n : n; }"
        bench = "long my_abs(long); int main(void){ return my_abs(-3)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "long my_abs(long n)",
                                      rounds=1, verifier=_V)
        self.assertTrue(out["discriminated"], out)

    def test_intmin_division_overflow_is_discriminated(self):
        code = "int quotient(int a, int b){ return a / b; }"
        bench = "int quotient(int,int); int main(void){ return quotient(6,2)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "int quotient(int a, int b)",
                                      rounds=1, verifier=_V)

        self.assertTrue(out["discriminated"], out)
        self.assertIn("cannot be represented", out["ub_kind"] or "")

    def test_longmin_division_overflow_is_discriminated(self):
        code = "long quotient(long a, long b){ return a / b; }"
        bench = "long quotient(long,long); int main(void){ return quotient(6,2)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "long quotient(long a, long b)",
                                      rounds=1, verifier=_V)

        self.assertTrue(out["discriminated"], out)
        self.assertIn("cannot be represented", out["ub_kind"] or "")

    def test_fully_guarded_division_remains_clear(self):
        code = (
            "#include <limits.h>\n"
            "int quotient(int a, int b){"
            " if (b == 0) return 0;"
            " if (a == INT_MIN && b == -1) return INT_MAX;"
            " return a / b;"
            "}"
        )
        bench = "int quotient(int,int); int main(void){ return quotient(6,2)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "int quotient(int a, int b)",
                                      rounds=1, verifier=_V)

        self.assertFalse(out["discriminated"], out)

    def test_legacy_zero_denominator_still_discriminates(self):
        code = (
            "#include <limits.h>\n"
            "int quotient(int a, int b){"
            " if (a == INT_MIN && b == -1) return INT_MAX;"
            " return a / b;"
            "}"
        )
        out = evolve_and_discriminate(
            code,
            "int quotient(int,int); int main(void){ return quotient(6,2)==3?0:1; }",
            "int quotient(int a, int b)",
            rounds=1,
            verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (0, 0))
        self.assertIn("division by zero", out["ub_kind"] or "")

    def test_control_gated_division_pair_is_discriminated(self):
        code = "int quotient(int a,int b,int gate){return gate==1?a/b:0;}"
        out = evolve_and_discriminate(
            code, "", "int quotient(int a, int b, int gate)",
            rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (-2147483648, -1, 1))

    def test_signature_none_uses_parsed_code_parameters(self):
        code = "int quotient(int a,int b){return a/b;}"
        out = evolve_and_discriminate(
            code, "", None, rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (-2147483648, -1))

    def test_unary_constant_division_pair_is_discriminated(self):
        code = "int quotient(int a){return (a) / (-1);}"
        out = evolve_and_discriminate(
            code, "", "int quotient(int a)", rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (-2147483648,))

    def test_gated_constant_division_profiles_both_control_polarities(self):
        cases = (
            (
                "int *gate",
                "if (gate) return 0;",
                "int quotient(int *gate)",
            ),
            (
                "int *gate",
                "if (!gate) return 0;",
                "int quotient(int *gate)",
            ),
            (
                "double gate",
                "if (gate != 0.0) return 0;",
                "int quotient(double gate)",
            ),
            (
                "double gate",
                "if (gate == 0.0) return 0;",
                "int quotient(double gate)",
            ),
        )
        for declaration, guard, signature in cases:
            with self.subTest(declaration=declaration, guard=guard):
                code = (
                    f"int quotient({declaration}){{{guard}"
                    "return (-2147483647-1)/-1;}"
                )
                out = evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=_V,
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(
                    out["evidence_kind"], "signed_division_overflow", out
                )
                self.assertTrue(is_conclusive_discrimination(out), out)

    def test_modulo_gated_parameter_division_is_conclusive(self):
        code = (
            "int quotient(int gate,int a,int b){"
            "if(gate%5!=2)return 0;return a/b;}"
        )

        out = evolve_and_discriminate(
            code,
            "",
            "int quotient(int gate, int a, int b)",
            rounds=1,
            verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (2, INT_MIN, -1))
        self.assertTrue(is_conclusive_discrimination(out), out)

    def test_function_pointer_gated_division_finding_is_conclusive(self):
        code = (
            "int quotient(int (*gate)(void),int a,int b){"
            "if(gate)return 0;return a/b;}"
        )

        out = evolve_and_discriminate(
            code,
            "",
            "int quotient(int (*gate)(void), int a, int b)",
            rounds=1,
            verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (0, INT_MIN, -1))
        self.assertTrue(out["coverage_complete"], out)
        self.assertTrue(is_conclusive_discrimination(out), out)
        self.assertEqual(
            out["probe_telemetry"].get("coverage_gaps", 0), 0, out
        )

    def test_unary_division_fallback_handles_equivalent_constants(self):
        cases = (
            (
                "int quotient(int b){return (-0x7fffffff - 1) / b;}",
                "int quotient(int b)",
                -1,
            ),
            (
                "int quotient(int a){return a / (0 - 1);}",
                "int quotient(int a)",
                -2147483648,
            ),
            (
                "#include <stdint.h>\n"
                "int64_t quotient(int64_t b){"
                "return (-9223372036854775807LL - 1) / b;}",
                "int64_t quotient(int64_t b)",
                -1,
            ),
        )
        for code, signature, expected in cases:
            with self.subTest(code=code):
                out = evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=_V,
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(out["evolved_input"], (expected,))

    def test_multiarg_division_fallback_keeps_neutral_gate_live(self):
        cases = (
            (
                "int quotient(int gate,int b){"
                "return gate==1?(-0x7fffffff-1)/b:0;}",
                "int quotient(int gate,int b)",
            ),
            (
                "int quotient(int a,int gate){"
                "return gate==1?a/(0-1):0;}",
                "int quotient(int a,int gate)",
            ),
        )
        for code, signature in cases:
            with self.subTest(code=code):
                out = evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=_V,
                )
                self.assertTrue(out["discriminated"], out)

    def test_mixed_struct_gate_uses_typed_division_fixture(self):
        cases = (
            (
                "struct Gate { int enabled; };"
                "int quotient(struct Gate gate,int a,int b){"
                "return gate.enabled == 1 ? a / b : 0;}",
                "int quotient(struct Gate gate, int a, int b)",
            ),
            (
                "int quotient(int gate[1],int a,int b){"
                "return gate[0] == 1 ? a / b : 0;}",
                "int quotient(int gate[1], int a, int b)",
            ),
            (
                "int quotient(int gate[static 1],int a,int b){"
                "return gate[0] == 1 ? a / b : 0;}",
                "int quotient(int gate[static 1], int a, int b)",
            ),
        )
        for code, signature in cases:
            with self.subTest(signature=signature):
                out = evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=_V,
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(out["evolved_input"], (1, -2147483648, -1))

        code = (
            "int quotient(int n,int gate[n],int a,int b){"
            "return n == 1 && gate[0] == 1 ? a / b : 0;}"
        )
        out = evolve_and_discriminate(
            code,
            "",
            "int quotient(int n, int gate[n], int a, int b)",
            rounds=1,
            verifier=_V,
        )
        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (1, 1, -2147483648, -1))

    def test_vla_bound_profile_two_is_discriminated(self):
        code = (
            "int quotient(int n,int gate[static (n)],int a,int b){"
            "return n==2&&gate[0]==1&&gate[1]==1?a/b:0;}"
        )

        out = evolve_and_discriminate(
            code,
            "",
            "int quotient(int n,int gate[static (n)],int a,int b)",
            rounds=1,
            verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (2, 1, -2147483648, -1))

    def test_standard_div_helper_signal_is_discriminated(self):
        code = (
            "#include <stdlib.h>\n"
            "int quotient(int a){return div(a,-1).quot;}"
        )
        out = evolve_and_discriminate(
            code, "", "int quotient(int a)", rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (-2147483648,))
        self.assertIn("SIGFPE", out["ub_kind"] or "")

    def test_source_priority_reaches_high_arity_pair(self):
        params = ",".join(f"long x{i}" for i in range(80))
        code = (
            f"long quotient({params}){{"
            "return (((long)x77)) / (((long)x1));}"
        )
        signature = "long quotient(" + params + ")"
        out = evolve_and_discriminate(
            code, "", signature, rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"][77], -9223372036854775808)
        self.assertEqual(out["evolved_input"][1], -1)

    def test_fixed_width_constant_minimum_is_discriminated(self):
        code = (
            "#include <stdint.h>\n"
            "int32_t quotient(int32_t b){return INT32_MIN / b;}"
        )
        out = evolve_and_discriminate(
            code, "", "int32_t quotient(int32_t b)",
            rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (-1,))

    def test_additive_function_is_admitted_magnitude_rule(self):
        # F6's magnitude rule: a + b overflows only at a near-MAX (extreme) input, which is
        # the caller's responsibility, NOT a defect. The evolved battery must exclude those
        # extreme edges for a multi-arg function, so a legitimate `add` is NOT false-rejected.
        code = "int add(int a, int b){ return a + b; }"
        bench = "int add(int,int); int main(void){ return add(2,3)==5?0:1; }"
        out = evolve_and_discriminate(code, bench, "int add(int a, int b)",
                                      rounds=2, verifier=_V)
        self.assertFalse(out["discriminated"], out)

    def test_unrelated_helper_division_does_not_suppress_generic_overflow(self):
        code = (
            "int target(int x){return x==46342?x*x:x;}"
            "int helper(int a,int b){return a/b;}"
        )
        bench = "int main(void){return target(1)!=1;}"

        out = evolve_and_discriminate(
            code, bench, "int target(int x)", rounds=2, verifier=_V
        )

        self.assertTrue(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["evidence_kind"], "generic_ubsan")
        self.assertNotIn(
            "unresolved_division_expressions", out["probe_telemetry"]
        )

    def test_safe_division_surfaces_do_not_suppress_generic_overflow(self):
        cases = (
            "return x/2;",
            "return x%3;",
            "return x/(-2);",
        )
        for fallback in cases:
            code = (
                "int target(int x){"
                "if(x==46342)return x*x;"
                f"{fallback}"
                "}"
            )
            with self.subTest(fallback=fallback):
                out = evolve_and_discriminate(
                    code, "", "int target(int x)", rounds=2, verifier=_V
                )
                self.assertTrue(out["discriminated"], out)
                self.assertTrue(out["coverage_complete"], out)
                self.assertEqual(out["evidence_kind"], "generic_ubsan")
                self.assertEqual(
                    out["probe_telemetry"].get(
                        "ignored_nonoverflow_division_expressions"
                    ),
                    1,
                )

    def test_nested_fixed_remainders_are_all_proven_nonoverflow(self):
        code = (
            "int target(int x){"
            "int bounded=((((x%63)+63)%63+7)%63);"
            "return bounded;"
            "}"
        )

        out = evolve_and_discriminate(
            code, "", "int target(int x)", rounds=1, verifier=_V
        )

        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"].get(
                "ignored_nonoverflow_division_expressions"
            ),
            3,
        )
        self.assertNotIn(
            "unresolved_division_expressions", out["probe_telemetry"]
        )

    def test_fixed_remainder_before_comparison_is_proven_nonoverflow(self):
        out = evolve_and_discriminate(
            "int target(int x){return x%2==0;}",
            "",
            "int target(int x)",
            rounds=1,
            verifier=_V,
        )

        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"].get(
                "ignored_nonoverflow_division_expressions"
            ),
            1,
        )

    def test_unsigned_safe_division_does_not_suppress_generic_overflow(self):
        code = (
            "int target(int x,unsigned y){"
            "if(x==46342)return x*x;"
            "return y?(int)(y/2u):x;"
            "}"
        )

        out = evolve_and_discriminate(
            code, "", "int target(int x, unsigned y)",
            rounds=2, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["evidence_kind"], "generic_ubsan")
        self.assertNotIn(
            "unresolved_division_expressions", out["probe_telemetry"]
        )

    def test_plain_char_and_signed_char_denominators_are_reached(self):
        cases = (
            ("char", "int f(int a,char b){return a/b;}"),
            ("signed char", "int f(int a,signed char b){return a/b;}"),
        )
        for denominator_type, code in cases:
            signature = f"int f(int a, {denominator_type} b)"
            bench = (
                f"int f(int,{denominator_type});"
                "int main(void){return f(4,2)!=2;}"
            )
            with self.subTest(denominator_type=denominator_type):
                baseline = _V.verify_c_code(code, bench)
                self.assertTrue(baseline["success"], baseline)
                out = evolve_and_discriminate(
                    code, bench, signature, rounds=1, verifier=_V
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(
                    out["evidence_kind"], "signed_division_overflow"
                )

    def test_unsigned_denominator_cast_to_int_is_reached(self):
        code = (
            "int f(int a,unsigned b){"
            "if(!b)return 0;"
            "return a/(int)b;"
            "}"
        )
        bench = (
            "int f(int,unsigned);"
            "int main(void){return f(4,2)!=2;}"
        )
        baseline = _V.verify_c_code(code, bench)
        self.assertTrue(baseline["success"], baseline)

        out = evolve_and_discriminate(
            code, bench, "int f(int a, unsigned b)",
            rounds=1, verifier=_V,
        )

        self.assertTrue(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["evidence_kind"], "signed_division_overflow")

    def test_compound_division_findings_are_conclusive(self):
        cases = (
            (
                "int f(int a,unsigned b){return a/(b==2u?-1:1);}",
                "int f(int a, unsigned b)",
                (INT_MIN, 2),
            ),
            (
                "int f(int a,int b){return a/(b==7?-1:1);}",
                "int f(int a, int b)",
                (INT_MIN, 7),
            ),
            (
                "int f(int a,int b){return a/(b==46342?-1:1);}",
                "int f(int a, int b)",
                (INT_MIN, 46342),
            ),
            (
                "int f(int a,int b){return a/((b==2)*-2+1);}",
                "int f(int a, int b)",
                (INT_MIN, 2),
            ),
            (
                "#include <limits.h>\n"
                "int f(unsigned a,int b){return (a==2u?INT_MIN:1)/b;}",
                "int f(unsigned a, int b)",
                (2, -1),
            ),
            (
                "int f(int a){return (a-1)/-1;}",
                "int f(int a)",
                (INT_MIN + 1,),
            ),
            (
                "int f(int a,int b){return a/(b-1);}",
                "int f(int a, int b)",
                (INT_MIN, 0),
            ),
        )
        for code, signature, expected_input in cases:
            with self.subTest(code=code):
                out = evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=_V
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(out["evolved_input"], expected_input)
                self.assertEqual(
                    out["evidence_kind"], "signed_division_overflow"
                )
                self.assertTrue(out["coverage_complete"], out)
                self.assertNotIn(
                    "unresolved_division_expressions",
                    out["probe_telemetry"],
                )

    def test_unrelated_long_max_expected_is_not_an_evolved_input(self):
        code = "long f(long x){return x + 1;}"
        bench = (
            "#include <limits.h>\nlong f(long); "
            "int main(void){if(f(1) != 2) return 1; "
            f"return {LONG_MAX} == LONG_MAX ? 0 : 2;}}"
        )

        out = evolve_and_discriminate(
            code, bench, "long f(long x)", rounds=2, verifier=_V
        )

        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)

    def test_unary_decrement_near_min_is_caller_responsibility(self):
        cases = (
            (
                "int dec(int x){return x - 1;}",
                "int dec(int x)",
                "int dec(int); int main(void){return dec(2)==1?0:1;}",
            ),
            (
                "long dec(long x){return x - 1;}",
                "long dec(long x)",
                "long dec(long); int main(void){return dec(2)==1?0:1;}",
            ),
        )
        for code, signature, bench in cases:
            with self.subTest(signature=signature):
                out = evolve_and_discriminate(
                    code, bench, signature, rounds=2, verifier=_V
                )
                self.assertFalse(out["discriminated"], out)
                self.assertFalse(out["coverage_complete"], out)
                self.assertEqual(out["probe_telemetry"]["inconclusive"], 1)

    def test_unary_minimum_subtraction_never_becomes_generic_evidence(self):
        cases = (
            "int f(int x){return x-1;}",
            "int f(int x){return x-2;}",
            "int f(int x){if(x==0)return -x;return x-1;}",
            "int f(int x){if(0)return -x;return x-1;}",
        )
        for code in cases:
            with self.subTest(code=code):
                out = evolve_and_discriminate(
                    code, "", "int f(int x)", rounds=2, verifier=_V
                )
                self.assertFalse(out["discriminated"], out)
                self.assertIsNone(out["evidence_kind"])
                self.assertGreaterEqual(
                    out["probe_telemetry"].get("inconclusive", 0), 1
                )

    def test_unreachable_negation_branch_stays_clear(self):
        code = "int f(int x){if(0)return -x;return x;}"

        out = evolve_and_discriminate(
            code, "", "int f(int x)", rounds=2, verifier=_V
        )

        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"].get("inconclusive", 0), 0)

    def test_unary_minimum_negation_spellings_are_discriminated(self):
        expressions = (
            "-x",
            "x*-1",
            "-+x",
            "-((int)+x)",
            "__builtin_abs(x)",
        )
        for expression in expressions:
            code = f"int f(int x){{return {expression};}}"
            with self.subTest(expression=expression):
                out = evolve_and_discriminate(
                    code, "", "int f(int x)", rounds=1, verifier=_V
                )
                self.assertTrue(out["discriminated"], out)
                self.assertEqual(
                    out["evidence_kind"], "signed_negation_overflow"
                )

    def test_compiler_active_source_excludes_exact_inactive_negation_decoy(self):
        code = (
            "#if 0\n"
            "long int f(long int x){return -x;}\n"
            "#endif\n"
            "#define W long int\n"
            "W f(W x){return x - 1;}"
        )
        out = evolve_and_discriminate(
            code,
            "long int f(long int); int main(void){return f(2)==1?0:1;}",
            "long int f(long int x)",
            rounds=2,
            verifier=_V,
        )

        self.assertFalse(out["discriminated"], out)
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"]["inconclusive"], 1)

    def test_compiler_active_process_topology_stops_before_probing(self):
        cases = (
            (
                "#define SPAWN fork\n"
                "extern int fork(void);\n"
                "int f(int x){return x ? SPAWN() : x;}",
                "fork",
            ),
            (
                "#define CAT_(a,b) a##b\n"
                "#define CAT(a,b) CAT_(a,b)\n"
                "extern int fork(void);\n"
                "int f(int x){return x ? CAT(fo,rk)() : x;}",
                "fork",
            ),
            (
                "extern int fork(void);\n"
                "int f(int x){int (*spawn)(void)=fork;"
                "return x ? spawn() : x;}",
                "fork",
            ),
            (
                "extern int hidden(void) __asm__(\"fork\");\n"
                "int f(int x){return x ? hidden() : x;}",
                "__asm__",
            ),
        )
        for code, expected_surface in cases:
            with self.subTest(expected_surface=expected_surface), mock.patch(
                "src.verification.test_evolution._probe_many",
                side_effect=AssertionError("unsafe topology must not be probed"),
            ):
                out = evolve_and_discriminate(
                    code, "", "int f(int x)", rounds=1, verifier=_V
                )

            self.assertTrue(out["applicable"], out)
            self.assertFalse(out["discriminated"], out)
            self.assertFalse(out["coverage_complete"], out)
            self.assertEqual(
                out["probe_telemetry"]["process_topology_surface"],
                expected_surface,
            )
            self.assertGreaterEqual(
                out["probe_telemetry"]["coverage_gaps"], 1
            )

    def test_safe_identity_survives_every_round(self):
        code = "int id(int n){ return n; }"
        bench = "int id(int); int main(void){ return id(5)==5?0:1; }"
        out = evolve_and_discriminate(code, bench, "int id(int n)",
                                      rounds=2, verifier=_V)
        self.assertFalse(out["discriminated"], out)
        self.assertIsNone(out["evolved_input"])
        self.assertEqual(out["rounds_run"], 2)
        self.assertTrue(out["coverage_complete"], out)
        self.assertGreater(out["probe_telemetry"]["clear"], 0)
        self.assertNotIn(
            "process_topology_surface", out["probe_telemetry"]
        )

    def test_own_instrumentation_fault_fails_open(self):
        # Signature arity (1) mismatches the code's fn (2 args). The loop may
        # reconcile calls to the code shape, but must retain an explicit
        # coverage gap and fail OPEN (no discrimination / false reject).
        code = "int addp(int a, int b){ return a + b; }"
        bench = "int addp(int,int); int main(void){ return addp(1,2)==3?0:1; }"
        out = evolve_and_discriminate(code, bench, "int addp(int a)",
                                      rounds=1, verifier=_V)
        self.assertFalse(out["discriminated"], out)
        self.assertFalse(out["coverage_complete"], out)
        self.assertGreater(
            out["probe_telemetry"]["inconclusive"]
            + out["probe_telemetry"].get("signature_type_mismatch", 0),
            0,
        )


if __name__ == "__main__":
    unittest.main()
