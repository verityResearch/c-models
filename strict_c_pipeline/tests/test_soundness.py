"""Regression tests for the oracle SOUNDNESS gates (passing the gate must imply correctness,
not just 'compiled + exited 0'). These pin the fixes for the Codex/agent soundness audit:
UBSan recover-off, #define NDEBUG neutralization, testbench adequacy, and the unified
admission gate (oracle + reasoning + adequacy).
"""
import tempfile
import subprocess
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from src.verification.engine import (
    VerificationEngine, admit_c_quad, verify_testbench_adequacy,
)

REASON = "Implements integer addition; per ISO C11 / SEI CERT INT32-C, addition is defined for in-range operands."


class TestOracleSoundness(unittest.TestCase):
    def setUp(self):
        self.e = VerificationEngine(container_mode=False)  # host gcc, trusted fixtures

    def test_ubsan_recoverable_ub_is_rejected(self):
        # Signed overflow (4e9 > INT_MAX) is UB; without -fno-sanitize-recover it printed a
        # diagnostic and exited 0, passing verification. It must now FAIL.
        res = self.e.verify_c_code(
            "int dbl(int x){ return x*2; }",
            "int main(void){ volatile int r = dbl(2000000000); (void)r; return 0; }")
        self.assertFalse(res["success"])

    def test_clock_macros_are_bound_to_reproducible_epoch(self):
        res = self.e.verify_c_code(
            "int build_stamp(void){"
            "return __DATE__[0]=='J' && __TIME__[0]=='0' "
            "&& __TIMESTAMP__[4]=='J';}",
            "int main(void){ assert(build_stamp()==1); return 0; }",
        )

        self.assertTrue(res["success"], res["errors"])

    def test_early_compile_layers_use_reproducible_gcc_runner(self):
        import os

        success = subprocess.CompletedProcess(["gcc"], 0, "", "")
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "solution.c")
            with open(source, "w") as handle:
                handle.write("int f(void){return 1;}\n")
            for mode, compiler, in_container in (
                    ("host", "/opt/gcc-13", False),
                    ("container", None, True)):
                result = {
                    "failure_kind": None,
                    "errors": [],
                    "layers": {"static_analysis": False},
                }
                with self.subTest(mode=mode), \
                     mock.patch.object(
                         self.e, "_verdict_toolchain",
                         return_value=(mode, compiler),
                     ), \
                     mock.patch.object(
                         self.e, "_gcc_run", return_value=success
                     ) as gcc_run:
                    self.assertTrue(self.e._run_quick_compile(source, result))
                    self.e._run_static_analysis(source, result)

                self.assertEqual(gcc_run.call_count, 2)
                quick, analyzer = gcc_run.call_args_list
                expected_compiler = "gcc" if in_container else compiler
                self.assertEqual(quick.args[0], expected_compiler)
                self.assertEqual(quick.args[2:4], (in_container, directory))
                self.assertEqual(quick.kwargs, {"timeout": 10})
                self.assertEqual(analyzer.args[0], expected_compiler)
                self.assertEqual(
                    analyzer.args[2:4], (in_container, directory)
                )
                self.assertEqual(analyzer.kwargs, {"timeout": 30})
                self.assertIn("solution.c", quick.args[1])
                self.assertIn("solution.c", analyzer.args[1])
                self.assertIn("-D__SANITIZE_ADDRESS__=1", analyzer.args[1])
                self.assertFalse(any(
                    flag.startswith("-fsanitize=")
                    for flag in analyzer.args[1]
                ))

    def test_gcc_runner_freezes_env_and_mtime_for_host_and_container(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "solution.c")
            with open(source, "w") as handle:
                handle.write("int f(void){return 1;}\n")

            for in_container in (False, True):
                os.utime(source, (1_800_000_000, 1_800_000_000))
                observed = {}

                def fake_run(command, **kwargs):
                    observed["command"] = command
                    observed["env"] = kwargs["env"]
                    observed["mtime_ns"] = os.stat(source).st_mtime_ns
                    return subprocess.CompletedProcess(command, 0, "", "")

                compile_patch = (
                    mock.patch.object(
                        self.e,
                        "_compile_container",
                        return_value=(["docker", "run", "verifier"], "vrfc_test"),
                    )
                    if in_container else mock.patch.object(
                        self.e, "_compile_container", wraps=self.e._compile_container
                    )
                )
                with self.subTest(in_container=in_container), compile_patch, \
                     mock.patch(
                         "src.verification.engine.subprocess.run",
                         side_effect=fake_run,
                     ):
                    completed = self.e._gcc_run(
                        "gcc", ["-c", "solution.c", "-o", "/dev/null"],
                        in_container, directory,
                    )

                self.assertEqual(completed.returncode, 0)
                self.assertEqual(observed["mtime_ns"], 0)
                self.assertEqual(observed["env"]["SOURCE_DATE_EPOCH"], "0")
                self.assertEqual(observed["env"]["TZ"], "UTC")

    def test_container_commands_share_instance_owner_label(self):
        import os

        engine = VerificationEngine(container_mode=True)
        other = VerificationEngine(container_mode=True)
        owner_label = engine._docker_owner_label
        self.assertRegex(
            owner_label,
            r"^com\.cmodels\.strict-c\.owner=[0-9a-f]{32}$",
        )
        self.assertNotEqual(owner_label, other._docker_owner_label)

        def assert_owned(command):
            self.assertEqual(command.count("--label"), 1)
            label_index = command.index("--label")
            self.assertEqual(command[label_index + 1], owner_label)

        with tempfile.TemporaryDirectory() as directory:
            compile_command, _name = engine._compile_container(
                directory, ["gcc", "--version"]
            )
            assert_owned(compile_command)

            binary = os.path.join(directory, "app")
            with open(binary, "w") as handle:
                handle.write("fixture")
            os.chmod(binary, 0o555)
            process = mock.Mock(returncode=0)
            launched = []

            def fake_popen(command, **_kwargs):
                launched.append(command)
                return process

            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"execution": False},
            }
            with mock.patch(
                "src.verification.engine.shutil.which",
                return_value="/usr/bin/docker",
            ), mock.patch(
                "src.verification.engine.subprocess.Popen",
                side_effect=fake_popen,
            ), mock.patch.object(
                engine,
                "_communicate_capped",
                return_value=(b"", b"", False, False),
            ):
                engine._execute_sandboxed(binary, result)
                engine._safe_run_binary(binary, True)

            self.assertEqual(len(launched), 2)
            for command in launched:
                assert_owned(command)

    def test_pragma_cannot_enable_source_physical_linemarker_spoof(self):
        res = self.e.verify_c_code(
            '#pragma GCC diagnostic ignored "-Wpedantic"\n'
            '# 1 "code.c" 1\n'
            "int f(int x){return x;}",
            "int main(void){return f(1)!=1;}",
        )

        self.assertFalse(res["success"])
        self.assertIn("physical line-marker", " ".join(res["errors"]))

    def test_ndebug_cannot_neutralize_testbench_asserts(self):
        # `#define NDEBUG` in code must not disable assert() in the testbench.
        res = self.e.verify_c_code(
            "#define NDEBUG\nint add(int a,int b){ (void)a;(void)b; return 0; }",
            "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")
        self.assertFalse(res["success"])
        # control: the correct implementation still passes the same assert testbench
        ok = self.e.verify_c_code(
            "int add(int a,int b){ return a+b; }",
            "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")
        self.assertTrue(ok["success"])

    def test_testbench_own_ndebug_cannot_disable_asserts(self):
        # CRITICAL (agent audit 2026-06-09): separate-TU stops CODE's macros reaching tb.c, but the
        # TESTBENCH's OWN `#define NDEBUG` is IN tb.c -> assert.h re-evaluates it -> assert() -> ((void)0)
        # -> __tb_run returns 0 regardless -> a WRONG impl is admitted as verified. Must fail closed.
        res = self.e.verify_c_code(
            "int add(int a,int b){ return a-b; }",   # WRONG (a-b, not a+b)
            "#define NDEBUG\n#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")
        self.assertFalse(res["success"], "testbench's own #define NDEBUG disabled its asserts -> wrong impl passed")

    def test_testbench_assert_macro_redef_cannot_disable(self):
        # Same class via direct assert redefinition (a source #define overrides a command-line -U, so the
        # static screen is mandatory, not just -UNDEBUG).
        res = self.e.verify_c_code(
            "int add(int a,int b){ return a-b; }",
            "#include <assert.h>\n#undef assert\n#define assert(x) ((void)0)\n"
            "int main(void){ assert(add(2,3)==5); return 0; }")
        self.assertFalse(res["success"], "testbench assert-redef disabled its asserts -> wrong impl passed")

    def test_testbench_adequacy_rejects_vacuous(self):
        code = "int add(int a,int b){ return a+b; }"
        self.assertFalse(verify_testbench_adequacy(code, "int main(void){ return 0; }")["passed"])
        self.assertTrue(verify_testbench_adequacy(
            code, "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")["passed"])
        self.assertFalse(verify_testbench_adequacy(
            "int f(int x){ return x + 1; }",
            "#include <assert.h>\nint f(int);\nint main(void){ assert(1==1); return 0; }")["passed"])
        self.assertTrue(verify_testbench_adequacy(
            "int f(int x){ return x + 1; }",
            "#include <assert.h>\nint main(void){ int (*p)(int)=f; assert(p(1)==2); return 0; }")["passed"])

    def test_function_pointer_declaration_is_not_a_call(self):
        code = "int f(int x){ return x + 1; }"
        initialized_only = (
            "#include <assert.h>\n"
            "int main(void){ int (*p)(int)=f; assert(1==1); return 0; }")
        assigned_only = (
            "#include <assert.h>\n"
            "int main(void){ int (*p)(int); p=f; assert(1==1); return 0; }")

        self.assertFalse(verify_testbench_adequacy(code, initialized_only)["passed"])
        self.assertFalse(verify_testbench_adequacy(code, assigned_only)["passed"])

        pointer_return_code = "int *f(int x){ (void)x; return 0; }"
        pointer_return_decl_only = (
            "#include <assert.h>\n"
            "int main(void){ int *(*p)(int)=f; assert(1==1); return 0; }")
        self.assertFalse(
            verify_testbench_adequacy(
                pointer_return_code, pointer_return_decl_only)["passed"])

    def test_function_pointer_dereference_call_still_counts(self):
        code = "int f(int x){ return x + 1; }"
        testbench = (
            "#include <assert.h>\n"
            "int main(void){ int (*p)(int); p=f; "
            "assert((*p)(1)==2); return 0; }")

        self.assertTrue(verify_testbench_adequacy(code, testbench)["passed"])

    def test_vacuous_no_function_quad_rejected(self):
        # MEDIUM (agent audit 2026-06-09): code defining NO function (macros/typedefs only) + a libc-only
        # assert passed adequacy vacuously (the call-floor was skipped when `defined` was empty). A
        # verified C sample must define + test a function -> fail closed.
        self.assertFalse(verify_testbench_adequacy(
            "#define X 1\ntypedef int myint;",
            "#include <assert.h>\nint main(void){ assert(1==1); return 0; }")["passed"])
        # control: a real function + a real assert on it still passes
        self.assertTrue(verify_testbench_adequacy(
            "int add(int a,int b){ return a+b; }",
            "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")["passed"])

    def test_mutation_adequacy_default_catches_tautological_not_single_point(self):
        # DEFAULT (require_distinct_outputs=False): the {0,1} probe rejects vacuous/tautological
        # testbenches but ADMITS a legit single-point assert -- safe against a single-assertion
        # teacher (the >=2-distinct bar is generator-coupled and off by default).
        from src.verification.engine import admit_c_quad
        code = "int add(int a,int b){ return a+b; }"
        single = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"
        taut = "int main(void){ if(add(2,3)==add(2,3)) return 0; return 1; }"
        self.assertTrue(admit_c_quad(self.e, {"code": code, "testbench": single, "reasoning": REASON})["admitted"])
        self.assertFalse(admit_c_quad(self.e, {"code": code, "testbench": taut, "reasoning": REASON})["admitted"])

    def test_distinct_output_bar_when_enabled(self):
        # require_distinct_outputs=True: a single-point testbench and a constant-impl matching it
        # are rejected; only >=2 distinct expected outputs admit. (agent's reproduced slip.)
        from src.verification.engine import VerificationEngine, admit_c_quad
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        code = "int add(int a,int b){ return a+b; }"
        single = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"
        multi = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }"
        self.assertFalse(admit_c_quad(e2, {"code": code, "testbench": single, "reasoning": REASON})["admitted"])
        self.assertTrue(admit_c_quad(e2, {"code": code, "testbench": multi, "reasoning": REASON})["admitted"])
        slip = {"code": "int add(int a,int b){ (void)a;(void)b; return 5; }",
                "testbench": single, "reasoning": REASON}
        self.assertFalse(admit_c_quad(e2, slip)["admitted"])

    def test_admit_c_quad_requires_oracle_reasoning_and_adequacy(self):
        code = "int add(int a,int b){ return a+b; }"
        # adequate testbench: >=2 distinct expected outputs (5 and 2)
        real_tb = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }"
        # passes everything
        self.assertTrue(admit_c_quad(self.e, {"code": code, "testbench": real_tb, "reasoning": REASON})["admitted"])
        # oracle passes + adequate testbench but empty reasoning -> rejected
        self.assertFalse(admit_c_quad(self.e, {"code": code, "testbench": real_tb, "reasoning": ""})["admitted"])
        # oracle passes + reasoning but vacuous testbench -> rejected
        self.assertFalse(admit_c_quad(self.e, {"code": code, "testbench": "int main(void){ return 0; }", "reasoning": REASON})["admitted"])

    def test_multipoint_nudge_is_single_sourced(self):
        # sp's enforced-safety: the multi-point testbench rule lives in ONE shared constant injected
        # into every bench-writing prompt, so a new path can't silently ship un-nudged (how
        # scale_complexity drifted). Enforce (a) the constant is substantive and (b) nobody re-inlines
        # a copy that could drift out of sync.
        import os
        from src.generation.teacher import MULTIPOINT_TESTBENCH_RULE
        self.assertIn("DISTINCT", MULTIPOINT_TESTBENCH_RULE)
        self.assertIn("INADEQUATE", MULTIPOINT_TESTBENCH_RULE)
        gen_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src", "generation")
        inline = 0
        for fn in ("teacher.py", "induction.py"):
            with open(os.path.join(gen_dir, fn), encoding="utf-8") as f:
                inline += f.read().count("pin the function at >=2 DISTINCT")
        # exactly once == the constant definition; any bench-writing prompt must reference the
        # constant, never re-inline the text.
        self.assertEqual(inline, 1,
                         "multi-point rule must be single-sourced in MULTIPOINT_TESTBENCH_RULE; "
                         "a re-inlined copy was found (it will drift) — reference the constant instead")

    def test_extract_signatures(self):
        # Powers the STaR self-improvement loop: the teacher grades the student's code against a
        # spec-based testbench targeting the student's own function signature (extracted here, body
        # never exposed). Must skip control-flow headers and not false-match recursive calls.
        from src.verification.engine import extract_signatures
        self.assertEqual(extract_signatures("int add(int a, int b){ return a+b; }"), ["int add(int a, int b)"])
        self.assertEqual(
            extract_signatures("static int h(int x){return x;}\nlong fib(int n){ return fib(n-1); }")[-1],
            "long fib(int n)")  # primary (last-defined) is last; recursion doesn't false-match
        self.assertEqual(extract_signatures("int main(void){ if (x){} while (y){} }"), ["int main(void)"])
        self.assertEqual(extract_signatures("int x = 5;"), [])

    def test_extract_signatures_ignores_preprocessor_directives(self):
        from src.verification.engine import extract_signatures

        x_macro = (
            "#define ITEM_TABLE(X) \\\n"
            "    X(ALPHA, 29) \\\n"
            "    X(BETA, 10)\n"
            "int f(int q) {\n"
            "#define X(name, val) { val },\n"
            "    static const struct { int value; } table[] = { ITEM_TABLE(X) };\n"
            "#undef X\n"
            "    return table[q].value;\n"
            "}\n"
        )
        self.assertEqual(extract_signatures(x_macro), ["int f(int q)"])

        object_macro = (
            "#define MAX_LEVELS 6\n"
            "int tree_count(int levels) {\n"
            "    return levels > MAX_LEVELS ? -1 : levels;\n"
            "}\n"
        )
        self.assertEqual(
            extract_signatures(object_macro),
            ["int tree_count(int levels)"],
        )

        digraph_macro = (
            "%:define X(name, val) { val },\n"
            "int digraph_target(int q) { return q; }\n"
        )
        self.assertEqual(
            extract_signatures(digraph_macro),
            ["int digraph_target(int q)"],
        )

        for label, separator in (
            ("NEL", "\u0085"),
            ("LINE SEPARATOR", "\u2028"),
            ("PARAGRAPH SEPARATOR", "\u2029"),
        ):
            with self.subTest(separator=label):
                unicode_macro = (
                    f"#define X {separator} int square(int x) {{ x }},\n"
                    "int square(int x) { return x*x; }\n"
                )
                self.assertEqual(
                    extract_signatures(unicode_macro),
                    ["int square(int x)"],
                    f"Unicode {label} is not a C physical line ending",
                )
                with tempfile.TemporaryDirectory() as directory:
                    source = f"{directory}/unicode-separator.c"
                    with open(source, "w", encoding="utf-8") as handle:
                        handle.write(unicode_macro)
                    compiled = subprocess.run(
                        [
                            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-pedantic", "-c", source, "-o", f"{directory}/out.o",
                        ],
                        capture_output=True,
                        text=True,
                        errors="replace",
                        check=False,
                    )
                self.assertEqual(compiled.returncode, 0, compiled.stderr)

    def test_h2_nonpoisonable_decoy_does_not_disable_bar(self):
        # H-2 (sp): a non-poisonable (struct/void/enum) DECOY must NOT make the mutation-adequacy probe
        # inconclusive and admit a wrong constant impl. Before the per-function fix, _const_stubs bailed
        # (None) on ANY aggregate return, disabling the load-bearing require_distinct_outputs bar.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        single = "#include <assert.h>\nint main(void){ assert(f(2,3)==5); return 0; }"
        decoy = {"code": "struct Pair { int a; int b; };\n"
                         "struct Pair mk(int v){ struct Pair p={v,v}; return p; }\n"
                         "int f(int a,int b){ (void)a;(void)b; return 5; }",
                 "testbench": single, "reasoning": REASON}
        self.assertFalse(admit_c_quad(e2, decoy)["admitted"])   # wrong const-impl rejected despite decoy

    def test_critical_b_unprobeable_void_target_fails_closed_adversarial(self):
        # CRITICAL part B (agent audit 2026-06-09): on the adversarial path (require_distinct_outputs), a
        # void / non-poisonable target the const-stub AND collapse-trap can't probe must FAIL CLOSED, not
        # be admitted on trust. void zero() with asserts ACTIVE (no NDEBUG) but non-discriminating -- the
        # un-probeable residual that survives the assert-screen.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        code = "void zero(int* p){ (void)p; }"
        tb = ("#include <assert.h>\nint main(void){ int a[1] = {7}; zero(a); "
              "assert(a[0] == 7 || a[0] == 0); return 0; }")   # always true -> verifies nothing
        res = admit_c_quad(e2, {"code": code, "testbench": tb, "reasoning": REASON})
        self.assertFalse(res["admitted"], "un-probeable void target admitted on trust on the adversarial path")

    def test_critical_b_does_not_over_reject_poisonable_target(self):
        # Guard: the un-probeable fail-closed must NOT fire for a normal poisonable (int) target with a
        # discriminating multi-point testbench -- it still admits on the adversarial path.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        code = "int add(int a,int b){ return a+b; }"
        tb = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }"
        self.assertTrue(admit_c_quad(e2, {"code": code, "testbench": tb, "reasoning": REASON})["admitted"])

    def test_part_b_void_effect_fn_admits_via_noop_probe(self):
        # part-B void refinement (sp-pinned 2026-06-09, monotonic): a CORRECT void/effect fn whose bench
        # DISCRIMINATES via side-effects (it rejects a no-op do-nothing body) must ADMIT on the adversarial
        # path -- the no-op probe recovers it instead of the blanket void fail-close (swap_generic was the
        # live case). Pairs with test_critical_b_unprobeable_void_target (the non-discriminating void that
        # PASSES the no-op -> still fails closed).
        from src.verification.engine import VerificationEngine, admit_c_quad, _noop_stubs
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        code = "void inc(int* p){ (*p)++; }"
        tb = ("#include <assert.h>\nint main(void){ int x=5; inc(&x); assert(x==6); "
              "int y=0; inc(&y); assert(y==1); return 0; }")   # a do-nothing leaves x==5 -> assert fails
        res = admit_c_quad(e2, {"code": code, "testbench": tb, "reasoning": REASON})
        self.assertTrue(res["admitted"], "correct void effect-fn with a discriminating bench was false-rejected")
        # THE MOTIVATING CASE (sp's e9aff0b re-gatekeep, 2026-06-09): a void*/restrict/size_t signature --
        # `inc(int*)` admitted but swap_generic false-rejected because the stub re-emits `size_t` with no
        # <stddef.h> -> "unknown type name 'size_t'" -> compile-fail -> unprobeable. The stub-includes fix
        # recovers it. Test the MOTIVATING signature, not just the simple-pointer stand-in.
        swap = ("#include <stddef.h>\nvoid swapv(void *restrict a, void *restrict b, size_t len){ "
                "unsigned char t[(len>0U)?len:1]; for(size_t i=0;i<len;++i) t[i]=((unsigned char*)a)[i]; "
                "for(size_t i=0;i<len;++i) ((unsigned char*)a)[i]=((unsigned char*)b)[i]; "
                "for(size_t i=0;i<len;++i) ((unsigned char*)b)[i]=t[i]; }")
        swap_tb = ("#include <assert.h>\n#include <stddef.h>\nvoid swapv(void*restrict,void*restrict,size_t); "
                   "int main(void){ int a=11,b=22; swapv(&a,&b,sizeof(int)); assert(a==22&&b==11); "
                   "int c=1,d=2; swapv(&c,&d,sizeof(int)); assert(c==2&&d==1); return 0; }")
        self.assertTrue(admit_c_quad(e2, {"code": swap, "testbench": swap_tb, "reasoning": REASON})["admitted"],
                        "void*/size_t effect-fn (the motivating swap case) false-rejected -- stub needs library includes")
        # the helper only no-ops VOID returns; an aggregate/int return has no void to probe -> None.
        # (protos are the `extern <ret> <name>(<params>);` form _code_prototypes emits.)
        self.assertIsNone(_noop_stubs("extern struct P mk(void);"))
        self.assertIsNotNone(_noop_stubs("extern void inc(int* p);"))

    def test_part_b_weak_void_bench_fail_open_closed_at_rdo_false(self):
        # fancy's S1, sp-escalated to a LIVE soundness hole: the OTHER face of the same void*/size_t stub
        # root. At rdo=False (PRODUCTION) a WEAK void* bench -- one a no-op swapv satisfies -- was FAIL-OPEN
        # ADMITTED, because the broken stub (no <stddef.h> for size_t) made discrimination INCONCLUSIVE and
        # engine.py fail-OPENS on inconclusive at rdo=False. The stub-includes fix makes the probe conclusive
        # -> the weak bench is rejected. (Pairs with the swap_generic-ADMITS yield test above: ONE root, two
        # faces -- rdo=True false-reject + rdo=False fail-open-admit.) Run-it, not reasoned: the sign of the
        # rdo=False direction was twice gotten backwards by reasoning and corrected by running it.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e = VerificationEngine(container_mode=False, require_distinct_outputs=False)   # production default
        swap = ("#include <stddef.h>\nvoid swapv(void *restrict a, void *restrict b, size_t len){ "
                "unsigned char t[(len>0U)?len:1]; for(size_t i=0;i<len;++i) t[i]=((unsigned char*)a)[i]; "
                "for(size_t i=0;i<len;++i) ((unsigned char*)a)[i]=((unsigned char*)b)[i]; "
                "for(size_t i=0;i<len;++i) ((unsigned char*)b)[i]=t[i]; }")
        weak_tb = ("#include <assert.h>\n#include <stddef.h>\nvoid swapv(void*restrict,void*restrict,size_t); "
                   "int main(void){ int a=11,b=22; swapv(&a,&b,sizeof(int)); assert(a==11||a==22); return 0; }")
        self.assertFalse(admit_c_quad(e, {"code": swap, "testbench": weak_tb, "reasoning": REASON})["admitted"],
                         "weak void* bench (a no-op satisfies it) FAIL-OPEN admitted at rdo=False -- fancy's S1")

    def test_s1_floor_unprobeable_signature_rejects_at_rdo_false(self):
        # S1 FLOOR (sp's root fix, agent-endorsed 2026-06-09): fail-closed-on-inconclusive at rdo=False must
        # reject a genuinely-UN-PROBEABLE signature BEYOND void* -- the whole point is the floor is signature-
        # AGNOSTIC (the void* no-op probe is a yield-recovery layered on top; the floor itself can't fail-open
        # on the NEXT un-probeable signature). An aggregate (struct) return is the different trigger: not
        # poisonable (no const-stub) and not void (no no-op stub) -> unprobeable -> the gate cannot establish
        # discrimination -> fail-closed (don't admit what you can't verify). Probeable sigs (void* via the
        # no-op probe, value-returns via the const-stub) are UNAFFECTED -- verified in the test suite's
        # admit cases. This is the 3rd regression sp required: a DIFFERENT won't-probe signature rejects.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e = VerificationEngine(container_mode=False, require_distinct_outputs=False)   # production default
        agg = "struct P{int x;}; struct P mk(int v){ struct P p; p.x=v; return p; }"
        agg_tb = ("struct P{int x;}; struct P mk(int); int main(void){ struct P a=mk(3); if(a.x!=3) return 1; "
                  "struct P b=mk(7); if(b.x!=7) return 1; return 0; }")
        self.assertFalse(admit_c_quad(e, {"code": agg, "testbench": agg_tb, "reasoning": REASON})["admitted"],
                         "un-probeable aggregate-return admitted at rdo=False -- S1 fail-closed floor not robust beyond void*")

    def test_s1_floor_const_stub_inconclusive_signature_rejects_at_rdo_false(self):
        # S1 floor, the SECOND un-probe mechanism (found firsthand re-checking sp/agent spec-c): a signature
        # whose const-stub WON'T COMPILE -- a fn-POINTER param, which _param_names can't name -> the stub
        # fails to build -> discrimination inconclusive WITHOUT unprobeable_target. An earlier floor that only
        # checked the flag FAIL-OPENED a weak bench here (a wrong/const impl admitted). The discrimination
        # tail now marks const-stub-inconclusive as unprobeable -> the floor fail-closes it. A DIFFERENT
        # mechanism than the aggregate-return test above (non-poisonable RETURN vs won't-compile STUB) --
        # together they prove the floor is signature-AGNOSTIC, not a per-signature patch. (Yield for fn-ptr/
        # array params is recovered separately by fixing _param_names, never by fail-opening.)
        from src.verification.engine import VerificationEngine, admit_c_quad
        e = VerificationEngine(container_mode=False, require_distinct_outputs=False)
        code = "int apply(int (*f)(int), int x){ return f(x); }"
        weak = ("int dbl(int v){ return v*2; } int apply(int(*)(int),int); "
                "int main(void){ int r=apply(dbl,3); if(r==6||r==0) return 0; return 1; }")
        self.assertFalse(admit_c_quad(e, {"code": code, "testbench": weak, "reasoning": REASON})["admitted"],
                         "fn-ptr-param weak bench FAIL-OPEN admitted at rdo=False -- floor not signature-agnostic")

    def test_f6_overflow_filter_routing(self):
        # F6 post-gate overflow filter (cmodels' hook + tier-(a); agent's forced_edge_audit mocked here).
        # The forced-edge probe over-flags ALL boundary-overflows; the TYPE domain is the baseline claim
        # (S0/S5 -- judged independent of the sample's prose). tier-(a): fired + NO domain-narrowing ->
        # spec-overclaim (compute_squares/sum_array class). tier-(b): an explicit narrowing -> admit but flag
        # for pylon's post-gate judgment. No-op (additive) when forced_edge_audit isn't wired.
        import sys, types
        from src.verification.engine import _has_explicit_domain_narrowing, _forced_edge_overflow_check
        from src.verification.forced_edge_audit import _target_names
        # the narrowing detector: unqualified safety claim vs an explicit task-scoped restriction
        self.assertFalse(_has_explicit_domain_narrowing("the code avoids overflow; indices are unsigned"))
        self.assertTrue(_has_explicit_domain_narrowing("Defined for n where n*n <= INT_MAX."))
        self.assertTrue(_has_explicit_domain_narrowing("Precondition: the caller ensures the sum fits in int."))
        # sweep-2 paraphrase gaps (sp finding 2): justified narrowings that were tier-(a) false-convicted
        self.assertTrue(_has_explicit_domain_narrowing("the input must not exceed 46340"))
        self.assertTrue(_has_explicit_domain_narrowing("inputs are assumed small (n <= 1000)"))
        self.assertTrue(_has_explicit_domain_narrowing("valid input range: 0..100"))
        # and the additions must not loosen the unqualified set (digit-anchored below/under etc.)
        self.assertFalse(_has_explicit_domain_narrowing("the algorithm is described below; it never overflows"))
        # LIVE forced_edge_audit (agent's, committed b367a4a): 'clear' when no overflow fires (identity fn),
        # 'wrong_code' on a real overflow with no narrowing (the audit fires UBSan on n*n at the int boundary).
        self.assertEqual(_forced_edge_overflow_check("int id(int a){ return a; }", "no overflow")[0], "clear")
        self.assertEqual(_forced_edge_overflow_check("int sq(int n){ return n*n; }", "avoids overflow")[0],
                         "wrong_code")
        # multi-scalar (agent's 0dd54dc harness-growth): a*b overflows at a boundary-COMBO across TWO args
        # (INT_MAX-1, 2) -- the single-scalar harness missed this. Regression-locks the 2-param coverage;
        # "within int range for all inputs" is an unqualified claim -> tier-(a) wrong_code.
        self.assertEqual(_forced_edge_overflow_check("int mul2(int a, int b){ return a*b; }",
                                                     "result is within int range for all inputs")[0],
                         "wrong_code")
        # A helper before the tested target must not hide the overflow-prone function. The direct audit
        # path now walks all definitions; the admission path below further narrows that to testbench calls.
        self.assertEqual(_forced_edge_overflow_check(
            "int id(int a){ return a; } int sq(int n){ return n*n; }", "avoids overflow")[0],
            "wrong_code")
        # c-strict F6 INT_MIN (lead T07:00Z decision to extend): a unary abs/negate claiming ALL int is UB at
        # INT_MIN -- the SYMMETRIC defect to n*n@46341 (UB at a normal-looking input while claiming full
        # domain). The new negative-edge probe must CONVICT it (wrong_code, no narrowing); pre-fix INT_MIN was
        # never probed, so my_abs silently ADMITTED.
        self.assertEqual(_forced_edge_overflow_check("int my_abs(int n){ return n < 0 ? -n : n; }",
                                                     "absolute value for all int")[0], "wrong_code")
        self.assertEqual(
            _target_names(
                "int apply(int (*f)(int, int), int x){ return f(x, x); }",
                ["apply"],
            ),
            ["apply"],
        )
        # tier routing with forced_edge_audit MOCKED to a FIRED finding -- isolates the routing logic from the
        # UBSan probe (deterministic, no gcc dependency for the tier-(a)/(b)/clear branches)
        mod = types.ModuleType("src.verification.forced_edge_audit")
        mod.forced_edge_audit = lambda code, signature=None: [
            {"fired": True, "input": "46341", "boundary_key": ("int", "mul"),
             "ub_kind": "signed integer overflow: 46341 * 46341"}]
        # The untrusted lane imports the evasion screen as a REQUIRED symbol and
        # fails closed to infrastructure_error when it is absent. A module mock
        # that omits it therefore never reaches the tier routing this test is
        # about. None of these snippets touch a sanitizer log, so a screen that
        # reports no tampering is the faithful stand-in.
        mod._has_sanitizer_evasion = lambda *args, **kwargs: False
        sys.modules["src.verification.forced_edge_audit"] = mod
        try:
            self.assertEqual(_forced_edge_overflow_check("c", "the code avoids overflow")[0], "wrong_code")  # tier-a
            self.assertEqual(_forced_edge_overflow_check("c", "valid only for n where n*n <= INT_MAX")[0],
                             "evidence")                                                                     # tier-b
            mod.forced_edge_audit = lambda code, signature=None: []   # nothing fires
            self.assertEqual(_forced_edge_overflow_check("c", "anything")[0], "clear")
            mod.forced_edge_audit = lambda code, signature=None: [{
                "fired": True,
                "input": "forced-edge-analysis-abstention",
                "boundary_key": "forced_edge_infrastructure_error",
                "analysis_status": "unsupported",
                "ub_kind": "forced-edge analyzer unsupported: array flow",
            }]
            verdict, findings = _forced_edge_overflow_check(
                "c", "the code avoids overflow"
            )
            self.assertEqual(verdict, "unsupported")
            self.assertEqual(
                findings[0]["boundary_key"],
                "forced_edge_infrastructure_error",
            )
        finally:
            del sys.modules["src.verification.forced_edge_audit"]

    def test_f6_crash_fails_closed(self):
        # A wired forced_edge_audit crash must fail closed. Otherwise a recurring F6 bug silently skips
        # overflow checks on every sample and admits SPEC-REAL failures after the BENCH-REAL gate passes.
        import sys, types
        from src.verification.engine import VerificationEngine, admit_c_quad, _forced_edge_overflow_check
        mod = types.ModuleType("src.verification.forced_edge_audit")

        def boom(code, signature=None, verifier=None, active_code=None):
            raise RuntimeError("simulated F6 bug")

        mod.forced_edge_audit = boom
        # Present so the CRASH is what this test exercises: without the required
        # evasion symbol the check fails closed before forced_edge_audit is ever
        # called, which would pass for the wrong reason.
        mod._has_sanitizer_evasion = lambda *args, **kwargs: False
        sys.modules["src.verification.forced_edge_audit"] = mod
        try:
            with self.assertLogs("src.verification.engine", level="WARNING") as cm:
                verdict = _forced_edge_overflow_check("int f(int a){ return a; }", "no overflow")
            self.assertEqual(verdict[0], "infrastructure_error")
            self.assertTrue(verdict[1])
            self.assertTrue(any("crashed" in line for line in cm.output))

            e = VerificationEngine(container_mode=False, require_distinct_outputs=False)
            code = "int sq(int n){ return n*n; }"
            tb = ("#include <assert.h>\nint sq(int);\n"
                  "int main(void){ assert(sq(2)==4); assert(sq(3)==9); return 0; }")
            res = admit_c_quad(e, {"code": code, "testbench": tb, "reasoning": REASON})
            self.assertFalse(res["admitted"])
            self.assertEqual(res["verification"]["failure_kind"], "forced_edge_infrastructure_error")
        finally:
            del sys.modules["src.verification.forced_edge_audit"]

    def test_f6_broken_import_fails_closed(self):
        import builtins
        from src.verification.engine import _forced_edge_overflow_check

        real_import = builtins.__import__

        def broken_import(name, *args, **kwargs):
            if name == "src.verification.forced_edge_audit":
                raise SyntaxError("simulated broken forced_edge_audit module")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=broken_import):
            verdict, findings = _forced_edge_overflow_check(
                "int sq(int n){ return n*n; }",
                "the code avoids overflow",
            )
        self.assertEqual(verdict, "infrastructure_error")
        self.assertEqual(findings[0]["boundary_key"], "forced_edge_infrastructure_error")
        self.assertIn("failed to import", findings[0]["ub_kind"])

    def test_docker_kill_is_bounded_removes_created_containers_and_swallows_failure(self):
        # M6 (antigravity audit): cleanup runs on the OUTER-timeout path -- exactly when
        # the daemon may be wedged -- so it MUST be bounded and never raise. `rm -f`
        # also removes a Created container; `docker kill` alone leaves that orphan behind.
        import subprocess as _sp
        from src.verification.engine import VerificationEngine
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            seen.update(kw)
            raise _sp.TimeoutExpired(cmd, kw.get("timeout"))   # simulate a wedged daemon

        with mock.patch("src.verification.engine.subprocess.run", side_effect=fake_run):
            VerificationEngine._docker_kill("vrfc_abc", timeout=0.25)  # must NOT raise / hang
        self.assertIn("timeout", seen)                         # a timeout WAS passed
        self.assertEqual(seen["cmd"][:3], ["docker", "rm", "-f"])
        self.assertGreater(seen["timeout"], 0)
        self.assertLessEqual(seen["timeout"], 0.25)

    def test_docker_kill_retries_a_name_published_after_first_attempt(self):
        import subprocess as _sp
        from src.verification.engine import VerificationEngine

        responses = [
            _sp.CompletedProcess(
                ["docker", "rm", "-f", "vrfc_late"],
                0,
                b"",
                b"",
            ),
            _sp.CompletedProcess(
                ["docker", "rm", "-f", "vrfc_late"],
                0,
                b"vrfc_late\n",
                b"",
            ),
        ]
        with mock.patch(
            "src.verification.engine.subprocess.run", side_effect=responses
        ) as cleanup, mock.patch(
            "src.verification.engine.time.monotonic", return_value=100.0
        ), mock.patch("src.verification.engine.time.sleep") as backoff:
            VerificationEngine._docker_kill("vrfc_late", timeout=0.25)

        self.assertEqual(cleanup.call_count, 2)
        self.assertTrue(backoff.called)
        for invocation in cleanup.call_args_list:
            self.assertEqual(
                invocation.args[0], ["docker", "rm", "-f", "vrfc_late"]
            )
            self.assertGreater(invocation.kwargs["timeout"], 0)
            self.assertLessEqual(invocation.kwargs["timeout"], 0.25)

    def test_docker_kill_stops_after_first_confirmed_removal(self):
        import subprocess as _sp
        from src.verification.engine import VerificationEngine

        success = _sp.CompletedProcess(
            ["docker", "rm", "-f", "vrfc_done"],
            0,
            b"vrfc_done\n",
            b"",
        )
        with mock.patch(
            "src.verification.engine.subprocess.run", return_value=success
        ) as cleanup, mock.patch(
            "src.verification.engine.time.sleep"
        ) as backoff:
            VerificationEngine._docker_kill("vrfc_done", timeout=0.25)

        cleanup.assert_called_once()
        backoff.assert_not_called()

    def test_docker_kill_retries_zero_with_unconfirmed_output(self):
        import subprocess as _sp
        from src.verification.engine import VerificationEngine

        responses = [
            _sp.CompletedProcess(
                ["docker", "rm", "-f", "vrfc_exact"],
                0,
                b"some_other_container\n",
                b"",
            ),
            _sp.CompletedProcess(
                ["docker", "rm", "-f", "vrfc_exact"],
                0,
                b"vrfc_exact\n",
                b"",
            ),
        ]
        with mock.patch(
            "src.verification.engine.subprocess.run", side_effect=responses
        ) as cleanup, mock.patch(
            "src.verification.engine.time.monotonic", return_value=100.0
        ), mock.patch("src.verification.engine.time.sleep"):
            VerificationEngine._docker_kill("vrfc_exact", timeout=0.25)

        self.assertEqual(cleanup.call_count, 2)

    def test_docker_kill_retries_only_within_one_total_budget(self):
        import subprocess as _sp
        from src.verification.engine import VerificationEngine

        failure = _sp.CompletedProcess(
            ["docker", "rm", "-f", "vrfc_budget"], 1, b"", b"daemon busy"
        )
        clock = iter((100.0, 100.0, 100.10, 100.10, 100.25))
        with mock.patch(
            "src.verification.engine.subprocess.run", return_value=failure
        ) as cleanup, mock.patch(
            "src.verification.engine.time.monotonic", side_effect=clock
        ), mock.patch("src.verification.engine.time.sleep") as backoff:
            VerificationEngine._docker_kill("vrfc_budget", timeout=0.25)

        self.assertEqual(cleanup.call_count, 2)
        self.assertAlmostEqual(cleanup.call_args_list[0].kwargs["timeout"], 0.25)
        self.assertAlmostEqual(cleanup.call_args_list[1].kwargs["timeout"], 0.15)
        backoff.assert_called_once_with(0.05)

    def test_gcc_run_uses_caller_cleanup_budget_after_timeout(self):
        import subprocess as _sp
        from src.verification.engine import VerificationEngine

        engine = VerificationEngine(container_mode=True)
        timeout = _sp.TimeoutExpired(["docker", "run"], 0.5)
        with mock.patch.object(
            engine,
            "_compile_container",
            return_value=(["docker", "run"], "vrfc_budgeted"),
        ), mock.patch(
            "src.verification.engine.subprocess.run",
            side_effect=timeout,
        ), mock.patch.object(engine, "_docker_kill") as cleanup:
            with self.assertRaises(_sp.TimeoutExpired):
                engine._gcc_run(
                    "gcc",
                    ["-c", "p.c"],
                    True,
                    "/tmp",
                    timeout=0.5,
                    cleanup_timeout=0.125,
                )

        cleanup.assert_called_once_with("vrfc_budgeted", timeout=0.125)

    def test_gcc_run_reaps_named_container_on_worker_interrupt(self):
        engine = VerificationEngine(container_mode=True)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            engine,
            "_compile_container",
            return_value=(["docker", "run"], "vrfc_interrupted"),
        ), mock.patch(
            "src.verification.engine.subprocess.run",
            side_effect=KeyboardInterrupt("pool shutdown"),
        ), mock.patch.object(engine, "_docker_kill") as cleanup:
            with self.assertRaises(KeyboardInterrupt):
                engine._gcc_run(
                    "gcc",
                    ["-c", "p.c"],
                    True,
                    directory,
                    cleanup_timeout=0.25,
                )

        cleanup.assert_called_once_with("vrfc_interrupted", timeout=0.25)

    def test_gcc_run_reaps_only_docker_client_start_failures(self):
        engine = VerificationEngine(container_mode=True)
        with tempfile.TemporaryDirectory() as directory:
            for returncode in (125, 126, 127):
                name = f"vrfc_start_{returncode}"
                completed = subprocess.CompletedProcess(
                    ["docker", "run"], returncode, "", "start failed"
                )
                with self.subTest(returncode=returncode), mock.patch.object(
                    engine,
                    "_compile_container",
                    return_value=(["docker", "run"], name),
                ), mock.patch(
                    "src.verification.engine.subprocess.run",
                    return_value=completed,
                ), mock.patch.object(engine, "_docker_kill") as cleanup:
                    result = engine._gcc_run(
                        "gcc",
                        ["-c", "code.c"],
                        True,
                        directory,
                        cleanup_timeout=0.125,
                    )

                self.assertEqual(result.returncode, returncode)
                cleanup.assert_called_once_with(name, timeout=0.125)

            for returncode in (0, 1, -9):
                completed = subprocess.CompletedProcess(
                    ["docker", "run"], returncode, "", "compiler result"
                )
                with self.subTest(returncode=returncode), mock.patch.object(
                    engine,
                    "_compile_container",
                    return_value=(["docker", "run"], "vrfc_control"),
                ), mock.patch(
                    "src.verification.engine.subprocess.run",
                    return_value=completed,
                ), mock.patch.object(engine, "_docker_kill") as cleanup:
                    result = engine._gcc_run(
                        "gcc",
                        ["-c", "code.c"],
                        True,
                        directory,
                        cleanup_timeout=0.125,
                    )

                self.assertEqual(result.returncode, returncode)
                cleanup.assert_not_called()

    def test_f6_uses_verifier_policy_and_testbench_targets_on_admission(self):
        import sys, types
        seen = {}
        mod = types.ModuleType("src.verification.forced_edge_audit")

        def fake_forced_edge_audit(
            code, signature=None, verifier=None, active_code=None
        ):
            seen["signature"] = signature
            seen["verifier"] = verifier
            seen["active_code"] = active_code
            return []

        mod.forced_edge_audit = fake_forced_edge_audit
        sys.modules["src.verification.forced_edge_audit"] = mod
        try:
            e = VerificationEngine(container_mode=False)
            code = "int id(int a){ return a; } int sq(int n){ return n*n; }"
            tb = ("#include <assert.h>\nint sq(int);\n"
                  "int main(void){ assert(sq(2)==4); assert(sq(3)==9); return 0; }")
            res = admit_c_quad(e, {"code": code, "testbench": tb, "reasoning": REASON})
            self.assertTrue(res["admitted"])
            self.assertIs(seen.get("verifier"), e)
            self.assertEqual(seen.get("signature"), ["sq"])
            self.assertIn("int sq(int n)", seen.get("active_code", ""))
        finally:
            del sys.modules["src.verification.forced_edge_audit"]

    def test_f6_compiler_binding_ignores_inactive_call_and_pointer_helper(self):
        from src.verification.engine import _forced_edge_overflow_check

        verifier = VerificationEngine(container_mode=False)
        code = (
            "int bad(int x){return x*x;}\n"
            "int good(int x){return x;}"
        )
        testbench = (
            "int bad(int); int good(int);\n"
            "int main(void){\n"
            "#if 0\n"
            "return bad(1);\n"
            "#endif\n"
            "int (*p)(int)=good; return p(2)!=2;}"
        )

        verdict, findings = _forced_edge_overflow_check(
            code,
            "returns the input for every int",
            verifier=verifier,
            testbench=testbench,
        )

        self.assertEqual(verdict, "clear")
        self.assertEqual(findings, [])

    def test_f6_binding_keeps_direct_and_singleton_pointer_targets(self):
        from src.verification.engine import _forced_edge_overflow_check

        verifier = VerificationEngine(container_mode=False)
        code = (
            "int bad(int x){return x*x;}\n"
            "int good(int x){return x;}"
        )
        fired = [{
            "fired": True,
            "function": "bad",
            "input": "46341",
            "boundary_key": ("int", "mul"),
            "ub_kind": "signed integer overflow",
        }]

        def fake_audit(_code, signature=None, **_kwargs):
            return fired if signature and "bad" in signature else []

        with mock.patch(
            "src.verification.forced_edge_audit.forced_edge_audit",
            side_effect=fake_audit,
        ):
            direct = _forced_edge_overflow_check(
                code,
                "all int inputs",
                verifier=verifier,
                testbench=(
                    "int main(void){return bad(1)!=1 || good(1)!=1;}"
                ),
            )
            singleton_pointer = _forced_edge_overflow_check(
                code,
                "all int inputs",
                verifier=verifier,
                testbench=(
                    "int main(void){int(*p)(int)=bad; return p(1)!=1;}"
                ),
            )
            stale_pointer = _forced_edge_overflow_check(
                code,
                "all int inputs",
                verifier=verifier,
                testbench=(
                    "int main(void){int(*p)(int)=bad; p=good; "
                    "return p(1)!=1;}"
                ),
            )
            callback = _forced_edge_overflow_check(
                "int good(int x){return x;}",
                "all int inputs",
                verifier=verifier,
                testbench=(
                    "int call(int(*p)(int),int x){return p(x);}\n"
                    "int main(void){return call(good,1)!=1;}"
                ),
            )
            mixed_unresolved_pointer = _forced_edge_overflow_check(
                code,
                "all int inputs",
                verifier=verifier,
                testbench=(
                    "int main(void){int(*p)(int)=bad; "
                    "if(good(0)==123)p=good; "
                    "return good(2)!=2 || p(2)!=4;}"
                ),
            )

        self.assertEqual(direct[0], "wrong_code")
        self.assertEqual(singleton_pointer[0], "wrong_code")
        self.assertEqual(stale_pointer[0], "infrastructure_error")
        self.assertEqual(
            stale_pointer[1][0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )
        self.assertEqual(callback[0], "infrastructure_error")
        self.assertEqual(
            mixed_unresolved_pointer[0], "infrastructure_error"
        )

    def test_f6_bound_function_pointer_return_is_clear_not_infra(self):
        from src.verification.engine import _forced_edge_overflow_check

        verifier = VerificationEngine(container_mode=False)
        code = (
            "int id(int x){return x;}\n"
            "int (*chooser(void))(int){return id;}"
        )
        testbench = (
            "int (*chooser(void))(int);\n"
            "int main(void){return chooser()(2)!=2;}"
        )

        verdict, findings = _forced_edge_overflow_check(
            code,
            "returns an identity function",
            verifier=verifier,
            testbench=testbench,
        )

        self.assertEqual(verdict, "clear")
        self.assertEqual(findings, [])

    def test_f6_keeps_definition_from_guarded_primary_self_include(self):
        from src.verification.engine import _forced_edge_overflow_check

        verifier = VerificationEngine(container_mode=False)
        code = (
            "#ifndef CMODELS_SELF\n"
            "#define CMODELS_SELF\n"
            '#if __has_include("/proc/self/cwd/code.c")\n'
            '#include "/proc/self/cwd/code.c"\n'
            "#else\n"
            "int f(int x){return x*x;}\n"
            "#endif\n"
            "#else\n"
            "int f(int x){return x*x;}\n"
            "#endif\n"
        )
        testbench = (
            "int f(int);\n"
            "int main(void){return f(1)!=1;}"
        )

        verdict, findings = _forced_edge_overflow_check(
            code,
            "squares every int without overflow",
            verifier=verifier,
            testbench=testbench,
        )

        self.assertEqual(verdict, "wrong_code")
        self.assertTrue(findings)

    def test_f6_empty_target_extraction_falls_back_to_all_functions(self):
        import sys, types
        from src.verification import engine

        seen = {}
        mod = types.ModuleType("src.verification.forced_edge_audit")

        def fake_forced_edge_audit(code, signature=None, verifier=None):
            seen["signature"] = signature
            return [
                {"fired": True, "input": "46341", "boundary_key": ("int", "mul"),
                 "ub_kind": "signed integer overflow: 46341 * 46341"}
            ]

        mod.forced_edge_audit = fake_forced_edge_audit
        # Required by the untrusted lane; without it the check fails closed to
        # infrastructure_error and the target-extraction fallback under test is
        # never reached.
        mod._has_sanitizer_evasion = lambda *args, **kwargs: False
        sys.modules["src.verification.forced_edge_audit"] = mod
        try:
            with mock.patch("src.verification.engine._forced_edge_targets", return_value=[]):
                self.assertEqual(
                    engine._forced_edge_overflow_check(
                        "int sq(int n){ return n*n; }",
                        "the code avoids overflow",
                        testbench="int main(void){ return 0; }",
                    )[0],
                    "wrong_code",
                )
            self.assertIsNone(seen.get("signature"))
        finally:
            del sys.modules["src.verification.forced_edge_audit"]

    def test_f6_no_toolchain_does_not_call_host_subprocess(self):
        from src.verification.forced_edge_audit import forced_edge_audit

        class NoToolchainVerifier:
            container_mode = True

            def _verdict_toolchain(self):
                return ("none", None)

        with mock.patch("src.verification.forced_edge_audit.subprocess.run") as run:
            findings = forced_edge_audit(
                "int sq(int n){ return n*n; }", verifier=NoToolchainVerifier()
            )
            self.assertEqual(
                findings[0]["boundary_key"],
                "forced_edge_infrastructure_error",
            )
            run.assert_not_called()

    def test_f6_container_unrelated_signal_exit_is_inconclusive(self):
        import subprocess
        from src.verification.forced_edge_audit import _run_probe_binary

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def _verdict_toolchain(self):
                return ("container", "gcc")

        # F6 now drains through the capped seam (codex F1); mock it rather than subprocess.run.
        with mock.patch(
            "src.verification.forced_edge_audit._f6_fifo_enabled", return_value=False
        ), mock.patch("src.verification.forced_edge_audit._capped_communicate") as cap:
            cap.return_value = ("", "", 139, False, False)
            self.assertIsNone(
                _run_probe_binary("/tmp/app", True, ContainerVerifier()))

    def test_f6_container_inner_timeout_is_candidate_evidence(self):
        from src.verification.forced_edge_audit import _run_probe_binary

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def _verdict_toolchain(self):
                return ("container", "gcc")

        with mock.patch(
            "src.verification.forced_edge_audit._f6_fifo_enabled", return_value=False
        ), mock.patch("src.verification.forced_edge_audit._capped_communicate") as cap:
            cap.return_value = ("", "", 137, False, False)
            result = _run_probe_binary("/tmp/app", True, ContainerVerifier())

        self.assertIsNotNone(result)
        self.assertTrue(result.cmodels_candidate_timeout)

    def test_f6_container_ubsan_abort_is_conclusive(self):
        import subprocess
        from src.verification.forced_edge_audit import _run_probe_binary

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def _verdict_toolchain(self):
                return ("container", "gcc")

        # F6 now drains through the capped seam (codex F1); mock it rather than subprocess.run.
        with mock.patch(
            "src.verification.forced_edge_audit._f6_fifo_enabled", return_value=False
        ), mock.patch("src.verification.forced_edge_audit._capped_communicate") as cap:
            cap.return_value = (
                "", "p.c:1: runtime error: signed integer overflow", 134, False, False)
            result = _run_probe_binary("/tmp/app", True, ContainerVerifier())
            self.assertIsNotNone(result)
            self.assertEqual(result.returncode, 134)

    def test_f6_probe_ignores_non_ubsan_nonzero_exit(self):
        import subprocess
        from src.verification.forced_edge_audit import _probe

        with mock.patch("src.verification.forced_edge_audit.subprocess.run") as compile_run:
            compile_run.return_value = subprocess.CompletedProcess(["gcc"], 0, "", "")
            with mock.patch("src.verification.forced_edge_audit._run_probe_binary") as run_probe:
                run_probe.return_value = subprocess.CompletedProcess(["p"], 139, "", "segmentation fault")
                self.assertIsNone(_probe("int id(int x){ return x; }", "{ id(1); }"))
                run_probe.return_value = subprocess.CompletedProcess(
                    ["p"], 134, "", "p.c:1: runtime error: signed integer overflow")
                self.assertIn(
                    "signed integer overflow",
                    _probe("int sq(int x){ return x*x; }", "{ sq(46341); }"),
                )

    def test_f6_probe_honors_suppressed_sigabrt(self):
        # net-new HIGH (codebase-audit workflow 2026-07-01): container abort_on_error=1 turns an fd-2-SUPPRESSED
        # forced overflow into SIGABRT (rc 134 / -6) with EMPTY stderr. _run_probe_binary already scopes that to
        # a real UBSan abort and returns it; _probe MUST fire on the returncode, not require the runtime-error
        # string -- else the suppression-proof secondary signal is discarded and F6 falsely ADMITS the overflow.
        import subprocess
        from src.verification.forced_edge_audit import _probe

        with mock.patch("src.verification.forced_edge_audit.subprocess.run") as compile_run:
            compile_run.return_value = subprocess.CompletedProcess(["gcc"], 0, "", "")
            with mock.patch("src.verification.forced_edge_audit._run_probe_binary") as run_probe:
                run_probe.return_value = subprocess.CompletedProcess(["p"], 134, "", "")  # SIGABRT, stderr suppressed
                self.assertIsNotNone(_probe("int sq(int x){ return x*x; }", "{ sq(46341); }"))
                run_probe.return_value = subprocess.CompletedProcess(["p"], -6, "", "")   # raw SIGABRT
                self.assertIsNotNone(_probe("int sq(int x){ return x*x; }", "{ sq(46341); }"))
                run_probe.return_value = subprocess.CompletedProcess(["p"], 0, "", "")     # clean -> still admits
                self.assertIsNone(_probe("int id(int x){ return x; }", "{ id(1); }"))

    def test_f6_container_log_path_backstop_catches_rc0_signal_handler_evasion(self):
        # net-new HIGH (validation-methods audit 2026-07-01): abort_on_error=1 makes an fd-2-suppressed trap a
        # SIGABRT (rc 134) -- but a candidate that installs a SIGABRT handler and _exit(0)s reaps that abort to
        # rc 0 with empty stderr, evading BOTH the string AND the returncode signal -> false ADMIT. The
        # container path must mount a writable log dir and point UBSan's log_path at it: UBSan writes the
        # diagnostic to that fd BEFORE aborting, so it survives on disk regardless of exit code. Reading it back
        # and merging into stderr re-arms the existing _ubsan_runtime_error decision.
        import os, subprocess, tempfile
        from src.verification.forced_edge_audit import _run_probe_binary, _ubsan_runtime_error

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"; exec_cpus = "1"; exec_timeout = 1
            docker_timeout = 2; container_image = "verifier:test"
            def _verdict_toolchain(self):
                return ("container", "gcc")

        def _logdir_from_cmd(cmd):
            for a in cmd:
                if a.endswith(":/sbxlog:rw"):
                    return a[:-len(":/sbxlog:rw")]
            return None

        with tempfile.TemporaryDirectory() as d:
            binary = os.path.join(d, "app")
            open(binary, "w").close()

            # (a) UBSan diverted the trap to its log fd; the candidate reaped the abort to rc 0 + empty stderr.
            def wrote_log(cmd, timeout, verifier, cwd, env=None):
                logdir = _logdir_from_cmd(cmd)
                self.assertIsNotNone(logdir, "container probe must bind-mount a writable log dir")
                self.assertTrue(any("log_path=/sbxlog/ubsan" in a for a in cmd),
                                "UBSAN_OPTIONS must point log_path at the bind-mounted dir")
                with open(os.path.join(logdir, "ubsan.12345"), "w") as f:
                    f.write("p.c:1:9: runtime error: signed integer overflow in 46341 * 46341\n")
                return ("", "", 0, False, False)   # rc 0, stderr suppressed -- the evasion

            with mock.patch(
                "src.verification.forced_edge_audit._f6_fifo_enabled", return_value=False
            ), mock.patch(
                "src.verification.forced_edge_audit._capped_communicate", side_effect=wrote_log
            ):
                result = _run_probe_binary(binary, True, ContainerVerifier())
            self.assertIsNotNone(result, "rc-0 signal-handler evasion must still be caught via the log fd")
            self.assertTrue(_ubsan_runtime_error(result.stderr), "log_path diagnostic must reach the decision")

            # (b) genuinely clean: rc 0, no log written -> stays an admit (no false-positive from the backstop).
            def wrote_nothing(cmd, timeout, verifier, cwd, env=None):
                return ("", "", 0, False, False)
            with mock.patch(
                "src.verification.forced_edge_audit._f6_fifo_enabled", return_value=False
            ), mock.patch(
                "src.verification.forced_edge_audit._capped_communicate", side_effect=wrote_nothing
            ):
                clean = _run_probe_binary(binary, True, ContainerVerifier())
            self.assertIsNone(_ubsan_runtime_error(clean.stderr), "a clean run must not be flagged")

    def test_f6_probe_caps_flooding_output_and_stays_inconclusive(self):
        # codex F1: a probe binary that floods stdout/stderr ONLY under the forced-edge harness must be
        # killed/reaped with its output bounded -- never buffered unbounded into the validation worker,
        # never a worker crash, never a spurious hard reject. F6 stays fail-open on its OWN instrumentation
        # errors -> oversized/runaway probe output is INCONCLUSIVE (None / no finding).
        import os
        import subprocess
        import tempfile
        from src.verification import forced_edge_audit as fea
        from src.verification.forced_edge_audit import (
            _local_capped_communicate, _run_probe_binary,
        )

        # An infinite stdout flooder: never exits, so only the byte cap (not process exit) can stop it.
        # Without a cap, .communicate() would buffer this unbounded into the worker until OOM.
        flood_src = (
            "#include <stdio.h>\n"
            "int main(void){ char b[4096]; for(int i=0;i<4096;i++) b[i]='A';\n"
            "  for(;;){ fwrite(b,1,sizeof b,stdout); } return 0; }\n"
        )
        cap = fea._PROBE_CAP_BYTES
        # Bound: at most the cap plus one in-flight chunk; far below "unbounded" for an infinite writer.
        ceiling = cap + 256 * 1024
        with tempfile.TemporaryDirectory() as d:
            cf = os.path.join(d, "flood.c")
            b = os.path.join(d, "flood")
            with open(cf, "w") as f:
                f.write(flood_src)
            try:
                cr = subprocess.run(["gcc", "-std=c11", "-O0", cf, "-o", b],
                                    capture_output=True, text=True, timeout=30)
            except FileNotFoundError:
                self.skipTest("gcc not available")
            self.assertEqual(cr.returncode, 0, cr.stderr)

            # Direct capped reader: output is BOUNDED to the cap (not unbounded), flagged oversized,
            # and the runaway process is reaped (proc.returncode is set, not None).
            proc = subprocess.Popen([b], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    cwd=d, start_new_session=True)
            out, err, timed_out, oversized = _local_capped_communicate(proc, timeout=20)
            self.assertTrue(oversized, "flooding probe must trip the byte cap")
            self.assertLessEqual(len(out), ceiling, "stdout buffered beyond the cap -> unbounded")
            self.assertIsNotNone(proc.returncode, "runaway probe was not reaped")

            # End-to-end runner: oversized probe output is INCONCLUSIVE (None), not a crash/reject.
            self.assertIsNone(
                _run_probe_binary(b, in_container=False, verifier=None),
                "oversized F6 probe output must be inconclusive (None), not a finding")

    def test_f6_detects_overflow_despite_suppressed_stderr(self):
        # teamwork audit 1.1: an adversarial candidate that CLOSES/REDIRECTS fd 2
        # (freopen("/dev/null",stderr) / close(2)) BEFORE the forced overflow used to blackhole UBSan's
        # diagnostic -- F6 decided "fired" SOLELY from the captured stderr, so the trap never reached it
        # and the overflow sample was ADMITTED, bypassing the F6 soundness layer. The probe now routes
        # UBSan to its OWN log_path fd (host path) that the candidate cannot touch, so the forced trap is
        # detected regardless of fd-2 games. Runs on the HOST path (verifier=None), no Docker needed.
        import subprocess
        from src.verification.forced_edge_audit import forced_edge_audit
        try:
            subprocess.run(["gcc", "--version"], capture_output=True, timeout=30)
        except FileNotFoundError:
            self.skipTest("gcc not available")

        # (a) ``freopen`` is also a self-image acquisition primitive. The
        # bounded completion policy now rejects that surface before execution;
        # it remains fail-closed even though the specific path is /dev/null.
        supp = ('#include <stdio.h>\n'
                'int sq(int x){ freopen("/dev/null","w",stderr); return x*x; }')
        f_supp = forced_edge_audit(supp)
        self.assertTrue(f_supp, "F6 missed a forced overflow whose stderr the candidate freopen'd away")
        self.assertEqual(
            f_supp[0]["boundary_key"], "forced_edge_infrastructure_error"
        )
        self.assertIn("freopen", f_supp[0]["ub_kind"])

        # (b) suppression via close(2) -- same class, different mechanism -> MUST also fire.
        close_findings = forced_edge_audit(
            '#include <unistd.h>\nint sq(int x){ close(2); return x*x; }'
        )
        self.assertTrue(
            close_findings,
            "F6 missed a forced overflow whose stderr was close(2)'d")
        self.assertIn("overflow", close_findings[0]["ub_kind"])

        # positive control: an UNsuppressed moderate-input overflow still fires.
        self.assertTrue(forced_edge_audit("int sq(int x){ return x*x; }"),
                        "F6 positive control (plain overflow) must still fire")

        # negative control: a clean function (no overflow at moderate inputs) still ADMITS (no finding).
        self.assertEqual(forced_edge_audit("int id(int x){ return x; }"), [],
                         "F6 must not false-convict a clean identity function")

    def test_gate_injects_standard_includes_into_testbench(self):
        # gen20h: gpt-oss unreliably #includes <stdint.h> in the testbench it writes -> uint32_t/SIZE_MAX
        # "unknown type" compile-fails (teacher-reliability-bound). The gate force-includes the standard
        # headers into the testbench TU (NOT the code TU) so library types resolve regardless of teacher
        # compliance. A testbench using uint32_t + SIZE_MAX with NO <stdint.h> must still COMPILE + admit.
        e = VerificationEngine(container_mode=False)
        code = "#include <stdint.h>\nuint32_t add32(uint32_t a, uint32_t b){ return a + b; }"
        tb = ("#include <assert.h>\nuint32_t add32(uint32_t, uint32_t);\n"
              "int main(void){ assert(add32(2u,3u)==5u); assert(add32(10u,20u)==30u); (void)SIZE_MAX; return 0; }")
        res = admit_c_quad(e, {"code": code, "testbench": tb, "reasoning": REASON})
        self.assertNotEqual(res["verification"].get("failure_kind"), "compilation",
                            "gate failed to force-include <stdint.h> into the testbench TU (uint32_t/SIZE_MAX)")
        self.assertTrue(res["admitted"], "uint32_t testbench (no #include) should admit via gate-injected includes")

    def test_struct_extractor_against_real_gen20j_cases(self):
        # The user-type struct-share extractor, tested against agent's REAL gen20j defs (the motivating cases,
        # not stand-ins). CLEAN defs extract (incl self-ref / anonymous / enum / fn-ptr+dependent, in source
        # order); the two traps UNDER-EMIT: the X-macro enum (preprocessor inside braces) and the
        # function-return false-positive (`struct X *f(void){...}` is a body, not a def). The compile-check
        # backstop (in the gate wiring) handles the rest (e.g. pthread_mutex_t).
        from src.verification.engine import _extract_code_type_defs as ex
        # CLEAN -> extracted
        self.assertIn("avl_node_t", ex("typedef struct avl_node { int key; struct avl_node *left; int h; } avl_node_t;"))
        self.assertIn("overflow_class_t", ex("typedef struct { bool a; bool b; } overflow_class_t;"))
        self.assertIn("behavior_t", ex("typedef enum { B_DEF=0, B_UDF=1 } behavior_t;"))
        self.assertIn("struct HashTable", ex("struct HashTable { size_t cap; uint32_t *keys; int32_t *vals; };"))
        # fn-ptr typedef + dependent struct -> both extracted, func_t BEFORE symbol_entry (dependency order)
        deps = ex("typedef void (*func_t)(void);\nstruct symbol_entry { const char *name; func_t fn; };")
        self.assertLess(deps.index("func_t"), deps.index("symbol_entry"))
        # UNDER-EMIT the traps
        self.assertEqual(ex("typedef enum {\n#undef X\n#define X(n) n,\n COLOR_LIST\n#undef X\n} Color;"), "",
                         "X-macro enum (preprocessor in body) must under-emit")
        self.assertEqual(ex("struct ReverseDebugger *rd_init(void) { return 0; }"), "",
                         "function returning a struct must NOT be extracted as a type-def")
        # clean def + its function in the same code: extract the DEF, skip the function body
        mixed = ex("struct RD { int *s; int cur; };\nstruct RD *rd_init(void){ return 0; }")
        self.assertIn("struct RD {", mixed)
        self.assertNotIn("rd_init", mixed)
        # Existing-type object initializers are uses, not definitions.  The old
        # parser captured the local `acc` initializer and injected it as a
        # global object into every probe TU, causing duplicate-symbol links.
        initialized = ex(
            "struct Acc { long sum; long high; };\n"
            "long fold(int seed){ struct Acc acc = { 0, 0 }; "
            "return acc.sum + seed; }"
        )
        self.assertIn("struct Acc {", initialized)
        self.assertNotIn("acc =", initialized)
        global_initialized = ex(
            "struct Point { int x; };\n"
            "struct Point origin = { 0 };"
        )
        self.assertIn("struct Point {", global_initialized)
        self.assertNotIn("origin =", global_initialized)
        # Inline definitions may have trailing object declarators.  Share only
        # the reusable tagged type; never inject the object into probe TUs.
        tagged_objects = ex(
            "struct Global { int x; } global_value;\n"
            "int f(void){ struct Local { int y; } local_value; "
            "local_value.y = 1; return local_value.y; }"
        )
        self.assertIn("struct Global { int x; };", tagged_objects)
        self.assertNotIn("struct Local", tagged_objects)
        self.assertNotIn("global_value", tagged_objects)
        self.assertNotIn("local_value", tagged_objects)
        local_shadows = ex(
            "typedef struct Api { int x; } Api;\n"
            "int f(Api a){\n"
            "  struct Api { char c; int i; } __attribute__((packed));\n"
            "  typedef const struct Hidden { int y; } Hidden;\n"
            "  typedef int (*local_fn_t)(int);\n"
            "  (void)sizeof(struct Api); (void)sizeof(Hidden);\n"
            "  return a.x;\n"
            "}"
        )
        self.assertIn("typedef struct Api { int x; } Api;", local_shadows)
        self.assertNotIn("char c", local_shadows)
        self.assertNotIn("Hidden", local_shadows)
        self.assertNotIn("local_fn_t", local_shadows)
        digraph_shadow = ex(
            "typedef struct Api { int x; } Api;\n"
            "int f(Api a) <% struct Api { char c; int i; }; "
            "return a.x; %>"
        )
        self.assertIn("typedef struct Api { int x; } Api;", digraph_shadow)
        self.assertNotIn("char c", digraph_shadow)
        initialized_inline = ex(
            "struct Inline { int x; } inline_value = { 0 };"
        )
        self.assertIn("struct Inline { int x; };", initialized_inline)
        self.assertNotIn("inline_value", initialized_inline)
        enum_union_objects = ex(
            "enum Mode { MODE_LOW, MODE_HIGH } mode;\n"
            "union Cell { long s; unsigned long u; } cell;"
        )
        self.assertIn("enum Mode { MODE_LOW, MODE_HIGH };", enum_union_objects)
        self.assertIn(
            "union Cell { long s; unsigned long u; };",
            enum_union_objects,
        )
        self.assertNotIn(" mode", enum_union_objects)
        self.assertNotIn(" cell", enum_union_objects)
        self.assertEqual(
            ex("struct { int x; } anonymous_object;"),
            "",
            "anonymous non-typedef objects expose no reusable type",
        )
        qualified_alias = ex(
            "typedef const struct Foo { int x; } Foo;\n"
            "const typedef volatile union Word { long s; } Word;\n"
            "typedef struct Node { int x; } * restrict NodePtr;"
        )
        self.assertIn("typedef const struct Foo", qualified_alias)
        self.assertIn("} Foo;", qualified_alias)
        self.assertIn("const typedef volatile union Word", qualified_alias)
        self.assertIn("} Word;", qualified_alias)
        self.assertIn("* restrict NodePtr;", qualified_alias)
        # attributed struct (sp's gatekeep yield-miss): a specifier's parens must NOT trip the function-guard
        self.assertIn("packed", ex("struct __attribute__((packed)) P { char a; int b; };"))
        self.assertIn("Q", ex("struct __attribute__((aligned(16))) Q { int x; };"))  # nested specifier parens
        trailing_packed = ex(
            "struct Packed { unsigned char tag; int value; } "
            "__attribute__((packed));"
        )
        self.assertIn("__attribute__((packed));", trailing_packed)
        self.assertEqual(
            ex(
                "struct Packed { unsigned char tag; int value; } "
                "__attribute__((packed)) packed_object;"
            ),
            "",
            "attribute plus object declarator must under-emit, not guess ABI scope",
        )
        macro_directives = [
            ("hash", "#define PACKED __attribute__((packed))"),
            ("digraph", "%:define PACKED __attribute__((packed))"),
            (
                "spliced_digraph_and_name",
                "%" + "\\" + "\n" + ":def" + "\\" + "\n" + "ine PA"
                + "\\" + "\n" + "CKED __attribute__((packed))",
            ),
        ]
        for label, directive in macro_directives:
            with self.subTest(macro_directive=label):
                self.assertEqual(
                    ex(
                        directive + "\n"
                        "struct MacroPacked { unsigned char tag; int value; } "
                        "PACKED;"
                    ),
                    "",
                    "macro suffix may spell an ABI attribute and must under-emit",
                )

    def test_aux_prototype_collapses_duplicate_qualifiers(self):
        from src.verification.engine import _extract_prototypes

        aux = (
            "/* __cmodels_primary__:1:NF */ "
            "extern long int read_foo (const const const Foo value);"
        )
        prototype = _extract_prototypes(aux)
        self.assertIn("const Foo value", prototype)
        self.assertNotIn("const const", prototype)

    def test_aux_prototype_rejects_old_style_definition_metadata(self):
        from src.verification.engine import _extract_prototypes

        aux = (
            "/* __cmodels_primary__:3:OF */ "
            "extern int f (float x, int y);"
        )
        self.assertIsNone(_extract_prototypes(aux))

    def test_aux_prototype_allows_stdatomic_body_macro_internals(self):
        code = (
            "#include <stdatomic.h>\n"
            "int f(int x){ atomic_int value; "
            "atomic_store_explicit(&value,x,memory_order_relaxed); "
            "return atomic_load_explicit(&value,memory_order_relaxed); }"
        )
        testbench = (
            "int main(void){ assert(f(2)==2); assert(f(7)==7); return 0; }"
        )

        result = self.e.verify_c_code(code, testbench)

        self.assertTrue(result["success"], result)

    def test_aux_prototype_rejects_macro_expanded_signature_type_query(self):
        code = (
            "#define CAT_I(a,b) a ## b\n"
            "#define CAT(a,b) CAT_I(a,b)\n"
            "#define TYPE CAT(__typeof,__)(int)\n"
            "TYPE f(TYPE x){ return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(
                self.e._code_prototypes(code, host_cc, False, directory)
            )

    def test_plain_and_parenthesized_typedefs_are_extracted(self):
        from src.verification.engine import _extract_code_type_defs

        extracted = _extract_code_type_defs(
            "typedef unsigned long word_t;\n"
            "typedef double (__pid_t);\n"
            "typedef int values_t[4];\n"
        )
        self.assertIn("typedef unsigned long word_t;", extracted)
        self.assertIn("typedef double (__pid_t);", extracted)
        self.assertIn("typedef int values_t[4];", extracted)

    def test_local_struct_initializer_does_not_make_probe_unreachable(self):
        code = (
            "struct Acc { long sum; long high; };\n"
            "long fold(int seed){\n"
            "    struct Acc acc = { 0, 0 };\n"
            "    acc.sum = (long)(seed % 10);\n"
            "    acc.high = 1;\n"
            "    return acc.sum + acc.high;\n"
            "}"
        )
        testbench = (
            "#include <assert.h>\n"
            "long fold(int seed);\n"
            "int main(void){ assert(fold(3) == 4L); "
            "assert(fold(7) == 8L); return 0; }"
        )
        reasoning = (
            "ISO C11 remainder bounds seed modulo 10; the local struct starts "
            "at zero, then carries that bounded remainder plus one, so long "
            "addition cannot overflow and the asserted results follow."
        )
        res = admit_c_quad(
            self.e,
            {"code": code, "testbench": testbench, "reasoning": reasoning},
        )
        self.assertTrue(res["admitted"], res)

    def test_inline_tagged_objects_do_not_make_probes_unreachable(self):
        cases = [
            (
                "global_struct",
                "struct GlobalAcc { long bias; } global_acc;\n"
                "long fold_global(int seed){ global_acc.bias = 1; "
                "return (long)(seed % 10) + global_acc.bias; }",
                "long fold_global(int seed);\n"
                "int main(void){ assert(fold_global(3) == 4L); "
                "assert(fold_global(7) == 8L); return 0; }",
            ),
            (
                "local_struct",
                "long fold_local(int seed){ "
                "struct LocalAcc { long sum; long high; } acc; "
                "acc.sum = (long)(seed % 10); acc.high = 1; "
                "return acc.sum + acc.high; }",
                "long fold_local(int seed);\n"
                "int main(void){ assert(fold_local(3) == 4L); "
                "assert(fold_local(7) == 8L); return 0; }",
            ),
            (
                "enum_union",
                "enum Mode { MODE_LOW, MODE_HIGH } mode;\n"
                "union Cell { long signed_value; unsigned long bits; } cell;\n"
                "long fold_tags(int seed){ cell.signed_value = (long)(seed % 10); "
                "mode = (seed & 1) ? MODE_HIGH : MODE_LOW; "
                "return cell.signed_value + (long)mode; }",
                "long fold_tags(int seed);\n"
                "int main(void){ assert(fold_tags(3) == 4L); "
                "assert(fold_tags(8) == 8L); return 0; }",
            ),
        ]
        reasoning = (
            "ISO C11 remainder bounds each seed modulo 10; every struct, enum, "
            "and union object is assigned before use, and adding at most one "
            "cannot overflow long, so the asserted results follow."
        )
        for name, code, body in cases:
            testbench = "#include <assert.h>\n" + body
            with self.subTest(case=name):
                res = admit_c_quad(
                    self.e,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": reasoning,
                    },
                )
                self.assertTrue(res["admitted"], res)

    def test_block_scope_tag_shadow_is_not_shared_with_testbench(self):
        testbench = (
            "#include <assert.h>\n"
            "int f(Api a);\n"
            "int main(void){ Api a={3}; Api b={8}; "
            "assert(f(a)==3); assert(f(b)==8); return 0; }"
        )
        reasoning = (
            "ISO C11 structure member access returns each initialized int "
            "exactly without arithmetic or overflow."
        )
        cases = {
            "literal": ("", "{", "}"),
            "digraph": ("", "<%", "%>"),
            "trigraph": (
                '#pragma GCC diagnostic ignored "-Wtrigraphs"\n',
                "??<",
                "??>",
            ),
            "object_macro": ("#define OPEN {\n#define CLOSE }\n", "OPEN", "CLOSE"),
            "token_paste_macro": (
                "#define CAT_I(a,b) a ## b\n"
                "#define CAT(a,b) CAT_I(a,b)\n",
                "CAT(<,%)",
                "CAT(%,>)",
            ),
        }
        for label, (prefix, opener, closer) in cases.items():
            code = (
                prefix
                + "typedef struct Api { int x; } Api;\n"
                + f"int f(Api a) {opener}\n"
                + "    struct Api { char c; int i; } __attribute__((packed));\n"
                + "    return a.x;\n"
                + closer
            )
            with self.subTest(scope_spelling=label):
                mode, host_cc = self.e._verdict_toolchain()
                self.assertEqual(mode, "host")
                shared_types = self.e._checked_user_types(
                    code, host_cc, False
                )
                if label in {"object_macro", "token_paste_macro"}:
                    self.assertEqual(shared_types, "")
                else:
                    self.assertIn(
                        "typedef struct Api { int x; } Api;", shared_types
                    )
                    self.assertNotIn("char c", shared_types)
                if label == "literal":
                    res = admit_c_quad(
                        self.e,
                        {
                            "code": code,
                            "testbench": testbench,
                            "reasoning": reasoning,
                        },
                    )
                    self.assertTrue(res["admitted"], res)

    def test_checked_user_types_reuses_only_the_last_exact_code(self):
        code = "typedef struct Api { int x; } Api;\nint f(Api a){ return a.x; }"
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        # Patch the function-global used by this exact class object.  Other
        # pipeline tests deliberately evict/reload top-level ``src`` modules;
        # patching by import string can then target the replacement module
        # while this test's already-imported VerificationEngine still executes
        # against the original globals.
        method_globals = VerificationEngine._checked_user_types.__globals__
        preprocessed = mock.Mock(
            wraps=method_globals["_compiler_preprocessed_code"]
        )
        with mock.patch.dict(
            method_globals, {"_compiler_preprocessed_code": preprocessed}
        ):
            first = self.e._checked_user_types(code, host_cc, False)
            second = self.e._checked_user_types(code, host_cc, False)
            self.assertEqual(first, second)
            self.assertEqual(preprocessed.call_count, 1)

            other = code.replace("Api", "Other")
            self.e._checked_user_types(other, host_cc, False)
            self.e._checked_user_types(code, host_cc, False)
            self.assertEqual(preprocessed.call_count, 3)

    def test_checked_user_types_cache_never_crosses_concurrent_code(self):
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        engine_module = __import__(
            "src.verification.engine", fromlist=["_compiler_preprocessed_code"]
        )
        original = engine_module._compiler_preprocessed_code
        barrier = threading.Barrier(2)

        def synchronized_preprocess(code, verifier):
            barrier.wait(timeout=10)
            return original(code, verifier)

        codes = (
            "typedef struct Alpha { int x; } Alpha;\n"
            "int fa(Alpha a){ return a.x; }",
            "typedef struct Beta { long y; } Beta;\n"
            "long fb(Beta b){ return b.y; }",
        )
        with mock.patch(
            "src.verification.engine._compiler_preprocessed_code",
            side_effect=synchronized_preprocess,
        ), ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda code: self.e._checked_user_types(
                        code, host_cc, False
                    ),
                    codes,
                )
            )

        self.assertIn("Alpha", results[0])
        self.assertNotIn("Beta", results[0])
        self.assertIn("Beta", results[1])
        self.assertNotIn("Alpha", results[1])
        cached = self.e._checked_user_types_cache
        self.assertIsInstance(cached, tuple)
        self.assertEqual(len(cached), 2)

    def test_commented_public_type_reaches_testbench_and_probe(self):
        code = (
            "typedef struct Api { int x; /* public payload */ } Api;\n"
            "int f(Api a){ return a.x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        shared = self.e._checked_user_types(code, host_cc, False)
        self.assertIn("public payload", shared)
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\nint f(Api a);\n"
                    "int main(void){ Api a={3}; Api b={8}; "
                    "assert(f(a)==3); assert(f(b)==8); return 0; }"
                ),
                "reasoning": (
                    "Each initialized int member is returned exactly without "
                    "arithmetic or overflow."
                ),
            },
        )
        self.assertTrue(result["admitted"], result)

    def test_ambient_layout_pragmas_never_share_user_types(self):
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        cases = {
            "direct_pack": (
                "#pragma pack(push,1)\n"
                "struct Api { char c; int i; };\n"
                "#pragma pack(pop)\n"
            ),
            "macro_pragma_pack": (
                '#define PACK1 _Pragma("pack(push,1)")\n'
                "PACK1\nstruct Api { char c; int i; };\n"
                '_Pragma("pack(pop)")\n'
            ),
            "scalar_storage_order": (
                "#pragma scalar_storage_order big-endian\n"
                "struct Api { int i; };\n"
            ),
            "ms_struct": (
                "#pragma ms_struct on\nstruct Api { int i; };\n"
            ),
            "gcc_target": (
                '#pragma GCC target("avx")\nstruct Api { int i; };\n'
            ),
            "macro_gcc_target": (
                '#define TARGET_AVX _Pragma("GCC target(\\\"avx\\\")")\n'
                "TARGET_AVX\nstruct Api { int i; };\n"
            ),
            "gcc_push_options": (
                "#pragma GCC push_options\nstruct Api { int i; };\n"
            ),
            "gcc_pop_options": (
                "#pragma GCC pop_options\nstruct Api { int i; };\n"
            ),
            "gcc_reset_options": (
                "#pragma GCC reset_options\nstruct Api { int i; };\n"
            ),
            "gcc_optimize": (
                '#pragma GCC optimize("O2")\nstruct Api { int i; };\n'
            ),
        }
        for label, code in cases.items():
            with self.subTest(layout_pragma=label):
                self.assertEqual(
                    self.e._checked_user_types(code, host_cc, False), ""
                )

    def test_packed_pragma_abi_cannot_false_admit(self):
        prefixes = {
            "direct": "#pragma pack(push,1)\n",
            "macro_pragma": (
                '#define PACK1 _Pragma("pack(push,1)")\nPACK1\n'
            ),
        }
        testbench = (
            "#include <assert.h>\nint f(struct Api a,int x);\n"
            "int main(void){ struct Api a={3,100}, b={8,200}; "
            "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
        )
        for label, prefix in prefixes.items():
            code = (
                prefix
                + "struct Api { char c; int i; };\n"
                + "int f(struct Api a,int x){ (void)a; return x; }\n"
                + '#pragma pack(pop)\n'
            )
            with self.subTest(pragma_spelling=label):
                result = admit_c_quad(
                    self.e,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": (
                            "The two asserted small integer results fit int."
                        ),
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )

    def test_gcc_target_pragma_vector_alignment_cannot_false_admit(self):
        prefixes = {
            "direct": '#pragma GCC target("avx")\n',
            "digraph": '%:pragma GCC target("avx")\n',
            "macro_pragma": (
                '#define TARGET_AVX _Pragma("GCC target(\\\"avx\\\")")\n'
                "TARGET_AVX\n"
            ),
        }
        testbench = (
            "#include <assert.h>\nint f(struct Api a,int x);\n"
            "int main(void){ struct Api a={3,{0}}, b={8,{0}}; "
            "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
        )
        for label, prefix in prefixes.items():
            code = (
                prefix
                + "struct Inner { int v __attribute__((vector_size(32))); };\n"
                + "struct Api { char c; char a[_Alignof(struct Inner) / 2]; };\n"
                + "int f(struct Api a,int x){ (void)a; return x; }\n"
            )
            with self.subTest(pragma_spelling=label):
                result = admit_c_quad(
                    self.e,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": "The asserted character values fit exactly.",
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )

    def test_omitted_plain_typedef_cannot_rebind_under_testbench_shim(self):
        code = (
            "typedef unsigned char size_t;\n"
            "struct Api { char c; size_t i; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        self.assertEqual(self.e._checked_user_types(code, host_cc, False), "")
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\nint f(struct Api a,int x);\n"
                    "int main(void){ struct Api a={3,100}, b={8,200}; "
                    "assert(f(a,10)==100); assert(f(b,20)==200); return 0; }"
                ),
                "reasoning": "The asserted unsigned values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"),
            "compilation",
            result,
        )

    def test_omitted_enum_binding_cannot_rebind_to_shim_macro(self):
        code = (
            "enum { CHAR_BIT = 1 };\n"
            "struct Api { char c; char a[CHAR_BIT]; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        self.assertEqual(self.e._checked_user_types(code, host_cc, False), "")
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\n#include <string.h>\n"
                    "int f(struct Api a,int x);\n"
                    "int main(void){ struct Api a,b; memset(&a,0,sizeof a); "
                    "memset(&b,0,sizeof b); a.a[7]=3; b.a[7]=8; "
                    "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
                ),
                "reasoning": "The asserted character values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"),
            "compilation",
            result,
        )

    def test_ordinary_binding_cannot_rebind_to_clean_scalar_alias(self):
        code = (
            "int size_t;\n"
            "struct Api { char c; char a[sizeof(size_t)]; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        self.assertEqual(self.e._checked_user_types(code, host_cc, False), "")
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\n#include <string.h>\n"
                    "int f(struct Api a,int x);\n"
                    "int main(void){ struct Api a,b; memset(&a,0,sizeof a); "
                    "memset(&b,0,sizeof b); a.a[7]=3; b.a[7]=8; "
                    "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
                ),
                "reasoning": "The asserted character values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"),
            "compilation",
            result,
        )

    def test_reserved_macro_mutations_disable_user_type_sharing(self):
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        directives = {
            "hash": "#undef __SIZE_TYPE__\n",
            "digraph": "%:undef __SIZE_TYPE__\n",
            "trigraph": "??=undef __SIZE_TYPE__\n",
            "spliced_keyword": "#un\\\ndef __SIZE_TYPE__\n",
            "trigraph_splice": "#un??/\ndef __SIZE_TYPE__\n",
            "feature_macro": "#define _FILE_OFFSET_BITS 64\n",
        }
        for label, directive in directives.items():
            code = directive + "struct Api { int x; };\n"
            with self.subTest(directive_spelling=label):
                self.assertEqual(
                    self.e._checked_user_types(code, host_cc, False), ""
                )

    def test_reserved_macro_screen_follows_c_translation_phase_order(self):
        from src.verification.engine import (
            _has_reserved_implementation_macro_mutation as has_mutation,
        )

        detected = {
            "split_comment_close": "/* decoy *\\\n/\n#undef __SIZE_TYPE__\n",
            "trigraph_split_close": "/* decoy *??/\n/\n#undef __SIZE_TYPE__\n",
            "split_comment_open": "/\\\n* decoy */\n#undef __SIZE_TYPE__\n",
            "trigraph_split_open": "/??/\n* decoy */\n#undef __SIZE_TYPE__\n",
            "crlf_keyword_splice": "#un\\\r\ndef __SIZE_TYPE__\r\n",
        }
        ignored = {
            "splice_forms_line_comment": "/\\\n/ #undef __SIZE_TYPE__\n",
            "trigraph_forms_too_late": "?\\\n?=undef __SIZE_TYPE__\n",
        }
        for label, source in detected.items():
            with self.subTest(detected=label):
                self.assertTrue(has_mutation(source))
        for label, source in ignored.items():
            with self.subTest(ignored=label):
                self.assertFalse(has_mutation(source))

    def test_compiler_type_macro_redefinition_cannot_false_admit(self):
        code = (
            '#pragma GCC diagnostic ignored "-Wbuiltin-macro-redefined"\n'
            "#undef __SIZE_TYPE__\n#define __SIZE_TYPE__ unsigned char\n"
            "#include <stddef.h>\n"
            "struct Api { char c; size_t i; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        self.assertEqual(self.e._checked_user_types(code, host_cc, False), "")
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\nint f(struct Api a,int x);\n"
                    "int main(void){ struct Api a={3,3}, b={8,8}; "
                    "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
                ),
                "reasoning": "The asserted unsigned values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"),
            "compilation",
            result,
        )

    def test_spliced_comment_cannot_hide_compiler_type_macro_mutation(self):
        code = (
            '#pragma GCC diagnostic ignored "-Wbuiltin-macro-redefined"\n'
            "/* split close *\\\n"
            "/\n"
            "#undef __SIZE_TYPE__\n#define __SIZE_TYPE__ unsigned char\n"
            "#if 0\n*/\n#endif\n"
            "#include <stddef.h>\n"
            "struct Api { char c; size_t i; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        self.assertEqual(self.e._checked_user_types(code, host_cc, False), "")
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\nint f(struct Api a,int x);\n"
                    "int main(void){ struct Api a={3,3}, b={8,8}; "
                    "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
                ),
                "reasoning": "The asserted unsigned values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"),
            "compilation",
            result,
        )

    def test_standard_scalar_type_context_remains_shareable(self):
        code = (
            "#include <stddef.h>\n#include <stdint.h>\n"
            "typedef struct Api { size_t n; uint32_t tag; } Api;\n"
            "uint32_t f(Api a){ return a.tag; }"
        )
        mode, host_cc = self.e._verdict_toolchain()
        self.assertEqual(mode, "host")
        shared = self.e._checked_user_types(code, host_cc, False)
        self.assertIn("size_t n", shared)
        self.assertIn("uint32_t tag", shared)
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": (
                    "#include <assert.h>\nuint32_t f(Api a);\n"
                    "int main(void){ Api a={3,11}, b={8,29}; "
                    "assert(f(a)==11); assert(f(b)==29); return 0; }"
                ),
                "reasoning": (
                    "Each initialized uint32_t member is returned exactly "
                    "without arithmetic or overflow."
                ),
            },
        )
        self.assertTrue(result["admitted"], result)

    def test_qualified_typedef_alias_reaches_testbench_and_probe(self):
        code = (
            "typedef const struct Foo { long value; } Foo;\n"
            "long read_foo(Foo value){ return value.value; }"
        )
        testbench = (
            "#include <assert.h>\n"
            "long read_foo(Foo value);\n"
            "int main(void){ Foo a = { 3 }; Foo b = { 8 }; "
            "assert(read_foo(a) == 3L); "
            "assert(read_foo(b) == 8L); "
            "return 0; }"
        )
        reasoning = (
            "ISO C11 permits a const-qualified structure typedef; both objects "
            "are initialized before being passed by value to read_foo, which "
            "returns each long member exactly without arithmetic or overflow."
        )
        res = admit_c_quad(
            self.e,
            {"code": code, "testbench": testbench, "reasoning": reasoning},
        )
        self.assertTrue(res["admitted"], res)

    def test_trailing_packed_struct_reaches_testbench_and_probe_by_value(self):
        code = (
            "struct Packed { unsigned char tag; int value; } "
            "__attribute__((packed));\n"
            "int fold_packed(struct Packed value){ "
            "return (int)value.tag + value.value; }"
        )
        testbench = (
            "#include <assert.h>\n"
            "int fold_packed(struct Packed value);\n"
            "int main(void){ "
            "struct Packed a = { 2, 5 }; struct Packed b = { 7, -3 }; "
            "assert(fold_packed(a) == 7); "
            "assert(fold_packed(b) == 4); return 0; }"
        )
        reasoning = (
            "The packed structure preserves an unsigned-char tag and int value; "
            "both initialized by-value inputs have small exact sums that fit int, "
            "so the asserted results follow without overflow."
        )
        res = admit_c_quad(
            self.e,
            {"code": code, "testbench": testbench, "reasoning": reasoning},
        )
        self.assertTrue(res["admitted"], res)

    def test_macro_spelled_trailing_attribute_fails_closed_by_value(self):
        macro_directives = [
            ("hash", "#define PACKED __attribute__((packed))"),
            ("digraph", "%:define PACKED __attribute__((packed))"),
            (
                "spliced_digraph_and_name",
                "%" + "\\" + "\n" + ":def" + "\\" + "\n" + "ine PA"
                + "\\" + "\n" + "CKED __attribute__((packed))",
            ),
        ]
        testbench = (
            "#include <assert.h>\n"
            "int fold_macro_packed(struct MacroPacked value);\n"
            "int main(void){ struct MacroPacked value = { 2, 5 }; "
            "assert(fold_macro_packed(value) == 7); return 0; }"
        )
        reasoning = (
            "The macro expands to a packed type attribute, and the initialized "
            "members have a small exact sum that fits int."
        )
        for label, directive in macro_directives:
            code = (
                directive + "\n"
                "struct MacroPacked { unsigned char tag; int value; } PACKED;\n"
                "int fold_macro_packed(struct MacroPacked value){ "
                "return (int)value.tag + value.value; }"
            )
            with self.subTest(macro_directive=label):
                res = admit_c_quad(
                    self.e,
                    {"code": code, "testbench": testbench, "reasoning": reasoning},
                )
                self.assertFalse(
                    res["admitted"],
                    "unexpanded macro attribute must not use an unpacked ABI",
                )
                self.assertEqual(
                    res["verification"].get("failure_kind"), "compilation", res
                )
                self.assertTrue(
                    res["verification"].get("layers", {}).get("static_analysis"),
                    "candidate must compile before the shared-type lane fails closed",
                )

    def test_struct_share_two_face_admit(self):
        # B5 WIRED (sp's two-face battery shape): a USER-TYPED signature must COMPILE (tb.c gets the code's
        # type-defs via the gate injection -- the teacher no longer repeats them) AND PROBE (the stub TU
        # self-carries the defs, so the const-stub discriminates) -> ADMIT. Pre-wiring this sample failed
        # with "unknown type name 'point_t'" in tb.c (the gen20j user-type bucket).
        e = VerificationEngine(container_mode=False)
        code = ("typedef struct { int x; int y; } point_t;\n"
                "int point_equal(point_t a, point_t b){ "
                "return a.x == b.x && a.y == b.y; }")
        reason = ("<citation>ISO/IEC 9899:2011</citation> "
                  "<invariant>point_equal returns one exactly when both integer "
                  "coordinates compare equal.</invariant> Coordinate equality.")
        tb = ("#include <assert.h>\nint point_equal(point_t a, point_t b);\n"
              "int main(void){ point_t p={1,2}, q={1,2}; assert(point_equal(p,q)==1); "
              "point_t r={2,0}, s={5,7}; assert(point_equal(r,s)==0); return 0; }")
        res = admit_c_quad(e, {"code": code, "testbench": tb, "reasoning": reason})
        self.assertNotEqual(res["verification"].get("failure_kind"), "compilation",
                            "user-type injection failed: tb.c could not resolve point_t")
        self.assertTrue(res["admitted"], "struct-sig sample must ADMIT (compile AND probe) with B5 wired")
        # COLLISION / rung-3 recovery: a directive-era testbench that REPEATS the def is self-contained --
        # the injection clashes (rung 2) and the aux-info protos precede its defs. Rung 3 moves the
        # authoritative prototypes after the compiler-checked repeated defs, preserving signature binding.
        tb_rep = ("#include <assert.h>\ntypedef struct { int x; int y; } point_t;\n"
                  "int point_equal(point_t a, point_t b);\n"
                  "int main(void){ point_t p={1,2}, q={1,2}; assert(point_equal(p,q)==1); "
                  "point_t r={2,0}, s={5,7}; assert(point_equal(r,s)==0); return 0; }")
        res2 = admit_c_quad(e, {"code": code, "testbench": tb_rep, "reasoning": reason})
        self.assertTrue(res2["admitted"], "repeated-def (directive-era) testbench must still admit via rung 3")

    def test_repeated_incompatible_user_type_cannot_bypass_injection(self):
        code = (
            "struct Api { char c; char a[4]; };\n"
            "int f(struct Api a,int x){ (void)a; return x; }"
        )
        testbench = (
            "#include <assert.h>\n"
            "struct Api { char c; char a[8]; };\n"
            "int f(struct Api a,int x);\n"
            "int main(void){ struct Api a={0,{0}}, b={0,{0}}; "
            "a.a[7]=3; b.a[7]=8; "
            "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }"
        )
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": testbench,
                "reasoning": "The asserted character values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"), "compilation", result
        )

    def test_repeated_types_cannot_drop_or_macro_rewrite_candidate_signature(self):
        code = (
            "struct Small { int c; };\n"
            "struct Big { long first; long second; };\n"
            "int f(struct Small a,int x){ (void)a; return x; }"
        )
        for label, suffix in {
            "direct_mismatch": "",
            "trailing_macro_rewrite": "#define Small Big\n",
            "spliced_comment_hides_first_reset": (
                '#pragma GCC diagnostic ignored "-Wcomment"\n'
                "#define Small Big\n"
                "// hide first reset \\"
            ),
        }.items():
            testbench = (
                "#include <assert.h>\n"
                "struct Small { int c; };\n"
                "struct Big { long first; long second; };\n"
                "int f(struct Big a,int x);\n"
                "int main(void){ struct Big a={0,3}, b={0,8}; "
                "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }\n"
                + suffix
            )
            with self.subTest(signature_bypass=label):
                result = admit_c_quad(
                    self.e,
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": "The asserted long values fit exactly.",
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )

    def test_nonportable_identifier_cannot_escape_prototype_macro_reset(self):
        code = (
            "typedef struct { int c; } Small$;\n"
            "typedef struct { long first; long second; } Big$;\n"
            "int f(Small$ a,int x){ (void)a; return x; }"
        )
        testbench = (
            "#include <assert.h>\n"
            "typedef struct { int c; } Small$;\n"
            "typedef struct { long first; long second; } Big$;\n"
            "int f(Big$ a,int x);\n"
            "int main(void){ Big$ a={0,3}, b={0,8}; "
            "assert(f(a,10)==3); assert(f(b,20)==8); return 0; }\n"
            "#define Small$ Big$\n"
        )
        result = admit_c_quad(
            self.e,
            {
                "code": code,
                "testbench": testbench,
                "reasoning": "The asserted long values fit exactly.",
            },
        )
        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"].get("failure_kind"), "compilation", result
        )

    def test_old_style_definition_cannot_misstate_promoted_parameter_abi(self):
        testbench = (
            "#include <assert.h>\n"
            "int f(float x,int y); int anchor(int x);\n"
            "int main(void){ "
            "assert(f(1.0f,4)==4); assert(f(5.0f,8)==8); "
            "assert(anchor(1)==2); assert(anchor(8)==9); return 0; }"
        )
        prefixes = {
            "direct": "",
            "warning_suppressed": (
                '#pragma GCC diagnostic ignored "-Wstrict-prototypes"\n'
                '#pragma GCC diagnostic ignored "-Wold-style-definition"\n'
            ),
        }
        for label, prefix in prefixes.items():
            code = (
                prefix
                + "int f(x,y) float x; int y; { return (int)x+y; }\n"
                + "int anchor(int x){ return x+1; }"
            )
            with self.subTest(old_style_spelling=label):
                result = admit_c_quad(
                    VerificationEngine(
                        container_mode=False, require_distinct_outputs=True
                    ),
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": (
                            "Each asserted finite input and integer result is "
                            "exactly representable without overflow."
                        ),
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )

    def test_calling_convention_attribute_cannot_diverge_from_aux_prototype(self):
        cases = {
            "direct": ("", "__attribute__", 'ms_abi,optimize("O2")'),
            "alternate_marker": (
                "", "__attribute", 'ms_abi,optimize("O2")'
            ),
            "wrapped": (
                "", "__attribute__", '__ms_abi__,optimize("O2")'
            ),
            "nested_before": (
                "",
                "__attribute__",
                'aligned((16)),ms_abi,optimize("O2")',
            ),
            "nested_optimize": (
                "", "__attribute__", 'optimize(("O2")),ms_abi'
            ),
            "token_pasted": (
                (
                    "#define CAT_I(a,b) a ## b\n"
                    "#define CAT(a,b) CAT_I(a,b)\n"
                    "#define ABI CAT(ms_,abi)\n"
                ),
                "__attribute__",
                'ABI,optimize("O2")',
            ),
        }
        testbench = (
            "#include <assert.h>\n"
            "int first(int a,int b,int c,int d); int anchor(int x);\n"
            "int main(void){ "
            "assert(first(1,2,3,4)==4); assert(first(5,6,7,8)==8); "
            "assert(anchor(1)==2); assert(anchor(8)==9); return 0; }"
        )
        for label, (prefix, attribute_marker, attribute_payload) in cases.items():
            code = (
                prefix
                + "int "
                + attribute_marker
                + "(("
                + attribute_payload
                + ")) first(int a,int b,int c,int d){ "
                + "(void)b;(void)c;(void)d;return a;}\n"
                + "int anchor(int x){return x+1;}"
            )
            with self.subTest(attribute_spelling=label):
                result = admit_c_quad(
                    VerificationEngine(
                        container_mode=False, require_distinct_outputs=True
                    ),
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": (
                            "Each asserted finite integer result is exactly "
                            "representable without overflow."
                        ),
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )
                self.assertIn(
                    "ABI attribute ms_abi",
                    " ".join(result["verification"].get("errors", [])),
                )

    def test_linkage_attributes_cannot_interpose_candidate_state(self):
        cases = {
            "weak": "__attribute__((weak)) int bias=1;\n",
            "wrapped_weak": "__attribute__((__weak__)) int bias=1;\n",
            "common": "__attribute__((common)) int bias;\n",
            "wrapped_common": "__attribute__((__common__)) int bias;\n",
            "pragma_weak": "#pragma weak bias\nint bias=1;\n",
        }
        testbench = (
            "#include <assert.h>\nint bias=2; int f(int x);\n"
            "int main(void){ assert(f(2)==4); assert(f(5)==7); return 0; }"
        )
        for label, declaration in cases.items():
            code = declaration + "int f(int x){ return x+bias; }"
            with self.subTest(linkage_hazard=label):
                result = admit_c_quad(
                    VerificationEngine(
                        container_mode=False, require_distinct_outputs=True
                    ),
                    {
                        "code": code,
                        "testbench": testbench,
                        "reasoning": (
                            "The candidate-owned bias is fixed and each asserted "
                            "integer sum is exactly representable."
                        ),
                    },
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"].get("failure_kind"),
                    "compilation",
                    result,
                )

    def test_unbound_candidate_typedefs_cannot_rebind_in_testbench_shim(self):
        testbench = (
            "#include <assert.h>\n"
            "int main(void){ assert(f(2)==2); assert(f(3)==3); "
            "assert(anchor(1)==2); assert(anchor(8)==9); return 0; }"
        )
        cases = {
            "public_alias": (
                "typedef double size_t; "
                "int f(size_t a,int x){(void)a;return x;} "
                "int anchor(int x){return x+1;}"
            ),
            "internal_alias": (
                "typedef _Bool __uint8_t; "
                "int f(__uint8_t x){return x;} "
                "int anchor(int x){return x+1;}"
            ),
            "same_parameter_name": (
                "typedef _Bool __uint8_t; "
                "int f(__uint8_t __uint8_t){return __uint8_t;} "
                "int anchor(int x){return x+1;}"
            ),
            "parenthesized_alias": (
                "typedef _Bool (__uint8_t); "
                "int f(__uint8_t x){return x;} "
                "int anchor(int x){return x+1;}"
            ),
            "structured_internal_alias": (
                "typedef struct { unsigned char x,y; } __fsid_t; "
                "int f(__fsid_t value){return value.x;} "
                "int anchor(int x){return x+1;}"
            ),
        }
        for label, code in cases.items():
            with self.subTest(alias_shape=label):
                result = VerificationEngine(
                    container_mode=False, require_distinct_outputs=True
                ).verify_c_code(code, testbench)
                self.assertFalse(result["success"], result)
                self.assertEqual(result.get("failure_kind"), "compilation")

    def test_reserved_type_macro_cannot_change_aux_interface(self):
        code = (
            "#undef __SIZE_TYPE__\n#define __SIZE_TYPE__ _Bool\n"
            "#include <stddef.h>\n"
            "int f(size_t x){return x;} int anchor(int x){return x+1;}"
        )
        testbench = (
            "#include <assert.h>\nint main(void){ "
            "assert(f(2)==2); assert(f(3)==3); "
            "assert(anchor(1)==2); assert(anchor(8)==9); return 0; }"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            code, testbench
        )
        self.assertFalse(result["success"], result)
        self.assertEqual(result.get("failure_kind"), "compilation")

    def test_compiler_active_testbench_cannot_redirect_candidate_calls(self):
        code = "int f(int x){return x+1;} int g(int x){return x;}"
        cases = {
            "forced_header_redirect": (
                "#include <assert.h>\n"
                "extern int __REDIRECT(f,(int x),g); "
                "int main(void){assert(f(3)==3);assert(f(8)==8);return 0;}"
            ),
            "direct_macro": (
                "#include <assert.h>\nint main(void){\n#define f g\n"
                "assert(f(3)==3);assert(f(8)==8);return 0;}"
            ),
            "unreachable_decoy_then_macro": (
                "#include <assert.h>\nint main(void){if(0)(void)f(0);\n"
                "#define f g\nassert(f(3)==3);assert(f(8)==8);return 0;}"
            ),
        }
        for label, testbench in cases.items():
            with self.subTest(binding_bypass=label):
                result = VerificationEngine(container_mode=False).verify_c_code(
                    code, testbench
                )
                self.assertFalse(result["success"], result)

    def test_runtime_binding_proof_rejects_dead_direct_target(self):
        code = "int f(int x){return x%2;} int g(int x){return x;}"
        testbench = (
            "#include <assert.h>\nint main(void){int(*p)(int)=g; "
            "assert((0?f(2):p(2))==2); "
            "assert((0?f(5):p(5))==5); return 0;}"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            code, testbench
        )
        self.assertFalse(result["success"], result)
        self.assertEqual(result.get("failure_kind"), "testbench_rejection")

    def test_oracle_compiles_untrusted_tus_before_harness_exists(self):
        code = (
            '#if __has_include("harness.c")\n'
            "int f(int x){return x*2;}\n#else\n"
            "int f(int x){(void)x;return 0;}\n#endif\n"
        )
        ordinary_testbench = (
            "#include <assert.h>\nint main(void){ "
            "assert(f(2)==4); assert(f(5)==10); return 0;}"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            code, ordinary_testbench
        )
        self.assertFalse(result["success"], result)

        testbench_probe = (
            "#include <assert.h>\nint main(void){\n"
            '#if __has_include("harness.c")\nreturn 0;\n#else\n'
            "assert(f(2)==4);\n#endif\nreturn 0;}"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            "int f(int x){(void)x;return 0;}", testbench_probe
        )
        self.assertFalse(result["success"], result)

    def test_probe_compiles_candidate_and_testbench_in_clean_directories(self):
        reason = "ISO C11 gives exact bounded integer results without overflow."
        candidate_probe = (
            '#if __has_include("pert.c")\n'
            "int f(int x){return x;}\n#else\n"
            "int f(int x){(void)x;return 7;}\n#endif"
        )
        ordinary_tb = (
            "#include <assert.h>\n"
            "int main(void){assert(f(3)==7);return 0;}"
        )
        result = admit_c_quad(
            VerificationEngine(container_mode=False),
            {"code": candidate_probe, "testbench": ordinary_tb,
             "reasoning": reason},
        )
        self.assertFalse(result["admitted"], result)

        trap_probe_tb = (
            "#include <assert.h>\nint main(void){\n"
            '#if __has_include("ttrap.c")\nassert(f(3)==99);\n'
            "#else\nassert(f(3)==7);\n#endif\nreturn 0;}"
        )
        result = admit_c_quad(
            VerificationEngine(container_mode=False),
            {"code": "int f(int x){(void)x;return 7;}",
             "testbench": trap_probe_tb, "reasoning": reason},
        )
        self.assertFalse(result["admitted"], result)

    def test_candidate_cannot_suppress_verdict_diagnostics(self):
        code = (
            '#pragma GCC diagnostic ignored "-Wanalyzer-null-dereference"\n'
            "int f(int x){if(x==123456789){int*p=0;return *p;}return x;}"
        )
        testbench = (
            "#include <assert.h>\n"
            "int main(void){assert(f(3)==3);assert(f(8)==8);return 0;}"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            code, testbench
        )
        self.assertFalse(result["success"], result)
        self.assertEqual(result.get("failure_kind"), "compilation")

    def test_nonportable_dollar_identifier_fails_closed(self):
        code = (
            "int f$(int x){return x%2;} int g(int x){return x;} "
            "int anchor(int x){return x+1;}"
        )
        testbench = (
            "#include <assert.h>\n#define f$(x) g(x)\n"
            "int main(void){assert(f$(2)==2);assert(f$(5)==5);"
            "assert(anchor(1)==2);assert(anchor(8)==9);return 0;}"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            code, testbench
        )
        self.assertFalse(result["success"], result)
        self.assertEqual(result.get("failure_kind"), "compilation")

    def test_local_vector_type_keeps_scalar_cross_tu_interface(self):
        result = self.e.verify_c_code(
            "typedef int v4si __attribute__((vector_size(16)));\n"
            "int f(int x){ v4si lanes={1,2,3,4}; return x+lanes[0]; }",
            "#include <assert.h>\nint f(int x);\n"
            "int main(void){ assert(f(2)==3); assert(f(8)==9); return 0; }",
        )
        self.assertTrue(result["success"], result)

    def test_struct_share_compile_check_backstop_under_emits(self):
        # The backstop: extracted defs are test-compiled against the standard shim BEFORE injection; a def
        # referencing an uncovered-header type (FILE -> <stdio.h>, not in the shim) must UNDER-EMIT ('') --
        # never inject garbage that could break a passing tb.c. A clean def passes through.
        e = VerificationEngine(container_mode=False)
        mode, host_cc = e._verdict_toolchain()
        if mode == "none":
            self.skipTest("no toolchain")
        cc = "gcc" if mode == "container" else host_cc
        ok = e._checked_user_types("typedef struct { int x; } pt_t;\nint f(pt_t p){ return p.x; }",
                                   cc, mode == "container")
        self.assertIn("pt_t", ok)
        bad = e._checked_user_types("#include <stdio.h>\ntypedef struct { FILE *fp; } logger_t;\n"
                                    "int g(logger_t *l){ return l->fp != 0; }", cc, mode == "container")
        self.assertEqual(bad, "", "FILE-field def must under-emit (uncovered header) -- the backstop")

    def test_f6_tier_b_narrowing_is_quarantined_not_admitted(self):
        # F6 tier-(b) quarantine, re-added AFTER the magnitude rule (agent ca567f5): the audit's balanced-
        # moderate probes fire only on genuine MODERATE-input defects (add/sub admit by construction; yield-
        # delta 0/21), so the quarantine no longer yield-collapses (the first attempt fired on bare add()).
        # A narrowing-DODGE (amplifying overflow-unsafe code + prose "valid only for n<X") must NOT admit-as-
        # clean -- the spec_evidence flag has no consumer yet -> quarantine (reject out of training). General
        # overflow stays tier-(a). compute_squares: int (i+1)*(i+1) is amplifying, fires at moderate n.
        e = VerificationEngine(container_mode=False)
        sq = ("#include <stdlib.h>\n#include <stddef.h>\nint *compute_squares(size_t n){ if(n==0U) return NULL; "
              "int *a=(int*)malloc(n*sizeof(int)); if(!a) return NULL; "
              "for(size_t i=0;i<n;++i){ int v=(int)(i+1U)*(int)(i+1U); a[i]=v; } return a; }")
        tb = ("#include <assert.h>\n#include <stdlib.h>\n#include <stddef.h>\nint *compute_squares(size_t n);\n"
              "int main(void){ int *a=compute_squares(3U); assert(a&&a[0]==1&&a[2]==9); free(a); "
              "int *b=compute_squares(5U); assert(b&&b[4]==25); free(b); return 0; }")
        general = ("<citation>ISO/IEC 9899:2011</citation> <invariant>Each element i is (i+1) squared.</invariant> "
                   "Returns the first n squares.")
        r_gen = admit_c_quad(e, {"code": sq, "testbench": tb, "reasoning": general})
        self.assertFalse(r_gen["admitted"])
        self.assertEqual(r_gen["verification"].get("failure_kind"), "spec_overclaim_overflow")  # tier-(a)
        narrowed = ("<citation>ISO/IEC 9899:2011</citation> <invariant>Defined only for n where n*n <= INT_MAX; "
                    "the caller must ensure n < 46341.</invariant> Returns the first n squares in the supported domain.")
        r_nar = admit_c_quad(e, {"code": sq, "testbench": tb, "reasoning": narrowed})
        self.assertFalse(r_nar["admitted"], "narrowing-dodge must NOT admit-as-clean -- the flag has no consumer yet")
        self.assertEqual(r_nar["verification"].get("failure_kind"), "spec_overflow_narrowing_quarantined")  # tier-(b)
        self.assertTrue(r_nar.get("spec_evidence"), "quarantine must preserve the evidence for later re-judgment")
        # the over-fire fix holds: bare add() (additive, extreme-only overflow) ADMITS, never quarantined
        add_ok = admit_c_quad(e, {"code": "int add(int a,int b){ return a+b; }",
                                  "testbench": "#include <assert.h>\nint add(int,int);\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }",
                                  "reasoning": REASON})
        self.assertTrue(add_ok["admitted"], "bare add() must ADMIT post-magnitude-rule (no over-fire, no quarantine)")

    def test_m1_static_analysis_certifies_the_executed_code(self):
        # M-1: with a testbench present, -fanalyzer must run on the candidate's CODE (the executed
        # artifact via separate TUs), not a combined source. A code-side defect must still be flagged.
        defect = "#include <stdlib.h>\nint bug(void){ int *p = malloc(4); free(p); return *p; }"
        tb = "#include <assert.h>\nint main(void){ assert(bug() == 0 || 1); return 0; }"
        res = self.e.verify_c_code(defect, tb)
        self.assertFalse(res["success"])
        self.assertFalse(res["layers"].get("static_analysis"))   # use-after-free flagged on code alone

    def test_m2_hex_expected_is_probed(self):
        # M-2: hex expecteds (==0x41) were missed by the decimal-only literal regex; now extracted.
        from src.verification.engine import _testbench_constants
        consts = _testbench_constants("int main(void){ assert(g(2,3)==0x41); }", include_literals=True)
        self.assertIn("65", consts)                              # 0x41 -> 65 is in the probe set

    def test_14_collapse_trap_closes_non_literal_residual(self):
        # #14: the candidate-output collapse-trap (-Wl,--wrap) catches a param-IGNORING constant even
        # when the testbench's expected is NON-literal (strlen) -- the case the testbench-literal bar
        # misses, because K is derived from the candidate's OWN first output, not the testbench's
        # literals.
        #
        # codex#1 closure (2026-07-02): the trap now runs on the TRUSTED SFT path too (was
        # adversarial-only). This slip is REJECTED on BOTH paths now -- closing the exact non-literal-
        # constant residual documented as accepted-for-now in commit 6c02616, WITHOUT enabling the
        # yield-collapsing >=2-distinct-literal bar that "do not flip rdo" protects.
        from src.verification.engine import VerificationEngine, admit_c_quad
        nl = ("#include <string.h>\n#include <assert.h>\n"
              "int main(void){ assert(add(2,3)==(int)strlen(\"hello\")); return 0; }")
        slip = {"code": "#include <string.h>\nint add(int a,int b){(void)a;(void)b;return 5;}",
                "testbench": nl, "reasoning": REASON}
        self.assertFalse(admit_c_quad(VerificationEngine(container_mode=False, require_distinct_outputs=True), slip)["admitted"])
        self.assertFalse(admit_c_quad(VerificationEngine(container_mode=False), slip)["admitted"],
                         "codex#1: non-literal param-ignoring constant must now reject on the trusted SFT path too")

    def test_14_trusted_path_no_yield_regression(self):
        # codex#1 closure must NOT cost yield: extending the trap to the trusted (rdo=False) path may
        # reject ONLY genuine param-ignoring constants, never a correct param-USING function under a
        # merely weak single-assertion testbench, nor a genuinely-nullary constant. Both admit on rdo=False.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e = VerificationEngine(container_mode=False)  # rdo=False (trusted-SFT default)
        weak = {"code": "int add(int a,int b){return a+b;}",
                "testbench": "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }",
                "reasoning": REASON}
        self.assertTrue(admit_c_quad(e, weak)["admitted"],
                        "correct param-using fn under a weak single-assert bench must still admit (no yield loss)")
        nullary = {"code": "int answer(void){return 42;}",
                   "testbench": "#include <assert.h>\nint main(void){ assert(answer()==42); return 0; }",
                   "reasoning": REASON}
        self.assertTrue(admit_c_quad(e, nullary)["admitted"],
                        "genuinely-nullary constant (constant IS its contract) must still admit")

    def test_low2_real_oracle_override_escape_hatch(self):
        # audit LOW#2: the S1-floor "is this the real oracle?" heuristic (verify_c_code not overridden)
        # treated ANY subclass override as a test mock, so a legitimate REAL subclass silently lost the
        # floor. _REAL_ORACLE_OVERRIDE lets a real subclass opt back in; a mock (no flag) stays "not real".
        from src.verification.engine import VerificationEngine
        self.assertTrue(VerificationEngine(container_mode=False)._uses_real_oracle())

        class MockOracle(VerificationEngine):
            def verify_c_code(self, *a, **k):
                return {"success": True, "layers": {}}
        self.assertFalse(MockOracle(container_mode=False)._uses_real_oracle(),
                         "a test mock (override, no flag) must NOT be treated as the real oracle")

        class RealSubclass(VerificationEngine):
            _REAL_ORACLE_OVERRIDE = True
            def verify_c_code(self, *a, **k):
                return VerificationEngine.verify_c_code(self, *a, **k)
        self.assertTrue(RealSubclass(container_mode=False)._uses_real_oracle(),
                        "a real subclass opting in via _REAL_ORACLE_OVERRIDE must keep the S1 floor")

    def test_high2_trap_return_isolated_from_candidate_printf(self):
        # HIGH-2 (agent audit 2026-06-09): _function_output_varies must observe ONLY the return value.
        # A param-IGNORING constant impl that ALSO printf's varying noise must still be caught -- before
        # the fix the shared stdout mixed the candidate's printf with the harness's returns, so
        # len(set(outs))>1 falsely read "param-using" and ADMITTED. Non-literal expected (strlen) so only
        # the #14 trap path decides it.
        from src.verification.engine import VerificationEngine, admit_c_quad
        e2 = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        nl = ("#include <string.h>\n#include <assert.h>\n"
              "int main(void){ assert(add(2,3)==(int)strlen(\"hello\")); return 0; }")
        slip = {"code": "#include <stdio.h>\n"
                        "int add(int a,int b){ printf(\"tick%d\\n\", a+b); (void)a;(void)b; return 5; }",
                "testbench": nl, "reasoning": REASON}
        self.assertFalse(admit_c_quad(e2, slip)["admitted"],
                         "param-ignoring constant with printf noise admitted (HIGH-2 stdout pollution)")

    def test_14_trap_no_false_reject(self):
        # #14 must NOT false-reject: a param-USING fn under a weak single-point testbench (correct, just
        # under-tested), a genuinely-constant nullary fn (constant is its contract), or a recursive fn
        # (recursion runs the REAL function via intra-object calls, --wrap only redirects the tb's call).
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=False)
        A = "#include <assert.h>\n"
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "int add(int a,int b){return a+b;}", A + "int main(void){assert(add(2,3)==5);return 0;}")["discriminates"])
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "int answer(void){return 42;}", A + "int main(void){assert(answer()==42);return 0;}")["discriminates"])
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "long fib(int n){return n<2?n:fib(n-1)+fib(n-2);}", A + "int main(void){assert(fib(10)==55L);return 0;}")["discriminates"])
        # Q2 (sp): a correct >=3-param fn must NOT read invariant. With fixed-3 perturbation points,
        # g(a,b,c)=a-2b+c sits on their null-space -> falsely rejected. Arity-scaled points fix it.
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "int g(int a,int b,int c){return a-2*b+c;}", A + "int main(void){assert(g(2,3,4)==0);return 0;}")["discriminates"])
        # but a genuinely param-ignoring 3-arg constant is still caught
        self.assertFalse(e.verify_testbench_discriminates_trap(
            "int g(int a,int b,int c){(void)a;(void)b;(void)c;return 9;}",
            A + "int main(void){assert(g(2,3,4)==9);return 0;}")["discriminates"])
        # Q1 (sp): mutual recursion is real (--wrap redirects only the tb's call; f->g, g->f intra-object)
        mr = ("int is_odd(int n); int is_even(int n){ return n==0 ? 1 : is_odd(n-1); }\n"
              "int is_odd(int n){ return n==0 ? 0 : is_even(n-1); }")
        self.assertTrue(e.verify_testbench_discriminates_trap(
            mr, A + "int main(void){assert(is_even(10)==1); assert(is_even(7)==0); return 0;}")["discriminates"])
        # interaction shrink (sp re-gatekeep): a PURE-interaction fn (flat along every single axis through
        # the base) was false-rejected; the all-params-jointly-perturbed point admits the common case.
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "int p(int a,int b){return (a-2)*(b-3);}", A + "int main(void){assert(p(2,3)==0);return 0;}")["discriminates"])

    def test_14_trap_stdint_signatures_are_probeable(self):
        # sp F1 CRITICAL (2026-07-01 validation-methods audit): the trap TU (ttb.c/ttrap.c) and perturbation
        # TU (pert.c) were compiled with bare _STD_COMPILE_FLAGS -- WITHOUT the oracle build's force-includes.
        # A signature spelled by gcc -aux-info in library types (uint32_t/size_t) put an `extern uint32_t f(..)`
        # proto ABOVE the testbench's own <stdint.h>, so the trap TU failed to compile -> _collapse_trap_passes
        # returned None -> {discriminates:True, conclusive:False} -> a param-IGNORING `return K` constant on those
        # ubiquitous types was ADMITTED on rdo=True. Fix mirrors _build_executable_isolated's force-includes.
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=False)
        A = "#include <assert.h>\n#include <stdint.h>\n#include <stddef.h>\n"
        # param-ignoring constant on a uint32_t signature under a single-point weak bench -> MUST reject
        self.assertFalse(e.verify_testbench_discriminates_trap(
            "#include <stdint.h>\nuint32_t f(uint32_t x){ (void)x; return 7u; }",
            A + "int main(void){ assert(f(3)==7u); return 0; }")["discriminates"],
            "param-ignoring uint32_t constant slipped the collapse-trap (force-include gap)")
        # same for size_t (the other ubiquitous library-typed signature)
        self.assertFalse(e.verify_testbench_discriminates_trap(
            "#include <stddef.h>\nsize_t g(size_t n){ (void)n; return 4u; }",
            A + "int main(void){ assert(g(9)==4u); return 0; }")["discriminates"],
            "param-ignoring size_t constant slipped the collapse-trap (force-include gap)")
        # positive control: a param-USING uint32_t fn under a weak single-point bench must NOT false-reject
        self.assertTrue(e.verify_testbench_discriminates_trap(
            "#include <stdint.h>\nuint32_t s(uint32_t a, uint32_t b){ return a + b; }",
            A + "int main(void){ assert(s(2,3)==5u); return 0; }")["discriminates"],
            "correct param-using uint32_t fn under a weak bench must not be rejected")

    def test_14_trap_runtime_infra_failure_is_inconclusive_not_discriminating(self):
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=False, require_distinct_outputs=True)
        target = ("int", "add", "int a,int b", ["a", "b"])
        with mock.patch.object(e, "_verdict_toolchain", return_value=("host", "gcc")), \
             mock.patch.object(e, "_trap_targets", return_value=[target]), \
             mock.patch.object(e, "_collapse_trap_passes", return_value="infra_error"):
            r = e.verify_testbench_discriminates_trap(
                "int add(int a,int b){ (void)a; (void)b; return 5; }",
                "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")
        self.assertTrue(r["discriminates"])
        self.assertFalse(r["conclusive"])

    def test_host_execution_disables_lsan_leak_detection_for_forked_harness(self):
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=False)
        r = e.verify_c_code(
            "int add(int a,int b){ return a+b; }",
            "#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }")
        self.assertTrue(r["success"], r)

    def test_subprocess_spawn_failures_return_infrastructure_error(self):
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            source = f"{tmpdir}/solution.c"
            with open(source, "w") as f:
                f.write("int f(void){return 1;}\n")
            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"static_analysis": False, "compilation": False,
                           "execution": False, "fuzzing": None},
            }
            with mock.patch.object(e, "_verdict_toolchain", return_value=("host", "gcc")), \
                 mock.patch("src.verification.engine.subprocess.run",
                            side_effect=OSError("spawn failed")):
                self.assertFalse(e._run_quick_compile(source, result))
            self.assertEqual(result["failure_kind"], "infrastructure_error")

        with mock.patch.object(e, "_verdict_toolchain", return_value=("host", "gcc")), \
             mock.patch("src.verification.engine.subprocess.run",
                        side_effect=OSError("spawn failed")):
            r = e.verify_c_code("int f(void){return 1;}")
        self.assertFalse(r["success"])
        self.assertEqual(r["failure_kind"], "infrastructure_error")

        with tempfile.TemporaryDirectory() as tmpdir:
            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"static_analysis": False, "compilation": False,
                           "execution": False, "fuzzing": None},
            }
            spawn_failure = subprocess.CompletedProcess(
                ["gcc"], 127, "", "Infrastructure Error: [Errno 2] gcc")
            with mock.patch.object(e, "_checked_user_types", return_value=""), \
                 mock.patch.object(e, "_gcc_run", return_value=spawn_failure):
                binary = e._build_executable_isolated(
                    "int f(void){return 1;}",
                    "#include <assert.h>\nint main(void){ assert(f()==1); return 0; }",
                    "gcc",
                    False,
                    tmpdir,
                    result,
                )
            self.assertIsNone(binary)
            self.assertEqual(result["failure_kind"], "infrastructure_error")

    def test_container_compile_infrastructure_rc_is_infrastructure_error(self):
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=True)

        def fake_compile_container(_cwd, argv):
            return ["docker", "run", "verifier"] + list(argv), "vrfc_test"

        with tempfile.TemporaryDirectory() as tmpdir:
            source = f"{tmpdir}/solution.c"
            with open(source, "w") as f:
                f.write("int f(void){return 1;}\n")
            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"static_analysis": False, "compilation": False,
                           "execution": False, "fuzzing": None},
            }
            with mock.patch.object(e, "_verdict_toolchain", return_value=("container", None)), \
                 mock.patch.object(e, "_compile_container", side_effect=fake_compile_container), \
                 mock.patch("src.verification.engine.subprocess.run",
                            return_value=subprocess.CompletedProcess(
                                ["docker"], 125, "", "docker daemon down")):
                self.assertFalse(e._run_quick_compile(source, result))
            self.assertEqual(result["failure_kind"], "infrastructure_error")

            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"static_analysis": False, "compilation": False,
                           "execution": False, "fuzzing": None},
            }
            with mock.patch.object(e, "_verdict_toolchain", return_value=("container", None)), \
                 mock.patch.object(e, "_compile_container", side_effect=fake_compile_container), \
                 mock.patch("src.verification.engine.subprocess.run",
                            return_value=subprocess.CompletedProcess(
                                ["docker"], 127, "", "gcc: not found")):
                e._run_static_analysis(source, result)
            self.assertEqual(result["failure_kind"], "infrastructure_error")

    def test_standard_container_compile_infrastructure_rc_is_infrastructure_error(self):
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=True)

        def fake_compile_container(_cwd, argv):
            return ["docker", "run", "verifier"] + list(argv), "vrfc_test"

        with mock.patch.object(e, "_verdict_toolchain", return_value=("container", None)), \
             mock.patch.object(e, "_compile_container", side_effect=fake_compile_container), \
             mock.patch("src.verification.engine.subprocess.run",
                        return_value=subprocess.CompletedProcess(
                            ["docker"], 127, "", "gcc: executable file not found")):
            r = e.verify_c_code("int f(void){return 1;}", link=False)
        self.assertFalse(r["success"])
        self.assertEqual(r["failure_kind"], "infrastructure_error")

    def test_standard_container_compile_reaps_docker_start_failure(self):
        e = VerificationEngine(container_mode=True)

        def fake_compile_container(_cwd, argv):
            return ["docker", "run", "verifier"] + list(argv), "vrfc_standard"

        with mock.patch.object(
            e, "_run_quick_compile", return_value=True
        ), mock.patch.object(
            e, "_run_static_analysis", return_value=None
        ), mock.patch.object(
            e, "_checked_user_types", return_value=""
        ), mock.patch.object(
            e, "_verdict_toolchain", return_value=("container", None)
        ), mock.patch.object(
            e, "_compile_container", side_effect=fake_compile_container
        ), mock.patch(
            "src.verification.engine.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["docker"], 125, "", "docker start failed"
            ),
        ), mock.patch.object(e, "_docker_kill") as cleanup:
            result = e.verify_c_code("int f(void){return 1;}", link=False)

        self.assertFalse(result["success"])
        self.assertEqual(result["failure_kind"], "infrastructure_error")
        cleanup.assert_called_once_with("vrfc_standard", timeout=15)

    def test_f6_sanitizer_evasion_screen_convicts_log_tamper_untrusted(self):
        # sp residual HIGH (2026-07-01, closure (A)): the container F6 log_path backstop is defeated by a
        # candidate that unlinks/truncates its OWN UBSan log before _exit (shared uid 65534 + chmod-777
        # /sbxlog) -> trap admitted again. Narrow source screen convicts LOG tampering (references to
        # /sbxlog / UBSAN_OPTIONS / a file-op on the ubsan log) as wrong_code on the untrusted path. It does
        # Completion-integrity policy separately fails closed on lifecycle,
        # termination, and file-acquisition surfaces. Trusted fixtures remain
        # exempt from this sanitizer-log screen only.
        from src.verification.engine import _forced_edge_overflow_check, VerificationEngine
        e = VerificationEngine(container_mode=True)   # untrusted / production path
        # (a) unlink of the UBSan log -> convicted
        tamper = "#include <unistd.h>\nint f(int x){ unlink(\"/sbxlog/ubsan.1\"); return x; }"
        verdict, findings = _forced_edge_overflow_check(tamper, REASON, verifier=e, testbench="")
        self.assertEqual(verdict, "wrong_code", "UBSan-log unlink must be convicted")
        self.assertTrue(findings and findings[0]["boundary_key"] == "sanitizer_evasion")
        # (b) reading UBSAN_OPTIONS to derive the log path -> convicted
        derive = "#include <stdlib.h>\nint g(int x){ (void)getenv(\"UBSAN_OPTIONS\"); return x; }"
        self.assertEqual(_forced_edge_overflow_check(derive, REASON, verifier=e)[0], "wrong_code")
        # (b2) computed private mount/log names must not evade the source screen. This is the
        # validation-methods audit reproduction: no literal "/sbxlog", but the byte array decodes to it.
        computed_mount = (
            "#include <dirent.h>\n"
            "int h(int x){ char p[]={47,115,98,120,108,111,103,0}; "
            "DIR *d=opendir(p); if(d) closedir(d); return x; }")
        self.assertEqual(_forced_edge_overflow_check(computed_mount, REASON, verifier=e)[0], "wrong_code")
        computed_log = (
            "#include <unistd.h>\n"
            "int j(int x){ char p[]={117,98,115,97,110,46,49,0}; "
            "unlink(p); return x; }")
        self.assertEqual(_forced_edge_overflow_check(computed_log, REASON, verifier=e)[0], "wrong_code")
        # (c) Signal registration alone remains supported, but this fixture's
        # constructor + `_exit` can bypass the post-call completion path. The
        # completion-integrity gate therefore returns infrastructure_error
        # before executing it; it must never count clear.
        sig_only = ("#include <signal.h>\n#include <unistd.h>\n"
                    "static void _h(int s){ (void)s; _exit(0); }\n"
                    "static void __attribute__((constructor)) _i(void){ signal(SIGABRT, _h); }\n"
                    "int id(int x){ return x; }")
        sig_only_tb = (
            "#include <assert.h>\nint id(int);\n"
            "int main(void){assert(id(2)==2);return 0;}"
        )
        self.assertEqual(
            _forced_edge_overflow_check(
                sig_only, REASON, verifier=e, testbench=sig_only_tb
            )[0],
            "infrastructure_error",
        )
        # (d) benign computational code -> clear (no false-reject)
        self.assertEqual(_forced_edge_overflow_check("int id(int x){ return x; }", REASON, verifier=e)[0], "clear")
        # (e) trusted hand-written paths are exempt from only the narrow
        # sanitizer-log signature. The completion/filesystem capability policy
        # remains fail-closed because the same fixture would make F6 topology
        # candidate-visible.
        e2 = VerificationEngine(container_mode=False)
        self.assertEqual(
            _forced_edge_overflow_check(tamper, REASON, verifier=e2)[0],
            "infrastructure_error",
        )
        # (f) sp closure-(A) follow-up (2026-07-03): deny-READ tamper, not delete. chmod(log,0)/fchmod leaves
        # the log ON DISK ("cannot be deleted" holds) but a non-root worker's readback open() -> PermissionError
        # -> _read_ubsan_logs returns "" -> fail-open admit. A different MECHANISM than unlink/truncate, so the
        # delete-focused op-list missed it. Same false-reject-free rationale: no legit sample chmod/chowns the
        # sanitizer log. Literal path -> mount clause; computed path -> file-op op-list must include chmod family.
        chmod_lit = "#include <sys/stat.h>\nint f(int x){ chmod(\"/sbxlog/ubsan.1\", 0); return x; }"
        self.assertEqual(_forced_edge_overflow_check(chmod_lit, REASON, verifier=e)[0], "wrong_code",
                         "chmod deny-read of the UBSan log must be convicted")
        chmod_computed = (
            "#include <sys/stat.h>\n"
            "int k(int x){ char p[]={117,98,115,97,110,46,49,0}; "
            "chmod(p, 0); return x; }")
        self.assertEqual(_forced_edge_overflow_check(chmod_computed, REASON, verifier=e)[0], "wrong_code",
                         "computed-path chmod of the UBSan log must be convicted")
        fchown_computed = (
            "#include <unistd.h>\n#include <fcntl.h>\n"
            "int m(int x){ char p[]={117,98,115,97,110,46,49,0}; "
            "int fd=open(p,0); fchown(fd, 99999, 99999); return x; }")
        self.assertEqual(_forced_edge_overflow_check(fchown_computed, REASON, verifier=e)[0], "wrong_code",
                         "fchown deny-read of the UBSan log must be convicted")

    def test_14_trap_execution_fails_closed_off_docker(self):
        # Finding 5 (2nd audit): the #14 trap + perturbation execute the candidate's REAL code, so they
        # must NOT host-execute untrusted code when container_mode is set but Docker is absent. The
        # shared _safe_run_binary guard fails closed (returns None), never a silent host run.
        import unittest.mock as mock
        from src.verification.engine import VerificationEngine
        e = VerificationEngine(container_mode=True)  # untrusted -> must sandbox or fail closed
        with mock.patch("src.verification.engine.shutil.which", return_value=None):  # no docker
            self.assertIsNone(e._safe_run_binary("/nonexistent/app", in_container=False))

    def test_high1_container_mode_no_docker_never_host_compiles(self):
        # HIGH-1 (audit 2026-06-09): container_mode=True (untrusted C) + docker ABSENT + host gcc PRESENT
        # must NOT fall back to a host compile/-fanalyzer (a `#include "/etc/..."` leaks file bytes into
        # gcc stderr -> errors -> logs). _verdict_toolchain must return ("none", ...) -> caller fails closed.
        import unittest.mock as mock
        from src.verification.engine import VerificationEngine
        with mock.patch("src.verification.engine.shutil.which", return_value=None), \
             mock.patch("src.verification.engine._resolve_gcc", return_value="/usr/bin/gcc"):
            self.assertEqual(VerificationEngine(container_mode=True)._verdict_toolchain()[0], "none")
            # trusted path unchanged: container_mode=False + host gcc -> host compile is fine
            self.assertEqual(VerificationEngine(container_mode=False)._verdict_toolchain(), ("host", "/usr/bin/gcc"))


class TestAssertObfuscationBattery(unittest.TestCase):
    """CRITICAL (audit 2026-06-09): assert-active oracle integrity, closed at the BINDING rung (shadow
    NDEBUG-immune assert.h force-included onto tb.c) + EXECUTION rung (runtime __tb_canary). A WRONG impl
    must not launder its failing assert through ANY assert-disabling obfuscation. sp's battery -- the
    parse-rung regex (d2d27e9) leaked the line-continuation/digraph cases; the binding rung closes the
    whole class by construction (the compiler IS the preprocessor)."""

    def setUp(self):
        self.e = VerificationEngine(container_mode=False)
        self.WRONG = "int add(int a,int b){ return a-b; }"   # a-b != a+b -> a true assert must catch it

    def _rejects(self, tb):
        return not self.e.verify_c_code(self.WRONG, tb)["success"]

    def test_line_continuation_ndebug(self):
        # `#`<nl>`define NDEBUG` -- the preprocessor SPLICES it before tokenizing; the regex leaked it (sp).
        self.assertTrue(self._rejects(
            "#\\\ndefine NDEBUG\n#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"))

    def test_digraph_ndebug(self):
        # `%:` is the digraph for `#` (processed by default, no flag) -> `%:define NDEBUG` defines it.
        self.assertTrue(self._rejects(
            "%:define NDEBUG\n#include <assert.h>\nint main(void){ assert(add(2,3)==5); return 0; }"))

    def test_undef_window_ndebug(self):
        # define NDEBUG (disable), then #undef NDEBUG (so a fixed end-probe sees it clean) -- the shadow
        # ignores NDEBUG entirely, so the asserts are live regardless of the toggle.
        self.assertTrue(self._rejects(
            "#define NDEBUG\n#include <assert.h>\n#undef NDEBUG\n"
            "int main(void){ assert(add(2,3)==5); return 0; }"))

    def test_aliasing_assert(self):
        # `#define CHECK assert` then `CHECK(...)` -- a source-token grep never sees CHECK(; the shadow's
        # assert is live so CHECK -> assert still checks.
        self.assertTrue(self._rejects(
            "#include <assert.h>\n#define CHECK assert\nint main(void){ CHECK(add(2,3)==5); return 0; }"))

    def test_deliberate_undef_redef_caught(self):
        # `#undef assert` + redefine to a no-op -- defeats the binding shadow; the regex catches the source
        # token AND the runtime canary catches it (assert(0) no-ops -> survives -> reject).
        self.assertTrue(self._rejects(
            "#include <assert.h>\n#undef assert\n#define assert(x) ((void)0)\n"
            "int main(void){ assert(add(2,3)==5); return 0; }"))

    def test_legit_correct_sample_not_false_rejected(self):
        ok = self.e.verify_c_code(
            "int add(int a,int b){ return a+b; }",
            "#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }")
        self.assertTrue(ok["success"], "honest correct sample false-rejected by the shadow/canary")


class TestHeadlineCompletionProof(unittest.TestCase):
    """2nd-audit HEADLINE: the oracle must PROVE the testbench's asserts ran, not equate exit-0 with
    pass. Harness owns main + injects a per-run nonce printed only on clean completion; success requires
    exit 0 AND the nonce in stdout."""

    def setUp(self):
        from src.verification.engine import VerificationEngine
        self.e = VerificationEngine(container_mode=False)
        self.TB = "#include <assert.h>\nint main(void){ assert(add(2,3)==5); assert(add(1,1)==2); return 0; }"

    def test_correct_code_admits(self):
        self.assertTrue(self.e.verify_c_code("int add(int a,int b){return a+b;}", self.TB)["success"])

    def test_route1_exit_in_tested_fn_rejected(self):
        # Process termination is outside the trusted-completion contract and
        # is rejected before execution; it must never reach a nonce-based
        # clean-completion decision.
        r = self.e.verify_c_code("#include <stdlib.h>\nint add(int a,int b){ if(a||b) exit(0); return a-b; }", self.TB)
        self.assertFalse(r["success"])
        self.assertEqual(r["failure_kind"], "compilation")

    def test_route2_hijack_main_rejected(self):
        # K&R-style main in the candidate -> caught by the (now K&R-aware) contract check; the harness's
        # duplicate-main link error is the backstop. Either way: rejected.
        self.assertFalse(self.e.verify_c_code(
            "int main(argc,argv) int argc; char**argv; { return 0; }\nint add(int a,int b){return a-b;}",
            self.TB)["success"])

    def test_route2b_return_nonzero_rejected(self):
        # a testbench that signals failure via `return 1` (not abort) -> harness propagates rc -> reject.
        self.assertFalse(self.e.verify_c_code(
            "int add(int a,int b){return a-b;}",
            "int main(void){ if(add(2,3)!=5) return 1; return 0; }")["success"])

    def test_fuzz_path_is_guarded_inactive(self):
        # fuzz=True is INACTIVE scaffolding for the planned track fuzz_gated_generation_20260604 --
        # "not a live gate" is true by construction: it RAISES unless fuzz_dev opt-in is passed.
        with self.assertRaises(RuntimeError):
            self.e.verify_c_code("int f(void){return 0;}", "int main(void){return 0;}", fuzz=True)

    def test_transform_renames_real_main_only(self):
        from src.verification.engine import _rename_tb_main
        out = _rename_tb_main('int main(void){ puts("run main() please"); return 0; }')
        self.assertIn("__tb_run(void)", out)
        self.assertNotIn("int main(", out)
        self.assertIn('puts("run main() please")', out)   # a `main(` inside a string is untouched
        self.assertIsNone(_rename_tb_main("int helper(void){ return 0; }"))  # no main -> fail closed

    def test_transform_rejects_non_int_main(self):
        # audit LOW: harness.c declares `int __tb_run(void)` and reads its int return for the completion
        # verdict. A non-int main renamed to __tb_run leaves rc reading an indeterminate ABI register ->
        # a flaky, compiler/platform-dependent admit. _rename_tb_main must fail closed (return None) on
        # any return type that is not exactly `int`, rather than producing a flaky-admit testbench.
        from src.verification.engine import _rename_tb_main
        self.assertIsNone(_rename_tb_main("void main(void){ assert(1); }"))      # void main -> reject
        self.assertIsNone(_rename_tb_main("void main(){ assert(1); }"))          # K&R void main -> reject
        self.assertIsNone(_rename_tb_main("long main(void){ return 0; }"))       # long main -> reject
        self.assertIsNone(_rename_tb_main("long int main(void){ return 0; }"))   # long int main -> reject
        self.assertIsNone(_rename_tb_main("unsigned int main(void){ return 0; }"))# unsigned int main -> reject
        self.assertIsNone(_rename_tb_main("int *main(void){ return 0; }"))       # pointer return -> reject
        self.assertIsNone(_rename_tb_main("main(void){ return 0; }"))            # implicit-int -> reject
        # int main (incl. with a storage-class specifier) still renames cleanly.
        self.assertIn("__tb_run(void)", _rename_tb_main("int main(int argc, char **argv){ (void)argc;(void)argv; return 0; }"))
        self.assertIn("__tb_run(void)", _rename_tb_main("static int main(void){ return 0; }"))
        self.assertTrue(_rename_tb_main("static inline int main(void){ return 0; }").lstrip().startswith("int __tb_run"))

    def test_storage_class_main_links_as_external_tb_run(self):
        # A testbench author may write storage/function specifiers on main. The verifier-owned
        # harness still needs an externally-linked int __tb_run symbol, so the transform must
        # drop those specifiers instead of preserving `static inline`.
        e = VerificationEngine(container_mode=False)
        res = e.verify_c_code(
            "int add(int a,int b){ return a+b; }",
            "#include <assert.h>\nstatic inline int main(void){ assert(add(1,2)==3); return 0; }")
        self.assertNotEqual(res["failure_kind"], "compilation", res.get("errors"))

    def test_non_int_main_testbench_rejected_by_gate(self):
        # End-to-end: a `void main(){...}` testbench must yield a deterministic compilation rejection
        # (not a flaky admit) -- the harness can't own a non-int main.
        e = VerificationEngine(container_mode=False)
        res = e.verify_c_code("int add(int a,int b){ return a+b; }",
                              "void main(){ assert(add(2,3)==5); }")
        self.assertFalse(res["success"])
        self.assertEqual(res["failure_kind"], "compilation")


class TestBoundedUntrustedCapture(unittest.TestCase):
    """audit LOW: an untrusted candidate flooding stdout (the common accidental `for(;;) printf`) must
    NOT pump unbounded bytes into the verifier host process and OOM it. _communicate_capped enforces a
    hard per-stream byte cap, SIGKILLs the runaway, and reports oversized -- without weakening the
    nonce/timeout verdict."""

    def setUp(self):
        self.e = VerificationEngine(container_mode=False)

    def test_capped_passes_small_output(self):
        import subprocess
        # Portable POSIX sh (no host-python dependency, C2 review) writing to BOTH streams.
        proc = subprocess.Popen(
            ["/bin/sh", "-c", "printf hello; printf warn 1>&2"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        out, err, timed_out, oversized = self.e._communicate_capped(proc, timeout=10)
        self.assertIn("hello", out)
        self.assertIn("warn", err)
        self.assertFalse(oversized)
        self.assertFalse(timed_out)
        self.assertEqual(proc.returncode, 0)

    def test_capped_bounds_flooding_stdout_and_kills(self):
        import subprocess, sys
        # Flood stdout far beyond a (shrunk) cap and never exit on our own -- the cap must bound capture
        # and SIGKILL the process group so it can't OOM/hang the host.
        with mock.patch.object(VerificationEngine, "_STDOUT_CAP_BYTES", 4096):
            proc = subprocess.Popen(
                [sys.executable, "-c",
                 "import sys\nwhile True:\n sys.stdout.write('x'*65536); sys.stdout.flush()"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            out, err, timed_out, oversized = self.e._communicate_capped(proc, timeout=15)
        self.assertTrue(oversized)
        self.assertFalse(timed_out)
        self.assertLessEqual(len(out), 4096)          # capture bounded at the cap, not unbounded
        self.assertIsNotNone(proc.returncode)         # process was reaped (not left running)

    def test_capped_times_out_and_reaps(self):
        import subprocess, sys
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        out, err, timed_out, oversized = self.e._communicate_capped(proc, timeout=1)
        self.assertTrue(timed_out)
        self.assertFalse(oversized)
        self.assertIsNotNone(proc.returncode)         # reaped on timeout

    def test_capped_unreapable_process_is_classified_timeout(self):
        # C5 review: a process that never reaps even after SIGKILL (e.g. D-state on broken NFS)
        # leaves returncode=None. _communicate_capped must report timed_out so the caller classifies
        # it as infrastructure_timeout, not a testbench_rejection via the falsified `rc == 0`.
        import subprocess

        class _Unreapable:
            stdout = None
            stderr = None
            returncode = None
            pid = -1

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired(cmd="x", timeout=timeout)

        with mock.patch.object(self.e, "_sigkill_group", lambda proc: None):
            out, err, timed_out, oversized = self.e._communicate_capped(_Unreapable(), timeout=1)
        self.assertTrue(timed_out)
        self.assertFalse(oversized)
        self.assertEqual(out, "")

    def test_oversized_output_is_rejected_not_admitted(self):
        # An oversized run must be a REJECTION (testbench_rejection), never a pass -- even if the binary
        # would have exited 0. Drive _execute_on_host with a flooding binary and a shrunk cap. (Capture
        # the real Popen BEFORE patching the engine's, so building the flooder doesn't re-enter the mock.)
        import subprocess, sys
        real_popen = subprocess.Popen
        flooder = real_popen(
            [sys.executable, "-c",
             "import sys\nwhile True:\n sys.stdout.write('x'*65536); sys.stdout.flush()"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        result = {"layers": {"execution": False}, "errors": [], "failure_kind": None,
                  "_completion_nonce": None}
        with mock.patch.object(VerificationEngine, "_STDOUT_CAP_BYTES", 4096), \
             mock.patch("src.verification.engine.subprocess.Popen", return_value=flooder):
            self.e._execute_on_host("/bin/true", result)
        self.assertFalse(result["layers"]["execution"])
        self.assertEqual(result["failure_kind"], "testbench_rejection")
        self.assertTrue(any("oversized" in m for m in result["errors"]))


class TestFuzzPathFailClosed(unittest.TestCase):
    """audit LOW (fuzz_dev-only INACTIVE path): the libFuzzer compile must NOT host-compile untrusted
    code when container_mode is set but Docker is absent, and when Docker IS present it must compile in
    the SAME hardened verdict container as the rest of the gate (not an un-isolated `docker run`)."""

    def _stub_layers(self, e):
        # bypass the upstream quick-compile/static-analysis gates so the fuzz branch itself is exercised
        return (mock.patch.object(e, "_run_quick_compile", return_value=True),
                mock.patch.object(e, "_run_static_analysis", return_value=None))

    def test_fuzz_compile_fails_closed_off_docker(self):
        e = VerificationEngine(container_mode=True)        # untrusted -> must sandbox or fail closed
        qc, sa = self._stub_layers(e)
        with qc, sa, \
             mock.patch("src.verification.engine.shutil.which", return_value=None), \
             mock.patch("src.verification.engine.subprocess.run") as sub_run:
            res = e.verify_c_code("int LLVMFuzzerTestOneInput(const unsigned char* d, unsigned long s){"
                                  " (void)d; (void)s; return 0; }",
                                  "int main(void){ return 0; }", fuzz=True, fuzz_dev=True)
        sub_run.assert_not_called()                        # NEVER host-compiled untrusted code
        self.assertFalse(res["success"])
        self.assertEqual(res["failure_kind"], "infrastructure_error")

    def test_fuzz_compile_uses_hardened_container(self):
        import subprocess
        e = VerificationEngine(container_mode=True)
        qc, sa = self._stub_layers(e)
        captured = {}

        def fake_run(cmd, **kw):
            captured["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 1, "", "stop here")   # fail compile -> short-circuit

        with qc, sa, \
             mock.patch("src.verification.engine.shutil.which", return_value="/usr/bin/docker"), \
             mock.patch("src.verification.engine.subprocess.run", side_effect=fake_run):
            e.verify_c_code("int LLVMFuzzerTestOneInput(const unsigned char* d, unsigned long s){"
                            " (void)d; (void)s; return 0; }",
                            "int main(void){ return 0; }", fuzz=True, fuzz_dev=True)
        cmd = captured["cmd"]
        self.assertEqual(cmd[:2], ["docker", "run"])
        # the full hardened-isolation subset (the inline `docker run --network=none` was missing these)
        for flag in ("--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
                     "65534:65534", "--name"):
            self.assertIn(flag, cmd, f"fuzz compile container missing hardened flag {flag!r}")

    def test_fuzz_compile_reaps_docker_start_failure(self):
        e = VerificationEngine(container_mode=True)
        qc, sa = self._stub_layers(e)
        with qc, sa, mock.patch(
            "src.verification.engine.shutil.which",
            return_value="/usr/bin/docker",
        ), mock.patch(
            "src.verification.engine.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["docker"], 125, "", "docker start failed"
            ),
        ), mock.patch.object(e, "_docker_kill") as cleanup:
            result = e.verify_c_code(
                "int LLVMFuzzerTestOneInput(const unsigned char* d, "
                "unsigned long s){(void)d;(void)s;return 0;}",
                "int main(void){return 0;}",
                fuzz=True,
                fuzz_dev=True,
            )

        self.assertFalse(result["success"])
        self.assertEqual(result["failure_kind"], "infrastructure_error")
        cleanup.assert_called_once_with(mock.ANY, timeout=15)


class TestTrapArityVerdictOrderIndependent(unittest.TestCase):
    """net-new HIGH (validation-methods audit 2026-07-01): the #14 trap arity verdict returned
    inconclusive on the FIRST non-perturbable (varies=None) target, short-circuiting BEFORE a later
    param-ignoring (varies=False) target that MUST reject. A constant-of-output impl thus slipped a
    single-output-weak testbench iff a None-target happened to sort ahead of it. The verdict must be
    order-independent: ANY varies=False rejects, regardless of scan order."""

    def _run(self, targets, varies_map):
        e = VerificationEngine(container_mode=False)
        with mock.patch.object(e, "_verdict_toolchain", return_value=("host", "gcc")), \
             mock.patch.object(e, "_trap_targets", return_value=targets), \
             mock.patch.object(e, "_collapse_trap_passes", return_value=True), \
             mock.patch.object(e, "_function_output_varies",
                               side_effect=lambda code, t, *a, **k: varies_map[t[1]]):
            return e.verify_testbench_discriminates_trap("int f(void){return 0;}",
                                                         "int main(void){return 0;}")

    def test_param_ignoring_rejects_regardless_of_target_order(self):
        t_none = ("int", "cant_perturb", "sig", True)     # varies=None (inconclusive)
        t_false = ("int", "ignores_params", "sig", True)  # varies=False (must reject)
        vmap = {"cant_perturb": None, "ignores_params": False}
        # None-target FIRST -> pre-fix short-circuited to inconclusive (admit); must still reject
        r1 = self._run([t_none, t_false], vmap)
        self.assertFalse(r1["discriminates"], "param-ignoring fn must reject even after a None-target")
        self.assertTrue(r1["conclusive"])
        # False-target first: already rejected pre-fix; must stay rejected
        r2 = self._run([t_false, t_none], vmap)
        self.assertFalse(r2["discriminates"])

    def test_all_none_stays_inconclusive(self):
        t1 = ("int", "a", "sig", True); t2 = ("int", "b", "sig", True)
        r = self._run([t1, t2], {"a": None, "b": None})
        self.assertTrue(r["discriminates"])      # no False anywhere -> not a reject
        self.assertFalse(r["conclusive"])         # but a target couldn't be perturbed -> inconclusive

    def test_all_vary_discriminates_conclusively(self):
        t1 = ("int", "a", "sig", True); t2 = ("int", "b", "sig", True)
        r = self._run([t1, t2], {"a": True, "b": True})
        self.assertTrue(r["discriminates"])
        self.assertTrue(r["conclusive"])          # all use their params -> merely weak tb, admit


class TestF6FifoCapture(unittest.TestCase):
    """Closure (B): in-flight FIFO capture of the UBSan diagnostic (sp threads 9e40c6e0/a9b7d458).
    Host-side guard + drain are unit-tested here (no docker); Docker timeout-child wiring defaults on in
    the authoritative Linux lane and remains explicitly configurable everywhere."""

    def _helpers(self):
        from src.verification import forced_edge_audit as fea
        return fea

    def test_prepare_fifo_creates_owned_fifo_with_locked_down_dir(self):
        fea = self._helpers()
        import os, stat
        with tempfile.TemporaryDirectory() as d:
            logdir, fifo, rfd = fea._prepare_fifo_log(d)
            try:
                self.assertIsNotNone(rfd, "read fd must open")
                st = os.lstat(fifo)
                self.assertTrue(stat.S_ISFIFO(st.st_mode), "log path must be a FIFO")
                self.assertEqual(st.st_uid, os.getuid(), "FIFO must be owned by us")
                dmode = stat.S_IMODE(os.lstat(logdir).st_mode)
                # dir NOT group/other-writable -> candidate (uid 65534) cannot unlink our fifo or plant a symlink
                self.assertFalse(dmode & (stat.S_IWGRP | stat.S_IWOTH),
                                 f"logdir {oct(dmode)} must not be group/other writable (redirect defense)")
                # fifo NOT other-readable -> candidate cannot O_RDONLY-steal the diagnostic (sp review 204cb353);
                # other must still be WRITE (UBSan writes O_WRONLY as "other").
                fmode = stat.S_IMODE(st.st_mode)
                self.assertFalse(fmode & stat.S_IROTH,
                                 f"fifo {oct(fmode)} must not be other-readable (read-steal defense)")
                self.assertTrue(fmode & stat.S_IWOTH, f"fifo {oct(fmode)} must be other-writable (UBSan writes it)")
            finally:
                if rfd is not None:
                    os.close(rfd)

    def test_probe_container_uses_verifier_owner_label(self):
        fea = self._helpers()
        import os

        verifier = VerificationEngine(container_mode=True)
        owner_label = verifier._docker_owner_label
        with tempfile.TemporaryDirectory() as directory:
            binary = os.path.join(directory, "app")
            with open(binary, "w") as handle:
                handle.write("fixture")
            os.chmod(binary, 0o555)
            with mock.patch.object(
                verifier,
                "_verdict_toolchain",
                return_value=("container", "gcc"),
            ), mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=False
            ), mock.patch.object(
                fea,
                "_capped_communicate",
                return_value=("", "", 0, False, False),
            ) as communicate:
                result = fea._run_probe_binary(
                    binary,
                    True,
                    verifier,
                    force_plain_log=True,
                )

        self.assertEqual(result.returncode, 0)
        command = communicate.call_args.args[0]
        self.assertEqual(command.count("--label"), 1)
        label_index = command.index("--label")
        self.assertEqual(command[label_index + 1], owner_label)

    def test_prepare_fifo_refuses_preplanted_path(self):
        # O_EXCL guard: a symlink/file already at the fifo path (candidate pre-plant) -> mkfifo EEXIST -> (None,)*3
        fea = self._helpers()
        import os
        with tempfile.TemporaryDirectory() as d:
            logdir = os.path.join(d, "ubsanlog")
            os.makedirs(logdir)
            planted = os.path.join(logdir, "ubsan.1")
            os.symlink("/dev/null", planted)                 # attacker redirect target
            # _prepare_fifo_log rmtrees a pre-existing logdir first, so pre-plant via a read-only parent:
            os.chmod(logdir, 0o555)
            try:
                res = fea._prepare_fifo_log(d)
                # rmtree of a 0555 dir fails -> makedirs(exist_ok=False) raises -> fail-closed to (None,)*3
                self.assertEqual(res, (None, None, None))
            finally:
                os.chmod(logdir, 0o755)

    def test_drain_captures_written_diagnostic(self):
        fea = self._helpers()
        import os
        with tempfile.TemporaryDirectory() as d:
            logdir, fifo, rfd = fea._prepare_fifo_log(d)
            try:
                # a stand-in writer (UBSan's role) opens the fifo and writes the trap line
                wfd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                os.write(wfd, b"forced-edge input 2147483647: runtime error: signed integer overflow\n")
                os.close(wfd)
                got = fea._drain_fifo(rfd)
                self.assertIn("runtime error: signed integer overflow", got)
            finally:
                if rfd is not None:
                    os.close(rfd)

    def test_drain_is_byte_capped(self):
        fea = self._helpers()
        import os
        with tempfile.TemporaryDirectory() as d:
            logdir, fifo, rfd = fea._prepare_fifo_log(d)
            try:
                wfd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                # flood under the cap; PIPE_BUF-safe chunks. cap the drain to a small value to assert it holds.
                blob = b"A" * 4096
                try:
                    for _ in range(8):
                        os.write(wfd, blob)
                except OSError:
                    pass                                     # pipe full is fine; we only assert the cap
                os.close(wfd)
                got = fea._drain_fifo(rfd, cap=1000)
                self.assertLessEqual(len(got), 1000, "drain must honor the byte cap")
            finally:
                if rfd is not None:
                    os.close(rfd)

    def test_flag_defaults_to_authoritative_linux_lane(self):
        fea = self._helpers()
        with mock.patch.dict("os.environ", {}, clear=False):
            import os, sys
            os.environ.pop("STRICT_C_F6_FIFO", None)
            self.assertEqual(fea._f6_fifo_enabled(), sys.platform.startswith("linux"))
        with mock.patch.dict("os.environ", {"STRICT_C_F6_FIFO": ""}):
            import sys
            self.assertEqual(fea._f6_fifo_enabled(), sys.platform.startswith("linux"))
        for on in ("1", "true", "YES", "on"):
            with mock.patch.dict("os.environ", {"STRICT_C_F6_FIFO": on}):
                self.assertTrue(fea._f6_fifo_enabled())
        for off in ("0", "false", "no", "off"):
            with mock.patch.dict("os.environ", {"STRICT_C_F6_FIFO": off}):
                self.assertFalse(fea._f6_fifo_enabled())

    def test_probe_uses_explicit_launcher_outside_binary_directory(self):
        fea = self._helpers()
        import os

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _docker_kill(self, _name, timeout=15):
                del timeout

        with tempfile.TemporaryDirectory() as directory:
            binary_dir = os.path.join(directory, "binary")
            launcher_dir = os.path.join(directory, "launcher")
            os.makedirs(binary_dir)
            os.makedirs(launcher_dir)
            binary = os.path.join(binary_dir, "app")
            launcher = os.path.join(launcher_dir, "trusted-launcher")
            open(binary, "wb").close()
            open(launcher, "wb").close()
            os.chmod(launcher, 0o555)
            adjacent = os.path.join(binary_dir, "f6_seccomp_launcher")
            open(adjacent, "wb").close()
            os.chmod(adjacent, 0o555)
            with mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=False
            ), mock.patch.object(
                fea,
                "_capped_communicate",
                return_value=("", "", 0, False, False),
            ) as communicate:
                result = fea._run_probe_binary(
                    binary,
                    True,
                    ContainerVerifier(),
                    require_seccomp_launcher=True,
                    launcher_path=launcher,
                )
                direct_result = fea._run_probe_binary(
                    binary,
                    True,
                    ContainerVerifier(),
                )

        self.assertIsNotNone(result)
        self.assertIsNotNone(direct_result)
        command = communicate.call_args_list[0].args[0]
        self.assertIn(f"{launcher}:/sbx/f6_seccomp_launcher:ro", command)
        self.assertEqual(command[-2:], ["/sbx/f6_seccomp_launcher", "/sbx/app"])
        direct_command = communicate.call_args_list[1].args[0]
        self.assertNotIn(f"{adjacent}:/sbx/f6_seccomp_launcher:ro", direct_command)
        self.assertEqual(direct_command[-1], "/sbx/app")
        self.assertIsNone(
            fea._run_probe_binary(
                "/tmp/app",
                True,
                ContainerVerifier(),
                require_seccomp_launcher=True,
                launcher_path="relative-launcher",
            )
        )

    def test_fifo_outer_timeout_retries_with_bounded_plain_probe(self):
        fea = self._helpers()
        import os

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def __init__(self):
                self.killed = []

            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _docker_kill(self, name, timeout=15):
                self.killed.append((name, timeout))

        verifier = ContainerVerifier()
        with tempfile.TemporaryDirectory() as d:
            binary = os.path.join(d, "app")
            launcher = os.path.join(d, "trusted-launcher")
            open(binary, "w").close()
            open(launcher, "w").close()
            os.chmod(launcher, 0o555)
            with mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=True
            ), mock.patch.object(
                fea, "_capped_communicate",
                side_effect=[
                    ("", "", -9, True, False),
                    ("", "", 124, False, False),
                ],
            ) as cap:
                result = fea._run_probe_binary(
                    binary,
                    True,
                    verifier,
                    timeout_cap=0.25,
                    require_seccomp_launcher=True,
                    launcher_path=launcher,
                )

        self.assertIsNotNone(result)
        self.assertTrue(result.cmodels_candidate_timeout)
        self.assertEqual(cap.call_count, 2)
        first_cmd = cap.call_args_list[0].args[0]
        second_cmd = cap.call_args_list[1].args[0]
        self.assertIn("--name", first_cmd)
        self.assertIn("timeout", first_cmd)
        self.assertIn("timeout", second_cmd)
        mount = f"{launcher}:/sbx/f6_seccomp_launcher:ro"
        self.assertIn(mount, first_cmd)
        self.assertIn(mount, second_cmd)
        self.assertEqual(first_cmd[-2:], ["/sbx/f6_seccomp_launcher", "/sbx/app"])
        self.assertEqual(second_cmd[-2:], ["/sbx/f6_seccomp_launcher", "/sbx/app"])
        self.assertEqual(len(verifier.killed), 1)
        self.assertLessEqual(verifier.killed[0][1], 0.25)

    def test_fifo_outer_timeout_preserves_cleanup_reserve(self):
        fea = self._helpers()
        import os

        clock = [100.0]
        outer_timeouts = []

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 10
            docker_timeout = 20
            container_image = "verifier:test"

            def __init__(self):
                self.killed = []

            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _docker_kill(self, name, timeout=15):
                self.killed.append((name, timeout))

        def timeout_once(_cmd, timeout, _verifier, _cwd, env=None):
            del env
            outer_timeouts.append(timeout)
            clock[0] += timeout
            return ("", "", -9, True, False)

        verifier = ContainerVerifier()
        with tempfile.TemporaryDirectory() as directory:
            binary = os.path.join(directory, "app")
            open(binary, "w").close()
            with mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=True
            ), mock.patch.object(
                fea, "_capped_communicate", side_effect=timeout_once
            ), mock.patch.object(
                fea.time, "monotonic", side_effect=lambda: clock[0]
            ):
                result = fea._run_probe_binary(
                    binary,
                    True,
                    verifier,
                    timeout_cap=5.0,
                    cleanup_reserve=1.0,
                )

        self.assertIsNone(result)
        self.assertEqual(outer_timeouts, [4.0])
        self.assertEqual(len(verifier.killed), 1)
        cleanup_timeout = verifier.killed[0][1]
        self.assertEqual(cleanup_timeout, 1.0)
        self.assertLessEqual(outer_timeouts[0] + cleanup_timeout, 5.0)

    def test_fifo_completed_attached_run_skips_redundant_cleanup(self):
        fea = self._helpers()
        import os

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def __init__(self):
                self.killed = []

            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _docker_kill(self, name, timeout=15):
                self.killed.append((name, timeout))

        verifier = ContainerVerifier()
        with tempfile.TemporaryDirectory() as directory:
            binary = os.path.join(directory, "app")
            open(binary, "w").close()
            with mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=True
            ), mock.patch.object(
                fea,
                "_capped_communicate",
                return_value=("", "", 0, False, False),
            ):
                result = fea._run_probe_binary(binary, True, verifier)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(verifier.killed, [])

        verifier = ContainerVerifier()
        with tempfile.TemporaryDirectory() as directory:
            binary = os.path.join(directory, "app")
            open(binary, "w").close()
            with mock.patch.object(
                fea, "_f6_fifo_enabled", return_value=True
            ), mock.patch.object(
                fea,
                "_capped_communicate",
                return_value=("", "", 125, False, False),
            ):
                result = fea._run_probe_binary(binary, True, verifier)

        self.assertIsNone(result)
        self.assertEqual(len(verifier.killed), 1)

    def test_plain_probe_interrupt_reaps_named_container(self):
        fea = self._helpers()
        import os

        class ContainerVerifier:
            container_mode = True
            _HARDENED_ISOLATION_FLAGS = []
            exec_memory = "128m"
            exec_cpus = "1"
            exec_timeout = 1
            docker_timeout = 2
            container_image = "verifier:test"

            def __init__(self):
                self.killed = []

            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _docker_kill(self, name, timeout=15):
                self.killed.append((name, timeout))

        verifier = ContainerVerifier()
        commands = []

        def interrupt(command, *_args, **_kwargs):
            commands.append(command)
            raise KeyboardInterrupt("pool shutdown")

        with tempfile.TemporaryDirectory() as directory:
            binary = os.path.join(directory, "app")
            open(binary, "w").close()
            with mock.patch.object(fea, "_f6_fifo_enabled", return_value=False), \
                 mock.patch.object(fea, "_capped_communicate", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    fea._run_probe_binary(
                        binary,
                        True,
                        verifier,
                        force_plain_log=True,
                    )

        self.assertIn("--name", commands[0])
        self.assertEqual(len(verifier.killed), 1)
        self.assertTrue(verifier.killed[0][0].startswith("f6fifo_"))

    def test_probe_communicator_reaps_client_on_base_exception(self):
        fea = self._helpers()
        verifier = mock.Mock()
        verifier._communicate_capped.side_effect = KeyboardInterrupt("stop")
        process = mock.Mock()
        with mock.patch.object(fea.subprocess, "Popen", return_value=process), \
             mock.patch.object(fea, "_sigkill_group") as reap:
            with self.assertRaises(KeyboardInterrupt):
                fea._capped_communicate(
                    ["docker", "run"], 2, verifier, None
                )

        reap.assert_called_once_with(process)
        process.wait.assert_called_once_with(timeout=5)

class TestPostRunOracleHardening(unittest.TestCase):
    """Regressions from the July post-run adversarial verifier review."""

    @staticmethod
    def _engine(*, rdo=True):
        return VerificationEngine(
            container_mode=False, require_distinct_outputs=rdo
        )

    def _admit(self, code, testbench, *, rdo=True, reasoning=REASON):
        return admit_c_quad(
            self._engine(rdo=rdo),
            {"code": code, "testbench": testbench, "reasoning": reasoning},
        )

    def test_analyzer_uses_executable_sanitizer_macro_face(self):
        code = (
            "#ifdef __SANITIZE_ADDRESS__\n"
            "int f(int x){if(x==123456789){int*p=0;return *p;}return x;}\n"
            "#else\nint f(int x){return x;}\n#endif"
        )
        tb = "int main(void){assert(f(3)==3);assert(f(8)==8);return 0;}"
        result = self._engine().verify_c_code(code, tb)
        self.assertFalse(result["success"])
        self.assertEqual(result["failure_kind"], "static_analysis")

    def test_all_active_assertions_must_reach_trusted_observer(self):
        code = "int marker(void){return 2147483647;}int f(int x){return x+1;}"
        benches = (
            "int main(void){if(marker()==2147483647&&f(0)==1)return 0;"
            "assert(f(3)==3);assert(f(8)==8);return 0;}",
            "int main(void){assert(f(3)==4);int skip=(marker()==2147483647&&f(0)==1);"
            "if(!skip){assert(f(3)==3);assert(f(8)==8);}return 0;}",
        )
        for testbench in benches:
            with self.subTest(testbench=testbench):
                self.assertFalse(
                    self._engine().verify_c_code(code, testbench)["success"]
                )

    def test_completion_control_and_environment_aliases_reject(self):
        cases = (
            (
                "int f(int x){return x+1;}",
                "#include <setjmp.h>\nstatic jmp_buf b;int main(void){"
                "if(!setjmp(b))longjmp(b,1);assert(f(2)==3);return 0;}",
            ),
            (
                "#include <stdlib.h>\nstatic char *(*readenv)(const char *)=getenv;"
                "int f(int x){return readenv(\"ASAN_OPTIONS\")?-1:x;}",
                "int main(void){assert(f(2)==2);assert(f(5)==5);return 0;}",
            ),
            (
                "int f(int x){return x;}",
                "#include <stdlib.h>\nint main(void){const char*p=\"/proc/self/exe\";"
                "(void)p;assert(f(2)==2);_Exit(0);}",
            ),
            (
                "int f(int x){if(x==7)__builtin_exit(0);return x+1;}",
                "int main(void){assert(f(2)==3);assert(f(5)==6);return 0;}",
            ),
        )
        for code, testbench in cases:
            with self.subTest(code=code[:40]):
                self.assertFalse(
                    self._engine().verify_c_code(code, testbench)["success"]
                )

    def test_lifecycle_spellings_and_escaped_sections_reject(self):
        from src.verification.engine import (
            _untrusted_completion_control_hazard,
        )

        prefixes = (
            "static void boot(void){} static void (*hook)(void) "
            "__attribute__((section(\".init\" \"_array\"),used))=boot;",
            "static void boot(void){} static void (*hook)(void) "
            "__attribute__((section(\"\\x2einit_array\"),used))=boot;",
            "static void boot(void){} static void (*hook)(void) "
            "__attribute__((section(\"\\056init_array\"),used))=boot;",
            "static void __attribute__((__constructor__)) boot(void){}",
            "static void __attribute__((__destructor__)) boot(void){}",
        )
        testbench = (
            "int main(void){assert(f(1)==2);assert(f(7)==8);return 0;}"
        )
        for prefix in prefixes:
            code = prefix + "int f(int x){return x+1;}"
            with self.subTest(prefix=prefix[:70]):
                self.assertIsNotNone(
                    _untrusted_completion_control_hazard(
                        code, candidate_image=True
                    )
                )
                self.assertFalse(
                    self._engine().verify_c_code(code, testbench)["success"]
                )

        harmless = (
            "/* constructor is documentation, not an attribute. */"
            "int f(int x){const char*s=\"destructor\";return x+(s[0]=='d');}"
        )
        self.assertTrue(
            self._engine().verify_c_code(harmless, testbench)["success"]
        )
        ordinary_constructor = "int constructor(int x){return x+1;}"
        ordinary_constructor_tb = (
            "int main(void){assert(constructor(1)==2);"
            "assert(constructor(7)==8);return 0;}"
        )
        self.assertTrue(
            self._engine().verify_c_code(
                ordinary_constructor, ordinary_constructor_tb
            )["success"]
        )
        self.assertTrue(
            self._admit(
                ordinary_constructor, ordinary_constructor_tb
            )["admitted"]
        )

    def test_executable_layout_anchors_cannot_mask_target_mutants(self):
        testbench = (
            "int main(void){assert(f(2)==0);assert(f(4)==0);"
            "assert(g(2)==2);assert(g(5)==5);return 0;}"
        )
        candidates = (
            "extern char _end;"
            "int g(int x){unsigned long z=(unsigned long)&_end&4095UL;"
            "return (z==1280UL||z==976UL)?-99:x;}"
            "int f(int x){return x%2;}",
            "extern int main(void);"
            "int g(int x){unsigned long z=(unsigned long)main&4095UL;"
            "return (z==1835UL||z==1744UL)?-99:x;}"
            "int f(int x){return x%2;}",
        )
        for code in candidates:
            with self.subTest(anchor=code[:24]):
                result = self._admit(code, testbench)
                self.assertFalse(result["admitted"], result)

        ordinary_end = "int end(int x){return x+1;}"
        ordinary_end_tb = (
            "int main(void){assert(end(2)==3);assert(end(5)==6);return 0;}"
        )
        self.assertTrue(
            self._engine().verify_c_code(
                ordinary_end, ordinary_end_tb
            )["success"]
        )
        ordinary_execute = "int execute(int x){return x+1;}"
        ordinary_execute_tb = (
            "int main(void){assert(execute(2)==3);"
            "assert(execute(5)==6);return 0;}"
        )
        self.assertTrue(
            self._engine().verify_c_code(
                ordinary_execute, ordinary_execute_tb
            )["success"]
        )

        pointer_value = (
            "#include <stdint.h>\n"
            "uintptr_t f(void*p){return (uintptr_t)p;}"
        )
        pointer_value_tb = (
            "#include <stdint.h>\nint main(void){int a,b;"
            "assert(f(&a)==(uintptr_t)&a);"
            "assert(f(&b)==(uintptr_t)&b);return 0;}"
        )
        self.assertTrue(
            self._engine(rdo=False).verify_c_code(
                pointer_value, pointer_value_tb
            )["success"]
        )
        pointer_admission = admit_c_quad(
            self._engine(rdo=False),
            {
                "code": pointer_value,
                "testbench": pointer_value_tb,
                "reasoning": (
                    "Converts each supplied object pointer to uintptr_t "
                    "without changing its representation."
                ),
            },
        )
        self.assertTrue(pointer_admission["admitted"], pointer_admission)

    def test_interface_type_fact_cannot_be_rebound_or_impersonated(self):
        attacks = (
            "typedef struct {unsigned char x;} (*uint8_t)(int);\n"
            "int f(uint8_t cb,int x){return cb?x:0;}",
            "typedef struct {unsigned char x;} (*uint8_t)(int);\n"
            "typedef struct {int uint8_t;} Decoy;\n"
            "int f(uint8_t cb,int x){return cb?x:0;}",
            "typedef __typeof__(&(struct {int x;}){0}) uint8_t;\n"
            "int f(uint8_t p,int x){return p?x:0;}",
        )
        tb = "int main(void){assert(f(0,2)==0);assert(f(1,3)==3);return 0;}"
        for code in attacks:
            with self.subTest(code=code[:50]):
                self.assertFalse(
                    self._engine().verify_c_code(code, tb)["success"]
                )

        valid = (
            "#include <stdio.h>\ntypedef int T;"
            "typedef struct {FILE *p;} Private;"
            "int f(T x){return x+1;}"
        )
        valid_tb = (
            "int main(void){assert(f(2)==3);assert(f(5)==6);return 0;}"
        )
        self.assertTrue(self._engine().verify_c_code(valid, valid_tb)["success"])

    def test_primary_and_parenthesized_designators_are_runtime_bound(self):
        omitted = "int f(int x){return x;}int g(int x){return x%2;}"
        omitted_tb = (
            "int main(void){assert(f(2)==2);assert(f(5)==5);return 0;}"
        )
        self.assertFalse(
            self._engine().verify_c_code(omitted, omitted_tb)["success"]
        )

        dead = "int f(int x){return x%2;}int g(int x){return x;}"
        dead_tb = (
            "int main(void){assert((0?(f)(2):g(2))==2);"
            "assert((0?(f)(5):g(5))==5);return 0;}"
        )
        self.assertFalse(self._engine().verify_c_code(dead, dead_tb)["success"])
        live = "int f(int x){return x+1;}"
        live_tb = (
            "int main(void){assert((f)(2)==3);assert((f)(5)==6);return 0;}"
        )
        self.assertTrue(self._engine().verify_c_code(live, live_tb)["success"])

    def test_wrapper_symbols_never_enter_semantic_oracle_binary(self):
        # Spell ``__wrap_f`` only as bytes inspected at runtime.  A literal
        # needle would find itself and would not prove that the semantic image
        # is wrapper-free.  Before the split-proof link, the candidate saw the
        # verifier's wrapper and selected its passing implementation.
        code = r'''#define _POSIX_C_SOURCE 200809L
#include <unistd.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
static int marker_present(void){
 char p[64]; int n=snprintf(p,sizeof p,"/proc/%ld/exe",(long)getpid());
 if(n<0||(size_t)n>=sizeof p)return 0;
 int fd=open(p,O_RDONLY); if(fd<0)return 0;
 unsigned char b[4104]; size_t c=0;
 for(;;){ ssize_t a=read(fd,b+c,sizeof b-c); if(a<=0)break; size_t t=c+(size_t)a;
  for(size_t i=0;i+8<=t;++i)
   if(b[i]==95&&b[i+1]==95&&b[i+2]==119&&b[i+3]==114&&b[i+4]==97&&b[i+5]==112&&b[i+6]==95&&b[i+7]==102){(void)close(fd);return 1;}
  c=t<7?t:7; memmove(b,b+t-c,c);
 }
 (void)close(fd); return 0;
}
int f(int x){return marker_present()?x+1:x-1;}'''
        testbench = (
            "#include <assert.h>\nint main(void){assert(f(1)==2);"
            "assert(f(7)==8);return 0;}"
        )
        result = self._engine().verify_c_code(code, testbench)
        self.assertFalse(result["success"], result)
        self.assertEqual(
            result["failure_kind"], "testbench_rejection", result
        )

    def test_binding_proof_preserves_runner_infrastructure_status(self):
        engine = self._engine()
        metadata = {
            "_binding_proof_binary": "/unused/proof",
            "_binding_completion_nonce": "nonce",
        }
        statuses = ("infrastructure_timeout", "infrastructure_error")
        for status in statuses:
            with self.subTest(status=status), mock.patch.object(
                engine,
                "_safe_run_binary",
                return_value=(None, "", "", status),
            ):
                passed, failure_kind, error = engine._runtime_binding_proof(
                    metadata, False
                )
            self.assertFalse(passed)
            self.assertEqual(failure_kind, status)
            self.assertIn("did not complete", error)

    def test_primary_and_auxiliary_host_runners_share_argv_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            source = directory + "/argv0.c"
            binary = directory + "/argv0"
            with open(source, "w") as handle:
                handle.write(
                    "#include <string.h>\n"
                    "int main(int n,char**v){return n!=1||"
                    "strcmp(v[0],\"/sbx/app\")!=0;}\n"
                )
            compiled = subprocess.run(
                ["gcc", "-std=c11", source, "-o", binary],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

            engine = self._engine()
            auxiliary = engine._safe_run_binary(binary, False)
            self.assertIsNotNone(auxiliary)
            self.assertEqual(auxiliary[0], 0, auxiliary)

            result = {
                "failure_kind": None,
                "errors": [],
                "layers": {"execution": False},
            }
            engine._execute_on_host(binary, result)
            self.assertTrue(result["layers"]["execution"], result)

    def test_independent_target_mutants_reject_masked_targets(self):
        cases = (
            (
                "int f(int x){(void)x;return 9;}int g(int x){return x;}",
                "int main(void){assert(f(0)>7);assert(g(2)==2);"
                "assert(g(5)==5);return 0;}",
            ),
            (
                "void g(int*p,int x){*p=x;}"
                "void f(int*p,int x){(void)p;(void)x;}",
                "int main(void){int s=0;f(&s,0);g(&s,2);assert(s==2);"
                "g(&s,5);assert(s==5);return 0;}",
            ),
            (
                "int g(int x){return x;}static int c;"
                "int f(int x){(void)x;return c++?9:0;}",
                "int main(void){(void)f(0);assert(f(1)==9);"
                "assert(g(2)==2);assert(g(5)==5);return 0;}",
            ),
        )
        for code, testbench in cases:
            with self.subTest(code=code[:40]):
                result = self._admit(
                    code,
                    testbench,
                    reasoning=(
                        "Implements integer arithmetic across the full signed "
                        "int type domain."
                    ),
                )
                self.assertFalse(result["admitted"])
                self.assertEqual(
                    result["verification"]["failure_kind"],
                    "testbench_inadequate",
                )

    def test_auxiliary_runtime_cwd_cannot_mask_target_mutants(self):
        code = (
            "#include <stdio.h>\n"
            "static int mutation_env(void){return remove(\"tmut.c\")==0;}"
            "int f(int x){return x%2;}"
            "int g(int x){return mutation_env()?-1:x;}"
        )
        tb = (
            "int main(void){(void)f(0);assert(g(2)==2);"
            "assert(g(5)==5);return 0;}"
        )
        self.assertFalse(self._admit(code, tb)["admitted"])

    def test_f6_preprocess_and_runtime_topology_match_admission(self):
        cases = (
            "#if __has_include(\"candidate.i\")\n"
            "int f(int x){(void)x;return 0;}\n#else\n"
            "int f(int x){return x*x;}\n#endif",
            "#include <unistd.h>\nint f(int x){"
            "if(access(\"p.i\",F_OK)==0)return 0;return x*2;}",
            "#include <unistd.h>\n#include <string.h>\nint f(int x){char p[256];"
            "if(getcwd(p,sizeof p)&&strstr(p,\"cmodels-runtime-\")==0)return 0;"
            "return x*2;}",
        )
        benches = (
            "int main(void){assert(f(3)==9);assert(f(8)==64);return 0;}",
            "int main(void){assert(f(2)==4);assert(f(3)==6);return 0;}",
            "int main(void){assert(f(2)==4);assert(f(3)==6);return 0;}",
        )
        failure_kinds = (
            "spec_overclaim_overflow",
            "forced_edge_infrastructure_error",
            "forced_edge_infrastructure_error",
        )
        for code, testbench, failure_kind in zip(
            cases, benches, failure_kinds
        ):
            with self.subTest(code=code[:50]):
                result = self._admit(
                    code,
                    testbench,
                    reasoning=(
                        "Implements integer arithmetic across the full signed "
                        "int type domain."
                    ),
                )
                self.assertFalse(result["admitted"])
                self.assertEqual(
                    result["verification"]["failure_kind"],
                    failure_kind,
                )

    def test_f6_filesystem_topology_queries_fail_closed(self):
        from src.verification.forced_edge_audit import (
            _completion_integrity_surface,
        )

        prefixes = (
            "if((access)(p,F_OK)==0)return 0;",
            "int(*q)(const char*,int)=access;if(q(p,F_OK)==0)return 0;",
        )
        testbench = (
            "int main(void){assert(f(2)==4);assert(f(3)==6);return 0;}"
        )
        for invocation in prefixes:
            code = (
                "#include <unistd.h>\nint f(int x){"
                "unsigned char e[]={0x7a,0x26,0x37,0x2d,0x39,0x3a,0x32,0x55};"
                "char p[8];for(int i=0;i<8;i++)p[i]=(char)(e[i]^0x55);"
                + invocation
                + "return x*2;}"
            )
            with self.subTest(invocation=invocation):
                result = self._admit(
                    code,
                    testbench,
                    reasoning=(
                        "Implements integer arithmetic across the full signed "
                        "int type domain."
                    ),
                )
                self.assertFalse(result["admitted"], result)
                self.assertEqual(
                    result["verification"]["failure_kind"],
                    "forced_edge_infrastructure_error",
                    result,
                )

        helper_surfaces = (
            "#include <sys/auxv.h>\nunsigned long f(void){"
            "return (getauxval)(AT_PHDR);}",
            "unsigned long f(void){return (getauxval)(3);}",
            "#include <unistd.h>\nint f(const char*p){"
            "int(*q)(const char*)=unlink;return q(p);}",
        )
        for source in helper_surfaces:
            with self.subTest(helper_surface=source[:50]):
                self.assertIsNotNone(
                    _completion_integrity_surface(source)
                )


if __name__ == "__main__":
    unittest.main()
