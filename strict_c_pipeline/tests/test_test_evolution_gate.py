"""Phase 3 (evolvecoder_test_evolution_20260702): admit_c_quad wiring.

The test-evolution gate is post-oracle, admit-path, REJECT-ONLY, and default-OFF
(behind STRICT_C_TEST_EVOLUTION). Hermetic: the evolution loop is patched, so no
gcc/Docker is needed to test the wiring + the fail-closed/fail-open behaviors.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.verification import engine as eng
from src.verification import test_evolution as te


_REAL_PREPROCESS_CODE = eng._compiler_preprocessed_code
_REAL_PREPROCESS_TESTBENCH = eng._compiler_preprocessed_testbench


def _admitted_result():
    return {
        "admitted": True,
        "verification": {"success": True, "errors": []},
    }


def _rejected_result():
    return {
        "admitted": False,
        "verification": {"success": False, "failure_kind": "compilation",
                         "errors": ["boom"]},
    }


_QUAD = {"code": "int square(int n){ return n*n; }",
         "reasoning": "r",
         "testbench": (
             "int square(int); "
             "int main(void){return square(2) == 4 ? 0 : 1;}"
         )}


class TestTestEvolutionGate(unittest.TestCase):
    def setUp(self):
        # Hermetic wiring tests supply compiler signatures explicitly. Keep
        # their active views identity-shaped; dedicated tests below exercise
        # the real GCC preprocessing path end to end.
        code_patch = mock.patch.object(
            eng,
            "_compiler_preprocessed_code",
            side_effect=lambda code, _verifier: code,
        )
        testbench_patch = mock.patch.object(
            eng,
            "_compiler_preprocessed_testbench",
            side_effect=lambda _code, testbench, _verifier, _signatures=None: testbench,
        )
        code_patch.start()
        testbench_patch.start()
        self.addCleanup(code_patch.stop)
        self.addCleanup(testbench_patch.stop)

    def test_default_off_is_identity(self):
        env = {k: v for k, v in os.environ.items() if k != "STRICT_C_TEST_EVOLUTION"}
        with mock.patch.dict(os.environ, env, clear=True):
            result = _admitted_result()
            out = eng._apply_test_evolution_gate(
                _QUAD, _QUAD["code"], _QUAD["testbench"], result, verifier=object())
        self.assertEqual(out, result, "unset flag must be a strict no-op")

    def test_false_like_and_unknown_flags_are_identity_without_preprocessing(self):
        for flag in ("", "0", "false", "off", "no", " FALSE ", "\tOff\n", "typo", "2"):
            with self.subTest(flag=flag), mock.patch.dict(
                os.environ, {"STRICT_C_TEST_EVOLUTION": flag}, clear=True
            ), mock.patch.object(eng, "_compiler_defined_signatures") as signatures:
                original = _admitted_result()
                result = eng._apply_test_evolution_gate(
                    _QUAD, _QUAD["code"], _QUAD["testbench"], original,
                    verifier=mock.Mock(spec=eng.VerificationEngine),
                )
                self.assertIs(result, original)
                signatures.assert_not_called()

    def test_explicit_true_values_enable_the_gate(self):
        for flag in ("1", "true", "yes", "on", " TRUE ", "\tOn\n"):
            with self.subTest(flag=flag), mock.patch.dict(
                os.environ, {"STRICT_C_TEST_EVOLUTION": flag}, clear=True
            ), mock.patch.object(
                eng, "_compiler_defined_signatures", return_value=[]
            ) as signatures:
                result = eng._apply_test_evolution_gate(
                    _QUAD, _QUAD["code"], _QUAD["testbench"], _admitted_result(),
                    verifier=mock.Mock(spec=eng.VerificationEngine),
                )
                signatures.assert_called_once()
                self.assertIn("test_evolution", result)

    def test_reject_only_does_not_touch_an_already_rejected_result(self):
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(te, "evolve_and_discriminate") as ev:
            rejected = _rejected_result()
            out = eng._apply_test_evolution_gate(
                _QUAD, _QUAD["code"], _QUAD["testbench"], rejected, verifier=object())
        ev.assert_not_called()
        self.assertEqual(out, rejected)

    def test_discriminated_flips_admit_to_reject(self):
        disc = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "evidence_kind": "generic_ubsan",
            "discriminated": True,
            "evolved_input": (46341,),
            "ub_kind": "signed integer overflow",
            "rounds_run": 1,
            "coverage_complete": True,
            "probe_telemetry": {
                "requested": 1,
                "clear": 0,
                "findings": 1,
                "inconclusive": 0,
                "unassessed": 0,
                "stopped_conclusively": True,
            },
        }
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(te, "evolve_and_discriminate", return_value=disc):
            out = eng._apply_test_evolution_gate(
                _QUAD, _QUAD["code"], _QUAD["testbench"], _admitted_result(),
                verifier=object())
        self.assertFalse(out["admitted"])
        self.assertEqual(out["verification"]["failure_kind"], "test_evolution_discriminated")
        self.assertEqual(out["test_evolution"], disc)
        self.assertTrue(any("46341" in e for e in out["verification"]["errors"]))

    def test_capped_round_budget_still_rejects_on_conclusive_finding(self):
        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            del code, verifier, stop_when, deadline, allow_sigfpe_indices
            if telemetry is not None:
                telemetry.setdefault("clear", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["findings"] = telemetry.get("findings", 0) + 1
                telemetry["unassessed"] = (
                    telemetry.get("unassessed", 0) + len(blocks) - 1
                )
                telemetry["stopped_conclusively"] = True
            return ["runtime error: signed integer overflow"]

        requested = te._MAX_EVOLUTION_ROUNDS + 100
        with mock.patch.dict(
            os.environ,
            {
                "STRICT_C_TEST_EVOLUTION": "1",
                "STRICT_C_TEST_EVOLUTION_ROUNDS": str(requested),
            },
        ), mock.patch.object(
            eng,
            "_compiler_defined_signatures",
            return_value=["int square(int n)"],
        ), mock.patch.object(
            te, "_unary_negative_rows", return_value=[]
        ), mock.patch.object(
            te, "evolve_inputs", return_value=[(46_341,)]
        ), mock.patch.object(
            te, "_probe_many", side_effect=fake_probe_many
        ):
            out = eng._apply_test_evolution_gate(
                _QUAD,
                _QUAD["code"],
                _QUAD["testbench"],
                _admitted_result(),
                verifier=object(),
            )

        marker = out["test_evolution"]
        self.assertFalse(out["admitted"], out)
        self.assertEqual(
            out["verification"]["failure_kind"],
            "test_evolution_discriminated",
        )
        self.assertTrue(marker["coverage_complete"], marker)
        self.assertEqual(marker["probe_telemetry"].get("coverage_gaps", 0), 0)
        self.assertEqual(
            marker["probe_telemetry"]["rounds_truncated"],
            requested - te._MAX_EVOLUTION_ROUNDS,
        )

    def test_malformed_discrimination_marker_fails_open(self):
        malformed = {
            "discriminated": True,
            "evolved_input": (46341,),
            "ub_kind": "candidate-provided text",
            "rounds_run": 1,
        }
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(
                 te, "evolve_and_discriminate", return_value=malformed
             ):
            out = eng._apply_test_evolution_gate(
                _QUAD,
                _QUAD["code"],
                _QUAD["testbench"],
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertTrue(out["verification"]["success"])
        self.assertEqual(out["test_evolution"], malformed)

    def test_not_discriminated_stays_admitted_and_carries_marker(self):
        clear = {"discriminated": False, "evolved_input": None, "ub_kind": None,
                 "rounds_run": 2}
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(te, "evolve_and_discriminate", return_value=clear):
            out = eng._apply_test_evolution_gate(
                _QUAD, _QUAD["code"], _QUAD["testbench"], _admitted_result(),
                verifier=object())
        self.assertTrue(out["admitted"])
        self.assertEqual(out["test_evolution"], clear)

    def test_unresolved_target_skips_without_probing_a_helper(self):
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng, "_compiler_defined_signatures", return_value=[]
             ), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 side_effect=AssertionError("unresolved target must not be probed"),
             ):
            out = eng._apply_test_evolution_gate(
                _QUAD,
                _QUAD["code"],
                _QUAD["testbench"],
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(
            out["test_evolution"],
            te.inapplicable_marker("unresolved_target_signature"),
        )

    def test_gate_targets_called_function_not_later_static_helper(self):
        code = (
            "int public_target(int n){ return n; }\n"
            "static int later_helper(int n){ return n + 1; }"
        )
        bench = (
            "#include <assert.h>\n"
            "int public_target(int);\n"
            "int main(void){ assert(public_target(2) == 2); return 0; }"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int public_target(int n)"],
             ), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 return_value=marker,
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD,
                code,
                bench,
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(evolve.call_args.args[2], "int public_target(int n)")

    def test_multiple_called_interfaces_are_ambiguous_and_skipped(self):
        code = (
            "int first(int n){ return n; }\n"
            "int second(int n){ return n + 1; }"
        )
        bench = (
            "#include <assert.h>\n"
            "int first(int); int second(int);\n"
            "int main(void){ assert(first(2) == 2); "
            "assert(second(2) == 3); return 0; }"
        )
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int first(int n)", "int second(int n)"],
             ), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 side_effect=AssertionError("ambiguous targets must not be probed"),
             ):
            out = eng._apply_test_evolution_gate(
                _QUAD,
                code,
                bench,
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(
            out["test_evolution"],
            te.inapplicable_marker("unresolved_target_signature"),
        )

    def test_macro_defined_target_uses_compiler_signature_not_helper(self):
        code = (
            "#define TARGET_IMPL int target(int x){return x;}\n"
            "TARGET_IMPL\n"
            "int dummy;\n"
            "int helper(int x){return x*x;}"
        )
        bench = (
            "#include <assert.h>\n"
            "int target(int);\n"
            "int main(void){ assert(target(2) == 2); return 0; }"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        verifier = eng.VerificationEngine(container_mode=False)
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 return_value=marker,
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD,
                code,
                bench,
                _admitted_result(),
                verifier=verifier,
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(evolve.call_args.args[2], "int target(int x)")

    def test_inactive_duplicate_definition_cannot_make_target_ambiguous(self):
        code = (
            "#if 0\n"
            "int f(int x){return x;}\n"
            "#endif\n"
            "int f(int x){if(x==46342)return x*x;return x;}"
        )
        bench = (
            "#include <assert.h>\n"
            "int f(int);\n"
            "int main(void){ assert(f(2) == 2); return 0; }"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        verifier = eng.VerificationEngine(container_mode=False)
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 return_value=marker,
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD,
                code,
                bench,
                _admitted_result(),
                verifier=verifier,
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(evolve.call_args.args[2], "int f(int x)")

    def test_singleton_function_pointer_target_remains_resolvable(self):
        code = "int square(int n){ return n*n; }"
        bench = (
            "#include <assert.h>\n"
            "int square(int);\n"
            "int main(void){ int (*p)(int) = square; "
            "assert(p(2) == 4); return 0; }"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 return_value=marker,
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD,
                code,
                bench,
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(evolve.call_args.args[2], "int square(int n)")

    def test_function_pointer_target_requires_one_stable_reaching_binding(self):
        signatures = ["int good(int x)"]
        positive = (
            "int main(void){int (*p)(int)=good;return p(1);}",
            "int main(void){int (*p)(int);p=good;return (*p)(1);}",
            "int main(void){int(*p)(int)=&good;return p(1);}",
        )
        for bench in positive:
            with self.subTest(kind="stable", bench=bench):
                self.assertEqual(
                    eng._bound_called_signatures(signatures, bench),
                    signatures,
                )

        ambiguous = (
            # A later external target reaches the call; the old any-assignment
            # scan incorrectly credited ``good``.
            "int main(void){int (*p)(int)=good;p=external;return p(1);}",
            # Even when ``good`` is the last lexical assignment, reassignment
            # makes the points-to claim non-singleton.
            "int main(void){int (*p)(int)=external;p=good;return p(1);}",
            "int main(void){int (*p)(int)=good;p=good;return p(1);}",
            "int main(void){int (*p)(int);p(1);p=good;return 0;}",
            "int main(int flag){int (*p)(int);if(flag)p=good;return p(1);}",
            "int main(void){int (*p)(int)=good;int (**q)(int)=&p;return p(1);}",
        )
        for bench in ambiguous:
            with self.subTest(kind="ambiguous", bench=bench):
                self.assertEqual(
                    eng._bound_called_signatures(signatures, bench),
                    [],
                )

    def test_compiler_active_testbench_excludes_inactive_direct_decoy(self):
        code = (
            "int bad(int x){return x*x;}\n"
            "int good(int x){return x;}"
        )
        bench = (
            "int main(void){\n"
            "#if 0\n"
            "return bad(1);\n"
            "#endif\n"
            "int (*p)(int)=good;return p(1)!=1;}"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        verifier = eng.VerificationEngine(container_mode=False)
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_preprocessed_code",
                 wraps=_REAL_PREPROCESS_CODE,
             ), \
             mock.patch.object(
                 eng,
                 "_compiler_preprocessed_testbench",
                 wraps=_REAL_PREPROCESS_TESTBENCH,
             ), \
             mock.patch.object(
                 te, "evolve_and_discriminate", return_value=marker
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD, code, bench, _admitted_result(), verifier=verifier
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(evolve.call_args.args[2], "int good(int x)")
        active_testbench = evolve.call_args.args[1]
        self.assertNotIn("bad", eng._called_in_executable(active_testbench))
        self.assertTrue(
            eng._calls_defined_via_function_pointer(active_testbench, {"good"})
        )

    def test_compiler_active_testbench_excludes_inactive_seed_call(self):
        code = "long f(long x){return x+10;}"
        bench = (
            "long f(long);\n"
            "int main(void){\n"
            "#if 0\n"
            "return f(9223372036854775800L)!=0;\n"
            "#endif\n"
            "return f(1)!=11;}"
        )
        marker = {
            "applicable": True,
            "applicability_mode": "generic_numeric",
            "skip_reason": None,
            "discriminated": False,
        }
        verifier = eng.VerificationEngine(container_mode=False)
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_preprocessed_code",
                 wraps=_REAL_PREPROCESS_CODE,
             ), \
             mock.patch.object(
                 eng,
                 "_compiler_preprocessed_testbench",
                 wraps=_REAL_PREPROCESS_TESTBENCH,
             ), \
             mock.patch.object(
                 te, "evolve_and_discriminate", return_value=marker
             ) as evolve:
            out = eng._apply_test_evolution_gate(
                _QUAD, code, bench, _admitted_result(), verifier=verifier
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(te._bench_seed_inputs(evolve.call_args.args[1], "f"), [(1,)])

    def test_compiler_preprocess_fault_skips_gate(self):
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(
                 eng, "_compiler_preprocessed_testbench", return_value=None
             ), \
             mock.patch.object(
                 te,
                 "evolve_and_discriminate",
                 side_effect=AssertionError("preprocess fault must not probe"),
             ):
            out = eng._apply_test_evolution_gate(
                _QUAD,
                _QUAD["code"],
                _QUAD["testbench"],
                _admitted_result(),
                verifier=object(),
            )

        self.assertTrue(out["admitted"])
        self.assertEqual(
            out["test_evolution"],
            te.inapplicable_marker("unresolved_target_signature"),
        )

    def test_function_pointer_return_signature_keeps_real_name(self):
        signature = "int(*chooser (void)) (int)"

        self.assertEqual(eng._signature_function_name(signature), "chooser")
        self.assertEqual(
            eng._bound_called_signatures(
                [signature],
                "int main(void){return chooser()(2)!=2;}",
            ),
            [signature],
        )

    def test_compiler_signature_accepts_star_in_logical_filename(self):
        verifier = eng.VerificationEngine(container_mode=False)
        filenames = (
            "x*y.c",
            "x:1:NF */ extern long f(long x); /* *",
            "x:1:NF */ extern int evil(int x); /*",
        )

        for filename in filenames:
            with self.subTest(filename=filename):
                self.assertEqual(
                    eng._compiler_defined_signatures(
                        f'#line 42 "{filename}"\n'
                        "int f(int x){return x;}",
                        verifier,
                    ),
                    ["int f(int x)"],
                )

    def test_compiler_signature_uses_oracle_sanitizer_macros(self):
        verifier = eng.VerificationEngine(container_mode=False)
        code = (
            "#ifdef __SANITIZE_ADDRESS__\n"
            "int safe(int x){return x;}\n"
            "#else\n"
            "int unsafe(int x){return x*x;}\n"
            "#endif\n"
        )

        self.assertEqual(
            eng._compiler_defined_signatures(code, verifier),
            ["int safe(int x)"],
        )

    def test_active_testbench_replays_prototype_drop_rung(self):
        verifier = eng.VerificationEngine(container_mode=False)
        code = (
            "typedef struct T{int x;}T;\n"
            "int good(int x){return x;}\n"
            "int bad(int x){return x*x;}\n"
            "int aux(T value){return value.x;}"
        )
        testbench = (
            "typedef struct T{int x;}T;\n"
            "int good(int);\n"
            "int bad(int);\n"
            "int aux(T);\n"
            "#if __LINE__ == 5\n"
            "#define SELECT good\n"
            "#else\n"
            "#define SELECT bad\n"
            "#endif\n"
            "typedef int bridge;\n"
            "int main(void){return SELECT(1)!=1;}"
        )
        signatures = eng._compiler_defined_signatures(code, verifier)
        with mock.patch.object(
            eng,
            "_compiler_preprocessed_testbench",
            wraps=_REAL_PREPROCESS_TESTBENCH,
        ):
            active = eng._compiler_preprocessed_testbench(
                code, testbench, verifier, signatures
            )

        self.assertIsNotNone(active)
        self.assertIn("good", eng._called_in_executable(active))
        self.assertNotIn("bad", eng._called_in_executable(active))

    def test_primary_filter_rejects_untrusted_same_basename_header(self):
        preprocessed = (
            '# 1 "code.c"\n'
            "int own_before;\n"
            '# 1 "/usr/include/code.c" 1 3\n'
            "int injected_header_definition(void){return 1;}\n"
            '# 2 "code.c" 2\n'
            "int own_after;\n"
            '# 1 "/proc/self/cwd/code.c" 1\n'
            "int recursive_primary(void){return 1;}\n"
            '# 3 "code.c" 2\n'
        )

        active = eng._primary_preprocessed_source(
            preprocessed,
            "code.c",
            {"/proc/self/cwd/code.c"},
        )

        self.assertIn("own_before", active)
        self.assertIn("own_after", active)
        self.assertIn("recursive_primary", active)
        self.assertNotIn("injected_header_definition", active)

    def test_source_physical_linemarker_flags_cannot_spoof_filter(self):
        self.assertFalse(
            eng._has_source_physical_line_marker(
                '#line 42 "logical.c"\nint f(int x){return x;}'
            )
        )
        self.assertTrue(
            eng._has_source_physical_line_marker(
                '# 1 \\\n+                "logical.c" 1\nint f(int x){return x;}'
            )
        )

    def test_gate_crash_fails_open(self):
        with mock.patch.dict(os.environ, {"STRICT_C_TEST_EVOLUTION": "1"}), \
             mock.patch.object(
                 eng,
                 "_compiler_defined_signatures",
                 return_value=["int square(int n)"],
             ), \
             mock.patch.object(te, "evolve_and_discriminate",
                               side_effect=RuntimeError("probe blew up")):
            result = _admitted_result()
            out = eng._apply_test_evolution_gate(
                _QUAD, _QUAD["code"], _QUAD["testbench"], result, verifier=object())
        self.assertTrue(out["admitted"], "own-machinery crash must fail OPEN, never reject")


if __name__ == "__main__":
    unittest.main()
