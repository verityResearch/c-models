"""Regression: the F6 forced-edge audit must probe the `long` amplifying boundary (√LONG_MAX class).

codex sample-gen audit (HIGH, 2026-07-02): the taxonomy advertises ("long","mul")=3037000500 to the
teacher (rule-9) but the gate's _AMP magnitude filter is keyed to √INT_MAX, so that boundary was dropped
for EVERY signature — a `long square_long(long n){return n*n;}` overclaiming full-domain safety passed if
its own bench missed 3037000500. The fix makes the single-scalar input battery type-aware: a `long`-typed
signature also gets the long-moderate boundaries (suffixed `L`), while an `int` signature never does.
"""
import sys
import unittest
import shutil
from unittest import mock

sys.path.insert(0, ".")
from src.verification.forced_edge_audit import (  # noqa: E402
    _gen_inputs,
    _AMP_LONG,
    _has_signed_division_surface,
    forced_edge_audit,
)
from src.generation.overflow_taxonomy import RESULT_OVERFLOW_BOUNDARIES  # noqa: E402


class TestF6LongBoundary(unittest.TestCase):
    def test_long_scalar_signature_gets_long_mul_boundary(self):
        """A `long`-return/param function is probed at the ('long','mul') boundary as a long literal."""
        inputs = _gen_inputs("long", [("long", "n")], "square_long")
        fed = [call for call, _key, _block in inputs]
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]   # 3037000500
        self.assertIn(f"{long_mul}L", fed,
                      f"long signature must be probed at {long_mul}L (√LONG_MAX); got {fed}")

    def test_signed_long_scalar_gets_exact_long_min_expression(self):
        inputs = _gen_inputs("long", [("long", "n")], "neg_long")
        long_neg = [row for row in inputs if row[1] == ("long", "neg")]

        self.assertEqual(len(long_neg), 1)
        desc, _key, block = long_neg[0]
        self.assertEqual(desc, "(-9223372036854775807L - 1L)")
        self.assertIn(f"neg_long({desc})", block)

    def test_int_parameter_is_never_fed_long_min_even_with_long_return(self):
        inputs = _gen_inputs("long", [("int", "n")], "widen_neg")

        self.assertFalse(any(key == ("long", "neg") for _desc, key, _block in inputs))

    def test_unsigned_long_parameter_is_not_fed_signed_long_min(self):
        inputs = _gen_inputs("unsigned long", [("unsigned long", "n")], "unsigned_neg")

        self.assertFalse(any(key == ("long", "neg") for _desc, key, _block in inputs))

    def test_int_scalar_signature_is_never_fed_the_long_boundary(self):
        """An `int` signature must NOT receive the out-of-range long boundary (would be an invalid literal)."""
        inputs = _gen_inputs("int", [("int", "n")], "square_int")
        fed = [call for call, _key, _block in inputs]
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]
        self.assertFalse(any(str(long_mul) in call for call in fed),
                         f"int signature must never be fed the long boundary {long_mul}; got {fed}")

    def test_amp_long_is_nonempty_and_above_int_sqrt(self):
        """_AMP_LONG must actually carry the √LONG_MAX-class boundary (guards against an empty filter)."""
        self.assertTrue(_AMP_LONG, "_AMP_LONG unexpectedly empty — the long boundary would never be probed")
        self.assertIn(RESULT_OVERFLOW_BOUNDARIES[("long", "mul")], _AMP_LONG)

    def test_multi_long_signature_gets_long_mul_boundary_on_every_argument(self):
        inputs = _gen_inputs(
            "long", [("long", "a"), ("long", "b")], "mul_long")
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]
        matching = [
            (desc, key, block)
            for desc, key, block in inputs
            if str(long_mul) in desc
        ]

        self.assertTrue(matching, "multi-long battery omitted the long boundary")
        desc, key, block = matching[-1]
        self.assertEqual(key, ("long", "mul"))
        self.assertEqual(desc.count(f"{long_mul}L"), 2)
        self.assertIn(f"mul_long({long_mul}L,{long_mul}L)", block)

    def test_multi_int_signature_never_gets_long_boundary(self):
        inputs = _gen_inputs(
            "int", [("int", "a"), ("int", "b")], "mul_int")
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]

        self.assertFalse(any(str(long_mul) in desc for desc, _key, _block in inputs))

    def test_long_return_does_not_make_int_arguments_accept_long_values(self):
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]
        unary = _gen_inputs("long", [("int", "x")], "widen")
        binary = _gen_inputs(
            "long", [("int", "a"), ("int", "b")], "widen_mul")

        self.assertFalse(any(str(long_mul) in row[0] for row in unary))
        self.assertFalse(any(str(long_mul) in row[0] for row in binary))

    def test_mixed_signature_keeps_narrow_argument_representable(self):
        long_mul = RESULT_OVERFLOW_BOUNDARIES[("long", "mul")]
        inputs = _gen_inputs(
            "long", [("long", "wide"), ("int", "narrow")], "mixed")
        matching = [row for row in inputs if str(long_mul) in row[0]]

        self.assertTrue(matching)
        self.assertIn(f"mixed({long_mul}L,1)", matching[0][2])

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_runtime_multi_long_overflow_is_convicted(self):
        findings = forced_edge_audit(
            "long mul_long(long a, long b){ return a * b; }",
            signature="mul_long",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["function"], "mul_long")
        self.assertEqual(findings[0]["boundary_key"], ("long", "mul"))
        self.assertIn("3037000500L", findings[0]["input"])

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_runtime_long_min_unary_overflow_is_convicted(self):
        cases = {
            "negate": "long neg_long(long n){ return -n; }",
            "absolute": "long neg_long(long n){ return n < 0 ? -n : n; }",
        }
        for label, code in cases.items():
            with self.subTest(label=label):
                findings = forced_edge_audit(code, signature="neg_long")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["function"], "neg_long")
                self.assertEqual(findings[0]["boundary_key"], ("long", "neg"))
                self.assertEqual(findings[0]["input"], "(-9223372036854775807L - 1L)")

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_runtime_long_min_safe_identity_remains_clear(self):
        findings = forced_edge_audit(
            "long identity_long(long n){ return n; }",
            signature="identity_long",
        )

        self.assertEqual(findings, [])

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_negative_minimum_rows_require_matching_unary_evidence(self):
        safe_cases = {
            "int decrement": "int f(int x){return x - 1;}",
            "long decrement": "long f(long x){return x - 1;}",
            "unreachable negation": (
                "int f(int x){if(x==0)return -x;return x-1;}"
            ),
        }
        for label, code in safe_cases.items():
            with self.subTest(label=label):
                self.assertEqual(forced_edge_audit(code, signature="f"), [])

        unsafe_cases = {
            "int negation": (
                "int f(int x){return -x;}", ("int", "neg")
            ),
            "long negation": (
                "long f(long x){return -x;}", ("long", "neg")
            ),
            "int multiply by minus one": (
                "int f(int x){return x * -1;}", ("int", "neg")
            ),
            "unary plus": (
                "int f(int x){return -+x;}", ("int", "neg")
            ),
            "parenthesized unary plus": (
                "int f(int x){return -(+x);}", ("int", "neg")
            ),
            "builtin abs": (
                "int f(int x){return __builtin_abs(x);}", ("int", "neg")
            ),
            "builtin labs": (
                "long f(long x){return __builtin_labs(x);}", ("long", "neg")
            ),
        }
        for label, (code, expected_key) in unsafe_cases.items():
            with self.subTest(label=label):
                findings = forced_edge_audit(code, signature="f")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected_key)

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_negative_surface_uses_compiler_active_source(self):
        code = (
            "#if 0\nint f(int x){return -x;}\n#endif\n"
            "int f(int x){return x-1;}"
        )
        active_code = "int f(int x){return x-1;}"

        self.assertEqual(
            forced_edge_audit(
                code, signature="f", active_code=active_code
            ),
            [],
        )

    def test_division_surface_is_scoped_to_selected_target(self):
        code = (
            "int square(int x){return x*x;}"
            "int quotient(int a,int b){return a/b;}"
        )

        self.assertFalse(_has_signed_division_surface(code, "square"))
        self.assertTrue(_has_signed_division_surface(code, "quotient"))

    @unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
    def test_unrelated_helpers_do_not_change_target_overflow_policy(self):
        square_code = (
            "int square(int x){return x*x;}"
            "int quotient(int a,int b){return a/b;}"
        )
        quotient_code = (
            "int quotient(int a,int b){return a/b;}"
            "int square(int x){return x*x;}"
        )

        square = forced_edge_audit(square_code, signature="square")
        quotient = forced_edge_audit(quotient_code, signature="quotient")
        self.assertTrue(square)
        self.assertEqual(square[0]["boundary_key"], ("int", "mul"))
        self.assertTrue(quotient)
        self.assertEqual(quotient[0]["boundary_key"], ("int", "div"))

    def test_incomplete_probe_never_reports_clear(self):
        with mock.patch.dict(
                forced_edge_audit.__globals__,
                {"_PROBE_MANY_DEADLINE_SECONDS": 0.0}):
            deadline = forced_edge_audit(
                "int f(int x){return x*x;}", signature="f"
            )
        self.assertEqual(
            deadline[0]["boundary_key"], "forced_edge_infrastructure_error"
        )
        self.assertIn("deadline", deadline[0]["ub_kind"])

        def compile_failure(_code, blocks, *args, telemetry=None, **kwargs):
            del args, kwargs
            count = len(blocks)
            telemetry.update({
                "requested": count,
                "clear": 0,
                "findings": 0,
                "inconclusive": count,
                "unassessed": 0,
                "compile_failures": 1,
            })
            return [None] * count

        with mock.patch.dict(
                forced_edge_audit.__globals__,
                {"_probe_many": compile_failure}):
            failed = forced_edge_audit(
                "int f(int x){return x*x;}", signature="f"
            )
        self.assertEqual(
            failed[0]["boundary_key"], "forced_edge_infrastructure_error"
        )
        self.assertIn("inconclusive", failed[0]["ub_kind"])

        from src.verification.engine import _forced_edge_overflow_check
        fake_f6 = type(sys)("src.verification.forced_edge_audit")
        fake_f6.forced_edge_audit = mock.Mock(return_value=failed)
        fake_f6._has_sanitizer_evasion = lambda _code: None
        with mock.patch.dict(
                sys.modules,
                {"src.verification.forced_edge_audit": fake_f6}):
            verdict, surfaced = _forced_edge_overflow_check(
                "int f(int x){return x*x;}", "no narrowing"
            )
        self.assertEqual(verdict, "infrastructure_error")
        self.assertEqual(surfaced, failed)

    def test_static_analysis_gap_is_typed_unsupported_not_clear(self):
        from src.verification import forced_edge_audit as audit_module
        from src.verification.engine import _forced_edge_overflow_check

        unsupported_priorities = audit_module._DivisionPriorities(
            unresolved=("signed variable product unmapped",)
        )
        with mock.patch.dict(
                audit_module.forced_edge_audit.__globals__, {
                    "_division_priority_pairs": lambda *_args, **_kwargs: unsupported_priorities,
                    "_gen_inputs": lambda *_args, **_kwargs: audit_module._GeneratedInputs(),
                }):
            findings = audit_module.forced_edge_audit(
                "int f(int x){return x;}", signature="f"
            )

        self.assertEqual(
            findings[0]["boundary_key"], "forced_edge_infrastructure_error"
        )
        self.assertEqual(findings[0]["input"], "forced-edge-analysis-abstention")
        self.assertEqual(findings[0]["analysis_status"], "unsupported")

        fake_f6 = type(sys)("src.verification.forced_edge_audit")
        fake_f6.forced_edge_audit = mock.Mock(return_value=findings)
        fake_f6._has_sanitizer_evasion = lambda _code: None
        with mock.patch.dict(
                sys.modules,
                {"src.verification.forced_edge_audit": fake_f6}):
            verdict, surfaced = _forced_edge_overflow_check(
                "int f(int x){return x;}", "no narrowing"
            )
        self.assertEqual(verdict, "unsupported")
        self.assertEqual(surfaced, findings)

    def test_unparsed_requested_target_is_never_clear(self):
        from src.verification import forced_edge_audit as audit_module

        with mock.patch.dict(
                audit_module.forced_edge_audit.__globals__, {
                    "_parse_sig": lambda *_args, **_kwargs: None,
                }):
            findings = audit_module.forced_edge_audit(
                "int f(int x){return x;}", signature="f"
            )

        self.assertEqual(
            findings[0]["boundary_key"], "forced_edge_infrastructure_error"
        )
        self.assertEqual(findings[0]["analysis_status"], "unsupported")
        self.assertIn("signature could not be parsed", findings[0]["ub_kind"])


if __name__ == "__main__":
    unittest.main()
