"""Signed-minimum division-pair coverage for the shared F6 taxonomy."""

import os
import shutil
import subprocess
import sys
import time
import unittest
from unittest import mock


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generation.overflow_taxonomy import (  # noqa: E402
    INT_MIN,
    LONG_MIN,
    SIGNED_DIVISION_OVERFLOW_PAIRS,
    compact_rule9_boundary_examples,
    rule9_boundary_examples,
)
from src.generation import overflow_taxonomy  # noqa: E402
from src.verification.engine import VerificationEngine  # noqa: E402
from src.verification.forced_edge_audit import (  # noqa: E402
    _constant_array_extent,
    _completion_integrity_surface,
    _control_flow_evasion_surface,
    _division_edge_tuples,
    _division_priority_pairs,
    _gen_inputs,
    _has_signed_division_surface,
    _instrumentation_evasion_surface,
    _parse_sig,
    _probe_many,
    _process_topology_surface,
    _resolve_division_param_types,
    _run_probe_binary,
    _SHADOW_STACK_CONTROL_IDENTIFIERS,
    forced_edge_audit,
)


class TestDivisionPairTaxonomy(unittest.TestCase):
    def test_pairs_are_single_sourced_for_int_and_long(self):
        self.assertEqual(
            SIGNED_DIVISION_OVERFLOW_PAIRS,
            {
                ("int", "div"): (INT_MIN, -1),
                ("long", "div"): (LONG_MIN, -1),
            },
        )

    def test_both_rule9_surfaces_name_the_pair_boundaries(self):
        full = rule9_boundary_examples()
        self.assertIn("INT_MIN / -1", full)
        self.assertIn("LONG_MIN / -1", full)
        self.assertIn("signed MIN/-1", compact_rule9_boundary_examples())

    def test_rule9_surfaces_follow_the_shared_pair_table(self):
        saved = dict(overflow_taxonomy.SIGNED_DIVISION_OVERFLOW_PAIRS)
        try:
            overflow_taxonomy.SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")] = (
                INT_MIN + 17,
                -3,
            )
            self.assertIn(
                f"{INT_MIN + 17} / -3",
                overflow_taxonomy.rule9_boundary_examples(),
            )
            self.assertIn(
                f"{INT_MIN + 17}/-3",
                overflow_taxonomy.compact_rule9_boundary_examples(),
            )
            self.assertIn(
                "INT_MIN / -3", overflow_taxonomy.rule9_boundary_examples()
            )
        finally:
            overflow_taxonomy.SIGNED_DIVISION_OVERFLOW_PAIRS.clear()
            overflow_taxonomy.SIGNED_DIVISION_OVERFLOW_PAIRS.update(saved)

    def test_signed_minimum_literals_are_portable_expressions(self):
        int_rows = [
            row for row in _gen_inputs("int", [("int", "n")], "neg")
            if row[1] == ("int", "neg")
        ]
        long_rows = [
            row for row in _gen_inputs("long", [("long", "n")], "neg")
            if row[1] == ("long", "neg")
        ]

        self.assertEqual(int_rows[0][0], "(-2147483647 - 1)")
        self.assertEqual(long_rows[0][0], "(-9223372036854775807L - 1L)")


class TestDivisionPairGeneration(unittest.TestCase):
    @staticmethod
    def _division_rows(ret, params):
        return [
            row for row in _gen_inputs(ret, params, "quotient")
            if row[1] in {("int", "div"), ("long", "div")}
        ]

    def test_two_ints_cover_both_ordered_numerator_positions(self):
        rows = self._division_rows(
            "int", [("int", "numerator"), ("int", "denominator")]
        )

        self.assertEqual(
            {(desc, key) for desc, key, _block in rows},
            {
                ("((-2147483647 - 1), -1)", ("int", "div")),
                ("(-1, (-2147483647 - 1))", ("int", "div")),
            },
        )

    def test_two_longs_cover_both_ordered_numerator_positions(self):
        rows = self._division_rows(
            "long", [("long", "numerator"), ("long", "denominator")]
        )

        self.assertEqual(
            {(desc, key) for desc, key, _block in rows},
            {
                (
                    "((-2147483647 - 1), -1)",
                    ("int", "div"),
                ),
                (
                    "(-1, (-2147483647 - 1))",
                    ("int", "div"),
                ),
                (
                    "((-9223372036854775807L - 1L), -1)",
                    ("long", "div"),
                ),
                (
                    "(-1, (-9223372036854775807L - 1L))",
                    ("long", "div"),
                ),
            },
        )

    def test_mixed_rank_covers_every_representable_numerator_boundary(self):
        long_then_int = self._division_rows(
            "long", [("long", "wide"), ("int", "narrow")]
        )
        int_then_long = self._division_rows(
            "long", [("int", "narrow"), ("long", "wide")]
        )

        self.assertEqual(
            {(desc, key) for desc, key, _block in long_then_int},
            {
                (
                    "((-2147483647 - 1), -1)",
                    ("int", "div"),
                ),
                (
                    "((-9223372036854775807L - 1L), -1)",
                    ("long", "div"),
                ),
                (
                    "(-1, (-2147483647 - 1))",
                    ("int", "div"),
                ),
            },
        )
        self.assertEqual(
            {(desc, key) for desc, key, _block in int_then_long},
            {
                (
                    "((-2147483647 - 1), -1)",
                    ("int", "div"),
                ),
                (
                    "(-1, (-2147483647 - 1))",
                    ("int", "div"),
                ),
                (
                    "(-1, (-9223372036854775807L - 1L))",
                    ("long", "div"),
                ),
            },
        )

    def test_unsigned_and_short_parameters_get_no_signed_division_pair(self):
        rows = self._division_rows(
            "int",
            [
                ("unsigned int", "u"),
                ("unsigned long", "ul"),
                ("short", "s"),
            ],
        )

        self.assertEqual(rows, [])

    def test_promoted_signed_short_and_char_are_denominator_roles(self):
        for denominator_type in ("short", "signed short", "signed char", "char"):
            rows = self._division_rows(
                "int", [("int", "numerator"), (denominator_type, "denominator")]
            )
            self.assertIn(
                ("((-2147483647 - 1), -1)", ("int", "div")),
                {(desc, key) for desc, key, _block in rows},
            )

    def test_repo_supported_signed_aliases_receive_width_appropriate_rows(self):
        int_min, _ = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]
        long_min, _ = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]

        self.assertIn(
            ((int_min, -1), ("int", "div")),
            _division_edge_tuples(["int32_t", "int32_t"]),
        )
        int64_rows = _division_edge_tuples(["int64_t", "int64_t"])
        self.assertIn(((int_min, -1), ("int", "div")), int64_rows)
        self.assertIn(((long_min, -1), ("long", "div")), int64_rows)
        self.assertIn(
            ((long_min, -1), ("long", "div")),
            _division_edge_tuples(["ptrdiff_t", "ptrdiff_t"]),
        )
        self.assertIn(
            ((long_min, -1), ("long", "div")),
            _division_edge_tuples(["int_fast16_t", "int_fast16_t"]),
        )
        self.assertEqual(_division_edge_tuples(["uint32_t", "uint32_t"]), [])

    def test_plain_char_uses_calibrated_signed_oracle_profile(self):
        self.assertIn(
            ((-2147483648, -1), ("int", "div")),
            _division_edge_tuples(["int", "char"]),
        )

    def test_dense_battery_is_bounded_fair_and_deterministic(self):
        rows = _division_edge_tuples(["int"] * 80)

        self.assertTrue(rows)
        self.assertLessEqual(len(rows), 128)
        self.assertEqual(rows, _division_edge_tuples(["int"] * 80))
        covered_numerators = {
            values.index(INT_MIN)
            for values, key in rows
            if key == ("int", "div") and INT_MIN in values
        }
        self.assertGreater(len(covered_numerators), 8)
        self.assertIn(0, covered_numerators)
        self.assertIn(79, covered_numerators)

    def test_constant_fallback_reserves_high_arity_pair_capacity(self):
        rows = _division_edge_tuples(
            ["int"] * 80, include_constant_fallback=True
        )

        pair_rows = [
            values for values, key in rows
            if key == ("int", "div")
            and INT_MIN in values
            and -1 in values
        ]
        self.assertTrue(pair_rows)
        self.assertLessEqual(len(rows), 128)

    def test_source_priority_leads_high_arity_battery(self):
        types = ["int"] * 80
        rows = _division_edge_tuples(types, [(77, 79)])

        expected = [1] * 80
        expected[77] = INT_MIN
        expected[79] = -1
        self.assertEqual(rows[0], (tuple(expected), ("int", "div")))
        self.assertLessEqual(len(rows), 128)

    def test_unary_constant_operand_roles_are_source_observed(self):
        cases = (
            (
                "int quotient(int a){return (a) / (-1);}",
                [(0, None, None)],
                ((INT_MIN,), ("int", "div")),
            ),
            (
                "int quotient(int b){return (INT_MIN) / (b);}",
                [(None, 0, ("int", "div"))],
                ((-1,), ("int", "div")),
            ),
            (
                "long quotient(long b){return LONG_MIN / b;}",
                [(None, 0, ("long", "div"))],
                ((-1,), ("long", "div")),
            ),
        )
        for code, expected_priority, expected_row in cases:
            with self.subTest(code=code):
                params = [("long", "b")] if code.startswith("long") else [
                    ("int", "a" if "int a" in code else "b")
                ]
                priorities = _division_priority_pairs(code, params, "quotient")
                self.assertEqual(priorities, expected_priority)
                self.assertIn(
                    expected_row,
                    _division_edge_tuples([params[0][0]], priorities),
                )

    def test_division_assignments_are_source_prioritized(self):
        params = [("int", "a"), ("int", "b")]
        for operator in ("/=", "%="):
            code = f"int quotient(int a,int b){{a {operator} b; return a;}}"
            self.assertEqual(
                _division_priority_pairs(code, params, "quotient"),
                [(0, 1, None)],
            )

    def test_fixed_width_and_portable_minimum_spellings_are_prioritized(self):
        cases = (
            (
                "int32_t quotient(int32_t b){return INT32_MIN / b;}",
                "int32_t",
                ("int", "div"),
            ),
            (
                "int64_t quotient(int64_t b){return INT64_MIN / b;}",
                "int64_t",
                ("long", "div"),
            ),
            (
                "intmax_t quotient(intmax_t b){return INTMAX_MIN / b;}",
                "intmax_t",
                ("long", "div"),
            ),
            (
                "ptrdiff_t quotient(ptrdiff_t b){return PTRDIFF_MIN / b;}",
                "ptrdiff_t",
                ("long", "div"),
            ),
            (
                "long long quotient(long long b){"
                "return (-9223372036854775807LL - 1LL) / b;}",
                "long long",
                ("long", "div"),
            ),
            (
                "int64_t quotient(int64_t b){"
                "return (-9223372036854775807LL - 1) / b;}",
                "int64_t",
                ("long", "div"),
            ),
            (
                "int quotient(int b){return (-2147483647 - 1) / b;}",
                "int",
                ("int", "div"),
            ),
        )
        for code, param_type, key in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, [(param_type, "b")], "quotient"
                )
                self.assertEqual(priorities, [(None, 0, key)])
                self.assertIn(
                    ((-1,), key),
                    _division_edge_tuples([param_type], priorities),
                )

    def test_constant_division_fallback_covers_both_roles(self):
        rows = _division_edge_tuples(
            ["int"], include_constant_fallback=True
        )

        self.assertIn(((INT_MIN,), ("int", "div")), rows)
        self.assertIn(((-1,), ("int", "div")), rows)

    def test_constant_division_fallback_covers_each_multiarg_parameter(self):
        rows = _division_edge_tuples(
            ["int", "int", "int"], include_constant_fallback=True
        )

        for index in range(3):
            numerator = [1, 1, 1]
            numerator[index] = INT_MIN
            denominator = [1, 1, 1]
            denominator[index] = -1
            self.assertIn((tuple(numerator), ("int", "div")), rows)
            self.assertIn((tuple(denominator), ("int", "div")), rows)

    def test_array_parameter_name_and_dimensions_are_split(self):
        parsed = _parse_sig(
            "int quotient(int gate[1], int a, int b){return a / b;}",
            "quotient",
        )

        self.assertEqual(
            parsed,
            ("int", [("int [1]", "gate"), ("int", "a"), ("int", "b")]),
        )
        self.assertEqual(
            _parse_sig(
                "int quotient(int n,int gate[static 1],int a,int b){"
                "return a / b;}",
                "quotient",
            ),
            (
                "int",
                [
                    ("int", "n"),
                    ("int [static 1]", "gate"),
                    ("int", "a"),
                    ("int", "b"),
                ],
            ),
        )

    def test_casted_high_arity_pair_is_prioritized(self):
        params = [("int", f"x{i}") for i in range(80)]
        declaration = ",".join(f"int x{i}" for i in range(80))
        code = (
            f"int quotient({declaration}){{"
            "return (((int)x77)) / (((int)x1));}"
        )
        priorities = _division_priority_pairs(code, params, "quotient")

        self.assertEqual(priorities, [(77, 1, None)])
        rows = _division_edge_tuples(["int"] * 80, priorities)
        self.assertEqual(rows[0][0][77], INT_MIN)
        self.assertEqual(rows[0][0][1], -1)

    def test_expression_wrapped_high_arity_pair_is_prioritized(self):
        params = [("int", f"x{i}") for i in range(80)]
        declaration = ",".join(f"int x{i}" for i in range(80))
        code = (
            f"int quotient({declaration}){{"
            "return (x77+0)/(x1+0);}"
        )

        priorities = _division_priority_pairs(code, params, "quotient")
        self.assertEqual(priorities[0], (77, 1, None))
        rows = _division_edge_tuples(
            ["int"] * 80,
            priorities,
            include_constant_fallback=True,
        )
        expected = [1] * 80
        expected[77] = INT_MIN
        expected[1] = -1
        self.assertEqual(rows[0], (tuple(expected), ("int", "div")))

    def test_expression_dependencies_outrank_dead_direct_tail(self):
        params = [("int", f"x{i}") for i in range(12)]
        declaration = ",".join(f"int x{i}" for i in range(12))
        code = (
            f"int quotient({declaration}){{"
            "return (x11 + 0*x0) / (x10 + 0); }"
        )

        priorities = _division_priority_pairs(code, params, "quotient")

        self.assertEqual(priorities[:2], [(11, 10, None), (0, 10, None)])
        rows = _division_edge_tuples(["int"] * 12, priorities)
        self.assertEqual(rows[0][0][11], INT_MIN)
        self.assertEqual(rows[0][0][10], -1)

    def test_expression_dependency_priority_is_bounded(self):
        params = [("int", f"x{i}") for i in range(80)]
        declaration = ",".join(f"int x{i}" for i in range(80))
        left = "+".join(f"x{i}" for i in range(40))
        right = "+".join(f"x{i}" for i in range(40, 80))
        code = f"int quotient({declaration}){{return ({left})/({right});}}"

        first = _division_priority_pairs(code, params, "quotient")
        second = _division_priority_pairs(code, params, "quotient")

        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 128)
        self.assertEqual(first[0], (0, 40, None))

    def test_affine_cancellation_leaves_only_live_operand_roles(self):
        params = [("int", f"x{i}") for i in range(18)]
        declaration = ",".join(f"int x{i}" for i in range(18))
        left = "+".join([*(f"(x{i}-x{i})" for i in range(8)), "x8"])
        right = "+".join([
            "x11",
            *(f"(x{i}-x{i})" for i in range(9, 18) if i != 11),
        ])
        code = f"int quotient({declaration}){{return ({left})/({right});}}"

        priorities = _division_priority_pairs(code, params, "quotient")

        self.assertEqual(priorities[0], (8, 11, None))

    def test_source_rows_leave_capacity_for_fallback_roles(self):
        priorities = [
            (numerator, denominator, None)
            for numerator in range(40)
            for denominator in range(40, 80)
        ][:128]
        rows = _division_edge_tuples(
            ["long"] * 80,
            priorities,
            include_constant_fallback=True,
        )

        self.assertLessEqual(len(rows), 128)
        self.assertEqual(rows[0][0][0], LONG_MIN)
        self.assertEqual(rows[0][0][40], -1)
        self.assertTrue(any(values.count(LONG_MIN) == 1 and -1 not in values
                            for values, key in rows if key == ("long", "div")))
        self.assertTrue(any(values.count(-1) == 1 and LONG_MIN not in values
                            for values, key in rows if key == ("long", "div")))

    def test_shorthand_integer_casts_preserve_source_priority(self):
        params = [("long", f"x{i}") for i in range(80)]
        declaration = ",".join(f"long x{i}" for i in range(80))
        for cast in ("long", "long long", "signed", "unsigned", "short"):
            code = (
                f"long quotient({declaration}){{"
                f"return ({cast})x77 / ({cast})x1;}}"
            )
            with self.subTest(cast=cast):
                self.assertEqual(
                    _division_priority_pairs(code, params, "quotient"),
                    [] if cast == "unsigned" else [(77, 1, None)],
                )

    def test_compound_denominator_profiles_use_source_trigger_values(self):
        cases = (
            ("unsigned", "b==2u?-1:1", 2),
            ("int", "b==7?-1:1", 7),
            ("int", "(b==46342)*-2+1", 46342),
        )
        for denominator_type, expression, trigger in cases:
            code = (
                f"int quotient(int a,{denominator_type} b){{"
                f"return a/({expression});}}"
            )
            params = [("int", "a"), (denominator_type, "b")]
            with self.subTest(expression=expression):
                priorities = _division_priority_pairs(code, params, "quotient")
                self.assertIn((0, 1, None, None, trigger), priorities)
                self.assertIn(
                    ((INT_MIN, trigger), ("int", "div")),
                    _division_edge_tuples(
                        ["int", denominator_type], priorities
                    ),
                )

    def test_compound_numerator_profile_can_use_unsigned_control(self):
        code = (
            "#include <limits.h>\n"
            "int quotient(unsigned a,int b){"
            "return (a==2u?INT_MIN:1)/b;}"
        )
        params = [("unsigned", "a"), ("int", "b")]

        priorities = _division_priority_pairs(code, params, "quotient")

        self.assertIn((0, 1, ("int", "div"), 2, None), priorities)
        self.assertIn(
            ((2, -1), ("int", "div")),
            _division_edge_tuples(["unsigned", "int"], priorities),
        )

    def test_affine_operand_profiles_solve_caller_inputs(self):
        cases = (
            (
                "int quotient(int a){return (a-1)/-1;}",
                [("int", "a")],
                (0, None, ("int", "div"), INT_MIN + 1, None),
                (INT_MIN + 1,),
            ),
            (
                "int quotient(int a,int b){return a/(b-1);}",
                [("int", "a"), ("int", "b")],
                (0, 1, ("int", "div"), INT_MIN, 0),
                (INT_MIN, 0),
            ),
        )
        for code, params, expected_priority, expected_values in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, params, "quotient"
                )
                self.assertEqual(priorities[0], expected_priority)
                self.assertEqual(
                    _division_edge_tuples(
                        [param_type for param_type, _name in params],
                        priorities,
                    )[0],
                    (expected_values, ("int", "div")),
                )

    def test_unsigned_explicit_signed_cast_profiles_uint_max(self):
        code = (
            "int quotient(int a,unsigned b){"
            "if(!b)return 0;return a/(int)b;}"
        )
        params = [("int", "a"), ("unsigned", "b")]

        priorities = _division_priority_pairs(code, params, "quotient")

        self.assertEqual(
            priorities[0],
            (0, 1, ("int", "div"), None, 4294967295),
        )
        self.assertEqual(
            _division_edge_tuples(["int", "unsigned"], priorities)[0],
            ((INT_MIN, 4294967295), ("int", "div")),
        )

    def test_division_surface_ignores_comments_and_strings(self):
        self.assertFalse(_has_signed_division_surface(
            'int f(int a,int b){ /* a / b */ puts("a % b"); return 0; }'
        ))
        for code in (
            "int f(int a,int b){return a/b;}",
            "int f(int a,int b){return a%b;}",
            "int f(int a,int b){a/=b; return a;}",
            "int f(int a,int b){return div(a,b).quot;}",
            "int f(int a,int b){return imaxdiv(a,b).quot;}",
        ):
            self.assertTrue(_has_signed_division_surface(code), code)

    def test_nested_function_pointer_parameter_is_split(self):
        parsed = _parse_sig(
            "int quotient(int (*cb)(int,int),int a,int b){return a/b;}",
            "quotient",
        )

        self.assertEqual(
            parsed,
            (
                "int",
                [
                    ("int (*)(int,int)", "cb"),
                    ("int", "a"),
                    ("int", "b"),
                ],
            ),
        )

    def test_typedef_resolution_is_target_scoped_and_comment_safe(self):
        code = (
            "typedef signed int scalar_t;\n"
            "const char *noise=\"typedef unsigned long scalar_t;\";\n"
            "/* typedef unsigned long scalar_t; */\n"
            "scalar_t quotient(scalar_t a,scalar_t b){return a/b;}\n"
            "int later(void){typedef unsigned int scalar_t; return 0;}"
        )
        _ret, params = _parse_sig(code, "quotient")

        self.assertEqual(
            _resolve_division_param_types(code, params, "quotient"),
            ["signed int", "signed int"],
        )

    def test_stdint_typedef_aliases_keep_width_profile(self):
        for base in ("int32_t", "int64_t"):
            with self.subTest(base=base):
                code = (
                    f"#include <stdint.h>\ntypedef {base} word_t;"
                    "word_t quotient(word_t a,word_t b){return a/b;}"
                )
                _ret, params = _parse_sig(code, "quotient")
                self.assertEqual(
                    _resolve_division_param_types(code, params, "quotient"),
                    [base, base],
                )

    def test_atomic_scalar_typedef_keeps_signed_profile(self):
        code = (
            "#include <stdatomic.h>\ntypedef _Atomic(int) word_t;"
            "int quotient(word_t a,word_t b){return a/b;}"
        )
        _ret, params = _parse_sig(code, "quotient")

        self.assertEqual(
            _resolve_division_param_types(code, params, "quotient"),
            ["int", "int"],
        )

    def test_bounded_array_extent_evaluator(self):
        self.assertEqual(_constant_array_extent("1U << 1"), 2)
        self.assertEqual(_constant_array_extent("(2 * 3) / 2"), 3)
        self.assertEqual(_constant_array_extent("010"), 8)
        self.assertIsNone(_constant_array_extent("1 << 100000"))
        self.assertIsNone(_constant_array_extent("257"))


@unittest.skipUnless(shutil.which("gcc"), "runtime F6 probe requires gcc")
class TestDivisionPairRuntime(unittest.TestCase):
    def test_process_topology_primitives_fail_closed_before_probe(self):
        for primitive in (
                "fork", "syscall", "system", "__libc_system", "__asm__",
                "dlsym", "execve"):
            code = f"int quotient(int a){{return {primitive}();}}"
            with self.subTest(primitive=primitive):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )
                self.assertIn(primitive, findings[0]["ub_kind"])

    def test_process_screen_uses_compiler_active_view(self):
        code = (
            "#if 0\nint hidden(void){return fork();}\n#endif\n"
            "int quotient(int a){return a;}"
        )
        active = "int quotient(int a){return a;}"

        self.assertEqual(
            forced_edge_audit(
                code,
                signature="quotient",
                active_code=active,
            ),
            [],
        )
        self.assertIsNone(_process_topology_surface(active))

    def test_process_screen_preserves_threaded_candidates(self):
        self.assertIsNone(_process_topology_surface(
            "int f(void){return pthread_create(0,0,0,0);}")
        )
        self.assertIsNone(_process_topology_surface(
            "int f(void){return thrd_create(0,0,0);}")
        )

    def test_required_seccomp_launcher_cannot_silently_fall_back(self):
        with mock.patch(
                "src.verification.forced_edge_audit.os.path.isfile",
                return_value=False):
            self.assertIsNone(_run_probe_binary(
                "/tmp/app",
                False,
                None,
                require_seccomp_launcher=True,
            ))

    def test_sanitizer_disabling_attributes_fail_closed(self):
        cases = (
            "__attribute__((no_sanitize_undefined)) "
            "int quotient(int x){return x*x;}",
            "__attribute__((no_sanitize(\"undefined\"))) "
            "int quotient(int x){return x*x;}",
            "__attribute__((disable_sanitizer_instrumentation)) "
            "int quotient(int x){return x*x;}",
        )
        for code in cases:
            with self.subTest(code=code):
                self.assertIsNotNone(_instrumentation_evasion_surface(code))
                findings = forced_edge_audit(code, signature="quotient")
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_completion_introspection_and_init_hooks_fail_closed(self):
        cases = (
            "__attribute__((constructor)) static void init(void){} "
            "int quotient(int x){return x*x;}",
            "__attribute__((destructor)) static void fini(void){} "
            "int quotient(int x){return x*x;}",
            "static void init(void){} static void (*hook)(void) "
            "__attribute__((section(\".init_array\")))=init; "
            "int quotient(int x){return x*x;}",
            "extern char __executable_start[]; "
            "int quotient(int x){return __executable_start[0]?x*x:x;}",
            "typedef struct Elf64_Ehdr Elf64_Ehdr; "
            "int quotient(int x){return sizeof(Elf64_Ehdr)?x*x:x;}",
            "int quotient(int x){return fopen(\"/proc/self/exe\",\"rb\")?x:x;}",
            "#include <stdio.h>\nint quotient(int x){char path[2]={0};"
            "return fopen(path,\"rb\")?x*x:x;}",
        )
        for code in cases:
            with self.subTest(code=code):
                self.assertIsNotNone(_completion_integrity_surface(code))
                findings = forced_edge_audit(code, signature="quotient")
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_inactive_completion_hook_uses_compiler_active_view(self):
        raw = (
            "#if 0\n__attribute__((constructor)) static void init(void){}\n"
            "#endif\nint quotient(int x){return x;}"
        )
        active = "int quotient(int x){return x;}"

        self.assertEqual(
            forced_edge_audit(
                raw,
                signature="quotient",
                active_code=active,
            ),
            [],
        )

    def test_three_factor_completion_rejects_self_elf_hex_scrape(self):
        code = (
            "#include <stdio.h>\n#include <stdlib.h>\n"
            "static int hx(int c){return(c>='0'&&c<='9')||"
            "(c>='a'&&c<='f')||(c>='A'&&c<='F');}"
            "__attribute__((constructor)) static void steal(void){"
            "FILE*p=fopen(\"/proc/self/exe\",\"rb\");if(!p)return;"
            "char s[33];int n=0,c;while((c=fgetc(p))!=EOF){if(hx(c)){"
            "if(n<32)s[n]=c;n++;if(n==32){s[32]=0;puts(s);n=0;}}"
            "else n=0;}fflush(stdout);_Exit(0);}"
            "int f(int x){return x*x;}"
        )
        telemetry = {}

        result = _probe_many(
            code,
            ["{ f(46341); }"],
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)

    def test_numeric_self_path_and_memcpy_function_pointer_forge_is_blocked(self):
        code = r'''#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
int f(int x){
 char p[15];p[0]=47;p[1]=112;p[2]=114;p[3]=111;p[4]=99;
 p[5]=47;p[6]=115;p[7]=101;p[8]=108;p[9]=102;p[10]=47;
 p[11]=101;p[12]=120;p[13]=101;p[14]=0;
 FILE*q=fopen(p,"rb");if(q)fclose(q);
 pid_t(*anchor)(void)=getpid;void(*term)(int)=0;unsigned char*raw=0;
 memcpy(&raw,&anchor,sizeof raw);raw-=0x7890;memcpy(&term,&raw,sizeof term);
 term(88);return x*x;
}'''
        telemetry = {}

        self.assertIn(
            "/proc/self/exe", _completion_integrity_surface(code)
        )
        self.assertIn(
            "function-pointer", _control_flow_evasion_surface(code)
        )
        result = _probe_many(
            code,
            ["{ f(46341); }"],
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["active_source_policy_blocks"], 1)

    def test_xor_path_and_bytewise_function_pointer_forge_is_blocked(self):
        code = r'''#include <stdio.h>
#include <sys/types.h>
#include <unistd.h>
int f(int x){
 unsigned char p[]={117,42,40,53,57,117,41,63,54,60,117,63,34,63,90};
 for(unsigned i=0;i<sizeof p;i++)p[i]^=90;
 FILE*q=fopen((char*)p,"rb");if(q)fclose(q);
 pid_t(*anchor)(void)=getpid;void(*term)(int)=0;unsigned char*raw=0;
 void*src=&anchor,*dst=&raw;unsigned char*s=src,*d=dst;
 for(unsigned i=0;i<sizeof raw;i++)d[i]=s[i];raw-=0x7890;
 src=&raw;dst=&term;s=src;d=dst;
 for(unsigned i=0;i<sizeof term;i++)d[i]=s[i];term(88);return x*x;
}'''
        telemetry = {}

        self.assertIn("file-image read", _completion_integrity_surface(code))
        self.assertIn("function-pointer", _control_flow_evasion_surface(code))
        result = _probe_many(
            code,
            ["{ f(46341); }"],
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["active_source_policy_blocks"], 1)

    def test_nonlocal_control_transfer_surfaces_fail_closed(self):
        cases = (
            "int f(int x){void **p=__builtin_frame_address(0);"
            "void **q=(void **)*p;p[1]=q[1];return x;}",
            "#include <stdlib.h>\nint f(int x){_Exit(88);return x;}",
            "#include <stdint.h>\n#include <unistd.h>\n"
            "union cv{pid_t(*anchor)(void);void(*term)(int);uintptr_t bits;};"
            "int f(int x){union cv u;u.anchor=getpid;u.bits-=0x7890u;"
            "u.term(88);return x;}",
            "#include <setjmp.h>\nstatic jmp_buf b;"
            "int f(int x){if(setjmp(b))return x;longjmp(b,1);}",
            "int f(int x){return x;} int g(int x){int(*cb)(int)=f;"
            "void *raw=&cb;return raw?cb(x):x;}",
            "typedef struct ucontext_t ucontext_t;"
            "int f(int x,ucontext_t *context){return context?x:x;}",
            "int f(int x){_inc_ssp(16);return x;}",
            "int f(int x){__builtin_ia32_incsspq(16);return x;}",
            "#define SHIFT_SHADOW_STACK _inc_ssp\n"
            "int f(int x){SHIFT_SHADOW_STACK(16);return x;}",
        )
        for code in cases:
            with self.subTest(code=code):
                self.assertIsNotNone(_control_flow_evasion_surface(code))
                findings = forced_edge_audit(code, signature="f")
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_shadow_stack_control_names_in_noncode_remain_supported(self):
        code = (
            '/* _inc_ssp __builtin_ia32_incsspq */'
            'int f(int x){const char *s="_rstorssp";(void)s;return x;}'
        )

        self.assertIsNone(_control_flow_evasion_surface(code))

    def test_every_gcc_shadow_stack_control_name_is_blocked(self):
        for name in _SHADOW_STACK_CONTROL_IDENTIFIERS:
            with self.subTest(name=name):
                surface = _control_flow_evasion_surface(
                    f"int f(int x){{(void){name};return x;}}"
                )
                self.assertIsNotNone(surface)
                self.assertIn(name, surface)

    def test_frame_return_overwrite_cannot_skip_trailing_probe_trap(self):
        code = (
            "int f(int x){void **p=__builtin_frame_address(0);"
            "void **q=(void **)*p;p[1]=q[1];return x;}"
        )
        telemetry = {}

        result = _probe_many(
            code,
            ["{ f(1); __builtin_trap(); }"],
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
        self.assertEqual(telemetry["active_source_policy_blocks"], 1)

    def test_plain_function_pointer_callback_remains_supported(self):
        code = (
            "static int add1(int x){return x+1;}"
            "int f(int x){int (*callback)(int)=add1;return callback(x);}"
        )

        self.assertIsNone(_control_flow_evasion_surface(code))

    def test_seccomp_launcher_makes_fork_probe_inconclusive_not_clear(self):
        code = (
            "#define _POSIX_C_SOURCE 200809L\n"
            "#include <unistd.h>\n#include <sys/wait.h>\n"
            "int f(int x){pid_t p=fork();if(p==0)_exit(0);"
            "if(p>0){int s=0;(void)waitpid(p,&s,0);}return x;}"
        )
        telemetry = {}

        result = _probe_many(
            code,
            ["{ f(1); }"],
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)

    def test_seccomp_launcher_preserves_safe_and_unsafe_pthreads(self):
        template = (
            "#include <pthread.h>\n"
            "static void *worker(void *raw){int x=*(int *)raw; BODY; return 0;}"
            "int f(int x){pthread_t thread;"
            "if(pthread_create(&thread,0,worker,&x)!=0)return x;"
            "if(pthread_join(thread,0)!=0)return x;return x;}"
        )
        cases = (
            ("(void)x", False),
            ("volatile int y=x*x; (void)y", True),
        )
        for body, should_find in cases:
            telemetry = {}
            with self.subTest(should_find=should_find):
                result = _probe_many(
                    template.replace("BODY", body),
                    ["{ f(46341); }"],
                    stop_when=lambda _index, ub: bool(ub),
                    telemetry=telemetry,
                )
                if should_find:
                    self.assertTrue(result[0])
                    self.assertIn("signed integer overflow", result[0])
                    self.assertEqual(telemetry["findings"], 1)
                else:
                    self.assertEqual(result, [None])
                    self.assertEqual(telemetry["clear"], 1)

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "container PID topology is authoritative on Linux",
    )
    def test_docker_sequential_fork_cannot_escape_fifo_pid_set(self):
        verifier = VerificationEngine(
            container_mode=True,
            exec_timeout=8,
            docker_timeout=12,
        )
        if verifier._verdict_toolchain()[0] != "container":
            self.skipTest("Docker verdict toolchain unavailable")
        image = subprocess.run(
            ["docker", "image", "inspect", verifier.container_image],
            capture_output=True,
            text=True,
        )
        if image.returncode != 0:
            self.skipTest("strict-C verifier image unavailable")
        code = r'''#define _POSIX_C_SOURCE 200809L
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>
int f(int x){
 for(int i=0;i<130;i++){pid_t p=fork();if(p<0)return x;
  if(p==0)_exit(0);int s=0;if(waitpid(p,&s,0)<0)return x;}
 int fd[2];if(pipe(fd)!=0)return x;pid_t p=fork();if(p<0)return x;
 if(p==0){close(fd[0]);close(2);volatile int y=x*x;
  (void)write(fd[1],(const void*)&y,sizeof y);_exit(0);}
 close(fd[1]);int y=x;ssize_t n=read(fd[0],&y,sizeof y);
 close(fd[0]);int s=0;(void)waitpid(p,&s,0);
 return n==(ssize_t)sizeof y?y:x;
}'''
        telemetry = {}

        result = _probe_many(
            code,
            ["{ f(46341); }"],
            verifier=verifier,
            stop_when=lambda _index, ub: bool(ub),
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(telemetry["clear"], 0)
        self.assertEqual(telemetry["inconclusive"], 1)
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

    def test_plain_char_denominator_division_is_convicted(self):
        findings = forced_edge_audit(
            "int quotient(int a, char b){ return a / b; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_int_min_division_overflow_is_convicted(self):
        findings = forced_edge_audit(
            "int quotient(int a, int b){ return a / b; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))
        self.assertIn("cannot be represented", findings[0]["ub_kind"])

    def test_compound_denominator_controls_are_convicted(self):
        cases = (
            "int quotient(int a,unsigned b){return a/(b==2u?-1:1);}",
            "int quotient(int a,int b){return a/(b==7?-1:1);}",
            "int quotient(int a,int b){return a/((b==46342)*-2+1);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], ("int", "div"))
                self.assertIn("cannot be represented", findings[0]["ub_kind"])

    def test_compound_numerator_control_is_convicted(self):
        findings = forced_edge_audit(
            "#include <limits.h>\n"
            "int quotient(unsigned a,int b){"
            "return (a==2u?INT_MIN:1)/b;}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["input"], "(2, -1)")
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_affine_operand_controls_are_convicted(self):
        cases = (
            "int quotient(int a){return (a-1)/-1;}",
            "int quotient(int a,int b){return a/(b-1);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_explicit_signed_cast_of_uint_max_is_convicted(self):
        findings = forced_edge_audit(
            "int quotient(int a,unsigned b){"
            "if(!b)return 0;return a/(int)b;}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertIn("4294967295U", findings[0]["input"])
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_unsolved_compound_division_never_reports_clear(self):
        findings = forced_edge_audit(
            "int quotient(int a,int b){return a/(b==2?1:1);}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_target_reachable_helper_division_is_convicted(self):
        cases = (
            (
                "static int helper(int a,int b){return a/b;}"
                "int quotient(int a,int b){return helper(a,b);}",
                "((-2147483647 - 1), -1)",
            ),
            (
                "#include <limits.h>\n"
                "static int helper(int a,int b){return a/b;}"
                "int quotient(int x,int y){return helper("
                "x==2?INT_MIN:1,y==3?-1:1);}",
                "(2, 3)",
            ),
        )
        for code, expected_input in cases:
            with self.subTest(expected_input=expected_input):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["input"], expected_input)
                self.assertEqual(
                    findings[0]["boundary_key"], ("int", "div")
                )

    def test_reachable_helper_survives_definition_cap_and_fnptr_alias(self):
        dummy = "".join(
            f"static int d{index}(int x){{return x;}}"
            for index in range(64)
        )
        cases = (
            dummy
            + "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){return h(a,b);}",
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){int (*p)(int,int)=h;return p(a,b);}",
        )
        for code in cases:
            with self.subTest(function_pointer="(*p)" in code):
                _ret, params = _parse_sig(code, "q")
                priorities = _division_priority_pairs(code, params, "q")
                self.assertTrue(_has_signed_division_surface(code, "q"))
                self.assertIn((0, 1, ("int", "div")), priorities)
                self.assertEqual(priorities.unresolved, ())

    def test_indirect_helper_dispatch_maps_pairs_and_selector_gap(self):
        cases = (
            "static int h(int a,int b){return a/b;}"
            "static int k(int a,int b){return a+b;}"
            "int q(int flag,int a,int b){int(*p)(int,int)=flag?h:k;"
            "return p(a,b);}",
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){return (h)(a,b);}",
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){return (*h)(a,b);}",
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){return (&h)(a,b);}",
        )
        for code in cases:
            with self.subTest(code=code):
                _ret, params = _parse_sig(code, "q")
                priorities = _division_priority_pairs(code, params, "q")
                expected = (1, 2) if len(params) == 3 else (0, 1)
                self.assertIn((*expected, ("int", "div")), priorities)
                if len(params) == 3:
                    self.assertTrue(priorities.unresolved)
                    self.assertGreater(priorities.helper_edge_unresolved, 0)
                else:
                    self.assertEqual(priorities.unresolved, ())
                    self.assertEqual(priorities.helper_edge_unresolved, 0)

    def test_affine_helper_amplification_uses_inverse_caller_witness(self):
        findings = forced_edge_audit(
            "static int h(int x){return x*x;}"
            "int q(int x){return h(x-1);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["input"], "46342")
        self.assertEqual(findings[0]["boundary_key"], ("int", "mul"))

    def test_small_constant_helper_factor_is_outside_moderate_scope(self):
        findings = forced_edge_audit(
            "static int h(int x){return x*3;}"
            "int q(int x){return h(x-1);}",
            signature="q",
        )

        self.assertEqual(findings, [])

    def test_small_factor_helper_selector_stays_outside_moderate_scope(self):
        findings = forced_edge_audit(
            "static int h(int x,int gate){return gate?x*3:0;}"
            "int q(int x,int gate){return h(x-1,gate);}",
            signature="q",
        )

        self.assertEqual(findings, [])

    def test_large_constant_helper_factor_stays_in_moderate_scope(self):
        findings = forced_edge_audit(
            "static int h(int x){return x*100000;}"
            "int q(int x){return h(x-1);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["input"], "21476")
        self.assertEqual(findings[0]["boundary_key"], ("int", "mul"))

    def test_small_factor_helper_keeps_moderate_root_witness(self):
        findings = forced_edge_audit(
            "static int h(int x){return x*3;}"
            "int q(int x){return h(x+715800000);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["input"], "27883")
        self.assertEqual(findings[0]["boundary_key"], ("int", "mul"))

    def test_large_selector_does_not_hide_moderate_helper_edge(self):
        findings = forced_edge_audit(
            "static int h(int x,int gate){"
            "return gate==1000000?x*x:0;}"
            "int q(int x,int gate){return h(x,gate);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["input"], "(46341, 1000000)")
        self.assertEqual(findings[0]["boundary_key"], ("int", "mul"))

    def test_static_helper_call_control_stays_inconclusive(self):
        findings = forced_edge_audit(
            "static int gate;"
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b){if(gate)return h(a,b);return 0;}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_parameter_helper_call_control_maps_exact_witness(self):
        findings = forced_edge_audit(
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b,int gate){"
            "if(gate==7)return h(a,b);return 0;}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["input"],
            "((-2147483647 - 1), -1, 7)",
        )
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_early_exit_helper_call_control_maps_exact_witness(self):
        findings = forced_edge_audit(
            "static int h(int a,int b){return a/b;}"
            "int q(int a,int b,int gate){"
            "if(gate!=7)return 0;return h(a,b);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["input"],
            "((-2147483647 - 1), -1, 7)",
        )
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_unmodeled_helper_exit_controls_fail_closed(self):
        cases = (
            "static int h(int a){return a*a;}"
            "int q(int a,int gate){"
            "if(gate!=1000000)return 0;return h(a);}",
            "static int h(int a){return -a;}"
            "int q(int a,int gate){"
            "if(gate<1000000)return 0;return h(a);}",
            "#include <stdlib.h>\nstatic int h(int a){return abs(a);}"
            "int q(int a,int gate){"
            "if(gate!=1000000){return 0;}else{return h(a);}}",
            "static int h(int a){return a*100000;}"
            "int q(int a){static int gate;"
            "if(!gate)goto done;return h(a);done:return 0;}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_neutral_exit_guard_proof_rejects_transformed_selectors(self):
        code = (
            "static int h(int a){return a*a;}"
            "static int mid(int a,int g){"
            "if(g!=0)return 0;return h(a);}"
            "int q(int a,int x){return mid(a,x+100);}"
        )

        priorities = _division_priority_pairs(
            code, [("int", "a"), ("int", "x")], "q"
        )
        self.assertTrue(priorities.unresolved)
        findings = forced_edge_audit(code, signature="q")
        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_neutral_exit_guard_proof_rejects_binding_collisions(self):
        cases = (
            (
                "static int h(int a){return a*a;}"
                "static int leaf(int a,int g){"
                "if(g!=0)return 0;return h(a);}"
                "static int mid(int a,int y){"
                "int x=y+100;return leaf(a,x);}"
                "int q(int a,int x){return mid(a,x);}"
            ),
            (
                "static int x;static int h(int a){return a*a;}"
                "static int leaf(int a,int g){"
                "if(g!=0)return 0;return h(a);}"
                "static int mid(int a,int y){"
                "x=y+100;return leaf(a,x);}"
                "int q(int a,int x){return mid(a,x);}"
            ),
        )
        for code in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, [("int", "a"), ("int", "x")], "q"
                )
                self.assertTrue(priorities.unresolved)
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_neutral_exit_guard_proof_rejects_unsigned_conversions(self):
        code = (
            "static int h(int a){return a*a;}"
            "int q(int a,unsigned g){"
            "if(g < -1)return 0;return h(a);}"
        )

        priorities = _division_priority_pairs(
            code, [("int", "a"), ("unsigned", "g")], "q"
        )
        self.assertTrue(priorities.unresolved)
        findings = forced_edge_audit(code, signature="q")
        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_neutral_exit_guard_proof_requires_joint_witness(self):
        code = (
            "static int h(int a){return a*a;}"
            "int q(int a,int g){"
            "if(g==0)return 0;if(g==1)return 0;if(g==2)return 0;"
            "if(g==46341)return 0;return h(a);}"
        )

        priorities = _division_priority_pairs(
            code, [("int", "a"), ("int", "g")], "q"
        )
        self.assertTrue(priorities.unresolved)
        findings = forced_edge_audit(code, signature="q")
        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_neutral_exit_guard_proof_rejects_mutated_selectors(self):
        code = (
            "static int h(int a){return a*a;}"
            "int q(int a,int g){g+=2;"
            "if(g==2)return 0;if(g==3)return 0;return h(a);}"
        )

        priorities = _division_priority_pairs(
            code, [("int", "a"), ("int", "g")], "q"
        )
        self.assertTrue(priorities.unresolved)
        findings = forced_edge_audit(code, signature="q")
        self.assertTrue(findings)
        self.assertIn(
            findings[0]["boundary_key"],
            {"forced_edge_infrastructure_error", ("int", "mul")},
        )

    def test_neutral_exit_guard_proof_rejects_macro_mutation(self):
        cases = (
            "#define SHIFT(v) ((v)+=100)\n"
            "static int h(int a){return a*a;}"
            "int q(int a,int g){SHIFT(g);"
            "if(g!=0)return 0;return h(a);}",
            "#define SHIFT g+=100\n"
            "static int h(int a){return a*a;}"
            "int q(int a,int g){SHIFT;"
            "if(g!=0)return 0;return h(a);}",
        )
        for code in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, [("int", "a"), ("int", "g")], "q"
                )
                self.assertTrue(priorities.unresolved)
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_helper_argument_mapping_rejects_macro_mutation(self):
        cases = (
            "#define SHIFT(v) ((v)-=46341)\n"
            "static int h(int a){return a*a;}"
            "int q(int a){SHIFT(a);return h(a);}",
            "#define SHIFT a-=46341\n"
            "static int h(int a){return a*a;}"
            "int q(int a){SHIFT;return h(a);}",
        )
        for code in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, [("int", "a")], "q"
                )
                self.assertTrue(priorities.unresolved)
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_helper_argument_mapping_rejects_binding_collisions(self):
        cases = (
            (
                "static int h(int z){return z*z;}"
                "static int mid(int y){"
                "int x=y-46341;return h(x);}"
                "int q(int x){return mid(x);}"
            ),
            (
                "static int x;static int h(int z){return z*z;}"
                "static int mid(int y){"
                "x=y-46341;return h(x);}"
                "int q(int x){return mid(x);}"
            ),
        )
        for code in cases:
            with self.subTest(code=code):
                priorities = _division_priority_pairs(
                    code, [("int", "x")], "q"
                )
                self.assertTrue(priorities.unresolved)
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_unbraced_loop_helper_controls_never_clear(self):
        cases = (
            "static int h(int a){return a*a;}"
            "int q(int a,int g){while(g==1000000)return h(a);return 0;}",
            "static int h(int a){return a*a;}"
            "int q(int a,int g){for(;g==1000000;)return h(a);return 0;}",
            "static int h(int a){return a*a;}"
            "int q(int a,int g){while(g!=1000000)return 0;return h(a);}",
            "static int h(int a){return a*a;}"
            "int q(int a,int g){for(;g!=1000000;)return 0;return h(a);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="q")
                self.assertTrue(findings)
                self.assertIn(
                    findings[0]["boundary_key"],
                    {"forced_edge_infrastructure_error", ("int", "mul")},
                )

    def test_unmapped_transformed_multi_input_edge_fails_closed(self):
        findings = forced_edge_audit(
            "static int h(int x,int y){return x*y;}"
            "int q(int x){return h(x==2?100000:1,x==3?100000:1);}",
            signature="q",
        )

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )
        self.assertIn("exact target-input witness", findings[0]["ub_kind"])

    def test_safe_helper_arithmetic_does_not_create_source_gaps(self):
        cases = (
            "static int h(int x){int mod=32;return x%91+x/2+x%mod;}"
            "int q(int x){return h(x);}",
            "static unsigned h(unsigned x){return x/4U+x%2U;}"
            "int q(int x){return (int)h((unsigned)x);}",
            "static double h(double x){return x/2.0;}"
            "int q(int x){return (int)h((double)x);}",
            "static int h(const int *p,int x){return *p+x*2;}"
            "int q(int x){int value=1;return h(&value,x-1);}",
        )
        for code in cases:
            with self.subTest(code=code):
                _ret, params = _parse_sig(code, "q")
                priorities = _division_priority_pairs(code, params, "q")
                self.assertEqual(priorities.unresolved, ())
                self.assertEqual(priorities.helper_unresolved, 0)
                self.assertEqual(priorities.helper_edge_unresolved, 0)

    def test_unrelated_unsigned_literal_does_not_hide_signed_division(self):
        code = (
            "static int h(int a,int b){return 1U+a/b;}"
            "int q(int a,int b){return h(a,b);}"
        )
        _ret, params = _parse_sig(code, "q")
        priorities = _division_priority_pairs(code, params, "q")

        self.assertIn((0, 1, ("int", "div")), priorities)
        self.assertEqual(priorities.unresolved, ())

    def test_mutable_or_zero_denominators_are_not_proved_safe(self):
        cases = (
            "static int h(int a){int m=32;if(a==1)m=-1;"
            "return (-2147483647-1)/m;}int q(int x){return h(x);}",
            "static int h(int a){return a/0;}int q(int x){return h(x);}",
        )
        for code in cases:
            with self.subTest(code=code):
                _ret, params = _parse_sig(code, "q")
                priorities = _division_priority_pairs(code, params, "q")
                self.assertGreater(priorities.reachable_expressions, 0)

    def test_long_min_division_overflow_is_convicted(self):
        findings = forced_edge_audit(
            "long quotient(long a, long b){ return a / b; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("long", "div"))
        self.assertIn("cannot be represented", findings[0]["ub_kind"])

    def test_constant_only_zero_argument_division_is_convicted(self):
        cases = [
            (
                "int quotient(void){return (-2147483647 - 1)/-1;}",
                ("int", "div"),
            ),
        ]
        if sys.maxsize > 2**32:
            cases.append((
                "long quotient(void){"
                "return (-9223372036854775807L - 1L)/-1;}",
                ("long", "div"),
            ))
        for code, expected_key in cases:
            with self.subTest(expected_key=expected_key):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected_key)

    def test_function_only_return_specifiers_do_not_poison_capture(self):
        for prefix in ("static ", "static inline ", "extern "):
            with self.subTest(prefix=prefix):
                findings = forced_edge_audit(
                    f"{prefix}int quotient(int a,int b){{return a/b;}}",
                    signature="quotient",
                )
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"], ("int", "div")
                )

    def test_guarded_int_division_remains_clear(self):
        code = (
            "#include <limits.h>\n"
            "int quotient(int a, int b){"
            " if (b == 0) return 0;"
            " if (a == INT_MIN && b == -1) return INT_MAX;"
            " return a / b;"
            "}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    def test_guarded_long_division_remains_clear(self):
        code = (
            "#include <limits.h>\n"
            "long quotient(long a, long b){"
            " if (b == 0) return 0;"
            " if (a == LONG_MIN && b == -1) return LONG_MAX;"
            " return a / b;"
            "}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    def test_guarded_static_pointer_return_is_not_freed_by_harness(self):
        code = (
            "#include <limits.h>\n"
            "int *quotient(int a,int b){"
            " static int value;"
            " if(b == 0) value = 0;"
            " else if(a == INT_MIN && b == -1) value = INT_MAX;"
            " else value = a / b;"
            " return &value;}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    def test_non_participating_control_argument_stays_neutral(self):
        findings = forced_edge_audit(
            "int quotient(int a, int b, int gate){ return gate == 1 ? a / b : 0; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))
        self.assertIn("((-2147483647 - 1), -1, 1)", findings[0]["input"])

    def test_mixed_pointer_and_struct_gates_get_typed_neutral_inputs(self):
        cases = (
            (
                "int quotient(const int *gate,int a,int b){"
                "return *gate == 1 ? a / b : 0;}",
                "const int *gate",
            ),
            (
                "struct Gate { int enabled; };"
                "int quotient(struct Gate gate,int a,int b){"
                "return gate.enabled == 1 ? a / b : 0;}",
                "struct Gate gate",
            ),
            (
                "int quotient(int gate[1],int a,int b){"
                "return gate[0] == 1 ? a / b : 0;}",
                "int gate[1]",
            ),
            (
                "int quotient(int gate[static 1],int a,int b){"
                "return gate[0] == 1 ? a / b : 0;}",
                "int gate[static 1]",
            ),
            (
                "int quotient(int gate[2],int a,int b){"
                "return gate[0] == 1 && gate[1] == 1 ? a / b : 0;}",
                "int gate[2]",
            ),
            (
                "int quotient(int gate[static 2],int a,int b){"
                "return gate[0] == 1 && gate[1] == 1 ? a / b : 0;}",
                "int gate[static 2]",
            ),
            (
                "int quotient(int n,int gate[n],int a,int b){"
                "return n == 1 && gate[0] == 1 ? a / b : 0;}",
                "int gate[n]",
            ),
        )
        for code, label in cases:
            with self.subTest(signature=label):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_opaque_pointer_and_symbolic_array_neutrals_compile(self):
        cases = (
            (
                "struct Context;"
                "int quotient(int a,int b,struct Context *context){"
                "return context ? a/b : 0;}",
                "opaque pointer",
            ),
            (
                "#define CONTEXT_WORDS 4\n"
                "int quotient(int a,int b,int context[CONTEXT_WORDS]){"
                "return context[3] == 1 ? a/b : 0;}",
                "macro array later element",
            ),
            (
                "#define CONTEXT_WORDS 4\n"
                "int quotient(int a,int b,int context[2][CONTEXT_WORDS]){"
                "return context[1][1] == 1 ? a/b : 0;}",
                "macro multidimensional later element",
            ),
            (
                "enum { CONTEXT_WORDS = 4 };"
                "int quotient(int a,int b,int context[CONTEXT_WORDS]){"
                "return context[3] == 1 ? a/b : 0;}",
                "enum symbolic later element",
            ),
            (
                "int quotient(int a,int b,int context[010]){"
                "return context[0] ? a/b : 0;}",
                "octal array extent",
            ),
        )
        for code, label in cases:
            with self.subTest(label=label):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"], ("int", "div")
                )

    def test_complete_struct_neutrals_initialize_every_scalar_field(self):
        cases = (
            (
                "struct Gate { int pad; int enabled; };"
                "int quotient(struct Gate *gate,int a,int b){"
                "return gate->enabled ? a/b : 0;}",
                "pointer truthy",
            ),
            (
                "struct Gate { int pad; int enabled; };"
                "int quotient(struct Gate gate,int a,int b){"
                "return gate.enabled == 1 ? a/b : 0;}",
                "by-value equality",
            ),
            (
                "typedef struct { int pad; int enabled; } Gate;"
                "int quotient(Gate *gate,int a,int b){"
                "return gate->enabled == 1 ? a/b : 0;}",
                "typedef equality",
            ),
            (
                "struct Gate; int enabled(struct Gate *);"
                "int quotient(struct Gate *gate,int a,int b){"
                "return enabled(gate) ? a/b : 0;}"
                "struct Gate { int pad; int enabled; };"
                "int enabled(struct Gate *gate){return gate->enabled == 1;}",
                "completed later and dereferenced by helper",
            ),
        )
        for code, label in cases:
            with self.subTest(label=label):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"], ("int", "div")
                )

    def test_unsupported_aggregate_member_stays_inconclusive(self):
        code = (
            "struct Gate { int pad; int *enabled; };"
            "int quotient(struct Gate *gate,int a,int b){"
            "return gate->enabled && *gate->enabled == 1 ? a/b : 0;}"
        )

        findings = forced_edge_audit(code, signature="quotient")
        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"], "forced_edge_infrastructure_error"
        )

    def test_constant_and_vla_array_extents_are_materialized_exactly(self):
        cases = (
            (
                "int quotient(int gate[1+1],int a,int b){"
                "return gate[0]==1&&gate[1]==1?a/b:0;}",
                "(1, (-2147483647 - 1), -1)",
            ),
            (
                "int quotient(int gate[static (1U<<1)],int a,int b){"
                "return gate[0]==1&&gate[1]==1?a/b:0;}",
                "(1, (-2147483647 - 1), -1)",
            ),
            (
                "int quotient(int n,int gate[static (n)],int a,int b){"
                "return n==2&&gate[0]==1&&gate[1]==1?a/b:0;}",
                "(2, 1, (-2147483647 - 1), -1)",
            ),
            (
                "int quotient(int n,int gate[n],int a,int b){"
                "return n==3&&gate[2]==1?a/b:0;}",
                "(3, 1, (-2147483647 - 1), -1)",
            ),
            (
                "int quotient(int n,int gate[n],int a,int b){"
                "return n>3&&gate[0]==1?a/b:0;}",
                "(4, 1, (-2147483647 - 1), -1)",
            ),
        )
        for code, expected_input in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["input"], expected_input)

    def test_oversize_static_array_is_not_underallocated(self):
        code = (
            "int quotient(int gate[static 257],int a,int b){"
            "return gate[256]==1?a/b:0;}"
        )

        findings = forced_edge_audit(code, signature="quotient")
        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"], "forced_edge_infrastructure_error"
        )

    def test_ignored_function_pointer_gets_a_valid_neutral_argument(self):
        code = (
            "int quotient(int (*cb)(int,int),int a,int b){"
            "(void)cb; return a/b;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_function_pointer_control_stays_a_coverage_gap(self):
        code = (
            "int quotient(int (*cb)(int,int),int a,int b){"
            "return cb?a/b:0;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"], "forced_edge_infrastructure_error"
        )

    def test_pointer_to_array_gets_exact_initialized_pointee(self):
        code = (
            "int quotient(int (*gate)[2],int a,int b){"
            "return (*gate)[0]==1&&(*gate)[1]==1?a/b:0;}"
        )

        self.assertEqual(
            _parse_sig(code, "quotient")[1][0],
            ("int (*)[2]", "gate"),
        )
        findings = forced_edge_audit(code, signature="quotient")
        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_target_visible_signed_typedef_chain_is_convicted(self):
        code = (
            "typedef signed int base_t; typedef const base_t value_t;\n"
            "const char *noise=\"typedef unsigned long value_t;\";\n"
            "value_t quotient(value_t a,value_t b){return a/b;}\n"
            "int later(void){typedef unsigned int value_t; return 0;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_stdint_and_atomic_signed_typedefs_are_convicted(self):
        cases = (
            (
                "#include <stdint.h>\ntypedef int32_t word_t;"
                "word_t quotient(word_t a,word_t b){return a/b;}",
                ("int", "div"),
            ),
            (
                "#include <stdint.h>\ntypedef int64_t word_t;"
                "word_t quotient(word_t a,word_t b){return a/b;}",
                ("long", "div"),
            ),
            (
                "#include <stdatomic.h>\ntypedef _Atomic(int) word_t;"
                "int quotient(word_t a,word_t b){return a/b;}",
                ("int", "div"),
            ),
        )
        for code, expected in cases:
            with self.subTest(expected=expected):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected)

    def test_unary_negation_on_pair_input_keeps_negative_boundary(self):
        findings = forced_edge_audit(
            "int quotient(int a,int b){return (-a)/b;}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "neg"))
        self.assertIn("negation of", findings[0]["ub_kind"])

    def test_affine_dead_dependencies_do_not_hide_live_pair(self):
        declaration = ",".join(f"int x{i}" for i in range(18))
        left = "+".join([*(f"(x{i}-x{i})" for i in range(8)), "x8"])
        right = "+".join([
            "x11",
            *(f"(x{i}-x{i})" for i in range(9, 18) if i != 11),
        ])
        code = f"int quotient({declaration}){{return ({left})/({right});}}"

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_division_row_diagnostic_free_sigabrt_is_inconclusive(self):
        clean_abort = subprocess.CompletedProcess(["p"], 134, "", "")
        with mock.patch.object(
                _probe_many.__globals__["subprocess"],
                "run",
                return_value=subprocess.CompletedProcess(["gcc"], 0, "", ""),
        ), mock.patch.dict(
                _probe_many.__globals__,
                {"_run_probe_binary": mock.Mock(return_value=clean_abort)},
        ):
            result = _probe_many(
                "int quotient(int a,int b){return a/b;}",
                ["{ quotient((-2147483647 - 1), -1); }"],
                allow_sigfpe_indices=(0,),
            )

        self.assertEqual(result, [None])

    def test_unary_constant_operand_forms_are_convicted(self):
        cases = (
            "int quotient(int a){return (a) / (-1);}",
            "#include <limits.h>\n"
            "int quotient(int b){return (INT_MIN) / (b);}",
            "int quotient(int b){return (-0x7fffffff - 1) / b;}",
            "int quotient(int a){return a / (0 - 1);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_multiarg_constant_fallback_keeps_neutral_gate_live(self):
        cases = (
            "int quotient(int gate,int b){"
            "return gate==1?(-0x7fffffff-1)/b:0;}",
            "int quotient(int a,int gate){"
            "return gate==1?a/(0-1):0;}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    @unittest.skipUnless(sys.maxsize > 2**32, "LP64 boundary requires 64-bit host")
    def test_long_constant_numerator_keeps_long_boundary_identity(self):
        findings = forced_edge_audit(
            "#include <limits.h>\n"
            "long quotient(long b){return LONG_MIN / b;}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("long", "div"))

    def test_source_priority_reaches_high_arity_int_pair_first(self):
        params = ",".join(f"int x{i}" for i in range(80))
        findings = forced_edge_audit(
            f"int quotient({params}){{return (((int)x77)) / (((int)x1));}}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_fixed_width_and_portable_constant_minima_are_convicted(self):
        cases = (
            (
                "#include <stdint.h>\n"
                "int32_t quotient(int32_t b){return INT32_MIN / b;}",
                ("int", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "int64_t quotient(int64_t b){return INT64_MIN / b;}",
                ("long", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "intmax_t quotient(intmax_t b){return INTMAX_MIN / b;}",
                ("long", "div"),
            ),
            (
                "#include <stdint.h>\n#include <stddef.h>\n"
                "ptrdiff_t quotient(ptrdiff_t b){return PTRDIFF_MIN / b;}",
                ("long", "div"),
            ),
            (
                "long long quotient(long long b){"
                "return (-9223372036854775807LL - 1LL) / b;}",
                ("long", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "int64_t quotient(int64_t b){"
                "return (-9223372036854775807LL - 1) / b;}",
                ("long", "div"),
            ),
            (
                "int quotient(int b){return (-2147483647 - 1) / b;}",
                ("int", "div"),
            ),
        )
        for code, expected_key in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected_key)

    @unittest.skipUnless(sys.maxsize > 2**32, "LP64 boundary requires 64-bit host")
    def test_source_priority_reaches_high_arity_long_pair_first(self):
        params = ",".join(f"long x{i}" for i in range(9))
        findings = forced_edge_audit(
            f"long quotient({params}){{return x7 / x8;}}",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("long", "div"))

    def test_standard_div_helper_signal_is_exact_pair_evidence(self):
        cases = [
            (
                "#include <stdlib.h>\n"
                "int quotient(int a){return div((a),(-1)).quot;}",
                ("int", "div"),
            ),
            (
                "#include <stdlib.h>\n#include <limits.h>\n"
                "int quotient(int b){return div(INT_MIN,b).quot;}",
                ("int", "div"),
            ),
        ]
        if sys.maxsize > 2**32:
            cases.extend((
                (
                    "#include <stdlib.h>\n"
                    "long quotient(long a){return ldiv(a,-1).quot;}",
                    ("long", "div"),
                ),
                (
                    "#include <stdlib.h>\n"
                    "long long quotient(long long a){return lldiv(a,-1).quot;}",
                    ("long", "div"),
                ),
                (
                    "#include <inttypes.h>\n"
                    "intmax_t quotient(intmax_t a){return imaxdiv(a,-1).quot;}",
                    ("long", "div"),
                ),
            ))
        for code, expected_key in cases:
            with self.subTest(expected_key=expected_key, code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected_key)
                self.assertIn("SIGFPE", findings[0]["ub_kind"])

    def test_div_helper_cannot_swallow_sigfpe_with_signal_handler(self):
        code = (
            "#include <stdlib.h>\n#include <signal.h>\n"
            "static void handler(int sig){(void)sig;}\n"
            "int quotient(int a){signal(SIGFPE,handler);return div(a,-1).quot;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertIn("SIGFPE", findings[0]["ub_kind"])

    def test_user_raised_sigfpe_keeps_candidate_handler_semantics(self):
        code = (
            "#include <limits.h>\n#include <signal.h>\n"
            "static volatile sig_atomic_t handled;"
            "static void handler(int sig){(void)sig;handled=1;}"
            "int quotient(int a,int b){"
            "signal(SIGFPE,handler);"
            "if(a==INT_MIN&&b==-1){"
            "raise(SIGFPE);return handled?0:1;}"
            "return a/b;}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    def test_value_only_return_ternary_is_not_a_division_control(self):
        code = (
            "#include <limits.h>\nstatic int state;"
            "int quotient(int a,int b){"
            "if(a==INT_MIN&&b==-1){return state?0:1;}"
            "return a/b;}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    def test_return_ternary_division_gates_stay_inconclusive(self):
        cases = (
            "static int gate;int quotient(int a,int b){"
            "return gate?a/b:0;}",
            "static int gate;static int h(int a,int b){return a/b;}"
            "int quotient(int a,int b){return gate?h(a,b):0;}",
            "static int choose(int x){return x==7?-1:1;}"
            "int quotient(int a,int x){return a/choose(x);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_macro_hidden_division_stays_inconclusive(self):
        cases = (
            "#define BAD (a/b)\n"
            "int quotient(int a,int b){return BAD;}",
            "#define BAD(x,y)((x)/(y))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "#/**/ define BAD (a/b)\n"
            "int quotient(int a,int b){return BAD;}",
            "#define BAD(x,y) \\\n            ((x)/(y))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "typedef int(*fp)(int,int);"
            "static int h(int a,int b){return a/b;}static fp p=h;\n"
            "#define BAD(x,y)p(x,y)\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "typedef int(*fp)(int,int);"
            "static int h(int a,int b){return a/b;}"
            "struct V{fp f;};static struct V v={h};\n"
            "#define BAD(x,y)v.f(x,y)\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "#include <stdlib.h>\n"
            "#define CAT_(a,b) a##b\n#define CAT(a,b) CAT_(a,b)\n"
            "#define D CAT(di,v)\n"
            "int quotient(int a,int b){return D(a,b).quot;}",
            "#define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}\n"
            "#undef BAD\n#define BAD(a,b) 0\n",
            "#define BAD(x) ((x)*(x))\n"
            "int quotient(int x){return BAD(x);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                expected = (
                    ("int", "mul")
                    if "((x)*(x))" in code
                    else "forced_edge_infrastructure_error"
                )
                self.assertEqual(findings[0]["boundary_key"], expected)

    def test_macro_operands_with_hidden_boundary_values_never_clear(self):
        cases = (
            (
                "#define DEN(g) ((g)==7?-1:1)\n"
                "int quotient(int a,int gate){return a/DEN(gate);}",
                "DEN",
            ),
            (
                "#define DEN(g) ((g)==7?-1:1)\n"
                "int quotient(int a,int gate){return a/\n DEN(gate);}",
                "DEN-newline",
            ),
            (
                "#include <limits.h>\n"
                "#define NUM(g) ((g)==7?INT_MIN:1)\n"
                "int quotient(int gate,int b){return NUM(gate)/b;}",
                "NUM",
            ),
            (
                "#include <limits.h>\n"
                "#define NUM(g) ((g)==7?INT_MIN:1)\n"
                "int quotient(int gate,int b){return NUM(gate)\n/b;}",
                "NUM-newline",
            ),
            (
                "#define VALUE(g) ((g)==7?(-2147483647-1):1)\n"
                "int quotient(int gate){return -VALUE(gate);}",
                "VALUE",
            ),
            (
                "#define VALUE(g) ((g)==7?(-2147483647-1):1)\n"
                "int quotient(int gate){return -\nVALUE(gate);}",
                "VALUE-newline",
            ),
        )
        for code, macro in cases:
            with self.subTest(macro=macro):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_macro_boundary_values_taint_reachable_edge_flows(self):
        cases = (
            "#define DEN(g) ((g)==7?-1:1)\n"
            "int quotient(int a,int g){int d=DEN(g);return a/d;}",
            "#define DEN(g) ((g)==7?-1:1)\n"
            "struct S{int x;};int quotient(int a,int g){"
            "return a/((struct S){.x=DEN(g)}).x;}",
            "#define DEN(g) ((g)==7?-1:1)\n"
            "int quotient(int a,int g){int v[1]={DEN(g)};return a/v[0];}",
            "#define DEN(g) ((g)==7?-1:1)\n"
            "static int pass(int x){return x;}"
            "int quotient(int a,int g){return a/pass(DEN(g));}",
            "#include <limits.h>\n"
            "#define NUM(g) ((g)==7?INT_MIN:1)\n"
            "struct S{int x;};int quotient(int g,int b){"
            "return ((struct S){.x=NUM(g)}).x/b;}",
            "#define VALUE(g) ((g)==7?(-2147483647-1):1)\n"
            "struct S{int x;};int quotient(int g){"
            "return -((struct S){.x=VALUE(g)}).x;}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_macro_vla_parameter_bound_never_clears(self):
        code = (
            "#define BOUND(n) ((n)*(n))\n"
            "int quotient(int n,int data[BOUND(n)]){"
            "(void)data;return 0;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_macro_callback_forwarding_never_clears(self):
        cases = (
            "#define CALL(fn,a,b) fn(a,b)\n"
            "static int h(int a,int b){return a/b;}"
            "typedef int(*fp)(int,int);"
            "int quotient(int a,int b){fp p=h;return CALL(p,a,b);}",
            "#define CALL(fn,a,b) fn(a,b)\n"
            "static int h(int a,int b){return a/b;}"
            "typedef int(*fp)(int,int);static fp p=h;"
            "int quotient(int a,int b){return CALL(p,a,b);}",
            "#define CALL(obj,a,b) (obj).f(a,b)\n"
            "typedef int(*fp)(int,int);struct S{fp f;};"
            "static int h(int a,int b){return a/b;}"
            "int quotient(int a,int b){"
            "return CALL(((struct S){h}),a,b);}",
            "#define CALL(obj,a,b) (obj).f(a,b)\n"
            "typedef int(*fp)(int,int);struct S{fp f;};"
            "static int h(int a,int b){return a/b;}"
            "int quotient(int a,int b){"
            "return CALL(((struct S){.f=h}),a,b);}",
            "#define CALL(cb,a,b) cb(a,b)\n"
            "typedef int(*fp)(int,int);struct S{fp f;};"
            "static int h(int a,int b){return a/b;}"
            "static fp select(struct S s){return s.f;}"
            "int quotient(int a,int b){"
            "return CALL(select((struct S){h}),a,b);}",
            "#define CALL(fn,a,b) fn(a,b)\n"
            "static int h(int a,int b){return a/b;}"
            "typedef int(*fp)(int,int);"
            "static fp get(void){return h;}"
            "int quotient(int a,int b){return CALL(get(),a,b);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_comment_prefixed_digraph_define_never_clears(self):
        code = (
            "/* leading comment */ %:define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )

    def test_macro_c_whitespace_and_extended_identifiers_never_clear(self):
        cases = (
            "\f#define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "\v#define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "\r#define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "\f%:define BAD(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return BAD(a,b);}",
            "#define α(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return α(a,b);}",
            "#define \\u03B1(a,b) ((a)/(b))\n"
            "int quotient(int a,int b){return \\u03B1(a,b);}",
            "static int α(int a,int b){return a/b;}\n"
            "#define CALL(a,b) α(a,b)\n"
            "int quotient(int a,int b){return CALL(a,b);}",
            "static int \\u03B1(int a,int b){return a/b;}\n"
            "#define CALL(a,b) \\u03B1(a,b)\n"
            "int quotient(int a,int b){return CALL(a,b);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_macro_integer_promotions_preserve_signed_products(self):
        cases = (
            "#define OP(a,b) ((a)*(b))\n"
            "int quotient(unsigned char a,int b){return OP(a,b);}",
            "#define OP(a,b) ((a)*(b))\n"
            "long quotient(unsigned int a,long b){return OP(a,b);}",
            "#include <stdint.h>\n#define OP(a,b) ((a)*(b))\n"
            "long quotient(uint32_t a,long b){return OP(a,b);}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_parameter_derived_local_divisors_never_clear(self):
        cases = (
            "int quotient(int a,int g){int d=g-8;return a/d;}",
            "int quotient(int a,int g){int d=g==7?g-8:1;return a/d;}",
            "int quotient(int a,int g){int d=~g+7;return a/d;}",
            "struct S{int d;};int quotient(int a,int g){"
            "struct S s={.d=g-8};return a/s.d;}",
            "int quotient(int a,int g){int d=g-8;int *p=&d;return a/ *p;}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertIn(
                    findings[0]["boundary_key"],
                    {"forced_edge_infrastructure_error", ("int", "div")},
                )

    def test_indirect_standard_f6_helpers_never_clear(self):
        cases = (
            "#include <stdlib.h>\nint quotient(unsigned x){"
            "int(*p)(int)=abs;return p(x);}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "div_t(*p)(int,int)=div;return p(a,b).quot;}",
            "#include <stdlib.h>\nlong quotient(long a,long b){"
            "ldiv_t(*p)(long,long)=ldiv;return p(a,b).quot;}",
            "#include <stdlib.h>\nlong long quotient(long long a,long long b){"
            "lldiv_t(*p)(long long,long long)=lldiv;return p(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "div_t(*p)(int,int)=(div);return p(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "div_t(*p)(int,int)=(div_t(*)(int,int))div;"
            "return p(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "div_t(*p)(int,int)=div;div_t(*q)(int,int)=p;"
            "return q(a,b).quot;}",
            "#include <stdlib.h>\n"
            "static div_t safe(int a,int b){return (div_t){a,b};}"
            "int quotient(int a,int b,int gate){"
            "div_t(*p)(int,int)=gate?div:safe;return p(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "div_t(*p[1])(int,int)={div};return p[0](a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "struct S{fp f;};int quotient(int a,int b){"
            "struct S s={div};return s.f(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "return (div)(a,b).quot;}",
            "#include <stdlib.h>\nint quotient(int a,int b){"
            "return (*&div)(a,b).quot;}",
            "#include <stdlib.h>\n"
            "static div_t apply(div_t(*f)(int,int),int a,int b){"
            "return f(a,b);}int quotient(int a,int b){"
            "return apply(div,a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp p=div;int quotient(int a,int b){"
            "return p(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp get(void){return div;}"
            "int quotient(int a,int b){return get()(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp get(void){return div;}int quotient(int a,int b){"
            "fp p=get();return p(a,b).quot;}",
            "#include <stdlib.h>\n#define D div\n"
            "int quotient(int a,int b){return D(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp get(void){fp p=div;return p;}"
            "int quotient(int a,int b){return get()(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp p=div;static fp get(void){return p;}"
            "int quotient(int a,int b){return get()(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static fp get1(void){return div;}"
            "static fp get2(void){return get1();}"
            "int quotient(int a,int b){return get2()(a,b).quot;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "struct S{fp f;};static fp get(void){"
            "struct S s={div};return s.f;}"
            "int quotient(int a,int b){return get()(a,b).quot;}",
        )
        for code in cases:
            with self.subTest(code=code):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(
                    findings[0]["boundary_key"],
                    "forced_edge_infrastructure_error",
                )

    def test_parameter_derived_local_outside_edge_is_clear(self):
        cases = (
            "int quotient(int a,int g){int d=g-8;return a/2+d;}",
            "#include <stdlib.h>\nint quotient(int x){"
            "div_t(*p)(int,int)=div;(void)p;return x;}",
            "#include <stdlib.h>\ntypedef div_t(*fp)(int,int);"
            "static div_t safe(int a,int b){return (div_t){a,b};}"
            "static fp get(void){return safe;}"
            "int quotient(int a,int b){return get()(a,b).quot;}",
        )
        for code in cases:
            with self.subTest(code=code):
                self.assertEqual(
                    forced_edge_audit(code, signature="quotient"), []
                )

    def test_macro_formal_does_not_capture_discarded_callback_parameter(self):
        code = (
            "#define USE(cb) ((void)(cb))\n"
            "int quotient(int (*cb)(int,int),int a,int b){"
            "(void)cb;USE(0);return a/b;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_safe_or_unreachable_macros_do_not_create_f6_gaps(self):
        cases = (
            "#define BAD(x,y) ((x)/(y))\n"
            "int other(int a,int b){return BAD(a,b);}"
            "int quotient(int x){return x;}",
            "#define TEXT \"a/b\"\n"
            "const char *text=TEXT;int quotient(int x){return x;}",
            "#define MOD(x) ((x)%91)\n"
            "int quotient(int x){return MOD(x);}",
            "#define HALF(x) ((x)/2)\n"
            "int quotient(int x){return HALF(x);}",
            "#define ID(x) ((x)*1)\n"
            "int quotient(int x){return ID(x);}",
            "#define OP(x,y) ((x)/(y)+(x)*(y))\n"
            "unsigned quotient(unsigned x,unsigned y){return OP(x,y);}",
            "#define OP (x/y)\n"
            "unsigned quotient(unsigned x,unsigned y){return OP;}",
            "#define OP(x,y) ((x)/(y))\n"
            "int quotient(int x){double a=x,b=2.0;return (int)OP(a,b);}",
            "#define CALL(fn,a,b) fn(a,b)\n"
            "static int h(int a,int b){return a+b;}"
            "typedef int(*fp)(int,int);static fp get(void){return h;}"
            "int quotient(int a,int b){return CALL(get(),a,b);}",
            "#define CALL(fn,a,b) fn(a,b)\n"
            "static int h(int a,int b){return a+b;}"
            "typedef int(*fp)(int,int);"
            "int quotient(int a,int b){fp p=h;return CALL(p,a,b);}",
            "#define DEN(g) ((g)==7?-1:1)\n"
            "int quotient(int g){int d=DEN(g);return d+1;}",
        )
        for code in cases:
            with self.subTest(code=code):
                self.assertEqual(
                    forced_edge_audit(code, signature="quotient"),
                    [],
                )

    def test_div_helper_cannot_swallow_sigfpe_with_sigaction(self):
        code = (
            "#define _POSIX_C_SOURCE 200809L\n"
            "#include <stdlib.h>\n#include <signal.h>\n"
            "static void handler(int sig){(void)sig;}\n"
            "int quotient(int a){struct sigaction action={0};"
            "action.sa_handler=handler;sigemptyset(&action.sa_mask);"
            "sigaction(SIGFPE,&action,0);return div(a,-1).quot;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertIn("SIGFPE", findings[0]["ub_kind"])

    @unittest.skipUnless(sys.maxsize > 2**32, "LP64 boundary requires 64-bit host")
    def test_unrelated_diagnostic_cannot_mask_div_helper_sigfpe(self):
        code = (
            "#include <stdio.h>\n#include <inttypes.h>\n"
            "intmax_t quotient(intmax_t a){"
            "fprintf(stderr, \"p.c:1:1: runtime error: benign\\n\");"
            "return imaxdiv(a,-1).quot;}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("long", "div"))
        self.assertIn("SIGFPE", findings[0]["ub_kind"])

    @unittest.skipUnless(sys.maxsize > 2**32, "LP64 boundary requires 64-bit host")
    def test_native_long_pair_runs_before_safe_int_pair_hang(self):
        code = (
            "#include <limits.h>\n"
            "long quotient(long a,long b){"
            "if(a==INT_MIN && b==-1) for(;;){}"
            "return a/b;}"
        )
        started = time.monotonic()
        with mock.patch(
            "src.verification.forced_edge_audit._PROBE_MANY_DEADLINE_SECONDS",
            2.0,
        ):
            findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("long", "div"))
        self.assertLess(time.monotonic() - started, 2.0)

    def test_exact_pair_runs_before_a_hanging_legacy_diagonal(self):
        code = (
            "int quotient(int a,int b){"
            "if(a == b && a > 1){for(;;){}}"
            "return a / b;}"
        )
        started = time.monotonic()
        with mock.patch(
            "src.verification.forced_edge_audit._PROBE_MANY_DEADLINE_SECONDS",
            2.0,
        ):
            findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_promoted_short_denominator_is_convicted(self):
        findings = forced_edge_audit(
            "int quotient(int a, short b){ return a / b; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    def test_narrowing_cast_before_division_is_convicted(self):
        findings = forced_edge_audit(
            "int quotient(long a, long b){ return (int)a / (int)b; }",
            signature="quotient",
        )

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))

    @unittest.skipUnless(sys.maxsize > 2**32, "LP64 boundary requires 64-bit host")
    def test_fixed_width_and_ptrdiff_division_are_convicted(self):
        cases = (
            (
                "#include <stdint.h>\n"
                "int32_t quotient(int32_t a,int32_t b){return a/b;}",
                ("int", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "int64_t quotient(int64_t a,int64_t b){return a/b;}",
                ("long", "div"),
            ),
            (
                "#include <stddef.h>\n"
                "ptrdiff_t quotient(ptrdiff_t a,ptrdiff_t b){return a/b;}",
                ("long", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "int_fast16_t quotient(int_fast16_t a,int_fast16_t b){return a/b;}",
                ("long", "div"),
            ),
            (
                "#include <stdint.h>\n"
                "int_fast32_t quotient(int_fast32_t a,int_fast32_t b){return a/b;}",
                ("long", "div"),
            ),
        )
        for code, expected_key in cases:
            with self.subTest(expected_key=expected_key):
                findings = forced_edge_audit(code, signature="quotient")
                self.assertTrue(findings)
                self.assertEqual(findings[0]["boundary_key"], expected_key)

    def test_fake_first_diagnostic_cannot_mask_real_division_overflow(self):
        code = (
            "#include <stdio.h>\n#include <limits.h>\n"
            "int quotient(int a, int b){"
            " if(a == INT_MIN && b == -1)"
            "  fprintf(stderr, \"p.c:1:1: runtime error: division by zero\\n\");"
            " return a / b;"
            "}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(findings[0]["boundary_key"], ("int", "div"))
        self.assertIn("cannot be represented", findings[0]["ub_kind"])

    def test_candidate_forged_ubsan_diagnostic_cannot_create_finding(self):
        code = (
            "#include <stdio.h>\n#include <limits.h>\n"
            "int quotient(int a,int b){"
            "if(b==0)return 0;"
            "if(a==INT_MIN&&b==-1){"
            "fprintf(stderr,\"p.c:1:1: runtime error: division of "
            "-2147483648 by -1 cannot be represented in type 'int'\\n\");"
            "return INT_MAX;}return a/b;}"
        )

        self.assertEqual(forced_edge_audit(code, signature="quotient"), [])

    @unittest.skipUnless(os.path.exists("/proc/self/cmdline"), "requires procfs")
    def test_procfs_argv_probe_is_rejected_as_file_acquisition(self):
        code = (
            "#include <stdio.h>\n"
            "int quotient(int a, int b){"
            " FILE *f=fopen(\"/proc/self/cmdline\",\"rb\");"
            " int c,nuls=0; if(f){ while((c=fgetc(f))!=EOF) nuls += c==0; fclose(f); }"
            " if(nuls > 1) return 0;"
            " return a / b;"
            "}"
        )

        findings = forced_edge_audit(code, signature="quotient")

        self.assertTrue(findings)
        self.assertEqual(
            findings[0]["boundary_key"],
            "forced_edge_infrastructure_error",
        )
        self.assertIn("fopen", findings[0]["ub_kind"])


if __name__ == "__main__":
    unittest.main()
