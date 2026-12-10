"""Phase 1 (evolvecoder_test_evolution_20260702): the deterministic mutation core.

`evolve_inputs` is a pure, offline, RNG-free input-battery evolver. Its magnitudes
come ONLY from the shared `overflow_taxonomy` (the S9 single-source-of-truth the F6
gate + teacher rule-9 already share) plus the literals parsed from the sample's own
testbench -- never forked/hard-coded overflow magnitudes. This file locks in that
no-drift property, determinism, and the round-evolution contract before any wiring.
"""

import importlib
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.verification import test_evolution as te
from src.generation.overflow_taxonomy import (
    INT_MAX,
    INT_MIN,
    LONG_MAX,
    LONG_MIN,
    SIGNED_DIVISION_OVERFLOW_PAIRS,
    candidate_boundary_set,
    negative_edge_set,
)


_SIG_1 = "int square(int n)"
_SIG_2 = "int prod(int a, int b)"


class TestNoHardcodedMagnitudes(unittest.TestCase):
    def test_module_source_has_no_forked_overflow_magnitudes(self):
        # S9 (mirror F6): the module must not hard-code any overflow magnitude -- they
        # must all flow from overflow_taxonomy so GEN and GATE cannot drift.
        source = importlib.util.find_spec("src.verification.test_evolution").origin
        with open(source, encoding="utf-8") as fh:
            text = fh.read()
        for forbidden in ("46341", "46340", "2147483647", "2147483648",
                          "1291", "1290", "3037000500", "3037000499"):
            self.assertNotIn(
                forbidden, text,
                f"hard-coded overflow magnitude {forbidden} in test_evolution.py "
                "-- derive it from overflow_taxonomy instead (S9 no-drift)",
            )


    def test_no_platform_branch_in_source(self):
        # Parity-policy conformance: the discrimination decision must depend only on the
        # deterministic oracle outcome -- no per-OS branch anywhere in the module.
        source = importlib.util.find_spec("src.verification.test_evolution").origin
        with open(source, encoding="utf-8") as fh:
            text = fh.read()
        for forbidden in ("sys.platform", "os.name", "__APPLE__", "darwin", "platform.system"):
            self.assertNotIn(forbidden, text,
                             f"per-OS token {forbidden!r} in test_evolution.py breaks parity policy")


class TestTaxonomyAndSeedSourcing(unittest.TestCase):
    def test_linux_lp64_wide_alias_requirements_preserve_signedness(self):
        signed_types = (
            "long",
            "int64_t",
            "intmax_t",
            "intptr_t",
            "ptrdiff_t",
            "ssize_t",
        )
        unsigned_types = (
            "unsigned long",
            "uint64_t",
            "uintmax_t",
            "uintptr_t",
            "size_t",
        )

        for param_type in signed_types + unsigned_types:
            with self.subTest(param_type=param_type):
                required = te._resolved_type_requirements([param_type])
                self.assertTrue(
                    any(value > INT_MAX for row in required for value in row),
                    required,
                )
                self.assertNotIn((LONG_MIN,), required)
                negative_rows = te._unary_negative_rows([param_type])
                if param_type in signed_types:
                    self.assertIn((LONG_MIN,), negative_rows)
                else:
                    self.assertEqual(negative_rows, [])

    def test_inputs_are_within_the_taxonomy_plus_seed_closure(self):
        seed = 7  # a bench literal that is NOT a taxonomy boundary
        battery = te.evolve_inputs([(seed,)], _SIG_1, round_idx=1)
        scalars = {v for tup in battery for v in tup}
        # Allowed atoms: the taxonomy boundaries + negative edges + the seed, each
        # closed under the +/-1 off-by-one and sign-flip transforms.
        atoms = set(candidate_boundary_set()) | set(negative_edge_set()) | {seed}
        allowed = set()
        for a in atoms:
            allowed.update({a, a - 1, a + 1, -a, -a - 1, -a + 1})
        self.assertTrue(
            scalars <= allowed,
            f"inputs escaped the taxonomy+seed closure: {sorted(scalars - allowed)}",
        )

    def test_seed_literal_and_a_taxonomy_boundary_are_present(self):
        seed = 9999
        battery = te.evolve_inputs([(seed,)], _SIG_1, round_idx=1)
        scalars = {v for tup in battery for v in tup}
        self.assertIn(seed, scalars, "seed bench literal must survive into the battery")
        self.assertTrue(
            scalars & set(candidate_boundary_set()),
            "at least one taxonomy boundary must appear in the evolved battery",
        )

    def test_bench_seeds_come_only_from_direct_target_call_arguments(self):
        bench = (
            "int f(long); int helper(long); "
            "int main(void){ /* f(41) */ "
            "const char *text=\"f(42)\"; (void)text; "
            "if (f((long)7) != 8) return 1; "
            "if (helper(99) != 99) return 2; "
            f"return {LONG_MAX} == LONG_MAX ? 0 : 3; }}"
        )

        self.assertEqual(te._bench_seed_inputs(bench, "f"), [(7,)])

    def test_generic_long_battery_excludes_minimum_lineage(self):
        battery = te.evolve_inputs(
            [],
            "long identity(long n)",
            round_idx=2,
        )

        self.assertNotIn((LONG_MIN,), battery)
        self.assertNotIn((LONG_MIN + 1,), battery)
        self.assertNotIn((LONG_MIN + 2,), battery)
        self.assertIn((LONG_MIN,), te._unary_negative_rows(["long"]))

    def test_unsigned_long_has_no_specialized_signed_minimum(self):
        battery = te.evolve_inputs(
            [],
            "unsigned long identity(unsigned long n)",
            round_idx=2,
        )

        self.assertNotIn((LONG_MIN,), battery)
        self.assertEqual(te._unary_negative_rows(["unsigned long"]), [])

    def test_long_return_does_not_authorize_long_inputs_for_int_parameter(self):
        battery = te.evolve_inputs([], "long widen(int n)", round_idx=0)

        self.assertTrue(all(INT_MIN <= value <= INT_MAX for row in battery for value in row))
        self.assertNotIn((LONG_MIN,), battery)

    def test_mixed_diagonal_signature_omits_long_range_inputs(self):
        battery = te.evolve_inputs([], "long mixed(long wide, int narrow)", round_idx=0)
        long_min, neg_one = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]

        self.assertIn((long_min, neg_one), battery)
        diagonal = [row for row in battery if len(set(row)) == 1]
        self.assertTrue(
            all(INT_MIN <= value <= INT_MAX for row in diagonal for value in row)
        )

    def test_perturbation_stays_inside_the_argument_domain(self):
        int_battery = te.evolve_inputs([], "int identity(int n)", round_idx=1)
        long_battery = te.evolve_inputs([], "long identity(long n)", round_idx=1)

        self.assertTrue(all(INT_MIN <= value <= INT_MAX for row in int_battery for value in row))
        self.assertTrue(all(LONG_MIN <= value <= LONG_MAX for row in long_battery for value in row))

    def test_caller_responsibility_extremes_cannot_reenter_from_seeds(self):
        int_battery = te.evolve_inputs(
            [(INT_MIN,), (INT_MAX,), (INT_MAX - 1,)],
            "int dec(int n)",
            round_idx=1,
        )
        long_battery = te.evolve_inputs(
            [(LONG_MIN,), (LONG_MAX,), (LONG_MAX - 1,)],
            "long dec(long n)",
            round_idx=1,
        )

        self.assertTrue(
            {(INT_MIN,), (INT_MAX,), (INT_MAX - 1,)}.isdisjoint(int_battery)
        )
        self.assertTrue(
            {(LONG_MIN,), (LONG_MAX,), (LONG_MAX - 1,)}.isdisjoint(long_battery)
        )

    def test_int_division_pairs_cover_both_ordered_positions(self):
        battery = te.evolve_inputs([], "int quotient(int a, int b)", round_idx=0)
        int_min, neg_one = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]

        self.assertIn((int_min, neg_one), battery)
        self.assertIn((neg_one, int_min), battery)

    def test_long_division_pairs_cover_both_ordered_positions(self):
        battery = te.evolve_inputs([], "long quotient(long a, long b)", round_idx=0)
        long_min, neg_one = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]

        self.assertIn((long_min, neg_one), battery)
        self.assertIn((neg_one, long_min), battery)

    def test_mixed_rank_division_pairs_cover_casted_and_direct_widths(self):
        battery = te.evolve_inputs([], "long quotient(long wide, int narrow)", round_idx=0)
        long_min, neg_one = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]
        int_min, _ = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]

        self.assertIn((long_min, neg_one), battery)
        self.assertIn((int_min, neg_one), battery)
        self.assertIn((neg_one, int_min), battery)

    def test_division_pair_keeps_other_arguments_neutral(self):
        battery = te.evolve_inputs(
            [], "int quotient(int a, int b, int gate)", round_idx=0
        )
        int_min, neg_one = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]

        self.assertIn((int_min, neg_one, 1), battery)
        self.assertIn((neg_one, int_min, 1), battery)


class TestDeterminism(unittest.TestCase):
    def test_byte_identical_across_two_calls(self):
        a = te.evolve_inputs([(3,)], _SIG_1, round_idx=2)
        b = te.evolve_inputs([(3,)], _SIG_1, round_idx=2)
        self.assertEqual(a, b)

    def test_reproducible_across_reimport(self):
        first = te.evolve_inputs([(3,)], _SIG_1, round_idx=2)
        mod = importlib.reload(importlib.import_module("src.verification.test_evolution"))
        second = mod.evolve_inputs([(3,)], _SIG_1, round_idx=2)
        self.assertEqual(first, second)

    def test_output_is_sorted_and_deduped(self):
        battery = te.evolve_inputs([(3,), (3,), (1,)], _SIG_1, round_idx=1)
        self.assertEqual(battery, sorted(set(battery)))


class TestRoundEvolution(unittest.TestCase):
    def test_later_round_is_a_superset(self):
        # Evolution ADDS harder inputs each round; it never drops what an earlier round found.
        r0 = set(te.evolve_inputs([(5,)], _SIG_1, round_idx=0))
        r1 = set(te.evolve_inputs([(5,)], _SIG_1, round_idx=1))
        r2 = set(te.evolve_inputs([(5,)], _SIG_1, round_idx=2))
        self.assertTrue(r0 <= r1 <= r2)

    def test_arity_follows_signature(self):
        one = te.evolve_inputs([(5,)], _SIG_1, round_idx=0)
        two = te.evolve_inputs([(5, 5)], _SIG_2, round_idx=0)
        self.assertTrue(all(len(t) == 1 for t in one))
        self.assertTrue(all(len(t) == 2 for t in two))


class TestBatchedDiscrimination(unittest.TestCase):
    def test_resolved_wide_typedefs_drive_required_generic_rows(self):
        cases = (
            (
                "typedef long wide_t; wide_t f(wide_t value){ return -value; }",
                "wide_t f(wide_t value)",
                "long",
            ),
            (
                "#include <stdint.h>\nint64_t f(int64_t value){ return -value; }",
                "int64_t f(int64_t value)",
                "int64_t",
            ),
        )

        def clear_probe(code, blocks, verifier=None, stop_when=None, *,
                        deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        real_evolve = te.evolve_inputs
        for code, signature, resolved_type in cases:
            batteries = []

            def capture(*args, **kwargs):
                battery = real_evolve(*args, **kwargs)
                batteries.append(battery)
                return battery

            with self.subTest(signature=signature), \
                 mock.patch.object(te, "evolve_inputs", side_effect=capture), \
                 mock.patch.object(te, "_probe_many", side_effect=clear_probe):
                out = te.evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=object(),
                    active_code=code,
                )

            required = te._resolved_type_requirements([resolved_type])
            self.assertTrue(required, signature)
            self.assertNotIn((LONG_MIN,), required)
            self.assertTrue(
                any(value > INT_MAX for row in required for value in row),
                required,
            )
            self.assertTrue(required <= set(batteries[0]), (signature, batteries[0]))
            self.assertTrue(out["coverage_complete"], out)
            self.assertIsNone(out["evidence_kind"])

    def test_missing_resolved_wide_rows_prevents_complete_marker(self):
        cases = (
            (
                "typedef long wide_t; wide_t f(wide_t value){ return -value; }",
                "wide_t f(wide_t value)",
            ),
            (
                "#include <stdint.h>\nint64_t f(int64_t value){ return -value; }",
                "int64_t f(int64_t value)",
            ),
        )

        def clear_probe(code, blocks, verifier=None, stop_when=None, *,
                        deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        real_evolve = te.evolve_inputs
        for code, signature in cases:
            def omit_with_real(*args, **kwargs):
                battery = real_evolve(*args, **kwargs)
                required = te._resolved_type_requirements(
                    kwargs.get("resolved_param_types") or (),
                )
                return [row for row in battery if row not in required]

            with self.subTest(signature=signature), \
                 mock.patch.object(te, "evolve_inputs", side_effect=omit_with_real), \
                 mock.patch.object(te, "_probe_many", side_effect=clear_probe):
                out = te.evolve_and_discriminate(
                    code, "", signature, rounds=1, verifier=object(),
                    active_code=code,
                )

            self.assertFalse(out["coverage_complete"], out)
            self.assertGreater(
                out["probe_telemetry"]["required_type_inputs_missing"], 0
            )

    def test_unsupported_generic_signatures_are_explicitly_inapplicable(self):
        cases = (
            (
                "int f(const char *s){ return s[0] != 0; }",
                "int f(const char *s)",
            ),
            (
                "int f(int values[2]){ return values[0]; }",
                "int f(int values[2])",
            ),
            (
                "struct Pair { int value; }; "
                "int f(struct Pair pair){ return pair.value; }",
                "int f(struct Pair pair)",
            ),
            (
                "int f(short value){ return value; }",
                "int f(short value)",
            ),
            (
                "#include <stdint.h>\nint f(int16_t value){ return value; }",
                "int f(int16_t value)",
            ),
            (
                "int f(long double value){ return value != 0; }",
                "int f(long double value)",
            ),
        )
        for code, signature in cases:
            with self.subTest(signature=signature), \
                 mock.patch.object(
                     te,
                     "_probe_many",
                     side_effect=AssertionError("unsupported generic row was probed"),
                 ):
                out = te.evolve_and_discriminate(
                    code, "", signature, rounds=2, verifier=object(),
                    active_code=code,
                )

            self.assertFalse(out["applicable"], out)
            self.assertIsNone(out["applicability_mode"], out)
            self.assertEqual(
                out["skip_reason"], "unsupported_generic_signature", out
            )
            self.assertFalse(out["discriminated"], out)
            self.assertFalse(out["coverage_complete"], out)
            self.assertEqual(out["rounds_run"], 0)
            self.assertEqual(
                out["probe_telemetry"],
                {
                    "clear": 0,
                    "findings": 0,
                    "inconclusive": 0,
                    "requested": 0,
                    "unassessed": 0,
                },
            )

    def test_unresolved_target_returns_canonical_inapplicable_marker(self):
        out = te.evolve_and_discriminate(
            "", "", None, rounds=2, verifier=object()
        )

        self.assertEqual(out, te.inapplicable_marker("unresolved_target_signature"))

    def test_aggregate_field_division_is_not_neutral_probe_complete(self):
        with mock.patch.object(
            te,
            "_probe_many",
            side_effect=AssertionError("unresolved operand roles must not be probed"),
        ):
            out = te.evolve_and_discriminate(
                "struct Pair { int a, b; };"
                "int f(const struct Pair *p){ return p->a / p->b; }",
                "",
                "int f(const struct Pair *p)",
                rounds=2,
                verifier=object(),
            )

        self.assertTrue(out["applicable"], out)
        self.assertEqual(out["applicability_mode"], "signed_division_only")
        self.assertIsNone(out["skip_reason"])
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"]["unresolved_division_operand_roles"], 1
        )

    def test_partial_division_role_recovery_stays_incomplete(self):
        blocks = []

        def clear_probe(code, rows, verifier=None, stop_when=None, *,
                        deadline=None, allow_sigfpe_indices=(), telemetry=None):
            blocks.extend(rows)
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(rows)
                telemetry["clear"] = telemetry.get("clear", 0) + len(rows)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(rows)

        code = (
            "struct Pair { int a, b; };"
            "int f(const struct Pair *p,int x,int y){"
            "return p->a / p->b + x / y;}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=clear_probe):
            out = te.evolve_and_discriminate(
                code,
                "",
                "int f(const struct Pair *p, int x, int y)",
                rounds=2,
                verifier=object(),
            )

        self.assertGreater(len(blocks), 0, out)
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"]["unresolved_division_expressions"], 1
        )

    def test_compiler_signature_beats_inactive_different_interface(self):
        calls = []
        probe_sources = []

        def finding_probe(candidate_code, blocks, verifier=None, stop_when=None, *,
                          deadline=None, allow_sigfpe_indices=(), telemetry=None):
            probe_sources.append(candidate_code)
            calls.extend(blocks)
            results = ["signed integer overflow"] + [None] * (len(blocks) - 1)
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["findings"] = telemetry.get("findings", 0) + 1
                telemetry.setdefault("clear", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry["unassessed"] = (
                    telemetry.get("unassessed", 0) + len(blocks) - 1
                )
                telemetry["stopped_conclusively"] = True
            return results

        code = (
            "#if 0\n"
            "int f(const char *text){return text[0];}\n"
            "#endif\n"
            "int f(int value){return value * value;}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=finding_probe):
            out = te.evolve_and_discriminate(
                code,
                "int main(void){return f(2) == 4 ? 0 : 1;}",
                "int f(int value)",
                rounds=1,
                verifier=object(),
                active_code="int f(int value){return value * value;}",
            )

        self.assertGreater(len(calls), 0, out)
        self.assertEqual(probe_sources, [code, code])
        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["applicability_mode"], "generic_numeric")

    def test_raw_directive_without_active_view_is_inapplicable(self):
        code = (
            "#if 0\nint f(int x){return -x;}\n#endif\n"
            "int f(int x){return x;}"
        )
        with mock.patch.object(
            te,
            "_probe_many",
            side_effect=AssertionError("ambiguous raw source must not be probed"),
        ):
            out = te.evolve_and_discriminate(
                code, "", "int f(int x)", rounds=1, verifier=object()
            )

        self.assertEqual(out, te.inapplicable_marker("unresolved_target_signature"))

    def test_active_source_derivation_fault_is_inapplicable(self):
        class BrokenCompilerVerifier:
            def _verdict_toolchain(self):
                raise RuntimeError("compiler unavailable")

            def _gcc_run(self, *_args, **_kwargs):
                raise AssertionError("toolchain selection already failed")

        with mock.patch.object(
            te,
            "_probe_many",
            side_effect=AssertionError("failed derivation must not be probed"),
        ):
            out = te.evolve_and_discriminate(
                "int f(int x){return x;}",
                "",
                "int f(int x)",
                rounds=1,
                verifier=BrokenCompilerVerifier(),
            )

        self.assertEqual(out, te.inapplicable_marker("unresolved_target_signature"))

    def test_mixed_signature_keeps_only_typed_division_evolution(self):
        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
            return [None] * len(blocks)

        code = (
            "struct Gate { int enabled; };"
            "int quotient(struct Gate gate,int a,int b){"
            "return gate.enabled == 1 ? a / b : 0;}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=fake_probe_many), \
             mock.patch.object(
                 te,
                 "evolve_inputs",
                 side_effect=AssertionError("generic battery must not run"),
             ):
            out = te.evolve_and_discriminate(
                code,
                "",
                "int quotient(struct Gate gate, int a, int b)",
                rounds=2,
                verifier=object(),
            )

        self.assertTrue(out["applicable"], out)
        self.assertEqual(out["applicability_mode"], "signed_division_only")
        self.assertIsNone(out["skip_reason"])
        self.assertFalse(out["discriminated"], out)
        self.assertEqual(out["rounds_run"], 0)
        self.assertFalse(out["coverage_complete"], out)
        self.assertGreater(
            out["probe_telemetry"].get("coverage_gaps", 0), 0, out
        )
        self.assertGreater(out["probe_telemetry"]["requested"], 0)

    def test_unprofiled_division_controls_never_report_complete_clear(self):
        def clear_probe(code, blocks, verifier=None, stop_when=None, *,
                        deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = (
                    telemetry.get("requested", 0) + len(blocks)
                )
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        cases = (
            (
                "static int h(int gate,int a,int b){"
                "if(gate%5!=2)return 0;return a/b;}"
                "int q(int gate,int a,int b){return h(gate,a,b);}",
                "int q(int gate, int a, int b)",
            ),
            (
                "int q(int gate,int a,int b){int g=gate%5;"
                "if(g!=2)return 0;return a/b;}",
                "int q(int gate, int a, int b)",
            ),
            (
                "int gate=0;int q(void){if(gate!=2)return 0;"
                "int a=(-2147483647-1),b=-1;return a/b;}",
                "int q(void)",
            ),
        )
        for code, signature in cases:
            with self.subTest(code=code):
                with mock.patch.object(
                    te, "_probe_many", side_effect=clear_probe
                ):
                    out = te.evolve_and_discriminate(
                        code, "", signature, rounds=1, verifier=object()
                    )
                self.assertFalse(out["discriminated"], out)
                self.assertFalse(out["coverage_complete"], out)
                self.assertGreater(
                    out["probe_telemetry"].get("coverage_gaps", 0), 0, out
                )

    def test_division_only_finding_has_structured_evidence(self):
        diagnostic = (
            "division of -2147483648 by -1 cannot be represented in type 'int'"
        )

        def finding_probe(code, blocks, verifier=None, stop_when=None, *,
                          deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["findings"] = telemetry.get("findings", 0) + 1
                telemetry["clear"] = telemetry.get("clear", 0)
                telemetry["inconclusive"] = telemetry.get("inconclusive", 0)
                telemetry["unassessed"] = (
                    telemetry.get("unassessed", 0) + len(blocks) - 1
                )
                telemetry["stopped_conclusively"] = True
            return [diagnostic] + [None] * (len(blocks) - 1)

        code = (
            "struct Gate { int enabled; };"
            "int quotient(struct Gate gate,int a,int b){"
            "return gate.enabled == 1 ? a / b : 0;}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=finding_probe):
            out = te.evolve_and_discriminate(
                code,
                "",
                "int quotient(struct Gate gate, int a, int b)",
                rounds=2,
                verifier=object(),
            )

        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["applicability_mode"], "signed_division_only")
        self.assertEqual(out["evidence_kind"], "signed_division_overflow")

    def test_reachable_helper_division_probes_exact_caller_witness(self):
        diagnostic = (
            "division of -2147483648 by -1 cannot be represented in type 'int'"
        )
        cases = (
            (
                "static int helper(int a,int b){return a/b;}"
                "int quotient(int a,int b){return helper(a,b);}",
                "int quotient(int a, int b)",
                "quotient((-2147483647 - 1),-1)",
                (-2147483648, -1),
            ),
            (
                "#include <limits.h>\n"
                "static int helper(int a,int b){return a/b;}"
                "int quotient(int x,int y){return helper("
                "x==2?INT_MIN:1,y==3?-1:1);}",
                "int quotient(int x, int y)",
                "quotient(2,3)",
                (2, 3),
            ),
        )
        for code, signature, needle, expected in cases:
            blocks_seen = []

            def finding_probe(
                    _code, blocks, verifier=None, stop_when=None, *,
                    deadline=None, allow_sigfpe_indices=(), telemetry=None):
                blocks_seen.extend(blocks)
                hit = next(
                    (index for index, block in enumerate(blocks)
                     if needle in block),
                    None,
                )
                results = [None] * len(blocks)
                if hit is not None:
                    results[hit] = diagnostic
                if telemetry is not None:
                    telemetry["requested"] = (
                        telemetry.get("requested", 0) + len(blocks)
                    )
                    telemetry["clear"] = telemetry.get("clear", 0) + (
                        len(blocks) if hit is None else hit
                    )
                    telemetry["findings"] = telemetry.get("findings", 0) + (
                        hit is not None
                    )
                    telemetry["inconclusive"] = telemetry.get(
                        "inconclusive", 0
                    )
                    telemetry["unassessed"] = telemetry.get(
                        "unassessed", 0
                    ) + (0 if hit is None else len(blocks) - hit - 1)
                    if hit is not None:
                        telemetry["stopped_conclusively"] = True
                return results

            with self.subTest(expected=expected), mock.patch.object(
                te, "_probe_many", side_effect=finding_probe
            ):
                out = te.evolve_and_discriminate(
                    code,
                    "",
                    signature,
                    rounds=1,
                    verifier=object(),
                    active_code=code,
                )

            self.assertTrue(any(needle in block for block in blocks_seen), out)
            self.assertTrue(out["discriminated"], out)
            self.assertTrue(out["coverage_complete"], out)
            self.assertEqual(out["evolved_input"], expected)
            self.assertEqual(out["evidence_kind"], "signed_division_overflow")

    def test_affine_helper_amplification_leads_round_zero(self):
        blocks_seen = []
        diagnostic = (
            "signed integer overflow: 46341 * 46341 cannot be represented "
            "in type 'int'"
        )

        def finding_probe(
                _code, blocks, verifier=None, stop_when=None, *,
                deadline=None, allow_sigfpe_indices=(), telemetry=None):
            blocks_seen.extend(blocks)
            hit = next(
                (index for index, block in enumerate(blocks)
                 if "q(46342)" in block),
                None,
            )
            results = [None] * len(blocks)
            if hit is not None:
                results[hit] = diagnostic
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + (
                    len(blocks) if hit is None else hit
                )
                telemetry["findings"] = telemetry.get("findings", 0) + (
                    hit is not None
                )
                telemetry["inconclusive"] = telemetry.get("inconclusive", 0)
                telemetry["unassessed"] = telemetry.get("unassessed", 0) + (
                    0 if hit is None else len(blocks) - hit - 1
                )
                if hit is not None:
                    telemetry["stopped_conclusively"] = True
            return results

        code = (
            "static int h(int x){return x*x;}"
            "int q(int x){return h(x-1);}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=finding_probe):
            out = te.evolve_and_discriminate(
                code, "", "int q(int x)", rounds=1, verifier=object()
            )

        self.assertTrue(any("q(46342)" in block for block in blocks_seen), out)
        self.assertTrue(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["evolved_input"], (46342,))

    def test_direct_helper_amplification_remains_complete(self):
        blocks_seen = []

        def clear_probe(
                _code, blocks, verifier=None, stop_when=None, *,
                deadline=None, allow_sigfpe_indices=(), telemetry=None):
            blocks_seen.extend(blocks)
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        code = (
            "static int h(int x){return x*x;}"
            "int q(int x){return h(x);}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=clear_probe):
            out = te.evolve_and_discriminate(
                code, "", "int q(int x)", rounds=1, verifier=object()
            )

        self.assertTrue(any("q(46341)" in block for block in blocks_seen), out)
        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)

    def test_small_constant_helper_factor_remains_complete(self):
        def clear_probe(
                _code, blocks, verifier=None, stop_when=None, *,
                deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        code = (
            "static int h(int x){return x*3;}"
            "int q(int x){return h(x-1);}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=clear_probe):
            out = te.evolve_and_discriminate(
                code, "", "int q(int x)", rounds=1, verifier=object()
            )

        self.assertFalse(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"].get(
                "unresolved_reachable_helper_edges", 0
            ),
            0,
        )

    def test_unresolved_transformed_multi_input_edge_stays_incomplete(self):
        def clear_probe(
                _code, blocks, verifier=None, stop_when=None, *,
                deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry.setdefault("findings", 0)
                telemetry.setdefault("inconclusive", 0)
                telemetry.setdefault("unassessed", 0)
            return [None] * len(blocks)

        code = (
            "static int h(int x,int y){return x*y;}"
            "int q(int x){return h(x==2?100000:1,x==3?100000:1);}"
        )
        with mock.patch.object(te, "_probe_many", side_effect=clear_probe):
            out = te.evolve_and_discriminate(
                code, "", "int q(int x)", rounds=1, verifier=object()
            )

        self.assertFalse(out["discriminated"], out)
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(
            out["probe_telemetry"]["unresolved_reachable_helper_edges"], 1
        )

    def test_container_compile_reserves_cleanup_inside_deadline(self):
        calls = []

        class TimeoutVerifier:
            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _gcc_run(self, _cc, _args, _container, _directory, **kwargs):
                calls.append(kwargs)
                raise subprocess.TimeoutExpired(["docker", "run"], kwargs["timeout"])

        telemetry = {}
        budget = 1.5
        result = te._probe_many(
            "int id(int x){return x;}",
            ["{ id(1); }"],
            verifier=TimeoutVerifier(),
            deadline=time.monotonic() + budget,
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(len(calls), 1)
        self.assertGreater(calls[0]["cleanup_timeout"], 0)
        self.assertLessEqual(
            calls[0]["timeout"] + calls[0]["cleanup_timeout"],
            budget,
        )
        self.assertEqual(telemetry["inconclusive"], 1)

    def test_container_compile_does_not_launch_without_cleanup_reserve(self):
        calls = []

        class TimeoutVerifier:
            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _gcc_run(self, _cc, _args, _container, _directory, **kwargs):
                calls.append(kwargs)
                raise AssertionError("container compile must not launch")

        telemetry = {}
        result = te._probe_many(
            "int id(int x){return x;}",
            ["{ id(1); }"],
            verifier=TimeoutVerifier(),
            deadline=time.monotonic() + 0.5,
            telemetry=telemetry,
        )

        self.assertEqual(result, [None])
        self.assertEqual(calls, [])
        self.assertTrue(telemetry["deadline_exhausted"])
        self.assertEqual(telemetry["unassessed"], 1)

    def test_container_execution_does_not_launch_without_cleanup_reserve(self):
        gcc_calls = []
        execution_calls = []
        clock = [100.0]

        class TimeoutVerifier:
            def _verdict_toolchain(self):
                return ("container", "gcc")

            def _gcc_run(self, _cc, args, _container, directory, **_kwargs):
                gcc_calls.append(tuple(args))
                if "-E" in args:
                    output_name = args[args.index("-o") + 1]
                    with open(
                        os.path.join(directory, output_name),
                        "w",
                        encoding="utf-8",
                    ) as handle:
                        handle.write("int id(int x){return x;}\n")
                clock[0] += 2.05
                return subprocess.CompletedProcess(args, 0, "", "")

            def _compile_container(self, _directory, args):
                gcc_calls.append(tuple(args))
                clock[0] += 2.05
                return (["true"], "batch-link")

            def _docker_kill(self, _name, timeout=15):
                del timeout

            def _communicate_capped(self, proc, _timeout):
                stdout, stderr = proc.communicate()
                return (
                    stdout.decode("utf-8", "replace"),
                    stderr.decode("utf-8", "replace"),
                    False,
                    False,
                )

        telemetry = {}
        with mock.patch.object(
            te.time, "monotonic", side_effect=lambda: clock[0]
        ), mock.patch.dict(
            te._probe_many.__globals__,
            {"_run_probe_binary": lambda *_args, **_kwargs: execution_calls.append(1)},
        ):
            result = te._probe_many(
                "int id(int x){return x;}",
                ["{ id(1); }"],
                verifier=TimeoutVerifier(),
                deadline=105.0,
                telemetry=telemetry,
            )

        self.assertEqual(result, [None])
        self.assertEqual(len(gcc_calls), 2)
        self.assertEqual(execution_calls, [])
        self.assertTrue(telemetry["deadline_exhausted"])
        self.assertEqual(telemetry["unassessed"], 1)

    def test_each_round_batches_only_new_inputs_under_one_deadline(self):
        batteries = (
            [(10,), (20,)],
            [(10,), (20,), (30,)],
            [(10,), (20,), (30,), (40,)],
        )
        calls = []

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            calls.append((tuple(blocks), verifier, stop_when, deadline))
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
                telemetry["compile_groups"] = telemetry.get("compile_groups", 0) + 1
            return [None] * len(blocks)

        verifier = object()
        with mock.patch.object(te, "evolve_inputs", side_effect=batteries), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int id(int n){ return n; }",
                "",
                "int id(int n)",
                rounds=3,
                verifier=verifier,
            )

        self.assertFalse(out["discriminated"], out)
        self.assertEqual(out["rounds_run"], 3)
        self.assertTrue(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"]["requested"], 5)
        self.assertEqual(out["probe_telemetry"]["clear"], 5)
        self.assertEqual(len(calls), 4)
        self.assertEqual([len(call[0]) for call in calls], [1, 2, 1, 1])
        self.assertIn("id(10)", calls[1][0][0])
        self.assertIn("id(20)", calls[1][0][1])
        self.assertIn("id(30)", calls[2][0][0])
        self.assertIn("id(40)", calls[3][0][0])
        self.assertTrue(all(call[1] is verifier for call in calls))
        self.assertEqual(len({call[3] for call in calls}), 1)
        self.assertFalse(calls[1][2](0, None))
        self.assertTrue(calls[1][2](0, "runtime error"))

    def test_round_materialization_is_chunked(self):
        calls = []

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            calls.append(tuple(blocks))
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
            return [None] * len(blocks)

        battery = [(100_000 + index,) for index in range(70)]
        with mock.patch.object(te, "evolve_inputs", return_value=battery), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int id(int n){ return n; }", "", "int id(int n)",
                rounds=1, verifier=object(),
            )

        self.assertEqual([len(call) for call in calls], [1, 32, 32, 6])
        self.assertTrue(out["coverage_complete"], out)

    def test_round_input_cap_is_visible_and_incomplete(self):
        calls = []

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            calls.append(tuple(blocks))
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
            return [None] * len(blocks)

        battery = [
            (100_000 + index,)
            for index in range(te._MAX_EVOLUTION_INPUTS_PER_ROUND + 1)
        ]
        with mock.patch.object(te, "evolve_inputs", return_value=battery), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int id(int n){ return n; }", "", "int id(int n)",
                rounds=1, verifier=object(),
            )

        self.assertEqual(
            sum(map(len, calls)), te._MAX_EVOLUTION_INPUTS_PER_ROUND + 1
        )
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"]["round_inputs_truncated"], 1)

    def test_excessive_round_budget_is_bounded_and_incomplete(self):
        rounds_seen = []

        def fake_evolve(
            _seed, _signature, round_index, *, resolved_param_types=None,
        ):
            del resolved_param_types
            rounds_seen.append(round_index)
            return [(100_000 + round_index,)]

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
            return [None] * len(blocks)

        requested = te._MAX_EVOLUTION_ROUNDS + 100
        with mock.patch.object(te, "evolve_inputs", side_effect=fake_evolve), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int id(int n){ return n; }", "", "int id(int n)",
                rounds=requested, verifier=object(),
            )

        self.assertEqual(rounds_seen, list(range(te._MAX_EVOLUTION_ROUNDS)))
        self.assertEqual(out["rounds_run"], te._MAX_EVOLUTION_ROUNDS)
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"].get("coverage_gaps", 0), 0)
        self.assertEqual(
            out["probe_telemetry"]["rounds_truncated"],
            requested - te._MAX_EVOLUTION_ROUNDS,
        )

    def test_excessive_round_budget_preserves_conclusive_finding(self):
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
        with mock.patch.object(te, "_unary_negative_rows", return_value=[]), \
             mock.patch.object(te, "evolve_inputs", return_value=[(46_341,)]), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int square(int n){ return n*n; }",
                "",
                "int square(int n)",
                rounds=requested,
                verifier=object(),
            )

        self.assertTrue(out["discriminated"], out)
        self.assertTrue(out["coverage_complete"], out)
        self.assertTrue(te.is_conclusive_discrimination(out), out)
        self.assertEqual(out["rounds_run"], 1)
        self.assertEqual(out["probe_telemetry"].get("coverage_gaps", 0), 0)
        self.assertEqual(
            out["probe_telemetry"]["rounds_truncated"],
            requested - te._MAX_EVOLUTION_ROUNDS,
        )

    def test_unrendered_division_row_is_a_coverage_gap(self):
        pair = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]

        class Profiles(list):
            truncated = False
            coverage_gaps = ()

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            if telemetry is not None:
                telemetry["requested"] = telemetry.get("requested", 0) + len(blocks)
                telemetry["clear"] = telemetry.get("clear", 0) + len(blocks)
            return [None] * len(blocks)

        with mock.patch.object(te, "_has_signed_division_surface", return_value=True), \
             mock.patch.object(
                 te,
                 "_division_edge_tuples",
                 return_value=[(pair, ("int", "div"), 0, 1)],
             ), \
             mock.patch.object(
                 te, "_division_value_profiles", return_value=Profiles([pair])
             ), \
             mock.patch.object(te, "_render_division_input", return_value=None), \
             mock.patch.object(te, "evolve_inputs", return_value=[(7, 7)]), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int quotient(int a,int b){return a/b;}",
                "", "int quotient(int a, int b)", rounds=1, verifier=object(),
            )

        self.assertFalse(out["discriminated"], out)
        self.assertFalse(out["coverage_complete"], out)
        self.assertEqual(out["probe_telemetry"]["unrendered_division_rows"], 1)

    def test_first_batched_ub_maps_to_its_input(self):
        calls = []

        def fake_probe_many(code, blocks, verifier=None, stop_when=None, *,
                            deadline=None, allow_sigfpe_indices=(), telemetry=None):
            calls.append(tuple(blocks))
            results = []
            for index, _block in enumerate(blocks):
                ub = "signed integer overflow" if index == 1 else None
                results.append(ub)
                if telemetry is not None:
                    telemetry["requested"] = len(blocks)
                    telemetry["clear"] = telemetry.get("clear", 0) + (ub is None)
                    telemetry["findings"] = telemetry.get("findings", 0) + bool(ub)
                if stop_when is not None and stop_when(index, ub):
                    break
            results.extend([None] * (len(blocks) - len(results)))
            return results

        battery = [(10,), (20,), (30,)]
        with mock.patch.object(te, "evolve_inputs", return_value=battery), \
             mock.patch.object(te, "_probe_many", side_effect=fake_probe_many):
            out = te.evolve_and_discriminate(
                "int id(int n){ return n; }",
                "",
                "int id(int n)",
                rounds=2,
                verifier=object(),
            )

        self.assertEqual(len(calls), 2)
        self.assertTrue(out["discriminated"], out)
        self.assertEqual(out["evolved_input"], (20,))
        self.assertEqual(out["ub_kind"], "signed integer overflow")
        self.assertEqual(out["evidence_kind"], "generic_ubsan")
        self.assertEqual(out["rounds_run"], 1)
        self.assertTrue(out["coverage_complete"], out)


if __name__ == "__main__":
    unittest.main()
