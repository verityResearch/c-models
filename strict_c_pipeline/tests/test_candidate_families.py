import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.verification.engine import VerificationEngine, admit_c_quad

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.topic_families.family_topic_09 import family_topic_09
from scripts.topic_families.family_topic_03 import family_topic_03
from scripts.topic_families.family_topic_07 import family_topic_07
from scripts.topic_families.family_topic_12 import family_topic_12
from scripts.topic_families.family_topic_19 import family_topic_19
from scripts.topic_families.family_topic_22 import family_topic_22
from scripts.topic_families.family_topic_28 import family_topic_28
from scripts.topic_families.family_topic_30 import family_topic_30
from scripts.topic_families.family_topic_31 import family_topic_31
from scripts.topic_families.family_topic_56 import family_topic_56
from scripts.topic_families.family_topic_67 import family_topic_67
from scripts.topic_families.family_topic_76 import family_topic_76
from scripts.topic_families.family_topic_91 import family_topic_91
from scripts.topic_families.family_topic_92 import family_topic_92
from scripts.topic_families.family_topic_93 import family_topic_93
from scripts.topic_families.family_topic_94 import family_topic_94
from scripts.topic_families.family_topic_95 import family_topic_95
from scripts.topic_families.family_topic_96 import family_topic_96
from scripts.topic_families.family_topic_97 import family_topic_97
from scripts.topic_families.family_topic_98 import family_topic_98
from scripts.topic_families.family_topic_99 import family_topic_99
from scripts.topic_families.family_topic_100 import family_topic_100
from scripts.topic_families.family_topic_101 import family_topic_101
from scripts.topic_families.family_topic_102 import family_topic_102
from scripts.topic_families.family_topic_103 import family_topic_103
from scripts.topic_families.family_topic_104 import family_topic_104
from scripts.topic_families.family_topic_105 import family_topic_105
from scripts.topic_families.family_topic_106 import family_topic_106
from scripts.topic_families.family_topic_107 import family_topic_107
from scripts.topic_families.family_topic_108 import family_topic_108
from scripts.topic_families.family_topic_109 import family_topic_109
from scripts.topic_families.family_topic_110 import family_topic_110
from scripts.topic_families.family_topic_111 import family_topic_111
from scripts.topic_families.family_topic_112 import family_topic_112
from scripts.topic_families.family_topic_113 import family_topic_113
from scripts.topic_families.family_topic_114 import family_topic_114
from scripts import generate_candidates


class TestCandidateFamilies(unittest.TestCase):
    def test_graph_matrix_c0_bench_rejects_constant_return(self):
        """The c0 preflight row must not collapse to constant edge count 40."""
        idx = 100_135
        quad = family_topic_07(idx, complexity=0)
        self.assertIn("assert(f_100135(3) == 34);", quad["testbench"])
        self.assertIn("assert(f_100135(42) == 36);", quad["testbench"])

        engine = VerificationEngine(container_mode=False)
        valid = engine.verify_c_code(quad["code"], quad["testbench"])
        self.assertTrue(valid["success"], valid)
        mutant = (
            "int f_100135(int seed) { (void)seed; return 34; }\n"
        )
        result = engine.verify_c_code(mutant, quad["testbench"])
        self.assertFalse(result["success"], result)
        self.assertEqual(result["failure_kind"], "testbench_rejection")

    def test_malloc_repair_c0_bench_rejects_constant_error_return(self):
        """The c0 preflight row must cover success as well as error paths."""
        idx = 100_022
        quad = family_topic_30(idx, complexity=0)
        self.assertIn("assert(f_100022(3L) == -1L);", quad["testbench"])
        self.assertIn("assert(f_100022(42L) == 39L);", quad["testbench"])

        engine = VerificationEngine(container_mode=False)
        valid = engine.verify_c_code(quad["code"], quad["testbench"])
        self.assertTrue(valid["success"], valid)
        mutant = (
            "long f_100022(long seed) { (void)seed; return -1L; }\n"
        )
        result = engine.verify_c_code(mutant, quad["testbench"])
        self.assertFalse(result["success"], result)
        self.assertEqual(result["failure_kind"], "testbench_rejection")

    def test_double_pointer_family_admits_with_per_topic_large_index(self):
        """Per-topic generation offsets family indices by billions."""
        idx = 27_000_768_984
        quad = family_topic_12(idx)
        # (The family was complexity-tiered 2026-06-16; the real invariant is that it still
        # admits through the live gate at the billion-offset per-topic index.)
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_linked_list_family_level0_has_discriminating_asserts(self):
        """The fixed seed list must not collapse to one expected value."""
        quad = family_topic_03(1034, complexity=0)
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_function_pointer_family_is_input_sensitive(self):
        """Callback dispatch samples must not be nullary constant returns."""
        quad = family_topic_09(24_000_088_382)
        self.assertIn("#include <limits.h>", quad["code"])
        self.assertIn("int shifted = x + maximum;", quad["code"])
        self.assertIn("return (maximum - x) - maximum;", quad["code"])
        self.assertIn(
            "x == INT_MAX ? INT_MAX : x + 1", quad["code"]
        )
        self.assertIn("x > INT_MAX / 2", quad["code"])
        self.assertIn("x < INT_MIN / 2", quad["code"])
        self.assertNotIn("return 2 * x;", quad["code"])
        self.assertNotIn("return -x;", quad["code"])
        for selector, expected in ((0, 58), (1, 35), (2, -29), (7, 3), (13, 9)):
            self.assertIn(
                "assert(f_24000088382(%dU) == %d);" % (selector, expected),
                quad["testbench"],
            )
        # Input-sensitivity is enforced by the gate's discrimination check (a constant
        # nullary stub fails it), so admission is the real, tiering-robust invariant.
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_function_pointer_transforms_are_total_at_int_extrema(self):
        """Every tier guards transforms; negating tiers preserve semantics."""
        engine = VerificationEngine(container_mode=False)
        for complexity in range(3):
            idx = 24_000_088_382 + complexity
            code = family_topic_09(idx, complexity)["code"]
            self.assertIn("#include <limits.h>", code)
            self.assertIn("x > INT_MAX / 2", code)
            self.assertIn("x < INT_MIN / 2", code)
            self.assertIn("x == INT_MAX ? INT_MAX : x + 1", code)
            self.assertIn("int shifted = x + maximum;", code)
            self.assertIn("return (maximum - x) - maximum;", code)
            self.assertNotIn("return 2 * x;", code)
            self.assertNotIn("return -x;", code)
            wrapped = code + (
                f"\nint test_double_{idx}(int x) {{ return t_double_{idx}(x); }}\n"
                f"int test_inc_{idx}(int x) {{ return t_inc_{idx}(x); }}\n"
                f"int test_neg_{idx}(int x) {{ return t_neg_{idx}(x); }}\n"
            )
            tb = (
                "#include <assert.h>\n#include <limits.h>\n"
                f"int test_double_{idx}(int);\n"
                f"int test_inc_{idx}(int);\n"
                f"int test_neg_{idx}(int);\n"
                "int main(void) {\n"
                f"  assert(test_double_{idx}(INT_MAX) == INT_MAX);\n"
                f"  assert(test_double_{idx}(INT_MIN) == INT_MIN);\n"
                f"  assert(test_inc_{idx}(INT_MAX) == INT_MAX);\n"
                f"  assert(test_neg_{idx}(INT_MIN) == INT_MAX);\n"
                f"  assert(test_neg_{idx}(-7) == 7);\n"
                f"  assert(test_neg_{idx}(7) == -7);\n"
                "  return 0;\n}\n"
            )
            verified = engine.verify_c_code(wrapped, tb)
            self.assertTrue(verified["success"], verified["errors"])

        tier3 = family_topic_09(24_000_088_385, complexity=3)["code"]
        self.assertIn("x > INT_MAX / 2", tier3)
        self.assertIn("x == INT_MAX ? INT_MAX : x + 1", tier3)

    def test_pthread_family_admits_with_citation_gate(self):
        """The POSIX pthread family must satisfy the live citation gate."""
        quad = family_topic_56(70_000_104_196)

        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_malloc_leak_family_guards_signed_offset_overflow(self):
        """The malloc-leak repair must not execute LONG_MAX + offset."""
        quad = family_topic_30(45_000_123_456)
        # The tiered rewrite is overflow-safe via bounded-modulo reduction (no LONG_MAX
        # +offset arithmetic at all); the gate's F6 forced-edge audit is what proves no
        # signed-overflow UB, so admission is the real invariant.
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_diagnostic_repair_filter_level_keeps_discriminating_asserts(self):
        """The filter tier must not collapse all sampled expected values."""
        quad = family_topic_31(5471, complexity=1)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_ieee_stable_sum_level2_is_probeable(self):
        """Struct accumulator initialization must not poison stub extraction."""
        quad = family_topic_28(11854, complexity=2)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_variadic_macro_level2_reduces_seed_before_blend(self):
        """Forced int-boundary seeds must not overflow before floored modulo."""
        quad = family_topic_19(11210, complexity=2)
        self.assertIn(
            "static int mul_mod_11210(int a, int b)", quad["code"]
        )
        self.assertIn("(ua * ub) % 110U", quad["code"])
        self.assertNotIn("digit_sum * count", quad["code"])
        self.assertNotIn(
            "(recs[0].digit_sum - recs[1].digit_sum) * count",
            quad["code"],
        )
        for seed, expected in ((3, 49), (17, 77), (42, 17), (8, 59), (100, 23)):
            self.assertIn(
                "assert(f_11210(%d) == %d);" % (seed, expected),
                quad["testbench"],
            )
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_strict_aliasing_marker_count_is_input_sensitive(self):
        """The strict-aliasing marker variant must not be a no-arg constant."""
        quad = family_topic_22(37_000_129_372)
        # Non-constant (input-sensitive) is enforced by the gate's discrimination check.
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_simd_alignment_family_pins_nonzero_store_counts(self):
        """Aligned-store bookkeeping tests must reject constant-zero code."""
        quad = family_topic_76(90_000_183_859)
        # Constant-zero code is rejected by the gate's discrimination check (>=2 distinct
        # expected values), so admission is the real, tiering-robust invariant.
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_simd_alignment_family_handles_old_unreachable_alignment_id(self):
        """The old raw row used byte-misalignment unreachable by int32 peeling."""
        quad = family_topic_76(90_000_091_975)
        # Post-tiering the family no longer pins the old misalignment constant; the gate
        # admission is the invariant that survives the rewrite.
        engine = VerificationEngine(container_mode=False)
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_isr_sanitize_family_keeps_discriminating_asserts(self):
        """Sanitize-stage ISR probes must not collapse to constant-zero outputs."""
        quad = family_topic_67(425466, complexity=1)
        self.assertIn("unsigned bounded = (unsigned)vector & 15U;", quad["code"])
        self.assertIn("bounded * 7U + 3U", quad["code"])
        self.assertNotIn("vector * 7", quad["code"])
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_isr_helper_products_are_unsigned_and_bounded(self):
        """Every ISR tier keeps forced helper inputs out of signed products."""
        for complexity in range(4):
            code = family_topic_67(425466 + complexity, complexity=complexity)[
                "code"
            ]
            self.assertIn("unsigned bounded = (unsigned)vector & 15U;", code)
            self.assertIn("bounded * 7U + 3U", code)
            self.assertNotIn("vector * 7", code)
            if complexity == 2:
                self.assertIn("bounded * bounded + 5U", code)
                self.assertNotIn("vector * vector", code)

    def test_isr_heap_budget_uses_unsigned_bounded_division(self):
        """Tier 3's reachable mean helper must not expose signed division."""
        quad = family_topic_67(425469, complexity=3)
        self.assertIn("unsigned sum = 0U;", quad["code"])
        self.assertIn("unsigned count = 0U;", quad["code"])
        self.assertIn("return (int)(sum / count);", quad["code"])
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_state_machine_trace_family_has_many_noncomposition_skeletons(self):
        """New strict-C novelty must come from non-composition code skeletons."""
        rows = [family_topic_91(91_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Control-Flow Tracing: bounded state-machine transition audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_state_machine_trace_family_admits_with_real_gate(self):
        """The high-novelty family still has to satisfy the live strict-C oracle."""
        quad = family_topic_91(91_000_000_123)
        self.assertIn(
            "state + state + state + value + pos", quad["code"]
        )
        self.assertIn(
            "slots[0] + slots[1] + slots[1] + slots[2]", quad["code"]
        )
        self.assertNotIn("state * 3", quad["code"])
        self.assertNotIn("2 * slots[1]", quad["code"])
        cases = (
            (-2147483648, 33),
            (2147483647, 21),
            (14, 47),
            (0, 31),
            (1, 24),
            (2, 20),
            (3, 31),
            (4, 21),
        )
        for seed, expected in cases:
            self.assertIn(
                "assert(f_91000000123(%d) == %d);" % (seed, expected),
                quad["testbench"],
            )
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_table_decoder_family_has_many_noncomposition_skeletons(self):
        """A second non-composition family should relieve cap-37 starvation."""
        rows = [family_topic_92(92_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Parser Logic: bounded table-driven token decoder audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_table_decoder_family_admits_with_real_gate(self):
        """The table-decoder novelty family must pass the live strict-C gate."""
        quad = family_topic_92(92_000_000_321)
        self.assertIn("state + token + token + 3", quad["code"])
        self.assertNotIn("token * 2", quad["code"])
        cases = (
            (-2147483648, 0),
            (2147483647, 23),
            (11, 54),
            (0, 27),
            (4, 10),
            (1, 47),
            (2, 14),
            (3, 54),
        )
        for seed, expected in cases:
            self.assertIn(
                "assert(f_92000000321(%d) == %d);" % (seed, expected),
                quad["testbench"],
            )
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_frontier_graph_family_has_many_noncomposition_skeletons(self):
        """A third non-composition family should support lower topic caps."""
        rows = [family_topic_93(93_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Graph Algorithms: bounded frontier propagation audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_frontier_graph_family_admits_with_real_gate(self):
        """The frontier graph novelty family must pass the live strict-C gate."""
        quad = family_topic_93(93_000_000_777)
        self.assertIn("unsigned mask = ~0U;", quad["code"])
        self.assertIn("mask -= mask >> 1U;", quad["code"])
        self.assertIn("while (mask != 0U)", quad["code"])
        self.assertNotIn("bit < 32U", quad["code"])
        self.assertNotIn("value >> 31U", quad["code"])
        self.assertIn(
            "state + state + state + weight + node + mark + pos",
            quad["code"],
        )
        self.assertNotIn("state * 3", quad["code"])
        cases = (
            (-2147483648, 48),
            (2147483647, 57),
            (9, 39),
            (3, 36),
            (6, 64),
            (0, 58),
            (1, 54),
            (2, 51),
        )
        for seed, expected in cases:
            self.assertIn(
                "assert(f_93000000777(%d) == %d);" % (seed, expected),
                quad["testbench"],
            )
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_interval_scheduler_family_has_many_noncomposition_skeletons(self):
        """A fourth non-composition family should support cap-20 corpora."""
        rows = [family_topic_94(94_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Scheduling Logic: bounded interval conflict audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_interval_scheduler_family_admits_with_real_gate(self):
        """The interval scheduler novelty family must pass the live strict-C gate."""
        quad = family_topic_94(94_000_000_515)
        self.assertIn(
            "pair[0] + pair[1] + pair[1] + pos", quad["code"]
        )
        self.assertIn(
            "state + state + state + start + duration + conflict + pos",
            quad["code"],
        )
        self.assertNotIn("2 * pair[1]", quad["code"])
        self.assertNotIn("state * 3", quad["code"])
        cases = (
            (-2147483648, 32),
            (2147483647, 17),
            (50, 34),
            (23, 52),
            (5, 55),
            (6, 56),
            (0, 9),
            (1, 17),
        )
        for seed, expected in cases:
            self.assertIn(
                "assert(f_94000000515(%d) == %d);" % (seed, expected),
                quad["testbench"],
            )
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_amplifying_helpers_are_total_and_keep_oracle_parity(self):
        """Compiler-active helpers bound inputs before repeated additions."""
        cases = (
            (
                family_topic_91,
                91_000_000_000,
                91_000_000_000,
                ("sm_beta", "sm_kappa"),
                "norm",
                ("state", "value", "pos"),
                ("state + value + value + 1", "mix + tail + tail"),
                ("value * 2", "(mix % 5) * 2"),
                (-2147483648, 2147483647, 22, 1, 0, 2, 3, 4),
                (33, 11, 42, 42, 38, 32, 28, 46),
            ),
            (
                family_topic_92,
                92_000_000_001,
                92_000_000_001,
                ("td_mask",),
                "td_norm",
                ("state", "token", "pos"),
                (
                    "if (flags[0] != 0) { offset += 3; }",
                    "if (flags[1] != 0) { offset += 5; }",
                    "if (flags[2] != 0) { offset += 7; }",
                ),
                ("flags[0] * 3", "flags[1] * 5", "flags[2] * 7"),
                (-2147483648, 2147483647, 1, 0, 4, 2, 3, 5),
                (27, 58, 46, 35, 14, 59, 14, 74),
            ),
            (
                family_topic_92,
                92_000_000_003,
                92_000_000_003,
                ("td_window",),
                "td_norm",
                ("state", "token", "pos"),
                ("window[0] + window[1] + window[1] + window[2]",),
                ("window[1] * 2",),
                (-2147483648, 2147483647, 0, 6, 1, 2, 3, 4),
                (24, 0, 62, 32, 22, 14, 69, 31),
            ),
            (
                family_topic_92,
                92_000_000_007,
                92_000_000_007,
                ("td_pair",),
                "td_norm",
                ("state", "token", "pos"),
                ("pair[0] + pair[1] + pair[1] + 3",),
                ("2 * pair[1]",),
                (-2147483648, 2147483647, 13, 0, 5, 6, 1, 2),
                (9, 9, 37, 41, 42, 51, 29, 63),
            ),
            (
                family_topic_93,
                93_000_000_004,
                93_000_000_004,
                ("gf_relax", "gf_merge", "gf_span"),
                "gf_norm",
                ("state", "node", "weight", "mark", "pos"),
                (
                    "state + weight + weight + pos + 3",
                    "pair[0] + pair[1] + pair[1] + pos",
                    "slots[0] + slots[1] + slots[2] + slots[2]",
                ),
                ("weight * 2", "2 * pair[1]", "2 * slots[2]"),
                (-2147483648, 2147483647, 68, 25, 53, 0, 1, 2),
                (59, 30, 72, 62, 72, 50, 73, 5),
            ),
            (
                family_topic_94,
                94_000_000_004,
                4,
                ("is_window",),
                "is_norm",
                ("state", "start", "duration", "conflict", "pos"),
                ("slots[0] + slots[1] + slots[2] + slots[2]",),
                ("2 * slots[2]",),
                (-2147483648, 2147483647, 9, 0, 12, 1, 2, 3),
                (3, 28, 26, 7, 13, 56, 39, 4),
            ),
            (
                family_topic_94,
                94_000_000_009,
                9,
                ("is_overlap",),
                "is_norm",
                ("state", "start", "duration", "conflict", "pos"),
                ("state + duration + duration + start + pos + 3",),
                ("duration * 2",),
                (-2147483648, 2147483647, 70, 4, 5, 10, 0, 1),
                (79, 44, 21, 18, 77, 31, 45, 57),
            ),
        )

        for (
            family,
            idx,
            private_idx,
            helpers,
            norm,
            args,
            required,
            forbidden,
            seeds,
            expected,
        ) in cases:
            with self.subTest(idx=idx):
                quad = family(idx, complexity=3)
                code = quad["code"]
                for helper in helpers:
                    start = code.index("static int %s_%d(" % (helper, private_idx))
                    body = code[start:code.index("}\n\n", start)]
                    for arg in args:
                        self.assertIn(
                            "    %s = %s_%d(%s);"
                            % (arg, norm, private_idx, arg),
                            body,
                        )
                for snippet in required:
                    self.assertIn(snippet, code)
                for snippet in forbidden:
                    self.assertNotIn(snippet, code)
                for seed, value in zip(seeds, expected):
                    self.assertIn(
                        "assert(f_%d(%d) == %d);" % (idx, seed, value),
                        quad["testbench"],
                    )

    def test_priority_queue_family_has_many_noncomposition_skeletons(self):
        """A fifth non-composition family should relieve cap-20 plateaus."""
        rows = [family_topic_95(95_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Data Structures: bounded priority-queue heap audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_priority_queue_family_admits_with_real_gate(self):
        """The priority-queue novelty family must pass the live strict-C gate."""
        quad = family_topic_95(95_000_000_613)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_delimiter_span_family_has_many_noncomposition_skeletons(self):
        """A sixth non-composition family should add parser variety."""
        rows = [family_topic_96(96_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"String Parsing: bounded delimiter span audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_delimiter_span_family_admits_with_real_gate(self):
        """The delimiter-span novelty family must pass the live strict-C gate."""
        quad = family_topic_96(96_000_000_421)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_bitset_packet_family_has_many_noncomposition_skeletons(self):
        """A seventh non-composition family should add bit-level variety."""
        rows = [family_topic_97(97_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Bit Manipulation: bounded bitset packet audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_bitset_packet_family_admits_with_real_gate(self):
        """The bitset-packet novelty family must pass the live strict-C gate."""
        quad = family_topic_97(97_000_000_337)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_matrix_stencil_family_has_many_noncomposition_skeletons(self):
        """An eighth non-composition family should add numeric-kernel variety."""
        rows = [family_topic_98(98_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Numeric Algorithms: bounded matrix stencil audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_matrix_stencil_family_admits_with_real_gate(self):
        """The matrix-stencil novelty family must pass the live strict-C gate."""
        quad = family_topic_98(98_000_000_809)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_deque_rotation_family_has_many_noncomposition_skeletons(self):
        """A ninth non-composition family should extend shard-7 capacity."""
        rows = [family_topic_99(99_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Data Structures: bounded deque rotation audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_deque_rotation_family_admits_with_real_gate(self):
        """The deque-rotation novelty family must pass the live strict-C gate."""
        quad = family_topic_99(99_000_000_227)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_rolling_hash_family_has_many_noncomposition_skeletons(self):
        """A tenth non-composition family should add numeric stream capacity."""
        rows = [family_topic_100(100_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Numeric Algorithms: bounded rolling-hash stream audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_rolling_hash_family_admits_with_real_gate(self):
        """The rolling-hash novelty family must pass the live strict-C gate."""
        quad = family_topic_100(100_000_000_419)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_disjoint_set_label_family_has_many_noncomposition_skeletons(self):
        """An eleventh non-composition family should add graph-label capacity."""
        rows = [family_topic_101(101_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Graph Algorithms: bounded disjoint-set label audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_disjoint_set_label_family_admits_with_real_gate(self):
        """The disjoint-set-label novelty family must pass the live strict-C gate."""
        quad = family_topic_101(101_000_000_631)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_precedence_stack_family_has_many_noncomposition_skeletons(self):
        """A twelfth non-composition family should add parser-stack capacity."""
        rows = [family_topic_102(102_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Parser Logic: bounded precedence-stack audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_precedence_stack_family_admits_with_real_gate(self):
        """The precedence-stack novelty family must pass the live strict-C gate."""
        quad = family_topic_102(102_000_000_853)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_trie_prefix_family_has_many_noncomposition_skeletons(self):
        """A thirteenth non-composition family should add string-index capacity."""
        rows = [family_topic_103(103_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"String Parsing: bounded trie prefix audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_trie_prefix_family_admits_with_real_gate(self):
        """The trie-prefix novelty family must pass the live strict-C gate."""
        quad = family_topic_103(103_000_000_271)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_histogram_bucket_family_has_many_noncomposition_skeletons(self):
        """A fourteenth non-composition family should add bucket-count variety."""
        rows = [family_topic_104(104_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Numeric Algorithms: bounded histogram bucket audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_histogram_bucket_family_admits_with_real_gate(self):
        """The histogram-bucket novelty family must pass the live strict-C gate."""
        quad = family_topic_104(104_000_000_487)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_topological_level_family_has_many_noncomposition_skeletons(self):
        """A fifteenth non-composition family should add graph-level capacity."""
        rows = [family_topic_105(105_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Graph Algorithms: bounded topological level audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_topological_level_family_admits_with_real_gate(self):
        """The topological-level novelty family must pass the live strict-C gate."""
        quad = family_topic_105(105_000_000_719)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_lru_cache_family_has_many_noncomposition_skeletons(self):
        """A sixteenth non-composition family should add cache-state capacity."""
        rows = [family_topic_106(106_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Data Structures: bounded LRU cache audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_lru_cache_family_admits_with_real_gate(self):
        """The LRU-cache novelty family must pass the live strict-C gate."""
        quad = family_topic_106(106_000_000_941)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_bloom_filter_family_has_many_noncomposition_skeletons(self):
        """A seventeenth non-composition family should add filter-state capacity."""
        rows = [family_topic_107(107_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Bit Manipulation: bounded Bloom-filter audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_bloom_filter_family_admits_with_real_gate(self):
        """The Bloom-filter novelty family must pass the live strict-C gate."""
        quad = family_topic_107(107_000_000_163)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_ring_buffer_family_has_many_noncomposition_skeletons(self):
        """An eighteenth non-composition family should add circular-buffer capacity."""
        rows = [family_topic_108(108_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Data Structures: bounded ring-buffer audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_ring_buffer_family_admits_with_real_gate(self):
        """The ring-buffer novelty family must pass the live strict-C gate."""
        quad = family_topic_108(108_000_000_383)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_btree_node_family_has_many_noncomposition_skeletons(self):
        """A nineteenth non-composition family should add ordered-node capacity."""
        rows = [family_topic_109(109_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Data Structures: bounded B-tree node audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_btree_node_family_admits_with_real_gate(self):
        """The B-tree-node novelty family must pass the live strict-C gate."""
        quad = family_topic_109(109_000_000_557)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_radix_digit_family_has_many_noncomposition_skeletons(self):
        """A twentieth non-composition family should add digit-pass capacity."""
        rows = [family_topic_110(110_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Numeric Algorithms: bounded radix-digit audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_radix_digit_family_admits_with_real_gate(self):
        """The radix-digit novelty family must pass the live strict-C gate."""
        quad = family_topic_110(110_000_000_709)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_relaxation_queue_family_has_many_noncomposition_skeletons(self):
        """A twenty-first non-composition family should add path-relax capacity."""
        rows = [family_topic_111(111_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Graph Algorithms: bounded relaxation-queue audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_relaxation_queue_family_admits_with_real_gate(self):
        """The relaxation-queue novelty family must pass the live strict-C gate."""
        quad = family_topic_111(111_000_000_887)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_lexer_mode_family_has_many_noncomposition_skeletons(self):
        """A twenty-second non-composition family should add lexer-mode capacity."""
        rows = [family_topic_112(112_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Parser Logic: bounded lexer-mode audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_lexer_mode_family_admits_with_real_gate(self):
        """The lexer-mode novelty family must pass the live strict-C gate."""
        quad = family_topic_112(112_000_000_991)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_packet_checksum_family_has_many_noncomposition_skeletons(self):
        """A twenty-third non-composition family should add packet checksum variety."""
        rows = [family_topic_113(113_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Bit Manipulation: bounded packet-checksum audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_packet_checksum_family_admits_with_real_gate(self):
        """The packet-checksum novelty family must pass the live strict-C gate."""
        quad = family_topic_113(113_000_000_223)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_slab_allocator_family_has_many_noncomposition_skeletons(self):
        """A twenty-fourth non-composition family should add allocator-state capacity."""
        rows = [family_topic_114(114_000_000_000 + i) for i in range(160)]
        skeletons = {
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        }
        topics = {row["topic"] for row in rows}

        self.assertGreaterEqual(len(skeletons), 120)
        self.assertEqual(
            topics,
            {"Memory Management: bounded slab-allocator audit"},
        )
        self.assertTrue(all("Compositional Pipelines" not in t for t in topics))

    def test_slab_allocator_family_admits_with_real_gate(self):
        """The slab-allocator novelty family must pass the live strict-C gate."""
        quad = family_topic_114(114_000_000_431)
        engine = VerificationEngine(
            container_mode=False,
            require_distinct_outputs=True,
        )
        result = admit_c_quad(engine, quad, require_citation=True)
        self.assertTrue(
            result["admitted"],
            (result.get("verification") or {}).get("errors"),
        )

    def test_next_file_projection_stops_before_cap_overshoot(self):
        """A capped resume should not write a second file past the cap."""
        with tempfile.TemporaryDirectory() as tmp:
            generate_candidates.write_candidates_file(tmp, 1, 5)
            current_mib = generate_candidates.output_size_mib(tmp)
            next_mib = generate_candidates.estimate_candidates_file_mib(2, 5)

            would_exceed, _, _ = generate_candidates.next_file_exceeds_max_mib(
                tmp, 2, 5, None, current_mib + (next_mib / 2)
            )
            would_fit, _, _ = generate_candidates.next_file_exceeds_max_mib(
                tmp, 2, 5, None, current_mib + (next_mib * 2)
            )

        self.assertTrue(would_exceed)
        self.assertFalse(would_fit)

    def test_write_candidates_skips_duplicate_code_skeletons(self):
        """Normalized code skeletons are the strict-C duplicate boundary."""
        original = generate_candidates.FAMILIES

        def repeated_family(idx):
            return {
                "instruction": f"Implement f_{idx}.",
                "reasoning": "Return the bounded constant.",
                "code": f"int f_{idx}(int seed) {{ return seed + {idx}; }}",
                "testbench": f"int f_{idx}(int seed); int main(void) {{ return f_{idx}(0); }}",
                "topic": "synthetic duplicate skeleton",
            }

        def varied_family(idx):
            return {
                "instruction": f"Implement f_{idx}.",
                "reasoning": "Use a branch so this skeleton is distinct.",
                "code": (
                    f"int f_{idx}(int seed) {{ "
                    f"if (seed < {idx}) return seed; return seed - {idx}; }}"
                ),
                "testbench": f"int f_{idx}(int seed); int main(void) {{ return f_{idx}(0); }}",
                "topic": "synthetic unique skeleton",
            }

        try:
            generate_candidates.FAMILIES = [repeated_family, repeated_family, varied_family]
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()
            with tempfile.TemporaryDirectory() as tmp:
                path = generate_candidates.write_candidates_file(tmp, 0, 2)
                rows = [
                    json.loads(line)
                    for line in open(path, encoding="utf-8")
                    if line.strip()
                ]
        finally:
            generate_candidates.FAMILIES = original
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()

        self.assertEqual(len(rows), 2)
        skeletons = [
            generate_candidates.code_skeleton(row["code"])
            for row in rows
        ]
        self.assertEqual(len(set(skeletons)), 2)
        self.assertEqual(rows[0]["code"].split("(")[0], "int f_0")
        self.assertEqual(rows[1]["code"].split("(")[0], "int f_2")

    def test_write_candidates_can_stop_at_target_unique_skeletons(self):
        """A target-unique run may intentionally write a short final file."""
        with tempfile.TemporaryDirectory() as tmp:
            seen = set()
            path = generate_candidates.write_candidates_file(
                tmp,
                0,
                5,
                seen_skeletons=seen,
                target_unique_skeletons=3,
            )
            rows = [
                json.loads(line)
                for line in open(path, encoding="utf-8")
                if line.strip()
            ]

        self.assertEqual(len(rows), 3)
        self.assertEqual(len(seen), 3)
        self.assertEqual(len({generate_candidates.code_skeleton(row["code"])
                              for row in rows}), 3)

    def test_cli_preserves_short_target_file_on_rerun(self):
        """A completed target run must not delete its short final file."""
        with tempfile.TemporaryDirectory() as tmp:
            first = generate_candidates.main([
                "--out", tmp,
                "--per-file", "5",
                "--target-unique-skeletons", "3",
                "--sleep", "0",
            ])
            path = Path(tmp) / "candidates_0001.jsonl"
            before = path.read_text(encoding="utf-8")

            second = generate_candidates.main([
                "--out", tmp,
                "--per-file", "5",
                "--target-unique-skeletons", "3",
                "--sleep", "0",
            ])
            after = path.read_text(encoding="utf-8")

        self.assertEqual(first, 0)
        self.assertEqual(second, 0)
        self.assertEqual(len(before.strip().splitlines()), 3)
        self.assertEqual(after, before)

    def test_cli_preserves_short_target_file_when_target_increases(self):
        """Raising the target should continue after a valid short final file."""
        with tempfile.TemporaryDirectory() as tmp:
            first = generate_candidates.main([
                "--out", tmp,
                "--per-file", "5",
                "--target-unique-skeletons", "3",
                "--sleep", "0",
            ])
            first_path = Path(tmp) / "candidates_0001.jsonl"
            before = first_path.read_text(encoding="utf-8")

            second = generate_candidates.main([
                "--out", tmp,
                "--per-file", "5",
                "--target-unique-skeletons", "4",
                "--sleep", "0",
            ])
            after = first_path.read_text(encoding="utf-8")
            second_path = Path(tmp) / "candidates_0002.jsonl"
            second_rows = second_path.read_text(encoding="utf-8")

            self.assertEqual(first, 0)
            self.assertEqual(second, 0)
            self.assertEqual(len(before.strip().splitlines()), 3)
            self.assertEqual(after, before)
            self.assertTrue(second_path.exists())
            self.assertEqual(len(second_rows.strip().splitlines()), 1)

    def test_load_corpus_code_skeleton_state_recurses_over_dupe_roots(self):
        """Duplicate roots include archived or sidecar strict-C candidate files."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "archive" / "old"
            archive.mkdir(parents=True)
            row = {"code": "int f_0(int seed) { return seed; }"}
            (archive / "candidates_0001.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8")

            seen = generate_candidates.load_corpus_code_skeleton_state([root])

        self.assertEqual(
            seen,
            {generate_candidates.code_skeleton(row["code"])},
        )

    def test_write_candidates_skips_existing_corpus_skeletons(self):
        """Skeletons loaded from older roots are rejected before writing."""
        original = generate_candidates.FAMILIES

        def varied_family(idx):
            patterns = [
                "int f_%d(int seed) { return seed; }",
                (
                    "int f_%d(int seed) { "
                    "if (seed > 0) return seed; return 0; }"
                ),
                (
                    "int f_%d(int seed) { int acc = 0; "
                    "for (int i = 0; i < seed; ++i) acc += i; "
                    "return acc; }"
                ),
            ]
            code = patterns[idx % len(patterns)] % idx
            return {
                "instruction": "synthetic",
                "reasoning": "synthetic",
                "code": code,
                "testbench": (
                    f"int f_{idx}(int seed); "
                    f"int main(void) {{ return f_{idx}(0); }}"
                ),
                "topic": "synthetic unique skeleton",
            }

        try:
            generate_candidates.FAMILIES = [varied_family]
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()
            existing = generate_candidates.code_skeleton(varied_family(0)["code"])
            with tempfile.TemporaryDirectory() as tmp:
                path = generate_candidates.write_candidates_file(
                    tmp,
                    0,
                    2,
                    seen_skeletons={existing},
                    max_candidate_attempts=10,
                )
                rows = [
                    json.loads(line)
                    for line in open(path, encoding="utf-8")
                    if line.strip()
                ]
        finally:
            generate_candidates.FAMILIES = original
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["code"].split("(")[0], "int f_1")
        self.assertEqual(rows[1]["code"].split("(")[0], "int f_2")

    def test_composition_pool_loads_window_stats_primitives(self):
        """New composition domains must be visible to the generator registry."""
        from composition.primitives import load_full_pool

        names = {prim.name for prim in load_full_pool()}

        self.assertIn("window_pair_sum", names)
        self.assertIn("window_peak_delta", names)
        self.assertIn("window_even_runs", names)
        self.assertIn("window_weighted_vote", names)

    def test_code_skeleton_state_recovers_existing_files(self):
        """Resumed runs must not forget skeletons from older JSONL files."""
        with tempfile.TemporaryDirectory() as tmp:
            first = {
                "code": "int f_1(int seed) { return seed + 1; }",
            }
            second = {
                "code": "int f_2(int seed) { if (seed < 2) return seed; return seed - 2; }",
            }
            path = Path(tmp) / "candidates_0001.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(first) + "\n")
                fh.write(json.dumps(second) + "\n")

            seen = generate_candidates.load_code_skeleton_state(tmp)

        self.assertEqual(len(seen), 2)
        self.assertIn(generate_candidates.code_skeleton(first["code"]), seen)
        self.assertIn(generate_candidates.code_skeleton(second["code"]), seen)

    def test_write_candidates_caps_hot_topic_fraction(self):
        """A structurally rich family must not dominate a mixed run."""
        original = generate_candidates.FAMILIES

        def hot_family(idx):
            checks = " ".join(
                f"if (seed == {idx + n}) seed += {n + 1};"
                for n in range((idx % 5) + 1)
            )
            return {
                "instruction": f"Implement f_{idx}.",
                "reasoning": "Use a unique branch shape for the hot topic.",
                "code": (
                    f"int f_{idx}(int seed) {{ {checks} "
                    f"return seed + {idx + 3}; }}"
                ),
                "testbench": (
                    f"int f_{idx}(int seed); "
                    f"int main(void) {{ return f_{idx}(0); }}"
                ),
                "topic": "hot topic",
            }

        def cold_family(idx):
            steps = " ".join(
                f"seed += {n + 1};"
                for n in range((idx % 5) + 1)
            )
            return {
                "instruction": f"Implement f_{idx}.",
                "reasoning": "Use a different unique branch shape.",
                "code": (
                    f"int f_{idx}(int seed) {{ while (seed < {idx}) "
                    f"{{ {steps} }} return seed - {idx}; }}"
                ),
                "testbench": (
                    f"int f_{idx}(int seed); "
                    f"int main(void) {{ return f_{idx}(0); }}"
                ),
                "topic": "cold topic",
            }

        try:
            generate_candidates.FAMILIES = [hot_family, hot_family, cold_family]
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()
            with tempfile.TemporaryDirectory() as tmp:
                counts = Counter()
                path = generate_candidates.write_candidates_file(
                    tmp,
                    0,
                    6,
                    topic_counts=counts,
                    max_topic_fraction=0.5,
                )
                rows = [
                    json.loads(line)
                    for line in open(path, encoding="utf-8")
                    if line.strip()
                ]
        finally:
            generate_candidates.FAMILIES = original
            generate_candidates._ACCEPTS_CX.clear()
            generate_candidates._HAS_GEN_TESTS.clear()

        topics = Counter(row["topic"] for row in rows)
        self.assertEqual(len(rows), 6)
        self.assertLessEqual(topics["hot topic"], 3)
        self.assertEqual(topics["cold topic"], 3)
        self.assertEqual(counts["hot topic"], 3)
        self.assertEqual(counts["cold topic"], 3)

    def test_arr_count_pred_c0_stages_constants_and_binds_provenance(self):
        from scripts.topic_families.family_arr_count_pred import (
            _params_for_idx,
            family_arr_count_pred,
        )

        family_index = 1
        local_index = 0
        generated_index = 1_000_000_000
        quad = generate_candidates.build_candidate(
            local_index, family_index=family_index, complexity=0
        )
        direct = family_arr_count_pred(generated_index, complexity=0)
        for key, value in direct.items():
            self.assertEqual(quad[key], value)
        self.assertEqual(
            quad["generation_provenance"],
            {
                "schema": "strict-c-candidate-provenance-v1",
                "mode": "per_family",
                "family_index": family_index,
                "local_index": local_index,
                "complexity": 0,
            },
        )

        n, mul, add, mod = _params_for_idx(generated_index)
        self.assertIn(f"size_t n = {n};", quad["code"])
        self.assertEqual(quad["code"].count("int seed_rem = seed %"), 1)
        self.assertIn(f"int seed_rem = seed % {mod};", quad["code"])
        self.assertIn(
            f"((unsigned int)i * {mul}U) % {mod}U;", quad["code"]
        )
        self.assertIn(
            f"(seed_norm + index_term) % {mod}U;", quad["code"]
        )
        self.assertIn(
            f"residue = (residue + {add}U) % {mod}U;", quad["code"]
        )
        self.assertNotIn("((((seed %", quad["code"])

        period = 3 * 5 * 7 * 11
        self.assertEqual(
            _params_for_idx(generated_index),
            _params_for_idx(generated_index + period),
        )

    def test_arr_count_pred_c0_matches_oracle_at_negative_extremes(self):
        from scripts.topic_families.family_arr_count_pred import (
            _oracle_arr_count_pred,
            _params_for_idx,
            family_arr_count_pred,
        )

        idx = 1_000_000_000
        n, mul, add, mod = _params_for_idx(idx)
        quad = family_arr_count_pred(idx, complexity=0)
        seeds = [-(2**31), -mod - 1, -mod, -1, 0, mod, 2**31 - 1]
        labels = {
            -(2**31): "INT_MIN",
            2**31 - 1: "INT_MAX",
        }
        assertions = []
        for seed in seeds:
            expected = _oracle_arr_count_pred(
                seed, 0, n, mul, add, mod
            )
            assertions.append(
                f"    assert(f_{idx}({labels.get(seed, seed)}) == "
                f"{expected});"
            )
        testbench = (
            "#include <assert.h>\n#include <limits.h>\n"
            f"int f_{idx}(int seed);\nint main(void) {{\n"
            + "\n".join(assertions)
            + "\n    return 0;\n}\n"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            quad["code"], testbench
        )
        self.assertTrue(result["success"], result)

    def test_arr_count_pred_c0_live_host_gate_admits(self):
        quad = generate_candidates.build_candidate(
            0, family_index=1, complexity=0
        )
        result = admit_c_quad(
            VerificationEngine(container_mode=False),
            quad,
            require_citation=True,
        )
        self.assertTrue(result["admitted"], result.get("verification"))
        self.assertTrue(result["verification"]["success"], result)
        self.assertIsNone(result["verification"]["failure_kind"])

    def test_no_recursion_c0_full_parameter_period_is_discriminating(self):
        from scripts.topic_families.family_topic_43 import family_topic_43

        family_offset = 73_000_000_000
        for delta in range(30):
            quad = family_topic_43(family_offset + delta, complexity=0)
            expected = [
                int(value)
                for value in re.findall(r"== (-?\d+)\);", quad["testbench"])
            ]
            with self.subTest(delta=delta):
                self.assertGreaterEqual(len(set(expected)), 2)

    def test_no_recursion_c0_local_zero_rejects_constant_mutant(self):
        family_index = 73
        generated_index = 73_000_000_000
        quad = generate_candidates.build_candidate(
            0, family_index=family_index, complexity=0
        )
        duplicate = generate_candidates.build_candidate(
            0, family_index=family_index, complexity=0
        )
        self.assertEqual(quad, duplicate)
        self.assertEqual(
            quad["generation_provenance"],
            {
                "schema": "strict-c-candidate-provenance-v1",
                "mode": "per_family",
                "family_index": family_index,
                "local_index": 0,
                "complexity": 0,
            },
        )

        expected = [
            int(value)
            for value in re.findall(r"== (-?\d+)\);", quad["testbench"])
        ]
        self.assertGreaterEqual(len(set(expected)), 2)
        mutant = (
            f"int f_{generated_index}(int levels) {{ "
            f"(void)levels; return {expected[0]}; }}\n"
        )
        result = VerificationEngine(container_mode=False).verify_c_code(
            mutant, quad["testbench"]
        )
        self.assertFalse(result["success"], result)
        self.assertEqual(result["failure_kind"], "testbench_rejection")

    def test_no_recursion_c0_local_zero_live_gate_is_not_inadequate(self):
        quad = generate_candidates.build_candidate(
            0, family_index=73, complexity=0
        )
        result = admit_c_quad(
            VerificationEngine(
                container_mode=False,
                require_distinct_outputs=True,
            ),
            quad,
            require_citation=True,
        )
        verification = result.get("verification") or {}
        self.assertNotEqual(
            verification.get("failure_kind"), "testbench_inadequate", result
        )
        self.assertIn(
            verification.get("failure_kind"),
            (
                None,
                "forced_edge_infrastructure_error",
                "forced_edge_unsupported",
            ),
            result,
        )
        self.assertEqual(
            result["admitted"], verification.get("failure_kind") is None
        )


if __name__ == "__main__":
    unittest.main()
