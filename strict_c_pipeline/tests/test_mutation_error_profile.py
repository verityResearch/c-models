"""Phase 0 (checkpoint_error_mutation_20260702): the OPERATOR_CATEGORY SSOT.

OPERATOR_CATEGORY is the single source of truth shared by the checkpoint-error
harvester's failure classifier and the weighted operator selection. It maps each
MutationEngine operator (by __name__) to the student-error category that operator
injects, drawn from the fixed category set the harvester also buckets into.
"""

import random
import unittest

from src.generation.mutation import MutationEngine, OPERATOR_CATEGORY


# The fixed category set. The harvester buckets a student's real gate failures into
# these; OPERATOR_CATEGORY's values must be a subset so weighting and harvesting agree.
_CATEGORY_SET = {"compile_error", "sanitizer", "wrong_output"}


class TestOperatorCategorySSOT(unittest.TestCase):
    def test_covers_every_operator_by_name(self):
        engine = MutationEngine()
        operator_names = {op.__name__ for op in engine.mutations}
        self.assertEqual(
            operator_names,
            set(OPERATOR_CATEGORY),
            "OPERATOR_CATEGORY must map exactly the live MutationEngine operators "
            "(no stale/missing entries) -- it is the SSOT the harvester keys off.",
        )

    def test_values_are_within_the_category_set(self):
        self.assertTrue(
            set(OPERATOR_CATEGORY.values()) <= _CATEGORY_SET,
            f"categories {set(OPERATOR_CATEGORY.values())} must be a subset of "
            f"{_CATEGORY_SET}",
        )

    def test_expected_operator_categories(self):
        # off-by-one and a dropped NULL guard change RESULT with no sanitizer trip;
        # a leak and a short malloc trip ASan/UBSan.
        self.assertEqual(OPERATOR_CATEGORY["_mutate_off_by_one"], "wrong_output")
        self.assertEqual(OPERATOR_CATEGORY["_mutate_missing_null_check"], "wrong_output")
        self.assertEqual(OPERATOR_CATEGORY["_mutate_leak_memory"], "sanitizer")
        self.assertEqual(OPERATOR_CATEGORY["_mutate_buffer_overflow"], "sanitizer")

    def test_fix_reasons_keyed_consistently_with_categories(self):
        # Every operator with a <thought> fix rationale must also carry a category
        # (they are keyed the same way -- by operator __name__).
        for name in MutationEngine._FIX_REASONS:
            self.assertIn(
                name, OPERATOR_CATEGORY,
                f"{name} has a _FIX_REASONS entry but no OPERATOR_CATEGORY entry",
            )


_LEAKY = {
    "topic": "buffers",
    "instruction": "x",
    "reasoning": "r",
    "code": (
        "#include <stdlib.h>\n"
        "int use(int n){\n"
        "    int *p = malloc(n * sizeof(int));\n"
        "    if (p == NULL) return -1;\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; i++) { p[i] = i; s += p[i]; }\n"
        "    free(p);\n"
        "    return s;\n"
        "}\n"
    ),
    "testbench": "int use(int); int main(void){return use(3)==3?0:1;}",
}

# A solution with NO malloc/free -- the sanitizer operators (leak / buffer-overflow)
# cannot apply; only the off-by-one operator can inject.
_NO_HEAP = {
    "topic": "loops",
    "instruction": "x",
    "reasoning": "r",
    "code": (
        "int sum(int n){\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; i++) { s += i; }\n"
        "    return s;\n"
        "}\n"
    ),
    "testbench": "int sum(int); int main(void){return sum(4)==6?0:1;}",
}


class TestWeightedOperatorSelection(unittest.TestCase):
    def test_none_profile_is_byte_identical_to_todays_shuffle(self):
        # error_profile=None must reproduce today's uniform random.shuffle order exactly
        # under the same module-level seed -- a pure no-op default.
        seed = 1234
        engine = MutationEngine()  # error_profile defaults to None
        random.seed(seed)
        got = [op.__name__ for op in engine._ordered_operators()]

        random.seed(seed)
        reference = list(engine.mutations)
        random.shuffle(reference)
        expected = [op.__name__ for op in reference]

        self.assertEqual(got, expected)

    def test_profile_biases_ordering_toward_spiked_category(self):
        # A profile that spikes 'sanitizer' must order both sanitizer operators before
        # both wrong_output operators, deterministically under the seed.
        engine = MutationEngine(
            error_profile={"sanitizer": 500, "wrong_output": 1}, seed=7)
        order = engine._ordered_operators(_LEAKY["code"])
        cats = [OPERATOR_CATEGORY[op.__name__] for op in order]
        self.assertEqual(cats[:2], ["sanitizer", "sanitizer"], cats)
        self.assertEqual(cats[2:], ["wrong_output", "wrong_output"], cats)

    def test_weighted_ordering_is_deterministic_under_seed(self):
        a = MutationEngine(error_profile={"sanitizer": 9}, seed=42)._ordered_operators(
            _LEAKY["code"])
        b = MutationEngine(error_profile={"sanitizer": 9}, seed=42)._ordered_operators(
            _LEAKY["code"])
        self.assertEqual([o.__name__ for o in a], [o.__name__ for o in b])

    def test_seeded_uniform_order_is_source_keyed_and_replayable(self):
        engine = MutationEngine(seed=42)
        sources = [f"int f_{i}(void) {{ return {i}; }}" for i in range(12)]

        first = {
            source: tuple(op.__name__ for op in engine._ordered_operators(source))
            for source in sources
        }
        self.assertGreater(
            len(set(first.values())), 1,
            "successive source programs must not all receive one fixed operator priority",
        )

        # Replay in a different call order after perturbing the process-global RNG. The
        # source-keyed path must depend only on (seed, source code), never ambient state.
        random.seed(999_999)
        for _ in range(20):
            random.random()
        replay = {
            source: tuple(op.__name__ for op in engine._ordered_operators(source))
            for source in reversed(sources)
        }
        self.assertEqual(first, replay)

    def test_weighted_order_is_source_keyed_and_call_order_independent(self):
        profile = {"sanitizer": 17, "wrong_output": 11}
        sources = [f"int g_{i}(int x) {{ return x + {i}; }}" for i in range(12)]
        engine = MutationEngine(error_profile=profile, seed=73)

        first = {
            source: tuple(op.__name__ for op in engine._ordered_operators(source))
            for source in sources
        }
        self.assertGreater(
            len(set(first.values())), 1,
            "weighted selection must be a deterministic per-source draw, not one run-wide order",
        )

        random.seed(1)
        replay_engine = MutationEngine(error_profile=profile, seed=73)
        replay = {
            source: tuple(op.__name__ for op in replay_engine._ordered_operators(source))
            for source in (sources[4:] + sources[:4])
        }
        self.assertEqual(first, replay)

    def test_first_applicable_preserved_when_weighted_first_declines(self):
        # Profile spikes sanitizer, but _NO_HEAP has no malloc/free so the sanitizer
        # operators decline. Weighting must only bias probability -- never force an
        # inapplicable operator or drop the sample. The off-by-one bug must still land.
        engine = MutationEngine(
            error_profile={"sanitizer": 500, "wrong_output": 1}, seed=7)
        result = engine.generate_buggy_pair(_NO_HEAP)
        self.assertTrue(result.get("is_buggy"))
        self.assertNotEqual(result["code"], _NO_HEAP["code"])
        # The <thought> target must describe the off-by-one that actually fired,
        # not the weighted-first sanitizer operator.
        self.assertIn("off-by-one", result["reasoning"].lower())

    def test_fix_reason_keyed_by_operator_that_fired(self):
        # On a heap solution with a sanitizer-spiked profile, a sanitizer operator
        # fires -- the reasoning must be that operator's rationale, not a wrong_output one.
        engine = MutationEngine(
            error_profile={"sanitizer": 500, "wrong_output": 1}, seed=7)
        result = engine.generate_buggy_pair(_LEAKY)
        self.assertTrue(result.get("is_buggy"))
        reason = result["reasoning"].lower()
        self.assertTrue(
            "free()" in reason or "malloc" in reason or "overflow" in reason,
            f"expected a sanitizer-operator rationale, got: {result['reasoning']}",
        )
        self.assertIn(result["mutation_operator"], OPERATOR_CATEGORY)
        self.assertEqual(
            result["mutation_category"],
            OPERATOR_CATEGORY[result["mutation_operator"]],
        )


if __name__ == "__main__":
    unittest.main()
