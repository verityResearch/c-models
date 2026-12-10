import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine

# Full-suite collection imports ``star_loop``, which deliberately replaces the
# canonical ``src.*`` modules.  Keep the module paired with this class so mocks
# patch the globals its methods actually execute, not the replacement module.
try:
    from src.generation import orchestrator as orchestrator_module
    PipelineOrchestrator = orchestrator_module.PipelineOrchestrator
except ImportError:
    orchestrator_module = None
    PipelineOrchestrator = None

class MockTeacher(TeacherModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_calls = 0
        self.max_active_calls = 0

    async def generate_quadruplet(self, topic: str, error_log=None, previous_code=None, grounding=None):
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            await asyncio.sleep(0.1) # Simulate network lag
            return {
                "topic": topic,
                "instruction": "test",
                "reasoning": "test",
                "code": "int main(void) { return 0; }",
                "testbench": ""
            }
        finally:
            self.active_calls -= 1

class MockVerifier(VerificationEngine):
    def verify_c_code(self, code: str, testbench: str = None):
        return {"success": True, "errors": [],
                "layers": {"static_analysis": True, "compilation": True, "execution": True}}

class TestAsyncOrchestrator(unittest.TestCase):
    def test_orchestrator_exists(self):
        self.assertIsNotNone(PipelineOrchestrator, "PipelineOrchestrator class should be implemented")

    def test_parallel_execution_overlaps_teacher_calls(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")
            
        teacher = MockTeacher(api_key="test")
        verifier = MockVerifier()
        orchestrator = PipelineOrchestrator(teacher, verifier, concurrency_limit=5)
        
        topics = ["Topic 1", "Topic 2", "Topic 3", "Topic 4", "Topic 5"]
        
        results = asyncio.run(orchestrator.run_pipeline(topics))

        self.assertEqual(len(results), 5)
        self.assertGreater(
            teacher.max_active_calls,
            1,
            "teacher calls did not overlap; orchestration likely regressed to sequential execution",
        )

    def test_retrieval_failure_isolated_to_one_topic(self):
        class SelectiveRetrieval:
            def retrieve(self, topic):
                if topic == "bad catalog row":
                    raise ValueError("semantic retrieval index is corrupt")
                return "trusted reference context"

        class RecordingTeacher:
            samples_per_call = 1

            def __init__(self):
                self.topics = []

            async def generate_quadruplet(self, topic, **kwargs):
                self.topics.append(topic)
                quad = {
                    "topic": topic,
                    "instruction": "return one",
                    "reasoning": "Per ISO C11, returning an int is defined.",
                    "code": "int one(void){return 1;}",
                    "testbench": (
                        "int one(void); int main(void){return one()==1?0:1;}"),
                }
                return [quad] if kwargs.get("return_all") else quad

        teacher = RecordingTeacher()
        orchestrator = PipelineOrchestrator(
            teacher,
            MockVerifier(),
            concurrency_limit=2,
            retrieval_engine=SelectiveRetrieval(),
        )

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={
                    "admitted": True,
                    "verification": {"success": True, "errors": []},
                },
            ):
                return await orchestrator.run_pipeline(
                    ["bad catalog row", "healthy topic"])

        results = asyncio.run(run())

        self.assertEqual(len(results), 2)
        self.assertFalse(results[0]["verification"]["success"])
        self.assertEqual(results[0]["verification"]["failure_kind"],
                         "infrastructure_error")
        self.assertIn("semantic retrieval index is corrupt",
                      results[0]["verification"]["errors"][0])
        self.assertTrue(results[1]["verification"]["success"])
        self.assertEqual(teacher.topics, ["healthy topic"])

    def test_diversity_context_changes_per_attempt(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        teacher = MockTeacher(api_key="test")
        verifier = MockVerifier()
        orchestrator = PipelineOrchestrator(teacher, verifier, concurrency_limit=1)

        first = orchestrator._diversity_context("topic")
        second = orchestrator._diversity_context("topic")

        self.assertIn("Variant seed:", first)
        self.assertIn("Do not repeat", first)
        self.assertNotEqual(first, second)

    def test_diversity_context_includes_avoid_examples(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        teacher = MockTeacher(api_key="test")
        verifier = MockVerifier()
        orchestrator = PipelineOrchestrator(
            teacher,
            verifier,
            concurrency_limit=1,
            avoid_examples_by_topic={"topic": ["old_one", "old_two"]},
        )

        context = orchestrator._diversity_context("topic")

        self.assertIn("Avoid already-saved function names/shapes", context)
        self.assertIn("old_one", context)
        self.assertIn("old_two", context)

    def test_batch_correction_suppresses_diversity_context(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        class CaptureTeacher:
            def __init__(self):
                self.kwargs = None

            async def generate_quadruplet(self, topic, **kwargs):
                self.kwargs = kwargs
                return [{
                    "topic": topic,
                    "instruction": "fix",
                    "reasoning": "Per ISO C11, addition is defined for in-range int operands.",
                    "code": "int add(int a,int b){return a+b;}",
                    "testbench": "int main(void){return 0;}",
                }]

        teacher = CaptureTeacher()
        verifier = MockVerifier()
        orchestrator = PipelineOrchestrator(
            teacher, verifier, concurrency_limit=1)
        original = {"errors": ["bad row"], "code": "int add(){return 0;}"}

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={
                    "admitted": True,
                    "verification": {"success": True, "errors": []},
                },
            ):
                return await orchestrator._process_topic(
                    "topic", is_batch_correction=True, original_quad=original)

        result = asyncio.run(run())

        self.assertIn("quadruplet", result)
        self.assertEqual(teacher.kwargs["error_log"], "bad row")
        self.assertEqual(teacher.kwargs["previous_code"], original["code"])
        self.assertIsNone(teacher.kwargs["agent_context"])

    def test_batch_correction_normalizes_think_alias_in_preference_log(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        class CorrectingTeacher:
            async def generate_quadruplet(self, topic, **kwargs):
                return [{
                    "topic": topic,
                    "instruction": "repair add",
                    "reasoning": (
                        "<think>Per ISO C11, in-range integer addition is "
                        "defined and returns the exact sum.</think>"
                    ),
                    "code": "int add(int a,int b){return a+b;}",
                    "testbench": "int main(void){return 0;}",
                }]

        original = {
            "instruction": "repair add",
            "reasoning": (
                "<think>Per ISO C11, this earlier derivation chose the wrong "
                "operator and therefore does not match the task.</think>"
            ),
            "code": "int add(int a,int b){return a-b;}",
            "errors": ["wrong result"],
        }
        with tempfile.TemporaryDirectory() as directory:
            log = os.path.join(directory, "preferences.jsonl")
            orchestrator = PipelineOrchestrator(
                CorrectingTeacher(), MockVerifier(), concurrency_limit=1)
            orchestrator.preference_log = log

            async def run():
                with mock.patch.object(
                    orchestrator_module,
                    "admit_c_quad",
                    return_value={
                        "admitted": True,
                        "verification": {"success": True, "errors": []},
                    },
                ):
                    return await orchestrator._process_topic(
                        "topic",
                        is_batch_correction=True,
                        original_quad=original,
                    )

            result = asyncio.run(run())
            rows = [json.loads(line) for line in open(log) if line.strip()]

        self.assertTrue(result["verification"]["success"])
        self.assertEqual(len(rows), 1)
        for side in ("chosen", "rejected"):
            self.assertEqual(rows[0][side].count("<think>"), 1)
            self.assertEqual(rows[0][side].count("</think>"), 1)
            self.assertNotIn("<thought>", rows[0][side])
            self.assertNotIn("</thought>", rows[0][side])

    def test_samples_per_call_flattens_multiple_admitted_candidates(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        class MultiSampleTeacher:
            samples_per_call = 3

            async def generate_quadruplet(self, topic, **kwargs):
                return [
                    {
                        "topic": topic,
                        "instruction": f"task {i}",
                        "reasoning": "r",
                        "code": f"int f{i}(void){{return {i};}}",
                        "testbench": (
                            f"int f{i}(void); int main(void)"
                            f"{{return f{i}()=={i}?0:1;}}"
                        ),
                    }
                    for i in range(3)
                ]

        orchestrator = PipelineOrchestrator(
            MultiSampleTeacher(), MockVerifier(), concurrency_limit=1)

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={
                    "admitted": True,
                    "verification": {"success": True, "errors": []},
                },
            ):
                return await orchestrator.run_pipeline(["topic"])

        results = asyncio.run(run())

        self.assertEqual(len(results), 3)
        self.assertEqual(
            [r["quadruplet"]["instruction"] for r in results],
            ["task 0", "task 1", "task 2"],
        )

    def test_samples_per_call_counts_rejected_siblings_in_yield(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        # In samples_per_call>1 mode, a rejected sibling must NOT vanish from the yield
        # denominator: single-sample accounting counts every attempt, so multi-sample must too
        # (batch item 8). Here 3 quads are generated, the middle one is rejected.
        class MultiSampleTeacher:
            samples_per_call = 3

            async def generate_quadruplet(self, topic, **kwargs):
                return [
                    {
                        "topic": topic,
                        "instruction": f"task {i}",
                        "reasoning": "r",
                        "code": f"int f{i}(void){{return {i};}}",
                        "testbench": f"int f{i}(void); int main(void){{return f{i}()=={i}?0:1;}}",
                    }
                    for i in range(3)
                ]

        orchestrator = PipelineOrchestrator(
            MultiSampleTeacher(), MockVerifier(), concurrency_limit=1)

        def fake_admit(verifier, quad, enforce):
            ok = quad["instruction"] != "task 1"     # reject the middle sibling
            return {
                "admitted": ok,
                "verification": {
                    "success": ok,
                    "errors": [] if ok else ["rejected sibling"],
                    "failure_kind": None if ok else "wrong_code",
                },
            }

        async def run():
            with mock.patch.object(
                orchestrator_module, "admit_c_quad", side_effect=fake_admit):
                return await orchestrator.run_pipeline(["topic"])

        results = asyncio.run(run())

        # 2 admitted + 1 rejected sibling all present (was 2 before the fix -> undercount).
        self.assertEqual(len(results), 3)
        succeeded = [r for r in results if r["verification"]["success"]]
        rejected = [r for r in results if not r["verification"]["success"]]
        self.assertEqual(len(succeeded), 2)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["quadruplet"]["instruction"], "task 1")
        # Yield denominator counts all three attempts, matching single-sample accounting.
        self.assertEqual(orchestrator._cumulative_yield["attempts"], 3)
        self.assertEqual(orchestrator._cumulative_yield["admitted"], 2)

    def test_tri_phase_telemetry_counts_generation_and_deterministic_validation(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        class MultiSampleTeacher:
            samples_per_call = 2

            async def generate_quadruplet(self, topic, **kwargs):
                return [
                    {
                        "topic": topic,
                        "instruction": f"task {i}",
                        "reasoning": "Per ISO C11, addition is defined for in-range operands.",
                        "code": f"int f{i}(void){{return {i};}}",
                        "testbench": (
                            f"int f{i}(void); int main(void)"
                            f"{{return f{i}()=={i}?0:1;}}"
                        ),
                    }
                    for i in range(2)
                ]

        orchestrator = PipelineOrchestrator(
            MultiSampleTeacher(), MockVerifier(), concurrency_limit=1)

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={
                    "admitted": True,
                    "verification": {"success": True, "errors": []},
                },
            ):
                return await orchestrator.run_pipeline(["topic"])

        results = asyncio.run(run())

        self.assertEqual(len(results), 2)
        telemetry = orchestrator.tier_telemetry()
        self.assertEqual(telemetry["generator_calls"], 1)
        self.assertEqual(telemetry["correction_calls"], 0)
        self.assertEqual(telemetry["validator_calls"], 2)
        self.assertEqual(telemetry["validator_tier"], "deterministic")
        self.assertIn("validator/generator=2.00", orchestrator.format_tier_telemetry())

    def test_tri_phase_telemetry_marks_batch_correction_as_heavy_correction(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        class CorrectionTeacher:
            async def generate_quadruplet(self, topic, **kwargs):
                quad = {
                    "topic": topic,
                    "instruction": "fix",
                    "reasoning": "Per ISO C11, returning zero from main is defined.",
                    "code": "int main(void){return 0;}",
                    "testbench": "int main(void){return 0;}",
                }
                return [quad] if kwargs.get("return_all") else quad

        orchestrator = PipelineOrchestrator(
            CorrectionTeacher(), MockVerifier(), concurrency_limit=1)
        original = {
            "errors": ["bad code"],
            "reasoning": "old",
            "code": "int main(void){return 1;}",
        }

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={
                    "admitted": True,
                    "verification": {"success": True, "errors": []},
                },
            ):
                return await orchestrator._process_topic(
                    "topic", is_batch_correction=True, original_quad=original)

        result = asyncio.run(run())

        self.assertTrue(result["verification"]["success"])
        telemetry = orchestrator.tier_telemetry()
        self.assertEqual(telemetry["generator_calls"], 1)
        self.assertEqual(telemetry["correction_calls"], 1)
        self.assertEqual(telemetry["validator_calls"], 1)

    def test_in_body_typeerror_propagates_without_second_llm_call(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        # A genuine TypeError raised INSIDE generate_quadruplet (a real bug, not an unsupported
        # kwarg) must surface to the outer handler, NOT be swallowed into a silent + expensive
        # second LLM call. The generator's signature DOES accept agent_context/return_all, so the
        # old `except TypeError` retry would fire a doomed second call; inspection calls it once.
        class BodyTypeErrorTeacher:
            samples_per_call = 1

            def __init__(self):
                self.calls = 0

            async def generate_quadruplet(self, topic, error_log=None, previous_code=None,
                                          grounding=None, agent_context=None, return_all=False):
                self.calls += 1
                raise TypeError("genuine in-body bug")

        teacher = BodyTypeErrorTeacher()
        orchestrator = PipelineOrchestrator(teacher, MockVerifier(), concurrency_limit=1)

        result = asyncio.run(orchestrator._process_topic("topic"))

        self.assertEqual(teacher.calls, 1, "generator was called twice (TypeError masked as fallback)")
        # The error is classified by the outer handler, not treated as a missing-kwarg fallback.
        self.assertFalse(result["verification"]["success"])
        self.assertEqual(result["verification"]["failure_kind"], "infrastructure_timeout")
        self.assertIn("genuine in-body bug", " ".join(result["verification"]["errors"]))

    def test_older_generator_signature_still_supported_without_kwargs(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        # A generator whose signature predates agent_context/return_all must still be callable: the
        # orchestrator inspects the signature and simply omits the unsupported kwargs (no TypeError
        # round-trip). MockTeacher.generate_quadruplet has no agent_context/return_all.
        class CountingTeacher(MockTeacher):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.calls = 0

            async def generate_quadruplet(self, topic, error_log=None, previous_code=None,
                                          grounding=None):
                self.calls += 1
                return {
                    "topic": topic,
                    "instruction": "fix",
                    "reasoning": "Per ISO C11, addition is defined for in-range operands.",
                    "code": "int add(int a,int b){return a+b;}",
                    "testbench": "int add(int,int); int main(void){return add(1,2)==3?0:1;}",
                }

        teacher = CountingTeacher(api_key="test")
        orchestrator = PipelineOrchestrator(teacher, MockVerifier(), concurrency_limit=1)

        async def run():
            with mock.patch.object(
                orchestrator_module,
                "admit_c_quad",
                return_value={"admitted": True,
                              "verification": {"success": True, "errors": []}},
            ):
                return await orchestrator._process_topic("topic")

        result = asyncio.run(run())

        self.assertEqual(teacher.calls, 1)
        self.assertTrue(result["verification"]["success"])

    def test_accepts_kwarg_keys_by_qualname_no_collision(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        # Two DIFFERENT methods sharing the same bare __name__ ("m") but different
        # signatures. Keying the support-cache by __name__ makes the second lookup
        # return the FIRST method's cached params (a latent collision); keying by
        # __qualname__ keeps them distinct.
        class _A:
            def m(self, topic, x):
                return None

        class _B:
            def m(self, topic, y):
                return None

        orchestrator = PipelineOrchestrator(
            MockTeacher(api_key="test"), MockVerifier(), concurrency_limit=1)

        self.assertFalse(orchestrator._accepts_kwarg(_A().m, "y"))
        # With __name__ keying this returns the stale _A params (False) -> wrong.
        self.assertTrue(orchestrator._accepts_kwarg(_B().m, "y"))
        # And the first method's answer is unchanged after the second is cached.
        self.assertFalse(orchestrator._accepts_kwarg(_A().m, "y"))

    def test_diversity_context_rotates_topic_variant_family(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        teacher = MockTeacher(api_key="test")
        verifier = MockVerifier()
        orchestrator = PipelineOrchestrator(teacher, verifier, concurrency_limit=1)

        first = orchestrator._diversity_context(
            "Bit-level Hacks: Masking and Flags")
        second = orchestrator._diversity_context(
            "Bit-level Hacks: Masking and Flags")

        self.assertIn("Variant family:", first)
        self.assertIn("low nibble", first)
        self.assertIn("high byte", second)

    def test_masking_set_bit_variant_guards_shift_position(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Bit-level Hacks: Masking and Flags", 4)

        self.assertIn("pos >= 32u", variant)
        self.assertIn("set_bit(0u,2u) -> 4u", variant)
        self.assertIn("Never test set_bit(0u,8u) -> 10u", variant)

    def test_masking_high_byte_variant_uses_most_significant_byte(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Bit-level Hacks: Masking and Flags", 2)

        self.assertIn("(x >> 24) & 0xFFu", variant)
        self.assertIn("0x12345678u -> 0x12u", variant)

    def test_recursive_plus_three_variant_is_not_ambiguous_multiply(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Computing the return value of a recursive function", 8)

        self.assertIn("add_three", variant)
        self.assertIn("returning n + 3u", variant)
        self.assertNotIn("plus_three_iter", variant)

    def test_recursive_parity_variant_pins_zero_and_odd_rows(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Computing the return value of a recursive function", 7)

        self.assertIn("parity_iter", variant)
        self.assertIn("returning n & 1u", variant)
        self.assertIn("0 -> 0", variant)
        self.assertIn("7 -> 1", variant)

    def test_compact_nibble_variant_uses_correct_expected_value(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Bit-level Hacks: Compact Structs & Bitfields", 2)

        self.assertIn("0x0A,0x05 -> 0xA5", variant)
        self.assertIn("Never expect 0xAB", variant)

    def test_bit_manipulation_variants_avoid_bad_nand_fixture(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variants = [
            PipelineOrchestrator._topic_variant_hint(
                "Bit-level Hacks: Bit Manipulation (AND, OR, XOR, NOT)", i)
            for i in range(1, 5)
        ]

        self.assertTrue(any("invert32" in variant for variant in variants))
        self.assertFalse(any("NAND" in variant for variant in variants))

    def test_bitwise_or_mask_variant_is_single_argument(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variant = PipelineOrchestrator._topic_variant_hint(
            "Evaluating bitwise expressions to their exact result", 7)

        self.assertIn("one-argument", variant)
        self.assertIn("low6_with_tag(x)", variant)
        self.assertIn("0xC0u -> 0x30u", variant)

    def test_recursive_variants_pin_small_domains(self):
        if PipelineOrchestrator is None:
            self.skipTest("PipelineOrchestrator not implemented")

        variants = [
            PipelineOrchestrator._topic_variant_hint(
                "Computing the return value of a recursive function", i)
            for i in range(1, 5)
        ]

        self.assertTrue(all("small n" in variant for variant in variants))
        self.assertFalse(any("100000" in variant for variant in variants))

if __name__ == "__main__":
    unittest.main()
