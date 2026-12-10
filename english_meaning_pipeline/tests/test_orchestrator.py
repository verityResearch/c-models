import unittest
import asyncio
import json
import os
import tempfile
import threading
from unittest import mock
from typing import Dict, Any
from src.generation.orchestrator import PipelineOrchestrator

class MockTeacher:
    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        sample = {
            "instruction": "task",
            # Substantive, formal-logic-citing derivation so the orchestrator's
            # gold-tier verify_thought gate (require_citation=True) admits it.
            "thought": "By modus ponens, if the premise holds then the conclusion "
                       "necessarily follows under first-order logic (FOL).",
            "response": "answer",
            "topic": topic,
        }
        return [sample] if return_all else sample

class MockVerifier:
    def __init__(self, succeed=True):
        self.succeed = succeed

    async def verify_english_response(self, instruction, response, thought=None, gold_tier=True, check=None):
        if self.succeed:
            return {"success": True, "layers": {}, "errors": []}
        else:
            return {"success": False, "layers": {}, "errors": ["Mock error"]}

class TestOrchestrator(unittest.TestCase):
    def test_orchestrator_success(self):
        orchestrator = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=True))
        result = asyncio.run(orchestrator._process_topic("Logic"))
        self.assertTrue(result["verification"]["success"])
        self.assertEqual(result["attempts"], 1)

    def test_orchestrator_failure_with_retries(self):
        orchestrator = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=False), max_retries=2)
        result = asyncio.run(orchestrator._process_topic("Logic"))
        self.assertFalse(result["verification"]["success"])
        self.assertEqual(result["attempts"], 3)

    def test_tri_phase_telemetry_counts_generation_and_light_validation(self):
        orchestrator = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=True))
        result = asyncio.run(orchestrator._process_topic("Logic"))

        self.assertTrue(result["verification"]["success"])
        telemetry = orchestrator.tier_telemetry()
        self.assertEqual(telemetry["generator_calls"], 1)
        self.assertEqual(telemetry["correction_calls"], 0)
        self.assertEqual(telemetry["validator_calls"], 1)
        self.assertEqual(telemetry["thought_gate_skips"], 0)
        self.assertIn("validator/generator=1.00", orchestrator.format_tier_telemetry())

    def test_tri_phase_telemetry_counts_self_correction_calls(self):
        orchestrator = PipelineOrchestrator(
            MockTeacher(), MockVerifier(succeed=False), max_retries=1)
        result = asyncio.run(orchestrator._process_topic("Logic"))

        self.assertFalse(result["verification"]["success"])
        telemetry = orchestrator.tier_telemetry()
        self.assertEqual(telemetry["generator_calls"], 2)
        self.assertEqual(telemetry["correction_calls"], 1)
        self.assertEqual(telemetry["validator_calls"], 2)

    def test_tri_phase_telemetry_counts_thought_gate_skips(self):
        spy = SpyVerifier(succeed=True)
        orchestrator = PipelineOrchestrator(_BadThoughtTeacher(), spy, max_retries=0)
        result = asyncio.run(orchestrator._process_topic("Logic"))

        self.assertFalse(result["verification"]["success"])
        telemetry = orchestrator.tier_telemetry()
        self.assertEqual(telemetry["generator_calls"], 1)
        self.assertEqual(telemetry["validator_calls"], 0)
        self.assertEqual(telemetry["thought_gate_skips"], 1)


_CITING_THOUGHT = ("By modus ponens, if the premise holds the conclusion necessarily "
                   "follows under first-order logic (FOL).")


class SyncGen:
    """A synchronous (student-style) generator: generate_sample is a plain function, NOT a coroutine.
    Records the thread it ran on so a test can prove it was offloaded off the event-loop thread."""

    def __init__(self):
        self.call_thread = None

    def generate_sample(self, topic):
        self.call_thread = threading.get_ident()
        return {"instruction": "task", "thought": _CITING_THOUGHT, "response": "answer", "topic": topic}


class RetrievalSpy:
    def __init__(self):
        self.call_thread = None

    def retrieve(self, topic):
        self.call_thread = threading.get_ident()
        return "ctx"


class TestOrchestratorOffload(unittest.TestCase):
    """The blocking sync student-gen + retrieval calls must be offloaded with asyncio.to_thread so the
    event loop can interleave concurrent topics instead of running them serially."""

    def test_sync_generator_runs_off_the_event_loop_thread(self):
        gen = SyncGen()
        orch = PipelineOrchestrator(gen, MockVerifier(succeed=True))
        result = asyncio.run(orch._process_topic("Logic"))
        self.assertTrue(result["verification"]["success"])
        self.assertIsNotNone(gen.call_thread)
        self.assertNotEqual(gen.call_thread, threading.get_ident())

    def test_retrieval_runs_off_the_event_loop_thread(self):
        spy = RetrievalSpy()
        orch = PipelineOrchestrator(SyncGen(), MockVerifier(succeed=True), retrieval_engine=spy)
        asyncio.run(orch._process_topic("Logic"))
        self.assertIsNotNone(spy.call_thread)
        self.assertNotEqual(spy.call_thread, threading.get_ident())


class WrapTeacher:
    """Teacher whose thought value already carries teacher-emitted <thought> tags (rule 3)."""

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        sample = {
            "instruction": "task",
            "thought": f"<thought>{_CITING_THOUGHT}</thought>",
            "response": "corrected answer" if error_log else "answer",
            "topic": topic,
        }
        return [sample] if return_all else sample


class ThinkWrapTeacher(WrapTeacher):
    async def generate_sample(
        self,
        topic,
        error_log=None,
        previous_response=None,
        agent_context=None,
        return_all=False,
    ):
        sample = await super().generate_sample(
            topic,
            error_log=error_log,
            previous_response=previous_response,
            agent_context=agent_context,
            return_all=return_all,
        )
        if isinstance(sample, list):
            records = sample
        else:
            records = [sample]
        for record in records:
            record["thought"] = record["thought"].replace(
                "<thought>", "<think>").replace(
                "</thought>", "</think>")
        return records if isinstance(sample, list) else records[0]


class FlakyVerifier:
    """Fails the first verification call, succeeds afterwards -> drives a successful retry so a
    DPO/ORPO preference pair is logged."""

    def __init__(self):
        self.calls = 0

    async def verify_english_response(self, instruction, response, thought=None, check=None):
        self.calls += 1
        if self.calls == 1:
            return {"success": False, "layers": {}, "errors": ["first attempt failed"]}
        return {"success": True, "layers": {}, "errors": []}


class TestPreferencePairNotDoubleWrapped(unittest.TestCase):
    def test_changed_retry_instruction_does_not_create_cross_task_pair(self):
        class DriftTeacher(WrapTeacher):
            async def generate_sample(self, topic, **kwargs):
                kwargs.pop("previous_instruction", None)
                result = await super().generate_sample(topic, **kwargs)
                records = result if isinstance(result, list) else [result]
                if kwargs.get("error_log"):
                    for record in records:
                        record["instruction"] = "A different task with different premises."
                return result

        with tempfile.TemporaryDirectory() as directory:
            orch = PipelineOrchestrator(DriftTeacher(), FlakyVerifier(), max_retries=2)
            orch.preference_log = os.path.join(directory, "pref.jsonl")
            result = asyncio.run(orch._process_topic("Logic"))
            self.assertTrue(result["verification"]["success"])
            self.assertEqual(result["sample"]["instruction"],
                             "A different task with different premises.")
            self.assertFalse(os.path.exists(orch.preference_log))

    def test_logged_pair_has_no_nested_thought_tags(self):
        for teacher_type in (WrapTeacher, ThinkWrapTeacher):
            with self.subTest(teacher=teacher_type.__name__):
                tmp = tempfile.mkdtemp()
                log = os.path.join(tmp, "pref.jsonl")
                orch = PipelineOrchestrator(
                    teacher_type(), FlakyVerifier(), max_retries=2)
                orch.preference_log = log
                result = asyncio.run(orch._process_topic("Logic"))
                self.assertTrue(result["verification"]["success"])
                self.assertGreater(result["attempts"], 1)
                rows = [json.loads(l) for l in open(log) if l.strip()]
                self.assertEqual(len(rows), 1)
                for side in ("chosen", "rejected"):
                    text = rows[0][side]
                    self.assertEqual(text.count("<think>"), 1)
                    self.assertEqual(text.count("</think>"), 1)
                    self.assertNotIn("<thought>", text)
                    self.assertNotIn("</thought>", text)

    def test_preference_log_write_failure_does_not_drop_admitted_retry(self):
        orch = PipelineOrchestrator(WrapTeacher(), FlakyVerifier(), max_retries=2)

        with mock.patch("builtins.open", side_effect=OSError("disk full")):
            result = asyncio.run(orch._process_topic("Logic"))

        self.assertTrue(result["verification"]["success"])
        self.assertGreater(result["attempts"], 1)


class TestEvolveMalformedGuard(unittest.TestCase):
    """evolve_and_verify must not crash the whole gather batch on a record missing 'response'/'topic'
    (older format / foreign JSON / non-success record) -- it returns a clean failure result instead."""

    def test_missing_keys_return_clean_failure_not_keyerror(self):
        orch = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=True))
        r1 = asyncio.run(orch.evolve_and_verify({"response": "r"}))          # missing topic
        self.assertFalse(r1["verification"]["success"])
        self.assertEqual(r1["attempts"], 0)
        r2 = asyncio.run(orch.evolve_and_verify({"topic": "t"}))             # missing response
        self.assertFalse(r2["verification"]["success"])
        self.assertEqual(r2["attempts"], 0)
        r3 = asyncio.run(orch.evolve_and_verify("not a dict"))               # not a dict
        self.assertFalse(r3["verification"]["success"])
        self.assertEqual(r3["sample"], {})


class _InBodyTypeErrorTeacher:
    """Async generator that ACCEPTS return_all but raises TypeError from INSIDE its body.

    The old broad ``except TypeError`` around the generator await would swallow this genuine
    bug into a silent (and expensive) second LLM call; signature-introspection
    (_accepts_kwarg) must instead let the TypeError propagate."""

    def __init__(self):
        self.calls = 0

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        self.calls += 1
        raise TypeError("genuine in-body bug")  # not a signature mismatch


class _NoReturnAllTeacher:
    """Async generator whose signature genuinely lacks return_all -> the no-return_all path
    must be taken without raising (and without a duplicate call)."""

    def __init__(self):
        self.calls = 0

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None):
        self.calls += 1
        return {"instruction": "task", "thought": _CITING_THOUGHT, "response": "answer", "topic": topic}


class TestReturnAllSignatureIntrospection(unittest.TestCase):
    """sp Pass-23 MED-1: a genuine in-body TypeError must propagate (surface as a clean
    pipeline-error result with exactly one generator call), NOT trigger a silent retry."""

    def test_inbody_typeerror_is_not_silently_retried(self):
        teacher = _InBodyTypeErrorTeacher()
        orch = PipelineOrchestrator(teacher, MockVerifier(succeed=True), max_retries=0)
        result = asyncio.run(orch._process_topic("Logic"))
        # The outer handler catches it as a pipeline error -- and the generator was called
        # exactly ONCE (no swallow -> no duplicate reduced-kwargs call).
        self.assertFalse(result["verification"]["success"])
        self.assertEqual(teacher.calls, 1)
        self.assertTrue(any("genuine in-body bug" in e
                            for e in result["verification"]["errors"]))

    def test_generator_lacking_return_all_takes_no_return_all_path(self):
        teacher = _NoReturnAllTeacher()
        orch = PipelineOrchestrator(teacher, MockVerifier(succeed=True))
        result = asyncio.run(orch._process_topic("Logic"))
        self.assertTrue(result["verification"]["success"])
        self.assertEqual(teacher.calls, 1)

    def test_accepts_kwarg_helper(self):
        # The cache keys by method.__qualname__, so two generators' identically-NAMED
        # generate_sample methods (different classes -> different qualnames) do NOT collide,
        # even when queried through a SINGLE orchestrator.
        orch = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=True))
        self.assertTrue(orch._accepts_kwarg(MockTeacher().generate_sample, "return_all"))
        self.assertFalse(orch._accepts_kwarg(_NoReturnAllTeacher().generate_sample, "return_all"))

    def test_accepts_kwarg_keys_by_qualname_no_collision(self):
        # Two DIFFERENT methods sharing the same bare __name__ ("m") but different signatures.
        # __name__ keying answers the second lookup from the first's cached params (a latent
        # collision); __qualname__ keeps them distinct through one orchestrator.
        class _A:
            def m(self, topic, x):
                return None

        class _B:
            def m(self, topic, y):
                return None

        orch = PipelineOrchestrator(MockTeacher(), MockVerifier(succeed=True))
        self.assertFalse(orch._accepts_kwarg(_A().m, "y"))
        self.assertTrue(orch._accepts_kwarg(_B().m, "y"))
        self.assertFalse(orch._accepts_kwarg(_A().m, "y"))


class _BadThoughtTeacher:
    """Async generator whose <thought> fails the cheap syntactic gate (too short / no citation),
    so verify_thought rejects it before the semantic judge would run."""

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        sample = {"instruction": "task", "thought": "ok", "response": "answer", "topic": topic}
        return [sample] if return_all else sample


class _GoodThoughtTeacher:
    """Async generator whose <thought> passes the cheap syntactic gate -> the semantic judge runs."""

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        sample = {"instruction": "task", "thought": _CITING_THOUGHT, "response": "answer", "topic": topic}
        return [sample] if return_all else sample


class SpyVerifier:
    """Records whether the EXPENSIVE semantic judge was awaited."""

    def __init__(self, succeed=True):
        self.succeed = succeed
        self.calls = 0
        self.checks = []

    async def verify_english_response(self, instruction, response, thought=None, check=None):
        self.calls += 1
        self.checks.append(check)
        if self.succeed:
            return {"success": True, "layers": {}, "errors": []}
        return {"success": False, "layers": {}, "errors": ["Mock error"]}


class TestThoughtOrderShortCircuit(unittest.TestCase):
    """THOUGHTORDER (orchestrator/Sentinel audit, efficiency MED): the CHEAP syntactic gate
    (verify_thought) runs BEFORE the EXPENSIVE semantic judge (verify_english_response). A thought
    that fails the syntactic gate must be rejected WITHOUT the judge being awaited (no LLM tokens),
    and a good thought must still reach the judge. Accept/reject outcome is unchanged."""

    def test_bad_thought_skips_semantic_judge(self):
        spy = SpyVerifier(succeed=True)
        orch = PipelineOrchestrator(_BadThoughtTeacher(), spy, max_retries=0)
        result = asyncio.run(orch._process_topic("Logic"))
        self.assertFalse(result["verification"]["success"])   # rejected by the cheap gate
        self.assertEqual(spy.calls, 0)                        # judge NEVER awaited

    def test_good_thought_reaches_semantic_judge(self):
        spy = SpyVerifier(succeed=True)
        orch = PipelineOrchestrator(_GoodThoughtTeacher(), spy, max_retries=0)
        result = asyncio.run(orch._process_topic("Logic"))
        self.assertTrue(result["verification"]["success"])
        self.assertEqual(spy.calls, 1)                        # judge ran exactly once

    def test_evolve_bad_thought_skips_semantic_judge(self):
        spy = SpyVerifier(succeed=True)
        orch = PipelineOrchestrator(MockTeacher(), spy, max_retries=0)
        bad = {"instruction": "task", "thought": "ok", "response": "answer", "topic": "Logic"}
        # scale_complexity returns the evolved sample; reuse the malformed-bad thought.
        orch.generator = type("G", (), {
            "scale_complexity": staticmethod(lambda sd: bad),
            "generate_sample": MockTeacher().generate_sample,
        })()
        result = asyncio.run(orch.evolve_and_verify(
            {"instruction": "task", "thought": "ok", "response": "answer", "topic": "Logic"}))
        self.assertFalse(result["verification"]["success"])   # rejected by the cheap gate
        self.assertEqual(spy.calls, 0)                        # judge NEVER awaited


class _SidecarTeacher:
    def __init__(self, *, include_check=True, check=None):
        self.include_check = include_check
        self.check = check

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context=None, return_all=False):
        sample = {
            "instruction": "task",
            "thought": _CITING_THOUGHT,
            "response": "answer",
            "topic": topic,
        }
        if self.include_check:
            sample["_check"] = self.check
        return [sample] if return_all else sample


class _SidecarEvolver:
    def __init__(self, *, include_check=True, check=None):
        self.include_check = include_check
        self.check = check

    def _sample(self, topic):
        sample = {
            "instruction": "task",
            "thought": _CITING_THOUGHT,
            "response": "answer",
            "topic": topic,
        }
        if self.include_check:
            sample["_check"] = self.check
        return sample

    def scale_complexity(self, sample_data):
        return self._sample(sample_data["topic"])

    def generate_sample(self, topic):
        return self._sample(topic)


class TestMachineCheckPresenceGuard(unittest.TestCase):
    def test_base_rejects_present_nonobject_without_verifier_call(self):
        for malformed in (None, "forged", ["forged"]):
            with self.subTest(malformed=malformed):
                spy = SpyVerifier(succeed=True)
                orch = PipelineOrchestrator(
                    _SidecarTeacher(check=malformed), spy, max_retries=0)

                result = asyncio.run(orch._process_topic("Logic"))

                self.assertFalse(result["verification"]["success"])
                self.assertEqual(spy.calls, 0)

    def test_evolved_rejects_present_nonobject_without_verifier_call(self):
        seed = {
            "instruction": "task",
            "thought": _CITING_THOUGHT,
            "response": "answer",
            "topic": "Logic",
        }
        for malformed in (None, "forged", ["forged"]):
            with self.subTest(malformed=malformed):
                spy = SpyVerifier(succeed=True)
                orch = PipelineOrchestrator(
                    _SidecarEvolver(check=malformed), spy, max_retries=0)

                result = asyncio.run(orch.evolve_and_verify(seed))

                self.assertFalse(result["verification"]["success"])
                self.assertEqual(spy.calls, 0)

    def test_absent_uses_semantic_path_and_dict_is_forwarded(self):
        absent_spy = SpyVerifier(succeed=True)
        absent = PipelineOrchestrator(
            _SidecarTeacher(include_check=False), absent_spy, max_retries=0)
        self.assertTrue(
            asyncio.run(absent._process_topic("Logic"))["verification"]["success"])
        self.assertEqual(absent_spy.checks, [None])

        check = {"kind": "sentinel"}
        dict_spy = SpyVerifier(succeed=True)
        bound = PipelineOrchestrator(
            _SidecarTeacher(check=check), dict_spy, max_retries=0)
        self.assertTrue(
            asyncio.run(bound._process_topic("Logic"))["verification"]["success"])
        self.assertEqual(dict_spy.checks, [check])

class _EvolveFallbackGen:
    """scale_complexity (attempt 0) yields a sample the judge REJECTS; generate_sample (attempt>0
    base fallback) yields a sample the judge ADMITS. Both thoughts clear the cheap syntactic gate."""

    async def scale_complexity(self, sample_data, return_all=False):
        s = {"instruction": "task", "thought": _CITING_THOUGHT, "response": "evolved",
             "topic": sample_data["topic"]}
        return [s] if return_all else s

    async def generate_sample(self, topic, error_log=None, previous_response=None, return_all=False):
        s = {"instruction": "task", "thought": _CITING_THOUGHT, "response": "base", "topic": topic}
        return [s] if return_all else s


class TestEvolveBaseFallbackProvenance(unittest.TestCase):
    """evolve_and_verify's attempt>0 retry uses generate_sample (base generation), NOT
    scale_complexity -- so an admitted retry sample is a base_fallback, not a true evolution. It
    must be stamped provenance='base_fallback' + counted, so the evolved corpus is honestly
    labeled (batch item 7)."""

    def test_base_fallback_is_stamped_and_counted(self):
        orch = PipelineOrchestrator(_EvolveFallbackGen(), FlakyVerifier(), max_retries=2)
        seed = {"instruction": "task", "thought": _CITING_THOUGHT, "response": "r", "topic": "Logic"}
        result = asyncio.run(orch.evolve_and_verify(seed))
        self.assertTrue(result["verification"]["success"])
        self.assertEqual(result["attempts"], 2)                       # admitted on the retry
        self.assertEqual(result["sample"].get("provenance"), "base_fallback")
        self.assertEqual(orch._base_fallback_count, 1)

    def test_true_evolution_is_not_stamped(self):
        orch = PipelineOrchestrator(_EvolveFallbackGen(), MockVerifier(succeed=True), max_retries=2)
        seed = {"instruction": "task", "thought": _CITING_THOUGHT, "response": "r", "topic": "Logic"}
        result = asyncio.run(orch.evolve_and_verify(seed))
        self.assertTrue(result["verification"]["success"])
        self.assertEqual(result["attempts"], 1)                       # admitted on the evolution
        self.assertNotIn("provenance", result["sample"])
        self.assertEqual(orch._base_fallback_count, 0)


if __name__ == '__main__':
    unittest.main()
