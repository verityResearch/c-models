import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest import mock


class _FakeQueue:
    def __init__(self):
        self.requeued = []

    def drain(self):
        return [{
            "category": "compilation",
            "topic": "addition",
            "instruction": "fix add",
            "code": "int add(int a,int b){return 0;}",
            "testbench": "int main(void){return 0;}",
            "errors": ["wrong answer"],
            "reasoning": "",
        }]

    def enqueue(self, **entry):
        self.requeued.append(entry)


class _FakeOrchestrator:
    def __init__(self, teacher, verifier):
        self.teacher = teacher
        self.verifier = verifier
        self.grounding_lookup = None

    async def _process_topic(self, **kwargs):
        return {"verification": {"success": False}}


import batch_correct


def _sample(instruction="fix add"):
    return {
        "instruction": instruction,
        "reasoning": "<citation>ISO C11</citation> <invariant>x</invariant>",
        "code": "int add(int a,int b){return a+b;}",
        "testbench": "int add(int,int); int main(void){return add(1,2)==3?0:1;}",
        "topic": "addition",
    }


class TestBatchCorrect(unittest.TestCase):
    def test_iterative_batch_correction_enables_distinct_output_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = ["batch_correct.py", "--min-batch", "1", "--output", output]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                 mock.patch.object(batch_correct, "FailureQueue", return_value=_FakeQueue()), \
                 mock.patch.object(batch_correct, "TeacherModel", return_value=object()), \
                 mock.patch.object(batch_correct, "PipelineOrchestrator", _FakeOrchestrator), \
                 mock.patch.object(batch_correct, "generate_correction_brief",
                                   mock.AsyncMock(return_value="brief")), \
                 mock.patch.object(batch_correct, "VerificationEngine",
                                   return_value=object()) as verifier_cls:
                asyncio.run(batch_correct.main())

        verifier_cls.assert_called_once_with(
            container_mode=True,
            require_distinct_outputs=True,
        )

    def test_interrupted_run_requeues_all_unprocessed_failures(self):
        # drain() removes EVERY queued failure up front, so a crash mid-loop must not lose them: the
        # finally block re-enqueues the deferred small batch AND any category not yet reached.
        class _MultiCatQueue:
            def __init__(self):
                self.requeued = []

            def drain(self):
                return [
                    {"category": "small_cat", "topic": "deferred",
                     "instruction": "i", "code": "c", "testbench": "tb",
                     "errors": ["e"], "reasoning": "r"},
                    {"category": "big_cat", "topic": "boom1",
                     "instruction": "i", "code": "c", "testbench": "tb",
                     "errors": ["e"], "reasoning": "r"},
                    {"category": "big_cat", "topic": "boom2",
                     "instruction": "i", "code": "c", "testbench": "tb",
                     "errors": ["e"], "reasoning": "r"},
                ]

            def enqueue(self, **entry):
                self.requeued.append(entry)

        class _RaisingOrchestrator(_FakeOrchestrator):
            async def _process_topic(self, **kwargs):
                raise RuntimeError("network died mid-correction")

        queue = _MultiCatQueue()
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = ["batch_correct.py", "--min-batch", "2", "--output", output]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                 mock.patch.object(batch_correct, "FailureQueue", return_value=queue), \
                 mock.patch.object(batch_correct, "TeacherModel", return_value=object()), \
                 mock.patch.object(batch_correct, "PipelineOrchestrator", _RaisingOrchestrator), \
                 mock.patch.object(batch_correct, "generate_correction_brief",
                                   mock.AsyncMock(return_value="brief")), \
                 mock.patch.object(batch_correct, "VerificationEngine",
                                   return_value=object()):
                with self.assertRaises(RuntimeError):
                    asyncio.run(batch_correct.main())

        requeued_topics = sorted(e["topic"] for e in queue.requeued)
        self.assertEqual(requeued_topics, ["boom1", "boom2", "deferred"])

    def test_bounded_retry_folds_error_and_succeeds_on_later_attempt(self):
        # FeedbackEval-style bounded iteration: a sample that fails the first correction is retried
        # with the LATEST gate error + failed code folded back, up to the cap. Fails once, then fixes.
        class _FlakyQueue(_FakeQueue):
            def drain(self):
                return [{
                    "category": "compilation",
                    "topic": "addition",
                    "instruction": "fix add",
                    "code": "int add(int a,int b){return 0;}",
                    "testbench": "int main(void){return 0;}",
                    "errors": ["initial error"],
                    "reasoning": "",
                }]

        class _RetryOrchestrator(_FakeOrchestrator):
            def __init__(self, teacher, verifier):
                super().__init__(teacher, verifier)
                self.calls = []

            async def _process_topic(self, **kwargs):
                self.calls.append(kwargs.get("original_quad"))
                if len(self.calls) < 2:
                    return {
                        "verification": {"success": False,
                                         "errors": ["fresh gate error round 1"]},
                        "quadruplet": {**_sample(), "code": "int add(int a,int b){return a-b;}"},
                    }
                return {"verification": {"success": True}, "quadruplet": _sample()}

        captured = {}

        def _make_orch(teacher, verifier):
            orch = _RetryOrchestrator(teacher, verifier)
            captured["orch"] = orch
            return orch

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = ["batch_correct.py", "--min-batch", "1", "--output", output,
                    "--max-correction-attempts", "3"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                 mock.patch.object(batch_correct, "FailureQueue", return_value=_FlakyQueue()), \
                 mock.patch.object(batch_correct, "TeacherModel", return_value=object()), \
                 mock.patch.object(batch_correct, "PipelineOrchestrator", _make_orch), \
                 mock.patch.object(batch_correct, "generate_correction_brief",
                                   mock.AsyncMock(return_value="brief")), \
                 mock.patch.object(batch_correct, "VerificationEngine",
                                   return_value=object()):
                asyncio.run(batch_correct.main())

            with open(output, "r") as f:
                saved = json.load(f)

        orch = captured["orch"]
        self.assertEqual(len(orch.calls), 2, "should retry once after the first failure")
        # Second attempt must carry the LATEST gate error + failed code, not the stale originals.
        second = orch.calls[1]
        self.assertEqual(second["errors"], ["fresh gate error round 1"])
        self.assertEqual(second["code"], "int add(int a,int b){return a-b;}")
        self.assertEqual(len(saved["samples"]), 1)

    def test_retry_capped_at_max_attempts_then_permanently_rejected(self):
        class _AlwaysFail(_FakeOrchestrator):
            def __init__(self, teacher, verifier):
                super().__init__(teacher, verifier)
                self.calls = 0

            async def _process_topic(self, **kwargs):
                self.calls += 1
                return {"verification": {"success": False, "errors": ["still broken"]}}

        captured = {}

        def _make_orch(teacher, verifier):
            orch = _AlwaysFail(teacher, verifier)
            captured["orch"] = orch
            return orch

        queue = _FakeQueue()
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = ["batch_correct.py", "--min-batch", "1", "--output", output,
                    "--max-correction-attempts", "2"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                 mock.patch.object(batch_correct, "FailureQueue", return_value=queue), \
                 mock.patch.object(batch_correct, "TeacherModel", return_value=object()), \
                 mock.patch.object(batch_correct, "PipelineOrchestrator", _make_orch), \
                 mock.patch.object(batch_correct, "generate_correction_brief",
                                   mock.AsyncMock(return_value="brief")), \
                 mock.patch.object(batch_correct, "VerificationEngine",
                                   return_value=object()):
                asyncio.run(batch_correct.main())

        self.assertEqual(captured["orch"].calls, 2, "must stop at the attempt cap")
        # Permanently rejected after the cap -- a fully-processed category is never re-queued.
        self.assertEqual(queue.requeued, [])

    def test_successful_correction_discards_existing_duplicate(self):
        class DuplicateOrchestrator(_FakeOrchestrator):
            async def _process_topic(self, **kwargs):
                return {
                    "verification": {"success": True},
                    "quadruplet": _sample(),
                }

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            with open(output, "w") as f:
                json.dump([_sample()], f)
            argv = ["batch_correct.py", "--min-batch", "1", "--output", output]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                 mock.patch.object(batch_correct, "FailureQueue", return_value=_FakeQueue()), \
                 mock.patch.object(batch_correct, "TeacherModel", return_value=object()), \
                 mock.patch.object(batch_correct, "PipelineOrchestrator", DuplicateOrchestrator), \
                 mock.patch.object(batch_correct, "generate_correction_brief",
                                   mock.AsyncMock(return_value="brief")), \
                 mock.patch.object(batch_correct, "VerificationEngine",
                                   return_value=object()):
                asyncio.run(batch_correct.main())

            with open(output, "r") as f:
                saved = json.load(f)

        # axis-C I-8 migration (33811e4): write_verified_samples now emits the v2 {schema_version, samples}
        # wrapper via the shared SSOT writer, not a bare array.
        self.assertEqual(saved, {"schema_version": 2, "samples": [_sample()]})


if __name__ == "__main__":
    unittest.main()
