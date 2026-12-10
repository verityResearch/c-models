import asyncio
import os
import sys
import tempfile
import unittest
from unittest import mock

import main as strict_main
from verified_dataset_io import load_verified_dataset


class TestMainApiKey(unittest.TestCase):
    def test_missing_api_key_exits_nonzero(self):
        argv = ["main.py", "--target", "1"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {}, clear=True), \
                self.assertRaises(SystemExit) as ctx:
            asyncio.run(strict_main.main())

        self.assertEqual(ctx.exception.code, 1)

    def test_teacher_profile_arg_forwards_to_teacher_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = [
                "main.py",
                "--target", "0",
                "--no-retrieval",
                "--output", output,
                "--generator-base-url", "http://teacher.example/v1",
                "--teacher-profile", "standard",
            ]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                    mock.patch.object(strict_main, "TeacherModel",
                                      return_value=object()) as teacher_cls, \
                    mock.patch.object(strict_main, "VerificationEngine",
                                      return_value=object()), \
                    mock.patch.object(strict_main, "PipelineOrchestrator",
                                      return_value=mock.Mock(
                                          format_tier_telemetry=mock.Mock(
                                              return_value=None))), \
                    mock.patch("src.verification.triage.FailureQueue",
                               return_value=object()):
                asyncio.run(strict_main.main())

        self.assertEqual(
            teacher_cls.call_args.kwargs["teacher_profile"],
            "standard",
        )

    def test_terminal_batch_persists_every_verified_sibling(self):
        def sample(index):
            return {
                "quadruplet": {
                    "topic": "topic",
                    "instruction": f"task {index}",
                    "reasoning": "Per ISO C11, returning an int is defined.",
                    "code": f"int f{index}(void){{return {index};}}",
                    "testbench": (
                        f"int f{index}(void); int main(void)"
                        f"{{return f{index}()=={index}?0:1;}}"),
                },
                "verification": {"success": True, "errors": []},
            }

        class TerminalBatchOrchestrator:
            def __init__(self):
                self.avoid_examples_by_topic = {}

            async def run_pipeline(self, _topics):
                # The requested target is one, but one paid teacher call has
                # already produced two independently admitted siblings.
                return [sample(1), sample(2)]

            def format_tier_telemetry(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "dataset.json")
            argv = [
                "main.py",
                "--target", "1",
                "--concurrency", "1",
                "--samples-per-call", "2",
                "--no-retrieval",
                "--output", output,
            ]
            orchestrator = TerminalBatchOrchestrator()
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                    mock.patch.object(strict_main, "TeacherModel", return_value=object()), \
                    mock.patch.object(strict_main, "VerificationEngine", return_value=object()), \
                    mock.patch.object(strict_main, "PipelineOrchestrator",
                                      return_value=orchestrator), \
                    mock.patch.object(strict_main, "get_all_topics", return_value=["topic"]), \
                    mock.patch("src.verification.triage.FailureQueue", return_value=object()):
                asyncio.run(strict_main.main())

            persisted = load_verified_dataset(output)

        self.assertEqual([row["quadruplet"]["instruction"] for row in persisted],
                         ["task 1", "task 2"])


if __name__ == "__main__":
    unittest.main()
