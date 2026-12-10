import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import main as eng_main


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


class _CaptureOrchestrator:
    seen_batches = []
    seen_descriptor = None

    def __init__(self, *args, **kwargs):
        type(self).seen_descriptor = kwargs.get("judge_descriptor")

    async def run_pipeline(self, topics):
        self.seen_batches.append(list(topics))
        return [
            {
                "sample": {
                    "topic": topic,
                    "instruction": "i",
                    "thought": "By modus ponens under FOL, Q follows.",
                    "response": "r",
                },
                "verification": {"success": True, "errors": []},
                "attempts": 1,
            }
            for topic in topics
        ]

    def format_tier_telemetry(self):
        return "Tri-phase telemetry: test"


class TestMainTargetPerTopic(unittest.TestCase):
    def test_target_per_topic_selects_uncovered_english_topic(self):
        with tempfile.TemporaryDirectory() as d:
            covered = "Covered: Topic"
            missing = "Missing: Topic"
            with open(os.path.join(d, "existing.json"), "w") as f:
                json.dump([{"sample": {"topic": covered}}], f)
            out = os.path.join(d, "dataset.json")
            descriptor_path = os.path.join(d, "descriptor.json")
            with open(descriptor_path, "w", encoding="utf-8") as f:
                json.dump({"fixture": "reviewed-descriptor"}, f)
            argv = [
                "main.py", "--target", "1", "--concurrency", "1",
                "--api-key", "x", "--output", out, "--target-per-topic", "1",
                "--judge-descriptor", descriptor_path,
            ]
            _CaptureOrchestrator.seen_batches = []

            # Single-endpoint dev/smoke run -> opt into the self-grading fail-closed guard (codex HIGH).
            with mock.patch.dict(os.environ, {
                "ENGLISH_ALLOW_SELF_GRADING": "1",
                "ENGLISH_BASE_URL": "http://judge.test",
            }), \
                    mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(eng_main, "TeacherModel", _Dummy), \
                    mock.patch.object(eng_main, "VerificationEngine", _Dummy), \
                    mock.patch.object(eng_main, "PipelineOrchestrator", _CaptureOrchestrator), \
                    mock.patch.object(eng_main, "get_all_topics", lambda: [covered, missing]), \
                    mock.patch("src.generation.retrieval.RetrievalEngine", _Dummy):
                asyncio.run(eng_main.main())

        self.assertEqual(_CaptureOrchestrator.seen_batches, [[missing]])
        self.assertEqual(_CaptureOrchestrator.seen_descriptor,
                         {"fixture": "reviewed-descriptor"})


if __name__ == "__main__":
    unittest.main()
