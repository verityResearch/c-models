"""Regression: main.py's generation loop must not spin forever on persistent zero yield.

A persistently-rejecting validator tier or a degraded prompt API makes every batch yield 0 verified
samples; without a guard the `while len(verified) < target` loop never terminates, burning API quota
with no operator signal. The loop now aborts with a non-zero exit after a run of zero-yield batches.

Run from inside english_meaning_pipeline:
    cd english_meaning_pipeline && PYTHONPATH=. python -m pytest tests/test_main_loop.py -q
"""
import asyncio
import os
import sys
import tempfile
import unittest
from unittest import mock

import main as eng_main


class _ZeroYieldOrchestrator:
    """Stand-in orchestrator whose every batch verifies nothing."""

    def __init__(self, *args, **kwargs):
        pass

    async def run_pipeline(self, topics):
        return [{"sample": {"topic": t},
                 "verification": {"success": False, "errors": ["rejected"]},
                 "attempts": 1} for t in topics]


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


class TestMainZeroYieldCap(unittest.TestCase):
    def test_missing_api_key_exits_nonzero(self):
        argv = ["main.py", "--target", "1"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {}, clear=True), \
                self.assertRaises(SystemExit) as ctx:
            asyncio.run(eng_main.main())

        self.assertEqual(ctx.exception.code, 1)

    def test_persistent_zero_yield_aborts_with_nonzero_exit(self):
        out = os.path.join(tempfile.mkdtemp(), "dataset.json")
        argv = ["main.py", "--target", "10", "--concurrency", "2",
                "--api-key", "x", "--output", out]
        # Single-endpoint dev/smoke run (all URLs collapse to the default base) -> opt into the
        # self-grading fail-closed guard (codex HIGH) the same way a real dev/smoke run would.
        with mock.patch.dict(os.environ, {"ENGLISH_ALLOW_SELF_GRADING": "1"}), \
                mock.patch.object(sys, "argv", argv), \
                mock.patch.object(eng_main, "TeacherModel", _Dummy), \
                mock.patch.object(eng_main, "VerificationEngine", _Dummy), \
                mock.patch.object(eng_main, "PipelineOrchestrator", _ZeroYieldOrchestrator), \
                mock.patch.object(eng_main, "get_all_topics", lambda: ["t1", "t2"]), \
                mock.patch("src.generation.retrieval.RetrievalEngine", _Dummy):
            with self.assertRaises(SystemExit) as ctx:
                asyncio.run(eng_main.main())
        self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
