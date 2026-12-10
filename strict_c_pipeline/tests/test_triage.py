import unittest
import os
import json
from src.verification.triage import FailureClassifier, FailureQueue

class TestFailureClassifier(unittest.TestCase):
    def test_classify_compilation_syntax(self):
        result = {"failure_kind": "compilation", "errors": ["error: expected ';' before '}'"]}
        self.assertEqual(FailureClassifier.classify(result), "compilation_syntax")

    def test_classify_asan_heap(self):
        result = {"failure_kind": "testbench_rejection", "errors": ["ERROR: AddressSanitizer: heap-buffer-overflow on address 0x123"]}
        self.assertEqual(FailureClassifier.classify(result), "asan_heap")

    def test_classify_ubsan(self):
        result = {"failure_kind": "testbench_rejection", "errors": ["runtime error: signed integer overflow"]}
        self.assertEqual(FailureClassifier.classify(result), "ubsan")

    def test_classify_reasoning(self):
        result = {"failure_kind": "testbench_rejection", "errors": ["reasoning trace lacks a standard citation"]}
        self.assertEqual(FailureClassifier.classify(result), "reasoning_gate")

    def test_explicit_validator_failure_kinds_are_actionable(self):
        cases = {
            "reasoning_rejected": "reasoning_gate",
            "testbench_inadequate": "testbench_inadequate",
            "testbench_tampering": "testbench_tampering",
            "testbench_incomplete": "testbench_incomplete",
            "spec_overclaim_overflow": "spec_overclaim_overflow",
            "spec_overflow_narrowing_quarantined": "spec_overflow_narrowing_quarantined",
            "contract_violation": "contract_violation",
            "no_candidate": "generation_no_candidate",
            "infrastructure_timeout": "timeout",
            "infrastructure_error": "infrastructure_error",
        }
        for kind, expected in cases.items():
            with self.subTest(kind=kind):
                result = {"failure_kind": kind, "errors": ["signed integer overflow"]}
                self.assertEqual(FailureClassifier.classify(result), expected)

    def test_spec_overflow_kind_wins_over_ubsan_text(self):
        result = {
            "failure_kind": "spec_overclaim_overflow",
            "errors": ["runtime error: signed integer overflow"],
        }
        self.assertEqual(
            FailureClassifier.classify(result),
            "spec_overclaim_overflow",
        )

class TestFailureQueue(unittest.TestCase):
    def setUp(self):
        self.queue_path = "test_queue.jsonl"
        self.queue = FailureQueue(queue_path=self.queue_path)
        if os.path.exists(self.queue_path):
            os.remove(self.queue_path)

    def tearDown(self):
        if os.path.exists(self.queue_path):
            os.remove(self.queue_path)
        if os.path.exists(self.queue_path + ".processing"):
            os.remove(self.queue_path + ".processing")

    def test_enqueue_and_drain(self):
        self.queue.enqueue("ubsan", "Topic 1", "instruction 1", "code 1", "testbench 1", ["error 1"], "reasoning 1")
        self.queue.enqueue("asan_heap", "Topic 2", "instruction 2", "code 2", "testbench 2", ["error 2"], "reasoning 2")

        self.assertTrue(os.path.exists(self.queue_path))
        
        entries = self.queue.drain()
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["category"], "ubsan")
        self.assertEqual(entries[1]["topic"], "Topic 2")
        
        # After drain, the file should be gone
        self.assertFalse(os.path.exists(self.queue_path))
        self.assertFalse(os.path.exists(self.queue_path + ".processing"))
        
        # Draining again should return empty
        entries_again = self.queue.drain()
        self.assertEqual(len(entries_again), 0)

    def test_drain_skips_malformed_line_and_removes_processing_file(self):
        # A single corrupt line (e.g. an interleaved partial record from a concurrent cross-process
        # append exceeding PIPE_BUF) must NOT abort the whole claimed batch: drain() skips the bad
        # line, keeps every valid entry, and always removes the claimed .processing file.
        self.queue.enqueue("ubsan", "Good 1", "i1", "c1", "tb1", ["e1"], "r1")
        with open(self.queue_path, "a") as f:
            f.write('{"category": "broken", "topic": "trunc"\n')  # malformed: unterminated JSON
        self.queue.enqueue("asan_heap", "Good 2", "i2", "c2", "tb2", ["e2"], "r2")

        entries = self.queue.drain()

        topics = [e["topic"] for e in entries]
        self.assertEqual(topics, ["Good 1", "Good 2"])  # corrupt line dropped, valid ones survive
        self.assertFalse(os.path.exists(self.queue_path))
        # No stray .processing.* file is orphaned by the parse error.
        leftovers = [
            name for name in os.listdir(os.path.dirname(self.queue_path) or ".")
            if name.startswith(os.path.basename(self.queue_path) + ".processing")
        ]
        self.assertEqual(leftovers, [])

    def test_drain_uses_unique_processing_path_no_collision(self):
        # M5 (antigravity audit): each drain must claim onto its OWN unique processing file, so two
        # overlapping drains can't clobber a shared fixed `.processing` inode. Spy on the rename
        # destinations across two drains and assert they are DISTINCT and not the old fixed name.
        from unittest import mock
        seen = []
        real_rename = os.rename

        def spy(src, dst):
            seen.append(dst)
            real_rename(src, dst)

        with mock.patch("src.verification.triage.os.rename", side_effect=spy):
            self.queue.enqueue("k", "t", "i1", "c", "tb", ["e"], "r")
            self.assertEqual(len(self.queue.drain()), 1)
            self.queue.enqueue("k", "t", "i2", "c", "tb", ["e"], "r")
            self.assertEqual(len(self.queue.drain()), 1)
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1], "two drains reused the same processing path (collision risk)")
        self.assertNotIn(self.queue_path + ".processing", seen, "drain used the old fixed .processing name")

if __name__ == "__main__":
    unittest.main()
