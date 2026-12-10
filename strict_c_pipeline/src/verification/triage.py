import json
import logging
import os
import re
import threading
from typing import Dict, Any, List

class FailureClassifier:
    """Classifies verification failures into actionable categories."""
    
    @staticmethod
    def classify(verification_result: Dict[str, Any]) -> str:
        kind = verification_result.get("failure_kind")
        errors = verification_result.get("errors", [])
        error_text = " ".join(errors).lower()

        explicit = {
            "static_analysis": "static_analysis",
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
        if kind in explicit:
            return explicit[kind]
        
        if kind == "compilation":
            if "error: expected" in error_text or "error: expected identifier" in error_text or "undeclared" in error_text:
                return "compilation_syntax"
            return "compilation_type"

        if "heap-buffer-overflow" in error_text or "heap-use-after-free" in error_text:
            return "asan_heap"
            
        if "stack-buffer-overflow" in error_text:
            return "asan_stack"
            
        if "undefined behavior" in error_text or "signed integer overflow" in error_text:
            return "ubsan"
            
        if "reasoning" in error_text or "citation" in error_text:
            return "reasoning_gate"

        if kind == "testbench_rejection":
            if "signal" in error_text or "segv" in error_text or "abrt" in error_text:
                return "runtime_crash"
            return "runtime_wrong_output"
            

        if "contract violation" in error_text:
            return "contract_violation"

        return "uncategorized"

class FailureQueue:
    """Persistent queue for failed samples."""
    
    def __init__(self, queue_path: str = "strict_c_pipeline/data/failed/triage_queue.jsonl"):
        self.queue_path = queue_path
        self._lock = threading.Lock()
        dirname = os.path.dirname(self.queue_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
    def enqueue(self, category: str, topic: str, instruction: str, code: str, testbench: str, errors: List[str], reasoning: str):
        entry = {
            "category": category,
            "topic": topic,
            "instruction": instruction,
            "code": code,
            "testbench": testbench,
            "errors": errors,
            "reasoning": reasoning
        }
        with self._lock:
            with open(self.queue_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
            
    def drain(self) -> List[Dict[str, Any]]:
        """Atomically claim all queued entries and clear the queue.

        Only the CLAIM -- renaming the shared queue file onto a UNIQUE-per-drain processing file --
        needs mutual exclusion, and the rename is itself atomic. Read+delete then operate on THIS
        drain's own unique file, so two concurrent drains never collide on a shared `.processing`
        name or clobber each other's claimed entries. The unique name (pid + random suffix) also
        makes it correct ACROSS PROCESSES, where the in-process ``threading.Lock`` does not reach
        (the loser of the rename race gets FileNotFoundError -> [], never a half-read clobber).
        Previously a fixed ``queue_path + ".processing"`` was read/removed OUTSIDE the lock, so
        overlapping drains overwrote one inode and dropped entries / hit the wrong file (audit M5)."""
        processing_path = "%s.processing.%d.%s" % (self.queue_path, os.getpid(), os.urandom(6).hex())
        with self._lock:
            if not os.path.exists(self.queue_path):
                return []
            try:
                os.rename(self.queue_path, processing_path)
            except FileNotFoundError:
                return []

        # Tolerant + self-cleaning: a single corrupt line (e.g. an interleaved partial record from a
        # concurrent cross-process ``open(...,'a')`` write exceeding PIPE_BUF, where the in-process
        # ``threading.Lock`` does not reach) must NOT abort the whole claimed batch. Skip the bad line,
        # keep every valid entry, and ALWAYS remove the claimed ``.processing`` file in a finally so a
        # parse error can neither orphan that file nor drop the good entries alongside it.
        entries = []
        try:
            with open(processing_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logging.warning("FailureQueue.drain: skipping malformed line: %s", e)
        finally:
            try:
                os.remove(processing_path)
            except FileNotFoundError:
                pass
        return entries
