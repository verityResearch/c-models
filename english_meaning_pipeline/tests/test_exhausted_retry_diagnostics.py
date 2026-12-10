"""Exhaustion must not erase the distinction between rejection and missing evidence."""
import asyncio
import copy

import pytest

from src.generation.orchestrator import PipelineOrchestrator


@pytest.mark.parametrize("evolve", [False, True])
@pytest.mark.parametrize("kind", [None, "infrastructure_error", "infrastructure_timeout"])
def test_exhaustion_retains_final_failure_without_receipt_rebinding(evolve, kind):
    row = {"topic": "Logic", "instruction": "Derive Q.", "response": "Q follows.",
           "thought": "P and the implication P implies Q establish Q by modus ponens."}
    class Generator:
        async def generate_sample(self, *args, **kwargs):
            return [dict(row)]
        async def scale_complexity(self, *args, **kwargs):
            return [dict(row)]
    final = {"success": False, "errors": ["final diagnostic"],
             "failure_kind": kind, "judge_receipt": {"bound": "original candidate"}}
    original = copy.deepcopy(final)
    class Verifier:
        calls = 0
        async def verify_english_response(self, *args, **kwargs):
            self.calls += 1
            return ({"success": False, "errors": ["earlier diagnostic"],
                     "failure_kind": "earlier_kind"} if self.calls == 1 else final)
    verifier = Verifier()
    orch = PipelineOrchestrator(Generator(), verifier, max_retries=1, enforce_citations=False)
    result = asyncio.run(orch.evolve_and_verify(row) if evolve else orch._process_topic("Logic"))
    assert result["verification"]["success"] is False
    assert result["verification"].get("failure_kind") == kind
    assert "final diagnostic" in result["verification"]["errors"]
    assert "earlier diagnostic" not in result["verification"]["errors"]
    assert "judge_receipt" not in result["verification"]
    assert result["attempts"] == verifier.calls == 2
    assert final == original


@pytest.mark.parametrize("evolve", [False, True])
@pytest.mark.parametrize("retries", [0, 2, 5])
def test_sync_rejection_counts_only_performed_attempts(evolve, retries):
    row = {"topic": "Logic", "instruction": "Derive Q.", "response": "Q follows.",
           "thought": "P and the implication P implies Q establish Q by modus ponens."}
    class Generator:
        calls = 0
        def generate_sample(self, *args, **kwargs):
            self.calls += 1
            return dict(row)
        def scale_complexity(self, *args, **kwargs):
            return self.generate_sample()
    class Verifier:
        calls = 0
        async def verify_english_response(self, *args, **kwargs):
            self.calls += 1
            return {"success": False, "errors": ["diagnostic"],
                    "failure_kind": "infrastructure_error"}
    generator, verifier = Generator(), Verifier()
    orch = PipelineOrchestrator(generator, verifier, max_retries=retries,
                                enforce_citations=False)
    result = asyncio.run(orch.evolve_and_verify(row) if evolve else orch._process_topic("Logic"))
    assert result["attempts"] == generator.calls == verifier.calls == 1
    assert result["verification"]["success"] is False
    assert result["verification"]["failure_kind"] == "infrastructure_error"
    assert result["verification"]["errors"][-1].endswith("after 1 attempts.")
