"""Self-correction preference pairs must flatten a non-string <thought> the same way the
converter does -- an f-string would otherwise bake a Python dict/list repr (e.g. "{'premise':
...}") into the DPO/ORPO training target.

Regression for the audit finding at orchestrator.py _process_topic.
"""
import asyncio
import json
import os
import tempfile
import pytest

from src.generation.orchestrator import PipelineOrchestrator


class _FakeGen:
    """First attempt fails verification; the retry succeeds with a DICT thought."""

    def __init__(self):
        self.calls = 0

    async def generate_sample(self, topic, error_log=None, previous_response=None,
                              agent_context="", return_all=False):
        self.calls += 1
        if self.calls == 1:
            sample = {"instruction": topic, "response": "wrong", "thought": "first try"}
        else:
            sample = {
                "instruction": topic,
                "response": "Therefore Socrates is mortal.",
                "thought": {
                    "premise": "All humans are mortal and Socrates is human",
                    "inference": "therefore Socrates is mortal by modus ponens",
                },
            }
        return [sample] if return_all else sample


class _FakeVer:
    def __init__(self):
        self.calls = 0

    async def verify_english_response(self, instruction, response, thought="", check=None):
        # Verdict keys on CONTENT (the corrected response), not the call count. The orchestrator now
        # runs the cheap syntactic verify_thought gate BEFORE this expensive judge and short-circuits
        # on a gate failure (THOUGHTORDER), so the first attempt's "first try" thought never reaches
        # the judge -- a call-count verdict (`self.calls > 1`) would then mis-fire. Real judges grade
        # the response, so this mirrors production and keeps the accept/reject outcome unchanged.
        self.calls += 1
        return {"success": response != "wrong", "errors": ["inconsistent"]}


def test_preference_pair_flattens_dict_thought():
    with tempfile.TemporaryDirectory() as d:
        orch = PipelineOrchestrator(_FakeGen(), _FakeVer(), enforce_citations=False)
        orch.preference_log = os.path.join(d, "preference_pairs.jsonl")

        result = asyncio.run(orch._process_topic("Socrates syllogism"))
        assert result["attempts"] == 2                      # failed once, then corrected

        with open(orch.preference_log) as f:
            pair = json.loads(f.readline())

        # the dict thought is flattened to "key: value" text, NOT a Python repr
        assert "premise: All humans are mortal" in pair["chosen"]
        assert "{" not in pair["chosen"] and "'premise'" not in pair["chosen"]
        assert "<think>" in pair["chosen"] and "</think>" in pair["chosen"]
        assert pair["rejected"].startswith("<think>first try</think>")


@pytest.mark.parametrize("error,harvest", [
    ("logic oracle unavailable for a _check sample (fail-closed).", False),
    ("Judge result contract (semantic): passed must be boolean", False),
    ("Oracle result contract: record verdict must be boolean.", False),
    ("malformed _check or oracle error: RuntimeError: source changed", False),
    ("malformed _check (fail-closed): present _check must be a JSON object", False),
    ("missing or malformed _check sample binding/contract: ValueError: invalid locator", False),
    ("Authenticated semantic-judge receipt missing (fail-closed)", False),
    ("Authenticated thought-judge receipt missing (fail-closed)", False),
    ("Adversarial Rejection: Authenticated adversarial-judge receipt missing (fail-closed)", False),
    ("logic oracle disagrees with the stated answer (fail-closed).", True),
    ("The conclusion contradicts the stated premises.", True),
])
@pytest.mark.parametrize("identical", [False, True])
@pytest.mark.parametrize("failure_kind", [None, "infrastructure_error", "infrastructure_timeout"])
def test_unavailable_authority_is_not_a_negative_preference(error, harvest, identical, failure_kind, tmp_path):
    class Generator:
        calls = 0

        async def generate_sample(self, topic, **kwargs):
            self.calls += 1
            response = "Socrates is mortal." if identical or self.calls > 1 else "Socrates is immortal."
            return [{"instruction": topic, "response": response,
                     "thought": "All humans are mortal and Socrates is human; therefore Socrates is mortal by modus ponens."}]

    class Verifier:
        calls = 0

        async def verify_english_response(self, *args, **kwargs):
            self.calls += 1
            return {"success": self.calls > 1, "errors": [error] if self.calls == 1 else [],
                    "failure_kind": failure_kind if self.calls == 1 else None}

    orch = PipelineOrchestrator(Generator(), Verifier(), enforce_citations=False)
    orch.preference_log = str(tmp_path / "preferences.jsonl")
    result = asyncio.run(orch._process_topic("Apply the premises."))
    assert result["verification"]["success"] is True
    assert result["attempts"] == 2
    assert os.path.exists(orch.preference_log) is (harvest and not identical and failure_kind is None)


@pytest.mark.parametrize("sidecar", [None, False, 3, "invalid", []])
def test_malformed_sidecar_never_creates_negative_preference(tmp_path, sidecar):
    class Generator:
        calls = 0

        async def generate_sample(self, topic, **kwargs):
            self.calls += 1
            row = {"instruction": topic,
                   "thought": "All humans are mortal and Socrates is human; therefore Socrates is mortal by modus ponens.",
                   "response": "Socrates is mortal." if self.calls == 1 else "Therefore Socrates is mortal."}
            if self.calls == 1:
                row["_check"] = sidecar
            return [row]

    class Verifier:
        calls = 0

        async def verify_english_response(self, *args, **kwargs):
            self.calls += 1
            return {"success": True, "errors": []}

    verifier = Verifier()
    orch = PipelineOrchestrator(Generator(), verifier, enforce_citations=False)
    orch.preference_log = str(tmp_path / "preferences.jsonl")
    result = asyncio.run(orch._process_topic("Apply the premises."))
    assert result["verification"]["success"] is True
    assert result["attempts"] == 2
    assert verifier.calls == 1
    assert not os.path.exists(orch.preference_log)
