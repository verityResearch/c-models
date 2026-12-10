"""Entry-point publication and yield reports require an actual boolean pass."""
import asyncio
import json
import sys

import pytest

import main
import evolve_dataset
from src.generation.orchestrator import PipelineOrchestrator


@pytest.mark.parametrize("success", ["false", 1, [True], {"passed": True}, False, None, True])
@pytest.mark.parametrize("entry", [main, evolve_dataset])
@pytest.mark.parametrize("signed", [False, True])
def test_publication_requires_boolean_success(tmp_path, monkeypatch, success, entry, signed):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("ENGLISH_BASE_URL", "http://judge.test")
    monkeypatch.setenv("ENGLISH_ALLOW_SELF_GRADING", "1")
    monkeypatch.delenv("ENGLISH_JUDGE_DESCRIPTOR", raising=False)
    monkeypatch.setattr(entry, "TeacherModel", lambda *a, **kw: object())
    verifier_options = []
    def verifier(*args, **kwargs):
        verifier_options.append(kwargs)
        return object()
    monkeypatch.setattr(entry, "VerificationEngine", verifier)
    monkeypatch.setattr(entry, "load_judge_descriptor", lambda *_: {} if signed else None)
    writes = []
    monkeypatch.setattr(entry, "write_verified_dataset_atomic", lambda *args, **kw: writes.append(args))
    class Producer:
        calls = 0
        def __init__(self, *args, **kwargs):
            pass
        def row(self):
            type(self).calls += 1
            return {"sample": {"topic": "Logic", "instruction": "Derive Q from P and P implies Q.",
                               "thought": "P and the implication jointly entail Q by modus ponens.",
                               "response": "Q follows."},
                    "verification": {"success": success, "errors": []}, "attempts": 1}
        async def run_pipeline(self, topics):
            return [self.row()]
        async def evolve_and_verify(self, sample):
            return self.row()
        def log_yield(self, *args, **kwargs):
            pass
    monkeypatch.setattr(entry, "PipelineOrchestrator", Producer)
    if entry is main:
        monkeypatch.setattr(sys, "argv", ["main.py", "--target", "1", "--api-key", "fixture",
                                          "--output", str(tmp_path / "output.json")])
        monkeypatch.setattr(main, "get_all_topics", lambda: ["Logic"])
        monkeypatch.setattr("src.generation.retrieval.RetrievalEngine", lambda *a, **kw: object())
    else:
        source = tmp_path / "english_meaning_pipeline/data/verified/dataset.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps([{"sample": {"topic": "Logic", "instruction": "Base premise.",
                                                  "thought": "Base derivation.", "response": "Base answer."}}]))
    if success is True:
        asyncio.run(entry.main())
        assert writes
    else:
        with pytest.raises(SystemExit) as exc:
            asyncio.run(entry.main())
        assert exc.value.code == 1
        assert all(not args[1] for args in writes)
    assert Producer.calls > 0
    assert verifier_options[0].get("judge_temperature", 0.2) == (0.0 if signed else 0.2)


@pytest.mark.parametrize("success", ["false", 1, [True], {"passed": True}, False, None, True])
def test_yield_requires_boolean_success(success, capsys):
    orchestrator = PipelineOrchestrator(object(), object(), enforce_citations=False)
    orchestrator.log_yield([{"verification": {"success": success}, "attempts": 1}])
    assert f"Successful Samples: {int(success is True)}" in capsys.readouterr().out
