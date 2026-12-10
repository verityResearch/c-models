"""Producer transaction boundaries; cryptographic roundtrips live in gem tests."""
import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from main import load_judge_descriptor
from src.generation import converter
from src.generation.orchestrator import PipelineOrchestrator


def _candidate():
    return {"instruction": "Given P and P implies Q, derive Q.",
            "thought": "The premise P and the implication establish Q by modus ponens.",
            "response": "Q follows.", "topic": "Inference", "difficulty": 2}


def _pipeline(monkeypatch, judge, hold=None):
    @contextmanager
    def normal_hold():
        yield object()

    authority = SimpleNamespace(
        validate_judge_descriptor=lambda *_args, **_kwargs: None,
        hold_judge_source_authority=hold or normal_hold,
        judge_training_sample=judge)
    monkeypatch.setattr(converter, "_load_training_authority", lambda: authority)
    verifier = SimpleNamespace(base_url="https://semantic.example",
                               thought_judge_url="https://thought.example",
                               judge_temperature=0.0)
    return PipelineOrchestrator(object(), verifier, judge_descriptor={})


def test_source_context_exit_failure_does_not_commit_nonces(monkeypatch):
    exits = 0

    @contextmanager
    def hold():
        nonlocal exits
        yield object()
        exits += 1
        if exits > 1:  # Constructor validation succeeds; judging exit fails.
            raise ValueError("source changed")

    async def judge(_verifier, **kwargs):
        kwargs["used_nonces"].add("pending")
        return {"verification": {"success": True}, "semantic_authority": {}}

    pipeline = _pipeline(monkeypatch, judge, hold)
    with pytest.raises(ValueError, match="source changed"):
        asyncio.run(pipeline._verify_candidate(_candidate(), None))
    assert pipeline._authority_nonces == set()


@pytest.mark.parametrize("same_nonce", [True, False])
def test_concurrent_candidates_merge_nonces_without_replay(monkeypatch, same_nonce):
    async def run():
        arrivals = 0
        both_started = asyncio.Event()

        async def judge(_verifier, **kwargs):
            nonlocal arrivals
            arrivals += 1
            nonce = "shared" if same_nonce else str(arrivals)
            if arrivals == 2:
                both_started.set()
            await both_started.wait()
            kwargs["used_nonces"].add(nonce)
            return {"verification": {"success": True}, "semantic_authority": {}}

        pipeline = _pipeline(monkeypatch, judge)
        results = await asyncio.gather(
            pipeline._verify_candidate(_candidate(), None),
            pipeline._verify_candidate(_candidate(), None), return_exceptions=True)
        errors = [item for item in results if isinstance(item, Exception)]
        assert len(errors) == int(same_nonce)
        if errors:
            assert "replayed concurrently" in str(errors[0])
        assert len(pipeline._authority_nonces) == (1 if same_nonce else 2)

    asyncio.run(run())

def test_signed_candidate_snapshot_keeps_metadata_and_structured_thought(monkeypatch):
    candidate = _candidate()
    candidate["thought"] = {"derivation": candidate["thought"]}
    original = _candidate()
    original["thought"] = dict(candidate["thought"])

    async def judge(_verifier, **kwargs):
        assert kwargs["thought"] == "derivation: " + _candidate()["thought"]
        candidate["response"] = "mutated during transport"
        candidate["difficulty"] = 99
        candidate["thought"]["derivation"] = "mutated"
        return {"verification": {"success": True}, "semantic_authority": {"held": True}}

    class Generator:
        async def generate_sample(self, *_args, **_kwargs):
            return [candidate]

    pipeline = _pipeline(monkeypatch, judge)
    pipeline.generator = Generator()
    result = asyncio.run(pipeline._process_topic("Inference"))
    assert result["sample"] == original
    assert result["semantic_authority"] == {"held": True}


def test_deterministic_sidecar_does_not_enter_semantic_authority(monkeypatch):
    async def judge(*_args, **_kwargs):
        pytest.fail("deterministic candidate entered semantic judging")

    check = {"kind": "fixture"}

    async def verify(*_args, **kwargs):
        assert kwargs["check"] is check
        return {"success": True}

    pipeline = _pipeline(monkeypatch, judge)
    pipeline.verifier.verify_english_response = verify
    verdict, evidence = asyncio.run(pipeline._verify_candidate(_candidate(), check))
    assert verdict["success"] is True
    assert evidence == {}


@pytest.mark.parametrize("text", ["null", "[]", '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'])
def test_descriptor_loader_rejects_ambiguous_or_nonobject_json(tmp_path, text):
    path = tmp_path / "descriptor.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_judge_descriptor(path)


def test_descriptor_loader_preserves_object_and_requires_explicit_path(tmp_path):
    assert load_judge_descriptor(None) is None
    path = tmp_path / "descriptor.json"
    path.write_text('{"schema_version":1,"fixture":true}')
    assert load_judge_descriptor(path) == {"schema_version": 1, "fixture": True}
    with pytest.raises(FileNotFoundError):
        load_judge_descriptor(tmp_path / "absent.json")


@pytest.mark.parametrize("temperature", [None, 0.2, 0.0])
def test_signed_producer_temperature_checked_before_calls(monkeypatch, temperature):
    from src.verification.engine import VerificationEngine
    @contextmanager
    def hold():
        yield object()
    authority = SimpleNamespace(hold_judge_source_authority=hold,
                                validate_judge_descriptor=lambda *a, **kw: None)
    monkeypatch.setattr(converter, "_load_training_authority", lambda: authority)
    kwargs = {} if temperature is None else {"judge_temperature": temperature}
    verifier = VerificationEngine(api_key="fixture", base_url="https://semantic.example",
                                  thought_judge_url="https://thought.example",
                                  generator_url="https://teacher.example", **kwargs)
    if temperature == 0.0:
        PipelineOrchestrator(object(), verifier, judge_descriptor={})
    else:
        with pytest.raises(ValueError, match="temperature"):
            PipelineOrchestrator(object(), verifier, judge_descriptor={})
    # The unsigned path retains its historical configurable temperature.
    PipelineOrchestrator(object(), verifier)
