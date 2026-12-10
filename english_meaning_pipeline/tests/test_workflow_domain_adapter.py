"""Real engine/adapter contract; network verdicts and signatures are fixtures."""
import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.verification.engine import VerificationEngine


SPEC = importlib.util.spec_from_file_location(
    "workflow_domain_adapter", Path(__file__).resolve().parents[2]
    / "scripts" / "teacher_judge_domain.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


@pytest.fixture
def setup():
    engine = VerificationEngine("fixture-only", base_url="http://127.0.0.1:1")
    mocks = []
    for name in ("semantic", "thought", "adversarial"):
        mocks.append(AsyncMock(return_value={
            "passed": True, "errors": [], "tier": "basic",
            "authority_evidence": {"fixture_only": name}}))
    engine._llm_judge, engine._judge_thought = mocks[:2]
    engine.adv_judge.judge_adversarial = mocks[2]
    task = {"domain": "english", "instruction": "Given P and P implies Q, does Q follow?",
            "validator_sha256": "a" * 64}
    candidate = {"instruction": task["instruction"], "response": "Yes, Q follows.",
                 "evidence": "P is given. The conditional states that P implies Q. Thus Q follows."}
    context = object()

    def run():
        return asyncio.run(adapter.english_evidence(
            task, candidate, binding="b" * 64, verifier=engine,
            authority_context=context))

    return engine, mocks, task, candidate, context, run


def test_real_engine_preserves_public_evidence_and_authority(setup):
    engine, mocks, task, candidate, context, run = setup
    report = run()
    assert report["status"] == "pass"
    assert report["judge_acceptance_required"] is True
    assert report["binding"] == "b" * 64
    assert report["oracle_report"]["reasoning_tier"] == "basic"
    assert report["oracle_report"]["authority_evidence"] == {
        name: {"fixture_only": name} for name in ("semantic", "thought", "adversarial")}
    mocks[0].assert_awaited_once_with(task["instruction"], candidate["response"], authority_context=context)
    mocks[1].assert_awaited_once_with(task["instruction"], candidate["evidence"], candidate["response"], authority_context=context)
    mocks[2].assert_awaited_once_with(task["instruction"], candidate["response"], authority_context=context)


@pytest.mark.parametrize("index", range(3))
def test_malformed_network_verdict_is_unavailable_not_bad_sample(setup, index):
    _, mocks, _, _, _, run = setup
    mocks[index].return_value = {"passed": "true", "errors": []}
    assert run()["status"] == "unavailable"
    for mock in mocks[index + 1:]:
        mock.assert_not_awaited()


@pytest.mark.parametrize("index", range(3))
def test_real_negative_verdict_cannot_be_rescued(setup, index):
    _, mocks, _, _, _, run = setup
    mocks[index].return_value = {"passed": False, "errors": ["Fixture rejection"]}
    assert run()["status"] == "fail"
    for mock in mocks[index + 1:]:
        mock.assert_not_awaited()


def test_disabled_adversarial_review_rejected_before_calls(setup):
    engine, mocks, _, _, _, run = setup
    engine.adversarial_mode = False
    with pytest.raises(ValueError, match="Adversarial verifier"):
        run()
    for mock in mocks:
        mock.assert_not_awaited()


@pytest.mark.parametrize("index", range(3))
def test_missing_authority_payload_cannot_pass(setup, index):
    _, mocks, _, _, _, run = setup
    del mocks[index].return_value["authority_evidence"]
    with pytest.raises(ValueError, match="Missing English authority"):
        run()
