import os, sys, asyncio
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # english_meaning_pipeline/
from src.verification.adversarial import AdversarialJudge, coerce_bool


def test_coerce_bool_fails_closed():
    assert coerce_bool(True) is True
    assert coerce_bool(False) is False
    for t in ("true", "TRUE", "yes", "1", "pass", "passed", "valid"):
        assert coerce_bool(t) is True, t
    # the actual bug this guards: a string 'false' is truthy under a bare .get()
    for f in ("false", "no", "0", "", "nope", None, {}, [], object()):
        assert coerce_bool(f) is False, f
    assert coerce_bool(1) is True and coerce_bool(0) is False
    # numeric fail-open the old `value != 0` allowed: only an exact 1 is affirmative.
    # NaN is the sharpest case -- a judge returning NaN from a parse error must NOT read as PASS.
    for f in (2, -1, 0.5, float("nan"), float("inf")):
        assert coerce_bool(f) is False, f
    assert coerce_bool(1.0) is True


def test_judge_adversarial_fails_closed_on_empty_outputs():
    j = AdversarialJudge(api_key="k", base_url="http://judge.test")

    async def fake(_sys, _usr):
        return {}                       # simulate missing/garbled judge JSON

    j._call_llm = fake
    res = asyncio.run(j.judge_adversarial("inst", "resp"))
    assert res["passed"] is False       # no KeyError/TypeError; fails closed
    assert isinstance(res["high_judge_reasoning"], str)


@pytest.mark.parametrize("output", [None, [], {}, {"passed": None}, {"passed": []},
                                    {"passed": 2}, {"passed": "uncertain"}])
@pytest.mark.parametrize("with_authority", [False, True])
def test_missing_or_malformed_verdict_is_not_negative_quality_evidence(output, with_authority):
    from src.generation.orchestrator import PipelineOrchestrator
    judge = AdversarialJudge(api_key="k", base_url="http://judge.test")

    async def fake(*args, **kwargs):
        if with_authority:
            return {"output": output, "receipt_present": True,
                    "authority_evidence": {"fixture": "retained, not authenticated by this unit test"}}
        return output

    judge._call_llm = fake
    result = asyncio.run(judge.judge_adversarial(
        "inst", "resp", authority_context={} if with_authority else None))
    assert result["passed"] is False
    assert PipelineOrchestrator._is_transport_error(result["high_judge_reasoning"])
    if with_authority:
        assert result["authority_evidence"] == {"fixture": "retained, not authenticated by this unit test"}


@pytest.mark.parametrize("verdict", [False, 0, 0.0, "false", "no", "0", "fail", "failed", "invalid", "n"])
def test_explicit_negative_verdict_remains_quality_evidence(verdict):
    from src.generation.orchestrator import PipelineOrchestrator
    judge = AdversarialJudge(api_key="k", base_url="http://judge.test")

    async def fake(*args, **kwargs):
        return {"passed": verdict, "reasoning": "The conclusion contradicts a premise."}

    judge._call_llm = fake
    result = asyncio.run(judge.judge_adversarial("inst", "resp"))
    assert result["passed"] is False
    assert not PipelineOrchestrator._is_transport_error(result["high_judge_reasoning"])


def test_judge_adversarial_coerces_string_verdict():
    j = AdversarialJudge(api_key="k", base_url="http://judge.test")

    async def fake(_sys, _usr):
        return {"indictment": "x", "defense": "y", "passed": "false", "reasoning": "r"}

    j._call_llm = fake
    res = asyncio.run(j.judge_adversarial("inst", "resp"))
    assert res["passed"] is False       # string 'false' is NOT a pass
