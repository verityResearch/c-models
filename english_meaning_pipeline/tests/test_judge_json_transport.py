"""Exercise wire decoding rather than pre-decoded mock verdict dictionaries."""
import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from src.verification.engine import VerificationEngine


@pytest.mark.parametrize("layer", ["semantic", "thought", "adversarial"])
@pytest.mark.parametrize("malformed", ["duplicate", "constant", "nested_duplicate"])
def test_ambiguous_wire_json_cannot_pass(layer, malformed):
    result = _judge_wire(layer, malformed)
    assert result["passed"] is False


@pytest.mark.parametrize("layer", ["semantic", "thought", "adversarial"])
def test_unambiguous_wire_json_preserves_positive_verdict(layer):
    assert _judge_wire(layer, "valid")["passed"] is True


@pytest.mark.parametrize("layer", ["semantic", "thought"])
@pytest.mark.parametrize("kind", ["missing", "null", "array", "uncertain"])
def test_missing_floor_verdict_is_unavailable_not_negative(layer, kind):
    from src.generation.orchestrator import PipelineOrchestrator
    result = _judge_wire(layer, kind)
    assert result["passed"] is False
    assert PipelineOrchestrator._is_transport_error("\n".join(result["errors"]))


@pytest.mark.parametrize("layer", ["semantic", "thought"])
def test_explicit_negative_floor_remains_negative_quality_evidence(layer):
    from src.generation.orchestrator import PipelineOrchestrator
    result = _judge_wire(layer, "negative")
    assert result["passed"] is False
    assert not PipelineOrchestrator._is_transport_error("\n".join(result["errors"]))


@pytest.mark.parametrize("layer", ["semantic", "thought"])
@pytest.mark.parametrize("errors", [None, False, 0, "", "contradiction", {}, [None], [1]])
def test_malformed_error_field_cannot_be_coerced_to_clean(layer, errors):
    from src.generation.orchestrator import PipelineOrchestrator
    result = _judge_wire(layer, "error_field", errors=errors)
    assert result["passed"] is False
    assert PipelineOrchestrator._is_transport_error("\n".join(result["errors"]))


def test_thought_tier_feedback_does_not_veto_valid_derivation():
    result = _judge_wire("thought", "tier_feedback")
    assert result["passed"] is True
    assert result["tier"] == "basic"
    assert result["errors"] == ["The cited rule is not used."]


def _judge_wire(layer, kind, *, errors=None):
    field = "derives" if layer == "thought" else "passed"
    fields = f'"{field}":true,"rule_used":true,"errors":[]'
    if kind == "error_field":
        fields = f'"{field}":true,"rule_used":true,"errors":{json.dumps(errors)}'
    elif kind == "tier_feedback":
        fields = '"derives":true,"rule_used":false,"errors":["The cited rule is not used."]'
    if kind == "missing":
        fields = '"rule_used":true,"errors":[]'
    elif kind in {"null", "array", "uncertain", "negative"}:
        value = {"null": None, "array": [], "uncertain": "uncertain", "negative": False}[kind]
        fields = f'"{field}":{json.dumps(value)},"rule_used":true,"errors":[]'
    if kind == "duplicate":
        fields = f'"{field}":false,' + fields
    elif kind == "constant":
        fields += ',"score":NaN'
    elif kind == "nested_duplicate":
        fields += ',"details":{"checked":false,"checked":true}'
    raw = '{"output":{' + fields + '}}'

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self, *, loads=json.loads):
            return loads(raw)

    session = MagicMock()
    session.__aenter__.return_value = session
    session.post.return_value = Response()
    verifier = VerificationEngine(api_key="fixture", base_url="http://judge.test")
    with patch("aiohttp.ClientSession", return_value=session):
        if layer == "semantic":
            return asyncio.run(verifier._llm_judge("Derive Q.", "Q."))
        if layer == "thought":
            return asyncio.run(verifier._judge_thought(
                "Derive Q.", "P and P implies Q yield Q by modus ponens.", "Q."))
        return asyncio.run(verifier.adv_judge.judge_adversarial("Derive Q.", "Q."))
