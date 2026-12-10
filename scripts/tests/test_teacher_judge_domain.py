from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import AsyncMock
import asyncio

import pytest
from teacher_judge_domain import strict_c_evidence
from teacher_judge_domain import english_evidence


def english_fixture():
    task = {"domain": "english", "instruction": "Task", "validator_sha256": "a" * 64}
    candidate = {"instruction": "Task", "response": "Yes", "evidence": "Public explanation"}
    report = {"success": True, "errors": [], "reasoning_tier": "basic",
              "layers": dict.fromkeys(("grammar", "injection_check", "semantic_judge", "reasoning_judge", "adversarial_judge"), True),
              "authority_evidence": {name: {"fixture": True} for name in ("semantic", "thought", "adversarial")}}
    verifier = SimpleNamespace(adversarial_mode=True, verify_english_response=AsyncMock(return_value=report))
    return task, candidate, verifier, report


def test_full_english_evidence_preserves_basic_tier_and_public_text():
    task, candidate, verifier, report = english_fixture()
    context = object()
    result = asyncio.run(english_evidence(task, candidate, binding="c" * 64, verifier=verifier, authority_context=context))
    assert result["status"] == "pass"
    assert result["oracle_report"] is report
    assert result["judge_acceptance_required"]
    assert verifier.verify_english_response.call_args.kwargs == {
        "thought": candidate["evidence"], "authority_context": context}


@pytest.mark.parametrize("layer", ["grammar", "injection_check", "semantic_judge", "reasoning_judge", "adversarial_judge"])
def test_partial_english_pass_refused(layer):
    task, candidate, verifier, report = english_fixture()
    report["layers"][layer] = None
    with pytest.raises(ValueError, match="Incomplete"):
        asyncio.run(english_evidence(task, candidate, binding="c" * 64, verifier=verifier, authority_context=object()))


def test_english_infrastructure_failure_does_not_become_candidate_error():
    task, candidate, verifier, report = english_fixture()
    report.update(success=False, failure_kind="infrastructure_error", errors=["Unavailable"])
    report["layers"]["semantic_judge"] = False
    result = asyncio.run(english_evidence(task, candidate, binding="c" * 64, verifier=verifier, authority_context=object()))
    assert result["status"] == "unavailable"


def test_missing_authority_context_stops_before_judge_calls():
    task, candidate, verifier, _ = english_fixture()
    with pytest.raises(ValueError):
        asyncio.run(english_evidence(task, candidate, binding="c" * 64, verifier=verifier, authority_context=None))
    verifier.verify_english_response.assert_not_called()

def fixture():
    return ({"domain": "strict_c", "instruction": "Task", "validator_sha256": "a" * 64},
            {"instruction": "Task", "code": "code", "testbench": "test", "evidence": "Public summary"},
            SimpleNamespace(container_mode=True, require_distinct_outputs=True,
                            container_image="oracle@sha256:" + "b" * 64))

@pytest.mark.parametrize("kind,status", [(None, "fail"), ("compilation", "fail"),
    ("infrastructure_error", "unavailable"), ("forced_edge_infrastructure_error", "unavailable"),
    ("forced_edge_unsupported", "unavailable")])
def test_preserves_oracle_failure_taxonomy(kind, status):
    task, candidate, verifier = fixture()
    report = {"admitted": False, "verification": {"success": False, "failure_kind": kind}}
    gate = Mock(return_value=report)
    result = strict_c_evidence(task, candidate, binding="c" * 64, verifier=verifier, admit_c_quad=gate)
    assert result["status"] == status
    assert result["oracle_report"] is report
    assert gate.call_args.args[1]["reasoning"] == candidate["evidence"]
    assert "thought" not in gate.call_args.args[1]

def test_oracle_pass_still_requires_judge():
    task, candidate, verifier = fixture()
    gate = Mock(return_value={"admitted": True, "verification": {"success": True}})
    result = strict_c_evidence(task, candidate, binding="c" * 64, verifier=verifier, admit_c_quad=gate)
    assert result["status"] == "pass"
    assert result["judge_acceptance_required"] is True
    assert "admitted" not in result

@pytest.mark.parametrize("field,value", [("container_mode", False),
    ("require_distinct_outputs", False), ("container_image", "oracle:latest")])
def test_refuses_unqualified_profile_before_gate(field, value):
    task, candidate, verifier = fixture()
    setattr(verifier, field, value)
    gate = Mock()
    with pytest.raises(ValueError):
        strict_c_evidence(task, candidate, binding="c" * 64, verifier=verifier, admit_c_quad=gate)
    gate.assert_not_called()
