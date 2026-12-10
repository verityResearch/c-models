"""Tests for strict parsing of English judge diagnostic results."""

from __future__ import annotations

import json

import pytest

import run_holdout_v2_judge_pilot as runner


def test_parse_judge_message_requires_exact_boolean_schema():
    assert runner.parse_judge_message({"content": (
        '{"passed":false,"failure_class":"invalid_inference",'
        '"explanation":"The conclusion is unsupported."}')})["passed"] is False

    with pytest.raises(ValueError, match="schema mismatch"):
        runner.parse_judge_message({"content": (
            '{"passed":false,"failure_class":"x","explanation":"y","extra":1}')})
    with pytest.raises(ValueError, match="must be boolean"):
        runner.parse_judge_message({"content": (
            '{"passed":"false","failure_class":"x","explanation":"y"}')})
    assert runner.parse_judge_message({"content": (
        '{"passed":true,"failure_class":"","explanation":"The answer is sound."}')})[
            "passed"] is True
    with pytest.raises(ValueError, match="rejected verdict failure_class"):
        runner.parse_judge_message({"content": (
            '{"passed":false,"failure_class":"","explanation":"Rejected."}')})
    with pytest.raises(ValueError, match="exceeds 255 characters"):
        runner.parse_judge_message({"content": json.dumps({
            "passed": True, "failure_class": "", "explanation": "x" * 256,
        })})


def test_run_pilot_rejects_mutated_case_digest():
    pilot = {
        "schema": "english-judge-diagnostic-pilot-v1",
        "non_authoritative": True,
        "cases_sha256": "0" * 64,
        "cases": [{"case_id": "x"}],
    }

    with pytest.raises(ValueError, match="digest mismatch"):
        runner.run_pilot(pilot, "http://127.0.0.1:1")


def test_run_case_records_bounded_output_failure(monkeypatch):
    malformed = "not-json-" + ("x" * 5000)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount=-1):
            body = json.dumps({
                "choices": [{"message": {"content": malformed},
                              "finish_reason": "stop"}],
            }).encode()
            return body if amount < 0 else body[:amount]

    monkeypatch.setattr(runner.request, "urlopen", lambda *_args, **_kwargs: Response())
    row = runner._run_case({
        "case_id": "case", "pair_id": "pair", "expected_pass": True,
        "family_name": "family", "mutation": "none", "instruction": "i",
        "response": "r",
    }, "http://judge.invalid", 1)

    assert row["status"] == "output_failure"
    assert row["raw_content"] == malformed[:4096]
    assert row["raw_content_truncated"] is True
    assert row["raw_content_bytes"] == len(malformed.encode())


def test_response_body_limit_is_inclusive_and_oversize_fails_closed(monkeypatch):
    class Response:
        def __init__(self, body):
            self.body = body
            self.requested_amount = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount=-1):
            self.requested_amount = amount
            return self.body if amount < 0 else self.body[:amount]

    exact = Response(b"x" * runner.MAX_HTTP_RESPONSE_BODY_BYTES)
    assert len(runner._read_response_body(exact)) == (
        runner.MAX_HTTP_RESPONSE_BODY_BYTES)
    assert exact.requested_amount == runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1

    oversize = Response(b"x" * (runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1))
    monkeypatch.setattr(
        runner.request, "urlopen", lambda *_args, **_kwargs: oversize)
    row = runner._run_case({
        "case_id": "case", "pair_id": "pair", "expected_pass": True,
        "family_name": "family", "mutation": "none", "instruction": "i",
        "response": "r",
    }, "http://judge.invalid", 1)

    assert oversize.requested_amount == runner.MAX_HTTP_RESPONSE_BODY_BYTES + 1
    assert row["status"] == "transport_failure"
    assert row["error_type"] == "ResponseBodyTooLarge"
    assert "response_body_sha256" not in row
    assert "raw_content" not in row


def test_run_pilot_splits_output_and_transport_failures(monkeypatch):
    cases = [
        {"case_id": "a", "pair_id": "p", "expected_pass": True,
         "family_name": "f", "mutation": "none"},
        {"case_id": "b", "pair_id": "p", "expected_pass": False,
         "family_name": "f", "mutation": "flip"},
    ]
    pilot = {
        "schema": "english-judge-diagnostic-pilot-v1",
        "non_authoritative": True,
        "cases_sha256": runner._canonical_sha256(cases),
        "cases": cases,
    }
    outcomes = iter([
        {**cases[0], "status": "output_failure", "correct": False},
        {**cases[1], "status": "transport_failure", "correct": False},
    ])
    monkeypatch.setattr(runner, "_run_case", lambda *_args, **_kwargs: next(outcomes))

    metrics = runner.run_pilot(pilot, "http://judge.invalid")["metrics"]
    assert metrics["infrastructure_failure_count"] == 2
    assert metrics["output_failure_count"] == 1
    assert metrics["transport_failure_count"] == 1


def test_run_case_binds_reasoning_disable_in_request(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount=-1):
            body = json.dumps({
                "choices": [{"message": {"content": (
                    '{"passed":true,"failure_class":"",'
                    '"explanation":"Sound."}')}, "finish_reason": "stop"}],
            }).encode()
            return body if amount < 0 else body[:amount]

    def urlopen(req, **_kwargs):
        seen.update(json.loads(req.data))
        return Response()

    monkeypatch.setattr(runner.request, "urlopen", urlopen)
    row = runner._run_case({
        "case_id": "case", "pair_id": "pair", "expected_pass": True,
        "family_name": "family", "mutation": "none", "instruction": "i",
        "response": "r",
    }, "http://judge.invalid", 1, "none")

    assert row["status"] == "judged"
    assert seen["reasoning_effort"] == "none"


def test_run_case_binds_explicit_model_name(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, amount=-1):
            body = json.dumps({
                "choices": [{"message": {"content": (
                    '{"passed":true,"failure_class":"",'
                    '"explanation":"Sound."}')}, "finish_reason": "stop"}],
            }).encode()
            return body if amount < 0 else body[:amount]

    def urlopen(req, **_kwargs):
        seen.update(json.loads(req.data))
        return Response()

    monkeypatch.setattr(runner.request, "urlopen", urlopen)
    runner._run_case({
        "case_id": "case", "pair_id": "pair", "expected_pass": True,
        "family_name": "family", "mutation": "none", "instruction": "i",
        "response": "r",
    }, "http://judge.invalid", 1, "none", "qwen3.6:latest")

    assert seen["model"] == "qwen3.6:latest"


def test_run_pilot_rejects_unimplemented_reasoning_effort():
    cases = [{"case_id": "a"}]
    pilot = {
        "schema": "english-judge-diagnostic-pilot-v1",
        "non_authoritative": True,
        "cases_sha256": runner._canonical_sha256(cases),
        "cases": cases,
    }
    with pytest.raises(ValueError, match="reasoning_effort"):
        runner.run_pilot(pilot, "http://judge.invalid", reasoning_effort="low")
