import json
import pytest
from fable_token_audit import audit


@pytest.mark.parametrize("raw", ["{", "null", "[]", "{}",
    '{"role":"teacher","phase":null}', '{"role":"other","phase":"review"}'])
def test_damaged_reservation_preserves_unknown_attempt(tmp_path, raw):
    damaged = tmp_path / "call-damaged"
    damaged.mkdir()
    (damaged / "reservation.json").write_text(raw)
    good = tmp_path / "call-good"
    good.mkdir()
    (good / "reservation.json").write_text(json.dumps({"role": "judge", "phase": "review"}))
    (good / "stdin.txt").write_text("prompt")
    (good / "stderr.log").write_text("tokens used\n123\n")
    report = audit(tmp_path)
    assert report["reserved_attempts"] == 2
    assert report["unmeasured_attempts"] == 1
    assert not report["accounting_complete"]
    assert report["totals_are_lower_bounds"]
    assert report["totals"]["judge_cli_reported_tokens"] == 123
    assert "malformed" in report["attempts"][0]["diagnostic"]


@pytest.mark.parametrize("value", [None, {}, {"inputTokens": 2},
    {"inputTokens": -1, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0, "costUSD": 0},
    {"inputTokens": True, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0, "costUSD": 0},
    {"inputTokens": 2, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0, "costUSD": float("nan")}])
def test_incomplete_provider_counters_are_unknown(tmp_path, value):
    work = tmp_path / "call-one"
    work.mkdir()
    (work / "reservation.json").write_text(json.dumps({"role": "teacher", "phase": "generate"}))
    (work / "stdin.txt").write_text("prompt")
    (work / "stdout.log").write_text(json.dumps({"modelUsage": {"teacher": value}}))
    report = audit(tmp_path)
    assert report["unmeasured_attempts"] == 1
    assert not report["accounting_complete"]
    assert report["totals_are_lower_bounds"]


def test_missing_and_empty_runs_cannot_claim_complete_accounting(tmp_path):
    with pytest.raises(ValueError):
        audit(tmp_path / "absent")
    assert audit(tmp_path)["accounting_complete"] is False


def test_valid_teacher_counters_include_cache_and_cost(tmp_path):
    work = tmp_path / "call-one"
    work.mkdir()
    (work / "reservation.json").write_text(json.dumps({"role": "teacher", "phase": "generate"}))
    (work / "stdin.txt").write_text("prompt")
    (work / "stdout.log").write_text(json.dumps({"modelUsage": {"teacher": {
        "inputTokens": 2, "outputTokens": 5, "cacheReadInputTokens": 10,
        "cacheCreationInputTokens": 20, "costUSD": 0.12}}}))
    report = audit(tmp_path)
    assert report["accounting_complete"]
    assert report["totals"]["teacher_input_tokens"] == 32
    assert report["totals"]["teacher_cost_usd"] == 0.12


def test_interrupted_group_cost_is_not_dropped(tmp_path):
    work = tmp_path / "task-0000" / "call-one"
    work.mkdir(parents=True)
    (work / "reservation.json").write_text(json.dumps({"role": "judge", "phase": "review"}))
    (work / "stdin.txt").write_text("prompt")
    (work / "stderr.log").write_text("tokens used\n1,234\n")
    report = audit(tmp_path)
    assert report["reserved_attempts"] == 1
    assert report["totals"]["judge_cli_reported_tokens"] == 1234
    assert not report["attempts"][0]["completed_output"]
    assert report["accounting_complete"]


def test_unknown_interrupted_usage_is_explicit(tmp_path):
    work = tmp_path / "call-one"
    work.mkdir()
    (work / "reservation.json").write_text(json.dumps({"role": "teacher", "phase": "generate"}))
    report = audit(tmp_path)
    assert report["unmeasured_attempts"] == 1
    assert report["totals_are_lower_bounds"]
    assert not report["accounting_complete"]
