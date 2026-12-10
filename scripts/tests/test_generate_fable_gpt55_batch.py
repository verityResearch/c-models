import json
from generate_fable_gpt55_batch import build_tasks, collect, groups, efficiency, exclude_generated, C_TASK_CONTRACT, usage_totals
import pytest


def test_balanced_distinct_requests_without_reference_answers():
    manifest = build_tasks(8)
    tasks = manifest["tasks"]
    assert [x["request"]["domain"] for x in tasks] == ["english", "strict_c"] * 4
    assert len({x["request"]["id"] for x in tasks}) == 8
    assert manifest["factory_pins"]
    for entry in tasks:
        assert entry["complexity_requested"] == 3
        assert entry["structural_group"].endswith(":tier-3")
        assert set(entry["request"]) == {"id", "domain", "partition", "instruction"}
        assert entry["request"]["partition"] == "train"
        if entry["request"]["domain"] == "strict_c":
            assert entry["request"]["instruction"].endswith(C_TASK_CONTRACT)


def test_collection_drops_old_verdict_after_repair(tmp_path):
    events = [
        {"event": "reserved", "slot": 1, "request": {"role": "teacher", "phase": "generate"}},
        {"event": "response", "slot": 1, "result": {"response": "old"}},
        {"event": "reserved", "slot": 2, "request": {"role": "judge", "phase": "review"}},
        {"event": "response", "slot": 2, "result": {"verdict": "repair"}},
        {"event": "reserved", "slot": 3, "request": {"role": "teacher", "phase": "repair"}},
        {"event": "response", "slot": 3, "result": {"response": "new"}}]
    for event in events:
        if event["event"] == "reserved":
            event["request"]["task"] = {"id": "one"}
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps({"event": x}) for x in events))
    result = collect(tmp_path, {"request": {"id": "one", "domain": "english"}, "structural_group": "family"})
    assert result["candidate"] == {"response": "new"}
    assert result["judge"] is None
    assert result["verified"] is False


def test_groups_share_domain_and_cover_manifest_once():
    manifest = build_tasks(10)
    batches = list(groups(manifest["tasks"]))
    assert [len(x) for x in batches] == [4, 4, 1, 1]
    assert sum(len(x) for x in batches) == 10
    assert all(len({x["request"]["domain"] for x in batch}) == 1 for batch in batches)


def test_exclusion_preserves_all_remaining_requests_and_refuses_active_run(tmp_path):
    tasks = build_tasks(10)["tasks"]
    (tmp_path / "manifest.json").write_text(json.dumps({"tasks": tasks}))
    (tmp_path / "status.json").write_text(json.dumps({"status": "task_manifest_complete"}))
    (tmp_path / "samples.quarantine.jsonl").write_text(json.dumps({"task_id": tasks[0]["request"]["id"]})+"\n")
    remaining, ids = exclude_generated(tasks, tmp_path)
    assert len(remaining) == 9 and len(ids) == 1
    assert sum(map(len, groups(remaining))) == 9
    assert all(len(group) <= 4 for group in groups(remaining))
    (tmp_path / "status.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError):
        exclude_generated(tasks, tmp_path)


def test_efficiency_uses_accepted_not_generated_denominator():
    state = {"judge_accepts": 2, "generated_candidates": 4, "usage": {
        "teacher_input_tokens": 100, "teacher_output_tokens": 20, "judge_cli_reported_tokens": 80}}
    assert efficiency(state)["teacher_input_tokens_per_accept"] == 50
    state["judge_accepts"] = 0
    assert efficiency(state)["teacher_input_tokens_per_accept"] is None


def test_controller_counts_interrupted_usage_and_marks_unknown(tmp_path):
    for name in ("known", "unknown"):
        work = tmp_path / ("call-" + name)
        work.mkdir()
        (work / "reservation.json").write_text(json.dumps({"role": "judge", "phase": "review"}))
        (work / "stdin.txt").write_text("prompt")
    (tmp_path / "call-known" / "stderr.log").write_text("tokens used\n900\n")
    usage = usage_totals(tmp_path)
    assert usage["judge_cli_reported_tokens"] == 900
    assert usage["measured_calls"] == usage["unmeasured_calls"] == 1
    assert usage["reserved_calls"] == 2
    report = efficiency({"judge_accepts": 2, "usage": usage})
    assert report["judge_cli_reported_tokens_per_accept"] == 450
    assert report["totals_are_lower_bounds"]
    assert not report["accounting_complete"]
