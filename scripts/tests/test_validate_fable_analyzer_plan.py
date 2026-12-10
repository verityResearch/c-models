import json

from validate_fable_analyzer_plan import validate


def test_validate_binds_models_context_and_plan(tmp_path):
    (tmp_path / "context").mkdir()
    (tmp_path / "context" / "report.md").write_text("context\n")
    plan = {"status": "incomplete", "scope": "read-only", "pins": {},
            "evidence_missing": [{"item": "inventory"}],
            "commands_required_not_run": {}, "arc": {"phase_0": {}}}
    envelope = {"modelUsage": {"claude-fable-5-1": {}, "claude-sonnet-5": {}},
                "num_turns": 3, "result": "```json\n" + json.dumps(plan) + "\n```"}
    (tmp_path / "stdout.json").write_text(json.dumps(envelope))
    receipt = validate(tmp_path)
    assert receipt["evidence_missing_count"] == 1
    assert receipt["arc_phase_count"] == 1
    assert json.loads((tmp_path / "plan.json").read_text())["status"] == "incomplete"
