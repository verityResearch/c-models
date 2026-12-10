"""Contracts for the repo-local Codex resume status reader."""

from __future__ import annotations

import json

import pytest

import scripts.codex_resume_status as status


def test_checked_in_resume_state_stays_bounded() -> None:
    """Keep historical evidence in linked archives, not the live handoff."""
    assert status.STATE.stat().st_size < 12_000
    assert len(status.STATE.read_text(encoding="utf-8").splitlines()) < 250
    assert (status.STATE.parent / "NEXT_STEPS.md").stat().st_size < 16_000


def test_checked_in_resume_state_has_one_current_action() -> None:
    """The real handoff must satisfy the same contract as synthetic fixtures."""
    data = json.loads(
        status.STATE.read_text(encoding="utf-8"),
        object_pairs_hook=status._reject_duplicate_keys,
    )
    status._validate_current_action(data)


def test_checked_in_action_preserves_current_local_agent_authority() -> None:
    """The active handoff must not reinstate the superseded blanket host hold."""
    data = json.loads(status.STATE.read_text(encoding="utf-8"))
    action = status._validate_current_action(data)["current_action"]
    assert isinstance(action, dict)
    instruction = action["instruction"]
    assert isinstance(instruction, str)
    assert "D-20260916-27" in instruction
    assert "highest supported reasoning effort" in instruction
    assert "D30/D31" in instruction
    assert data["active_work"]["frontier_signed_trial"]["trial_limit"] == 1000
    assert "No new push, training, service startup or Swan work is authorized." not in instruction


def test_checked_in_effort_policy_preserves_local_model_exception() -> None:
    """Maximum local-model effort must not silently change other delegates."""
    data = json.loads(status.STATE.read_text(encoding="utf-8"))
    policy = data["subagent_policy"]
    assert policy["reasoning_effort"] == "low"
    exception = policy["local_agent_exception"]
    assert exception["decision"] == "D-20260916-27"
    assert exception["model"] == "locally_hosted_gpt-oss120B"
    assert exception["reasoning_effort"] == "highest_supported"
    assert exception["includes_nested_workers"] is True
    assert exception["effective_setting_evidence_required"] is True


def _state() -> dict[str, object]:
    return {
        "snapshot": {"date": "2026-07-29", "observed_head_short": "1234567"},
        "active_work": {
            "task": "Exercise the resume reader.",
            "current_phase": "focused_verifier_ready",
            "current_component": "focused_verifier",
            "current_action": {
                "status": "ready",
                "phase": "focused_verifier",
                "instruction": "Run the focused verifier.",
            },
            "focused_verifier": {
                "state": "ready",
                "next_phase": "focused_verifier",
            },
        },
        "canonical_decisions": [
            {"id": "D-test", "status": "active", "summary": "Keep evidence exact."}
        ],
        "artifacts": {
            "candidate_sets": [
                {
                    "path": ".logs/example.json",
                    "rows": 1,
                    "status": "candidate",
                    "note": "Not authoritative.",
                }
            ]
        },
        "next_actions": ["Run the focused verifier."],
    }


def test_main_prints_valid_resume_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(_state()))
    monkeypatch.setattr(status, "STATE", state_path)
    monkeypatch.setattr(status, "_git", lambda _args: "")

    assert status.main() == 0
    output = capsys.readouterr().out
    assert "snapshot: 2026-07-29 @ 1234567" in output
    assert "task: Exercise the resume reader." in output
    assert "phase: focused_verifier_ready" in output
    assert "action: ready" in output
    assert "Run the focused verifier." in output
    assert "D-test: active" in output
    assert "worktree: clean" in output


def test_main_rejects_duplicate_json_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(
        '{"snapshot":{"date":"first","date":"second"}}'
    )
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(ValueError, match="duplicate JSON key.*date"):
        status.main()


def test_main_rejects_current_action_that_diverges_from_queue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    data = _state()
    active_work = data["active_work"]
    assert isinstance(active_work, dict)
    current_action = active_work["current_action"]
    assert isinstance(current_action, dict)
    current_action["instruction"] = "Do a different task."
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(ValueError, match=r"current action diverges from next_actions\[0\]"):
        status.main()


def test_main_rejects_current_action_phase_that_diverges_from_component(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    data = _state()
    active_work = data["active_work"]
    assert isinstance(active_work, dict)
    current_action = active_work["current_action"]
    assert isinstance(current_action, dict)
    current_action["phase"] = "different_phase"
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(
        ValueError,
        match="current action phase diverges from current component",
    ):
        status.main()


def test_main_rejects_next_phase_on_non_current_component(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    data = _state()
    active_work = data["active_work"]
    assert isinstance(active_work, dict)
    active_work["completed_component"] = {
        "state": "published_verified",
        "next_phase": "repeat_completed_work",
    }
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(
        ValueError,
        match="non-current active-work component advertises next_phase",
    ):
        status.main()


def test_main_requires_resume_condition_for_deferred_action(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    data = _state()
    active_work = data["active_work"]
    assert isinstance(active_work, dict)
    current_action = active_work["current_action"]
    assert isinstance(current_action, dict)
    current_action["status"] = "deferred"
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(ValueError, match="deferred current action lacks resume_condition"):
        status.main()

def test_main_brief_hides_history_but_preserves_current_action(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _state()
    action = data["active_work"]["current_action"]
    action["status"] = "deferred"
    action["resume_condition"] = "Owner-coordinated publication window."
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)
    monkeypatch.setattr(
        status, "_git",
        lambda args: " M unrelated.py" if args == ["status", "--short"] else "1234567",
    )

    assert status.main(brief=True) == 0
    output = capsys.readouterr().out
    assert "current_head: 1234567" in output
    assert "worktree: dirty" in output
    assert "unrelated.py" not in output
    assert "task: Exercise the resume reader." in output
    assert "action: deferred" in output
    assert "resume_condition: Owner-coordinated publication window." in output
    assert output.count("Run the focused verifier.") == 1
    for section in ("canonical decisions:", "candidate artifacts:", "next actions:"):
        assert section not in output


def test_main_brief_still_rejects_invalid_current_action(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    data = _state()
    data["active_work"]["current_action"]["phase"] = "wrong_phase"
    state_path = tmp_path / "PIPELINE_STATE.json"
    state_path.write_text(json.dumps(data))
    monkeypatch.setattr(status, "STATE", state_path)

    with pytest.raises(ValueError, match="current action phase diverges"):
        status.main(brief=True)


@pytest.mark.parametrize("brief", [False, True])
def test_cli_reads_real_checked_in_state(brief) -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(status.ROOT / "scripts/codex_resume_status.py")]
        + (["--brief"] if brief else []),
        cwd=status.ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "active work:" in result.stdout
    assert "instruction:" in result.stdout
    assert ("canonical decisions:" in result.stdout) is not brief
    if not brief:
        assert "next actions:" in result.stdout
        assert "No candidate artifacts listed" in result.stdout
