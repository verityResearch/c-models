#!/usr/bin/env python3
"""Print the repo-local Codex resume state for c-models."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "operations" / "codex_resume" / "PIPELINE_STATE.json"


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in resume state: {key!r}")
        result[key] = value
    return result


def _git(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "<unavailable>"


def _mapping(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _nonempty_string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _validate_current_action(data: dict[str, object]) -> dict[str, object]:
    active_work = _mapping(data.get("active_work"), label="active_work")
    current_component = _nonempty_string(
        active_work.get("current_component"),
        label="active_work.current_component",
    )
    component = _mapping(
        active_work.get(current_component),
        label=f"active_work.{current_component}",
    )
    next_phase = _nonempty_string(
        component.get("next_phase"),
        label=f"active_work.{current_component}.next_phase",
    )

    for name, value in active_work.items():
        if name == current_component or not isinstance(value, dict):
            continue
        if "next_phase" in value:
            raise ValueError(
                "non-current active-work component advertises next_phase: "
                f"{name}"
            )

    current_action = _mapping(
        active_work.get("current_action"),
        label="active_work.current_action",
    )
    action_status = _nonempty_string(
        current_action.get("status"),
        label="active_work.current_action.status",
    )
    action_phase = _nonempty_string(
        current_action.get("phase"),
        label="active_work.current_action.phase",
    )
    if action_phase != next_phase:
        raise ValueError(
            "current action phase diverges from current component next_phase"
        )
    instruction = _nonempty_string(
        current_action.get("instruction"),
        label="active_work.current_action.instruction",
    )
    if action_status == "deferred":
        _nonempty_string(
            current_action.get("resume_condition"),
            label="deferred current action lacks resume_condition",
        )

    next_actions = data.get("next_actions")
    if not isinstance(next_actions, list) or not next_actions:
        raise ValueError("next_actions must be a nonempty array")
    first_action = _nonempty_string(next_actions[0], label="next_actions[0]")
    if instruction != first_action:
        raise ValueError("current action diverges from next_actions[0]")
    return active_work


def main(*, brief: bool = False) -> int:
    """Print validated current work, optionally omitting historical detail."""
    data = json.loads(
        STATE.read_text(),
        object_pairs_hook=_reject_duplicate_keys,
    )
    data = _mapping(data, label="resume state")
    active_work = _validate_current_action(data)
    current_action = _mapping(
        active_work["current_action"],
        label="active_work.current_action",
    )
    print("c-models Codex resume")
    print(f"repo: {ROOT}")
    print(f"snapshot: {data['snapshot']['date']} @ {data['snapshot']['observed_head_short']}")
    print(f"current_head: {_git(['rev-parse', '--short', 'HEAD'])}")
    status = _git(["status", "--short"])
    print("worktree: clean" if not status else "worktree: dirty")
    if status and not brief:
        for line in status.splitlines()[:20]:
            print(f"  {line}")
        if len(status.splitlines()) > 20:
            print(f"  ... {len(status.splitlines()) - 20} more")

    print("\nactive work:")
    print(f"  task: {active_work['task']}")
    print(f"  phase: {active_work['current_phase']}")
    print(f"  component: {active_work['current_component']}")
    print(f"  action: {current_action['status']}")
    print(f"  action_phase: {current_action['phase']}")
    if "resume_condition" in current_action:
        print(f"  resume_condition: {current_action['resume_condition']}")
    print(f"  instruction: {current_action['instruction']}")

    if brief:
        return 0

    print("\nsession contract:")
    print("  - send progress updates during long-running work at least every 30s")
    print("  - sync resume-changing state into docs/operations/codex_resume/")
    print("  - record active task, verified result, logs/PIDs/checkpoints, blockers, next command")

    print("\ncanonical decisions:")
    for item in data["canonical_decisions"]:
        print(f"  - {item['id']}: {item['status']}")
        print(f"    {item['summary']}")

    print("\ncandidate artifacts:")
    artifacts = _mapping(data.get("artifacts", {}), label="artifacts")
    candidates = artifacts.get("candidate_sets", [])
    if not isinstance(candidates, list):
        raise ValueError("artifacts.candidate_sets must be an array")
    if not candidates:
        print("  No candidate artifacts listed in current state; see linked history.")
    for item in candidates:
        print(f"  - {item['path']} rows={item['rows']} status={item['status']}")
        print(f"    {item['note']}")

    print("\nnext actions:")
    for i, action in enumerate(data["next_actions"], 1):
        print(f"  {i}. {action}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--brief", action="store_true",
        help="Show current work without historical detail or individual dirty paths.",
    )
    raise SystemExit(main(brief=parser.parse_args().brief))
