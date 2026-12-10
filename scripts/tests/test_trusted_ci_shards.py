"""Portable CI file plans must be complete, deterministic and non-executing."""

import copy
import json
from pathlib import Path
import subprocess

import pytest

from trusted_ci_shards import (
    EXTRA_GATES, HALF_IDS, ShardPlanError, build_plan, draft_manifest,
    partition, validate_manifest,
)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True,
        capture_output=True, text=True).stdout.strip()


@pytest.fixture
def fixture_repo(tmp_path):
    git(tmp_path, "init", "-q")
    paths = [
        "scripts/tests/test_hooks.py",
        "scripts/tests/test_core.py",
        "scripts/tests/test_family_topic_1_gen_negatives.py",
        "strict_c_pipeline/test_bootstrap.py",
        "strict_c_pipeline/tests/test_oracle.py",
        "gem_pipeline/tests/test_cstrict_verify.py",
        "english_meaning_pipeline/tests/test_logic.py",
    ]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("def test_literal():\n    assert True\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid",
        "-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")
    timing = {
        "source_commit": git(tmp_path, "rev-parse", "HEAD"),
        "run_id": 1, "artifact_sha256": "a" * 64,
        "method": "pytest-display-phase-sums", "rounding_ms": 10,
    }
    weights = {path: (index + 1) * 10000 for index, path in enumerate(paths)}
    payload = draft_manifest(tmp_path, timing, weights, reserve_ms=30000)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    return tmp_path, manifest, payload


def test_repository_manifest_accounts_for_all_source():
    repo = Path(__file__).resolve().parents[2]
    manifest = repo / ".github/ci/trusted-two-host-shards.json"
    data = validate_manifest(manifest, repo)
    assert data["status"] == "staged"
    assert len(data["files"]) >= 639


def test_complete_partition_and_separate_extra_gates(fixture_repo):
    repo, manifest, payload = fixture_repo
    assert validate_manifest(manifest, repo) == payload
    assert set(row["half"] for row in payload["files"]) == set(HALF_IDS)
    assert set(payload["extra_gates"]) == set(EXTRA_GATES)
    parity = [r for r in payload["files"] if r["path"].endswith("test_cstrict_verify.py")]
    assert len(parity) == 1
    assert "strict-parity" in payload["extra_gates"]


def test_order_invariant_longest_first_and_exact_ties():
    files = {"scripts/tests/test_a.py": 100, "scripts/tests/test_b.py": 100,
             "scripts/tests/test_c.py": 80, "scripts/tests/test_d.py": 80}
    gates = {gate: None for gate in EXTRA_GATES}
    first = partition(files, gates, 1)
    assert first == partition(dict(reversed(list(files.items()))), gates, 1)
    assert first["file:scripts/tests/test_a.py"] == "half-a"
    assert first["file:scripts/tests/test_b.py"] == "half-b"
    assert first["file:scripts/tests/test_c.py"] == "half-a"
    assert first["file:scripts/tests/test_d.py"] == "half-b"


def test_explicit_unknown_reserve_is_not_zero(fixture_repo):
    repo, _, payload = fixture_repo
    weights = {r["path"]: r["duration_ms"] for r in payload["files"]}
    missing = weights.pop(next(iter(weights)))
    assert missing is not None
    result = draft_manifest(repo, payload["timing"], weights, reserve_ms=50000)
    assert len(result["untimed_files"]) == 1
    row = next(r for r in result["files"] if r["path"] in result["untimed_files"])
    assert row["duration_ms"] is None
    assert result["untimed_reserve_ms"] == 50000


@pytest.mark.parametrize("change", [
    "duplicate", "omit", "unknown", "unsafe", "wrong_half", "empty_half",
    "unknown_gate", "missing_gate", "gate_moved", "file_moved", "extra_key",
    "schema_bool", "active", "negative", "nan", "infinite", "duration_bool",
    "duration_float", "huge", "zero_reserve", "bool_reserve", "untimed_omitted",
    "untimed_duplicate", "bad_source", "bad_artifact", "bad_run", "timing_extra",
])
def test_rejects_malformed_or_drifting_manifest(fixture_repo, change):
    repo, manifest, original = fixture_repo
    data = copy.deepcopy(original)
    row = data["files"][0]
    if change == "duplicate":
        data["files"].append(copy.deepcopy(row))
    elif change == "omit":
        data["files"].pop()
    elif change == "unknown":
        row["path"] = "scripts/tests/test_absent.py"
    elif change == "unsafe":
        row["path"] = "scripts/tests/../test_bad.py"
    elif change == "wrong_half":
        row["half"] = "swan-heavy"
    elif change == "empty_half":
        for item in data["files"]:
            item["half"] = "half-a"
    elif change == "unknown_gate":
        data["extra_gates"]["extra"] = {"half": "half-a", "duration_ms": None}
    elif change == "missing_gate":
        del data["extra_gates"]["strict-parity"]
    elif change in {"gate_moved", "file_moved"}:
        item = data["extra_gates"]["pyright"] if change == "gate_moved" else row
        item["half"] = "half-b" if item["half"] == "half-a" else "half-a"
    elif change == "extra_key":
        data["runner"] = "maple"
    elif change == "schema_bool":
        data["schema_version"] = True
    elif change == "active":
        data["status"] = "active"
    elif change in {"negative", "nan", "infinite", "duration_bool", "duration_float", "huge"}:
        row["duration_ms"] = {
            "negative": -1, "nan": float("nan"), "infinite": float("inf"),
            "duration_bool": True, "duration_float": 1.5, "huge": 10**100,
        }[change]
    elif change in {"zero_reserve", "bool_reserve"}:
        data["untimed_reserve_ms"] = 0 if change == "zero_reserve" else True
    elif change == "untimed_omitted":
        row["duration_ms"] = None
    elif change == "untimed_duplicate":
        data["untimed_files"] = [row["path"], row["path"]]
    elif change == "bad_source":
        data["inventory_base_commit"] = "b" * 40
    elif change == "bad_artifact":
        data["timing"]["artifact_sha256"] = "invalid"
    elif change == "bad_run":
        data["timing"]["run_id"] = True
    elif change == "timing_extra":
        data["timing"]["verified"] = True
    manifest.write_text(json.dumps(data))
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


@pytest.mark.parametrize("relative", [
    "scripts/tests/test_new.py", "strict_c_pipeline/test_added.py",
    "gem_pipeline/tests/nested/new_test.py", "scripts/tests/test_shell;touch.py",
])
def test_new_source_never_silently_disappears(fixture_repo, relative):
    repo, manifest, _ = fixture_repo
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


@pytest.mark.parametrize("kind", ["test_link", "parent_link", "manifest_link", "missing"])
def test_links_and_missing_sources_are_denied(fixture_repo, kind):
    repo, manifest, data = fixture_repo
    target = repo / data["files"][0]["path"]
    if kind == "manifest_link":
        alias = repo / "alias.json"
        alias.symlink_to(manifest)
        manifest = alias
    elif kind == "parent_link":
        target.parent.rename(target.parent.with_name("moved"))
        target.parent.symlink_to(target.parent.with_name("moved"), target_is_directory=True)
    else:
        target.unlink()
        if kind == "test_link":
            target.symlink_to(manifest)
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


@pytest.mark.parametrize("raw", [
    '{"schema_version":1,"schema_version":1}',
    "[]", '{"x":NaN}', '{"x":Infinity}', "x" * 2097153,
])
def test_json_input_is_strict_and_bounded(fixture_repo, raw):
    repo, manifest, _ = fixture_repo
    manifest.write_text(raw)
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


def test_plan_is_explicit_nonexecuting_and_source_bound(fixture_repo, monkeypatch):
    repo, manifest, payload = fixture_repo
    original_run = subprocess.run
    calls = []

    def only_git(argv, **kwargs):
        calls.append(argv)
        assert argv[0] == "git", "a plan must not execute tests or extra gates"
        return original_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", only_git)
    plan = build_plan(manifest, repo)
    assert plan["source_commit"] == git(repo, "rev-parse", "HEAD")
    assert len(plan["manifest_sha256"]) == 64
    assert plan["execution_authorized"] is False
    assert plan["calibrated_balance"] is False
    assert plan["worktree_dirty"] is True
    assert set(plan["halves"]) == set(HALF_IDS)
    seen = []
    groups = set()
    for half in plan["halves"].values():
        for command in half["pytest"]:
            assert command["argv"][1:4] == ["-m", "pytest", "-q"]
            assert "--" in command["argv"]
            assert command["argv"][-1].endswith(".py")
            assert command["env"]["PYTHONPATH"] in {".", "..", ".:.."}
            assert Path(command["cwd"]).is_absolute()
            groups.add(command["group"])
            seen.extend(command["files"])
        assert half["estimated_ms"] == half["measured_phase_ms"] + half["reserved_ms"]
    assert set(seen) == {r["path"] for r in payload["files"]}
    assert len(seen) == len(set(seen))
    assert {"scripts-core", "scripts-family", "strict_c_pipeline"} <= groups
    assert calls


def test_plan_changes_digest_when_manifest_bytes_change(fixture_repo):
    repo, manifest, _ = fixture_repo
    original = build_plan(manifest, repo)
    manifest.write_text(manifest.read_text() + "\n")
    revised = build_plan(manifest, repo)
    assert revised["manifest_sha256"] != original["manifest_sha256"]


def test_unknown_weight_cannot_be_dropped_during_draft(fixture_repo):
    repo, _, data = fixture_repo
    with pytest.raises(ShardPlanError):
        draft_manifest(repo, data["timing"], {"scripts/tests/test_absent.py": 1})

def test_actual_preview_argv_runs_only_literal_fixture_cases(fixture_repo):
    import os
    import sys
    import shlex

    repo, manifest, payload = fixture_repo
    interpreter = repo / ".ci-venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
    interpreter.chmod(0o700)
    plan = build_plan(manifest, repo)
    selected = []
    for half in plan["halves"].values():
        for command in half["pytest"]:
            outcome = subprocess.run(
                command["argv"], cwd=command["cwd"],
                env={**os.environ, **command["env"]},
                capture_output=True, text=True, timeout=15)
            assert outcome.returncode == 0, outcome.stdout + outcome.stderr
            assert "passed" in outcome.stdout
            selected.extend(command["files"])
    assert len(selected) == len(payload["files"]) == len(set(selected))


def test_new_fifo_is_not_ignored_as_non_source(fixture_repo):
    import os

    repo, manifest, _ = fixture_repo
    os.mkfifo(repo / "scripts/tests/test_new_fifo.py")
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


@pytest.mark.parametrize("removed", [
    "strict_c_pipeline/test_bootstrap.py",
    "gem_pipeline/tests/test_cstrict_verify.py",
])
def test_draft_requires_the_bootstrap_and_ordinary_parity_file(fixture_repo, removed):
    repo, _, data = fixture_repo
    git(repo, "rm", removed)
    weights = {row["path"]: row["duration_ms"] for row in data["files"]
               if row["path"] != removed}
    with pytest.raises(ShardPlanError):
        draft_manifest(repo, data["timing"], weights)

@pytest.mark.parametrize("relative,kind", [
    ("scripts/tests/nested/test_fifo.py", "fifo"),
    ("scripts/tests/test_directory.py", "directory"),
])
def test_nested_or_directory_test_entries_are_not_hidden(fixture_repo, relative, kind):
    import os

    repo, manifest, _ = fixture_repo
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    with pytest.raises(ShardPlanError):
        validate_manifest(manifest, repo)


def test_ignored_generated_tree_is_not_inspected(fixture_repo):
    import os

    repo, manifest, payload = fixture_repo
    (repo / ".gitignore").write_text("generated-cache/\n")
    cache = repo / "scripts/generated-cache"
    cache.mkdir()
    os.mkfifo(cache / "test_fifo.py")
    assert validate_manifest(manifest, repo) == payload


def test_staged_manifest_is_not_swallowed_by_json_ignore():
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "--no-index", "--quiet",
         ".github/ci/trusted-two-host-shards.json"])
    assert result.returncode == 1


def test_plan_refuses_source_state_drift(fixture_repo, monkeypatch):
    import trusted_ci_shards as module

    repo, manifest, _ = fixture_repo
    original = module._git
    status_calls = 0

    def drift(root, *args):
        nonlocal status_calls
        value = original(root, *args)
        if args == ("status", "--porcelain"):
            status_calls += 1
            if status_calls == 2:
                return value + "\n M scripts/tests/test_core.py"
        return value

    monkeypatch.setattr(module, "_git", drift)
    with pytest.raises(ShardPlanError, match="changed while planning"):
        build_plan(manifest, repo)
