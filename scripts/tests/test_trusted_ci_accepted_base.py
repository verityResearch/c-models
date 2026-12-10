"""Accepted-base evidence and coalesced-push regression tests."""
from copy import deepcopy
import io
import json
import urllib.error
from pathlib import Path
import subprocess

import pytest

import trusted_ci_accepted_base as target


SHA = "a" * 40
TIP = "b" * 40
BLOB = "c" * 40


def run_record(run_id=100, sha=SHA, attempt=1, **changes):
    value = {
        "id": run_id, "run_attempt": attempt, "workflow_id": target.WORKFLOW_ID,
        "path": target.WORKFLOW_PATH, "head_sha": sha, "head_branch": "main",
        "repository": {"id": target.REPOSITORY_ID, "full_name": target.REPOSITORY},
        "head_repository": {"id": target.REPOSITORY_ID, "full_name": target.REPOSITORY},
        "event": "push", "status": "completed", "conclusion": "success",
        "created_at": "2026-09-10T00:00:00Z",
    }
    value.update(changes)
    return value


def jobs_record(run, *, family_runner="swan-heavy"):
    jobs = []
    required_steps = {
        name: steps for name, steps in target.REQUIRED_STEPS.items()
        if name in {"governance", "test", "trusted-linux"}
        or name.endswith(f", {family_runner})")
    }
    for index, (name, required) in enumerate(required_steps.items(), 1):
        jobs.append({
            "id": index, "name": name, "run_id": run["id"],
            "run_attempt": run["run_attempt"], "head_sha": run["head_sha"],
            "status": "completed", "conclusion": "success",
            "steps": [
                {"name": step, "status": "completed", "conclusion": "success"}
                for step in required
            ],
        })
    for name in target.OPTIONAL_JOBS:
        jobs.append({
            "id": len(jobs) + 1, "name": name, "run_id": run["id"],
            "run_attempt": run["run_attempt"], "head_sha": run["head_sha"],
            "status": "completed", "conclusion": "skipped", "steps": [],
        })
    return {"total_count": len(jobs), "jobs": jobs}


def test_exact_complete_attempt_passes():
    run = run_record()
    target.validate_jobs(run, jobs_record(run))


def _maple_jobs_record(run, *, pr_shards=False):
    payload = jobs_record(run, family_runner="maple-family")
    if pr_shards:
        payload["jobs"].append({
            "id": 900, "name": "pull-request-shards", "run_id": run["id"],
            "run_attempt": run["run_attempt"], "head_sha": run["head_sha"],
            "status": "completed", "conclusion": "skipped", "steps": [],
        })
        payload["total_count"] += 1
    return payload


def test_maple_job_inventory_is_explicit_and_not_interchangeable():
    run = run_record()
    maple = _maple_jobs_record(run)
    target.validate_jobs(run, maple, family_runner="maple-family")
    with pytest.raises(target.AcceptedBaseError):
        target.validate_jobs(run, maple)
    with pytest.raises(target.AcceptedBaseError):
        target.validate_jobs(run, jobs_record(run), family_runner="maple-family")
    for job in maple["jobs"]:
        if job["name"] == "trusted-family (a, maple-family)":
            job["name"] = "trusted-family (a, swan-heavy)"
    with pytest.raises(target.AcceptedBaseError):
        target.validate_jobs(run, maple, family_runner="maple-family")


@pytest.mark.parametrize("source,expected", [
    ("legacy fixture", "swan-heavy"),
    ("\n            runner: maple-family\n" * 6, "maple-family"),
])
def test_family_runner_schema_comes_from_reviewed_workflow(source, expected):
    assert target._family_runner(source) == expected


@pytest.mark.parametrize("source", [
    "\n            runner: maple-family\n",
    "\n            runner: maple-family\n" * 2,
    "\n            runner: maple-family\n" * 6
    + "\n            runner: swan-heavy\n",
])
def test_family_runner_schema_refuses_partial_or_mixed_migration(source):
    with pytest.raises(target.AcceptedBaseError):
        target._family_runner(source)


@pytest.mark.parametrize("pr_shards", [False, True])
def test_current_maple_workflow_advances_base_with_exact_new_inventory(
    history, pr_shards,
):
    repo, _base, _middle, _head, api, _calls, records, listing = history
    (repo / target.WORKFLOW_PATH).write_text(
        "name: Maple routing fixture\njobs:\n"
        "  trusted-family:\n    strategy:\n      matrix:\n        include:\n"
        "          - shard: a\n            runner: maple-family\n"
        "          - shard: b\n            runner: maple-family\n"
        "          - shard: c\n            runner: maple-family\n"
        "          - shard: d\n            runner: maple-family\n"
        "          - shard: e\n            runner: maple-family\n"
        "          - shard: f\n            runner: maple-family\n"
        "    timeout-minutes: 90\n"
        + ("\n  pull-request-shards:\n    runs-on: ubuntu-latest\n"
           if pr_shards else ""))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Maple routing fixture")
    accepted = git(repo, "rev-parse", "HEAD")
    git(repo, "commit", "--allow-empty", "-qm", "next batch")
    head = git(repo, "rev-parse", "HEAD")
    records[200]["head_sha"] = head
    records[150] = run_record(150, accepted)
    listing.insert(0, records[150])

    def maple_api(path):
        if "/runs/150/attempts/1/jobs?" in path:
            return _maple_jobs_record(records[150], pr_shards=pr_shards)
        return api(path)

    receipt = target.resolve_base(repo, head, 200, 1, "push", maple_api)
    assert receipt["base"] == accepted
    assert receipt["run_id"] == 150


@pytest.mark.parametrize("mutation", [
    "missing", "duplicate", "extra", "wrong_sha", "wrong_attempt", "wrong_run",
    "bool_attempt", "not_terminal", "cancelled", "skipped", "neutral",
    "empty_steps", "missing_step", "duplicate_step", "skipped_step",
    "failed_step", "count", "bool_count", "duplicate_id", "pr_executed",
    "macos_failed",
])
@pytest.mark.parametrize("family_runner", ["swan-heavy", "maple-family"])
def test_incomplete_or_mixed_evidence_is_refused(mutation, family_runner):
    run = run_record()
    payload = (jobs_record(run) if family_runner == "swan-heavy"
               else _maple_jobs_record(run))
    job = payload["jobs"][0]
    if mutation == "missing":
        payload["jobs"].pop(0)
        payload["total_count"] -= 1
    elif mutation == "duplicate":
        payload["jobs"].append(deepcopy(job))
        payload["total_count"] += 1
    elif mutation == "extra":
        job["name"] = "trusted-shard (half-a)"
    elif mutation == "wrong_sha":
        job["head_sha"] = TIP
    elif mutation == "wrong_attempt":
        job["run_attempt"] = 2
    elif mutation == "wrong_run":
        job["run_id"] = 101
    elif mutation == "bool_attempt":
        job["run_attempt"] = True
    elif mutation == "not_terminal":
        job["status"] = "in_progress"
    elif mutation in {"cancelled", "skipped", "neutral"}:
        job["conclusion"] = mutation
    elif mutation == "empty_steps":
        job["steps"] = []
    elif mutation == "missing_step":
        job["steps"].pop()
    elif mutation == "duplicate_step":
        job["steps"].append(deepcopy(job["steps"][0]))
    elif mutation in {"skipped_step", "failed_step"}:
        job["steps"][0]["conclusion"] = mutation.split("_")[0]
    elif mutation == "count":
        payload["total_count"] += 1
    elif mutation == "bool_count":
        payload["total_count"] = True
    elif mutation == "duplicate_id":
        payload["jobs"][1]["id"] = job["id"]
    elif mutation == "pr_executed":
        next(j for j in payload["jobs"] if j["name"] == "pull-request-tests")["conclusion"] = "success"
    else:
        next(j for j in payload["jobs"] if j["name"] == "test-macos")["conclusion"] = "failure"
    with pytest.raises(target.AcceptedBaseError):
        target.validate_jobs(run, payload, family_runner=family_runner)


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, text=True, capture_output=True, check=True,
    ).stdout.strip()


@pytest.fixture
def history(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "CI Fixture")
    git(repo, "config", "user.email", "ci@example.invalid")
    workflow = repo / target.WORKFLOW_PATH
    workflow.parent.mkdir(parents=True)
    workflow.write_text("legacy fixture\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "accepted")
    base = git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(target, "BOOTSTRAP_SHA", base)
    monkeypatch.setattr(target, "BOOTSTRAP_RUN", 100)
    monkeypatch.setattr(target, "LEGACY_WORKFLOW_BLOB", git(repo, "rev-parse", f"HEAD:{target.WORKFLOW_PATH}"))
    protected = repo / "docs/project/monuments/fixture.md"
    protected.parent.mkdir(parents=True)
    protected.write_text("changed in superseded push\n")
    workflow.write_text("coalesced fixture\n")
    (repo / "code.py").write_text("raise RuntimeError('must not skip')\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "untested code and protected change")
    middle = git(repo, "rev-parse", "HEAD")
    (repo / "docs/note.md").write_text("docs only tip\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "docs")
    head = git(repo, "rev-parse", "HEAD")
    current = run_record(200, head, status="in_progress", conclusion=None,
                         created_at="2026-09-10T01:00:00Z")
    accepted = run_record(100, base)
    calls = []
    records = {100: accepted, 200: current}
    listing = [accepted]

    def api(path):
        calls.append(path)
        if "/runs?" in path:
            return {"total_count": len(listing), "workflow_runs": deepcopy(listing)}
        run_id = int(path.split("/runs/")[1].split("/")[0])
        record = records[run_id]
        if path.endswith("jobs?per_page=100"):
            return jobs_record(record)
        return deepcopy(record)

    return repo, base, middle, head, api, calls, records, listing


def resolve(history):
    repo, _, _, head, api, *_ = history
    return target.resolve_base(repo, head, 200, 1, "push", api)


def test_superseded_code_then_docs_retains_accumulated_governance(history):
    repo, base, middle, head, _, calls, *_ = history
    receipt = resolve(history)
    assert receipt["base"] == base
    assert receipt["base"] != middle
    changed = git(repo, "diff", "--name-only", receipt["base"], head).splitlines()
    assert "code.py" in changed
    assert "docs/project/monuments/fixture.md" in changed
    assert "docs/note.md" in changed
    assert any("/attempts/1/jobs?" in path for path in calls)
    assert not any("filter=latest" in path for path in calls)


def test_nearest_full_success_wins_not_api_order(history):
    _, base, middle, _, _, _, records, listing = history
    records[150] = run_record(150, middle)
    listing.append(records[150])
    assert resolve(history)["base"] == middle
    assert resolve(history)["base"] != base


def test_partial_rerun_cannot_advance_base(history):
    repo, base, middle, head, api, _, records, listing = history
    records[150] = run_record(150, middle, attempt=2)
    listing.append(records[150])

    def partial(path):
        payload = api(path)
        if "/runs/150/attempts/2/jobs?" in path:
            payload["jobs"] = payload["jobs"][:1]
            payload["total_count"] = 1
        return payload

    assert target.resolve_base(repo, head, 200, 1, "push", partial)["base"] == base


@pytest.mark.parametrize("field,value", [
    ("head_sha", TIP), ("head_branch", "feature"), ("event", "pull_request"),
    ("workflow_id", 1), ("path", ".github/workflows/other.yml"),
    ("repository", {"id": 1, "full_name": target.REPOSITORY}),
    ("head_repository", {"id": 1, "full_name": "attacker/fork"}),
    ("run_attempt", 2), ("id", 201), ("created_at", "invalid"),
])
def test_current_run_identity_must_match(history, field, value):
    history[6][200][field] = value
    with pytest.raises(target.AcceptedBaseError):
        resolve(history)


@pytest.mark.parametrize("field,value", [
    ("conclusion", "failure"), ("status", "in_progress"), ("event", "pull_request"),
    ("head_branch", "feature"), ("workflow_id", 1),
    ("path", ".github/workflows/other.yml"), ("run_attempt", True),
    ("created_at", "2026-09-10T02:00:00Z"),
    ("head_repository", {"id": 1, "full_name": "attacker/fork"}),
])
def test_no_invalid_baseline_fallback(history, field, value):
    history[6][100][field] = value
    with pytest.raises(target.AcceptedBaseError):
        resolve(history)


def test_api_failure_is_fatal_not_a_parent_fallback(history):
    repo, _, _, head, api, *_ = history

    def unavailable(path):
        if "/jobs?" in path:
            raise target.AcceptedBaseError("API unavailable")
        return api(path)

    with pytest.raises(target.AcceptedBaseError, match="API unavailable"):
        target.resolve_base(repo, head, 200, 1, "push", unavailable)


def test_changed_attempt_between_observations_is_refused(history):
    repo, _, _, head, api, *_ = history
    count = 0

    def racing(path):
        nonlocal count
        payload = api(path)
        if path.endswith("/runs/100"):
            count += 1
            if count == 2:
                payload["run_attempt"] = 2
        return payload

    with pytest.raises(target.AcceptedBaseError):
        target.resolve_base(repo, head, 200, 1, "push", racing)


def test_unknown_workflow_schema_cannot_advance_base(history):
    repo, base, _, head, api, _, records, listing = history
    # Unknown historical profiles cannot establish coverage just by job names.
    git(repo, "checkout", "-q", "-b", "alien", base)
    (repo / target.WORKFLOW_PATH).write_text("different unchecked profile\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "other schema")
    alien = git(repo, "rev-parse", "HEAD")
    records[150] = run_record(150, alien)
    listing.append(records[150])
    git(repo, "checkout", "-q", head)
    assert target.resolve_base(repo, head, 200, 1, "push", api)["base"] == base


@pytest.mark.parametrize("payload", [
    b'{"a":1,"a":2}', b'{"a":NaN}', b'[]', b'not json',
])
def test_api_json_is_strict(payload):
    with pytest.raises(target.AcceptedBaseError):
        target.decode_object(payload)


def test_no_output_on_failed_cli(tmp_path, monkeypatch):
    env_output = tmp_path / "env"
    job_output = tmp_path / "output"
    monkeypatch.setenv("GH_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setattr(target, "resolve_base", lambda *args: (_ for _ in ()).throw(target.AcceptedBaseError("refused")))
    assert target.main([
        "--head", TIP, "--run-id", "200", "--run-attempt", "1", "--event", "push",
        "--github-env", str(env_output), "--github-output", str(job_output),
    ]) == 1
    assert not env_output.exists()
    assert not job_output.exists()

def test_documentation_skip_success_does_not_advance_base(history):
    repo, base, middle, head, api, _, records, listing = history
    records[150] = run_record(150, middle)
    listing.append(records[150])

    def skipped(path):
        result = api(path)
        if "/runs/150/" in path and "/jobs?" in path:
            for job in result["jobs"]:
                if job["name"].startswith("trusted-family"):
                    job.update(conclusion="skipped", steps=[])
        return result

    assert target.resolve_base(repo, head, 200, 1, "push", skipped)["base"] == base


def test_unknown_on_main_workflow_profile_cannot_advance_base(history):
    repo, base, _, _, _, _, records, listing = history
    git(repo, "checkout", "-qb", "profile-chain", base)
    workflow = repo / target.WORKFLOW_PATH
    workflow.write_text("unreviewed intermediary profile\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "unknown profile")
    middle = git(repo, "rev-parse", "HEAD")
    workflow.write_text("current reviewed fixture\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "current")
    head = git(repo, "rev-parse", "HEAD")
    records[150] = run_record(150, middle)
    records[200]["head_sha"] = head
    listing.append(records[150])
    assert target.resolve_base(repo, head, 200, 1, "push", history[4])["base"] == base


def test_legacy_profile_is_only_accepted_for_reviewed_bootstrap(history):
    repo, base, _, _, api, _, records, listing = history
    git(repo, "checkout", "-qb", "legacy-chain", base)
    (repo / "note").write_text("another legacy run\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "legacy run not reviewed")
    middle = git(repo, "rev-parse", "HEAD")
    (repo / target.WORKFLOW_PATH).write_text("new profile\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "coalescing")
    head = git(repo, "rev-parse", "HEAD")
    records[150] = run_record(150, middle)
    records[200]["head_sha"] = head
    listing.append(records[150])
    assert target.resolve_base(repo, head, 200, 1, "push", api)["base"] == base


def test_run_list_is_paginated_and_duplicate_pages_deny(history):
    repo, _, _, head, api, *_ = history
    calls = []

    def listing(path):
        calls.append(path)
        if "/runs?" in path:
            page = int(path.rsplit("page=", 1)[1])
            if page == 1:
                return {"total_count": 101, "workflow_runs": [run_record(i + 300) for i in range(100)]}
            return {"total_count": 101, "workflow_runs": [run_record(300)]}
        return api(path)

    with pytest.raises(target.AcceptedBaseError, match="duplicate"):
        target.resolve_base(repo, head, 200, 1, "push", listing)
    assert any("page=2" in path for path in calls)


@pytest.mark.parametrize("bad", [{"jobs": None}, {"total_count": 8, "jobs": None}])
def test_malformed_jobs_raise_a_bounded_denial(bad):
    with pytest.raises(target.AcceptedBaseError):
        target.validate_jobs(run_record(), bad)


@pytest.mark.parametrize("bad", [{"total_count": 0}, {"total_count": False, "workflow_runs": []}])
def test_malformed_listing_denies(history, bad):
    def api(path):
        return bad if "/runs?" in path else history[4](path)
    with pytest.raises(target.AcceptedBaseError):
        target.resolve_base(history[0], history[3], 200, 1, "push", api)


class Response(io.BytesIO):
    status = 200


class Opener:
    def __init__(self, payload=b'{"ok":true}', error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error:
            raise self.error
        return Response(self.payload)


def test_api_is_get_only_pinned_and_token_is_not_output(capsys):
    api = target.GitHubApi("synthetic-secret")
    opener = Opener()
    api._opener = opener
    assert api(f"repos/{target.REPOSITORY}/actions/runs/1") == {"ok": True}
    request, timeout = opener.calls[0]
    assert request.method == "GET"
    assert request.full_url == f"https://api.github.com/repos/{target.REPOSITORY}/actions/runs/1"
    assert request.get_header("Authorization") == "Bearer synthetic-secret"
    assert 0 < timeout <= 20
    assert not capsys.readouterr().out


@pytest.mark.parametrize("path", [
    "https://attacker.invalid/", "//attacker.invalid", "repos/attacker/fork/actions/runs",
    f"repos/{target.REPOSITORY}/actions/../runs", f"repos/{target.REPOSITORY}/actions/runs\n",
])
def test_api_rejects_off_origin_and_unsafe_paths(path):
    api = target.GitHubApi("synthetic")
    opener = Opener()
    api._opener = opener
    with pytest.raises(target.AcceptedBaseError):
        api(path)
    assert opener.calls == []


def test_api_redirects_are_denied():
    with pytest.raises(target.AcceptedBaseError, match="redirect"):
        target._NoRedirect().redirect_request(None, None, 302, "", {}, "https://attacker.invalid/")


@pytest.mark.parametrize("failure", ["size", "timeout", "deadline", "http"])
def test_api_failure_controls(failure):
    api = target.GitHubApi("synthetic")
    opener = Opener()
    if failure == "size":
        opener.payload = b" " * (4 * 1024 * 1024 + 1)
    elif failure == "timeout":
        opener.error = TimeoutError("synthetic timeout")
    elif failure == "deadline":
        api._deadline = 0
    else:
        opener.error = urllib.error.HTTPError("safe", 403, "denied", {}, None)
    api._opener = opener
    with pytest.raises(target.AcceptedBaseError):
        api(f"repos/{target.REPOSITORY}/actions/runs/1")


def test_cli_success_emits_only_bound_base(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(target, "portable_workflow", lambda *args: False)
    monkeypatch.setenv("GH_TOKEN", "synthetic")
    monkeypatch.setattr(target, "resolve_base", lambda *args: {"base": SHA})
    env = tmp_path / "env"
    output = tmp_path / "output"
    assert target.main([
        "--head", TIP, "--run-id", "200", "--run-attempt", "1", "--event", "push",
        "--github-env", str(env), "--github-output", str(output),
    ]) == 0
    assert env.read_text() == f"GOVERNANCE_BASE={SHA}\n"
    assert output.read_text() == f"base={SHA}\n"
    assert json.loads(capsys.readouterr().out) == {"base": SHA}

def test_attempt_creation_timestamp_is_not_run_creation_identity(history):
    repo, base, _, head, api, *_ = history

    def observed_api_shape(path):
        result = api(path)
        # GitHub observed run34395358464 attempt1 one second after run creation.
        if path.endswith("/runs/100/attempts/1"):
            result["created_at"] = "2026-09-10T00:00:01Z"
        return result

    receipt = target.resolve_base(repo, head, 200, 1, "push", observed_api_shape)
    assert receipt["base"] == base


def test_pr_split_inventory_is_exact_and_versioned():
    run = run_record()
    original = jobs_record(run)
    target.validate_jobs(run, original)
    with pytest.raises(target.AcceptedBaseError, match="inventory"):
        target.validate_jobs(run, original, pr_shards=True)
    expanded = deepcopy(original)
    expanded["jobs"].append({
        "id": 900, "name": "pull-request-shards", "run_id": run["id"],
        "run_attempt": run["run_attempt"], "head_sha": run["head_sha"],
        "status": "completed", "conclusion": "skipped", "steps": [],
    })
    expanded["total_count"] += 1
    target.validate_jobs(run, expanded, pr_shards=True)
    with pytest.raises(target.AcceptedBaseError, match="inventory"):
        target.validate_jobs(run, expanded)
    expanded["jobs"][-1]["conclusion"] = "success"
    with pytest.raises(target.AcceptedBaseError, match="optional"):
        target.validate_jobs(run, expanded, pr_shards=True)
