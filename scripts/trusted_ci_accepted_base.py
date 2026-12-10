#!/usr/bin/env python3
"""Resolve a full-success main ancestor for accumulated trusted-CI governance."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request


REPOSITORY = "TonyRHouston/c-models"
REPOSITORY_ID = 1255176533
WORKFLOW_ID = 288100115
WORKFLOW_PATH = ".github/workflows/ci.yml"
BOOTSTRAP_RUN = 34384313656
BOOTSTRAP_SHA = "5e1ae59f8f3e417476b9ff41cb46bb697bd3cb35"
PORTABLE_TEMPLATE = ".github/ci/trusted-two-host-workflow.yml"
LEGACY_WORKFLOW_BLOB = "67306ab39d26da036d0d060c7e403de7d8f60079"
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
OPTIONAL_JOBS = frozenset({"pull-request-static", "pull-request-tests", "test-macos"})
PR_OPTIONAL_JOBS = OPTIONAL_JOBS | {"pull-request-shards"}
REQUIRED_STEPS = {
    "governance": (
        "Resolve governance comparison base",
        "Classify trusted family impact",
        "Docs integrity and append-only decision ledger",
        "Protected-path decision binding",
        "Validate staged Swan CI manifest",
    ),
    "test": (
        "Bind host package state", "Platform-divergence CI backstop",
        "Verify toolchain (gcc oracle + python)", "Verify GRPO Docker integration gate",
        "Create venv and install dependencies", "Repo-owned Pyright typecheck",
        "root tests (repo hooks + docs integrity)",
        "scripts core (shared contracts outside family oracle)",
        "gem_pipeline (training engine + model I/O)",
        "strict_c_pipeline (C data factory + real-gcc oracle + reward)",
        "english_meaning_pipeline (English reasoning factory)",
        "gem reference pipeline smoke (main.py end-to-end)",
        "c-strict logit-parity gate (PV-1 — strict, self-hosted only)",
        "Verify host package state remained stable",
    ),
    "trusted-linux": ("Require complete trusted Linux success",),
}
for _half in ("a", "b"):
    REQUIRED_STEPS[f"trusted-family ({_half}, swan-heavy)"] = (
        "Bind host package state", "Verify toolchain (gcc oracle + python)",
        "Verify trusted family prerequisites", "Create venv and install dependencies",
        "scripts family oracle", "Verify host package state remained stable",
    )
for _half in ("a", "b", "c", "d", "e", "f"):
    REQUIRED_STEPS[f"trusted-family ({_half}, maple-family)"] = (
        "Bind host package state", "Verify toolchain (gcc oracle + python)",
        "Verify trusted family prerequisites", "Create venv and install dependencies",
        "scripts family oracle", "Verify host package state remained stable",
    )

Api = Callable[[str], dict[str, Any]]


class AcceptedBaseError(ValueError):
    """Evidence is unavailable, inconsistent or insufficient for an accepted base."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AcceptedBaseError(message)


def _positive(value: Any) -> bool:
    return type(value) is int and value > 0


def _sha(value: Any) -> bool:
    return isinstance(value, str) and SHA_RE.fullmatch(value) is not None


def _timestamp(value: Any) -> datetime:
    _require(isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value) is not None,
        "invalid run timestamp")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise AcceptedBaseError("invalid run timestamp") from exc


def _identity(run: dict[str, Any]) -> None:
    _require(all(_positive(run.get(key)) for key in ("id", "run_attempt", "workflow_id")),
             "invalid run identity")
    _require(run["workflow_id"] == WORKFLOW_ID and run.get("path") == WORKFLOW_PATH,
             "wrong workflow identity")
    _require(run.get("head_branch") == "main" and _sha(run.get("head_sha")),
             "wrong main source identity")
    for key in ("repository", "head_repository"):
        repository = run.get(key)
        _require(isinstance(repository, dict) and repository.get("id") == REPOSITORY_ID
                 and repository.get("full_name") == REPOSITORY, "wrong repository identity")
    _timestamp(run.get("created_at"))


def _family_runner(workflow_source: str) -> str:
    """Select job names only after the caller has bound a reviewed workflow blob."""
    maple_rows = workflow_source.count("\n            runner: maple-family\n")
    if maple_rows:
        _require(maple_rows == 6 and
                 "\n            runner: swan-heavy\n" not in workflow_source,
                 "partial or mixed family routing schema")
        return "maple-family"
    return "swan-heavy"


def validate_jobs(
    run: dict[str, Any], payload: dict[str, Any], *, pr_shards: bool = False,
    family_runner: str = "swan-heavy",
) -> None:
    """Require complete, unmixed jobs and successful mandatory steps for one attempt."""
    _require(isinstance(family_runner, str) and
             family_runner in {"swan-heavy", "maple-family"},
             "unknown family routing schema")
    required_steps = {
        name: steps for name, steps in REQUIRED_STEPS.items()
        if name in {"governance", "test", "trusted-linux"}
        or name.endswith(f", {family_runner})")
    }
    optional = PR_OPTIONAL_JOBS if pr_shards else OPTIONAL_JOBS
    jobs = payload.get("jobs")
    count = payload.get("total_count")
    if not isinstance(jobs, list) or type(count) is not int or count != len(jobs):
        raise AcceptedBaseError("incomplete jobs page")
    _require(count == len(required_steps) + len(optional), "wrong job inventory")
    names: set[str] = set()
    ids: set[int] = set()
    for job in jobs:
        _require(isinstance(job, dict), "invalid job")
        name = job.get("name")
        job_id = job.get("id")
        _require(isinstance(name, str) and name not in names and
                 name in required_steps.keys() | optional, "duplicate or unknown job")
        _require(_positive(job_id) and job_id not in ids, "duplicate or invalid job ID")
        names.add(name)
        ids.add(job_id)
        _require(type(job.get("run_attempt")) is int and job["run_attempt"] == run["run_attempt"]
                 and type(job.get("run_id")) is int and job["run_id"] == run["id"]
                 and job.get("head_sha") == run["head_sha"], "mixed job source or attempt")
        _require(job.get("status") == "completed", "nonterminal job")
        steps = job.get("steps")
        _require(isinstance(steps, list), "missing step evidence")
        if name in optional:
            allowed = {"skipped", "success"} if name == "test-macos" else {"skipped"}
            _require(job.get("conclusion") in allowed, "unexpected optional job result")
            if job["conclusion"] == "skipped":
                _require(not steps, "skipped job has executed steps")
            continue
        _require(job.get("conclusion") == "success", "required job did not succeed")
        step_names: set[str] = set()
        for step in steps:
            _require(isinstance(step, dict), "invalid step")
            step_name = step.get("name")
            _require(isinstance(step_name, str) and step_name not in step_names,
                     "duplicate or invalid step")
            step_names.add(step_name)
            _require(step.get("status") == "completed" and step.get("conclusion") == "success",
                     "required job has an unsuccessful step")
        _require(set(required_steps[name]) <= step_names, "missing mandatory step")
    _require(names == required_steps.keys() | optional, "missing required jobs")


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", *args], cwd=repo,
            check=True, capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcceptedBaseError("Git source evidence unavailable") from exc
    return result.stdout.strip()


def _projection(run: dict[str, Any], *, attempt: bool = False) -> tuple[Any, ...]:
    fields = (
        "id", "run_attempt", "head_sha", "workflow_id", "path", "head_branch",
        "event", "status", "conclusion", "repository", "head_repository",
    )
    # Run creation and attempt creation are distinct GitHub timestamps.
    return tuple(run.get(key) for key in fields + (() if attempt else ("created_at",)))


def portable_workflow(repo: Path, head: str) -> bool:
    """Select the portable schema only when its committed template is active."""
    path = _git(repo, "ls-tree", "--name-only", head, "--", PORTABLE_TEMPLATE)
    if not path:
        return False
    _require(path == PORTABLE_TEMPLATE, "portable template tree differs")
    return _git(repo, "rev-parse", f"{head}:{WORKFLOW_PATH}") == _git(
        repo, "rev-parse", f"{head}:{PORTABLE_TEMPLATE}")


def resolve_base(
    repo: Path, head: str, current_run: int, current_attempt: int, event: str, api: Api,
    *, download: Callable[[int], bytes] | None = None,
) -> dict[str, Any]:
    """Select the nearest complete successful push on current main's first-parent path.

    Partial reruns, documentation-skip successes and unreviewed workflow schemas
    cannot advance this base. API errors never degrade to event.before or HEAD^.
    """
    _require(_sha(head) and _positive(current_run) and _positive(current_attempt),
             "invalid current source/run arguments")
    _require(event in {"push", "workflow_dispatch", "schedule"}, "unsupported event")
    _require(_git(repo, "rev-parse", "HEAD") == head, "checkout does not match event head")
    prefix = f"repos/{REPOSITORY}/actions"
    current_path = f"{prefix}/runs/{current_run}/attempts/{current_attempt}"
    current = api(current_path)
    _identity(current)
    _require((current["id"], current["run_attempt"], current["head_sha"], current.get("event"))
             == (current_run, current_attempt, head, event), "current run identity mismatch")
    created = _timestamp(current["created_at"])
    history = _git(repo, "rev-list", "--first-parent", "--max-count=20000", head).splitlines()
    _require(BOOTSTRAP_SHA in history and BOOTSTRAP_SHA != head,
             "reviewed bootstrap is not a strict first-parent ancestor")
    history = history[1:history.index(BOOTSTRAP_SHA) + 1]
    rank = {sha: index for index, sha in enumerate(history)}
    current_blob = _git(repo, "rev-parse", f"{head}:{WORKFLOW_PATH}")
    portable = portable_workflow(repo, head)
    reviewed_blobs = {LEGACY_WORKFLOW_BLOB, current_blob}
    candidates: dict[int, dict[str, Any]] = {}
    for page in range(1, 11):
        listing = api(f"{prefix}/workflows/{WORKFLOW_ID}/runs?branch=main&event=push"
                      f"&status=success&per_page=100&page={page}")
        rows = listing.get("workflow_runs")
        total = listing.get("total_count")
        if not isinstance(rows, list) or type(total) is not int or total < len(rows) or len(rows) > 100:
            raise AcceptedBaseError("invalid run listing")
        for row in rows:
            _require(isinstance(row, dict) and _positive(row.get("id")), "invalid run listing row")
            _require(row["id"] not in candidates, "duplicate run listing")
            candidates[row["id"]] = row
        if len(rows) < 100 or page * 100 >= total:
            break
    # The independently reviewed transition anchor is queried, never assumed green.
    if BOOTSTRAP_RUN not in candidates:
        anchor = api(f"{prefix}/runs/{BOOTSTRAP_RUN}")
        _identity(anchor)
        _require(anchor["id"] == BOOTSTRAP_RUN, "bootstrap run ID mismatch")
        candidates[BOOTSTRAP_RUN] = anchor
    ordered = sorted(candidates.values(), key=lambda row: (
        rank.get(str(row.get("head_sha")), len(rank)), -row["id"]))
    for listed in ordered:
        try:
            _identity(listed)
            _require(listed["id"] < current_run and listed["head_sha"] in rank
                     and listed.get("event") == "push"
                     and listed.get("status") == "completed"
                     and listed.get("conclusion") == "success"
                     and _timestamp(listed["created_at"]) <= created, "ineligible run")
            if listed["id"] == BOOTSTRAP_RUN:
                _require(listed["head_sha"] == BOOTSTRAP_SHA, "bootstrap source mismatch")
        except AcceptedBaseError:
            continue
        run_id = listed["id"]
        attempt = listed["run_attempt"]
        blob = _git(repo, "rev-parse", f"{listed['head_sha']}:{WORKFLOW_PATH}")
        if blob not in reviewed_blobs or (blob == LEGACY_WORKFLOW_BLOB and run_id != BOOTSTRAP_RUN):
            continue
        run_path = f"{prefix}/runs/{run_id}"
        before = api(run_path)
        exact = api(f"{run_path}/attempts/{attempt}")
        _identity(before)
        _identity(exact)
        _require(_projection(before) == _projection(listed)
                 and _projection(before, attempt=True) == _projection(exact, attempt=True),
                 "candidate run changed or attempt identity mismatched")
        jobs = api(f"{run_path}/attempts/{attempt}/jobs?per_page=100")
        acceptance = None
        try:
            if portable and blob == current_blob:
                if download is None:
                    raise AcceptedBaseError("portable artifact reader unavailable")
                # Dependency-free legacy execution stays unchanged. Only a reviewed
                # portable workflow prepares the validator dependencies.
                import trusted_ci_actions
                try:
                    acceptance = trusted_ci_actions.completed_acceptance(repo, exact, api, download)
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    raise AcceptedBaseError("portable acceptance evidence unavailable") from exc
            else:
                # The candidate workflow is already bound to an exact reviewed blob.
                # Historical bootstrap retains its original, smaller skip inventory.
                workflow_source = _git(repo, "show", f"{listed['head_sha']}:{WORKFLOW_PATH}")
                validate_jobs(exact, jobs, pr_shards=(
                    "\n  pull-request-shards:\n" in workflow_source),
                    family_runner=_family_runner(workflow_source))
        except AcceptedBaseError:
            continue
        after = api(run_path)
        _require(_projection(after) == _projection(before), "candidate changed during evidence read")
        _require(_git(repo, "rev-parse", "HEAD") == head, "checkout moved during evidence read")
        return {
            "schema": "c-models.ci-accepted-base.v1",
            "base": listed["head_sha"], "head": head,
            "run_id": run_id, "run_attempt": attempt, "workflow_blob": blob,
            "current_run": current_run, "current_attempt": current_attempt,
            **({"portable_acceptance": acceptance} if acceptance is not None else {}),
            "jobs_sha256": hashlib.sha256(json.dumps(
                jobs, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode()).hexdigest(),
        }
    raise AcceptedBaseError("no eligible full-success main ancestor; no parent fallback")


def decode_object(payload: bytes) -> dict[str, Any]:
    """Decode bounded API evidence without duplicate keys or nonfinite constants."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            _require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def constant(_: str) -> Any:
        raise AcceptedBaseError("nonfinite JSON constant")

    try:
        result = json.loads(payload, object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, ValueError) as exc:
        raise AcceptedBaseError("invalid API JSON") from exc
    _require(isinstance(result, dict), "API evidence must be an object")
    return result


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AcceptedBaseError("API redirect refused")


class GitHubApi:
    """Read-only, origin-pinned API client with bounded response/time and no redirects."""

    def __init__(self, token: str):
        _require(bool(token) and "\n" not in token and "\r" not in token, "missing API token")
        self._token = token
        self._deadline = time.monotonic() + 120
        self._opener = urllib.request.build_opener(_NoRedirect())

    def __call__(self, path: str) -> dict[str, Any]:
        _require(path.startswith(f"repos/{REPOSITORY}/actions/")
                 and re.fullmatch(r"[A-Za-z0-9_./?=&-]+", path) is not None
                 and ".." not in path, "invalid API path")
        remaining = self._deadline - time.monotonic()
        _require(remaining > 0, "API evidence deadline exceeded")
        request = urllib.request.Request("https://api.github.com/" + path, headers={
            "Authorization": "Bearer " + self._token,
            "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2026-03-10",
        }, method="GET")
        try:
            with self._opener.open(request, timeout=min(20, remaining)) as response:
                _require(response.status == 200, "API response was not successful")
                chunks: list[bytes] = []
                size = 0
                while True:
                    _require(time.monotonic() < self._deadline, "API evidence deadline exceeded")
                    chunk = response.read1(min(65536, 4 * 1024 * 1024 + 1 - size))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                    _require(size <= 4 * 1024 * 1024, "API evidence exceeds size limit")
                payload = b"".join(chunks)
        except (OSError, urllib.error.URLError) as exc:
            raise AcceptedBaseError("Actions API read failed; no fallback") from exc
        _require(len(payload) <= 4 * 1024 * 1024, "API evidence exceeds size limit")
        return decode_object(payload)


def main(argv: list[str] | None = None) -> int:
    """Write comparison outputs only after complete accepted-base evidence passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--head", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--run-attempt", type=int, required=True)
    parser.add_argument("--event", required=True)
    parser.add_argument("--github-env", type=Path)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)
    try:
        token = os.environ.get("GH_TOKEN", "")
        if portable_workflow(args.repo, args.head):
            from trusted_ci_actions import ArtifactApi
            client = ArtifactApi(token)
            receipt = resolve_base(args.repo, args.head, args.run_id, args.run_attempt,
                                   args.event, client, download=client.download)
        else:
            receipt = resolve_base(args.repo, args.head, args.run_id, args.run_attempt,
                                   args.event, GitHubApi(token))
        if args.github_env:
            with args.github_env.open("a", encoding="utf-8") as handle:
                handle.write(f"GOVERNANCE_BASE={receipt['base']}\n")
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as handle:
                handle.write(f"base={receipt['base']}\n")
        print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    except (AcceptedBaseError, OSError) as exc:
        print(f"accepted CI base failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
