"""Read-only Actions binding for staged portable halves and their acceptance."""
from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import trusted_ci_accepted_base as base
import trusted_ci_bundle as bundle
import trusted_ci_execution as execution
import trusted_ci_half as driver
import trusted_ci_shards as planning

TEMPLATE = ".github/ci/trusted-two-host-workflow.yml"
PREPARE = "Prepare portable CI validator"
HALF_STEP = "Run complete trusted half"
UPLOAD_HALF = "Publish trusted half evidence"
AGGREGATE_STEP = "Require complete portable CI success"
UPLOAD_ACCEPT = "Publish portable CI acceptance"
COMPUTE_LABELS = {"self-hosted","Linux","X64","c-models-ci","trusted-push","on","c-models-linux-complete"}
CONTROL_LABELS = {"self-hosted","Linux","X64","c-models-ci","trusted-push","on"}
REQUIRED = {
    "governance": (PREPARE,*base.REQUIRED_STEPS["governance"],"Platform-divergence CI backstop"),
    "trusted-shard (half-a)": ("Create venv and install dependencies",HALF_STEP,UPLOAD_HALF),
    "trusted-shard (half-b)": ("Create venv and install dependencies",HALF_STEP,UPLOAD_HALF),
    "trusted-linux": (PREPARE,AGGREGATE_STEP,UPLOAD_ACCEPT),
}
Api = Callable[[str],dict[str,Any]]
require = bundle.require
PREFIX = f"repos/{base.REPOSITORY}/actions"


def artifact_name(run_id: int, attempt: int, kind: str) -> str:
    require(base._positive(run_id) and base._positive(attempt)
            and kind in {*planning.HALF_IDS,"accept"}, "invalid artifact identity")
    return f"c-models-ci-r{run_id}-a{attempt}-{kind}"


def _source(repo: Path, head: str) -> None:
    require(base._sha(head) and base._git(repo,"rev-parse","HEAD") == head, "checkout differs from run")
    require(not base._git(repo,"status","--porcelain")
            and not base._git(repo,"for-each-ref","--format=%(refname)","refs/replace"),
            "dirty or replaced source denied")
    for name in ("GIT_DIR","GIT_WORK_TREE","GIT_INDEX_FILE","GIT_OBJECT_DIRECTORY",
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES","GIT_REPLACE_REF_BASE"):
        require(not os.environ.get(name), "alternate Git source environment denied")
    current = base._git(repo,"rev-parse",f"HEAD:{base.WORKFLOW_PATH}")
    staged = base._git(repo,"rev-parse",f"HEAD:{TEMPLATE}")
    require(current == staged, "portable workflow is not the active reviewed source")


def _run(api: Api, run_id: int, attempt: int, head: str, *, completed: bool) -> dict[str,Any]:
    run = api(f"{PREFIX}/runs/{run_id}")
    exact = api(f"{PREFIX}/runs/{run_id}/attempts/{attempt}")
    base._identity(run)
    base._identity(exact)
    require(base._projection(run,attempt=True) == base._projection(exact,attempt=True)
            and (run["id"],run["run_attempt"],run["head_sha"]) == (run_id,attempt,head)
            and run.get("event") in {"push","workflow_dispatch","schedule"}, "run/attempt binding differs")
    if completed:
        require(run.get("status") == "completed" and run.get("conclusion") == "success", "run not fully successful")
    else:
        require(run.get("status") == "in_progress" and run.get("conclusion") is None, "run no longer active")
    return run


def _rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise bundle.BundleError("expected object rows")
    return value


def _steps(job: dict[str,Any], required: tuple[str,...], active: str | None = None) -> None:
    rows = _rows(job.get("steps"))
    require(type(rows) is list and bool(rows), "job step evidence missing")
    names: dict[str, int] = {}
    numbers: set[int] = set()
    for row in rows:
        require(type(row.get("name")) is str and row["name"] not in names
                and base._positive(row.get("number")) and row["number"] not in numbers,
                "duplicate or malformed step")
        names[row["name"]] = row["number"]
        numbers.add(row["number"])
    require(set(required) <= names.keys(), "mandatory step missing")
    require([names[name] for name in required] == sorted(names[name] for name in required),
            "mandatory step order differs")
    active_number = names.get(active) if active is not None else None
    require(active is None or active in required, "unknown active step")
    for row in rows:
        if active_number is None or row["number"] < active_number:
            require(row.get("status") == "completed" and row.get("conclusion") == "success",
                    "unsuccessful earlier step")
        elif row["number"] == active_number:
            require(row.get("status") == "in_progress" and row.get("conclusion") is None,
                    "wrong active step")
        else:
            require(row.get("status") in {"queued","pending"} and row.get("conclusion") is None,
                    "future step is already active or complete")


def jobs(api: Api, run: dict[str,Any], *, completed: bool) -> dict[str,dict[str,Any]]:
    payload = api(f"{PREFIX}/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100")
    rows = _rows(payload.get("jobs"))
    require(type(rows) is list and type(payload.get("total_count")) is int
            and payload["total_count"] == len(rows) == len(REQUIRED)+len(base.PR_OPTIONAL_JOBS),
            "incomplete or unexpected job inventory")
    result: dict[str,dict[str,Any]] = {}
    ids: set[int] = set()
    for row in rows:
        require(type(row) is dict and type(row.get("name")) is str and row["name"] not in result
                and row["name"] in REQUIRED.keys() | base.PR_OPTIONAL_JOBS
                and base._positive(row.get("id")) and row["id"] not in ids, "duplicate or unknown job")
        require(type(row.get("run_id")) is int and type(row.get("run_attempt")) is int
                and row["run_id"] == run["id"] and row["run_attempt"] == run["run_attempt"]
                and row.get("head_sha") == run["head_sha"], "mixed job source or attempt")
        name = row["name"]; result[name] = row; ids.add(row["id"])
        if name in base.PR_OPTIONAL_JOBS:
            if name != "test-macos" or row.get("conclusion") == "skipped":
                require(row.get("status") == "completed" and row.get("conclusion") == "skipped"
                        and row.get("steps") == [], "PR/optional skip differs")
            elif completed:
                require(row.get("status") == "completed" and row.get("conclusion") == "success", "optional run failed")
            else:
                require(row.get("status") in {"queued","in_progress","completed"}
                        and row.get("conclusion") in {None,"success"}, "optional run failed")
            continue
        active = AGGREGATE_STEP if not completed and name == "trusted-linux" else None
        require(row.get("status") == ("in_progress" if active else "completed")
                and row.get("conclusion") == (None if active else "success"), "required job failed or nonterminal")
        require(base._positive(row.get("runner_id")) and type(row.get("runner_name")) is str
                and bool(row["runner_name"]), "provider runner identity missing")
        labels = row.get("labels")
        needed = COMPUTE_LABELS if name.startswith("trusted-shard") else CONTROL_LABELS
        require(type(labels) is list and all(type(label) is str for label in labels)
                and needed <= set(labels), "required capability labels missing")
        _steps(row,REQUIRED[name],active)
    require(set(result) == REQUIRED.keys() | base.PR_OPTIONAL_JOBS, "job inventory differs")
    return result


def _current_job(api: Api, run: dict[str,Any], half: str, runner_name: str) -> dict[str,Any]:
    payload = api(f"{PREFIX}/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100")
    rows = _rows(payload.get("jobs"))
    require(type(rows) is list and type(payload.get("total_count")) is int
            and payload["total_count"] == len(rows) <= 100, "current jobs page incomplete")
    named = [row for row in rows if type(row) is dict and row.get("name") == "trusted-shard ("+half+")"]
    require(len(named) == 1, "current half job ambiguous")
    job = named[0]
    require(type(job.get("run_id")) is int and type(job.get("run_attempt")) is int
            and job["run_id"] == run["id"] and job["run_attempt"] == run["run_attempt"]
            and job.get("head_sha") == run["head_sha"] and job.get("status") == "in_progress"
            and job.get("conclusion") is None and job.get("runner_name") == runner_name
            and base._positive(job.get("id")) and base._positive(job.get("runner_id"))
            and type(job.get("labels")) is list
            and all(type(label) is str for label in job["labels"])
            and COMPUTE_LABELS <= set(job["labels"]), "current job binding differs")
    _steps(job,REQUIRED[job["name"]],HALF_STEP)
    return job


def _projection(job: dict[str,Any]) -> dict[str,Any]:
    return {key:job.get(key) for key in ("id","name","run_id","run_attempt","head_sha","runner_id","runner_name")}


def _artifact(api: Api, run: dict[str,Any], kind: str, job: dict[str,Any]) -> dict[str,Any]:
    name = artifact_name(run["id"],run["run_attempt"],kind)
    page = api(f"{PREFIX}/runs/{run['id']}/artifacts?name={name}&per_page=100")
    require(type(page.get("total_count")) is int and page["total_count"] == 1
            and type(page.get("artifacts")) is list and len(page["artifacts"]) == 1, "artifact missing or ambiguous")
    listed = page["artifacts"][0]
    require(type(listed) is dict and base._positive(listed.get("id")), "artifact ID invalid")
    meta = api(f"{PREFIX}/artifacts/{listed['id']}")
    require(meta == listed and meta.get("name") == name and meta.get("expired") is False,
            "artifact changed, expired or wrongly named")
    source = meta.get("workflow_run")
    require(type(source) is dict and source.get("id") == run["id"]
            and source.get("head_sha") == run["head_sha"] and source.get("head_branch") == "main"
            and source.get("repository_id") == source.get("head_repository_id") == base.REPOSITORY_ID,
            "artifact workflow source differs")
    require(type(meta.get("size_in_bytes")) is int and 0 < meta["size_in_bytes"] <= bundle.MAX_TOTAL
            and type(meta.get("digest")) is str
            and re.fullmatch(r"sha256:[0-9a-f]{64}",meta["digest"]) is not None, "artifact size/digest missing")
    upload = UPLOAD_ACCEPT if kind == "accept" else UPLOAD_HALF
    steps = [step for step in job["steps"] if step["name"] == upload]
    require(len(steps) == 1, "artifact uploader step missing")
    start, finish = base._timestamp(steps[0].get("started_at")), base._timestamp(steps[0].get("completed_at"))
    created, updated = base._timestamp(meta.get("created_at")), base._timestamp(meta.get("updated_at"))
    require(start <= finish and start-timedelta(seconds=5) <= created <= updated <= finish+timedelta(seconds=5)
            and base._timestamp(meta.get("expires_at")) > updated, "artifact outside uploader interval")
    return meta


def _reference(meta: dict[str,Any]) -> dict[str,Any]:
    return {key:meta[key] for key in ("id","name","size_in_bytes","digest")}


def aggregate(repo: Path, run_id: int, attempt: int, head: str, api: Api,
              download: Callable[[int],bytes]) -> dict[str,Any]:
    """Accept complete current halves under the reviewed sole-uploader protocol."""
    _source(repo,head)
    before = _run(api,run_id,attempt,head,completed=False)
    job_rows = jobs(api,before,completed=False)
    ctx = bundle.context(repo,run_id,attempt)
    halves = {}; artifacts = {}
    for half in planning.HALF_IDS:
        job = job_rows["trusted-shard ("+half+")"]
        meta = _artifact(api,before,half,job)
        files = bundle.artifact_files(download(meta["id"]),meta)
        value = bundle.validate_half(files,ctx,half)
        producer = value["producer"]
        require((producer["job_id"],producer["runner_id"],producer["runner_name"])
                == (job["id"],job["runner_id"],job["runner_name"]), "producer/provider job identity differs")
        require(api(f"{PREFIX}/artifacts/{meta['id']}") == meta, "artifact changed during download")
        halves[half] = value; artifacts[half] = _reference(meta)
    bundle.validate_pair(halves)
    after = _run(api,run_id,attempt,head,completed=False)
    final_jobs = jobs(api,after,completed=False)
    require(base._projection(before) == base._projection(after)
            and {name:_projection(row) for name,row in job_rows.items()}
                == {name:_projection(row) for name,row in final_jobs.items()}, "run or jobs changed")
    _source(repo,head)
    return {"schema":"c-models.portable-ci.acceptance.v1","accepted_ci":True,
            "repository":base.REPOSITORY,"repository_id":base.REPOSITORY_ID,"workflow_id":base.WORKFLOW_ID,
            "workflow_path":base.WORKFLOW_PATH,"head_sha":head,"run_id":run_id,"attempt":attempt,
            "manifest_sha256":ctx["anchor"]["manifest_sha256"],"half_artifacts":artifacts,
            "jobs":{name:_projection(row) for name,row in job_rows.items() if name in REQUIRED},
            "producer_binding":"reviewed-sole-uploader-protocol-not-server-job-attestation"}


def completed_acceptance(repo: Path, run: dict[str,Any], api: Api,
                         download: Callable[[int],bytes]) -> dict[str,Any]:
    """Bind a completed reviewed aggregate to its immutable acceptance artifact.

    The successful reviewed aggregate performed full semantic validation. This
    consumer authenticates that recorded result and its exact source/jobs/input
    artifacts; it does not execute historical source or claim server-side job
    attestation. Missing/expired evidence cannot advance a governance baseline.
    """
    head, run_id, attempt = run["head_sha"], run["id"], run["run_attempt"]
    require(base.portable_workflow(repo,head), "candidate did not run the portable workflow")
    before = _run(api,run_id,attempt,head,completed=True)
    require(base._projection(before) == base._projection(run), "candidate identity changed")
    rows = jobs(api,before,completed=True)
    meta = _artifact(api,before,"accept",rows["trusted-linux"])
    raw = download(meta["id"])
    require(len(raw) == meta["size_in_bytes"] and "sha256:"+bundle.sha256(raw) == meta["digest"],
            "acceptance bytes differ from provider digest/size")
    files = bundle.decode_zip(raw)
    require(set(files) == {"accepted.json"}, "acceptance archive inventory differs")
    accepted = bundle._json(files["accepted.json"])
    # Hash exact Git blob bytes, never text stripped by the Git convenience API.
    proc = subprocess.run(["git","--no-replace-objects","cat-file","blob",
                           head+":.github/ci/trusted-two-host-shards.json"],
                          cwd=repo,capture_output=True,timeout=20,check=True)
    require(len(proc.stdout) <= execution.MAX_BYTES, "historical manifest exceeds limit")
    artifacts = {}
    for half in planning.HALF_IDS:
        half_meta = _artifact(api,before,half,rows["trusted-shard ("+half+")"])
        artifacts[half] = _reference(half_meta)
    expected = {"schema":"c-models.portable-ci.acceptance.v1","accepted_ci":True,
        "repository":base.REPOSITORY,"repository_id":base.REPOSITORY_ID,"workflow_id":base.WORKFLOW_ID,
        "workflow_path":base.WORKFLOW_PATH,"head_sha":head,"run_id":run_id,"attempt":attempt,
        "manifest_sha256":bundle.sha256(proc.stdout),"half_artifacts":artifacts,
        "jobs":{name:_projection(row) for name,row in rows.items() if name in REQUIRED},
        "producer_binding":"reviewed-sole-uploader-protocol-not-server-job-attestation"}
    require(accepted == expected and accepted.get("accepted_ci") is True
            and all(base._positive(accepted.get(key)) for key in ("repository_id","workflow_id","run_id","attempt")),
            "completed acceptance context differs")
    require(api(f"{PREFIX}/artifacts/{meta['id']}") == meta, "acceptance artifact changed")
    after = _run(api,run_id,attempt,head,completed=True)
    final_rows = jobs(api,after,completed=True)
    require(base._projection(before) == base._projection(after) and rows == final_rows,
            "completed run/jobs changed")
    return {"acceptance_artifact":_reference(meta),"manifest_sha256":expected["manifest_sha256"],
            "half_artifacts":artifacts}


def produce(repo: Path, half: str, output: Path, api_factory: Callable[[],Api]) -> dict[str,Any]:
    """Bind one active Actions job before and after the admitted driver."""
    require(half in planning.HALF_IDS, "unknown half")
    run_id, attempt = int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    head, runner_name = os.environ["GITHUB_SHA"], os.environ["RUNNER_NAME"]
    require(os.environ.get("GITHUB_JOB") == "trusted-shard"
            and os.environ.get("GITHUB_WORKFLOW_REF") ==
                base.REPOSITORY+"/"+base.WORKFLOW_PATH+"@refs/heads/main", "Actions context differs")
    _source(repo,head)
    api = api_factory()
    run = _run(api,run_id,attempt,head,completed=False)
    job = _current_job(api,run,half,runner_name)
    producer = {"schema_version":1,"run_id":run_id,"attempt":attempt,"head_sha":head,
        "repository_id":base.REPOSITORY_ID,"repository":base.REPOSITORY,"workflow_id":base.WORKFLOW_ID,
        "workflow_path":base.WORKFLOW_PATH,"job_id":job["id"],"job_name":job["name"],
        "runner_id":job["runner_id"],"runner_name":runner_name,"host":socket.gethostname(),
        "repo":str(repo.resolve()),"output":str(output.absolute())}
    result = driver.run_half(repo,repo/".github/ci/trusted-two-host-shards.json",half,output,
                              run_id=run_id,attempt=attempt)
    # A driver may run for hours: post-checks use a fresh bounded API client.
    api = api_factory()
    after = _run(api,run_id,attempt,head,completed=False)
    final_job = _current_job(api,after,half,runner_name)
    require(_projection(final_job) == _projection(job), "producer job changed")
    _source(repo,head)
    bundle.write_bundle(output,producer,output/"bundle.zip")
    require(result["status"] == "passed", "half failed; retained diagnostic bundle is not acceptance")
    return producer


class _NoFollow(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ArtifactApi(base.GitHubApi):
    """Pinned API GET plus one token-free, allowlisted artifact-storage download."""

    def __init__(self, token: str):
        super().__init__(token)
        self._deadline = time.monotonic()+600

    def download(self, artifact_id: int) -> bytes:
        require(base._positive(artifact_id), "invalid artifact ID")
        request = urllib.request.Request(f"https://api.github.com/{PREFIX}/artifacts/{artifact_id}/zip",
            headers={"Authorization":"Bearer "+self._token,"Accept":"application/vnd.github+json",
                     "X-GitHub-Api-Version":"2026-03-10"},method="GET")
        remaining = self._deadline-time.monotonic()
        require(remaining > 0,"artifact deadline expired")
        location = ""
        try:
            with urllib.request.build_opener(_NoFollow()).open(request,timeout=min(20,remaining)) as response:
                require(False,"artifact API did not return its storage redirect")
        except urllib.error.HTTPError as exc:
            try:
                require(exc.code == 302,"artifact redirect unavailable")
                location = exc.headers.get("Location","")
            finally:
                exc.close()
        parsed = urllib.parse.urlsplit(location)
        host = parsed.hostname or ""
        require(parsed.scheme == "https" and parsed.port in {None,443} and not parsed.username
                and not parsed.password and not parsed.fragment
                and (host.endswith(".blob.core.windows.net") or host == "objects.githubusercontent.com"),
                "artifact storage origin denied")
        # No bearer/header forwarding and no secondary redirects.
        remaining = self._deadline-time.monotonic()
        require(remaining > 0, "artifact deadline expired after redirect")
        storage_request = urllib.request.Request(location,method="GET")
        parts = []; size = 0
        with urllib.request.build_opener(base._NoRedirect()).open(storage_request,timeout=min(20,remaining)) as response:
            require(response.status == 200,"artifact download unsuccessful")
            while True:
                require(time.monotonic() < self._deadline,"artifact deadline exceeded")
                part = response.read1(min(65536,bundle.MAX_TOTAL+1-size))
                if not part:
                    break
                parts.append(part); size += len(part)
                require(size <= bundle.MAX_TOTAL,"artifact download exceeds limit")
        return b"".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("run-half","aggregate"))
    parser.add_argument("--half",choices=planning.HALF_IDS)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    try:
        token = os.environ.get("GH_TOKEN","")
        if args.operation == "run-half":
            require(args.half is not None,"half argument required")
            produce(args.repo,args.half,args.output,lambda:ArtifactApi(token))
        else:
            api = ArtifactApi(token)
            result = aggregate(args.repo,int(os.environ["GITHUB_RUN_ID"]),int(os.environ["GITHUB_RUN_ATTEMPT"]),
                               os.environ["GITHUB_SHA"],api,api.download)
            execution._write(args.output,result)
        return 0
    except (ValueError,OSError,KeyError,TypeError,base.AcceptedBaseError) as exc:
        print("portable CI denied: "+str(exc),file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
