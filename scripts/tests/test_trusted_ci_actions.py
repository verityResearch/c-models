"""Actions protocol controls; provider transport is synthetic, half Python processes are real."""
import copy
import io
import json
import urllib.error

import pytest

import trusted_ci_actions as actions
from test_trusted_ci_bundle import golden, zip_bytes

base, bundle = actions.base, actions.bundle


def steps(names, active=None):
    rows = []
    for number, name in enumerate(names, 1):
        state = "completed" if active is None or number < names.index(active)+1 else (
            "in_progress" if name == active else "pending")
        rows.append({"number":number,"name":name,"status":state,
                     "conclusion":"success" if state == "completed" else None,
                     "started_at":"2026-09-11T03:00:00Z",
                     "completed_at":"2026-09-11T03:30:00Z" if state == "completed" else None})
    return rows


class Evidence:
    def __init__(self, golden):
        self.root = golden["root"]
        head = golden["context"]["anchor"]["source_commit"]
        self.run = {"id":73,"run_attempt":2,"workflow_id":base.WORKFLOW_ID,
            "path":base.WORKFLOW_PATH,"head_branch":"main","head_sha":head,
            "event":"push","status":"in_progress","conclusion":None,
            "created_at":"2026-09-11T02:00:00Z"}
        for key in ("repository","head_repository"):
            self.run[key] = {"id":base.REPOSITORY_ID,"full_name":base.REPOSITORY}
        self.rows = []
        names = ["trusted-shard (half-a)","trusted-shard (half-b)","governance","trusted-linux"]
        for number, name in enumerate(names, 1):
            active = actions.AGGREGATE_STEP if name == "trusted-linux" else None
            self.rows.append({"id":number,"name":name,"run_id":73,"run_attempt":2,"head_sha":head,
                "status":"in_progress" if active else "completed","conclusion":None if active else "success",
                "runner_id":number,"runner_name":"literal-runner-"+str(number),
                "labels":sorted(actions.COMPUTE_LABELS if number < 3 else actions.CONTROL_LABELS),
                "steps":steps(actions.REQUIRED[name],active)})
        for number, name in enumerate(sorted(base.PR_OPTIONAL_JOBS), 5):
            self.rows.append({"id":number,"name":name,"run_id":73,"run_attempt":2,"head_sha":head,
                              "status":"completed","conclusion":"skipped","steps":[]})
        self.artifacts, self.bytes = {}, {}
        for number, half in enumerate(actions.planning.HALF_IDS, 1):
            raw = zip_bytes({"bundle.zip":zip_bytes(golden["files"][half])})
            self.bytes[number] = raw
            self.artifacts[number] = {"id":number,"name":actions.artifact_name(73,2,half),
                "size_in_bytes":len(raw),"digest":"sha256:"+bundle.sha256(raw),"expired":False,
                "created_at":"2026-09-11T03:20:00Z","updated_at":"2026-09-11T03:20:00Z",
                "expires_at":"2026-12-01T00:00:00Z",
                "workflow_run":{"id":73,"head_sha":head,"head_branch":"main",
                               "repository_id":base.REPOSITORY_ID,"head_repository_id":base.REPOSITORY_ID}}
        self.calls = []
        self.mutate = lambda path: None

    def __call__(self, path):
        self.calls.append(path)
        self.mutate(path)
        prefix = actions.PREFIX
        if path in {prefix+"/runs/73",prefix+"/runs/73/attempts/2"}:
            return copy.deepcopy(self.run)
        if path == prefix+"/runs/73/attempts/2/jobs?per_page=100":
            return {"total_count":len(self.rows),"jobs":copy.deepcopy(self.rows)}
        if path.startswith(prefix+"/runs/73/artifacts?name="):
            name = path.split("name=",1)[1].split("&",1)[0]
            rows = [row for row in self.artifacts.values() if row["name"] == name]
            return {"total_count":len(rows),"artifacts":copy.deepcopy(rows)}
        if path.startswith(prefix+"/artifacts/"):
            return copy.deepcopy(self.artifacts[int(path.rsplit("/",1)[1])])
        raise AssertionError(path)

    def accept(self):
        return actions.aggregate(self.root,73,2,self.run["head_sha"],self,self.bytes.__getitem__)


@pytest.fixture
def evidence(golden):
    return Evidence(golden)


def test_complete_real_bundles_bind_to_one_live_aggregate(evidence):
    result = evidence.accept()
    assert result["accepted_ci"] is True
    assert set(result["half_artifacts"]) == {"half-a","half-b"}
    assert set(result["jobs"]) == set(actions.REQUIRED)
    assert result["producer_binding"] == "reviewed-sole-uploader-protocol-not-server-job-attestation"


@pytest.mark.parametrize("mutation", [
    "missing_job","duplicate_job","mixed_attempt","mixed_source","wrong_runner","missing_label",
    "missing_step","failed_step","pending_prerequisite","future_completed","step_order",
    "missing_artifact","duplicate_artifact","expired","wrong_digest","wrong_size","wrong_bytes",
    "artifact_source","artifact_run","artifact_branch","artifact_repository","artifact_time",
    "finished_aggregate","finished_run",
])
def test_incomplete_or_mixed_evidence_denies(evidence, mutation):
    job = evidence.rows[0]
    aggregate = evidence.rows[3]
    meta = evidence.artifacts[1]
    if mutation == "missing_job": evidence.rows.pop()
    elif mutation == "duplicate_job": evidence.rows[-1] = copy.deepcopy(job)
    elif mutation == "mixed_attempt": job["run_attempt"] = 1
    elif mutation == "mixed_source": job["head_sha"] = "b"*40
    elif mutation == "wrong_runner": job["runner_id"] = 99
    elif mutation == "missing_label": job["labels"].remove("c-models-linux-complete")
    elif mutation == "missing_step": job["steps"].pop()
    elif mutation == "failed_step": job["steps"][0]["conclusion"] = "failure"
    elif mutation == "pending_prerequisite":
        aggregate["steps"][0].update(status="pending",conclusion=None)
    elif mutation == "future_completed":
        aggregate["steps"][-1].update(status="completed",conclusion="success")
    elif mutation == "step_order":
        job["steps"][0]["number"],job["steps"][-1]["number"] = (
            job["steps"][-1]["number"],job["steps"][0]["number"])
    elif mutation == "missing_artifact": evidence.artifacts.pop(1)
    elif mutation == "duplicate_artifact": evidence.artifacts[9] = copy.deepcopy(meta)
    elif mutation == "expired": meta["expired"] = True
    elif mutation == "wrong_digest": meta["digest"] = "sha256:"+"0"*64
    elif mutation == "wrong_size": meta["size_in_bytes"] += 1
    elif mutation == "wrong_bytes": evidence.bytes[1] += b"corrupt"
    elif mutation == "artifact_source": meta["workflow_run"]["head_sha"] = "b"*40
    elif mutation == "artifact_run": meta["workflow_run"]["id"] = 74
    elif mutation == "artifact_branch": meta["workflow_run"]["head_branch"] = "feature"
    elif mutation == "artifact_repository": meta["workflow_run"]["head_repository_id"] = 1
    elif mutation == "artifact_time": meta["created_at"] = "2026-09-11T01:00:00Z"
    elif mutation == "finished_aggregate": aggregate.update(status="completed",conclusion="success")
    else: evidence.run.update(status="completed",conclusion="success")
    with pytest.raises((bundle.BundleError,base.AcceptedBaseError)):
        evidence.accept()


@pytest.mark.parametrize("mutation", ["run","runner","artifact"])
def test_post_download_race_denies(evidence, mutation):
    def mutate(path):
        count = evidence.calls.count(path)
        if mutation == "run" and path.endswith("/runs/73") and count == 2:
            evidence.run["run_attempt"] = 3
        elif mutation == "runner" and path.endswith("/jobs?per_page=100") and count == 2:
            evidence.rows[0]["runner_name"] = "changed"
        elif mutation == "artifact" and path.endswith("/artifacts/1") and count == 2:
            evidence.artifacts[1]["id"] = 99
    evidence.mutate = mutate
    with pytest.raises((bundle.BundleError,base.AcceptedBaseError)):
        evidence.accept()


def test_completed_validation_requires_terminal_aggregate(evidence):
    with pytest.raises(bundle.BundleError):
        actions.jobs(evidence,evidence.run,completed=True)
    evidence.rows[3].update(status="completed",conclusion="success",
                           steps=steps(actions.REQUIRED["trusted-linux"]))
    assert len(actions.jobs(evidence,evidence.run,completed=True)) == 8


def test_current_producer_requires_successful_earlier_steps(evidence):
    job = evidence.rows[0]
    job.update(status="in_progress",conclusion=None,
               steps=steps(actions.REQUIRED[job["name"]],actions.HALF_STEP))
    assert actions._current_job(evidence,evidence.run,"half-a",job["runner_name"])["id"] == 1
    job["steps"][0].update(status="pending",conclusion=None)
    with pytest.raises(bundle.BundleError):
        actions._current_job(evidence,evidence.run,"half-a",job["runner_name"])


class Response(io.BytesIO):
    status = 200
    def read1(self, size):
        return self.read(size)


def download_openers(monkeypatch, location, raw=b"archive", status=302):
    calls = []
    class Opener:
        def __init__(self, handler): self.handler = handler
        def open(self, request, timeout):
            calls.append((request,timeout,self.handler))
            if request.full_url.startswith("https://api.github.com/"):
                raise urllib.error.HTTPError(request.full_url,status,"synthetic",
                                             {"Location":location},io.BytesIO())
            return Response(raw)
    monkeypatch.setattr(actions.urllib.request,"build_opener",lambda handler: Opener(handler))
    return calls


def test_artifact_redirect_never_forwards_api_bearer(monkeypatch):
    calls = download_openers(monkeypatch,"https://fixture.blob.core.windows.net/archive?sig=literal")
    assert actions.ArtifactApi("literal-test-token").download(1) == b"archive"
    assert calls[0][0].get_header("Authorization") == "Bearer literal-test-token"
    assert calls[1][0].get_header("Authorization") is None
    assert isinstance(calls[1][2],base._NoRedirect)
    with pytest.raises(base.AcceptedBaseError):
        calls[1][2].redirect_request(None,None,302,"",{},"https://elsewhere.invalid/")


@pytest.mark.parametrize("location", [
    "http://fixture.blob.core.windows.net/archive",
    "https://fixture.blob.core.windows.net.evil.invalid/archive",
    "https://user:password@fixture.blob.core.windows.net/archive",
    "https://fixture.blob.core.windows.net:444/archive",
    "https://fixture.blob.core.windows.net/archive#fragment",
    "https://api.github.com/archive","file:///tmp/archive","",
])
def test_artifact_storage_origin_is_allowlisted(monkeypatch, location):
    calls = download_openers(monkeypatch,location)
    with pytest.raises(bundle.BundleError):
        actions.ArtifactApi("literal-test-token").download(1)
    assert len(calls) == 1


@pytest.mark.parametrize("status", [301,307,403,404,410])
def test_artifact_api_errors_do_not_fallback(monkeypatch, status):
    calls = download_openers(monkeypatch,"https://fixture.blob.core.windows.net/archive",status=status)
    with pytest.raises(bundle.BundleError):
        actions.ArtifactApi("literal-test-token").download(1)
    assert len(calls) == 1


def test_artifact_transport_size_and_deadline_are_bounded(monkeypatch):
    calls = download_openers(monkeypatch,"https://fixture.blob.core.windows.net/archive",raw=b"12345")
    monkeypatch.setattr(bundle,"MAX_TOTAL",4)
    with pytest.raises(bundle.BundleError,match="limit"):
        actions.ArtifactApi("literal-test-token").download(1)
    api = actions.ArtifactApi("literal-test-token")
    api._deadline = 0
    previous = len(calls)
    with pytest.raises(bundle.BundleError,match="deadline"):
        api.download(1)
    assert len(calls) == previous


@pytest.fixture
def completed_evidence(evidence):
    accepted = evidence.accept()
    evidence.run.update(status="completed",conclusion="success")
    evidence.rows[3].update(status="completed",conclusion="success",
                           steps=steps(actions.REQUIRED["trusted-linux"]))
    raw = zip_bytes({"accepted.json":json.dumps(accepted).encode()})
    meta = copy.deepcopy(evidence.artifacts[1])
    meta.update(id=3,name=actions.artifact_name(73,2,"accept"),
                size_in_bytes=len(raw),digest="sha256:"+bundle.sha256(raw))
    evidence.artifacts[3], evidence.bytes[3] = meta, raw
    return evidence, accepted


def test_completed_acceptance_binds_prior_aggregate_bytes(completed_evidence):
    evidence, accepted = completed_evidence
    result = actions.completed_acceptance(evidence.root,evidence.run,evidence,evidence.bytes.__getitem__)
    assert result["acceptance_artifact"] == actions._reference(evidence.artifacts[3])
    assert result["manifest_sha256"] == accepted["manifest_sha256"]


@pytest.mark.parametrize("mutation", [
    "missing_acceptance","expired_acceptance","acceptance_digest","extra_archive_file",
    "schema","accepted","head","run","attempt","manifest","jobs","half_reference","extra_key",
    "partial_rerun","live_aggregate","changed_artifact",
])
def test_completed_base_cannot_reuse_incomplete_acceptance(completed_evidence, mutation):
    evidence, accepted = completed_evidence
    if mutation == "missing_acceptance": evidence.artifacts.pop(3)
    elif mutation == "expired_acceptance": evidence.artifacts[3]["expired"] = True
    elif mutation == "acceptance_digest": evidence.artifacts[3]["digest"] = "sha256:"+"0"*64
    elif mutation == "partial_rerun": evidence.rows[0]["run_attempt"] = 1
    elif mutation == "live_aggregate": evidence.rows[3].update(status="in_progress",conclusion=None)
    elif mutation == "changed_artifact": evidence.artifacts[1]["digest"] = "sha256:"+"0"*64
    else:
        if mutation == "schema": accepted["schema"] = "legacy"
        elif mutation == "accepted": accepted["accepted_ci"] = False
        elif mutation == "head": accepted["head_sha"] = "b"*40
        elif mutation == "run": accepted["run_id"] += 1
        elif mutation == "attempt": accepted["attempt"] += 1
        elif mutation == "manifest": accepted["manifest_sha256"] = "0"*64
        elif mutation == "jobs": accepted["jobs"]["governance"]["id"] = 99
        elif mutation == "half_reference": accepted["half_artifacts"]["half-a"]["id"] = 99
        elif mutation == "extra_key": accepted["extra"] = True
        files = {"accepted.json":json.dumps(accepted).encode()}
        if mutation == "extra_archive_file": files["unexpected"] = b"no"
        raw = zip_bytes(files)
        evidence.bytes[3] = raw
        evidence.artifacts[3].update(size_in_bytes=len(raw),digest="sha256:"+bundle.sha256(raw))
    with pytest.raises((bundle.BundleError,base.AcceptedBaseError)):
        actions.completed_acceptance(evidence.root,evidence.run,evidence,evidence.bytes.__getitem__)


from test_trusted_ci_accepted_base import history, git, run_record


@pytest.mark.parametrize("available", [True,False])
def test_legacy_to_portable_resolution_is_explicit(history, monkeypatch, available):
    repo, bootstrap, _, _, legacy_api, _, records, listing = history
    template = repo/base.PORTABLE_TEMPLATE
    template.parent.mkdir(parents=True)
    template.write_bytes((repo/base.WORKFLOW_PATH).read_bytes())
    git(repo,"add",".")
    git(repo,"commit","-qm","activate literal portable schema")
    candidate = git(repo,"rev-parse","HEAD")
    records[150] = run_record(150,candidate)
    listing.append(records[150])
    (repo/"docs/note.md").write_text("later portable push\n")
    git(repo,"add",".")
    git(repo,"commit","-qm","next portable source")
    head = git(repo,"rev-parse","HEAD")
    records[200]["head_sha"] = head
    called = []
    def validate(root, run, api, download):
        called.append(run["head_sha"])
        assert run["head_sha"] == candidate
        assert download(1) == b"literal transport"
        if not available:
            raise bundle.BundleError("expired acceptance")
        return {"literal":"separate full consumer tests cover byte authentication"}
    monkeypatch.setattr(actions,"completed_acceptance",validate)
    receipt = base.resolve_base(repo,head,200,1,"push",legacy_api,download=lambda _: b"literal transport")
    assert called == [candidate]
    assert receipt["base"] == (candidate if available else bootstrap)
    assert ("portable_acceptance" in receipt) is available


def test_inactive_template_cannot_select_portable_schema(history):
    repo, _, _, head, *_ = history
    assert not base.portable_workflow(repo,head)
    template = repo/base.PORTABLE_TEMPLATE
    template.parent.mkdir(parents=True)
    template.write_text("staged but not active\n")
    git(repo,"add",".")
    git(repo,"commit","-qm","inactive portable fixture")
    assert not base.portable_workflow(repo,git(repo,"rev-parse","HEAD"))

def _assert_rollout_schema(active, staged, active_bytes, staged_bytes):
    portable = {"governance", "trusted-shard", "trusted-linux"} | base.PR_OPTIONAL_JOBS
    legacy = {"governance", "test", "trusted-family", "trusted-linux"} | base.PR_OPTIONAL_JOBS
    assert set(staged["jobs"]) == portable
    if set(active["jobs"]) == portable:
        assert active_bytes == staged_bytes, "partial portable activation"
    else:
        assert set(active["jobs"]) == legacy, "unknown or hybrid active workflow"
        assert active_bytes != staged_bytes


def test_staged_workflow_preserves_boundaries_and_matches_adapter():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    active = yaml.safe_load((root/base.WORKFLOW_PATH).read_text())
    staged = yaml.safe_load((root/actions.TEMPLATE).read_text())
    _assert_rollout_schema(active, staged, (root/base.WORKFLOW_PATH).read_bytes(),
                           (root/actions.TEMPLATE).read_bytes())
    assert staged["env"] == active["env"] == actions.driver.PINS
    assert staged[True] == active[True]  # PyYAML YAML-1.1 parses the unquoted "on" key.
    assert staged["concurrency"] == active["concurrency"]
    assert staged["permissions"] == {"contents":"read"}
    for name in base.PR_OPTIONAL_JOBS:
        assert staged["jobs"][name] == active["jobs"][name]
    assert set(staged["jobs"]) == {"governance","trusted-shard","trusted-linux"} | base.PR_OPTIONAL_JOBS
    shard = staged["jobs"]["trusted-shard"]
    assert shard["strategy"] == {"fail-fast":False,"max-parallel":2,"matrix":{"half":["half-a","half-b"]}}
    assert set(shard["runs-on"]) == actions.COMPUTE_LABELS
    assert shard["needs"] == "governance"
    assert staged["jobs"]["trusted-linux"]["needs"] == ["governance","trusted-shard"]
    for name in ("governance","trusted-shard","trusted-linux"):
        job = staged["jobs"][name]
        assert job["permissions"] == {"contents":"read","actions":"read"}
        assert "'pull_request'" not in job["if"]
        key = "trusted-shard (half-a)" if name == "trusted-shard" else name
        names = [step["name"] for step in job["steps"] if "name" in step]
        expected = actions.REQUIRED[key]
        assert [names.index(step) for step in expected] == sorted(names.index(step) for step in expected)
        checkout = job["steps"][0]
        expected_checkout = {"persist-credentials":False,"fetch-depth":0}
        if name == "governance":
            expected_checkout = {
                "persist-credentials":False, "fetch-depth":20000,
                "fetch-tags":False, "clean":False}
        else:
            expected_checkout = {"persist-credentials":False,"fetch-depth":1,"clean":False}
        assert checkout["with"] == expected_checkout
    for name in ("trusted-shard","trusted-linux"):
        upload = staged["jobs"][name]["steps"][-1]
        assert upload["uses"] == "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a"
        assert upload["with"]["overwrite"] is False
        assert upload["with"]["if-no-files-found"] == "error"
        assert upload["with"]["retention-days"] == 30
        assert "github.run_attempt" in upload["with"]["name"]
        assert upload["with"]["path"].endswith("/bundle.zip" if name == "trusted-shard" else "/accepted.json")


@pytest.mark.parametrize("outcome", ["pass","failed_half","changed_runner"])
def test_producer_uses_fresh_post_driver_client(evidence, monkeypatch, tmp_path, outcome):
    job = evidence.rows[0]
    job.update(status="in_progress",conclusion=None,
               steps=steps(actions.REQUIRED[job["name"]],actions.HALF_STEP))
    environment = {"GITHUB_RUN_ID":"73","GITHUB_RUN_ATTEMPT":"2","GITHUB_SHA":evidence.run["head_sha"],
                   "RUNNER_NAME":job["runner_name"],"GITHUB_JOB":"trusted-shard",
                   "GITHUB_WORKFLOW_REF":base.REPOSITORY+"/"+base.WORKFLOW_PATH+"@refs/heads/main"}
    for key, value in environment.items(): monkeypatch.setenv(key,value)
    clients, bundles = [], []
    def factory():
        clients.append(len(clients)+1)
        return evidence
    def driver(*args, **kwargs):
        assert len(clients) == 1
        if outcome == "changed_runner": job["runner_id"] = 99
        return {"status":"failed" if outcome == "failed_half" else "passed"}
    monkeypatch.setattr(actions.driver,"run_half",driver)
    monkeypatch.setattr(bundle,"write_bundle",lambda *args: bundles.append(args))
    if outcome == "pass":
        result = actions.produce(evidence.root,"half-a",tmp_path/"output",factory)
        assert result["job_id"] == 1
    else:
        with pytest.raises(bundle.BundleError):
            actions.produce(evidence.root,"half-a",tmp_path/"output",factory)
    assert clients == [1,2]
    assert len(bundles) == (0 if outcome == "changed_runner" else 1)


def test_portable_dependencies_share_one_resolver_invocation():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root/actions.TEMPLATE).read_text())
    job = workflow["jobs"]["trusted-shard"]
    step = next(step for step in job["steps"] if step.get("name") == "Create venv and install dependencies")
    assert step["run"].strip() == "bash scripts/setup_ci_venv.sh"
    setup = (root/"scripts/setup_ci_venv.sh").read_text()
    commands = [line for line in setup.splitlines()
                if line.startswith(".ci-venv/bin/python -m pip install")
                and "--upgrade" not in line]
    assert len(commands) == 1
    for component in ("gem_pipeline","strict_c_pipeline","english_meaning_pipeline"):
        assert "-r "+component+"/requirements.txt" in setup
    assert "pytest pyyaml" in setup
    assert ".ci-venv/bin/python -m pip check" in setup

@pytest.mark.parametrize("state", ["legacy", "portable", "hybrid", "partial", "unknown"])
def test_rollout_schema_transition_is_exact(state):
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    staged_bytes = (root/actions.TEMPLATE).read_bytes()
    staged = yaml.safe_load(staged_bytes)
    active = yaml.safe_load(staged_bytes)
    active_bytes = staged_bytes
    if state == "legacy":
        # Shape-only fixture for the discriminator; real legacy/portable guard
        # behavior is tested against both on-disk workflows in release gates.
        active["jobs"].pop("trusted-shard")
        active["jobs"].update(test={}, **{"trusted-family": {}})
        active_bytes = yaml.safe_dump(active).encode()
    elif state == "hybrid":
        active["jobs"]["test"] = {}
        active_bytes = yaml.safe_dump(active).encode()
    elif state == "partial":
        active["jobs"]["trusted-shard"]["timeout-minutes"] = 211
        active_bytes = yaml.safe_dump(active).encode()
    elif state == "unknown":
        active["jobs"]["rogue"] = active["jobs"].pop("trusted-shard")
        active_bytes = yaml.safe_dump(active).encode()
    if state in {"legacy", "portable"}:
        _assert_rollout_schema(active, staged, active_bytes, staged_bytes)
    else:
        with pytest.raises(AssertionError):
            _assert_rollout_schema(active, staged, active_bytes, staged_bytes)

# Manual-only Maple job remains separate from complete-CI acceptance.
def _maple_smoke_workflow():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    return yaml.safe_load((root / ".github/ci/maple-smoke-workflow.yml").read_text())


def test_maple_smoke_is_manual_exact_host_and_non_accepting():
    workflow = _maple_smoke_workflow()
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["on"]["workflow_dispatch"]["inputs"] == {
        "expected_sha": {"description": "Exact reviewed main SHA; must match this dispatch",
                         "required": True, "type": "string"}}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"] == {"group": "maple-smoke", "cancel-in-progress": False}
    assert set(workflow["jobs"]) == {"maple-smoke"}
    job = workflow["jobs"]["maple-smoke"]
    assert set(job["runs-on"]) == {
        "self-hosted", "Linux", "X64", "c-models-ci", "trusted-push", "on", "maple", "maple-family"}
    assert job["timeout-minutes"] == 10
    assert job["if"] == (
        "github.event_name == 'workflow_dispatch' && "
        "github.repository == 'TonyRHouston/c-models' && github.ref == 'refs/heads/main'")
    assert "strategy" not in job and "continue-on-error" not in job
    steps = job["steps"]
    assert [step["name"] for step in steps] == [
        "Check exact dispatch and Maple identity", "Checkout exact source",
        "Prepare isolated smoke environment", "Run bounded smoke selection",
        "Retain smoke evidence"]
    assert all("continue-on-error" not in step for step in steps)
    assert steps[1]["uses"] == "actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09"
    assert steps[1]["with"] == {
        "ref": "${{ github.sha }}", "fetch-depth": 0,
        "persist-credentials": False, "set-safe-directory": False}
    for step in steps:
        if "run" in step:
            assert "${{" not in step["run"]  # untrusted input travels only through env
    run = steps[3]["run"]
    assert "-W error" in run and "-p no:cacheprovider" in run
    for name in ("maple_runner_staging", "trusted_ci_shards",
                 "trusted_ci_execution", "swan_fleet_gate"):
        assert "tests/test_" + name + ".py" in run
    assert "pipefail" in run and "--junitxml=" in run
    assert "XDG_CONFIG_HOME" in steps[2]["run"]
    upload = steps[-1]
    assert upload["uses"] == "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a"
    assert upload["if"] == "always() && steps.environment.outcome == 'success'"
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["overwrite"] is False
    assert upload["with"]["retention-days"] == 7
    assert "github.run_attempt" in upload["with"]["name"]
    assert [line.rsplit("/", 1)[-1] for line in upload["with"]["path"].splitlines()] == [
        "junit.xml", "pytest.log", "versions.txt"]
    assert all("secrets." not in str(step) for step in steps)


@pytest.mark.parametrize("fault", [
    None, "sha", "short_sha", "injection", "event", "repo", "ref",
    "runner", "hostname", "account", "root", "uid_error", "uid_empty", "uid_text",
])
def test_maple_smoke_preflight_refuses_wrong_context(tmp_path, fault):
    import os
    import subprocess
    step = _maple_smoke_workflow()["jobs"]["maple-smoke"]["steps"][0]
    env = dict(os.environ, EXPECTED_SHA="a"*40, WORKFLOW_SHA="a"*40,
               EVENT_NAME="workflow_dispatch", REPOSITORY="TonyRHouston/c-models",
               SOURCE_REF="refs/heads/main", ACTUAL_RUNNER="maple-family")
    changes = {"sha": ("EXPECTED_SHA", "b"*40), "short_sha": ("EXPECTED_SHA", "aaaaaaa"),
               "injection": ("EXPECTED_SHA", "$(touch injected)"),
               "event": ("EVENT_NAME", "pull_request"), "repo": ("REPOSITORY", "other/repo"),
               "ref": ("SOURCE_REF", "refs/heads/feature"), "runner": ("ACTUAL_RUNNER", "swan-heavy")}
    if fault in changes:
        key, value = changes[fault]
        env[key] = value
    fake = tmp_path / "bin"
    fake.mkdir()
    host = "swan" if fault == "hostname" else "maple"
    account = "user" if fault == "account" else "github-runner-maple-family"
    uid = {"root": "0", "uid_empty": "", "uid_text": "unknown"}.get(fault, "1001")
    uid_result = "exit 1" if fault == "uid_error" else "printf '%s\\n' '" + uid + "'"
    (fake / "hostname").write_text("#!/bin/sh\nprintf '%s\\n' '" + host + "'\n")
    (fake / "id").write_text(
        "#!/bin/sh\ncase \"$1\" in -un) printf '%s\\n' '" + account
        + "';; -u) " + uid_result + ";; *) exit 99;; esac\n")
    for file in fake.iterdir():
        file.chmod(0o755)
    env["PATH"] = str(fake) + os.pathsep + env["PATH"]
    result = subprocess.run(["bash", "-c", step["run"]], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=5)
    assert (result.returncode == 0) is (fault is None), result.stderr
    assert not (tmp_path / "injected").exists()

@pytest.mark.parametrize("fault", [None, "pytest_exit", "failure", "error", "skip", "zero", "sha", "dirty"])
def test_maple_smoke_test_step_keeps_failure_and_source_checks(tmp_path, fault):
    import os
    import subprocess
    import sys
    step = _maple_smoke_workflow()["jobs"]["maple-smoke"]["steps"][3]
    (tmp_path / "scripts").mkdir()
    smoke = tmp_path / "smoke"
    binary = smoke / "venv/bin"
    binary.mkdir(parents=True)
    (smoke / "config").mkdir()
    attrs = {"tests": "1", "errors": "0", "failures": "0", "skipped": "0"}
    if fault in {"failure", "error", "skip"}:
        attrs[{"failure": "failures", "error": "errors", "skip": "skipped"}[fault]] = "1"
    elif fault == "zero":
        attrs["tests"] = "0"
    xml = '<testsuites><testsuite ' + " ".join(k + '="' + v + '"' for k, v in attrs.items()) + '/></testsuites>'
    python = binary / "python"
    python.write_text("#!" + sys.executable + "\nimport os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:3] == ['-m', 'pytest']:\n"
        "    Path(os.environ['SMOKE_DIR'], 'junit.xml').write_text(" + repr(xml) + ")\n"
        "    print('literal child output')\n"
        "    sys.exit(" + ("1" if fault == "pytest_exit" else "0") + ")\n"
        "os.execv(" + repr(sys.executable) + ", [" + repr(sys.executable) + "] + sys.argv[1:])\n")
    python.chmod(0o755)
    fake = tmp_path / "bin"
    fake.mkdir()
    git_program = fake / "git"
    head = "b"*40 if fault == "sha" else "a"*40
    dirty = " M changed.py" if fault == "dirty" else ""
    git_program.write_text("#!/bin/sh\ncase \"$1\" in rev-parse) printf '%s\\n' '" + head
                           + "';; status) printf '%s' '" + dirty + "';; *) exit 99;; esac\n")
    git_program.chmod(0o755)
    env = dict(os.environ, SMOKE_DIR=str(smoke), EXPECTED_SHA="a"*40,
               PATH=str(fake) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["bash", "-c", step["run"]], env=env, cwd=tmp_path,
                            capture_output=True, text=True, timeout=10)
    assert (result.returncode == 0) is (fault is None), result.stderr
    assert (smoke / "pytest.log").read_text() == "literal child output\n"

@pytest.mark.parametrize("workflow", [".github/workflows/ci.yml", ".github/ci/trusted-two-host-workflow.yml"])
def test_pr_history_preflight_precedes_dependency_install(workflow):
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[2]
    job = yaml.safe_load((root / workflow).read_text())["jobs"]["pull-request-shards"]
    assert job["runs-on"] == "ubuntu-latest"
    checkout, history, install = job["steps"][:3]
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    assert history["name"] == "Verify complete source history before setup"
    assert "git rev-parse --is-shallow-repository" in history["run"]
    assert "python3 scripts/trusted_ci_shards.py" in history["run"]
    assert install["name"] == "Create venv and install non-oracle dependencies"


@pytest.mark.parametrize("workflow", [".github/workflows/ci.yml", ".github/ci/trusted-two-host-workflow.yml"])
def test_pr_history_preflight_refuses_shallow_and_checks_full_clone(tmp_path, workflow):
    from pathlib import Path
    import subprocess
    import yaml

    root = Path(__file__).resolve().parents[2]
    steps = yaml.safe_load((root / workflow).read_text())["jobs"]["pull-request-shards"]["steps"]
    history = next(step for step in steps if step.get("name") == "Verify complete source history before setup")
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True)

    git("init", "-b", "main", str(source))
    git("-C", str(source), "config", "user.name", "History fixture")
    git("-C", str(source), "config", "user.email", "history@example.invalid")
    (source / "scripts").mkdir()
    # The planner is a fixture here; production inventory is replayed separately.
    planner = source / "scripts/trusted_ci_shards.py"
    planner.write_text("print('PLANNER_REACHED')\n")
    git("-C", str(source), "add", ".")
    git("-C", str(source), "commit", "-m", "base")
    (source / "second").write_text("second commit\n")
    git("-C", str(source), "add", ".")
    git("-C", str(source), "commit", "-m", "head")
    shallow, full = tmp_path / "shallow", tmp_path / "full"
    git("clone", "--depth", "1", source.as_uri(), str(shallow))
    git("clone", source.as_uri(), str(full))
    denied = subprocess.run(["bash", "-c", history["run"]], cwd=shallow,
                            capture_output=True, text=True, timeout=20)
    assert denied.returncode != 0
    assert "PR history prerequisite" in denied.stdout + denied.stderr
    assert "PLANNER_REACHED" not in denied.stdout
    allowed = subprocess.run(["bash", "-c", history["run"]], cwd=full,
                             capture_output=True, text=True, timeout=20)
    assert allowed.returncode == 0, allowed.stderr
    assert "PLANNER_REACHED" in allowed.stdout
    (full / "scripts/trusted_ci_shards.py").write_text("raise SystemExit(7)\n")
    failed = subprocess.run(["bash", "-c", history["run"]], cwd=full,
                            capture_output=True, text=True, timeout=20)
    assert failed.returncode == 7


def _maple_staged_acceptance_workflow():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[2]
    return yaml.safe_load((root / ".github/workflows/maple-staged-acceptance.yml").read_text())


def test_maple_staged_acceptance_changes_only_manual_routing():
    import copy
    expected = copy.deepcopy(_maple_smoke_workflow())
    expected["name"] = "Maple staged acceptance"
    expected["concurrency"]["group"] = "maple-staged-acceptance"
    expected["jobs"]["maple-smoke"]["runs-on"] = [
        "self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family"]
    expected["jobs"]["maple-smoke"]["steps"][-1]["with"]["name"] = (
        "maple-staged-acceptance-" + "${{ github.sha }}-${{ github.run_id }}-${{ github.run_attempt }}")
    assert _maple_staged_acceptance_workflow() == expected


@pytest.mark.parametrize("fault", [
    None, "sha", "short_sha", "injection", "event", "repo", "ref",
    "runner", "hostname", "account", "root", "uid_error", "uid_empty", "uid_text",
])
def test_maple_staged_acceptance_actual_preflight(tmp_path, monkeypatch, fault):
    workflow = _maple_staged_acceptance_workflow()
    monkeypatch.setitem(globals(), "_maple_smoke_workflow", lambda: workflow)
    test_maple_smoke_preflight_refuses_wrong_context(tmp_path, fault)


@pytest.mark.parametrize("fault", [
    None, "pytest_exit", "failure", "error", "skip", "zero", "sha", "dirty",
])
def test_maple_staged_acceptance_actual_test_step(tmp_path, monkeypatch, fault):
    workflow = _maple_staged_acceptance_workflow()
    monkeypatch.setitem(globals(), "_maple_smoke_workflow", lambda: workflow)
    test_maple_smoke_test_step_keeps_failure_and_source_checks(tmp_path, fault)


def test_pr_partition_covers_each_inventory_file_once():
    import pr_ci_shards
    import trusted_ci_shards
    plan = pr_ci_shards.build_plan()
    expected = {row["path"] for row in trusted_ci_shards.validate_manifest()["files"]}
    paths = [path for lane in plan.values() for path in lane]
    assert set(plan) == {"family-a", "family-b", "core", "gem", "strict-c"}
    assert len(paths) == len(set(paths))
    assert set(paths) == expected
    assert all(plan.values())
    assert all(path.startswith("gem_pipeline/") for path in plan["gem"])
    assert all(path.startswith("strict_c_pipeline/") for path in plan["strict-c"])


def test_pr_partition_refuses_family_overlap(monkeypatch):
    import pr_ci_shards
    import trusted_ci_family_shards
    original = trusted_ci_family_shards.validate_family_shards()
    bad = dict(original)
    bad["b"] = (*bad["b"], bad["a"][0])
    monkeypatch.setattr(pr_ci_shards, "validate_family_shards", lambda: bad)
    with pytest.raises(ValueError, match="more than once"):
        pr_ci_shards.build_plan()


@pytest.mark.parametrize("workflow", [
    ".github/workflows/ci.yml", ".github/ci/trusted-two-host-workflow.yml",
])
def test_pr_matrix_is_bounded_isolated_and_requires_all_shards(workflow):
    import yaml
    import pr_ci_shards
    from pathlib import Path
    jobs = yaml.safe_load((Path(__file__).resolve().parents[2] / workflow).read_text())["jobs"]
    shard = jobs["pull-request-shards"]
    assert shard["runs-on"] == "ubuntu-latest"
    assert shard["if"] == "github.event_name == 'pull_request'"
    assert shard["needs"] == "pull-request-static"
    assert shard["strategy"] == {
        "fail-fast": False, "max-parallel": 5,
        "matrix": {"lane": list(pr_ci_shards.LANES)},
    }
    assert shard.get("continue-on-error", False) is False
    aggregate = jobs["pull-request-tests"]
    assert aggregate["needs"] == ["pull-request-static", "pull-request-shards"]
    assert aggregate["if"] == "always() && github.event_name == 'pull_request'"
    assert aggregate["runs-on"] == "ubuntu-latest"
    guard = aggregate["steps"][0]
    assert guard["env"] == {
        "STATIC_RESULT": "${{ needs.pull-request-static.result }}",
        "SHARD_RESULT": "${{ needs.pull-request-shards.result }}",
    }
    import os
    import subprocess
    for static, result in [("success", "success"), ("failure", "success"),
                           ("success", "failure"), ("success", "skipped"),
                           ("success", "cancelled")]:
        checked = subprocess.run(["bash", "-c", guard["run"]],
            env={**os.environ, "STATIC_RESULT": static, "SHARD_RESULT": result},
            capture_output=True, text=True)
        assert (checked.returncode == 0) == (static == result == "success")
    assert aggregate["steps"][-2]["with"]["pattern"] == (
        "pr-coverage-${{ github.run_attempt }}-*")
    assert aggregate["steps"][-1]["run"] == (
        "python3 scripts/pr_ci_shards.py --verify-receipts pr-results"
    )


def test_pr_receipts_reject_missing_or_changed_coverage(tmp_path, monkeypatch):
    import pr_ci_shards
    monkeypatch.setattr(pr_ci_shards, "_identity",
                        lambda: {"sha": "a" * 40, "run": "12", "attempt": "1"})
    for lane in pr_ci_shards.LANES:
        (tmp_path / f"{lane}.json").write_text(
            json.dumps(pr_ci_shards.receipt(lane)))
    pr_ci_shards.verify_receipts(tmp_path)
    path = tmp_path / "core.json"
    original = path.read_text()
    payload = json.loads(original)
    payload["files"].pop()
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="receipt"):
        pr_ci_shards.verify_receipts(tmp_path)
    path.write_text(original)
    payload = json.loads(original)
    payload["run"] = "13"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="receipt"):
        pr_ci_shards.verify_receipts(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="receipt"):
        pr_ci_shards.verify_receipts(tmp_path)


def test_pr_component_cli_preserves_suite_cwd_and_exact_file_selection():
    import pr_ci_shards
    import subprocess
    import sys
    from pathlib import Path
    script = Path(pr_ci_shards.__file__).resolve()
    plan = pr_ci_shards.build_plan()
    for lane, paths in plan.items():
        for component in sorted({path.split("/", 1)[0] for path in paths}):
            result = subprocess.run(
                [sys.executable, str(script), "--emit", lane, "--component", component],
                capture_output=True, text=True, check=True, timeout=30)
            prefix = component + "/"
            assert result.stdout.splitlines() == [
                path[len(prefix):] for path in paths if path.startswith(prefix)]
    rejected = subprocess.run(
        [sys.executable, str(script), "--emit", "gem", "--component", "scripts"],
        capture_output=True, text=True, timeout=30)
    assert rejected.returncode != 0
    assert "no files for component" in rejected.stderr
