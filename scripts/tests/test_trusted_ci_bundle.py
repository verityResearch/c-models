"""Portable CI evidence archives: strict bytes, no extraction or native authority."""
import io
import json
import stat
import zipfile

import pytest

import trusted_ci_bundle as bundle


def zip_bytes(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return output.getvalue()


def test_archive_roundtrip_has_no_filesystem_side_effects():
    raw = zip_bytes({"half.json": b"{}", "producer.json": b"{}"})
    assert bundle.decode_zip(raw) == {"half.json": b"{}", "producer.json": b"{}"}


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../b", "a\\b", ".hidden", "a//b"])
def test_archive_unsafe_names_deny(name):
    with pytest.raises(bundle.BundleError):
        bundle.decode_zip(zip_bytes({name: b"payload"}))


def test_archive_duplicate_and_symlink_deny():
    for symlink in (False, True):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            if symlink:
                info = zipfile.ZipInfo("link")
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, "target")
            else:
                archive.writestr("same", "one")
                with pytest.warns(UserWarning):
                    archive.writestr("same", "two")
        with pytest.raises(bundle.BundleError):
            bundle.decode_zip(output.getvalue())


def test_archive_limit_is_checked_before_inflation(monkeypatch):
    monkeypatch.setattr(bundle, "MAX_TOTAL", 16)
    with pytest.raises(bundle.BundleError):
        bundle.decode_zip(zip_bytes({"large": b"x" * 17}))


def test_outer_artifact_requires_exact_provider_digest_and_single_bundle():
    inner = zip_bytes({"half.json": b"{}", "producer.json": b"{}"})
    outer = zip_bytes({"bundle.zip": inner})
    metadata = {"size_in_bytes": len(outer), "digest": "sha256:" + bundle.sha256(outer)}
    assert bundle.artifact_files(outer, metadata)["half.json"] == b"{}"
    for field, value in (("digest", "sha256:" + "0"*64), ("size_in_bytes", len(outer)+1)):
        changed = dict(metadata, **{field: value})
        with pytest.raises(bundle.BundleError):
            bundle.artifact_files(outer, changed)
    bad = zip_bytes({"bundle.zip": inner, "unexpected": b"no"})
    with pytest.raises(bundle.BundleError):
        bundle.artifact_files(bad, {"size_in_bytes": len(bad), "digest": "sha256:" + bundle.sha256(bad)})


@pytest.fixture(scope="session")
def golden(tmp_path_factory):
    import copy
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux literal half processes")
    driver, execution, planning = bundle.driver, bundle.execution, bundle.planning
    work = tmp_path_factory.mktemp("ci-bundle-literal")
    root = work / "repo"
    root.mkdir()
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True, text=True,
                              capture_output=True, timeout=10).stdout.strip()
    paths = ["scripts/tests/test_hooks.py", "scripts/tests/test_a.py", "scripts/tests/test_b.py",
             "scripts/tests/test_family_topic_1_gen_negatives.py",
             "gem_pipeline/tests/test_cstrict_verify.py", "strict_c_pipeline/test_bootstrap.py",
             "strict_c_pipeline/tests/test_oracle.py", "english_meaning_pipeline/tests/test_logic.py"]
    for name in paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_one(): pass\ndef test_two(): pass\n")
    source = Path(__file__).resolve().parents[1]
    for name in ("trusted_ci_execution.py", "trusted_ci_shards.py", "swan_ci_shards.py",
                 "pytest_collection_capture.py", "bounded_diagnostic_process.py"):
        shutil.copyfile(source/name, root/"scripts"/name)
    workflow = root / ".github/workflows/ci.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("env:\n" + "\n".join(f"  {k}: '{v}'" for k,v in driver.PINS.items()) + "\n")
    template = root / ".github/ci/trusted-two-host-workflow.yml"
    template.parent.mkdir()
    template.write_bytes(workflow.read_bytes())
    (root / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n.ci-venv\n")
    (root / ".ci-venv").symlink_to(Path(sys.executable).parent.parent, target_is_directory=True)
    (root / "scripts/check_typecheck.py").write_text("print('literal typecheck fixture')\n")
    (root / "gem_pipeline/main.py").write_text("print('literal GEM fixture')\n")
    tokenizer = root / "gem_pipeline/artifacts/tokenizer.think-v1.json"
    tokenizer.parent.mkdir()
    shutil.copyfile(source.parent/"gem_pipeline/artifacts/tokenizer.think-v1.json", tokenizer)
    git("init", "-q", "--initial-branch=main")
    git("config", "user.name", "CI literal fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "core.hooksPath", "/dev/null")
    git("add", ".")
    git("commit", "-qm", "literal source")
    manifest = root/".github/ci/trusted-two-host-shards.json"
    manifest.parent.mkdir(exist_ok=True)
    data = planning.draft_manifest(root, {"source_commit":git("rev-parse","HEAD"), "run_id":1,
        "artifact_sha256":"a"*64, "method":"pytest-display-phase-sums", "rounding_ms":10},
        dict.fromkeys(paths, 10000), reserve_ms=10000)
    manifest.write_text(json.dumps(data))
    git("add", ".")
    git("commit", "-qm", "literal manifest")
    original_command, original_hash = driver._Runner.command, driver._hash
    def command(runner, name, argv, cwd, **kwargs):
        prefix, _, kind = name.partition("-")
        fake = None
        if prefix in {"pre","post"}:
            values = {
                "python": json.dumps({"version":list(sys.version_info[:3]), "executable":runner.python,
                                       "prefix":str(root/".ci-venv")}),
                "gcc":"13.3.0", "resolver":"gcc-13", "pip-check":"fixture dependencies consistent",
                "packages":'[{"name":"fixture","version":"1"}]',
                "docker":json.dumps({"ID":"literal-daemon","ServerVersion":"fixture",
                                     "DockerRootDir":"/fixture","Driver":"fixture"}),
                "image":driver.PINS["STRICT_C_VERIFIER_IMAGE_ID"],
                "cstrict-head":driver.PINS["CSTRICT_FORK_REF"], "cstrict-state":"",
                "cstrict-index":"H c-strict/fixture.c\0",
            }
            fake = values[kind]
        elif name.startswith("cstrict-"):
            fake = driver.PINS["CSTRICT_FORK_REF"] if name == "cstrict-fetch-head" else ""
            if name == "cstrict-checkout":
                (runner.cstrict/"c-strict").mkdir()
        elif name == "parity-configure":
            (runner.cstrict/"c-strict/build").mkdir()
            fake = ""
        elif name == "parity-build":
            (runner.cstrict/"c-strict/build/libllamachat.a").write_bytes(b"literal fixture, not a C library")
            fake = ""
        if fake is None:
            return original_command(runner,name,argv,cwd,**kwargs)
        directory = runner.output/"commands"/name
        directory.mkdir()
        stdout, stderr = (fake+"\n").encode(), b""
        (directory/"stdout.log").write_bytes(stdout)
        (directory/"stderr.log").write_bytes(stderr)
        record = {"argv":argv,"cwd":str(cwd),"returncode":0,"timed_out":False,
                  "output_limit_exceeded":False,"wall_seconds":0.01,"status":"passed","errors":[],
                  "logs":{k:{"sha256":bundle.sha256(v),"bytes":len(v)} for k,v in
                          (("stdout",stdout),("stderr",stderr))}}
        runner.commands[name] = record
        execution._write(directory/"command.json",record)
        return fake
    files = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD","1")
        patch.delenv("PYTEST_ADDOPTS",raising=False)
        patch.delenv("PYTEST_PLUGINS",raising=False)
        patch.setattr(driver._Runner,"command",command)
        patch.setattr(driver,"_hash",lambda p: "a"*64 if p == driver.DPKG_STATUS else original_hash(p))
        for index, half_id in enumerate(planning.HALF_IDS,1):
            output = work/half_id
            half = driver.run_half(root,manifest,half_id,output,run_id=73,attempt=2)
            assert half["status"] == "passed", half["errors"]
            producer = {"schema_version":1,"run_id":73,"attempt":2,"head_sha":git("rev-parse","HEAD"),
                "repository_id":bundle.identity.REPOSITORY_ID,"repository":bundle.identity.REPOSITORY,
                "workflow_id":bundle.identity.WORKFLOW_ID,"workflow_path":bundle.identity.WORKFLOW_PATH,
                "job_id":index,"job_name":"trusted-shard ("+half_id+")","runner_id":index,
                "runner_name":"literal-runner-"+str(index),"host":next(iter(half["collections"].values()))["pytest"]["host"],
                "repo":str(root),"output":str(output)}
            destination = work/(half_id+".zip")
            bundle.write_bundle(output,producer,destination)
            files[half_id] = bundle.decode_zip(destination.read_bytes())
    return {"files":files,"context":bundle.context(root,73,2),"root":root,"work":work}


def test_real_halves_and_all_raw_logs_form_complete_disjoint_coverage(golden):
    rows = {half_id:bundle.validate_half(files,golden["context"],half_id)
            for half_id,files in golden["files"].items()}
    assert bundle.validate_pair(rows) == {"complete_coverage":True,"accepted_ci":False}
    assert all(not any("cstrict-source" in name for name in files) for files in golden["files"].values())


@pytest.mark.parametrize("mutation", ["missing_half","raw_log","source","attempt","profile","gate",
                                      "command","unexpected","missing_phase","wrong_host"])
def test_self_reported_success_cannot_replace_expected_evidence(golden, mutation):
    import copy
    files = dict(golden["files"]["half-a"])
    half = json.loads(files["half.json"])
    if mutation == "missing_half":
        files.pop("half.json")
    elif mutation == "raw_log":
        name = next(name for name in files if name.endswith("stdout.log"))
        files[name] += b"changed"
    elif mutation == "source":
        half["request"]["source_commit"] = "b"*40
    elif mutation == "attempt":
        producer = json.loads(files["producer.json"]); producer["attempt"] += 1
        files["producer.json"] = json.dumps(producer).encode()
    elif mutation == "profile":
        half["profiles"]["post"]["dpkg_sha256"] = "b"*64
    elif mutation == "gate":
        half["extra_gates"] = {}
    elif mutation == "command":
        name = next(iter(half["commands"]))
        half["commands"][name]["argv"] = ["true"]
        files["commands/"+name+"/command.json"] = json.dumps(half["commands"][name]).encode()
    elif mutation == "unexpected":
        files["unrequested.txt"] = b"no"
    elif mutation == "missing_phase":
        next(iter(half["executions"].values()))["pytest"]["phases"].pop()
    else:
        next(iter(half["collections"].values()))["pytest"]["host"] = "unknown"
    if "half.json" in files:
        files["half.json"] = json.dumps(half).encode()
    with pytest.raises(bundle.BundleError):
        bundle.validate_half(files,golden["context"],"half-a")


def test_pair_denies_a_coherent_but_incomplete_execution(golden):
    files = {key:dict(value) for key,value in golden["files"].items()}
    half = json.loads(files["half-a"]["half.json"])
    group, row = next(iter(half["executions"].items()))
    node = row["pytest"]["observation"]["selected"].pop()
    row["pytest"]["observation"]["test_reports"] = [
        item for item in row["pytest"]["observation"]["test_reports"] if item["nodeid"] != node]
    row["pytest"]["phases"] = [item for item in row["pytest"]["phases"] if item["nodeid"] != node]
    files["half-a"][group+"-execute/result.json"] = json.dumps(row).encode()
    files["half-a"][group+"-execute/pytest.json"] = json.dumps(row["pytest"]).encode()
    files["half-a"]["half.json"] = json.dumps(half).encode()
    rows = {key:bundle.validate_half(value,golden["context"],key) for key,value in files.items()}
    with pytest.raises(bundle.BundleError,match="combined group"):
        bundle.validate_pair(rows)
