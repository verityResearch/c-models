"""Boundary tests for the isolated filesystem experiment, not deployment claims."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audits import probe_runner_permissions as module


def test_default_plan_is_inert(monkeypatch, capsys):
    monkeypatch.setattr(module, "execute", lambda *args: pytest.fail("must not execute"))
    assert module.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "not_executed"
    assert report["authority"] == "filesystem_permission_fixture_only"


def test_fixed_child_is_valid_python():
    compile(module.CHILD, "<permission-fixture>", "exec")


@pytest.mark.parametrize("args", [["--execute"], ["--source-commit", "a" * 40],
                                  ["--execute", "--source-commit", "main"],
                                  ["--execute", "--source-commit", "a" * 39]])
def test_invalid_execution_request_cannot_reach_fixture(monkeypatch, args):
    monkeypatch.setattr(module, "execute", lambda *args: pytest.fail("invalid request executed"))
    with pytest.raises(SystemExit):
        module.main(args)


@pytest.mark.parametrize("field,value", [("platform", "darwin"), ("uid", 1000),
                                       ("euid", 1000), ("host", "swan"), ("owner", "other")])
def test_wrong_host_or_credentials_fail_before_source_or_filesystem_checks(monkeypatch, field, value):
    data = dict(platform="linux", uid=0, euid=0, host="maple", owner="user")
    data[field] = value
    monkeypatch.setattr(module.sys, "platform", data["platform"])
    monkeypatch.setattr(module.os, "getuid", lambda: data["uid"])
    monkeypatch.setattr(module.os, "geteuid", lambda: data["euid"])
    monkeypatch.setattr(module.socket, "gethostname", lambda: data["host"])
    monkeypatch.setenv("SUDO_USER", data["owner"])
    monkeypatch.setattr(module, "_source", lambda *args: pytest.fail("source checked before authority"))
    with pytest.raises(module.ProbeError):
        module.execute("a" * 40)


def valid_result(mode):
    return {"mode": mode, "uid": 65534, "gid": 65534, "groups": [],
            "no_new_privs": 1, "capabilities_zero": True,
            "results": {name: 0 if allowed else 1 for name, allowed in module.expected(mode).items()}}


@pytest.mark.parametrize("mode", ["sticky", "control"])
def test_exact_child_result_schema(mode):
    module.validate_result(valid_result(mode), mode)


@pytest.mark.parametrize("fault", ["extra", "missing", "uid", "gid", "groups", "nnp",
                                  "caps", "boolean_errno", "wrong_errno", "wrong_mode"])
def test_incomplete_or_wrong_child_result_never_passes(fault):
    result = valid_result("sticky")
    name = next(iter(result["results"]))
    if fault == "extra": result["extra"] = True
    elif fault == "missing": result["results"].pop(name)
    elif fault == "uid": result["uid"] = 0
    elif fault == "gid": result["gid"] = 0
    elif fault == "groups": result["groups"] = [0]
    elif fault == "nnp": result["no_new_privs"] = 0
    elif fault == "caps": result["capabilities_zero"] = False
    elif fault == "boolean_errno": result["results"][name] = False
    elif fault == "wrong_errno": result["results"][name] = 5
    else: result["mode"] = "control"
    with pytest.raises(module.ProbeError):
        module.validate_result(result, "sticky")


def test_child_invocation_has_fixed_credentials_environment_and_timeout(monkeypatch, tmp_path):
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps(valid_result("sticky")), stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.run_child(tmp_path, "sticky")
    argv, options = calls[0]
    assert argv == ["/usr/bin/python3", "-I", "-c", module.CHILD, str(tmp_path), "sticky"]
    assert options["user"] == options["group"] == 65534
    assert options["extra_groups"] == [] and options["umask"] == 0o077
    assert options["timeout"] == 10 and options["cwd"] == "/"
    assert options["env"] == {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}


@pytest.mark.parametrize("fault", ["exit", "stderr", "invalid_json", "oversize", "duplicate_json", "timeout"])
def test_failed_child_is_not_permission_acceptance(monkeypatch, tmp_path, fault):
    def run(*args, **kwargs):
        if fault == "timeout":
            raise module.subprocess.TimeoutExpired(args[0], 10)
        data = json.dumps(valid_result("sticky"))
        if fault == "invalid_json": data = "not json"
        elif fault == "oversize": data = " " * 65537
        elif fault == "duplicate_json": data = data.replace('"uid": 65534', '"uid": 65534, "uid": 0')
        return SimpleNamespace(returncode=1 if fault == "exit" else 0, stdout=data,
                               stderr="failure" if fault == "stderr" else "")
    monkeypatch.setattr(module.subprocess, "run", run)
    with pytest.raises(module.ProbeError):
        module.run_child(tmp_path, "sticky")


def test_protected_snapshot_detects_content_and_metadata_changes(tmp_path):
    target = tmp_path / "code"
    target.write_bytes(b"synthetic")
    initial = module.snapshot(tmp_path, ("code",))
    target.write_bytes(b"different")
    assert module.snapshot(tmp_path, ("code",)) != initial


@pytest.mark.parametrize("kind", ["symlink", "oversize", "fifo"])
def test_snapshot_rejects_nonregular_or_overbound_synthetic_files(tmp_path, kind):
    path = tmp_path / "code"
    if kind == "symlink": path.symlink_to("other")
    elif kind == "fifo": module.os.mkfifo(path)
    else: path.write_bytes(b"x" * 4097)
    with pytest.raises(module.ProbeError):
        module.snapshot(tmp_path, ("code",))


def test_access_time_is_not_a_content_identity_change(tmp_path, monkeypatch):
    path = tmp_path / "code"
    path.write_bytes(b"synthetic")
    original = module.os.fstat
    def changed_access_time(fd):
        info = original(fd)
        values = {name: getattr(info, name) for name in (
            "st_dev", "st_ino", "st_uid", "st_gid", "st_mode", "st_nlink",
            "st_size", "st_mtime_ns", "st_ctime_ns")}
        return SimpleNamespace(**values, st_atime=9999, st_atime_ns=9999000000000)
    with monkeypatch.context() as patch:
        patch.setattr(module.os, "fstat", changed_access_time)
        result = module.snapshot(tmp_path, ("code",))
    assert result["code"][-1] == module.hashlib.sha256(b"synthetic").hexdigest()


@pytest.mark.parametrize("kind", ["symlink", "fifo", "hardlink", "oversize"])
def test_parent_reads_of_role_owned_results_refuse_aliases_and_unbounded_files(tmp_path, kind):
    path = tmp_path / "configuration"
    if kind == "symlink": path.symlink_to("outside")
    elif kind == "fifo": module.os.mkfifo(path)
    elif kind == "hardlink":
        original = tmp_path / "original"
        original.write_bytes(b"synthetic")
        module.os.link(original, path)
    else: path.write_bytes(b"x" * 4097)
    with pytest.raises(module.ProbeError):
        module.file_bytes(path)


def test_parent_reads_cannot_traverse_a_role_controlled_directory_link(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "code").write_bytes(b"must not follow")
    linked = tmp_path / "linked"
    linked.symlink_to(outside, target_is_directory=True)
    with pytest.raises(module.ProbeError):
        module.file_bytes(linked / "code")


@pytest.mark.parametrize("fault", [None, "head", "branch", "dirty", "bytes", "exit", "too_big", "alias", "timeout"])
def test_source_must_be_clean_exact_main_without_root_git_side_effects(monkeypatch, tmp_path, fault):
    source = tmp_path / module.RELATIVE_SOURCE
    source.parent.mkdir(parents=True)
    source.write_bytes(b"synthetic source\n")
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "__file__", str(source))
    if fault == "alias":
        alias = tmp_path / "alias.py"
        alias.symlink_to(source)
        monkeypatch.setattr(module, "__file__", str(alias))
    commit = "a" * 40
    def run(argv, **kwargs):
        if fault == "timeout":
            raise module.subprocess.TimeoutExpired(argv, 10)
        assert "core.fsmonitor=false" in argv
        assert kwargs["env"] == {**module.ENV, "GIT_OPTIONAL_LOCKS": "0"}
        assert kwargs["timeout"] == 10
        if "rev-parse" in argv: data = (("b" * 40 if fault == "head" else commit) + "\n").encode()
        elif "branch" in argv: data = b"side\n" if fault == "branch" else b"main\n"
        elif "status" in argv: data = b" M file\n" if fault == "dirty" else b""
        else: data = b"different\n" if fault == "bytes" else b"synthetic source\n"
        if fault == "too_big": data = b"x" * 131073
        return SimpleNamespace(returncode=1 if fault == "exit" else 0, stdout=data)
    monkeypatch.setattr(module.subprocess, "run", run)
    if fault:
        with pytest.raises(module.ProbeError):
            module._source(commit)
    else:
        assert module._source(commit) == module.hashlib.sha256(b"synthetic source\n").hexdigest()


def test_cleanup_refuses_replaced_or_unowned_target(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "PARENT", tmp_path)
    target = tmp_path / "c-models-permission-proof.example"
    target.mkdir()
    info = target.lstat()
    monkeypatch.setattr(module.shutil, "rmtree", lambda *args: pytest.fail("unsafe cleanup"))
    with pytest.raises(module.ProbeError):
        module.cleanup(target, (info.st_dev, info.st_ino + 1))


@pytest.mark.parametrize("name", ["other", "c-models-permission-proof."])
def test_cleanup_refuses_broad_or_unexpected_name(monkeypatch, tmp_path, name):
    monkeypatch.setattr(module, "PARENT", tmp_path)
    target = tmp_path / name
    target.mkdir()
    info = target.lstat()
    monkeypatch.setattr(module.shutil, "rmtree", lambda *args: pytest.fail("unsafe cleanup"))
    with pytest.raises(module.ProbeError):
        module.cleanup(target, (info.st_dev, info.st_ino))


@pytest.mark.parametrize("failure", ["build", "snapshot", "child"])
def test_failure_preserves_only_the_new_fixture_and_never_cleans_it(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(module.os, "getuid", lambda: 0)
    monkeypatch.setattr(module.os, "geteuid", lambda: 0)
    monkeypatch.setattr(module.socket, "gethostname", lambda: "maple")
    monkeypatch.setenv("SUDO_USER", "user")
    monkeypatch.setattr(module, "PARENT", tmp_path)
    monkeypatch.setattr(module, "_source", lambda commit: "b" * 64)
    monkeypatch.setattr(module, "_parent", lambda: None)
    def fail(*args):
        raise module.ProbeError("injected fixture failure")
    monkeypatch.setattr(module, "_build", fail if failure == "build" else lambda path, mode: path.mkdir())
    monkeypatch.setattr(module, "snapshot", fail if failure == "snapshot" else lambda *args: {})
    monkeypatch.setattr(module, "run_child", fail)
    monkeypatch.setattr(module, "cleanup", lambda *args: pytest.fail("failed root must remain"))
    report = module.execute("a" * 40)
    assert report["status"] == "failed" and report["preserved"] and not report["cleanup"]
    root = Path(report["root"])
    assert root.parent == tmp_path and root.is_dir() and root.name.startswith(module.PREFIX)
