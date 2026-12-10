"""Whole-half source-driver fixtures; no Docker, private fetch or native CI."""
import json
import os
from pathlib import Path
import sys

import pytest

import trusted_ci_half as half_driver
import trusted_ci_execution as execution
from test_trusted_ci_execution import source_repo, git  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux staged whole-half CI driver")

ORIGINAL_PROFILE = half_driver._profile
ORIGINAL_GATE = half_driver._extra_gate


@pytest.fixture
def prepared(source_repo, tmp_path, monkeypatch):
    fixture = source_repo()
    root, manifest, _ = fixture
    # The driver reads source-owned pins even when profile execution is replaced.
    workflow = root / ".github/workflows/ci.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("env:\n" + "\n".join(
        f"  {key}: '{value}'" for key, value in half_driver.PINS.items()) + "\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "fixture pins")
    calls = []
    def profile(runner, *, prepare):
        calls.append(("profile", prepare))
        return {"fixture": "same-before-after"}
    def gate(runner, name):
        calls.append(("gate", name))
        return {"status": "passed", "fixture": name}
    monkeypatch.setattr(half_driver, "_profile", profile)
    monkeypatch.setattr(half_driver, "_extra_gate", gate)
    return root, manifest, calls


def test_complete_half_uses_real_component_processes(prepared, tmp_path):
    root, manifest, calls = prepared
    plan = execution.planning.build_plan(manifest, root)
    result = half_driver.run_half(root, manifest, "half-a", tmp_path / "half-a",
                                  run_id=77, attempt=1, python=sys.executable)
    assert result["status"] == "passed", result["errors"]
    assert result["accepted_ci"] is False
    assert list(result["collections"]) == list(execution.planning.GROUPS)
    assert set(result["executions"]) == {
        row["group"] for row in plan["halves"]["half-a"]["pytest"]}
    assert set(result["extra_gates"]) == set(plan["halves"]["half-a"]["extra_gates"])
    assert calls[0] == ("profile", True) and calls[-1] == ("profile", False)
    assert json.loads((tmp_path / "half-a/half.json").read_text()) == result
    assert all(row["returncode"] == 0 for row in result["executions"].values())


@pytest.mark.parametrize("failure", ["profile_pre", "profile_post", "packages", "gate", "collection", "execute"])
def test_half_failures_remain_terminal_and_never_accepted(prepared, tmp_path, monkeypatch, failure):
    root, manifest, calls = prepared
    original_profile = half_driver._profile
    def profile(runner, *, prepare):
        if failure == ("profile_pre" if prepare else "profile_post"):
            raise execution.ExecutionError("fixture profile refusal")
        result = original_profile(runner, prepare=prepare)
        return {"changed": True} if failure == "packages" and not prepare else result
    monkeypatch.setattr(half_driver, "_profile", profile)
    def gate(runner, name):
        if failure == "gate":
            raise execution.ExecutionError("fixture gate refusal")
        return {"status": "passed"}
    monkeypatch.setattr(half_driver, "_extra_gate", gate)
    def execute(request, output, **kwargs):
        if failure == ("collection" if request["mode"] == "collect" else "execute"):
            return {"status": "failed"}
        # Scheduling/finalization negative controls do not repeat real fixtures.
        return {"status": "passed", "pytest": {"observation": {"selected": [
            path[len(request["component"])+1:] + "::test_literal" for path in request["files"]
        ]}}}
    monkeypatch.setattr(execution, "execute", execute)
    monkeypatch.setattr(execution, "validate_result", lambda *args: None)
    result = half_driver.run_half(root, manifest, "half-a", tmp_path / failure,
                                  run_id=77, attempt=1, python=sys.executable)
    assert result["status"] == "failed" and result["errors"]
    assert result["accepted_ci"] is False
    assert (tmp_path / failure / "half.json").is_file()


def test_existing_output_and_dirty_source_deny_before_profile(prepared, tmp_path, monkeypatch):
    root, manifest, calls = prepared
    output = tmp_path / "owner-data"
    output.mkdir()
    retained = output / "retained"
    retained.write_text("do not overwrite")
    with pytest.raises(execution.ExecutionError):
        half_driver.run_half(root, manifest, "half-a", output, run_id=77, attempt=1)
    assert retained.read_text() == "do not overwrite" and calls == []
    (root / "scripts/tests/test_a.py").write_text("changed")
    with pytest.raises(execution.ExecutionError):
        half_driver.run_half(root, manifest, "half-a", tmp_path / "dirty", run_id=77, attempt=1)
    assert calls == []


@pytest.mark.parametrize("name,value", [
    ("STRICT_C_SANDBOX", "off"), ("STRICT_C_GCC_MAJOR", "14"),
    ("CSTRICT_PARITY_ALLOW_SKIP", "1"), ("PYTEST_ADDOPTS", "--collect-only"),
    ("PYTEST_PLUGINS", "unknown"),
])
def test_ambient_downgrades_deny_before_execution(prepared, tmp_path, monkeypatch, name, value):
    root, manifest, calls = prepared
    monkeypatch.setenv(name, value)
    with pytest.raises(execution.ExecutionError):
        half_driver.run_half(root, manifest, "half-a", tmp_path / "denied", run_id=77, attempt=1)
    assert calls == []


def test_real_command_retains_terminal_output_and_nonzero_failure(tmp_path):
    output = tmp_path / "commands"
    output.mkdir()
    runner = half_driver._Runner(Path.cwd(), output, sys.executable, dict(), 10)
    assert runner.command("pass", [sys.executable, "-c", "print('literal')"], Path.cwd()) == "literal"
    with pytest.raises(execution.ExecutionError):
        runner.command("fail", [sys.executable, "-c", "print('retained');raise SystemExit(7)"], Path.cwd())
    assert runner.commands["fail"]["returncode"] == 7
    assert (output / "commands/fail/stdout.log").read_text() == "retained\n"


def test_interrupted_half_never_publishes_a_passing_receipt(prepared, tmp_path, monkeypatch):
    root, manifest, calls = prepared
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("fixture interruption")
    monkeypatch.setattr(execution, "execute", interrupted)
    with pytest.raises(KeyboardInterrupt):
        half_driver.run_half(root, manifest, "half-a", tmp_path / "interrupted",
                             run_id=77, attempt=1, python=sys.executable)
    result = json.loads((tmp_path / "interrupted/half.json").read_text())
    assert result["status"] == "failed" and result["errors"]


def test_execution_cannot_silently_drop_a_baseline_node(prepared, tmp_path, monkeypatch):
    root, manifest, calls = prepared
    for path in root.glob("scripts/tests/test_hooks.py"):
        path.write_text("def test_first(): pass\ndef test_second(): pass\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "two root fixture nodes")
    original = execution.execute
    def drop(request, output, **kwargs):
        result = original(request, output, **kwargs)
        if request["mode"] == "execute":
            obs = result["pytest"]["observation"]
            if len(obs["selected"]) > 1:
                node = obs["selected"].pop()
                obs["test_reports"] = [row for row in obs["test_reports"] if row["nodeid"] != node]
                result["pytest"]["phases"] = [row for row in result["pytest"]["phases"] if row["nodeid"] != node]
        return result
    monkeypatch.setattr(execution, "execute", drop)
    owner = next(row["half"] for row in json.loads(manifest.read_text())["files"]
                 if row["path"] == "scripts/tests/test_hooks.py")
    result = half_driver.run_half(root, manifest, owner, tmp_path / "dropped",
                                 run_id=77, attempt=1, python=sys.executable)
    assert result["status"] == "failed" and any("baseline nodes" in error for error in result["errors"])


@pytest.mark.parametrize("fault", [None, "python", "gcc", "resolver", "docker", "image", "tokenizer",
                                   "packages", "private_ref", "private_dirty", "private_flags"])
def test_actual_profile_checks_each_prerequisite(prepared, tmp_path, monkeypatch, fault):
    root, manifest, calls = prepared
    runner = half_driver._Runner(root, tmp_path, str(root / ".ci-venv/bin/python"), {}, 30)
    replies = {
        "pre-python": json.dumps({"version": [3, 12, 14], "executable": sys.executable,
                                  "prefix": str(root / ".ci-venv")}),
        "pre-gcc": "13.3.0", "pre-resolver": "gcc-13",
        "pre-docker": json.dumps({"ID": "fixture-daemon", "ServerVersion": "fixture",
                                  "DockerRootDir": "/fixture/private", "Driver": "fixture"}),
        "pre-image": half_driver.PINS["STRICT_C_VERIFIER_IMAGE_ID"], "pre-pip-check": "",
        "pre-packages": '[{"name":"fixture","version":"1"}]',
        "pre-cstrict-head": half_driver.PINS["CSTRICT_FORK_REF"], "pre-cstrict-state": "",
        "pre-cstrict-index": "H c-strict/fixture.c\0",
    }
    replacement = {"python": ("pre-python", '{"version":[3,13,0],"executable":"x","prefix":"x"}'),
                   "gcc": ("pre-gcc", "14.1.0"), "resolver": ("pre-resolver", "gcc"),
                   "docker": ("pre-docker", "{}"), "image": ("pre-image", "wrong"),
                   "packages": ("pre-packages", "[]"), "private_ref": ("pre-cstrict-head", "a"*40),
                   "private_dirty": ("pre-cstrict-state", " M c-strict/file.c"),
                   "private_flags": ("pre-cstrict-index", "h c-strict/file.c\0")}
    if fault in replacement:
        key, value = replacement[fault]
        replies[key] = value
    monkeypatch.setattr(runner, "command", lambda name, *args, **kwargs: replies[name])
    def digest(path):
        if path.name == "tokenizer.think-v1.json":
            return "wrong" if fault == "tokenizer" else half_driver.PINS["THINK_V1_TOKENIZER_SHA256"]
        return "a" * 64
    monkeypatch.setattr(half_driver, "_hash", digest)
    monkeypatch.setattr(half_driver, "_prepare_cstrict", lambda runner: None)
    if fault is None:
        result = ORIGINAL_PROFILE(runner, prepare=True)
        assert result["gcc"] == "13.3.0" and result["cstrict_commit"] == half_driver.PINS["CSTRICT_FORK_REF"]
    else:
        with pytest.raises(execution.ExecutionError):
            ORIGINAL_PROFILE(runner, prepare=True)


def test_all_real_extra_gate_paths_use_private_literal_processes(prepared, tmp_path, monkeypatch):
    root, manifest, calls = prepared
    (root / "scripts/check_typecheck.py").write_text("print('fixture typecheck')\n")
    (root / "gem_pipeline/main.py").write_text("print('fixture smoke')\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "literal extra gate entry points")
    output = tmp_path / "gates"
    output.mkdir()
    runner = half_driver._Runner(root, output, sys.executable, dict(os.environ), 30)
    runner.manifest, runner.run_id, runner.attempt = manifest, 77, 1
    runner.half = json.loads(manifest.read_text())["extra_gates"]["strict-parity"]["half"]
    source = runner.cstrict / "c-strict"
    source.mkdir(parents=True)
    command = runner.command
    def fixture_build(name, argv, cwd, **kwargs):
        if name == "parity-configure":
            assert argv[:2] == ["cmake", "-S"]
            (source / "build").mkdir()
            return ""
        if name == "parity-build":
            assert argv[-3:] == ["--target", "llamachat", "-j1"]
            (source / "build/libllamachat.a").write_bytes(b"owned fixture, not a real C library")
            return ""
        return command(name, argv, cwd, **kwargs)
    monkeypatch.setattr(runner, "command", fixture_build)
    for gate in execution.planning.EXTRA_GATES:
        result = ORIGINAL_GATE(runner, gate)
        assert result["status"] == "passed"
    assert runner.commands["pyright"]["returncode"] == runner.commands["gem-smoke"]["returncode"] == 0


@pytest.mark.parametrize("fault", [None, "wrong_ref", "missing_directory", "existing"])
def test_private_checkout_uses_exact_pin_and_preserves_existing_paths(prepared, tmp_path, monkeypatch, fault):
    root, manifest, calls = prepared
    output = tmp_path / "private-check"
    output.mkdir()
    runner = half_driver._Runner(root, output, sys.executable, {}, 30)
    observed = []
    def command(name, argv, cwd, **kwargs):
        observed.append((name, argv))
        if name == "cstrict-fetch-head":
            return "a" * 40 if fault == "wrong_ref" else half_driver.PINS["CSTRICT_FORK_REF"]
        if name == "cstrict-checkout" and fault != "missing_directory":
            (runner.cstrict / "c-strict").mkdir()
        return ""
    monkeypatch.setattr(runner, "command", command)
    if fault == "existing":
        runner.cstrict.mkdir()
        (runner.cstrict / "retained").write_text("owner bytes")
        with pytest.raises(FileExistsError):
            half_driver._prepare_cstrict(runner)
        assert (runner.cstrict / "retained").read_text() == "owner bytes"
        assert observed == []
        return
    if fault is None:
        half_driver._prepare_cstrict(runner)
    else:
        with pytest.raises(execution.ExecutionError):
            half_driver._prepare_cstrict(runner)
    fetch = next(argv for name, argv in observed if name == "cstrict-fetch")
    assert fetch[-4:] == ["--depth", "1", "origin", half_driver.PINS["CSTRICT_FORK_REF"]]
    if fault == "wrong_ref":
        assert not any(name == "cstrict-checkout" for name, argv in observed)
    assert runner.cstrict.exists()


def test_actions_tokens_are_not_inherited_by_driver_children(prepared, monkeypatch):
    root, _, _ = prepared
    tokens = ("GH_TOKEN","GITHUB_TOKEN","ACTIONS_RUNTIME_TOKEN","ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    for key in tokens:
        monkeypatch.setenv(key,"literal-test-secret")
    env = half_driver._environment(root)
    assert all(key not in env for key in tokens)
    assert all(os.environ[key] == "literal-test-secret" for key in tokens)


@pytest.mark.parametrize("failure", ["raise", "failed_result"])
def test_failed_typecheck_prevents_all_component_processes(prepared, tmp_path, monkeypatch, failure):
    root, manifest, calls = prepared
    plan = execution.planning.build_plan(manifest, root)
    owner = next(name for name, half in plan["halves"].items() if "pyright" in half["extra_gates"])
    reached = []
    def gate(runner, name):
        assert name == "pyright"
        if failure == "raise":
            raise execution.ExecutionError("literal early typecheck failure")
        return {"status":"failed"}
    def execute(*args, **kwargs):
        reached.append(True)
        raise AssertionError("component launched before failed typecheck")
    monkeypatch.setattr(half_driver, "_extra_gate", gate)
    monkeypatch.setattr(execution, "execute", execute)
    result = half_driver.run_half(root, manifest, owner, tmp_path/failure,
                                  run_id=77, attempt=1, python=sys.executable)
    assert reached == []
    assert result["status"] == "failed" and result["accepted_ci"] is False
    assert result["collections"] == result["executions"] == {}
    assert calls == [("profile",True),("profile",False)]
    assert (tmp_path/failure/"half.json").is_file()


def test_assigned_typecheck_runs_once_before_component_collection(prepared, tmp_path, monkeypatch):
    root, manifest, _ = prepared
    plan = execution.planning.build_plan(manifest, root)
    owner = next(name for name, half in plan["halves"].items() if "pyright" in half["extra_gates"])
    events = []
    def gate(runner, name):
        events.append(name)
        return {"status":"passed"}
    def execute(request, output, **kwargs):
        events.append("component")
        selected = [path[len(request["component"])+1:]+"::test_literal" for path in request["files"]]
        return {"status":"passed","pytest":{"observation":{"selected":selected}}}
    monkeypatch.setattr(half_driver, "_extra_gate", gate)
    monkeypatch.setattr(execution, "execute", execute)
    monkeypatch.setattr(execution, "validate_result", lambda *args: None)
    result = half_driver.run_half(root, manifest, owner, tmp_path/"early",
                                  run_id=77, attempt=1, python=sys.executable)
    assert result["status"] == "passed", result["errors"]
    assert events[0] == "pyright" and events.count("pyright") == 1
    assert set(result["extra_gates"]) == set(plan["halves"][owner]["extra_gates"])
