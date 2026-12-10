"""Fresh literal pytest processes; no CI profile, oracle or native fleet claim."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import trusted_ci_execution as execution
from trusted_ci_shards import draft_manifest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux CI process receipts")
SCRIPTS = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          text=True, check=True, timeout=10).stdout.strip()


@pytest.fixture
def source_repo(tmp_path, monkeypatch):
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    def create(source="def test_literal(): pass\n", conftest=""):
        root = tmp_path / "repo"
        root.mkdir()
        files = [
            "scripts/tests/test_hooks.py", "scripts/tests/test_a.py", "scripts/tests/test_b.py",
            "scripts/tests/test_family_topic_1_gen_negatives.py",
            "gem_pipeline/tests/test_cstrict_verify.py",
            "strict_c_pipeline/test_bootstrap.py", "strict_c_pipeline/tests/test_oracle.py",
            "english_meaning_pipeline/tests/test_logic.py",
        ]
        for path in files:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source if path == "scripts/tests/test_a.py" else "def test_literal(): pass\n")
        if conftest:
            (root / "scripts/conftest.py").write_text(conftest)
        for name in ("trusted_ci_execution.py", "trusted_ci_shards.py",
                     "swan_ci_shards.py", "pytest_collection_capture.py", "bounded_diagnostic_process.py"):
            shutil.copyfile(SCRIPTS / name, root / "scripts" / name)
        (root / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n")
        git(root, "init", "-q", "--initial-branch=main")
        git(root, "config", "user.name", "Fixture")
        git(root, "config", "user.email", "fixture@example.invalid")
        git(root, "config", "core.hooksPath", "/dev/null")
        git(root, "add", ".")
        git(root, "commit", "-qm", "literal fixture")
        timing = {"source_commit": git(root, "rev-parse", "HEAD"), "run_id": 1,
                  "artifact_sha256": "a" * 64, "method": "pytest-display-phase-sums", "rounding_ms": 10}
        manifest = root / "manifest.json"
        data = draft_manifest(root, timing, dict.fromkeys(files, 10000), reserve_ms=10000)
        manifest.write_text(json.dumps(data))
        git(root, "add", "manifest.json")
        git(root, "commit", "-qm", "file plan")
        half = next(row["half"] for row in data["files"] if row["path"] == "scripts/tests/test_a.py")
        return root, manifest, half
    return create


def request(fixture, mode="execute", **kwargs):
    root, manifest, half = fixture
    return execution.make_request(root, manifest, half, "scripts-core", mode,
                                  run_id=73, attempt=2, **kwargs)


def run(fixture, tmp_path, mode="execute", **kwargs):
    wanted = request(fixture, mode)
    result = execution.execute(wanted, tmp_path / mode, python=sys.executable, timeout=15, **kwargs)
    return wanted, result


def test_real_execution_and_independent_collection_have_complete_receipts(source_repo, tmp_path):
    fixture = source_repo()
    collect_request, collected = run(fixture, tmp_path, "collect")
    wanted, result = run(fixture, tmp_path)
    assert result["status"] == collected["status"] == "passed"
    assert result["accepted_ci"] is False
    assert result["returncode"] == result["pytest"]["observation"]["exit_code"] == 0
    assert collected["pytest"]["observation"]["test_reports"] == []
    assert result["pytest"]["observation"]["source_authenticated"] is False
    assert result["pytest"]["phases"]
    assert all(type(row["duration_ns"]) is int and row["duration_ns"] >= 0
               for row in result["pytest"]["phases"])
    assert {row["phase"] for row in result["pytest"]["phases"]} == {"setup", "call", "teardown"}
    execution.validate_result(result, wanted)
    execution.validate_result(collected, collect_request)
    assert (tmp_path / "execute/stdout.log").is_file()
    assert json.loads((tmp_path / "execute/result.json").read_text()) == result


@pytest.mark.parametrize("source, expected, phases", [
    ("def test_bad(): assert False\n", "failed", True),
    ("def broken(:\n", "failed", False),
    ("import os\ndef test_exit(): os._exit(7)\n", "failed", False),
    ("import pytest\n@pytest.mark.skip(reason='reviewed fixture skip')\ndef test_skip(): pass\n", "passed", True),
    ("import pytest\n@pytest.mark.xfail(reason='reviewed fixture xfail')\ndef test_bad(): assert False\n", "passed", True),
    ("import unittest\nclass Example(unittest.TestCase):\n def test_parts(self):\n  for i in range(2):\n   with self.subTest(i=i): self.assertEqual(i,i)\n", "passed", True),
])
def test_real_outcomes_are_not_silently_relabelled(source_repo, tmp_path, source, expected, phases):
    fixture = source_repo(source)
    wanted, result = run(fixture, tmp_path)
    assert result["status"] == expected, result["errors"]
    assert bool(result["pytest"] and result["pytest"]["phases"]) == phases
    if expected == "passed":
        execution.validate_result(result, wanted)
    else:
        with pytest.raises(execution.ExecutionError): execution.validate_result(result, wanted)
    if "skip" in source:
        assert any(row["outcome"] == "skipped" for row in result["pytest"]["phases"])
    if "xfail" in source:
        assert any(row["wasxfail"] for row in result["pytest"]["phases"])
    if "subTest" in source:
        assert sum(row["subtest"] is not None for row in result["pytest"]["phases"]) == 2


@pytest.mark.parametrize("conftest", [
    "def pytest_collection_modifyitems(items): items.clear()\n",
    "def pytest_runtestloop(session): return True\n",
    "def pytest_sessionfinish(session, exitstatus): session.exitstatus=5\n",
    "import atexit,os\natexit.register(lambda: os._exit(9))\n",
])
def test_zero_missing_phases_and_late_exit_never_pass(source_repo, tmp_path, conftest):
    wanted, result = run(source_repo(conftest=conftest), tmp_path)
    assert result["status"] == "failed"
    with pytest.raises(execution.ExecutionError): execution.validate_result(result, wanted)


def test_timeout_is_terminal_and_diagnostics_are_retained(source_repo, tmp_path):
    fixture = source_repo("import time\ndef test_sleep(): time.sleep(30)\n")
    wanted = request(fixture)
    result = execution.execute(wanted, tmp_path / "timeout", python=sys.executable, timeout=0.5)
    assert result["status"] == "failed" and result["timed_out"]
    assert result["returncode"] is not None
    assert (tmp_path / "timeout/result.json").is_file()


@pytest.mark.parametrize("mutation", ["dirty", "head", "manifest", "argv", "extra", "source", "assume", "skip_worktree"])
def test_changed_request_or_source_denies_before_launch(source_repo, tmp_path, monkeypatch, mutation):
    fixture = source_repo()
    root, manifest, _ = fixture
    wanted = request(fixture)
    if mutation == "dirty": (root / "scripts/tests/test_a.py").write_text("raise RuntimeError('must not run')\n")
    elif mutation == "head": git(root, "commit", "--allow-empty", "-qm", "changed")
    elif mutation == "manifest": manifest.write_text(manifest.read_text() + "\n")
    elif mutation in {"assume", "skip_worktree"}:
        flag = "--assume-unchanged" if mutation == "assume" else "--skip-worktree"
        git(root, "update-index", flag, "--", "scripts/tests/test_a.py")
        (root / "scripts/tests/test_a.py").write_text("raise RuntimeError('must not run')\n")
    elif mutation == "argv": wanted["argv"] = ["--help"]
    elif mutation == "extra": wanted["unknown"] = True
    else: wanted["source_commit"] = "a" * 40
    def denied(*args, **kwargs): pytest.fail("unexpected test process")
    monkeypatch.setattr(execution, "_launch", denied)
    with pytest.raises(execution.ExecutionError):
        execution.execute(wanted, tmp_path / "must-not-exist", python=sys.executable)
    assert not (tmp_path / "must-not-exist").exists()


@pytest.mark.parametrize("flag", [None, "--assume-unchanged", "--skip-worktree"])
def test_source_drift_during_execution_is_not_accepted(source_repo, tmp_path, flag):
    update = "" if flag is None else (
        f"subprocess.run(['git','update-index',{flag!r},'--','scripts/tests/test_a.py'],"
        "cwd=Path(__file__).parents[2],check=True); ")
    source = ("from pathlib import Path\nimport subprocess\ndef test_dirty(): "
              + update + "Path(__file__).write_text('changed source')\n")
    wanted, result = run(source_repo(source), tmp_path)
    assert result["returncode"] == 0 and result["status"] == "failed"
    with pytest.raises(execution.ExecutionError): execution.validate_result(result, wanted)


def test_existing_output_is_preserved_before_launch(source_repo, tmp_path):
    wanted = request(source_repo())
    output = tmp_path / "existing"
    output.mkdir()
    retained = output / "result.json"
    retained.write_bytes(b"owner data")
    with pytest.raises(execution.ExecutionError):
        execution.execute(wanted, output, python=sys.executable)
    assert retained.read_bytes() == b"owner data"


@pytest.mark.parametrize("mutation", ["process_exit", "pytest_exit", "phase_missing", "phase_duplicate",
    "unknown_node", "deselected", "zero", "nan_duration", "bool_duration", "dirty", "source",
    "manifest", "attempt", "truncated", "extra", "claimed_authority", "logs", "log_digest",
    "log_size", "obs_extra", "runtime", "plugins", "reason_type", "subtest_only"])
def test_malformed_success_receipts_deny(source_repo, tmp_path, mutation):
    wanted, original = run(source_repo(), tmp_path)
    result = copy.deepcopy(original)
    if mutation == "process_exit": result["returncode"] = 9
    elif mutation == "pytest_exit": result["pytest"]["observation"]["exit_code"] = 9
    elif mutation == "phase_missing": result["pytest"]["phases"].pop()
    elif mutation == "phase_duplicate": result["pytest"]["phases"].append(result["pytest"]["phases"][0])
    elif mutation == "unknown_node": result["pytest"]["phases"][0]["nodeid"] = "tests/test_a.py::unknown"
    elif mutation == "deselected": result["pytest"]["observation"]["deselected"] = ["hidden"]
    elif mutation == "zero": result["pytest"]["observation"]["selected"] = []
    elif mutation in {"nan_duration", "bool_duration"}:
        result["pytest"]["phases"][0]["duration_ns"] = float("nan") if mutation == "nan_duration" else True
    elif mutation == "dirty": result["pytest"]["observation"]["source_finish"]["worktree_clean"] = False
    elif mutation == "source": result["request"]["source_commit"] = "b" * 40
    elif mutation == "manifest": result["request"]["manifest_sha256"] = "b" * 64
    elif mutation == "attempt": result["request"]["attempt"] += 1
    elif mutation == "truncated": result["output_limit_exceeded"] = True
    elif mutation == "extra": result["unknown"] = True
    elif mutation == "claimed_authority": result["accepted_ci"] = True
    elif mutation == "logs": result["logs"] = {}
    elif mutation == "log_digest": result["logs"]["stdout"]["sha256"] = "not-a-digest"
    elif mutation == "log_size": result["logs"]["stdout"]["bytes"] = True
    elif mutation == "obs_extra": result["pytest"]["observation"]["extra"] = True
    elif mutation == "runtime": result["pytest"]["observation"]["python_version"] = ""
    elif mutation == "plugins": result["pytest"]["observation"]["plugins"] = []
    elif mutation == "reason_type": result["pytest"]["observation"]["test_reports"][0]["detail"] = []
    else:
        for phase in result["pytest"]["phases"]:
            if phase["phase"] == "call": phase["subtest"] = "cannot replace parent call"
    with pytest.raises(execution.ExecutionError): execution.validate_result(result, wanted)


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":NaN}', b'[]', b'\xff'])
def test_receipt_json_is_strict(tmp_path, raw):
    path = tmp_path / "receipt.json"
    path.write_bytes(raw)
    with pytest.raises(execution.ExecutionError): execution.read_json(path)


def test_read_refuses_symlink_and_fifo_without_blocking(tmp_path):
    target = tmp_path / "data"
    target.write_text("{}")
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    for path in (alias, pipe):
        with pytest.raises(execution.ExecutionError): execution.read_json(path)


def test_unsharded_collection_equals_complete_disjoint_execution(source_repo, tmp_path):
    fixture = source_repo()
    baseline_request, baseline = run(fixture, tmp_path, "collect")
    rows = []
    for half in ("half-a", "half-b"):
        try:
            wanted = execution.make_request(fixture[0], fixture[1], half, "scripts-core",
                                             "execute", run_id=73, attempt=2)
        except execution.ExecutionError as exc:
            assert "empty" in str(exc)
            continue
        rows.append(execution.execute(wanted, tmp_path / half, python=sys.executable, timeout=15))
    summary = execution.compare_group(baseline, rows)
    assert summary["collection_matches"] and summary["accepted_ci"] is False
    assert summary["nodes"] == len(baseline["pytest"]["observation"]["selected"])
    with pytest.raises(execution.ExecutionError): execution.compare_group(baseline, rows + rows)
    changed = copy.deepcopy(rows)
    changed[0]["request"]["attempt"] += 1
    with pytest.raises(execution.ExecutionError): execution.compare_group(baseline, changed)


def test_atomic_receipt_bound_includes_final_newline(tmp_path, monkeypatch):
    target = tmp_path / "receipt.json"
    raw = execution._bytes({"fixture": True})
    monkeypatch.setattr(execution, "MAX_BYTES", len(raw))
    with pytest.raises(execution.ExecutionError): execution._write(target, {"fixture": True})
    assert not target.exists()
    monkeypatch.setattr(execution, "MAX_BYTES", len(raw) + 1)
    execution._write(target, {"fixture": True})
    assert execution.read_json(target) == {"fixture": True}


@pytest.mark.parametrize("group", ["scripts-core", "scripts-family",
    "gem_pipeline", "strict_c_pipeline", "english_meaning_pipeline"])
def test_all_component_cwds_collect_and_execute_in_separate_processes(source_repo, tmp_path, group):
    root, manifest, _ = source_repo()
    data = json.loads(manifest.read_text())
    half = next(row["half"] for row in data["files"] if execution.planning._group(row["path"]) == group)
    results = []
    for mode in ("collect", "execute"):
        wanted = execution.make_request(root, manifest, half, group, mode, run_id=73, attempt=2)
        result = execution.execute(wanted, tmp_path / mode, python=sys.executable, timeout=15)
        execution.validate_result(result, wanted)
        results.append(result)
        assert result["pytest"]["observation"]["rootdir"] == wanted["cwd"]
    assert results[0]["pytest"]["observation"]["test_reports"] == []
    assert results[1]["pytest"]["observation"]["test_reports"]


def test_gem_and_strict_src_packages_do_not_bleed_across_processes(source_repo, tmp_path):
    root, manifest, _ = source_repo()
    data = json.loads(manifest.read_text())
    for component in ("gem_pipeline", "strict_c_pipeline"):
        package = root / component / "src"
        package.mkdir()
        (package / "__init__.py").write_text(f"VALUE={component!r}\n")
        for row in data["files"]:
            if row["path"].startswith(component + "/"):
                (root / row["path"]).write_text(
                    f"from src import VALUE\ndef test_component(): assert VALUE == {component!r}\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "separate source packages")
    for group in ("gem_pipeline", "strict_c_pipeline"):
        half = next(row["half"] for row in data["files"] if row["path"].startswith(group + "/"))
        wanted = execution.make_request(root, manifest, half, group, "execute", run_id=73, attempt=2)
        result = execution.execute(wanted, tmp_path / group, python=sys.executable, timeout=15)
        execution.validate_result(result, wanted)


def test_output_cap_is_checked_even_if_the_child_has_already_exited(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "MAX_BYTES", 1024)
    code, timed_out, exceeded, _ = execution._launch(
        [sys.executable, "-c", "print('x'*4096)"], str(tmp_path), dict(os.environ), tmp_path, 5)
    assert exceeded and not timed_out
    assert code is not None and (tmp_path / "stdout.log").stat().st_size == 4097


@pytest.mark.parametrize("kind", ["pass", "skip", "xfail"])
def test_strict_parity_repeat_is_gate_owned_and_never_skipped(source_repo, tmp_path, kind):
    root, manifest, _ = source_repo()
    parity = root / "gem_pipeline/tests/test_cstrict_verify.py"
    parity.write_text(
        "import os, pytest\n"
        "def test_parity():\n"
        " assert os.environ['CSTRICT_PARITY_STRICT'] == '1'\n"
        " assert os.environ['CSTRICT_PARITY_ALLOW_SKIP'] == '0'\n"
        + (" pytest.skip('missing fixture library')\n" if kind == "skip" else
           " pytest.xfail('fixture mismatch')\n" if kind == "xfail" else " assert True\n"))
    git(root, "add", ".")
    git(root, "commit", "-qm", "strict parity fixture")
    half = json.loads(manifest.read_text())["extra_gates"]["strict-parity"]["half"]
    cstrict = tmp_path / "private-build" / "c-strict"
    cstrict.mkdir(parents=True)
    results = []
    for mode in ("parity-collect", "parity"):
        wanted = execution.make_request(root, manifest, half, "gem_pipeline", mode,
                                        run_id=73, attempt=2, cstrict_dir=cstrict)
        assert wanted["files"] == ["gem_pipeline/tests/test_cstrict_verify.py"]
        result = execution.execute(wanted, tmp_path / mode, python=sys.executable, timeout=15)
        results.append(result)
    assert results[0]["status"] == "passed"
    assert results[1]["status"] == ("passed" if kind == "pass" else "failed")
    other = "half-b" if half == "half-a" else "half-a"
    with pytest.raises(execution.ExecutionError):
        execution.make_request(root, manifest, other, "gem_pipeline", "parity",
                               run_id=73, attempt=2, cstrict_dir=cstrict)
