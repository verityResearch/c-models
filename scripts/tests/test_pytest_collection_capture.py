"""Real isolated pytest fixtures for diagnostic collection observations."""

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import pytest


@pytest.mark.parametrize(
    "source,args,exit_code,selected,deselected,collection_outcome,phase_outcome",
    [
        ("def test_ok(): pass\n", [], 0, 1, 0, "passed", "passed"),
        ("def test_ok(): pass\n", ["--collect-only"], 0, 1, 0, "passed", None),
        ("def broken(:\n", [], 2, 0, 0, "failed", None),
        ("import pytest\npytest.importorskip('cmodels_absent_fixture_module')\n",
         [], 5, 0, 0, "skipped", None),
        ("import pytest\n@pytest.mark.skip(reason='fixture skip')\ndef test_skip(): pass\n",
         [], 0, 1, 0, "passed", "skipped"),
        ("def test_ok(): pass\ndef test_other(): pass\n",
         ["-k", "test_ok"], 0, 1, 1, "passed", "passed"),
    ],
)
def test_real_collection_capture(
    tmp_path, source, args, exit_code, selected, deselected,
    collection_outcome, phase_outcome,
):
    (tmp_path / "test_fixture.py").write_text(source)
    (tmp_path / "conftest.py").write_text(
        "import types\n"
        "def pytest_sessionstart(session):\n"
        "    session.config.pluginmanager.register(types.ModuleType('late_capture_probe'))\n"
    )
    script = """
import json,sys,pytest
sys.path.insert(0,sys.argv[1])
from pytest_collection_capture import CollectionCapture
capture=CollectionCapture()
code=pytest.main(['-q','-p','no:cacheprovider',*json.loads(sys.argv[2])],plugins=[capture])
print('CAPTURE='+json.dumps(capture.result(int(code))))
"""
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script,
         str(Path(__file__).resolve().parents[1]), json.dumps(args)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20,
        check=True,
    )
    lines = [line[8:] for line in proc.stdout.splitlines() if line.startswith("CAPTURE=")]
    assert len(lines) == 1
    result = json.loads(lines[0])
    assert result["exit_code"] == exit_code
    assert len(result["selected"]) == selected
    assert len(result["deselected"]) == deselected
    assert any(row["outcome"] == collection_outcome for row in result["collection_reports"])
    if phase_outcome:
        assert any(row["outcome"] == phase_outcome for row in result["test_reports"])
    else:
        assert not result["test_reports"]
    assert result["source_authenticated"] is False
    assert result["production_authority"] is False
    assert result["pytest_version"]
    assert result["rootdir"] == str(tmp_path.resolve())
    assert result["source_start"]["status"] == "unavailable"
    assert result["source_finish"]["status"] == "unavailable"
    assert result["source_head_unchanged"] is False
    assert result["plugins"]
    assert "late_capture_probe" in result["plugins"]


def test_result_requires_terminal_status_and_returns_detached_data():
    from pytest_collection_capture import CollectionCapture

    capture = CollectionCapture()
    with pytest.raises(ValueError, match="terminal"):
        capture.result(0)
    capture.finished = 0
    for invalid in (False, True, 1, -1, "0", None):
        with pytest.raises(ValueError, match="terminal"):
            capture.result(cast(Any, invalid))
    capture.selected.append("test.py::test_ok")
    result = capture.result(0)
    selected = result["selected"]
    assert isinstance(selected, list)
    selected.clear()
    assert capture.result(0)["selected"] == ["test.py::test_ok"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX bounded Git observation")
@pytest.mark.parametrize("mode", ["collect", "execute", "failure", "collection_error", "dirty", "changed_head", "git_environment", "late_exit", "max_warnings"])
def test_pytest_emitted_trailer_binds_actual_git_source(tmp_path, mode):
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)

    def git(*arguments):
        return subprocess.run(["/usr/bin/git", "-C", str(repo), *arguments], env=env,
                              capture_output=True, text=True, check=True, timeout=10).stdout.strip()

    source = "def test_fixture(): pass\n"
    if mode == "failure":
        source = "def test_fixture(): assert False\n"
    elif mode == "collection_error":
        source = "def broken(:\n"
    elif mode == "changed_head":
        source = ("import subprocess\ndef test_fixture():\n"
                  "    subprocess.run(['/usr/bin/git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid',"
                  "'commit','--allow-empty','-m','fixture update'], check=True)\n")
    elif mode == "max_warnings":
        source = "import warnings\ndef test_fixture(): warnings.warn('fixture warning')\n"
    (repo / "test_fixture.py").write_text(source)
    if mode == "late_exit":
        (repo / "conftest.py").write_text(
            "import pytest\n@pytest.hookimpl(trylast=True)\n"
            "def pytest_sessionfinish(session,exitstatus): session.exitstatus=5\n"
        )
    git("init", "-q", "--initial-branch=main")
    git("add", "test_fixture.py", *(["conftest.py"] if mode == "late_exit" else []))
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
    before = git("rev-parse", "HEAD")
    if mode == "dirty":
        (repo / "test_fixture.py").write_text(source + "# uncommitted fixture\n")
    if mode == "git_environment":
        env["GIT_DIR"] = str(tmp_path / "missing.git")
        env["GIT_WORK_TREE"] = str(tmp_path / "not-the-source")
    script = """
import sys,pytest
sys.path.insert(0,sys.argv[1])
from pytest_collection_capture import CollectionCapture
code=pytest.main(['-q','-p','no:cacheprovider',*sys.argv[2:]],
                plugins=[CollectionCapture(emit_trailer=True,lane='fixture')])
raise SystemExit(int(code))
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script,
                             str(Path(__file__).resolve().parents[1]),
                             *(["--collect-only"] if mode == "collect" else []),
                             *(["--max-warnings=0"] if mode == "max_warnings" else [])],
                            cwd=repo, env=env, capture_output=True, text=True, timeout=20)
    warning_exit = int(getattr(pytest.ExitCode, "MAX_WARNINGS_ERROR", pytest.ExitCode.TESTS_FAILED))
    expected_code = {"failure": 1, "collection_error": 2, "late_exit": 5, "max_warnings": warning_exit}.get(mode, 0)
    assert result.returncode == expected_code, result.stdout + result.stderr
    prefix = "CMODELS_COLLECTION=" if mode == "collect" else "CMODELS_EXECUTION="
    trailers = [line for line in result.stdout.splitlines() if line.startswith(prefix)]
    assert len(trailers) == 1
    # Identity is inside pytest output, not a separate shell preface.
    packet = json.loads(trailers[0][len(prefix):])
    assert packet["lane"] == "fixture"
    observation = packet["observation"]
    assert observation["rootdir"] == str(repo.resolve())
    assert observation["source_start"] == {
        "status": "observed", "head": before, "git_toplevel": str(repo.resolve()),
        "worktree_clean": mode != "dirty",
    }
    assert observation["source_finish"]["status"] == "observed"
    assert (observation["source_finish"]["head"] == before) == (mode != "changed_head")
    assert observation["source_head_unchanged"] == (mode != "changed_head")
    assert observation["collection_only"] == (mode == "collect")
    assert observation["exit_code"] == expected_code
    assert observation["source_authenticated"] is False
    assert observation["production_authority"] is False


@pytest.mark.parametrize("emit,lane", [(1, "full"), (False, ""), (True, "a\nb"), (False, 1)])
def test_invalid_trailer_configuration_rejects(emit, lane):
    from pytest_collection_capture import CollectionCapture
    with pytest.raises(ValueError):
        CollectionCapture(emit_trailer=emit, lane=lane)
