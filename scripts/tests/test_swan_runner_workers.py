"""Drain worker census must distinguish idle from unavailable."""

from pathlib import Path
import os
import shlex
import subprocess

import pytest

from swan_runner_workers import CensusUnavailable, collect_workers, DEFAULT_SERVICES


SERVICE = "actions.runner.TonyRHouston-c-models.swan-heavy.service"


def _state(load="loaded", active="active", group="/runner", code=0):
    return subprocess.CompletedProcess([], code,
        f"LoadState={load}\nActiveState={active}\nControlGroup={group}\n", "")


def _fixture(tmp_path):
    cgroups = tmp_path / "cgroups"
    (cgroups / "runner").mkdir(parents=True)
    (cgroups / "runner/cgroup.procs").write_text("")
    procs = tmp_path / "proc"
    procs.mkdir()
    return cgroups, procs


def _collect(tmp_path, result=None, services=(SERVICE,)):
    return collect_workers(services, cgroup_root=tmp_path / "cgroups",
        proc_root=tmp_path / "proc", query=lambda _: result or _state())


def test_empty_active_cgroup_is_idle(tmp_path):
    _fixture(tmp_path)
    assert _collect(tmp_path) == []


def test_nested_worker_is_found(tmp_path):
    cgroups, procs = _fixture(tmp_path)
    nested = cgroups / "runner/job/child"
    nested.mkdir(parents=True)
    (cgroups / "runner/job/cgroup.procs").write_text("")
    (nested / "cgroup.procs").write_text("42\n42\n")
    (procs / "42").mkdir()
    (procs / "42/cmdline").write_bytes(b"/opt/bin/Runner.Worker\0spawnclient\0")
    assert _collect(tmp_path) == [42]


@pytest.mark.parametrize("result", [
    _state(group=""), _state(group="/missing"),
    _state(active="deactivating", group=""),
    _state(load="not-found", active="active", group="", code=1),
    _state(active="unknown-state"),
    _state(group="/../escape"), _state(group="/"),
    _state(code=127), subprocess.CompletedProcess([], 0, "", ""),
    subprocess.CompletedProcess([], 0, "LoadState=loaded\nLoadState=loaded\n", ""),
])
def test_uncertain_service_state_fails_closed(tmp_path, result):
    _fixture(tmp_path)
    with pytest.raises(CensusUnavailable):
        _collect(tmp_path, result)


@pytest.mark.parametrize("state", [
    _state(active="inactive", group=""),
    _state(active="failed", group=""),
    _state(load="not-found", active="inactive", group="", code=1),
])
def test_positively_inactive_unit_without_group_is_idle(tmp_path, state):
    _fixture(tmp_path)
    assert _collect(tmp_path, state) == []


def test_missing_cgroup_procs_is_unavailable(tmp_path):
    cgroups, _ = _fixture(tmp_path)
    (cgroups / "runner/cgroup.procs").unlink()
    with pytest.raises(CensusUnavailable):
        _collect(tmp_path)


def test_existing_pid_with_unreadable_command_is_unavailable(tmp_path):
    cgroups, procs = _fixture(tmp_path)
    (cgroups / "runner/cgroup.procs").write_text("42\n")
    (procs / "42").mkdir()
    with pytest.raises(CensusUnavailable):
        _collect(tmp_path)


def test_departed_pid_does_not_block(tmp_path):
    cgroups, _ = _fixture(tmp_path)
    (cgroups / "runner/cgroup.procs").write_text("42\n")
    assert _collect(tmp_path) == []


def test_malformed_pid_fails_closed(tmp_path):
    cgroups, _ = _fixture(tmp_path)
    (cgroups / "runner/cgroup.procs").write_text("not-a-pid\n")
    with pytest.raises(CensusUnavailable):
        _collect(tmp_path)


def test_symlink_cgroup_is_unavailable(tmp_path):
    cgroups, _ = _fixture(tmp_path)
    (cgroups / "runner/alias").symlink_to(cgroups / "runner", target_is_directory=True)
    with pytest.raises(CensusUnavailable):
        _collect(tmp_path)


def test_query_failure_is_unavailable(tmp_path):
    _fixture(tmp_path)
    def unavailable(_):
        raise subprocess.TimeoutExpired("systemctl", 10)
    with pytest.raises(CensusUnavailable):
        collect_workers((SERVICE,), query=unavailable)


def test_all_compute_unit_names_checked_control_excluded():
    assert SERVICE in DEFAULT_SERVICES
    assert all("control" not in service for service in DEFAULT_SERVICES)
    for role in ("oracle-a", "oracle-b", "oracle-c", "contracts"):
        assert f"c-models-swan-staged@{role}.service" in DEFAULT_SERVICES
        assert f"actions.runner.TonyRHouston-c-models.swan-{role}.service" in DEFAULT_SERVICES


def test_controller_uses_census_without_error_swallowing():
    source = (Path(__file__).resolve().parents[1] / "swan_runner_control.sh").read_text()
    assert 'worker_census=/usr/local/libexec/c-models/swan_runner_workers.py' in source
    assert '/usr/bin/python3 "$worker_census"' in source
    assert 'worker_pids |' not in source
    resume = source.split('  resume)', 1)[1].split('  status)', 1)[0]
    assert resume.index('active_workers=$(worker_pids)') < resume.index('"$admission" stop')


@pytest.mark.parametrize("action", ["drain", "resume", "status"])
@pytest.mark.parametrize("code,pids,expected", [(70, "", 70), (0, "42", 75)])
def test_controller_never_stops_or_releases_busy_or_unknown_worker(
        tmp_path, action, code, pids, expected):
    if action == "status" and pids:
        expected = 0  # Status reports busy; it does not alter the host.
    source = (Path(__file__).resolve().parents[1] / "swan_runner_control.sh").read_text()
    marker = tmp_path / "drain"
    calls = tmp_path / "calls"
    census = tmp_path / "census.py"
    census.write_text(f"import sys\nprint({pids!r})\nsys.exit({code})\n")
    admission = tmp_path / "admission.py"
    admission.write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "with Path(os.environ['CALLS']).open('a') as f:\n"
        "    f.write('admission ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    for key, path in (("marker", marker), ("admission", admission), ("worker_census", census)):
        source = "\n".join(
            f"{key}={shlex.quote(str(path))}" if line.startswith(key + "=") else line
            for line in source.split("\n"))
    controller = tmp_path / "control.sh"
    controller.write_text(source)
    binary = tmp_path / "bin"
    binary.mkdir()
    for name, body in {
        "id": "echo 0",
        "install": "exit 0",  # Parent already exists; never request root ownership.
        "systemctl": 'echo "systemctl $*" >> "$CALLS"; echo active',
    }.items():
        program = binary / name
        program.write_text("#!/bin/sh\n" + body + "\n")
        program.chmod(0o755)
    result = subprocess.run(["/bin/sh", str(controller), action],
        env={**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "CALLS": str(calls)},
        capture_output=True, text=True, timeout=10)
    assert result.returncode == expected, result.stderr
    observed = calls.read_text() if calls.exists() else ""
    assert "admission stop" not in observed
    assert "systemctl stop" not in observed
    assert "systemctl start" not in observed
    assert marker.exists() == (action == "drain")
