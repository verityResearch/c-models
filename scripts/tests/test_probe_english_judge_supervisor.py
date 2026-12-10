"""Fixture-selection tests, not privileged supervisor integration evidence."""

import pytest
import subprocess

from audits.probe_english_judge_supervisor import fixture_command, _cleanup_unit
import audits.probe_english_judge_supervisor as probe


@pytest.fixture(autouse=True)
def deny_native_processes(monkeypatch):
    """A stale transport mock must fail before any real supervisor command."""
    def denied(*args, **kwargs):
        pytest.fail("supervisor fixture attempted an unmocked native launch")
    monkeypatch.setattr(subprocess, "Popen", denied)


def test_native_launch_guard():
    with pytest.raises(pytest.fail.Exception, match="unmocked native launch"):
        probe.run_bounded_diagnostic(["/usr/bin/true"], timeout=1, env=probe._PROBE_ENV)


@pytest.mark.parametrize("scenario", ["normal", "timeout"])
def test_fixed_fixture(scenario):
    command = fixture_command(scenario)
    assert command[1:5] == ["-I", "-B", "-S", "-c"]
    assert "start_new_session=True" in command[-1]
    assert ("time.sleep(30)" in command[-1]) == (scenario == "timeout")


def test_no_arbitrary_command():
    with pytest.raises(ValueError):
        fixture_command("arbitrary-command")


@pytest.mark.parametrize("mutation", ["none", "active", "pid", "group", "missing", "duplicate"])
def test_cleanup_requires_complete_terminal_evidence(monkeypatch, mutation):
    fields = dict(LoadState="loaded", ActiveState="inactive", MainPID="0", ControlGroup="")
    if mutation == "active":
        fields["ActiveState"] = "active"
    elif mutation == "pid":
        fields["MainPID"] = "123"
    elif mutation == "group":
        fields["ControlGroup"] = "/still-present"
    elif mutation == "missing":
        del fields["MainPID"]
    status = "\n".join(f"{key}={value}" for key, value in fields.items())
    if mutation == "duplicate":
        status += "\nMainPID=0"

    def fake_run(command, *, timeout, env):
        assert timeout == (15 if command[0] == "/usr/bin/systemd-run" else 10)
        assert env == {"PATH": "/usr/bin:/bin", "LC_ALL": "C",
                                 "SYSTEMD_COLORS": "0", "SYSTEMD_PAGER": "cat"}
        return subprocess.CompletedProcess(command, 0, status if command[1] == "show" else "", "")

    monkeypatch.setattr(probe, "run_bounded_diagnostic", fake_run)
    if mutation == "none":
        _cleanup_unit("synthetic-test.service")
    else:
        with pytest.raises(RuntimeError):
            _cleanup_unit("synthetic-test.service")


@pytest.mark.parametrize("case", ["normal", "timeout", "bad_output", "cleanup_active"])
def test_probe_reports_only_after_verified_cleanup(monkeypatch, case):
    monkeypatch.setattr(probe.os, "geteuid", lambda: 0)
    monkeypatch.setattr(probe.sys, "platform", "linux")
    commands = []

    def fake_run(command, *, timeout, env):
        assert timeout == (15 if command[0] == "/usr/bin/systemd-run" else 10)
        assert env == {"PATH": "/usr/bin:/bin", "LC_ALL": "C",
                                 "SYSTEMD_COLORS": "0", "SYSTEMD_PAGER": "cat"}
        commands.append(command)
        if command[0] == "/usr/bin/systemd-run":
            output = "malformed" if case == "bad_output" else "DETACHED_CHILD_PID 999999999999\n"
            error = "Finished with result: timeout" if case == "timeout" else ""
            return subprocess.CompletedProcess(command, 1 if case == "timeout" else 0, output, error)
        if command[1] == "show":
            active = "active" if case == "cleanup_active" else "inactive"
            output = f"LoadState=loaded\nActiveState={active}\nMainPID=0\nControlGroup=\n"
            return subprocess.CompletedProcess(command, 0, output, "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(probe, "run_bounded_diagnostic", fake_run)
    scenario = "timeout" if case == "timeout" else "normal"
    if case in {"bad_output", "cleanup_active"}:
        with pytest.raises(RuntimeError):
            probe.run_probe(scenario)
    else:
        report = probe.run_probe(scenario)
        assert report["child_absent"] is True
        assert report["production_authority"] is False
        assert report["runtime_enrolled"] is False
        assert report["sealed_execution"] is False
        assert commands[-1][1] == "reset-failed"
    assert any(command[1] == "stop" for command in commands)


@pytest.mark.parametrize("failure", ["launch_timeout", "launch_error", "show_timeout", "reset_error"])
def test_partial_failures_never_release_report(monkeypatch, failure):
    """Cleanup must run even when launch fails; observation failure denies."""
    monkeypatch.setattr(probe.os, "geteuid", lambda: 0)
    monkeypatch.setattr(probe.sys, "platform", "linux")
    commands = []

    def fake_run(command, *, timeout, env):
        assert timeout == (15 if command[0] == "/usr/bin/systemd-run" else 10)
        assert env == probe._PROBE_ENV
        commands.append(command)
        if command[0] == "/usr/bin/systemd-run":
            if failure == "launch_timeout":
                raise RuntimeError("diagnostic command timed out")
            if failure == "launch_error":
                raise OSError("synthetic launch failure")
            return subprocess.CompletedProcess(command, 0, "DETACHED_CHILD_PID 999999999999\n", "")
        if command[1] == "show":
            if failure == "show_timeout":
                raise RuntimeError("diagnostic command timed out")
            return subprocess.CompletedProcess(
                command, 0, "LoadState=loaded\nActiveState=inactive\nMainPID=0\nControlGroup=\n", "",
            )
        return subprocess.CompletedProcess(
            command, int(failure == "reset_error" and command[1] == "reset-failed"), "", "",
        )

    monkeypatch.setattr(probe, "run_bounded_diagnostic", fake_run)
    expected = {
        "launch_timeout": RuntimeError,
        "launch_error": OSError,
        "show_timeout": RuntimeError,
        "reset_error": RuntimeError,
    }[failure]
    with pytest.raises(expected):
        probe.run_probe("normal")
    stop = [command for command in commands if command[1] == "stop"]
    assert len(stop) == 1
    launched_unit = commands[0][1].removeprefix("--unit=")
    assert stop[0][-1] == launched_unit
    assert launched_unit.startswith("cmodels-supervisor-fixture-")
    assert all(command[-1] == launched_unit for command in commands if command[1] == "reset-failed")
