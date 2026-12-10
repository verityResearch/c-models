"""Injected cgroup ownership tests; no host cgroups modified."""

from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
import pytest
import os
import io

import english_judge_conversion_review_v2_descendants as descendants


@pytest.mark.parametrize("fault", [None, "policy", "other_process", "move", "not_empty", "enable", "postcheck"])
def test_worker_placement_order(monkeypatch, fault):
    calls = []
    service = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    parent = Path("/sys/fs/cgroup/system.slice") / service
    monkeypatch.setattr(descendants, "os", SimpleNamespace(**vars(descendants.os)))
    monkeypatch.setattr(descendants.os, "stat", lambda path: SimpleNamespace(st_dev=1, st_ino=1))
    monkeypatch.setattr(descendants.os, "getpid", lambda: 123)
    monkeypatch.setattr(descendants.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(descendants.os, "listdir", lambda path: ["123"])
    monkeypatch.setattr(descendants.sys, "platform", "linux")
    monkeypatch.setattr(descendants, "open", lambda *args, **kwargs: io.StringIO(f"0::/system.slice/{service}\n"), raising=False)
    def step(name):
        calls.append(name)
        if fault == name:
            raise RuntimeError(name)
    monkeypatch.setattr(descendants, "_verify_service_policy", lambda path: step("policy"))
    reads = iter(["123\n999\n" if fault == "other_process" else "123\n", "123\n" if fault == "not_empty" else ""])
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: io.StringIO(next(reads)))
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: step("mkdir"))
    monkeypatch.setattr(descendants, "_write", lambda path, name, value: step("move" if name == "cgroup.procs" else "enable"))
    def postcheck():
        step("postcheck")
        return parent
    monkeypatch.setattr(descendants, "_owned_service_parent", postcheck)
    if fault:
        with pytest.raises(RuntimeError):
            descendants.prepare_synthetic_worker()
    else:
        assert descendants.prepare_synthetic_worker() == parent
        assert calls == ["policy", "mkdir", "move", "enable", "postcheck"]
    if fault in {"policy", "other_process", "move", "not_empty"}:
        assert "enable" not in calls


@pytest.mark.parametrize("fault", [None, "membership_read", "namespace_read", "namespace_shift", "controllers_read", "controllers_missing", "controllers_large"])
def test_service_parent_requires_complete_observations(monkeypatch, fault):
    monkeypatch.setattr(descendants, "_verify_service_policy", lambda parent: None)
    service = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    def membership(*args, **kwargs):
        if fault == "membership_read":
            raise OSError("membership")
        return io.StringIO(f"0::/system.slice/{service}/worker\n")
    monkeypatch.setattr(descendants, "open", membership, raising=False)
    monkeypatch.setattr(descendants, "os", SimpleNamespace(**vars(descendants.os)))
    def observe(path):
        if fault == "namespace_read":
            raise OSError("namespace")
        return SimpleNamespace(st_dev=1, st_ino=2 if fault == "namespace_shift" and path == "/proc/1/ns/cgroup" else 1)
    monkeypatch.setattr(descendants.os, "stat", observe)
    def controllers(path, **kwargs):
        if fault == "controllers_read":
            raise OSError("controllers")
        return io.StringIO("cpu memory" if fault == "controllers_missing" else "x" * 4097 if fault == "controllers_large" else "cpu memory pids\n")
    monkeypatch.setattr(Path, "open", controllers)
    if fault:
        with pytest.raises((OSError, RuntimeError)):
            descendants._owned_service_parent()
    else:
        assert descendants._owned_service_parent() == Path("/sys/fs/cgroup/system.slice") / service


@pytest.mark.parametrize("mutation", [None, "ControlGroup", "MainPID", "Delegate", "KillMode", "SendSIGKILL", "RuntimeMaxUSec", "TimeoutStopUSec", "duplicate", "exit"])
def test_fixed_service_policy(monkeypatch, mutation):
    parent = Path("/sys/fs/cgroup/system.slice/example.service")
    monkeypatch.setattr(descendants.os, "getpid", lambda: 123)
    fields = {"ControlGroup": "/system.slice/example.service", "MainPID": "123", "Delegate": "yes",
              "KillMode": "control-group", "SendSIGKILL": "yes", "RuntimeMaxUSec": "1min", "TimeoutStopUSec": "5s"}
    if mutation in fields:
        fields[mutation] = "wrong"
    output = "\n".join(f"{key}={value}" for key, value in fields.items())
    if mutation == "duplicate":
        output += "\nMainPID=123"
    def run(command, **kwargs):
        assert command[:3] == ["/usr/bin/systemctl", "show", "example.service"]
        assert kwargs["timeout"] == 5 and kwargs["env"]["LC_ALL"] == "C"
        return SimpleNamespace(returncode=1 if mutation == "exit" else 0, stdout=output)
    monkeypatch.setattr(descendants, "run_bounded_diagnostic", run)
    if mutation:
        with pytest.raises(RuntimeError):
            descendants._verify_service_policy(parent)
    else:
        descendants._verify_service_policy(parent)


@pytest.mark.parametrize("membership", ["0::/\n", "0::/system.slice/ssh.service\n", "0::/system.slice/cmodels-synthetic-supervisor-" + "a" * 32 + ".service/worker/extra\n", "0::/system.slice/cmodels-synthetic-supervisor-" + "a" * 32 + ".service/worker\n0::/other\n"])
def test_nonowned_service_membership_rejects(membership):
    with pytest.raises(RuntimeError):
        descendants._service_parent_from_membership(membership)


def test_worker_membership_resolves_its_own_service():
    service = "cmodels-synthetic-supervisor-" + "a" * 32 + ".service"
    assert descendants._service_parent_from_membership(f"0::/system.slice/{service}/worker\n") == Path("/sys/fs/cgroup/system.slice") / service


@pytest.mark.skipif(os.name != "posix", reason="owned pipe fixture")
def test_service_policy_rejects_oversized_stderr_from_owned_process(monkeypatch):
    parent = Path("/sys/fs/cgroup/system.slice/example.service")
    fields = {"ControlGroup": "/system.slice/example.service", "MainPID": str(os.getpid()),
              "Delegate": "yes", "KillMode": "control-group", "SendSIGKILL": "yes",
              "RuntimeMaxUSec": "1min", "TimeoutStopUSec": "5s"}
    output = "\n".join(f"{key}={value}" for key, value in fields.items())
    launch = subprocess.Popen
    owned = []

    def fixture(command, **kwargs):
        assert command[:3] == ["/usr/bin/systemctl", "show", "example.service"]
        child = launch([sys.executable, "-I", "-B", "-S", "-c",
                        f"import os; os.write(1, {output.encode()!r}); os.write(2, b'x'*4097)"],
                       **kwargs)
        owned.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", fixture)
    with pytest.raises(RuntimeError, match="output"):
        descendants._verify_service_policy(parent)
    assert len(owned) == 1 and owned[0].poll() is not None
    assert owned[0].stdout.closed and owned[0].stderr.closed


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pidfd cleanup fixture")
def test_early_exit_rejected_then_reaped_through_pidfd(tmp_path):
    child = subprocess.Popen([sys.executable, "-I", "-B", "-S", "-c", "raise SystemExit(12)"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    descriptor = None
    try:
        descriptor = os.pidfd_open(child.pid)
        observed = os.waitid(os.P_PIDFD, descriptor, os.WEXITED | os.WNOWAIT)
        assert observed is not None
        assert observed.si_status == 12
        with pytest.raises(RuntimeError, match="stop gate"):
            descendants.attach_stopped_child(tmp_path, child.pid)
        descendants.kill_and_reap_child(descriptor)
        child.returncode = 12  # Terminal status deliberately consumed by helper.
        with pytest.raises(ChildProcessError):
            os.waitid(os.P_PIDFD, descriptor, os.WEXITED | os.WNOHANG)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if child.returncode is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("fault", [None, "descriptor", "signal", "gone", "wait", "timeout", "nonterminal"])
def test_pidfd_cleanup_requires_terminal_reap(monkeypatch, fault):
    calls = []
    def send(fd, sig, info, flags):
        calls.append("signal")
        assert sig == signal.SIGKILL
        if fault == "signal":
            raise PermissionError("signal")
        if fault == "gone":
            raise ProcessLookupError("gone")
    def wait(*args):
        calls.append("wait")
        if fault == "wait":
            raise ChildProcessError("not our child")
        if fault == "timeout":
            return None
        return SimpleNamespace(si_code=descendants.os.CLD_STOPPED if fault == "nonterminal" else descendants.os.CLD_KILLED)
    monkeypatch.setattr(descendants.signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(descendants.os, "P_PIDFD", 3, raising=False)
    monkeypatch.setattr(descendants.os, "waitid", wait, raising=False)
    ticks = iter([0, 6])
    monkeypatch.setattr(descendants.time, "monotonic", lambda: next(ticks))
    if fault not in {None, "gone"}:
        with pytest.raises((ValueError, OSError, RuntimeError)):
            descendants.kill_and_reap_child(True if fault == "descriptor" else 7)
    else:
        descendants.kill_and_reap_child(7)
    assert calls == ([] if fault == "descriptor" else ["signal"] if fault == "signal" else ["signal", "wait"])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux stopped-child fixture")
def test_real_delayed_stop_is_observed_before_attachment(monkeypatch, tmp_path):
    child = subprocess.Popen([sys.executable, "-I", "-B", "-S", "-c",
                              "import os,signal,time; time.sleep(.05); os.kill(os.getpid(),signal.SIGSTOP); os._exit(99)"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    attached = []
    def write(directory, name, value):
        assert name == "cgroup.procs"
        assert value == str(child.pid)
        attached.append(child.pid)
        (directory / name).write_text(value + "\n")
    monkeypatch.setattr(descendants, "_write", write)
    try:
        descendants.attach_stopped_child(tmp_path, child.pid)
        assert attached == [child.pid]
        assert child.poll() is None
    finally:
        child.kill()
        child.wait(timeout=5)


@pytest.mark.parametrize("fault", [None, "pid", "running", "exited", "other_signal", "membership"])
def test_only_observed_stopped_child_attaches(monkeypatch, tmp_path, fault):
    writes = []
    ticks = iter([0, 6])
    monkeypatch.setattr(descendants.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(descendants.os, "getpid", lambda: 1)
    def observe(kind, pid, flags):
        assert kind == descendants.os.P_PID
        assert flags == descendants.os.WEXITED | descendants.os.WSTOPPED | descendants.os.WNOHANG | descendants.os.WNOWAIT
        return None if fault == "running" else SimpleNamespace(si_pid=pid,
            si_code=descendants.os.CLD_EXITED if fault == "exited" else descendants.os.CLD_STOPPED,
            si_status=signal.SIGTSTP if fault == "other_signal" else signal.SIGSTOP)
    monkeypatch.setattr(descendants.os, "waitid", observe)
    monkeypatch.setattr(descendants, "_write", lambda path, name, value: writes.append((name, value)))
    (tmp_path / "cgroup.procs").write_text("8\n" if fault == "membership" else "7\n")
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            descendants.attach_stopped_child(tmp_path, True if fault == "pid" else 7)
    else:
        descendants.attach_stopped_child(tmp_path, 7)
    assert writes == ([] if fault in {"pid", "running", "exited", "other_signal"} else [("cgroup.procs", "7")])


def test_attachment_waits_for_child_stop_gate(monkeypatch, tmp_path):
    results = iter([None, SimpleNamespace(si_pid=7, si_code=descendants.os.CLD_STOPPED, si_status=signal.SIGSTOP)])
    calls = []
    monkeypatch.setattr(descendants.os, "getpid", lambda: 1)
    monkeypatch.setattr(descendants.os, "waitid", lambda *args: next(results))
    monkeypatch.setattr(descendants.time, "monotonic", lambda: 0)
    monkeypatch.setattr(descendants.time, "sleep", lambda delay: calls.append("wait"))
    monkeypatch.setattr(descendants, "_write", lambda *args: calls.append("attach"))
    (tmp_path / "cgroup.procs").write_text("7\n")
    descendants.attach_stopped_child(tmp_path, 7)
    assert calls == ["wait", "attach"]


def test_control_write_never_creates_missing_interface(tmp_path):
    with pytest.raises(FileNotFoundError):
        descendants._write(tmp_path, "pids.max", "8")
    assert not (tmp_path / "pids.max").exists()


def test_control_write_rejects_link(tmp_path):
    target = tmp_path / "untouched"
    target.write_text("keep")
    (tmp_path / "pids.max").symlink_to(target)
    with pytest.raises(OSError):
        descendants._write(tmp_path, "pids.max", "8")
    assert target.read_text() == "keep"


@pytest.mark.parametrize("fault", [None, "configure", "body", "kill", "observe", "timeout", "remove"])
def test_owned_group_cleanup(monkeypatch, fault):
    calls = []
    monkeypatch.setattr(descendants.sys, "platform", "linux")
    monkeypatch.setattr(descendants.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(descendants, "_owned_service_parent", lambda: Path("/sys/fs/cgroup/system.slice/owned.service"), raising=False)
    monkeypatch.setattr(Path, "mkdir", lambda path, **kw: calls.append("mkdir"))
    def remove(path):
        calls.append("remove")
        if fault == "remove":
            raise OSError("remove")
    monkeypatch.setattr(Path, "rmdir", remove)
    def write(path, name, value):
        calls.append(name)
        if (fault == "configure" and name == "pids.max") or (fault == "kill" and name == "cgroup.kill"):
            raise OSError(fault)
    monkeypatch.setattr(descendants, "_write", write)
    def population(path):
        calls.append("observe")
        if fault == "observe":
            raise OSError("observe")
        return fault == "timeout"
    monkeypatch.setattr(descendants, "_populated", population)
    clock = iter([0, 6])
    monkeypatch.setattr(descendants.time, "monotonic", lambda: next(clock))
    def run():
        with descendants.owned_synthetic_descendants() as path:
            assert str(path).startswith("/sys/fs/cgroup/system.slice/owned.service/cmodels-synthetic-")
            calls.append("body")
            if fault == "body":
                raise OSError("body")
    if fault:
        with pytest.raises((OSError, RuntimeError)):
            run()
    else:
        run()
    assert "cgroup.kill" in calls
    assert ("remove" in calls) == (fault not in {"kill", "observe", "timeout"})


@pytest.mark.parametrize("payload,expected", [("populated 0\nfrozen 0\n", False), ("populated 1\n", True),
                                              ("", None), ("populated 2\n", None),
                                              ("populated 0\npopulated 1\n", None),
                                              pytest.param("x" * 4097, None, id="oversized-events")])
def test_kernel_population_observation(tmp_path, payload, expected):
    (tmp_path / "cgroup.events").write_text(payload)
    if expected is None:
        with pytest.raises(RuntimeError):
            descendants._populated(tmp_path)
    else:
        assert descendants._populated(tmp_path) is expected


@pytest.mark.skipif(sys.platform != "linux", reason="Linux proc identity fixture")
def test_native_original_child_identity_disappears_after_reap():
    child = subprocess.Popen([sys.executable, "-I", "-B", "-S", "-c", "import time; time.sleep(30)"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        identity = descendants.observe_process_identity(child.pid)
        assert identity["starttime"] > 0 and identity["proc_inode"] > 0
        assert descendants.observe_process_identity(child.pid) == identity
    finally:
        child.kill()
        child.wait(timeout=5)
    try:
        replacement = descendants.observe_process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        pass
    else:
        assert replacement != identity


@pytest.mark.skipif(os.name != "posix", reason="held-directory fixture")
@pytest.mark.parametrize("fault", [None, "oversized", "pid", "missing", "noninteger", "zero", "overflow", "symlink"])
def test_process_identity_anchors_and_bounds_stat(monkeypatch, tmp_path, fault):
    fields = ["S", "1", *(["0"] * 17), "456"]
    if fault in {"noninteger", "zero", "overflow"}:
        fields[19] = {"noninteger": "٤٥٦", "zero": "0", "overflow": str(2**64)}[fault]
    raw = f"{124 if fault == 'pid' else 123} (spaces ) and ) comm) " + " ".join(fields) + "\n"
    (tmp_path / "stat").write_text("x" * 4097 if fault == "oversized" else raw)
    if fault == "symlink":
        (tmp_path / "stat").rename(tmp_path / "target")
        (tmp_path / "stat").symlink_to(tmp_path / "target")
    opened = os.open
    descriptors = []
    def open_fixture(path, flags, **kwargs):
        if path == "/proc/123":
            path = tmp_path / "missing" if fault == "missing" else tmp_path
        fd = opened(path, flags, **kwargs)
        descriptors.append(fd)
        return fd
    monkeypatch.setattr(descendants, "os", SimpleNamespace(**dict(vars(os), open=open_fixture)))
    if fault:
        with pytest.raises((OSError, RuntimeError)):
            descendants.observe_process_identity(123)
    else:
        assert descendants.observe_process_identity(123) == {
            "starttime": 456, "proc_device": tmp_path.stat().st_dev, "proc_inode": tmp_path.stat().st_ino,
        }
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


@pytest.mark.parametrize("pid", [True, False, None, "123", 1, 0, -1, 2**31])
def test_process_identity_requires_exact_pid(pid):
    with pytest.raises(ValueError):
        descendants.observe_process_identity(pid)
