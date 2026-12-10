"""Foreign-work snapshots and mandatory lifecycle checks; not fleet acceptance."""

from dataclasses import replace
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Callable, cast

import pytest

from test_swan_fleet_coordinator import InjectedDefaultDaemonGuard

import swan_fleet_host_activity as activity
from swan_fleet_gate import FleetBusy, FleetUnavailable
from test_swan_fleet_policy import tree  # noqa: F401
from test_swan_fleet_coordinator import fleet  # noqa: F401


UUID = "GPU-00000000-b077-42a3-8aa4-780f7319965c"
CONTEXT = ("00000000-b077-42a3-8aa4-780f7319965c", (1, 2), (1, 3))
POLICY = activity.HostActivityPolicy(CONTEXT, (1, 4), "a" * 64, "b" * 64,
                                     "595.71.05", (UUID,))


def gpu_xml(*, processes="", uuid=UUID, driver="595.71.05", mig="N/A"):
    return (f'<?xml version="1.0"?>\n'
        '<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">\n'
        f'<nvidia_smi_log><driver_version>{driver}</driver_version>'
        '<attached_gpus>1</attached_gpus><gpu id="00000000:01:00.0">'
        f'<uuid>{uuid}</uuid><mig_mode><current_mig>{mig}</current_mig>'
        f'<pending_mig>{mig}</pending_mig></mig_mode>'
        f'<processes>{processes}</processes></gpu></nvidia_smi_log>').encode()


def login_reply(shutdown=False, sleep=False, mode="", when=2**64 - 1):
    return b"\n".join(json.dumps({"type": kind, "data": value}).encode()
        for kind, value in (("b", shutdown), ("b", sleep), ("(st)", [mode, when]))) + b"\n"


def test_complete_explicit_gpu_inventory_can_be_idle():
    assert activity._gpu_idle(POLICY, gpu_xml()) is None


@pytest.mark.parametrize("kind", ["C", "G", "M", "O", "C+G", "M+C"])
def test_every_reported_gpu_process_type_blocks(kind):
    process = f"<process_info><pid>123</pid><type>{kind}</type></process_info>"
    with pytest.raises(FleetBusy, match="GPU"):
        activity._gpu_idle(POLICY, gpu_xml(processes=process))


@pytest.mark.parametrize("raw", [b"", b"N/A", b"<nvidia_smi_log/>",
    gpu_xml(uuid=UUID.replace("01234567", "11234567")), gpu_xml(driver="1.2.3"),
    gpu_xml(processes="N/A"), gpu_xml(mig="Enabled"),
    gpu_xml().replace(b"<processes></processes>", b""),
    gpu_xml().replace(b"<uuid>", b"<uuid/><uuid>"),
    gpu_xml().replace(b"<attached_gpus>1", b"<attached_gpus>0"),
    gpu_xml().replace(b"<processes>", b"<processes/><processes>"),
    gpu_xml(processes="<unexpected/>"),
    gpu_xml().replace(b' SYSTEM "nvsmi_device_v12.dtd"', b' [<!ENTITY x "foo">]')])
def test_incomplete_or_unsupported_gpu_evidence_denies(raw):
    with pytest.raises(FleetUnavailable):
        activity._gpu_idle(POLICY, raw)


def test_exact_empty_logind_tuple_and_degraded_manager_are_supported():
    assert activity._login_idle(login_reply()) is None
    assert activity._manager_idle(b'{"type":"s","data":"degraded"}\n') == "degraded"


@pytest.mark.parametrize("values", [{"shutdown": True}, {"sleep": True},
    {"mode": "reboot", "when": 123}, {"mode": "dry-poweroff", "when": 123}])
def test_scheduled_or_active_shutdown_sleep_blocks(values):
    with pytest.raises(FleetBusy): activity._login_idle(login_reply(**values))


@pytest.mark.parametrize("raw", [b"", login_reply(when=0), login_reply(when=True),
    login_reply(shutdown=cast(bool, 0)), login_reply(mode="unknown"),
    login_reply().replace(b'"type": "b"', b'"type":"b","type":"b"', 1),
    login_reply() + b"{}\n"])
def test_unknown_logind_evidence_is_not_idle(raw):
    with pytest.raises(FleetUnavailable): activity._login_idle(raw)


@pytest.mark.parametrize("state", ["stopping", "maintenance"])
def test_non_operational_manager_blocks(state):
    with pytest.raises(FleetBusy):
        activity._manager_idle(json.dumps({"type":"s", "data":state}).encode() + b"\n")


@pytest.mark.parametrize("changes", [{"gpu_uuids": ()}, {"gpu_uuids": (UUID, UUID)},
    {"gpu_uuids": [UUID]}, {"gpu_uuids": ("GPU-any",)},
    {"busctl_sha256": "A" * 64}, {"nvidia_smi_sha256": None},
    {"driver_version": ""}, {"host_context": ("bad", (1, 2), (1, 3))},
    {"cgroup_namespace": (True, 4)}])
def test_policy_cannot_be_discovered_or_omitted(changes):
    with pytest.raises(FleetUnavailable): activity._policy(replace(POLICY, **changes))


@pytest.mark.parametrize("name", ["rsync", "rclone", "dd", "ddrescue", "borg", "restic"])
def test_kernel_executable_matches_migration_even_deleted(name):
    assert activity._migration_name(f"/usr/bin/{name}") == name
    assert activity._migration_name(f"/opt/tools/{name} (deleted)") == name


def test_command_arguments_are_not_executable_evidence():
    assert activity._migration_name("/usr/bin/python3.12") is None
    assert activity._migration_name("/opt/not-rsync") is None


@pytest.mark.skipif(sys.platform != "linux", reason="fleet leases require Linux")
def test_coordinator_cannot_omit_foreign_activity_guard(tmp_path):
    from swan_fleet_coordinator import FleetCoordinator
    from swan_fleet_gate import FleetGate
    from test_swan_fleet_coordinator import Readiness, InjectedResourceGuard
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        coordinator = None
        try:
            with pytest.raises(FleetUnavailable, match="host activity guard"):
                coordinator = FleetCoordinator(gate, [], Readiness(), owner_uid=os.getuid(),
                                               resource_guard=InjectedResourceGuard())
        finally:
            if coordinator is not None:
                coordinator.close()


native = pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs and pidfds")


@pytest.fixture
def host_fixture(tree, monkeypatch):
    """Real files/proc/pidfds; injected protected ownership, query replies and PID set."""
    bus, nvidia = tree.root / "busctl", tree.root / "nvidia-smi"
    for target in (bus, nvidia):
        shutil.copyfile("/usr/bin/true", target)
        target.chmod(0o755)
    run = tree.root / "systemd"
    run.mkdir(mode=0o755)
    (run / "shutdown").mkdir(mode=0o755)
    original_anchor = activity.protected._anchored
    routes = {"/usr/bin/busctl": bus, "/usr/bin/nvidia-smi": nvidia, "/run/systemd": run}
    monkeypatch.setattr(activity.protected, "_anchored",
        lambda path, kind: original_anchor(str(routes[path]), kind))
    fd = os.open("/proc", os.O_RDONLY | os.O_DIRECTORY)
    try:
        context = activity.account._validate_proc(fd)
    finally:
        os.close(fd)
    namespace = activity.cgroups._context()[2]
    p = replace(POLICY, host_context=context, cgroup_namespace=namespace,
        busctl_sha256=hashlib.sha256(bus.read_bytes()).hexdigest(),
        nvidia_smi_sha256=hashlib.sha256(nvidia.read_bytes()).hexdigest())
    state = SimpleNamespace(policy=p, bus=bus, nvidia=nvidia, run=run, calls=[], pids=[os.getpid()],
        gpu=gpu_xml(), login=login_reply(), manager=b'{"type":"s","data":"running"}\n',
        after_query=lambda: None)
    def query(fd, argv, budget, limit):
        state.calls.append(tuple(argv))
        value = state.gpu if argv == activity._NVIDIA else (
            state.login if argv == activity._LOGIN else state.manager)
        state.after_query()
        return value
    monkeypatch.setattr(activity, "_query", query)
    monkeypatch.setattr(activity.account, "_numbers", lambda fd, budget: iter(state.pids))
    return state


@native
def test_observer_retains_sources_and_context_for_two_real_proc_passes(host_fixture):
    f = host_fixture
    result = activity.observe_host_activity(f.policy)
    assert result.scanned_processes == (1, 1)
    assert result.gpu_uuids == (UUID,)
    assert result.authority == "host_activity_snapshots_not_readiness"
    assert f.calls == [activity._MANAGER, activity._LOGIN, activity._NVIDIA] * 2
    assert all("--auto-start=no" in cmd and "--system" in cmd for cmd in f.calls if cmd != activity._NVIDIA)


@native
@pytest.mark.parametrize("fault", ["context", "binary-pin", "binary-replaced", "manager", "gpu", "deadline"])
def test_late_evidence_fault_never_returns_a_prior_success(host_fixture, monkeypatch, fault):
    f = host_fixture
    def late():
        if len(f.calls) != 6:
            return
        if fault == "context":
            monkeypatch.setattr(activity.account, "_validate_proc", lambda fd: CONTEXT)
        elif fault == "binary-pin":
            f.nvidia.write_bytes(b"\x7fELF" + b"changed" * 100)
        elif fault == "binary-replaced":
            replacement = f.nvidia.with_name("replacement")
            shutil.copyfile(f.nvidia, replacement)
            replacement.chmod(0o755)
            replacement.replace(f.nvidia)
        elif fault == "deadline":
            monkeypatch.setattr(activity.time, "monotonic", lambda: 10**20)
    f.after_query = late
    if fault in {"manager", "gpu"}:
        def before_second():
            if len(f.calls) == 3:
                if fault == "manager": f.manager = b'{"type":"s","data":"degraded"}\n'
                else: f.gpu = gpu_xml(processes="<process_info><pid>9</pid><type>G</type></process_info>")
        f.after_query = before_second
    with pytest.raises(FleetBusy if fault == "gpu" else FleetUnavailable):
        activity.observe_host_activity(f.policy)


@native
@pytest.mark.parametrize("kind", ["file", "directory", "symlink"])
def test_any_shutdown_marker_presence_blocks_before_external_queries(host_fixture, kind):
    marker = host_fixture.run / "shutdown/scheduled"
    if kind == "file": marker.write_text("opaque\n")
    elif kind == "directory": marker.mkdir()
    else: marker.symlink_to("missing")
    with pytest.raises(FleetBusy, match="marker"):
        activity.observe_host_activity(host_fixture.policy)
    assert host_fixture.calls == []


@native
def test_optional_shutdown_directory_absence_needs_protected_parent(host_fixture):
    (host_fixture.run / "shutdown").rmdir()
    assert activity.observe_host_activity(host_fixture.policy).scanned_processes == (1, 1)
    host_fixture.run.chmod(0o777)
    with pytest.raises(FleetUnavailable): activity.observe_host_activity(host_fixture.policy)


@native
@pytest.mark.parametrize("fault", ["symlink", "mode", "permission", "late-marker", "directory-replaced"])
def test_shutdown_marker_unknown_or_late_state_denies(host_fixture, monkeypatch, fault):
    f = host_fixture
    directory = f.run / "shutdown"
    if fault == "symlink":
        directory.rmdir()
        directory.symlink_to("missing")
    elif fault == "mode": directory.chmod(0o777)
    elif fault == "permission":
        original = activity.protected._open
        def denied(name, *args):
            if name == "shutdown": raise PermissionError(errno.EACCES, "test")
            return original(name, *args)
        monkeypatch.setattr(activity.protected, "_open", denied)
    else:
        def late():
            if len(f.calls) == 3:
                if fault == "late-marker": (directory / "scheduled").write_text("present")
                else:
                    directory.rename(f.run / "old-shutdown")
                    directory.mkdir(mode=0o755)
        f.after_query = late
    with pytest.raises(FleetBusy if fault == "late-marker" else FleetUnavailable):
        activity.observe_host_activity(f.policy)


@native
def test_fresh_guard_has_no_cached_success(host_fixture):
    f = host_fixture
    guard = activity.HostActivityGuard(f.policy)
    assert guard.require_idle() is None
    f.login = login_reply(sleep=True)
    with pytest.raises(FleetBusy): guard.require_idle()


@native
@pytest.mark.parametrize("deleted", [False, True])
def test_native_owned_migrator_is_seen_by_executable_without_arguments(tmp_path, deleted):
    target = tmp_path / "rsync"
    shutil.copyfile("/usr/bin/sleep", target)
    target.chmod(0o755)
    with subprocess.Popen([str(target), "30"], stdin=subprocess.DEVNULL) as child:
        fd = os.open("/proc", activity.account._FLAGS | os.O_DIRECTORY)
        try:
            if deleted: target.unlink()  # Only this test's disposable executable.
            with pytest.raises(FleetBusy, match=f"rsync \\(PID {child.pid}\\)"):
                activity._migration_process(fd, activity.cgroups._mount_id(fd), child.pid,
                    activity.account._Budget(), activity.LinuxIdentityProbe())
            assert child.poll() is None  # Observation did not signal foreign work.
        finally:
            os.close(fd)
            child.terminate()  # Only the owned test child; no fleet process.
            child.wait(timeout=3)


@native
@pytest.mark.parametrize("fault", ["exe-permission", "exe-missing", "exe-drift", "stat-drift", "pidfd-drift"])
def test_native_live_census_identity_failures_are_not_exits(monkeypatch, fault):
    pid = os.getpid()
    probe = activity.LinuxIdentityProbe()
    original_link, original_read = os.readlink, activity.account._read_at
    links, reads = [], []
    def link(name, *args, **kwargs):
        value = original_link(name, *args, **kwargs)
        if name == "exe":
            links.append(name)
            if fault == "exe-permission": raise PermissionError(errno.EACCES, "test")
            if fault == "exe-missing": raise FileNotFoundError(errno.ENOENT, "test")
            if fault == "exe-drift" and len(links) == 2: return "/usr/bin/other"
        return value
    def read(fd, name, *args):
        value = original_read(fd, name, *args)
        if name == "stat":
            reads.append(name)
            if fault == "stat-drift" and len(reads) == 2:
                end = value.rfind(")")
                fields = value[end + 2:].split()
                fields[19] = str(int(fields[19]) + 1)
                return value[:end + 2] + " ".join(fields)
        return value
    monkeypatch.setattr(os, "readlink", link)
    monkeypatch.setattr(activity.account, "_read_at", read)
    if fault == "pidfd-drift":
        original_id = probe.pidfd_identity
        calls = []
        def identity(fd):
            calls.append(fd)
            value = original_id(fd)
            return value if len(calls) == 1 else (value[0], value[1] + 1)
        monkeypatch.setattr(probe, "pidfd_identity", identity)
    fd = os.open("/proc", activity.account._FLAGS | os.O_DIRECTORY)
    try:
        with pytest.raises((FleetUnavailable, PermissionError)):
            activity._migration_process(fd, activity.cgroups._mount_id(fd), pid,
                                         activity.account._Budget(), probe)
    finally:
        os.close(fd)


@native
def test_proven_exited_owned_process_is_not_an_unreadable_live_process():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=3)
    fd = os.open("/proc", activity.account._FLAGS | os.O_DIRECTORY)
    try:
        assert activity._migration_process(fd, activity.cgroups._mount_id(fd), child.pid,
            activity.account._Budget(), activity.LinuxIdentityProbe()) is None
    finally:
        os.close(fd)


@native
@pytest.mark.parametrize("mode", ["success", "overflow", "nonzero", "timeout"])
def test_native_owned_query_executes_held_file_sanitizes_environment_and_reaps(monkeypatch, mode):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "hide-all")
    monkeypatch.setenv("LD_PRELOAD", "/untrusted/not-loaded")
    code = {"success": 'import os,sys,json;print(json.dumps([os.getcwd(),sys.stdin.read(),dict(os.environ),os.readlink("/proc/self/exe")]))',
        "overflow": 'import os;os.write(1,b"x"*1025)', "nonzero": "raise SystemExit(2)",
        "timeout": "import time;time.sleep(3)"}[mode]
    owned = []
    original = subprocess.Popen
    def launch(*args, **kwargs):
        child = original(*args, **kwargs)
        owned.append(child)
        return child
    monkeypatch.setattr(activity.subprocess, "Popen", launch)
    fd = os.open(str(Path(sys.executable).resolve()), os.O_RDONLY | os.O_CLOEXEC)
    budget = activity.account._Budget()
    if mode == "timeout": budget.deadline = time.monotonic() + 0.2
    try:
        if mode == "success":
            raw = activity._query(fd, ("fixed-test-query", "-I", "-c", code), budget, 1024)
            cwd, stdin, environment, executable = json.loads(raw)
            assert cwd == "/" and stdin == ""
            assert "CUDA_VISIBLE_DEVICES" not in environment and "LD_PRELOAD" not in environment
            assert environment["PATH"] == "/usr/bin:/bin" and environment["LC_ALL"] == "C"
            assert executable == str(Path(sys.executable).resolve())
        else:
            with pytest.raises(FleetUnavailable):
                activity._query(fd, ("fixed-test-query", "-I", "-c", code), budget, 1024)
        assert len(owned) == 1 and owned[0].poll() is not None
        with pytest.raises(ChildProcessError): os.waitpid(owned[0].pid, os.WNOHANG)
        assert not os.get_inheritable(fd)  # Parent-held source remains open and CLOEXEC.
    finally:
        os.close(fd)


@native
def test_actual_local_systemd_queries_are_read_only_and_parse_when_present():
    if not Path("/run/systemd/system").is_dir() or not Path("/usr/bin/busctl").is_file():
        pytest.skip("no running local systemd fixture")
    fd = os.open("/usr/bin/busctl", os.O_RDONLY | os.O_CLOEXEC)
    try:
        budget = activity.account._Budget()
        manager = activity._query(fd, activity._MANAGER, budget, activity._BUS_BYTES)
        login = activity._query(fd, activity._LOGIN, budget, activity._BUS_BYTES)
        # Local state is evidence, not a fixture that requires this user's host idle.
        for parser, raw in ((activity._manager_idle, manager), (activity._login_idle, login)):
            try: parser(raw)
            except FleetBusy: pass
    finally:
        os.close(fd)


@native
def test_activity_checks_bracket_readiness_under_real_gate_locks(fleet):
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.dispatch(operator, {"action": "resume"})
    events = []
    def activity_check():
        for name in ("transition.lock", "work.lock"):
            with (gate.root / name).open("rb") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not identities["a"].admission_finished
        events.append("activity")
    coordinator.host_activity_guard.require_idle = activity_check
    host.before_ci = lambda *args: events.append("readiness")
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    assert events == ["activity", "readiness", "activity"]
    assert gate.status()["leased"] and identities["a"].admission_finished


@native
@pytest.mark.parametrize("method", ["before_ci", "before_work", "before_resume", "after_ci", "after_work"])
@pytest.mark.parametrize("fault", ["busy", "unknown", "non-none"])
def test_late_activity_failure_keeps_admission_closed_and_existing_leases(fleet, method, fault):
    coordinator, gate, host, identities, peer, operator = fleet
    if method in {"before_ci", "after_ci"}:
        coordinator.dispatch(operator, {"action": "resume"})
    if method == "after_ci":
        coordinator.dispatch(peer, {"action": "ci-pre-main"})
        identities["a"].alive = False
    elif method == "after_work":
        coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        host.work.alive = False
    def failure():
        if fault == "busy": raise FleetBusy("known foreign activity")
        if fault == "unknown": raise FleetUnavailable("unknown foreign activity")
        return False
    setattr(host, method, lambda *args: setattr(coordinator.host_activity_guard, "require_idle", failure))
    def action():
        if method.startswith("after_"): coordinator.poll()
        elif method == "before_ci": coordinator.dispatch(peer, {"action": "ci-pre-main"})
        elif method == "before_work": coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
        else: coordinator.dispatch(operator, {"action": "resume"})
    if fault == "busy" and method.startswith("after_"):
        action()  # Cleanup holds known residue for a fresh later observation.
    else:
        with pytest.raises(FleetBusy if fault == "busy" else FleetUnavailable): action()
    assert gate.status()["leased"] is method.startswith("after_")
    if fault != "busy": assert coordinator.fatal and gate.status()["drained"]
    if method == "after_ci": assert not identities["a"].closed and "a" in coordinator.jobs
    elif method == "after_work": assert not host.work.closed and coordinator.work is not None
    elif method == "before_ci": assert not identities["a"].admission_finished


@native
def test_live_work_is_not_forced_to_be_gpu_idle_or_signalled(fleet):
    coordinator, gate, host, _identities, _peer, operator = fleet
    coordinator.dispatch(operator, {"action": "work", "argv": ["true"]})
    coordinator.host_activity_guard.require_idle = lambda: pytest.fail("idle query during live tracked work")
    coordinator.poll()
    assert coordinator.work is not None and host.work.alive and not host.work.closed
    assert gate.status()["leased"]


@native
@pytest.mark.parametrize("pids", [[], [1]])
def test_census_missing_its_live_observer_cannot_claim_complete(host_fixture, pids, monkeypatch):
    host_fixture.pids = pids
    monkeypatch.setattr(activity, "_migration_process", lambda *args: None)
    with pytest.raises(FleetUnavailable, match="observer"):
        activity.observe_host_activity(host_fixture.policy)


@native
@pytest.mark.parametrize("bound", ["processes", "bytes", "deadline"])
def test_shared_observation_budget_is_not_reset_between_passes(host_fixture, bound, monkeypatch):
    original = activity.account._Budget
    budgets = []
    def budget():
        result = original()
        budgets.append(result)
        if bound == "processes": result.processes = activity.account._MAX_PROCESSES - 1
        elif bound == "bytes": result.bytes = activity.account._MAX_BYTES - 1
        else: result.deadline = time.monotonic() - 1
        return result
    monkeypatch.setattr(activity.account, "_Budget", budget)
    with pytest.raises(FleetUnavailable): activity.observe_host_activity(host_fixture.policy)
    assert len(budgets) == 1


@native
@pytest.mark.parametrize("fault", ["missing", "symlink", "writable", "non-elf", "pin"])
def test_query_source_fault_denies_before_any_query(host_fixture, fault):
    f = host_fixture
    if fault == "missing": f.nvidia.unlink()
    elif fault == "symlink":
        f.nvidia.unlink()
        f.nvidia.symlink_to(f.bus)
    elif fault == "writable": f.nvidia.chmod(0o777)
    elif fault == "non-elf":
        f.nvidia.write_bytes(b"#!/bin/sh\nexit 0\n")
        f.policy = replace(f.policy, nvidia_smi_sha256=hashlib.sha256(f.nvidia.read_bytes()).hexdigest())
    else: f.policy = replace(f.policy, nvidia_smi_sha256="c" * 64)
    with pytest.raises(FleetUnavailable): activity.observe_host_activity(f.policy)
    assert f.calls == []


@native
@pytest.mark.parametrize("failure", [PermissionError(errno.EACCES, "test"), subprocess.TimeoutExpired("test", 1)])
def test_observer_normalizes_query_failures_without_exposing_arguments(host_fixture, monkeypatch, failure):
    def query(*args): raise failure
    monkeypatch.setattr(activity, "_query", query)
    with pytest.raises(FleetUnavailable, match="observation unavailable"):
        activity.observe_host_activity(host_fixture.policy)


@native
@pytest.mark.parametrize("failure", ["busy", "unknown", "non-none"])
def test_startup_foreign_work_keeps_persistent_drain(tmp_path, failure):
    from swan_fleet_coordinator import FleetCoordinator
    from swan_fleet_gate import FleetGate
    from test_swan_fleet_coordinator import Readiness, InjectedResourceGuard, InjectedHostActivityGuard
    root = tmp_path / "gate"
    FleetGate.initialize(root, owner_uid=os.getuid())
    foreign = InjectedHostActivityGuard()
    def check():
        if failure == "busy": raise FleetBusy("foreign work")
        if failure == "unknown": raise FleetUnavailable("unknown work")
        return False
    foreign.require_idle = cast(Callable[[], None], check)  # Deliberately invalid success value.
    with FleetGate(root, owner_uid=os.getuid()) as gate:
        def construct():
            return FleetCoordinator(gate, [], Readiness(), owner_uid=os.getuid(),
                resource_guard=InjectedResourceGuard(), host_activity_guard=foreign, default_daemon_guard=InjectedDefaultDaemonGuard())
        if failure == "busy":
            coordinator = construct()
            try:
                assert coordinator.fatal is None
                assert gate.status() == {"drained": True, "leased": False}
            finally:
                coordinator.close()
        else:
            with pytest.raises(FleetUnavailable): construct()
            assert gate.status() == {"drained": True, "leased": False}


def test_gpu_xml_depth_and_size_are_bounded():
    for raw in [b"x" * (activity._GPU_BYTES + 1),
                b"<nvidia_smi_log>" + b"<x>" * 18 + b"</x>" * 18 + b"</nvidia_smi_log>"]:
        with pytest.raises(FleetUnavailable): activity._gpu_idle(POLICY, raw)


def test_non_linux_observation_has_no_success_fallback(monkeypatch):
    monkeypatch.setattr(activity.sys, "platform", "darwin")
    with pytest.raises(FleetUnavailable, match="requires Linux"):
        activity.HostActivityGuard(POLICY).require_idle()


@native
def test_concrete_guard_late_gpu_residue_holds_real_worker_lease(host_fixture, fleet):
    f = host_fixture
    coordinator, gate, host, identities, peer, operator = fleet
    coordinator.host_activity_guard = activity.HostActivityGuard(f.policy)
    coordinator.dispatch(operator, {"action": "resume"})
    coordinator.dispatch(peer, {"action": "ci-pre-main"})
    identities["a"].alive = False
    host.after_ci = lambda *args: setattr(f, "gpu", gpu_xml(
        processes="<process_info><pid>55</pid><type>G</type></process_info>"))
    coordinator.poll()
    assert "a" in coordinator.jobs and not identities["a"].closed
    assert gate.status()["leased"] and coordinator.fatal is None
    assert len(f.calls) == 6 * 5 + 3  # Two guard calls per completed predicate; final GPU blocks.


@native
@pytest.mark.parametrize("fail_at", ["second-query", "final-hash"])
def test_owned_descriptor_cleanup_includes_failed_observations(host_fixture, monkeypatch, fail_at):
    before = set(os.listdir("/proc/self/fd"))
    f = host_fixture
    def late():
        if len(f.calls) == (2 if fail_at == "second-query" else 6):
            if fail_at == "second-query": raise PermissionError(errno.EACCES, "test")
            f.bus.write_bytes(b"\x7fELFbroken")
    f.after_query = late
    with pytest.raises(FleetUnavailable): activity.observe_host_activity(f.policy)
    assert set(os.listdir("/proc/self/fd")) == before
