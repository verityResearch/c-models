"""Explicit service/root seams plus real held-FD exec evidence; no installed service."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import cast

import pytest

import swan_fleet_identity as identity
import swan_fleet_launch as launch
import swan_fleet_service as service
import swan_fleet_private_daemon as private
from test_swan_fleet_private_daemon import policy as private_policy
from swan_fleet_coordinator import Peer, socket_peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from test_swan_fleet_launch import launcher, prepare, encoded, digest  # noqa: F401
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux service provenance")


class Probe:
    def __init__(self):
        self.processes = {}
        self.fds = {6: 90, 7: 100}
        self.closed = []
        self.dead = set()
        self.next_fd = 50
        self.hashes = {}
        self.unknown = False

    def process(self, pid): return self.processes[pid]
    def duplicate_pidfd(self, fd):
        self.next_fd += 1
        self.fds[self.next_fd] = self.fds[fd]
        return self.next_fd
    def pidfd_identity(self, fd): return 9, self.fds[fd]
    def pidfd_pid(self, fd): return self.fds[fd]
    def pidfd_alive(self, fd): return None if self.unknown else self.fds[fd] not in self.dead
    def close_pidfd(self, fd):
        self.closed.append(fd)
        del self.fds[fd]
    def worker_digest(self, pid, _expected): return self.hashes[pid]


@pytest.fixture
def observed(launcher, monkeypatch):
    plan = prepare(launcher)
    cfg = launch.parse_launch_policy(encoded(launcher.doc))
    role = identity.RoleIdentity(plan.role.name, plan.role.uid, plan.role.unit, plan.role.cgroup,
                                 f"{plan.role.install_root}/bin/Runner.Worker", "a" * 64)
    probe = Probe()
    exe = identity.ExecutableIdentity(cfg.python.path, 1, 2, 3, 4, 5)
    uid, gid = role.uid, plan.role.gid
    probe.processes = {
        90: identity.ProcessIdentity(90, 1, 900, (0, 0, 0, 0), (0, 0, 0, 0), role.cgroup, exe),
        100: identity.ProcessIdentity(100, 1, 1000, (uid, uid, uid, uid), (gid, gid, gid, gid), role.cgroup, exe),
    }
    probe.hashes = {90: cfg.python.sha256, 100: cfg.python.sha256}
    context = (cfg.host_boot_id, (4, 999), (4, 998))
    state = SimpleNamespace(invocation="a" * 32, context=context, census=[], residue=False,
                            command_fault=False, status_fault={}, namespaces={}, unit_fault=False)
    namespaces = {name: (dev, ino) for name, dev, ino in cfg.host_namespaces}
    monkeypatch.setattr(service.os, "geteuid", lambda: 0)
    monkeypatch.setattr(identity, "LinuxIdentityProbe", lambda: probe)
    monkeypatch.setattr(service, "_host_context", lambda _cfg: state.context)
    monkeypatch.setattr(service, "_namespace", lambda pid, name: state.namespaces.get(name, namespaces[name]))
    def kernel(path):
        if path == "/proc/sys/kernel/yama/ptrace_scope": return "1\n"
        if path.endswith("/children"): return ""
        pid = int(path.split("/")[2])
        proc = probe.processes[pid]
        fields = {"Uid": " ".join(map(str, proc.uids)), "Gid": " ".join(map(str, proc.gids)),
                  "Groups": str(proc.gids[0]), "TracerPid": "0", "Threads": "1", "NoNewPrivs": "1", "Seccomp": "2",
                  **{key: "0" * 16 for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}, **state.status_fault}
        return "".join(f"{key}:\t{value}\n" for key, value in fields.items())
    monkeypatch.setattr(launch, "_kernel_text", kernel)
    def command(pid):
        result = (cfg.python.path, "-I", "-S", f"{launch.HELPER_ROOT}/swan_fleet_launch.py",
                  "--policy", str(launcher.path), "--sha256", digest(encoded(launcher.doc)))
        if pid == 90: result += ("--prepare-start",)
        return result + (("--untrusted",) if state.command_fault else ())
    monkeypatch.setattr(service, "_command", command)
    def unit(*args, **kwargs):
        if state.unit_fault: raise FleetUnavailable("injected unit refusal")
        return state.invocation
    monkeypatch.setattr(launch, "_service_binding", unit)
    def census(uid, expected, **kwargs):
        state.census.append((uid, tuple(expected), kwargs["expected_context"]))
        if state.residue: raise FleetBusy("injected account residue")
    monkeypatch.setattr(service.account, "require_account_baseline", census)
    pin = launch.FilePin(str(launcher.path), digest(encoded(launcher.doc)))
    parent = str(Path(role.cgroup).parent)
    template = private_policy()
    daemon = replace(template, docker=replace(template.docker, socket=cfg.docker_socket,
        socket_gid=plan.role.gid, boot_id=cfg.host_boot_id, cgroup=parent + "/cm-role.service"),
        host_context=context, cgroup_parent=parent, cgroup_namespace=namespaces["cgroup"])
    state.daemons = []
    # Explicit positive private-observer seam; private native observation has
    # its separate suite. These records are not a privileged service verdict.
    mount = private.Mount(1, 0, "0:1", "/", "/run/containerd", ("ro",), (), "tmpfs", "tmpfs", ("ro",))
    child = replace(probe.processes[90], pid=301, ppid=300, cgroup=daemon.docker.cgroup)
    state.daemon_result = private.PrivateObservation(private.DockerObservation(
        daemon.docker.engine_id, daemon.docker.engine_version, 300, 3000, "c" * 32, ()),
        child, (4, 1001), (mount, replace(mount, mount_id=2, path="/run/containerd/s")),
        daemon.config_sha256, daemon.containerd_config_sha256, private.Census((), (), ()), ())
    def private_observation(profile, *, role_baseline):
        state.daemons.append((profile, role_baseline))
        return state.daemon_result
    monkeypatch.setattr(private, "observe_private_daemon", private_observation)
    registry = service.ListenerRegistry({role.name: pin}, daemon_policies={role.name: daemon})
    fixture = SimpleNamespace(registry=registry, role=role, plan=plan, cfg=cfg, probe=probe,
                              state=state, pin=pin, daemon=daemon, root_peer=Peer(90, 0, 0, 6),
                              peer=Peer(100, role.uid, plan.role.gid, 7))
    try:
        yield fixture
    finally:
        registry.close()


def registered(f):
    f.registry.prepare(f.root_peer, f.role)
    f.registry.register(f.peer, f.role)
    record = f.registry._listeners[f.role.name]
    f.probe.processes[100] = replace(record.observed.process, executable=record.observed.listener)
    f.probe.hashes[100] = record.observed.listener_sha256
    return record


def test_maintenance_stopped_registry_requires_no_live_listener(observed):
    f = observed
    f.registry.require_stopped(f.role)
    assert f.state.census and all(not expected for _, expected, _ in f.state.census)
    original = registered(f)
    with pytest.raises(FleetBusy): f.registry.require_stopped(f.role)
    assert f.registry._listeners[f.role.name] is original and original.is_alive()
    f.probe.dead.add(100)
    f.state.census.clear()
    f.registry.require_stopped(f.role)
    assert all(not expected for _, expected, _ in f.state.census)
    assert f.registry._listeners[f.role.name] is original


@pytest.mark.parametrize("fault", ["residue", "unknown_liveness", "missing_daemon", "changed_context"])
def test_maintenance_stopped_registry_retains_full_refusals(observed, fault):
    f = observed
    record = registered(f)
    f.probe.dead.add(100)
    if fault == "residue": f.state.residue = True
    elif fault == "unknown_liveness": f.probe.unknown = True
    elif fault == "missing_daemon": f.registry._daemons = None
    else: f.state.context = (record.observed.context[0], (4, 123), record.observed.context[2])
    with pytest.raises((FleetBusy, FleetUnavailable)): f.registry.require_stopped(f.role)


def test_native_observer_seams_keep_actual_pinned_file_hash_and_phase_census(observed):
    f = observed
    record = registered(f)
    expected = hashlib.sha256(Path(record.observed.listener.path).read_bytes()).hexdigest()
    assert record.observed.listener_sha256 == expected != hashlib.sha256(b"").hexdigest()
    assert f.state.census[0] == (f.role.uid, (), f.state.context)
    assert f.state.census[1] == (f.role.uid, (record.observed.process,), f.state.context)
    assert f.registry.baseline(f.role) == f.probe.processes[100]
    assert sorted(f.probe.fds.values()) == [90, 100, 100]


def test_registration_requires_prior_root_preparation(observed):
    f = observed
    with pytest.raises(FleetUnavailable, match="preparation missing"):
        f.registry.register(f.peer, f.role)
    assert f.probe.fds == {6: 90, 7: 100}


@pytest.mark.parametrize("field", ["invocation", "context", "pin", "unit"])
def test_preparation_cannot_be_reused_across_different_launch_context(observed, field):
    f = observed
    f.registry.prepare(f.root_peer, f.role)
    old = f.registry._prepared[f.role.name]
    if field == "invocation": f.state.invocation = "b" * 32
    elif field == "context": f.state.context = (old.context[0], (4, 1001), old.context[2])
    elif field == "pin": f.registry._prepared[f.role.name] = replace(old, pin=replace(old.pin, sha256="b" * 64))
    else: f.registry._prepared[f.role.name] = replace(old, unit_text=old.unit_text + "# other\n")
    with pytest.raises(FleetUnavailable, match="root-prepared"):
        f.registry.register(f.peer, f.role)
    assert f.probe.fds == {6: 90, 7: 100}
    assert not f.registry._listeners


@pytest.mark.parametrize("preparing", [True, False])
@pytest.mark.parametrize("fault", ["peer_uid", "peer_gid", "pidfd", "dead", "parent", "uid", "gid", "cgroup",
                                  "command", "digest", "namespace", "unit", "residue", "threads", "tracer", "groups"])
def test_native_observer_refuses_wrong_start_evidence_and_closes_owned_fd(observed, preparing, fault):
    f = observed
    peer = f.root_peer if preparing else f.peer
    proc = f.probe.processes[peer.pid]
    if fault == "peer_uid": peer = replace(peer, uid=999)
    elif fault == "peer_gid": peer = replace(peer, gid=999)
    elif fault == "pidfd": f.probe.fds[peer.pidfd] = 888
    elif fault == "dead": f.probe.dead.add(peer.pid)
    elif fault == "parent": f.probe.processes[peer.pid] = replace(proc, ppid=55)
    elif fault == "uid": f.probe.processes[peer.pid] = replace(proc, uids=(999,) * 4)
    elif fault == "gid": f.probe.processes[peer.pid] = replace(proc, gids=(999,) * 4)
    elif fault == "cgroup": f.probe.processes[peer.pid] = replace(proc, cgroup="/other.slice")
    elif fault == "command": f.state.command_fault = True
    elif fault == "digest": f.probe.hashes[peer.pid] = "f" * 64
    elif fault == "namespace": f.state.namespaces["pid"] = (4, 991)
    elif fault == "unit": f.state.unit_fault = True
    elif fault == "residue": f.state.residue = True
    elif fault == "threads": f.state.status_fault["Threads"] = "2"
    elif fault == "tracer": f.state.status_fault["TracerPid"] = "42"
    elif fault == "groups": f.state.status_fault["Groups"] = "12345"
    before = dict(f.probe.fds)
    with pytest.raises(FleetBusy if fault == "residue" else FleetUnavailable):
        service._observe(peer, f.role, f.pin, preparing=preparing)
    assert f.probe.fds == before


@pytest.mark.parametrize("field,value", [("NoNewPrivs", "0"), ("Seccomp", "0"),
                                       *[(key, "0" * 15 + "1") for key in
                                         ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")]])
def test_role_launch_and_listener_keep_kernel_security_profile(observed, field, value):
    f = observed
    record = registered(f)
    f.state.status_fault[field] = value
    with pytest.raises(FleetUnavailable, match="capability or sandbox"):
        record.baseline()


def test_pending_python_is_not_a_listener_baseline(observed):
    f = observed
    f.registry.prepare(f.root_peer, f.role)
    f.registry.register(f.peer, f.role)
    with pytest.raises(FleetUnavailable, match="has not become"):
        f.registry.baseline(f.role)
    with pytest.raises(FleetUnavailable, match="already recorded"):
        f.registry.register(f.peer, f.role)
    assert len(f.probe.fds) == 3  # Lost ACK does not release the original handle.


@pytest.mark.parametrize("fault", ["none", "extra", "different_listener", "different_worker", "parent"])
def test_worker_requires_exact_direct_listener_suffix(observed, fault):
    f = observed
    record = registered(f)
    listener = record.baseline()
    worker = replace(listener, pid=200, ppid=listener.pid, starttime=2000)
    chain = (worker, listener)
    if fault == "extra": chain = (worker, replace(worker, pid=300), listener)
    elif fault == "different_listener": chain = (worker, replace(listener, starttime=9999))
    elif fault == "different_worker": chain = (replace(worker, pid=201), listener)
    elif fault == "parent": chain = (replace(worker, ppid=1), listener)
    candidate = SimpleNamespace(pid=200, admission_processes=lambda: chain)
    if fault == "none": f.registry.require(f.role, candidate)
    else:
        with pytest.raises(FleetUnavailable, match="direct child"):
            f.registry.require(f.role, candidate)


def test_restart_never_adopts_a_running_listener(observed):
    f = observed
    registered(f)
    restarted = service.ListenerRegistry({f.role.name: f.pin})
    try:
        with pytest.raises(FleetUnavailable, match="no retained"):
            restarted.baseline(f.role)
        with pytest.raises(FleetUnavailable, match="preparation missing"):
            restarted.register(f.peer, f.role)
    finally:
        restarted.close()
    assert len(f.probe.fds) == 3


def test_live_or_unknown_old_listener_and_residue_block_new_preparation(observed):
    f = observed
    record = registered(f)
    with pytest.raises(FleetBusy, match="still held"): f.registry.prepare(f.root_peer, f.role)
    f.probe.unknown = True
    with pytest.raises(FleetUnavailable, match="unknown"): f.registry.prepare(f.root_peer, f.role)
    f.probe.unknown = False
    f.probe.dead.add(100)
    f.state.invocation = "c" * 32
    f.state.residue = True
    with pytest.raises(FleetBusy, match="account residue"):
        f.registry.prepare(f.root_peer, f.role)
    assert not record._closed
    f.state.residue = False
    f.registry.prepare(f.root_peer, f.role)
    assert record._closed and not f.registry._listeners


@pytest.mark.parametrize("field,value", [("uid", 9999), ("unit", "other.service"),
                                       ("worker_sha256", "f" * 64)])
def test_listener_baseline_cannot_be_used_with_a_different_configured_role(observed, field, value):
    f = observed
    registered(f)
    changed = replace(f.role, **{field: value})
    with pytest.raises(FleetUnavailable, match="role"):
        f.registry.baseline(changed)


@pytest.mark.parametrize("value", [None, 0, 1, "alive"])
def test_observation_rejects_non_boolean_peer_liveness(observed, monkeypatch, value):
    f = observed
    monkeypatch.setattr(f.probe, "pidfd_alive", lambda fd: value)
    with pytest.raises(FleetUnavailable):
        service._observe(f.root_peer, f.role, f.pin, preparing=True)
    assert f.probe.fds == {6: 90, 7: 100}


def test_duplicate_root_prepare_and_closed_registry_are_refused(observed):
    f = observed
    f.registry.prepare(f.root_peer, f.role)
    with pytest.raises(FleetUnavailable, match="duplicate"):
        f.registry.prepare(f.root_peer, f.role)
    f.registry.close()
    with pytest.raises(FleetUnavailable, match="closed"):
        f.registry.prepare(f.root_peer, f.role)


def test_unprivileged_native_observer_refuses_before_policy_read(monkeypatch):
    monkeypatch.setattr(service.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(launch, "_prepared", lambda *args: pytest.fail("policy accessed"))
    role = identity.RoleIdentity("oracle-a", 1003, "runner-a.service", "/system.slice/runner-a.service",
                                 "/nonexistent/bin/Runner.Worker", "a" * 64)
    pin = launch.FilePin("/nonexistent/launch.json", "a" * 64)
    with pytest.raises(FleetUnavailable, match="requires root"):
        service._observe(Peer(123, 1000, 1000, -1), role, pin, preparing=True)


def test_real_pidfd_stays_with_new_child_across_exec_then_reports_exit(tmp_path, monkeypatch):
    _exercise_pidfd_exec(tmp_path, monkeypatch, Path("/usr/bin/sleep"))


def test_real_pidfd_exec_handles_a_symlinked_sleep_command(tmp_path, monkeypatch):
    # Multicall coreutils may dispatch from the exec path, not the supplied argv[0].
    # Keep its recognized basename while testing a real, independently located alias.
    alias = tmp_path / "sleep"
    alias.symlink_to(Path("/usr/bin/sleep").resolve(strict=True))
    _exercise_pidfd_exec(tmp_path, monkeypatch, alias)


def _exercise_pidfd_exec(tmp_path, monkeypatch, command):
    """Real child/procfs/pidfd/exec; service, namespace and protected-origin context injected."""
    path = str(tmp_path / "exec.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    listener.settimeout(5)
    child = None
    record = None
    real_probe = identity.LinuxIdentityProbe()
    helper = ("import os,socket,sys; s=socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); "
              "s.sendall(b'R'); assert s.recv(1)==b'G'; s.close(); os.execv(sys.argv[2],['sleep','30'])")
    try:
        child = subprocess.Popen([sys.executable, "-I", "-S", "-c", helper, path, str(command)],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, start_new_session=True)
        connection, _ = listener.accept()
        with connection, socket_peer(connection) as peer:
            connection.settimeout(5)
            assert connection.recv(1) == b"R" and peer.pid == child.pid
            process = real_probe.process(child.pid)
            # Swan's /usr/bin/sleep is a symlink to the distro's implementation.
            # Bind the fixture to the kernel-visible target; production Listener
            # policies still require their own exact protected executable path.
            target = command.resolve(strict=True)
            executable = identity._executable(str(target), target.stat())
            context = ("synthetic-service-context", (1, 2), (3, 4))
            observation = SimpleNamespace(process=process, listener=executable, listener_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                config=None, role=None, unit_text="injected", context=context, invocation_id="b" * 32)
            held = real_probe.duplicate_pidfd(peer.pidfd)
            record = service.ListenerRecord(cast(service.StartObservation, observation), held, real_probe.pidfd_identity(held))
            monkeypatch.setattr(service, "_host_context", lambda cfg: context)
            monkeypatch.setattr(launch, "_service_binding", lambda *args: observation.invocation_id)
            monkeypatch.setattr(service, "_process_context", lambda *args, **kwargs: None)
            with pytest.raises(FleetUnavailable, match="has not become"): record.baseline()
            connection.sendall(b"G")
            deadline = time.monotonic() + 5
            while True:
                try:
                    if real_probe.process(child.pid).executable.path == str(target):
                        break
                except identity.IdentityUnavailable:
                    if child.poll() is None:
                        raise
                    _stdout, stderr = child.communicate(timeout=5)
                    pytest.fail(f"fixture exited before exec observation: {stderr!r}")
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert record.baseline() == replace(process, executable=executable)
            assert record.is_alive()
            child.terminate()
            _stdout, stderr = child.communicate(timeout=5)
            assert stderr == b"" and not record.is_alive()
            with pytest.raises(FleetUnavailable, match="exited"): record.baseline()
    finally:
        if child is not None:
            if child.poll() is None: child.kill()
            child.communicate(timeout=5)
        if record is not None: record.close()
        listener.close()
