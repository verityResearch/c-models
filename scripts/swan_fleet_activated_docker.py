#!/usr/bin/env python3
"""Read-only socket-activated Docker association; no direct-peer fallback.

PID1 remains the actual peer. Its retained listening socket must also belong
to the original declared dockerd MainPID. This is not protected launch history,
host-work absence, hostile-root exclusion or complete fleet Readiness.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import http.client
import os
import re
import select
import subprocess
import time

import swan_fleet_account_census as account
import swan_fleet_cgroups as cgroups
import swan_fleet_daemon_census as census
import swan_fleet_docker as docker
from swan_fleet_coordinator import Peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import ProcessIdentity
from swan_fleet_policy import _canonical
from swan_fleet_subtree import _context as _context_policy, _path


_FIELDS = {"Id", "LoadState", "ActiveState", "SubState", "Listen", "Accept",
           "Triggers", "InvocationID", "Job", "NeedDaemonReload"}


@dataclass(frozen=True)
class ActivatedPolicy:
    """Explicit reviewed policy, not values enrolled from current discovery."""

    docker: docker.DockerPolicy
    socket_unit: str
    host_context: account.Context
    cgroup_namespace: tuple[int, int]
    manager_executable: str
    manager_sha256: str
    manager_cgroup: str

    libnetwork_socket: str = ""

@dataclass(frozen=True)
class ActivatedObservation:
    """Current inherited-listener/API evidence, not readiness or launch proof."""

    docker: docker.DockerObservation
    manager_starttime: int
    socket_invocation: str
    listener: census.Endpoint
    authority: str = field(default="activated_daemon_observation_not_readiness", init=False)


def _listener_paths(policy: ActivatedPolicy) -> tuple[str, ...]:
    """Explicit default-Moby endpoint profile; no discovery or wildcard admission."""
    selected = policy.libnetwork_socket
    if type(selected) is not str:
        raise FleetUnavailable("explicit activated internal endpoint pin required")
    if not selected:
        return (policy.docker.socket,)
    if (policy.docker.engine_version != "29.1.3"
            or re.fullmatch(r"/var/run/docker/libnetwork/[0-9a-f]{12}\.sock", selected) is None):
        raise FleetUnavailable("activated internal endpoint outside reviewed Moby profile")
    paths = (policy.docker.socket, "/var/run/docker/metrics.sock", selected)
    if len(set(paths)) != 3:
        raise FleetUnavailable("activated internal endpoints alias")
    return paths


def _policy(policy: ActivatedPolicy) -> None:
    if type(policy) is not ActivatedPolicy:
        raise FleetUnavailable("explicit socket-activated policy required")
    docker._policy(policy.docker)
    _context_policy(policy.host_context, policy.cgroup_namespace)
    _canonical(policy.manager_executable, absolute=True)
    _path(policy.manager_cgroup)
    if (type(policy.socket_unit) is not str or re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.@:-]{0,127}\.socket", policy.socket_unit) is None
            or type(policy.manager_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", policy.manager_sha256) is None
            or policy.docker.boot_id != policy.host_context[0]
            or policy.manager_cgroup == policy.docker.cgroup
            or policy.manager_executable == policy.docker.executable):
        raise FleetUnavailable("invalid activated-daemon identity/context policy")

    _listener_paths(policy)

def _socket_state(policy: ActivatedPolicy, raw: bytes) -> str:
    if type(raw) is not bytes or len(raw) > 65536 or not raw.endswith(b"\n"):
        raise FleetUnavailable("socket unit output unavailable or unbounded")
    values = {}
    for line in raw.decode("utf-8", "strict").splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in _FIELDS or key in values:
            raise FleetUnavailable("malformed socket unit observation")
        values[key] = value
    expected = {"Id": policy.socket_unit, "LoadState": "loaded", "ActiveState": "active",
        "SubState": "running", "Listen": policy.docker.socket + " (Stream)",
        "Accept": "no", "Triggers": policy.docker.unit, "Job": "", "NeedDaemonReload": "no"}
    invocation = values.get("InvocationID", "")
    if (set(values) != _FIELDS or any(values[key] != value for key, value in expected.items())
            or re.fullmatch(r"[0-9a-f]{32}", invocation) is None or invocation == "0" * 32):
        raise FleetUnavailable("socket unit is not the exact active single-service profile")
    return invocation


def _unit(policy: ActivatedPolicy, deadline: float) -> str:
    """Bound one owned read-only systemctl child; never start/stop a unit."""
    argv = ["/usr/bin/systemctl", "show", policy.socket_unit, "--no-pager",
            "--property=" + ",".join(sorted(_FIELDS))]
    docker._remaining(deadline)
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}) as child:
        try:
            assert child.stdout is not None
            raw = bytearray()
            while True:
                if not select.select([child.stdout], [], [], docker._remaining(deadline))[0]:
                    raise FleetUnavailable("socket unit query exceeded deadline")
                block = os.read(child.stdout.fileno(), min(8192, 65537 - len(raw)))
                if not block:
                    break
                raw.extend(block)
                if len(raw) > 65536:
                    raise FleetUnavailable("socket unit query exceeded byte bound")
            if child.wait(timeout=docker._remaining(deadline)) != 0:
                raise FleetUnavailable("socket unit query failed")
            return _socket_state(policy, bytes(raw))
        finally:
            if child.poll() is None:
                child.kill()  # only this observer's systemctl query, never a unit
                child.wait(timeout=1)


class _HostView:
    def __init__(self, pid: int, proc: int, stack: ExitStack, context: account.Context):
        self.pid, self.proc, self.mount = pid, proc, cgroups._mount_id(proc)
        self.fd = os.open(str(pid), account._FLAGS | os.O_DIRECTORY, dir_fd=proc)
        stack.callback(os.close, self.fd)
        value = os.fstat(self.fd)
        self.identity = (value.st_dev, value.st_ino)
        self.namespaces = []
        for name, expected in (("mnt", context[1]), ("pid", context[2])):
            fd = os.open("ns/" + name, os.O_RDONLY | os.O_CLOEXEC, dir_fd=self.fd)
            stack.callback(os.close, fd)
            self.namespaces.append((name, fd, expected))
        self.check()

    def check(self) -> None:
        named = os.stat(str(self.pid), dir_fd=self.proc, follow_symlinks=False)
        held = os.fstat(self.fd)
        if (any((item.st_dev, item.st_ino) != self.identity for item in (held, named))
                or cgroups._mount_id(self.fd) != self.mount):
            raise FleetUnavailable("original activated process directory changed")
        for name, fd, expected in self.namespaces:
            named = os.stat("ns/" + name, dir_fd=self.fd)
            if any((item.st_dev, item.st_ino) != expected for item in (os.fstat(fd), named)):
                raise FleetUnavailable("activated process left reviewed host namespaces")


class _ActivatedIdentity(docker._DaemonIdentity):
    """Authenticate peer and MainPID separately, retaining their shared listener."""

    def __init__(self, policy: ActivatedPolicy, stack: ExitStack, deadline: float):
        super().__init__(policy.docker)
        self.activated, self.deadline = policy, deadline
        self.budget = census.Budget()
        self.budget.deadline = deadline
        self.socket_invocation = _unit(policy, deadline)
        self.proc = os.open("/proc", account._FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, self.proc)
        self._context()
        service = self.probe.service(policy.docker.unit)
        if (service.unit != policy.docker.unit or service.load_state != "loaded"
                or service.active_state != "active" or service.cgroup != policy.docker.cgroup
                or type(service.main_pid) is not int or not 1 < service.main_pid < 2**31
                or re.fullmatch(r"[0-9a-f]{32}", service.invocation_id) is None
                or service.invocation_id == "0" * 32):
            raise FleetUnavailable("activated Docker service is not the declared active MainPID")
        self.fds = []
        self.processes: list[ProcessIdentity] = []
        for pid, path, group, parent in ((1, policy.manager_executable, policy.manager_cgroup, 0),
                (service.main_pid, policy.docker.executable, policy.docker.cgroup, 1)):
            fd = self.probe.open_pidfd(pid)
            stack.callback(self.probe.close_pidfd, fd)
            process = self.probe.process(pid)
            if (process.pid != pid or process.ppid != parent or process.starttime < 1
                    or process.uids != (0, 0, 0, 0) or process.gids != (0, 0, 0, 0)
                    or process.cgroup != group or process.executable.path != path):
                raise FleetUnavailable("activated process does not match reviewed root identity")
            self.fds.append((fd, self.probe.pidfd_identity(fd)))
            self.processes.append(process)
        self.original = (self.processes[1], service, self.fds[1][1])
        self.views = [_HostView(process.pid, self.proc, stack, policy.host_context)
                      for process in self.processes]
        self.scopes = []
        for process in self.processes:
            scope = stack.enter_context(cgroups.CgroupPopulationGuard(process.cgroup))
            self.scopes.append((scope, scope.identity))
        self._lives(digest=True)
        self.listeners = [census.ListenerGuard(view, process, fd[0],
            (policy.docker.socket,) if index == 0 else _listener_paths(policy),
            stack, self.budget, allow_unrelated=index == 0)
            for index, (view, process, fd) in enumerate(zip(self.views, self.processes, self.fds))]
        self.endpoint: census.Endpoint | None = None
        self._shared()
        self.finished = False

    def _context(self) -> None:
        self.budget.check()
        p = self.activated
        if (account._validate_proc(self.proc) != p.host_context
                or cgroups._context() != (p.host_context[0], p.host_context[1], p.cgroup_namespace)):
            raise FleetUnavailable("activated observer is outside reviewed host context")

    def _lives(self, *, digest: bool = False) -> None:
        self._context()
        assert self.original is not None
        if self.probe.service(self.policy.unit) != self.original[1]:
            raise FleetUnavailable("original activated service invocation changed")
        for (fd, descriptor), process, expected in zip(self.fds, self.processes,
                (self.activated.manager_sha256, self.policy.executable_sha256)):
            if (self.probe.pidfd_identity(fd) != descriptor
                    or self.probe.pidfd_pid(fd) != process.pid or self.probe.pidfd_alive(fd) is not True
                    or self.probe.process(process.pid) != process):
                raise FleetUnavailable("original activated process lifetime changed")
            if digest and docker._daemon_digest(process.pid, process.executable) != expected:
                raise FleetUnavailable("activated executable digest changed")
            if self.probe.process(process.pid) != process or self.probe.pidfd_alive(fd) is not True:
                raise FleetUnavailable("activated process changed during digest observation")
        for view in self.views:
            view.check()
        for scope, original in self.scopes:
            value = scope.observe()
            if (value.identity != original or value.cgroup != scope.cgroup
                    or (original.boot_id, original.mount_namespace, original.cgroup_namespace) !=
                    (self.activated.host_context[0], self.activated.host_context[1],
                     self.activated.cgroup_namespace)
                    or any(not state.populated or state.frozen for state in (value.first, value.last))):
                raise FleetUnavailable("activated process cgroup identity/population changed")
        self._context()

    def _shared(self) -> census.Endpoint:
        self._lives()
        left, right = (guard.check() for guard in self.listeners)
        api = tuple(item for item in right if item.address == os.fsencode(self.activated.docker.socket))
        if (len(right) != len(_listener_paths(self.activated))
                or len(left) != 1 or left != api
                or self.endpoint is not None and left[0] != self.endpoint):
            raise FleetUnavailable("manager and daemon do not own the same original listener")
        self.endpoint = left[0]
        self._lives()
        return left[0]

    def check(self, peer: Peer, *, digest: bool = False) -> None:
        self._lives(digest=digest)
        if (peer.pid != 1 or peer.uid != 0 or peer.gid != 0
                or self.probe.pidfd_pid(peer.pidfd) != 1
                or self.probe.pidfd_identity(peer.pidfd) != self.fds[0][1]
                or self.probe.pidfd_alive(peer.pidfd) is not True):
            raise FleetUnavailable("activated socket peer is not original PID1")
        self._lives()

    def finish_activation(self) -> census.Endpoint:
        if self.finished:
            raise FleetUnavailable("activated observation already consumed")
        self.finished = True
        if _unit(self.activated, self.deadline) != self.socket_invocation:
            raise FleetUnavailable("socket unit invocation changed")
        endpoint = self._shared()
        self._lives(digest=True)
        self.budget.check()
        return endpoint


def observe_activated_daemon(policy: ActivatedPolicy) -> ActivatedObservation:
    """Observe an already-active socket/service pair; never auto-select a profile."""
    deadline = time.monotonic() + 5.0
    try:
        _policy(policy)
        with ExitStack() as stack:
            session = docker._DaemonSession(policy.docker, stack, deadline)
            identity = _ActivatedIdentity(policy, stack, deadline)
            session.identity = identity
            session.sample()
            session.sample()
            observed = session.finish()
            listener = identity.finish_activation()
            session.check()
            result = ActivatedObservation(observed, identity.processes[0].starttime,
                                          identity.socket_invocation, listener)
        docker._remaining(deadline)
        return result
    except (OSError, ValueError, TypeError, RecursionError, subprocess.SubprocessError,
            http.client.HTTPException) as exc:
        raise FleetUnavailable("activated daemon observation unavailable") from exc


def require_empty_activated_daemon(policy: ActivatedPolicy) -> None:
    """Require a fresh authenticated all-state empty default endpoint."""
    if observe_activated_daemon(policy).docker.containers:
        raise FleetBusy("activated daemon retains all-state container residue")
