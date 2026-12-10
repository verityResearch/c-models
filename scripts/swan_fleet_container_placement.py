#!/usr/bin/env python3
"""Read-only current container init/thread placement, not full fleet Readiness.

No process writes, daemon lifecycle, namespace enrollment or public CLI.
Descendant/orphan absence and authenticated per-job authorship remain separate.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field, replace
import http.client
import os
from pathlib import PurePosixPath
import time
from typing import Any

import swan_fleet_account_census as account
import swan_fleet_cgroups as cgroups
from swan_fleet_daemon_census import _entries
from swan_fleet_docker import (
    APPROVED_IMAGE, ContainerObservation, DockerObservation, DockerPolicy,
    _DaemonSession, _policy as _docker_policy,
)
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import LinuxIdentityProbe
from swan_fleet_policy import _canonical


_CONTAINERS = 64
_THREADS = 1024
_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


@dataclass(frozen=True)
class PlacementPolicy:
    """Reviewed caller context and role budget parent, never current enrollment."""

    docker: DockerPolicy
    host_context: account.Context
    cgroup_namespace: tuple[int, int]
    parent: str


@dataclass(frozen=True)
class Inspection:
    container: ContainerObservation
    pid: int
    started_at: str
    configured_parent: str


@dataclass(frozen=True)
class ContainerPlacement:
    inspection: Inspection
    scope: str | None
    scope_identity: cgroups.ScopeIdentity | None
    init_threads: tuple[account.TaskIdentity, ...]


@dataclass(frozen=True)
class PlacementObservation:
    docker: DockerObservation
    containers: tuple[ContainerPlacement, ...]
    authority: str = field(default="container_init_placement_not_readiness", init=False)


def _namespace(value: Any) -> bool:
    return (type(value) is tuple and len(value) == 2
            and all(type(part) is int and part > 0 for part in value))


def _policy(policy: PlacementPolicy) -> None:
    if type(policy) is not PlacementPolicy:
        raise FleetUnavailable("explicit container placement policy required")
    _docker_policy(policy.docker)
    _canonical(policy.parent, absolute=True)
    context = policy.host_context
    if (type(context) is not tuple or len(context) != 3
            or context[0] != policy.docker.boot_id or not all(_namespace(ns) for ns in context[1:])
            or not _namespace(policy.cgroup_namespace)
            or not policy.parent.endswith(".slice")
            or str(PurePosixPath(policy.docker.cgroup).parent) != policy.parent):
        raise FleetUnavailable("reviewed placement context or role slice is invalid")


def _inspection(item: ContainerObservation, raw: Any, parent: str) -> Inspection:
    if type(raw) is not dict or raw.get("Id") != item.id or raw.get("Image") != item.image_id:
        raise FleetUnavailable("inspection identity/image does not match complete census")
    if item.image_id != APPROVED_IMAGE:
        raise FleetBusy("role daemon contains an unapproved image")
    state, config = raw.get("State"), raw.get("HostConfig")
    if type(state) is not dict or type(config) is not dict or state.get("Status") != item.state:
        raise FleetUnavailable("inspection state does not match complete census")
    if item.state in {"restarting", "removing"}:
        raise FleetBusy("container is in a transitional state")
    live = item.state in {"running", "paused"}
    expected = {"Running": live, "Paused": item.state == "paused", "Restarting": False,
                "Dead": item.state == "dead"}
    pid, started, declared = state.get("Pid"), state.get("StartedAt"), config.get("CgroupParent")
    if (any(type(state.get(key)) is not bool or state[key] != value for key, value in expected.items())
            or type(pid) is not int or not (2 <= pid < 2**31 if live else pid == 0)
            or type(started) is not str or not 0 < len(started) <= 128
            or type(declared) is not str or declared not in {"", PurePosixPath(parent).name}):
        raise FleetUnavailable("inspection has invalid state/PID/parent values")
    return Inspection(item, pid, started, declared)


class _Thread:
    def __init__(self, root: int, tgid: int, tid: int, start: int, mount: int,
                 expected: str, stack: ExitStack, budget: account._Budget):
        self.root, self.tgid, self.tid, self.start = root, tgid, tid, start
        self.mount, self.expected, self.budget = mount, expected, budget
        self.probe = LinuxIdentityProbe()
        self.pidfd = os.pidfd_open(tid, os.O_EXCL)  # PIDFD_THREAD, not the leader's lifetime.
        stack.callback(os.close, self.pidfd)
        self.descriptor = self.probe.pidfd_identity(self.pidfd)
        self.fd = os.open(str(tid), _FLAGS, dir_fd=root)
        stack.callback(os.close, self.fd)
        info = os.fstat(self.fd)
        self.identity = info.st_dev, info.st_ino
        self.original = self._read()
        self.check()

    def _read(self) -> account.TaskIdentity:
        self.budget.tasks += 1
        value = account._task(self.fd, self.tgid, self.tid, self.start, self.mount, self.budget)
        if (value.cgroup != self.expected or value.state in {"Z", "X", "x"}
                or self.tid == self.tgid and value.starttime != self.start):
            raise FleetUnavailable("container init thread is dead or outside its exact scope")
        return replace(value, state="")  # Runnable/sleeping changes are not replacement.

    def check(self) -> None:
        self.budget.check()
        named = os.stat(str(self.tid), dir_fd=self.root, follow_symlinks=False)
        held = os.fstat(self.fd)
        if (any((info.st_dev, info.st_ino) != self.identity for info in (held, named))
                or self.probe.pidfd_pid(self.pidfd) != self.tid
                or self.probe.pidfd_identity(self.pidfd) != self.descriptor
                or self.probe.pidfd_alive(self.pidfd) is not True
                or self._read() != self.original):
            raise FleetUnavailable("original container init thread changed")


class _InitGroup:
    def __init__(self, pid: int, scope: str, proc: int, policy: PlacementPolicy,
                 paused: bool, stack: ExitStack, budget: account._Budget):
        self.pid, self.scope, self.proc, self.policy = pid, scope, proc, policy
        self.paused, self.budget = paused, budget
        self.probe = LinuxIdentityProbe()
        self.pidfd = self.probe.open_pidfd(pid)
        stack.callback(self.probe.close_pidfd, self.pidfd)
        self.descriptor = self.probe.pidfd_identity(self.pidfd)
        self.fd = os.open(str(pid), _FLAGS, dir_fd=proc)
        stack.callback(os.close, self.fd)
        self.mount = cgroups._mount_id(proc)
        if cgroups._mount_id(self.fd) != self.mount:
            raise FleetUnavailable("container process directory is overmounted")
        info = os.fstat(self.fd)
        self.identity = info.st_dev, info.st_ino
        self.start = account._stat_fields(account._read_at(self.fd, "stat", self.mount, budget), pid)[1]
        self.task_root = os.open("task", _FLAGS, dir_fd=self.fd)
        stack.callback(os.close, self.task_root)
        if cgroups._mount_id(self.task_root) != self.mount:
            raise FleetUnavailable("container task enumeration is overmounted")
        self.tids = _entries(self.task_root, _THREADS)
        if not self.tids or pid not in self.tids:
            raise FleetUnavailable("container init missing from complete thread set")
        self.threads = [_Thread(self.task_root, pid, tid, self.start, self.mount,
                               scope, stack, budget) for tid in self.tids]
        self.guard = stack.enter_context(cgroups.CgroupPopulationGuard(scope))
        self.scope_identity = self.guard.identity
        self.check()

    def check(self) -> None:
        self.budget.check()
        named = os.stat(str(self.pid), dir_fd=self.proc, follow_symlinks=False)
        held = os.fstat(self.fd)
        if (any((info.st_dev, info.st_ino) != self.identity for info in (held, named))
                or self.probe.pidfd_pid(self.pidfd) != self.pid
                or self.probe.pidfd_identity(self.pidfd) != self.descriptor
                or self.probe.pidfd_alive(self.pidfd) is not True
                or cgroups._mount_id(self.fd) != self.mount
                or _entries(self.task_root, _THREADS) != self.tids):
            raise FleetUnavailable("original container init or thread population changed")
        for thread in self.threads:
            thread.check()
        observed = self.guard.observe()
        expected = (self.policy.host_context[0], self.policy.host_context[1], self.policy.cgroup_namespace)
        identity = observed.identity
        if (observed.cgroup != self.scope or identity != self.scope_identity
                or (identity.boot_id, identity.mount_namespace, identity.cgroup_namespace) != expected
                or any(not value.populated or value.frozen != self.paused
                       for value in (observed.first, observed.last))):
            raise FleetUnavailable("actual container scope/context/population changed")
        for thread in self.threads:
            thread.check()
        if _entries(self.task_root, _THREADS) != self.tids:
            raise FleetUnavailable("container init thread set changed after scope observation")


class PlacementGuard:
    """Borrow one API/proc/scope lifetime; finish once, never reuse cached success."""

    def __init__(self, policy: PlacementPolicy, session: _DaemonSession, stack: ExitStack):
        _policy(policy)
        if session.policy != policy.docker or len(session.samples) != 1:
            raise FleetUnavailable("placement must join the original first API census")
        self.policy, self.session = policy, session
        self.budget = account._Budget()
        self.budget.deadline = session.deadline
        self.proc = os.open("/proc", _FLAGS)
        stack.callback(os.close, self.proc)
        self.finished = False
        self.items = session.samples[0]
        if len(self.items) > _CONTAINERS:
            raise FleetUnavailable("container placement count exceeded bound")
        self.values: list[tuple[Inspection, _InitGroup | None]] = []
        self._context()
        session.check()
        for item in self.items:
            self.budget.check()
            inspection = _inspection(item, session.inspect_container(item.id), policy.parent)
            group = None
            if inspection.pid:
                group = _InitGroup(inspection.pid, policy.parent + "/docker-" + item.id + ".scope",
                                   self.proc, policy, item.state == "paused", stack, self.budget)
            self.values.append((inspection, group))
        self._context()
        session.check()

    def _context(self) -> None:
        self.budget.check()
        expected = self.policy.host_context
        if (account._validate_proc(self.proc) != expected
                or cgroups._context() != (expected[0], expected[1], self.policy.cgroup_namespace)):
            raise FleetUnavailable("container observer is outside the reviewed host context")
        self.budget.check()

    def finish(self) -> tuple[ContainerPlacement, ...]:
        if self.finished:
            raise FleetUnavailable("container placement observation is already consumed")
        self.finished = True
        self._context()
        if len(self.session.samples) != 2 or any(items != self.items for items in self.session.samples):
            raise FleetUnavailable("all-state container population changed or is incomplete")
        result = []
        for original, group in self.values:
            self.budget.check()
            if group is not None:
                group.check()
            current = _inspection(original.container,
                                  self.session.inspect_container(original.container.id), self.policy.parent)
            if current != original:
                raise FleetUnavailable("container inspection changed across original lifetime")
            if group is not None:
                group.check()
            result.append(ContainerPlacement(original, None if group is None else group.scope,
                None if group is None else group.scope_identity,
                () if group is None else tuple(thread.original for thread in group.threads)))
        self._context()
        self.session.check()
        for _original, group in self.values:
            if group is not None:
                group.check()
        self._context()
        return tuple(result)


def observe_container_placement(policy: PlacementPolicy) -> PlacementObservation:
    """Observe current init placement; never infer descendant/orphan absence."""
    deadline = time.monotonic() + 5.0
    try:
        _policy(policy)
        with ExitStack() as stack:
            session = _DaemonSession(policy.docker, stack, deadline)
            session.sample()
            guard = PlacementGuard(policy, session, stack)
            session.sample()
            observed = session.finish()
            containers = guard.finish()
            result = PlacementObservation(observed, containers)
        guard.budget.check()
        return result
    except (OSError, ValueError, TypeError, RecursionError, http.client.HTTPException) as exc:
        raise FleetUnavailable("container placement unavailable or malformed") from exc
