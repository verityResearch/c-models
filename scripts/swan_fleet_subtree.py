#!/usr/bin/env python3
"""Read-only role-subtree reconciliation against authenticated lifetime records.

No baseline discovery, process writes or admission authority. The caller must
retain its original source/service authentication and serialize authorized
launch/migration. Escaped-account and all-state container checks are separate.
"""

from __future__ import annotations

from contextlib import ExitStack
import math
import os
import re
import sys

import swan_fleet_account_census as account
import swan_fleet_cgroups as cgroups
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import IdentityProbe, LinuxIdentityProbe, ProcessIdentity


def _within(root: str, path: str) -> bool:
    return path == root or path.startswith(root + "/")


def _path(value: str) -> None:
    if (type(value) is not str or len(value) > 4096 or not re.fullmatch(
            r"(?:/[A-Za-z0-9_@:-][A-Za-z0-9_.@:-]*){1,32}", value)):
        raise FleetUnavailable("subtree requires a canonical non-root cgroup")


def _baseline(root: str, expected: tuple[ProcessIdentity, ...]) -> tuple[ProcessIdentity, ...]:
    _path(root)
    if type(expected) is not tuple or len(expected) > 64:
        raise FleetUnavailable("explicit bounded authenticated baseline tuple required")
    seen = set()
    for item in expected:
        if (type(item) is not ProcessIdentity or type(item.pid) is not int
                or not 0 < item.pid < 2**32 - 1 or item.pid in seen
                or type(item.ppid) is not int or not 0 <= item.ppid < 2**32 - 1
                or type(item.starttime) is not int or not 0 < item.starttime < 2**64
                or any(type(ids) is not tuple or len(ids) != 4
                       or any(type(number) is not int or not 0 <= number < 2**32 - 1
                              for number in ids) for ids in (item.uids, item.gids))):
            raise FleetUnavailable("invalid or ambiguous subtree baseline")
        _path(item.cgroup)
        if not _within(root, item.cgroup):
            raise FleetUnavailable("baseline is outside the reviewed role subtree")
        seen.add(item.pid)
    return expected


def _context(context: account.Context, namespace: tuple[int, int]) -> None:
    if (type(context) is not tuple or len(context) != 3 or type(context[0]) is not str
            or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", context[0])
            or context[0] == "00000000-b7d1-4fb3-8897-7e5ed14229ce"
            or any(type(pair) is not tuple or len(pair) != 2
                   or any(type(number) is not int or not 0 < number < 2**64 for number in pair)
                   for pair in (*context[1:], namespace))):
        raise FleetUnavailable("explicit reviewed subtree observation context required")


def _census(proc: int, mount: int, budget: account._Budget, probe: IdentityProbe,
            root: str) -> tuple[account.TaskIdentity, ...]:
    tasks = []
    seen = set()
    for pid in account._numbers(proc, budget):
        if pid in seen:
            raise FleetUnavailable("duplicate process in subtree census")
        seen.add(pid)
        budget.processes += 1
        budget.check()
        tasks.extend(account._process(proc, pid, 0, mount, budget, probe,
            match=lambda task: _within(root, task.cgroup)))
    budget.check()
    return tuple(sorted(tasks, key=lambda task: (task.tgid, task.tid)))


class SubtreeGuard:
    """Two censuses within retained original scope/proc/baseline lifetimes.

    The supplied ExitStack owns only newly acquired descriptors. An enclosing
    daemon/service observer retains its original authenticated records too.
    Thread churn inside a still-authenticated leader is allowed between passes;
    each pass requires the complete group and exact credentials/placement.
    """

    def __init__(self, cgroup: str, expected: tuple[ProcessIdentity, ...], *,
                 expected_context: account.Context, cgroup_namespace: tuple[int, int],
                 stack: ExitStack, deadline: float | None = None,
                 probe: IdentityProbe | None = None):
        self.expected = _baseline(cgroup, expected)
        _context(expected_context, cgroup_namespace)
        if sys.platform != "linux":
            raise FleetUnavailable("subtree reconciliation requires Linux")
        self.budget = account._Budget()
        if deadline is not None:
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise FleetUnavailable("invalid subtree deadline")
            self.budget.deadline = min(self.budget.deadline, deadline)
        self.budget.check()
        self.cgroup, self.context, self.namespace = cgroup, expected_context, cgroup_namespace
        self.probe = probe if probe is not None else LinuxIdentityProbe()
        self.finished, self.closed = False, False
        stack.callback(self._invalidate)
        self.proc = os.open(account._PROC, account._FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, self.proc)
        self.mount = cgroups._mount_id(self.proc)
        self.scopes = []
        for path in sorted({cgroup, *(item.cgroup for item in self.expected)}):
            scope = stack.enter_context(cgroups.CgroupPopulationGuard(path))
            self.scopes.append((scope, scope.identity))
        self.held = []
        for item in self.expected:
            fd = self.probe.open_pidfd(item.pid)
            stack.callback(self.probe.close_pidfd, fd)
            self.held.append((fd, self.probe.pidfd_identity(fd), item))
        self._pass()

    def _invalidate(self) -> None:
        self.closed = True

    def _check(self) -> None:
        self.budget.check()
        if (self.closed or account._validate_proc(self.proc) != self.context
                or cgroups._mount_id(self.proc) != self.mount
                or cgroups._context() != (self.context[0], self.context[1], self.namespace)):
            raise FleetUnavailable("original subtree observation context changed")
        for fd, descriptor, item in self.held:
            if (self.probe.pidfd_identity(fd) != descriptor
                    or self.probe.pidfd_alive(fd) is not True or self.probe.pidfd_pid(fd) != item.pid
                    or self.probe.process(item.pid) != item or self.probe.pidfd_alive(fd) is not True):
                raise FleetUnavailable("original authenticated subtree baseline changed")
        for scope, original in self.scopes:
            value = scope.observe()
            if (value.cgroup != scope.cgroup or value.identity != original
                    or (original.boot_id, original.mount_namespace, original.cgroup_namespace) !=
                    (self.context[0], self.context[1], self.namespace)):
                raise FleetUnavailable("original subtree scope identity changed")
            occupied = any(_within(scope.cgroup, item.cgroup) for item in self.expected)
            for state in (value.first, value.last):
                if state.frozen or state.populated and not occupied:
                    raise FleetBusy("role subtree is populated without a baseline or frozen")
                if not state.populated and occupied:
                    raise FleetUnavailable("live baseline missing from kernel population")
        self.budget.check()

    def _pass(self) -> None:
        self._check()
        records = {item.pid: item for item in self.expected}
        leaders, seen = set(), set()
        for task in _census(self.proc, self.mount, self.budget, self.probe, self.cgroup):
            key = (task.tgid, task.tid)
            if key in seen:
                raise FleetUnavailable("duplicate task in subtree census")
            seen.add(key)
            item = records.get(task.tgid)
            if (item is None or task.leader_starttime != item.starttime
                    or task.uids != item.uids or task.gids != item.gids
                    or task.ppid != item.ppid or task.cgroup != item.cgroup
                    or task.state in {"Z", "X", "x"}):
                raise FleetBusy("role subtree has unexpected or unreconciled tasks")
            if task.tid == task.tgid:
                if task.starttime != item.starttime:
                    raise FleetUnavailable("subtree leader start time changed")
                leaders.add(task.tgid)
        if leaders != set(records):
            raise FleetUnavailable("authenticated leader missing from subtree census")
        self._check()

    def finish(self) -> None:
        """Complete the second census once; any failure consumes this attempt."""
        if self.finished or self.closed:
            raise FleetUnavailable("subtree observation is consumed or closed")
        self.finished = True
        self._pass()


def require_subtree_baseline(cgroup: str, expected: tuple[ProcessIdentity, ...], *,
                             expected_context: account.Context,
                             cgroup_namespace: tuple[int, int]) -> None:
    """Require a current exact baseline, without claiming reservation or Readiness."""
    try:
        with ExitStack() as stack:
            guard = SubtreeGuard(cgroup, expected, expected_context=expected_context,
                cgroup_namespace=cgroup_namespace, stack=stack)
            guard.finish()
        guard.budget.check()
    except (OSError, ValueError, TypeError) as exc:
        raise FleetUnavailable("subtree reconciliation unavailable") from exc
