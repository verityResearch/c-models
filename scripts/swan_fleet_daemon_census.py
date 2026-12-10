#!/usr/bin/env python3
"""Passive per-thread socket and global direct-child observations.

Caller retains authenticated socket-derived leaders, validated host procfs and
its shared deadline. Thread discovery never replaces those original leaders.
No namespace socket tables, children pseudo-files, kcmp, signals or socket I/O.
These are bounded snapshots, not continuous exclusion or full Readiness.
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes
from dataclasses import dataclass, replace
import os
import platform
import re
import socket
import stat
import sys
from typing import Protocol

from swan_fleet_account_census import (
    _Budget as _ProcBudget, _FLAGS, _numbers, _read_at, _stat_fields, _task, TaskIdentity,
)
from swan_fleet_cgroups import _mount_id
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import LinuxIdentityProbe, ProcessIdentity
from swan_fleet_policy import _canonical


_THREADS = 1024
_FDS = 16384
_VISITS = 65536
_ENDPOINTS = 32
_LIBC = ctypes.CDLL(None, use_errno=True)


class Budget(_ProcBudget):
    """One shared proc/link byte, deadline and descriptor-visit budget."""

    def __init__(self) -> None:
        super().__init__()
        self.descriptors = 0

    def visit(self) -> None:
        self.descriptors += 1
        self.check()
        if self.descriptors > _VISITS:
            raise FleetUnavailable("descriptor census exceeded total visit bound")


class View(Protocol):
    """Borrowed proc/process view whose root/namespace lifetime caller retains."""

    pid: int
    fd: int
    proc: int
    mount: int

    def check(self) -> None: ...


@dataclass(frozen=True, order=True)
class Endpoint:
    """Actual socket object identity, not the filesystem socket-node inode."""

    device: int
    inode: int
    cookie: int
    family: int
    kind: int
    protocol: int
    address: bytes
    accepting: bool


@dataclass(frozen=True, order=True)
class Child:
    pid: int
    parent: int
    starttime: int


@dataclass(frozen=True)
class Census:
    daemon_endpoints: tuple[Endpoint, ...]
    containerd_endpoints: tuple[Endpoint, ...]
    children: tuple[Child, ...]


def _native() -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise FleetUnavailable("native descriptor census requires Linux x86_64")


def _error(result: int) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def _getfd(pidfd: int, target: int) -> int:
    """Borrow the exact thread's file description without changing its flags."""
    _native()
    if any(type(value) is not int or not 0 <= value < 2**31 for value in (pidfd, target)):
        raise FleetUnavailable("invalid descriptor census index")
    _LIBC.syscall.restype = ctypes.c_long
    return _error(_LIBC.syscall(ctypes.c_long(438), ctypes.c_int(pidfd),
                               ctypes.c_int(target), ctypes.c_uint(0)))


def _option(fd: int, name: int, size: int = 4) -> int:
    buffer = ctypes.create_string_buffer(size)
    length = ctypes.c_uint(size)
    _error(_LIBC.getsockopt(ctypes.c_int(fd), ctypes.c_int(socket.SOL_SOCKET), ctypes.c_int(name),
                           ctypes.byref(buffer), ctypes.byref(length)))
    if length.value != size:
        raise FleetUnavailable("incomplete kernel socket option")
    return int.from_bytes(buffer.raw, sys.byteorder)


def _address(fd: int, family: int) -> bytes:
    buffer = ctypes.create_string_buffer(128)
    length = ctypes.c_uint(128)
    _error(_LIBC.getsockname(ctypes.c_int(fd), ctypes.byref(buffer), ctypes.byref(length)))
    if not 2 <= length.value <= 128:
        raise FleetUnavailable("kernel socket address exceeded bound")
    raw = buffer.raw[:length.value]
    if int.from_bytes(raw[:2], sys.byteorder) != family:
        raise FleetUnavailable("kernel socket family changed")
    address = raw[2:]
    if family == socket.AF_UNIX and address and address[0] != 0 and address.endswith(b"\0"):
        address = address[:-1]
    return address


def _endpoint(fd: int) -> Endpoint | None:
    _native()
    before = os.fstat(fd)
    if not stat.S_ISSOCK(before.st_mode):
        raise FleetUnavailable("duplicated socket was replaced with a non-socket")
    # Use libc metadata calls directly. Constructing a Python socket wrapper
    # can apply a global default timeout and mutate shared O_NONBLOCK flags.
    family, kind, protocol = _option(fd, 39), _option(fd, socket.SO_TYPE), _option(fd, 38)
    accepting, cookie = _option(fd, socket.SO_ACCEPTCONN), _option(fd, 57, 8)
    address = _address(fd, family)
    after = os.fstat(fd)
    if ((before.st_dev, before.st_ino, before.st_mode) !=
            (after.st_dev, after.st_ino, after.st_mode) or cookie == 0 or accepting not in {0, 1}):
        raise FleetUnavailable("kernel socket identity or listening state is invalid")
    bound_datagram = kind == socket.SOCK_DGRAM and (
        family == socket.AF_UNIX and bool(address)
        or family in {socket.AF_INET, socket.AF_INET6} and len(address) >= 2 and address[:2] != b"\0\0")
    if not accepting and not bound_datagram:
        return None
    return Endpoint(before.st_dev, before.st_ino, cookie, family, kind, protocol, address,
                    bool(accepting))


def _require_endpoints(actual: tuple[Endpoint, ...], paths: tuple[str, ...]) -> None:
    if (len(actual) != len(paths)
            or {item.address for item in actual} != {os.fsencode(path) for path in paths}
            or any(item.family != socket.AF_UNIX or item.kind != socket.SOCK_STREAM
                   or item.protocol != 0 or not item.accepting for item in actual)):
        raise FleetUnavailable("owned daemon endpoints do not match the private stream profile")


def _entries(fd: int, limit: int, *, zero: bool = False) -> tuple[int, ...]:
    names = []
    with os.scandir(fd) as entries:
        for item in entries:
            if (re.fullmatch(r"(?:0|[1-9][0-9]{0,9})" if zero else r"[1-9][0-9]{0,9}", item.name)
                    is None or int(item.name) >= 2**32 - 1):
                raise FleetUnavailable("malformed proc directory index")
            names.append(int(item.name))
            if len(names) > limit:
                raise FleetUnavailable("proc directory count exceeded bound")
    if len(set(names)) != len(names):
        raise FleetUnavailable("duplicate proc directory index")
    return tuple(sorted(names))


class _Thread:
    def __init__(self, view: View, tid: int, process: ProcessIdentity, stack: ExitStack,
                 budget: Budget, task_root: int):
        self.view, self.tid, self.process, self.budget = view, tid, process, budget
        self.probe = LinuxIdentityProbe()
        self.fd = os.open(str(tid), _FLAGS | os.O_DIRECTORY, dir_fd=task_root)
        stack.callback(os.close, self.fd)
        self.original = self._read()
        # This newly discovered thread is bracketed by its held proc identity.
        # It supplements, and never substitutes for, the socket-derived leader.
        self.pidfd = os.pidfd_open(tid, os.O_EXCL)  # Linux PIDFD_THREAD.
        stack.callback(os.close, self.pidfd)
        self.descriptor = self.probe.pidfd_identity(self.pidfd)
        self.directory = os.open("fd", _FLAGS | os.O_DIRECTORY, dir_fd=self.fd)
        stack.callback(os.close, self.directory)
        if _mount_id(self.directory) != view.mount:
            raise FleetUnavailable("thread FD directory is overmounted")
        self.check()

    def _read(self) -> TaskIdentity:
        self.budget.tasks += 1
        value = _task(self.fd, self.process.pid, self.tid, self.process.starttime,
                      self.view.mount, self.budget)
        if (value.uids != self.process.uids or value.gids != self.process.gids
                or value.cgroup != self.process.cgroup or value.state in {"Z", "X", "x"}):
            raise FleetUnavailable("daemon thread credentials/cgroup/liveness mismatch")
        # Ordinary runnable/sleeping transitions do not replace the task.
        return replace(value, state="")

    def check(self) -> None:
        if (self.probe.pidfd_pid(self.pidfd) != self.tid
                or self.probe.pidfd_identity(self.pidfd) != self.descriptor
                or self.probe.pidfd_alive(self.pidfd) is not True
                or self._read() != self.original):
            raise FleetUnavailable("original daemon thread lifetime changed")


class ListenerGuard:
    """Retain leader/listeners across checks; authenticate fresh thread snapshots."""

    def __init__(self, view: View, process: ProcessIdentity, pidfd: int,
                 paths: tuple[str, ...], stack: ExitStack, budget: Budget, *,
                 allow_unrelated: bool = False):
        _native()
        if (type(allow_unrelated) is not bool or type(paths) is not tuple or not 1 <= len(paths) <= _ENDPOINTS
                or len(set(paths)) != len(paths)):
            raise FleetUnavailable("exact bounded expected listener paths required")
        for path in paths:
            _canonical(path, absolute=True)
            if len(os.fsencode(path)) > 107:
                raise FleetUnavailable("expected Unix endpoint exceeds address bound")
        self.view, self.process, self.pidfd = view, process, pidfd
        self.paths, self.stack, self.budget = paths, stack, budget
        self.allow_unrelated = allow_unrelated
        self.probe = LinuxIdentityProbe()
        self.leader_identity = self.probe.pidfd_identity(pidfd)
        self._leader()
        self.task_root = os.open("task", _FLAGS | os.O_DIRECTORY, dir_fd=view.fd)
        stack.callback(os.close, self.task_root)
        if _mount_id(self.task_root) != view.mount:
            raise FleetUnavailable("daemon thread root is overmounted")
        self.held: dict[Endpoint, int] = {}
        self.original: tuple[Endpoint, ...] | None = None
        self._leader()

    def _leader(self) -> None:
        self.budget.check()
        self.view.check()
        if (self.view.pid != self.process.pid or self.probe.pidfd_pid(self.pidfd) != self.process.pid
                or self.probe.pidfd_identity(self.pidfd) != self.leader_identity
                or self.probe.pidfd_alive(self.pidfd) is not True
                or self.probe.process(self.process.pid) != self.process):
            raise FleetUnavailable("original socket-derived daemon leader changed")

    def _map(self, thread: _Thread) -> dict[int, str]:
        result = {}
        for number in _entries(thread.directory, _FDS, zero=True):
            self.budget.visit()
            target = os.readlink(str(number), dir_fd=thread.directory)
            if len(os.fsencode(target)) > 4096:
                raise FleetUnavailable("descriptor link exceeded byte bound")
            self.budget.bytes += len(os.fsencode(target))
            self.budget.check()
            result[number] = target
        return result

    def check(self) -> tuple[Endpoint, ...]:
        self._leader()
        with ExitStack() as snapshot:
            tids = _entries(self.task_root, _THREADS)
            if not tids or self.process.pid not in tids:
                raise FleetUnavailable("daemon leader is missing from thread census")
            threads = [
                _Thread(self.view, tid, self.process, snapshot, self.budget, self.task_root)
                for tid in tids
            ]
            return self._check_threads(threads, tids)

    def _check_threads(self, threads: list[_Thread],
                       tids: tuple[int, ...]) -> tuple[Endpoint, ...]:
        if _entries(self.task_root, _THREADS) != tids:
            raise FleetUnavailable("daemon thread population changed")
        endpoints: set[Endpoint] = set()
        for thread in threads:
            thread.check()
            before = self._map(thread)
            selected = {}
            for number, target in before.items():
                if not target.startswith("socket:"):
                    continue
                match = re.fullmatch(r"socket:\[([1-9][0-9]{0,19})\]", target)
                if match is None:
                    raise FleetUnavailable("malformed socket descriptor target")
                self.budget.check()
                duplicate = _getfd(thread.pidfd, number)
                try:
                    if os.fstat(duplicate).st_ino != int(match[1]):
                        raise FleetUnavailable("thread socket descriptor was reused")
                    endpoint = _endpoint(duplicate)
                    if (endpoint is not None and self.allow_unrelated
                            and endpoint.address not in {os.fsencode(path) for path in self.paths}):
                        continue
                    if endpoint is not None:
                        selected[number] = target
                        endpoints.add(endpoint)
                        if len(endpoints) > _ENDPOINTS or len(self.held) > _ENDPOINTS:
                            raise FleetUnavailable("daemon endpoint bound exceeded")
                        if endpoint not in self.held:
                            if len(self.held) >= _ENDPOINTS:
                                raise FleetUnavailable("retained daemon endpoint bound exceeded")
                            self.held[endpoint] = duplicate
                            self.stack.callback(os.close, duplicate)
                            duplicate = -1
                finally:
                    if duplicate >= 0:
                        os.close(duplicate)
            after = self._map(thread)
            if (not self.allow_unrelated and after != before
                    or self.allow_unrelated and any(after.get(number) != target
                                                   for number, target in selected.items())):
                raise FleetUnavailable("daemon thread FD table changed during census")
            thread.check()
        if _entries(self.task_root, _THREADS) != tids:
            raise FleetUnavailable("daemon thread population changed during census")
        actual = tuple(sorted(endpoints))
        _require_endpoints(actual, self.paths)
        if self.original is not None and actual != self.original:
            raise FleetUnavailable("owned daemon listener objects changed")
        for endpoint, fd in self.held.items():
            if _endpoint(fd) != endpoint:
                raise FleetUnavailable("retained daemon listener identity changed")
        # Earlier threads must still have their authenticated lifetimes after
        # later FD tables and retained listener objects have been inspected.
        for thread in threads:
            thread.check()
        if _entries(self.task_root, _THREADS) != tids:
            raise FleetUnavailable("daemon thread population changed during final recheck")
        self._leader()
        self.original = actual
        return actual


def direct_children(proc: int, parents: tuple[int, int], budget: Budget) -> tuple[Child, ...]:
    """Unfiltered global PPid walk; visibility errors are never missing children."""
    mount, result = _mount_id(proc), []
    for pid in _numbers(proc, budget):
        budget.processes += 1
        budget.check()
        directory = os.open(str(pid), _FLAGS | os.O_DIRECTORY, dir_fd=proc)
        try:
            if _mount_id(directory) != mount:
                raise FleetUnavailable("process census directory is overmounted")
            parent, start, _state = _stat_fields(_read_at(directory, "stat", mount, budget), pid)
            if parent in parents:
                after = _stat_fields(_read_at(directory, "stat", mount, budget), pid)
                if after[:2] != (parent, start):
                    raise FleetUnavailable("direct child parent/lifetime changed")
                result.append(Child(pid, parent, start))
        finally:
            os.close(directory)
    return tuple(sorted(result))


def require_children(actual: tuple[Child, ...], expected: Child) -> None:
    if expected not in actual:
        raise FleetUnavailable("original managed child is missing or changed")
    if actual != (expected,):
        raise FleetBusy("private daemon has unexpected direct child processes")


class RuntimeCensus:
    """Mandatory private-observer composition; two stable observations required."""

    def __init__(self, views: tuple[View, View], processes: tuple[ProcessIdentity, ProcessIdentity],
                 pidfds: tuple[int, int], paths: tuple[tuple[str, ...], tuple[str, ...]],
                 stack: ExitStack, deadline: float):
        self.budget = Budget()
        self.budget.deadline = deadline
        self.views, self.processes = views, processes
        self.guards = tuple(ListenerGuard(view, process, pidfd, expected, stack, self.budget)
                            for view, process, pidfd, expected in zip(views, processes, pidfds, paths))
        self.original: Census | None = None
        self.observations = 0
        self.valid = False

    def check(self) -> None:
        self.valid = False
        parent, child = self.processes
        parents = parent.pid, child.pid
        first = direct_children(self.views[0].proc, parents, self.budget)
        endpoints = tuple(guard.check() for guard in self.guards)
        last = direct_children(self.views[0].proc, parents, self.budget)
        if first != last:
            raise FleetUnavailable("direct child census changed")
        require_children(first, Child(child.pid, parent.pid, child.starttime))
        current = Census(endpoints[0], endpoints[1], first)
        if self.original is not None and current != self.original:
            raise FleetUnavailable("private runtime census changed")
        self.budget.check()
        self.original = current
        self.observations += 1
        self.valid = True

    def result(self) -> Census:
        if self.original is None or self.observations < 2 or not self.valid:
            raise FleetUnavailable("private runtime census requires two complete observations")
        self.budget.check()
        return self.original
