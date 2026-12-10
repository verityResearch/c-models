#!/usr/bin/env python3
"""Read-only Linux account census and exact authenticated-baseline reconciliation.

Not a Readiness adapter. Callers must establish host namespaces and authenticate
the allowed service/Worker records, including protected payload provenance.
These snapshots do not serialize future forks, credential changes or migrations.
No command lines/environment, process writes, signals or service operations.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import sys
import time
from typing import Callable, Iterator, Sequence
import uuid

from swan_fleet_cgroups import _mount_id
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import (
    IdentityProbe, LinuxIdentityProbe, ProcessIdentity, _cgroup, _status_ids,
)


_PROC = Path("/proc")
_MAX_FILE = 65536
_MAX_PROCESSES = 16384
_MAX_TASKS = 32768
_MAX_BYTES = 128 * 1024 * 1024
_SECONDS = 5.0
_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
Context = tuple[str, tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class TaskIdentity:
    """Kernel credentials/lifetime; all threads of a related group are retained."""

    tgid: int
    tid: int
    leader_starttime: int
    starttime: int
    ppid: int
    state: str
    uids: tuple[int, int, int, int]
    gids: tuple[int, int, int, int]
    cgroup: str


@dataclass(frozen=True)
class AccountCensus:
    """A bounded observation in one procfs context, not host-idle authority."""

    uid: int
    context: Context
    tasks: tuple[TaskIdentity, ...]


class _Budget:
    def __init__(self) -> None:
        self.deadline = time.monotonic() + _SECONDS
        self.bytes = 0
        self.processes = 0
        self.tasks = 0

    def check(self) -> None:
        if (time.monotonic() > self.deadline or self.bytes > _MAX_BYTES
                or self.processes > _MAX_PROCESSES or self.tasks > _MAX_TASKS):
            raise FleetUnavailable("account census exceeded work bound")


def _uid(uid: int) -> None:
    if type(uid) is not int or not 0 < uid < 2**32 - 1:
        raise FleetUnavailable("account census requires an exact non-root UID")


def _kernel_read(fd: int, limit: int) -> bytes:
    data = bytearray()
    while len(data) <= limit:
        block = os.read(fd, min(8192, limit + 1 - len(data)))
        if not block:
            return bytes(data)
        data.extend(block)
    raise FleetUnavailable("kernel file exceeded byte bound")


def _validate_proc(fd: int) -> Context:
    """Require unfiltered direct procfs; caller still proves host namespaces."""
    with ExitStack() as stack:
        current = os.open(_PROC, _FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, current)
        held, named = os.fstat(fd), os.fstat(current)
        mount = _mount_id(fd)
        if ((held.st_dev, held.st_ino) != (named.st_dev, named.st_ino)
                or _mount_id(current) != mount):
            raise FleetUnavailable("procfs root identity changed")
        info = os.open("thread-self/mountinfo", _FLAGS, dir_fd=fd)
        stack.callback(os.close, info)
        if _mount_id(info) != mount:
            raise FleetUnavailable("procfs mountinfo was overmounted")
        rows = [line.split() for line in _kernel_read(info, 1024 * 1024).decode(
            "utf-8", "surrogateescape").splitlines()]
        selected = [row for row in rows if row and row[0] == str(mount)]
        if len(selected) != 1:
            raise FleetUnavailable("procfs mount is unavailable or ambiguous")
        row = selected[0]
        if (len(row) < 10 or row.count("-") != 1 or row.index("-") < 6
                or len(row) != row.index("-") + 4 or row[3] != "/"
                or row[4] != str(_PROC) or row[row.index("-") + 1] != "proc"
                or row[2] != f"{os.major(held.st_dev)}:{os.minor(held.st_dev)}"):
            raise FleetUnavailable("account census requires direct procfs")
        options = set(row[5].split(",") + row[-1].split(","))
        if any((option.startswith("hidepid=") and option not in {"hidepid=0", "hidepid=off"})
               or option.startswith(("subset=", "pidns=")) for option in options):
            raise FleetUnavailable("filtered procfs cannot establish account census")
        boot_path = str(_PROC / "sys/kernel/random/boot_id")
        for candidate in rows:
            if len(candidate) < 5 or candidate is row:
                continue
            path = candidate[4]
            if (re.match(re.escape(str(_PROC)) + r"/[0-9]+(?:/|$)", path)
                    or path.startswith(str(_PROC) + "/") and (
                        boot_path == path or boot_path.startswith(path + "/"))):
                raise FleetUnavailable("procfs identity path is overmounted")
        boot_fd = os.open("sys/kernel/random/boot_id", _FLAGS, dir_fd=fd)
        stack.callback(os.close, boot_fd)
        if _mount_id(boot_fd) != mount:
            raise FleetUnavailable("procfs boot identity was overmounted")
        boot = _kernel_read(boot_fd, 64).decode("ascii").strip()
        parsed = uuid.UUID(boot)
        if str(parsed) != boot or parsed.int == 0:
            raise FleetUnavailable("kernel boot identity is invalid")
        ns = [os.stat(f"thread-self/ns/{name}", dir_fd=fd) for name in ("mnt", "pid")]
        return boot, (ns[0].st_dev, ns[0].st_ino), (ns[1].st_dev, ns[1].st_ino)


def _numbers(fd: int, budget: _Budget) -> Iterator[int]:
    with os.scandir(fd) as entries:
        for entry in entries:
            budget.check()
            if re.fullmatch(r"[1-9][0-9]{0,9}", entry.name):
                number = int(entry.name)
                if number >= 2**32 - 1:
                    raise FleetUnavailable("invalid kernel task ID")
                yield number


def _read_at(fd: int, name: str, mount: int, budget: _Budget) -> str:
    budget.check()
    child = os.open(name, _FLAGS, dir_fd=fd)
    try:
        if not stat.S_ISREG(os.fstat(child).st_mode) or _mount_id(child) != mount:
            raise FleetUnavailable("task file is not on the retained procfs mount")
        raw = _kernel_read(child, _MAX_FILE)
        budget.bytes += len(raw)
        budget.check()
        return raw.decode("utf-8", "surrogateescape")
    finally:
        os.close(child)


def _stat_fields(raw: str, pid: int) -> tuple[int, int, str]:
    # Unlike Worker authentication, a census must retain zombie evidence.
    end = raw.rfind(")")
    if not raw.startswith(f"{pid} (") or end < len(str(pid)) + 2 or raw[end:end + 2] != ") ":
        raise FleetUnavailable("malformed task stat identity")
    fields = raw[end + 2:].split()
    if len(fields) < 20 or fields[0] not in {"R", "S", "D", "T", "t", "I", "P", "Z", "X", "x"}:
        raise FleetUnavailable("unknown task state")
    if (not re.fullmatch(r"[0-9]{1,10}", fields[1])
            or not re.fullmatch(r"(?:0|[1-9][0-9]{0,19})", fields[19])):
        raise FleetUnavailable("malformed task lifetime")
    parent, start = int(fields[1]), int(fields[19])
    if parent >= 2**32 - 1 or start >= 2**64:
        raise FleetUnavailable("invalid task parent or start time")
    return parent, start, fields[0]


def _status(raw: str, tgid: int, tid: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    ids = {}
    for line in raw.splitlines():
        key, separator, value = line.partition(":")
        if key in {"Tgid", "Pid"}:
            if not separator or key in ids or not re.fullmatch(r"[1-9][0-9]{0,9}", value.strip()):
                raise FleetUnavailable("malformed thread identity")
            ids[key] = int(value.strip())
    if ids != {"Tgid": tgid, "Pid": tid}:
        raise FleetUnavailable("thread does not belong to expected group")
    return _status_ids(raw)


def _task(fd: int, tgid: int, tid: int, leader_start: int,
          mount: int, budget: _Budget) -> TaskIdentity:
    if _mount_id(fd) != mount:
        raise FleetUnavailable("thread directory is overmounted")
    before = _stat_fields(_read_at(fd, "stat", mount, budget), tid)
    ids = _status(_read_at(fd, "status", mount, budget), tgid, tid)
    group = _cgroup(_read_at(fd, "cgroup", mount, budget))
    if _status(_read_at(fd, "status", mount, budget), tgid, tid) != ids:
        raise FleetUnavailable("thread credentials changed during census")
    after = _stat_fields(_read_at(fd, "stat", mount, budget), tid)
    if (before[:2] != after[:2]
            or _cgroup(_read_at(fd, "cgroup", mount, budget)) != group):
        raise FleetUnavailable("thread lifetime or membership changed")
    return TaskIdentity(tgid, tid, leader_start, after[1], after[0], after[2], *ids, group)


def _thread(task_root: int, tgid: int, tid: int, leader_start: int,
            mount: int, budget: _Budget) -> TaskIdentity:
    fd = os.open(str(tid), _FLAGS | os.O_DIRECTORY, dir_fd=task_root)
    try:
        return _task(fd, tgid, tid, leader_start, mount, budget)
    finally:
        os.close(fd)


def _process(root: int, pid: int, uid: int, mount: int, budget: _Budget,
             probe: IdentityProbe, *,
             match: Callable[[TaskIdentity], bool] | None = None) -> tuple[TaskIdentity, ...]:
    # A trusted subtree caller selects all credentials by kernel membership.
    # The account API retains its original any-credential UID selection.
    related = match if match is not None else lambda task: uid in task.uids
    with ExitStack() as stack:
        try:
            held = probe.open_pidfd(pid)
        except ProcessLookupError:
            return ()
        stack.callback(probe.close_pidfd, held)
        descriptor = probe.pidfd_identity(held)
        try:
            directory = os.open(str(pid), _FLAGS | os.O_DIRECTORY, dir_fd=root)
            stack.callback(os.close, directory)
            if _mount_id(directory) != mount or probe.pidfd_pid(held) != pid:
                raise FleetUnavailable("process directory/lifetime binding failed")
            before = _stat_fields(_read_at(directory, "stat", mount, budget), pid)
            task_root = os.open("task", _FLAGS | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, task_root)
            if _mount_id(task_root) != mount:
                raise FleetUnavailable("task enumeration is overmounted")
            tasks = []
            enumerated = set()
            for tid in _numbers(task_root, budget):
                if tid in enumerated:
                    raise FleetUnavailable("duplicate thread in census")
                enumerated.add(tid)
                budget.tasks += 1
                budget.check()
                try:
                    tasks.append(_thread(task_root, pid, tid, before[1], mount, budget))
                except (FileNotFoundError, ProcessLookupError):
                    # A live, present but unreadable thread is not an exit.
                    try:
                        os.stat(str(tid), dir_fd=task_root, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    raise
            after = _stat_fields(_read_at(directory, "stat", mount, budget), pid)
            if (before[:2] != after[:2] or probe.pidfd_identity(held) != descriptor
                    or probe.pidfd_pid(held) != pid):
                raise FleetUnavailable("process lifetime changed during census")
            if not tasks:
                if not probe.pidfd_alive(held):
                    terminal = _task(directory, pid, pid, before[1], mount, budget)
                    if terminal.state not in {"Z", "X", "x"}:
                        raise FleetUnavailable("dead group has inconsistent leader state")
                    return (terminal,) if related(terminal) else ()
                raise FleetUnavailable("live process has no inspectable threads")
            if not any(related(task) for task in tasks):
                return ()
            # Only relevant groups require a stable complete second pass;
            # unrelated UI/daemon thread churn is not account evidence.
            second = os.open("task", _FLAGS | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, second)
            if _mount_id(second) != mount:
                raise FleetUnavailable("task enumeration mount changed")
            wanted = {task.tid for task in tasks}
            seen = set()
            for tid in _numbers(second, budget):
                if tid not in wanted or tid in seen:
                    raise FleetUnavailable("related thread set changed during census")
                seen.add(tid)
            if seen != wanted:
                raise FleetUnavailable("related thread set changed during census")
            for task in tasks:
                current = _thread(task_root, pid, task.tid, before[1], mount, budget)
                # R/S scheduling changes are normal, unlike becoming a zombie.
                if (current.tgid, current.tid, current.leader_starttime, current.starttime,
                    current.ppid, current.uids, current.gids, current.cgroup) != (
                    task.tgid, task.tid, task.leader_starttime, task.starttime,
                    task.ppid, task.uids, task.gids, task.cgroup):
                    raise FleetUnavailable("related task identity changed")
                if current.state in {"Z", "X", "x"} and current.state != task.state:
                    raise FleetUnavailable("related task exited during census")
            return tuple(tasks)
        except (FileNotFoundError, ProcessLookupError):
            if probe.pidfd_identity(held) == descriptor and not probe.pidfd_alive(held):
                return ()
            raise


def census_account(uid: int) -> AccountCensus:
    """Observe all thread groups carrying an account UID; fail without partial data."""
    _uid(uid)
    if sys.platform != "linux":
        raise FleetUnavailable("account census requires Linux procfs and pidfds")
    budget = _Budget()
    try:
        root = os.open(_PROC, _FLAGS | os.O_DIRECTORY)
        with ExitStack() as stack:
            stack.callback(os.close, root)
            context = _validate_proc(root)
            mount = _mount_id(root)
            probe = LinuxIdentityProbe()
            tasks = []
            enumerated = set()
            for pid in _numbers(root, budget):
                if pid in enumerated:
                    raise FleetUnavailable("duplicate process in census")
                enumerated.add(pid)
                budget.processes += 1
                budget.check()
                tasks.extend(_process(root, pid, uid, mount, budget, probe))
            if _validate_proc(root) != context or _mount_id(root) != mount:
                raise FleetUnavailable("procfs context changed during census")
            budget.check()
            return AccountCensus(uid, context, tuple(sorted(tasks, key=lambda task: (task.tgid, task.tid))))
    except (OSError, ValueError) as exc:
        raise FleetUnavailable(f"account census unavailable: {exc}") from exc


def require_account_baseline(uid: int, expected: Sequence[ProcessIdentity], *,
                             expected_context: Context,
                             probe: IdentityProbe | None = None) -> None:
    """Reconcile only caller-authenticated records, retaining pidfds throughout.

    This does not authenticate the supplied baseline or replace service/payload
    policy. Never derive expected records from an arbitrary current UID list.
    """
    _uid(uid)
    if sys.platform != "linux":
        raise FleetUnavailable("baseline reconciliation requires Linux")
    if (not isinstance(expected, (tuple, list)) or len(expected) > 64
            or any(not isinstance(item, ProcessIdentity) for item in expected)
            or len({item.pid for item in expected}) != len(expected)
            or any(type(item.pid) is not int or not 0 < item.pid < 2**32 - 1
                   or type(item.starttime) is not int or not 0 < item.starttime < 2**64
                   or type(item.ppid) is not int or not 0 <= item.ppid < 2**32 - 1
                   or item.uids != (uid,) * 4 or len(item.gids) != 4
                   or any(type(number) is not int or not 0 <= number < 2**32 - 1
                          for number in (*item.uids, *item.gids)) for item in expected)):
        raise FleetUnavailable("invalid or ambiguous expected process baseline")
    if (type(expected_context) is not tuple or len(expected_context) != 3
            or not isinstance(expected_context[0], str)
            or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", expected_context[0])
            or expected_context[0] == "00000000-b7d1-4fb3-8897-7e5ed14229ce"
            or any(type(pair) is not tuple or len(pair) != 2
                   or any(type(number) is not int or not 0 < number < 2**64 for number in pair)
                   for pair in expected_context[1:])):
        raise FleetUnavailable("expected boot/namespace identity is invalid")
    expected = tuple(expected)
    budget = _Budget()
    probe = probe if probe is not None else LinuxIdentityProbe()
    records = {item.pid: item for item in expected}
    held = []
    try:
        with ExitStack() as stack:
            for item in expected:
                fd = probe.open_pidfd(item.pid)
                stack.callback(probe.close_pidfd, fd)
                held.append((fd, probe.pidfd_identity(fd), item))

            def check() -> None:
                budget.check()
                for fd, descriptor, item in held:
                    if (probe.pidfd_identity(fd) != descriptor
                            or not probe.pidfd_alive(fd) or probe.pidfd_pid(fd) != item.pid
                            or probe.process(item.pid) != item or not probe.pidfd_alive(fd)):
                        raise FleetUnavailable("authenticated baseline lifetime changed")

            check()
            for _ in range(2):
                census = census_account(uid)
                if census.uid != uid or census.context != expected_context:
                    raise FleetUnavailable("account census context changed")
                leaders = set()
                for task in census.tasks:
                    item = records.get(task.tgid)
                    if (item is None or task.leader_starttime != item.starttime
                            or task.uids != item.uids or task.gids != item.gids
                            or task.cgroup != item.cgroup or task.state in {"Z", "X", "x"}):
                        raise FleetBusy("account has unexpected or unreconciled tasks")
                    if task.tid == task.tgid:
                        if task.starttime != item.starttime or task.ppid != item.ppid:
                            raise FleetUnavailable("expected leader identity changed")
                        leaders.add(task.tgid)
                if leaders != set(records):
                    raise FleetUnavailable("expected leader missing from complete census")
                check()
    except (OSError, ValueError) as exc:
        raise FleetUnavailable(f"baseline reconciliation unavailable: {exc}") from exc
