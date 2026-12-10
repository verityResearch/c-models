#!/usr/bin/env python3
"""Retain exact Linux cgroup identity while checking descendant population.

Read-only building block for the uninstalled fleet Readiness adapter. It never
launches, kills, migrates, freezes or removes a process/cgroup. Empty population
is only a point-in-time prerequisite, not admission, reaping or protection
against actors migrating processes outside the observed hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import sys
import uuid

from swan_fleet_gate import FleetBusy, FleetUnavailable


_ROOT = Path("/sys/fs/cgroup")
_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_LIMIT = 4096
_MOUNT_LIMIT = 1024 * 1024


@dataclass(frozen=True)
class Population:
    """One kernel sample, including all live descendants in the hierarchy."""

    populated: bool
    frozen: bool


@dataclass(frozen=True)
class ScopeIdentity:
    """Current boot/namespace/mount/inode binding, not host-namespace proof."""

    boot_id: str
    mount_namespace: tuple[int, int]
    cgroup_namespace: tuple[int, int]
    mount_id: int
    device: int
    inode: int


@dataclass(frozen=True)
class PopulationObservation:
    """Two bounded samples of the same retained scope; not a reservation."""

    cgroup: str
    identity: ScopeIdentity
    first: Population
    last: Population


def _read(fd: int, limit: int = _LIMIT) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    data = bytearray()
    while len(data) <= limit:
        block = os.read(fd, min(4096, limit + 1 - len(data)))
        if not block:
            return bytes(data)
        data.extend(block)
    raise FleetUnavailable("kernel observation exceeded byte bound")


def _read_path(path: str, limit: int = _LIMIT) -> bytes:
    fd = os.open(path, _FLAGS)
    try:
        return _read(fd, limit)
    finally:
        os.close(fd)


def _stat(fd: int) -> os.stat_result:
    return os.fstat(fd)


def _stamp(info: os.stat_result) -> tuple[int, int, int]:
    # Directory timestamps/link counts change when children come and go.
    return info.st_dev, info.st_ino, info.st_mode


def _metadata(fd: int, *, directory: bool) -> os.stat_result:
    info = _stat(fd)
    valid_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if (not valid_type or info.st_uid != 0 or info.st_gid != 0
            or info.st_mode & 0o7022 or info.st_nlink < 1
            or (not directory and info.st_nlink != 1)):
        raise FleetUnavailable("unprotected or unsupported cgroup object")
    return info


def _open_anchor() -> int:
    """Recheck protected ancestry without traversing any pathname symlink."""
    fd = os.open("/", _FLAGS | os.O_DIRECTORY)
    try:
        _metadata(fd, directory=True)
        for part in _ROOT.parts[1:]:
            child = os.open(part, _FLAGS | os.O_DIRECTORY, dir_fd=fd)
            old, fd = fd, child
            os.close(old)
            _metadata(fd, directory=True)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _mount_id(fd: int) -> int:
    raw = _read_path(f"/proc/thread-self/fdinfo/{fd}").decode("ascii")
    values = [line.split(":", 1)[1].strip() for line in raw.splitlines()
              if line.startswith("mnt_id:")]
    if len(values) != 1 or not re.fullmatch(r"[1-9][0-9]{0,19}", values[0]):
        raise FleetUnavailable("missing or malformed descriptor mount identity")
    return int(values[0])


def _validate_mount(fd: int) -> None:
    mount_id = _mount_id(fd)
    rows = [line.split() for line in _read_path(
        "/proc/thread-self/mountinfo", _MOUNT_LIMIT).decode("utf-8", "surrogateescape").splitlines()]
    matches = [row for row in rows if row and row[0] == str(mount_id)]
    if len(matches) != 1:
        raise FleetUnavailable("cgroup mount missing or ambiguous")
    row = matches[0]
    device = os.fstat(fd).st_dev
    if (len(row) < 10 or row.count("-") != 1 or row.index("-") < 6
            or len(row) != row.index("-") + 4
            or row[2] != f"{os.major(device)}:{os.minor(device)}"
            or row[3] != "/" or row[4] != str(_ROOT)
            or row[row.index("-") + 1] != "cgroup2"):
        raise FleetUnavailable("scope requires the direct unified cgroup2 mount")


def _context() -> tuple[str, tuple[int, int], tuple[int, int]]:
    boot = _read_path("/proc/sys/kernel/random/boot_id", 64).decode("ascii").strip()
    if str(uuid.UUID(boot)) != boot or uuid.UUID(boot).int == 0:
        raise FleetUnavailable("kernel boot identity unavailable")
    namespaces = [os.stat(f"/proc/thread-self/ns/{name}") for name in ("mnt", "cgroup")]
    return boot, (namespaces[0].st_dev, namespaces[0].st_ino), (
        namespaces[1].st_dev, namespaces[1].st_ino)


def _population(raw: bytes) -> Population:
    if len(raw) > _LIMIT or not raw.endswith(b"\n"):
        raise FleetUnavailable("incomplete cgroup population")
    values = {}
    for line in raw.splitlines():
        match = re.fullmatch(rb"(populated|frozen) ([01])", line)
        if match is None or match[1] in values:
            raise FleetUnavailable("malformed cgroup population")
        values[match[1]] = match[2] == b"1"
    if set(values) != {b"populated", b"frozen"}:
        raise FleetUnavailable("unknown cgroup population")
    return Population(values[b"populated"], values[b"frozen"])


class CgroupPopulationGuard:
    """Hold a trusted non-root scope until its caller finishes reconciliation.

    The caller must run in the host namespaces and serialize all authorized
    launch/migration against its gate. Missing auto-removed scopes fail closed;
    this does not recover old leases or enumerate escaped account processes.
    """

    def __init__(self, cgroup: str):
        self._descriptors: list[int] = []
        self._closed = False
        if (sys.platform != "linux" or type(cgroup) is not str
                or len(cgroup) > _LIMIT or not re.fullmatch(
                    r"(?:/[A-Za-z0-9_@:-][A-Za-z0-9_.@:-]*){1,32}", cgroup)
                or any(part in {".", ".."} for part in cgroup.split("/"))):
            raise FleetUnavailable("requires Linux and a bounded canonical non-root cgroup")
        self.cgroup = cgroup
        self._names = [*cgroup.split("/")[1:], "cgroup.type", "cgroup.events"]
        self._directory_count = len(self._names) - 1
        try:
            self._context_identity = _context()
            self._descriptors.append(_open_anchor())
            _validate_mount(self._descriptors[0])
            mount_id = _mount_id(self._descriptors[0])
            for index, name in enumerate(self._names, 1):
                directory = index < self._directory_count
                parent = self._descriptors[-1] if directory else self._descriptors[
                    self._directory_count - 1]
                self._descriptors.append(os.open(name,
                    _FLAGS | (os.O_DIRECTORY if directory else 0), dir_fd=parent))
                _metadata(self._descriptors[-1], directory=directory)
            self._stamps = [_stamp(_metadata(fd, directory=i < self._directory_count))
                            for i, fd in enumerate(self._descriptors)]
            scope = os.fstat(self._descriptors[self._directory_count - 1])
            self.identity = ScopeIdentity(*self._context_identity, mount_id,
                                          scope.st_dev, scope.st_ino)
            self._type, self._events = self._descriptors[-2:]
            self._check()
        except (OSError, ValueError) as exc:
            self.close()
            raise FleetUnavailable(f"cannot retain cgroup identity: {exc}") from exc
        except BaseException:
            self.close()
            raise

    def _check(self) -> None:
        if self._closed:
            raise FleetUnavailable("cgroup guard is closed")
        if _context() != self._context_identity:
            raise FleetUnavailable("cgroup observation context changed")
        anchor = _open_anchor()
        try:
            if _stamp(os.fstat(anchor)) != self._stamps[0]:
                raise FleetUnavailable("cgroup anchor was replaced")
            _validate_mount(anchor)
            if _mount_id(anchor) != self.identity.mount_id:
                raise FleetUnavailable("cgroup anchor mount changed")
        finally:
            os.close(anchor)
        for index, fd in enumerate(self._descriptors):
            directory = index < self._directory_count
            info = _metadata(fd, directory=directory)
            if (_stamp(info) != self._stamps[index]
                    or _mount_id(fd) != self.identity.mount_id):
                raise FleetUnavailable("held cgroup identity changed")
            if index:
                parent = self._descriptors[index - 1] if directory else self._descriptors[
                    self._directory_count - 1]
                named = os.stat(self._names[index - 1], dir_fd=parent, follow_symlinks=False)
                if _stamp(named) != self._stamps[index]:
                    raise FleetUnavailable("named cgroup object was replaced")

    def observe(self) -> PopulationObservation:
        """Sample exact scope identity twice; errors never produce partial evidence."""
        try:
            self._check()
            if _read(self._type) != b"domain\n":
                raise FleetUnavailable("unsupported cgroup domain type")
            first = _population(_read(self._events))
            self._check()
            if _read(self._type) != b"domain\n":
                raise FleetUnavailable("cgroup domain type changed")
            last = _population(_read(self._events))
            self._check()
            return PopulationObservation(self.cgroup, self.identity, first, last)
        except (OSError, ValueError) as exc:
            raise FleetUnavailable(f"cgroup observation unavailable: {exc}") from exc

    def require_empty(self) -> None:
        """Deny cleanup for any observed live descendant or frozen hierarchy."""
        observation = self.observe()
        if any(state.populated or state.frozen for state in (
                observation.first, observation.last)):
            raise FleetBusy("cgroup has live descendants or is frozen")

    def close(self) -> None:
        """Close only owned descriptors, never a scope or process."""
        if self._closed:
            return
        self._closed = True
        failures = []
        for fd in reversed(self._descriptors):
            try:
                os.close(fd)
            except OSError as exc:
                failures.append(exc)
        if failures:
            raise FleetUnavailable("cgroup descriptor cleanup unavailable") from failures[0]

    def __enter__(self) -> CgroupPopulationGuard:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
