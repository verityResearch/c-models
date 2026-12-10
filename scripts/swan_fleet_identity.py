#!/usr/bin/env python3
"""Linux Worker lifetime identity for the uninstalled Swan fleet broker.

The broker supplies SO_PEERCRED and a held SO_PEERPIDFD, never request fields.
Role configuration (including the executable digest) must be root-owned. This
binds a process, not the provenance of every DLL/runtime loaded by the Actions
apphost; protecting/pinning the complete runner installation remains a separate
provisioning obligation. No service, process or admission state is changed here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import PurePosixPath
import re
import select
import stat
import subprocess
from typing import Protocol
import uuid

from swan_fleet_gate import FleetUnavailable


MAX_PROC_BYTES = 65536
MAX_EXECUTABLE_BYTES = 64 * 1024 * 1024
MAX_ANCESTORS = 64


class IdentityUnavailable(FleetUnavailable):
    """Identity is rejected or unknown; never interpret this as Worker exit."""


@dataclass(frozen=True)
class RoleIdentity:
    """One trusted account/unit/executable binding from root-owned configuration."""

    name: str
    uid: int
    unit: str
    cgroup: str
    worker_executable: str
    worker_sha256: str


@dataclass(frozen=True)
class ExecutableIdentity:
    path: str
    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    ppid: int
    starttime: int
    uids: tuple[int, int, int, int]
    gids: tuple[int, int, int, int]
    cgroup: str
    executable: ExecutableIdentity


@dataclass(frozen=True)
class ServiceIdentity:
    unit: str
    load_state: str
    active_state: str
    cgroup: str
    invocation_id: str
    main_pid: int


class IdentityProbe(Protocol):
    """Read-only OS boundary; injection is for tests, not protocol input."""

    def process(self, pid: int) -> ProcessIdentity: ...
    def service(self, unit: str) -> ServiceIdentity: ...
    def boot_id(self) -> str: ...
    def worker_digest(self, pid: int, expected: ExecutableIdentity) -> str: ...
    def open_pidfd(self, pid: int) -> int: ...
    def duplicate_pidfd(self, fd: int) -> int: ...
    def pidfd_pid(self, fd: int) -> int: ...
    def pidfd_identity(self, fd: int) -> tuple[int, int]: ...
    def pidfd_alive(self, fd: int) -> bool: ...
    def close_pidfd(self, fd: int) -> None: ...


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= 2**32 - 2


def _path(value: str) -> bool:
    path = PurePosixPath(value)
    return (path.is_absolute() and value != "/" and str(path) == value
            and ".." not in path.parts and not value.startswith("//")
            and not any(ord(char) < 32 for char in value))


def _validate_role(role: RoleIdentity) -> None:
    if (not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", role.name)
            or not _integer(role.uid, 1)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@:-]*\.service", role.unit)
            or not _path(role.cgroup) or not _path(role.worker_executable)
            or PurePosixPath(role.worker_executable).name != "Runner.Worker"
            or not re.fullmatch(r"[0-9a-f]{64}", role.worker_sha256)):
        raise IdentityUnavailable("invalid trusted role configuration")


def parse_proc_stat(raw: str, pid: int) -> tuple[int, int]:
    """Read PPID/starttime without trusting whitespace or ')' in comm (field 2)."""
    prefix = f"{pid} ("
    end = raw.rfind(")")
    if not raw.startswith(prefix) or end < len(prefix) or raw[end:end + 2] != ") ":
        raise IdentityUnavailable("malformed proc stat identity")
    fields = raw[end + 2:].split()
    if len(fields) < 20 or fields[0] not in {"R", "S", "D", "T", "t", "I", "P"}:
        raise IdentityUnavailable("dead or malformed proc stat identity")
    if any(not value.isascii() or not value.isdecimal() for value in (fields[1], fields[19])):
        raise IdentityUnavailable("malformed proc stat numeric identity")
    ppid, starttime = int(fields[1]), int(fields[19])
    if not _integer(ppid) or starttime < 1:
        raise IdentityUnavailable("invalid proc stat lifetime")
    return ppid, starttime


def _read_fd(fd: int, limit: int = MAX_PROC_BYTES) -> str:
    data = bytearray()
    while len(data) <= limit:
        chunk = os.read(fd, min(8192, limit + 1 - len(data)))
        if not chunk:
            return data.decode("utf-8", "surrogateescape")
        data.extend(chunk)
    raise IdentityUnavailable("proc identity exceeded read bound")


def _read_at(directory: int, name: str) -> str:
    fd = os.open(name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=directory)
    try:
        return _read_fd(fd)
    finally:
        os.close(fd)


def _status_ids(raw: str) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    found = {}
    for line in raw.splitlines():
        key, separator, value = line.partition(":")
        if key not in {"Uid", "Gid"}:
            continue
        fields = value.split()
        if (not separator or key in found or len(fields) != 4
                or any(not field.isascii() or not field.isdecimal() for field in fields)):
            raise IdentityUnavailable("malformed proc credential identity")
        numbers = [int(field) for field in fields]
        if not all(_integer(number) for number in numbers):
            raise IdentityUnavailable("invalid proc credential identity")
        found[key] = (numbers[0], numbers[1], numbers[2], numbers[3])
    if set(found) != {"Uid", "Gid"}:
        raise IdentityUnavailable("missing proc credential identity")
    return found["Uid"], found["Gid"]


def _cgroup(raw: str) -> str:
    # This component intentionally requires the unified hierarchy and the exact
    # configured service cgroup, not a prefix or an unapproved delegated child.
    lines = raw.splitlines()
    if (len(lines) != 1 or not lines[0].startswith("0::")
            or (lines[0][3:] != "/" and not _path(lines[0][3:]))):
        raise IdentityUnavailable("unavailable unified service cgroup")
    return lines[0][3:]


def _executable(path: str, info: os.stat_result) -> ExecutableIdentity:
    if not stat.S_ISREG(info.st_mode) or not _path(path) or path.endswith(" (deleted)"):
        raise IdentityUnavailable("unavailable regular executable identity")
    return ExecutableIdentity(path, info.st_dev, info.st_ino, info.st_size,
                              info.st_mtime_ns, info.st_ctime_ns)


class LinuxIdentityProbe:
    """Bounded Linux procfs/systemd reads and CLOEXEC lifetime descriptors."""

    def process(self, pid: int) -> ProcessIdentity:
        if not _integer(pid, 1):
            raise IdentityUnavailable("invalid process PID")
        directory = os.open(f"/proc/{pid}", os.O_RDONLY | os.O_DIRECTORY
                            | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            before = parse_proc_stat(_read_at(directory, "stat"), pid)
            uids, gids = _status_ids(_read_at(directory, "status"))
            group = _cgroup(_read_at(directory, "cgroup"))
            # Following this procfs-owned link is intentional; it references the
            # running executable, not the possibly replaced installation path.
            fd = os.open("exe", os.O_RDONLY | os.O_CLOEXEC, dir_fd=directory)
            try:
                executable = _executable(os.readlink("exe", dir_fd=directory), os.fstat(fd))
            finally:
                os.close(fd)
            after = parse_proc_stat(_read_at(directory, "stat"), pid)
            if before != after:
                raise IdentityUnavailable("process changed during proc read")
            return ProcessIdentity(pid, before[0], before[1], uids, gids, group, executable)
        finally:
            os.close(directory)

    def service(self, unit: str) -> ServiceIdentity:
        fields = {"Id", "LoadState", "ActiveState", "ControlGroup", "InvocationID", "MainPID"}
        result = subprocess.run(
            ["/usr/bin/systemctl", "show", unit, "--no-pager",
             "--property=" + ",".join(sorted(fields))],
            capture_output=True, text=True, timeout=5, check=False,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        if result.returncode or len(result.stdout) > MAX_PROC_BYTES:
            raise IdentityUnavailable("service identity query failed")
        values = {}
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            if not separator or key in values or key not in fields:
                raise IdentityUnavailable("malformed service identity")
            values[key] = value
        if set(values) != fields or not re.fullmatch(r"[0-9]+", values["MainPID"]):
            raise IdentityUnavailable("incomplete service identity")
        return ServiceIdentity(values["Id"], values["LoadState"], values["ActiveState"],
                               values["ControlGroup"], values["InvocationID"], int(values["MainPID"]))

    def boot_id(self) -> str:
        fd = os.open("/proc/sys/kernel/random/boot_id", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            return _read_fd(fd).strip()
        finally:
            os.close(fd)

    def worker_digest(self, pid: int, expected: ExecutableIdentity) -> str:
        fd = os.open(f"/proc/{pid}/exe", os.O_RDONLY | os.O_CLOEXEC)
        try:
            before = _executable(expected.path, os.fstat(fd))
            if before != expected or not 0 < before.size <= MAX_EXECUTABLE_BYTES:
                raise IdentityUnavailable("executable changed or exceeded digest bound")
            digest = hashlib.sha256()
            size = 0
            while size <= MAX_EXECUTABLE_BYTES:
                block = os.read(fd, min(65536, MAX_EXECUTABLE_BYTES + 1 - size))
                if not block:
                    break
                size += len(block)
                digest.update(block)
            after = _executable(expected.path, os.fstat(fd))
            if size != expected.size or before != after:
                raise IdentityUnavailable("executable changed during digest read")
            return digest.hexdigest()
        finally:
            os.close(fd)

    def open_pidfd(self, pid: int) -> int:
        if not hasattr(os, "pidfd_open"):
            raise IdentityUnavailable("Linux pidfd support unavailable")
        return os.pidfd_open(pid, 0)

    def duplicate_pidfd(self, fd: int) -> int:
        return os.dup(fd)  # Python descriptors are non-inheritable by default.

    def pidfd_pid(self, fd: int) -> int:
        if not _integer(fd):
            raise IdentityUnavailable("invalid peer pidfd")
        self.pidfd_identity(fd)
        with open(f"/proc/thread-self/fdinfo/{fd}", encoding="ascii") as stream:
            raw = stream.read(MAX_PROC_BYTES + 1)
        if len(raw) > MAX_PROC_BYTES:
            raise IdentityUnavailable("pidfd identity exceeded read bound")
        pids = [line.split(":", 1)[1].strip() for line in raw.splitlines() if line.startswith("Pid:")]
        if len(pids) != 1 or not re.fullmatch(r"[1-9][0-9]*", pids[0]):
            raise IdentityUnavailable("descriptor is not a live pidfd")
        return int(pids[0])

    def pidfd_identity(self, fd: int) -> tuple[int, int]:
        if os.readlink(f"/proc/thread-self/fd/{fd}") != "anon_inode:[pidfd]":
            raise IdentityUnavailable("descriptor is not a kernel pidfd")
        info = os.fstat(fd)
        return info.st_dev, info.st_ino

    def pidfd_alive(self, fd: int) -> bool:
        self.pidfd_identity(fd)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        events = poller.poll(0)
        if not events:
            return True
        if len(events) != 1 or events[0][0] != fd or events[0][1] & (select.POLLNVAL | select.POLLERR):
            raise IdentityUnavailable("pidfd liveness unavailable")
        if events[0][1] & (select.POLLIN | select.POLLHUP):
            return False
        raise IdentityUnavailable("unknown pidfd liveness event")

    def close_pidfd(self, fd: int) -> None:
        os.close(fd)


def _service(probe: IdentityProbe, role: RoleIdentity) -> ServiceIdentity:
    service = probe.service(role.unit)
    if (service.unit != role.unit or service.load_state != "loaded"
            or service.active_state != "active" or service.cgroup != role.cgroup
            or not _integer(service.main_pid, 1)
            or not re.fullmatch(r"[0-9a-f]{32}", service.invocation_id)
            or service.invocation_id == "0" * 32):
        raise IdentityUnavailable("service does not match configured active invocation")
    return service


def _boot(probe: IdentityProbe) -> str:
    value = probe.boot_id()
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise IdentityUnavailable("malformed kernel boot identity") from exc
    if str(parsed) != value or parsed.int == 0:
        raise IdentityUnavailable("invalid kernel boot identity")
    return value


def _chain(probe: IdentityProbe, peer_pid: int, peer_gid: int,
           role: RoleIdentity, service: ServiceIdentity) -> tuple[tuple[ProcessIdentity, ...], ProcessIdentity]:
    chain = []
    workers = []
    seen = set()
    pid = peer_pid
    for _ in range(MAX_ANCESTORS):
        if not _integer(pid, 1) or pid in seen:
            raise IdentityUnavailable("cyclic or missing runner ancestor")
        seen.add(pid)
        current = probe.process(pid)
        if (current.pid != pid or current.uids != (role.uid,) * 4
                or current.cgroup != role.cgroup or current.starttime < 1):
            raise IdentityUnavailable("process does not match exact role UID/cgroup")
        if pid == peer_pid and current.gids[1] != peer_gid:
            raise IdentityUnavailable("peer credentials changed")
        chain.append(current)
        if PurePosixPath(current.executable.path).name == "Runner.Worker":
            if current.executable.path != role.worker_executable:
                raise IdentityUnavailable("worker executable path is not configured")
            workers.append(current)
        if pid == service.main_pid:
            if len(workers) != 1:
                raise IdentityUnavailable("missing or ambiguous Worker ancestor")
            return tuple(chain), workers[0]
        pid = current.ppid
    raise IdentityUnavailable("runner ancestor chain exceeded bound")


def _close_descriptors(probe: IdentityProbe, *fds: int | None) -> None:
    failure = None
    for fd in fds:
        if fd is not None:
            try:
                probe.close_pidfd(fd)
            except OSError as exc:
                failure = failure if failure is not None else exc
    if failure is not None:
        # Attempt every owned close, but never retry an ambiguous close: its
        # descriptor number might already have been released and reused.
        raise IdentityUnavailable("identity descriptor cleanup unavailable") from failure


@dataclass(frozen=True)
class _HeldProcess:
    process: ProcessIdentity
    fd: int
    descriptor: tuple[int, int]


def _check_held_chain(probe: IdentityProbe, chain: tuple[_HeldProcess, ...]) -> None:
    for held in chain:
        if (probe.pidfd_identity(held.fd) != held.descriptor
                or not probe.pidfd_alive(held.fd)
                or probe.pidfd_pid(held.fd) != held.process.pid
                or probe.process(held.process.pid) != held.process
                or probe.pidfd_identity(held.fd) != held.descriptor
                or not probe.pidfd_alive(held.fd)):
            raise IdentityUnavailable("held admission ancestor changed or exited")


@dataclass
class WorkerIdentity:
    """Held Worker and pre-admission chain; only Worker death proves job exit.

    The chain is credential/ancestry evidence, not protected-runtime provenance.
    The broker finishes its handoff after Readiness, before acknowledging CI.
    """

    role: RoleIdentity
    pid: int
    starttime: int
    boot_id: str
    invocation_id: str
    pidfd: int
    _process: ProcessIdentity
    _service: ServiceIdentity
    _probe: IdentityProbe
    _descriptor_identity: tuple[int, int]
    _admission_chain: tuple[_HeldProcess, ...]
    _closed: bool = False
    _admission_finished: bool = False

    def admission_processes(self) -> tuple[ProcessIdentity, ...]:
        """Recheck original held ancestors for the trusted Readiness callback.

        Never construct the allowed persistent-service baseline from this alone:
        service launch/payload provenance must be independently authenticated.
        """
        if self._closed or self._admission_finished:
            raise IdentityUnavailable("admission chain is closed or already handed off")
        try:
            _check_held_chain(self._probe, self._admission_chain)
            records = tuple(held.process for held in self._admission_chain)
            chain, worker = _chain(self._probe, records[0].pid, records[0].gids[1],
                                   self.role, self._service)
            if (chain != records or worker != self._process
                    or _service(self._probe, self.role) != self._service
                    or _boot(self._probe) != self.boot_id):
                raise IdentityUnavailable("admission chain topology or invocation changed")
            _check_held_chain(self._probe, self._admission_chain)
            return records
        except IdentityUnavailable:
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise IdentityUnavailable("admission chain unavailable") from exc

    def finish_admission(self) -> None:
        """Recheck then release only hook/ancestor FDs; retain the Worker lifetime."""
        self.admission_processes()
        self._admission_finished = True
        held, self._admission_chain = self._admission_chain, ()
        # Mark ownership transferred before close: an ambiguous close must never
        # be retried against a descriptor number the kernel may have reused.
        _close_descriptors(self._probe, *(item.fd for item in reversed(held)
                                          if item.fd != self.pidfd))

    def is_alive(self) -> bool:
        if self._closed:
            raise IdentityUnavailable("Worker identity is closed")
        try:
            if self._probe.pidfd_identity(self.pidfd) != self._descriptor_identity:
                raise IdentityUnavailable("held Worker descriptor changed")
            if not self._probe.pidfd_alive(self.pidfd):
                return False
            if (self._probe.pidfd_pid(self.pidfd) != self.pid
                    or self._probe.process(self.pid) != self._process
                    or _service(self._probe, self.role) != self._service
                    or _boot(self._probe) != self.boot_id):
                raise IdentityUnavailable("held Worker identity changed")
            return self._probe.pidfd_alive(self.pidfd)
        except IdentityUnavailable:
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise IdentityUnavailable("held Worker identity unavailable") from exc

    def close(self) -> None:
        """Release the identity descriptor, not an admission lease."""
        if not self._closed:
            self._closed = True
            held, self._admission_chain = self._admission_chain, ()
            _close_descriptors(self._probe, *(item.fd for item in reversed(held)
                                              if item.fd != self.pidfd), self.pidfd)

    def __enter__(self) -> WorkerIdentity:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def authenticate_peer(peer_pid: int, peer_uid: int, peer_gid: int, role: RoleIdentity,
                      *, peer_pidfd: int, probe: IdentityProbe | None = None) -> WorkerIdentity:
    """Bind kernel socket credentials to one actual, digest-pinned Worker ancestor.

    The caller retains ownership of peer_pidfd, obtained with SO_PEERPIDFD from
    the same socket as SO_PEERCRED before request parsing. PID-only acquisition
    here cannot close a reuse race that predates the call and is not supported.
    Retain every original ancestor until the coordinator completes Readiness
    and calls finish_admission(); normal hook exit does not control the lease.
    """
    probe = probe if probe is not None else LinuxIdentityProbe()
    owned = []
    try:
        _validate_role(role)
        if (not _integer(peer_pid, 1) or not _integer(peer_uid, 1)
                or not _integer(peer_gid) or peer_uid != role.uid or not _integer(peer_pidfd)):
            raise IdentityUnavailable("invalid kernel peer credentials")
        held_peer = probe.duplicate_pidfd(peer_pidfd)
        owned.append(held_peer)
        peer_descriptor = probe.pidfd_identity(held_peer)
        if probe.pidfd_pid(held_peer) != peer_pid or not probe.pidfd_alive(held_peer):
            raise IdentityUnavailable("peer pidfd does not bind live credentials")
        boot = _boot(probe)
        service = _service(probe, role)
        chain, worker = _chain(probe, peer_pid, peer_gid, role, service)
        held_chain = []
        for process in chain:
            if process.pid == peer_pid:
                fd, descriptor = held_peer, peer_descriptor
            else:
                fd = probe.open_pidfd(process.pid)
                owned.append(fd)
                descriptor = probe.pidfd_identity(fd)
            held_chain.append(_HeldProcess(process, fd, descriptor))
        retained = tuple(held_chain)
        _check_held_chain(probe, retained)
        worker_held = next(item for item in retained if item.process == worker)
        if probe.worker_digest(worker.pid, worker.executable) != role.worker_sha256:
            raise IdentityUnavailable("Worker executable digest mismatch")
        after_chain, after_worker = _chain(probe, peer_pid, peer_gid, role, service)
        if (after_chain != chain or after_worker != worker
                or _service(probe, role) != service or _boot(probe) != boot
                or probe.pidfd_identity(held_peer) != peer_descriptor
                or probe.pidfd_pid(held_peer) != peer_pid
                or not probe.pidfd_alive(held_peer)):
            raise IdentityUnavailable("identity changed while acquiring Worker lifetime")
        _check_held_chain(probe, retained)
        identity = WorkerIdentity(role, worker.pid, worker.starttime, boot,
                                  service.invocation_id, worker_held.fd, worker, service, probe,
                                  worker_held.descriptor, retained)
        owned.clear()
        return identity
    except IdentityUnavailable:
        raise
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        raise IdentityUnavailable("peer authentication unavailable") from exc
    finally:
        _close_descriptors(probe, *reversed(owned))
