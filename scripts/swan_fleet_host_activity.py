#!/usr/bin/env python3
"""Bounded foreign GPU/migration/shutdown snapshots, not continuous exclusion.

No deployment, policy discovery, process arguments, driver/service mutation or
arbitrary CPU-work detection. A trusted caller supplies reviewed host policy;
independently tracked operator work and the other readiness gates remain owed.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import select
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import swan_fleet_account_census as account
import swan_fleet_cgroups as cgroups
import swan_fleet_policy as protected
from swan_fleet_coordinator import _unique_object
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import LinuxIdentityProbe
from swan_fleet_subtree import _context as _context_policy


_GPU_BYTES = 4 * 1024 * 1024
_BUS_BYTES = 65536
_BINARY_BYTES = 64 * 1024 * 1024
_UUID = r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_MIGRATORS = frozenset({"rsync", "rclone", "dd", "ddrescue", "borg", "restic"})
_BUS = ("/usr/bin/busctl", "--system", "--auto-start=no", "--timeout=1s", "--json=short",
        "get-property")
_MANAGER = (*_BUS, "org.freedesktop.systemd1", "/org/freedesktop/systemd1",
            "org.freedesktop.systemd1.Manager", "SystemState")
_LOGIN = (*_BUS, "org.freedesktop.login1", "/org/freedesktop/login1",
          "org.freedesktop.login1.Manager", "PreparingForShutdown", "PreparingForSleep",
          "ScheduledShutdown")
_NVIDIA = ("/usr/bin/nvidia-smi", "--query", "--xml-format")


@dataclass(frozen=True)
class HostActivityPolicy:
    """Reviewed native tool pins and complete GPU inventory, never auto-enrolled."""

    host_context: account.Context
    cgroup_namespace: tuple[int, int]
    busctl_sha256: str
    nvidia_smi_sha256: str
    driver_version: str
    gpu_uuids: tuple[str, ...]


@dataclass(frozen=True)
class HostActivityObservation:
    """Two successful snapshots, not proof of future or arbitrary-work absence."""

    gpu_uuids: tuple[str, ...]
    driver_version: str
    system_state: str
    scanned_processes: tuple[int, int]
    authority: str = field(default="host_activity_snapshots_not_readiness", init=False)


def _policy(policy: HostActivityPolicy) -> None:
    if type(policy) is not HostActivityPolicy:
        raise FleetUnavailable("explicit host-activity policy required")
    _context_policy(policy.host_context, policy.cgroup_namespace)
    if (any(type(pin) is not str or re.fullmatch(r"[0-9a-f]{64}", pin) is None
            for pin in (policy.busctl_sha256, policy.nvidia_smi_sha256))
            or type(policy.driver_version) is not str or re.fullmatch(
                r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}", policy.driver_version) is None
            or type(policy.gpu_uuids) is not tuple or not 1 <= len(policy.gpu_uuids) <= 8
            or any(type(item) is not str or re.fullmatch(_UUID, item) is None
                   for item in policy.gpu_uuids)
            or len(set(policy.gpu_uuids)) != len(policy.gpu_uuids)):
        raise FleetUnavailable("invalid reviewed GPU inventory or query executable pins")


def _remaining(budget: account._Budget) -> float:
    budget.check()
    value = budget.deadline - time.monotonic()
    if value <= 0:
        raise FleetUnavailable("host activity deadline expired")
    return value


def _binary(fd: int, pin: str, budget: account._Budget) -> None:
    original = protected._metadata(fd, "file")
    if (not original.st_mode & stat.S_IXUSR or not 4 <= original.st_size <= _BINARY_BYTES
            or os.pread(fd, 4, 0) != b"\x7fELF"):
        raise FleetUnavailable("query source must be a bounded protected native executable")
    digest, offset = hashlib.sha256(), 0
    while offset < original.st_size:
        budget.check()
        chunk = os.pread(fd, min(65536, original.st_size - offset), offset)
        if not chunk:
            raise FleetUnavailable("query executable was truncated")
        offset += len(chunk)
        budget.bytes += len(chunk)
        digest.update(chunk)
    if (digest.hexdigest() != pin or protected._stamp(protected._metadata(fd, "file"))
            != protected._stamp(original)):
        raise FleetUnavailable("query executable pin or retained identity changed")
    budget.check()


def _query(fd: int, argv: tuple[str, ...], budget: account._Budget, limit: int) -> bytes:
    """Execute the held native file; terminate/reap only this owned query child."""
    _remaining(budget)
    with subprocess.Popen(argv, executable=f"/proc/self/fd/{fd}", pass_fds=(fd,),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd="/", env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}) as child:
        try:
            assert child.stdout is not None
            raw = bytearray()
            while True:
                if not select.select([child.stdout], [], [], _remaining(budget))[0]:
                    raise FleetUnavailable("host query exceeded deadline")
                block = os.read(child.stdout.fileno(), min(8192, limit + 1 - len(raw)))
                if not block:
                    break
                raw.extend(block)
                budget.bytes += len(block)
                budget.check()
                if len(raw) > limit:
                    raise FleetUnavailable("host query exceeded output bound")
            if child.wait(timeout=_remaining(budget)) != 0:
                raise FleetUnavailable("host query returned failure")
            return bytes(raw)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=1)


def _json_lines(raw: bytes, count: int) -> list[dict]:
    try:
        if type(raw) is not bytes or len(raw) > _BUS_BYTES or not raw.endswith(b"\n"):
            raise ValueError("unbounded or incomplete bus reply")
        lines = raw.splitlines()
        if len(lines) != count:
            raise ValueError("wrong property count")
        result = [json.loads(line, object_pairs_hook=_unique_object,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite")))
            for line in lines]
        if any(type(item) is not dict or set(item) != {"type", "data"} for item in result):
            raise ValueError("wrong bus property schema")
        return result
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise FleetUnavailable("malformed system bus property reply") from exc


def _manager_idle(raw: bytes) -> str:
    value = _json_lines(raw, 1)[0]
    if value["type"] != "s" or type(value["data"]) is not str:
        raise FleetUnavailable("manager state is unavailable")
    state = value["data"]
    if state in {"stopping", "maintenance"}:
        raise FleetBusy("system manager is stopping or in maintenance")
    if state not in {"running", "degraded"}:
        raise FleetUnavailable("system manager is not operational")
    return state


def _login_idle(raw: bytes) -> None:
    shutdown, sleep, schedule = _json_lines(raw, 3)
    if any(value["type"] != "b" or type(value["data"]) is not bool
           for value in (shutdown, sleep)):
        raise FleetUnavailable("shutdown/sleep preparation is unavailable")
    pair = schedule["data"]
    if (schedule["type"] != "(st)" or type(pair) is not list or len(pair) != 2
            or type(pair[0]) is not str or type(pair[1]) is not int
            or not 0 <= pair[1] < 2**64
            or pair[0] not in {"", "poweroff", "reboot", "halt", "dry-poweroff", "dry-reboot", "dry-halt"}
            or pair[0] == "" and pair[1] != 2**64 - 1):
        raise FleetUnavailable("scheduled shutdown state is unavailable")
    if shutdown["data"] or sleep["data"] or pair[0]:
        raise FleetBusy("shutdown or sleep is scheduled or underway")


def _one(node: ET.Element, name: str) -> ET.Element:
    result = node.findall(name)
    if len(result) != 1:
        raise FleetUnavailable("missing or duplicate GPU evidence field")
    return result[0]


def _leaf(node: ET.Element, name: str) -> str:
    result = _one(node, name)
    if len(result) or result.attrib or result.text is None:
        raise FleetUnavailable("GPU evidence field is not a scalar")
    return result.text.strip()


def _gpu_idle(policy: HostActivityPolicy, raw: bytes) -> None:
    try:
        if type(raw) is not bytes or len(raw) > _GPU_BYTES or b"\0" in raw or raw.count(b"<") > 65536:
            raise ValueError("unbounded GPU XML")
        # The normal external declaration is not fetched. Embedded DTD/entity
        # definitions and alternative encodings cannot supply process evidence.
        raw = re.sub(rb'<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v[0-9]{1,3}\.dtd">',
                     b"", raw, count=1)
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            raise ValueError("GPU XML declarations are unsupported")
        root = ET.fromstring(raw.decode("utf-8", "strict"))
    except (ValueError, UnicodeError, ET.ParseError) as exc:
        raise FleetUnavailable("malformed GPU XML") from exc
    pending = [(root, 0)]
    while pending:
        node, depth = pending.pop()
        if depth > 16:
            raise FleetUnavailable("GPU XML exceeds nesting bound")
        pending.extend((child, depth + 1) for child in node)
    devices = root.findall("gpu")
    if (root.tag != "nvidia_smi_log" or _leaf(root, "driver_version") != policy.driver_version
            or _leaf(root, "attached_gpus") != str(len(policy.gpu_uuids))
            or len(devices) != len(policy.gpu_uuids)
            or sorted(_leaf(device, "uuid") for device in devices) != sorted(policy.gpu_uuids)):
        raise FleetUnavailable("GPU inventory or driver differs from reviewed policy")
    for device in devices:
        mig = _one(device, "mig_mode")
        if (_leaf(mig, "current_mig"), _leaf(mig, "pending_mig")) not in {
                ("Disabled", "Disabled"), ("N/A", "N/A")}:
            raise FleetUnavailable("MIG visibility is outside the reviewed host profile")
        processes = _one(device, "processes")
        if processes.attrib or (processes.text or "").strip():
            raise FleetUnavailable("GPU process visibility is unavailable")
        for process in processes:
            if (process.tag != "process_info" or re.fullmatch(r"[1-9][0-9]{0,9}",
                    _leaf(process, "pid")) is None
                    or int(_leaf(process, "pid")) >= 2**32 - 1
                    or _leaf(process, "type") not in {"C", "G", "M", "O", "C+G", "M+C"}):
                raise FleetUnavailable("GPU process entry is unavailable")
        if len(processes):
            raise FleetBusy("GPU processes are present")


def _migration_name(executable: str) -> str | None:
    name = PurePosixPath(executable.removesuffix(" (deleted)")).name
    return name if name in _MIGRATORS else None


def _stat(raw: str, pid: int) -> tuple[int, int, int]:
    parent, start, _state = account._stat_fields(raw, pid)
    flags = raw[raw.rfind(")") + 2:].split()[6]
    if not re.fullmatch(r"[0-9]{1,20}", flags) or int(flags) >= 2**64:
        raise FleetUnavailable("invalid process flags")
    return parent, start, int(flags)


def _migration_process(proc: int, mount: int, pid: int, budget: account._Budget,
                       probe: LinuxIdentityProbe) -> None:
    with ExitStack() as stack:
        try:
            held = probe.open_pidfd(pid)
        except ProcessLookupError:
            return
        stack.callback(probe.close_pidfd, held)
        original = probe.pidfd_identity(held)
        if probe.pidfd_pid(held) != pid:
            raise FleetUnavailable("migration census pidfd identity mismatch")
        if not probe.pidfd_alive(held):
            return  # Proven process-group exit, not a failed observation.
        try:
            directory = os.open(str(pid), account._FLAGS | os.O_DIRECTORY, dir_fd=proc)
            stack.callback(os.close, directory)
            if cgroups._mount_id(directory) != mount:
                raise FleetUnavailable("migration process is overmounted")
            before = _stat(account._read_at(directory, "stat", mount, budget), pid)
            def executable() -> str | None:
                try:
                    value = os.readlink("exe", dir_fd=directory)
                except FileNotFoundError:
                    if before[2] & 0x00200000:  # Linux PF_KTHREAD, not a comm heuristic.
                        return None
                    raise
                if not value.startswith("/") or len(os.fsencode(value)) > 4096:
                    raise FleetUnavailable("migration executable evidence is invalid")
                return value
            first = executable()
            after = _stat(account._read_at(directory, "stat", mount, budget), pid)
            if (before != after or executable() != first or probe.pidfd_identity(held) != original
                    or probe.pidfd_pid(held) != pid):
                raise FleetUnavailable("migration process lifetime or executable changed")
            if not probe.pidfd_alive(held):
                return
            name = None if first is None else _migration_name(first)
            if name is not None:
                raise FleetBusy(f"storage migration tool is active: {name} (PID {pid})")
        except (FileNotFoundError, ProcessLookupError):
            if probe.pidfd_alive(held):
                raise FleetUnavailable("live migration census process is unreadable")
        budget.check()


def _migrations(proc: int, mount: int, budget: account._Budget) -> int:
    probe, seen = LinuxIdentityProbe(), set()
    for pid in account._numbers(proc, budget):
        if pid in seen:
            raise FleetUnavailable("duplicate migration census process")
        seen.add(pid)
        budget.processes += 1
        budget.check()
        _migration_process(proc, mount, pid, budget, probe)
    if os.getpid() not in seen:
        raise FleetUnavailable("migration census did not include its live observer")
    budget.check()
    return len(seen)


class _ShutdownMarker:
    def __init__(self, stack: ExitStack):
        self.parent = stack.enter_context(protected._anchored("/run/systemd", "directory"))
        self.original: tuple[int, ...] | None = None
        self.sampled = False

    def check(self) -> None:
        try:
            child = protected._open("shutdown", "directory", self.parent)
        except FileNotFoundError:
            if self.sampled and self.original is not None:
                raise FleetUnavailable("shutdown marker directory disappeared")
            self.sampled = True
            return
        try:
            original = protected._stamp(protected._metadata(child, "directory"))
            try:
                os.stat("scheduled", dir_fd=child, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FleetBusy("scheduled shutdown marker is present")
            if self.sampled and original != self.original:
                raise FleetUnavailable("shutdown marker directory changed")
            self.original, self.sampled = original, True
            named = protected._open("shutdown", "directory", self.parent)
            try:
                if (protected._stamp(protected._metadata(child, "directory")) != original
                        or protected._stamp(protected._metadata(named, "directory")) != original):
                    raise FleetUnavailable("shutdown marker pathname binding changed")
            finally:
                os.close(named)
        finally:
            os.close(child)


def observe_host_activity(policy: HostActivityPolicy) -> HostActivityObservation:
    """Require two complete bounded idle snapshots in the reviewed host context."""
    _policy(policy)
    if sys.platform != "linux":
        raise FleetUnavailable("host activity observation requires Linux")
    budget = account._Budget()
    try:
        with ExitStack() as stack:
            proc = os.open(account._PROC, account._FLAGS | os.O_DIRECTORY)
            stack.callback(os.close, proc)
            mount = cgroups._mount_id(proc)
            def context() -> None:
                budget.check()
                if (account._validate_proc(proc) != policy.host_context or cgroups._mount_id(proc) != mount
                        or cgroups._context() != (*policy.host_context[:2], policy.cgroup_namespace)):
                    raise FleetUnavailable("reviewed host activity context changed")
            context()
            marker = _ShutdownMarker(stack)
            tools = [(stack.enter_context(protected._anchored(path, "file")), pin)
                for path, pin in ((_BUS[0], policy.busctl_sha256), (_NVIDIA[0], policy.nvidia_smi_sha256))]
            for fd, pin in tools:
                _binary(fd, pin, budget)
            states, counts = [], []
            for _ in range(2):
                context()
                marker.check()
                states.append(_manager_idle(_query(tools[0][0], _MANAGER, budget, _BUS_BYTES)))
                _login_idle(_query(tools[0][0], _LOGIN, budget, _BUS_BYTES))
                _gpu_idle(policy, _query(tools[1][0], _NVIDIA, budget, _GPU_BYTES))
                counts.append(_migrations(proc, mount, budget))
                marker.check()
                context()
            if states[0] != states[1]:
                raise FleetUnavailable("system manager state changed during observation")
            for fd, pin in tools:
                _binary(fd, pin, budget)
            context()
            result = HostActivityObservation(policy.gpu_uuids, policy.driver_version, states[1],
                                             (counts[0], counts[1]))
        budget.check()  # Protected named-path revalidation and cleanup must finish too.
        return result
    except (OSError, ValueError, TypeError, RecursionError, subprocess.SubprocessError) as exc:
        raise FleetUnavailable(f"host activity observation unavailable: {type(exc).__name__}") from exc


class HostActivityGuard:
    """Concrete fresh idle predicate; no cached success or default policy."""

    def __init__(self, policy: HostActivityPolicy):
        _policy(policy)
        self.policy = policy

    def require_idle(self) -> None:
        """Raise on detectable activity or unavailable evidence; never mutate work."""
        observe_host_activity(self.policy)
