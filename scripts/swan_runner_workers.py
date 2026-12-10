#!/usr/bin/env python3
"""Fail-closed recursive census of Swan compute Runner.Worker processes."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from typing import Callable, Iterable


DEFAULT_SERVICES = (
    "actions.runner.TonyRHouston-c-models.swan-heavy.service",
    *(f"actions.runner.TonyRHouston-c-models.swan-{role}.service"
      for role in ("oracle-a", "oracle-b", "oracle-c", "contracts")),
    *(f"c-models-swan-staged@{role}.service"
      for role in ("oracle-a", "oracle-b", "oracle-c", "contracts")),
)


class CensusUnavailable(RuntimeError):
    """The worker census cannot establish a trustworthy result."""


def _query(service: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/usr/bin/systemctl", "show", service, "--property=LoadState",
         "--property=ActiveState", "--property=ControlGroup"],
        capture_output=True, text=True, timeout=10, check=False)


def _group(service: str, query: Callable) -> str | None:
    try:
        result = query(service)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CensusUnavailable(f"service query failed: {service}: {exc}") from exc
    state = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition("=")
        if not sep or key in state:
            raise CensusUnavailable(f"malformed service state: {service}")
        state[key] = value
    if set(state) != {"LoadState", "ActiveState", "ControlGroup"}:
        raise CensusUnavailable(f"incomplete service state: {service}")
    absent = state == {"LoadState": "not-found", "ActiveState": "inactive", "ControlGroup": ""}
    if absent and result.returncode in (0, 1):
        return None
    if result.returncode or state["LoadState"] not in {"loaded", "masked"}:
        raise CensusUnavailable(f"service unavailable: {service}")
    if state["ActiveState"] not in {
            "active", "inactive", "failed", "activating", "deactivating",
            "reloading", "maintenance", "refreshing"}:
        raise CensusUnavailable(f"unknown service activity: {service}")
    group = state["ControlGroup"]
    if not group:
        if state["ActiveState"] in {"inactive", "failed"}:
            return None
        raise CensusUnavailable(f"live service has no cgroup: {service}")
    path = PurePosixPath(group)
    if (not path.is_absolute() or group == "/" or ".." in path.parts
            or str(path) != group or group.startswith("//")):
        raise CensusUnavailable(f"unsafe cgroup path: {service}")
    return group


def _command(pid: int, proc_root: Path) -> bytes:
    directory = proc_root / str(pid)
    try:
        return (directory / "cmdline").read_bytes()
    except FileNotFoundError as exc:
        try:
            directory.lstat()
        except FileNotFoundError:
            return b""  # A process exited between cgroup and procfs reads.
        except OSError as check_exc:
            raise CensusUnavailable(f"cannot inspect PID {pid}") from check_exc
        raise CensusUnavailable(f"existing PID {pid} has no readable command") from exc
    except OSError as exc:
        raise CensusUnavailable(f"cannot read PID {pid}") from exc


def collect_workers(
        services: Iterable[str] = DEFAULT_SERVICES, *,
        cgroup_root: Path = Path("/sys/fs/cgroup"),
        proc_root: Path = Path("/proc"), query: Callable = _query) -> list[int]:
    """Return compute worker PIDs, or raise instead of interpreting errors as idle.

    This is a point-in-time service census, not a job-start lock or a complete
    independent-work reservation. Control is deliberately outside this census.
    """
    workers = set()
    for service in services:
        group = _group(service, query)
        if group is None:
            continue
        root = cgroup_root / group.lstrip("/")
        try:
            for parent in (root, *root.parents):
                if parent == cgroup_root:
                    break
                if parent.is_symlink():
                    raise CensusUnavailable(f"symlink cgroup: {root}")
            if not root.is_dir():
                raise CensusUnavailable(f"cgroup directory unavailable: {root}")

            def walk_error(error: OSError) -> None:
                raise error

            count = 0
            for directory, names, _ in os.walk(root, followlinks=False, onerror=walk_error):
                count += 1
                if count > 4096:
                    raise CensusUnavailable("cgroup census exceeded directory bound")
                current = Path(directory)
                if any((current / name).is_symlink() for name in names):
                    raise CensusUnavailable(f"symlink nested cgroup: {current}")
                for raw in (current / "cgroup.procs").read_text().splitlines():
                    if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
                        raise CensusUnavailable(f"malformed cgroup PID: {raw!r}")
                    pid = int(raw)
                    command = _command(pid, proc_root).split(b"\0", 1)[0]
                    if command.rsplit(b"/", 1)[-1] == b"Runner.Worker":
                        workers.add(pid)
        except OSError as exc:
            raise CensusUnavailable(f"cgroup inspection failed: {service}: {exc}") from exc
    return sorted(workers)


def main() -> int:
    try:
        workers = collect_workers()
    except CensusUnavailable as exc:
        print(f"Swan worker census unavailable: {exc}", file=sys.stderr)
        return 70
    for pid in workers:
        print(pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
