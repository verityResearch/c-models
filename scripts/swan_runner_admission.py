#!/usr/bin/env python3
"""Fail-closed host admission and lease handling for Swan heavy CI."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn


EXIT_UNAVAILABLE = 70
EXIT_BUSY = 75
PROBE_TIMEOUT_SECONDS = 10


class AdmissionUnavailable(RuntimeError):
    """A required host-state probe could not establish a safe result."""


class HostBusy(RuntimeError):
    """The host has work that a heavy CI job must not overlap."""


def _probe(argv: list[str], label: str) -> str:
    try:
        result = subprocess.run(
            argv,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdmissionUnavailable(f"{label} probe failed: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit {result.returncode}"
        raise AdmissionUnavailable(f"{label} probe failed: {detail}")
    return result.stdout


def _process_snapshot(path: Path | None) -> str:
    if path is not None:
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AdmissionUnavailable(
                f"process snapshot probe failed: {exc}"
            ) from exc
    return _probe(["/usr/bin/ps", "-eo", "pid=,args="], "process snapshot")


def _ancestor_pids() -> set[int]:
    ancestors = {os.getpid()}
    pid = os.getppid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        try:
            stat_fields = Path(f"/proc/{pid}/stat").read_text(
                encoding="utf-8"
            ).split()
            pid = int(stat_fields[3])
        except (OSError, ValueError, IndexError):
            break
    return ancestors


def _migration_processes(snapshot: str) -> list[str]:
    ignored = _ancestor_pids()
    matches: list[str] = []
    for raw_line in snapshot.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        if pid in ignored:
            continue
        command = fields[1]
        words = command.split()
        if not words:
            continue
        executable = Path(words[0]).name
        if executable == "rsync" and (
            "/drive" in command or "swan:/drive" in command
        ):
            matches.append(f"{pid} {command}")
    return matches


def _nonempty_lines(value: str) -> list[str]:
    return [line.strip() for line in value.splitlines() if line.strip()]


def inspect_mount(args: argparse.Namespace) -> None:
    """Require a mounted direct directory usable by held-source readers."""
    mount_stdout = _probe(
        [args.findmnt, "-rn", "--target", args.mount_path, "--output", "TARGET"],
        "durable work mount",
    )
    mounted_targets = _nonempty_lines(mount_stdout)
    if mounted_targets != [args.mount_path]:
        raise AdmissionUnavailable(
            "durable work mount is unavailable: "
            f"expected {args.mount_path!r}, got {mounted_targets!r}"
        )

    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise AdmissionUnavailable("durable work mount needs direct directory descriptors")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(args.mount_path, flags)
        try:
            # Reading the directory alone does not prove search permission.
            child_descriptor = os.open(".", flags, dir_fd=descriptor)
            os.close(child_descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise AdmissionUnavailable(
            f"durable work mount descriptor access failed: {exc}"
        ) from exc


def inspect_host(args: argparse.Namespace, *, ignore_drain: bool = False) -> dict[str, object]:
    drain_marker = Path(args.drain_marker)
    if not ignore_drain:
        try:
            drain_marker.lstat()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise AdmissionUnavailable(f"cannot inspect drain marker: {exc}") from exc
        else:
            raise HostBusy(f"drain marker is present: {drain_marker}")
    shutdown_marker = Path(args.shutdown_marker)
    try:
        shutdown_marker.lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise AdmissionUnavailable(f"cannot inspect scheduled shutdown: {exc}") from exc
    else:
        raise HostBusy(f"scheduled shutdown marker is present: {shutdown_marker}")

    inspect_mount(args)

    migrations = _migration_processes(
        _process_snapshot(
            Path(args.process_snapshot) if args.process_snapshot else None
        )
    )
    if migrations:
        raise HostBusy(
            "storage migration is active: " + "; ".join(migrations)
        )

    gpu_stdout = _probe(
        [
            args.nvidia_smi,
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        "NVIDIA compute",
    )
    gpu_processes = _nonempty_lines(gpu_stdout)
    if gpu_processes:
        raise HostBusy("GPU compute is active: " + "; ".join(gpu_processes))

    container_stdout = _probe([args.docker, "ps", "-q"], "Docker")
    containers = _nonempty_lines(container_stdout)
    if containers:
        raise HostBusy(
            "Docker containers are active: " + "; ".join(containers)
        )

    return {
        "containers": containers,
        "gpu_compute_processes": gpu_processes,
        "migration_processes": migrations,
        "mount": args.mount_path,
        "status": "idle",
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _read_state(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdmissionUnavailable(f"lease state is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise AdmissionUnavailable("lease state must be a JSON object")
    return value


def _process_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _runner_worker_ancestor() -> int | None:
    pid = os.getppid()
    visited: set[int] = set()
    while pid > 1 and pid not in visited:
        visited.add(pid)
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
            parent = int(fields[3])
        except (OSError, ValueError, IndexError):
            return None
        if b"Runner.Worker" in command:
            return pid
        pid = parent
    return None


def _verified_holder(pid: int) -> bool:
    if not _process_alive(pid):
        return False
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    uid_line = next((line for line in status.splitlines() if line.startswith("Uid:")), "")
    uid_fields = uid_line.split()
    if len(uid_fields) < 2 or int(uid_fields[1]) != os.getuid():
        return False
    return b"swan_runner_admission.py hold" in command


def _remove_matching_state(path: Path, holder_pid: int) -> None:
    try:
        current = _read_state(path)
    except AdmissionUnavailable:
        return
    if current.get("holder_pid") == holder_pid:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def hold_lease(args: argparse.Namespace) -> int:
    if args.lock_fd is None:
        raise AdmissionUnavailable("hold mode requires --lock-fd")
    descriptor = int(args.lock_fd)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    released = False

    def release(_signum: int, _frame: object) -> None:
        nonlocal released
        released = True

    signal.signal(signal.SIGTERM, release)
    signal.signal(signal.SIGINT, release)
    deadline = time.monotonic() + args.max_hold_seconds
    worker_pid = args.worker_pid
    while not released and time.monotonic() < deadline:
        if worker_pid is not None and not _process_alive(worker_pid):
            break
        time.sleep(0.1)
    os.close(descriptor)
    _remove_matching_state(Path(args.state_file), os.getpid())
    return 0


def start_lease(args: argparse.Namespace) -> int:
    report = inspect_host(args)
    state_path = Path(args.state_file)
    if state_path.exists():
        state = _read_state(state_path)
        prior_pid = state.get("holder_pid")
        if isinstance(prior_pid, int) and _process_alive(prior_pid):
            raise HostBusy(f"heavy-job lease is already held by pid {prior_pid}")
        state_path.unlink()

    lock_path = Path(args.lock_file)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HostBusy(f"heavy-job lease is already held: {lock_path}") from exc

        worker_pid = _runner_worker_ancestor()
        holder_argv = [
            sys.executable,
            str(Path(__file__).resolve()),
            "hold",
            "--lock-fd",
            str(descriptor),
            "--state-file",
            str(state_path),
            "--max-hold-seconds",
            str(args.max_hold_seconds),
        ]
        if worker_pid is not None:
            holder_argv.extend(["--worker-pid", str(worker_pid)])
        with open(os.devnull, "rb") as null_in, open(os.devnull, "ab") as null_out:
            holder = subprocess.Popen(
                holder_argv,
                stdin=null_in,
                stdout=null_out,
                stderr=null_out,
                close_fds=True,
                pass_fds=(descriptor,),
                start_new_session=True,
            )
        state = {
            "boot_id": Path("/proc/sys/kernel/random/boot_id")
            .read_text(encoding="utf-8")
            .strip(),
            "holder_pid": holder.pid,
            "started_unix_ns": time.time_ns(),
            "worker_pid": worker_pid,
        }
        _atomic_json(state_path, state)
        report = {**report, "holder_pid": holder.pid, "status": "leased"}
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
        return 0
    finally:
        os.close(descriptor)


def stop_lease(args: argparse.Namespace) -> int:
    state_path = Path(args.state_file)
    if not state_path.exists():
        print('{"status":"already-released"}')
        return 0
    state = _read_state(state_path)
    holder_pid = state.get("holder_pid")
    if not isinstance(holder_pid, int) or holder_pid <= 1:
        raise AdmissionUnavailable("lease state has no valid holder_pid")
    if _process_alive(holder_pid):
        if not _verified_holder(holder_pid):
            raise AdmissionUnavailable(
                f"refusing to signal unverified lease holder pid {holder_pid}"
            )
        os.kill(holder_pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while _process_alive(holder_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _process_alive(holder_pid):
            os.kill(holder_pid, signal.SIGKILL)
            deadline = time.monotonic() + 2
            while _process_alive(holder_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
        if _process_alive(holder_pid):
            raise AdmissionUnavailable(
                f"lease holder pid {holder_pid} did not terminate"
            )
    _remove_matching_state(state_path, holder_pid)

    descriptor = os.open(args.lock_file, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AdmissionUnavailable("heavy-job lock remained held after release") from exc
    finally:
        os.close(descriptor)
    print(json.dumps({"holder_pid": holder_pid, "status": "released"}, sort_keys=True))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "check-mount", "start", "stop", "hold"))
    parser.add_argument("--drain-marker", default="/var/lib/c-models-ci/drain")
    parser.add_argument("--shutdown-marker", default="/run/systemd/shutdown/scheduled")
    parser.add_argument("--mount-path", default="/drive")
    parser.add_argument("--process-snapshot")
    parser.add_argument("--ignore-drain", action="store_true")
    parser.add_argument("--nvidia-smi", default="/usr/bin/nvidia-smi")
    parser.add_argument("--docker", default="/usr/bin/docker")
    parser.add_argument("--findmnt", default="/usr/bin/findmnt")
    parser.add_argument(
        "--lock-file", default="/run/lock/c-models-swan-heavy.lock"
    )
    parser.add_argument(
        "--state-file", default="/run/c-models-ci/swan-heavy/lease.json"
    )
    parser.add_argument("--max-hold-seconds", type=int, default=14_400)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--worker-pid", type=int)
    return parser


def _die(prefix: str, exc: Exception, code: int) -> NoReturn:
    print(f"swan runner admission {prefix}: {exc}", file=sys.stderr)
    raise SystemExit(code)


def main() -> int:
    args = _parser().parse_args()
    if args.max_hold_seconds < 1:
        raise SystemExit("--max-hold-seconds must be positive")
    try:
        if args.mode == "check-mount":
            inspect_mount(args)
            print(json.dumps({"mount": args.mount_path, "status": "accessible"}, sort_keys=True))
            return 0
        if args.mode == "check":
            print(
                json.dumps(
                    inspect_host(args, ignore_drain=args.ignore_drain),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            return 0
        if args.mode == "start":
            return start_lease(args)
        if args.mode == "stop":
            return stop_lease(args)
        return hold_lease(args)
    except HostBusy as exc:
        _die("denied", exc, EXIT_BUSY)
    except AdmissionUnavailable as exc:
        _die("failed closed", exc, EXIT_UNAVAILABLE)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _die("failed closed", exc, EXIT_UNAVAILABLE)


if __name__ == "__main__":
    raise SystemExit(main())
