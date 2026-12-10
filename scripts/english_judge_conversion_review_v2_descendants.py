"""Private cgroup-v2 lifetime owner for future synthetic child integration."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import signal
import re
import time
import uuid

from bounded_diagnostic_process import run_bounded_diagnostic


def observe_process_identity(pid: int) -> dict[str, int]:
    """Observe one Linux proc identity without signalling or adopting its PID.

    A held directory anchors stat reads. Original live-child acquisition must
    be bracketed by the owner's pidfd checks. Inode numbers are diagnostic
    metadata, not lifetime IDs: only a changed starttime in the same proc view
    disproves that PID lifetime. Read errors are not absence.
    """
    if type(pid) is not int or not 1 < pid <= 0x7fffffff:
        raise ValueError("exact process PID required")
    directory = os.open(f"/proc/{pid}", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        descriptor = os.open("stat", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=directory)
        try:
            raw = os.read(descriptor, 4097)
        finally:
            os.close(descriptor)
        end = raw.rfind(b") ")
        if len(raw) > 4096 or not raw.startswith(f"{pid} (".encode("ascii")) or end < 0:
            raise RuntimeError("process stat identity malformed")
        fields = raw[end + 2:].split()
        if len(fields) < 20 or not fields[19].isdigit() or not 0 < int(fields[19]) < 2**64:
            raise RuntimeError("process starttime malformed")
        metadata = os.fstat(directory)
        return {"starttime": int(fields[19]), "proc_device": metadata.st_dev,
                "proc_inode": metadata.st_ino}
    finally:
        os.close(directory)


def _service_parent_from_membership(membership: str) -> Path:
    match = re.fullmatch(r"0::/system\.slice/(cmodels-synthetic-supervisor-[0-9a-f]{32}\.service)/worker\n", membership)
    if match is None:
        raise RuntimeError("worker is not inside the owned synthetic service hierarchy")
    return Path("/sys/fs/cgroup/system.slice") / match.group(1)


def _verify_service_policy(parent: Path) -> None:
    """Read trusted systemd properties; refuse a namesake with unsafe policy."""
    properties = ("ControlGroup", "MainPID", "Delegate", "KillMode",
                  "SendSIGKILL", "RuntimeMaxUSec", "TimeoutStopUSec")
    command = ["/usr/bin/systemctl", "show", parent.name]
    for name in properties:
        command.extend(["-p", name])
    result = run_bounded_diagnostic(command, timeout=5,
                                   env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "SYSTEMD_PAGER": "cat"})
    if result.returncode != 0 or len(result.stdout) > 4096:
        raise RuntimeError("service policy observation failed")
    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if not separator or key in fields:
            raise RuntimeError("service policy malformed")
        fields[key] = value
    expected = {"ControlGroup": "/system.slice/" + parent.name, "MainPID": str(os.getpid()),
                "Delegate": "yes", "KillMode": "control-group", "SendSIGKILL": "yes",
                "RuntimeMaxUSec": "1min", "TimeoutStopUSec": "5s"}
    if fields != expected:
        raise RuntimeError("service policy differs from fixed synthetic contract")


def _owned_service_parent() -> Path:
    """Require trusted launcher placement/delegation; do not configure the host."""
    with open("/proc/self/cgroup", encoding="ascii") as stream:
        membership = stream.read(4097)
    parent = _service_parent_from_membership(membership)
    # Refuse a shifted cgroup namespace: membership must name the host tree.
    current = os.stat("/proc/self/ns/cgroup")
    initial = os.stat("/proc/1/ns/cgroup")
    if (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino):
        raise RuntimeError("worker cgroup namespace differs from host init")
    with (parent / "cgroup.subtree_control").open(encoding="ascii") as stream:
        controllers = stream.read(4097)
    if len(controllers) > 4096 or not {"cpu", "memory", "pids"} <= set(controllers.split()):
        raise RuntimeError("owned service lacks required delegated controllers")
    _verify_service_policy(parent)
    return parent


def prepare_synthetic_worker() -> Path:
    """Move only this service's sole worker into a leaf before delegation use.

    Disposable service process only. Failures after moving are not rolled back;
    the containing service owns cleanup. No host-level controller is changed.
    """
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0) or len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("worker placement requires single-threaded Linux root")
    with open("/proc/self/cgroup", encoding="ascii") as stream:
        membership = stream.read(4097)
    match = re.fullmatch(r"0::/system\.slice/(cmodels-synthetic-supervisor-[0-9a-f]{32}\.service)\n", membership)
    if match is None:
        raise RuntimeError("worker must start at its owned service root")
    parent = Path("/sys/fs/cgroup/system.slice") / match.group(1)
    current = os.stat("/proc/self/ns/cgroup")
    initial = os.stat("/proc/1/ns/cgroup")
    if (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino):
        raise RuntimeError("worker cgroup namespace differs from host init")
    _verify_service_policy(parent)
    with (parent / "cgroup.procs").open(encoding="ascii") as stream:
        if stream.read(4097).splitlines() != [str(os.getpid())]:
            raise RuntimeError("service root must contain only this worker")
    worker = parent / "worker"
    worker.mkdir(mode=0o700)
    _write(worker, "cgroup.procs", str(os.getpid()))
    with (parent / "cgroup.procs").open(encoding="ascii") as stream:
        if stream.read(4097) != "":
            raise RuntimeError("service root still contains processes")
    _write(parent, "cgroup.subtree_control", "+cpu +memory +pids")
    if _owned_service_parent() != parent:
        raise RuntimeError("worker service identity changed after placement")
    return parent


def _write(directory: Path, name: str, value: str) -> None:
    descriptor = os.open(directory / name, os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        payload = value.encode("ascii")
        if os.write(descriptor, payload) != len(payload):
            raise RuntimeError("cgroup control write incomplete")
    finally:
        os.close(descriptor)


def _populated(directory: Path) -> bool:
    with (directory / "cgroup.events").open("r", encoding="ascii") as stream:
        text = stream.read(4097)
    if len(text) > 4096:
        raise RuntimeError("cgroup events oversized")
    fields: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] in fields:
            raise RuntimeError("cgroup events malformed")
        fields[parts[0]] = parts[1]
    if fields.get("populated") not in {"0", "1"}:
        raise RuntimeError("cgroup population unknown")
    return fields["populated"] == "1"


def attach_stopped_child(directory: Path, pid: int) -> None:
    """Attach our observed SIGSTOP child; never resume it or grant authority.

    Directory must be borrowed from owned_synthetic_descendants. The future
    parent owns fork/reaping and must kill/reap the child on attachment failure,
    including failures before it enters this group. No untrusted code may run
    before the child self-stops. Other administrators are trusted, not resisted.
    """
    if type(pid) is not int or not 1 < pid <= 0x7fffffff or pid == os.getpid():
        raise ValueError("attachment requires an exact child PID")
    deadline = time.monotonic() + 5.0
    while True:
        status = os.waitid(os.P_PID, pid, os.WEXITED | os.WSTOPPED | os.WNOHANG | os.WNOWAIT)
        if status is not None:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("child stop gate timed out")
        time.sleep(0.01)
    if status.si_pid != pid or status.si_code != os.CLD_STOPPED or status.si_status != signal.SIGSTOP:
        raise RuntimeError("child has not reached its stop gate")
    _write(directory, "cgroup.procs", str(pid))
    with (directory / "cgroup.procs").open("r", encoding="ascii") as stream:
        members = stream.read(4097)
    if len(members) > 4096 or members.splitlines() != [str(pid)]:
        raise RuntimeError("stopped-child membership differs")


def kill_and_reap_child(pidfd: int) -> None:
    """Kill/reap exactly the child held by pidfd; never fall back to PID kill.

    Caller owns this borrowed pidfd and must acquire it before any child reap.
    No other waiter may consume terminal status. This covers the direct child
    only; owned cgroup cleanup remains mandatory for all its descendants.
    Missing kernel/Python support or incomplete observation denies completion.
    """
    if type(pidfd) is not int or not 3 <= pidfd <= 0x7fffffff:
        raise ValueError("cleanup requires an exact non-stdio pidfd")
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGKILL, None, 0)
    except ProcessLookupError:
        # Already exited is acceptable only if terminal status is still reaped.
        pass
    deadline = time.monotonic() + 5.0
    while True:
        status = os.waitid(os.P_PIDFD, pidfd, os.WEXITED | os.WNOHANG)
        if status is not None:
            if status.si_code not in {os.CLD_EXITED, os.CLD_KILLED, os.CLD_DUMPED}:
                raise RuntimeError("pidfd cleanup observed nonterminal state")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("direct child cleanup timed out")
        time.sleep(0.01)


@contextmanager
def owned_synthetic_descendants() -> Iterator[Path]:
    """Own a bounded root-only cgroup; never the caller's current group.

    Requires a trusted cgroup-v2 host. No delegation or child launch is done.
    A future launcher must place its stopped/gated child here before execution
    and prevent access to host cgroup controls. Borrowed path is trusted-only.
    Results must remain withheld until successful exit. No production caller.
    """
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0):
        raise RuntimeError("descendant ownership requires Linux root")
    directory = _owned_service_parent() / ("cmodels-synthetic-" + uuid.uuid4().hex)
    directory.mkdir(mode=0o700)
    try:
        for name, value in (("cgroup.max.descendants", "0"), ("cgroup.max.depth", "0"),
                            ("pids.max", "8"), ("memory.max", "536870912"),
                            ("memory.swap.max", "0"), ("cpu.max", "25000 100000")):
            _write(directory, name, value)
        yield directory
    finally:
        # Never remove recursively or use PID lists as evidence of emptiness.
        _write(directory, "cgroup.kill", "1")
        deadline = time.monotonic() + 5.0
        while _populated(directory):
            if time.monotonic() >= deadline:
                raise RuntimeError("descendants did not terminate")
            time.sleep(0.05)
        directory.rmdir()
