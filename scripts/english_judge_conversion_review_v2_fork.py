"""Fixed synthetic fork ownership; no production launcher or release gate."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
import signal
import sys
import time

from english_judge_conversion_review_v2_descendants import kill_and_reap_child
from english_judge_conversion_review_v2_privilege_drop import exec_synthetic_child_or_exit


def _reap_unreleased_child(pid: int) -> None:
    """Observe exit after startup-gate EOF, without signaling a numeric PID."""
    deadline = time.monotonic() + 5.0
    while True:
        observed, _ = os.waitpid(pid, os.WNOHANG)
        if observed == pid:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("unreleased child failed to exit after gate EOF")
        time.sleep(0.01)


def _child_gate(root_fd: int, stdin_fd: int, stdout_fd: int, stderr_fd: int,
                gate_read: int, gate_write: int) -> None:
    try:
        os.close(gate_write)
        if os.read(gate_read, 1) != b"G":
            os._exit(70)
        os.close(gate_read)
        for source, target in ((stdin_fd, 0), (stdout_fd, 1), (stderr_fd, 2)):
            os.dup2(source, target)
        os.kill(os.getpid(), signal.SIGSTOP)
        exec_synthetic_child_or_exit(root_fd)
    except BaseException:
        os._exit(70)
    os._exit(70)


@contextmanager
def owned_synthetic_fork(root_fd: int, stdin_fd: int, stdout_fd: int,
                         stderr_fd: int) -> Iterator[tuple[int, int]]:
    """Borrow fixed channels/root, yield owned child PID/pidfd, always reap.

    Disposable single-threaded Linux root worker only. Child execution stays
    SIGSTOP-gated for later cgroup attachment and pidfd resume. Caller must not
    reap/close the borrowed child handle; enclosing cgroup owns descendants.
    A trusted containing service must cover parent death after gate release.
    No caller commands, environments or callbacks are accepted.
    """
    handles = (root_fd, stdin_fd, stdout_fd, stderr_fd)
    if any(type(fd) is not int or not 3 <= fd <= 0x7fffffff for fd in handles) or len(set(handles)) != 4:
        raise ValueError("fork requires four distinct held non-stdio handles")
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0) \
            or len(os.listdir("/proc/self/task")) != 1 \
            or signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError("fork requires isolated root worker with default child reaping")
    for fd in handles:
        os.fstat(fd)
    gate_read, gate_write = os.pipe2(os.O_CLOEXEC)
    pid = None
    pidfd = None
    try:
        pid = os.fork()
        if pid == 0:
            _child_gate(root_fd, stdin_fd, stdout_fd, stderr_fd, gate_read, gate_write)
            os._exit(70)
        closing, gate_read = gate_read, -1
        os.close(closing)
        pidfd = os.pidfd_open(pid, 0)
        if os.write(gate_write, b"G") != 1:
            raise RuntimeError("child startup gate write failed")
        closing, gate_write = gate_write, -1
        os.close(closing)
        yield pid, pidfd
    finally:
        try:
            try:
                if gate_write >= 0:
                    os.close(gate_write)
            finally:
                if gate_read >= 0:
                    os.close(gate_read)
        finally:
            if pidfd is not None:
                try:
                    kill_and_reap_child(pidfd)
                finally:
                    os.close(pidfd)
            elif pid is not None and pid > 0:
                _reap_unreleased_child(pid)
