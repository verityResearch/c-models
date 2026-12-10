"""Synthetic-only lifecycle composition; not a production validator."""

from contextlib import ExitStack
import os
import signal

from english_judge_conversion_review_v2_capture import capture_synthetic_child
from english_judge_conversion_review_v2_descendants import (
    attach_stopped_child, owned_synthetic_descendants,
)
from english_judge_conversion_review_v2_fork import owned_synthetic_fork
from english_judge_conversion_review_v2_snapshot import sealed_synthetic_snapshot


def run_synthetic_snapshot(root: str, members: tuple[tuple[str, int, str, bool], ...]) -> tuple[bytes, bytes]:
    """Return private fixture bytes only after all owned contexts finish.

    Explicit disposable root worker only: namespace mutation is not undone.
    The containing trusted service must cover abrupt parent death. Supplied
    inventory is trusted synthetic input, not authenticated runtime enrollment.
    No arbitrary command/environment or production result schema/authority.
    Only the fixed false-authority bootstrap marker can be returned.
    """
    with sealed_synthetic_snapshot(root, members) as root_fd:
        with owned_synthetic_descendants() as group:
            with ExitStack() as resources:
                owned: set[int] = set()

                def close(fd: int) -> None:
                    if fd in owned:
                        owned.remove(fd)
                        os.close(fd)

                def retain(fd: int) -> int:
                    owned.add(fd)
                    resources.callback(close, fd)
                    return fd

                stdin = retain(os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW))
                out_read, out_write = os.pipe2(os.O_CLOEXEC)
                retain(out_read)
                retain(out_write)
                err_read, err_write = os.pipe2(os.O_CLOEXEC)
                retain(err_read)
                retain(err_write)
                with owned_synthetic_fork(root_fd, stdin, out_write, err_write) as (pid, pidfd):
                    close(out_write)
                    close(err_write)
                    close(stdin)
                    attach_stopped_child(group, pid)
                    signal.pidfd_send_signal(pidfd, signal.SIGCONT, None, 0)
                    output = capture_synthetic_child(pidfd, out_read, err_read)
                # Direct child reaped before closing channels; group then cleans
                # remaining descendants before snapshot postflight/disposal.
    expected = (b'{"kind":"synthetic_bootstrap_reached",'
                b'"production_authority":false,"runtime_enrolled":false}\n')
    if output != (expected, b""):
        raise ValueError("synthetic bootstrap output differs from fixed marker")
    return output
