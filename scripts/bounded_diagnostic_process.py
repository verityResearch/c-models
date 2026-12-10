"""Small bounded POSIX query transport for trusted diagnostic commands only.

Not an execution sandbox or descendant owner. Callers retain service cleanup,
command/environment policy, and authority checks. No CLI or host fallback.
"""

from collections.abc import Mapping
import math
import os
import selectors
import subprocess
import time


def run_bounded_diagnostic(
    command: list[str], *, timeout: float, env: Mapping[str, str],
) -> subprocess.CompletedProcess[str]:
    """Read at most 4 KiB per pipe; always reap only the owned query child.

    Command time includes pipe EOF and terminal status. Cleanup has a separate
    five-second bound; it never establishes service or descendant termination.
    Both pipes remain binary until complete bounded capture, then strict UTF-8.
    """
    if os.name != "posix":
        raise RuntimeError("bounded diagnostic pipes require POSIX")
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or not 0 < timeout <= 75:
        raise ValueError("bounded diagnostic timeout required")
    deadline = time.monotonic() + timeout
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, env=dict(env), close_fds=True, bufsize=0)
    try:
        assert child.stdout is not None and child.stderr is not None
        buffers = {child.stdout.fileno(): bytearray(), child.stderr.fileno(): bytearray()}
        with selectors.DefaultSelector() as selector:
            for descriptor in buffers:
                os.set_blocking(descriptor, False)
                selector.register(descriptor, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("diagnostic output timed out")
                for key, _ in selector.select(min(remaining, 0.05)):
                    try:
                        data = os.read(key.fd, min(4096, 4097 - len(buffers[key.fd])))
                    except BlockingIOError:
                        continue
                    if not data:
                        selector.unregister(key.fd)
                    else:
                        buffers[key.fd].extend(data)
                        if len(buffers[key.fd]) > 4096:
                            raise RuntimeError("diagnostic output oversized")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("diagnostic process timed out")
            try:
                code = child.wait(timeout=remaining)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("diagnostic process timed out") from error
        return subprocess.CompletedProcess(
            command, code, bytes(buffers[child.stdout.fileno()]).decode("utf-8"),
            bytes(buffers[child.stderr.fileno()]).decode("utf-8"),
        )
    finally:
        try:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        finally:
            if child.stdout is not None:
                child.stdout.close()
            if child.stderr is not None:
                child.stderr.close()
