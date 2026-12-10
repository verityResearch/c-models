"""Bounded private child-output capture; never acceptance or result release."""

import os
import selectors
import time

_OUTPUT_LIMIT = 65536


def capture_synthetic_child(pidfd: int, stdout_fd: int, stderr_fd: int) -> tuple[bytes, bytes]:
    """Capture at most 64 KiB per stream within ten seconds, without reaping.

    Borrowed descriptors must be distinct supervisor-owned handles. The caller
    owns kill/reap and descriptor closure on every path. EOF and child success
    do not establish descendant completion: retain bytes privately until group
    cleanup and snapshot postflight/disposal succeed. No production caller.
    """
    descriptors = (pidfd, stdout_fd, stderr_fd)
    if any(type(fd) is not int or not 3 <= fd <= 0x7fffffff for fd in descriptors) \
            or len(set(descriptors)) != 3:
        raise ValueError("capture requires distinct exact non-stdio descriptors")
    buffers = {stdout_fd: bytearray(), stderr_fd: bytearray()}
    deadline = time.monotonic() + 10.0
    with selectors.DefaultSelector() as selector:
        for fd in buffers:
            os.set_blocking(fd, False)
            selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("synthetic child capture timed out")
            status = os.waitid(os.P_PIDFD, pidfd, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if status is not None:
                if status.si_code != os.CLD_EXITED or status.si_status != 0:
                    raise RuntimeError("synthetic child did not exit successfully")
                if not selector.get_map():
                    return bytes(buffers[stdout_fd]), bytes(buffers[stderr_fd])
            for key, _ in selector.select(min(remaining, 0.05)):
                fd = key.fd
                try:
                    data = os.read(fd, min(4096, _OUTPUT_LIMIT - len(buffers[fd]) + 1))
                except BlockingIOError:
                    continue
                if not data:
                    selector.unregister(fd)
                else:
                    buffers[fd].extend(data)
                    if len(buffers[fd]) > _OUTPUT_LIMIT:
                        raise RuntimeError("synthetic child output oversized")
