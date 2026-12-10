#!/usr/bin/env python3
"""Own the fixed fleet admission socket; no installed bootstrap or policy loader.

Only a protected caller with an explicit reviewed AssemblyPolicy may construct
this source component. No CLI, discovery, native installation or work selector.
"""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import PurePosixPath
import select
import socket
import stat
import threading
from typing import Callable

from swan_fleet_assembly import AssemblyPolicy, FleetAssembly
from swan_fleet_gate import FleetUnavailable
from swan_fleet_operator import BROKER_PATH
import swan_fleet_private_daemon as private

BACKLOG = 16
POLL_INTERVAL = 0.25


def _entry_identity(info: os.stat_result) -> tuple[int, ...]:
    if (not stat.S_ISSOCK(info.st_mode) or info.st_uid != 0 or info.st_gid != 0
            or info.st_nlink != 1):
        raise FleetUnavailable("admission entry is not the owned root socket")
    return info.st_dev, info.st_ino, info.st_uid, info.st_gid


def _require_traversable(parent: private._ProtectedPath) -> None:
    # The disjoint runner accounts cannot rely on membership in the root group.
    # Parent protection/ACL checks are separate and remain mandatory.
    if any(not os.fstat(fd).st_mode & stat.S_IXOTH for fd, *_ in parent.bindings):
        raise FleetUnavailable("admission ancestry is not traversable by runner accounts")


class FleetServer:
    """One assembly and listener owner; stop closes observers, never live work."""

    def __init__(self, policy: AssemblyPolicy, *, source_check: Callable[[], None] | None = None):
        self._stack = ExitStack()
        self._stop = threading.Event()
        self._running = threading.Lock()
        self._closed = False
        self._path = PurePosixPath(BROKER_PATH)
        self._source_check = self._original_source_check = source_check
        try:
            if source_check is not None:
                if not callable(source_check):
                    raise FleetUnavailable("invalid source custody check")
                source_check()  # The installed bootstrap supplies its retained Bundle.check.
            self.assembly = FleetAssembly(policy)
            self._assembly = self.assembly
            self._stack.callback(self._assembly.close)
            # Directory timestamps may change when this owner creates its socket;
            # protected metadata and each retained parent/name binding may not.
            self._parent = private._ProtectedPath(str(self._path.parent), "dir", self._stack)
            _require_traversable(self._parent)
            try:
                os.stat(self._path.name, dir_fd=self._parent.fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FleetUnavailable("admission entry already exists; reconcile without adoption")
            self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._listener = self.listener
            self._stack.callback(self._listener.close)
            self._listener.set_inheritable(False)
            self._listener.bind(str(self._path))
            info = os.fstat(self._listener.fileno())
            self._socket_identity = info.st_dev, info.st_ino
            self._entry_fd = os.open(self._path.name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=self._parent.fd)
            self._stack.callback(os.close, self._entry_fd)
            self._entry_original = _entry_identity(os.fstat(self._entry_fd))
            # Register unlink only after obtaining the actual created inode. If
            # custody is unavailable, leave the ambiguous entry for inspection.
            self._stack.callback(self._unlink)
            self._check_entry()
            # O_PATH cannot fchmod. The calling-thread proc-fd reference targets
            # the held inode, never a fresh pathname lookup. No global umask edit.
            os.chmod(f"/proc/thread-self/fd/{self._entry_fd}", 0o666)
            self._entry_metadata = self._stamp()
            self._listener.listen(BACKLOG)
            self._listener.setblocking(False)
            self.check()
        except BaseException:
            self._closed = True
            self._stack.close()
            raise

    def _check_entry(self) -> None:
        self._parent.check()
        if (_entry_identity(os.fstat(self._entry_fd)) != self._entry_original
                or _entry_identity(os.stat(self._path.name, dir_fd=self._parent.fd,
                    follow_symlinks=False)) != self._entry_original
                or os.get_inheritable(self._entry_fd)):
            raise FleetUnavailable("original admission entry changed")

    def _stamp(self) -> tuple[int, ...]:
        info = os.fstat(self._entry_fd)
        if stat.S_IMODE(info.st_mode) != 0o666:
            raise FleetUnavailable("admission socket permissions changed")
        return (*_entry_identity(info), info.st_mode, info.st_ctime_ns)

    def _unlink(self) -> None:
        try:
            self._check_entry()
            os.unlink(self._path.name, dir_fd=self._parent.fd)
            self._parent.check()
        except (OSError, FleetUnavailable):
            raise FleetUnavailable("admission entry not removed; reconcile original pathname") from None

    def check(self) -> None:
        """Recheck original assembly, kernel listener and protected entry custody."""
        try:
            if (self._closed or self.assembly is not self._assembly or self.listener is not self._listener
                    or self._assembly.coordinator.fatal is not None
                    or self._source_check is not self._original_source_check):
                raise FleetUnavailable("original server graph changed or closed")
            if self._source_check is not None:
                self._source_check()
            self._assembly._check()
            self._check_entry()
            info = os.fstat(self._listener.fileno())
            if ((info.st_dev, info.st_ino) != self._socket_identity
                    or self._listener.get_inheritable() or self._listener.gettimeout() != 0.0
                    or self._listener.getsockname() != str(self._path)
                    or self._listener.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM
                    or self._listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1
                    or self._stamp() != self._entry_metadata):
                raise FleetUnavailable("original admission listener changed")
        except (OSError, ValueError, FleetUnavailable):
            self._assembly._fail()
            raise FleetUnavailable("admission listener unavailable; reconcile original state") from None

    def request_stop(self) -> None:
        """Ask the sole loop owner to finish its current exchange then drain/close."""
        self._stop.set()

    def run(self) -> None:
        """Serve sequential bounded exchanges; always close this owner's resources."""
        if not self._running.acquire(blocking=False):
            raise FleetUnavailable("admission loop already running")
        try:
            try:
                while not self._stop.is_set():
                    self.check()
                    self._assembly.poll()
                    self.check()
                    ready, _, _ = select.select([self._listener], [], [], POLL_INTERVAL)
                    if not ready or self._stop.is_set():
                        continue
                    self.check()
                    try:
                        connection, _ = self._listener.accept()
                    except BlockingIOError:
                        continue
                    with connection:
                        connection.set_inheritable(False)
                        self.check()
                        self._assembly.handle_connection(connection, check_transport=self.check)
                        self.check()
            finally:
                self._close()
        finally:
            self._running.release()

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            try:
                self._assembly._owned_gate.begin_drain()
            finally:
                self._listener.close()
        finally:
            self._stack.close()

    def close(self) -> None:
        """Close only while not serving; otherwise request stop and report busy."""
        self.request_stop()
        if not self._running.acquire(blocking=False):
            raise FleetUnavailable("admission loop must finish before close")
        try:
            self._close()
        finally:
            self._running.release()

    def __enter__(self) -> FleetServer:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
