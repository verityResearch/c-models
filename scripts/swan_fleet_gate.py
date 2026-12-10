#!/usr/bin/env python3
"""Kernel admission gate for the privileged Swan fleet coordinator.

Not installed or connected to runner hooks yet. The coordinator must retain
leases through authenticated job/work lifetimes and supply real readiness
checks. Root-owned state starts drained; existing single-heavy policy remains
authoritative until the full coordinator and container boundaries are tested.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import stat
import time
from typing import Callable, Iterator


class FleetUnavailable(RuntimeError):
    """The gate cannot establish trustworthy state."""


class FleetBusy(RuntimeError):
    """Admission is closed or a conflicting lifetime lease is still held."""


class Lease:
    """Own one kernel lease; inherited holders keep it until their last close."""

    def __init__(self, descriptor: int):
        self._descriptor: int | None = descriptor

    def close(self) -> None:
        """Release this descriptor, not any duplicate held by another process."""
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None

    def __enter__(self) -> Lease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class FleetGate:
    """Serialize CI admission, persistent drain, work reservation and resume.

    ``owner_uid`` exists for unprivileged real-filesystem tests. The production
    coordinator must use the root default; runner accounts never own this state.
    Readiness callbacks execute under the transition mutex and must be bounded.
    """

    LOCKS = ("transition.lock", "work.lock")

    @staticmethod
    def initialize(root: Path, *, owner_uid: int = 0) -> None:
        """Create new private state in drain mode; never replace existing state."""
        if os.geteuid() != owner_uid:
            raise FleetUnavailable("initialization requires the state owner")
        if not root.is_absolute() or root.resolve() != root:
            raise FleetUnavailable("state path must be absolute and direct")
        try:
            root.mkdir(mode=0o700)
            # Failed initialization deliberately leaves its partial directory
            # for inspection. It can never be admitted as a missing idle gate.
            for name, data in (("drain", b"drain\n"),
                               ("transition.lock", b""), ("work.lock", b"")):
                descriptor = os.open(root / name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                try:
                    if data and os.write(descriptor, data) != len(data):
                        raise FleetUnavailable("short initial drain write")
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            info = root.stat()
            locks = {name: (entry.st_dev, entry.st_ino)
                     for name in FleetGate.LOCKS
                     for entry in [(root / name).stat()]}
            seal = FleetGate._seal_bytes((info.st_dev, info.st_ino), locks)
            descriptor = os.open(root / "identity.json",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                if os.write(descriptor, seal) != len(seal):
                    raise FleetUnavailable("short identity seal write")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as exc:
            raise FleetUnavailable(f"cannot initialize fleet gate: {exc}") from exc

    def __init__(self, root: Path, *, owner_uid: int = 0,
                 transition_timeout: float = 10):
        if (isinstance(transition_timeout, bool)
                or not math.isfinite(transition_timeout)
                or transition_timeout <= 0 or transition_timeout > 60):
            raise FleetUnavailable("transition timeout must be in (0,60]")
        self.root = root
        self.owner_uid = owner_uid
        self.transition_timeout = transition_timeout
        self._directory: int | None = None
        self._identities: dict[str, tuple[int, int]] = {}
        try:
            if not root.is_absolute() or root.resolve() != root:
                raise FleetUnavailable("state path must be absolute and direct")
            self._directory = os.open(root,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            self._check_directory()
            for name in self.LOCKS:
                descriptor = self._open_checked(name)
                try:
                    info = os.fstat(descriptor)
                    self._identities[name] = (info.st_dev, info.st_ino)
                finally:
                    os.close(descriptor)
            self._check_seal()
            self._drained()
        except (OSError, FleetUnavailable) as exc:
            self.close()
            raise FleetUnavailable(f"cannot open fleet gate: {exc}") from exc

    @staticmethod
    def _seal_bytes(directory: tuple[int, int],
                    locks: dict[str, tuple[int, int]]) -> bytes:
        return (json.dumps({"schema": 1, "directory": directory,
            "locks": {name: locks[name] for name in FleetGate.LOCKS}},
            sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")

    def _check_seal(self) -> None:
        descriptor = self._open_checked("identity.json")
        try:
            info = os.fstat(self._directory)
            expected = self._seal_bytes((info.st_dev, info.st_ino), self._identities)
            if os.read(descriptor, len(expected) + 1) != expected:
                raise FleetUnavailable("fleet lock identity seal mismatch")
            seal_info = os.fstat(descriptor)
            self._identities["identity.json"] = (seal_info.st_dev, seal_info.st_ino)
        finally:
            os.close(descriptor)

    def _check_directory(self) -> None:
        if self._directory is None:
            raise FleetUnavailable("fleet gate is closed")
        held = os.fstat(self._directory)
        named = self.root.lstat()
        if ((held.st_dev, held.st_ino) != (named.st_dev, named.st_ino)
                or not stat.S_ISDIR(named.st_mode)
                or held.st_uid != self.owner_uid
                or stat.S_IMODE(held.st_mode) != 0o700):
            raise FleetUnavailable("fleet state directory identity/ownership changed")

    def _open_checked(self, name: str) -> int:
        descriptor = os.open(name, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
                             dir_fd=self._directory)
        try:
            info = os.fstat(descriptor)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_uid != self.owner_uid
                    or stat.S_IMODE(info.st_mode) != 0o600):
                raise FleetUnavailable(f"unsafe fleet state file: {name}")
            if name in self.LOCKS and info.st_size != 0:
                raise FleetUnavailable(f"nonempty lock file: {name}")
            identity = self._identities.get(name)
            if identity is not None and identity != (info.st_dev, info.st_ino):
                raise FleetUnavailable(f"replaced lock file: {name}")
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def _drained(self) -> bool:
        try:
            descriptor = self._open_checked("drain")
        except FileNotFoundError:
            return False
        try:
            if os.read(descriptor, 7) != b"drain\n":
                raise FleetUnavailable("malformed persistent drain marker")
            return True
        finally:
            os.close(descriptor)

    @contextmanager
    def _transition(self) -> Iterator[None]:
        descriptor = None
        try:
            self._check_directory()
            descriptor = self._open_checked("transition.lock")
            deadline = time.monotonic() + self.transition_timeout
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise FleetUnavailable("fleet transition timeout") from exc
                    time.sleep(0.01)
            self._check_directory()
            # Reopen after locking to detect replacement during contention.
            checked = self._open_checked("transition.lock")
            os.close(checked)
            self._check_seal()
            yield
        except OSError as exc:
            raise FleetUnavailable(f"fleet state inspection failed: {exc}") from exc
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def _lease(self, *, exclusive: bool) -> Lease:
        descriptor = self._open_checked("work.lock")
        try:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(descriptor)
            raise FleetBusy("conflicting fleet lease remains held") from exc
        except BaseException:
            os.close(descriptor)
            raise
        return Lease(descriptor)

    def admit_ci(self, readiness: Callable[[], None]) -> Lease:
        """Return a shared lease after admission and readiness under one mutex."""
        with self._transition():
            if self._drained():
                raise FleetBusy("fleet drain is present")
            lease = self._lease(exclusive=False)
            try:
                readiness()
                return lease
            except BaseException:
                lease.close()
                raise

    def begin_drain(self) -> None:
        """Persist denial without stopping or releasing any active worker."""
        with self._transition():
            create = not self._drained()
            descriptor = (os.open("drain",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                dir_fd=self._directory) if create else self._open_checked("drain"))
            try:
                if create and os.write(descriptor, b"drain\n") != 6:
                    raise FleetUnavailable("short drain write")
                # A visible marker may be left by an earlier failed sync.
                # Every successful drain, including startup/retry, must sync it.
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            os.fsync(self._directory)

    def reserve_work(self, readiness: Callable[[], None]) -> Lease:
        """Require drain, all CI leases gone and a successful live census."""
        with self._transition():
            if not self._drained():
                raise FleetBusy("independent work requires persistent drain")
            lease = self._lease(exclusive=True)
            try:
                readiness()
                return lease
            except BaseException:
                lease.close()
                raise

    def resume(self, readiness: Callable[[], None]) -> None:
        """Clear drain only after all lifetime leases and readiness allow it.

        Failed removal/sync restores denial before releasing the mutex. If the
        filesystem also rejects restoration, the caller must stop admission;
        this primitive cannot promise durable denial after total write failure.
        A coordinator must establish drain on startup before serving clients.
        """
        with self._transition(), self._lease(exclusive=True):
            readiness()
            if self._drained():
                try:
                    os.unlink("drain", dir_fd=self._directory)
                    os.fsync(self._directory)
                except BaseException as original:
                    try:
                        create = not self._drained()
                        descriptor = (
                            os.open("drain", os.O_WRONLY | os.O_CREAT
                                    | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                                    0o600, dir_fd=self._directory)
                            if create else self._open_checked("drain")
                        )
                        try:
                            if create and os.write(descriptor, b"drain\n") != 6:
                                raise FleetUnavailable("short drain restoration write")
                            os.fsync(descriptor)
                        finally:
                            os.close(descriptor)
                        os.fsync(self._directory)
                    except BaseException as rollback:
                        raise FleetUnavailable(
                            "resume failed and persistent drain restoration failed; "
                            f"stop admission and reconcile storage: {rollback}"
                        ) from original
                    raise

    def status(self) -> dict[str, bool]:
        """Report persistent drain and kernel contention, never inferred idle."""
        with self._transition():
            drained = self._drained()
            try:
                lease = self._lease(exclusive=True)
            except FleetBusy:
                return {"drained": drained, "leased": True}
            lease.close()
            return {"drained": drained, "leased": False}

    def close(self) -> None:
        """Close gate metadata; outstanding lease descriptors stay held."""
        if self._directory is not None:
            os.close(self._directory)
            self._directory = None

    def __enter__(self) -> FleetGate:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
