#!/usr/bin/env python3
"""Bounded operator-to-broker transport, not an installed CLI or work selector.

Deployment must provide protected source/bootstrap and the complete broker.
This module neither installs them nor retries an uncertain operator request.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import PurePosixPath
import re
import socket
import stat
import sys
import time
from typing import Any, Callable, Iterator

from swan_fleet_coordinator import MAX_FRAME, _unique_object, socket_peer
from swan_fleet_gate import FleetUnavailable
import swan_fleet_identity as identity
import swan_fleet_policy as protected
from swan_fleet_work import _argv

BROKER_PATH = "/run/c-models-fleet/admission.sock"
BROKER_TIMEOUT = 90.0
ERROR_CODES = frozenset({"FleetBusy", "FleetUnavailable", "PermissionError", "ValueError"})


class OperatorUnavailable(FleetUnavailable):
    """No usable acknowledgement; a send attempt may already have changed state."""

    def __init__(self, *, request_may_have_run: bool):
        self.request_may_have_run = request_may_have_run
        super().__init__("operator exchange unavailable; " + (
            "request may have run, reconcile before any further action"
            if request_may_have_run else "request was not sent"))


class OperatorRejected(OperatorUnavailable):
    """A known broker rejection does not promise absence of partial side effects."""

    def __init__(self, code: str):
        super().__init__(request_may_have_run=True)
        self.code = code
        self.args = (f"operator request rejected: {code}; reconcile possible side effects",)


def _context() -> None:
    if (sys.platform != "linux" or os.getresuid() != (0, 0, 0)
            or os.getresgid() != (0, 0, 0)):
        raise FleetUnavailable("original privileged Linux operator context required")


def _socket_stamp(info: os.stat_result) -> tuple[int, ...]:
    if (not stat.S_ISSOCK(info.st_mode) or info.st_uid != 0 or info.st_gid != 0
            or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) not in {0o600, 0o660, 0o666}):
        raise FleetUnavailable("unprotected broker socket")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_nlink, info.st_ctime_ns)


@contextmanager
def _endpoint() -> Iterator[Callable[[], None]]:
    """Retain direct protected ancestry and original socket inode; create nothing."""
    path = PurePosixPath(BROKER_PATH)
    with protected._anchored(str(path.parent), "directory") as parent:
        held = os.open(path.name, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent)
        try:
            original = _socket_stamp(os.fstat(held))

            def check() -> None:
                if (_socket_stamp(os.fstat(held)) != original or _socket_stamp(
                        os.stat(path.name, dir_fd=parent, follow_symlinks=False)) != original):
                    raise FleetUnavailable("broker endpoint changed")

            check()
            yield check
            check()
        finally:
            os.close(held)


def _request(action: str, argv: list[str] | None) -> bytes:
    if type(action) is not str or action not in {"status", "drain", "resume", "work"}:
        raise FleetUnavailable("unsupported operator action")
    value: dict[str, Any] = {"action": action}
    if action == "work":
        if argv is None:
            raise FleetUnavailable("work arguments required")
        value["argv"] = list(_argv(argv))  # Freeze before any socket or custody checks.
    elif argv is not None:
        raise FleetUnavailable("unexpected operator arguments")
    raw = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if len(raw) > MAX_FRAME:
        raise FleetUnavailable("operator request exceeds frame bound")
    return raw


def _reject_constant(_value: str) -> None:
    raise ValueError("nonfinite protocol value")


def _reply(raw: bytes, action: str) -> dict[str, Any]:
    if not raw.endswith(b"\n") or raw.count(b"\n") != 1 or len(raw) > MAX_FRAME:
        raise FleetUnavailable("invalid operator reply frame")
    value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_object,
        parse_constant=_reject_constant)
    if type(value) is not dict or type(value.get("ok")) is not bool:
        raise FleetUnavailable("invalid operator reply object")
    if value["ok"] is False:
        if set(value) != {"ok", "error"} or type(value["error"]) is not str or value["error"] not in ERROR_CODES:
            raise FleetUnavailable("invalid operator rejection")
    elif action != "status":
        if set(value) != {"ok", "accepted"} or value["accepted"] is not True:
            raise FleetUnavailable("invalid operator acknowledgement")
    else:
        if (set(value) != {"ok", "fatal", "jobs", "work", "drained", "leased"}
                or any(type(value[key]) is not bool for key in ("work", "drained", "leased"))
                or (value["fatal"] is not None and type(value["fatal"]) is not str)
                or type(value["jobs"]) is not list or len(value["jobs"]) > 128
                or any(type(name) is not str or re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name) is None
                       for name in value["jobs"])
                or value["jobs"] != sorted(set(value["jobs"]))):
            raise FleetUnavailable("invalid operator status")
    return value


def operator_request(action: str, *, argv: list[str] | None = None,
        source_check: Callable[[], None] | None = None) -> dict[str, Any]:
    """Make exactly one exchange; a status/ACK grants no job or idle authority.

    No path, timeout, identity, environment or retry policy is caller-selectable.
    The caller must independently select trusted exact-mainline work and must
    reconcile an uncertain or rejected request before taking further action.
    """
    sent = False
    deadline = time.monotonic() + BROKER_TIMEOUT

    def remaining() -> float:
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise FleetUnavailable("operator exchange deadline expired")
        return budget

    def check_source() -> None:
        if source_check is not None:
            if not callable(source_check):
                raise FleetUnavailable("invalid operator source custody check")
            source_check()

    try:
        raw = _request(action, argv)
        _context()
        check_source()
        remaining()
        with _endpoint() as check_endpoint:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(remaining())
                connection.connect(BROKER_PATH)
                with socket_peer(connection) as peer:
                    probe = identity.LinuxIdentityProbe()
                    descriptor = probe.pidfd_identity(peer.pidfd)

                    def check_peer() -> None:
                        _context()
                        check_source()
                        check_endpoint()
                        if (peer.uid != 0 or peer.gid != 0 or peer.pid <= 0
                                or probe.pidfd_identity(peer.pidfd) != descriptor
                                or probe.pidfd_pid(peer.pidfd) != peer.pid
                                or probe.pidfd_alive(peer.pidfd) is not True):
                            raise FleetUnavailable("broker is not the held live root peer")

                    check_peer()
                    connection.settimeout(remaining())
                    sent = True  # sendall can fail after a complete or partial write.
                    connection.sendall(raw)
                    data = bytearray()
                    while True:
                        connection.settimeout(remaining())
                        block = connection.recv(MAX_FRAME + 1 - len(data))
                        if not block:
                            break
                        data.extend(block)
                        if len(data) > MAX_FRAME:
                            raise FleetUnavailable("operator reply exceeds frame bound")
                    result = _reply(bytes(data), action)
                    check_peer()
                    remaining()
        _context()
        check_source()
        remaining()
    except (OSError, ValueError, TypeError, RecursionError, FleetUnavailable):
        # Do not disclose arbitrary input, broker payload or underlying errors.
        raise OperatorUnavailable(request_may_have_run=sent) from None
    if result["ok"] is False:
        raise OperatorRejected(result["error"])
    return result
