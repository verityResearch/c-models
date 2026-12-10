#!/usr/bin/env python3
"""Read-only daemon API prerequisite, not a complete fleet Readiness adapter.

Policy comes from the protected caller, never a CI request or auto-enrollment.
No CLI, context, TCP, write, retry, installation or daemon lifecycle path exists.
Private containerd isolation, live container placement, launch provenance and
foreign account/GPU/work checks remain separate mandatory integration gates.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import errno
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import PurePosixPath
import re
import socket
import stat
import sys
import time
from typing import Any, cast
import uuid

from swan_fleet_coordinator import Peer, _unique_object, socket_peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import (
    ExecutableIdentity, LinuxIdentityProbe, ProcessIdentity, ServiceIdentity, _executable,
)
from swan_fleet_policy import _canonical


API_VERSION = "1.52"
APPROVED_IMAGE = "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
_ENDPOINTS = ("version", "info", "images/" + APPROVED_IMAGE + "/json",
              "containers/json?all=1")
_BODY_BYTES = 4 * 1024 * 1024
_HEADER_BYTES = 65536
_WIRE_BYTES = _BODY_BYTES + _HEADER_BYTES
_CONTAINERS = 1024
_JSON_DEPTH = 64
_DAEMON_EXECUTABLE_BYTES = 128 * 1024 * 1024
_SECONDS = 5.0
_STATES = {"created", "restarting", "running", "removing", "paused", "exited", "dead"}


@dataclass(frozen=True)
class DockerPolicy:
    """Explicit reviewed native identity; current API data cannot authorize it."""

    socket: str
    socket_gid: int
    unit: str
    cgroup: str
    executable: str
    executable_sha256: str
    boot_id: str
    engine_id: str
    engine_version: str
    data_root: str


@dataclass(frozen=True, order=True)
class ContainerObservation:
    id: str
    state: str
    image_id: str


@dataclass(frozen=True)
class DockerObservation:
    """Two matching API samples, not a reservation or private-daemon proof."""

    engine_id: str
    engine_version: str
    pid: int
    starttime: int
    invocation_id: str
    containers: tuple[ContainerObservation, ...]
    image_id: str = field(default=APPROVED_IMAGE, init=False)
    api_version: str = field(default=API_VERSION, init=False)
    authority: str = field(default="daemon_api_observation_not_readiness", init=False)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise FleetUnavailable("daemon observation deadline expired")
    return remaining


def _policy(policy: DockerPolicy) -> None:
    if type(policy) is not DockerPolicy:
        raise FleetUnavailable("explicit Docker policy required")
    for path in (policy.socket, policy.cgroup, policy.executable, policy.data_root):
        _canonical(path, absolute=True)
    if (len(os.fsencode(policy.socket)) > 107
            or type(policy.socket_gid) is not int or not 0 <= policy.socket_gid < 2**32 - 1
            or not isinstance(policy.unit, str)
            or re.fullmatch(r"[A-Za-z0-9_.@-]{1,200}\.service", policy.unit) is None
            or not isinstance(policy.executable_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", policy.executable_sha256) is None
            or not isinstance(policy.engine_id, str)
            or re.fullmatch(r"[A-Za-z0-9:_-]{1,128}", policy.engine_id) is None
            or not isinstance(policy.engine_version, str)
            or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9_.-]+)?",
                            policy.engine_version) is None
            or not isinstance(policy.boot_id, str)
            or str(uuid.UUID(policy.boot_id)) != policy.boot_id
            or uuid.UUID(policy.boot_id).int == 0):
        raise FleetUnavailable("invalid Docker policy identity")


def _stamp(info: os.stat_result, *, endpoint: bool) -> tuple[int, ...]:
    # A protected directory's children may change without replacing the parent.
    identity = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
    return identity + ((info.st_nlink, info.st_ctime_ns) if endpoint else ())


def _metadata(fd: int, gid: int | None) -> tuple[int, ...]:
    info = os.fstat(fd)
    mode = stat.S_IMODE(info.st_mode)
    valid = (stat.S_ISDIR(info.st_mode) and mode in {0o700, 0o750, 0o755}
             if gid is None else stat.S_ISSOCK(info.st_mode)
             and mode in ({0o600, 0o660} if gid == 0 else {0o660})
             and info.st_gid == gid and info.st_nlink == 1)
    if info.st_uid != 0 or not valid:
        raise FleetUnavailable("unprotected daemon socket or ancestor")
    for attribute in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            # O_PATH socket descriptors cannot be used with fgetxattr. This
            # procfs magic link references the held object, not its old name.
            os.getxattr(f"/proc/thread-self/fd/{fd}", attribute)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise FleetUnavailable("daemon path ACL visibility unavailable") from exc
        raise FleetUnavailable("daemon path ACL is not permitted")
    original = _stamp(info, endpoint=gid is not None)
    if _stamp(os.fstat(fd), endpoint=gid is not None) != original:
        raise FleetUnavailable("daemon path metadata changed")
    return original


class _SocketBinding:
    def __init__(self, policy: DockerPolicy, stack: ExitStack):
        self.bindings: list[tuple[int, int | None, str, int | None, tuple[int, ...]]] = []
        fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        self.bindings.append((fd, None, "/", None, _metadata(fd, None)))
        parts = PurePosixPath(policy.socket).parts[1:]
        for index, name in enumerate(parts):
            gid = policy.socket_gid if index == len(parts) - 1 else None
            flags = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
            flags |= os.O_PATH if gid is not None else os.O_RDONLY | os.O_DIRECTORY
            child = os.open(name, flags, dir_fd=fd)
            stack.callback(os.close, child)
            self.bindings.append((child, fd, name, gid, _metadata(child, gid)))
            fd = child
        self.check()

    def check(self) -> None:
        for fd, parent, name, gid, original in self.bindings:
            if (_metadata(fd, gid) != original or _stamp(os.stat(
                    name, dir_fd=parent, follow_symlinks=False), endpoint=gid is not None)
                    != original):
                raise FleetUnavailable("daemon socket path binding changed")


class _Buffer(io.BytesIO):
    def close(self) -> None:
        # HTTPResponse closes its file after the final frame. Retain the read
        # position until the caller checks for trailing bytes; memory is bounded.
        pass


class _WireSocket:
    def __init__(self, data: bytes):
        self.buffer = _Buffer(data)

    def makefile(self, _mode: str) -> _Buffer:
        return self.buffer


class _Response(http.client.HTTPResponse):
    """Use stdlib decoding, with strict final framing for a closed response."""

    def _safe_read(self, amount: int) -> bytes:
        if self.fp is None:
            raise FleetUnavailable("Docker response closed before framing completed")
        data = self.fp.read(amount)
        if len(data) != amount:
            raise http.client.IncompleteRead(data, amount - len(data))
        return data

    def _close_conn(self) -> None:
        stream = self.fp
        # CPython3.12 clears fp at frame completion. Typeshed omits that None
        # state; retain the exact native behavior, including isclosed().
        setattr(self, "fp", None)
        if stream is not None:
            stream.close()

    def _get_chunk_left(self) -> int | None:
        left = self.chunk_left
        if not left:
            if left is not None and self._safe_read(2) != b"\r\n":
                raise FleetUnavailable("invalid Docker chunk terminator")
            line = self.fp.readline(128)
            if re.fullmatch(rb"[0-9a-fA-F]{1,16}\r\n", line) is None:
                raise FleetUnavailable("invalid Docker chunk size")
            left = int(line.strip(), 16)
            if left > _BODY_BYTES:
                raise FleetUnavailable("Docker chunk exceeds body bound")
            if left == 0:
                # Docker does not need trailers here; require their terminating
                # empty line rather than accepting EOF as stdlib normally does.
                if self.fp.readline(3) != b"\r\n":
                    raise FleetUnavailable("invalid or incomplete Docker trailer")
                self._close_conn()
                left = None
            self.chunk_left = left
        return left


def _constant(_value: str) -> None:
    raise ValueError("nonfinite JSON number")


def _float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite JSON number")
    return result


def _json(body: bytes) -> Any:
    # Bound nesting before allocating the decoded object. A string's braces
    # are data, and escaped quotes/backslashes must not alter nesting.
    depth, quoted, escaped = 0, False, False
    for char in body:
        if quoted:
            if escaped:
                escaped = False
            elif char == 92:
                escaped = True
            elif char == 34:
                quoted = False
        elif char == 34:
            quoted = True
        elif char in (91, 123):
            depth += 1
            if depth > _JSON_DEPTH:
                raise FleetUnavailable("Docker JSON nesting exceeds bound")
        elif char in (93, 125):
            depth -= 1
    return json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=_constant, parse_float=_float)


def _decode(wire: bytes) -> Any:
    header, separator, _body = wire.partition(b"\r\n\r\n")
    if len(wire) > _WIRE_BYTES or not separator or len(header) > _HEADER_BYTES:
        raise FleetUnavailable("missing or oversized Docker HTTP headers")
    lines = header.split(b"\r\n")
    if re.fullmatch(rb"HTTP/1\.[01] 200 [\x20-\x7e]{0,256}", lines[0]) is None:
        raise FleetUnavailable("Docker HTTP response is not 200")
    headers: dict[bytes, bytes] = {}
    for line in lines[1:]:
        name, colon, value = line.partition(b":")
        if (not colon or re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name) is None
                or re.fullmatch(rb"[\x20-\x7e\t]*", value) is None
                or name.lower() in headers):
            raise FleetUnavailable("malformed or duplicate Docker HTTP header")
        headers[name.lower()] = value.strip().lower()
    if (headers.get(b"content-type") not in {b"application/json", b"application/json; charset=utf-8"}
            or b"content-encoding" in headers or b"trailer" in headers):
        raise FleetUnavailable("unsupported Docker HTTP content encoding/type")
    length = headers.get(b"content-length")
    transfer = headers.get(b"transfer-encoding")
    if transfer is not None:
        if transfer != b"chunked" or length is not None:
            raise FleetUnavailable("ambiguous Docker HTTP framing")
    elif (length is None or re.fullmatch(rb"0|[1-9][0-9]{0,8}", length) is None
          or int(length) > _BODY_BYTES):
        raise FleetUnavailable("invalid Docker HTTP content length")
    source = _WireSocket(wire)
    # HTTPResponse needs only makefile(); the adapter deliberately has no network.
    with _Response(cast(socket.socket, source)) as response:
        response.begin()
        body = response.read(_BODY_BYTES + 1)
        if (len(body) > _BODY_BYTES or not response.isclosed()
                or source.buffer.tell() != len(wire)
                or (length is not None and len(body) != int(length))):
            raise FleetUnavailable("incomplete or excessive Docker HTTP body")
    return _json(body)


def _read_json(connection: socket.socket, endpoint: str, deadline: float) -> Any:
    if endpoint not in _ENDPOINTS and re.fullmatch(r"containers/[0-9a-f]{64}/json", endpoint) is None:
        raise FleetUnavailable("unapproved Docker read endpoint")
    request = (f"GET /v{API_VERSION}/{endpoint} HTTP/1.1\r\nHost: localhost\r\n"
               "Accept: application/json\r\nConnection: close\r\n\r\n").encode("ascii")
    connection.settimeout(_remaining(deadline))
    connection.sendall(request)
    wire = bytearray()
    while len(wire) <= _WIRE_BYTES:
        connection.settimeout(_remaining(deadline))
        block = connection.recv(min(65536, _WIRE_BYTES + 1 - len(wire)))
        if not block:
            result = _decode(bytes(wire))
            _remaining(deadline)
            return result
        wire.extend(block)
    raise FleetUnavailable("Docker response exceeded wire bound")


def _version_number(value: Any) -> tuple[int, int]:
    if not isinstance(value, str) or re.fullmatch(r"[1-9][0-9]?\.[0-9]{1,3}", value) is None:
        raise FleetUnavailable("invalid Docker API version")
    major, minor = value.split(".")
    return int(major), int(minor)


def _api_sample(policy: DockerPolicy, values: list[Any]) -> tuple[ContainerObservation, ...]:
    version, info, image, containers = values
    if any(type(value) is not dict for value in (version, info, image)):
        raise FleetUnavailable("missing Docker identity object")
    if (version.get("Version") != policy.engine_version or version.get("Os") != "linux"
            or version.get("Arch") != "amd64"
            or not _version_number(version.get("MinAPIVersion")) <= (1, 52)
            <= _version_number(version.get("ApiVersion"))):
        raise FleetUnavailable("Docker version/platform does not match policy")
    if (info.get("ID") != policy.engine_id or info.get("ServerVersion") != policy.engine_version
            or info.get("DockerRootDir") != policy.data_root
            or info.get("OSType") != "linux" or info.get("Architecture") not in {"x86_64", "amd64"}
            or info.get("CgroupDriver") != "systemd" or info.get("CgroupVersion") != "2"
            or info.get("Driver") != "overlayfs"
            or info.get("DriverStatus") != [["driver-type", "io.containerd.snapshotter.v1"]]):
        raise FleetUnavailable("Docker engine/root/cgroup/backend does not match policy")
    descriptor = image.get("Descriptor")
    if (image.get("Id") != APPROVED_IMAGE or image.get("Os") != "linux"
            or image.get("Architecture") != "amd64" or type(descriptor) is not dict
            or descriptor.get("digest") != APPROVED_IMAGE
            or descriptor.get("mediaType") != "application/vnd.oci.image.manifest.v1+json"
            or type(descriptor.get("size")) is not int or not 0 < descriptor["size"] <= _BODY_BYTES):
        raise FleetUnavailable("approved Docker image identity is unavailable")
    if (type(containers) is not list or len(containers) > _CONTAINERS
            or type(info.get("Containers")) is not int or info["Containers"] != len(containers)):
        raise FleetUnavailable("incomplete or oversized all-state Docker census")
    result = []
    for item in containers:
        if (type(item) is not dict or not isinstance(item.get("Id"), str)
                or re.fullmatch(r"[0-9a-f]{64}", item["Id"]) is None
                or not isinstance(item.get("State"), str) or item["State"] not in _STATES
                or not isinstance(item.get("ImageID"), str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", item["ImageID"]) is None):
            raise FleetUnavailable("malformed all-state Docker container")
        result.append(ContainerObservation(item["Id"], item["State"], item["ImageID"]))
    if len({item.id for item in result}) != len(result):
        raise FleetUnavailable("duplicate all-state Docker container")
    return tuple(sorted(result))


def _daemon_digest(pid: int, expected: ExecutableIdentity) -> str:
    """Hash a held running daemon, without changing the smaller Worker bound."""
    fd = os.open(f"/proc/{pid}/exe", os.O_RDONLY | os.O_CLOEXEC)
    try:
        if (_executable(expected.path, os.fstat(fd)) != expected
                or not 0 < expected.size <= _DAEMON_EXECUTABLE_BYTES):
            raise FleetUnavailable("daemon executable changed or exceeded byte bound")
        digest, size = hashlib.sha256(), 0
        while size <= _DAEMON_EXECUTABLE_BYTES:
            block = os.read(fd, min(65536, _DAEMON_EXECUTABLE_BYTES + 1 - size))
            if not block:
                break
            size += len(block)
            digest.update(block)
        if size != expected.size or _executable(expected.path, os.fstat(fd)) != expected:
            raise FleetUnavailable("daemon executable changed during digest read")
        return digest.hexdigest()
    finally:
        os.close(fd)


class _DaemonIdentity:
    def __init__(self, policy: DockerPolicy):
        self.policy = policy
        self.probe = LinuxIdentityProbe()
        self.original: tuple[ProcessIdentity, ServiceIdentity, tuple[int, int]] | None = None
        self.peers: list[Peer] = []

    def check(self, peer: Peer, *, digest: bool = False) -> None:
        policy, probe = self.policy, self.probe
        if (peer.uid != 0 or peer.gid != 0 or probe.pidfd_pid(peer.pidfd) != peer.pid
                or probe.pidfd_alive(peer.pidfd) is not True or probe.boot_id() != policy.boot_id):
            raise FleetUnavailable("daemon peer is not the expected live root lifetime")
        process, service = probe.process(peer.pid), probe.service(policy.unit)
        if (process.pid != peer.pid or process.uids != (0, 0, 0, 0)
                or process.gids != (0, 0, 0, 0) or process.cgroup != policy.cgroup
                or process.executable.path != policy.executable
                or service.unit != policy.unit or service.load_state != "loaded"
                or service.active_state != "active" or service.main_pid != peer.pid
                or service.cgroup != policy.cgroup
                or re.fullmatch(r"[0-9a-f]{32}", service.invocation_id) is None
                or service.invocation_id == "0" * 32):
            raise FleetUnavailable("daemon peer does not match service/executable identity")
        current = (process, service, probe.pidfd_identity(peer.pidfd))
        if self.original is not None and current != self.original:
            raise FleetUnavailable("daemon lifetime or invocation changed")
        if self.original is None or digest:
            if _daemon_digest(peer.pid, process.executable) != policy.executable_sha256:
                raise FleetUnavailable("daemon executable digest changed")
        if probe.process(peer.pid) != process or probe.pidfd_alive(peer.pidfd) is not True:
            raise FleetUnavailable("daemon changed during identity observation")
        self.original = current

    def _check_retained(self, peers: tuple[Peer, ...]) -> None:
        """Share fresh daemon observations only within this retained-peer boundary."""
        original, policy, probe = self.original, self.policy, self.probe
        if type(self) is not _DaemonIdentity or original is None or not peers:
            raise FleetUnavailable("retained direct daemon identity is unavailable")
        process, service, descriptor = original
        def current() -> None:
            if (probe.boot_id() != policy.boot_id or probe.process(process.pid) != process
                    or probe.service(policy.unit) != service):
                raise FleetUnavailable("original daemon process or service changed")
        current()
        for boundary in range(2):
            for peer in peers:
                if (peer.uid != 0 or peer.gid != 0 or peer.pid != process.pid
                        or probe.pidfd_pid(peer.pidfd) != process.pid
                        or probe.pidfd_identity(peer.pidfd) != descriptor
                        or probe.pidfd_alive(peer.pidfd) is not True):
                    raise FleetUnavailable("retained daemon peer lifetime changed")
            if boundary == 0 and _daemon_digest(process.pid, process.executable) != policy.executable_sha256:
                raise FleetUnavailable("daemon executable digest changed")
        current()
        if (self.original is not original or self.policy is not policy or self.probe is not probe
                or tuple(self.peers) != peers):
            raise FleetUnavailable("original retained daemon observation context changed")


def _require_root() -> None:
    if sys.platform != "linux" or os.geteuid() != 0:
        raise FleetUnavailable("native daemon observation requires privileged Linux context")


class _DaemonSession:
    """Borrow a caller's stack so private checks retain the original API peers."""

    def __init__(self, policy: DockerPolicy, stack: ExitStack, deadline: float):
        _policy(policy)
        _require_root()
        self.policy, self.stack, self.deadline = policy, stack, deadline
        self.binding = _SocketBinding(policy, stack)
        self.identity = _DaemonIdentity(policy)
        self.samples: list[tuple[ContainerObservation, ...]] = []
        self.inspections: dict[str, int] = {}

    def _request(self, endpoint: str) -> Any:
        _remaining(self.deadline)
        self.binding.check()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(_remaining(self.deadline))
            connection.connect(self.policy.socket)
            peer = self.stack.enter_context(socket_peer(connection))
            self.identity.check(peer)
            self.identity.peers.append(peer)
            value = _read_json(connection, endpoint, self.deadline)
            self.identity.check(peer)
        self.binding.check()
        return value

    def inspect_container(self, ident: str) -> Any:
        """Read a previously censused full ID, retaining the original API peer."""
        if (type(ident) is not str or re.fullmatch(r"[0-9a-f]{64}", ident) is None
                or not self.samples or ident not in {item.id for item in self.samples[0]}
                or self.inspections.get(ident, 0) >= 2):
            raise FleetUnavailable("container inspection requires a bounded censused ID")
        # Failed reads consume their attempt; no retries or unseen names.
        self.inspections[ident] = self.inspections.get(ident, 0) + 1
        return self._request("containers/" + ident + "/json")

    def sample(self) -> None:
        if len(self.samples) >= 2:
            raise FleetUnavailable("Docker observation sample bound exceeded")
        values = [self._request(endpoint) for endpoint in _ENDPOINTS]
        self.samples.append(_api_sample(self.policy, values))

    def check(self) -> None:
        if not self.identity.peers:
            raise FleetUnavailable("Docker observation has no original peer")
        if type(self.identity) is _DaemonIdentity:
            self.identity._check_retained(tuple(self.identity.peers))
        else:
            for index, peer in enumerate(self.identity.peers):
                self.identity.check(peer, digest=index == len(self.identity.peers) - 1)
        self.binding.check()
        _remaining(self.deadline)

    def finish(self) -> DockerObservation:
        if len(self.samples) != 2 or self.samples[0] != self.samples[1]:
            raise FleetUnavailable("all-state Docker census changed or incomplete")
        self.check()
        assert self.identity.original is not None
        process, service, _pidfd_identity = self.identity.original
        return DockerObservation(self.policy.engine_id, self.policy.engine_version, process.pid,
                                 process.starttime, service.invocation_id, self.samples[0])


def observe_daemon(policy: DockerPolicy) -> DockerObservation:
    """Read two complete samples from one held root daemon lifetime.

    This is current executable/service/API identity, not protected launch
    history or host namespace authority. Full Readiness must compose those.
    Kernel/filesystem/systemd reads are bounded cooperatively, not hard real time.
    """
    deadline = time.monotonic() + _SECONDS
    try:
        with ExitStack() as stack:
            session = _DaemonSession(policy, stack, deadline)
            session.sample()
            session.sample()
            result = session.finish()
        _remaining(deadline)
        return result
    except (OSError, ValueError, TypeError, RecursionError, http.client.HTTPException) as exc:
        raise FleetUnavailable("Docker observation is unavailable or malformed") from exc


def require_empty_daemon(policy: DockerPolicy) -> None:
    """Fresh daemon/API prerequisite only; any container state is busy residue."""
    if observe_daemon(policy).containers:
        raise FleetBusy("daemon retains all-state container residue")
