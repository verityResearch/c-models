#!/usr/bin/env python3
"""Current private configuration/mount prerequisite; never full Readiness.

No configuration enrollment, privileged trial, gRPC request, lifecycle write
or public CLI. Protected launch, complete child/listener/container placement,
default-daemon/foreign-work and authenticated source/account gates remain open.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import errno
import hashlib
import http.client
import os
from pathlib import PurePosixPath
import re
import socket
import stat
import time
import tomllib
from typing import Any

from swan_fleet_account_census import Context, _kernel_read, _validate_proc
from swan_fleet_cgroups import _mount_id
from swan_fleet_coordinator import Peer, socket_peer
from swan_fleet_daemon_census import Census, RuntimeCensus
from swan_fleet_container_placement import (
    ContainerPlacement, PlacementGuard, PlacementPolicy, _policy as _placement_policy,
)
from swan_fleet_docker import (
    DockerObservation, DockerPolicy, _DaemonSession, _daemon_digest, _json,
    _metadata as _socket_metadata, _policy as _docker_policy, _remaining,
)
from swan_fleet_gate import FleetUnavailable
from swan_fleet_identity import ProcessIdentity
from swan_fleet_policy import _canonical
from swan_fleet_subtree import SubtreeGuard, _baseline as _subtree_baseline


_FILE_BYTES = 256 * 1024
_MOUNT_BYTES = 1024 * 1024
_OBSERVATION_SECONDS = 10.0  # D12: composed private observer, not general census.
_MOUNT_ROWS = 8192
_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


@dataclass(frozen=True)
class PrivatePolicy:
    """Explicit reviewed caller policy, never learned from observed state."""

    docker: DockerPolicy
    host_context: Context
    config: str
    config_sha256: str
    exec_root: str
    pidfile: str
    cgroup_parent: str
    labels: tuple[str, ...]
    containerd_executable: str
    containerd_sha256: str
    containerd_config_sha256: str
    cgroup_namespace: tuple[int, int]
    libnetwork_socket: str = ""


@dataclass(frozen=True)
class Mount:
    """One current kernel mount record, including propagation and both flag sets."""

    mount_id: int
    parent_id: int
    device: str
    root: str
    path: str
    options: tuple[str, ...]
    optional: tuple[str, ...]
    filesystem: str
    source: str
    super_options: tuple[str, ...]


@dataclass(frozen=True)
class PrivateObservation:
    """Frozen current observations; not launch, placement or host-idle authority."""

    docker: DockerObservation
    containerd: ProcessIdentity
    mount_namespace: tuple[int, int]
    mounts: tuple[Mount, Mount]
    config_sha256: str
    containerd_config_sha256: str
    runtime: Census
    placements: tuple[ContainerPlacement, ...]
    authority: str = field(default="private_config_mount_observation_not_readiness", init=False)


def _policy(policy: PrivatePolicy) -> None:
    if type(policy) is not PrivatePolicy:
        raise FleetUnavailable("explicit private daemon policy required")
    _docker_policy(policy.docker)
    _placement_policy(PlacementPolicy(policy.docker, policy.host_context,
                                      policy.cgroup_namespace, policy.cgroup_parent))
    for path in (policy.config, policy.exec_root, policy.pidfile,
                 policy.cgroup_parent, policy.containerd_executable):
        _canonical(path, absolute=True)
    for digest in (policy.config_sha256, policy.containerd_sha256,
                   policy.containerd_config_sha256):
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise FleetUnavailable("private daemon requires reviewed byte digests")
    context = policy.host_context
    if (type(context) is not tuple or len(context) != 3 or context[0] != policy.docker.boot_id
            or any(type(ns) is not tuple or len(ns) != 2
                   or any(type(value) is not int or value <= 0 for value in ns)
                   for ns in context[1:])):
        raise FleetUnavailable("reviewed host context is invalid")
    if (type(policy.labels) is not tuple or not 1 <= len(policy.labels) <= 8
            or any(not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.=-]{1,128}", value)
                   is None for value in policy.labels)
            or len(set(policy.labels)) != len(policy.labels)):
        raise FleetUnavailable("invalid explicit daemon labels")
    data, execution = PurePosixPath(policy.docker.data_root), PurePosixPath(policy.exec_root)
    if (data.is_relative_to(execution) or execution.is_relative_to(data)
            or any(str(path) in {"/", "/run", "/var", "/var/lib", "/var/lib/docker"}
                   or path.is_relative_to("/run/containerd")
                   or path.is_relative_to("/var/lib/containerd") for path in (data, execution))
            or str(PurePosixPath(policy.docker.cgroup).parent) != policy.cgroup_parent
            or not policy.cgroup_parent.endswith(".slice")):
        raise FleetUnavailable("private roots or cgroup parent are not isolated")
    paths = (policy.config, policy.pidfile, policy.docker.socket,
             policy.exec_root + "/containerd/containerd.toml")
    if (len(set(paths)) != len(paths)
            or any(len(os.fsencode(policy.exec_root + "/containerd/" + name)) > 107
                   for name in ("containerd.sock", "containerd-debug.sock", "containerd.sock.ttrpc"))):
        raise FleetUnavailable("ambiguous or oversized private path")
    _dockerd_listener_paths(policy)


def _dockerd_listener_paths(policy: PrivatePolicy) -> tuple[str, ...]:
    """Exact caller-pinned Moby internal pair; never discover or glob sockets."""
    selected = policy.libnetwork_socket
    if type(selected) is not str:
        raise FleetUnavailable("explicit internal listener pin must be a string")
    if not selected:
        return (policy.docker.socket,)
    expected = re.escape(policy.exec_root) + r"/libnetwork/[0-9a-f]{12}\.sock"
    if (policy.docker.engine_version != "29.1.3"
            or re.fullmatch(expected, selected) is None):
        raise FleetUnavailable("internal listener pin is outside the reviewed Moby profile")
    paths = (policy.docker.socket, policy.exec_root + "/metrics.sock", selected)
    if len(set(paths)) != 3 or any(len(os.fsencode(path)) > 107 for path in paths):
        raise FleetUnavailable("internal listener paths alias or exceed socket bounds")
    return paths


def _retain_dockerd_peers(paths: tuple[str, ...], session: _DaemonSession,
                          stack: ExitStack) -> tuple[Peer, ...]:
    """Connect without requests; preserve the already-authenticated daemon."""
    if session.identity.original is None:
        raise FleetUnavailable("internal listeners require an original API daemon")
    peers = []
    for path in paths:
        connection = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        connection.settimeout(_remaining(session.deadline))
        connection.connect(path)
        peer = stack.enter_context(socket_peer(connection))
        session.identity.check(peer)
        peers.append(peer)
    return tuple(peers)


def _profiles(policy: PrivatePolicy) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = policy.exec_root + "/containerd"
    daemon = {
        "hosts": ["unix://" + policy.docker.socket],
        # Preserve diagnostic bytes; production uses the reviewed role-primary
        # GID. Moby resolves names first, so actual socket GID checks still apply.
        "group": "root" if policy.docker.socket_gid == 0 else str(policy.docker.socket_gid),
        "data-root": policy.docker.data_root, "exec-root": policy.exec_root,
        "pidfile": policy.pidfile, "bridge": "none", "iptables": False,
        "ip6tables": False, "ip-forward": False, "ip-masq": False,
        "userland-proxy": False, "live-restore": False,
        "exec-opts": ["native.cgroupdriver=systemd"],
        "cgroup-parent": PurePosixPath(policy.cgroup_parent).name,
        "features": {"containerd-snapshotter": True, "cdi": False},
        "storage-driver": "overlayfs", "shutdown-timeout": 15, "labels": list(policy.labels),
    }
    child = {
        "version": 2, "root": policy.docker.data_root + "/containerd/daemon",
        "state": directory + "/daemon", "temp": "", "imports": [],
        "disabled_plugins": ["io.containerd.grpc.v1.cri"], "required_plugins": [],
        "oom_score": 0, "cgroup": {"path": ""},
        "debug": {"address": directory + "/containerd-debug.sock", "format": "text",
                  "gid": 0, "level": "", "uid": 0},
        "grpc": {"address": directory + "/containerd.sock", "gid": 0, "uid": 0,
                 "max_recv_message_size": 16777216, "max_send_message_size": 16777216,
                 "tcp_address": "", "tcp_tls_ca": "", "tcp_tls_cert": "",
                 "tcp_tls_common_name": "", "tcp_tls_key": ""},
        "metrics": {"address": "", "grpc_histogram": False}, "plugins": {},
        "proxy_plugins": {}, "stream_processors": {}, "timeouts": {},
        "ttrpc": {"address": "", "gid": 0, "uid": 0},
    }
    return daemon, child


def _same(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(left, right) for left, right in zip(actual, expected))
    return actual == expected


def _validate_configs(policy: PrivatePolicy, daemon: bytes, child: bytes) -> None:
    if any(not 0 < len(data) <= _FILE_BYTES or hashlib.sha256(data).hexdigest() != digest
           for data, digest in ((daemon, policy.config_sha256),
                                (child, policy.containerd_config_sha256))):
        raise FleetUnavailable("private configuration byte identity mismatch")
    expected_daemon, expected_child = _profiles(policy)
    if (not _same(_json(daemon), expected_daemon)
            or not _same(tomllib.loads(child.decode("utf-8")), expected_child)):
        raise FleetUnavailable("private configuration profile mismatch")


def _unescape(value: str) -> str:
    if re.search(r"\\(?!040|011|012|134)", value):
        raise FleetUnavailable("unknown mount path escape")
    return re.sub(r"\\(040|011|012|134)", lambda match: chr(int(match[1], 8)), value)


def _options(values: tuple[str, ...]) -> dict[str, str]:
    result = {}
    for option in values:
        key, _, value = option.partition("=")
        if not key or key in result:
            raise FleetUnavailable("ambiguous mount options")
        result[key] = value
    return result


def _mask(raw: bytes) -> tuple[Mount, Mount]:
    if not 0 < len(raw) <= _MOUNT_BYTES:
        raise FleetUnavailable("mountinfo byte bound exceeded")
    lines = raw.decode("utf-8", "surrogateescape").splitlines()
    if len(lines) > _MOUNT_ROWS:
        raise FleetUnavailable("mountinfo row bound exceeded")
    selected, seen = [], set()
    for line in lines:
        fields = line.split()
        if fields.count("-") != 1:
            raise FleetUnavailable("malformed mountinfo separator")
        separator = fields.index("-")
        if (separator < 6 or len(fields) != separator + 4
                or any(re.fullmatch(r"[1-9][0-9]{0,9}", value) is None for value in fields[:2])
                or re.fullmatch(r"[0-9]{1,10}:[0-9]{1,10}", fields[2]) is None):
            raise FleetUnavailable("malformed mountinfo fields")
        mount_id = int(fields[0])
        if mount_id in seen:
            raise FleetUnavailable("duplicate mount ID")
        seen.add(mount_id)
        root, path = _unescape(fields[3]), _unescape(fields[4])
        for value in (root, path):
            if value != "/":
                _canonical(value, absolute=True)
        if path == "/run/containerd" or path.startswith("/run/containerd/"):
            selected.append(Mount(mount_id, int(fields[1]), fields[2], root, path,
                tuple(fields[5].split(",")), tuple(fields[6:separator]), fields[separator + 1],
                _unescape(fields[separator + 2]), tuple(fields[-1].split(","))))
    by_path = {item.path: item for item in selected}
    if len(selected) != 2 or set(by_path) != {"/run/containerd", "/run/containerd/s"}:
        raise FleetUnavailable("mask needs exactly its bounded shim child")
    parent, shim = by_path["/run/containerd"], by_path["/run/containerd/s"]
    for item in (parent, shim):
        _options(item.options)
        _options(item.super_options)
        if item.root != "/" or item.filesystem != "tmpfs" or item.source != "tmpfs":
            raise FleetUnavailable("mask or shim is not an exact tmpfs root")
    if "ro" not in parent.options or "rw" in parent.options:
        raise FleetUnavailable("system containerd mask is writable")
    flags, options = set(shim.options), _options(shim.super_options)
    if (shim.parent_id != parent.mount_id or shim.device == parent.device
            or not {"rw", "nosuid", "nodev", "noexec"} <= flags
            or flags & {"ro", "suid", "dev", "exec"}
            or "rw" not in options or "ro" in options
            or any(options.get(key) != value for key, value in (
                ("size", "16384k"), ("nr_inodes", "4096"), ("mode", "700")))
            or options.get("uid", "0") != "0" or options.get("gid", "0") != "0"):
        raise FleetUnavailable("shim mount identity, flags or budget mismatch")
    return parent, shim


def _stamp(info: os.stat_result, kind: str) -> tuple[int, ...]:
    base = info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid
    return base if kind == "dir" else base + (
        info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata(fd: int, kind: str, gid: int = 0) -> tuple[int, ...]:
    original = _stamp(os.fstat(fd), kind)
    if kind in {"dir", "socket"}:
        _socket_metadata(fd, gid if kind == "socket" else None)
    else:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_gid != 0
                or stat.S_IMODE(info.st_mode) not in {0o600, 0o640, 0o644}
                or info.st_nlink != 1 or not 0 < info.st_size <= _FILE_BYTES):
            raise FleetUnavailable("private configuration file is unprotected or oversized")
        for name in ("system.posix_acl_access", "system.posix_acl_default"):
            try:
                os.getxattr(fd, name)
            except OSError as exc:
                if exc.errno == errno.ENODATA:
                    continue
                raise FleetUnavailable("configuration ACL visibility unavailable") from exc
            raise FleetUnavailable("configuration ACL is not permitted")
    if _stamp(os.fstat(fd), kind) != original:
        raise FleetUnavailable("private path metadata changed during validation")
    return original


class _ProtectedPath:
    """Retain no-follow ancestry in either host or held kernel process-root view."""

    def __init__(self, path: str, kind: str, stack: ExitStack, *,
                 root_fd: int | None = None, digest: str | None = None, gid: int = 0):
        _canonical(path, absolute=True)
        self.digest, self.kind = digest, kind
        fd = os.open("/", _FLAGS | os.O_DIRECTORY) if root_fd is None else os.dup(root_fd)
        stack.callback(os.close, fd)
        self.bindings: list[tuple[int, int | None, str, str, int, tuple[int, ...]]] = [
            (fd, None, "/", "dir", 0, _metadata(fd, "dir"))]
        parts = PurePosixPath(path).parts[1:]
        for index, name in enumerate(parts):
            item_kind = kind if index == len(parts) - 1 else "dir"
            flags = _FLAGS | os.O_DIRECTORY if item_kind == "dir" else _FLAGS
            if item_kind == "socket":
                flags = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW
            child = os.open(name, flags, dir_fd=fd)
            stack.callback(os.close, child)
            self.bindings.append((child, fd, name, item_kind, gid,
                                  _metadata(child, item_kind, gid)))
            fd = child
        self.fd, self.identity = fd, self.bindings[-1][-1]
        self.check()

    def check(self) -> None:
        for fd, parent, name, kind, gid, original in self.bindings:
            if _metadata(fd, kind, gid) != original or (parent is not None and _stamp(
                    os.stat(name, dir_fd=parent, follow_symlinks=False), kind) != original):
                raise FleetUnavailable("private path binding changed")
        if self.digest is not None:
            self.read()

    def read(self) -> bytes:
        if self.kind != "file":
            raise FleetUnavailable("configuration read requires a regular file")
        os.lseek(self.fd, 0, os.SEEK_SET)
        raw = _kernel_read(self.fd, _FILE_BYTES)
        if (_metadata(self.fd, "file") != self.identity
                or self.digest is not None and hashlib.sha256(raw).hexdigest() != self.digest):
            raise FleetUnavailable("configuration bytes changed")
        return raw


def _absent(parent: _ProtectedPath) -> None:
    parent.check()
    try:
        os.stat("containerd.sock", dir_fd=parent.fd, follow_symlinks=False)
    except FileNotFoundError:
        pass  # Only the final component can be absent; parent is held and checked.
    else:
        raise FleetUnavailable("system containerd socket exists in private view")
    parent.check()


def _fd_identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    return info.st_dev, info.st_ino


def _bind_mount(binding: _ProtectedPath, mount: Mount) -> None:
    binding.check()
    info = os.fstat(binding.fd)
    if (f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}" != mount.device
            or _mount_id(binding.fd) != mount.mount_id or info.st_uid != 0 or info.st_gid != 0
            or mount.path == "/run/containerd/s" and stat.S_IMODE(info.st_mode) != 0o700):
        raise FleetUnavailable("mask directory does not bind actual protected mount")


class _ProcessView:
    def __init__(self, pid: int, proc: int, stack: ExitStack, host: Context):
        self.pid, self.proc, self.mount = pid, proc, _mount_id(proc)
        self.fd = os.open(str(pid), _FLAGS | os.O_DIRECTORY, dir_fd=proc)
        stack.callback(os.close, self.fd)
        if _mount_id(self.fd) != self.mount:
            raise FleetUnavailable("process directory is overmounted")
        self.identity = _fd_identity(self.fd)
        self.namespaces = []
        for name in ("mnt", "pid"):
            # These are deliberate kernel namespace magic links on validated procfs.
            fd = os.open("ns/" + name, os.O_RDONLY | os.O_CLOEXEC, dir_fd=self.fd)
            stack.callback(os.close, fd)
            self.namespaces.append((name, fd, _fd_identity(fd)))
        self.namespace = self.namespaces[0][2]
        if self.namespace == host[1] or self.namespaces[1][2] != host[2]:
            raise FleetUnavailable("daemon does not have the required private/host namespaces")
        self.root = os.open("root", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC, dir_fd=self.fd)
        stack.callback(os.close, self.root)
        self.root_identity = _fd_identity(self.root)
        self.root_mount = _mount_id(self.root)
        self.check()

    def read(self, name: str, limit: int) -> bytes:
        fd = os.open(name, _FLAGS, dir_fd=self.fd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode) or _mount_id(fd) != self.mount:
                raise FleetUnavailable("process observation is overmounted or nonregular")
            return _kernel_read(fd, limit)
        finally:
            os.close(fd)

    def check(self) -> None:
        named = os.stat(str(self.pid), dir_fd=self.proc, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != self.identity or _fd_identity(self.fd) != self.identity:
            raise FleetUnavailable("original process directory changed")
        for name, fd, expected in self.namespaces:
            value = os.stat("ns/" + name, dir_fd=self.fd)
            if _fd_identity(fd) != expected or (value.st_dev, value.st_ino) != expected:
                raise FleetUnavailable("process namespace changed")
        root = os.open("root", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC, dir_fd=self.fd)
        try:
            if (any(_fd_identity(fd) != self.root_identity or _mount_id(fd) != self.root_mount
                    for fd in (self.root, root))):
                raise FleetUnavailable("process root changed")
        finally:
            os.close(root)


class _PrivateGuard:
    def __init__(self, policy: PrivatePolicy, session: _DaemonSession, stack: ExitStack):
        self.policy, self.session = policy, session
        self.proc = os.open("/proc", _FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, self.proc)
        if _validate_proc(self.proc) != policy.host_context:
            raise FleetUnavailable("private observer is not in reviewed host context")
        session.check()
        assert session.identity.original is not None
        self.parent = session.identity.original[0]
        self.child: ProcessIdentity | None = None
        self.child_pidfd: tuple[int, int] | None = None
        self.peers: list[Peer] = []
        directory = policy.exec_root + "/containerd"
        dockerd_paths = _dockerd_listener_paths(policy)
        self.paths: dict[str, _ProtectedPath] = {}
        for path, kind, digest, gid in (
            (policy.config, "file", policy.config_sha256, 0),
            (directory + "/containerd.toml", "file", policy.containerd_config_sha256, 0),
            (policy.docker.data_root + "/containerd/daemon", "dir", None, 0),
            (directory + "/daemon", "dir", None, 0),
            (policy.docker.socket, "socket", None, policy.docker.socket_gid),
            (directory + "/containerd.sock", "socket", None, 0),
            (directory + "/containerd-debug.sock", "socket", None, 0),
            (directory + "/containerd.sock.ttrpc", "socket", None, 0),
            *((path, "socket", None, 0) for path in dockerd_paths[1:]),
        ):
            _remaining(session.deadline)
            self.paths[path] = _ProtectedPath(path, kind, stack, digest=digest, gid=gid)
        self.dockerd_peers = _retain_dockerd_peers(dockerd_paths[1:], session, stack)
        for name in ("containerd.sock", "containerd-debug.sock", "containerd.sock.ttrpc"):
            path = directory + "/" + name
            self.paths[path].check()
            connection = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            connection.settimeout(_remaining(session.deadline))
            connection.connect(path)
            peer = stack.enter_context(socket_peer(connection))
            self._child_check(peer, digest=True)
            self.peers.append(peer)
            self.paths[path].check()
        assert self.child is not None
        self.views = [_ProcessView(pid, self.proc, stack, policy.host_context)
                      for pid in (self.parent.pid, self.child.pid)]
        if self.views[0].namespace != self.views[1].namespace:
            raise FleetUnavailable("dockerd and containerd mount namespaces differ")
        self.visible, self.masks = [], []
        for view in self.views:
            for path, host_path in self.paths.items():
                visible = _ProtectedPath(path, host_path.kind, stack, root_fd=view.root,
                                         digest=host_path.digest, gid=host_path.identity[4])
                if visible.identity != host_path.identity:
                    raise FleetUnavailable("host and daemon private objects differ")
                self.visible.append(visible)
            self.masks.append((_ProtectedPath("/run/containerd", "dir", stack, root_fd=view.root),
                               _ProtectedPath("/run/containerd/s", "dir", stack, root_fd=view.root)))
        self.original_mounts: tuple[Mount, Mount] | None = None
        self.runtime = RuntimeCensus((self.views[0], self.views[1]), (self.parent, self.child),
            (session.identity.peers[0].pidfd, self.peers[0].pidfd),
            (dockerd_paths, (directory + "/containerd.sock",
             directory + "/containerd-debug.sock", directory + "/containerd.sock.ttrpc")),
            stack, session.deadline)
        self.check()

    def _child_check(self, peer: Peer, *, digest: bool = False) -> None:
        probe, policy = self.session.identity.probe, self.policy
        if (peer.uid != 0 or peer.gid != 0 or probe.pidfd_pid(peer.pidfd) != peer.pid
                or probe.pidfd_alive(peer.pidfd) is not True):
            raise FleetUnavailable("containerd socket peer is not a live root lifetime")
        value = probe.process(peer.pid)
        pidfd = probe.pidfd_identity(peer.pidfd)
        if (value.pid != peer.pid or value.ppid != self.parent.pid
                or value.pid == self.parent.pid or value.uids != (0, 0, 0, 0)
                or value.gids != (0, 0, 0, 0) or value.cgroup != policy.docker.cgroup
                or value.executable.path != policy.containerd_executable
                or self.child is not None and (value != self.child or pidfd != self.child_pidfd)):
            raise FleetUnavailable("containerd is not the exact managed child")
        if digest and _daemon_digest(peer.pid, value.executable) != policy.containerd_sha256:
            raise FleetUnavailable("containerd executable digest changed")
        if probe.process(peer.pid) != value or probe.pidfd_alive(peer.pidfd) is not True:
            raise FleetUnavailable("containerd lifetime changed during observation")
        self.child, self.child_pidfd = value, pidfd

    def check(self) -> None:
        session, policy = self.session, self.policy
        session.check()
        if _validate_proc(self.proc) != policy.host_context:
            raise FleetUnavailable("host procfs context changed")
        for peer in self.dockerd_peers:
            session.identity.check(peer)
        # All endpoints must retain the same original child/executable. Hash
        # its bytes once at this boundary, after checking every peer; the later
        # loop still rechecks every retained lifetime. Never cache across checks.
        for index, peer in enumerate(self.peers):
            self._child_check(peer, digest=index == len(self.peers) - 1)
        for binding in [*self.paths.values(), *self.visible]:
            _remaining(session.deadline)
            binding.check()
        directory = policy.exec_root + "/containerd"
        _validate_configs(policy, self.paths[policy.config].read(),
                          self.paths[directory + "/containerd.toml"].read())
        expected_argv = ([policy.docker.executable, "--config-file=" + policy.config],
                         ["containerd", "--config", directory + "/containerd.toml"])
        observed = []
        for view, masks, argv in zip(self.views, self.masks, expected_argv):
            view.check()
            if view.read("cmdline", 65536) != b"\0".join(os.fsencode(arg) for arg in argv) + b"\0":
                raise FleetUnavailable("private command line does not corroborate configuration")
            raw = view.read("mountinfo", _MOUNT_BYTES)
            mounts = _mask(raw)
            for binding, mount in zip(masks, mounts):
                _bind_mount(binding, mount)
            _absent(masks[0])
            if view.read("mountinfo", _MOUNT_BYTES) != raw:
                raise FleetUnavailable("mount table changed during absence check")
            view.check()
            observed.append(mounts)
        if (observed[0] != observed[1]
                or any(left.identity != right.identity for left, right in zip(*self.masks))
                or self.original_mounts is not None and observed[0] != self.original_mounts):
            raise FleetUnavailable("private mounts changed or differ between process views")
        self.original_mounts = observed[0]
        self.runtime.check()
        for peer in self.dockerd_peers:
            session.identity.check(peer)
        for peer in self.peers:
            self._child_check(peer)
        session.check()


def observe_private_daemon(policy: PrivatePolicy, *,
                           role_baseline: tuple[ProcessIdentity, ...] = ()) -> PrivateObservation:
    """Read current protected private bytes/mounts within one held API lifetime.

    All reads share the D12 ten-second cooperative deadline. No hard real-time
    bound is claimed for blocked kernel/storage calls. Current snapshots do not
    authenticate launch history or continuously exclude mutation/foreign work.
    role_baseline contains only caller-authenticated original runner records,
    never PIDs learned from the current census or supplied by a runner request.
    """
    deadline = time.monotonic() + _OBSERVATION_SECONDS
    try:
        _policy(policy)
        _subtree_baseline(policy.cgroup_parent, role_baseline)
        with ExitStack() as stack:
            session = _DaemonSession(policy.docker, stack, deadline)
            session.sample()
            placement = PlacementGuard(PlacementPolicy(policy.docker, policy.host_context,
                policy.cgroup_namespace, policy.cgroup_parent), session, stack)
            guard = _PrivateGuard(policy, session, stack)
            assert guard.child is not None
            subtree = SubtreeGuard(policy.cgroup_parent, (guard.parent, guard.child, *role_baseline),
                expected_context=policy.host_context, cgroup_namespace=policy.cgroup_namespace,
                stack=stack, deadline=deadline)
            session.sample()
            docker = session.finish()
            guard.check()
            if subtree.finish() is not None:
                raise FleetUnavailable("subtree reconciliation returned an unexpected value")
            placements = placement.finish()
            guard.check()
            assert guard.child is not None and guard.original_mounts is not None
            result = PrivateObservation(docker, guard.child, guard.views[0].namespace,
                guard.original_mounts, policy.config_sha256, policy.containerd_config_sha256,
                guard.runtime.result(), placements)
        _remaining(deadline)
        return result
    except (OSError, ValueError, TypeError, RecursionError, http.client.HTTPException) as exc:
        raise FleetUnavailable("private daemon observation unavailable or malformed") from exc
