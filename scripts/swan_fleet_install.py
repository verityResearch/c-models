#!/usr/bin/env python3
"""First-install or compare a reviewed broker bundle; never execute or activate it.

The installer, OS/stdlib and independently delivered pins are trusted inputs.
This command is not native provisioning approval or a managed-update mechanism.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
import sys
import tarfile
import threading
import time
from typing import Any, Callable

ARCHIVE_ROOT = "usr/local/libexec/c-models-fleet-broker"
MANIFEST_MEMBER = "etc/c-models-fleet/bootstrap.json"
POLICY_PATH = "/etc/c-models-fleet/broker.json"
PYTHON_PREFIXES = {
    "system-usr-3.12": "/usr",
    "cmodels-opt-3.12": "/opt/cmodels-python-3.12",
    "cmodels-opt-3.12.14": "/opt/cmodels-python-3.12.14",
}
# This standalone installer must not import code from the candidate release.
# Tests compare this closed profile with the actual broker and release builder.
FILES = frozenset({
    "swan_fleet_broker.py", "swan_fleet_account_census.py", "swan_fleet_activated_docker.py",
    "swan_fleet_assembly.py", "swan_fleet_cgroups.py", "swan_fleet_config.py",
    "swan_fleet_container_placement.py", "swan_fleet_coordinator.py",
    "swan_fleet_daemon_census.py", "swan_fleet_default_daemon.py", "swan_fleet_docker.py",
    "swan_fleet_gate.py", "swan_fleet_host_activity.py", "swan_fleet_identity.py",
    "swan_fleet_label_api.py", "swan_fleet_labels.py", "swan_fleet_launch.py",
    "swan_fleet_operator.py", "swan_fleet_policy.py", "swan_fleet_private_daemon.py",
    "swan_fleet_resources.py", "swan_fleet_runtime.py", "swan_fleet_server.py",
    "swan_fleet_service.py", "swan_fleet_subtree.py", "swan_fleet_work.py",
    "swan_runner_archive.py", "swan_fleet_work_selection.py",
    "build_english_judge_conversion_review_source_closure.py",
})
MAX_ARCHIVE_BYTES = 5 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 16384
MAX_POLICY_BYTES = 512 * 1024
MAX_PYTHON_BYTES = 128 * 1024 * 1024
INSTALL_SECONDS = 60.0
_MESSAGE = "broker delivery unavailable; preserve and inspect any output"
_SHA = re.compile(r"[0-9a-f]{64}")
_OID = re.compile(r"[0-9a-f]{40}")


class InstallUnavailable(ValueError):
    """No success claim; partial or uncertain outputs must be preserved."""


@dataclass(frozen=True)
class Delivery:
    """Pinned immutable delivery bytes, not source/policy safety approval."""

    source_commit: str
    archive_sha256: str
    python_profile: str
    python_sha256: str
    policy_sha256: str
    manifest: bytes
    sources: tuple[tuple[str, bytes], ...]


def _sha(value: Any) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result: raise ValueError("duplicate manifest key")
        result[key] = value
    return result


def _archive(payload: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, raw in sorted(payload.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o600 if name == MANIFEST_MEMBER else 0o644
            archive.addfile(info, io.BytesIO(raw))
    return stream.getvalue()


def inspect_release(raw: bytes, *, expected_sha256: str, source_commit: str) -> Delivery:
    """Validate pinned canonical archive bytes without extracting or executing code."""
    try:
        if (type(raw) is not bytes or not 0 < len(raw) <= MAX_ARCHIVE_BYTES
                or not _sha(expected_sha256) or hashlib.sha256(raw).hexdigest() != expected_sha256
                or type(source_commit) is not str or _OID.fullmatch(source_commit) is None):
            raise ValueError("independent archive/source pins required")
        expected = {ARCHIVE_ROOT + "/" + name for name in FILES} | {MANIFEST_MEMBER}
        payload: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            for member in archive:
                maximum = MAX_MANIFEST_BYTES if member.name == MANIFEST_MEMBER else MAX_FILE_BYTES
                if (member.name not in expected or member.name in payload or member.type != tarfile.REGTYPE
                        or member.linkname or member.pax_headers or not 0 < member.size <= maximum):
                    raise ValueError("unexpected archive member")
                stream = archive.extractfile(member)  # Bytes only; no filesystem extraction.
                if stream is None: raise ValueError("member bytes unavailable")
                with stream:
                    data = stream.read(maximum + 1)
                if len(data) != member.size: raise ValueError("member size mismatch")
                payload[member.name] = data
        if set(payload) != expected or _archive(payload) != raw:
            raise ValueError("noncanonical archive or trailing payload")
        manifest_raw = payload[MANIFEST_MEMBER]
        value = json.loads(manifest_raw, object_pairs_hook=_unique)
        if (type(value) is not dict or set(value) != {"schema_version", "source_commit", "policy_sha256",
                "python_sha256", "python_profile", "files"} or type(value["schema_version"]) is not int
                or value["schema_version"] != 2 or value["source_commit"] != source_commit
                or not _sha(value["policy_sha256"]) or not _sha(value["python_sha256"])
                or type(value["python_profile"]) is not str or value["python_profile"] not in PYTHON_PREFIXES
                or type(value["files"]) is not dict or set(value["files"]) != FILES
                or (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode() != manifest_raw):
            raise ValueError("invalid bootstrap manifest")
        sources = tuple((name, payload[ARCHIVE_ROOT + "/" + name]) for name in sorted(FILES))
        if sum(len(data) for _, data in sources) > MAX_SOURCE_BYTES:
            raise ValueError("source byte budget exceeded")
        for name, data in sources:
            if not _sha(value["files"][name]) or hashlib.sha256(data).hexdigest() != value["files"][name]:
                raise ValueError("source digest mismatch")
            ast.parse(data)  # Syntax only; reviewed bytes are never imported.
        return Delivery(source_commit, expected_sha256, value["python_profile"],
            value["python_sha256"], value["policy_sha256"], manifest_raw, sources)
    except Exception:
        raise InstallUnavailable(_MESSAGE) from None


def _layout(profile: str) -> tuple[str, str, tuple[str, ...]]:
    prefix = PYTHON_PREFIXES[profile]
    return (prefix + "/bin/python3.12", prefix,
        (prefix + "/lib/python312.zip", prefix + "/lib/python3.12", prefix + "/lib/python3.12/lib-dynload"))


def _runtime(profile: str | None) -> None:
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 12)
            or os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
            or not sys.flags.isolated or not sys.flags.no_site or not sys.flags.dont_write_bytecode
            or sys.dont_write_bytecode is not True or sys.prefix != sys.base_prefix
            or threading.current_thread() is not threading.main_thread()):
        raise ValueError("isolated root host runtime required")
    layouts = tuple(_layout(name) for name in PYTHON_PREFIXES) if profile is None else (_layout(profile),)
    if (sys.executable, sys.prefix, tuple(sys.path)) not in layouts:
        raise ValueError("runtime profile differs")
    for kind in ("mnt", "net", "pid"):
        a, b = os.stat("/proc/thread-self/ns/" + kind), os.stat("/proc/1/ns/" + kind)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino): raise ValueError("host namespace differs")


def _root_owned(info: os.stat_result) -> bool:
    return info.st_uid == info.st_gid == 0


def _metadata(fd: int, kind: str) -> tuple[int, ...]:
    info = os.fstat(fd)
    directory = kind == "directory"
    modes = {0o700, 0o750, 0o755} if kind in {"directory", "executable"} else {0o600, 0o640, 0o644}
    if (not _root_owned(info) or stat.S_IMODE(info.st_mode) not in modes
            or (not stat.S_ISDIR(info.st_mode) if directory else not stat.S_ISREG(info.st_mode))
            or (not directory and info.st_nlink != 1)
            or any(name in {"system.posix_acl_access", "system.posix_acl_default"} for name in os.listxattr(fd))
            or os.get_inheritable(fd)):
        raise ValueError("unprotected file metadata")
    base = (info.st_dev, info.st_ino, info.st_uid, info.st_gid, info.st_mode)
    # Directory timestamps change during our own publication. Custody still binds
    # their inode/path/mode/owner/ACL; source inventory is checked separately.
    return base if directory else base + (info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _current_interpreter(fd: int) -> None:
    current, held = os.stat("/proc/thread-self/exe"), os.fstat(fd)
    if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
        raise ValueError("selected interpreter is not the running ELF")


def _candidate(path: Path, maximum: int) -> bytes:
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("direct absolute input required")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= maximum:
            raise ValueError("invalid bounded input")
        pieces, size = [], 0
        while True:
            block = os.read(fd, min(1024 * 1024, maximum + 1 - size))
            if not block: break
            pieces.append(block)
            size += len(block)
            if size > maximum: raise ValueError("input grew beyond bound")
        after = os.fstat(fd)
        named = os.stat(path, follow_symlinks=False)
        def stamp(info: os.stat_result) -> tuple[int, ...]:
            return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns)
        if stamp(before) != stamp(after) or stamp(after) != stamp(named) or size != before.st_size:
            raise ValueError("input changed")
        return b"".join(pieces)
    finally:
        os.close(fd)


def _root_handle() -> tuple[int, str]:
    return os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW), "/"


@dataclass(frozen=True)
class _Node:
    fd: int
    parent: int | None
    name: str
    kind: str
    stamp: tuple[int, ...]


class _Tree:
    def __init__(self, budget: Callable[[], None]):
        self.budget = budget
        self.nodes: dict[str, _Node] = {}
        fd, self.root_path = _root_handle()
        try:
            self.nodes["/"] = _Node(fd, None, self.root_path, "directory", _metadata(fd, "directory"))
        except BaseException:
            os.close(fd)
            raise

    def close(self) -> None:
        errors = []
        for node in reversed(tuple(self.nodes.values())):
            try: os.close(node.fd)
            except OSError as exc: errors.append(exc)
        self.nodes.clear()
        if errors: raise errors[0]

    def check(self) -> None:
        self.budget()
        for node in self.nodes.values():
            named = os.stat(node.name, dir_fd=node.parent, follow_symlinks=False)
            if ((named.st_dev, named.st_ino) != node.stamp[:2]
                    or _metadata(node.fd, node.kind) != node.stamp):
                raise ValueError("retained path or metadata changed")
        self.budget()

    def directory(self, path: str) -> int:
        if path in self.nodes:
            node = self.nodes[path]
            if node.kind != "directory": raise ValueError("directory required")
            return node.fd
        parent = self.directory(str(PurePosixPath(path).parent))
        return self._open(path, parent, "directory")

    def _open(self, path: str, parent: int, kind: str) -> int:
        name = PurePosixPath(path).name
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
        if kind == "directory": flags |= os.O_DIRECTORY
        fd = os.open(name, flags, dir_fd=parent)
        try:
            node = _Node(fd, parent, name, kind, _metadata(fd, kind))
            self.nodes[path] = node
            return fd
        except BaseException:
            os.close(fd)
            raise

    def exists(self, path: str) -> bool:
        parent = self.directory(str(PurePosixPath(path).parent))
        try: os.stat(PurePosixPath(path).name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError: return False
        return True

    def absent(self, path: str) -> None:
        if self.exists(path): raise ValueError("existing target is not an installation candidate")

    def mkdir(self, path: str, mode: int) -> None:
        self.check()
        parent = self.directory(str(PurePosixPath(path).parent))
        os.mkdir(PurePosixPath(path).name, 0o700, dir_fd=parent)
        fd = self._open(path, parent, "directory")
        os.fchmod(fd, mode)  # Only this newly created directory, never an existing target.
        node = self.nodes[path]
        self.nodes[path] = _Node(fd, parent, node.name, "directory", _metadata(fd, "directory"))
        os.fsync(fd)
        os.fsync(parent)
        self.check()

    def executable(self, path: str) -> int:
        parent = self.directory(str(PurePosixPath(path).parent))
        return self._open(path, parent, "executable")

    def compare(self, path: str, raw: bytes, mode: int) -> None:
        self.check()
        parent = self.directory(str(PurePosixPath(path).parent))
        if path in self.nodes:
            node = self.nodes[path]
            if node.kind != "file":
                raise ValueError("comparison requires a retained file")
            fd = node.fd
        else:
            fd = self._open(path, parent, "file")
        os.lseek(fd, 0, os.SEEK_SET)
        info = os.fstat(fd)
        if info.st_size != len(raw) or stat.S_IMODE(info.st_mode) != mode:
            raise ValueError("installed file size or mode differs")
        position = 0
        while position < len(raw):
            self.budget()
            block = os.read(fd, min(1024 * 1024, len(raw) - position))
            if not block or block != raw[position:position + len(block)]:
                raise ValueError("installed file bytes differ")
            position += len(block)
        if os.read(fd, 1): raise ValueError("installed file grew")
        self.check()

    def publish(self, path: str, raw: bytes, mode: int) -> None:
        self.check()
        self.absent(path)
        parent = self.directory(str(PurePosixPath(path).parent))
        temporary = ".fleet-install-" + secrets.token_hex(12) + ".tmp"
        fd = os.open(temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600, dir_fd=parent)
        owned = False
        try:
            position = 0
            while position < len(raw):
                self.budget()
                wrote = os.write(fd, raw[position:])
                if wrote <= 0: raise ValueError("incomplete write")
                position += wrote
            os.fchmod(fd, mode)
            os.fsync(fd)
            stamp = _metadata(fd, "file")
            if os.fstat(fd).st_size != len(raw):
                raise ValueError("written size differs")
            os.lseek(fd, 0, os.SEEK_SET)
            position = 0
            while position < len(raw):
                self.budget()
                block = os.read(fd, min(1024 * 1024, len(raw) - position))
                if not block or block != raw[position:position + len(block)]:
                    raise ValueError("written bytes differ")
                position += len(block)
            if os.read(fd, 1) or _metadata(fd, "file") != stamp:
                raise ValueError("written inode changed during readback")
            self.check()
            temporary_info = os.stat(temporary, dir_fd=parent, follow_symlinks=False)
            if (temporary_info.st_dev, temporary_info.st_ino) != stamp[:2]:
                raise ValueError("temporary inode displaced")
            name = PurePosixPath(path).name
            os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            for entry in (temporary, name):
                info = os.stat(entry, dir_fd=parent, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != stamp[:2]: raise ValueError("publication displaced")
            os.unlink(temporary, dir_fd=parent)  # Only our proven temporary hard link.
            self.nodes[path] = _Node(fd, parent, name, "file", _metadata(fd, "file"))
            owned = True
            os.fsync(parent)
            self.check()
        finally:
            # A failure leaves partial/temp/final files for explicit inspection.
            if not owned: os.close(fd)

    def inventory(self) -> None:
        fd = self.directory("/" + ARCHIVE_ROOT)
        if set(os.listdir(fd)) != FILES: raise ValueError("source inventory differs")
        self.check()


def _operate(archive: Path, policy: Path, expected: str, source: str, *,
        verify_only: bool) -> dict[str, Any]:
    _runtime(None)
    deadline = time.monotonic() + INSTALL_SECONDS
    delivery = inspect_release(_candidate(archive, MAX_ARCHIVE_BYTES),
        expected_sha256=expected, source_commit=source)
    raw_policy = _candidate(policy, MAX_POLICY_BYTES)
    if hashlib.sha256(raw_policy).hexdigest() != delivery.policy_sha256:
        raise ValueError("policy differs from independent release pin")
    def budget() -> None:
        if time.monotonic() >= deadline: raise ValueError("installation budget exhausted")
        _runtime(delivery.python_profile)
    budget()
    tree = _Tree(budget)
    try:
        tree.directory("/usr/local/libexec")
        tree.directory("/etc")
        if verify_only:
            tree.directory("/" + ARCHIVE_ROOT)
            tree.directory("/etc/c-models-fleet")
            config_exists = True
        else:
            tree.absent("/" + ARCHIVE_ROOT)
            config_exists = tree.exists("/etc/c-models-fleet")
            if config_exists:
                tree.directory("/etc/c-models-fleet")
                tree.absent(POLICY_PATH)
                tree.absent("/" + MANIFEST_MEMBER)
        binary = tree.executable(_layout(delivery.python_profile)[0])
        _current_interpreter(binary)
        size = os.fstat(binary).st_size
        if not 0 < size <= MAX_PYTHON_BYTES or os.read(binary, 4) != b"\x7fELF":
            raise ValueError("bounded interpreter ELF required")
        os.lseek(binary, 0, os.SEEK_SET)
        hasher, read = hashlib.sha256(), 0
        while True:
            budget()
            block = os.read(binary, min(1024 * 1024, MAX_PYTHON_BYTES + 1 - read))
            if not block: break
            hasher.update(block)
            read += len(block)
            if read > MAX_PYTHON_BYTES: raise ValueError("interpreter grew beyond bound")
        if read != size or hasher.hexdigest() != delivery.python_sha256:
            raise ValueError("interpreter differs from independent release pin")
        tree.check()
        if verify_only:
            tree.inventory()
            for name, raw in delivery.sources:
                tree.compare("/" + ARCHIVE_ROOT + "/" + name, raw, 0o644)
            tree.compare(POLICY_PATH, raw_policy, 0o600)
            tree.compare("/" + MANIFEST_MEMBER, delivery.manifest, 0o600)
        else:
            tree.mkdir("/" + ARCHIVE_ROOT, 0o755)
            if not config_exists: tree.mkdir("/etc/c-models-fleet", 0o700)
            for name, raw in delivery.sources:
                tree.publish("/" + ARCHIVE_ROOT + "/" + name, raw, 0o644)
            tree.inventory()
            tree.publish(POLICY_PATH, raw_policy, 0o600)
            tree.inventory()
            tree.publish("/" + MANIFEST_MEMBER, delivery.manifest, 0o600)
        tree.inventory()
        _current_interpreter(binary)
        tree.check()
        result = {"source_commit": delivery.source_commit, "archive_sha256": delivery.archive_sha256,
            "python_profile": delivery.python_profile, "source_files": len(delivery.sources),
            "files_installed": not verify_only, "services_started": False, "production_authority": False}
        if verify_only:
            result.update(installed_files_match=True, policy_sha256=delivery.policy_sha256,
                python_sha256=delivery.python_sha256)
        return result
    finally:
        tree.close()


def install_release(archive: Path, policy: Path, *, expected_archive_sha256: str,
        source_commit: str) -> dict[str, Any]:
    """First delivery only; require scoped authorization before native invocation."""
    try:
        return _operate(archive, policy, expected_archive_sha256, source_commit, verify_only=False)
    except Exception:
        raise InstallUnavailable(_MESSAGE) from None


def verify_installation(archive: Path, policy: Path, *, expected_archive_sha256: str,
        source_commit: str) -> dict[str, Any]:
    """Compare existing files to independent pins, without repair or activation.

    A sampled match is not update serialization or native deployment approval.
    """
    try:
        return _operate(archive, policy, expected_archive_sha256, source_commit, verify_only=True)
    except Exception:
        raise InstallUnavailable(_MESSAGE) from None


def commissioning_prefix(old: tuple[tuple[int, int], ...],
        new: tuple[tuple[int, int], ...],
        current: tuple[tuple[tuple[int, int], tuple[int, int]], ...]) -> int:
    """Recognize exact journaled source/policy/manifest exchanges, without writes.

    Each current pair is (installed, staged). Return the completed prefix size.
    Caller must authenticate the journal, bytes, paths, exclusion and ownership.
    """
    def identity(value: object) -> bool:
        return (type(value) is tuple and len(value) == 2
                and type(value[0]) is int and value[0] >= 0
                and type(value[1]) is int and value[1] > 0)
    if (type(old) is not tuple or type(new) is not tuple or len(old) != 3 or len(new) != 3
            or not all(identity(value) for value in (*old, *new))
            or len(set((*old, *new))) != 6
            or type(current) is not tuple or len(current) != 3
            or any(type(pair) is not tuple or len(pair) != 2
                   or not all(identity(value) for value in pair) for pair in current)):
        raise InstallUnavailable("invalid commissioning journal identities")
    state = []
    for before, after, pair in zip(old, new, current, strict=True):
        if pair == (before, after): state.append(0)
        elif pair == (after, before): state.append(1)
        else: raise InstallUnavailable("commissioning inode outside journal")
    if state not in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]):
        raise InstallUnavailable("commissioning publication is not manifest-last")
    return sum(state)


def validate_maintenance_pins(value: object) -> None:
    """Validate explicit post-maintenance pins, without discovering host values."""
    fields = {"old_boot_id", "new_boot_id", "private_libnetwork_socket",
        "nvidia_smi_sha256", "driver_version", "memory_bytes", "listener_policy_sha256"}
    uuid = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    if (type(value) is not dict or set(value) != fields
            or any(type(value[key]) is not str or re.fullmatch(uuid, value[key]) is None
                for key in ("old_boot_id", "new_boot_id"))
            or value["old_boot_id"] == value["new_boot_id"]
            or type(value["private_libnetwork_socket"]) is not str
            or re.fullmatch(r"/run/cmf-family/exec/libnetwork/[0-9a-f]{12}[.]sock",
                value["private_libnetwork_socket"]) is None
            or not _sha(value["nvidia_smi_sha256"])
            or not _sha(value["listener_policy_sha256"])
            or type(value["driver_version"]) is not str
            or re.fullmatch(r"[0-9]{1,4}(?:[.][0-9]{1,4}){1,3}", value["driver_version"]) is None
            or type(value["memory_bytes"]) is not int
            or not 0 < value["memory_bytes"] < 2**63):
        raise InstallUnavailable("invalid maintenance renewal pins")


def _renew_maintenance_pins(original: dict[str, Any], pins: dict[str, Any]) -> None:
    """Construct only the declared delta; full native readiness still follows."""
    validate_maintenance_pins(pins)
    private = original["private_daemons"]
    listeners = original["listener_pins"]
    if (type(private) is not list or len(private) != 1 or private[0][0] != "family"
            or type(listeners) is not list or len(listeners) != 1
            or listeners[0][0] != "family"
            or listeners[0][1]["path"] != "/etc/c-models-fleet/maple-launch-v2.json"):
        raise ValueError("maintenance renewal requires the fixed Maple family")
    daemon = private[0][1]
    default = original["default"]["policy"]
    contexts = [original["resources"]["context"], daemon["host_context"],
        original["work"]["host_context"], original["foreign"]["host_context"],
        default["host_context"]]
    if (any(type(context) is not list or not context or context[0] != pins["old_boot_id"]
            for context in contexts)
            or any(policy["boot_id"] != pins["old_boot_id"]
                for policy in (daemon["docker"], default["docker"]))):
        raise ValueError("maintenance old boot identity differs")
    for context in contexts:
        context[0] = pins["new_boot_id"]
    for policy in (daemon["docker"], default["docker"]):
        policy["boot_id"] = pins["new_boot_id"]
    daemon["libnetwork_socket"] = pins["private_libnetwork_socket"]
    for key in ("nvidia_smi_sha256", "driver_version"):
        original["foreign"][key] = pins[key]
    original["resources"]["memory_bytes"] = pins["memory_bytes"]
    listeners[0][1]["sha256"] = pins["listener_policy_sha256"]


def validate_commissioning_delta(old_raw: bytes, new_raw: bytes, *,
        old_sha256: str, new_sha256: str, source_commit: str,
        libnetwork_socket: str, maintenance_pins: dict[str, Any] | None = None) -> None:
    """Check only the pinned commissioning delta; not policy validity or authority.

    A separate complete decoder and native custody checks remain mandatory.
    This performs no filesystem, provider, gate, service or publication action.
    """
    if (any(type(raw) is not bytes or not 0 < len(raw) <= MAX_POLICY_BYTES
            for raw in (old_raw, new_raw))
            or any(not _sha(pin) for pin in (old_sha256, new_sha256))
            or type(source_commit) is not str or _OID.fullmatch(source_commit) is None
            or type(libnetwork_socket) is not str
            or re.fullmatch(r"/var/run/docker/libnetwork/[0-9a-f]{12}\.sock", libnetwork_socket) is None):
        raise InstallUnavailable("invalid commissioning delta inputs")
    if (hashlib.sha256(old_raw).hexdigest() != old_sha256
            or hashlib.sha256(new_raw).hexdigest() != new_sha256):
        raise InstallUnavailable("commissioning policy pin mismatch")
    try:
        def reject(value: str) -> Any:
            raise ValueError("noninteger policy number")
        old = json.loads(old_raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=reject, parse_constant=reject)
        new = json.loads(new_raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=reject, parse_constant=reject)
        if (type(old) is not dict or set(old) != {"schema_version", "assembly"}
                or type(old["schema_version"]) is not int or old["schema_version"] != 1
                or type(old["assembly"]) is not dict):
            raise ValueError("invalid commissioning envelope")
        original = old["assembly"]
        if (original["labels"]["host"] != "maple"
                or len(original["labels"]["runners"]) != 1
                or original["labels"]["runners"][0]["kind"] != "staged"
                or original["labels"]["runners"][0]["name"] != "maple-family"
                or original["labels"]["runners"][0]["role"] != "family"
                or original["labels"]["runners"][0]["runner_id"] != 36
                or original["default"]["kind"] != "activated"
                or "libnetwork_socket" in original["default"]["policy"]):
            raise ValueError("not the declared staged Maple migration")
        if maintenance_pins is not None:
            _renew_maintenance_pins(original, maintenance_pins)
        original["default"]["policy"]["libnetwork_socket"] = libnetwork_socket
        original["work"]["selection"]["source_commit"] = source_commit
        original["work"]["selection"]["mainline_commit"] = source_commit
        if (json.dumps(old, sort_keys=True, separators=(",", ":"))
                != json.dumps(new, sort_keys=True, separators=(",", ":"))):
            raise ValueError("policy changed outside commissioning allowlist")
    except (ValueError, TypeError, KeyError, IndexError, UnicodeError, RecursionError):
        raise InstallUnavailable("commissioning policy delta refused") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--verify-only", action="store_true",
        help="compare existing installed files; never write, repair or activate")
    args = parser.parse_args()
    try:
        operation = verify_installation if args.verify_only else install_release
        result = operation(args.archive, args.policy, expected_archive_sha256=args.archive_sha256,
            source_commit=args.source_commit)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception:
        print("c-models: " + _MESSAGE, file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
