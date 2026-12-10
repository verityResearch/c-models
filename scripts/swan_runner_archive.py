#!/usr/bin/env python3
"""Read-only inventory bound to the repository-approved runner archive.

This is not independent publisher authentication or runtime readiness. The
compressed snapshot is pinned before parsing, and no archive member is ever
extracted or executed. Ownership in a tar header is not installation authority.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import posixpath
import stat
import tarfile
import zlib

from swan_fleet_gate import FleetUnavailable


APPROVED_VERSION = "2.337.0"
APPROVED_SHA256 = "70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613"
MAX_COMPRESSED_BYTES = 256 * 1024 * 1024
MAX_ENTRIES = 16384
MAX_DEPTH = 32
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
MAX_EXPANDED_BYTES = 2304 * 1024 * 1024
MAX_HEADERS = 32768
MAX_EXTENSION_BYTES = 65536
MAX_TEMPLATE_BYTES = 65536
TEMPLATE_PATH = "bin/systemd.svc.sh.template"
_GNU_MAGIC = b"ustar  \0"
_LINKS = {
    f"externals/{version}/bin/{name}": target
    for version in ("node20", "node24")
    for name, target in (
        ("corepack", "../lib/node_modules/corepack/dist/corepack.js"),
        ("npm", "../lib/node_modules/npm/bin/npm-cli.js"),
        ("npx", "../lib/node_modules/npm/bin/npx-cli.js"),
    )
}


class ArchiveUnavailable(FleetUnavailable):
    """The approved snapshot cannot be safely authenticated or inventoried."""


@dataclass(frozen=True)
class ArchiveEntry:
    path: str
    kind: str
    mode: str
    size: int = 0
    sha256: str = ""
    target: str = ""


@dataclass(frozen=True)
class ApprovedArchiveInventory:
    version: str
    sha256: str
    root_mode: str
    entries: tuple[ArchiveEntry, ...]
    regular_bytes: int
    service_template: bytes


def _stamp(fd: int) -> tuple[int, ...]:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ArchiveUnavailable("archive must be a single-link regular file")
    if info.st_size > MAX_COMPRESSED_BYTES:
        raise ArchiveUnavailable("compressed input byte bound exceeded")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _open_archive(path: Path) -> int:
    """Reject lexical/symlink aliases; the snapshot pin, not owner, is authority.

    Hold only the current parent while descending. A later ancestor rename does
    not alter the held file or imply that an inventory authenticates a live path.
    """
    if (not isinstance(path, Path) or not path.is_absolute()
            or ".." in path.parts or len(path.parts) > MAX_DEPTH
            or str(path) == "/" or str(path).startswith("//") or "\\" in str(path)
            or len(str(path).encode()) > 4096
            or any(ord(char) < 32 or ord(char) == 127 for char in str(path))):
        raise ArchiveUnavailable("archive path must be canonical and absolute")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    parent = os.open("/", flags | os.O_DIRECTORY)
    try:
        for name in path.parts[1:-1]:
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        return os.open(path.name, flags, dir_fd=parent)
    finally:
        os.close(parent)


def _read_snapshot(fd: int) -> bytes:
    data = bytearray()
    while len(data) <= MAX_COMPRESSED_BYTES:
        chunk = os.read(fd, min(65536, MAX_COMPRESSED_BYTES + 1 - len(data)))
        if not chunk:
            return bytes(data)
        data.extend(chunk)
    raise ArchiveUnavailable("compressed input byte bound exceeded")


class _Expanded:
    """Bound all decompressed reads, including zero padding through gzip EOF."""

    def __init__(self, stream: gzip.GzipFile):
        self.stream = stream
        self.total = 0

    def read(self, size: int) -> bytes:
        data = self.stream.read(min(size, MAX_EXPANDED_BYTES + 1 - self.total))
        self.total += len(data)
        if self.total > MAX_EXPANDED_BYTES:
            raise ArchiveUnavailable("decompressed input byte bound exceeded")
        return data

    def exact(self, size: int) -> bytes:
        data = self.read(size)
        if len(data) != size:
            raise ArchiveUnavailable("truncated archive record or body")
        return data


def _field(data: bytes) -> str:
    text, separator, padding = data.partition(b"\0")
    if separator and any(padding):
        raise ArchiveUnavailable("nonzero header string padding")
    return text.decode("utf-8", "strict")


def _header(block: bytes) -> tuple[tarfile.TarInfo, str, str]:
    # Check raw syntax BEFORE TarInfo.frombuf: that routine strips directory
    # slashes, interprets V7 NUL types, and reconstructs USTAR prefix names.
    if block[156:157] not in {b"0", b"5", b"2", b"L"}:
        raise ArchiveUnavailable("unsupported raw archive header type")
    if block[257:265] != _GNU_MAGIC or any(block[345:512]):
        raise ArchiveUnavailable("unsupported archive header format or prefix")
    if any(byte not in b"01234567 \0" for byte in block[124:136]):
        raise ArchiveUnavailable("unsupported archive numeric size encoding")
    name, target = _field(block[:100]), _field(block[157:257])
    info = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
    if info.size < 0:
        raise ArchiveUnavailable("negative archive member size")
    return info, name, target


def _name(value: str, *, directory: bool) -> str:
    if value in {".", "./"}:
        if directory:
            return "."
        raise ArchiveUnavailable("archive root must be a directory")
    if value.startswith("./"):
        value = value[2:]
    if directory and value.endswith("/"):
        value = value[:-1]
    parts = PurePosixPath(value)
    if (not value or str(parts) != value or parts.is_absolute()
            or value in {".", "/"} or ".." in parts.parts or "\\" in value
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or len(parts.parts) > MAX_DEPTH or len(value.encode()) > 4096):
        raise ArchiveUnavailable("noncanonical or over-depth archive member name")
    return value


def _body(stream: _Expanded, size: int, *, capture: bool = False) -> tuple[str, bytes]:
    digest = hashlib.sha256()
    captured = bytearray()
    remaining = size
    while remaining:
        chunk = stream.exact(min(65536, remaining))
        digest.update(chunk)
        if capture:
            captured.extend(chunk)
        remaining -= len(chunk)
    if any(stream.exact(-size % 512)):
        raise ArchiveUnavailable("nonzero archive body padding")
    return digest.hexdigest(), bytes(captured)


def _parse_snapshot(snapshot: bytes) -> ApprovedArchiveInventory:
    entries: dict[str, ArchiveEntry] = {}
    root_mode = ""
    total_bytes = 0
    template: bytes | None = None
    pending_name: str | None = None
    headers = 0
    with gzip.GzipFile(fileobj=io.BytesIO(snapshot), mode="rb") as compressed:
        stream = _Expanded(compressed)
        while True:
            block = stream.exact(512)
            if not any(block):
                if pending_name is not None or any(stream.exact(512)):
                    raise ArchiveUnavailable("malformed two-block archive terminator")
                while True:
                    tail = stream.read(65536)
                    if not tail:
                        break
                    if any(tail):
                        raise ArchiveUnavailable("nonzero trailing decompressed archive data")
                if stream.total % 512:
                    raise ArchiveUnavailable("unaligned trailing archive padding")
                break
            headers += 1
            if headers > MAX_HEADERS:
                raise ArchiveUnavailable("raw archive header count exceeded")
            info, raw_name, target = _header(block)
            if info.type == b"L":
                if (pending_name is not None or raw_name != "././@LongLink"
                        or target or info.mode != 0o644
                        or not 1 <= info.size <= MAX_EXTENSION_BYTES):
                    raise ArchiveUnavailable("invalid or over-bound GNU name extension")
                _, body = _body(stream, info.size, capture=True)
                if body[-1:] != b"\0" or b"\0" in body[:-1]:
                    raise ArchiveUnavailable("malformed GNU long name payload")
                pending_name = body[:-1].decode("utf-8", "strict")
                continue
            if pending_name is not None:
                if raw_name.encode() != pending_name.encode()[:100]:
                    raise ArchiveUnavailable("GNU name extension/header mismatch")
                raw_name, pending_name = pending_name, None
            directory = info.type == b"5"
            name = _name(raw_name, directory=directory)
            if name in entries or (name == "." and root_mode):
                raise ArchiveUnavailable("duplicate normalized archive member")
            if len(entries) + bool(root_mode) >= MAX_ENTRIES:
                raise ArchiveUnavailable("archive member count exceeded")
            mode = f"{info.mode:04o}"
            if directory:
                if mode != "0755" or info.size != 0 or target:
                    raise ArchiveUnavailable("unsafe directory archive metadata")
                if name == ".":
                    root_mode = mode
                else:
                    entries[name] = ArchiveEntry(name, "directory", mode)
            elif info.type == b"2":
                if mode != "0777" or info.size != 0 or _LINKS.get(name) != target:
                    raise ArchiveUnavailable("unapproved archive leaf link")
                entries[name] = ArchiveEntry(name, "symlink", mode, target=target)
            else:
                if mode not in {"0644", "0744", "0755"} or target:
                    raise ArchiveUnavailable("unsafe regular archive metadata")
                if info.size > MAX_FILE_BYTES or total_bytes + info.size > MAX_TOTAL_BYTES:
                    raise ArchiveUnavailable("regular archive byte bound exceeded")
                capture = name == TEMPLATE_PATH
                if capture and info.size > MAX_TEMPLATE_BYTES:
                    raise ArchiveUnavailable("service template byte bound exceeded")
                digest, body = _body(stream, info.size, capture=capture)
                if capture:
                    template = body
                total_bytes += info.size
                entries[name] = ArchiveEntry(name, "file", mode, info.size, digest)
    if not root_mode or template is None:
        raise ArchiveUnavailable("archive root or service template is missing")
    for entry in entries.values():
        for parent in PurePosixPath(entry.path).parents:
            if str(parent) != "." and (str(parent) not in entries
                                       or entries[str(parent)].kind != "directory"):
                raise ArchiveUnavailable("missing or non-directory archive parent")
        if entry.kind == "symlink":
            target_name = posixpath.normpath(posixpath.join(posixpath.dirname(entry.path), entry.target))
            if target_name not in entries or entries[target_name].kind != "file":
                raise ArchiveUnavailable("archive leaf link target is not a regular member")
    return ApprovedArchiveInventory(APPROVED_VERSION, APPROVED_SHA256, root_mode,
                                    tuple(entries[name] for name in sorted(entries)),
                                    total_bytes, template)


_INVENTORY_CACHE: tuple[tuple[object, ...], ApprovedArchiveInventory] | None = None

def _inventory_key() -> tuple[object, ...]:
    """Bind one immutable parse result to this process and exact parser policy."""
    return (os.getpid(), APPROVED_SHA256, APPROVED_VERSION, _parse_snapshot,
            MAX_COMPRESSED_BYTES, MAX_ENTRIES, MAX_DEPTH, MAX_FILE_BYTES,
            MAX_TOTAL_BYTES, MAX_EXPANDED_BYTES, MAX_HEADERS, MAX_EXTENSION_BYTES,
            MAX_TEMPLATE_BYTES, TEMPLATE_PATH, _GNU_MAGIC, tuple(sorted(_LINKS.items())))


def read_approved_archive(path: Path) -> ApprovedArchiveInventory:
    """Hash an immutable snapshot against the fixed pin, then inspect its bytes.

    No root ownership or pathname freshness is inferred from a release digest.
    Copying temporarily holds mutable and immutable compressed buffers;
    allocator/interpreter overhead is additional, not an exact RSS guarantee.
    """
    global _INVENTORY_CACHE
    try:
        fd = _open_archive(path)
        try:
            initial = _stamp(fd)
            snapshot = _read_snapshot(fd)
            if _stamp(fd) != initial:
                raise ArchiveUnavailable("archive descriptor changed during snapshot")
            if hashlib.sha256(snapshot).hexdigest() != APPROVED_SHA256:
                raise ArchiveUnavailable("archive does not match the repository-approved pin")
            key = _inventory_key()
            cached = _INVENTORY_CACHE
            result = (cached[1] if cached is not None and cached[0] == key
                      else _parse_snapshot(snapshot))
            if _stamp(fd) != initial:
                raise ArchiveUnavailable("archive descriptor changed during inspection")
            _INVENTORY_CACHE = (key, result)
            return result
        finally:
            os.close(fd)
    except ArchiveUnavailable:
        raise
    except (OSError, EOFError, tarfile.HeaderError, UnicodeError, ValueError,
            OverflowError, zlib.error) as exc:
        # Do not echo arbitrary archive bodies, environment or credentials.
        raise ArchiveUnavailable("archive inspection unavailable or malformed") from exc
