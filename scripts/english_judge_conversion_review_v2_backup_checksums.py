"""Strict synthetic subset of existing .sha256 output, not backup authority."""

import re
import hashlib
import os
import stat

from validate_english_judge_conversion_review import _identity, _open_direct_parent


def parse_backup_checksums(data: bytes) -> tuple[tuple[str, str], ...]:
    """Return relative-name/digest assertions only; no file I/O or durability.

    This diagnostic grammar is not a pinned review-policy content schema.
    Caller must independently verify exact inventory, bytes and off-host storage.
    """
    if type(data) is not bytes or not 0 < len(data) <= 1024 * 1024:
        raise ValueError("checksum inventory bytes must be bounded")
    if not data.endswith(b"\n"):
        raise ValueError("checksum inventory lacks terminal newline")
    lines = data[:-1].split(b"\n")
    if len(lines) > 4096:
        raise ValueError("checksum inventory entry limit")
    entries = []
    previous = ""
    for line in lines:
        match = re.fullmatch(rb"([0-9a-f]{64})  ([A-Za-z0-9_./-]{1,4096})", line)
        if match is None:
            raise ValueError("checksum line differs from synthetic grammar")
        digest, name = (part.decode("ascii") for part in match.groups())
        if any(part in {"", ".", ".."} for part in name.split("/")) or name <= previous:
            raise ValueError("checksum paths must be canonical, unique and sorted")
        entries.append((name, digest))
        previous = name
    return tuple(entries)


def verify_backup_files(root: str, manifest: bytes, *, required_names: tuple[str, ...]) -> tuple[tuple[str, int, str], ...]:
    """Stream required regular files and return observed sizes/checksums only.

    Trusted exclusive storage root required. No host identity, remote copy,
    durability or policy authority is inferred. Bounds: 64 GiB/file, 1 TiB total,
    one MiB read buffers. Large actual inventories belong on approved compute.
    """
    entries = parse_backup_checksums(manifest)
    if type(required_names) is not tuple or any(type(name) is not str for name in required_names) \
            or required_names != tuple(name for name, _ in entries):
        raise ValueError("checksum inventory differs from required artifact names")
    if type(root) is not str:
        raise ValueError("backup root must be exact text")
    result = []
    identities = []
    total = 0
    for name, expected in entries:
        _, parent, leaf = _open_direct_parent(root + "/" + name, label="backup artifact")
        try:
            descriptor = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 <= before.st_size <= 64 * 1024**3:
                    raise ValueError("backup artifact is not a bounded independent regular file")
                total += before.st_size
                if total > 1024**4:
                    raise ValueError("backup aggregate size limit")
                digest = hashlib.sha256()
                count = 0
                while True:
                    block = os.read(descriptor, min(1024**2, before.st_size - count + 1))
                    if not block:
                        break
                    count += len(block)
                    if count > before.st_size:
                        raise ValueError("backup file grew while reading")
                    digest.update(block)
                after = os.fstat(descriptor)
                linked = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
                if count != before.st_size or _identity(before) != _identity(after) or _identity(after) != _identity(linked):
                    raise ValueError("backup artifact changed while reading")
                if digest.hexdigest() != expected:
                    raise ValueError("backup artifact checksum differs")
                result.append((name, count, expected))
                identities.append((name, _identity(after)))
            finally:
                os.close(descriptor)
        finally:
            os.close(parent)
    # Earlier members may change while later members stream. Revisit the entire
    # inventory before release; exclusive storage is still required, since this
    # sequential sweep is not an atomic or persistent filesystem seal.
    for name, identity in identities:
        _, parent, leaf = _open_direct_parent(root + "/" + name, label="backup postflight")
        try:
            if _identity(os.stat(leaf, dir_fd=parent, follow_symlinks=False)) != identity:
                raise ValueError("backup inventory changed before release")
        finally:
            os.close(parent)
    return tuple(result)
