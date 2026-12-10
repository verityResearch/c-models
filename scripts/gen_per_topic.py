#!/usr/bin/env python3
"""Generate a bounded candidate corpus for EACH family, into its own per-topic
directory, by driving generate_candidates.py once per family in single-topic
(--family-index) mode. Finite families terminate with explicit structural-
saturation telemetry instead of burning their full attempt budget and aborting
the whole sweep.

Covers EVERY topic: it iterates the unified ``all_families.ALL_FAMILIES`` registry
(phase-1 + phase-2), the SAME ordering the primary generator uses, so the
``--family-index i`` it passes through always selects the intended family.

Resumable: each topic runs against a private clone of its published root. The
clone is transactionally published only after the child succeeds and its exact
file bytes fit the cap, so failures and estimator misses leave the prior root
intact.
"""
import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from all_families import ALL_FAMILIES as FAMILIES

MAX_MIB_PER_TOPIC = 256.0
DEFAULT_PER_FILE = 768984
MAX_EXACT_PLAN_ROWS = 100_000
PER_FILE_SAFETY = 0.80
CAP_EXCEEDED_EXIT = 3
PUBLICATION_PHASE_SCHEMA = 1
PUBLICATION_PHASES = {
    "prepared", "backup_moved", "installed", "verified", "backup_removed",
}


class TopicCapExceeded(RuntimeError):
    """A staged topic result cannot be published within its byte ceiling."""


def _positive_int(value):
    """Argparse converter that also rejects bools at direct-call boundaries."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise argparse.ArgumentTypeError("must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value):
    """Argparse converter for zero-based family bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _family_row_spec(value):
    """Parse one canonical ``FAMILY_INDEX=ROWS`` completeness entry."""
    if type(value) is not str or re.fullmatch(
            r"(?:0|[1-9][0-9]{0,9})=(?:[1-9][0-9]{0,9})", value,
            flags=re.ASCII,
    ) is None:
        raise argparse.ArgumentTypeError(
            "must use canonical FAMILY_INDEX=ROWS with positive ROWS"
        )
    family_index, rows = value.split("=", 1)
    return int(family_index), int(rows)


def resolve_family_row_plan(specs, *, start, end, family_count):
    """Return an exact selected-family plan, rejecting gaps and duplicates."""
    if specs is None:
        return None
    if not isinstance(specs, (list, tuple)):
        raise ValueError("family row plan must be a sequence")
    plan = {}
    for spec in specs:
        if (
            not isinstance(spec, tuple)
            or len(spec) != 2
            or type(spec[0]) is not int
            or type(spec[1]) is not int
            or spec[0] < 0
            or spec[1] < 1
        ):
            raise ValueError(
                "family row plan entries must be (non-negative index, positive rows)"
            )
        family_index, rows = spec
        if family_index in plan:
            raise ValueError(f"duplicate family row plan index {family_index}")
        plan[family_index] = rows
    expected = set(range(start, end))
    actual = set(plan)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        detail = []
        if missing:
            detail.append("missing " + ",".join(map(str, missing)))
        if extra:
            detail.append("outside selected range " + ",".join(map(str, extra)))
        raise ValueError(
            "family row plan must cover every selected family exactly"
            + (": " + "; ".join(detail) if detail else "")
        )
    if family_count <= 0 or any(index >= family_count for index in actual):
        raise ValueError("family row plan index is outside current registry")
    if sum(plan.values()) > MAX_EXACT_PLAN_ROWS:
        raise ValueError(
            f"family row plan exceeds {MAX_EXACT_PLAN_ROWS} total rows"
        )
    return plan


def _bounded_positive_mib(value):
    """Argparse converter for the finite, positive per-topic size contract."""
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "must be a finite positive number"
        ) from exc
    if (not math.isfinite(parsed) or parsed <= 0
            or int(parsed * 1024 * 1024) <= 0):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    if parsed > MAX_MIB_PER_TOPIC:
        raise argparse.ArgumentTypeError(
            f"must not exceed {MAX_MIB_PER_TOPIC:g} MiB"
        )
    return parsed


def validate_generation_bounds(*, start, end, per_file, mib_per_topic,
                               family_count):
    """Validate direct-call and CLI generation bounds without coercion.

    ``bool`` is deliberately invalid even though it subclasses ``int``.  Keeping
    this validation separate from argparse prevents callers/tests from bypassing
    the same trust boundary with already-parsed values.
    """
    for name, value in (
        ("family_count", family_count),
        ("start", start),
        ("per_file", per_file),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if end is not None and (
            isinstance(end, bool) or not isinstance(end, int)):
        raise ValueError("end must be an integer or None")
    if (isinstance(mib_per_topic, bool)
            or not isinstance(mib_per_topic, (int, float))):
        raise ValueError("mib_per_topic must be a number")
    if family_count <= 0:
        raise ValueError("family_count must be positive")
    if per_file <= 0:
        raise ValueError("per_file must be positive")
    if (not math.isfinite(float(mib_per_topic))
            or mib_per_topic <= 0
            or int(mib_per_topic * 1024 * 1024) <= 0
            or mib_per_topic > MAX_MIB_PER_TOPIC):
        raise ValueError(
            f"mib_per_topic must be finite and in (0, {MAX_MIB_PER_TOPIC:g}]"
        )
    if not 0 <= start < family_count:
        raise ValueError(
            f"start must select a registered family (0..{family_count - 1})"
        )
    resolved_end = family_count if end is None else end
    if not 0 < resolved_end <= family_count:
        raise ValueError(f"end must be in 1..{family_count}")
    if resolved_end <= start:
        raise ValueError("end must be greater than start")
    return resolved_end


def _directory_size_bytes(path):
    """Return exact published file bytes, failing on unsupported entries."""
    total = 0
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.is_symlink():
                raise RuntimeError(
                    f"topic output contains unsupported symlink: {entry.path}"
                )
            if entry.is_dir(follow_symlinks=False):
                total += _directory_size_bytes(entry.path)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
            else:
                raise RuntimeError(
                    f"topic output contains unsupported entry: {entry.path}"
                )
    return total


def _tree_stat_snapshot(path):
    """Capture topology and stable identities for concurrent-change detection."""
    root_stat = os.stat(path, follow_symlinks=False)
    snapshot = {
        ".": (
            "directory", root_stat.st_dev, root_stat.st_ino,
            root_stat.st_mode, root_stat.st_size, root_stat.st_mtime_ns,
            root_stat.st_ctime_ns,
        )
    }

    def visit(directory, relative):
        with os.scandir(directory) as entries:
            for entry in entries:
                relpath = os.path.join(relative, entry.name)
                if entry.is_symlink():
                    raise RuntimeError(
                        f"topic output contains unsupported symlink: {entry.path}"
                    )
                stat = entry.stat(follow_symlinks=False)
                if entry.is_dir(follow_symlinks=False):
                    snapshot[relpath] = (
                        "directory", stat.st_dev, stat.st_ino, stat.st_mode,
                        stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                    )
                    visit(entry.path, relpath)
                elif entry.is_file(follow_symlinks=False):
                    snapshot[relpath] = (
                        "file", stat.st_dev, stat.st_ino, stat.st_mode,
                        stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                    )
                else:
                    raise RuntimeError(
                        f"topic output contains unsupported entry: {entry.path}"
                    )

    visit(path, "")
    return snapshot


def _snapshots_match(expected, actual, *, ignore_root_ctime=False):
    """Compare snapshots, optionally allowing rename-induced root ctime drift."""
    if expected.keys() != actual.keys():
        return False
    for relpath in expected:
        left = expected[relpath]
        right = actual[relpath]
        if ignore_root_ctime and relpath == ".":
            if left[:-1] != right[:-1]:
                return False
        elif left != right:
            return False
    return True


def _snapshot_sha256(snapshot):
    """Hash a tree snapshot while ignoring rename-only root ctime changes."""
    normalized = {}
    for relpath, identity in snapshot.items():
        fields = list(identity)
        if relpath == ".":
            fields[-1] = 0
        normalized[relpath] = fields
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tree_binding(snapshot, size):
    root = snapshot["."]
    return {
        "device": int(root[1]),
        "inode": int(root[2]),
        "size": int(size),
        "snapshot_sha256": _snapshot_sha256(snapshot),
    }


def _valid_tree_binding(binding):
    return (
        isinstance(binding, dict)
        and set(binding) == {
            "device", "inode", "size", "snapshot_sha256",
        }
        and all(
            isinstance(binding[field], int)
            and not isinstance(binding[field], bool)
            and binding[field] >= 0
            for field in ("device", "inode", "size")
        )
        and isinstance(binding["snapshot_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", binding["snapshot_sha256"])
            is not None
    )


def _binding_owns_root(binding, snapshot):
    root = snapshot["."]
    return root[1] == binding["device"] and root[2] == binding["inode"]


def _binding_matches(binding, snapshot, size):
    return (
        _binding_owns_root(binding, snapshot)
        and binding["size"] == size
        and binding["snapshot_sha256"] == _snapshot_sha256(snapshot)
    )


def _stable_tree_state(path):
    """Capture exact size/topology only when two surrounding stats agree."""
    before = _tree_stat_snapshot(path)
    size = _directory_size_bytes(path)
    after = _tree_stat_snapshot(path)
    if not _snapshots_match(before, after):
        raise RuntimeError(f"topic tree changed while being measured: {path}")
    return after, size


def _fsync_directory(path):
    """Best-effort durability for a same-filesystem directory publication."""
    try:
        fd = os.open(path or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_directory_strict(path):
    """Durably sync a directory or propagate the durability failure."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path or ".", flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree_strict(path):
    """Recursively fsync every staged regular file and directory."""
    with os.scandir(path) as entries:
        items = list(entries)
    for entry in items:
        if entry.is_symlink():
            raise RuntimeError(
                f"topic output contains unsupported symlink: {entry.path}"
            )
        if entry.is_dir(follow_symlinks=False):
            _fsync_tree_strict(entry.path)
            continue
        if not entry.is_file(follow_symlinks=False):
            raise RuntimeError(
                f"topic output contains unsupported entry: {entry.path}"
            )
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(entry.path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    _fsync_directory_strict(path)


def _rename_directory_noreplace(source, destination):
    """Atomically rename without replacing a peer-created destination.

    Python's ``os.rename`` may replace an empty directory, so a preceding
    ``lexists`` check cannot close the publication race. Linux and macOS expose
    exclusive rename flags; other platforms fail closed rather than clobbering
    an unobserved peer tree.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if sys.platform.startswith("linux"):
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            raise RuntimeError(
                "atomic no-replace directory rename is unavailable"
            )
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        rename.restype = ctypes.c_int
        result = rename(
            -100, source_bytes, -100, destination_bytes, 1
        )  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        if rename is None:
            raise RuntimeError(
                "atomic no-replace directory rename is unavailable"
            )
        rename.argtypes = (
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        rename.restype = ctypes.c_int
        result = rename(
            source_bytes, destination_bytes, 0x00000004
        )  # RENAME_EXCL
    else:
        raise RuntimeError(
            "atomic no-replace directory rename is unavailable on "
            f"{sys.platform}"
        )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error in (errno.EEXIST, errno.ENOTEMPTY):
        raise FileExistsError(error, os.strerror(error), destination)
    if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
        raise RuntimeError(
            f"atomic no-replace directory rename is unsupported for "
            f"{source} -> {destination}: {os.strerror(error)}"
        )
    raise OSError(error, os.strerror(error), destination)


def _canonical_destination(destination):
    absolute = os.path.abspath(os.fspath(destination))
    base = os.path.basename(os.path.normpath(absolute))
    if base in {"", ".", ".."}:
        raise ValueError("topic destination must name a child directory")
    return os.path.join(os.path.realpath(os.path.dirname(absolute)), base)


def _topic_lock_path(destination):
    parent = os.path.dirname(destination) or "."
    digest = hashlib.sha256(destination.encode("utf-8")).hexdigest()
    return os.path.join(parent, f".gen-per-topic-{digest}.lock.tmp")


@contextmanager
def _topic_publication_lock(destination):
    """Exclude another wrapper from recovering an active phase transaction."""
    lock_path = _topic_lock_path(destination)
    flags = os.O_RDWR | os.O_CREAT
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another per-topic publisher owns the destination: "
                f"{destination}"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextmanager
def _bound_generation_root_lock(path, expected_identity, generator):
    """Lock a proven root through openat without ever mutating a replacement."""
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_CLOEXEC", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(path, directory_flags)
    lock_fd = None
    try:
        root_stat = os.fstat(directory_fd)
        actual_identity = (int(root_stat.st_dev), int(root_stat.st_ino))
        if actual_identity != expected_identity:
            raise RuntimeError(
                f"generation root changed before lock acquisition; preserving: "
                f"{path}"
            )
        lock_flags = os.O_RDWR | os.O_CREAT
        lock_flags |= getattr(os, "O_CLOEXEC", 0)
        lock_flags |= getattr(os, "O_NOFOLLOW", 0)
        lock_fd = os.open(
            generator.GENERATION_PUBLICATION_LOCK_NAME,
            lock_flags,
            0o600,
            dir_fd=directory_fd,
        )
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another strict-C generator owns the output root; refusing "
                f"concurrent mutation: {path}"
            ) from exc
        try:
            current_root = os.fstat(directory_fd)
            pathname_root = os.stat(path, follow_symlinks=False)
            if {
                (int(current_root.st_dev), int(current_root.st_ino)),
                (int(pathname_root.st_dev), int(pathname_root.st_ino)),
            } != {expected_identity}:
                raise RuntimeError(
                    f"generation root changed during lock acquisition; "
                    f"preserving: {path}"
                )
            rooted_lock = os.stat(
                generator.GENERATION_PUBLICATION_LOCK_NAME,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            pathname_lock = os.stat(
                os.path.join(
                    path, generator.GENERATION_PUBLICATION_LOCK_NAME
                ),
                follow_symlinks=False,
            )
            held_lock = os.fstat(lock_fd)
            lock_identities = {
                (int(item.st_dev), int(item.st_ino))
                for item in (rooted_lock, pathname_lock, held_lock)
            }
            if len(lock_identities) != 1:
                raise RuntimeError(
                    f"generation lock inode changed during acquisition; "
                    f"preserving: {path}"
                )
            yield {
                "path": path,
                "expected_identity": expected_identity,
                "directory_fd": directory_fd,
                "lock_fd": lock_fd,
                "lock_identity": next(iter(lock_identities)),
                "lock_name": generator.GENERATION_PUBLICATION_LOCK_NAME,
            }
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(directory_fd)


def _validate_generation_root_lease(lease, path=None):
    """Revalidate retained root/lock FDs against a current owned pathname."""
    path = lease["path"] if path is None else path
    root_stat = os.fstat(lease["directory_fd"])
    if (int(root_stat.st_dev), int(root_stat.st_ino)) != lease[
            "expected_identity"]:
        raise RuntimeError("retained generation root changed identity")
    try:
        pathname_root = os.stat(path, follow_symlinks=False)
        rooted_lock = os.stat(
            lease["lock_name"],
            dir_fd=lease["directory_fd"],
            follow_symlinks=False,
        )
        pathname_lock = os.stat(
            os.path.join(path, lease["lock_name"]),
            follow_symlinks=False,
        )
    except OSError as exc:
        raise RuntimeError(
            f"locked generation root pathname changed; preserving: {path}"
        ) from exc
    if (int(pathname_root.st_dev), int(pathname_root.st_ino)) != lease[
            "expected_identity"]:
        raise RuntimeError(
            f"locked generation root pathname changed ownership; preserving: "
            f"{path}"
        )
    held_lock = os.fstat(lease["lock_fd"])
    lock_identities = {
        (int(item.st_dev), int(item.st_ino))
        for item in (rooted_lock, pathname_lock, held_lock)
    }
    if lock_identities != {lease["lock_identity"]}:
        raise RuntimeError(
            f"locked generation root lock inode changed; preserving: {path}"
        )


def _validate_all_generation_root_leases(leases):
    for lease in leases:
        _validate_generation_root_lease(lease)


def _validate_current_path_lease(path, leases):
    """Rebind a moved locked root FD to its current path when identities match."""
    if not os.path.isdir(path) or os.path.islink(path):
        return False
    stat_result = os.stat(path, follow_symlinks=False)
    identity = (int(stat_result.st_dev), int(stat_result.st_ino))
    for lease in leases:
        if lease["expected_identity"] == identity:
            _validate_generation_root_lease(lease, path)
            return True
    return False


def _backup_path(destination):
    parent = os.path.dirname(destination) or "."
    base = os.path.basename(os.path.normpath(destination)) or "topic"
    return os.path.join(parent, f".{base}.previous")


def _phase_path(destination):
    parent = os.path.dirname(destination) or "."
    base = os.path.basename(os.path.normpath(destination)) or "topic"
    return os.path.join(parent, f".{base}.publication.json")


def _retired_path(destination, transaction_id):
    parent = os.path.dirname(destination) or "."
    base = os.path.basename(os.path.normpath(destination)) or "topic"
    return os.path.join(parent, f".{base}.retired-{transaction_id}")


def _rejected_path(destination, transaction_id):
    parent = os.path.dirname(destination) or "."
    base = os.path.basename(os.path.normpath(destination)) or "topic"
    return os.path.join(parent, f".{base}.rejected-{transaction_id}")


def _canonical_json_sha256(payload):
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _valid_publication_phase(payload):
    expected = {
        "schema_version", "kind", "transaction_id", "phase",
        "destination", "backup", "stage", "retired", "maximum_bytes",
        "old_absent", "old_tree", "new_tree", "phase_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        return False
    unsigned = dict(payload)
    phase_sha256 = unsigned.pop("phase_sha256", None)
    path_fields = ("destination", "backup", "stage", "retired")
    return (
        payload["schema_version"] == PUBLICATION_PHASE_SCHEMA
        and payload["kind"] == "gen_per_topic_publication"
        and isinstance(payload["transaction_id"], str)
        and re.fullmatch(r"[0-9a-f]{32}", payload["transaction_id"])
            is not None
        and payload["phase"] in PUBLICATION_PHASES
        and all(
            isinstance(payload[field], str)
            and os.path.basename(payload[field]) == payload[field]
            and payload[field] not in {"", ".", ".."}
            for field in path_fields
        )
        and isinstance(payload["maximum_bytes"], int)
        and not isinstance(payload["maximum_bytes"], bool)
        and payload["maximum_bytes"] > 0
        and isinstance(payload["old_absent"], bool)
        and (
            payload["old_tree"] is None
            if payload["old_absent"]
            else _valid_tree_binding(payload["old_tree"])
        )
        and _valid_tree_binding(payload["new_tree"])
        and isinstance(phase_sha256, str)
        and phase_sha256 == _canonical_json_sha256(unsigned)
    )


def _read_publication_phase(destination):
    path = _phase_path(destination)
    if not os.path.lexists(path):
        return None
    if os.path.islink(path) or not os.path.isfile(path):
        raise RuntimeError(f"invalid topic publication phase path: {path}")
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"topic publication phase is unreadable: {path}"
        ) from exc
    if not _valid_publication_phase(payload):
        raise RuntimeError(f"topic publication phase is malformed: {path}")
    expected_destination = os.path.basename(destination)
    expected_backup = os.path.basename(_backup_path(destination))
    expected_retired = os.path.basename(
        _retired_path(destination, payload["transaction_id"])
    )
    stage_pattern = re.compile(
        rf"\.{re.escape(expected_destination)}\.stage-[A-Za-z0-9_-]{{1,64}}"
    )
    if (payload["destination"] != expected_destination
            or payload["backup"] != expected_backup
            or payload["retired"] != expected_retired
            or stage_pattern.fullmatch(payload["stage"]) is None):
        raise RuntimeError(
            f"topic publication phase belongs to another destination: {path}"
        )
    return payload


def _write_publication_phase(destination, payload):
    payload = dict(payload)
    payload.pop("phase_sha256", None)
    payload["phase_sha256"] = _canonical_json_sha256(payload)
    if not _valid_publication_phase(payload):
        raise ValueError("invalid topic publication phase")
    path = _phase_path(destination)
    parent = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(
                payload,
                fh,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
        _fsync_directory_strict(parent)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return payload


def _update_publication_phase(destination, payload, phase):
    if phase not in PUBLICATION_PHASES:
        raise ValueError(f"invalid publication phase: {phase}")
    updated = dict(payload)
    updated["phase"] = phase
    return _write_publication_phase(destination, updated)


def _remove_publication_phase(destination):
    try:
        os.remove(_phase_path(destination))
    except FileNotFoundError:
        return
    _fsync_directory_strict(os.path.dirname(destination) or ".")


def _new_publication_phase(
        destination, stage, maximum_bytes, old_binding, new_binding):
    transaction_id = secrets.token_hex(16)
    return _write_publication_phase(destination, {
        "schema_version": PUBLICATION_PHASE_SCHEMA,
        "kind": "gen_per_topic_publication",
        "transaction_id": transaction_id,
        "phase": "prepared",
        "destination": os.path.basename(destination),
        "backup": os.path.basename(_backup_path(destination)),
        "stage": os.path.basename(stage),
        "retired": os.path.basename(
            _retired_path(destination, transaction_id)
        ),
        "maximum_bytes": maximum_bytes,
        "old_absent": old_binding is None,
        "old_tree": old_binding,
        "new_tree": new_binding,
    })


def _phase_path_field(destination, payload, field):
    return os.path.join(os.path.dirname(destination) or ".", payload[field])


def _candidate_generator_module():
    import generate_candidates
    return generate_candidates


def _validated_live_generation_journal(output_dir):
    """Parse journal and prove every extant path still owns its identity."""
    generator = _candidate_generator_module()
    journal = generator._read_generation_publication_journal(output_dir)
    if journal is None:
        return None
    for entry in journal["entries"]:
        identity = {
            field: entry[field]
            for field in (
                "device", "inode", "size", "mtime_ns", "ctime_ns", "sha256",
            )
        }
        paths = (
            os.path.join(output_dir, entry["candidate_file"]),
            os.path.join(output_dir, entry["temp_file"]),
        )
        for path in paths:
            if os.path.lexists(path):
                if (os.path.islink(path) or not os.path.isfile(path)
                        or generator._candidate_publication_identity(path)
                            != identity):
                    raise RuntimeError(
                        "live generation publication journal path changed "
                        f"identity before clone: {path}"
                    )
    return journal


def _copy_topic_root(source, stage):
    """Physical clone preserving hardlinks inside, never back to live files."""
    copied_inodes = {}

    def copy_file(source_path, destination_path):
        stat_result = os.stat(source_path, follow_symlinks=False)
        key = (int(stat_result.st_dev), int(stat_result.st_ino))
        prior = copied_inodes.get(key)
        if prior is None:
            shutil.copy2(source_path, destination_path)
            copied_inodes[key] = destination_path
        else:
            os.link(prior, destination_path, follow_symlinks=False)
        return destination_path

    shutil.copytree(
        source,
        stage,
        dirs_exist_ok=True,
        copy_function=copy_file,
        symlinks=True,
    )


def _rebind_staged_generation_journal(stage, journal):
    """Bind copied journal entries to copied candidate/temp inodes."""
    if journal is None:
        return
    generator = _candidate_generator_module()
    entries = []
    for source_entry in journal["entries"]:
        entry = dict(source_entry)
        paths = [
            os.path.join(stage, entry["candidate_file"]),
            os.path.join(stage, entry["temp_file"]),
        ]
        identities = [
            generator._candidate_publication_identity(path)
            for path in paths if os.path.lexists(path)
        ]
        if identities:
            identity = identities[0]
            if any(item != identity for item in identities[1:]):
                raise RuntimeError(
                    "copied generation publication hardlink topology changed: "
                    f"{entry['candidate_file']}"
                )
            for field in (
                "device", "inode", "size", "mtime_ns", "ctime_ns", "sha256",
            ):
                entry[field] = identity[field]
        entries.append(entry)
    context = {
        "output_dir": stage,
        "generation_contract_sha256": journal[
            "generation_contract_sha256"
        ],
        "initial_state_sha256": journal["initial_state_sha256"],
        "initial_last_file_index": journal["initial_last_file_index"],
    }
    generator._write_generation_publication_journal(context, entries)
    rebound = generator._read_generation_publication_journal(stage)
    if rebound is None or rebound["entries"] != entries:
        raise RuntimeError("copied generation publication journal rebind failed")


def _bound_tree_status(path, binding):
    if not os.path.lexists(path):
        return "missing", None, None
    if os.path.islink(path) or not os.path.isdir(path):
        return "competitor", None, None
    snapshot, size = _stable_tree_state(path)
    if not _binding_owns_root(binding, snapshot):
        return "competitor", snapshot, size
    if _binding_matches(binding, snapshot, size):
        return "exact", snapshot, size
    return "owned_drift", snapshot, size


def _restore_backup_if_uncontested(backup, destination):
    """Restore prior root only when no peer has occupied its live path."""
    if os.path.lexists(destination):
        return False
    try:
        _rename_directory_noreplace(backup, destination)
    except FileExistsError:
        return False
    _fsync_directory_strict(os.path.dirname(destination) or ".")
    return True


def _remove_owned_tree(path, binding, *, exact_required):
    status, _, _ = _bound_tree_status(path, binding)
    allowed = {"exact"} if exact_required else {"exact", "owned_drift"}
    if status not in allowed:
        raise RuntimeError(
            f"refusing to remove non-owned topic transaction tree: {path}"
        )
    shutil.rmtree(path)
    _fsync_directory_strict(os.path.dirname(path) or ".")


def _discard_recovery_stage(destination, payload):
    stage = _phase_path_field(destination, payload, "stage")
    status, _, _ = _bound_tree_status(stage, payload["new_tree"])
    if status == "missing":
        return
    if status == "exact":
        _remove_owned_tree(stage, payload["new_tree"], exact_required=True)
        return
    if status == "owned_drift":
        rejected = _rejected_path(destination, payload["transaction_id"])
        if os.path.lexists(rejected):
            raise RuntimeError(
                f"cannot preserve drifted recovery stage; path exists: {rejected}"
            )
        _rename_directory_noreplace(stage, rejected)
        _fsync_directory_strict(os.path.dirname(destination) or ".")
        return
    raise RuntimeError(
        f"publication stage was replaced by a competitor; preserving: {stage}"
    )


def _retire_and_remove_backup(destination, payload):
    backup = _phase_path_field(destination, payload, "backup")
    retired = _phase_path_field(destination, payload, "retired")
    valid, live_snapshot, live_size = _post_publish_state(
        destination, payload["new_tree"], payload["maximum_bytes"]
    )
    if not valid:
        if _binding_owns_root(payload["new_tree"], live_snapshot):
            _rollback_owned_install(
                destination,
                payload,
                f"topic changed at backup-retirement boundary: {live_size} "
                f"bytes (ceiling {payload['maximum_bytes']})",
                cap_error=live_size > payload["maximum_bytes"],
            )
        raise RuntimeError(
            f"topic was replaced before backup retirement; preserving {backup}"
        )
    status, _, _ = _bound_tree_status(backup, payload["old_tree"])
    if status != "exact":
        raise RuntimeError(
            f"prior topic backup changed before retirement: {backup}"
        )
    if os.path.lexists(retired):
        raise RuntimeError(f"topic retirement path already exists: {retired}")
    _rename_directory_noreplace(backup, retired)
    _fsync_directory_strict(os.path.dirname(destination) or ".")
    payload = _update_publication_phase(
        destination, payload, "backup_removed"
    )
    valid, live_snapshot, live_size = _post_publish_state(
        destination, payload["new_tree"], payload["maximum_bytes"]
    )
    if not valid:
        retired_status, _, _ = _bound_tree_status(
            retired, payload["old_tree"]
        )
        if retired_status != "exact":
            raise RuntimeError(
                f"topic changed at closing boundary and prior retired root "
                f"is no longer exact; preserving destination={destination}, "
                f"retired={retired}"
            )
        if _binding_owns_root(payload["new_tree"], live_snapshot):
            _rollback_owned_install(
                destination,
                payload,
                f"topic changed at closing boundary: {live_size} bytes "
                f"(ceiling {payload['maximum_bytes']})",
                cap_error=live_size > payload["maximum_bytes"],
                prior_path=retired,
            )
        raise RuntimeError(
            f"topic was replaced at closing boundary; preserving prior root "
            f"at {retired} and phase evidence"
        )
    _remove_owned_tree(
        retired, payload["old_tree"], exact_required=False
    )
    _remove_publication_phase(destination)


def _rollback_owned_install(
        destination, payload, message, *, cap_error=False, prior_path=None):
    backup = (
        _phase_path_field(destination, payload, "backup")
        if prior_path is None else prior_path
    )
    status, _, _ = _bound_tree_status(destination, payload["new_tree"])
    if status not in {"exact", "owned_drift"}:
        raise RuntimeError(
            f"installed topic was replaced by a competitor; prior root retained "
            f"at {backup}: {destination}"
        )
    rejected = _rejected_path(destination, payload["transaction_id"])
    if os.path.lexists(rejected):
        raise RuntimeError(
            f"cannot preserve rejected installed topic; path exists: {rejected}"
        )
    _rename_directory_noreplace(destination, rejected)
    _fsync_directory_strict(os.path.dirname(destination) or ".")
    if not _restore_backup_if_uncontested(backup, destination):
        raise RuntimeError(
            f"could not restore prior topic without clobbering a competitor; "
            f"prior root retained at {backup}"
        )
    _remove_publication_phase(destination)
    if cap_error:
        raise TopicCapExceeded(message)
    raise RuntimeError(message)


def _recover_topic_publication(destination):
    """Resolve crash phases only when durable tree bindings prove ownership."""
    backup = _backup_path(destination)
    payload = _read_publication_phase(destination)
    if payload is None:
        if not os.path.lexists(backup):
            return
        if os.path.islink(backup) or not os.path.isdir(backup):
            raise RuntimeError(f"invalid topic publication backup: {backup}")
        if os.path.lexists(destination):
            raise RuntimeError(
                f"ambiguous topic publication recovery; destination and prior "
                f"backup both exist: {destination}, {backup}"
            )
        if not _restore_backup_if_uncontested(backup, destination):
            raise RuntimeError(
                f"topic destination appeared during legacy recovery; prior "
                f"backup retained at {backup}"
            )
        return

    if payload["old_absent"]:
        live_status, live_snapshot, live_size = _bound_tree_status(
            destination, payload["new_tree"]
        )
        if live_status == "missing":
            _discard_recovery_stage(destination, payload)
            _remove_publication_phase(destination)
            return
        if (live_status == "exact"
                and live_size <= payload["maximum_bytes"]):
            _discard_recovery_stage(destination, payload)
            _remove_publication_phase(destination)
            return
        if live_status == "owned_drift":
            rejected = _rejected_path(
                destination, payload["transaction_id"]
            )
            if os.path.lexists(rejected):
                raise RuntimeError(
                    f"fresh recovery rejection path exists: {rejected}"
                )
            _rename_directory_noreplace(destination, rejected)
            _fsync_directory_strict(os.path.dirname(destination) or ".")
            _discard_recovery_stage(destination, payload)
            _remove_publication_phase(destination)
            if live_size is not None and live_size > payload["maximum_bytes"]:
                raise TopicCapExceeded(
                    f"fresh recovered topic grew to {live_size} bytes above "
                    f"ceiling {payload['maximum_bytes']}; preserved at {rejected}"
                )
            raise RuntimeError(
                f"fresh recovered topic changed after durable staging; "
                f"preserved at {rejected}"
            )
        if live_status == "exact":
            # Exact snapshot implies its bound size; retain this branch for a
            # future schema whose size policy may be narrower than the binding.
            raise TopicCapExceeded(
                f"fresh recovered topic exceeds ceiling: {destination}"
            )
        raise RuntimeError(
            f"fresh publication destination was replaced by a competitor; "
            f"preserving: {destination}"
        )

    backup = _phase_path_field(destination, payload, "backup")
    retired = _phase_path_field(destination, payload, "retired")
    live_status, _, live_size = _bound_tree_status(
        destination, payload["new_tree"]
    )
    old_live_status, _, _ = _bound_tree_status(
        destination, payload["old_tree"]
    )
    backup_status, _, _ = _bound_tree_status(backup, payload["old_tree"])
    retired_status, _, _ = _bound_tree_status(retired, payload["old_tree"])

    if (old_live_status == "exact" and backup_status == "missing"
            and retired_status == "missing"):
        _discard_recovery_stage(destination, payload)
        _remove_publication_phase(destination)
        return
    if (live_status == "missing" and backup_status == "exact"
            and retired_status == "missing"):
        if not _restore_backup_if_uncontested(backup, destination):
            raise RuntimeError(
                f"peer occupied topic during crash rollback; prior root retained "
                f"at {backup}"
            )
        _discard_recovery_stage(destination, payload)
        _remove_publication_phase(destination)
        return
    if live_status in {"exact", "owned_drift"} and backup_status == "exact":
        if (live_status != "exact"
                or live_size > payload["maximum_bytes"]):
            _rollback_owned_install(
                destination,
                payload,
                "recovered installed topic failed its bound snapshot or byte cap",
                cap_error=live_size is not None
                    and live_size > payload["maximum_bytes"],
            )
        payload = _update_publication_phase(
            destination, payload, "verified"
        )
        _retire_and_remove_backup(destination, payload)
        return
    if (live_status in {"exact", "owned_drift"}
            and backup_status == "missing"
            and retired_status == "exact"):
        if (live_status != "exact"
                or live_size > payload["maximum_bytes"]):
            _rollback_owned_install(
                destination,
                payload,
                "recovered closing topic failed its bound snapshot or byte cap",
                cap_error=live_size is not None
                    and live_size > payload["maximum_bytes"],
                prior_path=retired,
            )
        _remove_owned_tree(
            retired, payload["old_tree"], exact_required=False
        )
        _remove_publication_phase(destination)
        return
    if (live_status == "exact" and backup_status == "missing"
            and retired_status == "missing"):
        _remove_publication_phase(destination)
        return
    if (live_status == "exact" and backup_status == "missing"
            and retired_status == "owned_drift"):
        _remove_owned_tree(
            retired, payload["old_tree"], exact_required=False
        )
        _remove_publication_phase(destination)
        return
    if (live_status == "exact" and backup_status == "missing"
            and retired_status == "competitor"):
        _remove_publication_phase(destination)
        return
    if (live_status == "missing" and backup_status == "missing"
            and retired_status == "exact"):
        if not _restore_backup_if_uncontested(retired, destination):
            raise RuntimeError(
                f"peer occupied topic during closing rollback recovery; "
                f"prior root retained at {retired}"
            )
        _remove_publication_phase(destination)
        return
    raise RuntimeError(
        "topic publication crash state does not match its durable old/new tree "
        f"bindings; preserving destination={destination}, backup={backup}, "
        f"retired={retired}"
    )


def _post_publish_state(destination, new_binding, maximum_bytes):
    snapshot, size = _stable_tree_state(destination)
    return (
        _binding_matches(new_binding, snapshot, size)
        and size <= maximum_bytes,
        snapshot,
        size,
    )


def _publish_staged_directory(
        stage, destination, expected_live_snapshot, stage_snapshot,
        stage_size, maximum_bytes):
    """Publish one durable stable tree, retaining proof for every crash phase."""
    parent = os.path.dirname(destination) or "."
    new_binding = _tree_binding(stage_snapshot, stage_size)
    if expected_live_snapshot is None:
        if os.path.lexists(destination):
            raise RuntimeError(
                f"topic destination appeared before publication: {destination}"
            )
        payload = _new_publication_phase(
            destination, stage, maximum_bytes, None, new_binding
        )
        _rename_directory_noreplace(stage, destination)
        _fsync_directory_strict(parent)
        payload = _update_publication_phase(
            destination, payload, "installed"
        )
        valid, post_snapshot, post_size = _post_publish_state(
            destination, new_binding, maximum_bytes
        )
        if not valid:
            if _binding_owns_root(new_binding, post_snapshot):
                rejected = _rejected_path(
                    destination, payload["transaction_id"]
                )
                _rename_directory_noreplace(destination, rejected)
                _fsync_directory_strict(parent)
                _remove_publication_phase(destination)
            if post_size > maximum_bytes:
                raise TopicCapExceeded(
                    f"published topic grew to {post_size} bytes above exact "
                    f"ceiling {maximum_bytes}; live path was cleared"
                )
            raise RuntimeError(
                f"fresh topic changed during publication: {destination}"
            )
        _update_publication_phase(destination, payload, "verified")
        valid, post_snapshot, post_size = _post_publish_state(
            destination, new_binding, maximum_bytes
        )
        if not valid:
            if _binding_owns_root(new_binding, post_snapshot):
                rejected = _rejected_path(
                    destination, payload["transaction_id"]
                )
                _rename_directory_noreplace(destination, rejected)
                _fsync_directory_strict(parent)
                _remove_publication_phase(destination)
            if post_size > maximum_bytes:
                raise TopicCapExceeded(
                    f"fresh topic grew to {post_size} bytes before phase clear "
                    f"(ceiling {maximum_bytes})"
                )
            raise RuntimeError(
                f"fresh topic changed before phase clear: {destination}"
            )
        _remove_publication_phase(destination)
        return
    current_snapshot = _tree_stat_snapshot(destination)
    if not _snapshots_match(expected_live_snapshot, current_snapshot):
        raise RuntimeError(
            f"topic destination changed before publication: {destination}"
        )

    old_size = _directory_size_bytes(destination)
    old_binding = _tree_binding(expected_live_snapshot, old_size)
    payload = _new_publication_phase(
        destination, stage, maximum_bytes, old_binding, new_binding
    )
    backup = _phase_path_field(destination, payload, "backup")
    _rename_directory_noreplace(destination, backup)
    _fsync_directory_strict(parent)
    backup_status, _, _ = _bound_tree_status(backup, old_binding)
    if backup_status != "exact":
        if backup_status == "owned_drift":
            if _restore_backup_if_uncontested(backup, destination):
                _remove_publication_phase(destination)
            raise RuntimeError(
                f"topic destination changed during publication; restored "
                f"changed live root: {destination}"
            )
        raise RuntimeError(
            f"topic destination changed while moving to backup: {backup}"
        )
    payload = _update_publication_phase(
        destination, payload, "backup_moved"
    )
    if os.path.lexists(destination):
        raise RuntimeError(
            f"topic destination was occupied during publication; prior root "
            f"retained at {backup}: {destination}"
        )
    _rename_directory_noreplace(stage, destination)
    _fsync_directory_strict(parent)
    payload = _update_publication_phase(destination, payload, "installed")
    valid, post_snapshot, post_size = _post_publish_state(
        destination, new_binding, maximum_bytes
    )
    if not valid:
        if _binding_owns_root(new_binding, post_snapshot):
            _rollback_owned_install(
                destination,
                payload,
                f"published topic is {post_size} bytes or changed after its "
                f"stable {stage_size}-byte snapshot (ceiling {maximum_bytes})",
                cap_error=post_size > maximum_bytes,
            )
        raise RuntimeError(
            f"installed topic was replaced by a competitor; prior root retained "
            f"at {backup}: {destination}"
        )
    payload = _update_publication_phase(destination, payload, "verified")
    _retire_and_remove_backup(destination, payload)


def run_capped_generator(command, output_dir, maximum_bytes):
    """Run one topic privately and publish only an exact in-cap result.

    Existing topic roots are copied into the stage so generator resume checks
    still run, but child failure or cap overshoot cannot mutate the live root.
    Candidate files and their state/terminal markers become visible only after
    the complete staged tree passes the exact recursive byte count.
    """
    if (isinstance(maximum_bytes, bool)
            or not isinstance(maximum_bytes, int)
            or maximum_bytes <= 0):
        raise ValueError("maximum_bytes must be a positive integer")
    if command.count("--out") != 1:
        raise ValueError("generator command must contain exactly one --out")

    output_dir = _canonical_destination(output_dir)
    parent = os.path.dirname(output_dir) or "."
    os.makedirs(parent, exist_ok=True)
    generator = _candidate_generator_module()
    with _topic_publication_lock(output_dir):
        lock_roots = _strict_lock_roots_for_transaction(output_dir)
        if not lock_roots:
            return _run_capped_generator_locked(
                command, output_dir, maximum_bytes, generator, []
            )
        with ExitStack() as locks:
            root_leases = []
            for lock_root, expected_identity in lock_roots:
                root_leases.append(locks.enter_context(
                    _bound_generation_root_lock(
                        lock_root, expected_identity, generator
                    )
                ))
            return _run_capped_generator_locked(
                command, output_dir, maximum_bytes, generator, root_leases
            )


def _strict_lock_roots_for_transaction(destination):
    """Choose only phase-owned roots; never create a lock in a peer tree."""
    phase = _read_publication_phase(destination)
    backup = _backup_path(destination)
    if phase is None:
        if os.path.isdir(backup) and not os.path.islink(backup):
            snapshot, _ = _stable_tree_state(backup)
            return [(backup, (snapshot["."][1], snapshot["."][2]))]
        if os.path.isdir(destination) and not os.path.islink(destination):
            snapshot, _ = _stable_tree_state(destination)
            return [(
                destination, (snapshot["."][1], snapshot["."][2])
            )]
        return []

    roots = {}
    if not phase["old_absent"]:
        status, _, _ = _bound_tree_status(backup, phase["old_tree"])
        if status in {"exact", "owned_drift"}:
            roots[backup] = (
                phase["old_tree"]["device"], phase["old_tree"]["inode"]
            )
    if os.path.isdir(destination) and not os.path.islink(destination):
        new_status, _, _ = _bound_tree_status(
            destination, phase["new_tree"]
        )
        old_status = "missing"
        if not phase["old_absent"]:
            old_status, _, _ = _bound_tree_status(
                destination, phase["old_tree"]
            )
        if new_status in {"exact", "owned_drift"} or old_status in {
                "exact", "owned_drift"}:
            binding = (
                phase["new_tree"]
                if new_status in {"exact", "owned_drift"}
                else phase["old_tree"]
            )
            roots[destination] = (binding["device"], binding["inode"])
    for field, binding in (
        ("stage", phase["new_tree"]),
        ("retired", phase["old_tree"]),
    ):
        if binding is None:
            continue
        path = _phase_path_field(destination, phase, field)
        status, _, _ = _bound_tree_status(path, binding)
        if status in {"exact", "owned_drift"}:
            roots[path] = (binding["device"], binding["inode"])
    return sorted(roots.items())


def _verify_retained_stage_path(
        stage, stage_dir_fd, stage_lock_fd, owner_identity, lock_identity):
    """Bind current pathname and native lock path to retained original FDs."""
    root_stat = os.fstat(stage_dir_fd)
    if (int(root_stat.st_dev), int(root_stat.st_ino)) != owner_identity:
        raise RuntimeError("retained stage directory changed identity")
    try:
        path_stat = os.stat(stage, follow_symlinks=False)
    except OSError as exc:
        raise RuntimeError(
            f"unpublished stage pathname disappeared; preserving retained root: "
            f"{stage}"
        ) from exc
    if (int(path_stat.st_dev), int(path_stat.st_ino)) != owner_identity:
        raise RuntimeError(
            f"unpublished stage pathname changed ownership; preserving: {stage}"
        )
    lock_name = _candidate_generator_module().GENERATION_PUBLICATION_LOCK_NAME
    try:
        rooted_lock = os.stat(
            lock_name, dir_fd=stage_dir_fd, follow_symlinks=False
        )
        pathname_lock = os.stat(
            os.path.join(stage, lock_name), follow_symlinks=False
        )
    except OSError as exc:
        raise RuntimeError(
            f"stage native lock path changed; preserving: {stage}"
        ) from exc
    held_lock = os.fstat(stage_lock_fd)
    identities = {
        (int(item.st_dev), int(item.st_ino))
        for item in (rooted_lock, pathname_lock, held_lock)
    }
    if identities != {lock_identity}:
        raise RuntimeError(
            f"stage native lock inode changed; preserving: {stage}"
        )


@contextmanager
def _retained_stage_lock(
        stage, stage_dir_fd, stage_lock_fd, owner_identity, lock_identity):
    try:
        fcntl.flock(stage_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(
            "another strict-C generator owns the staged output root; refusing "
            f"mutation: {stage}"
        ) from exc
    try:
        _verify_retained_stage_path(
            stage,
            stage_dir_fd,
            stage_lock_fd,
            owner_identity,
            lock_identity,
        )
        yield
    finally:
        fcntl.flock(stage_lock_fd, fcntl.LOCK_UN)


def _cleanup_unpublished_stage(
        stage, stage_dir_fd, stage_lock_fd, owner_identity, lock_identity):
    """Remove scratch only through retained, locked original-root proof."""
    if not os.path.lexists(stage):
        return
    with _retained_stage_lock(
            stage, stage_dir_fd, stage_lock_fd, owner_identity, lock_identity):
        _verify_retained_stage_path(
            stage,
            stage_dir_fd,
            stage_lock_fd,
            owner_identity,
            lock_identity,
        )
        shutil.rmtree(stage)
        _fsync_directory_strict(os.path.dirname(stage) or ".")


def _cleanup_stage_setup_failure(stage, owner_identity):
    """Clean a never-started unique stage without touching a replacement."""
    if not os.path.lexists(stage):
        return
    if os.path.islink(stage) or not os.path.isdir(stage):
        raise RuntimeError(
            f"stage setup path changed kind; preserving: {stage}"
        )
    stat_result = os.stat(stage, follow_symlinks=False)
    if (int(stat_result.st_dev), int(stat_result.st_ino)) != owner_identity:
        raise RuntimeError(
            f"stage setup path changed ownership; preserving: {stage}"
        )
    shutil.rmtree(stage)
    _fsync_directory_strict(os.path.dirname(stage) or ".")


def _run_capped_generator_locked(
        command, output_dir, maximum_bytes, generator, root_leases):
    _validate_all_generation_root_leases(root_leases)
    _recover_topic_publication(output_dir)
    parent = os.path.dirname(output_dir) or "."
    base = os.path.basename(os.path.normpath(output_dir)) or "topic"
    stage = tempfile.mkdtemp(prefix=f".{base}.stage-", dir=parent)
    initial_stage_stat = os.stat(stage, follow_symlinks=False)
    stage_owner_identity = (
        int(initial_stage_stat.st_dev), int(initial_stage_stat.st_ino)
    )
    stage_dir_fd = None
    stage_lock_fd = None
    stage_lock_identity = None
    published = False
    clear_fresh_phase_after_cleanup = False
    live_snapshot = None
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_CLOEXEC", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    lock_flags = os.O_RDWR | os.O_CREAT
    lock_flags |= getattr(os, "O_CLOEXEC", 0)
    lock_flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        stage_dir_fd = os.open(stage, directory_flags)
        opened_stage_stat = os.fstat(stage_dir_fd)
        if (
            int(opened_stage_stat.st_dev), int(opened_stage_stat.st_ino)
        ) != stage_owner_identity:
            raise RuntimeError("stage root changed during setup")
        stage_lock_fd = os.open(
            generator.GENERATION_PUBLICATION_LOCK_NAME,
            lock_flags,
            0o600,
            dir_fd=stage_dir_fd,
        )
        stage_lock_stat = os.fstat(stage_lock_fd)
        stage_lock_identity = (
            int(stage_lock_stat.st_dev), int(stage_lock_stat.st_ino)
        )
        if os.path.lexists(output_dir):
            if os.path.islink(output_dir) or not os.path.isdir(output_dir):
                raise RuntimeError(
                    f"topic destination is not a real directory: {output_dir}"
                )
            if root_leases and not _validate_current_path_lease(
                    output_dir, root_leases):
                raise RuntimeError(
                    f"recovered topic root is not owned by a retained lock: "
                    f"{output_dir}"
                )
            live_snapshot, existing_bytes = _stable_tree_state(output_dir)
            if existing_bytes > maximum_bytes:
                raise TopicCapExceeded(
                    f"existing topic is {existing_bytes} bytes, above exact "
                    f"ceiling {maximum_bytes} bytes: {output_dir}"
                )
            live_journal = _validated_live_generation_journal(output_dir)
            _copy_topic_root(output_dir, stage)
            _rebind_staged_generation_journal(stage, live_journal)

        staged_command = list(command)
        out_position = staged_command.index("--out") + 1
        if out_position >= len(staged_command):
            raise ValueError("generator command --out requires a value")
        staged_command[out_position] = stage
        proc = subprocess.run(staged_command, check=False)
        if proc.returncode != 0:
            return proc, None

        # Hold the completed stage's native generator lock through the rename.
        # With the in-root stable lock layout, its locked inode moves with the
        # new tree and excludes a direct generator until verification completes.
        with _retained_stage_lock(
                stage,
                stage_dir_fd,
                stage_lock_fd,
                stage_owner_identity,
                stage_lock_identity,
        ):
            _fsync_tree_strict(stage)
            stage_snapshot, actual_bytes = _stable_tree_state(stage)
            if actual_bytes > maximum_bytes:
                raise TopicCapExceeded(
                    f"staged topic is {actual_bytes} bytes, above exact ceiling "
                    f"{maximum_bytes} bytes; live topic was not changed: "
                    f"{output_dir}"
                )
            if live_snapshot is None:
                if os.path.lexists(output_dir):
                    raise RuntimeError(
                        f"topic destination appeared during staged generation: "
                        f"{output_dir}"
                    )
            elif (not os.path.isdir(output_dir)
                  or os.path.islink(output_dir)
                  or not _snapshots_match(
                      _tree_stat_snapshot(output_dir), live_snapshot
                  )):
                raise RuntimeError(
                    "topic destination changed during staged generation: "
                    f"{output_dir}"
                )
            if live_snapshot is not None and root_leases:
                if not _validate_current_path_lease(
                        output_dir, root_leases):
                    raise RuntimeError(
                        f"topic root lost retained lock before publication: "
                        f"{output_dir}"
                    )
            try:
                _publish_staged_directory(
                    stage,
                    output_dir,
                    live_snapshot,
                    stage_snapshot,
                    actual_bytes,
                    maximum_bytes,
                )
            except FileExistsError:
                if live_snapshot is None and os.path.isdir(stage):
                    clear_fresh_phase_after_cleanup = True
                raise
            published = True
            return proc, actual_bytes
    finally:
        try:
            if not published and os.path.lexists(stage):
                if stage_dir_fd is not None and stage_lock_fd is not None:
                    _cleanup_unpublished_stage(
                        stage,
                        stage_dir_fd,
                        stage_lock_fd,
                        stage_owner_identity,
                        stage_lock_identity,
                    )
                else:
                    _cleanup_stage_setup_failure(
                        stage, stage_owner_identity
                    )
            if clear_fresh_phase_after_cleanup:
                _remove_publication_phase(output_dir)
        finally:
            if stage_lock_fd is not None:
                os.close(stage_lock_fd)
            if stage_dir_fd is not None:
                os.close(stage_dir_fd)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


def capped_per_file(family_index, requested_per_file, mib_cap):
    """Choose a conservative row count to reduce oversized staged writes.

    generate_candidates.py checks --max-mib between files, not within a file.
    With the 768984-row default, a "256 MiB" topic can otherwise overshoot to
    700-1300 MiB. Estimate one JSONL row for this family and leave headroom;
    ``run_capped_generator`` remains the exact publication authority.
    """
    validate_generation_bounds(
        start=family_index,
        end=family_index + 1 if isinstance(family_index, int) else None,
        per_file=requested_per_file,
        mib_per_topic=mib_cap,
        family_count=len(FAMILIES),
    )
    sample_index = family_index * 1_000_000_000
    candidate = FAMILIES[family_index](sample_index)
    candidate["candidate"] = True
    candidate["verified"] = False
    row_bytes = len(json.dumps(candidate).encode("utf-8")) + 1
    max_bytes = int(mib_cap * 1024 * 1024 * PER_FILE_SAFETY)
    estimated = max(1, max_bytes // max(row_bytes, 1))
    return min(requested_per_file, estimated)


def auto_complexity_window(per_file, max_complexity=3):
    """Leave enough bounded-attempt budget to visit every complexity tier.

    The inner generator's default attempt budget is roughly ``per_file*100``.
    Its global 2,000-proposal novelty window can exceed that budget for small
    smoke runs, falsely declaring saturation at tier 0. Bound the window only
    when needed so a controlled-saturation sweep can reach all configured tiers.
    """
    attempt_budget = max(per_file * 100, per_file + 100)
    tiers = max(1, int(max_complexity) + 1)
    return min(2000, max(1, attempt_budget // tiers))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-topic candidate generation (one dir per family).")
    ap.add_argument("--out", default="output", help="Root output dir (default: output)")
    row_mode = ap.add_mutually_exclusive_group()
    row_mode.add_argument(
        "--per-file",
        type=_positive_int,
        default=None,
        help=(
            "Uniform positive candidate count requested per file "
            f"(default: {DEFAULT_PER_FILE})"
        ),
    )
    row_mode.add_argument(
        "--family-rows",
        action="append",
        type=_family_row_spec,
        help=(
            "Exact FAMILY_INDEX=ROWS completeness entry; repeat once for every "
            "family selected by --start/--end. This mode produces one full "
            "shard per family and fails instead of publishing saturation."
        ),
    )
    ap.add_argument(
        "--files-per-topic",
        type=_nonnegative_int,
        default=0,
        help=(
            "Maximum full candidate shards generated per family; 0 keeps the "
            "historical MiB/saturation-driven behavior (default: 0). Use 1 "
            "with --no-structural-saturation for an exact uniform composite "
            "admission sweep."
        ),
    )
    ap.add_argument("--mib-per-topic", type=_bounded_positive_mib,
                    default=MAX_MIB_PER_TOPIC,
                    help="Size cap per topic in MiB (default and max: 256)")
    ap.add_argument("--start", type=_nonnegative_int, default=0,
                    help="First family index to process (resume)")
    ap.add_argument("--end", type=_nonnegative_int, default=None,
                    help="One past the last family index (exclusive); enables sharding across "
                         "parallel runs. Default: all families.")
    ap.add_argument("--auto-complexity", action=argparse.BooleanOptionalAction, default=True,
                    help="Pass --auto-complexity to the inner generator so phase-2 tiered families "
                         "escalate through their 4 structural tiers (phase-1 families ignore it). "
                         "On by default for diverse fresh gens; --no-auto-complexity to disable.")
    ap.add_argument(
        "--structural-saturation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat bounded normalized-skeleton exhaustion as a successful, "
             "terminal partial shard and continue to the next family (default: "
             "enabled). Use --no-structural-saturation to require every family "
             "to fill the requested row count.",
    )
    args = ap.parse_args(argv)

    gen = os.path.join(_HERE, "generate_candidates.py")
    n = len(FAMILIES)
    uniform_per_file = (
        DEFAULT_PER_FILE if args.per_file is None and args.family_rows is None
        else args.per_file
    )
    try:
        end = validate_generation_bounds(
            start=args.start,
            end=args.end,
            per_file=uniform_per_file if uniform_per_file is not None else 1,
            mib_per_topic=args.mib_per_topic,
            family_count=n,
        )
        family_row_plan = resolve_family_row_plan(
            args.family_rows,
            start=args.start,
            end=end,
            family_count=n,
        )
        if family_row_plan is not None and args.files_per_topic not in (0, 1):
            raise ValueError(
                "--family-rows permits only --files-per-topic 1 (or omitted)"
            )
    except ValueError as exc:
        ap.error(str(exc))
    maximum_bytes = int(args.mib_per_topic * 1024 * 1024)
    requested_rows = {
        family_index: (
            family_row_plan[family_index]
            if family_row_plan is not None
            else uniform_per_file
        )
        for family_index in range(args.start, end)
    }
    capped_rows = {
        family_index: capped_per_file(
            family_index, requested_rows[family_index], args.mib_per_topic
        )
        for family_index in range(args.start, end)
    }
    if family_row_plan is not None:
        reduced = [
            family_index
            for family_index in range(args.start, end)
            if capped_rows[family_index] != requested_rows[family_index]
        ]
        if reduced:
            ap.error(
                "exact family row plan exceeds conservative per-topic byte "
                "budget for family indices " + ",".join(map(str, reduced))
            )
    for i in range(args.start, end):
        topic = FAMILIES[i](i)["topic"]  # topic is constant per family
        out_dir = os.path.join(args.out, f"topic_{i:03d}_{slug(topic)}")
        per_file = capped_rows[i]
        print(
            f"=== [{i + 1}/{n}] family {i}: {topic} -> {out_dir} "
            f"(per_file={per_file}, cap={args.mib_per_topic:.1f} MiB) ===",
            flush=True,
        )
        cmd = [sys.executable, gen, "--out", out_dir, "--family-index", str(i),
               "--per-file", str(per_file), "--max-mib", str(args.mib_per_topic)]
        files_per_topic = 1 if family_row_plan is not None else args.files_per_topic
        if files_per_topic > 0:
            cmd.extend(["--max-files", str(files_per_topic)])
        if args.auto_complexity:
            cmd.append("--auto-complexity")
        if args.structural_saturation and family_row_plan is None:
            cmd.extend([
                "--allow-structural-saturation",
                "--complexity-window", str(auto_complexity_window(per_file)),
            ])
        elif args.auto_complexity and family_row_plan is not None:
            # Small exact finite-family shards need bounded tier escalation even
            # though a saturation marker would violate their completeness plan.
            cmd.extend([
                "--complexity-window", str(auto_complexity_window(per_file)),
            ])
        try:
            proc, actual_bytes = run_capped_generator(
                cmd, out_dir, maximum_bytes
            )
        except TopicCapExceeded as exc:
            print(f"ERROR: family {i}: {exc}", file=sys.stderr, flush=True)
            return CAP_EXCEEDED_EXIT
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"ERROR: family {i} staging/publication failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return 1
        if proc.returncode != 0:
            print(
                f"ERROR: family {i} generator failed with exit {proc.returncode}",
                file=sys.stderr,
                flush=True,
            )
            return proc.returncode
        print(
            f"published family {i}: {actual_bytes} bytes "
            f"(ceiling {maximum_bytes} bytes)",
            flush=True,
        )
    print(f"SHARD DONE ({args.start}..{end})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
