#!/usr/bin/env python3
"""Read-only admission snapshots for one strict-C generation root.

This module is deliberately narrower than ``admit_output_candidates.py``.  It
proves that one producer root is a complete, current, immutable source
snapshot; it does not run the C verifier or publish a verified dataset.  This
phase accepts full candidate shards only.  Terminal target/saturation markers
and external duplicate roots fail closed until their snapshot replay is added.

Callers must hold ``generation_root_admission_lock`` while validating and while
materializing rows.  Candidate paths are read exactly once.  Materialization
uses private, lease-bound canonical snapshots and never reopens a source path.

The trust boundary includes this admission module, ``generate_candidates``, and
the registered family callable objects.  Root files, returned capability
objects, and concurrent registry membership drift are hostile inputs; arbitrary
same-process mutation of validator code, module globals, or a family function's
``__code__`` is not.  Such an actor could replace the validator itself.  The
captured family tuple and fallback-policy membership below seal those two
dispatch inputs only, while endpoint source digests detect persistent
callable/source drift.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import threading
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, NamedTuple, Tuple

import generate_candidates as candidate_generator


MAX_DIRECTORY_ENTRIES = 100_100
MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_STATE_BYTES = 16 * 1024 * 1024
MAX_LAYOUT_MARKER_BYTES = 64
MAX_CANDIDATE_ROW_BYTES = 1 * 1024 * 1024
MAX_CANDIDATE_SHARD_BYTES = 512 * 1024 * 1024
MAX_CANDIDATES_PER_SHARD = 100_000
MAX_SHARDS = 10_000
MAX_EFFECTIVE_ATTEMPTS_PER_SHARD = 5_000_000
MAX_ROOT_EFFECTIVE_ATTEMPTS = 5_000_000
MAX_ROOT_CANDIDATE_ROWS = 100_000
MAX_ROOT_CANDIDATE_BYTES = 512 * 1024 * 1024
MAX_COMPLEXITY_LEVEL = 3
MAX_COMPLEXITY_WINDOW = 100_000

# Composite admission deliberately has one global budget, rather than allowing
# each family root to consume the single-root maximum independently.  Metadata
# inventory is completed for every locked root before any candidate shard is
# opened, so an oversized 151-root input cannot allocate a partial snapshot.
MAX_COMPOSITE_DIRECTORY_ENTRIES = 100_000
MAX_COMPOSITE_SHARDS = 10_000
MAX_COMPOSITE_CANDIDATE_ROWS = 100_000
MAX_COMPOSITE_CANDIDATE_BYTES = 512 * 1024 * 1024
MAX_COMPOSITE_CANONICAL_BYTES = 512 * 1024 * 1024
MAX_COMPOSITE_EFFECTIVE_ATTEMPTS = 5_000_000
MAX_COMPOSITE_METADATA_BYTES = 64 * 1024 * 1024
MAX_COMPOSITE_PARENT_ENTRIES = 100_000
MAX_COMPOSITE_PROVENANCE_BYTES = 16 * 1024 * 1024

ROOT_PROVENANCE_SCHEMA = "strict-c-generation-admission-root-v1"
COMPOSITE_PROVENANCE_SCHEMA = "strict-c-generation-admission-composite-v1"
COMPOSITE_SCHEDULER = "family-index-round-robin-v1"

_LEASE_TOKEN = object()
_VALIDATED_TOKEN = object()
_COMPOSITE_TOKEN = object()
_CANDIDATE_NAME = re.compile(r"candidates_([0-9]+)\.jsonl")


class StrictCGenerationAdmissionError(RuntimeError):
    """A generation root cannot be trusted as an admission source."""


@dataclass(frozen=True, slots=True)
class _GenerationRootLease:
    directory: Path
    parent_directory: Path
    _token: Any


@dataclass(frozen=True)
class _CandidateRowSnapshot:
    line_number: int
    canonical_json: str
    sha256: str
    structural_key: str
    root_nonce: Any
    token: Any


@dataclass(frozen=True)
class _CandidateShardSnapshot:
    index: int
    path: Path
    sha256: str
    semantic_sha256: str
    size: int
    rows: Tuple[_CandidateRowSnapshot, ...]
    root_nonce: Any
    token: Any


@dataclass(frozen=True)
class _ValidatedGenerationRoot:
    output_dir: Path
    generation_contract_json: str
    manifest_json: str
    state_json: str
    provenance_json: str
    shards: Tuple[_CandidateShardSnapshot, ...]
    lease: _GenerationRootLease
    nonce: Any
    token: Any


@dataclass(frozen=True)
class _RootInventory:
    directory_identity: tuple[int, ...]
    entries: Tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class _PreflightGenerationRoot:
    output_dir: Path
    lease: _GenerationRootLease
    inventory: _RootInventory
    manifest_raw: bytes
    manifest: Mapping[str, Any]
    contract: Mapping[str, Any]
    contract_sha256: str
    state_raw: bytes
    state: Mapping[str, Any]
    indexed: Tuple[tuple[int, str], ...]
    source_sha256: str
    candidate_rows: int
    candidate_bytes: int
    effective_attempts: int


@dataclass
class _CanonicalByteBudget:
    maximum: int
    consumed: int = 0

    def consume(self, size: int) -> None:
        if size > self.maximum - self.consumed:
            raise StrictCGenerationAdmissionError(
                "composite canonical candidate-byte total exceeds the global "
                "limit"
            )
        self.consumed += size


@dataclass(frozen=True, slots=True)
class _CompositeGenerationSnapshot:
    family_count: int
    row_count: int
    composite_provenance_sha256: str


@dataclass(frozen=True, slots=True)
class _CompositeCandidateRow:
    ordinal: int
    family_index: int
    shard_index: int
    line_number: int
    sha256: str


class _LeaseAuthority(NamedTuple):
    instance: _GenerationRootLease
    directory: Path
    parent_directory: Path
    parent_descriptor: int
    directory_descriptor: int
    lock_descriptor: int
    parent_identity: Tuple[int, int]
    directory_identity: Tuple[int, int]
    lock_identity: Tuple[int, int]
    token: Any
    pid: int


class _ShardAuthority(NamedTuple):
    instance: _CandidateShardSnapshot
    root_id: int
    index: int
    path: Path
    sha256: str
    semantic_sha256: str
    size: int
    rows: Tuple[_CandidateRowSnapshot, ...]
    row_ids: Tuple[int, ...]
    root_nonce: Any
    token: Any
    pid: int


class _RootAuthority(NamedTuple):
    instance: _ValidatedGenerationRoot
    output_dir: Path
    generation_contract_json: str
    manifest_json: str
    state_json: str
    provenance_json: str
    shards: Tuple[_CandidateShardSnapshot, ...]
    ordered_shard_ids: Tuple[int, ...]
    ordered_row_ids: Tuple[int, ...]
    lease: _GenerationRootLease
    nonce: Any
    token: Any
    pid: int


class _RowAuthority(NamedTuple):
    instance: _CandidateRowSnapshot
    root_id: int
    shard_id: int
    line_number: int
    canonical_json: str
    sha256: str
    structural_key: str
    root_nonce: Any
    token: Any
    pid: int


class _CompositeAuthority(NamedTuple):
    instance: _CompositeGenerationSnapshot
    family_count: int
    row_count: int
    composite_provenance_sha256: str
    provenance_json: str
    roots: Tuple[_ValidatedGenerationRoot, ...]
    leases: Tuple[_GenerationRootLease, ...]
    inventories: Tuple[_RootInventory, ...]
    family_registry: Tuple[Any, ...]
    fallback_policy: Tuple[str, ...]
    global_source_sha256: str
    row_handles: Tuple[_CompositeCandidateRow, ...]
    ordered_row_ids: Tuple[int, ...]
    token: Any
    pid: int


class _CompositeRowAuthority(NamedTuple):
    instance: _CompositeCandidateRow
    composite_id: int
    root: _ValidatedGenerationRoot
    lease: _GenerationRootLease
    row: _CandidateRowSnapshot
    origin_json: str
    ordinal: int
    family_index: int
    shard_index: int
    line_number: int
    sha256: str
    token: Any
    pid: int


# Tokens prevent accidental construction; these exact-identity registries prevent
# copied dataclasses (for example, dataclasses.replace()) from authenticating.
# Tuple authorities keep original immutable field references separately, so even
# object.__setattr__ cannot turn a registered public object into forged authority.
# Strong references prevent object-id reuse for the lifetime of a lease.
_ACTIVE_LEASES: dict[int, _LeaseAuthority] = {}
_ACTIVE_ROOTS: dict[int, _RootAuthority] = {}
_ACTIVE_SHARDS: dict[int, _ShardAuthority] = {}
_ACTIVE_ROWS: dict[int, _RowAuthority] = {}
_LEASE_ROOT_IDS: dict[int, set[int]] = {}
_ROOT_SHARD_IDS: dict[int, set[int]] = {}
_ROOT_ROW_IDS: dict[int, set[int]] = {}
_VALIDATING_LEASE_IDS: set[int] = set()
_ACTIVE_COMPOSITES: dict[int, _CompositeAuthority] = {}
_ACTIVE_COMPOSITE_ROWS: dict[int, _CompositeRowAuthority] = {}
_COMPOSITE_ROW_IDS: dict[int, set[int]] = {}
_REGISTRY_LOCK = threading.RLock()
_PROCESS_ID = os.getpid()


def _clear_authorities_after_fork() -> None:
    """Drop inherited capabilities without unlocking the parent's OFDs."""
    global _REGISTRY_LOCK, _PROCESS_ID
    descriptors: set[int] = set()
    for authority in tuple(_ACTIVE_LEASES.values()):
        descriptors.update(
            (
                authority.parent_descriptor,
                authority.directory_descriptor,
                authority.lock_descriptor,
            )
        )
    for descriptor in descriptors:
        try:
            # Do not issue LOCK_UN: inherited flock state belongs to the shared
            # open-file description and must remain owned by the parent.
            os.close(descriptor)
        except OSError:
            pass
    _ACTIVE_COMPOSITE_ROWS.clear()
    _ACTIVE_COMPOSITES.clear()
    _COMPOSITE_ROW_IDS.clear()
    _ACTIVE_ROWS.clear()
    _ACTIVE_SHARDS.clear()
    _ACTIVE_ROOTS.clear()
    _ACTIVE_LEASES.clear()
    _ROOT_ROW_IDS.clear()
    _ROOT_SHARD_IDS.clear()
    _LEASE_ROOT_IDS.clear()
    _VALIDATING_LEASE_IDS.clear()
    _REGISTRY_LOCK = threading.RLock()
    _PROCESS_ID = os.getpid()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_authorities_after_fork)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> Any:
    raise ValueError(f"non-finite JSON value {value!r}")


def _strict_json(raw: bytes, *, description: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except (
        RecursionError,
        UnicodeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        raise StrictCGenerationAdmissionError(
            f"{description} is malformed: {exc}"
        ) from exc


def _capture_fallback_policy() -> Tuple[str, ...]:
    try:
        return candidate_generator.capture_testpoint_fallback_policy()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            f"testpoint fallback policy cannot be snapshotted: {exc}"
        ) from exc


def _identity(info: os.stat_result) -> Tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _stable_file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_nlink),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    )


def _canonical_directory(path: Path | str) -> tuple[Path, Path, str]:
    absolute = os.path.abspath(os.fspath(path))
    name = os.path.basename(os.path.normpath(absolute))
    if name in {"", ".", ".."}:
        raise StrictCGenerationAdmissionError(
            "generation root must name a child directory"
        )
    parent = Path(os.path.realpath(os.path.dirname(absolute) or "."))
    return parent / name, parent, name


def _directory_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )


def _file_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )


def _require_live_lease(
    output_dir: Path | str, lease: Any
) -> _LeaseAuthority:
    with _REGISTRY_LOCK:
        authority = _ACTIVE_LEASES.get(id(lease))
        if (
            type(lease) is not _GenerationRootLease
            or authority is None
            or authority.instance is not lease
            or lease.directory is not authority.directory
            or lease.parent_directory is not authority.parent_directory
            or lease._token is not authority.token
            or authority.token is not _LEASE_TOKEN
            or authority.pid != os.getpid()
            or authority.pid != _PROCESS_ID
        ):
            raise StrictCGenerationAdmissionError(
                "a live generation_root_admission_lock lease is required"
            )
        requested, _, _ = _canonical_directory(output_dir)
        if requested != authority.directory:
            raise StrictCGenerationAdmissionError(
                "generation root lease does not match the requested path"
            )
        try:
            # Reasserting the same lock mode is harmless for the original open
            # file description and proves that the authority still owns it.
            fcntl.flock(
                authority.lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB
            )
            parent_fd_info = os.fstat(authority.parent_descriptor)
            directory_fd_info = os.fstat(authority.directory_descriptor)
            lock_fd_info = os.fstat(authority.lock_descriptor)
            parent_path_info = os.stat(
                authority.parent_directory, follow_symlinks=False
            )
            directory_entry_info = os.stat(
                authority.directory.name,
                dir_fd=authority.parent_descriptor,
                follow_symlinks=False,
            )
            lock_entry_info = os.stat(
                candidate_generator.GENERATION_PUBLICATION_LOCK_NAME,
                dir_fd=authority.directory_descriptor,
                follow_symlinks=False,
            )
        except (BlockingIOError, OSError) as exc:
            raise StrictCGenerationAdmissionError(
                "generation root or lock changed during the active lease"
            ) from exc
        if not (
            stat.S_ISDIR(directory_fd_info.st_mode)
            and stat.S_ISDIR(directory_entry_info.st_mode)
            and stat.S_ISREG(lock_fd_info.st_mode)
            and stat.S_ISREG(lock_entry_info.st_mode)
            and lock_fd_info.st_nlink == 1
            and lock_entry_info.st_nlink == 1
            and _identity(parent_fd_info) == authority.parent_identity
            and _identity(parent_path_info) == authority.parent_identity
            and _identity(directory_fd_info) == authority.directory_identity
            and _identity(directory_entry_info) == authority.directory_identity
            and _identity(lock_fd_info) == authority.lock_identity
            and _identity(lock_entry_info) == authority.lock_identity
        ):
            raise StrictCGenerationAdmissionError(
                "generation root or lock identity changed during the active lease"
            )
        return authority


def _cleanup_lease_registries(lease: _GenerationRootLease) -> None:
    lease_id = id(lease)
    with _REGISTRY_LOCK:
        for composite_id, composite in tuple(_ACTIVE_COMPOSITES.items()):
            if any(bound is lease for bound in composite.leases):
                for row_id in _COMPOSITE_ROW_IDS.pop(composite_id, set()):
                    _ACTIVE_COMPOSITE_ROWS.pop(row_id, None)
                _ACTIVE_COMPOSITES.pop(composite_id, None)
        _VALIDATING_LEASE_IDS.discard(lease_id)
        for root_id in _LEASE_ROOT_IDS.pop(lease_id, set()):
            for shard_id in _ROOT_SHARD_IDS.pop(root_id, set()):
                _ACTIVE_SHARDS.pop(shard_id, None)
            for row_id in _ROOT_ROW_IDS.pop(root_id, set()):
                _ACTIVE_ROWS.pop(row_id, None)
            _ACTIVE_ROOTS.pop(root_id, None)
        _ACTIVE_LEASES.pop(lease_id, None)


def _register_validated_root(
    validated: _ValidatedGenerationRoot,
) -> _ValidatedGenerationRoot:
    with _REGISTRY_LOCK:
        lease_authority = _require_live_lease(
            validated.output_dir, validated.lease
        )
        lease = lease_authority.instance
        if _LEASE_ROOT_IDS.get(id(lease)):
            raise StrictCGenerationAdmissionError(
                "a generation root may be validated only once per active lease"
            )
        root_id = id(validated)
        row_ids: set[int] = set()
        shard_ids: set[int] = set()
        ordered_row_ids: list[int] = []
        ordered_shard_ids: list[int] = []
        shard_authorities: list[_ShardAuthority] = []
        row_records: list[tuple[_CandidateRowSnapshot, int]] = []
        for shard in validated.shards:
            shard_id = id(shard)
            if shard_id in shard_ids or shard_id in _ACTIVE_SHARDS:
                raise StrictCGenerationAdmissionError(
                    "validated candidate shard identity is not unique"
                )
            shard_ids.add(shard_id)
            ordered_shard_ids.append(shard_id)
            shard_row_ids: list[int] = []
            for row in shard.rows:
                row_id = id(row)
                if row_id in row_ids or row_id in _ACTIVE_ROWS:
                    raise StrictCGenerationAdmissionError(
                        "validated candidate snapshot identity is not unique"
                    )
                row_ids.add(row_id)
                ordered_row_ids.append(row_id)
                shard_row_ids.append(row_id)
                row_records.append((row, shard_id))
            shard_authorities.append(
                _ShardAuthority(
                    instance=shard,
                    root_id=root_id,
                    index=shard.index,
                    path=shard.path,
                    sha256=shard.sha256,
                    semantic_sha256=shard.semantic_sha256,
                    size=shard.size,
                    rows=shard.rows,
                    row_ids=tuple(shard_row_ids),
                    root_nonce=shard.root_nonce,
                    token=shard.token,
                    pid=os.getpid(),
                )
            )
        if root_id in _ACTIVE_ROOTS:
            raise StrictCGenerationAdmissionError(
                "validated generation root identity is not unique"
            )
        _ACTIVE_ROOTS[root_id] = _RootAuthority(
            instance=validated,
            output_dir=validated.output_dir,
            generation_contract_json=validated.generation_contract_json,
            manifest_json=validated.manifest_json,
            state_json=validated.state_json,
            provenance_json=validated.provenance_json,
            shards=validated.shards,
            ordered_shard_ids=tuple(ordered_shard_ids),
            ordered_row_ids=tuple(ordered_row_ids),
            lease=validated.lease,
            nonce=validated.nonce,
            token=validated.token,
            pid=os.getpid(),
        )
        _ROOT_SHARD_IDS[root_id] = shard_ids
        _ROOT_ROW_IDS[root_id] = row_ids
        _LEASE_ROOT_IDS.setdefault(id(lease), set()).add(root_id)
        for shard_authority in shard_authorities:
            _ACTIVE_SHARDS[id(shard_authority.instance)] = shard_authority
        for row, shard_id in row_records:
            _ACTIVE_ROWS[id(row)] = _RowAuthority(
                instance=row,
                root_id=root_id,
                shard_id=shard_id,
                line_number=row.line_number,
                canonical_json=row.canonical_json,
                sha256=row.sha256,
                structural_key=row.structural_key,
                root_nonce=row.root_nonce,
                token=row.token,
                pid=os.getpid(),
            )
        return validated


@contextlib.contextmanager
def generation_root_admission_lock(
    output_dir: Path | str, *, blocking: bool = False
) -> Iterator[_GenerationRootLease]:
    """Hold a read-only, inode-stable lease on an existing generation root.

    The root and its generator lock file must already exist.  No directory or
    lock file is created.  Admission defaults to nonblocking acquisition so it
    never races or waits behind a live producer.
    """
    if not isinstance(blocking, bool):
        raise TypeError("blocking must be bool")
    directory, parent, name = _canonical_directory(output_dir)
    owner_pid = os.getpid()
    parent_fd = directory_fd = lock_fd = None
    lease: _GenerationRootLease | None = None
    try:
        try:
            parent_fd = os.open(parent, _directory_flags())
            try:
                entry_info = os.stat(
                    name, dir_fd=parent_fd, follow_symlinks=False
                )
            except FileNotFoundError as exc:
                raise StrictCGenerationAdmissionError(
                    f"generation root does not exist: {directory}"
                ) from exc
            if not stat.S_ISDIR(entry_info.st_mode):
                raise StrictCGenerationAdmissionError(
                    f"generation root must be a real directory: {directory}"
                )
            directory_fd = os.open(name, _directory_flags(), dir_fd=parent_fd)
            directory_info = os.fstat(directory_fd)
            if (
                not stat.S_ISDIR(directory_info.st_mode)
                or _identity(directory_info) != _identity(entry_info)
            ):
                raise StrictCGenerationAdmissionError(
                    f"generation root changed during acquisition: {directory}"
                )
            lock_name = candidate_generator.GENERATION_PUBLICATION_LOCK_NAME
            try:
                lock_fd = os.open(lock_name, _file_flags(), dir_fd=directory_fd)
            except FileNotFoundError as exc:
                raise StrictCGenerationAdmissionError(
                    f"generation root has no existing producer lock: {directory}"
                ) from exc
            lock_info = os.fstat(lock_fd)
            lock_entry_info = os.stat(
                lock_name, dir_fd=directory_fd, follow_symlinks=False
            )
            if not (
                stat.S_ISREG(lock_info.st_mode)
                and stat.S_ISREG(lock_entry_info.st_mode)
                and lock_info.st_nlink == 1
                and lock_entry_info.st_nlink == 1
                and _identity(lock_info) == _identity(lock_entry_info)
            ):
                raise StrictCGenerationAdmissionError(
                    "generation producer lock must be a private regular file: "
                    f"{directory}"
                )
            operation = fcntl.LOCK_EX
            if not blocking:
                operation |= fcntl.LOCK_NB
            try:
                fcntl.flock(lock_fd, operation)
            except BlockingIOError as exc:
                raise StrictCGenerationAdmissionError(
                    "another strict-C generator owns the output root: "
                    f"{directory}"
                ) from exc
            parent_info = os.fstat(parent_fd)
            lease = _GenerationRootLease(
                directory=directory,
                parent_directory=parent,
                _token=_LEASE_TOKEN,
            )
            with _REGISTRY_LOCK:
                _ACTIVE_LEASES[id(lease)] = _LeaseAuthority(
                    instance=lease,
                    directory=lease.directory,
                    parent_directory=lease.parent_directory,
                    parent_descriptor=parent_fd,
                    directory_descriptor=directory_fd,
                    lock_descriptor=lock_fd,
                    parent_identity=_identity(parent_info),
                    directory_identity=_identity(directory_info),
                    lock_identity=_identity(lock_info),
                    token=lease._token,
                    pid=os.getpid(),
                )
                _LEASE_ROOT_IDS[id(lease)] = set()
            _require_live_lease(directory, lease)
        except StrictCGenerationAdmissionError:
            raise
        except OSError as exc:
            raise StrictCGenerationAdmissionError(
                "cannot establish read-only generation root lease for "
                f"{directory}: {exc}"
            ) from exc
        yield lease
    finally:
        if os.getpid() == owner_pid:
            if lease is not None:
                _cleanup_lease_registries(lease)
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
            if directory_fd is not None:
                try:
                    os.close(directory_fd)
                except OSError:
                    pass
            if parent_fd is not None:
                try:
                    os.close(parent_fd)
                except OSError:
                    pass


@contextlib.contextmanager
def _leased_regular_reader(
    output_dir: Path | str,
    lease: Any,
    name: str,
    *,
    expected_identity: tuple[int, ...],
    maximum_bytes: int,
    description: str,
) -> Iterator[tuple[Any, os.stat_result]]:
    held = _require_live_lease(output_dir, lease)
    if os.path.basename(name) != name or name in {"", ".", ".."}:
        raise StrictCGenerationAdmissionError(
            f"{description} name is not a safe root entry"
        )
    fd = None
    handle = None
    try:
        fd = os.open(name, _file_flags(), dir_fd=held.directory_descriptor)
        opened = os.fstat(fd)
        bound = os.stat(
            name,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
        if not (
            stat.S_ISREG(opened.st_mode)
            and stat.S_ISREG(bound.st_mode)
            and opened.st_nlink == 1
            and bound.st_nlink == 1
            and _identity(opened) == _identity(bound)
        ):
            raise StrictCGenerationAdmissionError(
                f"{description} must be a private regular file: {name}"
            )
        before = _stable_file_identity(opened)
        if (
            before != expected_identity
            or _stable_file_identity(bound) != expected_identity
        ):
            raise StrictCGenerationAdmissionError(
                f"{description} changed before being snapshotted: {name}"
            )
        if opened.st_size > maximum_bytes:
            raise StrictCGenerationAdmissionError(
                f"{description} exceeds {maximum_bytes} bytes: {name}"
            )
        handle = os.fdopen(os.dup(fd), "rb")
        yield handle, opened
        handle.close()
        handle = None
        after = os.fstat(fd)
        rebound = os.stat(
            name,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
        if (
            _stable_file_identity(after) != before
            or _stable_file_identity(rebound) != before
        ):
            raise StrictCGenerationAdmissionError(
                f"{description} changed while being snapshotted: {name}"
            )
        _require_live_lease(output_dir, held.instance)
    except StrictCGenerationAdmissionError:
        raise
    except OSError as exc:
        raise StrictCGenerationAdmissionError(
            f"cannot read {description} {name}: {exc}"
        ) from exc
    finally:
        if handle is not None:
            handle.close()
        if fd is not None:
            os.close(fd)


def _leased_read_bytes(
    output_dir: Path | str,
    lease: Any,
    name: str,
    *,
    expected_identity: tuple[int, ...],
    maximum_bytes: int,
    description: str,
) -> bytes:
    with _leased_regular_reader(
        output_dir,
        lease,
        name,
        expected_identity=expected_identity,
        maximum_bytes=maximum_bytes,
        description=description,
    ) as (handle, _):
        raw = handle.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise StrictCGenerationAdmissionError(
            f"{description} exceeds {maximum_bytes} bytes: {name}"
        )
    return raw


def _capture_inventory_entries(
    held: _LeaseAuthority, names: list[str]
) -> Tuple[tuple[str, tuple[int, ...]], ...]:
    entries: list[tuple[str, tuple[int, ...]]] = []
    for name in sorted(names):
        try:
            info = os.stat(
                name,
                dir_fd=held.directory_descriptor,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise StrictCGenerationAdmissionError(
                f"generation root entry changed during inventory: {name}"
            ) from exc
        if not stat.S_ISREG(info.st_mode):
            raise StrictCGenerationAdmissionError(
                f"generation root contains a symlink or special entry: {name}"
            )
        if info.st_nlink != 1:
            raise StrictCGenerationAdmissionError(
                f"generation root entry is not privately linked: {name}"
            )
        entries.append((name, _stable_file_identity(info)))
    return tuple(entries)


def _bounded_directory_names(
    held: _LeaseAuthority, *, maximum_entries: int | None = None
) -> list[str]:
    """Enumerate at most the configured number of root entry names."""
    if maximum_entries is None:
        maximum_entries = MAX_DIRECTORY_ENTRIES
    if (
        type(maximum_entries) is not int
        or maximum_entries < 1
        or maximum_entries > MAX_DIRECTORY_ENTRIES
    ):
        raise StrictCGenerationAdmissionError(
            "generation root directory-entry budget is invalid or exhausted"
        )
    names: list[str] = []
    try:
        with os.scandir(held.directory_descriptor) as entries:
            for entry in entries:
                if len(names) >= maximum_entries:
                    raise StrictCGenerationAdmissionError(
                        "generation root exceeds the directory-entry limit"
                    )
                names.append(entry.name)
    except StrictCGenerationAdmissionError:
        raise
    except OSError as exc:
        raise StrictCGenerationAdmissionError(
            f"cannot enumerate generation root {held.directory}: {exc}"
        ) from exc
    return names


def _leased_inventory(
    output_dir: Path | str,
    lease: Any,
    *,
    maximum_entries: int | None = None,
) -> _RootInventory:
    held = _require_live_lease(output_dir, lease)
    try:
        directory_before = _stable_file_identity(
            os.fstat(held.directory_descriptor)
        )
        names_before = _bounded_directory_names(
            held, maximum_entries=maximum_entries
        )
    except OSError as exc:
        raise StrictCGenerationAdmissionError(
            f"cannot enumerate generation root {held.directory}: {exc}"
        ) from exc
    first_entries = _capture_inventory_entries(held, names_before)
    try:
        names_after = _bounded_directory_names(
            held, maximum_entries=maximum_entries
        )
        second_entries = _capture_inventory_entries(held, names_after)
        directory_after = _stable_file_identity(
            os.fstat(held.directory_descriptor)
        )
    except OSError as exc:
        raise StrictCGenerationAdmissionError(
            f"cannot complete stable inventory for {held.directory}: {exc}"
        ) from exc
    if (
        directory_before != directory_after
        or first_entries != second_entries
    ):
        raise StrictCGenerationAdmissionError(
            "generation root changed during stable inventory"
        )
    _require_live_lease(output_dir, held.instance)
    return _RootInventory(
        directory_identity=directory_after,
        entries=second_entries,
    )


def _validate_manifest(
    payload: Any,
    *,
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
) -> tuple[dict[str, Any], str]:
    expected = {
        "schema_version",
        "kind",
        "generation_contract",
        "generation_contract_sha256",
        "manifest_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise StrictCGenerationAdmissionError(
            "generation request manifest has an unexpected schema"
        )
    unsigned = dict(payload)
    manifest_sha256 = unsigned.pop("manifest_sha256", None)
    contract = payload.get("generation_contract")
    contract_sha256 = payload.get("generation_contract_sha256")
    if not (
        payload.get("schema_version") == 1
        and payload.get("kind") == "strict_c_generation_run"
        and candidate_generator._valid_generation_request(contract)
        and contract.get("target_unique_skeletons") == 0
        and contract_sha256 == _canonical_json_sha256(contract)
        and manifest_sha256 == _canonical_json_sha256(unsigned)
    ):
        raise StrictCGenerationAdmissionError(
            "generation request manifest is malformed or self-hash-invalid"
        )
    family_index = contract["family_index"]
    if family_index is None:
        expected_module = "<mixed-registry>"
        expected_name = "<all-families>"
    else:
        if not 0 <= family_index < len(family_registry):
            raise StrictCGenerationAdmissionError(
                "generation request family index is not in the current registry"
            )
        family = family_registry[family_index]
        expected_module = str(getattr(family, "__module__", "<unknown>"))
        expected_name = str(getattr(family, "__name__", repr(family)))
    current_source_sha256 = candidate_generator.generation_source_sha256(
        family_index,
        family_registry=family_registry,
        fallback_policy=fallback_policy,
    )
    if not (
        contract["family_module"] == expected_module
        and contract["family_name"] == expected_name
        and contract["generation_source_sha256"] == current_source_sha256
        and contract["effective_attempt_stride"]
        == candidate_generator._effective_attempt_stride(
            contract["per_file"],
            contract["configured_max_candidate_attempts"],
        )
    ):
        raise StrictCGenerationAdmissionError(
            "generation request no longer matches the current family registry, "
            "generator source, or attempt-stride policy"
        )
    if contract["external_dupe_roots"]:
        raise StrictCGenerationAdmissionError(
            "single-root admission snapshots do not yet support external "
            "duplicate roots"
        )
    empty_structural_sha = candidate_generator._structural_state_sha256(())
    if contract["external_skeletons_sha256"] != empty_structural_sha:
        raise StrictCGenerationAdmissionError(
            "empty external duplicate-root state has a nonempty digest"
        )
    if contract["per_file"] > MAX_CANDIDATES_PER_SHARD:
        raise StrictCGenerationAdmissionError(
            "generation request per-file count exceeds the admission limit"
        )
    if (
        contract["configured_max_candidate_attempts"]
        > MAX_EFFECTIVE_ATTEMPTS_PER_SHARD
        or contract["effective_attempt_stride"]
        > MAX_EFFECTIVE_ATTEMPTS_PER_SHARD
    ):
        raise StrictCGenerationAdmissionError(
            "generation request attempt count or effective stride exceeds the "
            "admission limit"
        )
    if contract["complexity_window"] > MAX_COMPLEXITY_WINDOW:
        raise StrictCGenerationAdmissionError(
            "generation request complexity window exceeds the admission limit"
        )
    if (
        contract["starting_complexity"] > MAX_COMPLEXITY_LEVEL
        or contract["max_complexity"] > MAX_COMPLEXITY_LEVEL
    ):
        raise StrictCGenerationAdmissionError(
            "generation request complexity level exceeds the supported range"
        )
    if not 0.0 <= float(contract["complexity_threshold"]) <= 1.0:
        raise StrictCGenerationAdmissionError(
            "generation request complexity threshold must be in [0, 1]"
        )
    if not 0.0 <= float(contract["max_topic_fraction"]) <= 1.0:
        raise StrictCGenerationAdmissionError(
            "generation request maximum topic fraction must be in [0, 1]"
        )
    return contract, current_source_sha256


def _validate_state(payload: Any, contract_sha256: str) -> dict[str, Any]:
    if not candidate_generator._valid_generation_state_payload(payload):
        raise StrictCGenerationAdmissionError(
            "generation state is malformed or self-hash-invalid"
        )
    if payload["generation_contract_sha256"] != contract_sha256:
        raise StrictCGenerationAdmissionError(
            "generation state does not bind the request manifest"
        )
    return payload


def _candidate_index(name: str) -> int | None:
    match = _CANDIDATE_NAME.fullmatch(name)
    if match is None:
        return None
    digits = match.group(1)
    if len(digits) > len(str(MAX_SHARDS)):
        raise StrictCGenerationAdmissionError(
            f"candidate shard index exceeds the admission limit: {name}"
        )
    try:
        index = int(digits)
    except (ValueError, RecursionError) as exc:
        raise StrictCGenerationAdmissionError(
            f"candidate shard index is malformed: {name}"
        ) from exc
    if index > MAX_SHARDS:
        raise StrictCGenerationAdmissionError(
            f"candidate shard index exceeds the admission limit: {name}"
        )
    if index < 1 or digits != f"{index:04d}":
        raise StrictCGenerationAdmissionError(
            f"noncanonical candidate shard filename: {name}"
        )
    return index


def _snapshot_candidate_shard(
    output_dir: Path,
    lease: _GenerationRootLease,
    *,
    index: int,
    name: str,
    expected_identity: tuple[int, ...],
    contract: Mapping[str, Any],
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
    root_nonce: Any,
    canonical_byte_budget: _CanonicalByteBudget | None = None,
) -> _CandidateShardSnapshot:
    rows: list[_CandidateRowSnapshot] = []
    byte_digest = hashlib.sha256()
    semantic_digest = hashlib.sha256()
    total_size = 0
    previous_local_index = index * contract["effective_attempt_stride"] - 1
    with _leased_regular_reader(
        output_dir,
        lease,
        name,
        expected_identity=expected_identity,
        maximum_bytes=MAX_CANDIDATE_SHARD_BYTES,
        description="candidate shard",
    ) as (handle, _):
        while True:
            encoded = handle.readline(MAX_CANDIDATE_ROW_BYTES + 1)
            if not encoded:
                break
            line_number = len(rows) + 1
            if len(encoded) > MAX_CANDIDATE_ROW_BYTES:
                raise StrictCGenerationAdmissionError(
                    f"candidate row exceeds the byte limit: {name}:{line_number}"
                )
            total_size += len(encoded)
            if total_size > MAX_CANDIDATE_SHARD_BYTES:
                raise StrictCGenerationAdmissionError(
                    f"candidate shard exceeds the byte limit: {name}"
                )
            if not encoded.endswith(b"\n"):
                raise StrictCGenerationAdmissionError(
                    f"candidate row is missing its final newline: "
                    f"{name}:{line_number}"
                )
            if not encoded.strip():
                raise StrictCGenerationAdmissionError(
                    f"candidate shard contains a blank row: {name}:{line_number}"
                )
            row = _strict_json(
                encoded,
                description=f"candidate row {name}:{line_number}",
            )
            if not isinstance(row, dict):
                raise StrictCGenerationAdmissionError(
                    f"candidate row must be an object: {name}:{line_number}"
                )
            try:
                previous_local_index = (
                    candidate_generator._validate_candidate_provenance_row(
                        row,
                        str(output_dir / name),
                        line_number,
                        index,
                        previous_local_index,
                        contract,
                        family_registry=family_registry,
                        fallback_policy=fallback_policy,
                    )
                )
                canonical = candidate_generator.canonical_candidate_bytes(row)
                structural_key = candidate_generator.code_skeleton(row["code"])
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise StrictCGenerationAdmissionError(
                    f"candidate deterministic provenance failed at "
                    f"{name}:{line_number}: {exc}"
                ) from exc
            if canonical_byte_budget is not None:
                canonical_byte_budget.consume(len(canonical))
            byte_digest.update(encoded)
            semantic_digest.update(len(canonical).to_bytes(8, "big"))
            semantic_digest.update(canonical)
            rows.append(
                _CandidateRowSnapshot(
                    line_number=line_number,
                    canonical_json=canonical.decode("utf-8"),
                    sha256=hashlib.sha256(canonical).hexdigest(),
                    structural_key=structural_key,
                    root_nonce=root_nonce,
                    token=_VALIDATED_TOKEN,
                )
            )
            if len(rows) > MAX_CANDIDATES_PER_SHARD:
                raise StrictCGenerationAdmissionError(
                    f"candidate shard exceeds the row limit: {name}"
                )
    if len(rows) != contract["per_file"]:
        raise StrictCGenerationAdmissionError(
            f"candidate shard is not full ({len(rows)}/{contract['per_file']}): "
            f"{name}"
        )
    return _CandidateShardSnapshot(
        index=index,
        path=output_dir / name,
        sha256=byte_digest.hexdigest(),
        semantic_sha256=semantic_digest.hexdigest(),
        size=total_size,
        rows=tuple(rows),
        root_nonce=root_nonce,
        token=_VALIDATED_TOKEN,
    )


def _require_validated_root(
    validated: Any, *, lease: Any
) -> _RootAuthority:
    authority = _ACTIVE_ROOTS.get(id(validated))
    if (
        not isinstance(validated, _ValidatedGenerationRoot)
        or authority is None
        or authority.instance is not validated
        or validated.output_dir is not authority.output_dir
        or (
            validated.generation_contract_json
            is not authority.generation_contract_json
        )
        or validated.manifest_json is not authority.manifest_json
        or validated.state_json is not authority.state_json
        or validated.provenance_json is not authority.provenance_json
        or validated.shards is not authority.shards
        or validated.lease is not authority.lease
        or authority.lease is not lease
        or validated.nonce is not authority.nonce
        or validated.token is not authority.token
        or authority.token is not _VALIDATED_TOKEN
        or authority.pid != os.getpid()
        or authority.pid != _PROCESS_ID
    ):
        raise StrictCGenerationAdmissionError(
            "a live, lease-bound validated generation root is required"
        )
    _require_live_lease(authority.output_dir, authority.lease)
    return authority


def _require_validated_shard(
    shard_id: int, *, root: _RootAuthority
) -> _ShardAuthority:
    authority = _ACTIVE_SHARDS.get(shard_id)
    if authority is None:
        raise StrictCGenerationAdmissionError(
            "validated candidate shard is no longer registered"
        )
    shard = authority.instance
    if (
        authority.root_id != id(root.instance)
        or not isinstance(shard, _CandidateShardSnapshot)
        or id(shard) != shard_id
        or type(shard.index) is not int
        or shard.index != authority.index
        or shard.path is not authority.path
        or shard.sha256 is not authority.sha256
        or shard.semantic_sha256 is not authority.semantic_sha256
        or type(shard.size) is not int
        or shard.size != authority.size
        or shard.rows is not authority.rows
        or shard.root_nonce is not authority.root_nonce
        or authority.root_nonce is not root.nonce
        or shard.token is not authority.token
        or authority.token is not _VALIDATED_TOKEN
        or authority.pid != os.getpid()
        or authority.pid != _PROCESS_ID
    ):
        raise StrictCGenerationAdmissionError(
            "validated candidate shard metadata was mutated"
        )
    return authority


def _require_validated_row(
    row: Any, *, root: _RootAuthority
) -> _RowAuthority:
    authority = _ACTIVE_ROWS.get(id(row))
    if (
        not isinstance(row, _CandidateRowSnapshot)
        or authority is None
        or authority.instance is not row
        or authority.root_id != id(root.instance)
        or type(row.line_number) is not int
        or row.line_number != authority.line_number
        or row.canonical_json is not authority.canonical_json
        or row.sha256 is not authority.sha256
        or row.structural_key is not authority.structural_key
        or row.root_nonce is not authority.root_nonce
        or authority.root_nonce is not root.nonce
        or row.token is not authority.token
        or authority.token is not _VALIDATED_TOKEN
        or authority.pid != os.getpid()
        or authority.pid != _PROCESS_ID
    ):
        raise StrictCGenerationAdmissionError(
            "validated candidate row belongs to another root transaction or "
            "was mutated"
        )
    _require_validated_shard(authority.shard_id, root=root)
    return authority


def _validated_rows_from_authority(
    root: _RootAuthority,
) -> Tuple[_CandidateRowSnapshot, ...]:
    rows: list[_CandidateRowSnapshot] = []
    observed_row_ids: list[int] = []
    for shard_id in root.ordered_shard_ids:
        shard = _require_validated_shard(shard_id, root=root)
        for row_id in shard.row_ids:
            row_authority = _ACTIVE_ROWS.get(row_id)
            if row_authority is None:
                raise StrictCGenerationAdmissionError(
                    "validated candidate row is no longer registered"
                )
            _require_validated_row(row_authority.instance, root=root)
            rows.append(row_authority.instance)
            observed_row_ids.append(row_id)
    if tuple(observed_row_ids) != root.ordered_row_ids:
        raise StrictCGenerationAdmissionError(
            "validated candidate row ordering no longer matches root authority"
        )
    return tuple(rows)


def _preflight_generation_root(
    output_dir: Path | str,
    *,
    lease: Any,
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
    maximum_directory_entries: int | None = None,
) -> _PreflightGenerationRoot:
    """Bind metadata and budgets without opening any candidate shard."""
    held = _require_live_lease(output_dir, lease)
    if _LEASE_ROOT_IDS.get(id(held.instance)):
        raise StrictCGenerationAdmissionError(
            "a generation root may be validated only once per active lease"
        )
    root = held.directory
    initial_inventory = _leased_inventory(
        root,
        held.instance,
        maximum_entries=maximum_directory_entries,
    )
    names = [name for name, _ in initial_inventory.entries]
    inventory_by_name = dict(initial_inventory.entries)
    allowed_fixed = {
        candidate_generator.GENERATION_MANIFEST_NAME,
        candidate_generator.GENERATION_STATE_NAME,
        candidate_generator.GENERATION_PUBLICATION_LOCK_NAME,
        ".per_file",
        ".attempt_stride",
    }
    if candidate_generator.GENERATION_PUBLICATION_JOURNAL_NAME in names:
        raise StrictCGenerationAdmissionError(
            "generation root has an unresolved publication journal"
        )
    for name in names:
        if (
            name != candidate_generator.GENERATION_PUBLICATION_LOCK_NAME
            and (name.endswith(".tmp") or ".tmp." in name)
        ):
            raise StrictCGenerationAdmissionError(
                f"generation root contains temporary publication debris: {name}"
            )
        if name in allowed_fixed or _CANDIDATE_NAME.fullmatch(name):
            continue
        raise StrictCGenerationAdmissionError(
            f"generation root contains an unsupported entry: {name}"
        )
    missing = sorted(allowed_fixed.difference(names))
    if missing:
        raise StrictCGenerationAdmissionError(
            "generation root is missing required metadata: " + ", ".join(missing)
        )

    manifest_raw = _leased_read_bytes(
        root,
        held.instance,
        candidate_generator.GENERATION_MANIFEST_NAME,
        expected_identity=inventory_by_name[
            candidate_generator.GENERATION_MANIFEST_NAME
        ],
        maximum_bytes=MAX_MANIFEST_BYTES,
        description="generation request manifest",
    )
    manifest = _strict_json(
        manifest_raw, description="generation request manifest"
    )
    contract, initial_source_sha256 = _validate_manifest(
        manifest,
        family_registry=family_registry,
        fallback_policy=fallback_policy,
    )
    contract_sha256 = manifest["generation_contract_sha256"]

    expected_per_file = str(contract["per_file"]).encode("ascii")
    if _leased_read_bytes(
        root,
        held.instance,
        ".per_file",
        expected_identity=inventory_by_name[".per_file"],
        maximum_bytes=MAX_LAYOUT_MARKER_BYTES,
        description="per-file layout marker",
    ) != expected_per_file:
        raise StrictCGenerationAdmissionError(
            ".per_file does not exactly match the generation contract"
        )
    expected_stride = str(contract["effective_attempt_stride"]).encode("ascii")
    if _leased_read_bytes(
        root,
        held.instance,
        ".attempt_stride",
        expected_identity=inventory_by_name[".attempt_stride"],
        maximum_bytes=MAX_LAYOUT_MARKER_BYTES,
        description="attempt-stride layout marker",
    ) != expected_stride:
        raise StrictCGenerationAdmissionError(
            ".attempt_stride does not exactly match the generation contract"
        )

    state_raw = _leased_read_bytes(
        root,
        held.instance,
        candidate_generator.GENERATION_STATE_NAME,
        expected_identity=inventory_by_name[
            candidate_generator.GENERATION_STATE_NAME
        ],
        maximum_bytes=MAX_STATE_BYTES,
        description="generation state",
    )
    state = _validate_state(
        _strict_json(state_raw, description="generation state"),
        contract_sha256,
    )

    indexed: list[tuple[int, str]] = []
    for name in names:
        if not name.startswith("candidates_") or not name.endswith(".jsonl"):
            continue
        index = _candidate_index(name)
        if index is None:
            raise StrictCGenerationAdmissionError(
                f"malformed candidate shard filename: {name}"
            )
        indexed.append((index, name))
    indexed.sort()
    if not indexed:
        raise StrictCGenerationAdmissionError(
            "candidate shard topology must be contiguous from 1: no shards"
        )
    if len(indexed) > MAX_SHARDS:
        raise StrictCGenerationAdmissionError(
            "candidate shard count exceeds the admission limit"
        )
    for expected_index, (index, name) in enumerate(indexed, start=1):
        if index != expected_index:
            raise StrictCGenerationAdmissionError(
                "candidate shard topology must be contiguous from 1: "
                f"expected {expected_index}, found {name}"
            )
    if state["last_file_index"] != indexed[-1][0]:
        raise StrictCGenerationAdmissionError(
            "generation state does not bind the complete candidate shard set"
        )

    total_candidate_rows = len(indexed) * contract["per_file"]
    if total_candidate_rows > MAX_ROOT_CANDIDATE_ROWS:
        raise StrictCGenerationAdmissionError(
            "generation root candidate-row total exceeds the admission limit"
        )
    total_effective_attempts = (
        len(indexed) * contract["effective_attempt_stride"]
    )
    if total_effective_attempts > MAX_ROOT_EFFECTIVE_ATTEMPTS:
        raise StrictCGenerationAdmissionError(
            "generation root effective-attempt total exceeds the admission limit"
        )
    total_candidate_bytes = 0
    for _, name in indexed:
        shard_size = inventory_by_name[name][4]
        if shard_size > MAX_CANDIDATE_SHARD_BYTES:
            raise StrictCGenerationAdmissionError(
                f"candidate shard exceeds the byte limit: {name}"
            )
        total_candidate_bytes += shard_size
        if total_candidate_bytes > MAX_ROOT_CANDIDATE_BYTES:
            raise StrictCGenerationAdmissionError(
                "generation root candidate-byte total exceeds the admission limit"
            )
    return _PreflightGenerationRoot(
        output_dir=root,
        lease=held.instance,
        inventory=initial_inventory,
        manifest_raw=manifest_raw,
        manifest=manifest,
        contract=contract,
        contract_sha256=contract_sha256,
        state_raw=state_raw,
        state=state,
        indexed=tuple(indexed),
        source_sha256=initial_source_sha256,
        candidate_rows=total_candidate_rows,
        candidate_bytes=total_candidate_bytes,
        effective_attempts=total_effective_attempts,
    )


def _snapshot_preflighted_generation_root(
    preflight: _PreflightGenerationRoot,
    *,
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
    verify_dispatch_current: bool,
    canonical_byte_budget: _CanonicalByteBudget | None = None,
) -> _ValidatedGenerationRoot:
    """Snapshot candidate rows after a complete metadata-only preflight."""
    held = _require_live_lease(preflight.output_dir, preflight.lease)
    if _LEASE_ROOT_IDS.get(id(held.instance)):
        raise StrictCGenerationAdmissionError(
            "a generation root may be validated only once per active lease"
        )
    root = held.directory
    if preflight.output_dir != root or preflight.lease is not held.instance:
        raise StrictCGenerationAdmissionError(
            "generation preflight does not match its live root lease"
        )
    initial_inventory = preflight.inventory
    inventory_by_name = dict(initial_inventory.entries)
    manifest_raw = preflight.manifest_raw
    manifest = preflight.manifest
    contract = preflight.contract
    contract_sha256 = preflight.contract_sha256
    state_raw = preflight.state_raw
    state = preflight.state
    indexed = preflight.indexed
    initial_source_sha256 = preflight.source_sha256

    root_nonce = object()
    shards: list[_CandidateShardSnapshot] = []
    seen_skeletons: set[str] = set()
    candidate_chain_sha256 = candidate_generator._EMPTY_CANDIDATE_CHAIN_SHA256
    snapshotted_candidate_bytes = 0
    for index, name in indexed:
        shard = _snapshot_candidate_shard(
            root,
            held.instance,
            index=index,
            name=name,
            expected_identity=inventory_by_name[name],
            contract=contract,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            root_nonce=root_nonce,
            canonical_byte_budget=canonical_byte_budget,
        )
        snapshotted_candidate_bytes += shard.size
        if snapshotted_candidate_bytes > MAX_ROOT_CANDIDATE_BYTES:
            raise StrictCGenerationAdmissionError(
                "generation root snapshotted candidate-byte total exceeds "
                "the admission limit"
            )
        for row in shard.rows:
            if row.structural_key in seen_skeletons:
                raise StrictCGenerationAdmissionError(
                    f"candidate root contains a duplicate structural skeleton: "
                    f"{name}:{row.line_number}"
                )
            seen_skeletons.add(row.structural_key)
        candidate_chain_sha256 = candidate_generator._extend_candidate_chain(
            candidate_chain_sha256, shard.semantic_sha256
        )
        shards.append(shard)

    trailing = shards[-1]
    if state["last_file_sha256"] != trailing.sha256:
        raise StrictCGenerationAdmissionError(
            "generation state last-file SHA-256 differs from the immutable shard"
        )
    structural_state_sha256 = candidate_generator._structural_state_sha256(
        seen_skeletons
    )
    if not (
        state["candidate_chain_sha256"] == candidate_chain_sha256
        and state["unique_skeletons"] == len(seen_skeletons)
        and state["structural_state_sha256"] == structural_state_sha256
    ):
        raise StrictCGenerationAdmissionError(
            "generation state does not bind the immutable candidate chain or "
            "structural state"
        )
    if contract["auto_complexity"]:
        scheduler_valid = (
            contract["starting_complexity"]
            <= state["complexity"]
            <= max(contract["starting_complexity"], contract["max_complexity"])
            and len(state["window"]) <= contract["complexity_window"]
        )
    else:
        scheduler_valid = (
            state["complexity"] == contract["starting_complexity"]
            and state["window"] == []
        )
    if not scheduler_valid:
        raise StrictCGenerationAdmissionError(
            "generation state scheduler is incompatible with the request"
        )

    # Reconstruct producer selection and auto-complexity state over the exact
    # immutable rows. `_replay_target_prefix_shard` uses its path argument only
    # for diagnostics; `persisted_rows` remains the sole candidate authority.
    replay_seen: set[str] = set()
    replay_topics: Counter[str] = Counter()
    replay_auto = None
    if contract["auto_complexity"]:
        replay_auto = {
            "complexity": contract["starting_complexity"],
            "configured_starting_complexity": contract[
                "starting_complexity"
            ],
            "max_complexity": contract["max_complexity"],
            "window_size": contract["complexity_window"],
            "threshold": contract["complexity_threshold"],
            "seen": replay_seen,
            "window": deque(maxlen=contract["complexity_window"]),
            "silent": True,
        }
    for shard in shards:
        persisted_rows = (
            _strict_json(
                row.canonical_json.encode("utf-8"),
                description=(
                    f"immutable replay row {shard.path.name}:"
                    f"{row.line_number}"
                ),
            )
            for row in shard.rows
        )
        try:
            stop_reason, _ = candidate_generator._replay_target_prefix_shard(
                str(shard.path),
                shard.index,
                persisted_rows,
                contract,
                replay_seen,
                replay_topics,
                replay_auto,
                target_unique_skeletons=0,
                family_registry=family_registry,
                fallback_policy=fallback_policy,
            )
        except (RecursionError, RuntimeError, TypeError, ValueError) as exc:
            raise StrictCGenerationAdmissionError(
                "candidate deterministic producer replay failed for "
                f"{shard.path.name}: {exc}"
            ) from exc
        if stop_reason != "full_shard":
            raise StrictCGenerationAdmissionError(
                "candidate shard differs from deterministic producer replay: "
                f"{shard.path.name} ({stop_reason})"
            )
    replay_complexity = (
        replay_auto["complexity"]
        if replay_auto is not None
        else contract["starting_complexity"]
    )
    replay_window = (
        list(replay_auto["window"]) if replay_auto is not None else []
    )
    if not (
        replay_seen == seen_skeletons
        and state["complexity"] == replay_complexity
        and state["window"] == replay_window
    ):
        raise StrictCGenerationAdmissionError(
            "generation state scheduler differs from deterministic snapshot replay"
        )
    if verify_dispatch_current:
        final_family_registry = tuple(candidate_generator.FAMILIES)
        final_fallback_policy = _capture_fallback_policy()
        same_family_registry = (
            len(final_family_registry) == len(family_registry)
            and all(
                current is captured
                for current, captured in zip(
                    final_family_registry, family_registry
                )
            )
        )
        final_source_sha256 = candidate_generator.generation_source_sha256(
            contract["family_index"],
            family_registry=final_family_registry,
            fallback_policy=final_fallback_policy,
        )
        if (
            not same_family_registry
            or final_fallback_policy != fallback_policy
            or final_source_sha256 != initial_source_sha256
        ):
            raise StrictCGenerationAdmissionError(
                "generator source or family registry changed during root "
                "validation"
            )
    final_inventory = _leased_inventory(root, held.instance)
    if final_inventory != initial_inventory:
        raise StrictCGenerationAdmissionError(
            "generation root inventory changed during immutable snapshot validation"
        )
    _require_live_lease(root, held.instance)

    shard_provenance = [
        {
            "index": shard.index,
            "file": shard.path.name,
            "sha256": shard.sha256,
            "semantic_sha256": shard.semantic_sha256,
            "size": shard.size,
            "rows": len(shard.rows),
        }
        for shard in shards
    ]
    provenance = {
        "schema": ROOT_PROVENANCE_SCHEMA,
        "generation_manifest_sha256": manifest["manifest_sha256"],
        "generation_manifest_file_sha256": hashlib.sha256(
            manifest_raw
        ).hexdigest(),
        "generation_contract_sha256": contract_sha256,
        "generation_state_sha256": state["state_sha256"],
        "generation_state_file_sha256": hashlib.sha256(state_raw).hexdigest(),
        "generation_source_sha256": initial_source_sha256,
        "candidate_chain_sha256": candidate_chain_sha256,
        "structural_state_sha256": structural_state_sha256,
        "unique_skeletons": len(seen_skeletons),
        "shards": shard_provenance,
    }
    provenance["root_provenance_sha256"] = _canonical_json_sha256(provenance)
    validated = _ValidatedGenerationRoot(
        output_dir=root,
        generation_contract_json=_canonical_json(contract),
        manifest_json=_canonical_json(manifest),
        state_json=_canonical_json(state),
        provenance_json=_canonical_json(provenance),
        shards=tuple(shards),
        lease=held.instance,
        nonce=root_nonce,
        token=_VALIDATED_TOKEN,
    )
    return _register_validated_root(validated)


def _validate_generation_root_for_admission_snapshot(
    output_dir: Path | str, *, lease: Any
) -> _ValidatedGenerationRoot:
    family_registry = tuple(candidate_generator.FAMILIES)
    fallback_policy = _capture_fallback_policy()
    preflight = _preflight_generation_root(
        output_dir,
        lease=lease,
        family_registry=family_registry,
        fallback_policy=fallback_policy,
    )
    return _snapshot_preflighted_generation_root(
        preflight,
        family_registry=family_registry,
        fallback_policy=fallback_policy,
        verify_dispatch_current=True,
    )


def validate_generation_root_for_admission_snapshot(
    output_dir: Path | str, *, lease: Any
) -> _ValidatedGenerationRoot:
    """Validate and snapshot every candidate in one strict-C generation root."""
    lease_id = id(lease)
    with _REGISTRY_LOCK:
        if (
            lease_id in _VALIDATING_LEASE_IDS
            or _LEASE_ROOT_IDS.get(lease_id)
        ):
            raise StrictCGenerationAdmissionError(
                "a generation root may be validated only once per active lease"
            )
        _VALIDATING_LEASE_IDS.add(lease_id)
    try:
        return _validate_generation_root_for_admission_snapshot(
            output_dir, lease=lease
        )
    except StrictCGenerationAdmissionError:
        raise
    except (OverflowError, RecursionError) as exc:
        raise StrictCGenerationAdmissionError(
            "generation root validation exceeded a bounded scalar resource limit"
        ) from exc
    finally:
        with _REGISTRY_LOCK:
            _VALIDATING_LEASE_IDS.discard(lease_id)


def validated_root_provenance(
    validated: Any, *, lease: Any
) -> Dict[str, Any]:
    """Return a detached root/shard provenance record under the live lease."""
    with _REGISTRY_LOCK:
        authority = _require_validated_root(validated, lease=lease)
        _validated_rows_from_authority(authority)
        payload = _strict_json(
            authority.provenance_json.encode("utf-8"),
            description="validated root provenance",
        )
        if not isinstance(
            payload, dict
        ):  # Defensive: module-created canonical JSON.
            raise StrictCGenerationAdmissionError(
                "validated root provenance no longer materializes an object"
            )
        return payload


def validated_candidate_rows(
    validated: Any, *, lease: Any
) -> Tuple[_CandidateRowSnapshot, ...]:
    """Return sealed candidate row handles in authoritative shard order."""
    with _REGISTRY_LOCK:
        authority = _require_validated_root(validated, lease=lease)
        return _validated_rows_from_authority(authority)


def materialize_validated_candidate_row(
    validated: Any, row: Any, *, lease: Any
) -> Dict[str, Any]:
    """Materialize one immutable row; never reopen its candidate shard."""
    with _REGISTRY_LOCK:
        root = _require_validated_root(validated, lease=lease)
        registered = _require_validated_row(row, root=root)
        payload = _strict_json(
            registered.canonical_json.encode("utf-8"),
            description="validated candidate row snapshot",
        )
        if not isinstance(payload, dict):
            raise StrictCGenerationAdmissionError(
                "validated candidate row no longer materializes an object"
            )
        return payload


def _canonical_composite_paths(
    roots: Iterable[Path | str], *, family_count: int
) -> Tuple[Path, ...]:
    if isinstance(roots, (str, bytes, os.PathLike)):
        raise StrictCGenerationAdmissionError(
            "composite generation roots must be a bounded iterable of paths"
        )
    try:
        iterator = iter(roots)
    except (RecursionError, TypeError) as exc:
        raise StrictCGenerationAdmissionError(
            "composite generation roots are not a finite path iterable"
        ) from exc
    supplied_list: list[Path | str] = []
    try:
        for _ in range(family_count + 1):
            supplied_list.append(next(iterator))
    except StopIteration:
        pass
    except (OverflowError, RecursionError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            "composite generation roots cannot be enumerated safely"
        ) from exc
    supplied = tuple(supplied_list)
    if len(supplied) != family_count:
        raise StrictCGenerationAdmissionError(
            "composite generation snapshot requires exactly one root for each "
            f"current family ({len(supplied)}/{family_count})"
        )
    try:
        canonical = tuple(_canonical_directory(path)[0] for path in supplied)
    except (OSError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            f"composite generation root path is invalid: {exc}"
        ) from exc
    normalized = tuple(
        unicodedata.normalize(
            "NFC", os.path.normcase(os.path.normpath(os.fspath(path)))
        ).casefold()
        for path in canonical
    )
    if len(set(normalized)) != len(normalized):
        raise StrictCGenerationAdmissionError(
            "composite generation roots contain a path alias or duplicate"
        )
    for position, left in enumerate(normalized):
        for right in normalized[position + 1 :]:
            try:
                common = os.path.commonpath((left, right))
            except ValueError as exc:
                raise StrictCGenerationAdmissionError(
                    "composite generation roots do not share a compatible path "
                    "namespace"
                ) from exc
            if common in {left, right}:
                raise StrictCGenerationAdmissionError(
                    "composite generation roots may not contain one another"
                )
    return tuple(sorted(canonical, key=lambda path: os.fsencode(path)))


def _bounded_stable_parent_names(
    held: _LeaseAuthority, *, maximum_entries: int
) -> Tuple[str, ...]:
    if (
        type(maximum_entries) is not int
        or maximum_entries < 1
        or maximum_entries > MAX_COMPOSITE_PARENT_ENTRIES
    ):
        raise StrictCGenerationAdmissionError(
            "composite parent directory-entry budget is invalid or exhausted"
        )

    def scan_once() -> Tuple[str, ...]:
        names: list[str] = []
        try:
            with os.scandir(held.parent_descriptor) as entries:
                for entry in entries:
                    if len(names) >= maximum_entries:
                        raise StrictCGenerationAdmissionError(
                            "composite parent directories exceed the global "
                            "entry limit"
                        )
                    names.append(entry.name)
        except StrictCGenerationAdmissionError:
            raise
        except OSError as exc:
            raise StrictCGenerationAdmissionError(
                f"cannot enumerate generation parent directory: {exc}"
            ) from exc
        return tuple(sorted(names))

    try:
        before = _stable_file_identity(os.fstat(held.parent_descriptor))
        first = scan_once()
        second = scan_once()
        after = _stable_file_identity(os.fstat(held.parent_descriptor))
    except StrictCGenerationAdmissionError:
        raise
    except OSError as exc:
        raise StrictCGenerationAdmissionError(
            f"cannot bind generation parent directory: {exc}"
        ) from exc
    if before != after or first != second:
        raise StrictCGenerationAdmissionError(
            "generation parent directory changed during wrapper-state scan"
        )
    _require_live_lease(held.directory, held.instance)
    return second


def _outer_wrapper_marker_root(
    name: str, *, root_names: set[str]
) -> str | None:
    if not name.startswith("."):
        return None
    for suffix in (".publication.json", ".previous"):
        if name.endswith(suffix):
            root_name = name[1 : -len(suffix)]
            if root_name in root_names:
                return root_name
    for marker in (".stage-", ".retired-", ".rejected-"):
        position = name.find(marker, 1)
        while position >= 0:
            root_name = name[1:position]
            if root_name in root_names:
                return root_name
            position = name.find(marker, position + 1)
    return None


def _assert_no_outer_wrapper_state(
    leases: Tuple[_GenerationRootLease, ...],
) -> None:
    """Reject unresolved gen_per_topic publication siblings.

    Roots sharing a parent reuse one stable, bounded enumeration.  Native root
    leases are already held, so this closes the wrapper/native transaction gap
    without rescanning a common parent once per family.
    """
    grouped: dict[
        Tuple[int, int], tuple[_LeaseAuthority, set[str]]
    ] = {}
    for lease in leases:
        held = _require_live_lease(lease.directory, lease)
        group = grouped.get(held.parent_identity)
        if group is None:
            grouped[held.parent_identity] = (held, {held.directory.name})
            continue
        representative, root_names = group
        if representative.parent_directory != held.parent_directory:
            raise StrictCGenerationAdmissionError(
                "generation parent directory identity has conflicting paths"
            )
        root_names.add(held.directory.name)

    observed_entries = 0
    ordered_groups = sorted(
        grouped.values(),
        key=lambda group: os.fsencode(group[0].parent_directory),
    )
    for held, root_names in ordered_groups:
        remaining = MAX_COMPOSITE_PARENT_ENTRIES - observed_entries
        if remaining < 1:
            raise StrictCGenerationAdmissionError(
                "composite parent directories exceed the global entry limit"
            )
        names = _bounded_stable_parent_names(
            held, maximum_entries=remaining
        )
        observed_entries += len(names)
        for name in names:
            root_name = _outer_wrapper_marker_root(
                name, root_names=root_names
            )
            if root_name is not None:
                raise StrictCGenerationAdmissionError(
                    "generation root has unresolved outer publication state: "
                    f"{name} (root {root_name})"
                )


def _same_family_registry(
    current: Tuple[Any, ...], captured: Tuple[Any, ...]
) -> bool:
    return len(current) == len(captured) and all(
        observed is expected
        for observed, expected in zip(current, captured)
    )


def _assert_dispatch_current(
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
    global_source_sha256: str,
) -> None:
    current_registry = tuple(candidate_generator.FAMILIES)
    current_fallback = _capture_fallback_policy()
    try:
        current_source_sha256 = candidate_generator.generation_source_sha256(
            None,
            family_registry=current_registry,
            fallback_policy=current_fallback,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            f"global generation source cannot be revalidated: {exc}"
        ) from exc
    if (
        not _same_family_registry(current_registry, family_registry)
        or current_fallback != fallback_policy
        or current_source_sha256 != global_source_sha256
    ):
        raise StrictCGenerationAdmissionError(
            "generator source, family registry, or fallback policy changed "
            "during composite validation"
        )


def _composite_contract_shape(contract: Mapping[str, Any]) -> str:
    shared = dict(contract)
    for key in (
        "family_index",
        "family_module",
        "family_name",
        "generation_source_sha256",
    ):
        shared.pop(key, None)
    return _canonical_json(shared)


def _mapped_auto_complexity_window(per_file: int, max_complexity: int) -> int:
    """Mirror gen_per_topic's cardinality-derived auto-window policy.

    Keep this small policy local so the admission source digest binds the exact
    rule used to relax composite contract equality.
    """
    attempt_budget = max(per_file * 100, per_file + 100)
    tiers = max(1, int(max_complexity) + 1)
    return min(2000, max(1, attempt_budget // tiers))


def _mapped_cardinality_contract_shape(
    preflight: _PreflightGenerationRoot, *, expected_rows: int
) -> str | None:
    """Return a shared shape only for an exact mapped one-shard root.

    ``gen_per_topic`` derives shard size and attempt stride from each family's
    mapped row count.  With auto-complexity enabled, it also derives the novelty
    window.  Normalize only those proven derivations after full-shard topology
    has been established; every other generation knob remains bound by ordinary
    contract equality.
    """
    contract = preflight.contract
    if not (
        len(preflight.indexed) == 1
        and preflight.candidate_rows == expected_rows
        and contract["per_file"] == expected_rows
        and contract["effective_attempt_stride"]
        == candidate_generator._effective_attempt_stride(
            expected_rows,
            contract["configured_max_candidate_attempts"],
        )
    ):
        return None
    if (
        contract["auto_complexity"]
        and contract["complexity_window"]
        != _mapped_auto_complexity_window(
            expected_rows, contract["max_complexity"]
        )
    ):
        return None

    shared = dict(contract)
    for key in (
        "family_index",
        "family_module",
        "family_name",
        "generation_source_sha256",
    ):
        shared.pop(key, None)
    shared["per_file"] = "<expected-rows-by-family>"
    shared["effective_attempt_stride"] = (
        "<derived-from-per-file-and-configured-attempts>"
    )
    if contract["auto_complexity"]:
        shared["complexity_window"] = (
            "<derived-from-per-file-and-max-complexity>"
        )
    return _canonical_json(shared)


def _normalize_expected_rows_by_family(
    value: Any, *, family_count: int
) -> Tuple[int, ...]:
    if type(value) is int:
        if value < 1:
            raise StrictCGenerationAdmissionError(
                "expected composite rows must be positive"
            )
        return (value,) * family_count
    if not isinstance(value, Mapping):
        raise StrictCGenerationAdmissionError(
            "expected_rows_by_family is required as a positive integer or "
            "exact family-index mapping"
        )
    try:
        if len(value) != family_count:
            raise StrictCGenerationAdmissionError(
                "expected row mapping must cover every current family exactly"
            )
        expected: list[int] = []
        for family_index in range(family_count):
            if family_index not in value:
                raise StrictCGenerationAdmissionError(
                    "expected row mapping must cover every current family exactly"
                )
            rows = value[family_index]
            if type(rows) is not int or rows < 1:
                raise StrictCGenerationAdmissionError(
                    "expected row mapping values must be positive integers"
                )
            expected.append(rows)
        keys = tuple(value.keys())
    except StrictCGenerationAdmissionError:
        raise
    except (KeyError, OverflowError, RecursionError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            "expected row mapping cannot be read safely"
        ) from exc
    if any(type(key) is not int for key in keys) or set(keys) != set(
        range(family_count)
    ):
        raise StrictCGenerationAdmissionError(
            "expected row mapping must use exactly current family indices"
        )
    return tuple(expected)


def _register_composite_snapshot(
    *,
    roots: Tuple[_ValidatedGenerationRoot, ...],
    leases: Tuple[_GenerationRootLease, ...],
    inventories: Tuple[_RootInventory, ...],
    family_registry: Tuple[Any, ...],
    fallback_policy: Tuple[str, ...],
    global_source_sha256: str,
    expected_rows_by_family: Tuple[int, ...],
    metadata_bytes: int,
    canonical_candidate_bytes: int,
) -> _CompositeGenerationSnapshot:
    family_rows: list[Tuple[_CandidateRowSnapshot, ...]] = []
    family_provenance: list[Dict[str, Any]] = []
    root_provenance_sha256: list[str] = []
    with _REGISTRY_LOCK:
        for family_index, (root, lease) in enumerate(zip(roots, leases)):
            root_authority = _require_validated_root(root, lease=lease)
            rows = _validated_rows_from_authority(root_authority)
            if len(rows) != expected_rows_by_family[family_index]:
                raise StrictCGenerationAdmissionError(
                    "snapshotted family row count differs from authenticated "
                    "completeness plan"
                )
            family_rows.append(rows)
            provenance = _strict_json(
                root_authority.provenance_json.encode("utf-8"),
                description="composite root provenance",
            )
            contract = _strict_json(
                root_authority.generation_contract_json.encode("utf-8"),
                description="composite generation contract",
            )
            root_sha = provenance["root_provenance_sha256"]
            root_provenance_sha256.append(root_sha)
            family_provenance.append(
                {
                    "family_index": family_index,
                    "family_module": contract["family_module"],
                    "family_name": contract["family_name"],
                    "generation_contract_sha256": provenance[
                        "generation_contract_sha256"
                    ],
                    "generation_source_sha256": provenance[
                        "generation_source_sha256"
                    ],
                    "root_provenance_sha256": root_sha,
                    "candidate_chain_sha256": provenance[
                        "candidate_chain_sha256"
                    ],
                    "structural_state_sha256": provenance[
                        "structural_state_sha256"
                    ],
                    "shards": len(root_authority.shards),
                    "rows": len(rows),
                    "bytes": sum(shard.size for shard in root_authority.shards),
                }
            )

        ordered: list[
            tuple[
                int,
                int,
                _ValidatedGenerationRoot,
                _GenerationRootLease,
                _CandidateRowSnapshot,
                _RowAuthority,
                _ShardAuthority,
            ]
        ] = []
        ordinal = 0
        maximum_rows = max((len(rows) for rows in family_rows), default=0)
        for family_position in range(maximum_rows):
            for family_index, rows in enumerate(family_rows):
                if family_position >= len(rows):
                    continue
                row = rows[family_position]
                root = roots[family_index]
                lease = leases[family_index]
                root_authority = _require_validated_root(root, lease=lease)
                row_authority = _require_validated_row(
                    row, root=root_authority
                )
                shard_authority = _require_validated_shard(
                    row_authority.shard_id, root=root_authority
                )
                ordered.append(
                    (
                        ordinal,
                        family_index,
                        root,
                        lease,
                        row,
                        row_authority,
                        shard_authority,
                    )
                )
                ordinal += 1

        ordered_digest = hashlib.sha256()
        ordered_digest.update(b"strict-c-composite-rows-v1\0")
        structural_keys: list[str] = []
        handle_records: list[
            tuple[_CompositeCandidateRow, _CompositeRowAuthority]
        ] = []
        # Authority records need the composite id, assigned after provenance is
        # built.  Stage detached origins and underlying row references first.
        staged: list[
            tuple[
                _CompositeCandidateRow,
                _ValidatedGenerationRoot,
                _GenerationRootLease,
                _CandidateRowSnapshot,
                str,
                int,
                int,
                int,
                int,
                str,
            ]
        ] = []
        for (
            row_ordinal,
            family_index,
            root,
            lease,
            row,
            row_authority,
            shard_authority,
        ) in ordered:
            origin = {
                "schema": "strict-c-composite-row-origin-v1",
                "ordinal": row_ordinal,
                "family_index": family_index,
                "root_provenance_sha256": root_provenance_sha256[
                    family_index
                ],
                "shard_index": shard_authority.index,
                "shard_name": shard_authority.path.name,
                "line_number": row_authority.line_number,
                "row_sha256": row_authority.sha256,
            }
            origin_json = _canonical_json(origin)
            framed = origin_json.encode("utf-8")
            ordered_digest.update(len(framed).to_bytes(8, "big"))
            ordered_digest.update(framed)
            structural_keys.append(row_authority.structural_key)
            handle = _CompositeCandidateRow(
                ordinal=row_ordinal,
                family_index=family_index,
                shard_index=shard_authority.index,
                line_number=row_authority.line_number,
                sha256=row_authority.sha256,
            )
            staged.append(
                (
                    handle,
                    root,
                    lease,
                    row,
                    origin_json,
                    row_ordinal,
                    family_index,
                    shard_authority.index,
                    row_authority.line_number,
                    row_authority.sha256,
                )
            )

        unique_structural = set(structural_keys)
        expected_plan = {
            "schema": "strict-c-composite-expected-rows-v1",
            "rows_by_family": [
                {"family_index": family_index, "rows": expected_rows}
                for family_index, expected_rows in enumerate(
                    expected_rows_by_family
                )
            ],
        }
        provenance: Dict[str, Any] = {
            "schema": COMPOSITE_PROVENANCE_SCHEMA,
            "scheduler": COMPOSITE_SCHEDULER,
            "family_count": len(family_registry),
            "root_count": len(roots),
            "row_count": len(staged),
            "shard_count": sum(item["shards"] for item in family_provenance),
            "candidate_bytes": sum(
                item["bytes"] for item in family_provenance
            ),
            "canonical_candidate_bytes": canonical_candidate_bytes,
            "metadata_bytes": metadata_bytes,
            "expected_rows": expected_plan,
            "expected_rows_sha256": _canonical_json_sha256(expected_plan),
            "global_generation_source_sha256": global_source_sha256,
            "fallback_policy_sha256": _canonical_json_sha256(
                fallback_policy
            ),
            "ordered_row_sha256": ordered_digest.hexdigest(),
            "unique_structural_skeletons": len(unique_structural),
            "cross_root_structural_collisions": (
                len(structural_keys) - len(unique_structural)
            ),
            "structural_state_sha256": (
                candidate_generator._structural_state_sha256(
                    unique_structural
                )
            ),
            "families": family_provenance,
        }
        provenance["composite_provenance_sha256"] = _canonical_json_sha256(
            provenance
        )
        provenance_json = _canonical_json(provenance)
        if len(provenance_json.encode("utf-8")) > MAX_COMPOSITE_PROVENANCE_BYTES:
            raise StrictCGenerationAdmissionError(
                "composite provenance exceeds the global byte limit"
            )
        snapshot = _CompositeGenerationSnapshot(
            family_count=len(family_registry),
            row_count=len(staged),
            composite_provenance_sha256=provenance[
                "composite_provenance_sha256"
            ],
        )
        composite_id = id(snapshot)
        if composite_id in _ACTIVE_COMPOSITES:
            raise StrictCGenerationAdmissionError(
                "composite snapshot identity is not unique"
            )
        row_ids: set[int] = set()
        row_handles: list[_CompositeCandidateRow] = []
        for (
            handle,
            root,
            lease,
            row,
            origin_json,
            row_ordinal,
            family_index,
            shard_index,
            line_number,
            row_sha256,
        ) in staged:
            row_id = id(handle)
            if row_id in row_ids or row_id in _ACTIVE_COMPOSITE_ROWS:
                raise StrictCGenerationAdmissionError(
                    "composite candidate row identity is not unique"
                )
            row_ids.add(row_id)
            row_handles.append(handle)
            handle_records.append(
                (
                    handle,
                    _CompositeRowAuthority(
                        instance=handle,
                        composite_id=composite_id,
                        root=root,
                        lease=lease,
                        row=row,
                        origin_json=origin_json,
                        ordinal=row_ordinal,
                        family_index=family_index,
                        shard_index=shard_index,
                        line_number=line_number,
                        sha256=row_sha256,
                        token=_COMPOSITE_TOKEN,
                        pid=os.getpid(),
                    ),
                )
            )
        _ACTIVE_COMPOSITES[composite_id] = _CompositeAuthority(
            instance=snapshot,
            family_count=snapshot.family_count,
            row_count=snapshot.row_count,
            composite_provenance_sha256=(
                snapshot.composite_provenance_sha256
            ),
            provenance_json=provenance_json,
            roots=roots,
            leases=leases,
            inventories=inventories,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            global_source_sha256=global_source_sha256,
            row_handles=tuple(row_handles),
            ordered_row_ids=tuple(id(handle) for handle in row_handles),
            token=_COMPOSITE_TOKEN,
            pid=os.getpid(),
        )
        _COMPOSITE_ROW_IDS[composite_id] = row_ids
        for handle, authority in handle_records:
            _ACTIVE_COMPOSITE_ROWS[id(handle)] = authority
        return snapshot


def _cleanup_composite_snapshot(snapshot: _CompositeGenerationSnapshot) -> None:
    with _REGISTRY_LOCK:
        composite_id = id(snapshot)
        for row_id in _COMPOSITE_ROW_IDS.pop(composite_id, set()):
            _ACTIVE_COMPOSITE_ROWS.pop(row_id, None)
        _ACTIVE_COMPOSITES.pop(composite_id, None)


def _require_composite_snapshot(snapshot: Any) -> _CompositeAuthority:
    authority = _ACTIVE_COMPOSITES.get(id(snapshot))
    if (
        type(snapshot) is not _CompositeGenerationSnapshot
        or authority is None
        or authority.instance is not snapshot
        or type(snapshot.family_count) is not int
        or snapshot.family_count != authority.family_count
        or type(snapshot.row_count) is not int
        or snapshot.row_count != authority.row_count
        or (
            snapshot.composite_provenance_sha256
            is not authority.composite_provenance_sha256
        )
        or authority.token is not _COMPOSITE_TOKEN
        or authority.pid != os.getpid()
        or authority.pid != _PROCESS_ID
    ):
        raise StrictCGenerationAdmissionError(
            "a live authenticated composite generation snapshot is required"
        )
    for root, lease in zip(authority.roots, authority.leases):
        _require_validated_root(root, lease=lease)
    return authority


def _require_composite_row(
    row: Any, *, composite: _CompositeAuthority
) -> _CompositeRowAuthority:
    authority = _ACTIVE_COMPOSITE_ROWS.get(id(row))
    if (
        type(row) is not _CompositeCandidateRow
        or authority is None
        or authority.instance is not row
        or authority.composite_id != id(composite.instance)
        or type(row.ordinal) is not int
        or row.ordinal != authority.ordinal
        or type(row.family_index) is not int
        or row.family_index != authority.family_index
        or type(row.shard_index) is not int
        or row.shard_index != authority.shard_index
        or type(row.line_number) is not int
        or row.line_number != authority.line_number
        or row.sha256 is not authority.sha256
        or authority.token is not _COMPOSITE_TOKEN
        or authority.pid != os.getpid()
        or authority.pid != _PROCESS_ID
    ):
        raise StrictCGenerationAdmissionError(
            "composite candidate row belongs to another snapshot or was mutated"
        )
    return authority


def _assert_composite_current(authority: _CompositeAuthority) -> None:
    _assert_dispatch_current(
        authority.family_registry,
        authority.fallback_policy,
        authority.global_source_sha256,
    )
    _assert_no_outer_wrapper_state(authority.leases)
    observed_row_ids: list[int] = []
    for root, lease, expected_inventory in zip(
        authority.roots, authority.leases, authority.inventories
    ):
        root_authority = _require_validated_root(root, lease=lease)
        _validated_rows_from_authority(root_authority)
        observed = _leased_inventory(
            root_authority.output_dir,
            lease,
            maximum_entries=min(
                MAX_DIRECTORY_ENTRIES,
                len(expected_inventory.entries) + 1,
            ),
        )
        if observed != expected_inventory:
            raise StrictCGenerationAdmissionError(
                "generation root inventory changed after composite snapshot"
            )
    for handle in authority.row_handles:
        _require_composite_row(handle, composite=authority)
        observed_row_ids.append(id(handle))
    if tuple(observed_row_ids) != authority.ordered_row_ids:
        raise StrictCGenerationAdmissionError(
            "composite candidate row ordering no longer matches authority"
        )


@contextlib.contextmanager
def composite_generation_admission_snapshot(
    roots: Iterable[Path | str],
    *,
    expected_rows_by_family: Any = None,
    blocking: bool = False,
) -> Iterator[_CompositeGenerationSnapshot]:
    """Authenticate exactly one complete root per current family.

    Locks are acquired in canonical path order.  Candidate rows are exposed in
    family-index round-robin order, independent of caller path order.
    """
    if not isinstance(blocking, bool):
        raise TypeError("blocking must be bool")
    family_registry = tuple(candidate_generator.FAMILIES)
    if not family_registry:
        raise StrictCGenerationAdmissionError(
            "composite generation snapshot requires a nonempty family registry"
        )
    expected_rows = _normalize_expected_rows_by_family(
        expected_rows_by_family, family_count=len(family_registry)
    )
    if sum(expected_rows) > MAX_COMPOSITE_CANDIDATE_ROWS:
        raise StrictCGenerationAdmissionError(
            "expected composite candidate-row total exceeds the global limit"
        )
    fallback_policy = _capture_fallback_policy()
    try:
        global_source_sha256 = candidate_generator.generation_source_sha256(
            None,
            family_registry=family_registry,
            fallback_policy=fallback_policy,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise StrictCGenerationAdmissionError(
            f"global generation source cannot be snapshotted: {exc}"
        ) from exc
    canonical_paths = _canonical_composite_paths(
        roots, family_count=len(family_registry)
    )
    stack = contextlib.ExitStack()
    snapshot: _CompositeGenerationSnapshot | None = None
    try:
        leases_by_path: dict[Path, _GenerationRootLease] = {}
        directory_identities: set[Tuple[int, int]] = set()
        lock_identities: set[Tuple[int, int]] = set()
        for path in canonical_paths:
            lease = stack.enter_context(
                generation_root_admission_lock(path, blocking=blocking)
            )
            held = _require_live_lease(path, lease)
            if (
                held.directory_identity in directory_identities
                or held.lock_identity in lock_identities
            ):
                raise StrictCGenerationAdmissionError(
                    "composite generation roots contain an inode or lock alias"
                )
            directory_identities.add(held.directory_identity)
            lock_identities.add(held.lock_identity)
            leases_by_path[path] = lease

        _assert_no_outer_wrapper_state(tuple(leases_by_path.values()))

        preflights: list[_PreflightGenerationRoot] = []
        directory_entries = shards = rows = candidate_bytes = attempts = 0
        metadata_bytes = 0
        for path in canonical_paths:
            remaining_entries = (
                MAX_COMPOSITE_DIRECTORY_ENTRIES - directory_entries
            )
            if remaining_entries < 1:
                raise StrictCGenerationAdmissionError(
                    "composite directory-entry total exceeds the global limit"
                )
            preflight = _preflight_generation_root(
                path,
                lease=leases_by_path[path],
                family_registry=family_registry,
                fallback_policy=fallback_policy,
                maximum_directory_entries=min(
                    MAX_DIRECTORY_ENTRIES, remaining_entries
                ),
            )
            directory_entries += len(preflight.inventory.entries)
            shards += len(preflight.indexed)
            rows += preflight.candidate_rows
            candidate_bytes += preflight.candidate_bytes
            attempts += preflight.effective_attempts
            metadata_bytes += len(preflight.manifest_raw) + len(
                preflight.state_raw
            )
            if directory_entries > MAX_COMPOSITE_DIRECTORY_ENTRIES:
                raise StrictCGenerationAdmissionError(
                    "composite directory-entry total exceeds the global limit"
                )
            if shards > MAX_COMPOSITE_SHARDS:
                raise StrictCGenerationAdmissionError(
                    "composite shard total exceeds the global limit"
                )
            if rows > MAX_COMPOSITE_CANDIDATE_ROWS:
                raise StrictCGenerationAdmissionError(
                    "composite candidate-row total exceeds the global limit"
                )
            if candidate_bytes > MAX_COMPOSITE_CANDIDATE_BYTES:
                raise StrictCGenerationAdmissionError(
                    "composite candidate-byte total exceeds the global limit"
                )
            if attempts > MAX_COMPOSITE_EFFECTIVE_ATTEMPTS:
                raise StrictCGenerationAdmissionError(
                    "composite effective-attempt total exceeds the global limit"
                )
            if metadata_bytes > MAX_COMPOSITE_METADATA_BYTES:
                raise StrictCGenerationAdmissionError(
                    "composite manifest/state metadata total exceeds the global "
                    "limit"
                )
            preflights.append(preflight)

        by_family: dict[int, _PreflightGenerationRoot] = {}
        for preflight in preflights:
            family_index = preflight.contract.get("family_index")
            if (
                type(family_index) is not int
                or not 0 <= family_index < len(family_registry)
            ):
                raise StrictCGenerationAdmissionError(
                    "composite root must bind one concrete current family"
                )
            if family_index in by_family:
                raise StrictCGenerationAdmissionError(
                    f"composite contains duplicate family index {family_index}"
                )
            if preflight.candidate_rows != expected_rows[family_index]:
                raise StrictCGenerationAdmissionError(
                    "composite family row count differs from expected "
                    f"completeness plan: family {family_index} has "
                    f"{preflight.candidate_rows}, expected "
                    f"{expected_rows[family_index]}"
                )
            by_family[family_index] = preflight
        expected_families = set(range(len(family_registry)))
        if set(by_family) != expected_families:
            missing = sorted(expected_families.difference(by_family))
            raise StrictCGenerationAdmissionError(
                "composite generation roots do not cover every family; missing "
                + ",".join(str(index) for index in missing)
            )

        ordered_preflights = tuple(
            by_family[family_index]
            for family_index in range(len(family_registry))
        )
        legacy_contract_shapes = {
            _composite_contract_shape(preflight.contract)
            for preflight in ordered_preflights
        }
        if len(legacy_contract_shapes) != 1:
            mapped_contract_shapes = tuple(
                _mapped_cardinality_contract_shape(
                    preflight,
                    expected_rows=expected_rows[family_index],
                )
                for family_index, preflight in enumerate(ordered_preflights)
            )
            if (
                any(shape is None for shape in mapped_contract_shapes)
                or len(set(mapped_contract_shapes)) != 1
            ):
                raise StrictCGenerationAdmissionError(
                    "composite generation roots have incompatible run contracts"
                )

        # All roots have now passed metadata and aggregate budgets.  Only here
        # may candidate shards be opened and copied into sealed row snapshots.
        validated_by_family: list[_ValidatedGenerationRoot] = []
        leases_by_family: list[_GenerationRootLease] = []
        inventories_by_family: list[_RootInventory] = []
        canonical_budget = _CanonicalByteBudget(
            maximum=MAX_COMPOSITE_CANONICAL_BYTES
        )
        for family_index in range(len(family_registry)):
            preflight = by_family[family_index]
            validated = _snapshot_preflighted_generation_root(
                preflight,
                family_registry=family_registry,
                fallback_policy=fallback_policy,
                verify_dispatch_current=False,
                canonical_byte_budget=canonical_budget,
            )
            validated_by_family.append(validated)
            leases_by_family.append(preflight.lease)
            inventories_by_family.append(preflight.inventory)
        _assert_dispatch_current(
            family_registry, fallback_policy, global_source_sha256
        )
        snapshot = _register_composite_snapshot(
            roots=tuple(validated_by_family),
            leases=tuple(leases_by_family),
            inventories=tuple(inventories_by_family),
            family_registry=family_registry,
            fallback_policy=fallback_policy,
            global_source_sha256=global_source_sha256,
            expected_rows_by_family=expected_rows,
            metadata_bytes=metadata_bytes,
            canonical_candidate_bytes=canonical_budget.consumed,
        )
        with _REGISTRY_LOCK:
            authority = _require_composite_snapshot(snapshot)
            _assert_composite_current(authority)
        yield snapshot
    except StrictCGenerationAdmissionError:
        raise
    except (OverflowError, RecursionError) as exc:
        raise StrictCGenerationAdmissionError(
            "composite validation exceeded a bounded scalar resource limit"
        ) from exc
    finally:
        if snapshot is not None:
            _cleanup_composite_snapshot(snapshot)
        stack.close()


def composite_snapshot_provenance(snapshot: Any) -> Dict[str, Any]:
    """Return detached authenticated composite provenance."""
    with _REGISTRY_LOCK:
        authority = _require_composite_snapshot(snapshot)
        payload = _strict_json(
            authority.provenance_json.encode("utf-8"),
            description="composite snapshot provenance",
        )
        if not isinstance(payload, dict):
            raise StrictCGenerationAdmissionError(
                "composite provenance no longer materializes an object"
            )
        return payload


def iter_composite_candidate_rows(
    snapshot: Any,
) -> Iterator[_CompositeCandidateRow]:
    """Iterate sealed row handles in deterministic family round-robin order."""
    with _REGISTRY_LOCK:
        authority = _require_composite_snapshot(snapshot)
        handles = authority.row_handles
        for handle in handles:
            _require_composite_row(handle, composite=authority)
    return iter(handles)


def materialize_composite_candidate_row(
    snapshot: Any, row: Any
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Return sealed origin metadata and immutable candidate payload."""
    with _REGISTRY_LOCK:
        composite = _require_composite_snapshot(snapshot)
        authority = _require_composite_row(row, composite=composite)
        root = _require_validated_root(
            authority.root, lease=authority.lease
        )
        registered = _require_validated_row(authority.row, root=root)
        origin = _strict_json(
            authority.origin_json.encode("utf-8"),
            description="composite candidate origin",
        )
        payload = _strict_json(
            registered.canonical_json.encode("utf-8"),
            description="composite candidate row snapshot",
        )
        if not isinstance(origin, dict) or not isinstance(payload, dict):
            raise StrictCGenerationAdmissionError(
                "composite candidate materialization is not object-shaped"
            )
        return origin, payload


def assert_composite_snapshot_current(
    snapshot: Any, *, boundary: str = "publication"
) -> None:
    """Reassert roots and dispatch immediately before a trust boundary."""
    if not isinstance(boundary, str) or not boundary or len(boundary) > 256:
        raise StrictCGenerationAdmissionError(
            "composite currentness boundary must be a short nonempty string"
        )
    with _REGISTRY_LOCK:
        authority = _require_composite_snapshot(snapshot)
        _assert_composite_current(authority)


__all__ = [
    "COMPOSITE_PROVENANCE_SCHEMA",
    "COMPOSITE_SCHEDULER",
    "ROOT_PROVENANCE_SCHEMA",
    "StrictCGenerationAdmissionError",
    "assert_composite_snapshot_current",
    "composite_generation_admission_snapshot",
    "composite_snapshot_provenance",
    "generation_root_admission_lock",
    "iter_composite_candidate_rows",
    "materialize_composite_candidate_row",
    "materialize_validated_candidate_row",
    "validate_generation_root_for_admission_snapshot",
    "validated_candidate_rows",
    "validated_root_provenance",
]
