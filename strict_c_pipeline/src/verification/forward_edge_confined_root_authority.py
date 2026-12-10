"""Pinned confined-eager lifecycle roots for complete-graph root authority.

The artifact is derived only from the exact held D8I0/D8I1 startup manifests.
It authorizes the named root set, not decoder rules, history, confinement, or a
verifier verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any, NoReturn
import weakref

from .forward_edge_live_decoder import (
    ObjectRelativeLocation,
    derive_complete_graph_root_authority_pin,
)


SCHEMA = "forward-edge-confined-root-authority-v1"
PROFILE = "confined-eager"
D8I0_SHA256 = "8d3544e6deeb5f94516259de2636da76531de2f8d6a490d0bc2187cd51c718c9"
D8I1_SHA256 = "25b047022a56dd8645633950c1f4b31b4eb66727f44b1601159f664ec7accf02"
OBJECT_CLOSURE_SHA256 = (
    "633ab38e1a49d0ed368e758a12468186c28d8642f99645dd1e57d9d32a20eefd"
)
ARTIFACT_SHA256 = "25cd62f333586730b21ef05304d57173576588239a9594d5320489e21e7de085"
ARTIFACT_RAW_SHA256 = (
    "1e8a6a27aafa01db0d657fcee31d98c729edf6ded9b7f438039242d6f1939185"
)
ROOT_AUTHORITY_SHA256 = (
    "a8de0ab3590c8c67da9546e7607ebbdcc185feda7cdbcb7656d13403603493e4"
)
ROOT_COUNT = 14

_ARTIFACT = Path(__file__).with_name("forward_edge_confined_root_authority.json")
_DOMAIN = b"c-models-confined-root-authority-v1\0"
_ROW_DOMAIN = b"c-models-confined-root-row-v1\0"
_TOKEN = object()
_MAX_ARTIFACT_BYTES = 8 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_MINT_LOCK = threading.Lock()
_MINTS: dict[int, tuple[weakref.ReferenceType[object], str, object]] = {}


class ConfinedRootAuthorityError(RuntimeError):
    """The pinned confined root artifact failed closed."""


def _fail(message: str) -> NoReturn:
    raise ConfinedRootAuthorityError(message)


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ConfinedRootAuthorityError(
            "confined root value is not canonical JSON"
        ) from exc


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"confined root JSON duplicates key {key!r}")
        result[key] = value
    return result


def _strict_json(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("ascii", "strict"),
            object_pairs_hook=_reject_pairs,
            parse_constant=lambda token: _fail(
                f"confined root JSON contains non-finite {token}"
            ),
        )
    except ConfinedRootAuthorityError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ConfinedRootAuthorityError(
            "confined root artifact is not strict JSON"
        ) from exc
    if type(value) is not dict:
        _fail("confined root artifact is not one JSON object")
    return value


def _exact_dict(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        _fail(f"{label} shape differs")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is not lowercase SHA-256")
    return value


def _freeze(value: object) -> object:
    if type(value) is list:
        return tuple(_freeze(item) for item in value)
    if type(value) in {str, int, bool} or value is None:
        return value
    _fail("confined root canonical row contains unsupported data")


def _thaw(value: object) -> object:
    if type(value) is tuple:
        return [_thaw(item) for item in value]
    return value


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            _MINTS.pop(key, None)


def _retain_mint(instance: object, digest: str) -> object:
    key = id(instance)
    witness = object()
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0]() is not None:
            _fail("confined root mint identity collided")
        _MINTS[key] = (observed, digest, witness)
    return witness


def _mint_is_current(instance: object, digest: object, witness: object) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] == digest
            and retained[2] is witness
        )


def _stat_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_fixed_artifact_bytes(path: Path) -> bytes:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if type(nofollow) is not int or nofollow == 0:
        _fail("confined root no-follow support is unavailable")
    absolute_parent = Path(os.path.abspath(path.parent))
    try:
        resolved_parent = path.parent.resolve(strict=True)
        expected_parent = os.stat(resolved_parent, follow_symlinks=False)
    except OSError as exc:
        raise ConfinedRootAuthorityError(
            "confined root artifact parent is unavailable"
        ) from exc
    if resolved_parent != absolute_parent or not stat.S_ISDIR(expected_parent.st_mode):
        _fail("confined root artifact parent uses symlink traversal")
    directory_fd = -1
    descriptor = -1
    try:
        directory_fd = os.open(
            resolved_parent,
            os.O_RDONLY
            | os.O_CLOEXEC
            | nofollow
            | getattr(os, "O_DIRECTORY", 0),
        )
        opened_parent = os.fstat(directory_fd)
        if (
            not stat.S_ISDIR(opened_parent.st_mode)
            or (opened_parent.st_dev, opened_parent.st_ino)
            != (expected_parent.st_dev, expected_parent.st_ino)
        ):
            _fail("confined root artifact parent identity changed")
        descriptor = os.open(
            path.name,
            os.O_RDONLY
            | os.O_CLOEXEC
            | nofollow
            | getattr(os, "O_NONBLOCK", 0),
            dir_fd=directory_fd,
        )
        before = os.fstat(descriptor)
        visible_before = os.stat(
            path.name, dir_fd=directory_fd, follow_symlinks=False
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 1 <= before.st_size <= _MAX_ARTIFACT_BYTES
            or _stat_identity(before) != _stat_identity(visible_before)
        ):
            _fail("confined root artifact is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(16 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        visible_after = os.stat(
            path.name, dir_fd=directory_fd, follow_symlinks=False
        )
        parent_after = os.fstat(directory_fd)
        visible_parent = os.stat(absolute_parent, follow_symlinks=False)
        if (
            _stat_identity(before) != _stat_identity(after)
            or _stat_identity(after) != _stat_identity(visible_after)
            or len(raw) != before.st_size
            or len(raw) > _MAX_ARTIFACT_BYTES
            or (parent_after.st_dev, parent_after.st_ino)
            != (opened_parent.st_dev, opened_parent.st_ino)
            or (visible_parent.st_dev, visible_parent.st_ino)
            != (opened_parent.st_dev, opened_parent.st_ino)
        ):
            _fail("confined root artifact changed during descriptor read")
        return raw
    except ConfinedRootAuthorityError:
        raise
    except OSError as exc:
        raise ConfinedRootAuthorityError(
            "confined root artifact is unavailable"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if directory_fd >= 0:
            os.close(directory_fd)


@dataclass(frozen=True, order=True, slots=True)
class ConfinedRootRow:
    resolved_root_canonical_row: tuple[object, ...]
    row_sha256: str
    target: ObjectRelativeLocation

    def __post_init__(self) -> None:
        if (
            type(self.resolved_root_canonical_row) is not tuple
            or len(self.resolved_root_canonical_row) != 10
            or type(self.target) is not ObjectRelativeLocation
        ):
            _fail("confined root row shape differs")
        self.target.__post_init__()
        payload = _thaw(self.resolved_root_canonical_row)
        if (
            type(payload) is not list
            or payload[5] != self.target.object_index
            or payload[6] != self.target.virtual_address
        ):
            _fail("confined root row target differs")
        expected = hashlib.sha256(_ROW_DOMAIN + _canonical_bytes(payload)).hexdigest()
        if _digest(self.row_sha256, "confined root row digest") != expected:
            _fail("confined root row digest differs")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "resolved_root": _thaw(self.resolved_root_canonical_row),
            "row_sha256": self.row_sha256,
            "target": self.target.canonical_payload(),
        }


def _parse_artifact(raw: bytes) -> tuple[dict[str, object], tuple[ConfinedRootRow, ...]]:
    if type(raw) is not bytes or not 1 <= len(raw) <= _MAX_ARTIFACT_BYTES:
        _fail("confined root artifact bytes are invalid")
    document = _strict_json(raw)
    _exact_dict(document, {"artifact", "artifact_sha256"}, "confined root artifact")
    artifact = _exact_dict(
        document["artifact"],
        {
            "closure_sha256", "d8i0_sha256", "d8i1_sha256", "profile",
            "root_count", "roots", "schema",
        },
        "confined root payload",
    )
    if raw != _canonical_bytes(document) + b"\n":
        _fail("confined root artifact bytes are not canonical")
    if (
        _digest(document["artifact_sha256"], "confined root artifact digest")
        != ARTIFACT_SHA256
        or hashlib.sha256(_DOMAIN + _canonical_bytes(artifact)).hexdigest()
        != ARTIFACT_SHA256
        or hashlib.sha256(raw).hexdigest() != ARTIFACT_RAW_SHA256
    ):
        _fail("confined root artifact digest differs")
    if (
        artifact["schema"] != SCHEMA
        or artifact["profile"] != PROFILE
        or artifact["d8i0_sha256"] != D8I0_SHA256
        or artifact["d8i1_sha256"] != D8I1_SHA256
        or artifact["closure_sha256"] != OBJECT_CLOSURE_SHA256
        or artifact["root_count"] != ROOT_COUNT
        or type(artifact["root_count"]) is not int
        or type(artifact["roots"]) is not list
        or len(artifact["roots"]) != ROOT_COUNT
    ):
        _fail("confined root artifact lineage differs")
    rows: list[ConfinedRootRow] = []
    for value in artifact["roots"]:
        row = _exact_dict(
            value,
            {"resolved_root", "row_sha256", "target"},
            "confined root row",
        )
        target = row["target"]
        if (
            type(target) is not list
            or len(target) != 2
            or any(type(item) is not int for item in target)
        ):
            _fail("confined root target shape differs")
        frozen = _freeze(row["resolved_root"])
        if type(frozen) is not tuple:
            _fail("confined root canonical row shape differs")
        rows.append(
            ConfinedRootRow(
                frozen,
                row["row_sha256"],
                ObjectRelativeLocation(target[0], target[1]),
            )
        )
    result = tuple(rows)
    targets = tuple(item.target for item in result)
    if (
        result != tuple(sorted(result))
        or len(set(targets)) != ROOT_COUNT
        or len({item.row_sha256 for item in result}) != ROOT_COUNT
        or {item.target.object_index for item in result} != set(range(5))
    ):
        _fail("confined root rows are not exact and canonical")
    return artifact, result


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ConfinedRootAuthority:
    artifact_sha256: str
    artifact_raw_sha256: str
    d8i0_sha256: str
    d8i1_sha256: str
    object_closure_sha256: str
    profile: str
    roots: tuple[ConfinedRootRow, ...]
    root_entries: tuple[ObjectRelativeLocation, ...]
    root_authority_source_sha256: str
    root_authority_sha256: str
    exact_confined_startup_roots_bound: bool
    non_authoritative: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _raw: bytes = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        raw: bytes,
        roots: tuple[ConfinedRootRow, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ConfinedRootAuthority is loader-minted")
        entries = tuple(sorted(item.target for item in roots))
        pin = derive_complete_graph_root_authority_pin(
            authority_source_sha256=ARTIFACT_SHA256,
            root_entries=entries,
        )
        if pin != ROOT_AUTHORITY_SHA256:
            _fail("confined root authority pin differs")
        witness = _retain_mint(self, ARTIFACT_SHA256)
        values: dict[str, object] = {
            "artifact_sha256": ARTIFACT_SHA256,
            "artifact_raw_sha256": ARTIFACT_RAW_SHA256,
            "d8i0_sha256": D8I0_SHA256,
            "d8i1_sha256": D8I1_SHA256,
            "object_closure_sha256": OBJECT_CLOSURE_SHA256,
            "profile": PROFILE,
            "roots": roots,
            "root_entries": entries,
            "root_authority_source_sha256": ARTIFACT_SHA256,
            "root_authority_sha256": pin,
            "exact_confined_startup_roots_bound": True,
            "non_authoritative": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_raw": raw,
            "_provenance": token,
            "_mint_witness": witness,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_payload(self) -> dict[str, object]:
        if (
            self._provenance is not _TOKEN
            or not _mint_is_current(self, self.artifact_sha256, self._mint_witness)
            or type(self._raw) is not bytes
            or self.artifact_sha256 != ARTIFACT_SHA256
            or self.artifact_raw_sha256 != ARTIFACT_RAW_SHA256
            or self.d8i0_sha256 != D8I0_SHA256
            or self.d8i1_sha256 != D8I1_SHA256
            or self.object_closure_sha256 != OBJECT_CLOSURE_SHA256
            or self.profile != PROFILE
            or type(self.roots) is not tuple
            or type(self.root_entries) is not tuple
            or self.root_authority_source_sha256 != ARTIFACT_SHA256
            or self.root_authority_sha256 != ROOT_AUTHORITY_SHA256
            or self.exact_confined_startup_roots_bound is not True
            or self.non_authoritative is not True
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.test_evolution_authority is not False
        ):
            _fail("confined root authority provenance is stale")
        artifact, roots = _parse_artifact(self._raw)
        entries = tuple(sorted(item.target for item in roots))
        pin = derive_complete_graph_root_authority_pin(
            authority_source_sha256=ARTIFACT_SHA256,
            root_entries=entries,
        )
        if (
            roots != self.roots
            or entries != self.root_entries
            or pin != self.root_authority_sha256
        ):
            _fail("confined root retained evidence differs")
        return {
            **artifact,
            "artifact_raw_sha256": ARTIFACT_RAW_SHA256,
            "artifact_sha256": ARTIFACT_SHA256,
            "confinement_complete": False,
            "exact_confined_startup_roots_bound": True,
            "gap_free_history": False,
            "live_collector_provenance_bound": False,
            "non_authoritative": True,
            "root_authority_sha256": pin,
            "root_authority_source_sha256": ARTIFACT_SHA256,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "verifier_authority": False,
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("ConfinedRootAuthority cannot be serialized as authority")


def load_phase1d5_confined_root_authority() -> ConfinedRootAuthority:
    """Load the sole pinned confined-eager D8I0/D8I1 root authority."""
    raw = _read_fixed_artifact_bytes(_ARTIFACT)
    _artifact, roots = _parse_artifact(raw)
    result = ConfinedRootAuthority(_TOKEN, raw=raw, roots=roots)
    result.canonical_payload()
    return result
