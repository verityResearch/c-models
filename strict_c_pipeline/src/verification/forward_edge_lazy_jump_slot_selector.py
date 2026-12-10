"""Descriptor-held selector for the ten G6I10R lazy JUMP_SLOT sites.

The selector is ASLR-free and carries no runtime target.  It identifies only
the exact addend-zero application relocations whose already-planned ordinary
PLT page transition must be observed in the same stopped-root session.  Later
binders must join current runtime relocation and terminal evidence before any
rule can be emitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import NoReturn
import weakref

from .forward_edge_live_decoder import ObjectRelativeLocation


SCHEMA_VERSION = 1
BACKEND = "lazy-jump-slot-terminal-selector-x86_64-v1"
POLICY_SHA256 = "1d9da22317c72efcd6fa098463c23897fa29017a0cd2a159d683b73b7af221b2"
EXPECTED_SLOT_COUNT = 10
EXPECTED_PAGE_START = 0x54A000
EXPECTED_PAGE_END = 0x54B000
MAX_POLICY_BYTES = 65_536
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_PATH = Path(__file__).with_name(
    "forward_edge_lazy_jump_slot_selector.json"
)
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]
] = {}


class LazyJumpSlotSelectorError(RuntimeError):
    """The pinned G6I10R selector failed closed."""


def _fail(message: str) -> NoReturn:
    raise LazyJumpSlotSelectorError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LazyJumpSlotSelectorError(
            "lazy JUMP_SLOT selector is not canonical JSON"
        ) from exc


def _uint(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is malformed")
    return value


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def remove(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            current = _MINTS.get(key)
            if current is not None and current[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, remove)
    with _MINT_LOCK:
        prior = _MINTS.get(key)
        if prior is not None and prior[0]() is not None:
            _fail("lazy JUMP_SLOT selector mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(retained[2], sources, strict=True)
        )
        and hmac.compare_digest(retained[3], state)
    )


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"lazy JUMP_SLOT selector has duplicate key {key!r}")
        result[key] = value
    return result


def _read_policy() -> tuple[bytes, tuple[int, ...]]:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if type(nofollow) is not int or nofollow == 0:
        _fail("lazy JUMP_SLOT selector no-follow support is unavailable")
    descriptor = -1
    try:
        descriptor = os.open(
            _POLICY_PATH,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | nofollow,
        )
        before = os.fstat(descriptor)
        identity = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_nlink,
            before.st_uid,
            before.st_gid,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or not 0 < before.st_size <= MAX_POLICY_BYTES
        ):
            _fail("lazy JUMP_SLOT selector is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 65_536))
            if not chunk:
                _fail("lazy JUMP_SLOT selector read ended early")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            _fail("lazy JUMP_SLOT selector grew during read")
        after = os.fstat(descriptor)
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_nlink,
            after.st_uid,
            after.st_gid,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if after_identity != identity:
            _fail("lazy JUMP_SLOT selector changed during descriptor read")
        return b"".join(chunks), identity
    except OSError as exc:
        raise LazyJumpSlotSelectorError(
            "lazy JUMP_SLOT selector cannot be opened safely"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass(frozen=True, order=True, slots=True)
class LazyJumpSlotSelector:
    site: ObjectRelativeLocation
    slot_virtual_address: int
    relocation_sha256: str

    def canonical_payload(self) -> dict[str, object]:
        if type(self.site) is not ObjectRelativeLocation:
            _fail("lazy JUMP_SLOT selector site has the wrong exact type")
        slot = _uint(
            self.slot_virtual_address,
            "lazy JUMP_SLOT selector slot",
            positive=True,
        )
        if (
            self.site.object_index != 0
            or self.site.virtual_address <= 0
            or not EXPECTED_PAGE_START <= slot < EXPECTED_PAGE_END
            or slot > EXPECTED_PAGE_END - 8
            or slot % 8 != 0
        ):
            _fail("lazy JUMP_SLOT selector row is outside the pinned page")
        return {
            "relocation_sha256": _digest(
                self.relocation_sha256,
                "lazy JUMP_SLOT selector relocation",
            ),
            "site": self.site.canonical_payload(),
            "slot_virtual_address": slot,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LazyJumpSlotSelectorPolicy:
    selectors: tuple[LazyJumpSlotSelector, ...]
    page_start: int
    page_end: int
    policy_sha256: str
    schema_version: int
    backend: str
    _raw: bytes = field(repr=False, compare=False)
    _descriptor_identity: tuple[int, ...] = field(repr=False, compare=False)
    _witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        raw: bytes,
        descriptor_identity: tuple[int, ...],
        selectors: tuple[LazyJumpSlotSelector, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LazyJumpSlotSelectorPolicy is loader-minted")
        object.__setattr__(self, "selectors", selectors)
        object.__setattr__(self, "page_start", EXPECTED_PAGE_START)
        object.__setattr__(self, "page_end", EXPECTED_PAGE_END)
        object.__setattr__(self, "policy_sha256", _sha(raw))
        object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        object.__setattr__(self, "backend", BACKEND)
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_descriptor_identity", descriptor_identity)
        state = self._state_bytes()
        object.__setattr__(self, "_witness", _retain(
            self, self._sources(), state
        ))

    def _sources(self) -> tuple[object, ...]:
        return (self.selectors, self._raw, self._descriptor_identity)

    def _state_bytes(self) -> bytes:
        return _canonical({
            "backend": self.backend,
            "page_end": self.page_end,
            "page_start": self.page_start,
            "policy_sha256": self.policy_sha256,
            "schema_version": self.schema_version,
            "selectors": [
                row.canonical_payload() for row in self.selectors
            ],
        })

    def _fast_validate(self) -> bool:
        try:
            state = self._state_bytes()
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is LazyJumpSlotSelectorPolicy
            and _current(self, self._witness, self._sources(), state)
            and self.policy_sha256 == POLICY_SHA256 == _sha(self._raw)
            and self.schema_version == SCHEMA_VERSION
            and self.backend == BACKEND
            and self.page_start == EXPECTED_PAGE_START
            and self.page_end == EXPECTED_PAGE_END
            and len(self.selectors) == EXPECTED_SLOT_COUNT
            and len({row.site for row in self.selectors})
            == EXPECTED_SLOT_COUNT
            and len({
                row.slot_virtual_address for row in self.selectors
            }) == EXPECTED_SLOT_COUNT
            and len({
                row.relocation_sha256 for row in self.selectors
            }) == EXPECTED_SLOT_COUNT
        )

    def canonical_bytes(self) -> bytes:
        raw, identity = _read_policy()
        if (
            not self._fast_validate()
            or not hmac.compare_digest(raw, self._raw)
            or identity != self._descriptor_identity
        ):
            _fail("lazy JUMP_SLOT selector policy is stale or replaced")
        return self._raw

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LazyJumpSlotSelectorPolicy cannot be serialized")


def load_lazy_jump_slot_selector() -> LazyJumpSlotSelectorPolicy:
    raw, identity = _read_policy()
    if _sha(raw) != POLICY_SHA256:
        _fail("lazy JUMP_SLOT selector digest differs")
    try:
        payload = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_reject_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LazyJumpSlotSelectorError(
            "lazy JUMP_SLOT selector is invalid JSON"
        ) from exc
    if (
        type(payload) is not dict
        or set(payload) != {
            "backend",
            "page_end",
            "page_start",
            "schema_version",
            "selectors",
        }
        or payload["backend"] != BACKEND
        or payload["schema_version"] != SCHEMA_VERSION
        or payload["page_start"] != EXPECTED_PAGE_START
        or payload["page_end"] != EXPECTED_PAGE_END
        or type(payload["selectors"]) is not list
        or len(payload["selectors"]) != EXPECTED_SLOT_COUNT
    ):
        _fail("lazy JUMP_SLOT selector envelope differs")
    selectors: list[LazyJumpSlotSelector] = []
    for item in payload["selectors"]:
        if type(item) is not dict or set(item) != {
            "relocation_sha256",
            "site",
            "slot_virtual_address",
        }:
            _fail("lazy JUMP_SLOT selector row shape differs")
        site = item["site"]
        if (
            type(site) is not list
            or len(site) != 2
            or any(type(value) is not int or value < 0 for value in site)
        ):
            _fail("lazy JUMP_SLOT selector site is malformed")
        row = LazyJumpSlotSelector(
            ObjectRelativeLocation(site[0], site[1]),
            item["slot_virtual_address"],
            item["relocation_sha256"],
        )
        row.canonical_payload()
        selectors.append(row)
    exact = tuple(sorted(selectors))
    if len({row.site for row in exact}) != EXPECTED_SLOT_COUNT:
        _fail("lazy JUMP_SLOT selector sites are not unique")
    if len({
        row.slot_virtual_address for row in exact
    }) != EXPECTED_SLOT_COUNT:
        _fail("lazy JUMP_SLOT selector slots are not unique")
    if len({
        row.relocation_sha256 for row in exact
    }) != EXPECTED_SLOT_COUNT:
        _fail("lazy JUMP_SLOT selector relocations are not unique")
    result = LazyJumpSlotSelectorPolicy(_TOKEN, raw, identity, exact)
    if not result._fast_validate():
        _fail("lazy JUMP_SLOT selector policy mint failed")
    return result


__all__ = [
    "BACKEND",
    "EXPECTED_PAGE_END",
    "EXPECTED_PAGE_START",
    "EXPECTED_SLOT_COUNT",
    "LazyJumpSlotSelector",
    "LazyJumpSlotSelectorError",
    "LazyJumpSlotSelectorPolicy",
    "POLICY_SHA256",
    "SCHEMA_VERSION",
    "load_lazy_jump_slot_selector",
]
