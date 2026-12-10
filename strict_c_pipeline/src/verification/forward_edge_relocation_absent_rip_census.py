"""Bounded planning census for the 27 post-G6I10R relocation-absent RIP sites."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import struct
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

from . import forward_edge_lazy_jump_slot_rule_reachability as _reachability_module
from .forward_edge_independent_rule_reachability import IndirectSiteDisposition
from .forward_edge_lazy_jump_slot_rule_reachability import (
    LazyJumpSlotRuleReachabilityInventory,
)
from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_nonzero_addend_rip_slot_plan import (
    RELOCATION_ABSENT,
    NonzeroAddendRipSlotMonitorPlan,
)
from .forward_edge_pre_root_indirect import ExactIndirectOperand
from .forward_edge_resolver_rip_frontier_provenance import (
    ResolverRipFrontierDisposition,
)
from .forward_edge_runtime_object_bijection import RuntimeHeldObject, RuntimeObjectSeal

SCHEMA_VERSION = 2
BACKEND = "relocation-absent-rip-census-x86_64-v2"
MAX_OBJECT_BYTES = 64 * 1024 * 1024
MAX_CANONICAL_BYTES = 512 * 1024
_DOMAIN = b"c-models/g6i10s/relocation-absent-rip-census/v2\0"
_TOKEN = object()
_MINTS: dict[int, tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes]] = {}
_MINT_LOCK = threading.Lock()

ASAN_WRITABLE_INTERCEPTOR = "asan_writable_interceptor"
TERMINAL_ZERO_CANDIDATE = "terminal_zero_candidate"
LOADER_RELRO_RUNTIME_HOOK = "loader_relro_runtime_hook"

_APP_SHA256 = "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
_LOADER_SHA256 = "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
_LIBC_SHA256 = "d8db8739a1633c972cec6a4fe0566bdcec6fd088f98723492ab0361f66238f75"
_ROOT_OBJECT_INDEXES = (0, 1, 2, 3, 4)
RETAINED_OBJECT_INDEXES = (0, 1, 3)

# (object, site, terminator, slot, class)
_EXPECTED_ROWS = (
    (0, 4365037, "jump_indirect", 5616472, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4365101, "jump_indirect", 5616464, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4489878, "call_indirect", 5618152, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4490509, "jump_indirect", 5618152, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4496424, "call_indirect", 5617232, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4497072, "jump_indirect", 5617232, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4502158, "call_indirect", 5616664, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4502784, "jump_indirect", 5616664, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4508656, "jump_indirect", 5616672, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4525090, "jump_indirect", 5617984, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4526410, "call_indirect", 5617720, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4566848, "call_indirect", 5616248, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4568016, "jump_indirect", 5616248, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4889825, "jump_indirect", 5617232, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4889860, "jump_indirect", 5616248, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4962292, "jump_indirect", 5614552, ASAN_WRITABLE_INTERCEPTOR),
    (0, 4962308, "jump_indirect", 5614544, ASAN_WRITABLE_INTERCEPTOR),
    (0, 5195217, "call_indirect", 11011040, TERMINAL_ZERO_CANDIDATE),
    (0, 5195367, "call_indirect", 11011024, TERMINAL_ZERO_CANDIDATE),
    (0, 5195379, "call_indirect", 11011032, TERMINAL_ZERO_CANDIDATE),
    (1, 80587, "call_indirect", 227856, LOADER_RELRO_RUNTIME_HOOK),
    (1, 80808, "call_indirect", 227888, LOADER_RELRO_RUNTIME_HOOK),
    (1, 80840, "call_indirect", 227880, LOADER_RELRO_RUNTIME_HOOK),
    (1, 80856, "call_indirect", 227856, LOADER_RELRO_RUNTIME_HOOK),
    (1, 81073, "call_indirect", 227848, LOADER_RELRO_RUNTIME_HOOK),
    (1, 81147, "call_indirect", 227856, LOADER_RELRO_RUNTIME_HOOK),
    (1, 84460, "call_indirect", 227864, LOADER_RELRO_RUNTIME_HOOK),
)
EXPECTED_SITE_COUNT = 27
EXPECTED_SLOT_COUNT = 19

# Every exact loader initialization store.  Application ASan slots are
# deliberately excluded: their LEA references do not prove a write.
# (object, destination slot, writer instruction, source register index)
_INITIALIZER_WRITES = (
    (1, 227848, 119333, 0),
    (1, 227848, 120228, 0),
    (1, 227856, 119319, 0),
    (1, 227856, 120221, 13),
    (1, 227864, 119305, 0),
    (1, 227864, 120214, 14),
    (1, 227880, 85690, 0),
    (1, 227880, 120727, 2),
    (1, 227888, 85683, 0),
    (1, 227888, 120679, 2),
)
_EXPECTED_INITIALIZER_WRITER_COUNT = 10
_EXPECTED_INITIALIZER_WRITERS_PER_SLOT = 2


class RelocationAbsentRipCensusError(RuntimeError):
    """The proposed G6I10S census is stale, malformed, or cross-spliced."""


def _fail(message: str) -> NoReturn:
    raise RelocationAbsentRipCensusError(message)


def _check(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("relocation-absent RIP census deadline expired")


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("deadline_monotonic must be finite")
    result = float(value)
    _check(result)
    return result


def _canonical(value: object) -> bytes:
    try:
        raw = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise RelocationAbsentRipCensusError(
            "relocation-absent RIP census is not canonical JSON"
        ) from exc
    if len(raw) > MAX_CANONICAL_BYTES:
        _fail("relocation-absent RIP census exceeds byte capacity")
    return raw


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _release(key: int, reference: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        current = _MINTS.get(key)
        if current is not None and current[0] is reference:
            _MINTS.pop(key, None)


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)
    reference = weakref.ref(
        owner, lambda observed, retained_key=key: _release(retained_key, observed)
    )
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("relocation-absent RIP census mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object, witness: object, sources: tuple[object, ...], state: bytes
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(a is b for a, b in zip(retained[2], sources, strict=True))
        and hmac.compare_digest(retained[3], state)
    )


def _fast_source_state_is_current(
    reachability: LazyJumpSlotRuleReachabilityInventory,
    reachability_state: bytes,
    plan: NonzeroAddendRipSlotMonitorPlan,
    plan_state: bytes,
    deadline: float | None,
) -> bool:
    try:
        current_reachability_state = reachability._state_bytes(deadline)
        current_reachability_publication = reachability._unsigned_bytes(deadline)
        current_plan_state = plan._state_bytes(deadline)
        return bool(
            plan._fast_validate()
            and _reachability_module._current(
                reachability,
                reachability._witness,
                reachability._sources(),
                current_reachability_state,
            )
            and hmac.compare_digest(
                current_reachability_state, reachability._state
            )
            and hmac.compare_digest(current_plan_state, plan._state)
            and hmac.compare_digest(
                reachability_state,
                current_reachability_publication,
            )
            and hmac.compare_digest(plan_state, current_plan_state)
            and (
                reachability._binding._terminal._planning_plan._g6i10m_plan
                is plan
            )
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _held_bytes(held: RuntimeHeldObject, deadline: float | None) -> bytes:
    if held.size > MAX_OBJECT_BYTES:
        _fail("held object exceeds G6I10S byte capacity")
    try:
        stat = os.fstat(held.descriptor_number)
    except OSError as exc:
        raise RelocationAbsentRipCensusError("held object descriptor is unavailable") from exc
    try:
        device = tuple(int(part, 16) for part in held.device.split(":"))
    except ValueError:
        _fail("held object device is malformed")
    if (
        stat.st_size != held.size
        or device != (os.major(stat.st_dev), os.minor(stat.st_dev))
        or stat.st_ino != held.inode
    ):
        _fail("held object descriptor identity differs")
    chunks: list[bytes] = []
    offset = 0
    while offset < held.size:
        _check(deadline)
        chunk = os.pread(held.descriptor_number, min(65536, held.size - offset), offset)
        if not chunk:
            _fail("held object descriptor truncated")
        chunks.append(chunk)
        offset += len(chunk)
    if os.pread(held.descriptor_number, 1, held.size):
        _fail("held object descriptor grew")
    raw = b"".join(chunks)
    if _sha(raw) != held.sha256:
        _fail("held object descriptor digest differs")
    return raw


def _profiled_held_objects(
    root_seal: RuntimeObjectSeal,
) -> tuple[RuntimeHeldObject, RuntimeHeldObject, RuntimeHeldObject]:
    if type(root_seal) is not RuntimeObjectSeal:
        raise TypeError("root_seal must be one exact runtime object seal")
    held = {row.object_index: row for row in root_seal.held_objects}
    if (
        len(held) != len(root_seal.held_objects)
        or tuple(row.object_index for row in root_seal.held_objects)
        != _ROOT_OBJECT_INDEXES
    ):
        _fail("held object indexes alias or differ from the exact closure")
    for index, digest in (
        (0, _APP_SHA256),
        (1, _LOADER_SHA256),
        (3, _LIBC_SHA256),
    ):
        if (
            type(held.get(index)) is not RuntimeHeldObject
            or held[index].sha256 != digest
        ):
            _fail("G6I10S held object profile or lineage differs")
    return held[0], held[1], held[3]


def _validated_object_bytes(
    held_objects: tuple[
        RuntimeHeldObject,
        RuntimeHeldObject,
        RuntimeHeldObject,
    ],
    object_bytes: tuple[bytes, bytes, bytes],
    deadline: float | None,
) -> tuple[bytes, bytes, bytes]:
    if (
        type(object_bytes) is not tuple
        or len(object_bytes) != len(RETAINED_OBJECT_INDEXES)
        or any(type(raw) is not bytes for raw in object_bytes)
    ):
        _fail("G6I10S retained object bytes are malformed")
    for held, raw in zip(held_objects, object_bytes, strict=True):
        _check(deadline)
        if (
            held.size > MAX_OBJECT_BYTES
            or len(raw) != held.size
            or _sha(raw) != held.sha256
        ):
            _fail("G6I10S retained object bytes differ from held identity")
    return object_bytes


def _capture_relocation_absent_rip_object_bytes(
    root_seal: RuntimeObjectSeal,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Authenticate and retain app, loader, and libc while descriptors are live."""
    deadline = _deadline(deadline_monotonic)
    held_objects = _profiled_held_objects(root_seal)
    return _validated_object_bytes(
        held_objects,
        tuple(_held_bytes(held, deadline) for held in held_objects),
        deadline,
    )


def _bind_relocation_absent_rip_object_bytes(
    root_seal: RuntimeObjectSeal,
    held_object_bytes: tuple[bytes, ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Retain the profiled ELFs from an already authenticated live snapshot."""
    deadline = _deadline(deadline_monotonic)
    held_objects = _profiled_held_objects(root_seal)
    if (
        type(held_object_bytes) is not tuple
        or len(held_object_bytes) != len(root_seal.held_objects)
        or any(type(raw) is not bytes for raw in held_object_bytes)
    ):
        _fail("G6I10S live object byte closure is malformed")
    return _validated_object_bytes(
        held_objects,
        (
            held_object_bytes[0],
            held_object_bytes[1],
            held_object_bytes[3],
        ),
        deadline,
    )


def _elf_segments(raw: bytes) -> tuple[tuple[int, int, int, int, int, int], ...]:
    if len(raw) < 64 or raw[:6] != b"\x7fELF\x02\x01":
        _fail("held object is not little-endian ELF64")
    try:
        phoff = struct.unpack_from("<Q", raw, 32)[0]
        phentsize, phnum = struct.unpack_from("<HH", raw, 54)
    except struct.error as exc:
        raise RelocationAbsentRipCensusError("held ELF header is truncated") from exc
    if phentsize != 56 or not 1 <= phnum <= 1024 or phoff + phentsize * phnum > len(raw):
        _fail("held ELF program header table is malformed")
    rows: list[tuple[int, int, int, int, int, int]] = []
    for ordinal in range(phnum):
        offset = phoff + ordinal * phentsize
        kind, flags = struct.unpack_from("<II", raw, offset)
        file_offset, virtual, _physical, file_size, memory_size = (
            struct.unpack_from("<QQQQQ", raw, offset + 8)
        )
        if (
            file_size > memory_size
            or file_offset + file_size > len(raw)
            or virtual + memory_size >= 1 << 64
        ):
            _fail("held ELF segment bounds are malformed")
        if kind in {1, 0x6474E552}:
            rows.append(
                (kind, flags, virtual, file_offset, file_size, memory_size)
            )
    if not any(row[0] == 1 for row in rows):
        _fail("held ELF has no load segment")
    if not any(row[0] == 0x6474E552 for row in rows):
        _fail("held ELF has no GNU_RELRO segment")
    return tuple(rows)


def _window(
    raw: bytes,
    segments: tuple[tuple[int, int, int, int, int, int], ...],
    address: int,
    size: int,
    *,
    required_flags: int = 0,
) -> tuple[int, bytes]:
    matches = [
        file_offset + address - virtual
        for kind, flags, virtual, file_offset, file_size, _memory_size in segments
        if kind == 1
        and flags & required_flags == required_flags
        and virtual <= address
        and address + size <= virtual + file_size
    ]
    if len(matches) != 1:
        _fail("held code address lacks one file-backed mapping")
    offset = matches[0]
    return offset, raw[offset : offset + size]


def _validate_relro_destination(
    segments: tuple[tuple[int, int, int, int, int, int], ...],
    destination: int,
) -> None:
    writable = [
        row
        for row in segments
        if row[0] == 1
        and row[1] & 0x02
        and row[2] <= destination
        and destination + 8 <= row[2] + row[5]
    ]
    relro = [
        row
        for row in segments
        if row[0] == 0x6474E552
        and row[2] <= destination
        and destination + 8 <= row[2] + row[5]
    ]
    if len(writable) != 1 or len(relro) != 1:
        _fail("loader initialization destination lacks exact writable RELRO bounds")


def _decode_initialization_write(
    raw: bytes,
    segments: tuple[tuple[int, int, int, int, int, int], ...],
    *,
    object_index: int,
    destination_slot: int,
    writer_address: int,
    expected_source_register: int,
) -> HeldInitializationWriteFingerprint:
    """Decode one exact ``mov r64, [RIP+disp32]`` destination store."""
    file_offset, instruction = _window(
        raw, segments, writer_address, 7, required_flags=0x01
    )
    rex, opcode, modrm = instruction[:3]
    if (
        rex not in {0x48, 0x4C}
        or opcode != 0x89
        or modrm & 0xC7 != 0x05
    ):
        _fail("loader initialization writer opcode is not exact RIP-relative MOV")
    source_register = ((modrm >> 3) & 7) + (8 if rex & 0x04 else 0)
    displacement = int.from_bytes(instruction[3:7], "little", signed=True)
    decoded_destination = writer_address + 7 + displacement
    if (
        decoded_destination != destination_slot
        or source_register != expected_source_register
    ):
        _fail("loader initialization writer destination or source differs")
    _validate_relro_destination(segments, decoded_destination)
    return HeldInitializationWriteFingerprint(
        object_index,
        _sha(raw),
        writer_address,
        file_offset,
        instruction.hex(),
        _sha(instruction),
        7,
        "mov_r64_to_rip_relative_m64",
        displacement,
        8,
        decoded_destination,
        source_register,
    )


@dataclass(frozen=True, order=True, slots=True)
class HeldInitializationWriteFingerprint:
    object_index: int
    object_sha256: str
    writer_virtual_address: int
    writer_file_offset: int
    instruction_hex: str
    instruction_sha256: str
    instruction_size: int
    instruction_semantics: str
    signed_displacement: int
    store_width: int
    destination_slot_virtual_address: int
    source_register_index: int

    def canonical_payload(self) -> dict[str, object]:
        return {
            "destination_slot_virtual_address": (
                self.destination_slot_virtual_address
            ),
            "instruction_hex": self.instruction_hex,
            "instruction_size": self.instruction_size,
            "instruction_semantics": self.instruction_semantics,
            "instruction_sha256": self.instruction_sha256,
            "object_index": self.object_index,
            "object_sha256": self.object_sha256,
            "signed_displacement": self.signed_displacement,
            "source_register_index": self.source_register_index,
            "store_width": self.store_width,
            "writer_file_offset": self.writer_file_offset,
            "writer_virtual_address": self.writer_virtual_address,
        }


@dataclass(frozen=True, order=True, slots=True)
class RelocationAbsentRipCensusRow:
    site: ObjectRelativeLocation
    terminator: str
    classification: str
    slot_virtual_address: int
    object_sha256: str
    operand: ExactIndirectOperand
    instruction_file_offset: int
    instruction_hex: str
    instruction_sha256: str
    initialization_writes: tuple[HeldInitializationWriteFingerprint, ...]

    def canonical_payload(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "initialization_writes": [
                row.canonical_payload() for row in self.initialization_writes
            ],
            "instruction_file_offset": self.instruction_file_offset,
            "instruction_hex": self.instruction_hex,
            "instruction_sha256": self.instruction_sha256,
            "object_sha256": self.object_sha256,
            "operand": {
                "base_register_index": self.operand.base_register_index,
                "displacement": self.operand.displacement,
                "index_register_index": self.operand.index_register_index,
                "instruction_size": self.operand.instruction_size,
                "operand_kind": self.operand.operand_kind,
                "register_index": self.operand.register_index,
                "rip_relative": self.operand.rip_relative,
                "scale": self.operand.scale,
                "terminator": self.operand.terminator,
            },
            "site": self.site.canonical_payload(),
            "slot_virtual_address": self.slot_virtual_address,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class RelocationAbsentRipCensus:
    source_reachability_sha256: str
    source_plan_sha256: str
    rows: tuple[RelocationAbsentRipCensusRow, ...]
    site_count: int
    slot_count: int
    classification_counts: tuple[tuple[str, int, int], ...]
    retained_object_indexes: tuple[int, ...]
    retained_object_sha256s: tuple[str, ...]
    schema_version: int
    backend: str
    census_sha256: str
    _reachability: LazyJumpSlotRuleReachabilityInventory = field(repr=False)
    _plan: NonzeroAddendRipSlotMonitorPlan = field(repr=False)
    _held_objects: tuple[RuntimeHeldObject, ...] = field(repr=False)
    _object_bytes: tuple[bytes, bytes, bytes] = field(repr=False)
    _source_states: tuple[bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        reachability: LazyJumpSlotRuleReachabilityInventory,
        plan: NonzeroAddendRipSlotMonitorPlan,
        held_objects: tuple[RuntimeHeldObject, ...],
        object_bytes: tuple[bytes, bytes, bytes],
        source_states: tuple[bytes, bytes],
        rows: tuple[RelocationAbsentRipCensusRow, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("RelocationAbsentRipCensus is factory-minted")
        counts = tuple(
            (
                name,
                sum(row.classification == name for row in rows),
                len({(row.site.object_index, row.slot_virtual_address) for row in rows if row.classification == name}),
            )
            for name in (
                ASAN_WRITABLE_INTERCEPTOR,
                TERMINAL_ZERO_CANDIDATE,
                LOADER_RELRO_RUNTIME_HOOK,
            )
        )
        values = {
            "source_reachability_sha256": reachability.inventory_sha256,
            "source_plan_sha256": plan.plan_sha256,
            "rows": rows,
            "site_count": len(rows),
            "slot_count": len({(r.site.object_index, r.slot_virtual_address) for r in rows}),
            "classification_counts": counts,
            "retained_object_indexes": tuple(
                row.object_index for row in held_objects
            ),
            "retained_object_sha256s": tuple(
                row.sha256 for row in held_objects
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "census_sha256": "",
            "_reachability": reachability,
            "_plan": plan,
            "_held_objects": held_objects,
            "_object_bytes": object_bytes,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "census_sha256", _sha(_DOMAIN + self._unsigned_bytes()))
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_witness", _retain(self, self._sources(), state))

    def _sources(self) -> tuple[object, ...]:
        return (
            self._reachability,
            self._plan,
            self._held_objects,
            self._object_bytes,
            self.rows,
            self._source_states,
            self._state,
        )

    def _object_bytes_are_current(self) -> bool:
        try:
            return bool(
                len(self._held_objects) == len(RETAINED_OBJECT_INDEXES)
                and tuple(row.object_index for row in self._held_objects)
                == RETAINED_OBJECT_INDEXES
                and self.retained_object_indexes == RETAINED_OBJECT_INDEXES
                and self.retained_object_sha256s
                == tuple(row.sha256 for row in self._held_objects)
                and _validated_object_bytes(
                    (
                        self._held_objects[0],
                        self._held_objects[1],
                        self._held_objects[2],
                    ),
                    self._object_bytes,
                    None,
                )
            )
        except (TypeError, RelocationAbsentRipCensusError):
            return False

    def _unsigned_bytes(self) -> bytes:
        return _canonical(self.canonical_payload(validate=False, include_digest=False))

    def _fast_validate(self) -> bool:
        try:
            exact_lineage = (
                self._reachability._binding._terminal._planning_plan._g6i10m_plan
                is self._plan
            )
            state = _canonical(self.canonical_payload(validate=False))
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            type(self) is RelocationAbsentRipCensus
            and exact_lineage
            and self._object_bytes_are_current()
            and type(self._source_states) is tuple
            and len(self._source_states) == 2
            and all(type(item) is bytes and item for item in self._source_states)
            and _current(self, self._witness, self._sources(), state)
            and hmac.compare_digest(state, self._state)
            and self.census_sha256 == _sha(_DOMAIN + self._unsigned_bytes())
        )

    def canonical_payload(
        self, *, validate: bool = True, include_digest: bool = True
    ) -> dict[str, object]:
        payload = {
            "backend": self.backend,
            "classification_counts": [list(row) for row in self.classification_counts],
            "retained_object_indexes": list(self.retained_object_indexes),
            "retained_object_sha256s": list(self.retained_object_sha256s),
            "rows": [row.canonical_payload() for row in self.rows],
            "schema_version": self.schema_version,
            "site_count": self.site_count,
            "slot_count": self.slot_count,
            "source_plan_sha256": self.source_plan_sha256,
            "source_reachability_sha256": self.source_reachability_sha256,
        }
        if include_digest:
            payload["census_sha256"] = self.census_sha256
        if validate:
            try:
                exact_lineage = (
                    self._reachability._binding._terminal._planning_plan._g6i10m_plan
                    is self._plan
                )
                source_states = (
                    self._reachability.canonical_bytes(),
                    self._plan.canonical_bytes(),
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise RelocationAbsentRipCensusError(
                    "relocation-absent RIP census source is stale"
                ) from exc
            state = _canonical(payload)
            if (
                not self._fast_validate()
                or not exact_lineage
                or source_states != self._source_states
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("relocation-absent RIP census is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("RelocationAbsentRipCensus cannot be serialized")


def build_relocation_absent_rip_census(
    reachability: LazyJumpSlotRuleReachabilityInventory,
    plan: NonzeroAddendRipSlotMonitorPlan,
    *,
    deadline_monotonic: float | None = None,
    _validated_source_states: tuple[bytes, bytes] | None = None,
    _validated_object_bytes_snapshot: tuple[bytes, bytes, bytes] | None = None,
) -> RelocationAbsentRipCensus:
    """Mint the planning-only census from exact post-R and freshly retained M."""
    deadline = _deadline(deadline_monotonic)
    if type(reachability) is not LazyJumpSlotRuleReachabilityInventory:
        raise TypeError("reachability must be one exact G6I10R inventory")
    if type(plan) is not NonzeroAddendRipSlotMonitorPlan:
        raise TypeError("plan must be one exact G6I10M plan")
    try:
        retained_plan = reachability._binding._terminal._planning_plan._g6i10m_plan
        root_seal = plan._inventory._root_seal
    except AttributeError:
        _fail("G6I10S source lineage is incomplete")
    if retained_plan is not plan:
        _fail("G6I10S sources are stale or cross-spliced")
    if _validated_source_states is None:
        reachability_state = reachability.canonical_bytes(deadline)
        plan_state = plan.canonical_bytes(deadline)
    else:
        if (
            type(_validated_source_states) is not tuple
            or len(_validated_source_states) != 2
            or any(type(state) is not bytes for state in _validated_source_states)
            or not _fast_source_state_is_current(
                reachability,
                _validated_source_states[0],
                plan,
                _validated_source_states[1],
                deadline,
            )
        ):
            _fail("validated G6I10R/G6I10M source states are stale")
        reachability_state, plan_state = _validated_source_states

    expected = {
        (ObjectRelativeLocation(obj, site), term, slot): classification
        for obj, site, term, slot, classification in _EXPECTED_ROWS
    }
    absent = tuple(row for row in plan.dispositions if row.outcome == RELOCATION_ABSENT)
    absent_keys = {(row.site, row.terminator, row.slot_virtual_address) for row in absent}
    if len(absent) != 27 or len(absent_keys) != 27 or absent_keys != set(expected):
        _fail("G6I10M relocation-absent row census drifted")
    missing = {
        (row.site, row.terminator)
        for row in reachability.dispositions
        if type(row) is IndirectSiteDisposition and row.status == "missing_family"
    }
    if any((site, term) not in missing for site, term, _slot in expected):
        _fail("post-G6I10R missing RIP census differs")
    frontier_by_site = {
        row.site: row
        for row in plan._frontier.dispositions
        if type(row) is ResolverRipFrontierDisposition
    }
    if len(frontier_by_site) != len(plan._frontier.dispositions):
        _fail("G6I10M frontier has duplicate or malformed rows")

    held_objects = _profiled_held_objects(root_seal)
    if _validated_object_bytes_snapshot is None:
        retained_object_bytes = _capture_relocation_absent_rip_object_bytes(
            root_seal,
            deadline_monotonic=deadline,
        )
    else:
        retained_object_bytes = _validated_object_bytes(
            held_objects,
            _validated_object_bytes_snapshot,
            deadline,
        )
    held = {row.object_index: row for row in held_objects}
    object_bytes = {
        item.object_index: raw
        for item, raw in zip(
            held_objects,
            retained_object_bytes,
            strict=True,
        )
    }
    segments = {index: _elf_segments(raw) for index, raw in object_bytes.items()}

    initializer_keys = tuple(
        (object_index, slot, writer)
        for object_index, slot, writer, _source in _INITIALIZER_WRITES
    )
    loader_slots = {
        (object_index, slot)
        for object_index, _site, _term, slot, classification in _EXPECTED_ROWS
        if classification == LOADER_RELRO_RUNTIME_HOOK
    }
    writer_slots = {
        (object_index, slot)
        for object_index, slot, _writer, _source in _INITIALIZER_WRITES
    }
    if (
        len(_INITIALIZER_WRITES) != _EXPECTED_INITIALIZER_WRITER_COUNT
        or len(set(initializer_keys)) != len(initializer_keys)
        or writer_slots != loader_slots
        or any(
            sum(
                (object_index, slot) == key
                for object_index, slot, _writer, _source in _INITIALIZER_WRITES
            )
            != _EXPECTED_INITIALIZER_WRITERS_PER_SLOT
            for key in writer_slots
        )
    ):
        _fail("loader initialization writer census drifted or lost duplicates")
    fingerprints_lists: dict[
        tuple[int, int], list[HeldInitializationWriteFingerprint]
    ] = {}
    for index, slot, writer, source_register in _INITIALIZER_WRITES:
        _check(deadline)
        fingerprint = _decode_initialization_write(
            object_bytes[index],
            segments[index],
            object_index=index,
            destination_slot=slot,
            writer_address=writer,
            expected_source_register=source_register,
        )
        fingerprints_lists.setdefault((index, slot), []).append(fingerprint)
    fingerprints = {
        key: tuple(sorted(values)) for key, values in fingerprints_lists.items()
    }

    rows: list[RelocationAbsentRipCensusRow] = []
    for ordinal, (key, classification) in enumerate(sorted(expected.items())):
        if ordinal % 8 == 0:
            _check(deadline)
        site, terminator, slot = key
        frontier = frontier_by_site.get(site)
        if (
            type(frontier) is not ResolverRipFrontierDisposition
            or frontier.terminator != terminator
            or frontier.slot_virtual_address != slot
            or type(frontier.operand) is not ExactIndirectOperand
            or frontier.operand.terminator != terminator
            or frontier.operand.operand_kind != "memory"
            or frontier.operand.rip_relative is not True
        ):
            _fail("G6I10M relocation-absent operand evidence differs")
        offset, raw = _window(
            object_bytes[site.object_index],
            segments[site.object_index],
            site.virtual_address,
            frontier.operand.instruction_size,
            required_flags=0x01,
        )
        rows.append(RelocationAbsentRipCensusRow(
            site,
            terminator,
            classification,
            slot,
            held[site.object_index].sha256,
            frontier.operand,
            offset,
            raw.hex(),
            _sha(raw),
            fingerprints.get((site.object_index, slot), ()),
        ))
    exact = tuple(rows)
    if (
        len(exact) != EXPECTED_SITE_COUNT
        or len({(r.site.object_index, r.slot_virtual_address) for r in exact})
        != EXPECTED_SLOT_COUNT
        or sum(r.classification == ASAN_WRITABLE_INTERCEPTOR for r in exact) != 17
        or len({r.slot_virtual_address for r in exact if r.classification == ASAN_WRITABLE_INTERCEPTOR}) != 11
        or sum(r.classification == TERMINAL_ZERO_CANDIDATE for r in exact) != 3
        or sum(r.classification == LOADER_RELRO_RUNTIME_HOOK for r in exact) != 7
        or len({r.slot_virtual_address for r in exact if r.classification == LOADER_RELRO_RUNTIME_HOOK}) != 5
        or any(
            (r.classification == LOADER_RELRO_RUNTIME_HOOK)
            != bool(r.initialization_writes)
            for r in exact
        )
        or any(
            len(r.initialization_writes) != _EXPECTED_INITIALIZER_WRITERS_PER_SLOT
            for r in exact
            if r.classification == LOADER_RELRO_RUNTIME_HOOK
        )
    ):
        _fail("G6I10S classification counts, slots, or fingerprints drifted")
    result = RelocationAbsentRipCensus(
        _TOKEN,
        reachability,
        plan,
        held_objects,
        retained_object_bytes,
        (reachability_state, plan_state),
        exact,
    )
    if (
        _validated_source_states is not None
        and not _fast_source_state_is_current(
            reachability,
            reachability_state,
            plan,
            plan_state,
            deadline,
        )
    ):
        _fail("G6I10S sources changed during immediate mint")
    return result


def _build_relocation_absent_rip_census_from_validated_sources(
    reachability: LazyJumpSlotRuleReachabilityInventory,
    reachability_state: bytes,
    plan: NonzeroAddendRipSlotMonitorPlan,
    plan_state: bytes,
    *,
    deadline_monotonic: float | None = None,
    object_bytes_snapshot: tuple[bytes, bytes, bytes] | None = None,
) -> tuple[RelocationAbsentRipCensus, bytes]:
    """Fast-mint immediately after canonical R/M validation."""
    result = build_relocation_absent_rip_census(
        reachability,
        plan,
        deadline_monotonic=deadline_monotonic,
        _validated_source_states=(reachability_state, plan_state),
        _validated_object_bytes_snapshot=object_bytes_snapshot,
    )
    state = result._state
    if (
        not result._object_bytes_are_current()
        or not _current(result, result._witness, result._sources(), state)
    ):
        _fail("G6I10S result changed before publication")
    return result, state


def write_relocation_absent_rip_census_atomic(
    census: RelocationAbsentRipCensus, destination: str | os.PathLike[str]
) -> None:
    """Atomically publish one already validated census JSON artifact."""
    if type(census) is not RelocationAbsentRipCensus:
        raise TypeError("census must be one exact G6I10S result")
    path = Path(destination)
    raw = census.canonical_bytes() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


__all__ = [
    "ASAN_WRITABLE_INTERCEPTOR",
    "EXPECTED_SITE_COUNT",
    "EXPECTED_SLOT_COUNT",
    "LOADER_RELRO_RUNTIME_HOOK",
    "RETAINED_OBJECT_INDEXES",
    "TERMINAL_ZERO_CANDIDATE",
    "HeldInitializationWriteFingerprint",
    "RelocationAbsentRipCensus",
    "RelocationAbsentRipCensusError",
    "RelocationAbsentRipCensusRow",
    "build_relocation_absent_rip_census",
    "write_relocation_absent_rip_census_atomic",
]
