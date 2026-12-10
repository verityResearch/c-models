"""Pure held-byte resolution of ELF64 x86-64 startup-array relocations.

This Phase-1D5D8I1 prerequisite consumes an already state-sealed
``StartupRootManifest``.  It reconstructs the exact dynamic relocation,
dynamic-symbol, GNU version, and dependency-scope inputs from the retained
held bytes.  It can complete startup roots only when every lifecycle slot is
literal or has one statically conclusive RELA/RELR writer.

IFUNC/IRELATIVE results, lazy GOT state, complete graph rules, live collector
provenance, and verifier/rollout authority are deliberately outside this
contract.  Encountering any such dependency at a startup slot fails closed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import struct
import threading
import time
from typing import NoReturn
import weakref

from .forward_edge_object_closure import ET_DYN, ET_EXEC, ObjectClosureManifest
from .forward_edge_startup_roots import (
    LifecycleRoot,
    ObjectStartupControl,
    SourceWord,
    StartupArraySlot,
    StartupDynamicTag,
    StartupRootManifest,
)


SCHEMA_VERSION = 1
BACKEND = "pure-held-elf64-startup-relocations-x86_64-v1"

MAX_OBJECTS = 64
MAX_PROGRAM_HEADERS = 256
MAX_DYNAMIC_ENTRIES = 4_096
MAX_RELOCATIONS = 262_144
MAX_SYMBOLS = 262_144
MAX_VERSION_RECORDS = 16_384
MAX_ROOTS = 65_536
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_CLOSURE_SYMBOLS = 65_536
MAX_CLOSURE_RELOCATIONS = 65_536
MAX_CLOSURE_STRING_WORK_BYTES = 64 * 1024 * 1024
MAX_CLOSURE_NAME_HASH_BYTES = 64 * 1024 * 1024
MAX_CLOSURE_LOOKUP_CACHE_ENTRIES = 65_536
_HELD_CLOSURE_HASH_CHUNK_BYTES = 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...]],
] = {}

_PT_LOAD = 1
_PT_DYNAMIC = 2
_PF_W = 2
_PF_X = 1

_DT_NULL = 0
_DT_NEEDED = 1
_DT_PLTRELSZ = 2
_DT_HASH = 4
_DT_STRTAB = 5
_DT_SYMTAB = 6
_DT_RELA = 7
_DT_RELASZ = 8
_DT_RELAENT = 9
_DT_STRSZ = 10
_DT_SYMENT = 11
_DT_REL = 17
_DT_RELSZ = 18
_DT_RELENT = 19
_DT_PLTREL = 20
_DT_JMPREL = 23
_DT_RELRSZ = 35
_DT_RELR = 36
_DT_RELRENT = 37
_DT_GNU_HASH = 0x6FFFFEF5
_DT_VERSYM = 0x6FFFFFF0
_DT_VERDEF = 0x6FFFFFFC
_DT_VERDEFNUM = 0x6FFFFFFD
_DT_VERNEED = 0x6FFFFFFE
_DT_VERNEEDNUM = 0x6FFFFFFF

_R_X86_64_64 = 1
_R_X86_64_GLOB_DAT = 6
_R_X86_64_JUMP_SLOT = 7
_R_X86_64_RELATIVE = 8
_R_X86_64_DTPMOD64 = 16
_R_X86_64_DTPOFF64 = 17
_R_X86_64_TPOFF64 = 18
_R_X86_64_IRELATIVE = 37
_FIXED_DYNAMIC_WRITE_WIDTHS = {
    _R_X86_64_64: 8,
    _R_X86_64_GLOB_DAT: 8,
    _R_X86_64_JUMP_SLOT: 8,
    _R_X86_64_RELATIVE: 8,
    _R_X86_64_DTPMOD64: 8,
    _R_X86_64_DTPOFF64: 8,
    _R_X86_64_TPOFF64: 8,
    _R_X86_64_IRELATIVE: 8,
}

_STB_GLOBAL = 1
_STB_WEAK = 2
_STB_GNU_UNIQUE = 10
_STT_FUNC = 2
_STT_GNU_IFUNC = 10
_STV_DEFAULT = 0
_SHN_UNDEF = 0
_SHN_LORESERVE = 0xFF00
_VER_FLG_BASE = 0x1
_VER_FLG_WEAK = 0x2


class StartupRelocationError(ValueError):
    """Held inputs cannot prove one complete startup-root set."""


class OrdinaryFunctionUnsupported(StartupRelocationError):
    """One well-formed reference lacks supported conclusive semantics."""

    def __init__(self, failure_kind: str, message: str) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


_ORDINARY_FAILURE_KINDS = frozenset({
    "symbol_index_invalid",
    "weak_reference",
    "reference_binding_unsupported",
    "reference_visibility_unsupported",
    "reference_version_provider_unsupported",
    "reference_version_unavailable",
    "ifunc_reference",
    "reference_not_function",
    "definition_section_reserved",
    "weak_definition",
    "gnu_unique_definition",
    "definition_binding_or_visibility_unsupported",
    "ifunc_definition",
    "definition_not_function",
    "definition_not_unique",
})


def _ordinary_unsupported(failure_kind: str, message: str) -> NoReturn:
    if failure_kind not in _ORDINARY_FAILURE_KINDS:
        _fail("ordinary function failure classification is internal-invalid")
    raise OrdinaryFunctionUnsupported(failure_kind, message)


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_LOCK:
        retained = _MINTS.get(key)
        if retained is not None and retained[0] is observed:
            del _MINTS[key]


def _retain_mint(instance: object, sources: tuple[object, ...]) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_LOCK:
        if key in _MINTS:
            raise StartupRelocationError("startup-relocation mint identity collided")
        _MINTS[key] = (observed, witness, sources)
    return witness


def _mint_is_current(
    instance: object,
    witness: object,
    sources: tuple[object, ...],
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and retained[1] is witness
            and len(retained[2]) == len(sources)
            and all(
                expected is observed
                for expected, observed in zip(retained[2], sources)
            )
        )


def _fail(message: str) -> NoReturn:
    raise StartupRelocationError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _held_closure_deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("deadline_monotonic must be finite")
    result = float(value)
    _check_held_closure_deadline(result)
    return result


def _check_held_closure_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        _fail("startup-relocation held-closure deadline expired")


def _sha_held_bytes(raw: bytes, deadline: float | None) -> str:
    digest = hashlib.sha256()
    view = memoryview(raw)
    for offset in range(0, len(view), _HELD_CLOSURE_HASH_CHUNK_BYTES):
        _check_held_closure_deadline(deadline)
        digest.update(view[offset : offset + _HELD_CLOSURE_HASH_CHUNK_BYTES])
    _check_held_closure_deadline(deadline)
    return digest.hexdigest()


def _checked_end(start: int, size: int, label: str) -> int:
    if (
        type(start) is not int
        or type(size) is not int
        or start < 0
        or size < 0
        or start > _UINT64_MAX
        or size > _UINT64_MAX - start
    ):
        _fail(f"{label} overflows uint64")
    return start + size


def _canonical_bytes(payload: object) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    raw = bytearray()
    for chunk in encoder.iterencode(payload):
        encoded = chunk.encode("ascii")
        if len(encoded) > MAX_MANIFEST_BYTES - len(raw):
            _fail("startup-relocation manifest exceeds hard byte capacity")
        raw.extend(encoded)
    return bytes(raw)


def _hash_pair(name: str) -> tuple[int, int, int]:
    raw = name.encode("utf-8")
    elf_value = 0
    gnu_value = 5381
    for byte in raw:
        elf_value = (elf_value << 4) + byte
        high = elf_value & 0xF0000000
        if high:
            elf_value ^= high >> 24
        elf_value &= ~high
        gnu_value = ((gnu_value << 5) + gnu_value + byte) & 0xFFFFFFFF
    return elf_value & 0xFFFFFFFF, gnu_value, len(raw)


def _elf_hash(name: str) -> int:
    return _hash_pair(name)[0]


def _gnu_hash(name: str) -> int:
    return _hash_pair(name)[1]


@dataclass(frozen=True, slots=True)
class _Load:
    offset: int
    address: int
    file_size: int
    memory_size: int
    flags: int


@dataclass(slots=True)
class _AggregateBudget:
    symbols: int = 0
    relocations: int = 0
    string_work_bytes: int = 0
    name_hash_bytes: int = 0
    name_hashes: dict[str, tuple[int, int]] = field(default_factory=dict)
    lookup_results: dict[tuple[int, str], tuple[int, ...]] = field(
        default_factory=dict
    )

    def charge_symbols(self, count: int) -> None:
        if count > MAX_CLOSURE_SYMBOLS - self.symbols:
            _fail("closure dynamic symbols exceed hard aggregate capacity")
        self.symbols += count

    def charge_relocations(self, count: int) -> None:
        if count > MAX_CLOSURE_RELOCATIONS - self.relocations:
            _fail("closure dynamic relocations exceed hard aggregate capacity")
        self.relocations += count

    def charge_string_work(self, count: int) -> None:
        if count > MAX_CLOSURE_STRING_WORK_BYTES - self.string_work_bytes:
            _fail("closure dynamic-string work exceeds hard aggregate capacity")
        self.string_work_bytes += count

    def hashes_for_name(self, name: str) -> tuple[int, int]:
        cached = self.name_hashes.get(name)
        if cached is not None:
            return cached
        elf_value, gnu_value, work_bytes = _hash_pair(name)
        if work_bytes > MAX_CLOSURE_NAME_HASH_BYTES - self.name_hash_bytes:
            _fail("closure symbol-name hashing exceeds hard aggregate capacity")
        self.name_hash_bytes += work_bytes
        result = (elf_value, gnu_value)
        self.name_hashes[name] = result
        return result

    def cache_lookup(
        self, object_index: int, name: str, result: tuple[int, ...]
    ) -> None:
        key = (object_index, name)
        if key in self.lookup_results:
            self.lookup_results[key] = result
            return
        if len(self.lookup_results) >= MAX_CLOSURE_LOOKUP_CACHE_ENTRIES:
            _fail("closure symbol-lookup cache exceeds hard aggregate capacity")
        self.lookup_results[key] = result


@dataclass(frozen=True, slots=True)
class _Symbol:
    index: int
    name: str
    bind: int
    kind: int
    visibility: int
    section_index: int
    value: int
    size: int
    file_offset: int
    raw_sha256: str
    version_index: int
    version_hidden: bool
    version_name: str | None
    version_hash: int | None
    version_provider: str | None
    version_flags: int | None


@dataclass(frozen=True, slots=True)
class _Relocation:
    object_index: int
    destination: int
    kind: int
    symbol_index: int
    addend: int
    encoding: str
    record_file_offset: int
    record_sha256: str
    relr_bit_index: int | None = None

    def digest(self) -> str:
        return _sha(
            _canonical_bytes(
                [
                    self.object_index,
                    self.destination,
                    self.kind,
                    self.symbol_index,
                    self.addend,
                    self.encoding,
                    self.record_file_offset,
                    self.record_sha256,
                    self.relr_bit_index,
                ]
            )
        )


@dataclass(frozen=True, order=True, slots=True)
class ResolvedSymbol:
    requester_object_index: int
    reference_symbol_index: int
    name: str
    version_name: str | None
    version_hash: int | None
    version_hidden: bool
    definition_object_index: int
    definition_symbol_index: int
    definition_virtual_address: int
    definition_record_sha256: str

    def canonical_payload(self) -> list[object]:
        return [
            self.requester_object_index,
            self.reference_symbol_index,
            self.name,
            self.version_name,
            self.version_hash,
            self.version_hidden,
            self.definition_object_index,
            self.definition_symbol_index,
            self.definition_virtual_address,
            self.definition_record_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolvedExecutableInterposition:
    """One held weak definition selected first from the main executable.

    This record models only glibc's relocation lookup candidate semantics.  A
    caller must separately bind the exact loader identity and prove that
    ``LD_DYNAMIC_WEAK`` was absent before treating the weak definition as the
    terminating lookup result.
    """

    requester_object_index: int
    reference_symbol_index: int
    name: str
    reference_record_sha256: str
    version_name: str
    version_hash: int
    version_hidden: bool
    definition_object_index: int
    definition_symbol_index: int
    definition_symbol_bind: int
    definition_symbol_kind: int
    definition_symbol_visibility: int
    definition_virtual_address: int
    definition_record_sha256: str
    definition_version_index: int
    definition_version_hidden: bool

    def __post_init__(self) -> None:
        if (
            type(self.requester_object_index) is not int
            or self.requester_object_index < 0
            or type(self.reference_symbol_index) is not int
            or self.reference_symbol_index <= 0
            or type(self.name) is not str
            or not self.name
            or type(self.reference_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.reference_record_sha256) is None
            or type(self.version_name) is not str
            or not self.version_name
            or type(self.version_hash) is not int
            or not 0 < self.version_hash <= 0xFFFFFFFF
            or self.version_hidden is not False
            or self.definition_object_index != 0
            or type(self.definition_symbol_index) is not int
            or self.definition_symbol_index <= 0
            or self.definition_symbol_bind != _STB_WEAK
            or self.definition_symbol_kind != _STT_FUNC
            or self.definition_symbol_visibility != _STV_DEFAULT
            or type(self.definition_virtual_address) is not int
            or not 0 < self.definition_virtual_address <= _UINT64_MAX
            or type(self.definition_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.definition_record_sha256) is None
            or self.definition_version_index not in {0, 1}
            or self.definition_version_hidden is not False
        ):
            raise ValueError("resolved executable interposition is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.requester_object_index,
            self.reference_symbol_index,
            self.name,
            self.reference_record_sha256,
            self.version_name,
            self.version_hash,
            self.version_hidden,
            self.definition_object_index,
            self.definition_symbol_index,
            self.definition_symbol_bind,
            self.definition_symbol_kind,
            self.definition_symbol_visibility,
            self.definition_virtual_address,
            self.definition_record_sha256,
            self.definition_version_index,
            self.definition_version_hidden,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolvedGuardedJumpTable:
    """One exact held sub/cmp/JA/signed-table/notrack-jump dispatch."""

    object_index: int
    site_virtual_address: int
    dispatch_start_virtual_address: int
    dispatch_size: int
    dispatch_sha256: str
    guard_target_virtual_address: int
    table_base_virtual_address: int
    table_entry_count: int
    table_sha256: str
    allowed_target_virtual_addresses: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.object_index) is not int
            or self.object_index < 0
            or type(self.site_virtual_address) is not int
            or self.site_virtual_address <= 0
            or type(self.dispatch_start_virtual_address) is not int
            or self.dispatch_start_virtual_address <= 0
            or type(self.dispatch_size) is not int
            or not 20 <= self.dispatch_size <= 47
            or self.dispatch_start_virtual_address + self.dispatch_size
            != self.site_virtual_address + 3
            or type(self.dispatch_sha256) is not str
            or _SHA256_RE.fullmatch(self.dispatch_sha256) is None
            or type(self.guard_target_virtual_address) is not int
            or self.guard_target_virtual_address <= 0
            or type(self.table_base_virtual_address) is not int
            or self.table_base_virtual_address <= 0
            or type(self.table_entry_count) is not int
            or not 1 <= self.table_entry_count <= 4_096
            or type(self.table_sha256) is not str
            or _SHA256_RE.fullmatch(self.table_sha256) is None
            or type(self.allowed_target_virtual_addresses) is not tuple
            or not self.allowed_target_virtual_addresses
            or self.allowed_target_virtual_addresses
            != tuple(sorted(set(self.allowed_target_virtual_addresses)))
            or any(
                type(value) is not int or not 0 < value <= _UINT64_MAX
                for value in self.allowed_target_virtual_addresses
            )
        ):
            raise ValueError("resolved guarded jump table is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.object_index,
            self.site_virtual_address,
            self.dispatch_start_virtual_address,
            self.dispatch_size,
            self.dispatch_sha256,
            self.guard_target_virtual_address,
            self.table_base_virtual_address,
            self.table_entry_count,
            self.table_sha256,
            list(self.allowed_target_virtual_addresses),
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolvedLocallyGuardedJumpTable:
    """One exact held CMP/JA/signed-table/notrack-register dispatch."""

    object_index: int
    site_virtual_address: int
    terminator_size: int
    dispatch_start_virtual_address: int
    dispatch_size: int
    dispatch_sha256: str
    guard_target_virtual_address: int
    table_base_virtual_address: int
    table_entry_count: int
    table_sha256: str
    allowed_target_virtual_addresses: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.object_index) is not int
            or self.object_index < 0
            or type(self.site_virtual_address) is not int
            or self.site_virtual_address <= 0
            or self.terminator_size not in {3, 4}
            or type(self.dispatch_start_virtual_address) is not int
            or self.dispatch_start_virtual_address <= 0
            or type(self.dispatch_size) is not int
            or not 17 <= self.dispatch_size <= 64
            or self.dispatch_start_virtual_address + self.dispatch_size
            != self.site_virtual_address + self.terminator_size
            or type(self.dispatch_sha256) is not str
            or _SHA256_RE.fullmatch(self.dispatch_sha256) is None
            or type(self.guard_target_virtual_address) is not int
            or self.guard_target_virtual_address <= 0
            or type(self.table_base_virtual_address) is not int
            or self.table_base_virtual_address <= 0
            or type(self.table_entry_count) is not int
            or not 1 <= self.table_entry_count <= 4_096
            or type(self.table_sha256) is not str
            or _SHA256_RE.fullmatch(self.table_sha256) is None
            or type(self.allowed_target_virtual_addresses) is not tuple
            or not self.allowed_target_virtual_addresses
            or self.allowed_target_virtual_addresses
            != tuple(sorted(set(self.allowed_target_virtual_addresses)))
            or any(
                type(value) is not int or not 0 < value <= _UINT64_MAX
                for value in self.allowed_target_virtual_addresses
            )
        ):
            raise ValueError("resolved locally guarded jump table is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.object_index,
            self.site_virtual_address,
            self.terminator_size,
            self.dispatch_start_virtual_address,
            self.dispatch_size,
            self.dispatch_sha256,
            self.guard_target_virtual_address,
            self.table_base_virtual_address,
            self.table_entry_count,
            self.table_sha256,
            list(self.allowed_target_virtual_addresses),
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolvedIfuncDefinition:
    """One held GNU IFUNC definition; no resolver has been executed."""

    requester_object_index: int
    reference_symbol_index: int
    name: str
    reference_symbol_kind: int
    reference_record_sha256: str
    version_name: str | None
    version_hash: int | None
    version_hidden: bool
    definition_object_index: int
    definition_symbol_index: int
    definition_symbol_kind: int
    definition_virtual_address: int
    definition_record_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.requester_object_index) is not int
            or self.requester_object_index < 0
            or type(self.reference_symbol_index) is not int
            or self.reference_symbol_index <= 0
            or type(self.name) is not str
            or not self.name
            or type(self.reference_symbol_kind) is not int
            or self.reference_symbol_kind not in {_STT_FUNC, _STT_GNU_IFUNC}
            or type(self.reference_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.reference_record_sha256) is None
            or (
                self.version_name is not None
                and (type(self.version_name) is not str or not self.version_name)
            )
            or (
                self.version_hash is not None
                and (
                    type(self.version_hash) is not int
                    or not 0 <= self.version_hash <= 0xFFFFFFFF
                )
            )
            or type(self.version_hidden) is not bool
            or type(self.definition_object_index) is not int
            or self.definition_object_index < 0
            or type(self.definition_symbol_index) is not int
            or self.definition_symbol_index <= 0
            or type(self.definition_symbol_kind) is not int
            or self.definition_symbol_kind != _STT_GNU_IFUNC
            or type(self.definition_virtual_address) is not int
            or not 0 < self.definition_virtual_address <= _UINT64_MAX
            or type(self.definition_record_sha256) is not str
            or _SHA256_RE.fullmatch(self.definition_record_sha256) is None
        ):
            raise ValueError("resolved IFUNC definition is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.requester_object_index,
            self.reference_symbol_index,
            self.name,
            self.reference_symbol_kind,
            self.reference_record_sha256,
            self.version_name,
            self.version_hash,
            self.version_hidden,
            self.definition_object_index,
            self.definition_symbol_index,
            self.definition_symbol_kind,
            self.definition_virtual_address,
            self.definition_record_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class OrdinaryFunctionResolutionAttempt:
    requester_object_index: int
    reference_symbol_index: int
    symbol: ResolvedSymbol | None
    failure_kind: str | None

    def __post_init__(self) -> None:
        if (
            type(self.requester_object_index) is not int
            or self.requester_object_index < 0
            or type(self.reference_symbol_index) is not int
            or self.reference_symbol_index < 0
            or (self.symbol is None) == (self.failure_kind is None)
            or (self.symbol is not None and type(self.symbol) is not ResolvedSymbol)
            or (
                self.symbol is not None
                and (
                    self.symbol.requester_object_index
                    != self.requester_object_index
                    or self.symbol.reference_symbol_index
                    != self.reference_symbol_index
                )
            )
            or (
                self.failure_kind is not None
                and self.failure_kind not in _ORDINARY_FAILURE_KINDS
            )
        ):
            raise ValueError("ordinary function resolution attempt is malformed")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.requester_object_index,
            self.reference_symbol_index,
            None if self.symbol is None else self.symbol.canonical_payload(),
            self.failure_kind,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ResolvedStartupRoot:
    source_object_index: int
    source_kind: str
    source_ordinal: int
    source_file_offset: int
    source_word_sha256: str
    target_object_index: int
    target_virtual_address: int
    resolution_kind: str
    relocation_sha256: str | None
    symbol: ResolvedSymbol | None

    def canonical_payload(self) -> list[object]:
        return [
            self.source_object_index,
            self.source_kind,
            self.source_ordinal,
            self.source_file_offset,
            self.source_word_sha256,
            self.target_object_index,
            self.target_virtual_address,
            self.resolution_kind,
            self.relocation_sha256,
            None if self.symbol is None else self.symbol.canonical_payload(),
        ]


@dataclass(frozen=True, order=True, slots=True)
class ObjectRelocationEvidence:
    object_index: int
    dynamic_table_sha256: str
    rela_table_sha256: str | None
    rela_count: int
    plt_rela_table_sha256: str | None
    plt_rela_count: int
    relr_table_sha256: str | None
    relr_word_count: int
    relr_relocation_count: int
    dynsym_count: int
    dynsym_sha256: str
    dynstr_sha256: str
    versym_sha256: str | None
    verdef_sha256: str | None
    verneed_sha256: str | None

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.dynamic_table_sha256,
            self.rela_table_sha256,
            self.rela_count,
            self.plt_rela_table_sha256,
            self.plt_rela_count,
            self.relr_table_sha256,
            self.relr_word_count,
            self.relr_relocation_count,
            self.dynsym_count,
            self.dynsym_sha256,
            self.dynstr_sha256,
            self.versym_sha256,
            self.verdef_sha256,
            self.verneed_sha256,
        ]


class _ElfView:
    def __init__(
        self,
        index: int,
        raw: bytes,
        expected: object,
        budget: _AggregateBudget | None = None,
    ) -> None:
        self.index = index
        self.raw = raw
        self.expected = expected
        self._budget = _AggregateBudget() if budget is None else budget
        self.loads: tuple[_Load, ...]
        self.dynamic_offset: int
        self.dynamic_size: int
        self.tags: dict[int, tuple[int, ...]]
        self._gnu_hash_data: (
            tuple[int, int, tuple[int, ...], int, tuple[int, ...], tuple[int, ...]]
            | None
        ) = None
        self._sysv_hash_data: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._string_cache: dict[int, str] = {}
        self._hash_lookup_steps = 0
        self._symbols: tuple[_Symbol, ...] | None = None
        self._relocations: tuple[_Relocation, ...] | None = None
        self._evidence: ObjectRelocationEvidence | None = None
        self._version_definitions: frozenset[tuple[str, int]] | None = None
        self._parse_headers_and_dynamic()

    def _span_offset(self, address: int, size: int, label: str) -> int:
        end = _checked_end(address, size, label)
        matches = [
            item
            for item in self.loads
            if item.address <= address
            and end <= item.address + item.file_size
        ]
        if len(matches) != 1:
            _fail(f"{label} is not in one exact file-backed PT_LOAD")
        item = matches[0]
        offset = item.offset + address - item.address
        if _checked_end(offset, size, label) > len(self.raw):
            _fail(f"{label} exceeds held bytes")
        return offset

    def file_to_address(self, offset: int, size: int, label: str) -> int:
        end = _checked_end(offset, size, label)
        matches = [
            item
            for item in self.loads
            if item.offset <= offset and end <= item.offset + item.file_size
        ]
        if len(matches) != 1:
            _fail(f"{label} does not map through one exact PT_LOAD")
        return matches[0].address + offset - matches[0].offset

    def _read_address(self, address: int, size: int, label: str) -> tuple[int, bytes]:
        offset = self._span_offset(address, size, label)
        return offset, self.raw[offset : offset + size]

    def _one(self, tag: int, label: str, *, required: bool = False) -> int | None:
        values = self.tags.get(tag, ())
        if len(values) > 1 or (required and len(values) != 1):
            _fail(f"{label} dynamic tag is missing or ambiguous")
        return values[0] if values else None

    def _parse_headers_and_dynamic(self) -> None:
        raw = self.raw
        if type(raw) is not bytes or len(raw) < 64 or raw[:7] != b"\x7fELF\x02\x01\x01":
            _fail("relocation input is not held ELF64 little-endian bytes")
        phoff = struct.unpack_from("<Q", raw, 32)[0]
        ehsize, phentsize, phnum = struct.unpack_from("<HHH", raw, 52)
        if ehsize != 64 or phentsize != 56 or not 1 <= phnum <= MAX_PROGRAM_HEADERS:
            _fail("relocation ELF program-header shape is unsupported")
        if _checked_end(phoff, phentsize * phnum, "program headers") > len(raw):
            _fail("relocation ELF program headers exceed held bytes")
        loads: list[_Load] = []
        dynamics: list[tuple[int, int]] = []
        for ordinal in range(phnum):
            fields = struct.unpack_from("<IIQQQQQQ", raw, phoff + ordinal * 56)
            kind, flags, offset, address, _physical, filesz, memsz, _align = fields
            if _checked_end(offset, filesz, "program file span") > len(raw):
                _fail("relocation ELF program header exceeds held bytes")
            if kind == _PT_LOAD:
                _checked_end(address, memsz, "PT_LOAD memory span")
                if filesz > memsz:
                    _fail("relocation ELF PT_LOAD has filesz greater than memsz")
                loads.append(_Load(offset, address, filesz, memsz, flags))
            elif kind == _PT_DYNAMIC:
                if filesz <= 0 or filesz % 16:
                    _fail("relocation ELF PT_DYNAMIC size is malformed")
                dynamics.append((offset, filesz))
        if len(dynamics) != 1 or not loads:
            _fail("relocation ELF lacks one exact PT_DYNAMIC or PT_LOAD set")
        self.loads = tuple(loads)
        self.dynamic_offset, self.dynamic_size = dynamics[0]
        if self.dynamic_size // 16 > MAX_DYNAMIC_ENTRIES:
            _fail("relocation PT_DYNAMIC exceeds hard capacity")
        tags: dict[int, list[int]] = {}
        terminated = False
        for ordinal in range(self.dynamic_size // 16):
            tag, value = struct.unpack_from(
                "<qQ", raw, self.dynamic_offset + ordinal * 16
            )
            if terminated:
                if tag != 0 or value != 0:
                    _fail("relocation PT_DYNAMIC has data after DT_NULL")
                continue
            if tag == _DT_NULL:
                if value != 0:
                    _fail("relocation DT_NULL value is nonzero")
                terminated = True
                continue
            tags.setdefault(tag, []).append(value)
        if not terminated:
            _fail("relocation PT_DYNAMIC lacks DT_NULL")
        self.tags = {key: tuple(values) for key, values in tags.items()}
        if any(tag in self.tags for tag in (_DT_REL, _DT_RELSZ, _DT_RELENT)):
            _fail("ELF64 x86-64 DT_REL is unsupported for startup authority")

    def _string_table(self) -> tuple[int, bytes]:
        address = self._one(_DT_STRTAB, "DT_STRTAB", required=True)
        size = self._one(_DT_STRSZ, "DT_STRSZ", required=True)
        assert address is not None and size is not None
        if not 1 <= size <= 16 * 1024 * 1024:
            _fail("dynamic string table size is outside hard capacity")
        return self._read_address(address, size, "dynamic string table")

    def _string(self, table: bytes, offset: int, label: str) -> str:
        if type(offset) is not int or not 0 <= offset < len(table):
            _fail(f"{label} offset is outside DT_STRTAB")
        cached = self._string_cache.get(offset)
        if cached is not None:
            return cached
        end = table.find(b"\0", offset, min(len(table), offset + 4_097))
        if end < 0:
            _fail(f"{label} is not one bounded NUL-terminated string")
        self._budget.charge_string_work(end - offset + 1)
        try:
            decoded = table[offset:end].decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise StartupRelocationError(f"{label} is not valid UTF-8") from exc
        self._string_cache[offset] = decoded
        return decoded

    def needed(self) -> tuple[str, ...]:
        _offset, table = self._string_table()
        return tuple(
            self._string(table, value, "DT_NEEDED")
            for value in self.tags.get(_DT_NEEDED, ())
        )

    def _parse_hashes(self) -> int:
        counts: list[int] = []
        hash_address = self._one(_DT_HASH, "DT_HASH")
        if hash_address is not None:
            _head_off, head = self._read_address(hash_address, 8, "DT_HASH header")
            nbucket, nchain = struct.unpack("<II", head)
            if not 1 <= nbucket <= MAX_SYMBOLS or not 1 <= nchain <= MAX_SYMBOLS:
                _fail("DT_HASH dimensions exceed hard capacity")
            _off, raw = self._read_address(
                hash_address, 8 + 4 * (nbucket + nchain), "DT_HASH table"
            )
            words = struct.unpack_from(f"<{nbucket + nchain}I", raw, 8)
            buckets = tuple(words[:nbucket])
            chains = tuple(words[nbucket:])
            if any(value >= nchain for value in (*buckets, *chains)):
                _fail("DT_HASH references a symbol outside nchain")
            self._sysv_hash_data = (buckets, chains)
            counts.append(nchain)

        gnu_address = self._one(_DT_GNU_HASH, "DT_GNU_HASH")
        if gnu_address is not None:
            _head_off, head = self._read_address(
                gnu_address, 16, "DT_GNU_HASH header"
            )
            nbucket, symoffset, bloom_size, bloom_shift = struct.unpack("<IIII", head)
            if (
                not 1 <= nbucket <= MAX_SYMBOLS
                or symoffset > MAX_SYMBOLS
                or not 1 <= bloom_size <= MAX_SYMBOLS
                or bloom_size & (bloom_size - 1)
                or bloom_shift >= 32
            ):
                _fail("DT_GNU_HASH dimensions exceed hard capacity")
            bloom_address = _checked_end(
                gnu_address, 16, "DT_GNU_HASH bloom address"
            )
            _bloom_off, bloom_raw = self._read_address(
                bloom_address, bloom_size * 8, "DT_GNU_HASH bloom"
            )
            bloom_words = struct.unpack(f"<{bloom_size}Q", bloom_raw)
            bucket_address = _checked_end(
                bloom_address, bloom_size * 8, "DT_GNU_HASH bucket address"
            )
            _bucket_off, bucket_raw = self._read_address(
                bucket_address, nbucket * 4, "DT_GNU_HASH buckets"
            )
            buckets = struct.unpack(f"<{nbucket}I", bucket_raw)
            chain_address = bucket_address + nbucket * 4
            maximum = symoffset
            chain_ends: dict[int, int] = {}
            for bucket in buckets:
                if bucket == 0:
                    continue
                if bucket < symoffset or bucket >= MAX_SYMBOLS:
                    _fail("DT_GNU_HASH bucket is outside bounded symbol range")
                symbol_index = bucket
                traversed: list[int] = []
                while symbol_index not in chain_ends:
                    if symbol_index >= MAX_SYMBOLS:
                        _fail("DT_GNU_HASH chain exceeds hard capacity")
                    _entry_off, entry_raw = self._read_address(
                        chain_address + (symbol_index - symoffset) * 4,
                        4,
                        "DT_GNU_HASH chain",
                    )
                    value = struct.unpack("<I", entry_raw)[0]
                    traversed.append(symbol_index)
                    if value & 1:
                        terminal = symbol_index + 1
                        break
                    symbol_index += 1
                else:
                    terminal = chain_ends[symbol_index]
                for traversed_index in reversed(traversed):
                    chain_ends[traversed_index] = terminal
                maximum = max(maximum, terminal)
            count = maximum
            if count == symoffset:
                chains: tuple[int, ...] = ()
            else:
                _chain_off, chain_raw = self._read_address(
                    chain_address,
                    (count - symoffset) * 4,
                    "DT_GNU_HASH bounded chains",
                )
                chains = struct.unpack(f"<{count - symoffset}I", chain_raw)
            self._gnu_hash_data = (
                nbucket,
                symoffset,
                tuple(buckets),
                bloom_shift,
                tuple(bloom_words),
                tuple(chains),
            )
            counts.append(count)
        if not counts or len(set(counts)) != 1:
            _fail("dynamic symbol count lacks agreeing DT_HASH/GNU_HASH authority")
        return counts[0]

    def _version_tables(
        self, symbol_count: int, strings: bytes
    ) -> tuple[
        tuple[int, ...],
        dict[int, tuple[str, int, int]],
        dict[int, tuple[str, int, str, int]],
        str | None,
        str | None,
        str | None,
    ]:
        versym_address = self._one(_DT_VERSYM, "DT_VERSYM")
        if versym_address is None:
            versyms = (1,) * symbol_count
            versym_digest = None
        else:
            _off, raw = self._read_address(
                versym_address, symbol_count * 2, "DT_VERSYM table"
            )
            versyms = struct.unpack(f"<{symbol_count}H", raw)
            versym_digest = _sha(raw)

        defdefs: dict[int, tuple[str, int, int]] = {}
        needdefs: dict[int, tuple[str, int, str, int]] = {}
        def_parts: list[bytes] = []
        need_parts: list[bytes] = []

        def_address = self._one(_DT_VERDEF, "DT_VERDEF")
        def_count = self._one(_DT_VERDEFNUM, "DT_VERDEFNUM")
        if (def_address is None) != (def_count is None):
            _fail("DT_VERDEF/DT_VERDEFNUM are incomplete")
        if def_address is not None and def_count is not None:
            if not 1 <= def_count <= MAX_VERSION_RECORDS:
                _fail("DT_VERDEFNUM exceeds hard capacity")
            cursor = def_address
            total_def_aux = 0
            for ordinal in range(def_count):
                _off, raw = self._read_address(cursor, 20, "version definition")
                version, flags, index, aux_count, value_hash, aux, nxt = struct.unpack(
                    "<HHHHIII", raw
                )
                # Index 1 is the valid VER_FLG_BASE definition.  Only versym
                # indexes >=2 select named ABI versions, but the base record is
                # still part of the exact loader table and must be parsed.
                if (
                    version != 1
                    or index < 1
                    or aux_count < 1
                    or index in defdefs
                    or (index == 1 and flags != _VER_FLG_BASE)
                    or (index >= 2 and flags not in {0, _VER_FLG_WEAK})
                    or aux < 20
                    or aux % 4
                ):
                    _fail("version definition is malformed or duplicate")
                aux_cursor = _checked_end(
                    cursor, aux, "version definition auxiliary offset"
                )
                auxiliary_end = aux_cursor
                names: list[str] = []
                for aux_ordinal in range(aux_count):
                    total_def_aux += 1
                    if total_def_aux > MAX_VERSION_RECORDS:
                        _fail("version definition auxiliaries exceed hard capacity")
                    _aux_off, aux_raw = self._read_address(
                        aux_cursor, 8, "version definition auxiliary"
                    )
                    name_offset, aux_next = struct.unpack("<II", aux_raw)
                    names.append(
                        self._string(
                            strings, name_offset, "version definition name"
                        )
                    )
                    def_parts.append(aux_raw)
                    if (aux_ordinal + 1 == aux_count) != (aux_next == 0):
                        _fail("version definition auxiliary chain length is not exact")
                    auxiliary_end = _checked_end(
                        aux_cursor, 8, "version definition auxiliary record"
                    )
                    if aux_next:
                        if aux_next < 8 or aux_next % 4:
                            _fail("version definition auxiliary chain is malformed")
                        aux_cursor = _checked_end(
                            aux_cursor,
                            aux_next,
                            "version definition auxiliary chain",
                        )
                name = names[0]
                if self._budget.hashes_for_name(name)[0] != value_hash:
                    _fail("version definition hash disagrees with its name")
                defdefs[index] = (name, value_hash, flags)
                def_parts.append(raw)
                if (ordinal + 1 == def_count) != (nxt == 0):
                    _fail("version definition chain length is not exact")
                if nxt:
                    if nxt < 20 or nxt % 4:
                        _fail("version definition chain is malformed")
                    next_cursor = _checked_end(
                        cursor, nxt, "version definition chain"
                    )
                    if next_cursor < auxiliary_end:
                        _fail("version definition records overlap")
                    cursor = next_cursor

        need_address = self._one(_DT_VERNEED, "DT_VERNEED")
        need_count = self._one(_DT_VERNEEDNUM, "DT_VERNEEDNUM")
        if (need_address is None) != (need_count is None):
            _fail("DT_VERNEED/DT_VERNEEDNUM are incomplete")
        if need_address is not None and need_count is not None:
            if not 1 <= need_count <= MAX_VERSION_RECORDS:
                _fail("DT_VERNEEDNUM exceeds hard capacity")
            cursor = need_address
            total_aux = 0
            for ordinal in range(need_count):
                _off, raw = self._read_address(cursor, 16, "version need")
                version, aux_count, file_name, aux, nxt = struct.unpack("<HHIII", raw)
                provider = self._string(strings, file_name, "version need file")
                if version != 1 or aux_count < 1 or aux < 16 or aux % 4:
                    _fail("version need record is malformed")
                need_parts.append(raw)
                aux_cursor = _checked_end(cursor, aux, "version need auxiliary offset")
                auxiliary_end = aux_cursor
                for aux_ordinal in range(aux_count):
                    total_aux += 1
                    if total_aux > MAX_VERSION_RECORDS:
                        _fail("version need auxiliaries exceed hard capacity")
                    _aoff, aux_raw = self._read_address(
                        aux_cursor, 16, "version need auxiliary"
                    )
                    value_hash, flags, other, name_offset, aux_next = struct.unpack(
                        "<IHHII", aux_raw
                    )
                    index = other & 0x7FFF
                    name = self._string(strings, name_offset, "version need name")
                    if (
                        index < 2
                        or index in needdefs
                        or flags not in {0, _VER_FLG_WEAK}
                        or self._budget.hashes_for_name(name)[0] != value_hash
                    ):
                        _fail("version need auxiliary is malformed or duplicate")
                    needdefs[index] = (name, value_hash, provider, flags)
                    need_parts.append(aux_raw)
                    if (aux_ordinal + 1 == aux_count) != (aux_next == 0):
                        _fail("version need auxiliary chain length is not exact")
                    auxiliary_end = _checked_end(
                        aux_cursor, 16, "version need auxiliary record"
                    )
                    if aux_next:
                        if aux_next < 16 or aux_next % 4:
                            _fail("version need auxiliary chain is malformed")
                        aux_cursor = _checked_end(
                            aux_cursor, aux_next, "version need auxiliary chain"
                        )
                if (ordinal + 1 == need_count) != (nxt == 0):
                    _fail("version need chain length is not exact")
                if nxt:
                    if nxt < 16 or nxt % 4:
                        _fail("version need chain is malformed")
                    next_cursor = _checked_end(cursor, nxt, "version need chain")
                    if next_cursor < auxiliary_end:
                        _fail("version need records overlap")
                    cursor = next_cursor

        if set(defdefs) & set(needdefs):
            _fail("version definition and need indexes collide")
        for value in versyms:
            index = value & 0x7FFF
            if index > 1 and index not in defdefs and index not in needdefs:
                _fail("DT_VERSYM references missing version metadata")
        return (
            tuple(versyms),
            defdefs,
            needdefs,
            versym_digest,
            _sha(b"".join(def_parts)) if def_parts else None,
            _sha(b"".join(need_parts)) if need_parts else None,
        )

    def symbols(self) -> tuple[_Symbol, ...]:
        if self._symbols is not None:
            return self._symbols
        count = self._parse_hashes()
        self._budget.charge_symbols(count)
        sym_address = self._one(_DT_SYMTAB, "DT_SYMTAB", required=True)
        syment = self._one(_DT_SYMENT, "DT_SYMENT", required=True)
        assert sym_address is not None and syment is not None
        if syment != 24:
            _fail("DT_SYMENT is not ELF64 canonical size")
        sym_offset, sym_raw = self._read_address(
            sym_address, count * 24, "dynamic symbol table"
        )
        _str_offset, strings = self._string_table()
        versyms, defdefs, needdefs, versym_sha, verdef_sha, verneed_sha = (
            self._version_tables(count, strings)
        )
        rows: list[_Symbol] = []
        for index in range(count):
            start = index * 24
            record = sym_raw[start : start + 24]
            name_offset, info, other, shndx, value, size = struct.unpack(
                "<IBBHQQ", record
            )
            name = self._string(strings, name_offset, "dynamic symbol name")
            raw_version = versyms[index]
            version_index = raw_version & 0x7FFF
            version = (
                defdefs.get(version_index)
                if shndx != _SHN_UNDEF
                else needdefs.get(version_index)
            )
            rows.append(
                _Symbol(
                    index=index,
                    name=name,
                    bind=info >> 4,
                    kind=info & 0xF,
                    visibility=other & 0x3,
                    section_index=shndx,
                    value=value,
                    size=size,
                    file_offset=sym_offset + start,
                    raw_sha256=_sha(record),
                    version_index=version_index,
                    version_hidden=bool(raw_version & 0x8000),
                    version_name=None if version is None else version[0],
                    version_hash=None if version is None else version[1],
                    version_provider=(
                        version[2]
                        if shndx == _SHN_UNDEF and version is not None
                        else None
                    ),
                    version_flags=(
                        version[-1] if version is not None else None
                    ),
                )
            )
        self._symbols = tuple(rows)
        self._version_definitions = frozenset(
            (name, value_hash)
            for index, (name, value_hash, _flags) in defdefs.items()
            if index >= 2
        )
        self._version_digests = (versym_sha, verdef_sha, verneed_sha)
        self._dynsym_sha = _sha(sym_raw)
        self._dynstr_sha = _sha(strings)
        return self._symbols

    def version_definitions(self) -> frozenset[tuple[str, int]]:
        self.symbols()
        assert self._version_definitions is not None
        return self._version_definitions

    def lookup_indexes(self, name: str) -> tuple[int, ...]:
        cache_key = (self.index, name)
        cached = self._budget.lookup_results.get(cache_key)
        if cached is not None:
            return cached
        symbols = self.symbols()
        discovered: set[int] = set()
        elf_value, gnu_value = self._budget.hashes_for_name(name)
        if self._gnu_hash_data is not None:
            (
                nbucket,
                symoffset,
                buckets,
                bloom_shift,
                bloom_words,
                chains,
            ) = self._gnu_hash_data
            value = gnu_value
            bloom_word = bloom_words[(value // 64) & (len(bloom_words) - 1)]
            bloom_mask = (1 << (value % 64)) | (
                1 << ((value >> bloom_shift) % 64)
            )
            if bloom_word & bloom_mask != bloom_mask:
                self._budget.cache_lookup(self.index, name, ())
                return ()
            index = buckets[value % nbucket]
            if index:
                if index < symoffset:
                    _fail("DT_GNU_HASH lookup bucket precedes symbol offset")
                while index < len(symbols):
                    self._hash_lookup_steps += 1
                    if self._hash_lookup_steps > MAX_SYMBOLS:
                        _fail("dynamic symbol lookups exceed hard work capacity")
                    chain = chains[index - symoffset]
                    if (chain & ~1) == (value & ~1) and symbols[index].name == name:
                        discovered.add(index)
                    if chain & 1:
                        break
                    index += 1
            # The runtime loader selects GNU lookup when DT_GNU_HASH is
            # present; it does not union candidates from the legacy table.
            result = tuple(sorted(discovered))
            self._budget.cache_lookup(self.index, name, result)
            return result
        if self._sysv_hash_data is not None:
            buckets, chains = self._sysv_hash_data
            index = buckets[elf_value % len(buckets)]
            seen: set[int] = set()
            while index:
                self._hash_lookup_steps += 1
                if self._hash_lookup_steps > MAX_SYMBOLS:
                    _fail("dynamic symbol lookups exceed hard work capacity")
                if index >= len(symbols) or index in seen:
                    _fail("DT_HASH lookup chain is cyclic or out of range")
                seen.add(index)
                if symbols[index].name == name:
                    discovered.add(index)
                index = chains[index]
        result = tuple(sorted(discovered))
        self._budget.cache_lookup(self.index, name, result)
        return result

    def relocations(self) -> tuple[_Relocation, ...]:
        if self._relocations is not None:
            return self._relocations
        rows: list[_Relocation] = []
        rela_sha: str | None = None
        rela_count = 0
        plt_sha: str | None = None
        plt_count = 0
        relr_sha: str | None = None
        relr_words = 0
        relr_count = 0

        def rela_table(address: int, size: int, label: str) -> tuple[str, int]:
            nonlocal rows
            if size % 24 or size // 24 > MAX_RELOCATIONS:
                _fail(f"{label} size is malformed or excessive")
            self._budget.charge_relocations(size // 24)
            offset, raw = self._read_address(address, size, label)
            for ordinal in range(size // 24):
                record = raw[ordinal * 24 : ordinal * 24 + 24]
                destination, info, addend = struct.unpack("<QQq", record)
                rows.append(
                    _Relocation(
                        self.index,
                        destination,
                        info & 0xFFFFFFFF,
                        info >> 32,
                        addend,
                        "rela",
                        offset + ordinal * 24,
                        _sha(record),
                    )
                )
            return _sha(raw), size // 24

        rela = self._one(_DT_RELA, "DT_RELA")
        relasz = self._one(_DT_RELASZ, "DT_RELASZ")
        relaent = self._one(_DT_RELAENT, "DT_RELAENT")
        if len({rela is None, relasz is None, relaent is None}) != 1:
            _fail("DT_RELA metadata is incomplete")
        if rela is not None and relasz is not None and relaent is not None:
            if relaent != 24:
                _fail("DT_RELAENT is not ELF64 canonical size")
            rela_sha, rela_count = rela_table(rela, relasz, "DT_RELA table")

        jmprel = self._one(_DT_JMPREL, "DT_JMPREL")
        pltrelsz = self._one(_DT_PLTRELSZ, "DT_PLTRELSZ")
        pltrel = self._one(_DT_PLTREL, "DT_PLTREL")
        if len({jmprel is None, pltrelsz is None, pltrel is None}) != 1:
            _fail("PLT relocation metadata is incomplete")
        if jmprel is not None and pltrelsz is not None and pltrel is not None:
            if pltrel != _DT_RELA:
                _fail("ELF64 x86-64 PLT relocations are not RELA")
            plt_sha, plt_count = rela_table(jmprel, pltrelsz, "DT_JMPREL table")

        relr = self._one(_DT_RELR, "DT_RELR")
        relrsz = self._one(_DT_RELRSZ, "DT_RELRSZ")
        relrent = self._one(_DT_RELRENT, "DT_RELRENT")
        if len({relr is None, relrsz is None, relrent is None}) != 1:
            _fail("DT_RELR metadata is incomplete")
        if relr is not None and relrsz is not None and relrent is not None:
            if relrent != 8 or relrsz % 8 or relrsz // 8 > MAX_RELOCATIONS:
                _fail("DT_RELR metadata is malformed or excessive")
            offset, raw = self._read_address(relr, relrsz, "DT_RELR table")
            relr_sha = _sha(raw)
            relr_words = relrsz // 8
            cursor: int | None = None
            seen_relr: set[int] = set()
            for ordinal, (entry,) in enumerate(struct.iter_unpack("<Q", raw)):
                if entry & 1 == 0:
                    if entry % 8:
                        _fail("DT_RELR direct address is not aligned")
                    if cursor is not None and entry < cursor:
                        _fail("DT_RELR direct address regresses or overlaps its cursor")
                    destination = entry
                    cursor = _checked_end(entry, 8, "DT_RELR cursor")
                    selected = ((destination, None),)
                else:
                    if cursor is None:
                        _fail("DT_RELR bitmap precedes one direct address")
                    selected = tuple(
                        (cursor + bit * 8, bit + 1)
                        for bit in range(63)
                        if entry & (1 << (bit + 1))
                    )
                    if not selected:
                        _fail("DT_RELR bitmap selects no relocation")
                    cursor = _checked_end(cursor, 63 * 8, "DT_RELR bitmap cursor")
                for destination, bit_index in selected:
                    if destination in seen_relr:
                        _fail("DT_RELR expands one duplicate destination")
                    seen_relr.add(destination)
                    relr_count += 1
                    if relr_count > MAX_RELOCATIONS:
                        _fail("expanded DT_RELR relocations exceed hard capacity")
                    self._budget.charge_relocations(1)
                    rows.append(
                        _Relocation(
                            self.index,
                            destination,
                            _R_X86_64_RELATIVE,
                            0,
                            0,
                            "relr",
                            offset + ordinal * 8,
                            _sha(raw[ordinal * 8 : ordinal * 8 + 8]),
                            bit_index,
                        )
                    )

        if len(rows) > MAX_RELOCATIONS:
            _fail("dynamic relocations exceed hard capacity")
        destinations = [item.destination for item in rows]
        if len(set(destinations)) != len(destinations):
            _fail("dynamic relocation tables contain duplicate destinations")
        self._relocations = tuple(rows)
        symbols = self.symbols()
        versym_sha, verdef_sha, verneed_sha = self._version_digests
        self._evidence = ObjectRelocationEvidence(
            self.index,
            _sha(
                self.raw[
                    self.dynamic_offset : self.dynamic_offset + self.dynamic_size
                ]
            ),
            rela_sha,
            rela_count,
            plt_sha,
            plt_count,
            relr_sha,
            relr_words,
            relr_count,
            len(symbols),
            self._dynsym_sha,
            self._dynstr_sha,
            versym_sha,
            verdef_sha,
            verneed_sha,
        )
        return self._relocations

    def evidence(self) -> ObjectRelocationEvidence:
        self.relocations()
        assert self._evidence is not None
        return self._evidence


def _check_optional_deadline(deadline_monotonic: float | None) -> None:
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        _fail("ordinary function resolution deadline expired")


def _lookup_scope(
    manifest: ObjectClosureManifest,
    deadline_monotonic: float | None = None,
) -> tuple[int, ...]:
    adjacency: dict[int, list[tuple[int, int]]] = {
        index: [] for index in range(len(manifest.objects))
    }
    for edge in manifest.edges:
        adjacency[edge.requester_index].append(
            (edge.needed_ordinal, edge.resolved_index)
        )
    for rows in adjacency.values():
        rows.sort()
    order: list[int] = []
    seen: set[int] = set()

    def visit(seed: int) -> None:
        pending = deque([seed])
        while pending:
            _check_optional_deadline(deadline_monotonic)
            current = pending.popleft()
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            pending.extend(target for _ordinal, target in adjacency[current])

    visit(0)
    visit(manifest.interpreter_index)
    if seen != set(range(len(manifest.objects))):
        _fail("DT_NEEDED BFS does not cover the exact object closure")
    return tuple(order)


def _version_matches(reference: _Symbol, definition: _Symbol) -> bool:
    if reference.version_index <= 1:
        return definition.version_index <= 1 or not definition.version_hidden
    return (
        reference.version_name is not None
        and reference.version_hash is not None
        and definition.version_name == reference.version_name
        and definition.version_hash == reference.version_hash
    )


def _glibc_relocation_version_matches(
    reference: _Symbol,
    definition: _Symbol,
) -> bool:
    """Replay glibc 2.39 ``check_match`` for a relocation lookup.

    A versioned, non-hidden reference accepts an unversioned default
    definition whose version hash is zero.  The narrower historical resolver
    above intentionally does not use this fallback because it admits only one
    unique strong ordinary definition; interposition binders call this helper
    through the dedicated public query below.
    """

    if reference.version_index <= 1:
        return _version_matches(reference, definition)
    if (
        reference.version_name is None
        or reference.version_hash is None
        or reference.version_hidden
    ):
        return False
    if definition.version_index <= 1:
        return not definition.version_hidden
    return (
        not definition.version_hidden
        and definition.version_name == reference.version_name
        and definition.version_hash == reference.version_hash
    )


def _validate_reference_version_availability(
    requester: _ElfView,
    reference: _Symbol,
    views: tuple[_ElfView, ...],
) -> None:
    """Replay glibc's provider-version prerequisite before symbol lookup.

    ``vn_file`` identifies the loaded provider whose version definitions make
    a reference eligible for relocation.  It does not constrain the later
    interposition search, which still matches version name/hash across scope.
    A provider with no VERDEF table is nonfatal in glibc; a missing named
    version is nonfatal only for ``VER_FLG_WEAK`` requirements.
    """

    if reference.version_index <= 1:
        if reference.version_provider is not None or reference.version_flags is not None:
            _ordinary_unsupported(
                "reference_version_provider_unsupported",
                "ordinary function base version carries provider metadata",
            )
        return
    if reference.section_index != _SHN_UNDEF:
        if reference.version_provider is not None:
            _ordinary_unsupported(
                "reference_version_provider_unsupported",
                "defined ordinary function reference carries VERNEED provider",
            )
        return
    if (
        reference.version_name is None
        or reference.version_hash is None
        or reference.version_provider is None
        or reference.version_flags not in {0, _VER_FLG_WEAK}
    ):
        _ordinary_unsupported(
            "reference_version_provider_unsupported",
            "ordinary function VERNEED metadata is incomplete or unsupported",
        )
    provider = reference.version_provider
    needed = getattr(requester.expected, "needed", None)
    providers = tuple(
        view
        for view in views
        if getattr(view.expected, "soname", None) == provider
    )
    if (
        type(needed) is not tuple
        or provider not in needed
        or len(providers) != 1
    ):
        _ordinary_unsupported(
            "reference_version_provider_unsupported",
            "ordinary function VERNEED provider is not one exact dependency",
        )
    definitions = providers[0].version_definitions()
    if (
        definitions
        and (reference.version_name, reference.version_hash) not in definitions
        and reference.version_flags != _VER_FLG_WEAK
    ):
        _ordinary_unsupported(
            "reference_version_unavailable",
            "ordinary function required version is absent from its provider",
        )


def _resolve_executable_interposition(
    requester: _ElfView,
    symbol_index: int,
    views: tuple[_ElfView, ...],
    scope: tuple[int, ...],
    manifest: ObjectClosureManifest,
    deadline_monotonic: float | None = None,
) -> tuple[_ElfView, _Symbol, ResolvedExecutableInterposition]:
    """Resolve one exact weak main-executable preemption candidate."""

    _check_optional_deadline(deadline_monotonic)
    if (
        not scope
        or scope[0] != 0
        or manifest.objects[0].elf_type != ET_EXEC
        or views[0].index != 0
    ):
        _fail("executable interposition requires the ET_EXEC first in scope")
    symbols = requester.symbols()
    if not 0 < symbol_index < len(symbols):
        _fail("executable interposition symbol index is zero or out of range")
    reference = symbols[symbol_index]
    if (
        reference.bind != _STB_GLOBAL
        or reference.visibility != _STV_DEFAULT
        or reference.kind != _STT_FUNC
        or reference.version_index <= 1
        or reference.version_name is None
        or reference.version_hash is None
        or reference.version_hidden
    ):
        _fail("executable interposition reference is outside the exact subset")
    _validate_reference_version_availability(requester, reference, views)

    root = views[0]
    compatible: list[_Symbol] = []
    for candidate_index in root.lookup_indexes(reference.name):
        _check_optional_deadline(deadline_monotonic)
        candidate = root.symbols()[candidate_index]
        if candidate.section_index == _SHN_UNDEF or not _glibc_relocation_version_matches(
            reference,
            candidate,
        ):
            continue
        if (
            candidate.section_index >= _SHN_LORESERVE
            or candidate.bind != _STB_WEAK
            or candidate.visibility != _STV_DEFAULT
            or candidate.kind != _STT_FUNC
            or candidate.version_index not in {0, 1}
            or candidate.version_hidden
            or candidate.value == 0
        ):
            _fail("first executable interposition definition is unsupported")
        compatible.append(candidate)
    if len(compatible) != 1:
        _fail("executable interposition lacks one exact first weak definition")
    definition = compatible[0]
    if not _target_is_executable(manifest, 0, definition.value):
        _fail("executable interposition target is outside exact executable bytes")
    return (
        root,
        definition,
        ResolvedExecutableInterposition(
            requester.index,
            symbol_index,
            reference.name,
            reference.raw_sha256,
            reference.version_name,
            reference.version_hash,
            reference.version_hidden,
            0,
            definition.index,
            definition.bind,
            definition.kind,
            definition.visibility,
            definition.value,
            definition.raw_sha256,
            definition.version_index,
            definition.version_hidden,
        ),
    )


def _resolve_symbol(
    requester: _ElfView,
    symbol_index: int,
    views: tuple[_ElfView, ...],
    scope: tuple[int, ...],
    deadline_monotonic: float | None = None,
) -> tuple[_ElfView, _Symbol, ResolvedSymbol]:
    _check_optional_deadline(deadline_monotonic)
    symbols = requester.symbols()
    if not 0 < symbol_index < len(symbols):
        _ordinary_unsupported(
            "symbol_index_invalid",
            "ordinary function symbol index is zero or out of range",
        )
    reference = symbols[symbol_index]
    if reference.bind == _STB_WEAK:
        _ordinary_unsupported(
            "weak_reference",
            "weak ordinary function reference is not conclusive",
        )
    if reference.bind != _STB_GLOBAL:
        _ordinary_unsupported(
            "reference_binding_unsupported",
            "ordinary function reference binding is unsupported",
        )
    if reference.visibility != _STV_DEFAULT:
        _ordinary_unsupported(
            "reference_visibility_unsupported",
            "ordinary function reference visibility is unsupported",
        )
    if reference.kind == _STT_GNU_IFUNC:
        _ordinary_unsupported(
            "ifunc_reference",
            "IFUNC ordinary function reference requires resolver execution",
        )
    if reference.kind != _STT_FUNC:
        _ordinary_unsupported(
            "reference_not_function",
            "ordinary function reference has a non-function type",
        )
    _validate_reference_version_availability(requester, reference, views)

    compatible: list[tuple[_ElfView, _Symbol]] = []
    for object_index in scope:
        _check_optional_deadline(deadline_monotonic)
        view = views[object_index]
        for candidate_index in view.lookup_indexes(reference.name):
            _check_optional_deadline(deadline_monotonic)
            candidate = view.symbols()[candidate_index]
            if candidate.section_index == _SHN_UNDEF or not _version_matches(
                reference, candidate
            ):
                continue
            if candidate.section_index >= _SHN_LORESERVE:
                _ordinary_unsupported(
                    "definition_section_reserved",
                    "startup relocation definition uses a reserved section index",
                )
            if candidate.bind == _STB_WEAK:
                _ordinary_unsupported(
                    "weak_definition",
                    "weak ordinary function definition is not conclusive",
                )
            if candidate.bind == _STB_GNU_UNIQUE:
                _ordinary_unsupported(
                    "gnu_unique_definition",
                    "GNU-unique ordinary function definition is unsupported",
                )
            if candidate.bind != _STB_GLOBAL or candidate.visibility != _STV_DEFAULT:
                _ordinary_unsupported(
                    "definition_binding_or_visibility_unsupported",
                    "startup relocation definition binding or visibility is unsupported",
                )
            if candidate.kind == _STT_GNU_IFUNC:
                _ordinary_unsupported(
                    "ifunc_definition",
                    "IFUNC ordinary function definition requires resolver execution",
                )
            if candidate.kind != _STT_FUNC:
                _ordinary_unsupported(
                    "definition_not_function",
                    "ordinary function definition has a non-function type",
                )
            compatible.append((view, candidate))
    if len(compatible) != 1:
        _ordinary_unsupported(
            "definition_not_unique",
            "ordinary function symbol lacks one unique strong ordinary "
            "definition in exact DT_NEEDED scope",
        )
    view, candidate = compatible[0]
    return (
        view,
        candidate,
        ResolvedSymbol(
            requester.index,
            symbol_index,
            reference.name,
            reference.version_name,
            reference.version_hash,
            reference.version_hidden,
            view.index,
            candidate.index,
            candidate.value,
            candidate.raw_sha256,
        ),
    )


def _resolve_ifunc_definition(
    requester: _ElfView,
    symbol_index: int,
    views: tuple[_ElfView, ...],
    scope: tuple[int, ...],
    deadline_monotonic: float | None = None,
) -> tuple[_ElfView, _Symbol, ResolvedIfuncDefinition]:
    """Resolve one held IFUNC definition without invoking its resolver."""

    _check_optional_deadline(deadline_monotonic)
    symbols = requester.symbols()
    if not 0 < symbol_index < len(symbols):
        _fail("IFUNC reference symbol index is zero or out of range")
    reference = symbols[symbol_index]
    if reference.bind != _STB_GLOBAL:
        _fail("IFUNC reference is not one strong global symbol")
    if reference.visibility != _STV_DEFAULT:
        _fail("IFUNC reference visibility is not default")
    if reference.kind not in {_STT_FUNC, _STT_GNU_IFUNC}:
        _fail("IFUNC reference is not function-valued")
    _check_optional_deadline(deadline_monotonic)
    _validate_reference_version_availability(requester, reference, views)
    _check_optional_deadline(deadline_monotonic)

    compatible: list[tuple[_ElfView, _Symbol]] = []
    for object_index in scope:
        _check_optional_deadline(deadline_monotonic)
        view = views[object_index]
        candidate_indexes = view.lookup_indexes(reference.name)
        _check_optional_deadline(deadline_monotonic)
        for candidate_index in candidate_indexes:
            _check_optional_deadline(deadline_monotonic)
            candidate = view.symbols()[candidate_index]
            if candidate.section_index == _SHN_UNDEF or not _version_matches(
                reference, candidate
            ):
                continue
            if candidate.section_index >= _SHN_LORESERVE:
                _fail("IFUNC definition uses a reserved section index")
            if candidate.bind != _STB_GLOBAL:
                _fail("IFUNC definition is not one strong global symbol")
            if candidate.visibility != _STV_DEFAULT:
                _fail("IFUNC definition visibility is not default")
            if candidate.kind != _STT_GNU_IFUNC:
                _fail("IFUNC lookup resolved a non-IFUNC definition")
            compatible.append((view, candidate))
    if len(compatible) != 1:
        _fail("IFUNC reference lacks one unique strong definition in exact scope")
    view, definition = compatible[0]
    return (
        view,
        definition,
        ResolvedIfuncDefinition(
            requester.index,
            symbol_index,
            reference.name,
            reference.kind,
            reference.raw_sha256,
            reference.version_name,
            reference.version_hash,
            reference.version_hidden,
            view.index,
            definition.index,
            definition.kind,
            definition.value,
            definition.raw_sha256,
        ),
    )


def _target_is_executable(
    manifest: ObjectClosureManifest, object_index: int, address: int
) -> bool:
    return any(
        segment.virtual_address
        <= address
        < segment.virtual_address + segment.file_size
        for segment in manifest.objects[object_index].executable_segments
    )


def _literal_root(
    object_index: int,
    source_kind: str,
    ordinal: int,
    word: SourceWord,
) -> ResolvedStartupRoot:
    return ResolvedStartupRoot(
        object_index,
        source_kind,
        ordinal,
        word.file_offset,
        word.raw_sha256,
        object_index,
        word.value,
        "literal_object_relative",
        None,
        None,
    )


def _resolve_array_slot(
    manifest: ObjectClosureManifest,
    control: ObjectStartupControl,
    slot: StartupArraySlot,
    source_kind: str,
    views: tuple[_ElfView, ...],
    writers: tuple[dict[int, tuple[_Relocation, ...]], ...],
    scope: tuple[int, ...],
) -> ResolvedStartupRoot:
    view = views[control.object_index]
    word = slot.source_word
    destination = view.file_to_address(word.file_offset, 8, "startup array slot")
    matches = writers[control.object_index].get(destination, ())
    if len(matches) > 1:
        _fail("startup array slot has multiple relocation writers")
    if not matches:
        if word.value == 0:
            _fail("zero startup array slot lacks one conclusive relocation writer")
        if manifest.objects[control.object_index].elf_type != ET_EXEC:
            _fail("ET_DYN startup array slot lacks one relocation writer")
        result = _literal_root(
            control.object_index, source_kind, slot.ordinal, word
        )
    else:
        relocation = matches[0]
        symbol: ResolvedSymbol | None = None
        if relocation.kind == _R_X86_64_IRELATIVE:
            _fail("IRELATIVE startup slot requires resolver execution")
        if relocation.encoding == "relr":
            if word.value == 0:
                _fail("RELR startup slot has a zero implicit addend")
            target_object = control.object_index
            target = word.value
            resolution_kind = "relr_relative"
        elif relocation.kind == _R_X86_64_RELATIVE:
            if relocation.symbol_index != 0 or relocation.addend <= 0:
                _fail("R_X86_64_RELATIVE startup slot is malformed or zero")
            target_object = control.object_index
            target = relocation.addend
            resolution_kind = "rela_relative"
        elif relocation.kind == _R_X86_64_64:
            target_view, definition, symbol = _resolve_symbol(
                view, relocation.symbol_index, views, scope
            )
            target_object = target_view.index
            target = definition.value + relocation.addend
            if not 0 < target <= _UINT64_MAX:
                _fail("R_X86_64_64 startup target overflows or is zero")
            resolution_kind = "rela_versioned_symbol"
        else:
            _fail("startup array slot uses an unsupported relocation type")
        result = ResolvedStartupRoot(
            control.object_index,
            source_kind,
            slot.ordinal,
            word.file_offset,
            word.raw_sha256,
            target_object,
            target,
            resolution_kind,
            relocation.digest(),
            symbol,
        )
    if not _target_is_executable(
        manifest, result.target_object_index, result.target_virtual_address
    ):
        _fail("resolved startup target is outside exact file-backed executable bytes")
    return result


def _components(
    startup: StartupRootManifest,
) -> tuple[
    tuple[int, ...],
    tuple[ObjectRelocationEvidence, ...],
    tuple[ResolvedStartupRoot, ...],
]:
    if type(startup) is not StartupRootManifest:
        raise TypeError("startup must be one exact StartupRootManifest")
    startup.canonical_bytes()
    manifest = startup._object_manifest
    held = startup._held_elf_bytes
    if type(manifest) is not ObjectClosureManifest or type(held) is not tuple:
        _fail("startup-root private held state is stale")
    view_rows: list[_ElfView] = []
    budget = _AggregateBudget()
    for index, (raw, expected) in enumerate(zip(held, manifest.objects)):
        try:
            view_rows.append(_ElfView(index, raw, expected, budget))
        except StartupRelocationError as exc:
            raise StartupRelocationError(
                f"object {index} {expected.canonical_path}: {exc}"
            ) from exc
    views = tuple(view_rows)
    if len(views) != len(manifest.objects):
        _fail("startup relocation held-object count is stale")
    for view, expected in zip(views, manifest.objects):
        try:
            needed = view.needed()
        except StartupRelocationError as exc:
            raise StartupRelocationError(
                f"object {view.index} {expected.canonical_path}: {exc}"
            ) from exc
        if needed != expected.needed:
            _fail(
                f"object {view.index} {expected.canonical_path}: held DT_NEEDED "
                "order differs from the object closure"
            )
    scope = _lookup_scope(manifest)
    relocation_lists: list[tuple[_Relocation, ...]] = []
    evidence_rows: list[ObjectRelocationEvidence] = []
    for view, expected in zip(views, manifest.objects):
        try:
            relocation_lists.append(view.relocations())
            evidence_rows.append(view.evidence())
        except StartupRelocationError as exc:
            raise StartupRelocationError(
                f"object {view.index} {expected.canonical_path}: {exc}"
            ) from exc
    relocation_rows = tuple(relocation_lists)
    evidence = tuple(evidence_rows)
    writer_maps: list[dict[int, list[_Relocation]]] = []
    for rows in relocation_rows:
        mapping: dict[int, list[_Relocation]] = {}
        for row in rows:
            mapping.setdefault(row.destination, []).append(row)
        writer_maps.append(mapping)
    writers = tuple(
        {address: tuple(rows) for address, rows in mapping.items()}
        for mapping in writer_maps
    )

    roots: list[ResolvedStartupRoot] = []
    for control in startup.objects:
        if control.role in {"root", "interpreter"}:
            if control.entry_word.value == 0:
                _fail("root or interpreter entry point is zero")
            roots.append(
                _literal_root(
                    control.object_index, "elf_entry", 0, control.entry_word
                )
            )
        if control.role in {"root", "dependency"}:
            init = next(
                (item for item in control.startup_tags if item.name == "dt_init"),
                None,
            )
            if init is not None:
                if init.value_word.value == 0:
                    _fail("DT_INIT target is zero and not a conclusive root")
                roots.append(
                    _literal_root(
                        control.object_index, "dt_init", 0, init.value_word
                    )
                )
        if control.role == "root":
            roots.extend(
                _resolve_array_slot(
                    manifest,
                    control,
                    slot,
                    "preinit_array_slot",
                    views,
                    writers,
                    scope,
                )
                for slot in control.preinit_array_slots
            )
        if control.role in {"root", "dependency"}:
            roots.extend(
                _resolve_array_slot(
                    manifest,
                    control,
                    slot,
                    "init_array_slot",
                    views,
                    writers,
                    scope,
                )
                for slot in control.init_array_slots
            )
    canonical = tuple(sorted(roots))
    if not canonical or len(canonical) > MAX_ROOTS or len(set(canonical)) != len(
        canonical
    ):
        _fail("resolved startup roots are empty, duplicate, or excessive")
    for root in canonical:
        if not _target_is_executable(
            manifest, root.target_object_index, root.target_virtual_address
        ):
            _fail("resolved singleton target is outside exact executable bytes")
    return scope, evidence, canonical


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class StartupRelocationManifest:
    """Minted relocation-complete startup roots; never graph/runtime authority."""

    startup_root_manifest_sha256: str
    object_closure_sha256: str
    lookup_scope: tuple[int, ...]
    objects: tuple[ObjectRelocationEvidence, ...]
    roots: tuple[ResolvedStartupRoot, ...]
    schema_version: int
    backend: str
    held_relocations_bound: bool
    symbol_versions_bound: bool
    startup_roots_complete: bool
    startup_source_relocations_complete: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    got_runtime_state_bound: bool
    complete_decoder_graph: bool
    live_collector_provenance_bound: bool
    runtime_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    _startup: StartupRootManifest = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        startup: StartupRootManifest,
        scope: tuple[int, ...],
        objects: tuple[ObjectRelocationEvidence, ...],
        roots: tuple[ResolvedStartupRoot, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("StartupRelocationManifest is resolver-minted")
        values = {
            "startup_root_manifest_sha256": startup.digest(),
            "object_closure_sha256": startup.object_closure_sha256,
            "lookup_scope": scope,
            "objects": objects,
            "roots": roots,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "held_relocations_bound": True,
            "symbol_versions_bound": True,
            "startup_roots_complete": True,
            "startup_source_relocations_complete": True,
            "global_relocations_complete": False,
            "ifunc_results_bound": False,
            "got_runtime_state_bound": False,
            "complete_decoder_graph": False,
            "live_collector_provenance_bound": False,
            "runtime_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "_startup": startup,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "_mint_witness",
            _retain_mint(
                self,
                (startup, startup._object_manifest, startup._held_elf_bytes),
            ),
        )
        self.canonical_bytes()

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self._startup) is not StartupRootManifest
            or not _mint_is_current(
                self,
                self._mint_witness,
                (
                    self._startup,
                    self._startup._object_manifest,
                    self._startup._held_elf_bytes,
                ),
            )
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or self.startup_root_manifest_sha256 != self._startup.digest()
            or self.object_closure_sha256 != self._startup.object_closure_sha256
            or self.held_relocations_bound is not True
            or self.symbol_versions_bound is not True
            or self.startup_roots_complete is not True
            or self.startup_source_relocations_complete is not True
            or self.global_relocations_complete is not False
            or self.ifunc_results_bound is not False
            or self.got_runtime_state_bound is not False
            or self.complete_decoder_graph is not False
            or self.live_collector_provenance_bound is not False
            or self.runtime_history_bound is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.non_authoritative is not True
        ):
            _fail("startup-relocation provenance or authority flags are stale")
        scope, objects, roots = _components(self._startup)
        if (
            self.lookup_scope != scope
            or self.objects != objects
            or self.roots != roots
        ):
            _fail("startup-relocation evidence differs from exact held-byte rebuild")
        return _canonical_bytes(
            {
                "backend": self.backend,
                "complete_decoder_graph": self.complete_decoder_graph,
                "got_runtime_state_bound": self.got_runtime_state_bound,
                "global_relocations_complete": self.global_relocations_complete,
                "held_relocations_bound": self.held_relocations_bound,
                "ifunc_results_bound": self.ifunc_results_bound,
                "live_collector_provenance_bound": self.live_collector_provenance_bound,
                "lookup_scope": list(self.lookup_scope),
                "non_authoritative": self.non_authoritative,
                "object_closure_sha256": self.object_closure_sha256,
                "objects": [item.canonical_payload() for item in self.objects],
                "rollout_authority": self.rollout_authority,
                "runtime_history_bound": self.runtime_history_bound,
                "roots": [item.canonical_payload() for item in self.roots],
                "schema_version": self.schema_version,
                "startup_root_manifest_sha256": self.startup_root_manifest_sha256,
                "startup_roots_complete": self.startup_roots_complete,
                "startup_source_relocations_complete": (
                    self.startup_source_relocations_complete
                ),
                "symbol_versions_bound": self.symbol_versions_bound,
                "verifier_authority": self.verifier_authority,
            }
        )

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def require_held_closure(
        self,
        deadline_monotonic: float | None = None,
    ) -> tuple[ObjectClosureManifest, tuple[bytes, ...]]:
        """Return the exact retained closure and bytes after full revalidation.

        This is a narrow input accessor for later held-byte evidence builders.
        It does not grant graph, runtime, verifier, or rollout authority, and
        callers must retain this D8I1 manifest as their source capability.
        """

        deadline = _held_closure_deadline(deadline_monotonic)
        if type(self) is not StartupRelocationManifest:
            raise TypeError("manifest must be one exact StartupRelocationManifest")
        startup = self._startup
        object_manifest = startup._object_manifest
        held_elf_bytes = startup._held_elf_bytes
        sources = (startup, object_manifest, held_elf_bytes)
        if not _mint_is_current(self, self._mint_witness, sources):
            _fail("startup-relocation held-closure mint is stale")
        _check_held_closure_deadline(deadline)
        self.canonical_bytes()
        _check_held_closure_deadline(deadline)
        startup.canonical_bytes()
        _check_held_closure_deadline(deadline)
        if (
            type(object_manifest) is not ObjectClosureManifest
            or type(held_elf_bytes) is not tuple
            or object_manifest.digest() != self.object_closure_sha256
            or len(held_elf_bytes) != len(object_manifest.objects)
        ):
            _fail("startup-relocation held closure is stale")
        _check_held_closure_deadline(deadline)
        for raw, expected in zip(
            held_elf_bytes, object_manifest.objects, strict=True
        ):
            _check_held_closure_deadline(deadline)
            if (
                type(raw) is not bytes
                or len(raw) != expected.size
                or _sha_held_bytes(raw, deadline) != expected.sha256
            ):
                _fail("startup-relocation held closure is stale")
        _check_held_closure_deadline(deadline)
        if (
            self._startup is not startup
            or startup._object_manifest is not object_manifest
            or startup._held_elf_bytes is not held_elf_bytes
            or not _mint_is_current(self, self._mint_witness, sources)
        ):
            _fail("startup-relocation held closure is stale")
        return object_manifest, held_elf_bytes

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupRelocationManifest cannot be serialized as authority")


def resolve_startup_relocations(
    startup: StartupRootManifest,
) -> StartupRelocationManifest:
    """Resolve every startup-array slot without executing resolver code."""

    scope, objects, roots = _components(startup)
    return StartupRelocationManifest(
        _TOKEN,
        startup=startup,
        scope=scope,
        objects=objects,
        roots=roots,
    )


def _ordinary_resolution_context(
    manifest: StartupRelocationManifest,
    references: tuple[tuple[int, int], ...],
    deadline_monotonic: float | None,
) -> tuple[
    float | None,
    ObjectClosureManifest,
    tuple[bytes, ...],
    tuple[_ElfView, ...],
    tuple[int, ...],
]:
    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if deadline_monotonic is not None and (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise ValueError("deadline_monotonic must be finite")
    deadline = (
        None if deadline_monotonic is None else float(deadline_monotonic)
    )
    _check_optional_deadline(deadline)
    if type(references) is not tuple or len(references) > MAX_CLOSURE_SYMBOLS:
        raise ValueError("ordinary function references are not canonical and bounded")
    previous_reference: tuple[int, int] | None = None
    for ordinal, item in enumerate(references):
        if ordinal % 256 == 0:
            _check_optional_deadline(deadline)
        if (
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not int
            or type(item[1]) is not int
            or (previous_reference is not None and item <= previous_reference)
        ):
            raise ValueError(
                "ordinary function references are not canonical and bounded"
            )
        previous_reference = item
    object_manifest, held = manifest.require_held_closure(deadline)
    for ordinal, (requester_object_index, _symbol_index) in enumerate(references):
        if ordinal % 256 == 0:
            _check_optional_deadline(deadline)
        if not 0 <= requester_object_index < len(object_manifest.objects):
            raise ValueError("requester object index is outside the held closure")
    budget = _AggregateBudget()
    view_rows: list[_ElfView] = []
    for index, (raw, expected) in enumerate(
        zip(held, object_manifest.objects, strict=True)
    ):
        _check_optional_deadline(deadline)
        view_rows.append(_ElfView(index, raw, expected, budget))
    views = tuple(view_rows)
    scope = _lookup_scope(object_manifest, deadline)
    if scope != manifest.lookup_scope:
        _fail("ordinary function lookup scope differs from D8I1")
    return deadline, object_manifest, held, views, scope


def _finish_ordinary_resolution(
    manifest: StartupRelocationManifest,
    object_manifest: ObjectClosureManifest,
    held: tuple[bytes, ...],
    deadline: float | None,
) -> None:
    _check_optional_deadline(deadline)
    manifest.canonical_bytes()
    _check_optional_deadline(deadline)
    object_manifest_after, held_after = manifest.require_held_closure(deadline)
    _check_optional_deadline(deadline)
    if object_manifest_after is not object_manifest or held_after is not held:
        _fail("ordinary function held closure changed during resolution")
    _check_optional_deadline(deadline)


def resolve_ordinary_function_symbols(
    manifest: StartupRelocationManifest,
    references: tuple[tuple[int, int], ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ResolvedSymbol, ...]:
    """Resolve bounded strong ordinary functions from the exact held closure.

    Later static indirect-rule binders need the same GNU symbol-version and
    exact ``DT_NEEDED`` breadth-first lookup semantics used for startup-array
    roots. This strict query fails if any reference is unsupported.
    """

    deadline, object_manifest, held, views, scope = _ordinary_resolution_context(
        manifest, references, deadline_monotonic
    )
    results: list[ResolvedSymbol] = []
    for requester_object_index, reference_symbol_index in references:
        _check_optional_deadline(deadline)
        target_view, definition, resolved = _resolve_symbol(
            views[requester_object_index],
            reference_symbol_index,
            views,
            scope,
            deadline,
        )
        if not _target_is_executable(
            object_manifest, target_view.index, definition.value
        ):
            _fail("resolved ordinary function is outside exact executable bytes")
        if (
            resolved.definition_object_index != target_view.index
            or resolved.definition_virtual_address != definition.value
        ):
            _fail("resolved ordinary function result is internally inconsistent")
        results.append(resolved)
    _finish_ordinary_resolution(manifest, object_manifest, held, deadline)
    return tuple(results)


def resolve_ordinary_function_attempts(
    manifest: StartupRelocationManifest,
    references: tuple[tuple[int, int], ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[OrdinaryFunctionResolutionAttempt, ...]:
    """Resolve each well-formed reference while retaining semantic exclusions.

    Only ``OrdinaryFunctionUnsupported`` is converted into a failure row.
    Malformed held ELF state, stale lineage, resource faults, and deadlines
    still fail the entire query.
    """

    deadline, object_manifest, held, views, scope = _ordinary_resolution_context(
        manifest, references, deadline_monotonic
    )
    results: list[OrdinaryFunctionResolutionAttempt] = []
    for requester_object_index, reference_symbol_index in references:
        _check_optional_deadline(deadline)
        try:
            target_view, definition, resolved = _resolve_symbol(
                views[requester_object_index],
                reference_symbol_index,
                views,
                scope,
                deadline,
            )
        except OrdinaryFunctionUnsupported as exc:
            results.append(OrdinaryFunctionResolutionAttempt(
                requester_object_index,
                reference_symbol_index,
                None,
                exc.failure_kind,
            ))
            continue
        if not _target_is_executable(
            object_manifest, target_view.index, definition.value
        ):
            _fail("resolved ordinary function is outside exact executable bytes")
        if (
            resolved.definition_object_index != target_view.index
            or resolved.definition_virtual_address != definition.value
        ):
            _fail("resolved ordinary function result is internally inconsistent")
        results.append(OrdinaryFunctionResolutionAttempt(
            requester_object_index,
            reference_symbol_index,
            resolved,
            None,
        ))
    _finish_ordinary_resolution(manifest, object_manifest, held, deadline)
    return tuple(results)


def resolve_ordinary_function_symbol(
    manifest: StartupRelocationManifest,
    requester_object_index: int,
    reference_symbol_index: int,
    *,
    deadline_monotonic: float | None = None,
) -> ResolvedSymbol:
    """Resolve one ordinary function through the bounded batch query."""

    if type(requester_object_index) is not int:
        raise TypeError("requester object index must be one exact int")
    if type(reference_symbol_index) is not int:
        raise TypeError("reference symbol index must be one exact int")
    return resolve_ordinary_function_symbols(
        manifest,
        ((requester_object_index, reference_symbol_index),),
        deadline_monotonic=deadline_monotonic,
    )[0]


def resolve_executable_interpositions(
    manifest: StartupRelocationManifest,
    references: tuple[tuple[int, int], ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ResolvedExecutableInterposition, ...]:
    """Resolve bounded weak main-executable preemption candidates.

    The query uses only the retained D8I1 closure.  It proves the exact lookup
    candidate and glibc default-version fallback, but intentionally does not
    prove that weak lookup terminates: callers must bind the live loader and
    app-exec environment, including absence of ``LD_DYNAMIC_WEAK``.
    """

    deadline, object_manifest, held, views, scope = _ordinary_resolution_context(
        manifest,
        references,
        deadline_monotonic,
    )
    results: list[ResolvedExecutableInterposition] = []
    for requester_object_index, reference_symbol_index in references:
        _check_optional_deadline(deadline)
        target_view, definition, resolved = _resolve_executable_interposition(
            views[requester_object_index],
            reference_symbol_index,
            views,
            scope,
            object_manifest,
            deadline,
        )
        if (
            target_view.index != 0
            or resolved.definition_object_index != target_view.index
            or resolved.definition_symbol_index != definition.index
            or resolved.definition_virtual_address != definition.value
            or resolved.definition_record_sha256 != definition.raw_sha256
        ):
            _fail("resolved executable interposition is internally inconsistent")
        results.append(resolved)
    _finish_ordinary_resolution(manifest, object_manifest, held, deadline)
    return tuple(results)


def resolve_ifunc_definitions(
    manifest: StartupRelocationManifest,
    references: tuple[tuple[int, int], ...],
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ResolvedIfuncDefinition, ...]:
    """Resolve bounded held IFUNC definitions without executing resolvers."""

    deadline, object_manifest, held, views, scope = _ordinary_resolution_context(
        manifest, references, deadline_monotonic
    )
    results: list[ResolvedIfuncDefinition] = []
    for requester_object_index, reference_symbol_index in references:
        _check_optional_deadline(deadline)
        target_view, definition, resolved = _resolve_ifunc_definition(
            views[requester_object_index],
            reference_symbol_index,
            views,
            scope,
            deadline,
        )
        if not _target_is_executable(
            object_manifest, target_view.index, definition.value
        ):
            _fail("resolved IFUNC definition is outside exact executable bytes")
        if (
            resolved.definition_object_index != target_view.index
            or resolved.definition_symbol_index != definition.index
            or resolved.definition_virtual_address != definition.value
            or resolved.definition_record_sha256 != definition.raw_sha256
        ):
            _fail("resolved IFUNC definition is internally inconsistent")
        results.append(resolved)
    _finish_ordinary_resolution(manifest, object_manifest, held, deadline)
    return tuple(results)


def resolve_ifunc_definition(
    manifest: StartupRelocationManifest,
    requester_object_index: int,
    reference_symbol_index: int,
    *,
    deadline_monotonic: float | None = None,
) -> ResolvedIfuncDefinition:
    """Resolve one held IFUNC definition through the bounded batch query."""

    if type(requester_object_index) is not int:
        raise TypeError("requester object index must be one exact int")
    if type(reference_symbol_index) is not int:
        raise TypeError("reference symbol index must be one exact int")
    return resolve_ifunc_definitions(
        manifest,
        ((requester_object_index, reference_symbol_index),),
        deadline_monotonic=deadline_monotonic,
    )[0]


def _held_overlap_relocations(
    startup: StartupRootManifest,
    object_index: int,
) -> tuple[_Relocation, ...]:
    """Parse the exact held object's dynamic relocation rows for overlap checks."""

    budget = _AggregateBudget()
    view = _ElfView(
        object_index,
        startup._held_elf_bytes[object_index],
        startup._object_manifest.objects[object_index],
        budget,
    )
    return view.relocations()


def _relocation_overlap_digests(
    rows: tuple[_Relocation, ...],
    virtual_spans: tuple[tuple[int, int], ...],
) -> tuple[str, ...]:
    overlaps: list[str] = []
    for row in rows:
        width = _FIXED_DYNAMIC_WRITE_WIDTHS.get(row.kind)
        if width is None:
            _fail(
                "relocation-overlap query encountered an unsupported "
                "or variable-width relocation"
            )
        if row.destination > _UINT64_MAX - width:
            _fail("relocation-overlap writer span overflows uint64")
        writer_end = row.destination + width
        if any(
            row.destination < end and writer_end > start
            for start, end in virtual_spans
        ):
            overlaps.append(row.digest())
    return tuple(sorted(overlaps))


def held_relocation_overlaps(
    manifest: StartupRelocationManifest,
    object_index: int,
    virtual_spans: tuple[tuple[int, int], ...],
) -> tuple[str, ...]:
    """Return exact relocation digests that may write into held virtual spans.

    This is a conservative, evidence-only query over the relocation tables
    already parsed by D8I1.  Only exact fixed-width x86-64 dynamic relocation
    kinds are accepted; COPY and unknown or variable-width kinds fail closed.
    An empty result does not promote ``global_relocations_complete`` or any
    runtime authority flag.
    """

    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    manifest.canonical_bytes()
    startup = manifest._startup
    if type(object_index) is not int or not 0 <= object_index < len(startup.objects):
        raise ValueError("relocation-overlap object index is outside the closure")
    if (
        type(virtual_spans) is not tuple
        or not virtual_spans
        or len(virtual_spans) > MAX_ROOTS
        or any(
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not int
            or type(item[1]) is not int
            or not 0 <= item[0] < item[1] <= _UINT64_MAX
            for item in virtual_spans
        )
        or virtual_spans != tuple(sorted(set(virtual_spans)))
    ):
        raise ValueError("relocation-overlap spans must be canonical uint64 ranges")

    return _relocation_overlap_digests(
        _held_overlap_relocations(startup, object_index),
        virtual_spans,
    )


def _parse_guarded_jump_table_dispatch(
    raw: bytes,
    start_virtual_address: int,
) -> tuple[int, int, int] | None:
    """Recognize one narrow GCC signed-dword guarded jump-table idiom."""

    if type(raw) is not bytes or not 20 <= len(raw) <= 47:
        return None
    cursor = 0
    if raw[cursor] != 0x83 or raw[cursor + 1] not in {0xE8, 0xE9}:
        return None
    selector = raw[cursor + 1] & 7
    cursor += 3
    if raw[cursor] != 0x83 or raw[cursor + 1] != 0xF8 + selector:
        return None
    maximum_index = raw[cursor + 2]
    cursor += 3
    if raw[cursor : cursor + 1] == b"\x77":
        if len(raw) < cursor + 2:
            return None
        guard_displacement = int.from_bytes(
            raw[cursor + 1 : cursor + 2], "little", signed=True
        )
        cursor += 2
    elif raw[cursor : cursor + 2] == b"\x0f\x87":
        if len(raw) < cursor + 6:
            return None
        guard_displacement = int.from_bytes(
            raw[cursor + 2 : cursor + 6], "little", signed=True
        )
        cursor += 6
    else:
        return None
    guard_target = start_virtual_address + cursor + guard_displacement

    if (
        len(raw) < cursor + 7
        or raw[cursor] not in {0x48, 0x4C}
        or raw[cursor + 1] != 0x8D
        or raw[cursor + 2] & 0xC7 != 0x05
    ):
        return None
    lea_rex = raw[cursor]
    lea_modrm = raw[cursor + 2]
    base_register = ((lea_modrm >> 3) & 7) + (8 if lea_rex & 4 else 0)
    table_displacement = int.from_bytes(
        raw[cursor + 3 : cursor + 7], "little", signed=True
    )
    cursor += 7
    table_base = start_virtual_address + cursor + table_displacement

    if (
        len(raw) < cursor + 4
        or raw[cursor] not in {0x48, 0x49}
        or raw[cursor + 1] != 0x63
    ):
        return None
    mov_rex = raw[cursor]
    mov_modrm = raw[cursor + 2]
    mov_sib = raw[cursor + 3]
    mov_destination = ((mov_modrm >> 3) & 7) + (8 if mov_rex & 4 else 0)
    mov_base = (mov_sib & 7) + (8 if mov_rex & 1 else 0)
    mov_index = ((mov_sib >> 3) & 7) + (8 if mov_rex & 2 else 0)
    mov_scale = 1 << (mov_sib >> 6)
    if (
        mov_modrm >> 6 != 0
        or mov_modrm & 7 != 4
        or mov_destination != 0
        or mov_base != base_register
        or mov_index != selector
        or mov_scale != 4
    ):
        return None
    cursor += 4

    if len(raw) < cursor + 3 or raw[cursor + 1] != 0x01:
        return None
    add_rex = raw[cursor]
    add_modrm = raw[cursor + 2]
    add_source = ((add_modrm >> 3) & 7) + (8 if add_rex & 4 else 0)
    add_destination = (add_modrm & 7) + (8 if add_rex & 1 else 0)
    if (
        add_rex not in {0x48, 0x4C}
        or add_modrm >> 6 != 3
        or add_source != base_register
        or add_destination != 0
    ):
        return None
    cursor += 3
    if raw[cursor:] != b"\x3e\xff\xe0":
        return None
    if not 1 <= maximum_index + 1 <= 4_096:
        return None
    return guard_target, table_base, maximum_index + 1


def resolve_guarded_jump_tables(
    manifest: StartupRelocationManifest,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ResolvedGuardedJumpTable, ...]:
    """Derive every exact narrow guarded jump table from retained ELF bytes.

    This semantic scan is independent of the objdump boundary index. It accepts
    only a complete GCC idiom ending in ``notrack jmp *%rax``, requires the
    signed-dword table and every target to remain file-backed, and rejects any
    dynamic relocation writer overlapping the dispatch or table.
    """

    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if deadline_monotonic is not None and (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise ValueError("deadline_monotonic must be finite")
    deadline = (
        None if deadline_monotonic is None else float(deadline_monotonic)
    )
    _check_optional_deadline(deadline)
    manifest.canonical_bytes()
    object_manifest, held = manifest.require_held_closure(deadline)
    budget = _AggregateBudget()
    views = tuple(
        _ElfView(index, raw, expected, budget)
        for index, (raw, expected) in enumerate(
            zip(held, object_manifest.objects, strict=True)
        )
    )
    rows: list[ResolvedGuardedJumpTable] = []
    spans_by_object: dict[int, list[tuple[int, int]]] = {}
    needle = b"\x3e\xff\xe0"
    for object_index, (raw, expected, view) in enumerate(
        zip(held, object_manifest.objects, views, strict=True)
    ):
        for segment in expected.executable_segments:
            _check_optional_deadline(deadline)
            segment_raw = raw[segment.file_offset : segment.file_end]
            cursor = 0
            while True:
                match = segment_raw.find(needle, cursor)
                if match < 0:
                    break
                site_offset = segment.file_offset + match
                site_address = segment.virtual_address + match
                end_offset = site_offset + len(needle)
                matches: list[tuple[bytes, int, int, int, int]] = []
                maximum_length = min(47, match + len(needle))
                for dispatch_size in range(20, maximum_length + 1):
                    start_offset = end_offset - dispatch_size
                    dispatch = raw[start_offset:end_offset]
                    start_address = site_address + len(needle) - dispatch_size
                    parsed = _parse_guarded_jump_table_dispatch(
                        dispatch, start_address
                    )
                    if parsed is not None:
                        guard_target, table_base, entry_count = parsed
                        matches.append((
                            dispatch,
                            start_address,
                            guard_target,
                            table_base,
                            entry_count,
                        ))
                if len(matches) > 1:
                    _fail("guarded jump-table dispatch has ambiguous start")
                if matches:
                    (
                        dispatch,
                        start_address,
                        guard_target,
                        table_base,
                        entry_count,
                    ) = matches[0]
                    table_offset, table_raw = view._read_address(
                        table_base,
                        entry_count * 4,
                        "guarded jump table",
                    )
                    table_end = table_base + len(table_raw)
                    table_loads = tuple(
                        load for load in view.loads
                        if load.address <= table_base
                        and table_end <= load.address + load.file_size
                    )
                    if (
                        table_offset + len(table_raw) > len(raw)
                        or len(table_loads) != 1
                        or table_loads[0].flags & _PF_W
                    ):
                        _fail(
                            "guarded jump table is not one retained read-only load span"
                        )
                    table_values = struct.unpack(
                        f"<{entry_count}i", table_raw
                    )
                    targets = tuple(sorted(set(
                        table_base + displacement
                        for displacement in table_values
                    )))
                    executable_spans = expected.executable_segments
                    if (
                        not targets
                        or any(
                            target <= 0
                            or not any(
                                segment.virtual_address <= target
                                < segment.virtual_address + segment.file_size
                                for segment in executable_spans
                            )
                            for target in (*targets, guard_target)
                        )
                    ):
                        _fail("guarded jump-table target leaves held executable bytes")
                    row = ResolvedGuardedJumpTable(
                        object_index,
                        site_address,
                        start_address,
                        len(dispatch),
                        _sha(dispatch),
                        guard_target,
                        table_base,
                        entry_count,
                        _sha(table_raw),
                        targets,
                    )
                    row.__post_init__()
                    rows.append(row)
                    spans_by_object.setdefault(object_index, []).extend((
                        (start_address, site_address + len(needle)),
                        (table_base, table_base + len(table_raw)),
                    ))
                    if len(rows) > MAX_ROOTS:
                        _fail("guarded jump-table count exceeds hard capacity")
                cursor = match + 1
    exact = tuple(sorted(rows))
    if len({(row.object_index, row.site_virtual_address) for row in exact}) != len(exact):
        _fail("guarded jump-table sites are duplicate")
    for object_index, spans in spans_by_object.items():
        canonical_spans = tuple(sorted(set(spans)))
        if _relocation_overlap_digests(
            views[object_index].relocations(), canonical_spans
        ):
            _fail("a held relocation may write a guarded dispatch or table")
    manifest.canonical_bytes()
    object_manifest_after, held_after = manifest.require_held_closure(deadline)
    if object_manifest_after is not object_manifest or held_after is not held:
        _fail("guarded jump-table held closure changed during resolution")
    _check_optional_deadline(deadline)
    return exact


def _parse_locally_guarded_jump_table_dispatch(
    raw: bytes,
    start_virtual_address: int,
) -> tuple[int, int, int, int] | None:
    """Recognize a local unsigned CMP/JA signed-dword table dispatch."""

    if type(raw) is not bytes or not 17 <= len(raw) <= 64:
        return None

    def modrm_end(position: int, modrm: int) -> int | None:
        mode = modrm >> 6
        operand = modrm & 7
        if mode == 3:
            return position
        if operand == 4:
            if position >= len(raw):
                return None
            sib = raw[position]
            position += 1
            if mode == 0 and sib & 7 == 5:
                position += 4
        elif mode == 0 and operand == 5:
            position += 4
        if mode == 1:
            position += 1
        elif mode == 2:
            position += 4
        return position if position <= len(raw) else None

    cursor = 0
    writer_register: int | None = None
    writer_width = 0
    writer_cursor = 0
    writer_rex = 0
    if 0x40 <= raw[writer_cursor] <= 0x4F:
        writer_rex = raw[writer_cursor]
        writer_cursor += 1
    if writer_cursor < len(raw):
        writer_opcode = raw[writer_cursor]
        writer_cursor += 1
        if writer_opcode in {0x81, 0x83} and writer_cursor < len(raw):
            writer_modrm = raw[writer_cursor]
            writer_cursor += 1
            operation = (writer_modrm >> 3) & 7
            immediate_size = 4 if writer_opcode == 0x81 else 1
            if (
                writer_modrm >> 6 == 3
                and operation != 7
                and len(raw) >= writer_cursor + immediate_size
            ):
                writer_register = (writer_modrm & 7) + (
                    8 if writer_rex & 1 else 0
                )
                writer_width = 64 if writer_rex & 8 else 32
                writer_cursor += immediate_size
                cursor = writer_cursor
        elif writer_opcode in {0x8B, 0x8D} and writer_cursor < len(raw):
            writer_modrm = raw[writer_cursor]
            writer_cursor += 1
            writer_end = modrm_end(writer_cursor, writer_modrm)
            if writer_end is not None and (
                writer_opcode != 0x8D or writer_modrm >> 6 != 3
            ):
                writer_register = ((writer_modrm >> 3) & 7) + (
                    8 if writer_rex & 4 else 0
                )
                writer_width = 64 if writer_rex & 8 else 32
                cursor = writer_end
        elif writer_opcode == 0x89 and writer_cursor < len(raw):
            writer_modrm = raw[writer_cursor]
            if writer_modrm >> 6 == 3:
                writer_register = (writer_modrm & 7) + (
                    8 if writer_rex & 1 else 0
                )
                writer_width = 64 if writer_rex & 8 else 32
                cursor = writer_cursor + 1
        elif 0xB8 <= writer_opcode <= 0xBF:
            immediate_size = 8 if writer_rex & 8 else 4
            if len(raw) >= writer_cursor + immediate_size:
                writer_register = (writer_opcode - 0xB8) + (
                    8 if writer_rex & 1 else 0
                )
                writer_width = 64 if writer_rex & 8 else 32
                cursor = writer_cursor + immediate_size

    compare_rex = 0
    if 0x40 <= raw[cursor] <= 0x4F:
        compare_rex = raw[cursor]
        cursor += 1
    if cursor >= len(raw):
        return None
    opcode = raw[cursor]
    cursor += 1
    selector: int
    maximum_index: int
    compare_width: int
    if opcode in {0x80, 0x81, 0x83}:
        if cursor >= len(raw):
            return None
        modrm = raw[cursor]
        cursor += 1
        if modrm >> 6 != 3 or (modrm >> 3) & 7 != 7:
            return None
        selector = (modrm & 7) + (8 if compare_rex & 1 else 0)
        compare_width = 8 if opcode == 0x80 else (64 if compare_rex & 8 else 32)
        if compare_width == 8 and compare_rex == 0 and modrm & 7 >= 4:
            return None
        immediate_size = 4 if opcode == 0x81 else 1
        if len(raw) < cursor + immediate_size:
            return None
        maximum_index = int.from_bytes(
            raw[cursor : cursor + immediate_size], "little", signed=False
        )
        if opcode == 0x83 and maximum_index & 0x80:
            return None
        cursor += immediate_size
    elif opcode == 0x3D and compare_rex in {0, 0x48}:
        if len(raw) < cursor + 4:
            return None
        selector = 0
        compare_width = 64 if compare_rex & 8 else 32
        maximum_index = int.from_bytes(
            raw[cursor : cursor + 4], "little", signed=False
        )
        cursor += 4
    else:
        return None
    if not 0 <= maximum_index < 4_096:
        return None

    if raw[cursor : cursor + 1] == b"\x77":
        if len(raw) < cursor + 2:
            return None
        guard_displacement = int.from_bytes(
            raw[cursor + 1 : cursor + 2], "little", signed=True
        )
        cursor += 2
    elif raw[cursor : cursor + 2] == b"\x0f\x87":
        if len(raw) < cursor + 6:
            return None
        guard_displacement = int.from_bytes(
            raw[cursor + 2 : cursor + 6], "little", signed=True
        )
        cursor += 6
    else:
        return None
    guard_target = start_virtual_address + cursor + guard_displacement

    if (
        len(raw) < cursor + 7
        or not 0x48 <= raw[cursor] <= 0x4F
        or raw[cursor + 1] != 0x8D
        or raw[cursor + 2] >> 6 != 0
        or raw[cursor + 2] & 7 != 5
    ):
        return None
    lea_rex = raw[cursor]
    lea_modrm = raw[cursor + 2]
    base_register = ((lea_modrm >> 3) & 7) + (8 if lea_rex & 4 else 0)
    table_displacement = int.from_bytes(
        raw[cursor + 3 : cursor + 7], "little", signed=True
    )
    cursor += 7
    table_base = start_virtual_address + cursor + table_displacement

    identity_cursor = cursor
    identity_rex = 0
    if identity_cursor < len(raw) and 0x40 <= raw[identity_cursor] <= 0x4F:
        identity_rex = raw[identity_cursor]
        identity_cursor += 1
    zero_extended_selector = False
    if raw[identity_cursor : identity_cursor + 2] == b"\x0f\xb6":
        if len(raw) >= identity_cursor + 3:
            modrm = raw[identity_cursor + 2]
            source = (modrm & 7) + (8 if identity_rex & 1 else 0)
            destination = ((modrm >> 3) & 7) + (8 if identity_rex & 4 else 0)
            if (
                modrm >> 6 == 3
                and source == selector
                and destination == selector
                and not (
                    compare_width == 8
                    and identity_rex == 0
                    and modrm & 7 >= 4
                )
            ):
                cursor = identity_cursor + 3
                zero_extended_selector = True
    elif (
        identity_cursor < len(raw)
        and raw[identity_cursor] in {0x89, 0x8B}
        and len(raw) >= identity_cursor + 2
    ):
        modrm = raw[identity_cursor + 1]
        register = ((modrm >> 3) & 7) + (8 if identity_rex & 4 else 0)
        operand = (modrm & 7) + (8 if identity_rex & 1 else 0)
        if modrm >> 6 == 3 and register == selector and operand == selector:
            cursor = identity_cursor + 2
            zero_extended_selector = not bool(identity_rex & 8)
    if compare_width == 8 and not zero_extended_selector:
        return None
    if (
        compare_width == 32
        and not zero_extended_selector
        and not (writer_register == selector and writer_width == 32)
    ):
        return None

    if (
        len(raw) < cursor + 4
        or not 0x48 <= raw[cursor] <= 0x4F
        or raw[cursor + 1] != 0x63
    ):
        return None
    mov_rex = raw[cursor]
    mov_modrm = raw[cursor + 2]
    mov_sib = raw[cursor + 3]
    mov_mode = mov_modrm >> 6
    mov_destination = ((mov_modrm >> 3) & 7) + (8 if mov_rex & 4 else 0)
    mov_base_low = mov_sib & 7
    mov_base = mov_base_low + (8 if mov_rex & 1 else 0)
    mov_index_low = (mov_sib >> 3) & 7
    mov_index = mov_index_low + (8 if mov_rex & 2 else 0)
    mov_scale = 1 << (mov_sib >> 6)
    if (
        mov_mode not in {0, 1, 2}
        or mov_modrm & 7 != 4
        or (mov_mode == 0 and mov_base_low == 5)
        or (mov_index_low == 4 and not mov_rex & 2)
        or mov_base != base_register
        or mov_index != selector
        or mov_scale != 4
    ):
        return None
    cursor += 4
    displacement_size = 1 if mov_mode == 1 else (4 if mov_mode == 2 else 0)
    if len(raw) < cursor + displacement_size:
        return None
    if displacement_size and any(raw[cursor : cursor + displacement_size]):
        return None
    cursor += displacement_size

    if (
        len(raw) < cursor + 3
        or not 0x48 <= raw[cursor] <= 0x4F
        or raw[cursor + 1] != 0x01
    ):
        return None
    add_rex = raw[cursor]
    add_modrm = raw[cursor + 2]
    add_source = ((add_modrm >> 3) & 7) + (8 if add_rex & 4 else 0)
    add_destination = (add_modrm & 7) + (8 if add_rex & 1 else 0)
    if (
        add_modrm >> 6 != 3
        or add_source != base_register
        or add_destination != mov_destination
    ):
        return None
    cursor += 3

    if raw[cursor : cursor + 1] != b"\x3e":
        return None
    cursor += 1
    jump_rex = 0
    if cursor < len(raw) and 0x40 <= raw[cursor] <= 0x4F:
        jump_rex = raw[cursor]
        cursor += 1
    if len(raw) != cursor + 2 or raw[cursor] != 0xFF:
        return None
    jump_modrm = raw[cursor + 1]
    jump_register = (jump_modrm & 7) + (8 if jump_rex & 1 else 0)
    if (
        jump_modrm >> 6 != 3
        or (jump_modrm >> 3) & 7 != 4
        or jump_register != mov_destination
    ):
        return None
    return guard_target, table_base, maximum_index + 1, 3 + bool(jump_rex)


def resolve_locally_guarded_jump_tables(
    manifest: StartupRelocationManifest,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[ResolvedLocallyGuardedJumpTable, ...]:
    """Derive exact local CMP/JA signed-dword tables from retained ELF bytes."""

    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if deadline_monotonic is not None and (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise ValueError("deadline_monotonic must be finite")
    deadline = None if deadline_monotonic is None else float(deadline_monotonic)
    _check_optional_deadline(deadline)
    manifest.canonical_bytes()
    object_manifest, held = manifest.require_held_closure(deadline)
    budget = _AggregateBudget()
    views = tuple(
        _ElfView(index, raw, expected, budget)
        for index, (raw, expected) in enumerate(
            zip(held, object_manifest.objects, strict=True)
        )
    )
    rows: list[ResolvedLocallyGuardedJumpTable] = []
    spans_by_object: dict[int, list[tuple[int, int]]] = {}
    for object_index, (raw, expected, view) in enumerate(
        zip(held, object_manifest.objects, views, strict=True)
    ):
        for segment in expected.executable_segments:
            _check_optional_deadline(deadline)
            segment_raw = raw[segment.file_offset : segment.file_end]
            cursor = 0
            while True:
                match = segment_raw.find(b"\x3e", cursor)
                if match < 0:
                    break
                terminator_size = 0
                suffix = segment_raw[match : match + 4]
                if (
                    len(suffix) >= 3
                    and suffix[1] == 0xFF
                    and suffix[2] >> 6 == 3
                    and (suffix[2] >> 3) & 7 == 4
                ):
                    terminator_size = 3
                elif (
                    len(suffix) >= 4
                    and 0x40 <= suffix[1] <= 0x4F
                    and suffix[2] == 0xFF
                    and suffix[3] >> 6 == 3
                    and (suffix[3] >> 3) & 7 == 4
                ):
                    terminator_size = 4
                if terminator_size:
                    site_offset = segment.file_offset + match
                    site_address = segment.virtual_address + match
                    end_offset = site_offset + terminator_size
                    matches: list[tuple[bytes, int, int, int, int]] = []
                    maximum_length = min(64, match + terminator_size)
                    for dispatch_size in range(17, maximum_length + 1):
                        start_offset = end_offset - dispatch_size
                        dispatch = raw[start_offset:end_offset]
                        start_address = (
                            site_address + terminator_size - dispatch_size
                        )
                        parsed = _parse_locally_guarded_jump_table_dispatch(
                            dispatch, start_address
                        )
                        if parsed is not None:
                            guard_target, table_base, entry_count, parsed_size = parsed
                            if parsed_size != terminator_size:
                                _fail("locally guarded terminator size disagrees")
                            matches.append((
                                dispatch,
                                start_address,
                                guard_target,
                                table_base,
                                entry_count,
                            ))
                    if len(matches) > 1:
                        semantics = {
                            (guard_target, table_base, entry_count)
                            for (
                                _dispatch,
                                _start_address,
                                guard_target,
                                table_base,
                                entry_count,
                            ) in matches
                        }
                        if len(semantics) != 1:
                            _fail(
                                "locally guarded jump-table dispatch has ambiguous semantics"
                            )
                        matches = [max(matches, key=lambda item: len(item[0]))]
                    if matches:
                        (
                            dispatch,
                            start_address,
                            guard_target,
                            table_base,
                            entry_count,
                        ) = matches[0]
                        table_offset, table_raw = view._read_address(
                            table_base,
                            entry_count * 4,
                            "locally guarded jump table",
                        )
                        table_end = table_base + len(table_raw)
                        table_loads = tuple(
                            load for load in view.loads
                            if load.address <= table_base
                            and table_end <= load.address + load.file_size
                        )
                        if (
                            table_offset + len(table_raw) > len(raw)
                            or len(table_loads) != 1
                            or table_loads[0].flags & _PF_W
                        ):
                            _fail(
                                "locally guarded table is not one retained read-only load span"
                            )
                        table_values = struct.unpack(f"<{entry_count}i", table_raw)
                        targets = tuple(sorted(set(
                            table_base + displacement for displacement in table_values
                        )))
                        executable_spans = expected.executable_segments
                        if (
                            not targets
                            or any(
                                target <= 0
                                or not any(
                                    segment.virtual_address <= target
                                    < segment.virtual_address + segment.file_size
                                    for segment in executable_spans
                                )
                                for target in (*targets, guard_target)
                            )
                        ):
                            _fail(
                                "locally guarded jump-table target leaves held executable bytes"
                            )
                        row = ResolvedLocallyGuardedJumpTable(
                            object_index,
                            site_address,
                            terminator_size,
                            start_address,
                            len(dispatch),
                            _sha(dispatch),
                            guard_target,
                            table_base,
                            entry_count,
                            _sha(table_raw),
                            targets,
                        )
                        row.__post_init__()
                        rows.append(row)
                        spans_by_object.setdefault(object_index, []).extend((
                            (start_address, site_address + terminator_size),
                            (table_base, table_base + len(table_raw)),
                        ))
                        if len(rows) > MAX_ROOTS:
                            _fail("locally guarded table count exceeds hard capacity")
                cursor = match + 1
    exact = tuple(sorted(rows))
    if len({(row.object_index, row.site_virtual_address) for row in exact}) != len(exact):
        _fail("locally guarded jump-table sites are duplicate")
    for object_index, spans in spans_by_object.items():
        if _relocation_overlap_digests(
            views[object_index].relocations(), tuple(sorted(set(spans)))
        ):
            _fail("a held relocation may write a locally guarded dispatch or table")
    manifest.canonical_bytes()
    object_manifest_after, held_after = manifest.require_held_closure(deadline)
    if object_manifest_after is not object_manifest or held_after is not held:
        _fail("locally guarded jump-table held closure changed during resolution")
    _check_optional_deadline(deadline)
    return exact
