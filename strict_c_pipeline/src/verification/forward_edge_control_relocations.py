"""Held control-relocation disposition for the pinned forward-edge closure.

Phase 1D5D8I3A consumes D8I1's exact retained ELF bytes and inventories every
dynamic relocation before any runtime slot is trusted.  It identifies eager
tags, declared RELRO membership, and object-lazy-capable JUMP_SLOT blockers, but
deliberately performs no process read and grants no runtime, graph, verifier,
or rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import struct
from typing import NoReturn

from .forward_edge_startup_relocations import (
    MAX_CLOSURE_RELOCATIONS,
    StartupRelocationManifest,
    _AggregateBudget,
    _ElfView,
    _Load,
    _DT_JMPREL,
    _DT_PLTREL,
    _DT_PLTRELSZ,
    _DT_RELA,
    _DT_RELASZ,
    _DT_RELR,
    _DT_RELRSZ,
    _FIXED_DYNAMIC_WRITE_WIDTHS,
    _PF_W,
    _R_X86_64_64,
    _R_X86_64_GLOB_DAT,
    _R_X86_64_IRELATIVE,
    _R_X86_64_JUMP_SLOT,
    _R_X86_64_RELATIVE,
    _STT_FUNC,
    _STT_GNU_IFUNC,
)


SCHEMA_VERSION = 1
BACKEND = "held-control-relocation-disposition-elf64-x86_64-v1"

_PT_GNU_RELRO = 0x6474E552
_DT_PLTGOT = 3
_DT_BIND_NOW = 24
_DT_FLAGS = 30
_DT_FLAGS_1 = 0x6FFFFFFB
_DF_BIND_NOW = 0x8
_DF_1_NOW = 0x1
_UINT64_MAX = (1 << 64) - 1
_MAX_CANONICAL_BYTES = 16 * 1024 * 1024
_TOKEN = object()
RESERVED_PLTGOT_WORDS_PER_OBJECT = 3


class ControlRelocationError(ValueError):
    """Held relocation disposition cannot be proved exactly."""


def _fail(message: str) -> NoReturn:
    raise ControlRelocationError(message)


def _canonical_bytes(payload: object) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    encoded = bytearray()
    for part in encoder.iterencode(payload):
        raw = part.encode("ascii")
        if len(raw) > _MAX_CANONICAL_BYTES - len(encoded):
            _fail("control-relocation manifest exceeds hard byte capacity")
        encoded.extend(raw)
    return bytes(encoded)


def _same_exact_value(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) in {list, tuple}:
        return len(left) == len(right) and all(  # type: ignore[arg-type]
            _same_exact_value(a, b)
            for a, b in zip(left, right, strict=True)  # type: ignore[arg-type]
        )
    return left == right


def _same_exact_rows(
    observed: tuple[object, ...],
    expected: tuple[object, ...],
) -> bool:
    return (
        type(observed) is tuple
        and type(expected) is tuple
        and len(observed) == len(expected)
        and all(
            type(left) is type(right)
            and _same_exact_value(
                left.canonical_payload(),  # type: ignore[attr-defined]
                right.canonical_payload(),  # type: ignore[attr-defined]
            )
            for left, right in zip(observed, expected, strict=True)
        )
    )


def _checked_end(start: int, size: int, label: str) -> int:
    if (
        type(start) is not int
        or type(size) is not int
        or start < 0
        or size <= 0
        or start > _UINT64_MAX
        or size > _UINT64_MAX - start
    ):
        _fail(f"{label} overflows uint64")
    return start + size


def _declared_relro_span(
    raw: bytes,
    loads: tuple[_Load, ...],
) -> tuple[int, int] | None:
    """Return one load-contained declared PT_GNU_RELRO span, if present.

    This is intentionally not a runtime page-protection claim. The dynamic
    loader rounds the declared boundaries using the live page size later.
    """
    if type(raw) is not bytes or len(raw) < 64:
        _fail("control-relocation input is not held ELF64 bytes")
    phoff = struct.unpack_from("<Q", raw, 32)[0]
    _ehsize, phentsize, phnum = struct.unpack_from("<HHH", raw, 52)
    if phentsize != 56 or not 1 <= phnum <= 256:
        _fail("control-relocation program-header shape is unsupported")
    if phoff > len(raw) or phentsize * phnum > len(raw) - phoff:
        _fail("control-relocation program headers exceed held bytes")
    spans: list[tuple[int, int]] = []
    for ordinal in range(phnum):
        kind, _flags, offset, address, _physical, filesz, memsz, _align = (
            struct.unpack_from("<IIQQQQQQ", raw, phoff + ordinal * phentsize)
        )
        if kind != _PT_GNU_RELRO:
            continue
        if memsz == 0 or filesz > memsz:
            _fail("PT_GNU_RELRO span is empty")
        end = _checked_end(address, memsz, "PT_GNU_RELRO")
        if offset > len(raw) or filesz > len(raw) - offset:
            _fail("PT_GNU_RELRO file span exceeds held bytes")
        matches = [
            load
            for load in loads
            if load.flags & _PF_W
            and load.address <= address
            and end <= load.address + load.memory_size
            and (
                filesz == 0
                or (
                    load.offset <= offset
                    and offset + filesz
                    <= load.offset + load.file_size
                    and offset - load.offset == address - load.address
                )
            )
        ]
        if len(matches) != 1:
            _fail("PT_GNU_RELRO is not in one exact writable PT_LOAD")
        spans.append((address, end))
    if len(spans) > 1:
        _fail("control-relocation object has multiple PT_GNU_RELRO spans")
    return spans[0] if spans else None


def _table_span(
    view: _ElfView,
    address_tag: int,
    size_tag: int,
    label: str,
) -> tuple[int, int] | None:
    addresses = view.tags.get(address_tag, ())
    sizes = view.tags.get(size_tag, ())
    if not addresses and not sizes:
        return None
    if len(addresses) != 1 or len(sizes) != 1 or sizes[0] <= 0:
        _fail(f"{label} dynamic table is missing or ambiguous")
    offset = view._span_offset(addresses[0], sizes[0], label)
    return offset, offset + sizes[0]


def _relocation_table_spans(
    view: _ElfView,
) -> tuple[
    tuple[str, tuple[int, int] | None],
    tuple[str, tuple[int, int] | None],
    tuple[str, tuple[int, int] | None],
]:
    return (
        ("rela", _table_span(view, _DT_RELA, _DT_RELASZ, "DT_RELA")),
        (
            "jmprel",
            _table_span(view, _DT_JMPREL, _DT_PLTRELSZ, "DT_JMPREL"),
        ),
        ("relr", _table_span(view, _DT_RELR, _DT_RELRSZ, "DT_RELR")),
    )


def _relocation_table_kind(
    view: _ElfView,
    relocation: object,
    table_spans: tuple[tuple[str, tuple[int, int] | None], ...],
) -> str:
    offset = relocation.record_file_offset  # type: ignore[attr-defined]
    encoding = relocation.encoding  # type: ignore[attr-defined]
    matches = []
    for name, span in table_spans:
        if span is not None and span[0] <= offset < span[1]:
            matches.append(name)
    if len(matches) != 1:
        _fail("relocation record lacks one exact dynamic source table")
    table_kind = matches[0]
    span = dict(table_spans)[table_kind]
    assert span is not None
    record_size = 8 if table_kind == "relr" else 24
    if offset + record_size > span[1] or (offset - span[0]) % record_size:
        _fail("relocation record is misaligned in its dynamic source table")
    if (encoding == "relr") != (table_kind == "relr"):
        _fail("relocation encoding disagrees with its dynamic source table")
    if table_kind == "jmprel" and view.tags.get(_DT_PLTREL, ()) != (_DT_RELA,):
        _fail("DT_JMPREL is not canonical ELF64 RELA")
    return table_kind


def _bind_now(view: _ElfView) -> bool:
    bind_now = view.tags.get(_DT_BIND_NOW, ())
    flags = view.tags.get(_DT_FLAGS, ())
    flags_1 = view.tags.get(_DT_FLAGS_1, ())
    if (
        len(bind_now) > 1
        or len(flags) > 1
        or len(flags_1) > 1
        or any(value != 0 for value in bind_now)
    ):
        _fail("dynamic eager-binding tags are malformed or ambiguous")
    return bool(
        bind_now
        or (flags and flags[0] & _DF_BIND_NOW)
        or (flags_1 and flags_1[0] & _DF_1_NOW)
    )


@dataclass(frozen=True, order=True, slots=True)
class HeldRelocationDisposition:
    """One canonical held relocation and its non-runtime disposition."""

    object_index: int
    destination: int
    kind: int
    record_file_offset: int
    width: int
    encoding: str
    source_table: str
    symbol_index: int
    addend: int
    record_sha256: str
    relocation_sha256: str
    relr_bit_index: int | None
    symbol_name: str | None
    symbol_kind: int | None
    symbol_bind: int | None
    symbol_version_name: str | None
    object_bind_now: bool
    in_declared_gnu_relro: bool
    control_class: str
    disposition: str

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.destination,
            self.kind,
            self.record_file_offset,
            self.width,
            self.encoding,
            self.source_table,
            self.symbol_index,
            self.addend,
            self.record_sha256,
            self.relocation_sha256,
            self.relr_bit_index,
            self.symbol_name,
            self.symbol_kind,
            self.symbol_bind,
            self.symbol_version_name,
            self.object_bind_now,
            self.in_declared_gnu_relro,
            self.control_class,
            self.disposition,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ObjectControlRelocationSummary:
    """Bounded per-object counts and loader disposition inputs."""

    object_index: int
    relocation_count: int
    jump_slot_count: int
    irelative_count: int
    glob_dat_count: int
    object_lazy_capable_jump_slot_count: int
    defined_ifunc_count: int
    object_bind_now: bool
    declared_relro_start: int | None
    declared_relro_end: int | None
    relocation_evidence_sha256: str

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.relocation_count,
            self.jump_slot_count,
            self.irelative_count,
            self.glob_dat_count,
            self.object_lazy_capable_jump_slot_count,
            self.defined_ifunc_count,
            self.object_bind_now,
            self.declared_relro_start,
            self.declared_relro_end,
            self.relocation_evidence_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class HeldReservedPltgotWord:
    """One loader-reserved PLTGOT word derived from exact held ELF bytes."""

    object_index: int
    slot_index: int
    destination: int
    width: int
    held_value: int
    held_value_sha256: str

    def canonical_payload(self) -> list[object]:
        return [
            self.object_index,
            self.slot_index,
            self.destination,
            self.width,
            self.held_value,
            self.held_value_sha256,
        ]


def _disposition(
    kind: int,
    *,
    bind_now: bool,
    in_declared_relro: bool,
    symbol_kind: int | None,
) -> tuple[str, str]:
    suffix = "declared_relro" if in_declared_relro else "writable"
    if kind == _R_X86_64_JUMP_SLOT:
        return (
            "jump_slot",
            ("object_eager_" if bind_now else "object_lazy_") + suffix,
        )
    if kind == _R_X86_64_IRELATIVE:
        return "irelative", "object_eager_resolver_" + suffix
    if kind == _R_X86_64_GLOB_DAT:
        return "glob_dat", "object_eager_" + suffix
    if kind == _R_X86_64_64 and symbol_kind in {_STT_FUNC, _STT_GNU_IFUNC}:
        return "symbol_code_pointer", "unclassified"
    if kind == _R_X86_64_RELATIVE:
        return "relative_value", "unclassified"
    return "unclassified", "unclassified"


def _components(
    source: StartupRelocationManifest,
) -> tuple[
    tuple[ObjectControlRelocationSummary, ...],
    tuple[HeldRelocationDisposition, ...],
]:
    if type(source) is not StartupRelocationManifest:
        raise TypeError("source must be one exact StartupRelocationManifest")
    source.canonical_bytes()
    startup = source._startup
    held = startup._held_elf_bytes
    object_manifest = startup._object_manifest
    if (
        type(held) is not tuple
        or len(held) != len(object_manifest.objects)
        or len(source.objects) != len(held)
    ):
        _fail("D8I1 held-object cardinality is stale")

    budget = _AggregateBudget()
    summaries: list[ObjectControlRelocationSummary] = []
    rows: list[HeldRelocationDisposition] = []
    for object_index, (raw, expected, evidence) in enumerate(
        zip(held, object_manifest.objects, source.objects, strict=True)
    ):
        view = _ElfView(object_index, raw, expected, budget)
        symbols = view.symbols()
        relocations = view.relocations()
        if len(relocations) > MAX_CLOSURE_RELOCATIONS:
            _fail("control-relocation object exceeds hard row capacity")
        bind_now = _bind_now(view)
        relro = _declared_relro_span(raw, view.loads)
        table_spans = _relocation_table_spans(view)
        object_rows: list[HeldRelocationDisposition] = []
        for relocation in relocations:
            width = _FIXED_DYNAMIC_WRITE_WIDTHS.get(relocation.kind)
            if width is None:
                _fail("control-relocation inventory found unsupported width")
            end = _checked_end(
                relocation.destination,
                width,
                "control-relocation destination",
            )
            writable = [
                load
                for load in view.loads
                if load.flags & _PF_W
                and load.address <= relocation.destination
                and end <= load.address + load.memory_size
            ]
            if len(writable) != 1:
                _fail(
                    "control-relocation destination is not in one writable PT_LOAD"
                )
            in_declared_relro = bool(
                relro is not None
                and relro[0] <= relocation.destination
                and end <= relro[1]
            )
            source_table = _relocation_table_kind(
                view, relocation, table_spans
            )
            symbol = None
            if relocation.symbol_index:
                if not 0 < relocation.symbol_index < len(symbols):
                    _fail("control-relocation symbol index is out of range")
                symbol = symbols[relocation.symbol_index]
            if relocation.kind == _R_X86_64_JUMP_SLOT and (
                source_table != "jmprel" or symbol is None
            ):
                _fail("JUMP_SLOT is not one symbol-backed DT_JMPREL row")
            if relocation.kind == _R_X86_64_GLOB_DAT and (
                source_table != "rela" or symbol is None
            ):
                _fail("GLOB_DAT is not one symbol-backed DT_RELA row")
            if relocation.kind == _R_X86_64_IRELATIVE:
                if (
                    source_table not in {"rela", "jmprel"}
                    or symbol is not None
                    or relocation.addend <= 0
                ):
                    _fail("IRELATIVE resolver row is malformed")
                if not any(
                    segment.virtual_address
                    <= relocation.addend
                    < segment.virtual_address + segment.file_size
                    for segment in expected.executable_segments
                ):
                    _fail("IRELATIVE resolver is outside held executable bytes")
            control_class, disposition = _disposition(
                relocation.kind,
                bind_now=bind_now,
                in_declared_relro=in_declared_relro,
                symbol_kind=None if symbol is None else symbol.kind,
            )
            object_rows.append(
                HeldRelocationDisposition(
                    object_index=object_index,
                    destination=relocation.destination,
                    kind=relocation.kind,
                    record_file_offset=relocation.record_file_offset,
                    width=width,
                    encoding=relocation.encoding,
                    source_table=source_table,
                    symbol_index=relocation.symbol_index,
                    addend=relocation.addend,
                    record_sha256=relocation.record_sha256,
                    relocation_sha256=relocation.digest(),
                    relr_bit_index=relocation.relr_bit_index,
                    symbol_name=None if symbol is None else symbol.name,
                    symbol_kind=None if symbol is None else symbol.kind,
                    symbol_bind=None if symbol is None else symbol.bind,
                    symbol_version_name=(
                        None if symbol is None else symbol.version_name
                    ),
                    object_bind_now=bind_now,
                    in_declared_gnu_relro=in_declared_relro,
                    control_class=control_class,
                    disposition=disposition,
                )
            )
        canonical_rows = sorted(object_rows)
        for left, right in zip(canonical_rows, canonical_rows[1:]):
            if left.destination + left.width > right.destination:
                _fail("control-relocation writer spans overlap")
        rows.extend(canonical_rows)
        evidence_sha256 = hashlib.sha256(
            _canonical_bytes(evidence.canonical_payload())
        ).hexdigest()
        summaries.append(
            ObjectControlRelocationSummary(
                object_index=object_index,
                relocation_count=len(canonical_rows),
                jump_slot_count=sum(
                    item.kind == _R_X86_64_JUMP_SLOT for item in canonical_rows
                ),
                irelative_count=sum(
                    item.kind == _R_X86_64_IRELATIVE for item in canonical_rows
                ),
                glob_dat_count=sum(
                    item.kind == _R_X86_64_GLOB_DAT for item in canonical_rows
                ),
                object_lazy_capable_jump_slot_count=sum(
                    item.kind == _R_X86_64_JUMP_SLOT
                    and item.disposition.startswith("object_lazy_")
                    for item in canonical_rows
                ),
                defined_ifunc_count=sum(
                    symbol.kind == _STT_GNU_IFUNC and symbol.section_index != 0
                    for symbol in symbols
                ),
                object_bind_now=bind_now,
                declared_relro_start=None if relro is None else relro[0],
                declared_relro_end=None if relro is None else relro[1],
                relocation_evidence_sha256=evidence_sha256,
            )
        )
    if len(rows) > MAX_CLOSURE_RELOCATIONS:
        _fail("control-relocation closure exceeds hard row capacity")
    canonical = tuple(sorted(rows))
    unique_destinations = {
        (row.object_index, row.destination) for row in canonical
    }
    if len(canonical) != len(unique_destinations):
        _fail("control-relocation closure contains duplicate destinations")
    return tuple(summaries), canonical


@dataclass(frozen=True, slots=True, init=False)
class ControlRelocationDispositionManifest:
    """Exact held disposition, never runtime or target authority."""

    d8i1_sha256: str
    object_closure_sha256: str
    objects: tuple[ObjectControlRelocationSummary, ...]
    relocations: tuple[HeldRelocationDisposition, ...]
    relocation_count: int
    jump_slot_count: int
    irelative_count: int
    glob_dat_count: int
    object_lazy_capable_jump_slot_count: int
    defined_ifunc_count: int
    schema_version: int
    backend: str
    dynamic_relocation_rows_complete: bool
    object_lazy_capability_classified: bool
    runtime_state_bound: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    got_runtime_state_bound: bool
    complete_decoder_graph: bool
    live_collector_provenance_bound: bool
    runtime_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    _source: StartupRelocationManifest = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        source: StartupRelocationManifest,
        objects: tuple[ObjectControlRelocationSummary, ...],
        relocations: tuple[HeldRelocationDisposition, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("control-relocation manifest is disposition-minted")
        values = {
            "d8i1_sha256": source.digest(),
            "object_closure_sha256": source.object_closure_sha256,
            "objects": objects,
            "relocations": relocations,
            "relocation_count": len(relocations),
            "jump_slot_count": sum(
                item.kind == _R_X86_64_JUMP_SLOT for item in relocations
            ),
            "irelative_count": sum(
                item.kind == _R_X86_64_IRELATIVE for item in relocations
            ),
            "glob_dat_count": sum(
                item.kind == _R_X86_64_GLOB_DAT for item in relocations
            ),
            "object_lazy_capable_jump_slot_count": sum(
                item.kind == _R_X86_64_JUMP_SLOT
                and item.disposition.startswith("object_lazy_")
                for item in relocations
            ),
            "defined_ifunc_count": sum(item.defined_ifunc_count for item in objects),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "dynamic_relocation_rows_complete": True,
            "object_lazy_capability_classified": True,
            "runtime_state_bound": False,
            "global_relocations_complete": False,
            "ifunc_results_bound": False,
            "got_runtime_state_bound": False,
            "complete_decoder_graph": False,
            "live_collector_provenance_bound": False,
            "runtime_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "_source": source,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.canonical_bytes()

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self._source) is not StartupRelocationManifest
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or type(self.d8i1_sha256) is not str
            or self.d8i1_sha256 != self._source.digest()
            or type(self.object_closure_sha256) is not str
            or self.object_closure_sha256 != self._source.object_closure_sha256
            or self.dynamic_relocation_rows_complete is not True
            or self.object_lazy_capability_classified is not True
            or self.runtime_state_bound is not False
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
            _fail("control-relocation provenance or authority flags are stale")
        objects, relocations = _components(self._source)
        if not _same_exact_rows(self.objects, objects) or not _same_exact_rows(
            self.relocations, relocations
        ):
            _fail("control-relocation evidence differs from held-byte rebuild")
        counts = (
            len(relocations),
            sum(item.kind == _R_X86_64_JUMP_SLOT for item in relocations),
            sum(item.kind == _R_X86_64_IRELATIVE for item in relocations),
            sum(item.kind == _R_X86_64_GLOB_DAT for item in relocations),
            sum(
                item.kind == _R_X86_64_JUMP_SLOT
                and item.disposition.startswith("object_lazy_")
                for item in relocations
            ),
            sum(item.defined_ifunc_count for item in objects),
        )
        observed_counts = (
            self.relocation_count,
            self.jump_slot_count,
            self.irelative_count,
            self.glob_dat_count,
            self.object_lazy_capable_jump_slot_count,
            self.defined_ifunc_count,
        )
        if any(type(value) is not int for value in observed_counts) or (
            counts != observed_counts
        ):
            _fail("control-relocation aggregate counts are stale")
        return _canonical_bytes(
            {
                "backend": self.backend,
                "complete_decoder_graph": self.complete_decoder_graph,
                "dynamic_relocation_rows_complete": (
                    self.dynamic_relocation_rows_complete
                ),
                "d8i1_sha256": self.d8i1_sha256,
                "defined_ifunc_count": self.defined_ifunc_count,
                "glob_dat_count": self.glob_dat_count,
                "got_runtime_state_bound": self.got_runtime_state_bound,
                "global_relocations_complete": self.global_relocations_complete,
                "ifunc_results_bound": self.ifunc_results_bound,
                "irelative_count": self.irelative_count,
                "jump_slot_count": self.jump_slot_count,
                "object_lazy_capability_classified": (
                    self.object_lazy_capability_classified
                ),
                "object_lazy_capable_jump_slot_count": (
                    self.object_lazy_capable_jump_slot_count
                ),
                "live_collector_provenance_bound": (
                    self.live_collector_provenance_bound
                ),
                "non_authoritative": self.non_authoritative,
                "object_closure_sha256": self.object_closure_sha256,
                "objects": [item.canonical_payload() for item in self.objects],
                "relocation_count": self.relocation_count,
                "relocations": [
                    item.canonical_payload() for item in self.relocations
                ],
                "rollout_authority": self.rollout_authority,
                "runtime_history_bound": self.runtime_history_bound,
                "runtime_state_bound": self.runtime_state_bound,
                "schema_version": self.schema_version,
                "verifier_authority": self.verifier_authority,
            }
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "ControlRelocationDispositionManifest cannot be serialized as authority"
        )


def inventory_control_relocations(
    source: StartupRelocationManifest,
) -> ControlRelocationDispositionManifest:
    """Inventory and classify all held relocation writers without live reads."""
    objects, relocations = _components(source)
    return ControlRelocationDispositionManifest(
        _TOKEN,
        source=source,
        objects=objects,
        relocations=relocations,
    )


def _inventory_reserved_pltgot_words_from_validated_source(
    source: ControlRelocationDispositionManifest,
) -> tuple[HeldReservedPltgotWord, ...]:
    if type(source) is not ControlRelocationDispositionManifest:
        raise TypeError(
            "source must be one exact ControlRelocationDispositionManifest"
        )
    startup = source._source._startup
    held = startup._held_elf_bytes
    object_manifest = startup._object_manifest
    if (
        type(held) is not tuple
        or len(held) != len(object_manifest.objects)
        or len(source.objects) != len(held)
    ):
        _fail("reserved PLTGOT held-object cardinality is stale")

    relocations_by_object: dict[int, list[HeldRelocationDisposition]] = {}
    for row in source.relocations:
        relocations_by_object.setdefault(row.object_index, []).append(row)

    budget = _AggregateBudget()
    rows: list[HeldReservedPltgotWord] = []
    byte_count = RESERVED_PLTGOT_WORDS_PER_OBJECT * 8
    for object_index, (raw, expected) in enumerate(
        zip(held, object_manifest.objects, strict=True)
    ):
        view = _ElfView(object_index, raw, expected, budget)
        addresses = view.tags.get(_DT_PLTGOT, ())
        if not addresses:
            continue
        if len(addresses) != 1 or addresses[0] == 0:
            _fail("DT_PLTGOT is missing or ambiguous")
        destination = addresses[0]
        end = _checked_end(destination, byte_count, "reserved PLTGOT span")
        writable = [
            load
            for load in view.loads
            if load.flags & _PF_W
            and load.address <= destination
            and end <= load.address + load.memory_size
        ]
        if len(writable) != 1:
            _fail("reserved PLTGOT span is not in one writable PT_LOAD")
        offset = view._span_offset(
            destination, byte_count, "reserved PLTGOT held span"
        )
        for relocation in relocations_by_object.get(object_index, ()):
            relocation_end = relocation.destination + relocation.width
            if destination < relocation_end and relocation.destination < end:
                _fail("reserved PLTGOT span overlaps a relocation writer")
        for slot_index in range(RESERVED_PLTGOT_WORDS_PER_OBJECT):
            word = raw[offset + slot_index * 8:offset + (slot_index + 1) * 8]
            if len(word) != 8:
                _fail("reserved PLTGOT held word is truncated")
            rows.append(
                HeldReservedPltgotWord(
                    object_index=object_index,
                    slot_index=slot_index,
                    destination=destination + slot_index * 8,
                    width=8,
                    held_value=int.from_bytes(word, "little"),
                    held_value_sha256=hashlib.sha256(word).hexdigest(),
                )
            )
    canonical = tuple(sorted(rows))
    if len(canonical) > len(held) * RESERVED_PLTGOT_WORDS_PER_OBJECT:
        _fail("reserved PLTGOT inventory exceeds object capacity")
    if len({(row.object_index, row.destination) for row in canonical}) != len(
        canonical
    ):
        _fail("reserved PLTGOT inventory contains duplicate destinations")
    return canonical


def inventory_reserved_pltgot_words(
    source: ControlRelocationDispositionManifest,
) -> tuple[HeldReservedPltgotWord, ...]:
    """Inventory the three ABI-reserved PLTGOT words for each owning object.

    The result is held-byte topology only. It performs no process read and
    deliberately does not alter the published I3A manifest or its digest.
    """

    if type(source) is not ControlRelocationDispositionManifest:
        raise TypeError(
            "source must be one exact ControlRelocationDispositionManifest"
        )
    source.canonical_bytes()
    return _inventory_reserved_pltgot_words_from_validated_source(source)
