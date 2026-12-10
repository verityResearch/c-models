"""Pure held-byte extraction of lifecycle-legitimate ELF startup roots.

The extractor accepts one already-built :class:`ObjectClosureManifest` and the
exact ELF bytes for every object in its canonical order.  It opens no path,
executes no code, guesses no symbol, and grants no verifier or rollout
authority.  The resulting manifest binds the immutable image, closure, object
bytes, startup-control dynamic table, every relevant dynamic tag, and every
array slot (including zero-valued slots).

Only loader lifecycle roots are emitted: the ET_EXEC entry point and its
DT_INIT/PREINIT_ARRAY/INIT_ARRAY targets, the interpreter entry point, and
dependency DT_INIT/INIT_ARRAY targets.  Every emitted nonzero target must lie
inside an exact file-backed executable PT_LOAD range from the closure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import struct
from typing import NoReturn

from .forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ExecutableLoadSegment,
    ObjectClosureManifest,
    parse_elf_object,
)


SCHEMA_VERSION = 1
BACKEND = "pure-held-elf64-startup-roots-x86_64-v1"

MAX_ELF_BYTES = 64 * 1024 * 1024
MAX_TOTAL_ELF_BYTES = 256 * 1024 * 1024
MAX_OBJECTS = 64
MAX_PROGRAM_HEADERS = 256
MAX_DYNAMIC_ENTRIES = 4_096
MAX_ARRAY_SLOTS_PER_OBJECT = 4_096
MAX_TOTAL_ARRAY_SLOTS = 65_536
MAX_ROOTS = 65_536
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")

_PT_LOAD = 1
_PT_DYNAMIC = 2
_ELF_HEADER_SIZE = 64
_ELF_PROGRAM_HEADER_SIZE = 56
_ELF_ENTRY_WORD_OFFSET = 24

_DT_NULL = 0
_DT_INIT = 12
_DT_INIT_ARRAY = 25
_DT_INIT_ARRAYSZ = 27
_DT_PREINIT_ARRAY = 32
_DT_PREINIT_ARRAYSZ = 33
_STARTUP_TAGS = {
    _DT_INIT: "dt_init",
    _DT_INIT_ARRAY: "dt_init_array",
    _DT_INIT_ARRAYSZ: "dt_init_arraysz",
    _DT_PREINIT_ARRAY: "dt_preinit_array",
    _DT_PREINIT_ARRAYSZ: "dt_preinit_arraysz",
}
_SOURCE_KINDS = frozenset(
    {"elf_entry", "dt_init", "preinit_array_slot", "init_array_slot"}
)
_ROLES = frozenset({"root", "interpreter", "dependency"})
_ELF_TYPE_NAMES = {ET_EXEC: "ET_EXEC", ET_DYN: "ET_DYN"}
_TOKEN = object()


class StartupRootError(ValueError):
    """Held ELF bytes cannot support an exact startup-root manifest."""


def _fail(message: str) -> NoReturn:
    raise StartupRootError(message)


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        raise ValueError(f"{label} must be {'positive ' if positive else ''}uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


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


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_bytes(payload: object) -> bytes:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > MAX_MANIFEST_BYTES:
        _fail("startup-root manifest exceeds hard byte capacity")
    return encoded


@dataclass(frozen=True, order=True, slots=True)
class SourceWord:
    """One exact little-endian uint64 word in one held ELF object."""

    file_offset: int
    value: int
    raw_sha256: str

    def __post_init__(self) -> None:
        _uint64(self.file_offset, "source word file offset")
        _uint64(self.value, "source word value")
        _digest(self.raw_sha256, "source word digest")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [self.file_offset, self.value, self.raw_sha256]


@dataclass(frozen=True, order=True, slots=True)
class StartupDynamicTag:
    """One unique startup-control tag and its exact tag/value words."""

    tag: int
    name: str
    tag_word: SourceWord
    value_word: SourceWord

    def __post_init__(self) -> None:
        if type(self.tag) is not int or _STARTUP_TAGS.get(self.tag) != self.name:
            raise ValueError("startup dynamic tag identity is unsupported")
        if type(self.tag_word) is not SourceWord or type(self.value_word) is not SourceWord:
            raise ValueError("startup dynamic tag words have the wrong exact type")
        if self.tag_word.value != self.tag:
            raise ValueError("startup dynamic tag word does not bind its tag")
        if self.value_word.file_offset != self.tag_word.file_offset + 8:
            raise ValueError("startup dynamic tag words are not adjacent")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.tag,
            self.name,
            self.tag_word.canonical_payload(),
            self.value_word.canonical_payload(),
        ]


@dataclass(frozen=True, order=True, slots=True)
class StartupArraySlot:
    """One exact PREINIT_ARRAY or INIT_ARRAY word, including zero."""

    array_kind: str
    ordinal: int
    source_word: SourceWord

    def __post_init__(self) -> None:
        if self.array_kind not in {"preinit_array", "init_array"}:
            raise ValueError("startup array kind is unsupported")
        if type(self.ordinal) is not int or not 0 <= self.ordinal < MAX_ARRAY_SLOTS_PER_OBJECT:
            raise ValueError("startup array ordinal exceeds hard capacity")
        if type(self.source_word) is not SourceWord:
            raise ValueError("startup array source has the wrong exact type")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [self.array_kind, self.ordinal, self.source_word.canonical_payload()]


@dataclass(frozen=True, order=True, slots=True)
class LifecycleRoot:
    """One lifecycle-permitted target bound to its exact source word."""

    object_index: int
    source_kind: str
    source_ordinal: int
    target_virtual_address: int
    source_file_offset: int
    source_word_sha256: str

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < MAX_OBJECTS:
            raise ValueError("startup root object index exceeds hard capacity")
        if self.source_kind not in _SOURCE_KINDS:
            raise ValueError("startup root source kind is unsupported")
        if type(self.source_ordinal) is not int or not 0 <= self.source_ordinal < MAX_ARRAY_SLOTS_PER_OBJECT:
            raise ValueError("startup root source ordinal exceeds hard capacity")
        _uint64(self.target_virtual_address, "startup root target", positive=True)
        _uint64(self.source_file_offset, "startup root source offset")
        _digest(self.source_word_sha256, "startup root source word digest")
        if self.source_kind in {"elf_entry", "dt_init"} and self.source_ordinal != 0:
            raise ValueError("singleton startup root must use ordinal zero")

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.object_index,
            self.source_kind,
            self.source_ordinal,
            self.target_virtual_address,
            self.source_file_offset,
            self.source_word_sha256,
        ]


@dataclass(frozen=True, order=True, slots=True)
class ObjectStartupControl:
    """Exact startup-control bytes and parsed words for one closure object."""

    object_index: int
    canonical_path: str
    role: str
    elf_type: str
    elf_sha256: str
    elf_size: int
    program_header_table_file_offset: int
    program_header_table_size: int
    program_header_table_sha256: str
    dynamic_table_file_offset: int
    dynamic_table_size: int
    dynamic_table_sha256: str
    entry_word: SourceWord
    startup_tags: tuple[StartupDynamicTag, ...]
    preinit_array_slots: tuple[StartupArraySlot, ...]
    init_array_slots: tuple[StartupArraySlot, ...]

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < MAX_OBJECTS:
            raise ValueError("startup control object index exceeds hard capacity")
        if (
            type(self.canonical_path) is not str
            or not self.canonical_path.startswith("/")
            or any(character in self.canonical_path for character in "\0\r\n")
        ):
            raise ValueError("startup control object path is malformed")
        if self.role not in _ROLES:
            raise ValueError("startup control object role is unsupported")
        if self.elf_type not in {"ET_EXEC", "ET_DYN"}:
            raise ValueError("startup control ELF type is unsupported")
        _digest(self.elf_sha256, "startup control object digest")
        _uint64(self.elf_size, "startup control object size", positive=True)
        _uint64(self.program_header_table_file_offset, "program-header table offset")
        _uint64(self.program_header_table_size, "program-header table size", positive=True)
        _digest(self.program_header_table_sha256, "program-header table digest")
        _uint64(self.dynamic_table_file_offset, "dynamic table offset")
        _uint64(self.dynamic_table_size, "dynamic table size", positive=True)
        _digest(self.dynamic_table_sha256, "dynamic table digest")
        if type(self.entry_word) is not SourceWord:
            raise ValueError("ELF entry word has the wrong exact type")
        if self.entry_word.file_offset != _ELF_ENTRY_WORD_OFFSET:
            raise ValueError("ELF entry word offset is not canonical")
        if (
            type(self.startup_tags) is not tuple
            or len(self.startup_tags) > len(_STARTUP_TAGS)
            or any(type(item) is not StartupDynamicTag for item in self.startup_tags)
            or self.startup_tags != tuple(sorted(self.startup_tags))
            or len({item.tag for item in self.startup_tags}) != len(self.startup_tags)
        ):
            raise ValueError("startup dynamic tags are not canonical and unique")
        for slots, kind in (
            (self.preinit_array_slots, "preinit_array"),
            (self.init_array_slots, "init_array"),
        ):
            if (
                type(slots) is not tuple
                or len(slots) > MAX_ARRAY_SLOTS_PER_OBJECT
                or any(type(item) is not StartupArraySlot for item in slots)
                or any(item.array_kind != kind for item in slots)
                or tuple(item.ordinal for item in slots) != tuple(range(len(slots)))
            ):
                raise ValueError("startup array slots are not canonical and bounded")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "canonical_path": self.canonical_path,
            "dynamic_table_file_offset": self.dynamic_table_file_offset,
            "dynamic_table_sha256": self.dynamic_table_sha256,
            "dynamic_table_size": self.dynamic_table_size,
            "elf_sha256": self.elf_sha256,
            "elf_size": self.elf_size,
            "elf_type": self.elf_type,
            "entry_word": self.entry_word.canonical_payload(),
            "init_array_slots": [item.canonical_payload() for item in self.init_array_slots],
            "object_index": self.object_index,
            "preinit_array_slots": [
                item.canonical_payload() for item in self.preinit_array_slots
            ],
            "program_header_table_file_offset": self.program_header_table_file_offset,
            "program_header_table_sha256": self.program_header_table_sha256,
            "program_header_table_size": self.program_header_table_size,
            "role": self.role,
            "startup_tags": [item.canonical_payload() for item in self.startup_tags],
        }

    def digest(self) -> str:
        return _sha256(_canonical_bytes(self.canonical_payload()))


@dataclass(frozen=True, slots=True, init=False)
class StartupRootManifest:
    """Minted, non-authoritative held-byte startup-root evidence."""

    image_sha256: str
    object_closure_sha256: str
    objects: tuple[ObjectStartupControl, ...]
    roots: tuple[LifecycleRoot, ...]
    schema_version: int
    backend: str
    immutable_image_bound: bool
    object_closure_bound: bool
    held_object_bytes_bound: bool
    lifecycle_roles_enforced: bool
    snapshot_only: bool
    relocations_applied: bool
    startup_roots_complete: bool
    runtime_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    _object_manifest: ObjectClosureManifest = field(repr=False, compare=False)
    _held_elf_bytes: tuple[bytes, ...] = field(repr=False, compare=False)
    _minted_image_sha256: str = field(repr=False, compare=False)
    _minted_object_closure_sha256: str = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        object_manifest: ObjectClosureManifest,
        held_elf_bytes: tuple[bytes, ...],
        objects: tuple[ObjectStartupControl, ...],
        roots: tuple[LifecycleRoot, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("startup-root manifest is extractor-minted")
        values = {
            "image_sha256": object_manifest.image_sha256,
            "object_closure_sha256": object_manifest.digest(),
            "objects": objects,
            "roots": roots,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "immutable_image_bound": True,
            "object_closure_bound": True,
            "held_object_bytes_bound": True,
            "lifecycle_roles_enforced": True,
            "snapshot_only": True,
            "relocations_applied": False,
            "startup_roots_complete": False,
            "runtime_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "_object_manifest": object_manifest,
            "_held_elf_bytes": held_elf_bytes,
            "_minted_image_sha256": object_manifest.image_sha256,
            "_minted_object_closure_sha256": object_manifest.digest(),
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.canonical_bytes()

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self._object_manifest) is not ObjectClosureManifest
            or type(self._held_elf_bytes) is not tuple
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or type(self.image_sha256) is not str
            or _IMAGE_RE.fullmatch(self.image_sha256) is None
            or self.image_sha256 != self._minted_image_sha256
            or self.image_sha256 != self._object_manifest.image_sha256
            or self.object_closure_sha256
            != self._minted_object_closure_sha256
            or self.object_closure_sha256 != self._object_manifest.digest()
            or (
                self.immutable_image_bound,
                self.object_closure_bound,
                self.held_object_bytes_bound,
                self.lifecycle_roles_enforced,
                self.snapshot_only,
                self.relocations_applied,
                self.startup_roots_complete,
                self.runtime_history_bound,
                self.verifier_authority,
                self.rollout_authority,
                self.non_authoritative,
            )
            != (
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                True,
            )
        ):
            _fail("startup-root manifest provenance, identity, or authority flags are stale")
        if (
            type(self.objects) is not tuple
            or len(self.objects) != len(self._object_manifest.objects)
            or any(type(item) is not ObjectStartupControl for item in self.objects)
            or tuple(item.object_index for item in self.objects)
            != tuple(range(len(self.objects)))
            or type(self.roots) is not tuple
            or len(self.roots) > MAX_ROOTS
            or any(type(item) is not LifecycleRoot for item in self.roots)
            or self.roots != tuple(sorted(self.roots))
            or len(set(self.roots)) != len(self.roots)
        ):
            _fail("startup-root manifest objects or roots are not canonical")
        if len(self._held_elf_bytes) != len(self.objects):
            _fail("startup-root held-object count is stale")
        for index, (control, expected, raw) in enumerate(
            zip(self.objects, self._object_manifest.objects, self._held_elf_bytes)
        ):
            if (
                type(raw) is not bytes
                or control.object_index != index
                or control.canonical_path != expected.canonical_path
                or control.role != expected.role
                or control.elf_type != _ELF_TYPE_NAMES[expected.elf_type]
                or control.elf_sha256 != expected.sha256
                or control.elf_size != expected.size
                or len(raw) != expected.size
                or _sha256(raw) != expected.sha256
            ):
                _fail("startup-root held-object binding is stale")
            control.__post_init__()
        if sum(
            len(item.preinit_array_slots) + len(item.init_array_slots)
            for item in self.objects
        ) > MAX_TOTAL_ARRAY_SLOTS:
            _fail("startup-root array-slot total exceeds hard capacity")
        rebuilt_objects, rebuilt_roots = _extract_components(
            self._object_manifest,
            self._held_elf_bytes,
        )
        if self.objects != rebuilt_objects or self.roots != rebuilt_roots:
            _fail("startup-root evidence differs from exact held-byte rebuild")
        return _canonical_bytes(
            {
                "backend": self.backend,
                "held_object_bytes_bound": self.held_object_bytes_bound,
                "image_sha256": self.image_sha256,
                "immutable_image_bound": self.immutable_image_bound,
                "lifecycle_roles_enforced": self.lifecycle_roles_enforced,
                "non_authoritative": self.non_authoritative,
                "object_closure_bound": self.object_closure_bound,
                "object_closure_sha256": self.object_closure_sha256,
                "objects": [item.canonical_payload() for item in self.objects],
                "rollout_authority": self.rollout_authority,
                "roots": [item.canonical_payload() for item in self.roots],
                "relocations_applied": self.relocations_applied,
                "runtime_history_bound": self.runtime_history_bound,
                "schema_version": self.schema_version,
                "snapshot_only": self.snapshot_only,
                "startup_roots_complete": self.startup_roots_complete,
                "verifier_authority": self.verifier_authority,
            }
        )

    def digest(self) -> str:
        return _sha256(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class _ProgramHeader:
    kind: int
    flags: int
    offset: int
    virtual_address: int
    file_size: int
    memory_size: int
    alignment: int


def _word(raw: bytes, offset: int, label: str) -> SourceWord:
    end = _checked_end(offset, 8, label)
    if end > len(raw):
        _fail(f"{label} exceeds held ELF bytes")
    encoded = raw[offset:end]
    return SourceWord(offset, struct.unpack("<Q", encoded)[0], _sha256(encoded))


def _parse_headers(raw: bytes) -> tuple[int, int, tuple[_ProgramHeader, ...]]:
    if type(raw) is not bytes or not 64 <= len(raw) <= MAX_ELF_BYTES:
        _fail("held ELF byte length is outside hard capacity")
    if raw[:7] != b"\x7fELF\x02\x01\x01":
        _fail("held object is not ELF64 little-endian version 1")
    program_offset = struct.unpack_from("<Q", raw, 32)[0]
    header_size, entry_size, entry_count = struct.unpack_from("<HHH", raw, 52)
    table_size = entry_size * entry_count
    table_end = _checked_end(program_offset, table_size, "program-header table")
    if (
        header_size != _ELF_HEADER_SIZE
        or entry_size != _ELF_PROGRAM_HEADER_SIZE
        or not 1 <= entry_count <= MAX_PROGRAM_HEADERS
        or program_offset < header_size
        or table_end > len(raw)
    ):
        _fail("held ELF program-header table is malformed or unbounded")
    headers: list[_ProgramHeader] = []
    for index in range(entry_count):
        fields = struct.unpack_from(
            "<IIQQQQQQ", raw, program_offset + index * entry_size
        )
        kind, flags, offset, address, _physical, file_size, memory_size, align = fields
        if _checked_end(offset, file_size, "program-header file span") > len(raw):
            _fail("program header exceeds held ELF bytes")
        headers.append(
            _ProgramHeader(kind, flags, offset, address, file_size, memory_size, align)
        )
    return program_offset, table_size, tuple(headers)


def _file_offset_for_virtual_span(
    headers: tuple[_ProgramHeader, ...],
    virtual_address: int,
    size: int,
    label: str,
) -> int:
    end = _checked_end(virtual_address, size, label)
    candidates = [
        item
        for item in headers
        if item.kind == _PT_LOAD
        and item.virtual_address <= virtual_address
        and end <= item.virtual_address + item.file_size
    ]
    if len(candidates) != 1:
        _fail(f"{label} is not in one exact file-backed PT_LOAD")
    item = candidates[0]
    return item.offset + virtual_address - item.virtual_address


def _target_is_file_backed_executable(
    target: int, segments: tuple[ExecutableLoadSegment, ...]
) -> bool:
    return any(
        item.virtual_address <= target < item.virtual_address + item.file_size
        for item in segments
    )


def _dynamic_tags(
    raw: bytes, dynamic: _ProgramHeader
) -> tuple[tuple[StartupDynamicTag, ...], dict[int, StartupDynamicTag]]:
    if dynamic.file_size <= 0 or dynamic.file_size % 16:
        _fail("PT_DYNAMIC size is malformed")
    count = dynamic.file_size // 16
    if not 1 <= count <= MAX_DYNAMIC_ENTRIES:
        _fail("PT_DYNAMIC exceeds hard entry capacity")
    tags: list[StartupDynamicTag] = []
    by_tag: dict[int, StartupDynamicTag] = {}
    terminated = False
    for index in range(count):
        offset = dynamic.offset + index * 16
        tag, value = struct.unpack_from("<qQ", raw, offset)
        if terminated:
            if tag != 0 or value != 0:
                _fail("PT_DYNAMIC has data after DT_NULL")
            continue
        if tag == _DT_NULL:
            if value != 0:
                _fail("DT_NULL has a nonzero value")
            terminated = True
            continue
        if tag not in _STARTUP_TAGS:
            continue
        if tag in by_tag:
            _fail(f"{_STARTUP_TAGS[tag]} dynamic tag is duplicate or ambiguous")
        tag_word = _word(raw, offset, "dynamic tag word")
        value_word = _word(raw, offset + 8, "dynamic value word")
        record = StartupDynamicTag(tag, _STARTUP_TAGS[tag], tag_word, value_word)
        by_tag[tag] = record
        tags.append(record)
    if not terminated:
        _fail("PT_DYNAMIC lacks DT_NULL")
    result = tuple(sorted(tags))
    return result, by_tag


def _array_slots(
    raw: bytes,
    headers: tuple[_ProgramHeader, ...],
    tags: dict[int, StartupDynamicTag],
    *,
    address_tag: int,
    size_tag: int,
    kind: str,
) -> tuple[StartupArraySlot, ...]:
    address_record = tags.get(address_tag)
    size_record = tags.get(size_tag)
    if (address_record is None) != (size_record is None):
        _fail(f"{kind} address/size tags are incomplete or ambiguous")
    if address_record is None or size_record is None:
        return ()
    size = size_record.value_word.value
    if size % 8 or size // 8 > MAX_ARRAY_SLOTS_PER_OBJECT:
        _fail(f"{kind} size is misaligned or exceeds hard capacity")
    if size == 0:
        return ()
    offset = _file_offset_for_virtual_span(
        headers,
        address_record.value_word.value,
        size,
        kind,
    )
    return tuple(
        StartupArraySlot(kind, ordinal, _word(raw, offset + ordinal * 8, kind))
        for ordinal in range(size // 8)
    )


def _root(
    *,
    object_index: int,
    source_kind: str,
    source_ordinal: int,
    word: SourceWord,
    executable_segments: tuple[ExecutableLoadSegment, ...],
) -> LifecycleRoot | None:
    if word.value == 0:
        return None
    if not _target_is_file_backed_executable(word.value, executable_segments):
        _fail("startup root target is outside exact file-backed executable segments")
    return LifecycleRoot(
        object_index,
        source_kind,
        source_ordinal,
        word.value,
        word.file_offset,
        word.raw_sha256,
    )


def _extract_components(
    object_manifest: ObjectClosureManifest,
    held_elf_bytes: tuple[bytes, ...],
) -> tuple[tuple[ObjectStartupControl, ...], tuple[LifecycleRoot, ...]]:
    if type(object_manifest) is not ObjectClosureManifest:
        raise TypeError("object_manifest must be ObjectClosureManifest")
    try:
        # ObjectClosureManifest is frozen but, like every Python dataclass, can
        # be bypass-mutated through object.__setattr__.  Revalidate both the
        # aggregate and every nested record before role policy or held-byte
        # extraction can rely on them.  Its canonical serializer alone is not
        # a state seal because it does not call nested __post_init__ methods.
        object_manifest.__post_init__()
        for item in object_manifest.objects:
            item.__post_init__()
            for segment in item.executable_segments:
                segment.__post_init__()
        for edge in object_manifest.edges:
            edge.__post_init__()
    except (AttributeError, TypeError, ValueError) as exc:
        raise StartupRootError(
            "object closure manifest failed exact state revalidation"
        ) from exc
    if (
        type(held_elf_bytes) is not tuple
        or len(held_elf_bytes) != len(object_manifest.objects)
        or not 2 <= len(held_elf_bytes) <= MAX_OBJECTS
        or any(type(item) is not bytes for item in held_elf_bytes)
    ):
        raise TypeError("held_elf_bytes must be one exact bytes tuple per closure object")
    if sum(len(item) for item in held_elf_bytes) > MAX_TOTAL_ELF_BYTES:
        _fail("held ELF bytes exceed total hard capacity")

    controls: list[ObjectStartupControl] = []
    roots: list[LifecycleRoot] = []
    total_slots = 0
    for object_index, (expected, raw) in enumerate(
        zip(object_manifest.objects, held_elf_bytes)
    ):
        if len(raw) != expected.size or _sha256(raw) != expected.sha256:
            _fail("held ELF bytes do not bind the closure object identity")
        parsed = parse_elf_object(raw, root=expected.role == "root")
        if (
            parsed.elf_type != expected.elf_type
            or parsed.sha256 != expected.sha256
            or parsed.size != expected.size
            or parsed.soname != expected.soname
            or parsed.needed != expected.needed
            or parsed.executable_segments != expected.executable_segments
        ):
            _fail("held ELF metadata differs from the closure object")
        if (
            (expected.role == "root" and expected.elf_type != ET_EXEC)
            or (expected.role != "root" and expected.elf_type != ET_DYN)
        ):
            _fail("closure role and ELF type do not support startup extraction")

        program_offset, program_size, headers = _parse_headers(raw)
        dynamics = tuple(item for item in headers if item.kind == _PT_DYNAMIC)
        if len(dynamics) != 1:
            _fail("held ELF must have exactly one unambiguous PT_DYNAMIC")
        dynamic = dynamics[0]
        startup_tags, tags_by_id = _dynamic_tags(raw, dynamic)
        if expected.role != "root" and (
            _DT_PREINIT_ARRAY in tags_by_id or _DT_PREINIT_ARRAYSZ in tags_by_id
        ):
            _fail("DT_PREINIT_ARRAY is only valid for the root executable")
        preinit_slots = _array_slots(
            raw,
            headers,
            tags_by_id,
            address_tag=_DT_PREINIT_ARRAY,
            size_tag=_DT_PREINIT_ARRAYSZ,
            kind="preinit_array",
        )
        init_slots = _array_slots(
            raw,
            headers,
            tags_by_id,
            address_tag=_DT_INIT_ARRAY,
            size_tag=_DT_INIT_ARRAYSZ,
            kind="init_array",
        )
        total_slots += len(preinit_slots) + len(init_slots)
        if total_slots > MAX_TOTAL_ARRAY_SLOTS:
            _fail("startup array-slot total exceeds hard capacity")

        entry_word = _word(raw, _ELF_ENTRY_WORD_OFFSET, "ELF entry word")
        control = ObjectStartupControl(
            object_index=object_index,
            canonical_path=expected.canonical_path,
            role=expected.role,
            elf_type=_ELF_TYPE_NAMES[expected.elf_type],
            elf_sha256=expected.sha256,
            elf_size=expected.size,
            program_header_table_file_offset=program_offset,
            program_header_table_size=program_size,
            program_header_table_sha256=_sha256(
                raw[program_offset : program_offset + program_size]
            ),
            dynamic_table_file_offset=dynamic.offset,
            dynamic_table_size=dynamic.file_size,
            dynamic_table_sha256=_sha256(
                raw[dynamic.offset : dynamic.offset + dynamic.file_size]
            ),
            entry_word=entry_word,
            startup_tags=startup_tags,
            preinit_array_slots=preinit_slots,
            init_array_slots=init_slots,
        )
        controls.append(control)

        # Role policy is deliberately explicit.  Metadata for disallowed roles
        # remains bound above but never becomes an invented graph root.
        if expected.role in {"root", "interpreter"}:
            emitted = _root(
                object_index=object_index,
                source_kind="elf_entry",
                source_ordinal=0,
                word=entry_word,
                executable_segments=expected.executable_segments,
            )
            if emitted is None:
                _fail("root or interpreter ELF entry point is zero")
            roots.append(emitted)
        if expected.role in {"root", "dependency"}:
            init_tag = tags_by_id.get(_DT_INIT)
            if init_tag is not None:
                emitted = _root(
                    object_index=object_index,
                    source_kind="dt_init",
                    source_ordinal=0,
                    word=init_tag.value_word,
                    executable_segments=expected.executable_segments,
                )
                if emitted is not None:
                    roots.append(emitted)
        if expected.role == "root":
            for slot in preinit_slots:
                emitted = _root(
                    object_index=object_index,
                    source_kind="preinit_array_slot",
                    source_ordinal=slot.ordinal,
                    word=slot.source_word,
                    executable_segments=expected.executable_segments,
                )
                if emitted is not None:
                    roots.append(emitted)
        if expected.role in {"root", "dependency"}:
            for slot in init_slots:
                emitted = _root(
                    object_index=object_index,
                    source_kind="init_array_slot",
                    source_ordinal=slot.ordinal,
                    word=slot.source_word,
                    executable_segments=expected.executable_segments,
                )
                if emitted is not None:
                    roots.append(emitted)

    canonical_roots = tuple(sorted(roots))
    if len(canonical_roots) > MAX_ROOTS or len(set(canonical_roots)) != len(
        canonical_roots
    ):
        _fail("startup roots are duplicate or exceed hard capacity")
    return tuple(controls), canonical_roots


def extract_startup_roots(
    object_manifest: ObjectClosureManifest,
    held_elf_bytes: tuple[bytes, ...],
) -> StartupRootManifest:
    """Extract a canonical, lifecycle-only startup-root manifest.

    ``held_elf_bytes`` is positional by design: index ``i`` must be the exact
    bytes for ``object_manifest.objects[i]``.  Full size and SHA-256 checks make
    reordering, replacement, truncation, and mutation fail closed.  Every
    later serialization rebuilds these components from the retained exact
    bytes, making nested post-mint mutation detectable.
    """

    controls, roots = _extract_components(object_manifest, held_elf_bytes)
    return StartupRootManifest(
        _TOKEN,
        object_manifest=object_manifest,
        held_elf_bytes=held_elf_bytes,
        objects=controls,
        roots=roots,
    )
