"""Pure snapshot closure; no path opens, execution, or prior-history claims."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import posixpath
import re
import struct
from typing import Iterable, TypeVar
_T = TypeVar("_T")
SCHEMA_VERSION = 1
BACKEND = "pure-elf64-snapshot-object-closure-x86_64-v1"
ET_EXEC, ET_DYN = 2, 3
_MAX_ELF_BYTES = 64 * 1024 * 1024
_MAX_TOTAL_ELF_BYTES = 256 * 1024 * 1024
_MAX_PROGRAM_HEADERS = 256
_MAX_DYNAMIC_ENTRIES = 4_096
_MAX_DYNAMIC_STRING_BYTES = 1024 * 1024
_MAX_EXECUTABLE_SEGMENTS = 32
_MAX_OBJECTS = 64
_MAX_DEPENDENCIES_PER_OBJECT = 64
_MAX_EDGES = 256
_MAX_SYSTEM_DIRECTORIES = 16
_MAX_ENVIRONMENT_ENTRIES, _MAX_ENVIRONMENT_BYTES = 64, 64 * 1024
_MAX_PATH_BYTES = 4_096
_MAX_NAME_BYTES = 255
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_PAGE_SIZE = 4_096
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]{0,254}\Z")
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_PINNED_GLIBC_TUNABLES = "glibc.cpu.hwcaps=SHSTK"
_PINNED_LD_BIND_NOW = "1"
_PT_LOAD, _PT_DYNAMIC, _PT_INTERP, _PT_PHDR = 1, 2, 3, 6
_PF_X, _PF_W, _PF_R = 1, 2, 4
_DT_NULL, _DT_NEEDED, _DT_STRTAB, _DT_STRSZ = 0, 1, 5, 10
_DT_SONAME, _DT_RPATH, _DT_SYMBOLIC = 14, 15, 16
_DT_TEXTREL, _DT_RUNPATH, _DT_FLAGS = 22, 29, 30
_DT_POSFLAG_1, _DT_CONFIG = 0x6FFFFDFD, 0x6FFFFEFA
_DT_DEPAUDIT, _DT_AUDIT, _DT_FLAGS_1 = 0x6FFFFEFB, 0x6FFFFEFC, 0x6FFFFFFB
_DT_AUXILIARY, _DT_FILTER = 0x7FFFFFFD, 0x7FFFFFFF
_DF_ORIGIN, _DF_SYMBOLIC, _DF_TEXTREL = 0x1, 0x2, 0x4
_DF_1_ORIGIN, _DF_1_NODEFLIB, _DF_1_GLOBAUDIT = 0x80, 0x800, 0x01000000
_FORBIDDEN_TAGS = frozenset({
    _DT_RPATH, _DT_SYMBOLIC, _DT_RUNPATH, _DT_TEXTREL, _DT_POSFLAG_1,
    _DT_CONFIG, _DT_DEPAUDIT, _DT_AUDIT, _DT_AUXILIARY, _DT_FILTER,
})
class ObjectClosureError(ValueError): pass
def _checked_end(start: int, size: int, label: str) -> int:
    if (type(start) is not int or type(size) is not int or start < 0 or size < 0
            or start > _UINT64_MAX or size > _UINT64_MAX - start):
        raise ObjectClosureError(f"{label} overflows uint64")
    return start + size
def _page_bounds(start: int, size: int, label: str) -> tuple[int, int]:
    end = _checked_end(start, size, label)
    if end > _UINT64_MAX - (_PAGE_SIZE - 1):
        raise ObjectClosureError(f"{label} cannot be page rounded")
    return start & -_PAGE_SIZE, (end + _PAGE_SIZE - 1) & -_PAGE_SIZE
def _ascii(value: str, label: str, maximum: int) -> bytes:
    if not isinstance(value, str) or not value or any(c in value for c in "\0\r\n"):
        raise ValueError(f"{label} must be one nonempty line")
    try:
        encoded = value.encode("ascii", "strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be ASCII") from exc
    if len(encoded) > maximum:
        raise ValueError(f"{label} exceeds hard byte capacity")
    return encoded
def _canonical_path(value: str, label: str) -> None:
    _ascii(value, label, _MAX_PATH_BYTES)
    if (not value.startswith("/") or value.startswith("//") or value == "/"
            or posixpath.normpath(value) != value):
        raise ValueError(f"{label} must be one canonical absolute path")
def _safe_name(value: str, label: str) -> None:
    _ascii(value, label, _MAX_NAME_BYTES)
    if "/" in value or _NAME_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be one safe basename")
def _digest_bytes(payload: object) -> tuple[bytes, str]:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True).encode("ascii")
    return encoded, hashlib.sha256(encoded).hexdigest()
def _bounded_tuple(values: Iterable[_T], maximum: int, label: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)):
        raise ObjectClosureError(f"{label} must be a bounded iterable")
    try:
        result = tuple(islice(iter(values), maximum + 1))
    except TypeError as exc:
        raise ObjectClosureError(f"{label} must be a bounded iterable") from exc
    if len(result) > maximum:
        raise ObjectClosureError(f"{label} exceeds hard capacity")
    return result
@dataclass(frozen=True, order=True, slots=True)
class ExecutableLoadSegment:
    virtual_address: int
    memory_size: int
    file_offset: int
    file_size: int
    alignment: int
    def __post_init__(self) -> None:
        if (type(self.virtual_address) is not int or self.virtual_address < 0
                or type(self.memory_size) is not int or self.memory_size <= 0
                or type(self.file_offset) is not int or self.file_offset < 0
                or type(self.file_size) is not int or self.file_size <= 0
                or self.file_size > self.memory_size
                or type(self.alignment) is not int or self.alignment <= 0):
            raise ValueError("executable segment fields are malformed")
        _checked_end(self.virtual_address, self.memory_size, "segment memory span")
        _checked_end(self.file_offset, self.file_size, "segment file span")
        if self.alignment & (self.alignment - 1):
            raise ValueError("executable segment alignment is not a power of two")
        if self.virtual_address % self.alignment != self.file_offset % self.alignment:
            raise ValueError("executable segment alignment congruence is broken")
    @property
    def memory_end(self) -> int:
        return self.virtual_address + self.memory_size
    @property
    def file_end(self) -> int:
        return self.file_offset + self.file_size
@dataclass(frozen=True, slots=True)
class ParsedElfObject:
    elf_type: int
    sha256: str
    size: int
    interpreter: str | None
    soname: str | None
    needed: tuple[str, ...]
    executable_segments: tuple[ExecutableLoadSegment, ...]
@dataclass(frozen=True, slots=True)
class LoaderResolutionPolicy:
    image_sha256: str
    resolver_policy_sha256: str
    system_directories: tuple[str, ...]
    interpreter_request: str
    interpreter_canonical_path: str
    environment: tuple[tuple[str, str], ...] = ()
    cache_sha256: str = _EMPTY_SHA256
    cache_disabled: bool = True
    preload_absent: bool = True
    hwcaps_variants_absent: bool = True
    glibc_tunables: str | None = None
    bind_now: bool = False
    def __post_init__(self) -> None:
        if not isinstance(self.image_sha256, str) or _IMAGE_RE.fullmatch(self.image_sha256) is None:
            raise ValueError("image_sha256 must be one immutable image id")
        if (not isinstance(self.resolver_policy_sha256, str)
                or _SHA256_RE.fullmatch(self.resolver_policy_sha256) is None):
            raise ValueError("resolver_policy_sha256 must be lowercase SHA-256")
        if (type(self.system_directories) is not tuple or not self.system_directories
                or len(self.system_directories) > _MAX_SYSTEM_DIRECTORIES
                or len(set(self.system_directories)) != len(self.system_directories)):
            raise ValueError("system directories must be unique, ordered, and bounded")
        for path in self.system_directories:
            _canonical_path(path, "system directory")
        _canonical_path(self.interpreter_request, "policy interpreter request")
        _canonical_path(self.interpreter_canonical_path,
                        "policy canonical interpreter path")
        if posixpath.dirname(self.interpreter_canonical_path) not in self.system_directories:
            raise ValueError("policy interpreter is outside exact system directories")
        if (type(self.environment) is not tuple
                or len(self.environment) > _MAX_ENVIRONMENT_ENTRIES
                or any(type(item) is not tuple or len(item) != 2
                       for item in self.environment)):
            raise ValueError("loader environment must be canonical and bounded")
        names: set[str] = set()
        total = 0
        environment_glibc_tunables: str | None = None
        environment_bind_now = False
        if type(self.bind_now) is not bool:
            raise ValueError("bind_now must be an exact boolean policy pin")
        for entry in self.environment:
            name, value = entry
            if not isinstance(name, str) or _ENV_NAME_RE.fullmatch(name) is None:
                raise ValueError("loader environment name is malformed")
            if name in names:
                raise ValueError("loader environment contains duplicate state")
            if name.startswith("LD_"):
                if name != "LD_BIND_NOW":
                    raise ValueError(
                        "loader environment contains unpinned loader-affecting state"
                    )
                if value != _PINNED_LD_BIND_NOW:
                    raise ValueError("LD_BIND_NOW differs from exact pinned value")
                environment_bind_now = True
            if name == "GLIBC_TUNABLES":
                if value != _PINNED_GLIBC_TUNABLES:
                    raise ValueError("GLIBC_TUNABLES differs from exact pinned value")
                environment_glibc_tunables = value
            names.add(name)
            total += len(_ascii(value, "loader environment value", _MAX_ENVIRONMENT_BYTES))
        if total > _MAX_ENVIRONMENT_BYTES:
            raise ValueError("loader environment exceeds hard byte capacity")
        if self.environment != tuple(sorted(self.environment)):
            raise ValueError("loader environment must be sorted")
        if (self.glibc_tunables is not None
                and (type(self.glibc_tunables) is not str
                     or self.glibc_tunables != _PINNED_GLIBC_TUNABLES)):
            raise ValueError("glibc_tunables must be absent or the exact pinned value")
        if environment_glibc_tunables != self.glibc_tunables:
            raise ValueError("GLIBC_TUNABLES environment and explicit policy pin differ")
        if environment_bind_now is not self.bind_now:
            raise ValueError("LD_BIND_NOW environment and explicit policy pin differ")
        if self.cache_sha256 != _EMPTY_SHA256:
            raise ValueError("loader cache policy must bind one empty cache")
        flags = (self.cache_disabled, self.preload_absent,
                 self.hwcaps_variants_absent)
        if any(type(value) is not bool for value in flags) or not all(flags):
            raise ValueError("cache, preload, and hwcaps inventory must fail closed")
    @property
    def environment_sha256(self) -> str:
        return _digest_bytes([list(item) for item in self.environment])[1]
    def canonical_bytes(self) -> bytes:
        payload = {
            "cache_disabled": self.cache_disabled,
            "cache_sha256": self.cache_sha256,
            "environment": [list(item) for item in self.environment],
            "environment_sha256": self.environment_sha256,
            "hwcaps_variants_absent": self.hwcaps_variants_absent,
            "image_sha256": self.image_sha256,
            "interpreter_canonical_path": self.interpreter_canonical_path,
            "interpreter_request": self.interpreter_request,
            "preload_absent": self.preload_absent,
            "resolver_policy_sha256": self.resolver_policy_sha256,
            "system_directories": list(self.system_directories),
        }
        if self.glibc_tunables is not None:
            payload["glibc_tunables"] = self.glibc_tunables
        if self.bind_now:
            payload["bind_now"] = True
        return _digest_bytes(payload)[0]
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()
@dataclass(frozen=True, slots=True)
class ResolvedElfObject:
    canonical_path: str
    elf_bytes: bytes
    def __post_init__(self) -> None:
        _canonical_path(self.canonical_path, "resolved object path")
        if type(self.elf_bytes) is not bytes or not 64 <= len(self.elf_bytes) <= _MAX_ELF_BYTES:
            raise ValueError("resolved object bytes are outside hard capacity")
@dataclass(frozen=True, order=True, slots=True)
class DependencyResolution:
    requester_path: str
    needed_name: str
    resolved_path: str
    def __post_init__(self) -> None:
        _canonical_path(self.requester_path, "resolution requester path")
        _safe_name(self.needed_name, "resolution needed name")
        _canonical_path(self.resolved_path, "resolution object path")
@dataclass(frozen=True, slots=True)
class ClosureObject:
    canonical_path: str
    elf_type: int
    sha256: str
    size: int
    soname: str | None
    needed: tuple[str, ...]
    executable_segments: tuple[ExecutableLoadSegment, ...]
    role: str
    def __post_init__(self) -> None:
        _canonical_path(self.canonical_path, "closure object path")
        if self.elf_type not in {ET_EXEC, ET_DYN}:
            raise ValueError("closure object ELF type is unsupported")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise ValueError("closure object digest must be lowercase SHA-256")
        if type(self.size) is not int or not 64 <= self.size <= _MAX_ELF_BYTES:
            raise ValueError("closure object size is outside hard capacity")
        if self.soname is not None:
            _safe_name(self.soname, "closure object SONAME")
        if (type(self.needed) is not tuple or len(self.needed) > _MAX_DEPENDENCIES_PER_OBJECT
                or len(set(self.needed)) != len(self.needed)):
            raise ValueError("closure object dependencies are not unique and bounded")
        for name in self.needed:
            _safe_name(name, "closure object dependency")
        if (type(self.executable_segments) is not tuple or not self.executable_segments
                or len(self.executable_segments) > _MAX_EXECUTABLE_SEGMENTS
                or any(type(item) is not ExecutableLoadSegment for item in self.executable_segments)
                or self.executable_segments != tuple(sorted(self.executable_segments))):
            raise ValueError("closure object executable segments are not canonical")
        if self.role not in {"root", "interpreter", "dependency"}:
            raise ValueError("closure object role is unsupported")
@dataclass(frozen=True, order=True, slots=True)
class ClosureEdge:
    requester_index: int
    needed_ordinal: int
    needed_name: str
    resolved_index: int
    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in
               (self.requester_index, self.needed_ordinal, self.resolved_index)):
            raise ValueError("closure edge indices must be nonnegative integers")
        _safe_name(self.needed_name, "closure edge name")
@dataclass(frozen=True, slots=True)
class ObjectClosureManifest:
    image_sha256: str
    resolver_policy_sha256: str
    loader_policy_sha256: str
    environment_sha256: str
    cache_sha256: str
    cache_disabled: bool
    preload_absent: bool
    hwcaps_variants_absent: bool
    system_directories: tuple[str, ...]
    interpreter_request: str
    interpreter_index: int
    objects: tuple[ClosureObject, ...]
    edges: tuple[ClosureEdge, ...]
    schema_version: int = SCHEMA_VERSION
    backend: str = BACKEND
    snapshot_only: bool = True
    def __post_init__(self) -> None:
        if (type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION
                or type(self.backend) is not str or self.backend != BACKEND):
            raise ValueError("closure manifest schema/backend mismatch")
        if self.snapshot_only is not True:
            raise ValueError("closure manifest must remain snapshot-only")
        if (type(self.image_sha256) is not str
                or _IMAGE_RE.fullmatch(self.image_sha256) is None):
            raise ValueError("closure image id is malformed")
        for value in (self.resolver_policy_sha256, self.loader_policy_sha256,
                      self.environment_sha256, self.cache_sha256):
            if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
                raise ValueError("closure policy digest is malformed")
        flags = (self.cache_disabled, self.preload_absent,
                 self.hwcaps_variants_absent)
        if (self.cache_sha256 != _EMPTY_SHA256
                or any(type(value) is not bool for value in flags) or not all(flags)):
            raise ValueError("closure loader policy is not fail-closed")
        _canonical_path(self.interpreter_request, "interpreter request")
        if (type(self.system_directories) is not tuple or not self.system_directories
                or len(self.system_directories) > _MAX_SYSTEM_DIRECTORIES
                or any(type(path) is not str for path in self.system_directories)
                or len(set(self.system_directories)) != len(self.system_directories)):
            raise ValueError("closure system directories are malformed")
        for path in self.system_directories:
            _canonical_path(path, "closure system directory")
        if (type(self.objects) is not tuple or not 2 <= len(self.objects) <= _MAX_OBJECTS
                or any(type(item) is not ClosureObject for item in self.objects)
                or type(self.interpreter_index) is not int
                or self.interpreter_index != 1 or self.objects[0].role != "root"
                or self.objects[0].elf_type != ET_EXEC
                or self.objects[1].role != "interpreter"
                or self.objects[1].elf_type != ET_DYN
                or any(item.role != "dependency" for item in self.objects[2:])):
            raise ValueError("closure object ordering is invalid")
        if len({item.canonical_path for item in self.objects}) != len(self.objects):
            raise ValueError("closure object paths are not unique")
        basenames = {posixpath.basename(item.canonical_path) for item in self.objects}
        if len(basenames) != len(self.objects):
            raise ValueError("closure object basenames are not unique")
        sonames = [item.soname for item in self.objects if item.soname is not None]
        if len(set(sonames)) != len(sonames):
            raise ValueError("closure object SONAMEs are not unique")
        if self.objects[1].soname != posixpath.basename(self.interpreter_request):
            raise ValueError("interpreter SONAME does not bind PT_INTERP basename")
        if (type(self.edges) is not tuple or len(self.edges) > _MAX_EDGES
                or any(type(item) is not ClosureEdge for item in self.edges)
                or self.edges != tuple(sorted(self.edges))):
            raise ValueError("closure edges are not canonical and bounded")
        expected = {(requester, ordinal, name)
                    for requester, item in enumerate(self.objects)
                    for ordinal, name in enumerate(item.needed)}
        observed: set[tuple[int, int, str]] = set()
        adjacency = {index: [] for index in range(len(self.objects))}
        for edge in self.edges:
            key = (edge.requester_index, edge.needed_ordinal, edge.needed_name)
            if (edge.requester_index >= len(self.objects)
                    or edge.resolved_index >= len(self.objects) or key in observed
                    or self.objects[edge.resolved_index].soname != edge.needed_name):
                raise ValueError("closure edge is missing, duplicate, or mismatched")
            observed.add(key)
            adjacency[edge.requester_index].append(edge.resolved_index)
        if observed != expected:
            raise ValueError("closure edges do not exactly cover DT_NEEDED")
        reached = {0, self.interpreter_index}
        pending = [0, self.interpreter_index]
        while pending:
            for target in adjacency[pending.pop()]:
                if target not in reached:
                    reached.add(target)
                    pending.append(target)
        if reached != set(range(len(self.objects))):
            raise ValueError("closure contains an unreachable extra object")
        self.canonical_bytes()
    def canonical_bytes(self) -> bytes:
        payload = {
            "backend": self.backend,
            "cache_disabled": self.cache_disabled,
            "cache_sha256": self.cache_sha256,
            "edges": [[e.requester_index, e.needed_ordinal, e.needed_name, e.resolved_index] for e in self.edges],
            "environment_sha256": self.environment_sha256,
            "hwcaps_variants_absent": self.hwcaps_variants_absent,
            "image_sha256": self.image_sha256,
            "interpreter_index": self.interpreter_index,
            "interpreter_request": self.interpreter_request,
            "loader_policy_sha256": self.loader_policy_sha256,
            "objects": [{
                "canonical_path": item.canonical_path,
                "elf_type": item.elf_type,
                "executable_segments": [[s.virtual_address, s.memory_size, s.file_offset, s.file_size, s.alignment] for s in item.executable_segments],
                "needed": list(item.needed),
                "role": item.role,
                "sha256": item.sha256,
                "size": item.size,
                "soname": item.soname,
            } for item in self.objects],
            "preload_absent": self.preload_absent,
            "resolver_policy_sha256": self.resolver_policy_sha256,
            "schema_version": self.schema_version,
            "snapshot_only": self.snapshot_only,
            "system_directories": list(self.system_directories),
        }
        encoded = _digest_bytes(payload)[0]
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise ValueError("closure manifest exceeds hard byte capacity")
        return encoded
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()
@dataclass(frozen=True, slots=True)
class _ProgramHeader:
    kind: int
    flags: int
    offset: int
    virtual_address: int
    file_size: int
    memory_size: int
    alignment: int
def _dynamic_string(table: bytes, offset: int, label: str) -> str:
    if type(offset) is not int or not 0 <= offset < len(table):
        raise ObjectClosureError(f"{label} offset is outside DT_STRTAB")
    end = table.find(b"\0", offset)
    if end < 0:
        raise ObjectClosureError(f"{label} is not NUL terminated")
    raw = table[offset:end]
    if not 1 <= len(raw) <= _MAX_NAME_BYTES:
        raise ObjectClosureError(f"{label} length is outside hard capacity")
    try:
        value = raw.decode("ascii", "strict")
        _safe_name(value, label)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ObjectClosureError(f"{label} is not one safe ASCII basename") from exc
    return value
def parse_elf_object(elf_bytes: bytes, *, root: bool) -> ParsedElfObject:
    if type(root) is not bool:
        raise TypeError("root must be bool")
    if type(elf_bytes) is not bytes or not 64 <= len(elf_bytes) <= _MAX_ELF_BYTES:
        raise ObjectClosureError("ELF byte length is outside hard capacity")
    if elf_bytes[:4] != b"\x7fELF" or elf_bytes[4:7] != b"\x02\x01\x01":
        raise ObjectClosureError("ELF must be ELF64 little-endian version 1")
    elf_type, machine, version = struct.unpack_from("<HHI", elf_bytes, 16)
    if elf_type != (ET_EXEC if root else ET_DYN) or machine != 62 or version != 1:
        raise ObjectClosureError("ELF type/machine/version is outside the closure lane")
    program_offset = struct.unpack_from("<Q", elf_bytes, 32)[0]
    header_size, entry_size, entry_count = struct.unpack_from("<HHH", elf_bytes, 52)
    table_end = _checked_end(program_offset, entry_size * entry_count,
                             "program header table")
    if (header_size != 64 or entry_size != 56
            or not 1 <= entry_count <= _MAX_PROGRAM_HEADERS
            or program_offset < header_size or table_end > len(elf_bytes)):
        raise ObjectClosureError("ELF program header table is malformed or unbounded")
    loads: list[_ProgramHeader] = []
    interps: list[str] = []
    dynamics: list[_ProgramHeader] = []
    phdrs: list[_ProgramHeader] = []
    executable: list[ExecutableLoadSegment] = []
    for index in range(entry_count):
        fields = struct.unpack_from("<IIQQQQQQ", elf_bytes,
                                    program_offset + index * entry_size)
        kind, flags, offset, address, _physical, file_size, memory_size, align = fields
        if _checked_end(offset, file_size, "program file span") > len(elf_bytes):
            raise ObjectClosureError("program header exceeds ELF bytes")
        header = _ProgramHeader(kind, flags, offset, address,
                                file_size, memory_size, align)
        if kind == _PT_LOAD:
            _checked_end(address, memory_size, "PT_LOAD memory span")
            bad_align = align not in {0, 1} and (
                bool(align & (align - 1)) or address % align != offset % align)
            if (memory_size <= 0 or file_size > memory_size or bad_align
                    or address % _PAGE_SIZE != offset % _PAGE_SIZE):
                raise ObjectClosureError("PT_LOAD is malformed")
            loads.append(header)
            if flags & _PF_X:
                if (flags & _PF_W or file_size <= 0
                        or len(executable) >= _MAX_EXECUTABLE_SEGMENTS):
                    raise ObjectClosureError("executable PT_LOAD is writable, empty, or excessive")
                executable.append(ExecutableLoadSegment(
                    address, memory_size, offset, file_size, max(1, align)))
        elif kind == _PT_INTERP:
            if not 2 <= file_size <= _MAX_PATH_BYTES + 1 or memory_size < file_size:
                raise ObjectClosureError("PT_INTERP size is malformed")
            raw = elf_bytes[offset:offset + file_size]
            if raw[-1:] != b"\0" or b"\0" in raw[:-1]:
                raise ObjectClosureError("PT_INTERP is not one NUL-terminated path")
            try:
                value = raw[:-1].decode("ascii", "strict")
                _canonical_path(value, "PT_INTERP")
            except (UnicodeDecodeError, ValueError) as exc:
                raise ObjectClosureError("PT_INTERP path is not canonical ASCII") from exc
            interps.append(value)
        elif kind == _PT_DYNAMIC:
            if file_size <= 0 or file_size % 16 or memory_size < file_size:
                raise ObjectClosureError("PT_DYNAMIC size is malformed")
            dynamics.append(header)
        elif kind == _PT_PHDR:
            phdrs.append(header)
    loads.sort(key=lambda item: (item.virtual_address, item.offset))
    for left, right in zip(loads, loads[1:]):
        if right.virtual_address < left.virtual_address + left.memory_size:
            raise ObjectClosureError("PT_LOAD virtual spans overlap")
    page_loads = [(_page_bounds(item.virtual_address, item.memory_size,
                                "PT_LOAD page span"), item)
                  for item in loads]
    page_loads.sort(key=lambda pair: pair[0])
    for (left_span, _left), (right_span, _right) in zip(page_loads, page_loads[1:]):
        if right_span[0] < left_span[1]:
            raise ObjectClosureError("PT_LOAD page-rounded virtual spans overlap")
    file_loads = sorted((item for item in loads if item.file_size),
                        key=lambda item: (item.offset, item.file_size))
    for left, right in zip(file_loads, file_loads[1:]):
        if right.offset < left.offset + left.file_size:
            raise ObjectClosureError("PT_LOAD file spans overlap")
    table_loads = [item for item in loads
                   if item.offset <= program_offset
                   and table_end <= item.offset + item.file_size]
    if len(table_loads) != 1:
        raise ObjectClosureError(
            "program header table is not one coherent file-backed PT_LOAD range")
    table_load = table_loads[0]
    table_address = (table_load.virtual_address + program_offset
                     - table_load.offset)
    if len(phdrs) > 1:
        raise ObjectClosureError("PT_PHDR is ambiguous")
    if phdrs:
        phdr = phdrs[0]
        table_size = table_end - program_offset
        if (phdr.offset != program_offset or phdr.virtual_address != table_address
                or phdr.file_size != table_size or phdr.memory_size != table_size
                or phdr.flags != _PF_R):
            raise ObjectClosureError("PT_PHDR does not bind the loaded header table")
    executable_tuple = tuple(sorted(executable))
    if not executable_tuple:
        raise ObjectClosureError("ELF has no executable PT_LOAD")
    if (root and len(interps) != 1) or (not root and len(interps) > 1):
        raise ObjectClosureError("ELF has a missing or ambiguous PT_INTERP")
    if len(dynamics) != 1:
        raise ObjectClosureError("ELF must have exactly one PT_DYNAMIC")
    dynamic = dynamics[0]
    dynamic_end = _checked_end(dynamic.virtual_address, dynamic.file_size,
                               "PT_DYNAMIC virtual span")
    dynamic_loads = [item for item in loads
                     if item.virtual_address <= dynamic.virtual_address
                     and dynamic_end <= item.virtual_address + item.file_size]
    if (len(dynamic_loads) != 1
            or dynamic.offset != dynamic_loads[0].offset
            + dynamic.virtual_address - dynamic_loads[0].virtual_address):
        raise ObjectClosureError(
            "PT_DYNAMIC does not bind one file-backed PT_LOAD byte range")
    count = dynamic.file_size // 16
    if not 1 <= count <= _MAX_DYNAMIC_ENTRIES:
        raise ObjectClosureError("PT_DYNAMIC exceeds hard entry capacity")
    entries: list[tuple[int, int]] = []
    terminated = False
    for index in range(count):
        tag, value = struct.unpack_from("<qQ", elf_bytes,
                                        dynamic.offset + index * 16)
        if terminated:
            if tag != 0 or value != 0:
                raise ObjectClosureError("PT_DYNAMIC has data after DT_NULL")
            continue
        if tag == _DT_NULL:
            if value != 0:
                raise ObjectClosureError("DT_NULL has a nonzero value")
            terminated = True
        else:
            entries.append((tag, value))
    if not terminated:
        raise ObjectClosureError("PT_DYNAMIC lacks DT_NULL")
    if any(tag in _FORBIDDEN_TAGS for tag, _value in entries):
        raise ObjectClosureError("ELF uses a forbidden loader-control dynamic tag")
    for tag, value in entries:
        if tag == _DT_FLAGS and value & (_DF_ORIGIN | _DF_SYMBOLIC | _DF_TEXTREL):
            raise ObjectClosureError("ELF uses forbidden DT_FLAGS")
        if tag == _DT_FLAGS_1 and value & (
                _DF_1_ORIGIN | _DF_1_NODEFLIB | _DF_1_GLOBAUDIT):
            raise ObjectClosureError("ELF uses forbidden DT_FLAGS_1")
    strtabs = [value for tag, value in entries if tag == _DT_STRTAB]
    strsizes = [value for tag, value in entries if tag == _DT_STRSZ]
    if (len(strtabs) != 1 or len(strsizes) != 1
            or not 1 <= strsizes[0] <= _MAX_DYNAMIC_STRING_BYTES):
        raise ObjectClosureError("dynamic string-table metadata is missing or ambiguous")
    strtab_address, strtab_size = strtabs[0], strsizes[0]
    _checked_end(strtab_address, strtab_size, "dynamic string table")
    candidates = [item for item in loads
                  if item.virtual_address <= strtab_address
                  and strtab_address + strtab_size
                  <= item.virtual_address + item.file_size]
    if len(candidates) != 1:
        raise ObjectClosureError("DT_STRTAB lacks one file-backed PT_LOAD")
    containing = candidates[0]
    table_offset = containing.offset + strtab_address - containing.virtual_address
    table = elf_bytes[table_offset:table_offset + strtab_size]
    needed = tuple(_dynamic_string(table, value, "DT_NEEDED")
                   for tag, value in entries if tag == _DT_NEEDED)
    if len(needed) > _MAX_DEPENDENCIES_PER_OBJECT or len(set(needed)) != len(needed):
        raise ObjectClosureError("DT_NEEDED entries are duplicate or excessive")
    soname_offsets = [value for tag, value in entries if tag == _DT_SONAME]
    if len(soname_offsets) > 1:
        raise ObjectClosureError("DT_SONAME is ambiguous")
    soname = (_dynamic_string(table, soname_offsets[0], "DT_SONAME")
              if soname_offsets else None)
    if not root and soname is None:
        raise ObjectClosureError("shared object lacks a unique DT_SONAME")
    return ParsedElfObject(
        elf_type=elf_type,
        sha256=hashlib.sha256(elf_bytes).hexdigest(),
        size=len(elf_bytes),
        interpreter=interps[0] if interps else None,
        soname=soname,
        needed=needed,
        executable_segments=executable_tuple,
    )
def _in_system_directory(path: str, directories: tuple[str, ...]) -> bool:
    return posixpath.dirname(path) in directories
def build_object_closure(
    root_path: str,
    root_elf: bytes,
    *,
    interpreter_path: str,
    resolved_objects: Iterable[ResolvedElfObject],
    resolutions: Iterable[DependencyResolution],
    policy: LoaderResolutionPolicy,
) -> ObjectClosureManifest:
    _canonical_path(root_path, "root object path")
    _canonical_path(interpreter_path, "canonical interpreter path")
    if type(policy) is not LoaderResolutionPolicy:
        raise ObjectClosureError("policy must be LoaderResolutionPolicy")
    if not _in_system_directory(interpreter_path, policy.system_directories):
        raise ObjectClosureError("interpreter is outside fixed system directories")
    root_meta = parse_elf_object(root_elf, root=True)
    if root_meta.interpreter is None:
        raise ObjectClosureError("root PT_INTERP is missing")
    if (root_meta.interpreter != policy.interpreter_request
            or interpreter_path != policy.interpreter_canonical_path):
        raise ObjectClosureError(
            "PT_INTERP request and canonical resolution differ from pinned policy")
    supplied = _bounded_tuple(resolved_objects, _MAX_OBJECTS - 1, "resolved objects")
    supplied_edges = _bounded_tuple(resolutions, _MAX_EDGES, "dependency resolutions")
    if any(type(item) is not ResolvedElfObject for item in supplied) or any(
        type(item) is not DependencyResolution for item in supplied_edges
    ):
        raise ObjectClosureError("object closure input has the wrong type")
    raw_by_path: dict[str, bytes] = {root_path: root_elf}
    for item in supplied:
        if item.canonical_path in raw_by_path or not _in_system_directory(
            item.canonical_path, policy.system_directories
        ):
            raise ObjectClosureError("resolved object path is duplicate or outside policy")
        raw_by_path[item.canonical_path] = item.elf_bytes
    if interpreter_path not in raw_by_path:
        raise ObjectClosureError("explicit interpreter object is missing")
    if sum(len(raw) for raw in raw_by_path.values()) > _MAX_TOTAL_ELF_BYTES:
        raise ObjectClosureError("object closure exceeds total byte capacity")
    parsed = {root_path: root_meta}
    for path, raw in raw_by_path.items():
        if path != root_path:
            parsed[path] = parse_elf_object(raw, root=False)
    interpreter = parsed[interpreter_path]
    if interpreter.soname != posixpath.basename(root_meta.interpreter):
        raise ObjectClosureError("explicit interpreter does not bind PT_INTERP")
    for path, item in parsed.items():
        if path != root_path and item.interpreter not in {None, root_meta.interpreter}:
            raise ObjectClosureError("shared-object PT_INTERP differs from root")
    edge_map: dict[tuple[str, str], str] = {}
    for edge in supplied_edges:
        key = (edge.requester_path, edge.needed_name)
        if key in edge_map:
            raise ObjectClosureError("dependency resolution is ambiguous")
        edge_map[key] = edge.resolved_path
    ordered_paths = [root_path, interpreter_path]
    indices = {root_path: 0, interpreter_path: 1}
    used_edges: set[tuple[str, str]] = set()
    pending_edges: list[tuple[str, int, str, str]] = []
    visiting: set[str] = set()
    visited: set[str] = set()
    def visit(path: str, depth: int) -> None:
        if path in visited or path in visiting:
            return
        if depth > _MAX_OBJECTS:
            raise ObjectClosureError("dependency graph depth exceeds hard capacity")
        visiting.add(path)
        item = parsed[path]
        for ordinal, needed_name in enumerate(item.needed):
            key = (path, needed_name)
            target = edge_map.get(key)
            if target is None:
                raise ObjectClosureError("dependency resolution is missing")
            if target == root_path or target not in parsed:
                raise ObjectClosureError("dependency resolution names a missing object")
            if parsed[target].soname != needed_name:
                raise ObjectClosureError("dependency resolution SONAME mismatch")
            used_edges.add(key)
            if target not in indices:
                if len(ordered_paths) >= _MAX_OBJECTS:
                    raise ObjectClosureError("object count exceeds hard capacity")
                indices[target] = len(ordered_paths)
                ordered_paths.append(target)
            pending_edges.append((path, ordinal, needed_name, target))
            visit(target, depth + 1)
        visiting.remove(path)
        visited.add(path)
    visit(root_path, 0)
    visit(interpreter_path, 0)
    if used_edges != set(edge_map):
        raise ObjectClosureError("dependency resolution contains an unused extra edge")
    if set(ordered_paths) != set(parsed):
        raise ObjectClosureError("object closure contains an unreachable extra object")
    objects = tuple(
        ClosureObject(
            canonical_path=path,
            elf_type=parsed[path].elf_type,
            sha256=parsed[path].sha256,
            size=parsed[path].size,
            soname=parsed[path].soname,
            needed=parsed[path].needed,
            executable_segments=parsed[path].executable_segments,
            role="root" if index == 0 else "interpreter" if index == 1 else "dependency",
        )
        for index, path in enumerate(ordered_paths)
    )
    edges = tuple(sorted(
        ClosureEdge(indices[requester], ordinal, name, indices[target])
        for requester, ordinal, name, target in pending_edges
    ))
    return ObjectClosureManifest(
        image_sha256=policy.image_sha256,
        resolver_policy_sha256=policy.resolver_policy_sha256,
        loader_policy_sha256=policy.digest(),
        environment_sha256=policy.environment_sha256,
        cache_sha256=policy.cache_sha256,
        cache_disabled=policy.cache_disabled,
        preload_absent=policy.preload_absent,
        hwcaps_variants_absent=policy.hwcaps_variants_absent,
        system_directories=policy.system_directories,
        interpreter_request=root_meta.interpreter,
        interpreter_index=1,
        objects=objects,
        edges=edges,
    )
