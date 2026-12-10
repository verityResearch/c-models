"""Adversarial contracts for the pure Phase-1D3A ELF object closure."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import struct

import pytest

from src.verification import forward_edge_object_closure as closure
from src.verification.forward_edge_object_closure import (
    BACKEND,
    SCHEMA_VERSION,
    ClosureEdge,
    DependencyResolution,
    ExecutableLoadSegment,
    LoaderResolutionPolicy,
    ObjectClosureError,
    ResolvedElfObject,
    build_object_closure,
    parse_elf_object,
)


ROOT_PATH = "/fixture/app"
INTERP_REQUEST = "/lib64/ld-linux-x86-64.so.2"
SYSTEM_DIR = "/usr/lib/x86_64-linux-gnu"
INTERP_PATH = f"{SYSTEM_DIR}/ld-linux-x86-64.so.2"
LIBM_PATH = f"{SYSTEM_DIR}/libm.so.6"
LIBGCC_PATH = f"{SYSTEM_DIR}/libgcc_s.so.1"
LIBC_PATH = f"{SYSTEM_DIR}/libc.so.6"

PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PT_PHDR = 6
PF_X = 1
PF_W = 2
PF_R = 4
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_SONAME = 14
DT_SYMBOLIC = 16
DT_FLAGS = 30
DT_FLAGS_1 = 0x6FFFFFFB

PHOFF = 64
PHENT = 56
INTERP_OFFSET = 0x200
DYNAMIC_OFFSET = 0x300
STRTAB_OFFSET = 0x500
ELF_SIZE = 0x900
_AUTO = object()


def _raw(value: str | bytes) -> bytes:
    return value.encode("ascii") if isinstance(value, str) else value


def make_elf(
    *,
    root: bool,
    soname: str | bytes | None = None,
    needed: tuple[str | bytes, ...] = (),
    interp: str | bytes | None | object = _AUTO,
    extra_interps: tuple[str | bytes, ...] = (),
    extra_dynamic: tuple[tuple[int, int], ...] = (),
    dynamic_padding: int = 0,
    load_flags: int = PF_R | PF_X,
    load_align: int = 0x1000,
    extra_headers: tuple[tuple[int, int, int, int, int, int, int], ...] = (),
) -> bytes:
    """Build one bounded ELF64 image using only the parser-relevant fields."""
    base = 0x400000 if root else 0
    if interp is _AUTO:
        interp = INTERP_REQUEST if root else None
    interps = (() if interp is None else (interp,)) + extra_interps

    string_table = bytearray(b"\0")

    def add_string(value: str | bytes) -> int:
        offset = len(string_table)
        string_table.extend(_raw(value))
        string_table.append(0)
        return offset

    soname_offset = add_string(soname) if soname is not None else None
    needed_offsets = [add_string(item) for item in needed]
    entries: list[tuple[int, int]] = [
        (DT_STRTAB, base + STRTAB_OFFSET),
        (DT_STRSZ, len(string_table)),
    ]
    if soname_offset is not None:
        entries.append((DT_SONAME, soname_offset))
    entries.extend((DT_NEEDED, offset) for offset in needed_offsets)
    entries.extend(extra_dynamic)
    entries.append((DT_NULL, 0))
    entries.extend((DT_NULL, 0) for _ in range(dynamic_padding))

    interp_headers = []
    for index, value in enumerate(interps):
        payload = _raw(value) + b"\0"
        offset = INTERP_OFFSET + index * 0x60
        interp_headers.append((PT_INTERP, PF_R, offset, base + offset, len(payload), len(payload), 1))

    dynamic_size = len(entries) * 16
    headers = [
        (PT_LOAD, load_flags, 0, base, ELF_SIZE, ELF_SIZE, load_align),
        *interp_headers,
        (PT_DYNAMIC, PF_R | PF_W, DYNAMIC_OFFSET, base + DYNAMIC_OFFSET, dynamic_size, dynamic_size, 8),
        *extra_headers,
    ]
    assert PHOFF + PHENT * len(headers) <= INTERP_OFFSET

    data = bytearray(ELF_SIZE)
    data[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        data,
        16,
        2 if root else 3,
        62,
        1,
        base + 0x100,
        PHOFF,
        0,
        0,
        64,
        PHENT,
        len(headers),
        0,
        0,
        0,
    )
    for index, (kind, flags, offset, address, file_size, memory_size, align) in enumerate(headers):
        struct.pack_into(
            "<IIQQQQQQ",
            data,
            PHOFF + index * PHENT,
            kind,
            flags,
            offset,
            address,
            address,
            file_size,
            memory_size,
            align,
        )
    for index, value in enumerate(interps):
        payload = _raw(value) + b"\0"
        offset = INTERP_OFFSET + index * 0x60
        data[offset:offset + len(payload)] = payload
    for index, (tag, value) in enumerate(entries):
        struct.pack_into("<qQ", data, DYNAMIC_OFFSET + index * 16, tag, value)
    data[STRTAB_OFFSET:STRTAB_OFFSET + len(string_table)] = string_table
    return bytes(data)


def _ph_index(blob: bytes, kind: int, occurrence: int = 0) -> int:
    count = struct.unpack_from("<H", blob, 56)[0]
    seen = 0
    for index in range(count):
        if struct.unpack_from("<I", blob, PHOFF + index * PHENT)[0] == kind:
            if seen == occurrence:
                return index
            seen += 1
    raise AssertionError(f"program header {kind} not found")


_PH_FIELD = {
    "kind": (0, "I"),
    "flags": (4, "I"),
    "offset": (8, "Q"),
    "address": (16, "Q"),
    "file_size": (32, "Q"),
    "memory_size": (40, "Q"),
    "alignment": (48, "Q"),
}


def set_ph(blob: bytes, kind: int, field: str, value: int, occurrence: int = 0) -> bytes:
    data = bytearray(blob)
    offset, fmt = _PH_FIELD[field]
    struct.pack_into("<" + fmt, data, PHOFF + _ph_index(blob, kind, occurrence) * PHENT + offset, value)
    return bytes(data)


def set_ehdr(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    data = bytearray(blob)
    struct.pack_into("<" + fmt, data, offset, value)
    return bytes(data)


def _dynamic_records(blob: bytes) -> list[tuple[int, int, int]]:
    header = PHOFF + _ph_index(blob, PT_DYNAMIC) * PHENT
    offset, size = struct.unpack_from("<QQ", blob, header + 8)[0], struct.unpack_from("<Q", blob, header + 32)[0]
    return [
        (*struct.unpack_from("<qQ", blob, offset + index * 16), offset + index * 16)
        for index in range(size // 16)
    ]


def set_dynamic(blob: bytes, tag: int, *, new_tag: int | None = None, value: int | None = None, occurrence: int = 0) -> bytes:
    data = bytearray(blob)
    matches = [item for item in _dynamic_records(blob) if item[0] == tag]
    old_tag, old_value, offset = matches[occurrence]
    struct.pack_into("<qQ", data, offset, old_tag if new_tag is None else new_tag, old_value if value is None else value)
    return bytes(data)


def _policy(**changes: object) -> LoaderResolutionPolicy:
    values: dict[str, object] = {
        "image_sha256": "sha256:" + "1" * 64,
        "resolver_policy_sha256": "2" * 64,
        "system_directories": (SYSTEM_DIR,),
        "interpreter_request": INTERP_REQUEST,
        "interpreter_canonical_path": INTERP_PATH,
        "environment": (("LANG", "C"), ("TZ", "UTC")),
    }
    values.update(changes)
    return LoaderResolutionPolicy(**values)  # type: ignore[arg-type]


def graph_inputs(
    *,
    root_needed: tuple[str, ...] = ("libm.so.6", "libgcc_s.so.1", "libc.so.6"),
    dependency_needs: dict[str, tuple[str, ...]] | None = None,
    object_order: tuple[str, ...] = (LIBC_PATH, INTERP_PATH, LIBGCC_PATH, LIBM_PATH),
) -> tuple[bytes, tuple[ResolvedElfObject, ...], tuple[DependencyResolution, ...]]:
    needs = {
        INTERP_PATH: (),
        LIBM_PATH: ("libc.so.6", "ld-linux-x86-64.so.2"),
        LIBGCC_PATH: ("libc.so.6", "ld-linux-x86-64.so.2"),
        LIBC_PATH: ("ld-linux-x86-64.so.2",),
    }
    if dependency_needs is not None:
        needs.update(dependency_needs)
    sonames = {
        INTERP_PATH: "ld-linux-x86-64.so.2",
        LIBM_PATH: "libm.so.6",
        LIBGCC_PATH: "libgcc_s.so.1",
        LIBC_PATH: "libc.so.6",
    }
    by_name = {name: path for path, name in sonames.items()}
    objects = tuple(
        ResolvedElfObject(path, make_elf(root=False, soname=sonames[path], needed=needs[path]))
        for path in object_order
    )
    resolutions = [
        DependencyResolution(ROOT_PATH, name, by_name[name]) for name in root_needed
    ]
    for path, path_needs in needs.items():
        resolutions.extend(
            DependencyResolution(path, name, by_name[name]) for name in path_needs
        )
    return make_elf(root=True, needed=root_needed), objects, tuple(resolutions)


def build_valid(**input_changes: object):
    root, objects, resolutions = graph_inputs()
    values: dict[str, object] = {
        "root_path": ROOT_PATH,
        "root_elf": root,
        "interpreter_path": INTERP_PATH,
        "resolved_objects": objects,
        "resolutions": resolutions,
        "policy": _policy(),
    }
    values.update(input_changes)
    return build_object_closure(**values)  # type: ignore[arg-type]


def test_valid_five_object_closure_is_ordered_and_fully_bound() -> None:
    manifest = build_valid()

    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.backend == BACKEND
    assert manifest.snapshot_only is True
    assert [item.canonical_path for item in manifest.objects] == [
        ROOT_PATH,
        INTERP_PATH,
        LIBM_PATH,
        LIBC_PATH,
        LIBGCC_PATH,
    ]
    assert [item.role for item in manifest.objects] == [
        "root", "interpreter", "dependency", "dependency", "dependency"
    ]
    assert manifest.interpreter_request == INTERP_REQUEST
    assert manifest.interpreter_index == 1
    assert len(manifest.edges) == 8
    assert manifest.edges == tuple(sorted(manifest.edges))
    assert manifest.objects[0].sha256 == hashlib.sha256(
        make_elf(root=True, needed=("libm.so.6", "libgcc_s.so.1", "libc.so.6"))
    ).hexdigest()
    assert len(manifest.digest()) == 64
    assert hashlib.sha256(manifest.canonical_bytes()).hexdigest() == manifest.digest()
    payload = json.loads(manifest.canonical_bytes())
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["objects"][0]["canonical_path"] == ROOT_PATH


def test_input_reordering_is_canonical_but_semantic_order_is_bound() -> None:
    root, objects, resolutions = graph_inputs()
    first = build_valid(resolved_objects=objects, resolutions=resolutions)
    second = build_valid(
        resolved_objects=tuple(reversed(objects)),
        resolutions=iter(reversed(resolutions)),
    )
    changed_root, changed_objects, changed_edges = graph_inputs(
        root_needed=("libgcc_s.so.1", "libm.so.6", "libc.so.6")
    )
    changed = build_valid(
        root_elf=changed_root,
        resolved_objects=changed_objects,
        resolutions=changed_edges,
    )

    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.digest() == second.digest()
    assert first.digest() != changed.digest()
    assert [item.canonical_path for item in changed.objects][2:4] == [LIBGCC_PATH, LIBC_PATH]


def test_cycles_and_diamonds_terminate_and_share_one_object() -> None:
    root, objects, resolutions = graph_inputs(
        dependency_needs={
            INTERP_PATH: ("libc.so.6",),
            LIBC_PATH: ("ld-linux-x86-64.so.2",),
        }
    )
    manifest = build_valid(root_elf=root, resolved_objects=objects, resolutions=resolutions)

    assert len(manifest.objects) == 5
    libc_index = next(index for index, item in enumerate(manifest.objects) if item.soname == "libc.so.6")
    assert sum(edge.resolved_index == libc_index for edge in manifest.edges) == 4
    assert any(
        manifest.objects[edge.requester_index].soname == "libc.so.6"
        and manifest.objects[edge.resolved_index].role == "interpreter"
        for edge in manifest.edges
    )
    assert any(
        manifest.objects[edge.requester_index].role == "interpreter"
        and manifest.objects[edge.resolved_index].soname == "libc.so.6"
        for edge in manifest.edges
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda blob: b"BAD!" + blob[4:],
        lambda blob: blob[:4] + b"\x01" + blob[5:],
        lambda blob: set_ehdr(blob, 16, "H", 3),
        lambda blob: set_ehdr(blob, 18, "H", 183),
        lambda blob: set_ehdr(blob, 20, "I", 2),
        lambda blob: set_ehdr(blob, 52, "H", 63),
        lambda blob: set_ehdr(blob, 54, "H", 64),
        lambda blob: set_ehdr(blob, 56, "H", 0),
        lambda blob: set_ehdr(blob, 56, "H", 257),
        lambda blob: set_ehdr(blob, 32, "Q", 32),
        lambda blob: set_ehdr(blob, 32, "Q", (1 << 64) - 1),
    ],
    ids=[
        "magic", "class", "type", "machine", "version", "ehsize", "phentsize",
        "no-phdrs", "too-many-phdrs", "phoff-before-header", "phoff-overflow",
    ],
)
def test_malformed_elf_headers_fail_closed(mutator) -> None:
    with pytest.raises(ObjectClosureError):
        parse_elf_object(mutator(make_elf(root=True)), root=True)


@pytest.mark.parametrize(
    "blob",
    [
        set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "offset", (1 << 64) - 1),
        set_ph(
            set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "address", (1 << 64) - 1),
            PT_LOAD,
            "alignment",
            1,
        ),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRTAB, value=(1 << 64) - 1),
    ],
    ids=["file-span", "memory-span", "strtab-span"],
)
def test_uint64_span_overflow_fails_closed(blob: bytes) -> None:
    with pytest.raises(ObjectClosureError, match="overflow|exceeds"):
        parse_elf_object(blob, root=False)


def test_executable_segment_direct_overflow_and_bool_fields_reject() -> None:
    with pytest.raises(ObjectClosureError, match="overflows"):
        ExecutableLoadSegment((1 << 64) - 1, 2, 0, 1, 1)
    with pytest.raises(ObjectClosureError, match="overflows"):
        ExecutableLoadSegment(0, 2, (1 << 64) - 1, 2, 1)
    with pytest.raises(ValueError, match="malformed"):
        ExecutableLoadSegment(True, 1, 0, 1, 1)


def test_writable_executable_and_bad_load_congruence_reject() -> None:
    with pytest.raises(ObjectClosureError, match="writable"):
        parse_elf_object(make_elf(root=False, soname="libx.so", load_flags=PF_R | PF_W | PF_X), root=False)
    bad = set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "address", 1)
    with pytest.raises(ObjectClosureError, match="PT_LOAD is malformed"):
        parse_elf_object(bad, root=False)

    weak_align = set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "alignment", 1)
    weak_align = set_ph(weak_align, PT_LOAD, "address", 1)
    with pytest.raises(ObjectClosureError, match="PT_LOAD is malformed"):
        parse_elf_object(weak_align, root=False)


def test_program_header_table_must_be_one_coherent_loaded_range() -> None:
    base = 0x400000
    second_load = (PT_LOAD, PF_R, 0x2000, base + 0x1000, 0x1000, 0x1000, 0x1000)
    blob = make_elf(root=True, extra_headers=(second_load,))
    blob = set_ph(blob, PT_LOAD, "file_size", 0x1000)
    blob = set_ph(blob, PT_LOAD, "memory_size", 0x1000)
    count = struct.unpack_from("<H", blob, 56)[0]
    table_size = count * PHENT
    moved_offset = 0xF80
    data = bytearray(0x3000)
    data[:len(blob)] = blob
    data[moved_offset:moved_offset + table_size] = blob[PHOFF:PHOFF + table_size]
    struct.pack_into("<Q", data, 32, moved_offset)

    with pytest.raises(ObjectClosureError, match="header table.*one coherent"):
        parse_elf_object(bytes(data), root=True)


def test_page_rounded_load_overlay_cannot_replace_parsed_metadata() -> None:
    base = 0x400000
    overlay = (PT_LOAD, PF_R, 0x1600, base + 0x600, 0x300, 0x300, 1)
    blob = make_elf(root=True, extra_headers=(overlay,))
    blob = set_ph(blob, PT_LOAD, "file_size", 0x600)
    blob = set_ph(blob, PT_LOAD, "memory_size", 0x600)
    data = bytearray(0x1900)
    data[:len(blob)] = blob

    with pytest.raises(ObjectClosureError, match="page-rounded virtual spans overlap"):
        parse_elf_object(bytes(data), root=True)


def test_pt_phdr_must_bind_exact_loaded_program_header_table() -> None:
    table_size = 4 * PHENT
    valid = make_elf(
        root=True,
        extra_headers=((PT_PHDR, PF_R, PHOFF, 0x400000 + PHOFF,
                        table_size, table_size, 8),),
    )
    assert parse_elf_object(valid, root=True).interpreter == INTERP_REQUEST

    bad = set_ph(valid, PT_PHDR, "address", 0x400000 + PHOFF + 8)
    with pytest.raises(ObjectClosureError, match="PT_PHDR does not bind"):
        parse_elf_object(bad, root=True)


@pytest.mark.parametrize(
    "blob",
    [
        set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "flags", PF_R),
        set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "memory_size", ELF_SIZE - 1),
        set_ph(make_elf(root=False, soname="libx.so"), PT_LOAD, "alignment", 3),
        set_ph(make_elf(root=False, soname="libx.so"), PT_DYNAMIC, "kind", 4),
        set_ph(make_elf(root=False, soname="libx.so"), PT_DYNAMIC, "file_size", 15),
        make_elf(
            root=False,
            soname="libx.so",
            extra_headers=((PT_DYNAMIC, PF_R | PF_W, DYNAMIC_OFFSET, DYNAMIC_OFFSET, 16, 16, 8),),
        ),
        make_elf(
            root=False,
            soname="libx.so",
            extra_headers=((PT_LOAD, PF_R, 0x100, 0x100, 0x100, 0x100, 1),),
        ),
    ],
    ids=["no-exec", "filesz-gt-memsz", "nonpower-align", "missing-dynamic", "partial-dynamic-entry", "duplicate-dynamic", "overlapping-load"],
)
def test_malformed_program_header_shapes_fail_closed(blob: bytes) -> None:
    with pytest.raises(ObjectClosureError):
        parse_elf_object(blob, root=False)


def test_parser_requires_literal_root_boolean() -> None:
    with pytest.raises(TypeError, match="root must be bool"):
        parse_elf_object(make_elf(root=True), root=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "blob",
    [
        make_elf(root=True, interp=None),
        make_elf(root=True, extra_interps=(INTERP_REQUEST,)),
        make_elf(root=True, interp="lib64/ld-linux-x86-64.so.2"),
        make_elf(root=True, interp="/lib64/../lib64/ld-linux-x86-64.so.2"),
        make_elf(root=True, interp=b"/lib64/ld-linux-\xff.so.2"),
    ],
    ids=["missing", "multiple", "relative", "noncanonical", "non-ascii"],
)
def test_interpreter_records_must_be_unique_canonical_ascii(blob: bytes) -> None:
    with pytest.raises(ObjectClosureError, match="PT_INTERP"):
        parse_elf_object(blob, root=True)


def test_shared_object_interpreter_must_match_root_request() -> None:
    root, objects, resolutions = graph_inputs()
    changed = tuple(
        ResolvedElfObject(
            item.canonical_path,
            make_elf(
                root=False,
                soname="libm.so.6",
                needed=("libc.so.6", "ld-linux-x86-64.so.2"),
                interp="/other/ld-linux-x86-64.so.2",
            ),
        ) if item.canonical_path == LIBM_PATH else item
        for item in objects
    )
    with pytest.raises(ObjectClosureError, match="differs from root"):
        build_valid(root_elf=root, resolved_objects=changed, resolutions=resolutions)


def test_root_interpreter_request_and_target_are_pinned_by_policy() -> None:
    root, objects, resolutions = graph_inputs()
    attacker_root = make_elf(
        root=True,
        needed=("libm.so.6", "libgcc_s.so.1", "libc.so.6"),
        interp="/attacker/ld-linux-x86-64.so.2",
    )
    with pytest.raises(ObjectClosureError, match="differ from pinned policy"):
        build_valid(
            root_elf=attacker_root,
            resolved_objects=objects,
            resolutions=resolutions,
        )

    with pytest.raises(ObjectClosureError, match="differ from pinned policy"):
        build_valid(
            root_elf=root,
            resolved_objects=objects,
            resolutions=resolutions,
            policy=_policy(
                interpreter_canonical_path=f"{SYSTEM_DIR}/other-loader.so"
            ),
        )


@pytest.mark.parametrize(
    "blob",
    [
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRTAB, new_tag=0x1234),
        make_elf(root=False, soname="libx.so", extra_dynamic=((DT_STRTAB, STRTAB_OFFSET),)),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRSZ, new_tag=0x1234),
        make_elf(root=False, soname="libx.so", extra_dynamic=((DT_STRSZ, 10),)),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRSZ, value=0),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRSZ, value=1024 * 1024 + 1),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_STRTAB, value=0xA000),
        set_dynamic(make_elf(root=False, soname="libx.so", needed=("libz.so",)), DT_NEEDED, value=999),
        set_dynamic(make_elf(root=False, soname="libx.so"), DT_NULL, new_tag=0x1234),
    ],
    ids=[
        "missing-strtab", "duplicate-strtab", "missing-strsz", "duplicate-strsz",
        "zero-strsz", "oversize-strsz", "unmapped-strtab", "bad-name-offset", "missing-null",
    ],
)
def test_dynamic_string_table_faults_fail_closed(blob: bytes) -> None:
    with pytest.raises(ObjectClosureError):
        parse_elf_object(blob, root=False)


def test_dynamic_string_must_terminate_inside_declared_table() -> None:
    blob = make_elf(root=False, soname="libx.so")
    data = bytearray(blob)
    end = data.find(b"\0", STRTAB_OFFSET + 1)
    data[end] = ord("X")
    with pytest.raises(ObjectClosureError, match="not NUL terminated"):
        parse_elf_object(bytes(data), root=False)


def test_dynamic_table_rejects_data_after_null() -> None:
    blob = make_elf(root=False, soname="libx.so", dynamic_padding=1)
    data = bytearray(blob)
    records = _dynamic_records(blob)
    null_offset = next(offset for tag, _value, offset in records if tag == DT_NULL)
    struct.pack_into("<qQ", data, null_offset + 16, 0x1234, 1)
    with pytest.raises(ObjectClosureError, match="after DT_NULL"):
        parse_elf_object(bytes(data), root=False)


def test_dynamic_file_offset_cannot_hide_runtime_loader_tags() -> None:
    """PT_DYNAMIC p_offset bytes must equal its mapped p_vaddr bytes."""
    blob = make_elf(root=False, soname="libx.so")
    data = bytearray(blob)
    dynamic_header = PHOFF + _ph_index(blob, PT_DYNAMIC) * PHENT
    dynamic_size = struct.unpack_from("<Q", blob, dynamic_header + 32)[0]
    decoy_offset = 0x700
    data[decoy_offset:decoy_offset + dynamic_size] = data[
        DYNAMIC_OFFSET:DYNAMIC_OFFSET + dynamic_size
    ]
    # Runtime-mapped bytes use forbidden DT_RPATH; decoy file-offset bytes look safe.
    first_dynamic = DYNAMIC_OFFSET
    struct.pack_into("<qQ", data, first_dynamic, 15, 0)
    struct.pack_into("<Q", data, dynamic_header + 8, decoy_offset)

    with pytest.raises(ObjectClosureError, match="file-backed PT_LOAD"):
        parse_elf_object(bytes(data), root=False)


def test_duplicate_needed_rejects() -> None:
    with pytest.raises(ObjectClosureError, match="duplicate"):
        parse_elf_object(
            make_elf(root=True, needed=("libx.so", "libx.so")), root=True
        )


def test_shared_object_requires_one_unambiguous_soname() -> None:
    with pytest.raises(ObjectClosureError, match="lacks a unique DT_SONAME"):
        parse_elf_object(make_elf(root=False), root=False)
    with pytest.raises(ObjectClosureError, match="SONAME is ambiguous"):
        parse_elf_object(
            make_elf(root=False, soname="libx.so", extra_dynamic=((DT_SONAME, 1),)),
            root=False,
        )


@pytest.mark.parametrize(
    "tag",
    [15, DT_SYMBOLIC, 22, 0x6FFFFDFD, 0x6FFFFEFA, 0x6FFFFEFB, 0x6FFFFEFC, 29, 0x7FFFFFFD, 0x7FFFFFFF],
    ids=["rpath", "symbolic", "textrel", "posflag", "config", "depaudit", "audit", "runpath", "auxiliary", "filter"],
)
def test_loader_control_dynamic_tags_are_forbidden(tag: int) -> None:
    with pytest.raises(ObjectClosureError, match="forbidden"):
        parse_elf_object(
            make_elf(root=False, soname="libx.so", extra_dynamic=((tag, 0),)),
            root=False,
        )


@pytest.mark.parametrize("tag,value", [(DT_FLAGS, 1), (DT_FLAGS, 2), (DT_FLAGS, 4), (DT_FLAGS_1, 0x80), (DT_FLAGS_1, 0x800), (DT_FLAGS_1, 0x01000000)])
def test_forbidden_dynamic_flag_bits_reject(tag: int, value: int) -> None:
    with pytest.raises(ObjectClosureError, match="forbidden"):
        parse_elf_object(
            make_elf(root=False, soname="libx.so", extra_dynamic=((tag, value),)),
            root=False,
        )


@pytest.mark.parametrize(
    "root,soname,needed",
    [
        (False, b"lib/evil.so", ()),
        (False, b"lib\xff.so", ()),
        (True, None, (b"lib/evil.so",)),
        (True, None, (b"lib\xff.so",)),
        (True, None, (b"",)),
    ],
    ids=["soname-slash", "soname-nonascii", "needed-slash", "needed-nonascii", "needed-empty"],
)
def test_dynamic_names_are_safe_ascii_basenames(root: bool, soname, needed) -> None:
    with pytest.raises(ObjectClosureError, match="safe ASCII basename|length"):
        parse_elf_object(make_elf(root=root, soname=soname, needed=needed), root=root)


def test_resolution_missing_extra_ambiguous_and_missing_target_reject() -> None:
    root, objects, resolutions = graph_inputs()
    with pytest.raises(ObjectClosureError, match="resolution is missing"):
        build_valid(root_elf=root, resolved_objects=objects, resolutions=resolutions[1:])
    with pytest.raises(ObjectClosureError, match="unused extra edge"):
        build_valid(
            root_elf=root,
            resolved_objects=objects,
            resolutions=resolutions + (DependencyResolution(INTERP_PATH, "libc.so.6", LIBC_PATH),),
        )
    with pytest.raises(ObjectClosureError, match="ambiguous"):
        build_valid(
            root_elf=root,
            resolved_objects=objects,
            resolutions=resolutions + (resolutions[0],),
        )
    missing_objects = tuple(item for item in objects if item.canonical_path != LIBM_PATH)
    with pytest.raises(ObjectClosureError, match="missing object"):
        build_valid(root_elf=root, resolved_objects=missing_objects, resolutions=resolutions)


def test_resolution_soname_mismatch_and_root_target_reject() -> None:
    root, objects, resolutions = graph_inputs()
    mismatch = tuple(
        replace(edge, resolved_path=LIBC_PATH) if edge.requester_path == ROOT_PATH and edge.needed_name == "libm.so.6" else edge
        for edge in resolutions
    )
    with pytest.raises(ObjectClosureError, match="SONAME mismatch"):
        build_valid(root_elf=root, resolved_objects=objects, resolutions=mismatch)
    targets_root = tuple(
        replace(edge, resolved_path=ROOT_PATH) if edge.requester_path == ROOT_PATH and edge.needed_name == "libm.so.6" else edge
        for edge in resolutions
    )
    with pytest.raises(ObjectClosureError, match="missing object"):
        build_valid(root_elf=root, resolved_objects=objects, resolutions=targets_root)


def test_missing_interpreter_and_unreachable_extra_object_reject() -> None:
    root, objects, resolutions = graph_inputs()
    without_interp = tuple(item for item in objects if item.canonical_path != INTERP_PATH)
    with pytest.raises(ObjectClosureError, match="interpreter object is missing"):
        build_valid(root_elf=root, resolved_objects=without_interp, resolutions=resolutions)

    unused = ResolvedElfObject(
        f"{SYSTEM_DIR}/libunused.so",
        make_elf(root=False, soname="libunused.so"),
    )
    with pytest.raises(ObjectClosureError, match="unreachable extra object"):
        build_valid(root_elf=root, resolved_objects=objects + (unused,), resolutions=resolutions)


def test_interpreter_and_dependency_sonames_bind_exactly() -> None:
    root, objects, resolutions = graph_inputs()
    bad_interp = tuple(
        ResolvedElfObject(item.canonical_path, make_elf(root=False, soname="other-loader.so"))
        if item.canonical_path == INTERP_PATH else item
        for item in objects
    )
    with pytest.raises(ObjectClosureError, match="does not bind PT_INTERP"):
        build_valid(root_elf=root, resolved_objects=bad_interp, resolutions=resolutions)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ResolvedElfObject("relative/lib.so", b"x" * 64),
        lambda: ResolvedElfObject("/usr/lib/../lib/lib.so", b"x" * 64),
        lambda: ResolvedElfObject("/usr/lib/lib\N{SNOWMAN}.so", b"x" * 64),
        lambda: DependencyResolution("relative/app", "libx.so", "/usr/lib/libx.so"),
        lambda: DependencyResolution("/app", "../libx.so", "/usr/lib/libx.so"),
        lambda: DependencyResolution("/app", "lib/x.so", "/usr/lib/libx.so"),
        lambda: DependencyResolution("/app", "libx.so", "relative/libx.so"),
        lambda: ResolvedElfObject("/" + "a" * 4096, b"x" * 64),
        lambda: DependencyResolution("/app", "a" * 256, "/usr/lib/libx.so"),
    ],
    ids=["resolved-relative", "resolved-dotdot", "resolved-unicode", "requester-relative", "name-dotdot", "name-slash", "target-relative", "path-byte-cap", "name-byte-cap"],
)
def test_public_path_and_name_records_reject_noncanonical_values(factory) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("bad_root", ["fixture/app", "//fixture/app", "/fixture/../fixture/app", "/fixture/app/"])
def test_root_path_must_be_canonical_absolute(bad_root: str) -> None:
    with pytest.raises(ValueError, match="canonical absolute path"):
        build_valid(root_path=bad_root)


def test_interpreter_and_resolved_paths_stay_inside_policy() -> None:
    with pytest.raises(ObjectClosureError, match="interpreter is outside"):
        build_valid(interpreter_path="/opt/lib/ld-linux-x86-64.so.2")

    root, objects, resolutions = graph_inputs()
    moved = tuple(
        ResolvedElfObject("/opt/lib/libm.so.6", item.elf_bytes)
        if item.canonical_path == LIBM_PATH else item
        for item in objects
    )
    moved_edges = tuple(
        replace(edge, resolved_path="/opt/lib/libm.so.6") if edge.resolved_path == LIBM_PATH else edge
        for edge in resolutions
    )
    with pytest.raises(ObjectClosureError, match="outside policy"):
        build_valid(root_elf=root, resolved_objects=moved, resolutions=moved_edges)


def test_hwcaps_subdirectory_is_rejected_when_variants_are_declared_absent() -> None:
    root, objects, resolutions = graph_inputs()
    hwcaps_path = f"{SYSTEM_DIR}/glibc-hwcaps/x86-64-v3/libm.so.6"
    moved = tuple(
        ResolvedElfObject(hwcaps_path, item.elf_bytes)
        if item.canonical_path == LIBM_PATH else item
        for item in objects
    )
    moved_edges = tuple(
        replace(
            edge,
            requester_path=hwcaps_path if edge.requester_path == LIBM_PATH else edge.requester_path,
            resolved_path=hwcaps_path if edge.resolved_path == LIBM_PATH else edge.resolved_path,
        )
        for edge in resolutions
    )
    with pytest.raises(ObjectClosureError, match="outside policy|hwcaps"):
        build_valid(root_elf=root, resolved_objects=moved, resolutions=moved_edges)


@pytest.mark.parametrize(
    "changes",
    [
        {"image_sha256": "1" * 64},
        {"image_sha256": "sha256:" + "A" * 64},
        {"resolver_policy_sha256": "bad"},
        {"system_directories": []},
        {"system_directories": ()},
        {"system_directories": (SYSTEM_DIR, SYSTEM_DIR)},
        {"system_directories": ("relative",)},
        {"system_directories": tuple(f"/lib{i}" for i in range(17))},
        {"interpreter_request": "relative/ld.so"},
        {"interpreter_canonical_path": "/opt/lib/ld.so"},
        {"environment": [("LANG", "C")]},
        {"environment": (("TZ", "UTC"), ("LANG", "C"))},
        {"environment": (("LANG", "C"), ("LANG", "D"))},
        {"environment": (("LD_PRELOAD", "x"),)},
        {"environment": (("GLIBC_TUNABLES", "glibc.cpu.hwcaps=+x86-64-v3"),)},
        {
            "environment": (("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),),
        },
        {"glibc_tunables": "glibc.cpu.hwcaps=SHSTK"},
        {"glibc_tunables": 1},
        {
            "environment": (("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),),
            "glibc_tunables": "glibc.cpu.hwcaps=-SHSTK",
        },
        {"environment": (("1BAD", "x"),)},
        {"environment": (("LANG", "snowman-\N{SNOWMAN}"),)},
        {"environment": tuple((f"V{i:02d}", "x") for i in range(65))},
        {"cache_sha256": "3" * 64},
        {"cache_disabled": False},
        {"cache_disabled": 1},
        {"preload_absent": False},
        {"hwcaps_variants_absent": False},
    ],
    ids=[
        "mutable-image", "uppercase-image-digest", "resolver-digest", "directory-list",
        "empty-directories", "duplicate-directories", "relative-directory", "directory-cap",
        "relative-interpreter-request", "interpreter-outside-system-directories",
        "environment-list", "environment-order", "environment-duplicate", "ld-state",
        "glibc-tunables-unpinned-value", "glibc-tunables-missing-policy-pin",
        "glibc-tunables-missing-environment", "glibc-tunables-nonstring-policy-pin",
        "glibc-tunables-invalid-policy-pin",
        "environment-name", "environment-nonascii", "environment-entry-cap", "nonempty-cache",
        "cache-enabled", "cache-nonbool", "preload", "hwcaps",
    ],
)
def test_loader_policy_rejects_ambient_or_unbounded_state(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _policy(**changes)


def test_loader_policy_digest_binds_order_environment_and_empty_cache() -> None:
    first = _policy()
    second = _policy(system_directories=(SYSTEM_DIR, "/usr/lib"))
    third = _policy(environment=(("LANG", "POSIX"), ("TZ", "UTC")))
    empty = hashlib.sha256(b"").hexdigest()

    assert first.cache_sha256 == empty
    assert first.environment_sha256 != third.environment_sha256
    assert first.digest() != second.digest()
    assert first.digest() != third.digest()
    assert json.loads(first.canonical_bytes())["cache_disabled"] is True


def test_loader_policy_allows_only_exact_explicit_glibc_tunables_pin() -> None:
    policy = _policy(
        environment=(
            ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
            ("LANG", "C"),
        ),
        glibc_tunables="glibc.cpu.hwcaps=SHSTK",
    )

    payload = json.loads(policy.canonical_bytes())
    assert payload["glibc_tunables"] == "glibc.cpu.hwcaps=SHSTK"
    assert policy.environment_sha256 == hashlib.sha256(
        b'[["GLIBC_TUNABLES","glibc.cpu.hwcaps=SHSTK"],["LANG","C"]]'
    ).hexdigest()


@pytest.mark.parametrize(
    "value",
    [
        "",
        "glibc.cpu.hwcaps=+SHSTK",
        "glibc.cpu.hwcaps=-SHSTK",
        "glibc.cpu.hwcaps=SHSTK:",
        "glibc.cpu.hwcaps=SHSTK:glibc.malloc.check=0",
    ],
)
def test_loader_policy_rejects_every_other_glibc_tunables_value(value: str) -> None:
    with pytest.raises(ValueError, match="exact pinned value"):
        _policy(
            environment=(("GLIBC_TUNABLES", value),),
            glibc_tunables=value,
        )


@pytest.mark.parametrize("name", ["LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"])
def test_loader_policy_rejects_every_ld_namespace_entry(name: str) -> None:
    with pytest.raises(ValueError, match="loader-affecting state"):
        _policy(environment=((name, "x"),))


def test_loader_policy_accepts_only_explicit_exact_bind_now_profile() -> None:
    policy = _policy(
        environment=(
            ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
            ("LD_BIND_NOW", "1"),
        ),
        glibc_tunables="glibc.cpu.hwcaps=SHSTK",
        bind_now=True,
    )
    payload = json.loads(policy.canonical_bytes())

    assert policy.bind_now is True
    assert payload["bind_now"] is True
    assert payload["environment"][1] == ["LD_BIND_NOW", "1"]
    for value in ("", "0", "yes", "2"):
        with pytest.raises(ValueError, match="LD_BIND_NOW"):
            _policy(environment=(("LD_BIND_NOW", value),), bind_now=True)
    with pytest.raises(ValueError, match="explicit policy pin"):
        _policy(environment=(("LD_BIND_NOW", "1"),), bind_now=False)
    with pytest.raises(ValueError, match="explicit policy pin"):
        _policy(bind_now=True)
    for value in (1, "1", None):
        with pytest.raises(ValueError, match="exact boolean"):
            _policy(bind_now=value)


def test_calibrated_loader_policy_serializer_matches_durable_pin() -> None:
    policy = LoaderResolutionPolicy(
        image_sha256=(
            "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
        ),
        resolver_policy_sha256=(
            "2771f605c0f321d683dca3d020ef819a81fe868fb4b6f8c3f5adeb635e77007f"
        ),
        system_directories=(SYSTEM_DIR,),
        interpreter_request=INTERP_REQUEST,
        interpreter_canonical_path=INTERP_PATH,
        environment=(),
    )

    assert policy.digest() == (
        "6af7247f54545b1fc75ac18b32cbc955543604e6214daec11127966a0f881cc4"
    )
    payload = json.loads(policy.canonical_bytes())
    assert payload["hwcaps_variants_absent"] is True
    assert "glibc_tunables" not in payload

    live_policy = replace(
        policy,
        environment=(("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),),
        glibc_tunables="glibc.cpu.hwcaps=SHSTK",
    )
    assert live_policy.digest() == (
        "87f9fb2fd5fe502f799ec9a3d3f3877430e26e0272ffa22ad69d515954994137"
    )
    assert json.loads(live_policy.canonical_bytes())["glibc_tunables"] == (
        "glibc.cpu.hwcaps=SHSTK"
    )


def test_policy_subclass_cannot_override_bound_digest() -> None:
    class HostilePolicy(LoaderResolutionPolicy):
        def digest(self) -> str:
            return "f" * 64

    policy = _policy()
    hostile = HostilePolicy(
        policy.image_sha256,
        policy.resolver_policy_sha256,
        policy.system_directories,
        policy.interpreter_request,
        policy.interpreter_canonical_path,
        policy.environment,
    )
    with pytest.raises(ObjectClosureError, match="policy must be"):
        build_valid(policy=hostile)


def test_loader_environment_aggregate_byte_cap_rejects() -> None:
    with pytest.raises(ValueError, match="environment exceeds"):
        _policy(environment=(("A", "x" * 32_769), ("B", "y" * 32_769)))


def test_public_record_and_graph_capacity_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="capacity"):
        ResolvedElfObject("/usr/lib/libx.so", b"x" * 63)

    root, objects, resolutions = graph_inputs()
    monkeypatch.setattr(closure, "_MAX_OBJECTS", 4)
    with pytest.raises(ObjectClosureError, match="resolved objects exceeds|object closure input exceeds"):
        build_valid(root_elf=root, resolved_objects=objects, resolutions=resolutions)


def test_edge_total_and_per_object_dependency_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    root, objects, resolutions = graph_inputs()
    monkeypatch.setattr(closure, "_MAX_EDGES", 7)
    with pytest.raises(ObjectClosureError, match="hard capacity"):
        build_valid(root_elf=root, resolved_objects=objects, resolutions=resolutions)

    monkeypatch.setattr(closure, "_MAX_EDGES", 256)
    monkeypatch.setattr(closure, "_MAX_DEPENDENCIES_PER_OBJECT", 2)
    with pytest.raises(ObjectClosureError, match="duplicate or excessive"):
        parse_elf_object(
            make_elf(root=True, needed=("liba.so", "libb.so", "libc.so")),
            root=True,
        )


def test_program_dynamic_and_total_byte_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(closure, "_MAX_PROGRAM_HEADERS", 2)
    with pytest.raises(ObjectClosureError, match="program header table"):
        parse_elf_object(make_elf(root=True), root=True)

    monkeypatch.setattr(closure, "_MAX_PROGRAM_HEADERS", 256)
    monkeypatch.setattr(closure, "_MAX_DYNAMIC_ENTRIES", 2)
    with pytest.raises(ObjectClosureError, match="dynamic|entry capacity"):
        parse_elf_object(make_elf(root=True), root=True)

    monkeypatch.setattr(closure, "_MAX_DYNAMIC_ENTRIES", 4096)
    monkeypatch.setattr(closure, "_MAX_TOTAL_ELF_BYTES", ELF_SIZE * 4)
    with pytest.raises(ObjectClosureError, match="total byte capacity"):
        build_valid()


def test_byte_tamper_changes_bound_object_and_manifest_digest() -> None:
    root, objects, resolutions = graph_inputs()
    original = build_valid(root_elf=root, resolved_objects=objects, resolutions=resolutions)
    tampered = bytearray(next(item.elf_bytes for item in objects if item.canonical_path == LIBM_PATH))
    tampered[-1] ^= 1
    changed_objects = tuple(
        ResolvedElfObject(item.canonical_path, bytes(tampered))
        if item.canonical_path == LIBM_PATH else item
        for item in objects
    )
    changed = build_valid(root_elf=root, resolved_objects=changed_objects, resolutions=resolutions)

    original_libm = next(item for item in original.objects if item.canonical_path == LIBM_PATH)
    changed_libm = next(item for item in changed.objects if item.canonical_path == LIBM_PATH)
    assert original_libm.sha256 != changed_libm.sha256
    assert original.digest() != changed.digest()


def test_manifest_edge_and_order_tamper_fail_validation() -> None:
    manifest = build_valid()
    with pytest.raises(ValueError, match="exactly cover"):
        replace(manifest, edges=manifest.edges[:-1])
    bad_edge = ClosureEdge(0, 0, manifest.edges[0].needed_name, 1)
    with pytest.raises(ValueError, match="mismatched"):
        replace(manifest, edges=(bad_edge,) + manifest.edges[1:])
    with pytest.raises(ValueError, match="ordering"):
        replace(manifest, objects=(manifest.objects[1], manifest.objects[0], *manifest.objects[2:]))


def test_policy_and_manifest_dataclasses_reject_truthy_non_boolean_tamper() -> None:
    policy = _policy()
    with pytest.raises(ValueError, match="fail closed"):
        replace(policy, preload_absent=1)
    manifest = build_valid()
    with pytest.raises(ValueError, match="fail-closed"):
        replace(manifest, hwcaps_variants_absent=1)
    with pytest.raises(ValueError, match="schema/backend"):
        replace(manifest, schema_version=True)
    with pytest.raises(ValueError, match="ordering"):
        replace(manifest, interpreter_index=True)
    with pytest.raises(ValueError, match="image id"):
        replace(manifest, image_sha256=None)  # type: ignore[arg-type]
