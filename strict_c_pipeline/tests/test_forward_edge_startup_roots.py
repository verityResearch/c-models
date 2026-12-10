"""Adversarial tests for pure held-byte ELF startup-root extraction."""

from __future__ import annotations

import builtins
from dataclasses import replace
import hashlib
import json
import struct

import pytest

from src.verification import forward_edge_startup_roots as startup
from src.verification.forward_edge_object_closure import (
    DependencyResolution,
    ExecutableLoadSegment,
    LoaderResolutionPolicy,
    ObjectClosureManifest,
    ResolvedElfObject,
    build_object_closure,
)
from src.verification.forward_edge_startup_roots import (
    BACKEND,
    SCHEMA_VERSION,
    LifecycleRoot,
    StartupRootError,
    StartupRootManifest,
    extract_startup_roots,
)


ROOT_PATH = "/fixture/app"
INTERP_REQUEST = "/lib64/ld-linux-x86-64.so.2"
SYSTEM_DIR = "/usr/lib/x86_64-linux-gnu"
INTERP_PATH = f"{SYSTEM_DIR}/ld-linux-x86-64.so.2"
DEPENDENCY_PATH = f"{SYSTEM_DIR}/libdep.so.1"

PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PF_X = 1
PF_R = 4
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_INIT = 12
DT_SONAME = 14
DT_INIT_ARRAY = 25
DT_INIT_ARRAYSZ = 27
DT_PREINIT_ARRAY = 32
DT_PREINIT_ARRAYSZ = 33

PHOFF = 64
PHENT = 56
DYNAMIC_OFFSET = 0x300
INTERP_OFFSET = 0x500
STRTAB_OFFSET = 0x600
ELF_SIZE = 0x1000
FILE_BACKED_SIZE = 0x900

ROOT_BASE = 0x400000
ROOT_ENTRY = ROOT_BASE + 0x100
ROOT_INIT = ROOT_BASE + 0x140
ROOT_PREINIT = ROOT_BASE + 0x150
ROOT_INIT_ARRAY_TARGET = ROOT_BASE + 0x160
INTERP_ENTRY = 0x120
DEPENDENCY_ENTRY = 0x110
DEPENDENCY_INIT = 0x130
DEPENDENCY_INIT_ARRAY_TARGET = 0x180

ROOT_TAGS = (
    (DT_INIT, ROOT_INIT),
    (DT_PREINIT_ARRAY, ROOT_BASE + 0x800),
    (DT_PREINIT_ARRAYSZ, 16),
    (DT_INIT_ARRAY, ROOT_BASE + 0x820),
    (DT_INIT_ARRAYSZ, 8),
)
INTERP_TAGS = (
    (DT_INIT, 0x140),
    (DT_INIT_ARRAY, 0x800),
    (DT_INIT_ARRAYSZ, 8),
)
DEPENDENCY_TAGS = (
    (DT_INIT, DEPENDENCY_INIT),
    (DT_INIT_ARRAY, 0x820),
    (DT_INIT_ARRAYSZ, 16),
)


def _make_elf(
    *,
    root: bool,
    entry: int,
    soname: str | None,
    needed: tuple[str, ...] = (),
    startup_tags: tuple[tuple[int, int], ...] = (),
    arrays: tuple[tuple[int, tuple[int, ...]], ...] = (),
) -> bytes:
    base = ROOT_BASE if root else 0
    strings = bytearray(b"\0")

    def add_string(value: str) -> int:
        offset = len(strings)
        strings.extend(value.encode("ascii"))
        strings.append(0)
        return offset

    soname_offset = add_string(soname) if soname is not None else None
    needed_offsets = tuple(add_string(value) for value in needed)
    entries: list[tuple[int, int]] = [
        (DT_STRTAB, base + STRTAB_OFFSET),
        (DT_STRSZ, len(strings)),
    ]
    if soname_offset is not None:
        entries.append((DT_SONAME, soname_offset))
    entries.extend((DT_NEEDED, offset) for offset in needed_offsets)
    entries.extend(startup_tags)
    entries.extend(((DT_NULL, 0), (DT_NULL, 0)))

    headers = [
        (PT_LOAD, PF_R | PF_X, 0, base, FILE_BACKED_SIZE, ELF_SIZE, 0x1000),
    ]
    if root:
        encoded_interp = INTERP_REQUEST.encode("ascii") + b"\0"
        headers.append(
            (
                PT_INTERP,
                PF_R,
                INTERP_OFFSET,
                base + INTERP_OFFSET,
                len(encoded_interp),
                len(encoded_interp),
                1,
            )
        )
    dynamic_size = len(entries) * 16
    headers.append(
        (
            PT_DYNAMIC,
            PF_R,
            DYNAMIC_OFFSET,
            base + DYNAMIC_OFFSET,
            dynamic_size,
            dynamic_size,
            8,
        )
    )
    assert PHOFF + PHENT * len(headers) < DYNAMIC_OFFSET
    assert DYNAMIC_OFFSET + dynamic_size < INTERP_OFFSET

    data = bytearray(ELF_SIZE)
    data[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        data,
        16,
        2 if root else 3,
        62,
        1,
        entry,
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
    for index, fields in enumerate(headers):
        kind, flags, offset, address, file_size, memory_size, alignment = fields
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
            alignment,
        )
    if root:
        data[INTERP_OFFSET : INTERP_OFFSET + len(encoded_interp)] = encoded_interp
    for index, (tag, value) in enumerate(entries):
        struct.pack_into("<qQ", data, DYNAMIC_OFFSET + index * 16, tag, value)
    data[STRTAB_OFFSET : STRTAB_OFFSET + len(strings)] = strings
    for virtual_address, values in arrays:
        offset = virtual_address - base
        for ordinal, value in enumerate(values):
            struct.pack_into("<Q", data, offset + ordinal * 8, value)
    return bytes(data)


def _policy() -> LoaderResolutionPolicy:
    return LoaderResolutionPolicy(
        image_sha256="sha256:" + "1" * 64,
        resolver_policy_sha256="2" * 64,
        system_directories=(SYSTEM_DIR,),
        interpreter_request=INTERP_REQUEST,
        interpreter_canonical_path=INTERP_PATH,
        environment=(("LANG", "C"),),
    )


def _fixture(
    *,
    root_tags: tuple[tuple[int, int], ...] = ROOT_TAGS,
    root_arrays: tuple[tuple[int, tuple[int, ...]], ...] = (
        (ROOT_BASE + 0x800, (ROOT_PREINIT, 0)),
        (ROOT_BASE + 0x820, (ROOT_INIT_ARRAY_TARGET,)),
    ),
    interp_tags: tuple[tuple[int, int], ...] = INTERP_TAGS,
    interp_arrays: tuple[tuple[int, tuple[int, ...]], ...] = (
        (0x800, (0x150,)),
    ),
    dependency_tags: tuple[tuple[int, int], ...] = DEPENDENCY_TAGS,
    dependency_arrays: tuple[tuple[int, tuple[int, ...]], ...] = (
        (0x820, (0, DEPENDENCY_INIT_ARRAY_TARGET)),
    ),
    root_entry: int = ROOT_ENTRY,
) -> tuple[ObjectClosureManifest, tuple[bytes, ...]]:
    root = _make_elf(
        root=True,
        entry=root_entry,
        soname=None,
        needed=("libdep.so.1",),
        startup_tags=root_tags,
        arrays=root_arrays,
    )
    interpreter = _make_elf(
        root=False,
        entry=INTERP_ENTRY,
        soname="ld-linux-x86-64.so.2",
        startup_tags=interp_tags,
        arrays=interp_arrays,
    )
    dependency = _make_elf(
        root=False,
        entry=DEPENDENCY_ENTRY,
        soname="libdep.so.1",
        startup_tags=dependency_tags,
        arrays=dependency_arrays,
    )
    manifest = build_object_closure(
        ROOT_PATH,
        root,
        interpreter_path=INTERP_PATH,
        resolved_objects=(
            ResolvedElfObject(INTERP_PATH, interpreter),
            ResolvedElfObject(DEPENDENCY_PATH, dependency),
        ),
        resolutions=(
            DependencyResolution(ROOT_PATH, "libdep.so.1", DEPENDENCY_PATH),
        ),
        policy=_policy(),
    )
    by_path = {
        ROOT_PATH: root,
        INTERP_PATH: interpreter,
        DEPENDENCY_PATH: dependency,
    }
    return manifest, tuple(by_path[item.canonical_path] for item in manifest.objects)


def test_exact_lifecycle_roles_emit_only_legitimate_roots_and_bind_ignored_metadata() -> None:
    manifest, held = _fixture()
    result = extract_startup_roots(manifest, held)

    assert type(result) is StartupRootManifest
    assert result.schema_version == SCHEMA_VERSION
    assert result.backend == BACKEND
    assert result.image_sha256 == manifest.image_sha256
    assert result.object_closure_sha256 == manifest.digest()
    assert [item.role for item in result.objects] == [
        "root",
        "interpreter",
        "dependency",
    ]
    assert {
        (item.object_index, item.source_kind, item.target_virtual_address)
        for item in result.roots
    } == {
        (0, "elf_entry", ROOT_ENTRY),
        (0, "dt_init", ROOT_INIT),
        (0, "preinit_array_slot", ROOT_PREINIT),
        (0, "init_array_slot", ROOT_INIT_ARRAY_TARGET),
        (1, "elf_entry", INTERP_ENTRY),
        (2, "dt_init", DEPENDENCY_INIT),
        (2, "init_array_slot", DEPENDENCY_INIT_ARRAY_TARGET),
    }
    # Interpreter constructors and dependency e_entry remain evidence, not roots.
    assert result.objects[1].entry_word.value == INTERP_ENTRY
    assert {item.name for item in result.objects[1].startup_tags} == {
        "dt_init",
        "dt_init_array",
        "dt_init_arraysz",
    }
    assert result.objects[1].init_array_slots[0].source_word.value == 0x150
    assert result.objects[2].entry_word.value == DEPENDENCY_ENTRY
    assert all(item.target_virtual_address != DEPENDENCY_ENTRY for item in result.roots)


def test_zero_array_slots_are_preserved_with_exact_word_digest_but_not_roots() -> None:
    manifest, held = _fixture()
    result = extract_startup_roots(manifest, held)

    root_zero = result.objects[0].preinit_array_slots[1]
    dependency_zero = result.objects[2].init_array_slots[0]
    zero_digest = hashlib.sha256(struct.pack("<Q", 0)).hexdigest()
    assert root_zero.source_word.value == dependency_zero.source_word.value == 0
    assert root_zero.source_word.raw_sha256 == zero_digest
    assert dependency_zero.source_word.raw_sha256 == zero_digest
    assert root_zero.source_word.file_offset == 0x808
    assert dependency_zero.source_word.file_offset == 0x820
    assert all(item.target_virtual_address != 0 for item in result.roots)


def test_every_root_binds_the_exact_held_source_word() -> None:
    manifest, held = _fixture()
    result = extract_startup_roots(manifest, held)

    for root in result.roots:
        word = held[root.object_index][root.source_file_offset : root.source_file_offset + 8]
        assert len(word) == 8
        assert struct.unpack("<Q", word)[0] == root.target_virtual_address
        assert hashlib.sha256(word).hexdigest() == root.source_word_sha256
    entry = next(
        item for item in result.roots if item.object_index == 0 and item.source_kind == "elf_entry"
    )
    assert entry.source_file_offset == 24


def test_manifest_is_canonical_deterministic_and_explicitly_non_authoritative() -> None:
    manifest, held = _fixture()
    first = extract_startup_roots(manifest, held)
    second = extract_startup_roots(manifest, held)

    assert first.roots == tuple(sorted(first.roots))
    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.digest() == second.digest()
    assert hashlib.sha256(first.canonical_bytes()).hexdigest() == first.digest()
    payload = json.loads(first.canonical_bytes())
    assert payload["immutable_image_bound"] is True
    assert payload["object_closure_bound"] is True
    assert payload["held_object_bytes_bound"] is True
    assert payload["lifecycle_roles_enforced"] is True
    assert payload["snapshot_only"] is True
    assert payload["relocations_applied"] is False
    assert payload["startup_roots_complete"] is False
    assert payload["runtime_history_bound"] is False
    assert payload["verifier_authority"] is False
    assert payload["rollout_authority"] is False
    assert payload["non_authoritative"] is True


def test_extractor_opens_no_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, held = _fixture()

    def forbidden_open(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("startup-root extraction must not open paths")

    monkeypatch.setattr(builtins, "open", forbidden_open)
    assert extract_startup_roots(manifest, held).roots


@pytest.mark.parametrize(
    "root_tags",
    [
        ROOT_TAGS + ((DT_INIT, ROOT_INIT + 1),),
        tuple(item for item in ROOT_TAGS if item[0] != DT_PREINIT_ARRAYSZ),
        tuple(item for item in ROOT_TAGS if item[0] != DT_INIT_ARRAY),
        tuple(
            (tag, 7 if tag == DT_INIT_ARRAYSZ else value)
            for tag, value in ROOT_TAGS
        ),
        tuple(
            (tag, 8 * 4097 if tag == DT_INIT_ARRAYSZ else value)
            for tag, value in ROOT_TAGS
        ),
    ],
    ids=[
        "duplicate-init",
        "preinit-missing-size",
        "init-missing-address",
        "misaligned-array-size",
        "excessive-array-size",
    ],
)
def test_duplicate_incomplete_and_unbounded_startup_tags_fail_closed(
    root_tags: tuple[tuple[int, int], ...],
) -> None:
    manifest, held = _fixture(root_tags=root_tags)
    with pytest.raises(StartupRootError, match="duplicate|incomplete|misaligned|capacity"):
        extract_startup_roots(manifest, held)


@pytest.mark.parametrize(
    "changes",
    [
        {"root_entry": ROOT_BASE + 0x950},
        {
            "root_tags": tuple(
                (tag, ROOT_BASE + 0x950 if tag == DT_INIT else value)
                for tag, value in ROOT_TAGS
            )
        },
        {
            "root_arrays": (
                (ROOT_BASE + 0x800, (ROOT_BASE + 0x950, 0)),
                (ROOT_BASE + 0x820, (ROOT_INIT_ARRAY_TARGET,)),
            )
        },
    ],
    ids=["entry", "dt-init", "array-slot"],
)
def test_targets_in_executable_memory_but_not_file_bytes_fail_closed(
    changes: dict[str, object],
) -> None:
    manifest, held = _fixture(**changes)  # type: ignore[arg-type]
    with pytest.raises(StartupRootError, match="file-backed executable"):
        extract_startup_roots(manifest, held)


def test_array_storage_must_be_one_exact_file_backed_load() -> None:
    tags = tuple(
        (tag, ROOT_BASE + 0x950 if tag == DT_INIT_ARRAY else value)
        for tag, value in ROOT_TAGS
    )
    manifest, held = _fixture(root_tags=tags)
    with pytest.raises(StartupRootError, match="file-backed PT_LOAD"):
        extract_startup_roots(manifest, held)


@pytest.mark.parametrize("role", ["interpreter", "dependency"])
def test_preinit_array_tags_are_rejected_outside_root_executable(role: str) -> None:
    preinit_tags = (
        (DT_PREINIT_ARRAY, 0x840),
        (DT_PREINIT_ARRAYSZ, 8),
    )
    kwargs: dict[str, object]
    if role == "interpreter":
        kwargs = {
            "interp_tags": INTERP_TAGS + preinit_tags,
            "interp_arrays": ((0x800, (0x150,)), (0x840, (0x170,))),
        }
    else:
        kwargs = {
            "dependency_tags": DEPENDENCY_TAGS + preinit_tags,
            "dependency_arrays": (
                (0x820, (0, DEPENDENCY_INIT_ARRAY_TARGET)),
                (0x840, (0x170,)),
            ),
        }
    manifest, held = _fixture(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(StartupRootError, match="PREINIT_ARRAY"):
        extract_startup_roots(manifest, held)


def test_held_byte_replacement_reordering_and_exact_container_types_fail_closed() -> None:
    manifest, held = _fixture()
    mutated = bytearray(held[0])
    mutated[0x880] ^= 1

    with pytest.raises(StartupRootError, match="identity"):
        extract_startup_roots(manifest, (bytes(mutated), *held[1:]))
    with pytest.raises(StartupRootError, match="identity"):
        extract_startup_roots(manifest, (held[1], held[0], held[2]))
    with pytest.raises(TypeError, match="exact bytes tuple"):
        extract_startup_roots(manifest, list(held))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact bytes tuple"):
        extract_startup_roots(manifest, (bytearray(held[0]), *held[1:]))  # type: ignore[arg-type]


def test_total_held_byte_cap_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, held = _fixture()
    monkeypatch.setattr(startup, "MAX_TOTAL_ELF_BYTES", sum(map(len, held)) - 1)
    with pytest.raises(StartupRootError, match="total hard capacity"):
        extract_startup_roots(manifest, held)


def test_manifest_segment_metadata_must_match_held_elf() -> None:
    manifest, held = _fixture()
    root = manifest.objects[0]
    segment = root.executable_segments[0]
    forged_root = replace(
        root,
        executable_segments=(
            ExecutableLoadSegment(
                segment.virtual_address,
                segment.memory_size,
                segment.file_offset,
                segment.file_size - 1,
                segment.alignment,
            ),
        ),
    )
    forged_manifest = replace(manifest, objects=(forged_root, *manifest.objects[1:]))

    with pytest.raises(StartupRootError, match="metadata differs"):
        extract_startup_roots(forged_manifest, held)


@pytest.mark.parametrize(
    ("surface", "value"),
    [
        ("snapshot_only", False),
        ("cache_disabled", False),
        ("dependency_role", "interpreter"),
        ("objects_shape", (object(),)),
    ],
)
def test_pre_extraction_closure_state_mutation_fails_closed(
    surface: str,
    value: object,
) -> None:
    manifest, held = _fixture()
    if surface == "dependency_role":
        object.__setattr__(manifest.objects[2], "role", value)
    elif surface == "objects_shape":
        object.__setattr__(manifest, "objects", value)
    else:
        object.__setattr__(manifest, surface, value)

    with pytest.raises(StartupRootError, match="state revalidation"):
        extract_startup_roots(manifest, held)


@pytest.mark.parametrize("surface", ["control", "root", "closure", "flags"])
def test_nested_or_flag_mutation_breaks_the_held_byte_state_seal(surface: str) -> None:
    manifest, held = _fixture()
    result = extract_startup_roots(manifest, held)
    if surface == "control":
        object.__setattr__(result.objects[2].entry_word, "value", DEPENDENCY_ENTRY + 1)
    elif surface == "root":
        object.__setattr__(result.roots[0], "target_virtual_address", ROOT_ENTRY + 1)
    elif surface == "closure":
        object.__setattr__(result._object_manifest.objects[2], "role", "interpreter")
    else:
        object.__setattr__(result, "verifier_authority", True)

    with pytest.raises(StartupRootError, match="stale|rebuild"):
        result.canonical_bytes()
    with pytest.raises(StartupRootError, match="stale|rebuild"):
        result.digest()


def test_result_constructor_rejects_wrong_provenance_token() -> None:
    manifest, held = _fixture()
    result = extract_startup_roots(manifest, held)
    with pytest.raises(TypeError, match="extractor-minted"):
        StartupRootManifest(
            object(),
            object_manifest=manifest,
            held_elf_bytes=held,
            objects=result.objects,
            roots=result.roots,
        )
    with pytest.raises(ValueError):
        LifecycleRoot(0, "fake_ret_root", 0, ROOT_ENTRY, 24, "0" * 64)
