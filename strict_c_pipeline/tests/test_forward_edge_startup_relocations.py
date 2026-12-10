"""Adversarial tests for held-byte startup relocation resolution."""

from __future__ import annotations

import builtins
from collections import Counter
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Callable

import pytest

from src.verification import forward_edge_startup_relocations as relocation
from src.verification.forward_edge_live_object_policy import (
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_object_closure import (
    LoaderResolutionPolicy,
    ResolvedElfObject,
    build_object_closure,
)
from src.verification.forward_edge_startup_relocations import (
    BACKEND,
    OrdinaryFunctionResolutionAttempt,
    ResolvedExecutableInterposition,
    ResolvedGuardedJumpTable,
    ResolvedIfuncDefinition,
    SCHEMA_VERSION,
    StartupRelocationError,
    StartupRelocationManifest,
    held_relocation_overlaps,
    resolve_ifunc_definition,
    resolve_ifunc_definitions,
    resolve_ordinary_function_attempts,
    resolve_ordinary_function_symbol,
    resolve_ordinary_function_symbols,
    resolve_executable_interpositions,
    resolve_guarded_jump_tables,
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots


PINNED_APP = Path("/tmp/cmodels-d8i-inspect/app")
PINNED_CONFINED_APP = Path("/tmp/cmodels-g6j-inspect/app")


def _pinned_startup(*, eager: bool = False):
    policy = (
        make_phase1d5_eager_safe_fixture_live_object_policy()
        if eager
        else make_phase1d4_safe_fixture_live_object_policy()
    )
    manifest = policy.manifest
    if not PINNED_APP.is_file():
        pytest.skip("pinned D8I safe-fixture app is unavailable")
    held = (PINNED_APP.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes() for item in manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or relocation._sha(raw) != item.sha256
        for raw, item in zip(held, manifest.objects)
    ):
        pytest.skip("host objects differ from the pinned D8I closure")
    return extract_startup_roots(manifest, held)


def test_pinned_five_object_replay_resolves_fourteen_exact_roots() -> None:
    result = resolve_startup_relocations(_pinned_startup())

    assert result.schema_version == SCHEMA_VERSION
    assert result.backend == BACKEND
    assert result.lookup_scope == (0, 2, 4, 3, 1)
    assert len(result.objects) == 5
    assert len(result.roots) == 14
    assert Counter(item.source_object_index for item in result.roots) == {
        0: 6,
        1: 1,
        2: 2,
        3: 2,
        4: 3,
    }
    assert result.digest() == (
        "ef3e0a2af73dd208a47386cd2ca003577bfc68b6f740271d4e1e9a8f926a2765"
    )


def test_eager_replay_remints_lineage_without_changing_held_semantics() -> None:
    historical_startup = _pinned_startup()
    eager_startup = _pinned_startup(eager=True)
    historical = resolve_startup_relocations(historical_startup)
    eager = resolve_startup_relocations(eager_startup)

    assert historical_startup.digest() == (
        "fdd2b9ba4386b3e7f21847ca3a1b26cad4c272c5dbcf3adc98193ba9bf595da8"
    )
    assert eager_startup.digest() == (
        "0a16628f6a26fad99566e90d7308e23ea4f96c01c17631b695653b9bf7809111"
    )
    assert eager.digest() == (
        "d20beab5a74ebc870b958f77b7551910981a16dc023b642d648bc52a28a6a2f8"
    )
    assert eager_startup.object_closure_sha256 != (
        historical_startup.object_closure_sha256
    )
    assert eager_startup.objects == historical_startup.objects
    assert eager_startup.roots == historical_startup.roots
    assert eager.objects == historical.objects
    assert eager.roots == historical.roots
    assert eager.lookup_scope == historical.lookup_scope


def test_pinned_relocation_classes_and_hidden_version_are_exact() -> None:
    result = resolve_startup_relocations(_pinned_startup())
    by_source = {
        (item.source_object_index, item.source_kind, item.source_ordinal): item
        for item in result.roots
    }

    assert by_source[(2, "init_array_slot", 0)].resolution_kind == "relr_relative"
    assert by_source[(3, "init_array_slot", 0)].resolution_kind == "relr_relative"
    assert by_source[(3, "init_array_slot", 1)].resolution_kind == "relr_relative"
    relative = by_source[(4, "init_array_slot", 1)]
    assert relative.resolution_kind == "rela_relative"
    assert relative.target_virtual_address == 0x5B10

    resolved = by_source[(4, "init_array_slot", 0)]
    assert resolved.resolution_kind == "rela_versioned_symbol"
    assert resolved.source_file_offset == 0x2BD90
    assert resolved.target_object_index == 4
    assert resolved.target_virtual_address == 0x4970
    assert resolved.symbol is not None
    assert resolved.symbol.name == "__cpu_indicator_init"
    assert resolved.symbol.version_name == "GCC_4.8.0"
    assert resolved.symbol.version_hidden is True
    assert resolved.symbol.definition_symbol_index == 123


def test_manifest_flags_keep_every_broader_authority_false() -> None:
    result = resolve_startup_relocations(_pinned_startup())

    assert result.held_relocations_bound is True
    assert result.symbol_versions_bound is True
    assert result.startup_roots_complete is True
    assert result.startup_source_relocations_complete is True
    assert result.global_relocations_complete is False
    assert result.ifunc_results_bound is False
    assert result.got_runtime_state_bound is False
    assert result.complete_decoder_graph is False
    assert result.live_collector_provenance_bound is False
    assert result.runtime_history_bound is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True


def test_manifest_is_deterministic_and_opens_no_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    startup = _pinned_startup()
    first = resolve_startup_relocations(startup)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("relocation resolver must use retained bytes only")

    monkeypatch.setattr(builtins, "open", forbidden)
    second = resolve_startup_relocations(startup)
    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.digest() == second.digest()


def test_require_held_closure_returns_exact_revalidated_inputs() -> None:
    result = resolve_startup_relocations(_pinned_startup())

    object_manifest, held_elf_bytes = result.require_held_closure()
    deadline_manifest, deadline_bytes = result.require_held_closure(
        deadline_monotonic=relocation.time.monotonic() + 30
    )

    assert object_manifest is result._startup._object_manifest
    assert held_elf_bytes is result._startup._held_elf_bytes
    assert deadline_manifest is object_manifest
    assert deadline_bytes is held_elf_bytes
    assert object_manifest.digest() == result.object_closure_sha256
    assert tuple(relocation._sha(raw) for raw in held_elf_bytes) == tuple(
        item.sha256 for item in object_manifest.objects
    )


@pytest.mark.parametrize(
    "deadline",
    (True, float("nan"), float("inf"), "not-a-deadline"),
)
def test_require_held_closure_rejects_malformed_deadline(
    deadline: object,
) -> None:
    result = resolve_startup_relocations(_pinned_startup())
    with pytest.raises(ValueError, match="deadline_monotonic must be finite"):
        result.require_held_closure(deadline_monotonic=deadline)  # type: ignore[arg-type]


def test_require_held_closure_rejects_expired_deadline_before_source_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = resolve_startup_relocations(_pinned_startup())
    monkeypatch.setattr(
        StartupRelocationManifest,
        "canonical_bytes",
        lambda _self: pytest.fail("expired accessor revalidated its source"),
    )
    with pytest.raises(StartupRelocationError, match="deadline expired"):
        result.require_held_closure(deadline_monotonic=0.0)


def test_require_held_closure_rejects_deadline_expiry_mid_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = resolve_startup_relocations(_pinned_startup())
    real_sha256 = relocation.hashlib.sha256
    updates = 0

    class DeadlineHasher:
        def __init__(self) -> None:
            self._inner = real_sha256()

        def update(self, raw: object) -> None:
            nonlocal updates
            self._inner.update(raw)  # type: ignore[arg-type]
            updates += 1

        def hexdigest(self) -> str:
            return self._inner.hexdigest()

    def sha256(raw: object = b""):
        if raw:
            return real_sha256(raw)  # type: ignore[arg-type]
        return DeadlineHasher()

    monkeypatch.setattr(relocation, "_HELD_CLOSURE_HASH_CHUNK_BYTES", 1)
    monkeypatch.setattr(relocation.hashlib, "sha256", sha256)
    monkeypatch.setattr(
        relocation.time,
        "monotonic",
        lambda: 2.0 if updates else 0.0,
    )
    with pytest.raises(StartupRelocationError, match="deadline expired"):
        result.require_held_closure(deadline_monotonic=1.0)
    assert updates == 1


def test_require_held_closure_rejects_stale_nested_inputs() -> None:
    result = resolve_startup_relocations(_pinned_startup())
    object.__setattr__(result._startup, "_held_elf_bytes", (b"stale",))
    with pytest.raises((StartupRelocationError, ValueError), match="held|stale"):
        result.require_held_closure()

    result = resolve_startup_relocations(_pinned_startup())
    object.__setattr__(result._startup._object_manifest.objects[0], "size", 1)
    with pytest.raises((StartupRelocationError, ValueError), match="stale|identity"):
        result.require_held_closure()


def test_require_held_closure_rejects_manifest_subclasses() -> None:
    class DerivedStartupRelocationManifest(StartupRelocationManifest):
        pass

    result = resolve_startup_relocations(_pinned_startup())
    derived = object.__new__(DerivedStartupRelocationManifest)
    for field_name in result.__slots__:
        if field_name != "__weakref__":
            object.__setattr__(derived, field_name, getattr(result, field_name))

    with pytest.raises(TypeError, match="exact StartupRelocationManifest"):
        derived.require_held_closure()


def test_require_held_closure_rejects_exact_class_copy_and_full_morph() -> None:
    first = resolve_startup_relocations(_pinned_startup())
    copied = object.__new__(StartupRelocationManifest)
    for field_name in first.__slots__:
        if field_name != "__weakref__":
            object.__setattr__(copied, field_name, getattr(first, field_name))
    with pytest.raises(StartupRelocationError, match="mint"):
        copied.require_held_closure()

    second = resolve_startup_relocations(_pinned_startup())
    for field_name in first.__slots__:
        if field_name != "__weakref__":
            object.__setattr__(second, field_name, getattr(first, field_name))
    with pytest.raises(StartupRelocationError, match="mint|provenance"):
        second.require_held_closure()


def test_require_held_closure_rejects_equal_value_startup_splice() -> None:
    first = resolve_startup_relocations(_pinned_startup())
    second = resolve_startup_relocations(_pinned_startup())
    assert first._startup is not second._startup
    assert first._startup.digest() == second._startup.digest()

    object.__setattr__(first, "_startup", second._startup)
    with pytest.raises(StartupRelocationError, match="mint"):
        first.require_held_closure()


def test_require_held_closure_rejects_after_validation_source_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = resolve_startup_relocations(_pinned_startup())
    replacement = resolve_startup_relocations(_pinned_startup())
    original = StartupRelocationManifest.canonical_bytes

    def swap_after_validation(self: StartupRelocationManifest) -> bytes:
        canonical = original(self)
        if self is result:
            object.__setattr__(self, "_startup", replacement._startup)
        return canonical

    monkeypatch.setattr(
        StartupRelocationManifest, "canonical_bytes", swap_after_validation
    )
    with pytest.raises(StartupRelocationError, match="stale"):
        result.require_held_closure()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verifier_authority", True),
        ("startup_roots_complete", 1),
        ("global_relocations_complete", 0),
        ("runtime_history_bound", True),
        ("schema_version", True),
    ],
)
def test_flag_and_schema_mutation_breaks_exact_state_seal(
    field: str, value: object
) -> None:
    result = resolve_startup_relocations(_pinned_startup())
    object.__setattr__(result, field, value)
    with pytest.raises(StartupRelocationError, match="provenance|flags"):
        result.canonical_bytes()


def test_nested_root_and_source_manifest_mutation_break_state_seal() -> None:
    result = resolve_startup_relocations(_pinned_startup())
    object.__setattr__(result.roots[-1], "target_virtual_address", 0x4971)
    with pytest.raises(StartupRelocationError, match="rebuild"):
        result.digest()

    result = resolve_startup_relocations(_pinned_startup())
    object.__setattr__(result._startup, "verifier_authority", True)
    with pytest.raises((StartupRelocationError, ValueError), match="stale|authority"):
        result.canonical_bytes()


def test_constructor_rejects_wrong_token_and_pickle_authority() -> None:
    result = resolve_startup_relocations(_pinned_startup())
    with pytest.raises(TypeError, match="resolver-minted"):
        StartupRelocationManifest(
            object(),
            startup=result._startup,
            scope=result.lookup_scope,
            objects=result.objects,
            roots=result.roots,
        )
    with pytest.raises(TypeError, match="cannot be serialized"):
        result.__reduce_ex__(4)


def _minimal_elf(
    *,
    relr_words: tuple[int, ...] = (),
    rela_rows: tuple[tuple[int, int, int], ...] = (),
    incomplete_relr: bool = False,
) -> bytes:
    """Build section-header-independent ELF bytes for parser hostility tests."""

    size = 0x1000
    dynamic_offset = 0x100
    strtab = 0x400
    symtab = 0x500
    hash_table = 0x580
    rela = 0x600
    relr = 0x700
    tags = [
        (relocation._DT_STRTAB, strtab),
        (relocation._DT_STRSZ, 1),
        (relocation._DT_SYMTAB, symtab),
        (relocation._DT_SYMENT, 24),
        (relocation._DT_HASH, hash_table),
    ]
    if rela_rows:
        tags.extend(
            (
                (relocation._DT_RELA, rela),
                (relocation._DT_RELASZ, 24 * len(rela_rows)),
                (relocation._DT_RELAENT, 24),
            )
        )
    if relr_words:
        tags.extend(
            (
                (relocation._DT_RELR, relr),
                (relocation._DT_RELRSZ, 8 * len(relr_words)),
            )
        )
        if not incomplete_relr:
            tags.append((relocation._DT_RELRENT, 8))
    tags.extend(((relocation._DT_NULL, 0), (relocation._DT_NULL, 0)))
    dynamic_size = 16 * len(tags)

    raw = bytearray(size)
    raw[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        raw,
        16,
        3,
        62,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        2,
        0,
        0,
        0,
    )
    struct.pack_into("<IIQQQQQQ", raw, 64, 1, 6, 0, 0, 0, size, size, 0x1000)
    struct.pack_into(
        "<IIQQQQQQ",
        raw,
        120,
        2,
        6,
        dynamic_offset,
        dynamic_offset,
        dynamic_offset,
        dynamic_size,
        dynamic_size,
        8,
    )
    for index, (tag, value) in enumerate(tags):
        struct.pack_into("<qQ", raw, dynamic_offset + index * 16, tag, value)
    raw[strtab] = 0
    struct.pack_into("<IIII", raw, hash_table, 1, 1, 0, 0)
    for index, (destination, info, addend) in enumerate(rela_rows):
        struct.pack_into("<QQq", raw, rela + index * 24, destination, info, addend)
    for index, word in enumerate(relr_words):
        struct.pack_into("<Q", raw, relr + index * 8, word)
    return bytes(raw)


def _view(
    raw: bytes, *, budget: relocation._AggregateBudget | None = None
) -> relocation._ElfView:
    return relocation._ElfView(0, raw, object(), budget)


def _dynamic_span(raw: bytes) -> tuple[int, int, int]:
    phoff = struct.unpack_from("<Q", raw, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", raw, 54)
    matches: list[tuple[int, int, int]] = []
    for ordinal in range(phnum):
        header = phoff + ordinal * phentsize
        if struct.unpack_from("<I", raw, header)[0] == relocation._PT_DYNAMIC:
            offset = struct.unpack_from("<Q", raw, header + 8)[0]
            size = struct.unpack_from("<Q", raw, header + 32)[0]
            matches.append((header, offset, size))
    assert len(matches) == 1
    return matches[0]


def _set_dynamic_value(raw: bytes, tag: int, value: int) -> bytes:
    data = bytearray(raw)
    _header, offset, size = _dynamic_span(raw)
    matches = []
    for cursor in range(offset, offset + size, 16):
        if struct.unpack_from("<q", raw, cursor)[0] == tag:
            matches.append(cursor)
    assert len(matches) == 1
    struct.pack_into("<Q", data, matches[0] + 8, value)
    return bytes(data)


def _add_dynamic_tags(raw: bytes, rows: tuple[tuple[int, int], ...]) -> bytes:
    data = bytearray(raw)
    header, offset, size = _dynamic_span(raw)
    null = next(
        cursor
        for cursor in range(offset, offset + size, 16)
        if struct.unpack_from("<q", raw, cursor)[0] == relocation._DT_NULL
    )
    entries = (*rows, (relocation._DT_NULL, 0), (relocation._DT_NULL, 0))
    for ordinal, (tag, value) in enumerate(entries):
        struct.pack_into("<qQ", data, null + ordinal * 16, tag, value)
    new_size = null - offset + len(entries) * 16
    struct.pack_into("<Q", data, header + 32, new_size)
    struct.pack_into("<Q", data, header + 40, new_size)
    return bytes(data)


def _set_sysv_hash(
    raw: bytes,
    nbucket: int,
    nchain: int,
    words: tuple[int, ...] = (),
) -> bytes:
    data = bytearray(raw)
    struct.pack_into("<II", data, 0x580, nbucket, nchain)
    for ordinal, value in enumerate(words):
        struct.pack_into("<I", data, 0x588 + ordinal * 4, value)
    return bytes(data)


def _with_gnu_hash(
    raw: bytes,
    *,
    address: int = 0x780,
    nbucket: int = 1,
    symoffset: int = 1,
    bloom_size: int = 1,
    bloom_shift: int = 5,
    bloom_words: tuple[int, ...] = (0,),
    buckets: tuple[int, ...] = (0,),
    chains: tuple[int, ...] = (),
) -> bytes:
    data = bytearray(
        _add_dynamic_tags(raw, ((relocation._DT_GNU_HASH, address),))
    )
    struct.pack_into(
        "<IIII", data, address, nbucket, symoffset, bloom_size, bloom_shift
    )
    for ordinal, value in enumerate(bloom_words):
        struct.pack_into("<Q", data, address + 16 + ordinal * 8, value)
    bucket_offset = address + 16 + bloom_size * 8
    for ordinal, value in enumerate(buckets):
        struct.pack_into("<I", data, bucket_offset + ordinal * 4, value)
    chain_offset = bucket_offset + nbucket * 4
    for ordinal, value in enumerate(chains):
        struct.pack_into("<I", data, chain_offset + ordinal * 4, value)
    return bytes(data)


def _set_strings(raw: bytes, strings: bytes) -> bytes:
    data = bytearray(_set_dynamic_value(raw, relocation._DT_STRSZ, len(strings)))
    data[0x400 : 0x400 + len(strings)] = strings
    return bytes(data)


_PORTABLE_ROOT = "/fixture/app"
_PORTABLE_SYSTEM = "/fixture/lib"
_PORTABLE_INTERP_REQUEST = "/lib64/ld-portable.so"
_PORTABLE_INTERP = f"{_PORTABLE_SYSTEM}/ld-portable.so"


def _portable_object_elf(*, root: bool) -> bytes:
    size = 0x1000
    base = 0x400000 if root else 0
    dynamic_offset = 0x200
    interp_offset = 0x350
    strings = b"\0" if root else b"\0ld-portable.so\0"
    tags = [
        (relocation._DT_STRTAB, base + 0x400),
        (relocation._DT_STRSZ, len(strings)),
        (relocation._DT_SYMTAB, base + 0x500),
        (relocation._DT_SYMENT, 24),
        (relocation._DT_HASH, base + 0x580),
    ]
    if not root:
        tags.append((14, 1))  # DT_SONAME
    tags.extend(((relocation._DT_NULL, 0), (relocation._DT_NULL, 0)))
    dynamic_size = len(tags) * 16
    headers = [(1, 5, 0, base, size, size, 0x1000)]
    encoded_interp = _PORTABLE_INTERP_REQUEST.encode("ascii") + b"\0"
    if root:
        headers.append(
            (
                3,
                4,
                interp_offset,
                base + interp_offset,
                len(encoded_interp),
                len(encoded_interp),
                1,
            )
        )
    headers.append(
        (
            relocation._PT_DYNAMIC,
            4,
            dynamic_offset,
            base + dynamic_offset,
            dynamic_size,
            dynamic_size,
            8,
        )
    )

    data = bytearray(size)
    data[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into(
        "<HHIQQQIHHHHHH",
        data,
        16,
        2 if root else 3,
        62,
        1,
        base + 0x900,
        64,
        0,
        0,
        64,
        56,
        len(headers),
        0,
        0,
        0,
    )
    for ordinal, (kind, flags, offset, address, filesz, memsz, align) in enumerate(
        headers
    ):
        struct.pack_into(
            "<IIQQQQQQ",
            data,
            64 + ordinal * 56,
            kind,
            flags,
            offset,
            address,
            address,
            filesz,
            memsz,
            align,
        )
    if root:
        data[interp_offset : interp_offset + len(encoded_interp)] = encoded_interp
    for ordinal, (tag, value) in enumerate(tags):
        struct.pack_into("<qQ", data, dynamic_offset + ordinal * 16, tag, value)
    data[0x400 : 0x400 + len(strings)] = strings
    struct.pack_into("<IIII", data, 0x580, 1, 1, 0, 0)
    return bytes(data)


def _portable_startup(
    mutate_root: Callable[[bytes], bytes] | None = None,
):
    root = _portable_object_elf(root=True)
    if mutate_root is not None:
        root = mutate_root(root)
    interpreter = _portable_object_elf(root=False)
    policy = LoaderResolutionPolicy(
        image_sha256="sha256:" + "1" * 64,
        resolver_policy_sha256="2" * 64,
        system_directories=(_PORTABLE_SYSTEM,),
        interpreter_request=_PORTABLE_INTERP_REQUEST,
        interpreter_canonical_path=_PORTABLE_INTERP,
        environment=(("LANG", "C"),),
    )
    manifest = build_object_closure(
        _PORTABLE_ROOT,
        root,
        interpreter_path=_PORTABLE_INTERP,
        resolved_objects=(ResolvedElfObject(_PORTABLE_INTERP, interpreter),),
        resolutions=(),
        policy=policy,
    )
    return extract_startup_roots(manifest, (root, interpreter))


def test_portable_d8i0_digest_and_bytes_are_immutable_across_resolution() -> None:
    startup = _portable_startup()
    before_digest = startup.digest()
    before_bytes = startup.canonical_bytes()
    before_closure = startup._object_manifest.digest()

    result = resolve_startup_relocations(startup)

    assert result.lookup_scope == (0, 1)
    assert len(result.roots) == 2
    assert result.startup_root_manifest_sha256 == before_digest
    assert startup.digest() == before_digest
    assert startup.canonical_bytes() == before_bytes
    assert startup._object_manifest.digest() == before_closure


def test_held_relocation_overlap_query_is_conservative_and_non_authoritative() -> None:
    result = resolve_startup_relocations(_portable_startup())

    assert held_relocation_overlaps(result, 0, ((0x400800, 0x400808),)) == ()
    assert result.global_relocations_complete is False
    assert result.ifunc_results_bound is False
    with pytest.raises(ValueError, match="canonical uint64 ranges"):
        held_relocation_overlaps(result, 0, ((8, 4),))
    with pytest.raises(ValueError, match="outside the closure"):
        held_relocation_overlaps(result, 2, ((4, 8),))


@pytest.mark.parametrize(
    ("kind", "destination", "pattern"),
    [
        (5, 0x400800, "unsupported or variable-width"),
        (relocation._R_X86_64_64, (1 << 64) - 4, "overflows uint64"),
    ],
)
def test_held_relocation_overlap_query_rejects_unknown_width_and_overflow(
    monkeypatch: pytest.MonkeyPatch,
    kind: int,
    destination: int,
    pattern: str,
) -> None:
    result = resolve_startup_relocations(_portable_startup())
    row = SimpleNamespace(
        kind=kind,
        destination=destination,
        digest=lambda: "a" * 64,
    )

    monkeypatch.setattr(
        relocation,
        "_held_overlap_relocations",
        lambda _startup, _object_index: (row,),
    )
    with pytest.raises(StartupRelocationError, match=pattern):
        held_relocation_overlaps(result, 0, ((0x400800, 0x400808),))


def test_portable_object_parse_error_has_exact_index_and_path_context() -> None:
    startup = _portable_startup(
        lambda raw: _set_sysv_hash(raw, 0, 1)
    )
    with pytest.raises(StartupRelocationError) as caught:
        resolve_startup_relocations(startup)
    assert str(caught.value) == (
        "object 0 /fixture/app: DT_HASH dimensions exceed hard capacity"
    )


def test_synthetic_relr_direct_and_bitmap_expand_monotonically() -> None:
    view = _view(_minimal_elf(relr_words=(0x800, 0b1011)))
    rows = view.relocations()
    assert [(item.destination, item.relr_bit_index) for item in rows] == [
        (0x800, None),
        (0x808, 1),
        (0x818, 3),
    ]
    assert view.evidence().relr_relocation_count == 3


@pytest.mark.parametrize(
    ("words", "pattern"),
    [
        ((1,), "precedes"),
        ((0x800, 1), "selects no"),
        ((0x880, 0x800), "regresses|overlaps"),
        ((0x801,), "precedes"),
    ],
)
def test_synthetic_relr_malformed_order_and_empty_bitmap_reject(
    words: tuple[int, ...], pattern: str
) -> None:
    with pytest.raises(StartupRelocationError, match=pattern):
        _view(_minimal_elf(relr_words=words)).relocations()


def test_synthetic_relr_incomplete_metadata_rejects() -> None:
    with pytest.raises(StartupRelocationError, match="incomplete"):
        _view(_minimal_elf(relr_words=(0x800,), incomplete_relr=True)).relocations()


def test_duplicate_destination_across_rela_and_relr_rejects_globally() -> None:
    raw = _minimal_elf(
        relr_words=(0x800,),
        rela_rows=((0x800, relocation._R_X86_64_RELATIVE, 0x900),),
    )
    with pytest.raises(StartupRelocationError, match="duplicate destinations"):
        _view(raw).relocations()


def test_synthetic_rela_record_is_exactly_bound() -> None:
    raw = _minimal_elf(
        rela_rows=((0x808, relocation._R_X86_64_RELATIVE, 0x900),)
    )
    row = _view(raw).relocations()[0]
    assert row.destination == 0x808
    assert row.kind == relocation._R_X86_64_RELATIVE
    assert row.symbol_index == 0
    assert row.addend == 0x900
    assert row.encoding == "rela"
    assert len(row.record_sha256) == 64


def test_relr_cursor_overflow_table_bounds_and_bad_relrent_reject() -> None:
    with pytest.raises(StartupRelocationError, match="cursor overflows uint64"):
        _view(
            _minimal_elf(relr_words=(relocation._UINT64_MAX - 7,))
        ).relocations()

    outside = _set_dynamic_value(
        _minimal_elf(relr_words=(0x800,)), relocation._DT_RELR, 0xFFC
    )
    with pytest.raises(StartupRelocationError, match="DT_RELR table.*file-backed"):
        _view(outside).relocations()

    bad_entry_size = _set_dynamic_value(
        _minimal_elf(relr_words=(0x800,)), relocation._DT_RELRENT, 16
    )
    with pytest.raises(StartupRelocationError, match="metadata is malformed"):
        _view(bad_entry_size).relocations()


@pytest.mark.parametrize(("nbucket", "nchain"), [(0, 1), (1, 0), (1, 262_145)])
def test_sysv_hash_dimensions_reject(nbucket: int, nchain: int) -> None:
    with pytest.raises(StartupRelocationError, match="DT_HASH dimensions"):
        _view(_set_sysv_hash(_minimal_elf(), nbucket, nchain)).symbols()


def test_sysv_hash_out_of_range_and_cyclic_chain_reject() -> None:
    outside = _set_sysv_hash(_minimal_elf(), 1, 2, (2, 0, 0))
    with pytest.raises(StartupRelocationError, match="outside nchain"):
        _view(outside).symbols()

    cyclic = _set_strings(_minimal_elf(), b"\0target\0")
    cyclic = _set_sysv_hash(cyclic, 1, 2, (1, 0, 1))
    data = bytearray(cyclic)
    struct.pack_into("<IBBHQQ", data, 0x518, 1, 0x12, 0, 1, 0x900, 1)
    with pytest.raises(StartupRelocationError, match="cyclic or out of range"):
        _view(bytes(data)).lookup_indexes("other")


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"nbucket": 0}, "dimensions"),
        ({"bloom_size": 3, "bloom_words": (0, 0, 0)}, "dimensions"),
        ({"bloom_shift": 32}, "dimensions"),
        ({"buckets": (262_144,)}, "bucket.*outside"),
    ],
)
def test_gnu_hash_dimensions_bucket_and_bloom_shape_reject(
    kwargs: dict[str, object], pattern: str
) -> None:
    with pytest.raises(StartupRelocationError, match=pattern):
        _view(_with_gnu_hash(_minimal_elf(), **kwargs)).symbols()


def test_gnu_hash_unterminated_chain_and_disagreeing_counts_reject() -> None:
    unterminated = _with_gnu_hash(
        _minimal_elf(), address=0xFD4, buckets=(1,), chains=(0,)
    )
    with pytest.raises(StartupRelocationError, match="DT_GNU_HASH chain.*file-backed"):
        _view(unterminated).symbols()

    sysv_two = _set_sysv_hash(_minimal_elf(), 1, 2, (0, 0, 0))
    disagreeing = _with_gnu_hash(sysv_two, symoffset=1, buckets=(0,))
    with pytest.raises(StartupRelocationError, match="lacks agreeing"):
        _view(disagreeing).symbols()


def test_gnu_bloom_miss_does_not_union_legacy_sysv_candidate() -> None:
    raw = _set_strings(_minimal_elf(), b"\0target\0")
    raw = _set_sysv_hash(raw, 1, 2, (1, 0, 0))
    data = bytearray(raw)
    struct.pack_into("<IBBHQQ", data, 0x518, 1, 0x12, 0, 1, 0x900, 1)
    value = relocation._gnu_hash("target")
    raw = _with_gnu_hash(
        bytes(data),
        symoffset=1,
        bloom_words=(0,),
        buckets=(1,),
        chains=(value | 1,),
    )
    assert _view(raw).lookup_indexes("target") == ()


def test_dynsym_truncation_bad_entry_size_and_bad_name_offset_reject() -> None:
    truncated = _set_dynamic_value(
        _minimal_elf(), relocation._DT_SYMTAB, 0xFF8
    )
    with pytest.raises(
        StartupRelocationError, match="dynamic symbol table.*file-backed"
    ):
        _view(truncated).symbols()

    wrong_size = _set_dynamic_value(
        _minimal_elf(), relocation._DT_SYMENT, 23
    )
    with pytest.raises(StartupRelocationError, match="DT_SYMENT"):
        _view(wrong_size).symbols()

    data = bytearray(_minimal_elf())
    struct.pack_into("<I", data, 0x500, 1)
    with pytest.raises(StartupRelocationError, match="outside DT_STRTAB"):
        _view(bytes(data)).symbols()


def test_dynstr_zero_truncated_unterminated_and_invalid_utf8_reject() -> None:
    zero = _set_dynamic_value(_minimal_elf(), relocation._DT_STRSZ, 0)
    with pytest.raises(StartupRelocationError, match="outside hard capacity"):
        _view(zero).symbols()

    truncated = _set_dynamic_value(
        _set_dynamic_value(_minimal_elf(), relocation._DT_STRTAB, 0xFFF),
        relocation._DT_STRSZ,
        2,
    )
    with pytest.raises(
        StartupRelocationError, match="dynamic string table.*file-backed"
    ):
        _view(truncated).symbols()

    unterminated = bytearray(_set_strings(_minimal_elf(), b"\0bad"))
    struct.pack_into("<I", unterminated, 0x500, 1)
    with pytest.raises(StartupRelocationError, match="NUL-terminated"):
        _view(bytes(unterminated)).symbols()

    invalid = bytearray(_set_strings(_minimal_elf(), b"\0\xff\0"))
    struct.pack_into("<I", invalid, 0x500, 1)
    with pytest.raises(StartupRelocationError, match="valid UTF-8"):
        _view(bytes(invalid)).symbols()


def test_dynamic_strings_are_length_bounded_and_cached_by_offset() -> None:
    view = _view(_minimal_elf())
    table = b"a" * 4_096 + b"\0"
    decoded = view._string(table, 0, "synthetic name")

    assert len(decoded) == 4_096
    assert view._string(table, 0, "synthetic name") is decoded
    with pytest.raises(StartupRelocationError, match="bounded NUL-terminated"):
        _view(_minimal_elf())._string(b"a" * 4_097 + b"\0", 0, "long name")


def test_shared_closure_budget_caps_symbols_relocations_and_string_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = relocation._AggregateBudget()
    monkeypatch.setattr(relocation, "MAX_CLOSURE_SYMBOLS", 1)
    _view(_minimal_elf(), budget=budget).symbols()
    with pytest.raises(StartupRelocationError, match="symbols.*aggregate"):
        _view(_minimal_elf(), budget=budget).symbols()

    budget = relocation._AggregateBudget()
    monkeypatch.setattr(relocation, "MAX_CLOSURE_RELOCATIONS", 1)
    rela = _minimal_elf(
        rela_rows=((0x808, relocation._R_X86_64_RELATIVE, 0x900),)
    )
    _view(rela, budget=budget).relocations()
    with pytest.raises(StartupRelocationError, match="relocations.*aggregate"):
        _view(rela, budget=budget).relocations()

    budget = relocation._AggregateBudget()
    monkeypatch.setattr(relocation, "MAX_CLOSURE_STRING_WORK_BYTES", 4)
    view = _view(_minimal_elf(), budget=budget)
    assert view._string(b"a\0bb\0", 0, "name") == "a"
    assert view._string(b"a\0bb\0", 0, "name") == "a"
    with pytest.raises(StartupRelocationError, match="string work.*aggregate"):
        view._string(b"a\0bb\0", 2, "name")


def test_sixty_four_object_name_hashing_is_shared_and_cache_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "x" * 4_096
    budget = relocation._AggregateBudget()
    views = tuple(
        relocation._ElfView(index, _minimal_elf(), object(), budget)
        for index in range(64)
    )
    assert all(view.lookup_indexes(name) == () for view in views)
    assert budget.name_hash_bytes == 4_096
    assert len(budget.name_hashes) == 1
    assert len(budget.lookup_results) == 64

    monkeypatch.setattr(relocation, "MAX_CLOSURE_LOOKUP_CACHE_ENTRIES", 63)
    bounded_budget = relocation._AggregateBudget()
    bounded_views = tuple(
        relocation._ElfView(index, _minimal_elf(), object(), bounded_budget)
        for index in range(64)
    )
    for view in bounded_views[:63]:
        assert view.lookup_indexes(name) == ()
    with pytest.raises(StartupRelocationError, match="lookup cache.*aggregate"):
        bounded_views[63].lookup_indexes(name)
    assert bounded_budget.name_hash_bytes == 4_096
    assert len(bounded_budget.name_hashes) == 1
    assert len(bounded_budget.lookup_results) == 63


def test_canonical_json_stream_matches_exact_encoding_and_caps_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"z": [1, True], "a": "value"}
    assert relocation._canonical_bytes(payload) == json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")

    monkeypatch.setattr(relocation, "MAX_MANIFEST_BYTES", 16)
    with pytest.raises(StartupRelocationError, match="manifest.*capacity"):
        relocation._canonical_bytes({"value": "x" * 100})


def test_versym_truncation_and_missing_metadata_reject() -> None:
    truncated = _add_dynamic_tags(
        _minimal_elf(), ((relocation._DT_VERSYM, 0xFFF),)
    )
    with pytest.raises(StartupRelocationError, match="DT_VERSYM.*file-backed"):
        _view(truncated).symbols()

    missing = bytearray(
        _add_dynamic_tags(_minimal_elf(), ((relocation._DT_VERSYM, 0x800),))
    )
    struct.pack_into("<H", missing, 0x800, 2)
    with pytest.raises(StartupRelocationError, match="missing version metadata"):
        _view(bytes(missing)).symbols()


def test_verdef_incomplete_truncated_and_malformed_records_reject() -> None:
    incomplete = _add_dynamic_tags(
        _minimal_elf(), ((relocation._DT_VERDEF, 0x840),)
    )
    with pytest.raises(StartupRelocationError, match="VERDEF.*incomplete"):
        _view(incomplete).symbols()

    truncated = _add_dynamic_tags(
        _minimal_elf(),
        (
            (relocation._DT_VERDEF, 0xFF8),
            (relocation._DT_VERDEFNUM, 1),
        ),
    )
    with pytest.raises(StartupRelocationError, match="version definition.*file-backed"):
        _view(truncated).symbols()

    malformed = bytearray(
        _add_dynamic_tags(
            _set_strings(_minimal_elf(), b"\0BASE\0"),
            (
                (relocation._DT_VERDEF, 0x840),
                (relocation._DT_VERDEFNUM, 1),
            ),
        )
    )
    struct.pack_into("<HHHHIII", malformed, 0x840, 2, 1, 1, 1, 0, 20, 0)
    with pytest.raises(StartupRelocationError, match="malformed or duplicate"):
        _view(bytes(malformed)).symbols()


def test_verdef_base_index_one_is_valid_and_exactly_digested() -> None:
    raw = _set_strings(_minimal_elf(), b"\0BASE\0")
    raw = _add_dynamic_tags(
        raw,
        (
            (relocation._DT_VERSYM, 0x800),
            (relocation._DT_VERDEF, 0x840),
            (relocation._DT_VERDEFNUM, 1),
        ),
    )
    data = bytearray(raw)
    struct.pack_into("<H", data, 0x800, 1)
    struct.pack_into(
        "<HHHHIII",
        data,
        0x840,
        1,
        1,
        1,
        1,
        relocation._elf_hash("BASE"),
        20,
        0,
    )
    struct.pack_into("<II", data, 0x854, 1, 0)
    view = _view(bytes(data))
    assert view.symbols()[0].version_index == 1
    assert view._version_digests[1] is not None

    invalid_base = bytearray(data)
    struct.pack_into("<H", invalid_base, 0x842, 0)
    with pytest.raises(StartupRelocationError, match="malformed or duplicate"):
        _view(bytes(invalid_base)).symbols()


def test_verneed_incomplete_truncated_and_malformed_records_reject() -> None:
    incomplete = _add_dynamic_tags(
        _minimal_elf(), ((relocation._DT_VERNEED, 0x900),)
    )
    with pytest.raises(StartupRelocationError, match="VERNEED.*incomplete"):
        _view(incomplete).symbols()

    truncated = _add_dynamic_tags(
        _minimal_elf(),
        (
            (relocation._DT_VERNEED, 0xFF8),
            (relocation._DT_VERNEEDNUM, 1),
        ),
    )
    with pytest.raises(StartupRelocationError, match="version need.*file-backed"):
        _view(truncated).symbols()

    malformed = bytearray(
        _add_dynamic_tags(
            _set_strings(_minimal_elf(), b"\0lib.so\0V1\0"),
            (
                (relocation._DT_VERNEED, 0x900),
                (relocation._DT_VERNEEDNUM, 1),
            ),
        )
    )
    struct.pack_into("<HHIII", malformed, 0x900, 2, 1, 1, 16, 0)
    with pytest.raises(StartupRelocationError, match="record is malformed"):
        _view(bytes(malformed)).symbols()


def test_verneed_unknown_auxiliary_flags_reject() -> None:
    raw = _set_strings(_minimal_elf(), b"\0lib.so\0V1\0")
    raw = _add_dynamic_tags(
        raw,
        (
            (relocation._DT_VERSYM, 0x800),
            (relocation._DT_VERNEED, 0x900),
            (relocation._DT_VERNEEDNUM, 1),
        ),
    )
    data = bytearray(raw)
    struct.pack_into("<H", data, 0x800, 2)
    struct.pack_into("<HHIII", data, 0x900, 1, 1, 1, 16, 0)
    struct.pack_into(
        "<IHHII",
        data,
        0x910,
        relocation._elf_hash("V1"),
        4,
        2,
        8,
        0,
    )
    with pytest.raises(StartupRelocationError, match="malformed or duplicate"):
        _view(bytes(data)).symbols()


def test_verdef_and_verneed_indexes_must_be_disjoint() -> None:
    raw = _set_strings(_minimal_elf(), b"\0V1\0lib.so\0")
    raw = _add_dynamic_tags(
        raw,
        (
            (relocation._DT_VERSYM, 0x800),
            (relocation._DT_VERDEF, 0x840),
            (relocation._DT_VERDEFNUM, 1),
            (relocation._DT_VERNEED, 0x900),
            (relocation._DT_VERNEEDNUM, 1),
        ),
    )
    data = bytearray(raw)
    struct.pack_into("<H", data, 0x800, 2)
    struct.pack_into(
        "<HHHHIII",
        data,
        0x840,
        1,
        0,
        2,
        1,
        relocation._elf_hash("V1"),
        20,
        0,
    )
    struct.pack_into("<II", data, 0x854, 1, 0)
    struct.pack_into("<HHIII", data, 0x900, 1, 1, 4, 16, 0)
    struct.pack_into(
        "<IHHII",
        data,
        0x910,
        relocation._elf_hash("V1"),
        0,
        2,
        1,
        0,
    )
    with pytest.raises(StartupRelocationError, match="indexes collide"):
        _view(bytes(data)).symbols()


class _FakeView:
    def __init__(
        self,
        index: int,
        symbols: tuple[relocation._Symbol, ...],
        *,
        soname: str | None = None,
        needed: tuple[str, ...] | None = None,
        version_definitions: frozenset[tuple[str, int]] | None = None,
    ) -> None:
        self.index = index
        self._rows = symbols
        self.expected = SimpleNamespace(
            soname=soname if soname is not None else (
                "provider.so" if index == 1 else f"object-{index}.so"
            ),
            needed=("provider.so",) if needed is None and index == 0 else (
                () if needed is None else needed
            ),
        )
        self._definitions = version_definitions

    def symbols(self) -> tuple[relocation._Symbol, ...]:
        return self._rows

    def lookup_indexes(self, name: str) -> tuple[int, ...]:
        return tuple(item.index for item in self._rows if item.name == name)

    def version_definitions(self) -> frozenset[tuple[str, int]]:
        if self._definitions is not None:
            return self._definitions
        return frozenset(
            (item.version_name, item.version_hash)
            for item in self._rows
            if item.section_index != relocation._SHN_UNDEF
            and item.version_index >= 2
            and item.version_name is not None
            and item.version_hash is not None
        )


def _symbol(
    index: int,
    *,
    bind: int = relocation._STB_GLOBAL,
    kind: int = relocation._STT_FUNC,
    defined: bool,
    value: int = 0x100,
    version_name: str | None = "V1",
    version_hash: int | None = 0x1234,
    hidden: bool = True,
    visibility: int = relocation._STV_DEFAULT,
    section_index: int | None = None,
    version_provider: str | None = None,
    version_flags: int = 0,
    version_index: int = 2,
) -> relocation._Symbol:
    resolved_section_index = (
        section_index
        if section_index is not None
        else (1 if defined else relocation._SHN_UNDEF)
    )
    return relocation._Symbol(
        index,
        "target",
        bind,
        kind,
        visibility,
        resolved_section_index,
        value if defined else 0,
        1,
        index * 24,
        f"{index + 1:064x}",
        version_index,
        hidden,
        version_name,
        version_hash,
        (
            "provider.so"
            if not defined and version_provider is None
            else version_provider
        ),
        version_flags,
    )


@pytest.mark.parametrize(
    ("bind", "kind", "pattern"),
    [
        (relocation._STB_WEAK, relocation._STT_FUNC, "weak"),
        (relocation._STB_GLOBAL, relocation._STT_GNU_IFUNC, "IFUNC"),
        (relocation._STB_GNU_UNIQUE, relocation._STT_FUNC, "GNU-unique"),
    ],
)
def test_symbol_resolution_rejects_weak_ifunc_and_unique_definitions(
    bind: int, kind: int, pattern: str
) -> None:
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    definition = _FakeView(
        1,
        (
            _symbol(0, defined=False),
            _symbol(1, bind=bind, kind=kind, defined=True),
        ),
    )
    with pytest.raises(StartupRelocationError, match=pattern):
        relocation._resolve_symbol(requester, 1, (requester, definition), (0, 1))


def test_ifunc_definition_resolution_retains_exact_reference_and_definition() -> None:
    reference = _symbol(1, defined=False)
    definition = _symbol(
        1,
        defined=True,
        kind=relocation._STT_GNU_IFUNC,
        value=0x1230,
    )
    requester = _FakeView(0, (_symbol(0, defined=False), reference))
    provider = _FakeView(1, (_symbol(0, defined=False), definition))

    view, row, resolved = relocation._resolve_ifunc_definition(
        requester,
        1,
        (requester, provider),
        (0, 1),
    )

    assert view is provider
    assert row is definition
    assert resolved == ResolvedIfuncDefinition(
        0,
        1,
        reference.name,
        reference.kind,
        reference.raw_sha256,
        reference.version_name,
        reference.version_hash,
        reference.version_hidden,
        1,
        definition.index,
        relocation._STT_GNU_IFUNC,
        definition.value,
        definition.raw_sha256,
    )
    assert resolved.canonical_payload()[3:5] == [
        relocation._STT_FUNC,
        reference.raw_sha256,
    ]


@pytest.mark.parametrize(
    ("reference_changes", "definition_changes", "pattern"),
    [
        ({"bind": relocation._STB_WEAK}, {}, "strong global"),
        ({"visibility": 1}, {}, "visibility"),
        ({"kind": 1}, {}, "function-valued"),
        ({}, {"bind": relocation._STB_WEAK}, "strong global"),
        ({}, {"visibility": 1}, "visibility"),
        ({}, {"kind": relocation._STT_FUNC}, "non-IFUNC"),
        ({}, {"section_index": relocation._SHN_LORESERVE}, "reserved"),
    ],
)
def test_ifunc_definition_resolution_rejects_unsupported_semantics(
    reference_changes: dict[str, object],
    definition_changes: dict[str, object],
    pattern: str,
) -> None:
    reference = _symbol(1, defined=False, **reference_changes)
    definition_values = {
        "kind": relocation._STT_GNU_IFUNC,
        **definition_changes,
    }
    definition = _symbol(1, defined=True, **definition_values)
    requester = _FakeView(0, (_symbol(0, defined=False), reference))
    provider = _FakeView(1, (_symbol(0, defined=False), definition))

    with pytest.raises(StartupRelocationError, match=pattern):
        relocation._resolve_ifunc_definition(
            requester,
            1,
            (requester, provider),
            (0, 1),
        )


def test_ifunc_definition_resolution_scans_full_scope_and_rejects_duplicates() -> None:
    reference = _symbol(1, defined=False)
    requester = _FakeView(0, (_symbol(0, defined=False), reference))
    first = _FakeView(
        1,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=True, kind=relocation._STT_GNU_IFUNC),
        ),
    )
    second = _FakeView(
        2,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=True, kind=relocation._STT_GNU_IFUNC),
        ),
    )

    with pytest.raises(StartupRelocationError, match="one unique strong"):
        relocation._resolve_ifunc_definition(
            requester,
            1,
            (requester, first, second),
            (0, 1, 2),
        )


def test_public_ifunc_definition_batch_binds_executable_target_and_finishes_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = object()
    reference = _symbol(1, defined=False)
    definition = _symbol(
        1,
        defined=True,
        kind=relocation._STT_GNU_IFUNC,
        value=0x1230,
    )
    requester = _FakeView(0, (_symbol(0, defined=False), reference))
    provider = _FakeView(1, (_symbol(0, defined=False), definition))
    object_manifest = SimpleNamespace(objects=(
        SimpleNamespace(executable_segments=()),
        SimpleNamespace(executable_segments=(
            SimpleNamespace(virtual_address=0x1200, file_size=0x100),
        )),
    ))
    held = (b"requester", b"provider")
    finished: list[tuple[object, object, object, object]] = []
    monkeypatch.setattr(
        relocation,
        "_ordinary_resolution_context",
        lambda *_args, **_kwargs: (
            None,
            object_manifest,
            held,
            (requester, provider),
            (0, 1),
        ),
    )
    monkeypatch.setattr(
        relocation,
        "_finish_ordinary_resolution",
        lambda *args: finished.append(args),
    )

    resolved = resolve_ifunc_definitions(source, ((0, 1),))  # type: ignore[arg-type]

    assert resolved == (
        resolve_ifunc_definition(source, 0, 1),  # type: ignore[arg-type]
    )
    assert len(finished) == 2
    assert all(row[:3] == (source, object_manifest, held) for row in finished)


def test_public_ifunc_definition_batch_resolves_exact_eager_fixture() -> None:
    source = resolve_startup_relocations(_pinned_startup(eager=True))
    references = ((4, 7), (4, 10), (4, 14), (4, 20), (4, 22))

    resolved = resolve_ifunc_definitions(source, references)

    assert tuple(row.name for row in resolved) == (
        "strlen",
        "memset",
        "memcpy",
        "memmove",
        "__memset_chk",
    )
    assert all(
        row.definition_symbol_kind == relocation._STT_GNU_IFUNC
        and row.definition_virtual_address > 0
        and len(row.reference_record_sha256) == 64
        and len(row.definition_record_sha256) == 64
        for row in resolved
    )


def test_public_ifunc_definition_rejects_nonexecutable_and_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = object()
    reference = _symbol(1, defined=False)
    definition = _symbol(
        1,
        defined=True,
        kind=relocation._STT_GNU_IFUNC,
        value=0x1230,
    )
    requester = _FakeView(0, (_symbol(0, defined=False), reference))
    provider = _FakeView(1, (_symbol(0, defined=False), definition))
    object_manifest = SimpleNamespace(objects=(
        SimpleNamespace(executable_segments=()),
        SimpleNamespace(executable_segments=()),
    ))
    monkeypatch.setattr(
        relocation,
        "_ordinary_resolution_context",
        lambda *_args, **_kwargs: (
            None,
            object_manifest,
            (b"requester", b"provider"),
            (requester, provider),
            (0, 1),
        ),
    )

    with pytest.raises(StartupRelocationError, match="outside exact executable"):
        resolve_ifunc_definitions(source, ((0, 1),))  # type: ignore[arg-type]
    with pytest.raises(StartupRelocationError, match="deadline expired"):
        relocation._resolve_ifunc_definition(
            requester,
            1,
            (requester, provider),
            (0, 1),
            0.0,
        )


def test_symbol_resolution_rejects_nondefault_reference_visibility() -> None:
    requester = _FakeView(
        0,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=False, visibility=1),
        ),
    )
    definition = _FakeView(
        1, (_symbol(0, defined=False), _symbol(1, defined=True))
    )

    with pytest.raises(
        relocation.OrdinaryFunctionUnsupported,
        match="reference visibility",
    ) as captured:
        relocation._resolve_symbol(requester, 1, (requester, definition), (0, 1))
    assert captured.value.failure_kind == "reference_visibility_unsupported"


def test_symbol_resolution_rejects_version_mismatch_and_duplicate_strong_defs() -> None:
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    wrong = _FakeView(
        1,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=True, version_name="V2", version_hash=0x5678),
        ),
    )
    with pytest.raises(StartupRelocationError, match="absent from its provider"):
        relocation._resolve_symbol(requester, 1, (requester, wrong), (0, 1))

    first = _FakeView(1, (_symbol(0, defined=False), _symbol(1, defined=True)))
    second = _FakeView(2, (_symbol(0, defined=False), _symbol(1, defined=True)))
    with pytest.raises(StartupRelocationError, match="unique strong"):
        relocation._resolve_symbol(
            requester, 1, (requester, first, second), (0, 1, 2)
        )


def test_symbol_resolution_accepts_one_exact_hidden_version_definition() -> None:
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    definition = _FakeView(1, (_symbol(0, defined=False), _symbol(1, defined=True)))
    view, symbol, evidence = relocation._resolve_symbol(
        requester, 1, (requester, definition), (0, 1)
    )
    assert view.index == 1
    assert symbol.value == 0x100
    assert evidence.version_name == "V1"
    assert evidence.version_hidden is True


def test_symbol_resolution_requires_exact_verneed_provider_version() -> None:
    requester = _FakeView(
        0,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=False, version_provider="missing.so"),
        ),
    )
    provider = _FakeView(
        1, (_symbol(0, defined=False), _symbol(1, defined=True))
    )
    with pytest.raises(
        relocation.OrdinaryFunctionUnsupported, match="exact dependency"
    ) as missing:
        relocation._resolve_symbol(requester, 1, (requester, provider), (0, 1))
    assert missing.value.failure_kind == "reference_version_provider_unsupported"

    requester = _FakeView(
        0, (_symbol(0, defined=False), _symbol(1, defined=False))
    )
    provider = _FakeView(
        1,
        (_symbol(0, defined=False), _symbol(1, defined=True)),
        version_definitions=frozenset({("OTHER", 0x5678)}),
    )
    with pytest.raises(
        relocation.OrdinaryFunctionUnsupported, match="absent from its provider"
    ) as absent:
        relocation._resolve_symbol(requester, 1, (requester, provider), (0, 1))
    assert absent.value.failure_kind == "reference_version_unavailable"


def test_symbol_resolution_matches_glibc_provider_availability_semantics() -> None:
    requester = _FakeView(
        0, (_symbol(0, defined=False), _symbol(1, defined=False))
    )
    provider_without_verdef = _FakeView(
        1,
        (_symbol(0, defined=False), _symbol(1, defined=True)),
        version_definitions=frozenset(),
    )
    view, _definition, _evidence = relocation._resolve_symbol(
        requester, 1, (requester, provider_without_verdef), (0, 1)
    )
    assert view is provider_without_verdef

    weak_requester = _FakeView(
        0,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=False, version_flags=relocation._VER_FLG_WEAK),
        ),
    )
    provider = _FakeView(
        1,
        (_symbol(0, defined=False),),
        version_definitions=frozenset({("OTHER", 0x5678)}),
    )
    interposer = _FakeView(
        2, (_symbol(0, defined=False), _symbol(1, defined=True))
    )
    view, _definition, _evidence = relocation._resolve_symbol(
        weak_requester,
        1,
        (weak_requester, provider, interposer),
        (0, 1, 2),
    )
    assert view is interposer


def test_symbol_resolution_does_not_force_lookup_target_to_verneed_provider() -> None:
    requester = _FakeView(
        0, (_symbol(0, defined=False), _symbol(1, defined=False))
    )
    provider = _FakeView(
        1,
        (_symbol(0, defined=False),),
        version_definitions=frozenset({("V1", 0x1234)}),
    )
    interposer = _FakeView(
        2, (_symbol(0, defined=False), _symbol(1, defined=True))
    )
    view, _definition, _evidence = relocation._resolve_symbol(
        requester, 1, (requester, provider, interposer), (0, 1, 2)
    )
    assert view is interposer


def test_glibc_relocation_version_fallback_accepts_default_unversioned_symbol() -> None:
    reference = _symbol(1, defined=False, hidden=False)
    definition = _symbol(
        2,
        bind=relocation._STB_WEAK,
        defined=True,
        version_name=None,
        version_hash=None,
        hidden=False,
        version_index=1,
    )

    assert relocation._version_matches(reference, definition) is False
    assert relocation._glibc_relocation_version_matches(reference, definition) is True
    assert relocation._glibc_relocation_version_matches(
        _symbol(1, defined=False, hidden=True), definition
    ) is False


def test_pinned_confined_app_resolves_exact_seven_weak_interpositions() -> None:
    policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    if not PINNED_CONFINED_APP.is_file():
        pytest.skip("pinned confined G6I app is unavailable")
    held = (PINNED_CONFINED_APP.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes() for item in policy.manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or relocation._sha(raw) != item.sha256
        for raw, item in zip(held, policy.manifest.objects, strict=True)
    ):
        pytest.skip("host objects differ from the pinned confined closure")
    startup = resolve_startup_relocations(
        extract_startup_roots(policy.manifest, held)
    )

    rows = resolve_executable_interpositions(
        startup,
        ((4, 1), (4, 11), (4, 15), (4, 16), (4, 18), (4, 26), (4, 195)),
    )

    assert all(type(row) is ResolvedExecutableInterposition for row in rows)
    assert [(row.name, row.definition_symbol_index, row.definition_virtual_address)
            for row in rows] == [
        ("free", 203, 0x4BE140),
        ("__tls_get_addr", 181, 0x42A400),
        ("pthread_mutex_unlock", 126, 0x429B10),
        ("malloc", 174, 0x4BE590),
        ("realloc", 281, 0x4BE280),
        ("pthread_mutex_lock", 116, 0x429AD0),
        ("_Unwind_RaiseException", 311, 0x42A310),
    ]


def test_guarded_jump_table_parser_accepts_only_complete_exact_idiom() -> None:
    dispatch = bytes.fromhex(
        "83e80483f807771f488d1580a00400486304824801d03effe0"
    )

    assert relocation._parse_guarded_jump_table_dispatch(
        dispatch, 0x4DE629
    ) == (0x4DE650, 0x5286B8, 8)
    for ordinal in (0, 4, 6, 9, 16, 20, 22, 23, 24):
        mutated = bytearray(dispatch)
        mutated[ordinal] = 0x90
        assert relocation._parse_guarded_jump_table_dispatch(
            bytes(mutated), 0x4DE629
        ) is None
    assert relocation._parse_guarded_jump_table_dispatch(
        dispatch[:-1], 0x4DE629
    ) is None


def test_pinned_confined_closure_resolves_exact_guarded_table_census() -> None:
    policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    if not PINNED_CONFINED_APP.is_file():
        pytest.skip("pinned confined G6I app is unavailable")
    held = (PINNED_CONFINED_APP.read_bytes(),) + tuple(
        Path(item.canonical_path).read_bytes() for item in policy.manifest.objects[1:]
    )
    if any(
        len(raw) != item.size or relocation._sha(raw) != item.sha256
        for raw, item in zip(held, policy.manifest.objects, strict=True)
    ):
        pytest.skip("host objects differ from the pinned confined closure")
    startup = resolve_startup_relocations(
        extract_startup_roots(policy.manifest, held)
    )

    rows = resolve_guarded_jump_tables(startup)

    assert len(rows) == 10
    assert all(type(row) is ResolvedGuardedJumpTable for row in rows)
    assert [(row.object_index, row.site_virtual_address) for row in rows] == [
        (0, 0x4DE63F),
        (0, 0x4FFA32),
        (0, 0x50DFA9),
        (3, 0x65552),
        (3, 0x65684),
        (3, 0xEFD69),
        (3, 0xF1D9C),
        (4, 0x50E3),
        (4, 0x5393),
        (4, 0x53F0),
    ]
    assert rows[0].table_base_virtual_address == 0x5286B8
    assert rows[0].table_entry_count == 8
    assert rows[0].allowed_target_virtual_addresses == (
        0x4DE648,
        0x4DE650,
        0x4DE660,
        0x4DE670,
        0x4DE680,
        0x4DE690,
        0x4DE6A0,
    )


def test_symbol_resolution_rejects_absolute_or_reserved_definition() -> None:
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    definition = _FakeView(
        1,
        (
            _symbol(0, defined=False),
            _symbol(1, defined=True, section_index=0xFFF1),
        ),
    )
    with pytest.raises(StartupRelocationError, match="reserved section index"):
        relocation._resolve_symbol(requester, 1, (requester, definition), (0, 1))


def test_symbol_resolution_rejects_missing_index_and_unresolved_name() -> None:
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    with pytest.raises(StartupRelocationError, match="zero or out of range"):
        relocation._resolve_symbol(requester, 0, (requester,), (0,))
    with pytest.raises(StartupRelocationError, match="zero or out of range"):
        relocation._resolve_symbol(requester, 2, (requester,), (0,))
    with pytest.raises(StartupRelocationError, match="exact dependency"):
        relocation._resolve_symbol(requester, 1, (requester,), (0,))


class _SlotView:
    index = 0

    def file_to_address(self, offset: int, size: int, _label: str) -> int:
        assert (offset, size) == (0x80, 8)
        return 0x800


def _resolve_synthetic_slot(
    writers: tuple[relocation._Relocation, ...], *, word_value: int = 0
):
    word = SimpleNamespace(file_offset=0x80, value=word_value, raw_sha256="b" * 64)
    slot = SimpleNamespace(source_word=word, ordinal=0)
    control = SimpleNamespace(object_index=0)
    manifest = SimpleNamespace(
        objects=(
            SimpleNamespace(
                elf_type=relocation.ET_DYN,
                executable_segments=(
                    SimpleNamespace(virtual_address=0x1000, file_size=0x100),
                ),
            ),
        )
    )
    return relocation._resolve_array_slot(
        manifest,
        control,
        slot,
        "init_array_slot",
        (_SlotView(),),
        ({0x800: writers} if writers else {},),
        (0,),
    )


def _relocation_record(kind: int, *, encoding: str = "rela") -> relocation._Relocation:
    return relocation._Relocation(
        0,
        0x800,
        kind,
        0,
        0x100,
        encoding,
        0x600,
        "a" * 64,
    )


def test_irelative_is_rejected_before_any_resolver_execution() -> None:
    with pytest.raises(StartupRelocationError, match="requires resolver execution"):
        _resolve_synthetic_slot(
            (_relocation_record(relocation._R_X86_64_IRELATIVE),)
        )


def test_et_dyn_literal_and_ambiguous_writer_fail_closed() -> None:
    with pytest.raises(StartupRelocationError, match="ET_DYN.*lacks"):
        _resolve_synthetic_slot((), word_value=0x900)

    duplicate = _relocation_record(relocation._R_X86_64_RELATIVE)
    with pytest.raises(StartupRelocationError, match="multiple relocation writers"):
        _resolve_synthetic_slot((duplicate, duplicate))


def test_zero_relr_implicit_addend_and_unknown_relocation_fail_closed() -> None:
    with pytest.raises(StartupRelocationError, match="zero implicit addend"):
        _resolve_synthetic_slot(
            (_relocation_record(0, encoding="relr"),), word_value=0
        )

    with pytest.raises(StartupRelocationError, match="unsupported relocation type"):
        _resolve_synthetic_slot((_relocation_record(0xDEAD),), word_value=0x900)


def test_resolved_target_outside_file_backed_executable_bytes_rejects() -> None:
    with pytest.raises(StartupRelocationError, match="outside exact file-backed"):
        _resolve_synthetic_slot(
            (_relocation_record(relocation._R_X86_64_RELATIVE),),
            word_value=0,
        )


def test_public_ordinary_symbol_batch_reuses_exact_d8i1_lookup() -> None:
    source = resolve_startup_relocations(_pinned_startup())
    expected = next(root.symbol for root in source.roots if root.symbol is not None)
    key = (expected.requester_object_index, expected.reference_symbol_index)

    assert resolve_ordinary_function_symbols(source, (key,)) == (expected,)
    assert resolve_ordinary_function_symbol(source, *key) == expected


def test_public_ordinary_symbol_attempts_preserve_success_rows() -> None:
    source = resolve_startup_relocations(_pinned_startup())
    expected = next(root.symbol for root in source.roots if root.symbol is not None)
    key = (expected.requester_object_index, expected.reference_symbol_index)

    assert resolve_ordinary_function_attempts(source, (key,)) == (
        OrdinaryFunctionResolutionAttempt(key[0], key[1], expected, None),
    )


def test_public_ordinary_symbol_attempts_classify_only_semantic_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = resolve_startup_relocations(_pinned_startup())
    key = (0, 1)
    requester = _FakeView(0, (_symbol(0, defined=False), _symbol(1, defined=False)))
    manifest = SimpleNamespace()
    held = (b"held",)
    monkeypatch.setattr(
        relocation,
        "_ordinary_resolution_context",
        lambda *_args, **_kwargs: (None, manifest, held, (requester,), (0,)),
    )
    monkeypatch.setattr(relocation, "_finish_ordinary_resolution", lambda *_args: None)

    def unsupported(*_args: object, **_kwargs: object) -> None:
        raise relocation.OrdinaryFunctionUnsupported(
            "weak_definition", "unsupported fixture"
        )

    monkeypatch.setattr(relocation, "_resolve_symbol", unsupported)
    assert resolve_ordinary_function_attempts(source, (key,)) == (
        OrdinaryFunctionResolutionAttempt(key[0], key[1], None, "weak_definition"),
    )

    def malformed(*_args: object, **_kwargs: object) -> None:
        raise StartupRelocationError("malformed fixture")

    monkeypatch.setattr(relocation, "_resolve_symbol", malformed)
    with pytest.raises(StartupRelocationError, match="malformed fixture"):
        resolve_ordinary_function_attempts(source, (key,))


@pytest.mark.parametrize(
    "references",
    [[(4, 123)], ((4, 123), (4, 123)), ((4, 124), (4, 123))],
)
def test_public_ordinary_symbol_batch_requires_canonical_bounded_tuple(
    references: object,
) -> None:
    source = resolve_startup_relocations(_pinned_startup())
    with pytest.raises(ValueError, match="canonical and bounded"):
        resolve_ordinary_function_symbols(source, references)  # type: ignore[arg-type]


def test_public_ordinary_symbol_query_rejects_bad_source_and_object() -> None:
    source = resolve_startup_relocations(_pinned_startup())
    with pytest.raises(TypeError, match="one exact"):
        resolve_ordinary_function_symbols(object(), ())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outside the held closure"):
        resolve_ordinary_function_symbols(source, ((99, 1),))


def test_public_ordinary_symbol_query_deadline_is_fail_closed() -> None:
    source = resolve_startup_relocations(_pinned_startup())
    with pytest.raises(ValueError, match="finite"):
        resolve_ordinary_function_symbols(
            source, (), deadline_monotonic=float("nan")
        )
    with pytest.raises(StartupRelocationError, match="deadline expired"):
        resolve_ordinary_function_symbols(source, (), deadline_monotonic=0.0)
