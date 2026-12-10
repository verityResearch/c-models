from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest

from src.verification.forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ClosureObject,
    ClosureEdge,
    ExecutableLoadSegment,
    ObjectClosureManifest,
)
from src.verification.forward_edge_runtime_object_bijection import (
    BACKEND,
    RuntimeHeldObject,
    RuntimeKernelExecPolicy,
    RuntimeObjectBijectionError,
    RuntimeObjectMap,
    RuntimeObjectSeal,
    RuntimeWritableFd,
    validate_runtime_object_bijection,
)


ZERO = "0" * 64
ROOT_SHA = "1" * 64
LOADER_SHA = "2" * 64
ROOT_LIVE = hashlib.sha256(b"root executable pages").hexdigest()
LOADER_LIVE = hashlib.sha256(b"loader executable pages").hexdigest()
VDSO_SHA = hashlib.sha256(b"bound current vdso").hexdigest()
ROOT_PATH = "/sbx/app"
LOADER_PATH = "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
LOADER_NAME = "ld-linux-x86-64.so.2"
LOADER_BIAS = 0x7000_0000
VDSO_START = 0x7FFF_0000
VSYSCALL_START = 0xFFFF_FFFF_FF60_0000


def closure_manifest(
    *,
    root_segments: tuple[ExecutableLoadSegment, ...] | None = None,
    root_size: int = 0x5000,
) -> ObjectClosureManifest:
    root = ClosureObject(
        ROOT_PATH,
        ET_EXEC,
        ROOT_SHA,
        root_size,
        None,
        (),
        root_segments
        or (ExecutableLoadSegment(0x401000, 0x1800, 0x1000, 0x1800, 0x1000),),
        "root",
    )
    loader = ClosureObject(
        LOADER_PATH,
        ET_DYN,
        LOADER_SHA,
        0x5000,
        LOADER_NAME,
        (),
        (ExecutableLoadSegment(0x1000, 0x1800, 0x1000, 0x1800, 0x1000),),
        "interpreter",
    )
    return ObjectClosureManifest(
        image_sha256="sha256:" + "a" * 64,
        resolver_policy_sha256="b" * 64,
        loader_policy_sha256="c" * 64,
        environment_sha256="d" * 64,
        cache_sha256=hashlib.sha256(b"").hexdigest(),
        cache_disabled=True,
        preload_absent=True,
        hwcaps_variants_absent=True,
        system_directories=("/usr/lib/x86_64-linux-gnu",),
        interpreter_request="/lib64/" + LOADER_NAME,
        interpreter_index=1,
        objects=(root, loader),
        edges=(),
    )


def held_objects(
    manifest: ObjectClosureManifest,
) -> tuple[RuntimeHeldObject, ...]:
    return tuple(
        RuntimeHeldObject(
            index,
            item.canonical_path,
            item.sha256,
            item.size,
            "08:01",
            101 + index,
            10 + index,
        )
        for index, item in enumerate(manifest.objects)
    )


def object_map(
    held: RuntimeHeldObject,
    *,
    start: int,
    end: int,
    offset: int,
    descriptor: int,
    live: str,
    permissions: str = "r-xp",
    path: str | None = None,
) -> RuntimeObjectMap:
    return RuntimeObjectMap(
        start,
        end,
        permissions,
        offset,
        held.device,
        held.inode,
        held.canonical_path if path is None else path,
        descriptor,
        held.device,
        held.inode,
        held.size,
        held.sha256,
        live,
        live,
    )


def kernel_policy(
    *,
    vsyscall_permissions: str | None = "--xp",
) -> RuntimeKernelExecPolicy:
    return RuntimeKernelExecPolicy(
        0x2000,
        VDSO_SHA,
        "r-xp",
        vsyscall_permissions,
    )


def vdso_map(**changes: object) -> RuntimeObjectMap:
    row = RuntimeObjectMap(
        VDSO_START,
        VDSO_START + 0x2000,
        "r-xp",
        0,
        "00:00",
        0,
        "[vdso]",
        expected_live_sha256=VDSO_SHA,
        live_sha256=VDSO_SHA,
    )
    return replace(row, **changes)


def vsyscall_map(**changes: object) -> RuntimeObjectMap:
    row = RuntimeObjectMap(
        VSYSCALL_START,
        VSYSCALL_START + 0x1000,
        "--xp",
        0,
        "00:00",
        0,
        "[vsyscall]",
    )
    return replace(row, **changes)


def clean_evidence(
    manifest: ObjectClosureManifest | None = None,
    *,
    vsyscall_permissions: str | None = "--xp",
) -> tuple[
    ObjectClosureManifest,
    tuple[RuntimeHeldObject, ...],
    tuple[RuntimeObjectMap, ...],
    RuntimeKernelExecPolicy,
]:
    manifest = manifest or closure_manifest()
    held = held_objects(manifest)
    maps = [
        object_map(
            held[0],
            start=0x401000,
            end=0x403000,
            offset=0x1000,
            descriptor=20,
            live=ROOT_LIVE,
        ),
        object_map(
            held[1],
            start=LOADER_BIAS + 0x1000,
            end=LOADER_BIAS + 0x3000,
            offset=0x1000,
            descriptor=21,
            live=LOADER_LIVE,
        ),
        vdso_map(),
    ]
    if vsyscall_permissions is not None:
        maps.append(vsyscall_map(permissions=vsyscall_permissions))
    return (
        manifest,
        held,
        tuple(sorted(maps)),
        kernel_policy(vsyscall_permissions=vsyscall_permissions),
    )


def validate_clean(
    manifest: ObjectClosureManifest | None = None,
    held: tuple[RuntimeHeldObject, ...] | None = None,
    maps: tuple[RuntimeObjectMap, ...] | None = None,
    writable_fds: tuple[RuntimeWritableFd, ...] = (),
    policy: RuntimeKernelExecPolicy | None = None,
    expected_closure_sha256: str | None = None,
    expected_kernel_policy_sha256: str | None = None,
    snapshot_pid: int | None = None,
    snapshot_start_time_ticks: int | None = None,
    snapshot_sha256: str | None = None,
) -> RuntimeObjectSeal:
    if manifest is None or held is None or maps is None or policy is None:
        clean_manifest, clean_held, clean_maps, clean_policy = clean_evidence(
            manifest
        )
        manifest = manifest or clean_manifest
        held = held or clean_held
        maps = maps or clean_maps
        policy = policy or clean_policy
    return validate_runtime_object_bijection(
        manifest,
        held,
        maps,
        writable_fds,
        expected_closure_sha256=(
            manifest.digest()
            if expected_closure_sha256 is None
            else expected_closure_sha256
        ),
        expected_kernel_policy_sha256=(
            policy.digest()
            if expected_kernel_policy_sha256 is None
            else expected_kernel_policy_sha256
        ),
        kernel_policy=policy,
        snapshot_pid=snapshot_pid,
        snapshot_start_time_ticks=snapshot_start_time_ticks,
        snapshot_sha256=snapshot_sha256,
    )


def replace_path_map(
    maps: tuple[RuntimeObjectMap, ...],
    target_path: str,
    **changes: object,
) -> tuple[RuntimeObjectMap, ...]:
    found = False
    result = []
    for row in maps:
        if row.path == target_path and not found:
            row = replace(row, **changes)
            found = True
        result.append(row)
    assert found
    return tuple(sorted(result))


def test_clean_snapshot_mints_deterministic_non_authoritative_seal() -> None:
    manifest, held, maps, policy = clean_evidence()

    first = validate_clean(manifest, held, maps, policy=policy)
    second = validate_clean(manifest, held, maps, policy=policy)

    assert first == second
    assert first.backend == BACKEND
    assert first.snapshot_only is True
    assert first.closure_sha256 == manifest.digest()
    assert first.load_biases == ((0, 0), (1, LOADER_BIAS))
    assert first.digest() == first.seal_sha256
    assert hashlib.sha256(first.canonical_bytes()).hexdigest() == first.digest()
    assert hashlib.sha256(policy.canonical_bytes()).hexdigest() == policy.digest()


def test_legacy_seal_bytes_and_digest_remain_stable_without_snapshot_binding() -> None:
    seal = validate_clean()

    assert seal.snapshot_pid is None
    assert seal.snapshot_start_time_ticks is None
    assert seal.snapshot_sha256 is None
    assert b'"snapshot_binding"' not in seal.canonical_bytes()
    assert seal.digest() == (
        "f8ceafb206b42435d838da31e3f59564bd96a4f02b5996fb8e2e308657da52a5"
    )


def test_optional_snapshot_binding_is_complete_and_digest_bound() -> None:
    snapshot_sha256 = "e" * 64
    seal = validate_clean(
        snapshot_pid=17,
        snapshot_start_time_ticks=123_456,
        snapshot_sha256=snapshot_sha256,
    )

    assert seal.snapshot_pid == 17
    assert seal.snapshot_start_time_ticks == 123_456
    assert seal.snapshot_sha256 == snapshot_sha256
    assert b'"snapshot_binding"' in seal.canonical_bytes()
    assert seal.digest() != validate_clean().digest()


@pytest.mark.parametrize(
    ("snapshot_pid", "snapshot_start_time_ticks", "snapshot_sha256"),
    (
        (17, None, "e" * 64),
        (None, 123_456, "e" * 64),
        (17, 123_456, None),
        (0, 123_456, "e" * 64),
        (17, 0, "e" * 64),
        (17, 123_456, "E" * 64),
    ),
)
def test_snapshot_binding_rejects_partial_or_malformed_identity(
    snapshot_pid: int | None,
    snapshot_start_time_ticks: int | None,
    snapshot_sha256: str | None,
) -> None:
    with pytest.raises((RuntimeObjectBijectionError, ValueError)):
        validate_clean(
            snapshot_pid=snapshot_pid,
            snapshot_start_time_ticks=snapshot_start_time_ticks,
            snapshot_sha256=snapshot_sha256,
        )


def test_seal_cannot_be_minted_through_public_constructor() -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(TypeError, match="minted by validation"):
        RuntimeObjectSeal(
            object(), manifest.digest(), held, maps, (), ((0, 0),), policy
        )


def test_seal_rejects_schema_tampering_before_returning_canonical_bytes() -> None:
    seal = validate_clean()
    object.__setattr__(seal, "snapshot_only", False)

    with pytest.raises(RuntimeObjectBijectionError, match="schema is stale"):
        seal.canonical_bytes()


def test_expected_closure_digest_is_a_required_keyword() -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(TypeError, match="expected_closure_sha256"):
        validate_runtime_object_bijection(
            manifest,
            held,
            maps,
            expected_kernel_policy_sha256=policy.digest(),
            kernel_policy=policy,
        )  # type: ignore[call-arg]


def test_expected_kernel_policy_digest_is_a_required_keyword() -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(TypeError, match="expected_kernel_policy_sha256"):
        validate_runtime_object_bijection(
            manifest,
            held,
            maps,
            expected_closure_sha256=manifest.digest(),
            kernel_policy=policy,
        )  # type: ignore[call-arg]


@pytest.mark.parametrize("pin", ("F" * 64, "f" * 64))
def test_expected_closure_digest_must_be_lowercase_and_exact(pin: str) -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(ValueError, match="lowercase|trusted digest pin"):
        validate_clean(
            manifest,
            held,
            maps,
            policy=policy,
            expected_closure_sha256=pin,
        )


@pytest.mark.parametrize("pin", ("F" * 64, "f" * 64))
def test_expected_kernel_policy_digest_must_be_lowercase_and_exact(
    pin: str,
) -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(ValueError, match="lowercase|trusted digest pin"):
        validate_clean(
            manifest,
            held,
            maps,
            policy=policy,
            expected_kernel_policy_sha256=pin,
        )


def test_trusted_kernel_pin_rejects_semantic_policy_mutation() -> None:
    manifest, held, maps, policy = clean_evidence()
    mutated = replace(policy, vsyscall_permissions="r-xp")

    with pytest.raises(RuntimeObjectBijectionError, match="trusted digest pin"):
        validate_clean(
            manifest,
            held,
            maps,
            policy=mutated,
            expected_kernel_policy_sha256=policy.digest(),
        )


def test_trusted_digest_pin_rejects_directly_forged_dependency_semantics() -> None:
    manifest, held, maps, policy = clean_evidence()
    root = replace(manifest.objects[0], needed=(LOADER_NAME,))
    forged = ObjectClosureManifest(
        image_sha256=manifest.image_sha256,
        resolver_policy_sha256=manifest.resolver_policy_sha256,
        loader_policy_sha256=manifest.loader_policy_sha256,
        environment_sha256=manifest.environment_sha256,
        cache_sha256=manifest.cache_sha256,
        cache_disabled=manifest.cache_disabled,
        preload_absent=manifest.preload_absent,
        hwcaps_variants_absent=manifest.hwcaps_variants_absent,
        system_directories=manifest.system_directories,
        interpreter_request=manifest.interpreter_request,
        interpreter_index=manifest.interpreter_index,
        objects=(root, manifest.objects[1]),
        edges=(ClosureEdge(0, 0, LOADER_NAME, 1),),
    )

    assert forged.objects[0].sha256 == manifest.objects[0].sha256
    with pytest.raises(RuntimeObjectBijectionError, match="trusted digest pin"):
        validate_clean(
            forged,
            held,
            maps,
            policy=policy,
            expected_closure_sha256=manifest.digest(),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("object_index", 1, "index, path, digest, or size"),
        ("canonical_path", "/sbx/other", "index, path, digest, or size"),
        ("sha256", "f" * 64, "index, path, digest, or size"),
        ("size", 0x4000, "index, path, digest, or size"),
    ),
)
def test_held_object_must_exactly_match_planned_object(
    field: str,
    value: object,
    message: str,
) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = (replace(held[0], **{field: value}), held[1])

    with pytest.raises(RuntimeObjectBijectionError, match=message):
        validate_clean(manifest, hostile, maps, policy=policy)


@pytest.mark.parametrize("field", ("inode", "descriptor_number"))
def test_held_object_runtime_capabilities_are_unique(field: str) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = (held[0], replace(held[1], **{field: getattr(held[0], field)}))

    with pytest.raises(RuntimeObjectBijectionError, match="not unique|not bijective"):
        validate_clean(manifest, hostile, maps, policy=policy)


def test_held_object_cardinality_and_tuple_type_are_exact() -> None:
    manifest, held, maps, policy = clean_evidence()

    for hostile in (held[:-1], list(held)):
        with pytest.raises(
            RuntimeObjectBijectionError, match="closure cardinality"
        ):
            validate_runtime_object_bijection(
                manifest,
                hostile,
                maps,
                expected_closure_sha256=manifest.digest(),
                expected_kernel_policy_sha256=policy.digest(),
                kernel_policy=policy,  # type: ignore[arg-type]
            )


def test_split_vmas_covering_one_pf_x_union_are_allowed() -> None:
    manifest, held, maps, policy = clean_evidence()
    root = next(row for row in maps if row.path == ROOT_PATH)
    split = (
        replace(
            root,
            end=0x402000,
            map_file_descriptor=30,
            expected_live_sha256="3" * 64,
            live_sha256="3" * 64,
        ),
        replace(
            root,
            start=0x402000,
            file_offset=0x2000,
            map_file_descriptor=31,
            expected_live_sha256="4" * 64,
            live_sha256="4" * 64,
        ),
    )
    hostile = tuple(sorted(row for row in maps if row is not root))
    split_maps = tuple(sorted((*hostile, *split)))

    seal = validate_clean(manifest, held, split_maps, policy=policy)

    assert seal.load_biases[0] == (0, 0)


def test_multiple_noncontiguous_pf_x_segments_have_exact_multiset() -> None:
    segments = (
        ExecutableLoadSegment(0x401000, 0x1000, 0x1000, 0x1000, 0x1000),
        ExecutableLoadSegment(0x403000, 0x1000, 0x3000, 0x1000, 0x1000),
    )
    manifest = closure_manifest(root_segments=segments)
    _, held, maps, policy = clean_evidence(manifest)
    maps = tuple(row for row in maps if row.path != ROOT_PATH)
    root_maps = (
        object_map(
            held[0], start=0x401000, end=0x402000, offset=0x1000,
            descriptor=40, live="5" * 64,
        ),
        object_map(
            held[0], start=0x403000, end=0x404000, offset=0x3000,
            descriptor=41, live="6" * 64,
        ),
    )

    seal = validate_clean(
        manifest, held, tuple(sorted((*maps, *root_maps))), policy=policy
    )

    assert seal.load_biases[0] == (0, 0)


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"map_file_descriptor": None, "map_file_device": None,
          "map_file_inode": None, "map_file_size": None,
          "map_file_sha256": None}, "lacks held map-files evidence"),
        ({"map_file_device": "08:02"}, "proc-map and map-files identities"),
        ({"map_file_inode": 999}, "proc-map and map-files identities"),
        ({"map_file_size": 0x4000}, "differs from held object"),
        ({"map_file_sha256": "f" * 64}, "differs from held object"),
        ({"expected_live_sha256": None, "live_sha256": None},
         "live bytes differ"),
        ({"live_sha256": "f" * 64}, "live bytes differ"),
    ),
)
def test_executable_map_requires_exact_map_files_and_live_bytes(
    changes: dict[str, object],
    message: str,
) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = replace_path_map(maps, ROOT_PATH, **changes)

    with pytest.raises(RuntimeObjectBijectionError, match=message):
        validate_clean(manifest, held, hostile, policy=policy)


@pytest.mark.parametrize("permissions", ("rwxp", "r-xs", "--xp"))
def test_object_executable_maps_reject_writable_shared_or_noncanonical_permissions(
    permissions: str,
) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = replace_path_map(maps, ROOT_PATH, permissions=permissions)

    with pytest.raises(RuntimeObjectBijectionError, match="noncanonical"):
        validate_clean(manifest, held, hostile, policy=policy)


@pytest.mark.parametrize(
    "rogue",
    (
        RuntimeObjectMap(
            0x6000_0000, 0x6000_1000, "r-xp", 0, "08:02", 900,
            "/usr/lib/x86_64-linux-gnu/librogue.so",
            50, "08:02", 900, 0x1000, "9" * 64, "8" * 64, "8" * 64,
        ),
        RuntimeObjectMap(
            0x6000_0000, 0x6000_1000, "r-xp", 0, "00:00", 0, "",
        ),
        RuntimeObjectMap(
            0x6000_0000, 0x6000_1000, "r-xp", 0, "00:01", 901,
            "/memfd:rogue",
            51, "00:01", 901, 0x1000, "7" * 64, "6" * 64, "6" * 64,
        ),
        RuntimeObjectMap(
            0x6000_0000, 0x6000_1000, "r-xp", 0, "08:03", 902,
            "/opt/librogue.so (deleted)",
            52, "08:03", 902, 0x1000, "5" * 64, "4" * 64, "4" * 64,
        ),
    ),
)
def test_unknown_stable_anonymous_memfd_and_deleted_rx_all_reject(
    rogue: RuntimeObjectMap,
) -> None:
    manifest, held, maps, policy = clean_evidence()

    with pytest.raises(RuntimeObjectBijectionError, match="unexpected executable"):
        validate_clean(
            manifest, held, tuple(sorted((*maps, rogue))), policy=policy
        )


def test_missing_executable_object_rejects() -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = tuple(row for row in maps if row.path != LOADER_PATH)

    with pytest.raises(RuntimeObjectBijectionError, match="no executable"):
        validate_clean(manifest, held, hostile, policy=policy)


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"end": 0x402000}, "gap, extension, or missing"),
        ({"end": 0x404000}, "outside PF_X|gap, extension, or missing"),
        ({"start": 0x501000, "end": 0x503000}, "ET_EXEC runtime load bias"),
    ),
)
def test_pf_x_gaps_extensions_and_et_exec_relocation_reject(
    changes: dict[str, object],
    message: str,
) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = replace_path_map(maps, ROOT_PATH, **changes)

    with pytest.raises(RuntimeObjectBijectionError, match=message):
        validate_clean(manifest, held, hostile, policy=policy)


def test_duplicate_object_instance_rejects_even_with_same_identity_and_bytes() -> None:
    manifest, held, maps, policy = clean_evidence()
    root = next(row for row in maps if row.path == ROOT_PATH)
    duplicate = replace(
        root,
        start=0x601000,
        end=0x603000,
        map_file_descriptor=60,
    )

    with pytest.raises(RuntimeObjectBijectionError, match="overlaps or duplicates"):
        validate_clean(
            manifest, held, tuple(sorted((*maps, duplicate))), policy=policy
        )


def test_split_rows_with_two_load_biases_reject() -> None:
    manifest, held, maps, policy = clean_evidence()
    root = next(row for row in maps if row.path == ROOT_PATH)
    first = replace(
        root,
        end=0x402000,
        map_file_descriptor=61,
        expected_live_sha256="a" * 64,
        live_sha256="a" * 64,
    )
    second = replace(
        root,
        start=0x502000,
        end=0x503000,
        file_offset=0x2000,
        map_file_descriptor=62,
        expected_live_sha256="b" * 64,
        live_sha256="b" * 64,
    )
    hostile = tuple(sorted((
        *(row for row in maps if row is not root), first, second,
    )))

    with pytest.raises(RuntimeObjectBijectionError, match="duplicate or inconsistent"):
        validate_clean(manifest, held, hostile, policy=policy)


def test_writable_alias_of_dependency_pf_x_pages_rejects() -> None:
    manifest, held, maps, policy = clean_evidence()
    alias = object_map(
        held[1],
        start=0x7100_0000,
        end=0x7100_1000,
        offset=0x1000,
        descriptor=70,
        live="c" * 64,
        permissions="rw-p",
    )

    with pytest.raises(RuntimeObjectBijectionError, match="writable alias"):
        validate_clean(
            manifest, held, tuple(sorted((*maps, alias))), policy=policy
        )


def test_writable_alias_cannot_spoof_proc_identity_away_from_map_file() -> None:
    manifest, held, maps, policy = clean_evidence()
    alias = replace(
        object_map(
            held[1],
            start=0x7100_0000,
            end=0x7100_1000,
            offset=0x1000,
            descriptor=71,
            live="d" * 64,
            permissions="rw-p",
        ),
        device="08:09",
        inode=999,
    )

    with pytest.raises(
        RuntimeObjectBijectionError,
        match="proc-map and map-files identities differ",
    ):
        validate_clean(
            manifest, held, tuple(sorted((*maps, alias))), policy=policy
        )


def test_writable_descriptor_for_any_closure_object_rejects_by_identity() -> None:
    manifest, held, maps, policy = clean_evidence()
    descriptor = RuntimeWritableFd(
        9,
        "/proc/self/fd/9",
        held[1].device,
        held[1].inode,
    )

    with pytest.raises(RuntimeObjectBijectionError, match="writable descriptor"):
        validate_clean(manifest, held, maps, (descriptor,), policy)


def test_proc_display_alias_is_diagnostic_not_object_authority() -> None:
    manifest, held, maps, policy = clean_evidence()
    loader = next(row for row in maps if row.path == LOADER_PATH)
    alias = replace(loader, path="/lib/x86_64-linux-gnu/" + LOADER_NAME)
    hostile = tuple(sorted((*(row for row in maps if row is not loader), alias)))

    seal = validate_clean(manifest, held, hostile, policy=policy)

    assert alias in seal.maps
    assert seal.load_biases[1] == (1, LOADER_BIAS)


def test_path_only_writable_fd_alias_does_not_override_fd_identity() -> None:
    manifest, held, maps, policy = clean_evidence()
    path_spoof = RuntimeWritableFd(9, ROOT_PATH, "08:09", 999)

    seal = validate_clean(manifest, held, maps, (path_spoof,), policy)

    assert seal.writable_fds == (path_spoof,)


def test_unknown_nonexecuting_map_remains_outside_snapshot_object_claim() -> None:
    manifest, held, maps, policy = clean_evidence()
    data = RuntimeObjectMap(
        0x6000_0000,
        0x6000_1000,
        "r--p",
        0,
        "08:07",
        700,
        "/usr/share/locale/data",
    )

    seal = validate_clean(
        manifest, held, tuple(sorted((*maps, data))), policy=policy
    )

    assert data in seal.maps


@pytest.mark.parametrize(
    ("mutator", "message"),
    (
        (lambda rows: tuple(row for row in rows if row.path != "[vdso]"),
         "exactly one vDSO"),
        (lambda rows: replace_path_map(rows, "[vdso]", permissions="rw-p"),
         "vDSO map differs"),
        (lambda rows: replace_path_map(
            rows, "[vdso]", end=VDSO_START + 0x3000),
         "vDSO map differs"),
        (lambda rows: replace_path_map(rows, "[vdso]", live_sha256="f" * 64),
         "vDSO map differs"),
        (lambda rows: replace_path_map(rows, "[vsyscall]", end=VSYSCALL_START + 0x2000),
         "vsyscall map differs"),
    ),
)
def test_kernel_exec_maps_are_exact_not_name_only(mutator, message: str) -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = tuple(sorted(mutator(maps)))

    with pytest.raises(RuntimeObjectBijectionError, match=message):
        validate_clean(manifest, held, hostile, policy=policy)


def test_vdso_aslr_start_varies_under_one_stable_policy_and_changes_seal() -> None:
    manifest, held, maps, policy = clean_evidence()
    shifted_start = VDSO_START + 0x20_0000
    shifted = replace_path_map(
        maps,
        "[vdso]",
        start=shifted_start,
        end=shifted_start + policy.vdso_size,
    )

    original_seal = validate_clean(manifest, held, maps, policy=policy)
    shifted_seal = validate_clean(manifest, held, shifted, policy=policy)

    assert b"vdso_start" not in policy.canonical_bytes()
    assert original_seal.kernel_policy.digest() == policy.digest()
    assert shifted_seal.kernel_policy.digest() == policy.digest()
    assert original_seal.digest() != shifted_seal.digest()


def test_native_readable_vsyscall_policy_clears_exact_matching_map() -> None:
    manifest, held, maps, policy = clean_evidence(
        vsyscall_permissions="r-xp"
    )

    seal = validate_clean(manifest, held, maps, policy=policy)

    assert seal.kernel_policy.vsyscall_permissions == "r-xp"


def test_vsyscall_permissions_mismatch_rejects() -> None:
    manifest, held, maps, policy = clean_evidence()
    native = replace_path_map(maps, "[vsyscall]", permissions="r-xp")

    with pytest.raises(RuntimeObjectBijectionError, match="vsyscall map differs"):
        validate_clean(manifest, held, native, policy=policy)


def test_vsyscall_absence_is_allowed_only_when_policy_binds_absence() -> None:
    manifest, held, maps, _policy = clean_evidence()
    without = tuple(row for row in maps if row.path != "[vsyscall]")

    seal = validate_clean(
        manifest,
        held,
        without,
        policy=kernel_policy(vsyscall_permissions=None),
    )

    assert seal.kernel_policy.vsyscall_permissions is None


def test_unexpected_kernel_named_executable_map_rejects() -> None:
    manifest, held, maps, policy = clean_evidence()
    rogue = RuntimeObjectMap(
        0x7FFE_0000, 0x7FFE_1000, "r-xp", 0, "00:00", 0, "[vectors]"
    )

    with pytest.raises(RuntimeObjectBijectionError, match="unexpected executable"):
        validate_clean(
            manifest, held, tuple(sorted((*maps, rogue))), policy=policy
        )


def test_page_rounded_pf_x_overlap_in_manifest_rejects() -> None:
    segments = (
        ExecutableLoadSegment(0x401000, 0x800, 0x1000, 0x800, 1),
        ExecutableLoadSegment(0x401800, 0x800, 0x1800, 0x800, 1),
    )
    manifest = closure_manifest(root_segments=segments)
    _, held, maps, policy = clean_evidence(manifest)

    with pytest.raises(RuntimeObjectBijectionError, match="regions overlap"):
        validate_clean(manifest, held, maps, policy=policy)


def test_pf_x_anonymous_page_tail_rejects_fail_closed() -> None:
    segment = ExecutableLoadSegment(
        0x401000, 0x3000, 0x1000, 0x1000, 0x1000
    )
    manifest = closure_manifest(root_segments=(segment,))
    _, held, maps, policy = clean_evidence(manifest)

    with pytest.raises(RuntimeObjectBijectionError, match="anonymous executable tail"):
        validate_clean(manifest, held, maps, policy=policy)


def test_pf_x_zero_fill_within_file_backed_final_page_is_supported() -> None:
    segment = ExecutableLoadSegment(
        0x401000, 0x1F00, 0x1000, 0x1800, 0x1000
    )
    manifest = closure_manifest(root_segments=(segment,))
    _, held, maps, policy = clean_evidence(manifest)

    seal = validate_clean(manifest, held, maps, policy=policy)

    assert seal.load_biases[0] == (0, 0)


def test_pf_x_file_span_beyond_object_size_rejects() -> None:
    segment = ExecutableLoadSegment(
        0x401000, 0x3000, 0x3000, 0x3000, 0x1000
    )
    manifest = closure_manifest(root_segments=(segment,), root_size=0x5000)
    _, held, maps, policy = clean_evidence(manifest)

    with pytest.raises(RuntimeObjectBijectionError, match="exceeds object bytes"):
        validate_clean(manifest, held, maps, policy=policy)


def test_map_file_descriptor_capability_cannot_be_reused_across_rows() -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = replace_path_map(maps, LOADER_PATH, map_file_descriptor=20)

    with pytest.raises(RuntimeObjectBijectionError, match="uniquely held"):
        validate_clean(manifest, held, hostile, policy=policy)


def test_map_file_descriptor_cannot_alias_parent_held_object_descriptor() -> None:
    manifest, held, maps, policy = clean_evidence()
    hostile = replace_path_map(
        maps, LOADER_PATH, map_file_descriptor=held[0].descriptor_number
    )

    with pytest.raises(RuntimeObjectBijectionError, match="capabilities overlap"):
        validate_clean(manifest, held, hostile, policy=policy)


def test_map_tuple_order_and_overlap_fail_closed() -> None:
    manifest, held, maps, policy = clean_evidence()
    with pytest.raises(RuntimeObjectBijectionError, match="not canonical"):
        validate_clean(manifest, held, tuple(reversed(maps)), policy=policy)

    overlap = RuntimeObjectMap(
        0x401000, 0x402000, "r--p", 0, "08:09", 909, "/other"
    )
    with pytest.raises(RuntimeObjectBijectionError, match="overlap"):
        validate_clean(
            manifest, held, tuple(sorted((*maps, overlap))), policy=policy
        )


def test_optional_map_evidence_ordering_cannot_escape_as_type_error() -> None:
    manifest, held, maps, policy = clean_evidence()
    root = maps[0]
    without_evidence = replace(
        root,
        map_file_descriptor=None,
        map_file_device=None,
        map_file_inode=None,
        map_file_size=None,
        map_file_sha256=None,
        expected_live_sha256=None,
        live_sha256=None,
    )

    with pytest.raises(RuntimeObjectBijectionError, match="canonical|overlap"):
        validate_clean(
            manifest,
            held,
            (root, without_evidence, *maps[1:]),
            policy=policy,
        )


def test_runtime_evidence_cardinality_caps_fail_closed() -> None:
    manifest, held, maps, policy = clean_evidence()
    descriptor = RuntimeWritableFd(9, "/proc/self/fd/9", "08:09", 999)

    with pytest.raises(RuntimeObjectBijectionError, match="maps.*bounded"):
        validate_clean(manifest, held, maps * 1025, policy=policy)
    with pytest.raises(RuntimeObjectBijectionError, match="descriptors.*bounded"):
        validate_clean(
            manifest,
            held,
            maps,
            (descriptor,) * 4097,
            policy,
        )


@pytest.mark.parametrize("size", (0, 0x1800, 1024 * 1024 + 0x1000))
def test_kernel_policy_rejects_malformed_or_unbounded_vdso_size(size: int) -> None:
    with pytest.raises(ValueError, match="vDSO size"):
        RuntimeKernelExecPolicy(size, VDSO_SHA, "r-xp", "--xp")


@pytest.mark.parametrize("page_size", (4096.0, True, 8192))
def test_kernel_policy_requires_exact_integer_page_size(page_size: object) -> None:
    with pytest.raises(ValueError, match="4096-byte pages"):
        RuntimeKernelExecPolicy(
            0x2000,
            VDSO_SHA,
            "r-xp",
            "--xp",
            page_size,  # type: ignore[arg-type]
        )


def test_runtime_map_rejects_file_span_overflow() -> None:
    with pytest.raises(ValueError, match="overflows"):
        RuntimeObjectMap(
            0x1000,
            0x2000,
            "r--p",
            (1 << 64) - 1,
            "08:01",
            1,
            ROOT_PATH,
        )


@pytest.mark.parametrize(
    ("path", "message"),
    (("\ud800", "valid UTF-8"), ("é" * 2049, "hard byte capacity")),
)
def test_runtime_map_rejects_invalid_or_over_byte_cap_unicode_path(
    path: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RuntimeObjectMap(0x1000, 0x2000, "r--p", 0, "08:01", 1, path)


def test_valid_unicode_diagnostic_path_is_sealed_deterministically() -> None:
    manifest, held, maps, policy = clean_evidence()
    diagnostic = RuntimeObjectMap(
        0x6000_0000,
        0x6000_1000,
        "r--p",
        0,
        "08:09",
        999,
        "/tmp/λ",
    )

    seal = validate_clean(
        manifest,
        held,
        tuple(sorted((*maps, diagnostic))),
        policy=policy,
    )

    assert diagnostic in seal.maps
    assert b"\\u03bb" in seal.canonical_bytes()


def test_runtime_dataclasses_reject_bool_partial_evidence_and_bad_device() -> None:
    with pytest.raises(ValueError, match="index"):
        RuntimeHeldObject(True, ROOT_PATH, ROOT_SHA, 1, "08:01", 1, 1)
    with pytest.raises(ValueError, match="complete or absent"):
        RuntimeObjectMap(
            0x1000, 0x2000, "r-xp", 0, "08:01", 1, ROOT_PATH,
            map_file_descriptor=3,
        )
    with pytest.raises(ValueError, match="canonical lowercase"):
        RuntimeWritableFd(3, ROOT_PATH, "8:1", 1)


def test_seal_digest_binds_snapshot_rows_and_kernel_policy() -> None:
    manifest, held, maps, policy = clean_evidence()
    base = validate_clean(manifest, held, maps, policy=policy)
    extra = RuntimeObjectMap(
        0x6000_0000, 0x6000_1000, "r--p", 0, "08:07", 700, "/data"
    )
    changed = validate_clean(
        manifest, held, tuple(sorted((*maps, extra))), policy=policy
    )

    assert base.digest() != changed.digest()


def test_snapshot_only_contract_names_missing_history_and_future_guarantees() -> None:
    import src.verification.forward_edge_runtime_object_bijection as module

    text = " ".join((module.__doc__ or "").split())
    for limitation in (
        "execution history",
        "future map stability",
        "startup/caller provenance",
        "control-flow integrity",
    ):
        assert limitation in text
