"""Contracts for default-off Phase-1C live-parent planning."""

from __future__ import annotations

import copy
from dataclasses import fields, replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import types

import pytest

from src.verification import forward_edge_live_parent as live_parent
from src.verification import (
    forward_edge_runtime_object_bijection as object_bijection,
)
from src.verification.forward_edge_disassembly import (
    DecodedInstruction,
    DisassemblyManifest,
    ExecutableSegment,
    FunctionEntry,
    ToolVersions,
)
from src.verification.forward_edge_live_parent import (
    CodeInstruction,
    CredentialPolicy,
    LiveParentPlan,
    LiveParentError,
    PHASE1D1_CREDENTIAL_POLICY,
    RuntimeExecutable,
    RuntimeBinding,
    RuntimeCredentials,
    RuntimeFd,
    RuntimeMap,
    RuntimeSnapshot,
    TraceAttestationSession,
    TraceStop,
    attest_next_block,
    attest_held_elf,
    attest_launcher,
    attest_runtime_block,
    attest_runtime_call,
    attest_runtime_snapshot,
    begin_trace_attestation,
    bind_runtime_snapshot,
    complete_trace_step,
    make_live_parent_plan,
    parse_proc_maps,
    validate_ordered_startup_transitions,
    validate_outer_call_transition,
    validate_bound_trace,
)
from src.verification.forward_edge_live_object_policy import (
    LiveObjectPolicy,
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_ordered_startup import (
    PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
    MainEntryAnchor,
    OrderedStartupPolicy,
    OrderedStartupTransition,
    make_phase1d5_eager_safe_fixture_ordered_startup_policy,
    make_phase1d5_safe_fixture_ordered_startup_policy,
)
from src.verification.forward_edge_object_closure import ET_EXEC
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap as SealedRuntimeMap,
    RuntimeObjectSeal,
    RuntimeWritableFd,
    validate_runtime_object_bijection,
)
from src.verification.forward_edge_tool_runner import (
    BoundDirectCall,
    HeldFinalElf,
    SnapshotIdentity,
    ToolRunnerError,
)
from src.verification.forward_edge_trace_model import TraceEntry, TraceStep


CALLER = 0x401000
WRAPPER = 0x401020
TARGET = 0x401040
CALLER_RETURN = CALLER + 5
RETURN = WRAPPER + 5
CALLER_CALL_BYTES = b"\xe8\x1b\x00\x00\x00"
CALL_BYTES = b"\xe8\x1b\x00\x00\x00"
TARGET_BYTES = b"\xc3"
CALLER_CALL_DIGEST = hashlib.sha256(CALLER_CALL_BYTES).hexdigest()
CALL_DIGEST = hashlib.sha256(CALL_BYTES).hexdigest()


def instruction(
    address: int,
    raw: bytes,
    terminator: str,
    *,
    stack_delta: int,
    fallthrough: int | None = None,
    target: int | None = None,
    scope: str = "none",
) -> DecodedInstruction:
    mnemonic = {
        "call_direct": "call",
        "call_indirect": "call",
        "jump_direct": "jmp",
        "jump_indirect": "jmp",
        "conditional": "jne",
        "ret": "ret",
        "none": "nop",
    }[terminator]
    operands = (
        f"0x{target:x}" if target is not None
        else "rax" if terminator in {"call_indirect", "jump_indirect"}
        else ""
    )
    return DecodedInstruction(
        address=address,
        raw_bytes=raw,
        mnemonic=mnemonic,
        operands=operands,
        stack_delta=stack_delta,
        terminator=terminator,
        fallthrough_rip=fallthrough,
        direct_target_rip=target,
        target_scope=scope,
        byte_digest=hashlib.sha256(raw).hexdigest(),
    )


def manifest(
    elf_sha256: str,
    *,
    candidate_instructions: tuple[DecodedInstruction, ...] | None = None,
) -> DisassemblyManifest:
    candidate = candidate_instructions or (
        instruction(TARGET, TARGET_BYTES, "ret", stack_delta=8),
    )
    candidate_size = candidate[-1].address + len(candidate[-1].raw_bytes) - TARGET
    return DisassemblyManifest(
        image_sha256="sha256:" + "7" * 64,
        tool_versions=ToolVersions(
            readelf="GNU readelf 2.42",
            objdump="GNU objdump 2.42",
            nm="GNU nm 2.42",
        ),
        elf_sha256=elf_sha256,
        executable_segments=(ExecutableSegment(
            virtual_address=CALLER,
            memory_size=0x100,
            file_offset=0,
            file_size=0x100,
            flags="RE",
            alignment=0x1000,
        ),),
        function_entries=(
            FunctionEntry(
                CALLER,
                6,
                "caller",
                "T",
                selected_root=True,
            ),
            FunctionEntry(
                WRAPPER,
                6,
                "wrapper",
                "T",
                selected_root=True,
            ),
            FunctionEntry(
                TARGET,
                candidate_size,
                "target",
                "T",
                direct_scope=True,
            ),
        ),
        root_entry_rips=(CALLER, WRAPPER),
        indirect_entry_rips=(),
        instructions=(
            instruction(
                CALLER,
                CALLER_CALL_BYTES,
                "call_direct",
                stack_delta=-8,
                fallthrough=CALLER_RETURN,
                target=WRAPPER,
                scope="candidate",
            ),
            instruction(CALLER_RETURN, b"\xc3", "ret", stack_delta=8),
            instruction(
                WRAPPER,
                CALL_BYTES,
                "call_direct",
                stack_delta=-8,
                fallthrough=RETURN,
                target=TARGET,
                scope="candidate",
            ),
            instruction(RETURN, b"\xc3", "ret", stack_delta=8),
            *candidate,
        ),
    )


def identity(info: os.stat_result) -> SnapshotIdentity:
    return SnapshotIdentity(
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_nlink),
        int(info.st_uid),
        int(info.st_gid),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    )


@pytest.fixture
def held(tmp_path: Path):
    path = tmp_path / "final.elf"
    data = b"held-final-elf"
    path.write_bytes(data)
    path.chmod(0o555)
    fd = os.open(path, os.O_RDONLY)
    digest = hashlib.sha256(data).hexdigest()
    value = HeldFinalElf(
        fd,
        str(path),
        identity(os.fstat(fd)),
        digest,
        manifest(digest),
        BoundDirectCall(
            CALLER,
            WRAPPER,
            CALLER,
            CALLER_RETURN,
            CALLER_CALL_DIGEST,
        ),
        BoundDirectCall(
            WRAPPER,
            TARGET,
            WRAPPER,
            RETURN,
            CALL_DIGEST,
        ),
    )
    try:
        yield value
    finally:
        os.close(fd)


@pytest.fixture
def launcher(tmp_path: Path) -> Path:
    path = tmp_path / "launcher"
    path.write_bytes(b"trusted launcher")
    path.chmod(0o555)
    return path


def plan_for(held: HeldFinalElf, launcher: Path, **kwargs):
    return make_live_parent_plan(
        held,
        launcher_path=str(launcher),
        **kwargs,
    )


def rebound_held(
    held: HeldFinalElf,
    *,
    manifest_value: DisassemblyManifest | None = None,
) -> HeldFinalElf:
    return HeldFinalElf(
        held._fd,
        held._path,
        held._identity,
        held._sha256,
        held.manifest if manifest_value is None else manifest_value,
        held.caller_call,
        held.direct_call,
        held.confinement_anchors,
    )


def rehashed_plan(plan: LiveParentPlan, **updates) -> LiveParentPlan:
    values = {
        item.name: getattr(plan, item.name)
        for item in fields(plan)
        if item.init
    }
    values.update(updates)
    payload = {
        name: values[name]
        for name in inspect.signature(live_parent._plan_payload).parameters
    }
    values["plan_sha256"] = hashlib.sha256(
        live_parent._plan_payload(**payload)
    ).hexdigest()
    return LiveParentPlan(**values)


def eager_phase1d4_plan(
    plan: LiveParentPlan,
) -> tuple[LiveParentPlan, int]:
    """Move the tiny plan onto the exact eager safe-fixture object policy."""
    historical, shift = phase1d4_plan(plan)
    return rehashed_plan(
        historical,
        live_object_policy=(
            make_phase1d5_eager_safe_fixture_live_object_policy()
        ),
    ), shift


def expected_device(plan) -> str:
    device = plan.elf_identity.device
    return f"{os.major(device):02x}:{os.minor(device):02x}"


def clean_maps(plan) -> tuple[RuntimeMap, ...]:
    device = expected_device(plan)
    inode = plan.elf_identity.inode
    path = plan.runtime_app_path
    return (
        RuntimeMap(0x401000, 0x402000, "r-xp", 0, device, inode, path),
        RuntimeMap(0x402000, 0x403000, "r--p", 0x1000, device, inode, path),
        RuntimeMap(0x403000, 0x404000, "rw-p", 0x2000, device, inode, path),
        RuntimeMap(0x700000, 0x701000, "rw-p", 0, "00:00", 0, "[heap]"),
    )


def clean_credentials() -> RuntimeCredentials:
    return RuntimeCredentials(
        uids=(65_534,) * 4,
        gids=(65_534,) * 4,
        supplementary_groups=(),
        cap_inheritable=0,
        cap_permitted=0,
        cap_effective=0,
        cap_bounding=0,
        cap_ambient=0,
        no_new_privs=1,
        seccomp_mode=2,
        seccomp_filters=2,
    )


def clean_snapshot(
    plan,
    *,
    executable: RuntimeExecutable | None = None,
    maps: tuple[RuntimeMap, ...] | None = None,
    tids: tuple[int, ...] = (17,),
    fds: tuple[RuntimeFd, ...] = (),
    start_time_ticks: int = 123_456,
    credentials: RuntimeCredentials | None = None,
) -> RuntimeSnapshot:
    return RuntimeSnapshot(
        17,
        start_time_ticks,
        executable or RuntimeExecutable(
            plan.runtime_app_path,
            expected_device(plan),
            plan.elf_identity.inode,
            plan.elf_sha256,
        ),
        clean_maps(plan) if maps is None else maps,
        tids,
        fds,
        credentials=credentials or clean_credentials(),
    )


def memory_reader(overrides: dict[int, bytes] | None = None):
    code = {
        CALLER: CALLER_CALL_BYTES,
        CALLER_RETURN: b"\xc3",
        WRAPPER: CALL_BYTES,
        RETURN: b"\xc3",
        TARGET: TARGET_BYTES,
    }
    code.update(overrides or {})

    def read(address: int, size: int) -> bytes:
        current = address
        data = bytearray()
        while len(data) < size:
            chunk = code.get(current)
            if chunk is None:
                break
            remaining = size - len(data)
            data.extend(chunk[:remaining])
            current += min(len(chunk), remaining)
        return bytes(data)

    return read


def caller_entry_for(*, tid: int = 17, **overrides) -> TraceEntry:
    values = {
        "tid": tid,
        "rip_before": CALLER,
        "rip_after": WRAPPER,
        "rsp_before": 0x8010,
        "rsp_after": 0x8008,
        "ssp_before": 0x9010,
        "ssp_after": 0x9008,
        "stack_return_rip": CALLER_RETURN,
        "shadow_return_rip": CALLER_RETURN,
        "byte_digest": CALLER_CALL_DIGEST,
    }
    values.update(overrides)
    return TraceEntry(**values)


def binding_for(plan, snapshot: RuntimeSnapshot | None = None):
    return bind_runtime_snapshot(
        plan,
        clean_snapshot(plan) if snapshot is None else snapshot,
        memory_reader(),
    )


def phase1d4_plan(plan: LiveParentPlan) -> tuple[LiveParentPlan, int]:
    """Move the tiny unit plan into the pinned root PF_X segment."""
    policy = make_phase1d4_safe_fixture_live_object_policy()
    root = policy.manifest.objects[0]
    segment = root.executable_segments[0]
    shift = segment.virtual_address - CALLER

    shifted_blocks = []
    for block in plan.blocks:
        start = block.start_rip + shift
        end = block.end_rip + shift
        shifted_blocks.append(
            replace(
                block,
                start_rip=start,
                end_rip=end,
                fallthrough_rip=(
                    None
                    if block.fallthrough_rip is None
                    else block.fallthrough_rip + shift
                ),
                direct_target_rip=(
                    None
                    if block.direct_target_rip is None
                    else block.direct_target_rip + shift
                ),
                byte_digest=hashlib.sha256(
                    (
                        f"cmodels-trace-block-v2:{plan.manifest_sha256}:"
                        f"{start:x}:{end:x}"
                    ).encode("ascii")
                ).hexdigest(),
            )
        )

    return rehashed_plan(
        plan,
        elf_sha256=root.sha256,
        runtime_app_path=policy.root_path,
        caller_rip=plan.caller_rip + shift,
        caller_call_rip=plan.caller_call_rip + shift,
        caller_return_rip=plan.caller_return_rip + shift,
        wrapper_rip=plan.wrapper_rip + shift,
        target_entry_rip=plan.target_entry_rip + shift,
        call_rip=plan.call_rip + shift,
        root_return_rip=plan.root_return_rip + shift,
        trusted_ranges=tuple(
            (start + shift, end + shift) for start, end in plan.trusted_ranges
        ),
        executable_segments=(
            ExecutableSegment(
                segment.virtual_address,
                segment.memory_size,
                segment.file_offset,
                segment.file_size,
                "RE",
                segment.alignment,
            ),
        ),
        code_instructions=tuple(
            replace(item, address=item.address + shift)
            for item in plan.code_instructions
        ),
        indirect_target_rips=tuple(
            address + shift for address in plan.indirect_target_rips
        ),
        blocks=tuple(shifted_blocks),
        live_object_policy=policy,
    ), shift


def phase1d5_plan(plan: LiveParentPlan) -> LiveParentPlan:
    """Move the tiny plan to the exact pinned safe-fixture ``main`` RIP."""
    phase1d4, _shift = phase1d4_plan(plan)
    policy = make_phase1d5_safe_fixture_ordered_startup_policy()
    delta = policy.caller_rip - phase1d4.caller_rip
    shifted_blocks = tuple(
        replace(
            block,
            start_rip=block.start_rip + delta,
            end_rip=block.end_rip + delta,
            fallthrough_rip=(
                None
                if block.fallthrough_rip is None
                else block.fallthrough_rip + delta
            ),
            direct_target_rip=(
                None
                if block.direct_target_rip is None
                else block.direct_target_rip + delta
            ),
            byte_digest=hashlib.sha256(
                (
                    f"cmodels-trace-block-v2:{phase1d4.manifest_sha256}:"
                    f"{block.start_rip + delta:x}:{block.end_rip + delta:x}"
                ).encode("ascii")
            ).hexdigest(),
        )
        for block in phase1d4.blocks
    )
    return rehashed_plan(
        phase1d4,
        caller_rip=phase1d4.caller_rip + delta,
        caller_call_rip=phase1d4.caller_call_rip + delta,
        caller_return_rip=phase1d4.caller_return_rip + delta,
        wrapper_rip=phase1d4.wrapper_rip + delta,
        target_entry_rip=phase1d4.target_entry_rip + delta,
        call_rip=phase1d4.call_rip + delta,
        root_return_rip=phase1d4.root_return_rip + delta,
        trusted_ranges=tuple(
            (start + delta, end + delta)
            for start, end in phase1d4.trusted_ranges
        ),
        code_instructions=tuple(
            replace(item, address=item.address + delta)
            for item in phase1d4.code_instructions
        ),
        indirect_target_rips=tuple(
            address + delta for address in phase1d4.indirect_target_rips
        ),
        blocks=shifted_blocks,
        ordered_startup_policy=policy,
    )


def eager_phase1d5_plan(plan: LiveParentPlan) -> LiveParentPlan:
    """Move the exact Phase-1D5 plan onto its reminted eager lineage."""
    historical = phase1d5_plan(plan)
    return rehashed_plan(
        historical,
        live_object_policy=(
            make_phase1d5_eager_safe_fixture_live_object_policy()
        ),
        ordered_startup_policy=(
            make_phase1d5_eager_safe_fixture_ordered_startup_policy()
        ),
    )


def phase1d5_transitions(
    plan: LiveParentPlan,
) -> tuple[OrderedStartupTransition, MainEntryAnchor]:
    policy = plan.ordered_startup_policy
    assert type(policy) is OrderedStartupPolicy
    bias = 0x7000_0000_0000
    rsp_before = 0x7FFF_0000_1000
    ssp_before = 0x7FFF_1000_1000
    startup = OrderedStartupTransition(
        tid=17,
        rip_before=policy.root_call_rip,
        rip_after=bias + policy.libc_start_main_offset,
        rsp_before=rsp_before,
        rsp_after=rsp_before - 8,
        ssp_before=ssp_before,
        ssp_after=ssp_before - 8,
        rbp_after=0,
        stack_return_rip=policy.root_return_rip,
        shadow_return_rip=policy.root_return_rip,
        libc_load_bias=bias,
        root_block_sha256=policy.root_block_sha256,
    )
    main = MainEntryAnchor(
        tid=17,
        rip=policy.caller_rip,
        rsp=0x7FFF_0000_0EF8,
        ssp=startup.ssp_after - 16,
        rbp=0x7FFF_0000_0F90,
        stack_return_rip=bias + policy.main_return_offset,
        shadow_main_return_rip=bias + policy.main_return_offset,
        shadow_helper_return_rip=bias + policy.helper_return_offset,
        shadow_root_return_rip=policy.root_return_rip,
        libc_rbp=0x7FFF_0000_0FF0,
        helper_return_rip=bias + policy.helper_return_offset,
        libc_saved_rbp=0,
        libc_return_rip=policy.root_return_rip,
        libc_load_bias=bias,
    )
    return startup, main


def shifted_memory_reader(shift: int):
    code = {
        CALLER + shift: CALLER_CALL_BYTES,
        CALLER_RETURN + shift: b"\xc3",
        WRAPPER + shift: CALL_BYTES,
        RETURN + shift: b"\xc3",
        TARGET + shift: TARGET_BYTES,
    }

    def read(address: int, size: int) -> bytes:
        current = address
        data = bytearray()
        while len(data) < size:
            chunk = code.get(current)
            if chunk is None:
                break
            remaining = size - len(data)
            data.extend(chunk[:remaining])
            current += min(len(chunk), remaining)
        return bytes(data)

    return read


def phase1d4_snapshot_and_seal(
    plan: LiveParentPlan,
    *,
    aslr_delta: int = 0,
    fds: tuple[RuntimeFd, ...] = (),
) -> tuple[RuntimeSnapshot, RuntimeObjectSeal]:
    policy = plan.live_object_policy
    assert type(policy) is LiveObjectPolicy
    held_objects = tuple(
        RuntimeHeldObject(
            index,
            item.canonical_path,
            item.sha256,
            item.size,
            "08:01",
            10_000 + index,
            100 + index,
        )
        for index, item in enumerate(policy.manifest.objects)
    )
    sealed_maps: list[SealedRuntimeMap] = []
    for index, item in enumerate(policy.manifest.objects):
        segment = item.executable_segments[0]
        virtual_start = segment.virtual_address & -4096
        virtual_end = (segment.virtual_address + segment.file_size + 4095) & -4096
        file_start = segment.file_offset & -4096
        bias = (
            0
            if item.elf_type == ET_EXEC
            else 0x7000_0000_0000 + index * 0x1000_0000 + aslr_delta
        )
        span_digest = hashlib.sha256(
            f"{index}:{virtual_start}:{virtual_end}".encode("ascii")
        ).hexdigest()
        sealed_maps.append(
            SealedRuntimeMap(
                virtual_start + bias,
                virtual_end + bias,
                "r-xp",
                file_start,
                "08:01",
                10_000 + index,
                item.canonical_path,
                map_file_descriptor=200 + index,
                map_file_device="08:01",
                map_file_inode=10_000 + index,
                map_file_size=item.size,
                map_file_sha256=item.sha256,
                expected_live_sha256=span_digest,
                live_sha256=span_digest,
            )
        )
    sealed_maps.append(
        SealedRuntimeMap(
            0x7FFF_0000_0000,
            0x7FFF_0000_0000 + policy.kernel_policy.vdso_size,
            policy.kernel_policy.vdso_permissions,
            0,
            "00:00",
            0,
            "[vdso]",
            expected_live_sha256=policy.kernel_policy.vdso_sha256,
            live_sha256=policy.kernel_policy.vdso_sha256,
        )
    )
    if policy.kernel_policy.vsyscall_permissions is not None:
        sealed_maps.append(
            SealedRuntimeMap(
                0xFFFF_FFFF_FF60_0000,
                0xFFFF_FFFF_FF60_1000,
                policy.kernel_policy.vsyscall_permissions,
                0,
                "00:00",
                0,
                "[vsyscall]",
            )
        )
    maps = tuple(sorted(sealed_maps))
    writable_fds = tuple(
        RuntimeWritableFd(row.number, row.target, row.device, row.inode)
        for row in fds
        if row.flags & os.O_ACCMODE in {os.O_WRONLY, os.O_RDWR}
    )
    root = held_objects[0]
    snapshot = RuntimeSnapshot(
        17,
        123_456,
        RuntimeExecutable(
            root.canonical_path,
            root.device,
            root.inode,
            root.sha256,
        ),
        tuple(
            RuntimeMap(
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            )
            for row in maps
        ),
        (17,),
        fds,
        credentials=clean_credentials(),
    )
    seal = validate_runtime_object_bijection(
        policy.manifest,
        held_objects,
        maps,
        writable_fds,
        expected_closure_sha256=policy.expected_closure_sha256,
        expected_kernel_policy_sha256=(
            policy.expected_kernel_policy_sha256
        ),
        kernel_policy=policy.kernel_policy,
        snapshot_pid=snapshot.tracee_pid,
        snapshot_start_time_ticks=snapshot.start_time_ticks,
        snapshot_sha256=live_parent.runtime_snapshot_digest(snapshot),
    )
    return snapshot, seal


def entry_for(*, tid: int = 17, **overrides) -> TraceEntry:
    values = {
        "tid": tid,
        "rip_before": WRAPPER,
        "rip_after": TARGET,
        "rsp_before": 0x8008,
        "rsp_after": 0x8000,
        "ssp_before": 0x9008,
        "ssp_after": 0x9000,
        "stack_return_rip": RETURN,
        "shadow_return_rip": RETURN,
        "byte_digest": CALL_DIGEST,
    }
    values.update(overrides)
    return TraceEntry(**values)


def target_stop(*, tid: int = 17) -> TraceStop:
    return TraceStop(tid, TARGET, 0x8000, 0x9000)


def root_return_stop(*, tid: int = 17) -> TraceStop:
    return TraceStop(tid, RETURN, 0x8008, 0x9008)


def test_plan_binds_held_code_policy_paths_and_launcher(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    assert plan.elf_snapshot_path == held.snapshot_path
    assert plan.elf_identity == held.snapshot_identity
    assert plan.elf_sha256 == held.elf_sha256
    assert plan.manifest_sha256 == held.manifest.digest()
    assert plan.runtime_app_path == "/sbx/app"
    assert plan.credential_policy is PHASE1D1_CREDENTIAL_POLICY
    assert plan.launcher_path == str(launcher)
    assert plan.caller_rip == CALLER
    assert plan.caller_call_rip == CALLER
    assert plan.caller_return_rip == CALLER_RETURN
    assert plan.caller_call_byte_digest == CALLER_CALL_DIGEST
    assert plan.wrapper_rip == WRAPPER
    assert plan.call_byte_digest == CALL_DIGEST
    assert plan.target_entry_rip == TARGET
    assert plan.root_return_rip == RETURN
    assert tuple(plan.block_map) == (TARGET,)
    assert plan.trusted_ranges == (
        (CALLER, CALLER + 6),
        (WRAPPER, WRAPPER + 6),
    )
    assert plan.indirect_target_rips == ()
    assert plan.max_attested_bytes == 64 * 1024 * 1024
    assert plan.max_attested_instructions == 4_000_000
    assert len(plan.code_instructions) == 5
    assert plan.blocks[0].byte_digest != hashlib.sha256(TARGET_BYTES).hexdigest()
    assert len(plan.plan_sha256) == 64
    attest_held_elf(plan)
    attest_launcher(plan)


def test_fixed_credential_policy_is_plan_hashed_and_cannot_be_rehashed_away(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    changed = replace(
        PHASE1D1_CREDENTIAL_POLICY,
        candidate_uid=PHASE1D1_CREDENTIAL_POLICY.candidate_uid - 1,
    )
    payload = {
        name: getattr(plan, name)
        for name in inspect.signature(live_parent._plan_payload).parameters
    }
    changed_payload = dict(payload, credential_policy=changed)

    assert hashlib.sha256(live_parent._plan_payload(**payload)).hexdigest() == (
        plan.plan_sha256
    )
    assert hashlib.sha256(
        live_parent._plan_payload(**changed_payload)
    ).hexdigest() != plan.plan_sha256
    with pytest.raises(ValueError, match="fixed policy"):
        rehashed_plan(plan, credential_policy=changed)


def test_both_direct_call_edges_are_plan_hashed(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    payload = {
        name: getattr(plan, name)
        for name in inspect.signature(live_parent._plan_payload).parameters
    }
    original = live_parent._plan_payload(**payload)
    changes = {
        "caller_rip": plan.caller_rip + 1,
        "caller_call_rip": plan.caller_call_rip + 1,
        "caller_return_rip": plan.caller_return_rip + 1,
        "caller_call_byte_digest": "0" * 64,
        "wrapper_rip": plan.wrapper_rip + 1,
        "call_rip": plan.call_rip + 1,
        "root_return_rip": plan.root_return_rip + 1,
        "call_byte_digest": "0" * 64,
    }

    for field, value in changes.items():
        assert live_parent._plan_payload(
            **dict(payload, **{field: value})
        ) != original


def test_runtime_app_path_is_canonical_and_plan_bound(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    default = plan_for(held, launcher)
    alternate = plan_for(held, launcher, runtime_app_path="/opt/cmodels/app")

    assert default.plan_sha256 != alternate.plan_sha256
    assert binding_for(alternate).runtime_app_path == "/opt/cmodels/app"
    with pytest.raises(LiveParentError, match="must be absolute"):
        plan_for(held, launcher, runtime_app_path="relative-app")
    with pytest.raises(LiveParentError, match="must be canonical"):
        plan_for(held, launcher, runtime_app_path="/sbx/../app")


def test_launcher_must_be_absolute_regular_unique_and_stable(
    held: HeldFinalElf,
    launcher: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(LiveParentError, match="absolute"):
        make_live_parent_plan(held, launcher_path="launcher")
    alias = tmp_path / "alias"
    os.link(launcher, alias)
    with pytest.raises(LiveParentError, match="one regular path"):
        plan_for(held, launcher)
    alias.unlink()
    plan = plan_for(held, launcher)
    launcher.chmod(0o755)
    with pytest.raises(LiveParentError, match="changed"):
        attest_launcher(plan)


def test_launcher_descriptor_is_held_until_plan_close(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    descriptor = launcher_hold._fd
    os.fstat(descriptor)

    def forbidden_open(*_args, **_kwargs):
        raise AssertionError("launcher attestation reopened its path")

    monkeypatch.setattr(live_parent.os, "open", forbidden_open)
    attest_launcher(plan)
    os.fstat(descriptor)

    plan.close()
    plan.close()
    with pytest.raises(OSError):
        os.fstat(descriptor)
    with pytest.raises(LiveParentError, match="hold|closed"):
        attest_launcher(plan)


def test_launcher_hold_survives_dataclass_copy_and_direct_construction(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    descriptor = launcher_hold._fd

    copied = replace(plan)
    copied.close()
    os.fstat(descriptor)
    attest_launcher(plan)

    values = {
        item.name: getattr(plan, item.name)
        for item in fields(plan)
        if item.init and item.name != "_launcher_hold"
    }
    direct = LiveParentPlan(**values)
    try:
        assert direct._launcher_hold is not launcher_hold
        attest_launcher(direct)
    finally:
        direct.close()

    plan.close()
    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_launcher_hold_survives_standard_shallow_and_deep_copy(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    descriptor = launcher_hold._fd

    shallow = copy.copy(plan)
    deep = copy.deepcopy(plan)
    try:
        assert shallow is not plan
        assert deep is not plan
        assert shallow._launcher_hold is launcher_hold
        assert deep._launcher_hold is launcher_hold
        shallow.close()
        deep.close()
        os.fstat(descriptor)
        attest_launcher(plan)
    finally:
        shallow.close()
        deep.close()
        plan.close()

    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_launcher_copy_close_cannot_hit_a_reused_unrelated_fd(
    held: HeldFinalElf,
    launcher: Path,
    tmp_path: Path,
) -> None:
    plan = plan_for(held, launcher)
    clone = copy.deepcopy(plan)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    descriptor = launcher_hold._fd

    clone.close()
    victim_path = tmp_path / "unrelated"
    victim_path.write_bytes(b"victim")
    victim = os.open(victim_path, os.O_RDONLY)
    try:
        assert victim != descriptor
        plan.close()
        assert os.read(victim, 6) == b"victim"
    finally:
        os.close(victim)


def test_launcher_plan_and_private_fd_owners_reject_pickle_or_raw_copy(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    try:
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(plan)
        with pytest.raises(TypeError, match="cannot be copied"):
            copy.copy(launcher_hold)
        with pytest.raises(TypeError, match="cannot be deep-copied"):
            copy.deepcopy(launcher_hold)
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(launcher_hold)
    finally:
        plan.close()


def test_launcher_lease_acquisition_cancellation_rolls_back_and_closes_fd(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[live_parent._HeldLauncher, int]] = []
    real_retain = live_parent._HeldLauncher.retain

    def interrupted_retain(
        launcher_hold: live_parent._HeldLauncher,
        token: object,
    ) -> None:
        real_retain(launcher_hold, token)
        observed.append((launcher_hold, launcher_hold._fd))
        raise KeyboardInterrupt("cancel acquisition")

    monkeypatch.setattr(
        live_parent._HeldLauncher,
        "retain",
        interrupted_retain,
    )

    with pytest.raises(KeyboardInterrupt, match="cancel acquisition"):
        plan_for(held, launcher)

    assert len(observed) == 1
    launcher_hold, descriptor = observed[0]
    assert not launcher_hold._leases
    assert launcher_hold._closed is True
    assert launcher_hold._fd == -1
    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_launcher_plan_context_reattests_and_closes_descriptor(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    launcher_hold = plan._launcher_hold
    assert launcher_hold is not None
    descriptor = launcher_hold._fd

    with plan as active:
        assert active is plan
        attest_launcher(active)
        os.fstat(descriptor)

    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_launcher_rejects_symlink_and_group_writable_file(
    held: HeldFinalElf,
    launcher: Path,
    tmp_path: Path,
) -> None:
    link = tmp_path / "launcher-link"
    link.symlink_to(launcher)
    with pytest.raises(LiveParentError, match="cannot be opened"):
        make_live_parent_plan(held, launcher_path=str(link))
    launcher.chmod(0o575)
    with pytest.raises(LiveParentError, match="one regular path"):
        plan_for(held, launcher)


def test_launcher_fifo_rejects_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "launcher-fifo"
    os.mkfifo(fifo)
    probe = """
import sys
from src.verification.forward_edge_live_parent import LiveParentError, _read_bound_file
try:
    _read_bound_file(sys.argv[1], label="launcher", max_bytes=1024)
except LiveParentError:
    raise SystemExit(0)
raise SystemExit(1)
"""

    completed = subprocess.run(
        [sys.executable, "-c", probe, str(fifo)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "updates",
    (
        {"start": 1 << 64, "end": (1 << 64) + 0x1000},
        {"end": 1 << 64},
        {"file_offset": 1 << 64},
        {"file_offset": (1 << 64) - 1},
        {"inode": 1 << 64},
    ),
)
def test_runtime_map_rejects_non_uint64_geometry(updates: dict) -> None:
    values = {
        "start": 0x1000,
        "end": 0x2000,
        "permissions": "r--p",
        "file_offset": 0,
        "device": "00:01",
        "inode": 1,
        "path": "/a",
    }
    values.update(updates)

    with pytest.raises(ValueError, match="uint64"):
        RuntimeMap(**values)


@pytest.mark.parametrize("device", ("0:01", "000:01", "a" * 17 + ":01"))
def test_runtime_rows_reject_noncanonical_or_unbounded_devices(device: str) -> None:
    with pytest.raises(ValueError, match="device"):
        RuntimeMap(0x1000, 0x2000, "r--p", 0, device, 1, "/a")
    with pytest.raises(ValueError, match="device"):
        RuntimeFd(3, "/dev/null", os.O_RDONLY, device, 1)


def test_runtime_fd_rejects_non_uint64_inode() -> None:
    with pytest.raises(ValueError, match="uint64"):
        RuntimeFd(3, "/dev/null", os.O_RDONLY, "00:00", 1 << 64)


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"target": ""}, "target"),
        ({"target": "/app\x00suffix"}, "target"),
        ({"device": "0:01"}, "device"),
        ({"inode": 0}, "positive uint64"),
        ({"inode": 1 << 64}, "positive uint64"),
        ({"sha256": "A" * 64}, "lowercase SHA-256"),
        ({"sha256": "0" * 63}, "lowercase SHA-256"),
    ),
)
def test_runtime_executable_rejects_malformed_identity(
    updates: dict[str, object],
    message: str,
) -> None:
    values = {
        "target": "/app",
        "device": "00:01",
        "inode": 1,
        "sha256": "0" * 64,
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        RuntimeExecutable(**values)


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"uids": (65_534,) * 3}, "four uint32s"),
        ({"uids": ((1 << 32) - 1,) * 4}, "four uint32s"),
        ({"gids": (65_534, 65_534, 65_534, True)}, "four uint32s"),
        ({"supplementary_groups": (2, 1)}, "canonical"),
        ({"cap_effective": True}, "uint64"),
        ({"cap_bounding": 1 << 64}, "uint64"),
        ({"no_new_privs": True}, "zero or one"),
        ({"seccomp_mode": 3}, "seccomp mode"),
        ({"seccomp_filters": 1 << 32}, "uint32"),
    ),
)
def test_runtime_credentials_reject_noncanonical_proc_evidence(
    updates: dict[str, object],
    message: str,
) -> None:
    values = {
        item.name: getattr(clean_credentials(), item.name)
        for item in fields(RuntimeCredentials)
    }
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        RuntimeCredentials(**values)


def test_credential_policy_rejects_noncanonical_values() -> None:
    values = {
        item.name: getattr(PHASE1D1_CREDENTIAL_POLICY, item.name)
        for item in fields(CredentialPolicy)
    }
    values["candidate_uid"] = True
    with pytest.raises(ValueError, match="uid"):
        CredentialPolicy(**values)
    values["candidate_uid"] = 65_534
    values["supplementary_groups"] = (1, 1)
    with pytest.raises(ValueError, match="canonical"):
        CredentialPolicy(**values)


@pytest.mark.parametrize(
    "field",
    ("tracee_pid", "start_time_ticks", "tid"),
)
def test_runtime_snapshot_rejects_non_uint64_process_fields(field: str) -> None:
    values = {
        "tracee_pid": 17,
        "start_time_ticks": 1,
        "executable": RuntimeExecutable("/app", "00:00", 1, "0" * 64),
        "maps": (RuntimeMap(0x1000, 0x2000, "r--p", 0, "00:00", 0, ""),),
        "tids": (17,),
        "credentials": clean_credentials(),
    }
    if field == "tid":
        values["tids"] = (17, 1 << 64)
    else:
        values[field] = 1 << 64

    with pytest.raises(ValueError, match="uint64"):
        RuntimeSnapshot(**values)


def test_runtime_snapshot_caps_complete_canonical_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_parent, "_MAX_SNAPSHOT_BYTES", 64)

    with pytest.raises(ValueError, match="snapshot exceeds"):
        RuntimeSnapshot(
            17,
            1,
            RuntimeExecutable("/app", "00:00", 1, "0" * 64),
            (RuntimeMap(0x1000, 0x2000, "r--p", 0, "00:00", 0, "/a"),),
            (17,),
            credentials=clean_credentials(),
        )


def test_plan_rejects_direct_call_metadata_drift(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    original = held.direct_call
    held.direct_call = replace(original, call_rip=original.call_rip + 1)

    with pytest.raises(LiveParentError, match="evidence is forged or stale"):
        plan_for(held, launcher)


def test_plan_rejects_caller_call_metadata_drift(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    original = held.caller_call
    held.caller_call = replace(original, call_rip=original.call_rip + 1)

    with pytest.raises(LiveParentError, match="evidence is forged or stale"):
        plan_for(held, launcher)


def test_global_indirect_policy_is_stored_once_on_plan(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    entries = tuple(
        replace(row, indirect_allowed=True) if row.address == TARGET else row
        for row in held.manifest.function_entries
    )
    changed_manifest = replace(
        held.manifest,
        function_entries=entries,
        indirect_entry_rips=(TARGET,),
    )

    plan = plan_for(
        rebound_held(held, manifest_value=changed_manifest),
        launcher,
    )

    assert plan.indirect_target_rips == (TARGET,)
    assert not hasattr(plan.blocks[0], "indirect_target_rips")


def test_trace_session_binds_empty_exact_candidate_site_policy(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    reader = memory_reader()
    policy_sha256 = hashlib.sha256(b"candidate-site-policy").hexdigest()
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        reader,
        indirect_site_targets=(),
        indirect_site_policy_sha256=policy_sha256,
    )

    attest_next_block(session, target_stop(), reader)
    assert complete_trace_step(session, root_return_stop()) is True
    assert validate_bound_trace(session).clear is True


def test_graphless_trace_seed_remains_byte_compatible_with_phase1d5d1(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    payload = json.dumps(
        [
            session._plan_snapshot.plan_sha256,
            session._binding_snapshot.snapshot_sha256,
            *session._entry_snapshot,
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    expected = hashlib.sha256(
        b"cmodels-live-trace-seed-v1\0" + payload
    ).hexdigest()

    assert live_parent._trace_transcript_seed(session) == expected


def test_trace_session_requires_paired_complete_candidate_site_policy(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    reader = memory_reader()
    policy_sha256 = hashlib.sha256(b"candidate-site-policy").hexdigest()

    with pytest.raises(LiveParentError, match="must be paired"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(),
            reader,
            indirect_site_targets=(),
        )
    with pytest.raises(LiveParentError, match="exactly cover"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(),
            reader,
            indirect_site_targets=((TARGET, (TARGET,)),),
            indirect_site_policy_sha256=policy_sha256,
        )


def test_proc_maps_and_snapshot_reject_malformed_order_and_overlap() -> None:
    with pytest.raises(LiveParentError, match="malformed"):
        parse_proc_maps("not maps")
    with pytest.raises(LiveParentError, match="address ordered"):
        parse_proc_maps(
            "00002000-00003000 r-xp 00000000 00:01 1 /a\n"
            "00001000-00001800 r--p 00000000 00:01 1 /a\n"
        )
    overlap = (
        RuntimeMap(0x1000, 0x3000, "r-xp", 0, "00:01", 1, "/a"),
        RuntimeMap(0x2000, 0x4000, "r--p", 0, "00:01", 1, "/a"),
    )
    with pytest.raises(ValueError, match="overlap"):
        RuntimeSnapshot(
            17,
            1,
            RuntimeExecutable("/app", "00:01", 1, "0" * 64),
            overlap,
            (17,),
            credentials=clean_credentials(),
        )


def test_runtime_snapshot_binds_plan_pid_start_identity_and_drift(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    binding = bind_runtime_snapshot(plan, snapshot, memory_reader())

    assert binding.plan_sha256 == plan.plan_sha256
    assert binding.elf_sha256 == plan.elf_sha256
    assert binding.tracee_pid == binding.root_tid == 17
    assert binding.start_time_ticks == 123_456
    assert (binding.app_device, binding.app_inode) == (
        expected_device(plan),
        plan.elf_identity.inode,
    )
    attest_runtime_snapshot(plan, binding, snapshot, memory_reader())
    drifted = clean_snapshot(plan, start_time_ticks=123_457)
    with pytest.raises(LiveParentError, match="drifted"):
        attest_runtime_snapshot(plan, binding, drifted, memory_reader())


def test_phase1d4_plan_rejects_wrong_held_root_and_forged_policy(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    with pytest.raises(LiveParentError, match="root differs"):
        plan_for(held, launcher, live_object_policy=policy)

    forged = object.__new__(LiveObjectPolicy)
    with pytest.raises(LiveParentError, match="forged or stale"):
        plan_for(held, launcher, live_object_policy=forged)


def test_live_parent_accepts_bare_eager_profile_only_after_plan_binding(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    eager, _shift = eager_phase1d4_plan(plan_for(held, launcher))

    eager.attest_integrity()
    assert eager.live_object_policy is not None
    assert eager.live_object_policy.loader_policy.bind_now is True


def test_live_parent_accepts_matching_reminted_eager_ordered_startup(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    eager = eager_phase1d5_plan(plan_for(held, launcher))

    eager.attest_integrity()
    assert eager.live_object_policy is not None
    assert eager.ordered_startup_policy is not None
    assert eager.live_object_policy.loader_policy.bind_now is True
    assert eager.ordered_startup_policy.profile_name == "eager"


def test_live_parent_rejects_loader_profile_cross_splice(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    historical = phase1d5_plan(plan_for(held, launcher))

    with pytest.raises(
        ValueError,
        match="another loader profile",
    ):
        rehashed_plan(
            historical,
            live_object_policy=(
                make_phase1d5_eager_safe_fixture_live_object_policy()
            ),
        )


def eager_environment_evidence(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
):
    policy = plan.live_object_policy
    assert type(policy) is LiveObjectPolicy
    raw = b"".join(
        f"{key}={value}".encode("ascii") + b"\0"
        for key, value in policy.loader_policy.environment
    )
    return live_parent.RuntimeEnvironmentEvidence(
        schema_version=1,
        tracee_pid=snapshot.tracee_pid,
        start_time_ticks=snapshot.start_time_ticks,
        executable_sha256=plan.elf_sha256,
        environment_entry_count=len(policy.loader_policy.environment),
        raw_environment=raw,
        environment_sha256=policy.loader_policy.environment_sha256,
        loader_policy_sha256=policy.loader_policy.digest(),
        closure_sha256=policy.expected_closure_sha256,
        live_object_policy_sha256=policy.digest(),
        bind_now=True,
    )


def eager_environment_seal(
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal,
):
    return live_parent._mint_runtime_environment_seal(
        plan,
        snapshot,
        object_seal,
        eager_environment_evidence(plan, snapshot),
    )


def test_eager_runtime_binding_requires_snapshot_bound_environment_seal(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)

    with pytest.raises(LiveParentError, match="environment seal"):
        bind_runtime_snapshot(plan, snapshot, reader, object_seal)

    environment_seal = eager_environment_seal(plan, snapshot, object_seal)
    binding = bind_runtime_snapshot(
        plan,
        snapshot,
        reader,
        object_seal,
        environment_seal,
    )

    assert binding.environment_sha256 == (
        plan.live_object_policy.loader_policy.environment_sha256
    )
    assert binding.loader_policy_sha256 == (
        plan.live_object_policy.loader_policy.digest()
    )
    assert binding.environment_seal_sha256 == environment_seal.digest()
    attest_runtime_snapshot(
        plan,
        binding,
        snapshot,
        reader,
        object_seal,
        environment_seal,
    )


@pytest.mark.parametrize(
    "field",
    (
        "tracee_pid",
        "start_time_ticks",
        "executable_sha256",
        "environment_entry_count",
        "raw_environment",
        "environment_sha256",
        "loader_policy_sha256",
        "closure_sha256",
        "live_object_policy_sha256",
        "bind_now",
    ),
)
def test_eager_environment_evidence_rejects_every_cross_splice(
    held: HeldFinalElf,
    launcher: Path,
    field: str,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    evidence = eager_environment_evidence(plan, snapshot)
    bad = {
        "tracee_pid": evidence.tracee_pid + 1,
        "start_time_ticks": evidence.start_time_ticks + 1,
        "executable_sha256": "f" * 64,
        "environment_entry_count": evidence.environment_entry_count - 1,
        "raw_environment": evidence.raw_environment + b"EXTRA=1\0",
        "environment_sha256": "f" * 64,
        "loader_policy_sha256": "f" * 64,
        "closure_sha256": "f" * 64,
        "live_object_policy_sha256": "f" * 64,
        "bind_now": False,
    }[field]

    with pytest.raises((LiveParentError, ValueError), match="environment|eager"):
        live_parent._mint_runtime_environment_seal(
            plan,
            snapshot,
            object_seal,
            replace(evidence, **{field: bad}),
        )


def test_eager_environment_seal_rejects_snapshot_and_object_replay(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    seal = eager_environment_seal(plan, snapshot, object_seal)
    drifted_snapshot, drifted_object_seal = phase1d4_snapshot_and_seal(
        plan,
        aslr_delta=0x2000,
    )

    with pytest.raises(LiveParentError, match="environment seal"):
        live_parent._bind_runtime_environment_seal(
            plan,
            drifted_snapshot,
            drifted_object_seal,
            seal,
        )


def test_eager_environment_seal_rejects_rehashed_record_digest_mutation(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    seal = eager_environment_seal(plan, snapshot, object_seal)
    object.__setattr__(seal, "app_exec_record_sha256", "f" * 64)
    object.__setattr__(seal, "seal_sha256", seal.digest())

    with pytest.raises(LiveParentError, match="environment seal"):
        live_parent._bind_runtime_environment_seal(
            plan,
            snapshot,
            object_seal,
            seal,
        )


def test_eager_environment_seal_rejects_coherently_resealed_plan_mutation(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    seal = eager_environment_seal(plan, snapshot, object_seal)
    object.__setattr__(seal, "plan_sha256", "f" * 64)
    object.__setattr__(seal, "seal_sha256", seal.digest())

    with pytest.raises(LiveParentError, match="environment seal"):
        live_parent._bind_runtime_environment_seal(
            plan,
            snapshot,
            object_seal,
            seal,
        )


def test_eager_environment_seal_rejects_equality_spoofed_nested_rows(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    class EqualitySpoof(str):
        def __eq__(self, _other):
            return True

        def __hash__(self):
            return str.__hash__(self)

    plan, _shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    seal = eager_environment_seal(plan, snapshot, object_seal)
    hostile = tuple(
        (EqualitySpoof(f"EVIL{index}"), EqualitySpoof("BAD"))
        for index in range(3)
    )
    object.__setattr__(seal, "environment", hostile)
    object.__setattr__(seal, "seal_sha256", seal.digest())

    with pytest.raises(LiveParentError, match="environment seal"):
        live_parent._bind_runtime_environment_seal(
            plan,
            snapshot,
            object_seal,
            seal,
        )


def test_historical_runtime_binding_rejects_eager_environment_seal(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eager, eager_shift = eager_phase1d4_plan(plan_for(held, launcher))
    eager_snapshot, eager_object_seal = phase1d4_snapshot_and_seal(eager)
    environment_seal = eager_environment_seal(
        eager,
        eager_snapshot,
        eager_object_seal,
    )
    historical, historical_shift = phase1d4_plan(plan_for(held, launcher))
    historical_snapshot, historical_object_seal = phase1d4_snapshot_and_seal(
        historical
    )
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    with pytest.raises(LiveParentError, match="cannot accept.*environment"):
        bind_runtime_snapshot(
            historical,
            historical_snapshot,
            shifted_memory_reader(historical_shift),
            historical_object_seal,
            environment_seal,
        )
    assert eager_shift == historical_shift


def test_active_eager_session_rejects_environment_seal_mutation_before_charge(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    environment_seal = eager_environment_seal(plan, snapshot, object_seal)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(
        plan,
        snapshot,
        reader,
        object_seal,
        environment_seal,
    )
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(
            rip_before=plan.call_rip,
            rip_after=plan.target_entry_rip,
            stack_return_rip=plan.root_return_rip,
            shadow_return_rip=plan.root_return_rip,
        ),
        reader,
    )
    object.__setattr__(environment_seal, "snapshot_pid", 18)

    with pytest.raises(LiveParentError, match="environment seal|session seal"):
        attest_next_block(
            session,
            TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000),
            reader,
        )
    assert session.attested_bytes == 0


def test_active_eager_session_does_not_remint_environment_seal(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    environment_seal = eager_environment_seal(plan, snapshot, object_seal)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(
        plan,
        snapshot,
        reader,
        object_seal,
        environment_seal,
    )
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(
            rip_before=plan.call_rip,
            rip_after=plan.target_entry_rip,
            stack_return_rip=plan.root_return_rip,
            shadow_return_rip=plan.root_return_rip,
        ),
        reader,
    )

    def fail_if_reminted(*_args, **_kwargs):
        raise AssertionError("active trace reminted the environment seal")

    monkeypatch.setattr(
        live_parent,
        "_reattest_runtime_environment_seal",
        fail_if_reminted,
    )
    for source_type in (
        type(environment_seal),
        type(plan.live_object_policy),
        type(plan.live_object_policy.loader_policy),
    ):
        monkeypatch.setattr(source_type, "canonical_bytes", fail_if_reminted)
        monkeypatch.setattr(source_type, "digest", fail_if_reminted)
    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    after = TraceStop(17, plan.root_return_rip, 0x8008, 0x9008)
    attest_next_block(session, before, reader)
    assert complete_trace_step(session, after) is True
    assert validate_bound_trace(session).clear is True


@pytest.mark.parametrize("mutation", ("scalar", "container"))
def test_active_eager_session_rejects_loader_policy_drift_before_charge(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    plan, shift = eager_phase1d4_plan(plan_for(held, launcher))
    snapshot, object_seal = phase1d4_snapshot_and_seal(plan)
    environment_seal = eager_environment_seal(plan, snapshot, object_seal)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(
        plan,
        snapshot,
        reader,
        object_seal,
        environment_seal,
    )
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(
            rip_before=plan.call_rip,
            rip_after=plan.target_entry_rip,
            stack_return_rip=plan.root_return_rip,
            shadow_return_rip=plan.root_return_rip,
        ),
        reader,
    )
    loader_policy = plan.live_object_policy.loader_policy
    if mutation == "scalar":
        object.__setattr__(loader_policy, "cache_disabled", False)
    else:
        object.__setattr__(loader_policy, "system_directories", ("/forged",))

    with pytest.raises(LiveParentError, match="session seal"):
        attest_next_block(
            session,
            TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000),
            reader,
        )
    assert session.attested_bytes == 0
    assert session.attested_instructions == 0
    assert session._pending is None


def test_phase1d5_plan_binds_exact_non_authoritative_policy_digest(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    legacy = plan_for(held, launcher)
    legacy_payload = live_parent._plan_payload(
        **{
            name: getattr(legacy, name)
            for name in inspect.signature(
                live_parent._plan_payload
            ).parameters
        }
    )
    assert b'"ordered_startup_policy"' not in legacy_payload

    plan = phase1d5_plan(legacy)
    policy = plan.ordered_startup_policy

    assert type(policy) is OrderedStartupPolicy
    assert policy.non_authoritative is True
    assert policy.caller_rip == plan.caller_rip
    assert policy.policy_sha256.encode("ascii") in live_parent._plan_payload(
        **{
            name: getattr(plan, name)
            for name in inspect.signature(
                live_parent._plan_payload
            ).parameters
        }
    )
    plan.attest_integrity()


def test_phase1d5_policy_requires_live_object_and_exact_caller(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    policy = make_phase1d5_safe_fixture_ordered_startup_policy()
    with pytest.raises(LiveParentError, match="does not bind"):
        plan_for(held, launcher, ordered_startup_policy=policy)

    plan, _shift = phase1d4_plan(plan_for(held, launcher))
    with pytest.raises(ValueError, match="caller binding"):
        rehashed_plan(plan, ordered_startup_policy=policy)


def test_phase1d5_ordered_startup_accepts_exact_two_anchor_shape(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    startup, main = phase1d5_transitions(plan)

    assert validate_ordered_startup_transitions(plan, startup, main) is None


def test_phase1d5_validation_keeps_its_plan_module_generation(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    startup, main = phase1d5_transitions(plan)
    replacement = types.ModuleType(
        "src.verification.forward_edge_live_parent"
    )
    replacement.LiveParentPlan = type("LiveParentPlan", (), {})
    monkeypatch.setitem(sys.modules, replacement.__name__, replacement)

    assert validate_ordered_startup_transitions(plan, startup, main) is None


@pytest.mark.parametrize(
    ("record", "updates", "message"),
    (
        ("startup", {"tid": 18}, "thread or libc bias"),
        ("startup", {"rip_before": 0x406570}, "root startup transition"),
        ("startup", {"rsp_after": 0x7FFF_0000_0FF0}, "push return"),
        ("startup", {"rbp_after": 1}, "root startup transition"),
        ("startup", {"shadow_return_rip": 0x406596}, "return slots"),
        (
            "startup",
            {"root_block_sha256": "f" * 64},
            "root startup transition",
        ),
        ("main", {"rip": 0x406570}, "pinned caller"),
        (
            "main",
            {"stack_return_rip": 0x406595},
            "return chain",
        ),
        (
            "main",
            {"shadow_helper_return_rip": 0x406595},
            "return chain",
        ),
        ("main", {"ssp": 0x7FFF_1000_0FD0}, "not contiguous"),
        ("main", {"libc_rbp": 0x7FFF_0000_0F80}, "not ordered"),
        (
            "main",
            {"libc_rbp": 0x7FFF_0000_0FE0},
            "does not bind the startup return",
        ),
        ("main", {"libc_saved_rbp": 1}, "return chain"),
        ("main", {"libc_load_bias": 0x7000_0000_1000}, "thread or libc bias"),
    ),
)
def test_phase1d5_ordered_startup_rejects_hostile_anchor_drift(
    held: HeldFinalElf,
    launcher: Path,
    record: str,
    updates: dict[str, object],
    message: str,
) -> None:
    plan = phase1d5_plan(plan_for(held, launcher))
    startup, main = phase1d5_transitions(plan)
    if record == "startup":
        startup = replace(startup, **updates)
    else:
        main = replace(main, **updates)

    with pytest.raises(ValueError, match=message):
        validate_ordered_startup_transitions(plan, startup, main)


def test_phase1d4_binding_binds_exact_policy_seal_and_fd_projection(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    read_only = RuntimeFd(7, "pipe:[42]", os.O_RDONLY, "00:00", 42)
    snapshot, seal = phase1d4_snapshot_and_seal(plan, fds=(read_only,))
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    binding = bind_runtime_snapshot(
        plan,
        snapshot,
        shifted_memory_reader(shift),
        seal,
    )

    policy = plan.live_object_policy
    assert policy is not None
    assert binding.closure_sha256 == policy.expected_closure_sha256
    assert binding.kernel_policy_sha256 == (
        policy.expected_kernel_policy_sha256
    )
    assert binding.object_seal_sha256 == seal.digest()
    attest_runtime_snapshot(
        plan,
        binding,
        snapshot,
        shifted_memory_reader(shift),
        seal,
    )


@pytest.mark.parametrize(
    "field",
    ("closure_sha256", "kernel_policy_sha256", "object_seal_sha256"),
)
def test_phase1d4_binding_rejects_bound_digest_mutation(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)
    original = getattr(binding, field)
    object.__setattr__(binding, field, "f" * 64)
    try:
        with pytest.raises(LiveParentError, match="binding changed"):
            attest_runtime_snapshot(
                plan,
                binding,
                snapshot,
                reader,
                seal,
            )
    finally:
        object.__setattr__(binding, field, original)


def test_phase1d4_binding_rechecks_object_seal_after_memory_callback(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    honest_reader = shifted_memory_reader(shift)

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        object.__setattr__(seal, "snapshot_pid", seal.snapshot_pid + 1)
        return data

    with pytest.raises(LiveParentError, match="inputs changed"):
        bind_runtime_snapshot(plan, snapshot, mutating_reader, seal)


def test_phase1d4_binding_requires_seal_iff_policy_is_present(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = plan_for(held, launcher)
    plan, shift = phase1d4_plan(legacy)
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    with pytest.raises(LiveParentError, match="requires a runtime object seal"):
        bind_runtime_snapshot(
            plan,
            snapshot,
            shifted_memory_reader(shift),
        )
    with pytest.raises(LiveParentError, match="legacy plan cannot accept"):
        bind_runtime_snapshot(
            legacy,
            clean_snapshot(legacy),
            memory_reader(),
            seal,
        )


def test_phase1d4_binding_rejects_forged_and_replayed_seals(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, _seal = phase1d4_snapshot_and_seal(plan)
    _other_snapshot, replayed = phase1d4_snapshot_and_seal(
        plan,
        aslr_delta=0x1_0000_0000,
    )
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    forged = object.__new__(RuntimeObjectSeal)
    with pytest.raises(LiveParentError, match="forged or stale"):
        bind_runtime_snapshot(
            plan,
            snapshot,
            shifted_memory_reader(shift),
            forged,
        )
    with pytest.raises(LiveParentError, match="maps differ"):
        bind_runtime_snapshot(
            plan,
            snapshot,
            shifted_memory_reader(shift),
            replayed,
        )


def test_phase1d4_binding_remints_seal_after_coordinated_mutation_and_rehash(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)

    mutated_objects = (
        seal.held_objects[0],
        replace(
            seal.held_objects[1],
            descriptor_number=seal.held_objects[0].descriptor_number,
        ),
        *seal.held_objects[2:],
    )
    object.__setattr__(seal, "held_objects", mutated_objects)
    encoded = object_bijection._seal_bytes(
        closure_sha256=seal.closure_sha256,
        held_objects=seal.held_objects,
        maps=seal.maps,
        writable_fds=seal.writable_fds,
        load_biases=seal.load_biases,
        kernel_policy=seal.kernel_policy,
        snapshot_pid=seal.snapshot_pid,
        snapshot_start_time_ticks=seal.snapshot_start_time_ticks,
        snapshot_sha256=seal.snapshot_sha256,
    )
    object.__setattr__(seal, "seal_sha256", hashlib.sha256(encoded).hexdigest())
    assert seal.canonical_bytes() == encoded

    with pytest.raises(LiveParentError, match="forged or stale"):
        attest_runtime_snapshot(plan, binding, snapshot, reader, seal)


@pytest.mark.parametrize(
    "snapshot_changes",
    (
        {"tracee_pid": 18, "tids": (18,)},
        {"start_time_ticks": 123_457},
        {
            "tracee_pid": 18,
            "start_time_ticks": 123_457,
            "tids": (18,),
        },
    ),
)
def test_phase1d4_seal_replay_rejects_equal_layout_different_process_identity(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    snapshot_changes: dict[str, object],
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    replay_target = replace(snapshot, **snapshot_changes)
    assert replay_target.maps == snapshot.maps
    assert replay_target.executable == snapshot.executable
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    with pytest.raises(LiveParentError, match="different stopped snapshot"):
        bind_runtime_snapshot(
            plan,
            replay_target,
            shifted_memory_reader(shift),
            seal,
        )


def test_phase1d4_binding_rejects_map_fd_and_root_projection_drift(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    read_only = RuntimeFd(7, "pipe:[42]", os.O_RDONLY, "00:00", 42)
    snapshot, seal = phase1d4_snapshot_and_seal(plan, fds=(read_only,))
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    changed_maps = tuple(
        replace(row, path="[vdso-drift]") if row.path == "[vdso]" else row
        for row in snapshot.maps
    )
    changed_fd = replace(read_only, flags=os.O_WRONLY)
    changed_root = replace(
        snapshot.executable,
        inode=snapshot.executable.inode + 1,
    )
    cases = (
        (replace(snapshot, maps=changed_maps), "maps differ"),
        (replace(snapshot, fds=(changed_fd,)), "writable fds differ"),
        (replace(snapshot, executable=changed_root), "root held object differs"),
    )
    for changed, message in cases:
        with pytest.raises(LiveParentError, match=message):
            bind_runtime_snapshot(
                plan,
                changed,
                shifted_memory_reader(shift),
                seal,
            )


def test_phase1d4_binding_rejects_policy_pin_drift(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    policy = plan.live_object_policy
    assert policy is not None
    object.__setattr__(policy, "expected_kernel_policy_sha256", "f" * 64)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)

    with pytest.raises(LiveParentError, match="forged or stale"):
        bind_runtime_snapshot(
            plan,
            snapshot,
            shifted_memory_reader(shift),
            seal,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("uids", (65_533,) * 4),
        ("gids", (65_533,) * 4),
        ("supplementary_groups", (65_534,)),
        ("cap_inheritable", 1),
        ("cap_permitted", 1),
        ("cap_effective", 1),
        ("cap_bounding", 1),
        ("cap_ambient", 1),
        ("no_new_privs", 0),
        ("seccomp_mode", 1),
        ("seccomp_filters", 1),
    ),
)
def test_runtime_binding_rejects_candidate_credential_drift_before_memory_read(
    held: HeldFinalElf,
    launcher: Path,
    field: str,
    value: object,
) -> None:
    plan = plan_for(held, launcher)
    credentials = replace(clean_credentials(), **{field: value})
    reads: list[tuple[int, int]] = []

    def forbidden_read(address: int, size: int) -> bytes:
        reads.append((address, size))
        return b""

    with pytest.raises(LiveParentError, match="credentials differ"):
        bind_runtime_snapshot(
            plan,
            clean_snapshot(plan, credentials=credentials),
            forbidden_read,
        )
    assert reads == []


def test_runtime_snapshot_digest_binds_dynamic_seccomp_filter_count(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    binding = bind_runtime_snapshot(plan, snapshot, memory_reader())
    drifted = clean_snapshot(
        plan,
        credentials=replace(snapshot.credentials, seccomp_filters=3),
    )

    assert live_parent.runtime_snapshot_digest(
        snapshot
    ) != live_parent.runtime_snapshot_digest(drifted)
    with pytest.raises(LiveParentError, match="drifted"):
        attest_runtime_snapshot(plan, binding, drifted, memory_reader())


def test_runtime_binding_uses_executed_identity_not_display_path(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    alternate_path = "/proc/self/fd/9"
    runtime_device = "ab:cd"
    runtime_inode = 765_432
    alternate_maps = tuple(
        replace(
            row,
            path=alternate_path,
            device=runtime_device,
            inode=runtime_inode,
        )
        if row.path == plan.runtime_app_path
        else row
        for row in clean_maps(plan)
    )
    snapshot = clean_snapshot(
        plan,
        executable=RuntimeExecutable(
            alternate_path,
            runtime_device,
            runtime_inode,
            plan.elf_sha256,
        ),
        maps=alternate_maps,
    )

    binding = bind_runtime_snapshot(plan, snapshot, memory_reader())

    assert binding.app_device == runtime_device
    assert binding.app_inode == runtime_inode


def test_runtime_binding_rejects_wrong_executed_identity_and_path_spoof(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    wrong_executable = RuntimeExecutable(
        plan.runtime_app_path,
        "fe:ff",
        999_999,
        plan.elf_sha256,
    )
    with pytest.raises(LiveParentError, match="identity"):
        binding_for(
            plan,
            clean_snapshot(plan, executable=wrong_executable),
        )

    identity_maps = tuple(
        replace(row, path="/proc/self/fd/9")
        if row.path == plan.runtime_app_path
        else row
        for row in clean_maps(plan)
    )
    spoof = RuntimeMap(
        0x710000,
        0x711000,
        "r--p",
        0,
        "fe:ff",
        999_999,
        plan.runtime_app_path,
    )
    with pytest.raises(LiveParentError, match="runtime app path aliases wrong identity"):
        binding_for(
            plan,
            clean_snapshot(
                plan,
                executable=RuntimeExecutable(
                    "/proc/self/fd/9",
                    expected_device(plan),
                    plan.elf_identity.inode,
                    plan.elf_sha256,
                ),
                maps=tuple(sorted((*identity_maps, spoof))),
            ),
        )

    wrong_digest = replace(
        clean_snapshot(plan).executable,
        sha256="f" * 64,
    )
    with pytest.raises(LiveParentError, match="bytes differ"):
        binding_for(
            plan,
            clean_snapshot(plan, executable=wrong_digest),
        )


def test_runtime_rejects_wrong_elf_identity_and_cross_plan_binding(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    wrong_maps = tuple(
        replace(row, device="fe:ff", inode=999_999)
        if row.path == plan.runtime_app_path
        else row
        for row in clean_maps(plan)
    )
    with pytest.raises(LiveParentError, match="identity"):
        binding_for(plan, clean_snapshot(plan, maps=wrong_maps))
    binding = binding_for(plan)
    other_plan = plan_for(held, launcher, max_steps=99)
    with pytest.raises(LiveParentError, match="different plan"):
        attest_runtime_block(
            other_plan,
            binding,
            TARGET,
            memory_reader(),
        )


def test_plan_hash_is_self_validating(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    with pytest.raises(LiveParentError, match="plan hash mismatch"):
        replace(plan, max_steps=plan.max_steps + 1)
    with pytest.raises(ValueError, match="block/code cost mismatch"):
        replace(
            plan,
            blocks=(
                replace(
                    plan.blocks[0],
                    instruction_count=plan.blocks[0].instruction_count + 1,
                ),
            ),
        )


@pytest.mark.parametrize(
    "field_name",
    (
        "blocks",
        "code_instructions",
        "indirect_target_rips",
        "trusted_ranges",
        "executable_segments",
    ),
)
def test_plan_integrity_rejects_equal_mutable_container_replacements(
    held: HeldFinalElf,
    launcher: Path,
    field_name: str,
) -> None:
    plan = plan_for(held, launcher)
    original = getattr(plan, field_name)
    parameters = inspect.signature(live_parent._plan_payload).parameters
    original_payload = live_parent._plan_payload(
        **{name: getattr(plan, name) for name in parameters}
    )

    object.__setattr__(plan, field_name, list(original))
    try:
        replacement_payload = live_parent._plan_payload(
            **{name: getattr(plan, name) for name in parameters}
        )
        assert replacement_payload == original_payload
        with pytest.raises(LiveParentError, match="containers are forged or stale"):
            plan.attest_integrity()
    finally:
        object.__setattr__(plan, field_name, original)


@pytest.mark.parametrize(
    "field_name",
    (
        "blocks",
        "code_instructions",
        "indirect_target_rips",
        "trusted_ranges",
        "executable_segments",
    ),
)
def test_open_trace_rejects_equal_mutable_plan_container_replacements(
    held: HeldFinalElf,
    launcher: Path,
    field_name: str,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    original = getattr(plan, field_name)

    object.__setattr__(plan, field_name, list(original))
    try:
        with pytest.raises(LiveParentError, match="session seal changed"):
            attest_next_block(session, target_stop(), memory_reader())
    finally:
        object.__setattr__(plan, field_name, original)


def test_open_trace_rejects_semantic_exact_tuple_plan_replacement(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    original = plan.blocks
    forged = tuple(
        replace(block, byte_digest="0" * 64)
        for block in original
    )

    object.__setattr__(plan, "blocks", forged)
    try:
        with pytest.raises(LiveParentError, match="session seal changed"):
            attest_next_block(session, target_stop(), memory_reader())
    finally:
        object.__setattr__(plan, "blocks", original)


def test_standalone_runtime_attestation_rejects_semantic_tuple_plan_drift(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    original_blocks = plan.blocks
    original_code = plan.code_instructions
    forged_bytes = b"\x90"
    forged_digest = hashlib.sha256(forged_bytes).hexdigest()
    forged_blocks = tuple(
        replace(block, byte_digest=forged_digest)
        if block.start_rip == TARGET
        else block
        for block in original_blocks
    )
    forged_code = tuple(
        replace(instruction, raw_bytes=forged_bytes)
        if instruction.address == TARGET
        else instruction
        for instruction in original_code
    )

    object.__setattr__(plan, "blocks", forged_blocks)
    object.__setattr__(plan, "code_instructions", forged_code)
    try:
        with pytest.raises(LiveParentError, match="plan hash mismatch"):
            attest_runtime_block(
                plan,
                binding,
                TARGET,
                memory_reader({TARGET: forged_bytes}),
            )
    finally:
        object.__setattr__(plan, "blocks", original_blocks)
        object.__setattr__(plan, "code_instructions", original_code)


@pytest.mark.parametrize(
    ("address", "raw"),
    ((1 << 64, b"\x90"), ((1 << 64) - 1, b"\x90")),
)
def test_code_instruction_span_must_fit_uint64(address: int, raw: bytes) -> None:
    with pytest.raises(ValueError, match="uint64"):
        CodeInstruction(address, raw)


def test_rehashed_plan_rejects_non_uint64_rips_and_ranges(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    with pytest.raises(ValueError, match="wrapper_rip.*uint64"):
        rehashed_plan(plan, wrapper_rip=1 << 64)
    with pytest.raises(ValueError, match="trusted ranges.*uint64"):
        rehashed_plan(plan, trusted_ranges=((WRAPPER, 1 << 64),))


def test_root_return_must_be_inside_half_open_trusted_wrapper(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    with pytest.raises(ValueError, match="wrapper/CALL span is not trusted"):
        rehashed_plan(
            plan,
            trusted_ranges=(
                (CALLER, CALLER + 6),
                (WRAPPER, RETURN),
            ),
        )

    changed_manifest = replace(
        held.manifest,
        function_entries=(
            held.manifest.function_entries[0],
            replace(held.manifest.function_entries[1], size=5),
            held.manifest.function_entries[2],
        ),
        instructions=tuple(
            item for item in held.manifest.instructions if item.address != RETURN
        ),
    )
    with pytest.raises(ToolRunnerError, match="does not bind its manifest"):
        rebound_held(held, manifest_value=changed_manifest)


def test_rehashed_plan_rejects_semantic_code_and_budget_drift(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    with pytest.raises(ValueError, match="attestation budgets"):
        rehashed_plan(plan, max_steps=1_000_001)
    with pytest.raises(ValueError, match="CALL lacks canonical"):
        rehashed_plan(plan, call_rip=plan.call_rip + 1)
    with pytest.raises(ValueError, match="caller CALL lacks canonical"):
        rehashed_plan(plan, caller_call_rip=plan.caller_call_rip + 1)
    fake_call = replace(plan.code_instructions[2], raw_bytes=b"\x90" * 5)
    with pytest.raises(ValueError, match="CALL/code mismatch"):
        rehashed_plan(
            plan,
            code_instructions=(
                *plan.code_instructions[:2],
                fake_call,
                *plan.code_instructions[3:],
            ),
            call_byte_digest=hashlib.sha256(fake_call.raw_bytes).hexdigest(),
        )
    with pytest.raises(ValueError, match="block digest mismatch"):
        rehashed_plan(
            plan,
            blocks=(replace(plan.blocks[0], byte_digest="0" * 64),),
        )
    oversized_segment = replace(plan.executable_segments[0])
    object.__setattr__(oversized_segment, "file_offset", 1 << 64)
    with pytest.raises(ValueError, match="executable segment exceeds uint64"):
        rehashed_plan(
            plan,
            executable_segments=(oversized_segment,),
        )


def test_held_elf_is_rechecked_after_plan_construction(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    Path(plan.elf_snapshot_path).chmod(0o755)

    with pytest.raises(LiveParentError, match="changed"):
        attest_held_elf(plan)


@pytest.mark.parametrize(
    "case",
    ["wx", "writable_alias", "proc_mem", "multiple_threads", "writable_fd"],
)
def test_runtime_snapshot_rejects_mutation_surfaces(
    held: HeldFinalElf,
    launcher: Path,
    case: str,
) -> None:
    plan = plan_for(held, launcher)
    maps = clean_maps(plan)
    tids = (17,)
    fds: tuple[RuntimeFd, ...] = ()
    if case == "wx":
        maps = tuple(sorted(maps + (RuntimeMap(
            0x800000, 0x801000, "rwxp", 0, "00:00", 0, ""
        ),)))
        message = "writable-executable"
    elif case == "writable_alias":
        maps = tuple(sorted(maps + (RuntimeMap(
            0x800000,
            0x801000,
            "rw-p",
            0,
            expected_device(plan),
            plan.elf_identity.inode,
            "/tmp/alias",
        ),)))
        message = "writable alias"
    elif case == "proc_mem":
        fds = (RuntimeFd(4, "/proc/self/mem", os.O_RDWR, "00:00", 0),)
        message = "proc-mem"
    elif case == "multiple_threads":
        tids = (17, 18)
        message = "exactly one root thread"
    else:
        fds = (RuntimeFd(
            4,
            plan.runtime_app_path,
            os.O_RDWR,
            expected_device(plan),
            plan.elf_identity.inode,
        ),)
        message = "writable held-ELF descriptor"
    with pytest.raises(LiveParentError, match=message):
        binding_for(
            plan,
            clean_snapshot(plan, maps=maps, tids=tids, fds=fds),
        )


@pytest.mark.parametrize(
    ("path", "device", "inode"),
    (
        ("", "00:00", 0),
        ("[anon:jit-cache]", "00:00", 0),
        ("/memfd:jit-cache", "00:01", 91),
        ("/usr/lib/librogue.so (deleted)", "08:01", 92),
        ("/tmp/librogue.so", "08:01", 93),
        ("/var/tmp/librogue.so", "08:01", 94),
        ("/dev/shm/librogue.so", "00:02", 95),
        ("/run/user/65534/librogue.so", "00:03", 96),
    ),
)
def test_runtime_binding_rejects_bounded_unsafe_foreign_executable_maps(
    held: HeldFinalElf,
    launcher: Path,
    path: str,
    device: str,
    inode: int,
) -> None:
    plan = plan_for(held, launcher)
    rogue = RuntimeMap(
        0x800000,
        0x801000,
        "r-xp",
        0,
        device,
        inode,
        path,
    )
    maps = tuple(sorted((*clean_maps(plan), rogue)))

    with pytest.raises(LiveParentError, match="unsafe foreign executable map"):
        binding_for(plan, clean_snapshot(plan, maps=maps))


def test_runtime_binding_allows_app_kernel_and_normal_file_backed_exec_maps(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    foreign_maps = (
        RuntimeMap(
            0x800000,
            0x801000,
            "r-xp",
            0,
            "08:01",
            101,
            "/lib/x86_64-linux-gnu/libc.so.6",
        ),
        RuntimeMap(
            0x810000,
            0x811000,
            "r-xp",
            0,
            "08:01",
            102,
            "/lib64/ld-linux-x86-64.so.2",
        ),
        RuntimeMap(0x820000, 0x821000, "r-xp", 0, "00:00", 0, "[vdso]"),
        RuntimeMap(
            0xFFFF_FFFF_FF60_0000,
            0xFFFF_FFFF_FF60_1000,
            "--xp",
            0,
            "00:00",
            0,
            "[vsyscall]",
        ),
    )
    maps = tuple(sorted((*clean_maps(plan), *foreign_maps)))

    binding = binding_for(plan, clean_snapshot(plan, maps=maps))

    assert binding.app_inode == plan.elf_identity.inode


def test_runtime_binding_allows_unsafe_path_class_for_bound_app_identity(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    app_path = "/tmp/held-app (deleted)"
    maps = tuple(
        replace(row, path=app_path)
        if (row.device, row.inode)
        == (expected_device(plan), plan.elf_identity.inode)
        else row
        for row in clean_maps(plan)
    )
    snapshot = clean_snapshot(
        plan,
        executable=replace(clean_snapshot(plan).executable, target=app_path),
        maps=maps,
    )

    binding = binding_for(plan, snapshot)

    assert (binding.app_device, binding.app_inode) == (
        expected_device(plan),
        plan.elf_identity.inode,
    )


def test_stable_unsafe_foreign_exec_map_rejected_at_bind_and_resample(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    rogue = RuntimeMap(
        0x800000,
        0x801000,
        "r-xp",
        0,
        "00:01",
        103,
        "/memfd:stable-rogue",
    )
    unsafe_maps = tuple(sorted((*clean_maps(plan), rogue)))
    snapshots = (
        clean_snapshot(plan, maps=unsafe_maps),
        clean_snapshot(plan, maps=tuple(unsafe_maps)),
    )
    assert live_parent.runtime_snapshot_digest(
        snapshots[0]
    ) == live_parent.runtime_snapshot_digest(snapshots[1])

    for snapshot in snapshots:
        with pytest.raises(LiveParentError, match="unsafe foreign executable map"):
            bind_runtime_snapshot(plan, snapshot, memory_reader())

    clean_binding = binding_for(plan)
    for snapshot in snapshots:
        with pytest.raises(LiveParentError, match="unsafe foreign executable map"):
            attest_runtime_snapshot(plan, clean_binding, snapshot, memory_reader())


def test_descriptor_rows_preserve_numbers_flags_and_duplicate_targets(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    fds = (
        RuntimeFd(1, "pipe:[42]", os.O_WRONLY, "00:00", 42),
        RuntimeFd(2, "pipe:[42]", os.O_WRONLY, "00:00", 42),
    )
    snapshot = clean_snapshot(plan, fds=fds)
    binding = binding_for(plan, snapshot)

    changed = clean_snapshot(
        plan,
        fds=(fds[0], replace(fds[1], flags=os.O_RDONLY)),
    )
    with pytest.raises(LiveParentError, match="drifted"):
        attest_runtime_snapshot(plan, binding, changed, memory_reader())


def test_runtime_mapping_must_match_manifest_file_offset(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    wrong = (
        RuntimeMap(
            0x401000,
            0x402000,
            "r-xp",
            0x1000,
            expected_device(plan),
            plan.elf_identity.inode,
            plan.runtime_app_path,
        ),
    )

    with pytest.raises(LiveParentError, match="manifest executable segment"):
        binding_for(plan, clean_snapshot(plan, maps=wrong))


def test_initial_bind_rechecks_live_trusted_call_bytes(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    with pytest.raises(LiveParentError, match="instruction bytes changed"):
        bind_runtime_snapshot(
            plan,
            clean_snapshot(plan),
            memory_reader({WRAPPER: b"\x90" * len(CALL_BYTES)}),
        )
    attest_runtime_call(plan, memory_reader())


def test_outer_call_transition_is_exact_and_tid_agnostic(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)

    assert validate_outer_call_transition(plan, caller_entry_for(tid=999)) is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"rip_before": CALLER + 1}, "transition mismatch"),
        ({"rip_after": TARGET}, "transition mismatch"),
        ({"byte_digest": "0" * 64}, "transition mismatch"),
        ({"rsp_after": 0x8009}, "push return slots"),
        ({"ssp_after": 0x9009}, "push return slots"),
        ({"stack_return_rip": CALLER_RETURN + 1}, "return slots are wrong"),
        ({"shadow_return_rip": CALLER_RETURN + 1}, "return slots are wrong"),
    ),
)
def test_outer_call_transition_rejects_forged_edges(
    held: HeldFinalElf,
    launcher: Path,
    overrides: dict[str, object],
    message: str,
) -> None:
    plan = plan_for(held, launcher)

    with pytest.raises(LiveParentError, match=message):
        validate_outer_call_transition(plan, caller_entry_for(**overrides))


@pytest.mark.parametrize(
    "entry",
    (
        caller_entry_for(tid=0),
        caller_entry_for(rsp_before=float(0x8010)),
        caller_entry_for(byte_digest="A" * 64),
    ),
)
def test_outer_call_transition_rejects_malformed_evidence(
    held: HeldFinalElf,
    launcher: Path,
    entry: TraceEntry,
) -> None:
    plan = plan_for(held, launcher)

    with pytest.raises(LiveParentError, match="outer CALL transition is malformed"):
        validate_outer_call_transition(plan, entry)


def test_entry_transition_is_live_byte_thread_and_return_bound(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(),
        memory_reader(),
    )

    assert session.tracee_pid == binding.tracee_pid
    assert session.snapshot_sha256 == binding.snapshot_sha256
    with pytest.raises(LiveParentError, match="is malformed"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(rip_after=float(TARGET)),
            memory_reader(),
        )
    with pytest.raises(LiveParentError, match="is malformed"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(rsp_before=1 << 64),
            memory_reader(),
        )
    with pytest.raises(LiveParentError, match="another thread"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(tid=18),
            memory_reader(),
        )
    with pytest.raises(LiveParentError, match="return slots"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(stack_return_rip=RETURN + 1),
            memory_reader(),
        )


@pytest.mark.parametrize("field", ("rip", "rsp", "ssp"))
def test_trace_stop_registers_must_fit_uint64(field: str) -> None:
    values = {"tid": 17, "rip": TARGET, "rsp": 0x8000, "ssp": 0x9000}
    values[field] = 1 << 64

    with pytest.raises(ValueError, match="uint64"):
        TraceStop(**values)


def test_bound_trace_has_no_independent_tid_or_entry_authority(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(),
        memory_reader(),
    )
    attest_runtime_block(plan, binding, TARGET, memory_reader())
    step = TraceStep(
        17,
        TARGET,
        RETURN,
        0x8000,
        0x8008,
        0x9000,
        0x9008,
        plan.blocks[0].byte_digest,
    )
    result = attest_next_block(session, target_stop(), memory_reader())
    root_returned = complete_trace_step(session, root_return_stop())

    verdict = validate_bound_trace(session)

    assert result is None
    assert root_returned is True
    assert verdict.clear is True
    assert verdict.reason == "authenticated root RET"

    with pytest.raises(LiveParentError, match="session is closed"):
        attest_next_block(session, target_stop(), memory_reader())
    with pytest.raises(LiveParentError, match="was not minted"):
        validate_bound_trace(step)


def test_trace_session_requires_pre_resume_then_one_post_stop(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    with pytest.raises(LiveParentError, match="lacks a pre-resume"):
        complete_trace_step(session, root_return_stop())

    attest_next_block(session, target_stop(), memory_reader())
    with pytest.raises(LiveParentError, match="awaits a post-stop"):
        attest_next_block(session, target_stop(), memory_reader())
    with pytest.raises(LiveParentError, match="unconsumed pre-resume"):
        validate_bound_trace(session)

    assert complete_trace_step(session, root_return_stop()) is True
    assert validate_bound_trace(session).clear is True


def test_bad_post_stop_closes_before_any_next_resume(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    attest_next_block(session, target_stop(), memory_reader())

    with pytest.raises(LiveParentError, match="return target mismatch"):
        complete_trace_step(
            session,
            TraceStop(17, RETURN + 1, 0x8008, 0x9008),
        )
    with pytest.raises(LiveParentError, match="session is closed"):
        attest_next_block(session, target_stop(), memory_reader())


def test_return_stack_consumption_never_copies_the_remaining_depth(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    assert session._return_stack is not None
    assert session._return_stack.depth == 1
    assert session._return_stack.parent is None
    with pytest.raises(AttributeError):
        object.__setattr__(session._return_stack, "return_rip", RETURN + 1)
    attest_next_block(session, target_stop(), memory_reader())

    assert complete_trace_step(session, root_return_stop()) is True
    assert session._return_stack is None


def test_execution_evidence_rejects_ordinary_public_construction() -> None:
    with pytest.raises(TypeError):
        RuntimeBinding()
    with pytest.raises(TypeError):
        TraceAttestationSession()


@pytest.mark.parametrize(
    ("byte_budget", "instruction_budget", "message"),
    ((1, 4, "attested-byte"), (64, 1, "attested-instruction")),
)
def test_trace_session_preflights_attestation_budget_before_read(
    held: HeldFinalElf,
    launcher: Path,
    byte_budget: int,
    instruction_budget: int,
    message: str,
) -> None:
    candidate = (
        instruction(TARGET, b"\x90", "none", stack_delta=0),
        instruction(TARGET + 1, b"\xc3", "ret", stack_delta=8),
    )
    fd = os.open(held.snapshot_path, os.O_RDONLY)
    bounded = HeldFinalElf(
        fd,
        held.snapshot_path,
            identity(os.fstat(fd)),
            held.elf_sha256,
            manifest(held.elf_sha256, candidate_instructions=candidate),
            held.caller_call,
            held.direct_call,
        )
    try:
        plan = plan_for(
            bounded,
            launcher,
            max_attested_bytes=byte_budget,
            max_attested_instructions=instruction_budget,
        )
    finally:
        os.close(fd)
    binding = binding_for(plan)
    reader = memory_reader({TARGET: b"\x90", TARGET + 1: b"\xc3"})
    session = begin_trace_attestation(
        plan,
        binding,
        entry_for(),
        reader,
    )
    target_reads = 0

    def counted_read(address: int, size: int) -> bytes:
        nonlocal target_reads
        if address == TARGET:
            target_reads += 1
        return reader(address, size)

    with pytest.raises(LiveParentError, match=message):
        attest_next_block(session, target_stop(), counted_read)
    assert target_reads == 0
    assert session.steps_attested == 0
    assert session.attested_bytes == 0
    assert session.attested_instructions == 0


def test_trace_snapshot_budget_is_tuple_sealed(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    candidate = (
        instruction(
            TARGET,
            b"\xeb\x00",
            "jump_direct",
            stack_delta=0,
            target=TARGET + 2,
            scope="candidate",
        ),
        instruction(TARGET + 2, b"\xc3", "ret", stack_delta=8),
    )
    fd = os.open(held.snapshot_path, os.O_RDONLY)
    bounded = HeldFinalElf(
        fd,
        held.snapshot_path,
        identity(os.fstat(fd)),
        held.elf_sha256,
        manifest(held.elf_sha256, candidate_instructions=candidate),
        held.caller_call,
        held.direct_call,
    )
    try:
        plan = plan_for(bounded, launcher, max_steps=1)
    finally:
        os.close(fd)
    try:
        reader = memory_reader({TARGET: b"\xeb\x00", TARGET + 2: b"\xc3"})
        session = begin_trace_attestation(
            plan,
            binding_for(plan),
            entry_for(),
            reader,
        )
        attest_next_block(session, target_stop(), reader)
        second = TraceStop(17, TARGET + 2, 0x8000, 0x9000)
        assert complete_trace_step(session, second) is False
        with pytest.raises(AttributeError):
            object.__setattr__(session._plan_snapshot, "max_steps", 2)
        with pytest.raises(LiveParentError, match="step budget exceeded"):
            attest_next_block(session, second, reader)
    finally:
        plan.close()


@pytest.mark.parametrize(
    ("field", "plan_kwargs"),
    (
        ("max_attested_bytes", {"max_attested_bytes": 2}),
        (
            "max_attested_instructions",
            {"max_attested_instructions": 1},
        ),
    ),
)
def test_trace_snapshot_budget_rejects_equality_spoofed_integer(
    held: HeldFinalElf,
    launcher: Path,
    field: str,
    plan_kwargs: dict[str, int],
) -> None:
    class EqualitySpoofInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    candidate = (
        instruction(
            TARGET,
            b"\xeb\x00",
            "jump_direct",
            stack_delta=0,
            target=TARGET + 2,
            scope="candidate",
        ),
        instruction(TARGET + 2, b"\xc3", "ret", stack_delta=8),
    )
    fd = os.open(held.snapshot_path, os.O_RDONLY)
    bounded = HeldFinalElf(
        fd,
        held.snapshot_path,
        identity(os.fstat(fd)),
        held.elf_sha256,
        manifest(held.elf_sha256, candidate_instructions=candidate),
        held.caller_call,
        held.direct_call,
    )
    try:
        plan = plan_for(bounded, launcher, **plan_kwargs)
    finally:
        os.close(fd)
    try:
        reader = memory_reader({TARGET: b"\xeb\x00", TARGET + 2: b"\xc3"})
        session = begin_trace_attestation(
            plan,
            binding_for(plan),
            entry_for(),
            reader,
        )
        forged = session._plan_snapshot._replace(
            **{
                field: EqualitySpoofInt(
                    getattr(session._plan_snapshot, field) + 1
                )
            }
        )
        session._plan_snapshot = forged
        session._plan_snapshot_identity = forged
        with pytest.raises(LiveParentError, match="session seal changed"):
            attest_next_block(session, target_stop(), reader)
    finally:
        plan.close()


def test_trace_session_budget_counters_are_read_only_and_sealed(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )

    for field in ("steps_attested", "attested_bytes", "attested_instructions"):
        with pytest.raises(AttributeError):
            setattr(session, field, 0)

    attest_next_block(session, target_stop(), memory_reader())
    session._attested_bytes = 0
    with pytest.raises(LiveParentError, match="session seal changed"):
        complete_trace_step(session, root_return_stop())


def test_post_stop_snapshot_never_invokes_external_validation_callback(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    attest_next_block(session, target_stop(), memory_reader())
    after = root_return_stop()
    callback_called = False

    def mutating_validation(_stop: TraceStop) -> None:
        nonlocal callback_called
        callback_called = True
        session._attested_bytes = 0
        session._attested_instructions = 0

    monkeypatch.setattr(TraceStop, "__post_init__", mutating_validation)
    assert complete_trace_step(session, after) is True
    assert callback_called is False
    assert session.attested_bytes > 0
    assert session.attested_instructions > 0


def test_trace_session_binds_exact_snapshot_seal(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    first = binding_for(plan)
    extra_fd = RuntimeFd(9, "/dev/null", os.O_RDONLY, "00:00", 0)
    second = binding_for(plan, clean_snapshot(plan, fds=(extra_fd,)))
    assert first.snapshot_sha256 != second.snapshot_sha256
    session = begin_trace_attestation(
        plan,
        second,
        entry_for(),
        memory_reader(),
    )
    session._binding = first
    session.snapshot_sha256 = first.snapshot_sha256
    session.tracee_pid = first.tracee_pid
    session.start_time_ticks = first.start_time_ticks

    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, target_stop(), memory_reader())


def test_hot_step_does_not_reserialize_full_plan(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )

    def fail_if_rehashed(_plan) -> None:
        raise AssertionError("hot path reserialized plan")

    monkeypatch.setattr(type(plan), "attest_integrity", fail_if_rehashed)
    attest_next_block(session, target_stop(), memory_reader())


def test_phase1d4_hot_trace_does_not_remint_runtime_object_map(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, reader)

    def fail_if_reminted(*_args, **_kwargs):
        raise AssertionError("active trace reminted the runtime object map")

    monkeypatch.setattr(
        live_parent,
        "validate_runtime_object_bijection",
        fail_if_reminted,
    )
    monkeypatch.setattr(
        live_parent,
        "_reattest_runtime_object_seal",
        fail_if_reminted,
    )
    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    after = TraceStop(17, plan.root_return_rip, 0x8008, 0x9008)
    attest_next_block(session, before, reader)
    assert complete_trace_step(session, after) is True
    assert validate_bound_trace(session).clear is True


def test_phase1d4_active_trace_uses_snapshot_isolated_nested_object_rows(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, reader)

    # Full validation happened before mint.  Active trace logic consumes no
    # nested caller-owned object rows, so later row mutation is inert.
    object.__setattr__(seal.maps[0], "path", "/mutated/inert/source-row")
    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    after = TraceStop(17, plan.root_return_rip, 0x8008, 0x9008)
    attest_next_block(session, before, reader)
    assert complete_trace_step(session, after) is True
    assert validate_bound_trace(session).clear is True


@pytest.mark.parametrize("mutation", ("digest", "container"))
def test_phase1d4_active_trace_rejects_top_level_object_seal_drift(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, reader)

    if mutation == "digest":
        object.__setattr__(seal, "seal_sha256", "f" * 64)
    else:
        object.__setattr__(seal, "maps", tuple(list(seal.maps)))
    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, before, reader)


def test_phase1d4_callback_object_seal_drift_rejects_before_charge(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    honest_reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, honest_reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, honest_reader)

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        object.__setattr__(seal, "seal_sha256", "f" * 64)
        return data

    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, before, mutating_reader)
    assert session.steps_attested == 0
    assert session.attested_bytes == 0
    assert session.attested_instructions == 0
    assert session._pending is None


@pytest.mark.parametrize("mutation", ("scalar", "manifest"))
def test_phase1d4_callback_policy_drift_rejects_before_charge(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    honest_reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, honest_reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, honest_reader)
    policy = plan.live_object_policy
    assert policy is not None

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        if mutation == "scalar":
            object.__setattr__(policy, "name", "mutated-policy")
        else:
            object.__setattr__(policy, "manifest", policy.loader_policy)
        return data

    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, before, mutating_reader)
    assert session.attested_bytes == 0
    assert session._pending is None


def test_phase1d4_callback_nested_policy_and_object_rows_are_inert(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    honest_reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, honest_reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, honest_reader)
    policy = plan.live_object_policy
    assert policy is not None

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        object.__setattr__(seal.maps[0], "path", "/inert/source-map")
        object.__setattr__(policy.loader_policy, "cache_disabled", False)
        return data

    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    after = TraceStop(17, plan.root_return_rip, 0x8008, 0x9008)
    attest_next_block(session, before, mutating_reader)
    assert complete_trace_step(session, after) is True
    assert validate_bound_trace(session).clear is True


def test_phase1d4_coordinated_hot_baseline_replacement_is_rejected(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, shift = phase1d4_plan(plan_for(held, launcher))
    snapshot, seal = phase1d4_snapshot_and_seal(plan)
    monkeypatch.setattr(live_parent, "attest_held_elf", lambda _plan: None)
    reader = shifted_memory_reader(shift)
    binding = bind_runtime_snapshot(plan, snapshot, reader, seal)
    entry = entry_for(
        rip_before=plan.call_rip,
        rip_after=plan.target_entry_rip,
        stack_return_rip=plan.root_return_rip,
        shadow_return_rip=plan.root_return_rip,
    )
    session = begin_trace_attestation(plan, binding, entry, reader)
    policy = plan.live_object_policy
    assert policy is not None
    object.__setattr__(policy, "name", "mutated-policy")
    forged = session._object_seal_hot_snapshot._replace(
        policy_name="mutated-policy"
    )
    session._object_seal_hot_snapshot = forged
    session._object_seal_hot_snapshot_identity = forged
    session._object_seal_hot_snapshot_seal = tuple(forged)

    before = TraceStop(17, plan.target_entry_rip, 0x8000, 0x9000)
    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, before, reader)


def test_trace_session_rejects_equality_spoofed_dynamic_state(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    class EqualitySpoofInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    plan = plan_for(held, launcher)
    reader = memory_reader()
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        reader,
    )
    expected = session._expected_stop
    session._expected_stop = type(expected)(
        expected.tid,
        expected.rip,
        EqualitySpoofInt(expected.rsp - 0x100),
        expected.ssp,
    )
    discontinuous = TraceStop(
        expected.tid,
        expected.rip,
        expected.rsp - 0x100,
        expected.ssp,
    )
    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, discontinuous, reader)


@pytest.mark.parametrize("field", ("_closed", "_root_return_seen"))
def test_trace_session_rejects_equality_spoofed_boolean_state(
    held: HeldFinalElf,
    launcher: Path,
    field: str,
) -> None:
    class FalseEqualitySpoof:
        def __bool__(self) -> bool:
            return False

        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    plan = plan_for(held, launcher)
    reader = memory_reader()
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        reader,
    )
    attest_next_block(session, target_stop(), reader)
    assert complete_trace_step(session, root_return_stop()) is True
    if field == "_closed":
        assert validate_bound_trace(session).clear is True
    setattr(session, field, FalseEqualitySpoof())
    with pytest.raises(LiveParentError, match="session seal changed"):
        validate_bound_trace(session)


def test_trace_session_subclass_is_not_authority(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    class ForgedSession(TraceAttestationSession):
        pass

    forged = object.__new__(ForgedSession)
    with pytest.raises(LiveParentError, match="was not minted"):
        attest_next_block(forged, target_stop(), memory_reader())


def test_runtime_block_bytes_use_hot_binary_lookup_and_exact_code(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)

    def fail_if_materialized(_plan):
        raise AssertionError("hot path materialized block_map")

    monkeypatch.setattr(type(plan), "block_map", property(fail_if_materialized))
    block = attest_runtime_block(plan, binding, TARGET, memory_reader())
    assert block.start_rip == TARGET
    with pytest.raises(LiveParentError, match="instruction bytes changed"):
        attest_runtime_block(
            plan,
            binding,
            TARGET,
            memory_reader({TARGET: b"\x90"}),
        )
    with pytest.raises(LiveParentError, match="short or malformed"):
        attest_runtime_block(
            plan,
            binding,
            TARGET,
            lambda _address, _size: b"",
        )
    with pytest.raises(LiveParentError, match="lacks a canonical"):
        attest_runtime_block(
            plan,
            binding,
            TARGET + 1,
            memory_reader(),
        )


def test_pre_mutated_runtime_binding_is_rejected_before_trace(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    object.__setattr__(binding, "snapshot_sha256", "f" * 64)
    object.__setattr__(binding, "tracee_pid", 999)
    object.__setattr__(binding, "start_time_ticks", 888)

    with pytest.raises(LiveParentError, match="binding changed"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(),
            memory_reader(),
        )


def test_coordinated_runtime_binding_baseline_replacement_is_rejected(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    forged = binding._minted_state._replace(
        tracee_pid=999,
        start_time_ticks=888,
        snapshot_sha256="f" * 64,
    )
    object.__setattr__(binding, "tracee_pid", 999)
    object.__setattr__(binding, "start_time_ticks", 888)
    object.__setattr__(binding, "snapshot_sha256", "f" * 64)
    object.__setattr__(binding, "_minted_state", forged)
    object.__setattr__(binding, "_minted_state_identity", forged)

    with pytest.raises(LiveParentError, match="binding changed"):
        begin_trace_attestation(
            plan,
            binding,
            entry_for(),
            memory_reader(),
        )


def test_runtime_snapshot_mutation_during_call_attestation_is_rejected(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    snapshot = clean_snapshot(plan)
    honest_reader = memory_reader()

    def mutating_reader(address: int, size: int) -> bytes:
        object.__setattr__(snapshot, "tids", (17, 18))
        return honest_reader(address, size)

    with pytest.raises(LiveParentError, match="inputs changed"):
        bind_runtime_snapshot(plan, snapshot, mutating_reader)


def test_standalone_block_rechecks_binding_after_memory_callback(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    honest_reader = memory_reader()

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        object.__setattr__(binding, "snapshot_sha256", "f" * 64)
        object.__setattr__(binding, "tracee_pid", 999)
        return data

    with pytest.raises(LiveParentError, match="binding changed"):
        attest_runtime_block(plan, binding, TARGET, mutating_reader)


@pytest.mark.parametrize("operation", ("begin", "standalone"))
def test_memory_callbacks_cannot_stale_held_file_capabilities(
    held: HeldFinalElf,
    launcher: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    honest_reader = memory_reader()
    stale = False

    def controlled_attest(_plan) -> None:
        if stale:
            raise LiveParentError("held file became stale")

    def mutating_reader(address: int, size: int) -> bytes:
        nonlocal stale
        data = honest_reader(address, size)
        stale = True
        return data

    monkeypatch.setattr(live_parent, "attest_held_elf", controlled_attest)
    with pytest.raises(LiveParentError, match="stale|trace inputs changed"):
        if operation == "begin":
            begin_trace_attestation(
                plan,
                binding,
                entry_for(),
                mutating_reader,
            )
        else:
            attest_runtime_block(
                plan,
                binding,
                TARGET,
                mutating_reader,
            )


def test_coordinated_plan_snapshot_replacement_is_rejected(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    session = begin_trace_attestation(
        plan,
        binding_for(plan),
        entry_for(),
        memory_reader(),
    )
    forged = session._plan_snapshot._replace(
        max_steps=session._plan_snapshot.max_steps + 1,
    )
    session._plan_snapshot = forged
    session._plan_snapshot_identity = forged

    with pytest.raises(LiveParentError, match="session seal changed"):
        attest_next_block(session, target_stop(), memory_reader())


def test_begin_rechecks_source_plan_after_entry_memory_callback(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    plan = plan_for(held, launcher)
    binding = binding_for(plan)
    honest_reader = memory_reader()
    original_blocks = plan.blocks
    original_code = plan.code_instructions

    def mutating_reader(address: int, size: int) -> bytes:
        data = honest_reader(address, size)
        object.__setattr__(plan, "blocks", ())
        object.__setattr__(plan, "code_instructions", ())
        return data

    try:
        with pytest.raises(LiveParentError, match="trace inputs changed"):
            begin_trace_attestation(
                plan,
                binding,
                entry_for(),
                mutating_reader,
            )
    finally:
        object.__setattr__(plan, "blocks", original_blocks)
        object.__setattr__(plan, "code_instructions", original_code)


def test_transcript_and_expected_stop_cannot_skip_a_candidate_block(
    held: HeldFinalElf,
    launcher: Path,
) -> None:
    candidate = (
        instruction(
            TARGET,
            b"\x75\x02",
            "conditional",
            stack_delta=0,
            fallthrough=TARGET + 2,
            target=TARGET + 4,
            scope="candidate",
        ),
        instruction(
            TARGET + 2,
            b"\xeb\x00",
            "jump_direct",
            stack_delta=0,
            target=TARGET + 4,
            scope="candidate",
        ),
        instruction(TARGET + 4, b"\xc3", "ret", stack_delta=8),
    )
    fd = os.open(held.snapshot_path, os.O_RDONLY)
    bounded = HeldFinalElf(
        fd,
        held.snapshot_path,
        identity(os.fstat(fd)),
        held.elf_sha256,
        manifest(held.elf_sha256, candidate_instructions=candidate),
        held.caller_call,
        held.direct_call,
    )
    try:
        plan = plan_for(bounded, launcher)
    finally:
        os.close(fd)
    try:
        reader = memory_reader({
            TARGET: b"\x75\x02",
            TARGET + 2: b"\xeb\x00",
            TARGET + 4: b"\xc3",
        })
        session = begin_trace_attestation(
            plan,
            binding_for(plan),
            entry_for(),
            reader,
        )
        attest_next_block(session, target_stop(), reader)
        middle = TraceStop(17, TARGET + 2, 0x8000, 0x9000)
        assert complete_trace_step(session, middle) is False
        with pytest.raises(AttributeError):
            object.__setattr__(session._transcript.step, "rip_after", TARGET + 4)
        with pytest.raises(AttributeError):
            object.__setattr__(session._expected_stop, "rip", TARGET + 4)

        forged_step = session._transcript.step._replace(rip_after=TARGET + 4)
        session._transcript = session._transcript._replace(step=forged_step)
        session._expected_stop = session._expected_stop._replace(rip=TARGET + 4)
        far = TraceStop(17, TARGET + 4, 0x8000, 0x9000)
        with pytest.raises(LiveParentError, match="session seal changed"):
            attest_next_block(session, far, reader)
    finally:
        plan.close()
