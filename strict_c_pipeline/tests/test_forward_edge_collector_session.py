"""Contracts for the immutable collector-session primitive snapshot."""

from __future__ import annotations

import hashlib
import json
import pickle

import pytest

from src.verification import forward_edge_disassembly as disassembly
from src.verification import forward_edge_collector_session as collector
from src.verification.forward_edge_collector_session import (
    CollectorSessionError,
    mint_collector_session_snapshot,
)
from src.verification import forward_edge_collector_trace as collector_trace
from src.verification.forward_edge_collector_trace import (
    CollectorStopState,
    CollectorTraceError,
    begin_collector_trace,
)
from src.verification import forward_edge_startup_syscall as startup_syscall
from src.verification.forward_edge_startup_syscall import (
    AUDIT_ARCH_X86_64,
    PTRACE_SYSCALL_INFO_EXIT,
    PTRACE_SYSCALL_INFO_SECCOMP,
    RETURNING_STARTUP_SYSCALLS,
    TRACE_OPTIONS,
    SeccompEntry,
    StartupSyscallError,
    StartupSyscallRule,
    SyscallExit,
    begin_startup_syscall_session,
    build_startup_syscall_policy,
)
from src.verification.forward_edge_disassembly import (
    DecodedInstruction,
    DisassemblyManifest,
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ExecutableSegment,
    FunctionEntry,
    ToolVersions,
)
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    bind_live_decoder_runtime,
    build_candidate_decoder_graph,
    build_complete_decoder_graph,
    build_live_decoder_policy,
    derive_complete_graph_root_authority_pin,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ClosureObject,
    ExecutableLoadSegment,
    ObjectClosureManifest,
)
from src.verification.forward_edge_ordered_startup import (
    make_phase1d5_safe_fixture_ordered_startup_policy,
)
from src.verification.forward_edge_runtime_block_index import (
    CoverageRuntimeDecoderBlockIndex,
    RuntimeBlockIndexError,
    RuntimeCollectorBinding,
    build_runtime_decoder_block_index,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeKernelExecPolicy,
    RuntimeObjectMap,
    validate_runtime_object_bijection,
)
from src.verification.forward_edge_zero_syscall_session import (
    ZeroSessionReplayStep,
    ZeroSyscallSessionError,
    bind_zero_syscall_session_contract,
    derive_zero_syscall_session_binding,
)
from src.verification.forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)
from src.verification import forward_edge_tool_runner as tool_runner


ORDERED = make_phase1d5_safe_fixture_ordered_startup_policy()
TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
ROOT_CALL = ObjectRelativeLocation(0, ORDERED.root_call_rip)
ROOT_TRAP = ObjectRelativeLocation(0, ORDERED.root_return_rip)
MAIN = ObjectRelativeLocation(0, ORDERED.caller_rip)
CANDIDATE = ObjectRelativeLocation(0, ORDERED.caller_rip + 0x20)
LIBC_START = ObjectRelativeLocation(1, ORDERED.libc_start_main_offset)
LIBC_CALL = ObjectRelativeLocation(1, ORDERED.main_call_offset)
LIBC_RETURN = ObjectRelativeLocation(1, ORDERED.main_return_offset)
LIBC_SYSCALL = ObjectRelativeLocation(1, ORDERED.main_return_offset + 0x10)
LIBC_SYSCALL_NEXT = ObjectRelativeLocation(1, ORDERED.main_return_offset + 0x12)
LIBC_BIAS = 0x7000_0000
VDSO = 0x7FFF_0000
ROOT_CALL_BYTES = ORDERED.root_block_bytes[
    ORDERED.root_call_rip - ORDERED.root_entry_rip:
]


def digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def exact_instruction(
    location: ObjectRelativeLocation,
    raw: bytes,
    mnemonic: str,
    operands: str,
    stack_delta: int,
    terminator: str,
    fallthrough: int | None,
    direct_target: int | None = None,
    target_scope: str = "none",
) -> ExactDecodedInstruction:
    return ExactDecodedInstruction(
        location.virtual_address,
        raw,
        mnemonic,
        operands,
        stack_delta,
        terminator,
        fallthrough,
        direct_target,
        target_scope,
        hashlib.sha256(raw).hexdigest(),
    )


def exact_span(instruction: ExactDecodedInstruction) -> ExactDecodedSpan:
    span = ExactSpan(instruction.address, instruction.end_rip)
    return ExactDecodedSpan(
        span,
        (instruction,),
        hashlib.sha256(instruction.raw_bytes).hexdigest(),
    )


def decoded_result(
    *,
    object_index: int,
    path: str,
    object_sha256: str,
    elf_type: str,
    segment: ExecutableSegment,
    instructions: tuple[ExactDecodedInstruction, ...],
) -> ImmutableObjectDecodeResult:
    canonical_instructions = tuple(
        sorted(instructions, key=lambda instruction: instruction.address)
    )
    spans = tuple(
        exact_span(instruction) for instruction in canonical_instructions
    )
    request = ImmutableObjectDecodeRequest(
        object_index,
        path,
        object_sha256,
        elf_type,
        tuple(span.span for span in spans),
    )
    manifest = ExactSpanManifest(
        ORDERED.image_sha256,
        TOOLS,
        object_sha256,
        elf_type,
        (segment,),
        spans,
    )
    return ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN,
        request,
        manifest,
    )


def closure_manifest() -> ObjectClosureManifest:
    root = ClosureObject(
        ORDERED.root_path,
        ET_EXEC,
        ORDERED.root_sha256,
        0x112000,
        None,
        (),
        (
            ExecutableLoadSegment(
                0x406000,
                0x110000,
                0x1000,
                0x110000,
                0x1000,
            ),
        ),
        "root",
    )
    libc = ClosureObject(
        ORDERED.libc_path,
        ET_DYN,
        ORDERED.libc_sha256,
        0x2C000,
        "libc.so.6",
        (),
        (
            ExecutableLoadSegment(
                0x28000,
                0x4000,
                0x28000,
                0x4000,
                0x1000,
            ),
        ),
        "interpreter",
    )
    return ObjectClosureManifest(
        image_sha256=ORDERED.image_sha256,
        resolver_policy_sha256=digest("collector-resolver"),
        loader_policy_sha256=digest("collector-loader"),
        environment_sha256=digest("collector-environment"),
        cache_sha256=hashlib.sha256(b"").hexdigest(),
        cache_disabled=True,
        preload_absent=True,
        hwcaps_variants_absent=True,
        system_directories=("/usr/lib/x86_64-linux-gnu",),
        interpreter_request="/lib64/libc.so.6",
        interpreter_index=1,
        objects=(root, libc),
        edges=(),
    )


def decoded_objects(
    *,
    libc_start_raw: bytes = b"\x90",
    libc_start_mnemonic: str = "nop",
    libc_start_operands: str = "",
) -> tuple[ImmutableObjectDecodeResult, ...]:
    root_segment = ExecutableSegment(
        0x406000,
        0x110000,
        0x1000,
        0x110000,
        "R E",
        0x1000,
    )
    libc_segment = ExecutableSegment(
        0x28000,
        0x4000,
        0x28000,
        0x4000,
        "R E",
        0x1000,
    )
    root_rows = (
        exact_instruction(
            ROOT_CALL,
            ROOT_CALL_BYTES,
            "call",
            "qword ptr [rip+0x143a23]",
            -8,
            "call_indirect",
            ROOT_TRAP.virtual_address,
            target_scope="explicit_indirect",
        ),
        exact_instruction(
            ROOT_TRAP,
            b"\xf4",
            "hlt",
            "",
            0,
            "trap",
            None,
        ),
        exact_instruction(MAIN, b"\xc3", "ret", "", 8, "ret", None),
        exact_instruction(
            CANDIDATE,
            b"\xff\xe0",
            "jmp",
            "rax",
            0,
            "jump_indirect",
            None,
            target_scope="explicit_indirect",
        ),
    )
    libc_start = disassembly._decode_exact_instruction(
        disassembly._RawInstruction(
            LIBC_START.virtual_address,
            libc_start_raw,
            libc_start_mnemonic,
            libc_start_operands,
        )
    )
    libc_start_return = ObjectRelativeLocation(
        1,
        LIBC_START.virtual_address + len(libc_start_raw),
    )
    libc_rows = (
        libc_start,
        exact_instruction(
            libc_start_return,
            b"\xc3",
            "ret",
            "",
            8,
            "ret",
            None,
        ),
        exact_instruction(
            LIBC_CALL,
            b"\xff\xd0",
            "call",
            "rax",
            -8,
            "call_indirect",
            LIBC_RETURN.virtual_address,
            target_scope="explicit_indirect",
        ),
        exact_instruction(
            LIBC_RETURN,
            b"\xc3",
            "ret",
            "",
            8,
            "ret",
            None,
        ),
        exact_instruction(
            LIBC_SYSCALL,
            b"\x0f\x05",
            "syscall",
            "",
            0,
            "syscall",
            LIBC_SYSCALL_NEXT.virtual_address,
        ),
        exact_instruction(
            LIBC_SYSCALL_NEXT,
            b"\xc3",
            "ret",
            "",
            8,
            "ret",
            None,
        ),
    )
    return (
        decoded_result(
            object_index=0,
            path=ORDERED.root_path,
            object_sha256=ORDERED.root_sha256,
            elf_type="ET_EXEC",
            segment=root_segment,
            instructions=root_rows,
        ),
        decoded_result(
            object_index=1,
            path=ORDERED.libc_path,
            object_sha256=ORDERED.libc_sha256,
            elf_type="ET_DYN",
            segment=libc_segment,
            instructions=libc_rows,
        ),
    )


def candidate_manifest() -> DisassemblyManifest:
    rows = (
        DecodedInstruction(
            ROOT_CALL.virtual_address,
            ROOT_CALL_BYTES,
            "call",
            "qword ptr [rip+0x143a23]",
            -8,
            "call_indirect",
            ROOT_TRAP.virtual_address,
            None,
            "explicit_indirect",
            hashlib.sha256(ROOT_CALL_BYTES).hexdigest(),
        ),
        DecodedInstruction(
            MAIN.virtual_address,
            b"\xc3",
            "ret",
            "",
            8,
            "ret",
            None,
            None,
            "none",
            hashlib.sha256(b"\xc3").hexdigest(),
        ),
        DecodedInstruction(
            CANDIDATE.virtual_address,
            b"\xff\xe0",
            "jmp",
            "rax",
            0,
            "jump_indirect",
            None,
            None,
            "explicit_indirect",
            hashlib.sha256(b"\xff\xe0").hexdigest(),
        ),
    )
    return DisassemblyManifest(
        image_sha256=ORDERED.image_sha256,
        tool_versions=TOOLS,
        elf_sha256=ORDERED.root_sha256,
        executable_segments=(
            ExecutableSegment(
                0x406000,
                0x110000,
                0x1000,
                0x110000,
                "R E",
                0x1000,
            ),
        ),
        function_entries=(
            FunctionEntry(
                ROOT_CALL.virtual_address,
                len(ROOT_CALL_BYTES),
                "trusted_root_call",
                "T",
                selected_root=True,
            ),
            FunctionEntry(
                MAIN.virtual_address,
                1,
                "collector_main",
                "T",
                direct_scope=True,
                indirect_allowed=True,
            ),
            FunctionEntry(
                CANDIDATE.virtual_address,
                2,
                "candidate_dispatch",
                "T",
                direct_scope=True,
            ),
        ),
        root_entry_rips=(ROOT_CALL.virtual_address,),
        indirect_entry_rips=(MAIN.virtual_address,),
        instructions=rows,
    )


def rule(
    site: ObjectRelativeLocation,
    terminator: str,
    targets: tuple[ObjectRelativeLocation, ...],
    authority_kind: str,
    label: str,
) -> IndirectSiteRule:
    source = digest(label)
    return IndirectSiteRule(
        site,
        terminator,
        targets,
        authority_kind,
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator=terminator,
            allowed_targets=targets,
            authority_kind=authority_kind,
        ),
    )


def rules() -> tuple[IndirectSiteRule, ...]:
    return tuple(sorted((
        rule(
            ROOT_CALL,
            "call_indirect",
            (LIBC_START,),
            "root_startup_singleton",
            "collector-root-rule",
        ),
        rule(
            CANDIDATE,
            "jump_indirect",
            (MAIN,),
            "independent_candidate",
            "collector-candidate-rule",
        ),
        rule(
            LIBC_CALL,
            "call_indirect",
            (MAIN,),
            "libc_main_call_singleton",
            "collector-libc-rule",
        ),
    )))


def runtime_object_seal(manifest: ObjectClosureManifest):
    held = tuple(
        RuntimeHeldObject(
            index,
            item.canonical_path,
            item.sha256,
            item.size,
            "08:01",
            900 + index,
            40 + index,
        )
        for index, item in enumerate(manifest.objects)
    )
    maps = (
        RuntimeObjectMap(
            0x406000,
            0x516000,
            "r-xp",
            0x1000,
            held[0].device,
            held[0].inode,
            held[0].canonical_path,
            50,
            held[0].device,
            held[0].inode,
            held[0].size,
            held[0].sha256,
            digest("collector-root-page"),
            digest("collector-root-page"),
        ),
        RuntimeObjectMap(
            LIBC_BIAS + 0x28000,
            LIBC_BIAS + 0x2C000,
            "r-xp",
            0x28000,
            held[1].device,
            held[1].inode,
            held[1].canonical_path,
            51,
            held[1].device,
            held[1].inode,
            held[1].size,
            held[1].sha256,
            digest("collector-libc-page"),
            digest("collector-libc-page"),
        ),
        RuntimeObjectMap(
            VDSO,
            VDSO + 0x1000,
            "r-xp",
            0,
            "00:00",
            0,
            "[vdso]",
            expected_live_sha256=digest("collector-vdso-page"),
            live_sha256=digest("collector-vdso-page"),
        ),
    )
    kernel = RuntimeKernelExecPolicy(
        0x1000,
        digest("collector-vdso-page"),
        "r-xp",
        None,
    )
    return validate_runtime_object_bijection(
        manifest,
        held,
        tuple(sorted(maps)),
        (),
        expected_closure_sha256=manifest.digest(),
        expected_kernel_policy_sha256=kernel.digest(),
        kernel_policy=kernel,
        snapshot_pid=73,
        snapshot_start_time_ticks=123_456,
        snapshot_sha256=digest("collector-runtime-snapshot"),
    )


def runtime_index(
    *,
    libc_start_raw: bytes = b"\x90",
    libc_start_mnemonic: str = "nop",
    libc_start_operands: str = "",
):
    manifest = closure_manifest()
    decoded = decoded_objects(
        libc_start_raw=libc_start_raw,
        libc_start_mnemonic=libc_start_mnemonic,
        libc_start_operands=libc_start_operands,
    )
    candidate = build_candidate_decoder_graph(candidate_manifest(), decoded[0])
    all_rules = rules()
    roots = tuple(sorted((ROOT_CALL, CANDIDATE, LIBC_CALL, LIBC_SYSCALL)))
    root_source = digest("collector-complete-root-source")
    complete = build_complete_decoder_graph(
        manifest,
        decoded,
        all_rules,
        roots,
        root_authority_source_sha256=root_source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=roots,
        ),
        candidate_graph=candidate,
    )
    policy = build_live_decoder_policy(
        manifest,
        decoded,
        all_rules,
        object_policy_sha256=digest("collector-object-policy"),
        expected_closure_sha256=manifest.digest(),
        root_startup_site=ROOT_CALL,
        libc_start_main_target=LIBC_START,
        libc_main_call_site=LIBC_CALL,
        main_target=MAIN,
        candidate_object_indexes=(0,),
        candidate_graph=candidate,
        complete_graph=complete,
    )
    seal = bind_live_decoder_runtime(policy, runtime_object_seal(manifest))
    return build_runtime_decoder_block_index(seal)


def typed_runtime_index(*, variant: str = "leave"):
    if variant == "leave":
        return runtime_index(
            libc_start_raw=b"\xc9",
            libc_start_mnemonic="leave",
        )
    if variant == "align":
        return runtime_index(
            libc_start_raw=bytes.fromhex("4883e4f0"),
            libc_start_mnemonic="and",
            libc_start_operands="rsp,0xfffffffffffffff0",
        )
    if variant == "register":
        return runtime_index(
            libc_start_raw=bytes.fromhex("4c89ec"),
            libc_start_mnemonic="mov",
            libc_start_operands="rsp,r13",
        )
    if variant == "ssp":
        return runtime_index(
            libc_start_raw=bytes.fromhex("f3480faeeb"),
            libc_start_mnemonic="incsspq",
            libc_start_operands="rbx",
        )
    raise ValueError("unsupported typed runtime-index fixture variant")


def snapshot():
    return mint_collector_session_snapshot(runtime_index(), ORDERED)


def test_snapshot_replaces_fixed_root_call_with_ordered_root_block() -> None:
    index = runtime_index()
    result = mint_collector_session_snapshot(index, ORDERED)
    root = result.block_at(ORDERED.root_entry_rip)

    assert root is not None
    assert root.start_rip == ORDERED.root_entry_rip
    assert root.end_rip == ORDERED.root_return_rip
    assert root.terminator_rip == ORDERED.root_call_rip
    assert root.rsp_transform_kind == "align_down"
    assert root.instruction_count == 12
    assert root.source_kind == "ordered_root"
    assert result.block_at(ORDERED.root_call_rip) is None
    assert result.block_at(ORDERED.root_return_rip) is not None
    assert result.block_count == index.block_count
    assert result.instruction_count == index.instruction_count
    assert result.instructions is not index.instructions
    assert result.blocks is not index.blocks
    assert all(
        type(row) is collector.CollectorInstruction
        for row in result.instructions
    )
    assert all(type(row) is collector.CollectorBlock for row in result.blocks)


def test_snapshot_binds_sources_and_keeps_every_authority_false() -> None:
    result = snapshot()

    assert result.schema_version == 1
    assert result.backend == "immutable-collector-session-snapshot-x86_64-v1"
    assert result.complete_runtime_graph_bound is True
    assert result.runtime_block_index_bound is True
    assert result.ordered_root_transform_bound is True
    assert result.primitive_hot_state_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.digest() == result.snapshot_sha256
    assert snapshot().canonical_bytes() == result.canonical_bytes()


def test_fixed_snapshot_retains_exact_legacy_v1_bytes() -> None:
    result = snapshot()

    assert all(len(row) == 3 for row in result.instructions)
    assert all(len(block) == 18 for block in result.blocks)
    assert result.snapshot_sha256 == (
        "22d9ef22a21e21bfe48263ad5a514b84a02b6a0eb48f3ae5355cf31dd7aadc01"
    )
    assert len(result.canonical_bytes()) == 1223
    assert hashlib.sha256(result.canonical_bytes()).hexdigest() == (
        "188091fb07586fb6b3cb75226b094a1c26f7ab53c2b87ed8e78d3fbabd88bf3e"
    )


def test_typed_complete_runtime_index_mints_exact_effect_program() -> None:
    index = typed_runtime_index()
    result = mint_collector_session_snapshot(index, ORDERED)

    assert index.complete_runtime_graph_bound is True
    assert index.typed_stack_effects_bound is True
    assert index.ordered_stack_effect_program_bound is True
    assert result.schema_version == collector.TYPED_SCHEMA_VERSION
    assert result.backend == collector.TYPED_BACKEND
    assert result.runtime_index_sha256 == index.index_sha256
    payload = json.loads(result.canonical_bytes())
    assert payload["typed_stack_effects_bound"] is True
    assert payload["ordered_stack_effect_program_bound"] is True
    assert payload["stack_effect_table_sha256"] == index.stack_effect_table_sha256
    assert payload["stack_effect_count"] == index.instruction_count
    assert len(result.stack_effects) == index.instruction_count
    assert all(
        type(row) is collector.TypedCollectorInstruction
        for row in result.instructions
    )
    assert all(
        row.stack_effect_index == ordinal
        for ordinal, row in enumerate(result.instructions)
    )
    assert all(
        type(block) is collector.TypedCollectorBlock
        for block in result.blocks
    )

    dynamic_rip = LIBC_BIAS + LIBC_START.virtual_address
    dynamic_block = result.block_at(dynamic_rip)
    assert dynamic_block is not None
    assert dynamic_block.rsp_transform_kind == "ordered_typed"
    assert dynamic_block.stack_effect_count == dynamic_block.instruction_count
    indexed_dynamic_block = index.block_at(dynamic_rip)
    assert indexed_dynamic_block is not None
    assert dynamic_block.stack_effect_program_sha256 == (
        indexed_dynamic_block.stack_effect_program_sha256
    )
    program = result.stack_effect_program_for(dynamic_block)
    assert program is not None
    assert result.stack_effect_program_for(dynamic_block) is program
    assert len(program) == dynamic_block.instruction_count
    dynamic_effect = next(
        effect for effect in program if effect.runtime_address == dynamic_rip
    )
    assert dynamic_effect.rsp_transform_type == "dynamic_rsp"
    assert dynamic_effect.rsp_transform_kind == "register_add"
    assert dynamic_effect.rsp_source_register == "rbp"
    assert dynamic_effect.rsp_displacement == 8
    assert result.stack_effect_at(dynamic_rip) is dynamic_effect
    root = result.block_at(ORDERED.root_entry_rip)
    assert root is not None
    assert result.stack_effect_program_for(root) is None
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False

    with pytest.raises(
        CollectorSessionError,
        match="needs instruction-local inputs",
    ):
        result.rsp_after(dynamic_block, 0x8000)
    with pytest.raises(
        CollectorTraceError,
        match="requires a typed trace contract",
    ):
        begin_collector_trace(
            result,
            CollectorStopState(
                result.snapshot_pid,
                root.start_rip,
                0x8000,
                0x9000,
            ),
        )


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        (
            "align",
            {
                "rsp_transform_type": "rsp",
                "rsp_transform_kind": "align_down",
                "rsp_source_register": None,
                "ssp_transform_kind": None,
            },
        ),
        (
            "register",
            {
                "rsp_transform_type": "register_rsp",
                "rsp_transform_kind": "register_restore",
                "rsp_source_register": "r13",
                "ssp_transform_kind": None,
            },
        ),
        (
            "ssp",
            {
                "rsp_transform_type": None,
                "rsp_transform_kind": None,
                "rsp_source_register": None,
                "ssp_transform_kind": "increment_register",
            },
        ),
    ],
)
def test_typed_snapshot_copies_each_transform_vocabulary(
    variant: str,
    expected: dict[str, str | None],
) -> None:
    result = mint_collector_session_snapshot(
        typed_runtime_index(variant=variant),
        ORDERED,
    )
    rip = LIBC_BIAS + LIBC_START.virtual_address
    effect = result.stack_effect_at(rip)

    assert effect is not None
    assert {
        key: getattr(effect, key)
        for key in expected
    } == expected
    if variant == "ssp":
        assert effect.ssp_register == "rbx"


def test_collector_rejects_coverage_runtime_index_exact_type() -> None:
    coverage_index = object.__new__(CoverageRuntimeDecoderBlockIndex)

    with pytest.raises(TypeError, match="exact runtime block index"):
        mint_collector_session_snapshot(coverage_index, ORDERED)


def test_collector_rejects_coverage_index_with_fake_completeness() -> None:
    coverage_index = object.__new__(CoverageRuntimeDecoderBlockIndex)
    object.__setattr__(coverage_index, "complete_runtime_graph_bound", True)

    with pytest.raises(TypeError, match="exact runtime block index"):
        mint_collector_session_snapshot(coverage_index, ORDERED)


def test_typed_collector_rejects_dynamic_effect_mutation() -> None:
    index = typed_runtime_index()
    dynamic_effect = next(
        effect for effect in index.stack_effects if effect.rsp_transform is not None
    )
    object.__setattr__(dynamic_effect, "rsp_transform", None)

    with pytest.raises(CollectorSessionError, match="stale"):
        mint_collector_session_snapshot(index, ORDERED)


def test_typed_collector_rejects_complete_graph_flag_mutation() -> None:
    index = typed_runtime_index()
    object.__setattr__(index, "complete_runtime_graph_bound", False)

    with pytest.raises(CollectorSessionError, match="stale"):
        mint_collector_session_snapshot(index, ORDERED)


def test_typed_collector_rejects_cross_bound_decoder_seal() -> None:
    index = typed_runtime_index()
    foreign = typed_runtime_index(variant="align")
    assert foreign.runtime_graph_sha256 != index.runtime_graph_sha256
    object.__setattr__(index, "_source_seal", foreign._source_seal)

    with pytest.raises(CollectorSessionError, match="stale"):
        mint_collector_session_snapshot(index, ORDERED)


def test_ordered_root_byte_attestation_uses_session_owned_exact_bytes() -> None:
    result = snapshot()
    root = result.block_at(ORDERED.root_entry_rip)
    assert root is not None

    assert result.attests_live_bytes(root, ORDERED.root_block_bytes) is True
    changed = bytearray(ORDERED.root_block_bytes)
    changed[0] ^= 1
    assert result.attests_live_bytes(root, bytes(changed)) is False
    assert result.attests_live_bytes(root, bytearray(ORDERED.root_block_bytes)) is False
    assert result.attests_live_bytes(
        root._replace(instruction_count=11),
        ORDERED.root_block_bytes,
    ) is False


@pytest.mark.parametrize("residue", range(16))
def test_ordered_root_rsp_transform_covers_every_alignment_residue(
    residue: int,
) -> None:
    result = snapshot()
    root = result.block_at(ORDERED.root_entry_rip)
    assert root is not None
    rsp = 0x8000 + residue
    assert result.rsp_after(root, rsp) == ((rsp + 8) & ~0xF) - 24


@pytest.mark.parametrize("rsp", ((1 << 64) - 1, 1, 16, True, 0))
def test_ordered_root_rsp_transform_rejects_invalid_boundaries(rsp) -> None:
    result = snapshot()
    root = result.block_at(ORDERED.root_entry_rip)
    assert root is not None
    with pytest.raises(CollectorSessionError, match="RSP"):
        result.rsp_after(root, rsp)


def test_fixed_block_uses_indexed_bytes_and_signed_rsp_delta() -> None:
    result = snapshot()
    main = result.block_at(ORDERED.caller_rip)
    assert main is not None

    assert main.source_kind == "runtime_index"
    assert main.rsp_transform_kind == "fixed"
    assert result.attests_live_bytes(main, b"\xc3") is True
    assert result.attests_live_bytes(main, b"\x90") is False
    assert result.rsp_after(main, 0x8000) == 0x8008


def test_hot_path_rejects_snapshot_or_source_container_replacement() -> None:
    result = snapshot()
    object.__setattr__(result, "_blocks", tuple())
    with pytest.raises(CollectorSessionError, match="hot-state seal"):
        result.block_at(ORDERED.root_entry_rip)

    result = snapshot()
    object.__setattr__(result, "ordered_root_transform_bound", 1)
    with pytest.raises(CollectorSessionError, match="hot-state seal"):
        result.block_at(ORDERED.root_entry_rip)

    result = snapshot()
    object.__setattr__(result._runtime_index, "blocks", tuple())
    with pytest.raises(CollectorSessionError, match="hot-state seal"):
        result.block_at(ORDERED.root_entry_rip)


def test_builder_rejects_runtime_anchor_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = runtime_index()
    original = index.collector_snapshot_inputs()

    def changed(_self, _deadline=None):
        return RuntimeCollectorBinding(
            *original._replace(root_startup_rip=original.root_startup_rip + 1)
        )

    monkeypatch.setattr(type(index), "collector_snapshot_inputs", changed)
    with pytest.raises(CollectorSessionError, match="ordered anchors"):
        mint_collector_session_snapshot(index, ORDERED)


def test_runtime_binding_capture_rejects_mid_copy_source_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = runtime_index()
    seal_type = type(index._source_seal)
    original = seal_type.absolute
    calls = 0

    def mutating_absolute(self, location):
        nonlocal calls
        calls += 1
        result = original(self, location)
        if calls == 1:
            object.__setattr__(index, "block_count", index.block_count + 1)
        return result

    monkeypatch.setattr(seal_type, "absolute", mutating_absolute)
    with pytest.raises(RuntimeBlockIndexError, match="changed while captured"):
        index.collector_snapshot_inputs()


def test_mint_revalidates_large_source_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = runtime_index()
    original = type(index).collector_snapshot_inputs
    calls = 0

    def counted(self, deadline=None):
        nonlocal calls
        calls += 1
        return original(self, deadline)

    monkeypatch.setattr(type(index), "collector_snapshot_inputs", counted)
    result = mint_collector_session_snapshot(index, ORDERED)

    assert calls == 1
    assert result.snapshot_sha256


def test_deadline_and_serialization_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def advancing_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 2.0

    monkeypatch.setattr(collector.time, "monotonic", advancing_monotonic)
    with pytest.raises(CollectorSessionError, match="deadline expired"):
        mint_collector_session_snapshot(runtime_index(), ORDERED, 1.0)

    result = snapshot()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def _word_reader(values: dict[int, int]):
    def read_word(address: int) -> int:
        return values[address]

    return read_word


def _initial_trace():
    sealed = snapshot()
    initial = CollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0xA000,
    )
    return sealed, begin_collector_trace(sealed, initial)


def _advance_trace_to_terminal(sealed, trace) -> CollectorStopState:
    root_ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    after_call = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        root_ticket.expected_rsp,
        root_ticket.expected_ssp,
    )
    call_words = {
        after_call.rsp: ORDERED.root_return_rip,
        after_call.ssp: ORDERED.root_return_rip,
    }
    trace.complete_stop(root_ticket, after_call, _word_reader(call_words))
    ret_ticket = trace.prepare_resume(b"\x90\xc3", _word_reader(call_words))
    after_ret = CollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_return_rip,
        ret_ticket.expected_rsp,
        ret_ticket.expected_ssp,
    )
    trace.complete_stop(ret_ticket, after_ret, lambda _address: 1)
    return after_ret


def _zero_session_evidence():
    sealed = snapshot()
    initial = CollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0xA000,
    )
    session_binding = derive_zero_syscall_session_binding(
        sealed,
        initial,
        session_nonce="12" * 16,
        parent_pid=1,
        parent_start_time_ticks=91_337,
        plan_sha256=digest("zero-session-plan"),
        pre_root_policy_sha256=digest("zero-session-pre-root-policy"),
        pre_root_policy_match_sha256=digest("zero-session-policy-match"),
        calibration_zero_observation_sha256=digest(
            "zero-session-calibration-observation"
        ),
        protected_start_rip=ORDERED.root_return_rip,
    )
    trace = begin_collector_trace(
        sealed,
        initial,
        session_binding_sha256=session_binding,
    )
    root_ticket = trace.prepare_resume(
        ORDERED.root_block_bytes,
        lambda _address: 1,
    )
    after_call = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        root_ticket.expected_rsp,
        root_ticket.expected_ssp,
    )
    call_words = {
        after_call.rsp: ORDERED.root_return_rip,
        after_call.ssp: ORDERED.root_return_rip,
    }
    first = trace.complete_stop(
        root_ticket,
        after_call,
        _word_reader(call_words),
    )
    ret_ticket = trace.prepare_resume(
        b"\x90\xc3",
        _word_reader(call_words),
    )
    after_ret = CollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_return_rip,
        ret_ticket.expected_rsp,
        ret_ticket.expected_ssp,
    )
    second = trace.complete_stop(ret_ticket, after_ret, lambda _address: 1)
    steps = (
        ZeroSessionReplayStep(
            ORDERED.root_block_bytes,
            tuple(call_words.items()),
            "singleblock",
            5,
            2,
        ),
        ZeroSessionReplayStep(
            b"\x90\xc3",
            tuple(call_words.items()),
            "singleblock",
            5,
            2,
        ),
    )
    return sealed, (first, second), steps


def _bind_zero_session(
    *,
    sealed=None,
    transitions=None,
    steps=None,
    **changes,
):
    default_sealed, default_transitions, default_steps = _zero_session_evidence()
    values = {
        "session_nonce": "12" * 16,
        "parent_pid": 1,
        "parent_start_time_ticks": 91_337,
        "plan_sha256": digest("zero-session-plan"),
        "pre_root_policy_sha256": digest("zero-session-pre-root-policy"),
        "pre_root_policy_match_sha256": digest("zero-session-policy-match"),
        "calibration_zero_observation_sha256": digest(
            "zero-session-calibration-observation"
        ),
        "protected_start_rip": ORDERED.root_return_rip,
    }
    values.update(changes)
    return bind_zero_syscall_session_contract(
        default_sealed if sealed is None else sealed,
        default_transitions if transitions is None else transitions,
        default_steps if steps is None else steps,
        **values,
    )


def test_zero_session_contract_replays_every_ticket_and_keeps_live_claim_false() -> None:
    result = _bind_zero_session()

    assert result.schema_version == 1
    assert result.backend.endswith("zero-syscall-session-contract-x86_64-v1")
    assert result.transition_count == 2
    assert result.seccomp_entry_count == 0
    assert result.ptrace_options == 0x1000FF
    assert result.trace_tag == 0x0D8E
    assert result.all_wait_stops_classified is True
    assert result.uninterrupted_ticket_chain_bound is True
    assert result.resume_stop_contract_bound is True
    assert result.zero_syscall_session_contract_bound is True
    assert result.root_to_protected_gap_free_ticket_history is True
    assert result.root_to_protected_zero_syscall_phase_bound is False
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.digest() == result.contract_sha256
    assert _bind_zero_session().canonical_bytes() == result.canonical_bytes()


def test_current_run_pre_root_match_promotes_only_the_zero_phase_flag() -> None:
    result = _bind_zero_session(current_run_pre_root_policy_match_bound=True)

    assert result.root_to_protected_zero_syscall_phase_bound is True
    assert result.root_to_protected_gap_free_ticket_history is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.canonical_payload()["flags"][
        "root_to_protected_zero_syscall_phase_bound"
    ] is True
    assert result.contract_sha256 != _bind_zero_session().contract_sha256

    with pytest.raises(ZeroSyscallSessionError, match="match flag"):
        _bind_zero_session(current_run_pre_root_policy_match_bound=1)


def test_zero_session_identity_changes_d8a_seed_and_first_ticket() -> None:
    sealed = snapshot()
    initial = CollectorStopState(
        sealed.snapshot_pid,
        ORDERED.root_entry_rip,
        0x9007,
        0xA000,
    )
    common = {
        "parent_pid": 1,
        "parent_start_time_ticks": 91_337,
        "plan_sha256": digest("zero-session-plan"),
        "pre_root_policy_sha256": digest("zero-session-pre-root-policy"),
        "pre_root_policy_match_sha256": digest("zero-session-policy-match"),
        "calibration_zero_observation_sha256": digest(
            "zero-session-calibration-observation"
        ),
        "protected_start_rip": ORDERED.root_return_rip,
    }
    first_binding = derive_zero_syscall_session_binding(
        sealed,
        initial,
        session_nonce="12" * 16,
        **common,
    )
    second_binding = derive_zero_syscall_session_binding(
        sealed,
        initial,
        session_nonce="34" * 16,
        **common,
    )
    first_trace = begin_collector_trace(
        sealed,
        initial,
        session_binding_sha256=first_binding,
    )
    second_trace = begin_collector_trace(
        sealed,
        initial,
        session_binding_sha256=second_binding,
    )
    first_ticket = first_trace.prepare_resume(
        ORDERED.root_block_bytes,
        lambda _address: 1,
    )
    second_ticket = second_trace.prepare_resume(
        ORDERED.root_block_bytes,
        lambda _address: 1,
    )

    assert first_binding != second_binding
    assert first_trace.transcript_sha256 != second_trace.transcript_sha256
    assert first_ticket.ticket_sha256 != second_ticket.ticket_sha256
    with pytest.raises(CollectorTraceError, match="stale or foreign"):
        second_trace.complete_stop(
            first_ticket,
            CollectorStopState(
                sealed.snapshot_pid,
                LIBC_BIAS + LIBC_START.virtual_address,
                second_ticket.expected_rsp,
                second_ticket.expected_ssp,
            ),
            lambda _address: ORDERED.root_return_rip,
        )


def test_bound_d8a_rejects_session_identity_mutation_after_multiple_stops() -> None:
    sealed, transitions, _steps = _zero_session_evidence()
    initial = transitions[0].before
    binding = derive_zero_syscall_session_binding(
        sealed,
        initial,
        session_nonce="12" * 16,
        parent_pid=1,
        parent_start_time_ticks=91_337,
        plan_sha256=digest("zero-session-plan"),
        pre_root_policy_sha256=digest("zero-session-pre-root-policy"),
        pre_root_policy_match_sha256=digest("zero-session-policy-match"),
        calibration_zero_observation_sha256=digest(
            "zero-session-calibration-observation"
        ),
        protected_start_rip=ORDERED.root_return_rip,
    )
    trace = begin_collector_trace(
        sealed,
        initial,
        session_binding_sha256=binding,
    )
    call_words = {
        transitions[0].after.rsp: ORDERED.root_return_rip,
        transitions[0].after.ssp: ORDERED.root_return_rip,
    }
    first = trace.prepare_resume(
        ORDERED.root_block_bytes,
        lambda _address: 1,
    )
    trace.complete_stop(first, transitions[0].after, _word_reader(call_words))
    second = trace.prepare_resume(b"\x90\xc3", _word_reader(call_words))
    trace.complete_stop(second, transitions[1].after, lambda _address: 1)
    object.__setattr__(trace, "session_binding_sha256", digest("mutated"))

    with pytest.raises(CollectorTraceError, match="state seal changed"):
        trace.transitions()


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("stop_kind", "seccomp"),
        ("stop_kind", "signal"),
        ("stop_signal", 11),
        ("siginfo_code", 4),
    ),
)
def test_zero_session_rejects_any_non_singleblock_stop(field, value) -> None:
    _sealed, transitions, steps = _zero_session_evidence()
    changed = tuple(
        ZeroSessionReplayStep(
            step.live_bytes,
            step.word_reads,
            value if field == "stop_kind" else step.stop_kind,
            value if field == "stop_signal" else step.stop_signal,
            value if field == "siginfo_code" else step.siginfo_code,
        )
        if index == 0
        else step
        for index, step in enumerate(steps)
    )
    with pytest.raises(ZeroSyscallSessionError, match="non-singleblock"):
        _bind_zero_session(transitions=transitions, steps=changed)


def test_zero_session_rejects_missing_reordered_or_changed_ticket_evidence() -> None:
    _sealed, transitions, steps = _zero_session_evidence()
    with pytest.raises(ZeroSyscallSessionError, match="malformed"):
        _bind_zero_session(transitions=transitions, steps=steps[:-1])
    with pytest.raises(ZeroSyscallSessionError, match="anchors"):
        _bind_zero_session(transitions=transitions[::-1], steps=steps[::-1])
    changed = transitions[0]._replace(ticket_sha256=digest("foreign-ticket"))
    with pytest.raises(ZeroSyscallSessionError, match="ticket differs"):
        _bind_zero_session(transitions=(changed, transitions[1]), steps=steps)


def test_zero_session_rejects_foreign_identity_and_protected_anchor() -> None:
    sealed, transitions, steps = _zero_session_evidence()
    with pytest.raises(ZeroSyscallSessionError, match="ticket differs"):
        _bind_zero_session(
            sealed=sealed,
            transitions=transitions,
            steps=steps,
            session_nonce="34" * 16,
        )
    with pytest.raises(ZeroSyscallSessionError, match="anchors"):
        _bind_zero_session(
            sealed=sealed,
            transitions=transitions,
            steps=steps,
            parent_pid=sealed.snapshot_pid,
        )
    with pytest.raises(ZeroSyscallSessionError, match="anchors"):
        _bind_zero_session(
            sealed=sealed,
            transitions=transitions,
            steps=steps,
            protected_start_rip=ORDERED.root_return_rip + 1,
        )


def test_zero_session_contract_rejects_mutation_and_serialization() -> None:
    result = _bind_zero_session()
    object.__setattr__(result, "seccomp_entry_count", 1)
    with pytest.raises(ZeroSyscallSessionError, match="fixed contract"):
        result.canonical_payload()

    result = _bind_zero_session()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(result)


def test_trace_contract_models_call_ret_and_terminal_without_live_authority() -> None:
    sealed, trace = _initial_trace()
    root = sealed.block_at(ORDERED.root_entry_rip)
    assert root is not None
    root_ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    root_rsp_after = ((trace.initial_stop.rsp + 8) & ~0xF) - 24
    libc_start_rip = LIBC_BIAS + LIBC_START.virtual_address
    root_return_rip = ORDERED.root_return_rip
    after_call = CollectorStopState(
        sealed.snapshot_pid,
        libc_start_rip,
        root_rsp_after,
        trace.initial_stop.ssp - 8,
    )
    call_words = {
        after_call.rsp: root_return_rip,
        after_call.ssp: root_return_rip,
    }
    first = trace.complete_stop(root_ticket, after_call, _word_reader(call_words))

    libc = sealed.block_at(libc_start_rip)
    assert libc is not None
    assert libc.terminator == "ret"
    ret_ticket = trace.prepare_resume(b"\x90\xc3", _word_reader(call_words))
    after_ret = CollectorStopState(
        sealed.snapshot_pid,
        root_return_rip,
        after_call.rsp + 8,
        after_call.ssp + 8,
    )
    second = trace.complete_stop(ret_ticket, after_ret, lambda _address: 1)
    result = trace.finish_terminal(b"\xf4")

    assert first.terminator == "call_indirect"
    assert second.terminator == "ret"
    assert trace.transitions() == (first, second)
    assert result.transition_count == 2
    assert result.final_stop == after_ret
    assert result.resume_stop_contract_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.transcript_sha256 == trace.transcript_sha256
    assert result.backend == "host-collector-transition-contract-x86_64-v1"


@pytest.mark.parametrize(
    ("tid_delta", "rip_delta"),
    ((1, 0), (0, 1)),
)
def test_trace_begin_requires_snapshot_pid_and_ordered_root(
    tid_delta: int,
    rip_delta: int,
) -> None:
    sealed = snapshot()
    with pytest.raises(CollectorTraceError, match="initial stop"):
        begin_collector_trace(
            sealed,
            CollectorStopState(
                sealed.snapshot_pid + tid_delta,
                ORDERED.root_entry_rip + rip_delta,
                0x9000,
                0xA000,
            ),
        )


def test_trace_begin_rejects_polymorphic_inputs() -> None:
    sealed = snapshot()
    with pytest.raises(TypeError, match="exact collector snapshot"):
        begin_collector_trace(object(), CollectorStopState(1, 2, 3, 4))
    with pytest.raises(CollectorTraceError, match="wrong exact type"):
        begin_collector_trace(
            sealed,
            (sealed.snapshot_pid, ORDERED.root_entry_rip, 0x9000, 0xA000),
        )


def test_prepare_rejects_changed_bytes_terminal_resume_and_duplicate_ticket() -> None:
    sealed, trace = _initial_trace()
    changed = bytearray(ORDERED.root_block_bytes)
    changed[-1] ^= 1
    with pytest.raises(CollectorTraceError, match="live block bytes"):
        trace.prepare_resume(bytes(changed), lambda _address: 1)

    ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    with pytest.raises(CollectorTraceError, match="already pending"):
        trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)

    sealed, trace = _initial_trace()
    _advance_trace_to_terminal(sealed, trace)
    with pytest.raises(CollectorTraceError, match="terminal trap"):
        trace.prepare_resume(b"\xf4", lambda _address: 1)
    assert ticket.ticket_sha256


@pytest.mark.parametrize(
    ("rip_delta", "rsp_delta", "ssp_delta"),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
)
def test_call_stop_rejects_wrong_successor_or_stack_transition(
    rip_delta: int,
    rsp_delta: int,
    ssp_delta: int,
) -> None:
    sealed, trace = _initial_trace()
    ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    after = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address + rip_delta,
        ticket.expected_rsp + rsp_delta,
        ticket.expected_ssp + ssp_delta,
    )
    with pytest.raises(CollectorTraceError, match="post-stop transition"):
        trace.complete_stop(ticket, after, lambda _address: ORDERED.root_return_rip)


@pytest.mark.parametrize(
    "words",
    (
        lambda after: {after.rsp: ORDERED.root_return_rip + 1,
                       after.ssp: ORDERED.root_return_rip},
        lambda after: {after.rsp: ORDERED.root_return_rip,
                       after.ssp: ORDERED.root_return_rip + 1},
    ),
)
def test_call_stop_rejects_changed_ordinary_or_shadow_return_slot(words) -> None:
    sealed, trace = _initial_trace()
    ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    after = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
    )
    with pytest.raises(CollectorTraceError, match="CALL return slots"):
        trace.complete_stop(ticket, after, _word_reader(words(after)))


def test_ret_prepare_requires_matching_sealed_return_target() -> None:
    sealed, trace = _initial_trace()
    ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    after = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
    )
    good = {after.rsp: ORDERED.root_return_rip, after.ssp: ORDERED.root_return_rip}
    trace.complete_stop(ticket, after, _word_reader(good))

    with pytest.raises(CollectorTraceError, match="ordinary and shadow"):
        trace.prepare_resume(
            b"\x90\xc3",
            _word_reader({after.rsp: ORDERED.root_return_rip,
                          after.ssp: ORDERED.root_return_rip + 1}),
        )
    with pytest.raises(CollectorTraceError, match="sealed block"):
        trace.prepare_resume(
            b"\x90\xc3",
            _word_reader({after.rsp: 0xDEAD, after.ssp: 0xDEAD}),
        )


def test_ticket_is_one_shot_session_bound_and_tamper_evident() -> None:
    sealed, first_trace = _initial_trace()
    _other_sealed, second_trace = _initial_trace()
    ticket = first_trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    after = CollectorStopState(
        sealed.snapshot_pid,
        LIBC_BIAS + LIBC_START.virtual_address,
        ticket.expected_rsp,
        ticket.expected_ssp,
    )
    words = _word_reader({
        after.rsp: ORDERED.root_return_rip,
        after.ssp: ORDERED.root_return_rip,
    })
    with pytest.raises(CollectorTraceError, match="stale or foreign"):
        second_trace.complete_stop(ticket, after, words)
    object.__setattr__(ticket, "expected_rsp", ticket.expected_rsp + 1)
    with pytest.raises(CollectorTraceError, match="transition differs"):
        first_trace.complete_stop(ticket, after, words)


def test_terminal_finish_rejects_changed_bytes_pending_resume_and_nonterminal() -> None:
    sealed, trace = _initial_trace()
    with pytest.raises(CollectorTraceError, match="not one sealed trap"):
        trace.finish_terminal(ORDERED.root_block_bytes)
    ticket = trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)
    with pytest.raises(CollectorTraceError, match="pending resume"):
        trace.finish_terminal(b"\xf4")

    sealed, trace = _initial_trace()
    _advance_trace_to_terminal(sealed, trace)
    with pytest.raises(CollectorTraceError, match="not one sealed trap"):
        trace.finish_terminal(b"\xf5")


def test_trace_state_cap_source_mutation_and_serialization_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sealed, trace = _initial_trace()
    object.__setattr__(trace, "gap_free_history", True)
    with pytest.raises(CollectorTraceError, match="state seal"):
        trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)

    _sealed, trace = _initial_trace()
    monkeypatch.setattr(collector_trace, "_MAX_TRANSITIONS", 0)
    with pytest.raises(CollectorTraceError, match="capacity"):
        trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)

    _sealed, trace = _initial_trace()
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(trace)


def test_trace_seed_and_explicit_history_audit_reject_chain_mutation() -> None:
    _sealed, trace = _initial_trace()
    object.__setattr__(trace, "transcript_sha256", "0" * 64)
    with pytest.raises(CollectorTraceError, match="state seal"):
        trace.prepare_resume(ORDERED.root_block_bytes, lambda _address: 1)

    sealed, trace = _initial_trace()
    _advance_trace_to_terminal(sealed, trace)
    assert trace._node is not None
    assert trace._node.previous is not None
    corrupted = trace._node.previous.transition._replace(terminator="jump_direct")
    object.__setattr__(trace._node.previous, "transition", corrupted)
    with pytest.raises(CollectorTraceError, match="transcript link"):
        trace.transitions()


def _startup_policy(*, expected_errno: int | None = None):
    sealed = snapshot()
    site = LIBC_BIAS + LIBC_SYSCALL.virtual_address
    rules = tuple(
        StartupSyscallRule(site, 9 + index % 2, expected_errno)
        for index in range(RETURNING_STARTUP_SYSCALLS)
    )
    return sealed, build_startup_syscall_policy(
        sealed,
        protected_start_rip=MAIN.virtual_address,
        trace_tag=0xD8E,
        rules=rules,
    )


def _seccomp_entry(policy, ordinal: int, *, tid: int = 73) -> SeccompEntry:
    return SeccompEntry(
        tid,
        PTRACE_SYSCALL_INFO_SECCOMP,
        AUDIT_ARCH_X86_64,
        policy.syscall_ips[ordinal],
        0x8000,
        policy.rules[ordinal].syscall_number,
        (1, 2, 3, 4, 5, 6),
        policy.trace_tag,
    )


def _syscall_exit(
    entry: SeccompEntry,
    *,
    return_value: int = 0,
    is_error: bool = False,
) -> SyscallExit:
    return SyscallExit(
        entry.tid,
        PTRACE_SYSCALL_INFO_EXIT,
        entry.arch,
        entry.instruction_pointer,
        entry.stack_pointer,
        return_value,
        is_error,
    )


def _complete_startup(policy):
    session = begin_startup_syscall_session(policy, tid=73)
    for ordinal in range(RETURNING_STARTUP_SYSCALLS):
        entry = _seccomp_entry(policy, ordinal)
        session.observe_seccomp_entry(entry)
        session.observe_syscall_exit(_syscall_exit(entry))
    return session


def test_startup_syscall_policy_binds_102_phase_site_rules() -> None:
    sealed, policy = _startup_policy()

    assert policy.collector_snapshot_sha256 == sealed.snapshot_sha256
    assert policy.schema_version == 1
    assert policy.backend == "phase-site-startup-syscall-contract-x86_64-v1"
    assert policy.trace_options == TRACE_OPTIONS == 0x1000FF
    assert policy.returning_syscall_count == 102
    assert len(policy.rules) == len(policy.syscall_ips) == 102
    assert set(policy.syscall_ips) == {
        LIBC_BIAS + LIBC_SYSCALL_NEXT.virtual_address
    }
    assert policy.phase_site_sequence_specified is True
    assert policy.protected_no_syscall_window_specified is True
    assert policy.live_collector_provenance_bound is False
    assert policy.gap_free_history is False
    assert policy.confinement_complete is False
    assert policy.non_authoritative is True
    assert policy.verifier_authority is False
    assert policy.rollout_authority is False
    assert policy.canonical_bytes() == _startup_policy()[1].canonical_bytes()


def test_startup_syscall_fsm_pairs_every_entry_exit_then_protects() -> None:
    _sealed, policy = _startup_policy()
    session = _complete_startup(policy)
    protected = CollectorStopState(73, MAIN.virtual_address, 0x8000, 0x9000)
    final = CollectorStopState(73, CANDIDATE.virtual_address, 0x8000, 0x9000)

    assert session.ordinal == 102
    session.enter_protected_window(protected)
    result = session.finish(final)

    assert result.policy_sha256 == policy.policy_sha256
    assert result.returning_syscall_count == 102
    assert result.protected_start == protected
    assert result.final_stop == final
    assert result.phase_site_sequence_contract_bound is True
    assert result.startup_syscall_sequence_live_observed is False
    assert result.protected_no_syscall_window_contract_bound is True
    assert result.protected_no_syscall_window_live_observed is False
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("tid", 74),
        ("op", PTRACE_SYSCALL_INFO_EXIT),
        ("arch", 0),
        ("instruction_pointer", 0xDEAD),
        ("syscall_number", 60),
        ("ret_data", 0xBAD),
    ),
)
def test_startup_syscall_fsm_rejects_wrong_entry_metadata(
    field: str,
    value: int,
) -> None:
    _sealed, policy = _startup_policy()
    session = begin_startup_syscall_session(policy, tid=73)
    entry = _seccomp_entry(policy, 0)._replace(**{field: value})

    with pytest.raises(StartupSyscallError, match="phase/site rule"):
        session.observe_seccomp_entry(entry)
    assert session.phase == "rejected"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("tid", 74),
        ("op", PTRACE_SYSCALL_INFO_SECCOMP),
        ("arch", 0),
        ("instruction_pointer", 0xDEAD),
        ("stack_pointer", 0xDEAD),
        ("is_error", True),
    ),
)
def test_startup_syscall_fsm_rejects_unpaired_exit_metadata(
    field: str,
    value: int | bool,
) -> None:
    _sealed, policy = _startup_policy()
    session = begin_startup_syscall_session(policy, tid=73)
    entry = _seccomp_entry(policy, 0)
    session.observe_seccomp_entry(entry)
    exit_stop = _syscall_exit(entry)._replace(**{field: value})

    with pytest.raises(StartupSyscallError, match="differs"):
        session.observe_syscall_exit(exit_stop)
    assert session.phase == "rejected"


def test_startup_syscall_fsm_binds_expected_errno() -> None:
    _sealed, policy = _startup_policy(expected_errno=38)
    session = begin_startup_syscall_session(policy, tid=73)
    entry = _seccomp_entry(policy, 0)
    session.observe_seccomp_entry(entry)
    session.observe_syscall_exit(
        _syscall_exit(entry, return_value=-38, is_error=True)
    )
    assert session.ordinal == 1


def test_startup_syscall_fsm_rejects_early_or_nonquiet_protected_window() -> None:
    _sealed, policy = _startup_policy()
    session = begin_startup_syscall_session(policy, tid=73)
    protected = CollectorStopState(73, MAIN.virtual_address, 0x8000, 0x9000)
    with pytest.raises(StartupSyscallError, match="before the exact"):
        session.enter_protected_window(protected)

    session = _complete_startup(policy)
    session.enter_protected_window(protected)
    with pytest.raises(StartupSyscallError, match="outside the startup"):
        session.observe_seccomp_entry(_seccomp_entry(policy, 0))
    assert session.phase == "rejected"


def test_startup_syscall_policy_and_session_tampering_fail_closed() -> None:
    sealed, policy = _startup_policy()
    site = LIBC_BIAS + LIBC_SYSCALL.virtual_address
    with pytest.raises(StartupSyscallError, match="exactly 102"):
        build_startup_syscall_policy(
            sealed,
            protected_start_rip=MAIN.virtual_address,
            trace_tag=0xD8E,
            rules=tuple(
                StartupSyscallRule(site, 9)
                for _ in range(RETURNING_STARTUP_SYSCALLS - 1)
            ),
        )
    with pytest.raises(StartupSyscallError, match="does not name a syscall"):
        build_startup_syscall_policy(
            sealed,
            protected_start_rip=MAIN.virtual_address,
            trace_tag=0xD8E,
            rules=tuple(
                StartupSyscallRule(MAIN.virtual_address, 9)
                for _ in range(RETURNING_STARTUP_SYSCALLS)
            ),
        )

    object.__setattr__(policy, "trace_options", 0)
    with pytest.raises(StartupSyscallError, match="policy state seal"):
        begin_startup_syscall_session(policy, tid=73)

    _sealed, policy = _startup_policy()
    session = begin_startup_syscall_session(policy, tid=73)
    object.__setattr__(session, "ordinal", True)
    with pytest.raises(StartupSyscallError, match="session state seal"):
        session.observe_seccomp_entry(_seccomp_entry(policy, 0))

    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(policy)
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(begin_startup_syscall_session(policy, tid=73))
