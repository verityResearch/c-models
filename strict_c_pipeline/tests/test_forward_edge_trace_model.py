"""Adversarial contract for the default-off forward-edge trace model."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_trace_model as trace_model
from src.verification.forward_edge_disassembly import (
    DecodedInstruction,
    DisassemblyManifest,
    ExecutableSegment,
    FunctionEntry,
    ToolVersions,
)
from src.verification.forward_edge_trace_model import (
    BACKEND,
    TraceBlock,
    TraceEntry,
    TraceStep,
    trace_blocks_from_manifest,
    validate_trace,
)


TARGET = 0x1000
HELPER = 0x1100
AFTER_CALL = 0x1010
ROOT_RETURN = 0x2000
CALL_RIP = ROOT_RETURN - 5
RSP = 0x8000
SSP = 0x9000
TID = 7
DIGEST = hashlib.sha256(b"ret").hexdigest()
CALL_DIGEST = hashlib.sha256(b"call").hexdigest()
JUMP_DIGEST = hashlib.sha256(b"jump").hexdigest()
ROOT_CALL_DIGEST = hashlib.sha256(b"root-call").hexdigest()


def block(
        address: int,
        kind: str,
        *,
        end: int | None = None,
        fallthrough: int | None = None,
        target: int | None = None,
        rsp_delta: int = 0,
        instruction_count: int = 1,
        digest: str = DIGEST,
        shadow_control: bool = False,
) -> TraceBlock:
    return TraceBlock(
        start_rip=address,
        end_rip=address + 1 if end is None else end,
        edge_kind=kind,
        fallthrough_rip=fallthrough,
        direct_target_rip=target,
        rsp_delta=rsp_delta,
        instruction_count=instruction_count,
        byte_digest=digest,
        has_shadow_stack_control=shadow_control,
    )


def step(
        before: int,
        after: int,
        rsp_before: int,
        rsp_after: int,
        ssp_before: int,
        ssp_after: int,
        *,
        digest: str = DIGEST,
        tid: int = TID,
) -> TraceStep:
    return TraceStep(
        tid,
        before,
        after,
        rsp_before,
        rsp_after,
        ssp_before,
        ssp_after,
        digest,
    )


def entry(**overrides) -> TraceEntry:
    values = {
        "tid": TID,
        "rip_before": CALL_RIP,
        "rip_after": TARGET,
        "rsp_before": RSP + 8,
        "rsp_after": RSP,
        "ssp_before": SSP + 8,
        "ssp_after": SSP,
        "stack_return_rip": ROOT_RETURN,
        "shadow_return_rip": ROOT_RETURN,
        "byte_digest": ROOT_CALL_DIGEST,
    }
    values.update(overrides)
    return TraceEntry(**values)


def validate(
        blocks: dict[int, TraceBlock],
        steps: list[TraceStep],
        **kwargs,
):
    return validate_trace(
        blocks,
        steps,
        trusted_ranges=((CALL_RIP, ROOT_RETURN + 0x100),),
        entry_transition=kwargs.pop("entry_transition", entry()),
        call_rip=CALL_RIP,
        target_entry_rip=TARGET,
        root_return_rip=ROOT_RETURN,
        call_byte_digest=ROOT_CALL_DIGEST,
        **kwargs,
    )


def decoded(
    address: int,
    raw: bytes,
    terminator: str,
    *,
    stack_delta: int,
    fallthrough: int | None = None,
    target: int | None = None,
    target_scope: str = "none",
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
    if terminator == "none":
        mnemonic, operands = {
            b"\x55": ("push", "rbp"),
            b"\x48\x89\xe5": ("mov", "rbp,rsp"),
            b"\x5d": ("pop", "rbp"),
        }.get(raw, (mnemonic, operands))
    return DecodedInstruction(
        address=address,
        raw_bytes=raw,
        mnemonic=mnemonic,
        operands=operands,
        stack_delta=stack_delta,
        terminator=terminator,
        fallthrough_rip=fallthrough,
        direct_target_rip=target,
        target_scope=target_scope,
        byte_digest=hashlib.sha256(raw).hexdigest(),
    )


def held_manifest(
    *,
    external_jump: bool = False,
    multistep: bool = False,
) -> DisassemblyManifest:
    if external_jump and multistep:
        raise ValueError("test manifest modes are exclusive")
    target_first = (
        decoded(
            TARGET,
            b"\xe9\xfb\x3f\x00\x00",
            "jump_direct",
            stack_delta=0,
            target=0x5000,
            target_scope="external",
        )
        if external_jump
        else decoded(
            TARGET,
            b"\xff\xd0",
            "call_indirect",
            stack_delta=-8,
            fallthrough=TARGET + 2,
            target_scope="explicit_indirect",
        )
    )
    target_size = 5 if external_jump else 3
    instructions = [target_first]
    if multistep:
        target_size = 8
        instructions = [
            decoded(TARGET, b"\x55", "none", stack_delta=-8),
            decoded(TARGET + 1, b"\x48\x89\xe5", "none", stack_delta=0),
            decoded(
                TARGET + 4,
                b"\xff\xd0",
                "call_indirect",
                stack_delta=-8,
                fallthrough=TARGET + 6,
                target_scope="explicit_indirect",
            ),
            decoded(TARGET + 6, b"\x5d", "none", stack_delta=8),
            decoded(TARGET + 7, b"\xc3", "ret", stack_delta=8),
        ]
    elif not external_jump:
        instructions.append(
            decoded(TARGET + 2, b"\xc3", "ret", stack_delta=8)
        )
    instructions.extend((
        decoded(HELPER, b"\xc3", "ret", stack_delta=8),
        decoded(
            0x3000,
            b"\xe8\xfb\xdf\xff\xff",
            "call_direct",
            stack_delta=-8,
            fallthrough=0x3005,
            target=TARGET,
            target_scope="candidate",
        ),
        decoded(0x3005, b"\xc3", "ret", stack_delta=8),
    ))
    return DisassemblyManifest(
        image_sha256="sha256:" + "7" * 64,
        tool_versions=ToolVersions(
            readelf="GNU readelf 2.42",
            objdump="GNU objdump 2.42",
            nm="GNU nm 2.42",
        ),
        elf_sha256="8" * 64,
        executable_segments=(ExecutableSegment(
            virtual_address=TARGET,
            memory_size=0x5000,
            file_offset=0,
            file_size=0x5000,
            flags="RE",
            alignment=0x1000,
        ),),
        function_entries=(
            FunctionEntry(
                TARGET,
                target_size,
                "target",
                "T",
                direct_scope=True,
            ),
            FunctionEntry(
                HELPER,
                1,
                "helper",
                "T",
                indirect_allowed=True,
            ),
            FunctionEntry(
                0x3000,
                6,
                "wrapper",
                "T",
                selected_root=True,
            ),
        ),
        root_entry_rips=(0x3000,),
        indirect_entry_rips=(HELPER,),
        instructions=tuple(sorted(instructions)),
    )


def test_backend_name_is_explicitly_reference_v1() -> None:
    assert BACKEND == "linux-ptrace-singleblock-cfi-x86_64-v1"


def test_manifest_adapter_excludes_trusted_root_and_binds_indirect_targets() -> None:
    manifest = held_manifest()
    blocks = trace_blocks_from_manifest(manifest)

    assert tuple(blocks) == (TARGET, TARGET + 2, HELPER)
    assert 0x3000 not in blocks
    assert blocks[TARGET].edge_kind == "call_indirect"
    assert blocks[TARGET].instruction_count == 1
    assert manifest.indirect_entry_rips == (HELPER,)
    assert blocks[TARGET].byte_digest == trace_model._block_identity(
        manifest.digest(), TARGET, TARGET + 2
    )
    assert blocks[TARGET + 2].edge_kind == "ret"
    assert blocks[TARGET + 2].instruction_count == 1
    assert blocks[HELPER].instruction_count == 1


def test_manifest_adapter_aggregates_multistep_and_join_suffix_blocks() -> None:
    manifest = held_manifest(multistep=True)
    blocks = trace_blocks_from_manifest(manifest)

    assert tuple(blocks) == (TARGET, TARGET + 6, HELPER)
    assert blocks[TARGET].end_rip == TARGET + 6
    assert blocks[TARGET].rsp_delta == -16
    assert blocks[TARGET].instruction_count == 3
    assert blocks[TARGET].byte_digest == trace_model._block_identity(
        manifest.digest(), TARGET, TARGET + 6
    )
    assert blocks[TARGET + 6].end_rip == TARGET + 8
    assert blocks[TARGET + 6].rsp_delta == 16
    assert blocks[TARGET + 6].instruction_count == 2
    assert blocks[TARGET + 6].byte_digest == trace_model._block_identity(
        manifest.digest(), TARGET + 6, TARGET + 8
    )


def test_manifest_adapter_memoizes_large_shared_suffixes() -> None:
    branch_count = 1_500
    root = 0x800
    base = 0x1000
    instruction_size = 6
    suffix = base + branch_count * instruction_size
    end = suffix + branch_count
    instructions = [decoded(root, b"\xc3", "ret", stack_delta=8)]
    for index in range(branch_count):
        address = base + index * instruction_size
        target = suffix + index
        raw = b"\x0f\x80" + (
            target - (address + instruction_size)
        ).to_bytes(4, "little", signed=True)
        instructions.append(decoded(
            address,
            raw,
            "conditional",
            stack_delta=0,
            fallthrough=(
                address + instruction_size
                if index + 1 < branch_count
                else suffix
            ),
            target=target,
            target_scope="candidate",
        ))
    for index in range(branch_count):
        address = suffix + index
        instructions.append(decoded(
            address,
            b"\xc3" if index + 1 == branch_count else b"\x90",
            "ret" if index + 1 == branch_count else "none",
            stack_delta=8 if index + 1 == branch_count else 0,
        ))
    manifest = DisassemblyManifest(
        image_sha256="sha256:" + "7" * 64,
        tool_versions=ToolVersions(
            readelf="GNU readelf 2.42",
            objdump="GNU objdump 2.42",
            nm="GNU nm 2.42",
        ),
        elf_sha256="8" * 64,
        executable_segments=(ExecutableSegment(
            virtual_address=root,
            memory_size=end - root,
            file_offset=0,
            file_size=end - root,
            flags="RE",
            alignment=1,
        ),),
        function_entries=(
            FunctionEntry(root, 1, "wrapper", "T", selected_root=True),
            FunctionEntry(base, end - base, "target", "T", direct_scope=True),
        ),
        root_entry_rips=(root,),
        indirect_entry_rips=(),
        instructions=tuple(sorted(instructions)),
    )

    blocks = trace_blocks_from_manifest(manifest)

    assert len(blocks) == branch_count * 2
    assert blocks[base].instruction_count == 1
    assert blocks[suffix].end_rip == end
    assert blocks[suffix].instruction_count == branch_count
    assert blocks[suffix + branch_count // 2].instruction_count == (
        branch_count - branch_count // 2
    )
    assert blocks[end - 1].rsp_delta == 8
    assert blocks[end - 1].instruction_count == 1


def test_manifest_external_target_executes_fail_closed() -> None:
    blocks = trace_blocks_from_manifest(held_manifest(external_jump=True))

    verdict = validate(
        blocks,
        [step(
            TARGET,
            0x5000,
            RSP,
            RSP,
            SSP,
            SSP,
            digest=blocks[TARGET].byte_digest,
        )],
    )

    assert verdict.clear is False
    assert verdict.reason == "jump target is not canonical candidate code"


def test_manifest_adapter_rejects_root_candidate_scope_overlap() -> None:
    manifest = held_manifest()
    entries = tuple(
        replace(entry, indirect_allowed=True)
        if entry.selected_root
        else entry
        for entry in manifest.function_entries
    )

    with pytest.raises(ValueError, match="trusted roots"):
        trace_blocks_from_manifest(
            replace(
                manifest,
                function_entries=entries,
                indirect_entry_rips=tuple(sorted((HELPER, 0x3000))),
            )
        )


def test_direct_root_ret_authenticates() -> None:
    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
    )

    assert verdict.clear is True
    assert verdict.reason == "authenticated root RET"
    assert verdict.returns == 1


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ({"tid": float(TID)}, "malformed root CALL transition"),
        ({"byte_digest": "bad"}, "malformed root CALL transition"),
        ({"rip_before": CALL_RIP + 1}, "root CALL transition mismatch"),
        ({"rsp_after": RSP - 8}, "root CALL did not push return slots"),
        ({"stack_return_rip": ROOT_RETURN + 1}, "root CALL return-slot mismatch"),
    ],
)
def test_root_call_transition_is_required(mutation, reason) -> None:
    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        entry_transition=entry(**mutation),
    )

    assert verdict.clear is False
    assert verdict.reason == reason


def test_nested_call_and_return_authenticate() -> None:
    blocks = {
        TARGET: block(
            TARGET,
            "call_direct",
            end=AFTER_CALL,
            fallthrough=AFTER_CALL,
            target=HELPER,
            rsp_delta=-8,
            digest=CALL_DIGEST,
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
        AFTER_CALL: block(AFTER_CALL, "ret", rsp_delta=8),
    }
    transcript = [
        step(
            TARGET,
            HELPER,
            RSP,
            RSP - 8,
            SSP,
            SSP - 8,
            digest=CALL_DIGEST,
        ),
        step(HELPER, AFTER_CALL, RSP - 8, RSP, SSP - 8, SSP),
        step(AFTER_CALL, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
    ]

    verdict = validate(blocks, transcript)

    assert verdict.clear is True
    assert verdict.calls == 1
    assert verdict.returns == 2


def test_tail_jump_then_ret_authenticates() -> None:
    blocks = {
        TARGET: block(
            TARGET,
            "jump_direct",
            target=HELPER,
            digest=JUMP_DIGEST,
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
    }
    transcript = [
        step(TARGET, HELPER, RSP, RSP, SSP, SSP, digest=JUMP_DIGEST),
        step(HELPER, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
    ]

    assert validate(blocks, transcript).clear is True


def test_allowlisted_indirect_call_authenticates() -> None:
    blocks = {
        TARGET: block(
            TARGET,
            "call_indirect",
            end=AFTER_CALL,
            fallthrough=AFTER_CALL,
            rsp_delta=-8,
            digest=CALL_DIGEST,
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
        AFTER_CALL: block(AFTER_CALL, "ret", rsp_delta=8),
    }
    transcript = [
        step(
            TARGET,
            HELPER,
            RSP,
            RSP - 8,
            SSP,
            SSP - 8,
            digest=CALL_DIGEST,
        ),
        step(HELPER, AFTER_CALL, RSP - 8, RSP, SSP - 8, SSP),
        step(AFTER_CALL, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
    ]

    assert validate(
        blocks,
        transcript,
        indirect_target_rips=(HELPER,),
    ).clear is True


def test_indirect_edge_rejects_unallowlisted_canonical_block() -> None:
    other = TARGET + 0x80
    blocks = {
        TARGET: block(
            TARGET,
            "jump_indirect",
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
        other: block(other, "ret", rsp_delta=8),
    }

    verdict = validate(
        blocks,
        [step(TARGET, other, RSP, RSP, SSP, SSP)],
        indirect_target_rips=(HELPER,),
    )

    assert verdict.clear is False
    assert verdict.reason == "indirect jump target is not allowlisted"


def test_indirect_policy_is_one_canonical_global_allowlist() -> None:
    blocks = {
        TARGET: block(TARGET, "jump_indirect"),
        HELPER: block(HELPER, "ret", rsp_delta=8),
    }

    with pytest.raises(ValueError, match="require an explicit"):
        validate(blocks, [])
    with pytest.raises(ValueError, match="malformed"):
        validate(blocks, [], indirect_target_rips=(HELPER, HELPER))
    with pytest.raises(ValueError, match="not canonical code"):
        validate(blocks, [], indirect_target_rips=(HELPER + 1,))


def test_per_site_indirect_policy_rejects_target_borrowing_from_another_site(
) -> None:
    other = TARGET + 0x80
    blocks = {
        TARGET: block(TARGET, "jump_indirect"),
        HELPER: block(HELPER, "ret", rsp_delta=8),
        other: block(other, "ret", rsp_delta=8),
    }
    policy = {TARGET: (HELPER,)}

    clear = validate(
        blocks,
        [
            step(TARGET, HELPER, RSP, RSP, SSP, SSP),
            step(HELPER, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
        ],
        indirect_site_targets=policy,
    )
    borrowed = validate(
        blocks,
        [step(TARGET, other, RSP, RSP, SSP, SSP)],
        indirect_site_targets=policy,
    )

    assert clear.clear is True
    assert borrowed.clear is False
    assert borrowed.reason == "indirect jump target is not allowed at site"


def test_per_site_indirect_policy_is_complete_canonical_and_exclusive() -> None:
    other = TARGET + 0x80
    blocks = {
        TARGET: block(TARGET, "jump_indirect"),
        HELPER: block(HELPER, "ret", rsp_delta=8),
        other: block(other, "call_indirect", end=other + 2,
                     fallthrough=other + 2, rsp_delta=-8),
        other + 2: block(other + 2, "ret", rsp_delta=8),
    }

    with pytest.raises(ValueError, match="every indirect block"):
        validate(
            blocks,
            [],
            indirect_site_targets={TARGET: (HELPER,)},
        )
    with pytest.raises(ValueError, match="canonical site order"):
        validate(
            blocks,
            [],
            indirect_site_targets={other: (HELPER,), TARGET: (HELPER,)},
        )
    with pytest.raises(ValueError, match="cannot borrow a global"):
        validate(
            blocks,
            [],
            indirect_target_rips=(HELPER,),
            indirect_site_targets={TARGET: (HELPER,), other: (HELPER,)},
        )


@pytest.mark.parametrize(
    ("shadow_control", "ssp_after", "expected_reason"),
    [
        (True, SSP + 8, "shadow-stack control instruction"),
        (False, SSP + 8, "non-call edge changed SSP"),
    ],
)
def test_incssp_rsp_jump_forgery_is_rejected(
        shadow_control: bool,
        ssp_after: int,
        expected_reason: str,
) -> None:
    blocks = {
        TARGET: block(
            TARGET,
            "jump_indirect",
            rsp_delta=8,
            digest=JUMP_DIGEST,
            shadow_control=shadow_control,
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
    }
    forged = [
        step(
            TARGET,
            ROOT_RETURN,
            RSP,
            RSP + 8,
            SSP,
            ssp_after,
            digest=JUMP_DIGEST,
        )
    ]

    verdict = validate(
        blocks,
        forged,
        indirect_target_rips=(HELPER,),
    )

    assert verdict.clear is False
    assert verdict.reason == expected_reason


def test_plain_jump_to_root_continuation_is_rejected() -> None:
    blocks = {
        TARGET: block(
            TARGET,
            "jump_indirect",
            rsp_delta=8,
        ),
        HELPER: block(HELPER, "ret", rsp_delta=8),
    }

    verdict = validate(
        blocks,
        [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP)],
        indirect_target_rips=(HELPER,),
    )

    assert verdict.clear is False
    assert verdict.reason == "indirect jump target is not allowlisted"


def test_call_metadata_cannot_forge_a_trusted_fallthrough() -> None:
    trusted_after_call = ROOT_RETURN + 0x40

    with pytest.raises(ValueError, match="must equal block end_rip"):
        block(
            TARGET,
            "call_direct",
            fallthrough=trusted_after_call,
            target=HELPER,
            rsp_delta=-8,
            digest=CALL_DIGEST,
        )


def test_trusted_map_and_target_configuration_fail_closed() -> None:
    trusted_target = ROOT_RETURN + 0x40
    trusted_block = block(trusted_target, "ret", rsp_delta=8)

    target_verdict = validate_trace(
        {trusted_target: trusted_block},
        [],
        trusted_ranges=((CALL_RIP, ROOT_RETURN + 0x100),),
        entry_transition=entry(rip_after=trusted_target),
        call_rip=CALL_RIP,
        target_entry_rip=trusted_target,
        root_return_rip=ROOT_RETURN,
        call_byte_digest=ROOT_CALL_DIGEST,
    )
    map_verdict = validate(
        {
            TARGET: block(TARGET, "jump_direct", target=trusted_target),
            trusted_target: trusted_block,
        },
        [],
    )

    assert target_verdict.reason == "target entry is trusted"
    assert map_verdict.reason == "trusted code intersects candidate block"


def test_candidate_block_cannot_cross_a_trusted_range() -> None:
    crossing_range = (TARGET + 4, TARGET + 8)
    verdict = validate_trace(
        {TARGET: block(TARGET, "ret", end=TARGET + 12, rsp_delta=8)},
        [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        trusted_ranges=(
            crossing_range,
            (CALL_RIP, ROOT_RETURN + 0x100),
        ),
        entry_transition=entry(),
        call_rip=CALL_RIP,
        target_entry_rip=TARGET,
        root_return_rip=ROOT_RETURN,
        call_byte_digest=ROOT_CALL_DIGEST,
    )

    assert verdict.clear is False
    assert verdict.reason == "trusted code intersects candidate block"


def test_trusted_ranges_are_required_and_bind_root_return() -> None:
    kwargs = {
        "entry_transition": entry(),
        "call_rip": CALL_RIP,
        "target_entry_rip": TARGET,
        "root_return_rip": ROOT_RETURN,
        "call_byte_digest": ROOT_CALL_DIGEST,
    }

    with pytest.raises(ValueError, match="must not be empty"):
        validate_trace({}, [], trusted_ranges=(), **kwargs)
    with pytest.raises(ValueError, match="root_return_rip must be trusted"):
        validate_trace(
            {},
            [],
            trusted_ranges=((ROOT_RETURN + 1, ROOT_RETURN + 0x100),),
            **kwargs,
        )


def test_trace_step_budget_is_bounded() -> None:
    transcript = [
        step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
        step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
    ]

    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        transcript,
        max_steps=1,
    )

    assert verdict.clear is False
    assert verdict.reason == "trace step budget exceeded"


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    [
        ({"digest": "bad"}, "malformed trace step"),
        ({"digest": "0" * 64}, "instruction bytes changed"),
        ({"tid": TID + 1}, "unexpected thread"),
        ({"rsp_after": RSP + 16}, "unmodeled RSP transition"),
        ({"ssp_after": SSP}, "return did not pop one shadow slot"),
        ({"after": ROOT_RETURN + 8}, "return target mismatch"),
    ],
)
def test_fail_closed_transcript_mutations(mutation, expected_reason) -> None:
    values = {
        "before": TARGET,
        "after": ROOT_RETURN,
        "rsp_before": RSP,
        "rsp_after": RSP + 8,
        "ssp_before": SSP,
        "ssp_after": SSP + 8,
        "digest": DIGEST,
        "tid": TID,
    }
    values.update(mutation)
    transcript = [step(**values)]

    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        transcript,
    )

    assert verdict.clear is False
    assert verdict.reason == expected_reason


def test_float_registers_cannot_alias_integer_trace_state() -> None:
    malformed = TraceStep(
        float(TID),
        float(TARGET),
        float(ROOT_RETURN),
        float(RSP),
        float(RSP + 8),
        float(SSP),
        float(SSP + 8),
        DIGEST,
    )

    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [malformed],
    )

    assert verdict.clear is False
    assert verdict.reason == "malformed trace step"


@pytest.mark.parametrize("field", ("rsp_before", "ssp_before"))
def test_root_call_registers_must_fit_uint64(field: str) -> None:
    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        entry_transition=entry(**{field: 1 << 64}),
    )

    assert verdict.clear is False
    assert verdict.reason == "malformed root CALL transition"


@pytest.mark.parametrize("field", ("rsp_before", "ssp_before"))
def test_trace_step_registers_must_fit_uint64(field: str) -> None:
    values = {
        "before": TARGET,
        "after": ROOT_RETURN,
        "rsp_before": RSP,
        "rsp_after": RSP + 8,
        "ssp_before": SSP,
        "ssp_after": SSP + 8,
    }
    values[field] = 1 << 64

    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [step(**values)],
    )

    assert verdict.clear is False
    assert verdict.reason == "malformed trace step"


@pytest.mark.parametrize("alias", ("float_key", "duck_value"))
def test_block_map_rejects_python_numeric_and_duck_aliases(alias: str) -> None:
    canonical = block(TARGET, "ret", rsp_delta=8)
    blocks = (
        {float(TARGET): canonical}
        if alias == "float_key"
        else {TARGET: SimpleNamespace(**vars(canonical))}
    )

    with pytest.raises(ValueError, match="exact integer keys"):
        validate(
            blocks,
            [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        )


def test_missing_decode_and_post_return_execution_fail_closed() -> None:
    missing = validate({}, [
        step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)
    ])
    extra = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [
            step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8),
            step(
                ROOT_RETURN,
                TARGET,
                RSP + 8,
                RSP + 8,
                SSP + 8,
                SSP + 8,
            ),
        ],
    )

    assert missing.reason == "missing decoded block"
    assert extra.reason == "candidate ran after root return"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_rip": 0},
        {"start_rip": 1 << 64, "end_rip": (1 << 64) + 1},
        {"end_rip": TARGET},
        {"end_rip": 1 << 64},
        {"edge_kind": "syscall"},
        {"byte_digest": "bad"},
        {"instruction_count": 0},
        {"instruction_count": True},
        {"has_shadow_stack_control": 0},
        {"edge_kind": "call_direct", "fallthrough_rip": None},
        {
            "edge_kind": "call_direct",
            "fallthrough_rip": 0,
            "direct_target_rip": HELPER,
        },
        {
            "edge_kind": "call_direct",
            "fallthrough_rip": TARGET + 2,
            "direct_target_rip": HELPER,
        },
        {
            "edge_kind": "conditional",
            "fallthrough_rip": TARGET + 2,
            "direct_target_rip": 0,
        },
    ],
)
def test_malformed_block_metadata_is_rejected(kwargs) -> None:
    values = {
        "start_rip": TARGET,
        "end_rip": TARGET + 1,
        "edge_kind": "ret",
        "fallthrough_rip": None,
        "direct_target_rip": None,
        "rsp_delta": 8,
        "instruction_count": 1,
        "byte_digest": DIGEST,
    }
    values.update(kwargs)

    with pytest.raises(ValueError):
        TraceBlock(**values)


def test_edge_kind_rejects_stateful_string_subclass_before_comparison() -> None:
    class StatefulEdgeKind(str):
        __hash__ = str.__hash__

        def __new__(cls, value: str):
            instance = super().__new__(cls, value)
            instance.comparison_count = 0
            return instance

        def __eq__(self, other: object) -> bool:
            self.comparison_count += 1
            return (
                self.comparison_count == 1
                and str.__eq__(self, other) is True
            )

    edge_kind = StatefulEdgeKind("ret")

    with pytest.raises(ValueError, match="exact built-in string"):
        TraceBlock(
            start_rip=TARGET,
            end_rip=TARGET + 1,
            edge_kind=edge_kind,
            fallthrough_rip=None,
            direct_target_rip=None,
            rsp_delta=8,
            instruction_count=1,
            byte_digest=DIGEST,
        )

    assert edge_kind.comparison_count == 0


def test_validate_trace_rejects_block_subclass_edge_reclassification() -> None:
    class ReclassifiedBlock(TraceBlock):
        def __init__(self, *args, **kwargs):
            object.__setattr__(self, "_armed", False)
            super().__init__(*args, **kwargs)
            object.__setattr__(self, "_armed", True)

        def __getattribute__(self, name: str):
            if (
                name == "edge_kind"
                and object.__getattribute__(self, "__dict__").get(
                    "_armed",
                    False,
                )
            ):
                return "ret"
            return super().__getattribute__(name)

    forged = ReclassifiedBlock(
        start_rip=TARGET,
        end_rip=TARGET + 1,
        edge_kind="jump_direct",
        fallthrough_rip=None,
        direct_target_rip=ROOT_RETURN,
        rsp_delta=8,
        instruction_count=1,
        byte_digest=DIGEST,
    )

    with pytest.raises(ValueError, match="exact.*TraceBlock"):
        validate(
            {TARGET: forged},
            [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        )


def test_validate_trace_replays_exact_block_invariants_after_mutation() -> None:
    forged = block(
        TARGET,
        "jump_direct",
        target=ROOT_RETURN,
        rsp_delta=8,
    )
    object.__setattr__(forged, "edge_kind", "ret")

    with pytest.raises(ValueError, match="malformed TraceBlock"):
        validate(
            {TARGET: forged},
            [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
        )


def test_validate_trace_owns_exact_entry_and_step_records() -> None:
    class EntrySubclass(TraceEntry):
        pass

    class StepSubclass(TraceStep):
        pass

    honest_entry = entry()
    subclass_entry = EntrySubclass(
        *(getattr(honest_entry, name) for name in TraceEntry.__dataclass_fields__)
    )
    with pytest.raises(ValueError, match="exact TraceEntry"):
        validate(
            {TARGET: block(TARGET, "ret", rsp_delta=8)},
            [step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)],
            entry_transition=subclass_entry,
        )

    honest_step = step(TARGET, ROOT_RETURN, RSP, RSP + 8, SSP, SSP + 8)
    subclass_step = StepSubclass(
        *(getattr(honest_step, name) for name in TraceStep.__dataclass_fields__)
    )
    verdict = validate(
        {TARGET: block(TARGET, "ret", rsp_delta=8)},
        [subclass_step],
    )
    assert verdict.clear is False
    assert verdict.reason == "malformed trace step"
