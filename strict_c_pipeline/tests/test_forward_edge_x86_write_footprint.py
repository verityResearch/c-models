"""Hostile tests for exact stopped-register write footprints."""

from __future__ import annotations

import hashlib

import pytest

from src.verification import forward_edge_tool_runner as tool_runner
from src.verification.forward_edge_asan_interceptor_write_block import (
    bind_asan_interceptor_write_block,
)
from src.verification.forward_edge_disassembly import (
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ExecutableSegment,
    ToolVersions,
)
from src.verification.forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)
from src.verification.forward_edge_x86_memory_write_classification import (
    STORE_FREE,
    classify_x86_memory_write_requirement,
)
from src.verification.forward_edge_x86_write_footprint import (
    X86WriteFootprintError,
    bind_exact_x86_block_write_footprints,
    bind_exact_x86_write_footprint,
)


def _row(mnemonic: str, operands: str, raw: bytes = b"\x90"):
    return classify_x86_memory_write_requirement(
        0x401000, raw, mnemonic, operands,
    )


def _block(
    rows: tuple[tuple[bytes, str, str, str], ...],
):
    address = 0x1100
    instructions = []
    for raw, mnemonic, operands, terminator in rows:
        instructions.append(ExactDecodedInstruction(
            address,
            raw,
            mnemonic,
            operands,
            0,
            terminator,
            address + len(raw)
            if terminator in {"none", "conditional"}
            else None,
            0x4D9360 if terminator == "conditional" else None,
            "candidate" if terminator == "conditional" else "none",
            hashlib.sha256(raw).hexdigest(),
        ))
        address += len(raw)
    span = ExactSpan(instructions[0].address, instructions[-1].end_rip)
    decoded = ExactDecodedSpan(
        span,
        tuple(instructions),
        hashlib.sha256(b"".join(row.raw_bytes for row in instructions)).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        0, "/usr/lib/libasan.so.8", "2" * 64, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64,
        ToolVersions("GNU readelf 2.42", "GNU objdump 2.42", "GNU nm 2.42"),
        "2" * 64,
        "ET_DYN",
        (ExecutableSegment(0x1000, 0x1000, 0, 0x1000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(result, load_bias=0x4D8000)


@pytest.mark.parametrize(
    ("operands", "registers", "start", "size"),
    (
        ("QWORD PTR [rbx+rax*4-0x10],rcx", {"rbx": 0x8000, "rax": 3}, 0x7FFC, 8),
        ("DWORD PTR [rip+0x20],eax", {}, 0x401021, 4),
        ("BYTE PTR fs:[rdi+2],al", {"rdi": 7, "fs_base": 0x9000}, 0x9009, 1),
        ("QWORD PTR [r8d+8],rax", {"r8": 0x1_0000_0010}, 0x18, 8),
    ),
)
def test_explicit_destination_binds_exact_effective_address(
    operands: str, registers: dict[str, int], start: int, size: int,
) -> None:
    result = bind_exact_x86_write_footprint(_row("mov", operands), registers)
    assert (result.write_start, result.write_size, result.write_end) == (
        start, size, start + size,
    )
    assert result.canonical_payload()["footprint_sha256"] == result.footprint_sha256


def test_movaps_destination_binds_exact_runtime_width() -> None:
    result = bind_exact_x86_write_footprint(
        _row("movaps", "XMMWORD PTR [rbp-0x60],xmm1"), {"rbp": 0x9000},
    )
    assert (result.write_start, result.write_size) == (0x8FA0, 16)


def test_syscall_has_no_instruction_memory_destination() -> None:
    row = _row("syscall", "", b"\x0f\x05")
    assert row.decision == STORE_FREE
    assert row.reason == "known_no_destination_store"


@pytest.mark.parametrize("mnemonic", ("leave", "leaveq"))
def test_leave_reads_stack_but_has_no_memory_destination(
    mnemonic: str,
) -> None:
    row = _row(mnemonic, "", b"\xc9")
    assert row.decision == STORE_FREE
    assert row.reason == "known_no_destination_store"
    with pytest.raises(X86WriteFootprintError, match="store-free"):
        bind_exact_x86_write_footprint(
            row,
            {"rbp": 0x8000, "rsp": 0x7FF0},
        )


@pytest.mark.parametrize(
    ("mnemonic", "operands", "raw"),
    (
        ("rdsspq", "rax", b"\xf3\x48\x0f\x1e\xc8"),
        ("incsspq", "rbx", b"\xf3\x48\x0f\xae\xeb"),
    ),
)
def test_ssp_register_effects_have_no_ordinary_memory_destination(
    mnemonic: str,
    operands: str,
    raw: bytes,
) -> None:
    row = _row(mnemonic, operands, raw)
    assert row.decision == STORE_FREE
    with pytest.raises(X86WriteFootprintError, match="store-free"):
        bind_exact_x86_write_footprint(row, {})


@pytest.mark.parametrize(
    ("mnemonic", "registers", "start", "size"),
    (
        ("push", {"rsp": 0x8000}, 0x7FF8, 8),
        ("pushq", {"rsp": 0x8000}, 0x7FF8, 8),
        ("call", {"rsp": 0x8000}, 0x7FF8, 8),
        ("stosq", {"rdi": 0x9000}, 0x9000, 8),
        ("movsb", {"rdi": 0x9000}, 0x9000, 1),
    ),
)
def test_supported_implicit_store_binds_one_exact_element(
    mnemonic: str, registers: dict[str, int], start: int, size: int,
) -> None:
    operands = (
        "rax"
        if mnemonic in {"push", "pushq", "call"}
        else "BYTE PTR es:[rdi],al"
        if mnemonic == "movsb"
        else "QWORD PTR es:[rdi],rax"
    )
    result = bind_exact_x86_write_footprint(_row(mnemonic, operands), registers)
    assert (result.write_start, result.write_size) == (start, size)


@pytest.mark.parametrize(
    ("mnemonic", "operands", "registers"),
    (
        ("mov", "rax,QWORD PTR [rbx]", {"rbx": 1}),
        ("futureop", "rax,rbx", {"rax": 1}),
        ("enter", "0x10,0", {"rsp": 0x8000}),
        ("mov", "QWORD PTR [rbx+foo],rax", {"rbx": 1}),
        ("mov", "QWORD PTR [rbx],rax", {}),
        ("mov", "[rbx],rax", {"rbx": 1}),
        ("movsd", "xmm0,xmm1", {"rdi": 1}),
        ("push", "rax", {"rsp": 4}),
    ),
)
def test_unsupported_or_ambiguous_writes_fail_closed(
    mnemonic: str, operands: str, registers: dict[str, int],
) -> None:
    with pytest.raises(X86WriteFootprintError):
        bind_exact_x86_write_footprint(_row(mnemonic, operands), registers)


def test_footprint_rejects_tampering() -> None:
    result = bind_exact_x86_write_footprint(
        _row("mov", "QWORD PTR [rbx],rax"), {"rbx": 0x8000},
    )
    object.__setattr__(result, "write_start", 0x9000)
    with pytest.raises(ValueError, match="malformed"):
        result.__post_init__()


def test_block_footprints_evolve_register_between_exact_stores() -> None:
    block = _block((
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\x48\x83\xc0\x02", "add", "rax,0x2", "none"),
        (b"\x40\x88\x78\xff", "mov", "BYTE PTR [rax-0x1],dil", "none"),
        (b"\x4c\x39\xc0", "cmp", "rax,r8", "none"),
        (b"\x75\xf0", "jne", "0x4d9360", "conditional"),
    ))

    footprints = bind_exact_x86_block_write_footprints(
        block, {"rax": 0x8000, "r8": 0x9000},
    )

    assert tuple(
        (row.write_start, row.write_size) for row in footprints
    ) == ((0x8000, 1), (0x8001, 1))


def test_block_footprints_follow_exact_register_move_before_store() -> None:
    block = _block((
        (b"\x48\x89\xd8", "mov", "rax,rbx", "none"),
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    footprints = bind_exact_x86_block_write_footprints(
        block, {"rax": 0x8000, "rbx": 0x9000},
    )

    assert tuple(
        (row.write_start, row.write_size) for row in footprints
    ) == ((0x9000, 1),)


@pytest.mark.parametrize(
    ("raw", "mnemonic", "operands", "initial", "expected"),
    (
        (b"\x83\xc0\x02", "add", "eax,0x2", 0x1FFFFFFFF, 1),
        (b"\x83\xe8\x02", "sub", "eax,0x2", 0x100000001, 0xFFFFFFFF),
        (b"\xff\xc0", "inc", "eax", 0x1FFFFFFFF, 0),
        (b"\xff\xc8", "dec", "eax", 0x100000000, 0xFFFFFFFF),
    ),
)
def test_block_footprints_apply_32bit_gpr_wrap_and_zero_extension(
    raw: bytes,
    mnemonic: str,
    operands: str,
    initial: int,
    expected: int,
) -> None:
    block = _block((
        (raw, mnemonic, operands, "none"),
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    footprints = bind_exact_x86_block_write_footprints(
        block, {"rax": initial},
    )

    assert tuple(row.write_start for row in footprints) == (expected,)


def test_block_footprints_reject_unknown_mutation_before_store() -> None:
    block = _block((
        (b"\x48\x0f\xaf\xc3", "imul", "rax,rbx", "none"),
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    with pytest.raises(X86WriteFootprintError, match="evolution"):
        bind_exact_x86_block_write_footprints(
            block, {"rax": 0x8000, "rbx": 0x9000},
        )


def test_block_footprints_ignore_unrelated_register_mutation() -> None:
    block = _block((
        (b"\x48\x89\xd9", "mov", "rcx,rbx", "none"),
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    footprints = bind_exact_x86_block_write_footprints(
        block, {"rax": 0x8000, "rbx": 0x9000, "rcx": 0xA000},
    )

    assert tuple(
        (row.write_start, row.write_size) for row in footprints
    ) == ((0x8000, 1),)


def test_block_footprints_reject_missing_evolved_register() -> None:
    block = _block((
        (b"\x48\x83\xc0\x02", "add", "rax,0x2", "none"),
        (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    with pytest.raises(X86WriteFootprintError, match="unavailable"):
        bind_exact_x86_block_write_footprints(block, {})


def test_block_footprints_reject_read_modify_write_before_later_store() -> None:
    block = _block((
        (b"\x48\x0f\xc1\x18", "xadd", "QWORD PTR [rax],rbx", "none"),
        (b"\x40\x88\x18", "mov", "BYTE PTR [rax],bl", "none"),
        (b"\xc3", "ret", "", "ret"),
    ))

    with pytest.raises(X86WriteFootprintError, match="evolution"):
        bind_exact_x86_block_write_footprints(
            block, {"rax": 0x8000, "rbx": 1},
        )
