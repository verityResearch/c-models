"""Fail-closed tests for exact ASan zero-fill counted-loop permits."""

from __future__ import annotations

import copy
import hashlib

import pytest

from src.verification import forward_edge_tool_runner as tool_runner
from src.verification import forward_edge_asan_observed_cycle as observed_cycle
from src.verification.forward_edge_asan_counted_loop import (
    AsanCountedLoopError,
    bind_asan_counted_loop_disjoint_certificate,
    is_asan_counted_loop_candidate,
)
from src.verification.forward_edge_asan_observed_cycle import (
    AsanObservedCycleError,
    asan_observed_cycle_candidate_rejection,
    asan_observed_cycle_certificate_rejection,
    asan_observed_cycle_entry_rejection,
    bind_asan_observed_cycle_disjoint_certificate,
    is_asan_observed_cycle_candidate,
)
from src.verification.forward_edge_asan_interceptor_write_block import (
    bind_asan_interceptor_write_block,
)
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    COUNTED_LOOP,
    OBSERVED_CYCLE,
    PRE_INSTRUCTION_REGISTER_NAMES,
    WriteTraceProtocolError,
    WritePreInstructionRegisters,
    WriteTraceProtocolSession,
    answer_write_block_request,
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


TOOLS = ToolVersions("GNU readelf 2.42", "GNU objdump 2.42", "GNU nm 2.42")
NONCE = "a" * 32


def _block(*, strncpy: bool = False):
    rows = (
        ExactDecodedInstruction(0x1100, b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil", 0, "none", 0x1103, None, "none", hashlib.sha256(b"\x40\x88\x38").hexdigest()),
        ExactDecodedInstruction(0x1103, b"\x48\x83\xc0\x02", "add", "rax,0x2", 0, "none", 0x1107, None, "none", hashlib.sha256(b"\x48\x83\xc0\x02").hexdigest()),
        ExactDecodedInstruction(0x1107, b"\x40\x88\x78\xff", "mov", "BYTE PTR [rax-0x1],dil", 0, "none", 0x110B, None, "none", hashlib.sha256(b"\x40\x88\x78\xff").hexdigest()),
        ExactDecodedInstruction(0x110B, b"\x4c\x39\xc0", "cmp", "rax,r8", 0, "none", 0x110E, None, "none", hashlib.sha256(b"\x4c\x39\xc0").hexdigest()),
        ExactDecodedInstruction(0x110E, b"\x75\xf0", "jne", "0x1100", 0, "conditional", 0x1110, 0x1100, "candidate", hashlib.sha256(b"\x75\xf0").hexdigest()),
    )
    if strncpy:
        rows = (
            ExactDecodedInstruction(0x1100, b"\xc6\x00\x00", "mov", "BYTE PTR [rax],0x0", 0, "none", 0x1103, None, "none", hashlib.sha256(b"\xc6\x00\x00").hexdigest()),
            ExactDecodedInstruction(0x1103, b"\x48\x83\xc0\x02", "add", "rax,0x2", 0, "none", 0x1107, None, "none", hashlib.sha256(b"\x48\x83\xc0\x02").hexdigest()),
            ExactDecodedInstruction(0x1107, b"\xc6\x40\xff\x00", "mov", "BYTE PTR [rax-0x1],0x0", 0, "none", 0x110B, None, "none", hashlib.sha256(b"\xc6\x40\xff\x00").hexdigest()),
            ExactDecodedInstruction(0x110B, b"\x48\x39\xd0", "cmp", "rax,rdx", 0, "none", 0x110E, None, "none", hashlib.sha256(b"\x48\x39\xd0").hexdigest()),
            ExactDecodedInstruction(0x110E, b"\x75\xf0", "jne", "0x1100", 0, "conditional", 0x1110, 0x1100, "candidate", hashlib.sha256(b"\x75\xf0").hexdigest()),
        )
    span = ExactSpan(0x1100, 0x1110)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        0, "/usr/lib/libasan.so.8", "3" * 64, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, "3" * 64, "ET_DYN",
        (ExecutableSegment(0x1000, 0x1000, 0, 0x1000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(result, load_bias=0x400000)


def _ioctl_block():
    rows = (
        ExactDecodedInstruction(0x42A821, b"\x31\xc0", "xor", "eax,eax", 0, "none", 0x42A823, None, "none", hashlib.sha256(b"\x31\xc0").hexdigest()),
        ExactDecodedInstruction(0x42A823, b"\x0f\x29\x26", "movaps", "XMMWORD PTR [rsi],xmm4", 0, "none", 0x42A826, None, "none", hashlib.sha256(b"\x0f\x29\x26").hexdigest()),
        ExactDecodedInstruction(0x42A826, b"\x41\x0f\x29\x02", "movaps", "XMMWORD PTR [r10],xmm0", 0, "none", 0x42A82A, None, "none", hashlib.sha256(b"\x41\x0f\x29\x02").hexdigest()),
        ExactDecodedInstruction(0x42A82A, b"\xeb\x5d", "jmp", "0x42a889", 0, "jump_direct", None, 0x42A889, "candidate", hashlib.sha256(b"\xeb\x5d").hexdigest()),
    )
    span = ExactSpan(0x42A821, 0x42A82C)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
    )
    request = ImmutableObjectDecodeRequest(
        0, "/app", elf_sha256, "ET_EXEC", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_EXEC",
        (ExecutableSegment(0x400000, 0x400000, 0, 0x120000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(result, load_bias=0)


def _allocator_stage_block():
    rows = (
        ExactDecodedInstruction(0x4D0798, b"\x4d\x01\xd4", "add", "r12,r10", 0, "none", 0x4D079B, None, "none", hashlib.sha256(b"\x4d\x01\xd4").hexdigest()),
        ExactDecodedInstruction(0x4D079B, b"\x4d\x39\xdc", "cmp", "r12,r11", 0, "none", 0x4D079E, None, "none", hashlib.sha256(b"\x4d\x39\xdc").hexdigest()),
        ExactDecodedInstruction(0x4D079E, b"\x0f\x83\x7c\x01\x00\x00", "jae", "0x4d0920", 0, "conditional", 0x4D07A4, 0x4D0920, "candidate", hashlib.sha256(b"\x0f\x83\x7c\x01\x00\x00").hexdigest()),
    )
    span = ExactSpan(0x4D0798, 0x4D07A4)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
    )
    request = ImmutableObjectDecodeRequest(
        0, "/app", elf_sha256, "ET_EXEC", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_EXEC",
        (ExecutableSegment(0x400000, 0x400000, 0, 0x120000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(result, load_bias=0)


def _allocator_append_block():
    rows = (
        ExactDecodedInstruction(0x4D07D0, b"\x48\x83\xc3\x08", "add", "rbx,0x8", 0, "none", 0x4D07D4, None, "none", hashlib.sha256(b"\x48\x83\xc3\x08").hexdigest()),
        ExactDecodedInstruction(0x4D07D4, b"\x4c\x39\xc3", "cmp", "rbx,r8", 0, "none", 0x4D07D7, None, "none", hashlib.sha256(b"\x4c\x39\xc3").hexdigest()),
        ExactDecodedInstruction(0x4D07D7, b"\x0f\x84\x2b\x01\x00\x00", "je", "0x4d0908", 0, "conditional", 0x4D07DD, 0x4D0908, "candidate", hashlib.sha256(b"\x0f\x84\x2b\x01\x00\x00").hexdigest()),
    )
    span = ExactSpan(0x4D07D0, 0x4D07DD)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
    )
    request = ImmutableObjectDecodeRequest(
        0, "/app", elf_sha256, "ET_EXEC", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_EXEC",
        (ExecutableSegment(0x400000, 0x400000, 0, 0x120000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(result, load_bias=0)


def _loader_bitmap_block():
    rows = (
        ExactDecodedInstruction(0xF428, b"\xa8\x01", "test", "al,0x1", 0, "none", 0xF42A, None, "none", hashlib.sha256(b"\xa8\x01").hexdigest()),
        ExactDecodedInstruction(0xF42A, b"\x74\x03", "je", "0xf42f", 0, "conditional", 0xF42C, 0xF42F, "candidate", hashlib.sha256(b"\x74\x03").hexdigest()),
    )
    span = ExactSpan(0xF428, 0xF42C)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
    )
    request = ImmutableObjectDecodeRequest(
        1, "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        elf_sha256, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_DYN",
        (ExecutableSegment(0x1000, 0x2B000, 0x1000, 0x2B000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(
        result, load_bias=0x700000000000,
    )


def _loader_hash_block():
    rows = (
        ExactDecodedInstruction(0xB120, b"\x0f\xb6\x51\x01", "movzx", "edx,BYTE PTR [rcx+0x1]", 0, "none", 0xB124, None, "none", hashlib.sha256(b"\x0f\xb6\x51\x01").hexdigest()),
        ExactDecodedInstruction(0xB124, b"\x85\xd2", "test", "edx,edx", 0, "none", 0xB126, None, "none", hashlib.sha256(b"\x85\xd2").hexdigest()),
        ExactDecodedInstruction(0xB126, b"\x0f\x84\x24\x02\x00\x00", "je", "0xb350", 0, "conditional", 0xB12C, 0xB350, "candidate", hashlib.sha256(b"\x0f\x84\x24\x02\x00\x00").hexdigest()),
    )
    span = ExactSpan(0xB120, 0xB12C)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
    )
    request = ImmutableObjectDecodeRequest(
        1, "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        elf_sha256, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_DYN",
        (ExecutableSegment(0x1000, 0x2B000, 0x1000, 0x2B000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(
        result, load_bias=0x700000000000,
    )


def _loader_search_block():
    rows = (
        ExactDecodedInstruction(0xA870, b"\x49\x83\xc6\x04", "add", "r14,0x4", 0, "none", 0xA874, None, "none", hashlib.sha256(b"\x49\x83\xc6\x04").hexdigest()),
        ExactDecodedInstruction(0xA874, b"\xa8\x01", "test", "al,0x1", 0, "none", 0xA876, None, "none", hashlib.sha256(b"\xa8\x01").hexdigest()),
        ExactDecodedInstruction(0xA876, b"\x0f\x85\xf4\x00\x00\x00", "jne", "0xa970", 0, "conditional", 0xA87C, 0xA970, "candidate", hashlib.sha256(b"\x0f\x85\xf4\x00\x00\x00").hexdigest()),
    )
    span = ExactSpan(0xA870, 0xA87C)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
    )
    request = ImmutableObjectDecodeRequest(
        1, "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        elf_sha256, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_DYN",
        (ExecutableSegment(0x1000, 0x2B000, 0x1000, 0x2B000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(
        result, load_bias=0x700000000000,
    )


def _loader_cycle_block():
    rows = (
        ExactDecodedInstruction(0xA651, b"\xf6\x05\x48\xd4\x02\x00\x08", "test", "BYTE PTR [rip+0x2d448],0x8        # 37aa0 <_rtld_global_ro@@GLIBC_PRIVATE>", 0, "none", 0xA658, None, "none", hashlib.sha256(b"\xf6\x05\x48\xd4\x02\x00\x08").hexdigest()),
        ExactDecodedInstruction(0xA658, b"\x0f\x84\x32\xff\xff\xff", "je", "0xa590", 0, "conditional", 0xA65E, 0xA590, "candidate", hashlib.sha256(b"\x0f\x84\x32\xff\xff\xff").hexdigest()),
    )
    span = ExactSpan(0xA651, 0xA65E)
    decoded = ExactDecodedSpan(
        span, rows,
        hashlib.sha256(b"".join(row.raw_bytes for row in rows)).hexdigest(),
    )
    elf_sha256 = (
        "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
    )
    request = ImmutableObjectDecodeRequest(
        1, "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        elf_sha256, "ET_DYN", (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64, TOOLS, elf_sha256, "ET_DYN",
        (ExecutableSegment(0x1000, 0x2B000, 0x1000, 0x2B000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest,
    )
    return bind_asan_interceptor_write_block(
        result, load_bias=0x700000000000,
    )


class _Plan:
    plan_sha256 = "b" * 64
    _state = b"plan"
    registrations = tuple(
        type("Registration", (), {"runtime_slot_address": 0xA80000 + index * 8})()
        for index in range(11)
    )

    def canonical_bytes(self) -> bytes:
        return self._state


def _registers(
    block, *, rax: int = 0xB00000, r8: int = 0xB01000,
    rdx: int = 0xB01000,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rax")] = rax
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r8")] = r8
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rdx")] = rdx
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    return WritePreInstructionRegisters(tuple(values))


def _ioctl_registers(block, *, rsi: int = 0x55BA40, rdi: int = 0x20):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rsi")] = rsi
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rdi")] = rdi
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r10")] = rsi + rdi * 16
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] = block.runtime_start
    return WritePreInstructionRegisters(tuple(values))


def _allocator_stage_registers(
    block, *, rbp: int = 0x7FFF0000, ordinal: int = 1,
    stride: int = 0x20, current: int = 0x1000, bound: int = 0x2000,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbp": rbp,
        "rbx": ordinal,
        "r8": rbp - 0x40,
        "r10": stride,
        "r11": bound,
        "r12": current,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def _allocator_append_registers(
    block, *, rbx: int = 0x7FFEFE40, r8: int = 0x7FFF0000,
    rdx: int = 0xB00000, limit: int = 48,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbx": rbx,
        "r8": r8,
        "rdx": rdx,
        "r14": limit,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def _loader_bitmap_registers(
    block, *, bitmap: int = 0x244E000007F7E047,
    cursor: int = 0x710000,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rax": bitmap,
        "rcx": cursor,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def _loader_hash_registers(block, *, cursor: int = 0x710000):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rcx": cursor,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def _loader_search_registers(
    block, *, current: int = 0x100, key: int = 0x200,
    cursor: int = 0x710000,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rax": current,
        "r12": key,
        "r14": cursor,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def _loader_cycle_registers(
    block, *, rbp: int = 0x7FFF0000, rsp: int = 0x7FFEFF00,
):
    values = [0] * len(PRE_INSTRUCTION_REGISTER_NAMES)
    for name, value in {
        "rbp": rbp,
        "rsp": rsp,
        "r13": 0x710000,
        "rip": block.runtime_start,
    }.items():
        values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)] = value
    return WritePreInstructionRegisters(tuple(values))


def test_binds_complete_disjoint_loop_interval() -> None:
    block = _block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _registers(block), _Plan(),
    )

    assert certificate.write_start == 0xB00000
    assert certificate.write_end == 0xB01000
    assert certificate.iteration_count == 0x800
    assert certificate.loop_start == block.runtime_start
    assert certificate.loop_exit == block.runtime_end
    certificate.__post_init__()


def test_binds_strncpy_zero_fill_interval_from_rdx() -> None:
    block = _block(strncpy=True)
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _registers(block, r8=0xDEAD, rdx=0xB01000), _Plan(),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.write_start == 0xB00000
    assert certificate.write_end == 0xB01000
    assert certificate.iteration_count == 0x800
    certificate.__post_init__()


def test_strncpy_zero_fill_rejects_nonexact_rdx_bound() -> None:
    block = _block(strncpy=True)
    with pytest.raises(AsanCountedLoopError, match="bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _registers(block, rdx=0xB00003), _Plan(),
        )


def test_candidate_filter_rejects_ordinary_and_mutated_shapes() -> None:
    block = _block()
    assert is_asan_counted_loop_candidate(block)
    assert not is_asan_counted_loop_candidate(None)

    object.__setattr__(block.classifications[0], "raw_bytes", b"\x90\x90\x90")
    assert not is_asan_counted_loop_candidate(block)

    ioctl_block = _ioctl_block()
    assert is_asan_counted_loop_candidate(ioctl_block)
    object.__setattr__(
        ioctl_block._source_result.request, "elf_sha256", "4" * 64,
    )
    assert not is_asan_counted_loop_candidate(ioctl_block)


def test_binds_exact_ioctl_heap_sort_region() -> None:
    block = _ioctl_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _ioctl_registers(block), _Plan(),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.loop_start == 0x42A821
    assert certificate.loop_exit == 0x42A8B5
    assert certificate.write_start == 0x55BA40
    assert certificate.write_end == 0x55BC50
    assert certificate.iteration_count == 0x20
    certificate.__post_init__()


def test_ioctl_heap_sort_region_rejects_register_drift() -> None:
    block = _ioctl_block()
    registers = _ioctl_registers(block)
    values = list(registers.values)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r10")] += 16

    with pytest.raises(AsanCountedLoopError, match="bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block, WritePreInstructionRegisters(tuple(values)), _Plan(),
        )


def test_ioctl_heap_sort_region_rejects_table_capacity_overflow() -> None:
    block = _ioctl_block()
    with pytest.raises(AsanCountedLoopError, match="bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _ioctl_registers(block, rdi=500), _Plan(),
        )


def test_ioctl_heap_sort_region_uses_bound_exit_in_protocol() -> None:
    block = _ioctl_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_ioctl_registers(block),
    )
    certificate = session.bind_pending_counted_loop_certificate(block)
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert response.runtime_end == 0x42A8B5
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=0x42A8B5)
    row = transcript.canonical_payload()["transitions"][0]
    assert row["response"]["runtime_end"] == 0x42A8B5


def test_binds_allocator_staging_capacity_exit() -> None:
    block = _allocator_stage_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _allocator_stage_registers(block), _Plan(),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.loop_start == 0x4D0798
    assert certificate.loop_exit == 0x4D07B6
    assert certificate.write_start == 0x7FFEFE48
    assert certificate.write_end == 0x7FFEFFC0
    assert certificate.iteration_count == 47
    certificate.__post_init__()


def test_binds_allocator_staging_resource_exit() -> None:
    block = _allocator_stage_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block,
        _allocator_stage_registers(
            block, ordinal=4, stride=0x20, current=0x1000, bound=0x1050,
        ),
        _Plan(),
    )

    assert certificate.loop_exit == 0x4D0920
    assert certificate.write_start == 0x7FFEFE60
    assert certificate.write_end == 0x7FFEFE70
    assert certificate.iteration_count == 2


@pytest.mark.parametrize(
    ("ordinal", "stride", "current", "bound"),
    ((0, 0x20, 0x1000, 0x2000), (48, 0x20, 0x1000, 0x2000),
     (1, 0, 0x1000, 0x2000), (1, 0x20, 0x2000, 0x2000),
     (47, 0x20, 0x1000, 0x1001)),
)
def test_allocator_staging_rejects_nonexact_bounds(
    ordinal: int, stride: int, current: int, bound: int,
) -> None:
    block = _allocator_stage_block()
    with pytest.raises(AsanCountedLoopError, match="allocator staging bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _allocator_stage_registers(
                block, ordinal=ordinal, stride=stride,
                current=current, bound=bound,
            ),
            _Plan(),
        )


def test_allocator_staging_rejects_stack_or_elf_drift() -> None:
    block = _allocator_stage_block()
    registers = _allocator_stage_registers(block)
    values = list(registers.values)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r8")] += 8
    with pytest.raises(AsanCountedLoopError, match="allocator staging bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block, WritePreInstructionRegisters(tuple(values)), _Plan(),
        )

    object.__setattr__(block._source_result.request, "elf_sha256", "4" * 64)
    assert not is_asan_counted_loop_candidate(block)


def test_allocator_staging_mutated_zero_stride_fails_cleanly() -> None:
    block = _allocator_stage_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _allocator_stage_registers(block), _Plan(),
    )
    values = list(certificate._registers.values)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("r10")] = 0
    object.__setattr__(certificate._registers, "values", tuple(values))

    with pytest.raises(ValueError, match="certificate is malformed"):
        certificate.__post_init__()


def test_binds_allocator_append_entry_snapshot() -> None:
    block = _allocator_append_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _allocator_append_registers(block), _Plan(),
        entry_memory=(1).to_bytes(8, "little"),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.loop_exit == 0x4D07F6
    assert certificate.iteration_count == 47
    assert certificate.write_start == 0xB00008
    assert certificate.write_end == 0xB00190
    assert certificate.entry_memory_address == 0xB00008
    assert certificate.entry_memory_hex == "0100000000000000"
    certificate.__post_init__()


def test_allocator_append_rejects_missing_or_nonfinite_snapshot() -> None:
    block = _allocator_append_block()
    registers = _allocator_append_registers(block)
    with pytest.raises(AsanCountedLoopError, match="entry memory"):
        bind_asan_counted_loop_disjoint_certificate(
            block, registers, _Plan(),
        )
    with pytest.raises(AsanCountedLoopError, match="bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block, registers, _Plan(), entry_memory=(0).to_bytes(8, "little"),
        )


def test_allocator_append_binds_stack_exit_and_rejects_slot_overlap() -> None:
    block = _allocator_append_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block,
        _allocator_append_registers(
            block, rbx=0x7FFEFFF0, r8=0x7FFF0000,
        ),
        _Plan(), entry_memory=(46).to_bytes(8, "little"),
    )
    assert certificate.loop_exit == 0x4D0908
    assert certificate.iteration_count == 1
    assert certificate.write_end == 0xB00188

    with pytest.raises(AsanCountedLoopError, match="no complete write"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _allocator_append_registers(
                block, rbx=0x7FFEFFF8, r8=0x7FFF0000,
            ),
            _Plan(), entry_memory=(46).to_bytes(8, "little"),
        )

    class OverlapPlan(_Plan):
        registrations = (
            type("Registration", (), {"runtime_slot_address": 0xB00008})(),
            *_Plan.registrations[1:],
        )

    with pytest.raises(AsanCountedLoopError, match="overlaps"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _allocator_append_registers(block), OverlapPlan(),
            entry_memory=(1).to_bytes(8, "little"),
        )


def test_allocator_append_session_reads_and_binds_snapshot() -> None:
    block = _allocator_append_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    registers = _allocator_append_registers(block)
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=registers,
    )
    reads = []

    def read_memory(address: int, size: int) -> bytes:
        reads.append((address, size))
        return (1).to_bytes(8, "little")

    certificate = session.bind_pending_counted_loop_certificate(
        block, read_memory=read_memory,
    )
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert reads == [(0xB00008, 8)]
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=0x4D07F6)
    row = transcript.canonical_payload()["transitions"][0]
    assert row["counted_loop_disjoint_certificate"]["entry_memory_hex"] == (
        "0100000000000000"
    )


def test_allocator_append_rejects_mutated_or_independent_snapshot() -> None:
    block = _allocator_append_block()
    plan = _Plan()
    registers = _allocator_append_registers(block)
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, registers, plan, entry_memory=(1).to_bytes(8, "little"),
    )
    object.__setattr__(certificate, "entry_memory_hex", "0200000000000000")
    with pytest.raises(ValueError, match="certificate is malformed"):
        certificate.__post_init__()

    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=registers,
    )
    owned = session.bind_pending_counted_loop_certificate(
        block,
        read_memory=lambda _address, _size: (1).to_bytes(8, "little"),
    )
    independent = copy.copy(owned)
    response = answer_write_block_request(
        request, block, counted_loop_certificate=independent,
    )
    with pytest.raises(WriteTraceProtocolError, match="differs from session"):
        session.accept_response(
            response, block, counted_loop_certificate=independent,
        )


def test_binds_exact_loader_bitmap_loop_and_bound_exit() -> None:
    block = _loader_bitmap_block()
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _loader_bitmap_registers(block), _Plan(),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.loop_start == 0x70000000F428
    assert certificate.loop_exit == 0x70000000F438
    assert certificate.write_start == 0x710000
    assert certificate.iteration_count == 62
    assert certificate.write_end == 0x7101F0
    certificate.__post_init__()


@pytest.mark.parametrize(
    ("bitmap", "cursor"),
    ((0, 0x710000), (1, 0), (1, (1 << 64) - 4)),
)
def test_loader_bitmap_loop_rejects_nonfinite_bounds(
    bitmap: int, cursor: int,
) -> None:
    block = _loader_bitmap_block()
    with pytest.raises(AsanCountedLoopError, match="loader bitmap-loop bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _loader_bitmap_registers(
                block, bitmap=bitmap, cursor=cursor,
            ),
            _Plan(),
        )


def test_loader_bitmap_loop_rejects_slot_or_elf_drift() -> None:
    block = _loader_bitmap_block()

    class OverlapPlan(_Plan):
        registrations = (
            type("Registration", (), {"runtime_slot_address": 0x710080})(),
            *_Plan.registrations[1:],
        )

    with pytest.raises(AsanCountedLoopError, match="overlaps"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _loader_bitmap_registers(block), OverlapPlan(),
        )

    object.__setattr__(block._source_result.request, "elf_sha256", "4" * 64)
    assert not is_asan_counted_loop_candidate(block)


def test_loader_bitmap_loop_uses_bound_exit_in_protocol() -> None:
    block = _loader_bitmap_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_loader_bitmap_registers(block),
    )
    certificate = session.bind_pending_counted_loop_certificate(block)
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert response.runtime_end == 0x70000000F438
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(
        stopped_rip=0x70000000F438,
    )
    row = transcript.canonical_payload()["transitions"][0]
    assert row["counted_loop_disjoint_certificate"]["iteration_count"] == 62


@pytest.mark.parametrize(
    ("terminator", "expected_exit", "expected_iterations"),
    ((0, 0x70000000B350, 1), (1, 0x70000000B148, 1),
     (1873, 0x70000000B148, 937)),
)
def test_binds_loader_hash_loop_from_bounded_memory(
    terminator: int, expected_exit: int, expected_iterations: int,
) -> None:
    block = _loader_hash_block()
    memory = bytearray(b"x" * 4096)
    memory[terminator] = 0
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _loader_hash_registers(block), _Plan(),
        entry_memory=bytes(memory),
    )

    assert is_asan_counted_loop_candidate(block)
    assert certificate.loop_exit == expected_exit
    assert certificate.iteration_count == expected_iterations
    assert certificate.write_start == certificate.write_end == 0
    assert certificate.entry_memory_address == 0x710001
    assert certificate.retained_entry_memory() == bytes(memory)
    certificate.__post_init__()


@pytest.mark.parametrize(
    "memory",
    (b"x" * 4096, b"\0" * 4095, b"\0" * 4097),
)
def test_loader_hash_loop_rejects_unbounded_or_inexact_memory(
    memory: bytes,
) -> None:
    block = _loader_hash_block()
    with pytest.raises(AsanCountedLoopError, match="loader hash-loop"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _loader_hash_registers(block), _Plan(),
            entry_memory=memory,
        )


def test_loader_hash_loop_rejects_address_or_elf_drift() -> None:
    block = _loader_hash_block()
    memory = b"name\0" + b"x" * (4096 - 5)
    with pytest.raises(AsanCountedLoopError, match="loader hash-loop"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _loader_hash_registers(
                block, cursor=(1 << 64) - 4095,
            ),
            _Plan(), entry_memory=memory,
        )

    object.__setattr__(block._source_result.request, "elf_sha256", "4" * 64)
    assert not is_asan_counted_loop_candidate(block)


def test_loader_hash_loop_reads_memory_and_uses_exact_exit() -> None:
    block = _loader_hash_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_loader_hash_registers(block),
    )
    memory = b"abc\0" + b"x" * (4096 - 4)
    reads: list[tuple[int, int]] = []

    def read_memory(address: int, size: int) -> bytes:
        reads.append((address, size))
        return memory

    certificate = session.bind_pending_counted_loop_certificate(
        block, read_memory=read_memory,
    )
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert reads == [(0x710001, 4096)]
    assert response.runtime_end == 0x70000000B148
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=0x70000000B148)
    row = transcript.canonical_payload()["transitions"][0]
    retained = row["counted_loop_disjoint_certificate"]
    assert retained["iteration_count"] == 2
    assert retained["entry_memory_hex"] == memory.hex()


@pytest.mark.parametrize(
    ("current", "words", "expected_exit", "expected_iterations"),
    (
        (0x101, (), 0x70000000A970, 1),
        (0x100, (0x200,), 0x70000000A888, 1),
        (0x100, (0x300, 0x203), 0x70000000A970, 3),
        (0x100, (0x300, 0x400, 0x200), 0x70000000A888, 3),
    ),
)
def test_binds_loader_search_loop_from_bounded_dwords(
    current: int, words: tuple[int, ...], expected_exit: int,
    expected_iterations: int,
) -> None:
    block = _loader_search_block()
    memory = b"".join(word.to_bytes(4, "little") for word in words)
    memory += b"\0" * (4096 - len(memory))
    certificate = bind_asan_counted_loop_disjoint_certificate(
        block, _loader_search_registers(block, current=current), _Plan(),
        entry_memory=memory,
    )

    assert not is_asan_counted_loop_candidate(block)
    assert certificate.loop_exit == expected_exit
    assert certificate.iteration_count == expected_iterations
    assert certificate.write_start == certificate.write_end == 0
    assert certificate.entry_memory_address == 0x710004
    assert certificate.retained_entry_memory() == memory
    certificate.__post_init__()


def test_loader_search_loop_rejects_cap_exhaustion_and_drift() -> None:
    block = _loader_search_block()
    memory = (0x300).to_bytes(4, "little") * 1024
    with pytest.raises(AsanCountedLoopError, match="no finite exit"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _loader_search_registers(block), _Plan(),
            entry_memory=memory,
        )
    with pytest.raises(AsanCountedLoopError, match="entry memory"):
        bind_asan_counted_loop_disjoint_certificate(
            block, _loader_search_registers(block), _Plan(),
            entry_memory=memory[:-4],
        )
    with pytest.raises(AsanCountedLoopError, match="bounds"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _loader_search_registers(
                block, cursor=(1 << 64) - 4099,
            ),
            _Plan(), entry_memory=(0x200).to_bytes(4, "little") + memory[4:],
        )

    object.__setattr__(block.classifications[0], "raw_bytes", b"\x90" * 4)
    assert not is_asan_counted_loop_candidate(block)


def test_loader_search_loop_reads_memory_and_uses_exact_exit() -> None:
    block = _loader_search_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_loader_search_registers(block),
    )
    memory = (0x300).to_bytes(4, "little") + (0x200).to_bytes(4, "little")
    memory += b"\0" * (4096 - len(memory))
    reads: list[tuple[int, int]] = []

    certificate = session.bind_pending_counted_loop_certificate(
        block,
        read_memory=lambda address, size: (
            reads.append((address, size)) or memory
        ),
    )
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert reads == [(0x710004, 4096)]
    assert response.runtime_end == 0x70000000A888
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=0x70000000A888)
    retained = transcript.canonical_payload()["transitions"][0][
        "counted_loop_disjoint_certificate"
    ]
    assert retained["iteration_count"] == 2
    assert retained["entry_memory_hex"] == memory.hex()


def test_allocator_staging_uses_bound_exit_in_protocol() -> None:
    block = _allocator_stage_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    registers = _allocator_stage_registers(
        block, ordinal=4, stride=0x20, current=0x1000, bound=0x1050,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=registers,
    )
    certificate = session.bind_pending_counted_loop_certificate(block)
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert response.runtime_end == 0x4D0920
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=0x4D0920)
    row = transcript.canonical_payload()["transitions"][0]
    assert row["counted_loop_disjoint_certificate"]["iteration_count"] == 2


@pytest.mark.parametrize("strncpy", (False, True))
def test_session_mints_counted_loop_permit_and_transcript(strncpy: bool) -> None:
    block = _block(strncpy=strncpy)
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_registers(block),
    )
    certificate = session.bind_pending_counted_loop_certificate(block)
    response = answer_write_block_request(
        request, block, counted_loop_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, counted_loop_certificate=certificate,
    )

    assert response.resume_mode == COUNTED_LOOP
    assert response.counted_loop_certificate_sha256 == certificate.certificate_sha256
    assert session.consume_resume_permit(permit) == COUNTED_LOOP
    transcript = session.finish_observed_stop(stopped_rip=block.runtime_end)
    row = transcript.canonical_payload()["transitions"][0]
    assert row["counted_loop_disjoint_certificate"]["iteration_count"] == 0x800


@pytest.mark.parametrize(
    ("rax", "r8"),
    ((0xB00000, 0xB00000), (0xB00002, 0xB00000), (0xB00000, 0xB00003)),
)
def test_rejects_nonterminating_or_nonexact_bounds(rax: int, r8: int) -> None:
    block = _block()
    with pytest.raises(AsanCountedLoopError):
        bind_asan_counted_loop_disjoint_certificate(
            block, _registers(block, rax=rax, r8=r8), _Plan(),
        )


def test_rejects_any_protected_slot_overlap() -> None:
    block = _block()
    with pytest.raises(AsanCountedLoopError, match="overlaps"):
        bind_asan_counted_loop_disjoint_certificate(
            block,
            _registers(block, rax=0xA7FFF0, r8=0xA80010),
            _Plan(),
        )


def test_rejects_wrong_stop_or_mutated_loop() -> None:
    block = _block()
    registers = _registers(block)
    values = list(registers.values)
    values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] += 3
    with pytest.raises(AsanCountedLoopError, match="stopped RIP"):
        bind_asan_counted_loop_disjoint_certificate(
            block, WritePreInstructionRegisters(tuple(values)), _Plan(),
        )

    object.__setattr__(block.classifications[0], "raw_bytes", b"\x90\x90\x90")
    with pytest.raises(AsanCountedLoopError):
        bind_asan_counted_loop_disjoint_certificate(block, registers, _Plan())


def test_binds_exact_loader_observed_cycle_stack_envelope() -> None:
    block = _loader_cycle_block()
    certificate = bind_asan_observed_cycle_disjoint_certificate(
        block, _loader_cycle_registers(block), _Plan(),
    )

    assert is_asan_observed_cycle_candidate(block)
    assert certificate.runtime_cycle_rips == tuple(
        block.load_bias + offset
        for offset in (0xA651, 0xA590, 0xA5C2, 0xA639, 0xA651)
    )
    assert certificate.stack_write_start == 0x7FFEFFC4
    assert certificate.stack_write_end == 0x7FFEFFD0
    assert certificate.local_step_count == 4
    certificate.__post_init__()


def test_loader_observed_cycle_reports_exact_candidate_rejection() -> None:
    block = _loader_cycle_block()
    object.__setattr__(block, "virtual_end", block.virtual_end + 1)

    assert asan_observed_cycle_candidate_rejection(block) == "virtual_end"
    assert not is_asan_observed_cycle_candidate(block)


def test_loader_observed_cycle_rejects_slot_overlap() -> None:
    block = _loader_cycle_block()

    class OverlapPlan(_Plan):
        registrations = tuple(
            type(
                "Registration", (),
                {"runtime_slot_address": 0x7FFEFFC8 + index * 8},
            )()
            for index in range(11)
        )

    with pytest.raises(AsanObservedCycleError, match="exactly bounded"):
        bind_asan_observed_cycle_disjoint_certificate(
            block, _loader_cycle_registers(block), OverlapPlan(),
        )


@pytest.mark.parametrize(
    ("rbp", "rsp"),
    ((0x30, 1), (0x7FFF0000, 0x7FFF0000), (0x80000000, 0x7FFE0000)),
)
def test_loader_observed_cycle_rejects_nonstack_bounds(
    rbp: int, rsp: int,
) -> None:
    block = _loader_cycle_block()
    with pytest.raises(AsanObservedCycleError, match="exactly bounded"):
        bind_asan_observed_cycle_disjoint_certificate(
            block, _loader_cycle_registers(block, rbp=rbp, rsp=rsp), _Plan(),
        )


@pytest.mark.parametrize(
    ("rbp", "rsp", "reason"),
    (
        (0x30, 1, "stack_underflow"),
        (0x7FFF0000, 0x7FFF0000, "stack_order"),
        (0x80000000, 0x7FFE0000, "stack_distance"),
    ),
)
def test_loader_observed_cycle_reports_certificate_rejection(
    rbp: int, rsp: int, reason: str,
) -> None:
    block = _loader_cycle_block()
    assert asan_observed_cycle_certificate_rejection(
        block,
        _loader_cycle_registers(block, rbp=rbp, rsp=rsp),
        _Plan(),
    ) == reason


def test_loader_observed_cycle_reports_entry_semantic_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = _loader_cycle_block()
    assert asan_observed_cycle_entry_rejection(block) is None
    monkeypatch.setattr(
        observed_cycle,
        "_ENTRY_ROWS",
        (
            (b"\xf6\x05\x48\xd4\x02\x00\x08", "test", "different"),
            (b"\x0f\x84\x32\xff\xff\xff", "je", None),
        ),
    )

    assert asan_observed_cycle_entry_rejection(block) == "row_0_operands"
    assert asan_observed_cycle_certificate_rejection(
        block, _loader_cycle_registers(block), _Plan(),
    ) == "entry_row_0_operands"


def test_loader_observed_cycle_rejects_source_or_certificate_drift() -> None:
    block = _loader_cycle_block()
    certificate = bind_asan_observed_cycle_disjoint_certificate(
        block, _loader_cycle_registers(block), _Plan(),
    )

    object.__setattr__(certificate, "local_step_count", 3)
    with pytest.raises(ValueError, match="certificate is malformed"):
        certificate.__post_init__()

    block = _loader_cycle_block()
    object.__setattr__(block._source_result.request, "elf_sha256", "4" * 64)
    assert not is_asan_observed_cycle_candidate(block)
    with pytest.raises(AsanObservedCycleError, match="entry block is stale"):
        bind_asan_observed_cycle_disjoint_certificate(
            block, _loader_cycle_registers(block), _Plan(),
        )


def test_loader_observed_cycle_mints_protocol_permit_and_transcript() -> None:
    block = _loader_cycle_block()
    plan = _Plan()
    session = WriteTraceProtocolSession(
        session_nonce=NONCE, tracee_pid=4242,
        monitor_plan=plan, whole_interval_bound=True,
    )
    request = session.begin_stopped_block(
        stopped_rip=block.runtime_start,
        object_index=block.object_index,
        load_bias=block.load_bias,
        virtual_start=block.virtual_start,
        virtual_end=block.virtual_end,
        decoder_request_sha256=block.decoder_request_sha256,
        pre_instruction_registers=_loader_cycle_registers(block),
    )
    certificate = session.bind_pending_observed_cycle_certificate(block)
    response = answer_write_block_request(
        request, block, observed_cycle_certificate=certificate,
    )
    permit = session.accept_response(
        response, block, observed_cycle_certificate=certificate,
    )

    assert response.resume_mode == OBSERVED_CYCLE
    assert response.runtime_end == block.runtime_end
    assert (
        response.observed_cycle_certificate_sha256
        == certificate.certificate_sha256
    )
    assert session.consume_resume_permit(permit) == OBSERVED_CYCLE
    transcript = session.finish_observed_stop(
        stopped_rip=block.runtime_start,
    )
    row = transcript.canonical_payload()["transitions"][0]
    assert row["observed_cycle_disjoint_certificate"]["local_step_count"] == 4
