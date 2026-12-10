"""Tests for immutable decode to ASan write-block binding."""

from __future__ import annotations

import hashlib

import pytest

from src.verification import forward_edge_tool_runner as tool_runner
from src.verification.forward_edge_asan_interceptor_write_block import (
    WriteBlockClassificationError,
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


TOOLS = ToolVersions(
    "GNU readelf 2.42",
    "GNU objdump 2.42",
    "GNU nm 2.42",
)
IMAGE = "sha256:" + "1" * 64
ELF_SHA256 = "2" * 64


def _instruction(
    address: int,
    raw: bytes,
    mnemonic: str,
    operands: str,
    terminator: str,
) -> ExactDecodedInstruction:
    return ExactDecodedInstruction(
        address,
        raw,
        mnemonic,
        operands,
        8 if terminator == "ret" else 0,
        terminator,
        address + len(raw) if terminator == "none" else None,
        None,
        "none",
        hashlib.sha256(raw).hexdigest(),
    )


def _result(
    instructions: tuple[ExactDecodedInstruction, ...],
) -> ImmutableObjectDecodeResult:
    span = ExactSpan(instructions[0].address, instructions[-1].end_rip)
    decoded = ExactDecodedSpan(
        span,
        instructions,
        hashlib.sha256(
            b"".join(row.raw_bytes for row in instructions)
        ).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        3,
        "/usr/lib/libasan.so.8",
        ELF_SHA256,
        "ET_DYN",
        (span,),
    )
    manifest = ExactSpanManifest(
        IMAGE,
        TOOLS,
        ELF_SHA256,
        "ET_DYN",
        (ExecutableSegment(0x1000, 0x1000, 0, 0x1000, "RE", 0x1000),),
        (decoded,),
    )
    return ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN,
        request,
        manifest,
    )


def test_store_free_block_selects_singleblock_and_binds_runtime_addresses() -> None:
    result = _result((
        _instruction(0x1100, b"\x48\x89\xd8", "mov", "rax,rbx", "none"),
        _instruction(0x1103, b"\xc3", "ret", "", "ret"),
    ))
    block = bind_asan_interceptor_write_block(result, load_bias=0x7F0000000000)

    assert block.requires_single_step is False
    assert block.runtime_start == 0x7F0000001100
    assert block.runtime_end == 0x7F0000001104
    assert block.decoder_request_sha256 == result.request_sha256
    assert tuple(row.address for row in block.classifications) == (
        0x7F0000001100,
        0x7F0000001103,
    )
    assert block.canonical_bytes()


def test_one_memory_store_forces_whole_block_to_single_step() -> None:
    result = _result((
        _instruction(
            0x1100,
            b"\x48\x89\x03",
            "mov",
            "QWORD PTR [rbx],rax",
            "none",
        ),
        _instruction(0x1103, b"\xc3", "ret", "", "ret"),
    ))
    block = bind_asan_interceptor_write_block(result, load_bias=0)

    assert block.requires_single_step is True
    assert block.classifications[0].reason == "explicit_memory_destination"


def test_rejects_partial_or_multiblock_decode() -> None:
    partial = _result((
        _instruction(0x1100, b"\x90", "nop", "", "none"),
    ))
    with pytest.raises(
        WriteBlockClassificationError,
        match="complete basic block",
    ):
        bind_asan_interceptor_write_block(partial, load_bias=0)

    internal_ret = _result((
        _instruction(0x1100, b"\xc3", "ret", "", "ret"),
        _instruction(0x1101, b"\xc3", "ret", "", "ret"),
    ))
    with pytest.raises(
        WriteBlockClassificationError,
        match="complete basic block",
    ):
        bind_asan_interceptor_write_block(internal_ret, load_bias=0)


def test_rejects_overflow_and_stale_bound_state() -> None:
    result = _result((
        _instruction(0x1100, b"\xc3", "ret", "", "ret"),
    ))
    with pytest.raises(WriteBlockClassificationError, match="exceeds uint64"):
        bind_asan_interceptor_write_block(result, load_bias=(1 << 64) - 1)

    block = bind_asan_interceptor_write_block(result, load_bias=0)
    object.__setattr__(block, "requires_single_step", True)
    with pytest.raises(WriteBlockClassificationError, match="stale"):
        block.canonical_bytes()

    block = bind_asan_interceptor_write_block(result, load_bias=0)
    object.__setattr__(block, "block_sha256", "0" * 64)
    with pytest.raises(WriteBlockClassificationError, match="stale"):
        block.canonical_bytes()
