"""Exact-source tests for the loader dynamic-entry block candidate."""

from __future__ import annotations

import hashlib

from src.verification import forward_edge_tool_runner as tool_runner
from src.verification.forward_edge_asan_interceptor_write_block import (
    bind_asan_interceptor_write_block,
)
from src.verification import forward_edge_asan_loader_entry_block as policy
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


_TOOLS = ToolVersions(
    "GNU readelf 2.42",
    "GNU objdump 2.42",
    "GNU nm 2.42",
)


def _candidate_block(
    *, rows, start: int, end: int, target: int, terminator: str,
    digest: str = policy.LOADER_ELF_SHA256,
    corrupt_index: int | None = None,
):
    instructions = []
    for index, (offset, raw, mnemonic, operands) in enumerate(
        rows
    ):
        observed_raw = (
            bytes([raw[0] ^ 1]) + raw[1:]
            if index == corrupt_index else raw
        )
        address = start + offset
        end = address + len(observed_raw)
        instructions.append(ExactDecodedInstruction(
            address,
            observed_raw,
            mnemonic,
            "" if operands is None else operands,
            0,
            terminator if index == len(rows) - 1 else "none",
            end if index == len(rows) - 1 and terminator == "conditional"
            else None if index == len(rows) - 1 else end,
            target if index == len(rows) - 1 else None,
            "candidate"
            if index == len(rows) - 1 else "none",
            hashlib.sha256(observed_raw).hexdigest(),
        ))
    span = ExactSpan(start, end)
    decoded = ExactDecodedSpan(
        span,
        tuple(instructions),
        hashlib.sha256(
            b"".join(row.raw_bytes for row in instructions)
        ).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        1,
        "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        digest,
        "ET_DYN",
        (span,),
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64,
        _TOOLS,
        digest,
        "ET_DYN",
        (ExecutableSegment(0x1000, 0x22000, 0, 0x22000, "RE", 0x1000),),
        (decoded,),
    )
    result = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN,
        request,
        manifest,
    )
    return bind_asan_interceptor_write_block(
        result,
        load_bias=0x7F0000000000,
    )


def _block(*, digest: str = policy.LOADER_ELF_SHA256,
           target: int = policy.LOADER_ENTRY_TARGET,
           corrupt_index: int | None = None):
    return _candidate_block(
        rows=policy.LOADER_ENTRY_ROWS,
        start=policy.LOADER_ENTRY_START,
        end=policy.LOADER_ENTRY_END,
        target=target,
        terminator="conditional",
        digest=digest,
        corrupt_index=corrupt_index,
    )


def _prologue_block(*, digest: str = policy.LOADER_ELF_SHA256,
                    target: int = policy.LOADER_PROLOGUE_TARGET,
                    corrupt_index: int | None = None):
    return _candidate_block(
        rows=policy.LOADER_PROLOGUE_ROWS,
        start=policy.LOADER_PROLOGUE_START,
        end=policy.LOADER_PROLOGUE_END,
        target=target,
        terminator="jump_direct",
        digest=digest,
        corrupt_index=corrupt_index,
    )


def _table_write_block(*, digest: str = policy.LOADER_ELF_SHA256,
                       target: int = policy.LOADER_TABLE_WRITE_TARGET,
                       corrupt_index: int | None = None):
    return _candidate_block(
        rows=policy.LOADER_TABLE_WRITE_ROWS,
        start=policy.LOADER_TABLE_WRITE_START,
        end=policy.LOADER_TABLE_WRITE_END,
        target=target,
        terminator="conditional",
        digest=digest,
        corrupt_index=corrupt_index,
    )


def test_loader_entry_candidate_pins_exact_source_and_cfg() -> None:
    assert policy.is_loader_entry_prewatch_disjoint_candidate(_block()) is True
    assert policy.is_loader_entry_prewatch_disjoint_candidate(
        _block(digest="0" * 64)
    ) is False
    assert policy.is_loader_entry_prewatch_disjoint_candidate(
        _block(target=policy.LOADER_ENTRY_TARGET + 1)
    ) is False
    assert policy.is_loader_entry_prewatch_disjoint_candidate(
        _block(corrupt_index=0)
    ) is False
    assert policy.is_loader_entry_prewatch_disjoint_candidate(object()) is False


def test_loader_prologue_candidate_pins_exact_source_and_cfg() -> None:
    assert policy.is_loader_prologue_prewatch_disjoint_candidate(
        _prologue_block()
    ) is True
    assert policy.is_loader_prologue_prewatch_disjoint_candidate(
        _prologue_block(digest="0" * 64)
    ) is False
    assert policy.is_loader_prologue_prewatch_disjoint_candidate(
        _prologue_block(target=policy.LOADER_PROLOGUE_TARGET + 1)
    ) is False
    assert policy.is_loader_prologue_prewatch_disjoint_candidate(
        _prologue_block(corrupt_index=0)
    ) is False
    assert policy.is_loader_prologue_prewatch_disjoint_candidate(object()) is False


def test_loader_table_write_candidate_pins_exact_source_and_cfg() -> None:
    assert policy.is_loader_table_write_prewatch_disjoint_candidate(
        _table_write_block()
    ) is True
    assert policy.is_loader_table_write_prewatch_disjoint_candidate(
        _table_write_block(digest="0" * 64)
    ) is False
    assert policy.is_loader_table_write_prewatch_disjoint_candidate(
        _table_write_block(target=policy.LOADER_TABLE_WRITE_TARGET + 1)
    ) is False
    assert policy.is_loader_table_write_prewatch_disjoint_candidate(
        _table_write_block(corrupt_index=0)
    ) is False
    assert policy.is_loader_table_write_prewatch_disjoint_candidate(
        object()
    ) is False
