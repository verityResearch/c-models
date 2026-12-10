"""Authenticate exact finite runtime loops for bounded continuation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re

from .forward_edge_asan_interceptor_write_block import AsanInterceptorWriteBlock
from .forward_edge_asan_interceptor_write_protocol import (
    PRE_INSTRUCTION_REGISTER_NAMES,
    WritePreInstructionRegisters,
)


SCHEMA_VERSION = 8
BACKEND = "asan-counted-loop-disjoint-certificate-x86_64-v8"
_DOMAIN = b"c-models/asan-counted-loop-disjoint-certificate/v8\0"
_TOKEN = object()
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1
_SLOT_BYTES = 8
_MEMSET_ROWS = (
    (b"\x40\x88\x38", "mov", "BYTE PTR [rax],dil"),
    (b"\x48\x83\xc0\x02", "add", "rax,0x2"),
    (b"\x40\x88\x78\xff", "mov", "BYTE PTR [rax-0x1],dil"),
    (b"\x4c\x39\xc0", "cmp", "rax,r8"),
    (b"\x75\xf0", "jne", None),
)
_STRNCPY_ZERO_FILL_ROWS = (
    (b"\xc6\x00\x00", "mov", "BYTE PTR [rax],0x0"),
    (b"\x48\x83\xc0\x02", "add", "rax,0x2"),
    (b"\xc6\x40\xff\x00", "mov", "BYTE PTR [rax-0x1],0x0"),
    (b"\x48\x39\xd0", "cmp", "rax,rdx"),
    (b"\x75\xf0", "jne", None),
)
_EXACT_PATTERNS = (
    (_MEMSET_ROWS, "r8"),
    (_STRNCPY_ZERO_FILL_ROWS, "rdx"),
)
_EXACT_OFFSETS = (0, 3, 7, 11, 14)
_IOCTL_SORT_ELF_SHA256 = (
    "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
)
_IOCTL_SORT_START = 0x42A821
_IOCTL_SORT_BLOCK_END = 0x42A82C
_IOCTL_SORT_EXIT = 0x42A8B5
_IOCTL_TABLE_START = 0x55BA40
_IOCTL_TABLE_END = 0x55D980
_IOCTL_SORT_START_ROWS = (
    (b"\x31\xc0", "xor", "eax,eax"),
    (b"\x0f\x29\x26", "movaps", "XMMWORD PTR [rsi],xmm4"),
    (b"\x41\x0f\x29\x02", "movaps", "XMMWORD PTR [r10],xmm0"),
    (b"\xeb\x5d", "jmp", None),
)
_IOCTL_SORT_START_OFFSETS = (0, 2, 5, 9)
_ALLOCATOR_STAGE_START = 0x4D0798
_ALLOCATOR_STAGE_BLOCK_END = 0x4D07A4
_ALLOCATOR_STAGE_COUNT_EXIT = 0x4D07B6
_ALLOCATOR_STAGE_BOUND_EXIT = 0x4D0920
_ALLOCATOR_STAGE_CAPACITY = 48
_ALLOCATOR_STAGE_ROWS = (
    (b"\x4d\x01\xd4", "add", "r12,r10"),
    (b"\x4d\x39\xdc", "cmp", "r12,r11"),
    (b"\x0f\x83\x7c\x01\x00\x00", "jae", None),
)
_ALLOCATOR_STAGE_OFFSETS = (0, 3, 6)
_ALLOCATOR_APPEND_START = 0x4D07D0
_ALLOCATOR_APPEND_BLOCK_END = 0x4D07DD
_ALLOCATOR_APPEND_STACK_EXIT = 0x4D0908
_ALLOCATOR_APPEND_COUNT_EXIT = 0x4D07F6
_ALLOCATOR_APPEND_ROWS = (
    (b"\x48\x83\xc3\x08", "add", "rbx,0x8"),
    (b"\x4c\x39\xc3", "cmp", "rbx,r8"),
    (b"\x0f\x84\x2b\x01\x00\x00", "je", None),
)
_ALLOCATOR_APPEND_OFFSETS = (0, 4, 7)
_LOADER_BITMAP_ELF_SHA256 = (
    "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
)
_LOADER_BITMAP_START = 0xF428
_LOADER_BITMAP_BLOCK_END = 0xF42C
_LOADER_BITMAP_EXIT = 0xF438
_LOADER_BITMAP_START_ROWS = (
    (b"\xa8\x01", "test", "al,0x1"),
    (b"\x74\x03", "je", None),
)
_LOADER_BITMAP_START_OFFSETS = (0, 2)
_LOADER_HASH_START = 0xB120
_LOADER_HASH_BLOCK_END = 0xB12C
_LOADER_HASH_EVEN_EXIT = 0xB148
_LOADER_HASH_ODD_EXIT = 0xB350
_LOADER_HASH_READ_CAP = 4096
_LOADER_HASH_START_ROWS = (
    (b"\x0f\xb6\x51\x01", "movzx", "edx,BYTE PTR [rcx+0x1]"),
    (b"\x85\xd2", "test", "edx,edx"),
    (b"\x0f\x84\x24\x02\x00\x00", "je", None),
)
_LOADER_HASH_START_OFFSETS = (0, 4, 6)
_LOADER_SEARCH_START = 0xA870
_LOADER_SEARCH_BLOCK_END = 0xA87C
_LOADER_SEARCH_MATCH_EXIT = 0xA888
_LOADER_SEARCH_TAG_EXIT = 0xA970
_LOADER_SEARCH_READ_CAP = 4096
_LOADER_SEARCH_MAX_CURSOR = _UINT64_MAX - _LOADER_SEARCH_READ_CAP - 3
# Profile15 showed the stopped-memory snapshot costs more than the few branch
# stops it removes.  Keep the exact parser/revalidator for retained transcript
# compatibility, but do not select new live candidates.
_LOADER_SEARCH_ENABLED = False
_LOADER_SEARCH_START_ROWS = (
    (b"\x49\x83\xc6\x04", "add", "r14,0x4"),
    (b"\xa8\x01", "test", "al,0x1"),
    (b"\x0f\x85\xf4\x00\x00\x00", "jne", None),
)
_LOADER_SEARCH_START_OFFSETS = (0, 4, 6)


class AsanCountedLoopError(RuntimeError):
    """The stopped block cannot authorize exact counted-loop continuation."""


def is_asan_counted_loop_candidate(block: object) -> bool:
    """Cheap shape filter; never grants a permit or replaces full binding."""

    if type(block) is not AsanInterceptorWriteBlock:
        return False
    try:
        rows = block.classifications
        start = block.runtime_start
        zero_fill = bool(
            type(rows) is tuple
            and len(rows) == len(_MEMSET_ROWS)
            and block.runtime_end - start == 0x10
            and any(
                tuple(row.raw_bytes for row in rows)
                == tuple(raw for raw, _mnemonic, _operands in pattern)
                for pattern, _end_register in _EXACT_PATTERNS
            )
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _EXACT_OFFSETS)
        )
        ioctl_sort = bool(
            type(rows) is tuple
            and len(rows) == len(_IOCTL_SORT_START_ROWS)
            and block.load_bias == 0
            and block.virtual_start == _IOCTL_SORT_START
            and block.virtual_end == _IOCTL_SORT_BLOCK_END
            and block.runtime_start == _IOCTL_SORT_START
            and block.runtime_end == _IOCTL_SORT_BLOCK_END
            and block._source_result.request.elf_sha256
            == _IOCTL_SORT_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _IOCTL_SORT_START_ROWS)
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _IOCTL_SORT_START_OFFSETS)
        )
        allocator_stage = bool(
            type(rows) is tuple
            and len(rows) == len(_ALLOCATOR_STAGE_ROWS)
            and block.load_bias == 0
            and block.virtual_start == _ALLOCATOR_STAGE_START
            and block.virtual_end == _ALLOCATOR_STAGE_BLOCK_END
            and block.runtime_start == _ALLOCATOR_STAGE_START
            and block.runtime_end == _ALLOCATOR_STAGE_BLOCK_END
            and block._source_result.request.elf_sha256
            == _IOCTL_SORT_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _ALLOCATOR_STAGE_ROWS)
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _ALLOCATOR_STAGE_OFFSETS)
        )
        allocator_append = bool(
            type(rows) is tuple
            and len(rows) == len(_ALLOCATOR_APPEND_ROWS)
            and block.load_bias == 0
            and block.virtual_start == _ALLOCATOR_APPEND_START
            and block.virtual_end == _ALLOCATOR_APPEND_BLOCK_END
            and block.runtime_start == _ALLOCATOR_APPEND_START
            and block.runtime_end == _ALLOCATOR_APPEND_BLOCK_END
            and block._source_result.request.elf_sha256
            == _IOCTL_SORT_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _ALLOCATOR_APPEND_ROWS)
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _ALLOCATOR_APPEND_OFFSETS)
        )
        loader_bitmap = bool(
            type(rows) is tuple
            and len(rows) == len(_LOADER_BITMAP_START_ROWS)
            and block.object_index == 1
            and block.load_bias > 0
            and block.virtual_start == _LOADER_BITMAP_START
            and block.virtual_end == _LOADER_BITMAP_BLOCK_END
            and block.runtime_start == block.load_bias + _LOADER_BITMAP_START
            and block.runtime_end == block.load_bias + _LOADER_BITMAP_BLOCK_END
            and block._source_result.request.elf_sha256
            == _LOADER_BITMAP_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _LOADER_BITMAP_START_ROWS)
            and tuple(row.address for row in rows)
            == tuple(
                start + offset for offset in _LOADER_BITMAP_START_OFFSETS
            )
        )
        loader_hash = bool(
            type(rows) is tuple
            and len(rows) == len(_LOADER_HASH_START_ROWS)
            and block.object_index == 1
            and block.load_bias > 0
            and block.virtual_start == _LOADER_HASH_START
            and block.virtual_end == _LOADER_HASH_BLOCK_END
            and block.runtime_start == block.load_bias + _LOADER_HASH_START
            and block.runtime_end == block.load_bias + _LOADER_HASH_BLOCK_END
            and block._source_result.request.elf_sha256
            == _LOADER_BITMAP_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _LOADER_HASH_START_ROWS)
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _LOADER_HASH_START_OFFSETS)
        )
        loader_search = bool(
            type(rows) is tuple
            and len(rows) == len(_LOADER_SEARCH_START_ROWS)
            and block.object_index == 1
            and block.load_bias > 0
            and block.virtual_start == _LOADER_SEARCH_START
            and block.virtual_end == _LOADER_SEARCH_BLOCK_END
            and block.runtime_start == block.load_bias + _LOADER_SEARCH_START
            and block.runtime_end == block.load_bias + _LOADER_SEARCH_BLOCK_END
            and block._source_result.request.elf_sha256
            == _LOADER_BITMAP_ELF_SHA256
            and tuple(row.raw_bytes for row in rows)
            == tuple(raw for raw, _mnemonic, _operands in _LOADER_SEARCH_START_ROWS)
            and tuple(row.address for row in rows)
            == tuple(start + offset for offset in _LOADER_SEARCH_START_OFFSETS)
        )
        return (
            zero_fill or ioctl_sort or allocator_stage or allocator_append
            or loader_bitmap or loader_hash
            or (_LOADER_SEARCH_ENABLED and loader_search)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _canonical(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")


def _register(registers: WritePreInstructionRegisters, name: str) -> int:
    return registers.values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)]


def _loop_pattern(
    block: AsanInterceptorWriteBlock,
) -> tuple[tuple[tuple[bytes, str, str | None], ...], str]:
    rows = block.classifications
    for pattern, end_register in _EXACT_PATTERNS:
        if tuple(row.raw_bytes for row in rows) == tuple(
            raw for raw, _mnemonic, _operands in pattern
        ):
            return pattern, end_register
    raise AsanCountedLoopError("counted-loop bytes or control flow differ")


def _is_ioctl_sort(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.load_bias == 0
        and block.virtual_start == _IOCTL_SORT_START
        and block.virtual_end == _IOCTL_SORT_BLOCK_END
        and block.runtime_start == _IOCTL_SORT_START
        and block.runtime_end == _IOCTL_SORT_BLOCK_END
        and block._source_result.request.elf_sha256 == _IOCTL_SORT_ELF_SHA256
    )


def _is_allocator_stage(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.load_bias == 0
        and block.virtual_start == _ALLOCATOR_STAGE_START
        and block.virtual_end == _ALLOCATOR_STAGE_BLOCK_END
        and block.runtime_start == _ALLOCATOR_STAGE_START
        and block.runtime_end == _ALLOCATOR_STAGE_BLOCK_END
        and block._source_result.request.elf_sha256 == _IOCTL_SORT_ELF_SHA256
    )


def _is_allocator_append(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.load_bias == 0
        and block.virtual_start == _ALLOCATOR_APPEND_START
        and block.virtual_end == _ALLOCATOR_APPEND_BLOCK_END
        and block.runtime_start == _ALLOCATOR_APPEND_START
        and block.runtime_end == _ALLOCATOR_APPEND_BLOCK_END
        and block._source_result.request.elf_sha256 == _IOCTL_SORT_ELF_SHA256
    )


def _is_loader_bitmap(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.object_index == 1
        and block.load_bias > 0
        and block.virtual_start == _LOADER_BITMAP_START
        and block.virtual_end == _LOADER_BITMAP_BLOCK_END
        and block.runtime_start == block.load_bias + _LOADER_BITMAP_START
        and block.runtime_end == block.load_bias + _LOADER_BITMAP_BLOCK_END
        and block._source_result.request.elf_sha256
        == _LOADER_BITMAP_ELF_SHA256
    )


def _is_loader_hash(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.object_index == 1
        and block.load_bias > 0
        and block.virtual_start == _LOADER_HASH_START
        and block.virtual_end == _LOADER_HASH_BLOCK_END
        and block.runtime_start == block.load_bias + _LOADER_HASH_START
        and block.runtime_end == block.load_bias + _LOADER_HASH_BLOCK_END
        and block._source_result.request.elf_sha256
        == _LOADER_BITMAP_ELF_SHA256
    )


def _is_loader_search(block: AsanInterceptorWriteBlock) -> bool:
    return bool(
        block.object_index == 1
        and block.load_bias > 0
        and block.virtual_start == _LOADER_SEARCH_START
        and block.virtual_end == _LOADER_SEARCH_BLOCK_END
        and block.runtime_start == block.load_bias + _LOADER_SEARCH_START
        and block.runtime_end == block.load_bias + _LOADER_SEARCH_BLOCK_END
        and block._source_result.request.elf_sha256
        == _LOADER_BITMAP_ELF_SHA256
    )


def _loader_search_result(
    registers: WritePreInstructionRegisters, entry_memory: bytes,
) -> tuple[int, int]:
    """Return exact iteration count and virtual exit for pinned search loop."""

    eax = _register(registers, "rax") & 0xFFFFFFFF
    key = _register(registers, "r12") & 0xFFFFFFFF
    iterations = 1
    if eax & 1:
        return iterations, _LOADER_SEARCH_TAG_EXIT
    for offset in range(0, len(entry_memory), 4):
        eax = int.from_bytes(entry_memory[offset:offset + 4], "little")
        if ((eax ^ key) >> 1) == 0:
            return iterations, _LOADER_SEARCH_MATCH_EXIT
        iterations += 1
        if eax & 1:
            return iterations, _LOADER_SEARCH_TAG_EXIT
    raise AsanCountedLoopError("loader search-loop snapshot has no finite exit")


def counted_loop_entry_memory_span(
    block: AsanInterceptorWriteBlock,
    registers: WritePreInstructionRegisters,
) -> tuple[int, int] | None:
    """Return exact live-memory input required by one candidate, if any."""

    try:
        if _is_loader_hash(block):
            rcx = _register(registers, "rcx")
            if not 0 < rcx <= _UINT64_MAX - _LOADER_HASH_READ_CAP:
                raise AsanCountedLoopError(
                    "loader hash-loop read address overflows"
                )
            return rcx + 1, _LOADER_HASH_READ_CAP
        if _is_loader_search(block):
            r14 = _register(registers, "r14")
            if not 0 < r14 <= _LOADER_SEARCH_MAX_CURSOR:
                raise AsanCountedLoopError(
                    "loader search-loop read address overflows"
                )
            return r14 + 4, _LOADER_SEARCH_READ_CAP
        if not _is_allocator_append(block):
            return None
        rdx = _register(registers, "rdx")
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise AsanCountedLoopError(
            "counted-loop entry memory inputs differ"
        ) from exc
    if not 0 < rdx <= _UINT64_MAX - 8:
        raise AsanCountedLoopError("allocator append count address overflows")
    return rdx + 8, 8


def _protected_spans(plan: object) -> tuple[tuple[int, int], ...]:
    try:
        state = plan.canonical_bytes()
        digest = plan.plan_sha256
        registrations = plan.registrations
        spans = tuple(sorted(
            (row.runtime_slot_address, row.runtime_slot_address + _SLOT_BYTES)
            for row in registrations
        ))
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise AsanCountedLoopError("counted-loop monitor plan is stale") from exc
    if (
        type(state) is not bytes or not state
        or type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None
        or type(registrations) is not tuple or len(registrations) != 11
        or len(spans) != 11
        or any(not 0 < start < end <= 1 << 64 for start, end in spans)
        or any(left[1] > right[0] for left, right in zip(spans, spans[1:]))
    ):
        raise AsanCountedLoopError("counted-loop monitor plan differs")
    return spans


def _validate_loop(block: AsanInterceptorWriteBlock) -> None:
    try:
        block.canonical_bytes()
        rows = block.classifications
        decoded = block._source_result.manifest.decoded_spans[0].instructions
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise AsanCountedLoopError("counted-loop block is stale") from exc
    if _is_ioctl_sort(block):
        if (
            len(rows) != len(_IOCTL_SORT_START_ROWS)
            or len(decoded) != len(_IOCTL_SORT_START_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _IOCTL_SORT_START_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "jump_direct"
            or decoded[-1].direct_target_rip != 0x42A889
            or tuple(row.address for row in rows)
            != tuple(
                _IOCTL_SORT_START + offset
                for offset in _IOCTL_SORT_START_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "ioctl counted-region bytes or control flow differ"
            )
        return
    if _is_allocator_stage(block):
        if (
            len(rows) != len(_ALLOCATOR_STAGE_ROWS)
            or len(decoded) != len(_ALLOCATOR_STAGE_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _ALLOCATOR_STAGE_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "conditional"
            or decoded[-1].direct_target_rip != _ALLOCATOR_STAGE_BOUND_EXIT
            or decoded[-1].fallthrough_rip != _ALLOCATOR_STAGE_BLOCK_END
            or tuple(row.address for row in rows)
            != tuple(
                _ALLOCATOR_STAGE_START + offset
                for offset in _ALLOCATOR_STAGE_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "allocator staging-region bytes or control flow differ"
            )
        return
    if _is_allocator_append(block):
        if (
            len(rows) != len(_ALLOCATOR_APPEND_ROWS)
            or len(decoded) != len(_ALLOCATOR_APPEND_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _ALLOCATOR_APPEND_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "conditional"
            or decoded[-1].direct_target_rip != _ALLOCATOR_APPEND_STACK_EXIT
            or decoded[-1].fallthrough_rip != _ALLOCATOR_APPEND_BLOCK_END
            or tuple(row.address for row in rows)
            != tuple(
                _ALLOCATOR_APPEND_START + offset
                for offset in _ALLOCATOR_APPEND_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "allocator append-region bytes or control flow differ"
            )
        return
    if _is_loader_bitmap(block):
        if (
            len(rows) != len(_LOADER_BITMAP_START_ROWS)
            or len(decoded) != len(_LOADER_BITMAP_START_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _LOADER_BITMAP_START_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "conditional"
            or decoded[-1].direct_target_rip != 0xF42F
            or decoded[-1].fallthrough_rip != _LOADER_BITMAP_BLOCK_END
            or tuple(row.address for row in rows)
            != tuple(
                block.runtime_start + offset
                for offset in _LOADER_BITMAP_START_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "loader bitmap-loop bytes or control flow differ"
            )
        return
    if _is_loader_hash(block):
        if (
            len(rows) != len(_LOADER_HASH_START_ROWS)
            or len(decoded) != len(_LOADER_HASH_START_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _LOADER_HASH_START_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "conditional"
            or decoded[-1].direct_target_rip != _LOADER_HASH_ODD_EXIT
            or decoded[-1].fallthrough_rip != _LOADER_HASH_BLOCK_END
            or tuple(row.address for row in rows)
            != tuple(
                block.runtime_start + offset
                for offset in _LOADER_HASH_START_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "loader hash-loop bytes or control flow differ"
            )
        return
    if _is_loader_search(block):
        if (
            len(rows) != len(_LOADER_SEARCH_START_ROWS)
            or len(decoded) != len(_LOADER_SEARCH_START_ROWS)
            or any(
                row.raw_bytes != raw or row.mnemonic != mnemonic
                or (operands is not None and row.operands != operands)
                for row, (raw, mnemonic, operands) in zip(
                    rows, _LOADER_SEARCH_START_ROWS, strict=True
                )
            )
            or decoded[-1].terminator != "conditional"
            or decoded[-1].direct_target_rip != _LOADER_SEARCH_TAG_EXIT
            or decoded[-1].fallthrough_rip != _LOADER_SEARCH_BLOCK_END
            or tuple(row.address for row in rows)
            != tuple(
                block.runtime_start + offset
                for offset in _LOADER_SEARCH_START_OFFSETS
            )
        ):
            raise AsanCountedLoopError(
                "loader search-loop bytes or control flow differ"
            )
        return
    pattern, _end_register = _loop_pattern(block)
    if (
        len(rows) != len(pattern) or len(decoded) != len(pattern)
        or block.runtime_end - block.runtime_start != 0x10
        or any(
            row.raw_bytes != raw or row.mnemonic != mnemonic
            or (operands is not None and row.operands != operands)
            for row, (raw, mnemonic, operands) in zip(rows, pattern, strict=True)
        )
        or decoded[-1].terminator != "conditional"
        or decoded[-1].direct_target_rip != decoded[0].address
        or decoded[-1].fallthrough_rip != block.virtual_end
        or tuple(row.address for row in rows)
        != tuple(block.runtime_start + offset for offset in _EXACT_OFFSETS)
    ):
        raise AsanCountedLoopError("counted-loop bytes or control flow differ")


@dataclass(frozen=True, slots=True, init=False)
class AsanCountedLoopDisjointCertificate:
    monitor_plan_sha256: str
    block_sha256: str
    pre_instruction_register_values: tuple[int, ...]
    protected_spans: tuple[tuple[int, int], ...]
    loop_start: int
    loop_exit: int
    write_start: int
    write_end: int
    iteration_count: int
    entry_memory_address: int | None
    entry_memory_hex: str | None
    schema_version: int
    backend: str
    certificate_sha256: str
    _block: AsanInterceptorWriteBlock = field(repr=False, compare=False)
    _registers: WritePreInstructionRegisters = field(repr=False, compare=False)
    _monitor_plan: object = field(repr=False, compare=False)

    def __init__(self, token: object, *, block: AsanInterceptorWriteBlock,
                 registers: WritePreInstructionRegisters, monitor_plan: object,
                 spans: tuple[tuple[int, int], ...],
                 entry_memory: bytes | None = None) -> None:
        if token is not _TOKEN:
            raise TypeError("counted-loop certificate is builder-minted")
        ioctl_sort = _is_ioctl_sort(block)
        if ioctl_sort:
            start = _register(registers, "rsi")
            last = _register(registers, "r10")
            end = last + 16 if last <= _UINT64_MAX - 16 else _UINT64_MAX + 1
            iterations = _register(registers, "rdi")
            loop_exit = _IOCTL_SORT_EXIT
        elif _is_allocator_stage(block):
            rbp = _register(registers, "rbp")
            ordinal = _register(registers, "rbx")
            stride = _register(registers, "r10")
            current = _register(registers, "r12")
            bound = _register(registers, "r11")
            available = _ALLOCATOR_STAGE_CAPACITY - ordinal
            max_stores = (bound - current - 1) // stride
            iterations = min(available, max_stores)
            start = rbp - 0x1C0 + ordinal * 8
            end = start + iterations * 8
            loop_exit = (
                _ALLOCATOR_STAGE_COUNT_EXIT
                if available <= max_stores
                else _ALLOCATOR_STAGE_BOUND_EXIT
            )
        elif _is_allocator_append(block):
            rdx = _register(registers, "rdx")
            count = int.from_bytes(entry_memory or b"", "little")
            limit = _register(registers, "r14")
            available = (
                _register(registers, "r8") - _register(registers, "rbx")
            ) // 8
            remaining = limit - count
            iterations = min(remaining, available - 1)
            start = rdx + 8
            end = rdx + 16 + (count + iterations) * 8
            loop_exit = (
                _ALLOCATOR_APPEND_COUNT_EXIT
                if remaining < available
                else _ALLOCATOR_APPEND_STACK_EXIT
            )
        elif _is_loader_bitmap(block):
            start = _register(registers, "rcx")
            iterations = _register(registers, "rax").bit_length()
            end = start + iterations * 8
            loop_exit = block.load_bias + _LOADER_BITMAP_EXIT
        elif _is_loader_hash(block):
            terminator = (entry_memory or b"").index(0)
            start = 0
            end = 0
            iterations = terminator // 2 + 1
            loop_exit = block.load_bias + (
                _LOADER_HASH_ODD_EXIT
                if terminator % 2 == 0
                else _LOADER_HASH_EVEN_EXIT
            )
        elif _is_loader_search(block):
            iterations, virtual_exit = _loader_search_result(
                registers, entry_memory or b"",
            )
            start = 0
            end = 0
            loop_exit = block.load_bias + virtual_exit
        else:
            start = _register(registers, "rax")
            _pattern, end_register = _loop_pattern(block)
            end = _register(registers, end_register)
            iterations = (end - start) // 2
            loop_exit = block.runtime_end
        values = {
            "monitor_plan_sha256": monitor_plan.plan_sha256,
            "block_sha256": block.block_sha256,
            "pre_instruction_register_values": registers.values,
            "protected_spans": spans,
            "loop_start": block.runtime_start,
            "loop_exit": loop_exit,
            "write_start": start,
            "write_end": end,
            "iteration_count": iterations,
            "entry_memory_address": (
                _register(registers, "rdx") + 8
                if _is_allocator_append(block)
                else _register(registers, "rcx") + 1
                if _is_loader_hash(block)
                else _register(registers, "r14") + 4
                if _is_loader_search(block)
                else None
            ),
            "entry_memory_hex": (
                entry_memory.hex()
                if (
                    _is_allocator_append(block) or _is_loader_hash(block)
                    or _is_loader_search(block)
                ) and entry_memory is not None
                else None
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "_block": block,
            "_registers": registers,
            "_monitor_plan": monitor_plan,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "certificate_sha256", hashlib.sha256(
            _DOMAIN + _canonical(self._payload())
        ).hexdigest())
        self.__post_init__()

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "block_sha256": self.block_sha256,
            "iteration_count": self.iteration_count,
            "entry_memory_address": self.entry_memory_address,
            "entry_memory_hex": self.entry_memory_hex,
            "loop_exit": self.loop_exit,
            "loop_start": self.loop_start,
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "pre_instruction_register_values": list(self.pre_instruction_register_values),
            "protected_spans": [list(row) for row in self.protected_spans],
            "schema_version": self.schema_version,
            "write_end": self.write_end,
            "write_start": self.write_start,
        }

    def __post_init__(self) -> None:
        _validate_loop(self._block)
        self._registers.__post_init__()
        expected_spans = _protected_spans(self._monitor_plan)
        ioctl_sort = _is_ioctl_sort(self._block)
        if ioctl_sort:
            expected_start = _register(self._registers, "rsi")
            last = _register(self._registers, "r10")
            expected_end = (
                last + 16 if last <= _UINT64_MAX - 16 else _UINT64_MAX + 1
            )
            expected_iterations = _register(self._registers, "rdi")
            exact_bounds = (
                expected_start == _IOCTL_TABLE_START
                and 0 < expected_iterations <= (_UINT64_MAX - expected_start) // 16
                and last == expected_start + expected_iterations * 16
                and expected_end <= _IOCTL_TABLE_END
                and self.loop_exit == _IOCTL_SORT_EXIT
            )
        elif _is_allocator_stage(self._block):
            rbp = _register(self._registers, "rbp")
            ordinal = _register(self._registers, "rbx")
            stride = _register(self._registers, "r10")
            current = _register(self._registers, "r12")
            bound = _register(self._registers, "r11")
            scalar_bounds = (
                rbp >= 0x1C0
                and _register(self._registers, "r8") == rbp - 0x40
                and 0 < ordinal < _ALLOCATOR_STAGE_CAPACITY
                and 0 < stride <= _UINT64_MAX
                and current < bound <= _UINT64_MAX
            )
            if scalar_bounds:
                available = _ALLOCATOR_STAGE_CAPACITY - ordinal
                max_stores = (bound - current - 1) // stride
                expected_iterations = min(available, max_stores)
                expected_start = rbp - 0x1C0 + ordinal * 8
                expected_end = expected_start + expected_iterations * 8
                executed_adds = (
                    available if available <= max_stores else max_stores + 1
                )
                expected_exit = (
                    _ALLOCATOR_STAGE_COUNT_EXIT
                    if available <= max_stores
                    else _ALLOCATOR_STAGE_BOUND_EXIT
                )
                exact_bounds = (
                    executed_adds <= (_UINT64_MAX - current) // stride
                    and expected_iterations > 0
                    and self.loop_exit == expected_exit
                )
            else:
                expected_start = self.write_start
                expected_end = self.write_end
                expected_iterations = self.iteration_count
                exact_bounds = False
        elif _is_allocator_append(self._block):
            rbx = _register(self._registers, "rbx")
            r8 = _register(self._registers, "r8")
            rdx = _register(self._registers, "rdx")
            limit = _register(self._registers, "r14")
            memory_ok = (
                type(self.entry_memory_hex) is str
                and len(self.entry_memory_hex) == 16
                and re.fullmatch(r"[0-9a-f]{16}", self.entry_memory_hex)
                is not None
            )
            count = (
                int.from_bytes(bytes.fromhex(self.entry_memory_hex), "little")
                if memory_ok
                else 0
            )
            available = (r8 - rbx) // 8 if rbx < r8 else 0
            remaining = limit - count
            expected_iterations = min(remaining, available - 1)
            expected_start = rdx + 8
            expected_end = rdx + 16 + (count + expected_iterations) * 8
            expected_exit = (
                _ALLOCATOR_APPEND_COUNT_EXIT
                if remaining < available
                else _ALLOCATOR_APPEND_STACK_EXIT
            )
            exact_bounds = (
                self.entry_memory_address == rdx + 8
                and 0 < rdx <= _UINT64_MAX - 8
                and rbx < r8 <= _UINT64_MAX
                and (r8 - rbx) % 8 == 0
                and 0 < count < limit <= (_UINT64_MAX - rdx - 16) // 8
                and available > 1
                and expected_iterations > 0
                and self.loop_exit == expected_exit
            )
        elif _is_loader_bitmap(self._block):
            rax = _register(self._registers, "rax")
            expected_start = _register(self._registers, "rcx")
            expected_iterations = rax.bit_length()
            expected_end = expected_start + expected_iterations * 8
            exact_bounds = (
                0 < rax <= _UINT64_MAX
                and 0 < expected_start <= _UINT64_MAX
                and 0 < expected_iterations <= 64
                and expected_end <= _UINT64_MAX
                and self.loop_exit
                == self._block.load_bias + _LOADER_BITMAP_EXIT
            )
        elif _is_loader_hash(self._block):
            rcx = _register(self._registers, "rcx")
            memory_ok = (
                type(self.entry_memory_hex) is str
                and len(self.entry_memory_hex) == _LOADER_HASH_READ_CAP * 2
                and re.fullmatch(
                    rf"[0-9a-f]{{{_LOADER_HASH_READ_CAP * 2}}}",
                    self.entry_memory_hex,
                ) is not None
            )
            memory = bytes.fromhex(self.entry_memory_hex) if memory_ok else b""
            terminator = memory.find(b"\0")
            expected_start = 0
            expected_end = 0
            expected_iterations = terminator // 2 + 1
            expected_exit = self._block.load_bias + (
                _LOADER_HASH_ODD_EXIT
                if terminator % 2 == 0
                else _LOADER_HASH_EVEN_EXIT
            )
            exact_bounds = (
                self.entry_memory_address == rcx + 1
                and 0 < rcx <= _UINT64_MAX - _LOADER_HASH_READ_CAP
                and terminator >= 0
                and self.loop_exit == expected_exit
            )
        elif _is_loader_search(self._block):
            r14 = _register(self._registers, "r14")
            memory_ok = (
                type(self.entry_memory_hex) is str
                and len(self.entry_memory_hex) == _LOADER_SEARCH_READ_CAP * 2
                and re.fullmatch(
                    rf"[0-9a-f]{{{_LOADER_SEARCH_READ_CAP * 2}}}",
                    self.entry_memory_hex,
                ) is not None
            )
            memory = bytes.fromhex(self.entry_memory_hex) if memory_ok else b""
            try:
                expected_iterations, virtual_exit = _loader_search_result(
                    self._registers, memory,
                )
            except AsanCountedLoopError:
                expected_iterations = 0
                virtual_exit = 0
            expected_start = 0
            expected_end = 0
            exact_bounds = (
                self.entry_memory_address == r14 + 4
                and 0 < r14 <= _LOADER_SEARCH_MAX_CURSOR
                and self.loop_exit == self._block.load_bias + virtual_exit
            )
        else:
            _pattern, end_register = _loop_pattern(self._block)
            expected_start = _register(self._registers, "rax")
            expected_end = _register(self._registers, end_register)
            expected_iterations = (expected_end - expected_start) // 2
            exact_bounds = (
                self.loop_exit == self._block.runtime_end
                and 0 <= expected_start < expected_end <= _UINT64_MAX
                and (expected_end - expected_start) % 2 == 0
            )
        if (
            self.monitor_plan_sha256 != self._monitor_plan.plan_sha256
            or self.block_sha256 != self._block.block_sha256
            or self.pre_instruction_register_values != self._registers.values
            or self.protected_spans != expected_spans
            or self.loop_start != self._block.runtime_start
            or not exact_bounds
            or _register(self._registers, "rip") != self.loop_start
            or self.write_start != expected_start
            or self.write_end != expected_end
            or (
                not (_is_loader_hash(self._block) or _is_loader_search(self._block))
                and not 0 <= self.write_start < self.write_end <= _UINT64_MAX
            )
            or (
                (_is_loader_hash(self._block) or _is_loader_search(self._block))
                and (self.write_start != 0 or self.write_end != 0)
            )
            or self.iteration_count != expected_iterations
            or self.iteration_count <= 0
            or (
                not (
                    _is_allocator_append(self._block)
                    or _is_loader_hash(self._block)
                    or _is_loader_search(self._block)
                )
                and (
                    self.entry_memory_address is not None
                    or self.entry_memory_hex is not None
                )
            )
            or any(self.write_start < end and start < self.write_end
                   for start, end in self.protected_spans)
            or self.schema_version != SCHEMA_VERSION or self.backend != BACKEND
            or _DIGEST_RE.fullmatch(self.certificate_sha256) is None
            or self.certificate_sha256 != hashlib.sha256(
                _DOMAIN + _canonical(self._payload())
            ).hexdigest()
        ):
            raise ValueError("counted-loop disjoint certificate is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "certificate_sha256": self.certificate_sha256}

    def retained_entry_memory(self) -> bytes | None:
        """Return authenticated entry bytes retained for offline revalidation."""

        self.__post_init__()
        return (
            None
            if self.entry_memory_hex is None
            else bytes.fromhex(self.entry_memory_hex)
        )


def bind_asan_counted_loop_disjoint_certificate(
    block: AsanInterceptorWriteBlock,
    registers: WritePreInstructionRegisters,
    monitor_plan: object,
    *,
    entry_memory: bytes | None = None,
) -> AsanCountedLoopDisjointCertificate:
    try:
        _validate_loop(block)
        registers.__post_init__()
        spans = _protected_spans(monitor_plan)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, AsanCountedLoopError):
            raise
        raise AsanCountedLoopError("counted-loop inputs are stale") from exc
    ioctl_sort = _is_ioctl_sort(block)
    if ioctl_sort:
        start = _register(registers, "rsi")
        last = _register(registers, "r10")
        iterations = _register(registers, "rdi")
        if (
            start != _IOCTL_TABLE_START
            or not 0 < iterations <= (_UINT64_MAX - start) // 16
            or last != start + iterations * 16
            or last > _UINT64_MAX - 16
            or last + 16 > _IOCTL_TABLE_END
        ):
            raise AsanCountedLoopError(
                "ioctl counted-region bounds are not exact and finite"
            )
        end = last + 16
    elif _is_allocator_stage(block):
        rbp = _register(registers, "rbp")
        ordinal = _register(registers, "rbx")
        stride = _register(registers, "r10")
        current = _register(registers, "r12")
        bound = _register(registers, "r11")
        if (
            rbp < 0x1C0
            or _register(registers, "r8") != rbp - 0x40
            or not 0 < ordinal < _ALLOCATOR_STAGE_CAPACITY
            or not 0 < stride <= _UINT64_MAX
            or not current < bound <= _UINT64_MAX
        ):
            raise AsanCountedLoopError(
                "allocator staging bounds are not exact and finite"
            )
        available = _ALLOCATOR_STAGE_CAPACITY - ordinal
        max_stores = (bound - current - 1) // stride
        iterations = min(available, max_stores)
        executed_adds = available if available <= max_stores else max_stores + 1
        if (
            iterations <= 0
            or executed_adds > (_UINT64_MAX - current) // stride
        ):
            raise AsanCountedLoopError(
                "allocator staging bounds are not exact and finite"
            )
        start = rbp - 0x1C0 + ordinal * 8
        end = start + iterations * 8
    elif _is_allocator_append(block):
        rbx = _register(registers, "rbx")
        r8 = _register(registers, "r8")
        rdx = _register(registers, "rdx")
        limit = _register(registers, "r14")
        if type(entry_memory) is not bytes or len(entry_memory) != 8:
            raise AsanCountedLoopError(
                "allocator append entry memory is not exact"
            )
        count = int.from_bytes(entry_memory, "little")
        if (
            not 0 < rdx <= _UINT64_MAX - 8
            or not rbx < r8 <= _UINT64_MAX
            or (r8 - rbx) % 8 != 0
            or not 0 < count < limit <= (_UINT64_MAX - rdx - 16) // 8
        ):
            raise AsanCountedLoopError(
                "allocator append bounds are not exact and finite"
            )
        available = (r8 - rbx) // 8
        if available <= 1:
            raise AsanCountedLoopError(
                "allocator append has no complete write iteration"
            )
        remaining = limit - count
        iterations = min(remaining, available - 1)
        start = rdx + 8
        end = rdx + 16 + (count + iterations) * 8
    elif _is_loader_bitmap(block):
        rax = _register(registers, "rax")
        start = _register(registers, "rcx")
        iterations = rax.bit_length()
        end = start + iterations * 8
        if (
            not 0 < rax <= _UINT64_MAX
            or not 0 < start <= _UINT64_MAX
            or not 0 < iterations <= 64
            or end > _UINT64_MAX
        ):
            raise AsanCountedLoopError(
                "loader bitmap-loop bounds are not exact and finite"
            )
    elif _is_loader_hash(block):
        rcx = _register(registers, "rcx")
        if (
            type(entry_memory) is not bytes
            or len(entry_memory) != _LOADER_HASH_READ_CAP
        ):
            raise AsanCountedLoopError(
                "loader hash-loop entry memory is not exact"
            )
        terminator = entry_memory.find(b"\0")
        if (
            not 0 < rcx <= _UINT64_MAX - _LOADER_HASH_READ_CAP
            or terminator < 0
        ):
            raise AsanCountedLoopError(
                "loader hash-loop bounds are not exact and finite"
            )
        start = 0
        end = 0
    elif _is_loader_search(block):
        r14 = _register(registers, "r14")
        if (
            type(entry_memory) is not bytes
            or len(entry_memory) != _LOADER_SEARCH_READ_CAP
        ):
            raise AsanCountedLoopError(
                "loader search-loop entry memory is not exact"
            )
        if not 0 < r14 <= _LOADER_SEARCH_MAX_CURSOR:
            raise AsanCountedLoopError(
                "loader search-loop bounds are not exact and finite"
            )
        _loader_search_result(registers, entry_memory)
        start = 0
        end = 0
    else:
        start = _register(registers, "rax")
        _pattern, end_register = _loop_pattern(block)
        end = _register(registers, end_register)
    if _register(registers, "rip") != block.runtime_start:
        raise AsanCountedLoopError("counted-loop stopped RIP differs")
    if (
        (
            not (_is_loader_hash(block) or _is_loader_search(block))
            and not 0 <= start < end <= _UINT64_MAX
        )
        or (
            not ioctl_sort
            and not _is_loader_bitmap(block)
            and not _is_loader_hash(block)
            and not _is_loader_search(block)
            and (end - start) % 2 != 0
        )
    ):
        raise AsanCountedLoopError("counted-loop bounds are not exact and finite")
    if (
        not (_is_loader_hash(block) or _is_loader_search(block))
        and any(start < span_end and span_start < end
                for span_start, span_end in spans)
    ):
        raise AsanCountedLoopError("counted-loop write interval overlaps a slot")
    try:
        return AsanCountedLoopDisjointCertificate(
            _TOKEN, block=block, registers=registers,
            monitor_plan=monitor_plan, spans=spans,
            entry_memory=entry_memory,
        )
    except ValueError as exc:
        raise AsanCountedLoopError("counted-loop certificate failed validation") from exc


__all__ = [
    "BACKEND", "SCHEMA_VERSION", "AsanCountedLoopDisjointCertificate",
    "AsanCountedLoopError", "bind_asan_counted_loop_disjoint_certificate",
    "counted_loop_entry_memory_span", "is_asan_counted_loop_candidate",
]
