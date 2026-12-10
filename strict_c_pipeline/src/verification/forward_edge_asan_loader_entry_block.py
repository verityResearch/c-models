"""Pin the loader dynamic-entry block eligible for pre-watchpoint proof."""

from __future__ import annotations

from .forward_edge_asan_interceptor_write_block import AsanInterceptorWriteBlock


LOADER_ELF_SHA256 = (
    "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
)
LOADER_ENTRY_START = 0xF9A0
LOADER_ENTRY_END = 0xF9FB
LOADER_ENTRY_TARGET = 0x100F8
LOADER_ENTRY_ROWS = (
    (0x00, b"\x4c\x8b\x73\x08", "mov", "r14,QWORD PTR [rbx+0x8]"),
    (0x04, b"\x48\x8b\x85\x68\xff\xff\xff", "mov", "rax,QWORD PTR [rbp-0x98]"),
    (0x0B, b"\x48\x8b\xbd\x60\xff\xff\xff", "mov", "rdi,QWORD PTR [rbp-0xa0]"),
    (0x12, b"\x48\x8b\xb5\x58\xff\xff\xff", "mov", "rsi,QWORD PTR [rbp-0xa8]"),
    (0x19, b"\x4c\x89\xf2", "mov", "rdx,r14"),
    (0x1C, b"\x48\x03\x33", "add", "rsi,QWORD PTR [rbx]"),
    (0x1F, b"\x45\x89\xf7", "mov", "r15d,r14d"),
    (0x22, b"\x48\xc1\xea\x20", "shr", "rdx,0x20"),
    (0x26, b"\x48\x89\xb5\x70\xff\xff\xff", "mov", "QWORD PTR [rbp-0x90],rsi"),
    (0x2D, b"\x0f\xb7\x04\x50", "movzx", "eax,WORD PTR [rax+rdx*2]"),
    (0x31, b"\x48\x8d\x14\x52", "lea", "rdx,[rdx+rdx*2]"),
    (0x35, b"\x4c\x8d\x24\xd7", "lea", "r12,[rdi+rdx*8]"),
    (0x39, b"\x25\xff\x7f\x00\x00", "and", "eax,0x7fff"),
    (0x3E, b"\x4c\x89\x65\x80", "mov", "QWORD PTR [rbp-0x80],r12"),
    (0x42, b"\x48\x8d\x14\x40", "lea", "rdx,[rax+rax*2]"),
    (0x46, b"\x49\x8b\x85\x20\x03\x00\x00", "mov", "rax,QWORD PTR [r13+0x320]"),
    (0x4D, b"\x4c\x8d\x14\xd0", "lea", "r10,[rax+rdx*8]"),
    (0x51, b"\x41\x83\xfe\x25", "cmp", "r14d,0x25"),
    (0x55, b"\x0f\x84\xfd\x06\x00\x00", "je", None),
)

LOADER_PROLOGUE_START = 0xA530
LOADER_PROLOGUE_END = 0xA58D
LOADER_PROLOGUE_TARGET = 0xA61D
LOADER_PROLOGUE_ROWS = (
    (0x00, b"\x55", "push", "rbp"),
    (0x01, b"\x48\x89\xe5", "mov", "rbp,rsp"),
    (0x04, b"\x41\x57", "push", "r15"),
    (0x06, b"\x41\x56", "push", "r14"),
    (0x08, b"\x41\x55", "push", "r13"),
    (0x0A, b"\x41\x54", "push", "r12"),
    (0x0C, b"\x53", "push", "rbx"),
    (0x0D, b"\x48\x81\xec\x88\x00\x00\x00", "sub", "rsp,0x88"),
    (0x14, b"\x48\x89\x7d\xb8", "mov", "QWORD PTR [rbp-0x48],rdi"),
    (0x18, b"\x41\x8b\x79\x08", "mov", "edi,DWORD PTR [r9+0x8]"),
    (0x1C, b"\x4c\x8b\x65\x10", "mov", "r12,QWORD PTR [rbp+0x10]"),
    (0x20, b"\x4c\x8b\x55\x28", "mov", "r10,QWORD PTR [rbp+0x28]"),
    (0x24, b"\x48\x89\x55\x80", "mov", "QWORD PTR [rbp-0x80],rdx"),
    (0x28, b"\x48\x89\x4d\xa8", "mov", "QWORD PTR [rbp-0x58],rcx"),
    (0x2C, b"\x49\x89\xfb", "mov", "r11,rdi"),
    (0x2F, b"\x4c\x89\x45\x88", "mov", "QWORD PTR [rbp-0x78],r8"),
    (0x33, b"\x89\xf0", "mov", "eax,esi"),
    (0x35, b"\x4d\x8b\x01", "mov", "r8,QWORD PTR [r9]"),
    (0x38, b"\x44\x8b\x4d\x30", "mov", "r9d,DWORD PTR [rbp+0x30]"),
    (0x3C, b"\x89\x75\xb0", "mov", "DWORD PTR [rbp-0x50],esi"),
    (0x3F, b"\xc1\xe8\x06", "shr", "eax,0x6"),
    (0x42, b"\x89\x45\xa0", "mov", "DWORD PTR [rbp-0x60],eax"),
    (0x45, b"\x89\xf0", "mov", "eax,esi"),
    (0x47, b"\x4d\x89\xc5", "mov", "r13,r8"),
    (0x4A, b"\x41\x83\xe1\x02", "and", "r9d,0x2"),
    (0x4E, b"\x83\xe0\x3f", "and", "eax,0x3f"),
    (0x51, b"\x4c\x8b\x45\x38", "mov", "r8,QWORD PTR [rbp+0x38]"),
    (0x55, b"\x89\x45\x98", "mov", "DWORD PTR [rbp-0x68],eax"),
    (0x58, b"\xe9\x90\x00\x00\x00", "jmp", None),
)

LOADER_TABLE_WRITE_START = 0xFB7B
LOADER_TABLE_WRITE_END = 0xFB8B
LOADER_TABLE_WRITE_TARGET = 0xFDF8
LOADER_TABLE_WRITE_ROWS = (
    (0x00, b"\x4c\x89\x08", "mov", "QWORD PTR [rax],r9"),
    (0x03, b"\x8b\x43\x08", "mov", "eax,DWORD PTR [rbx+0x8]"),
    (0x06, b"\x48\x83\xf8\x07", "cmp", "rax,0x7"),
    (0x0A, b"\x0f\x84\x6d\x02\x00\x00", "je", None),
)


def _matches_exact_candidate(
    block: AsanInterceptorWriteBlock,
    *,
    start: int,
    end: int,
    target: int,
    rows: tuple[tuple[int, bytes, str, str | None], ...],
    terminator: str,
) -> bool:
    decoded = block._source_result.manifest.decoded_spans[0].instructions
    classified = block.classifications
    return bool(
        block.object_index == 1
        and block.load_bias > 0
        and block.virtual_start == start
        and block.virtual_end == end
        and block.runtime_start == block.load_bias + start
        and block.runtime_end == block.load_bias + end
        and block._source_result.request.elf_sha256 == LOADER_ELF_SHA256
        and len(classified) == len(rows)
        and len(decoded) == len(rows)
        and all(
            row.address == block.runtime_start + offset
            and row.raw_bytes == raw
            and row.mnemonic == mnemonic
            and (operands is None or row.operands == operands)
            for row, (offset, raw, mnemonic, operands)
            in zip(classified, rows, strict=True)
        )
        and decoded[-1].terminator == terminator
        and decoded[-1].direct_target_rip == target
    )


def is_loader_entry_prewatch_disjoint_candidate(block: object) -> bool:
    """Recognize only the pinned block; a disjoint certificate is still required."""

    if type(block) is not AsanInterceptorWriteBlock:
        return False
    try:
        block.canonical_bytes()
        decoded = block._source_result.manifest.decoded_spans[0].instructions
        return bool(
            _matches_exact_candidate(
                block,
                start=LOADER_ENTRY_START,
                end=LOADER_ENTRY_END,
                target=LOADER_ENTRY_TARGET,
                rows=LOADER_ENTRY_ROWS,
                terminator="conditional",
            )
            and decoded[-1].fallthrough_rip == LOADER_ENTRY_END
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def is_loader_prologue_prewatch_disjoint_candidate(block: object) -> bool:
    """Recognize only the pinned stack-frame prologue and direct jump."""

    if type(block) is not AsanInterceptorWriteBlock:
        return False
    try:
        block.canonical_bytes()
        return _matches_exact_candidate(
            block,
            start=LOADER_PROLOGUE_START,
            end=LOADER_PROLOGUE_END,
            target=LOADER_PROLOGUE_TARGET,
            rows=LOADER_PROLOGUE_ROWS,
            terminator="jump_direct",
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def is_loader_table_write_prewatch_disjoint_candidate(block: object) -> bool:
    """Recognize the pinned one-store loader block after RAX is loaded."""

    if type(block) is not AsanInterceptorWriteBlock:
        return False
    try:
        block.canonical_bytes()
        decoded = block._source_result.manifest.decoded_spans[0].instructions
        return bool(
            _matches_exact_candidate(
                block,
                start=LOADER_TABLE_WRITE_START,
                end=LOADER_TABLE_WRITE_END,
                target=LOADER_TABLE_WRITE_TARGET,
                rows=LOADER_TABLE_WRITE_ROWS,
                terminator="conditional",
            )
            and decoded[-1].fallthrough_rip == LOADER_TABLE_WRITE_END
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


__all__ = [
    "LOADER_ELF_SHA256",
    "LOADER_ENTRY_END",
    "LOADER_ENTRY_ROWS",
    "LOADER_ENTRY_START",
    "LOADER_ENTRY_TARGET",
    "is_loader_entry_prewatch_disjoint_candidate",
    "LOADER_PROLOGUE_END",
    "LOADER_PROLOGUE_ROWS",
    "LOADER_PROLOGUE_START",
    "LOADER_PROLOGUE_TARGET",
    "is_loader_prologue_prewatch_disjoint_candidate",
    "LOADER_TABLE_WRITE_END",
    "LOADER_TABLE_WRITE_ROWS",
    "LOADER_TABLE_WRITE_START",
    "LOADER_TABLE_WRITE_TARGET",
    "is_loader_table_write_prewatch_disjoint_candidate",
]
