"""Pure contract tests for recursive GNU-binutils instruction manifests."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import struct
import time

import pytest

from src.verification import forward_edge_disassembly as fed
from src.verification.forward_edge_disassembly import (
    BACKEND,
    EXACT_SPAN_BACKEND,
    ExactSpan,
    ManifestError,
    OBJDUMP_PROFILE,
    ToolVersions,
    build_exact_span_manifest,
    build_manifest,
    resolve_function_spans,
)


IMAGE = "sha256:" + "1" * 64
TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
READELF = """
ELF Header:
  Class:                             ELF64
  Data:                              2's complement, little endian
  Type:                              EXEC (Executable file)
  Machine:                           Advanced Micro Devices X86-64
Elf file type is EXEC (Executable file)
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  LOAD           0x001000 0x0000000000401000 0x0000000000401000 0x000100 0x000100 R E 0x1000
  LOAD           0x002000 0x0000000000402000 0x0000000000402000 0x000040 0x000040 RW  0x1000
"""
NM = """
0000000000400f00 T _init
0000000000401000 000000000000000b T root
0000000000401020 0000000000000006 t helper
0000000000401040 0000000000000002 T dead
0000000000402000 0000000000000008 D data
"""
OBJDUMP = """
0000000000401000 <root>:
  401000: 55                            push   rbp
  401001: 48 89 e5                      mov    rbp,rsp
  401004: e8 17 00 00 00                call   401020 <helper>
  401009: 5d                            pop    rbp
  40100a: c3                            ret
0000000000401020 <helper>:
  401020: 83 c7 01                      add    edi,0x1
  401023: 89 f8                         mov    eax,edi
  401025: c3                            ret
0000000000401040 <dead>:
  401040: 0f 0b                         ud2
"""


def make_elf(objdump_text: str = OBJDUMP) -> bytes:
    data = bytearray(0x1100)
    data[:4] = b"\x7fELF"
    data[4:7] = bytes((2, 1, 1))
    data[16:20] = bytes((2, 0, 62, 0))  # ET_EXEC, EM_X86_64
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HHH", data, 52, 64, 56, 1)
    struct.pack_into(
        "<IIQQQQQQ",
        data,
        64,
        1,  # PT_LOAD
        5,  # PF_R | PF_X
        0x1000,
        0x401000,
        0x401000,
        0x100,
        0x100,
        0x1000,
    )
    for line in objdump_text.splitlines():
        match = re.match(
            r"^\s*([0-9A-Fa-f]+):\s*((?:[0-9A-Fa-f]{2}\s+)+)", line
        )
        if match is None:
            continue
        address = int(match.group(1), 16)
        raw = bytes.fromhex(match.group(2))
        offset = 0x1000 + address - 0x401000
        data[offset:offset + len(raw)] = raw
    return bytes(data)


def manifest(**overrides):
    values = {
        "readelf_text": READELF,
        "objdump_text": OBJDUMP,
        "nm_text": NM,
        "elf_bytes": make_elf(),
        "image_sha256": IMAGE,
        "tool_versions": TOOLS,
        "objdump_profile": OBJDUMP_PROFILE,
        "root_symbols": ("root",),
        "direct_entry_symbols": ("helper",),
    }
    values.update(overrides)
    if "objdump_text" in overrides and "elf_bytes" not in overrides:
        values["elf_bytes"] = make_elf(values["objdump_text"])
    return build_manifest(**values)


def exact_span_manifest(*, elf_type: str = "ET_EXEC", **overrides):
    objdump_text = OBJDUMP.split("0000000000401020 <helper>:", 1)[0]
    elf_bytes = bytearray(make_elf())
    readelf_text = READELF
    if elf_type == "ET_DYN":
        struct.pack_into("<H", elf_bytes, 16, 3)
        readelf_text = readelf_text.replace(
            "Type:                              EXEC (Executable file)",
            "Type:                              DYN (Shared object file)",
        ).replace(
            "Elf file type is EXEC (Executable file)",
            "Elf file type is DYN (Shared object file)",
        )
    values = {
        "readelf_text": readelf_text,
        "objdump_text": objdump_text,
        "elf_bytes": bytes(elf_bytes),
        "image_sha256": IMAGE,
        "tool_versions": TOOLS,
        "objdump_profile": OBJDUMP_PROFILE,
        "spans": (ExactSpan(0x401000, 0x40100B),),
    }
    values.update(overrides)
    return build_exact_span_manifest(**values)


def test_recursive_manifest_binds_identity_segments_symbols_and_edges() -> None:
    result = manifest()

    assert result.backend == BACKEND
    assert result.image_sha256 == IMAGE
    assert result.elf_sha256 == hashlib.sha256(make_elf()).hexdigest()
    assert result.objdump_profile == OBJDUMP_PROFILE
    assert len(result.executable_segments) == 1
    assert [entry.name for entry in result.function_entries] == ["root", "helper"]
    assert result.root_entry_rips == (0x401000,)
    assert result.indirect_entry_rips == ()
    assert [instruction.address for instruction in result.instructions] == [
        0x401000, 0x401001, 0x401004, 0x401009, 0x40100A,
        0x401020, 0x401023, 0x401025,
    ]
    call = next(item for item in result.instructions if item.address == 0x401004)
    assert call.terminator == "call_direct"
    assert call.direct_target_rip == 0x401020
    assert call.fallthrough_rip == 0x401009
    assert call.stack_delta == -8
    assert len(call.byte_digest) == 64


def test_unreachable_linear_sweep_instruction_is_never_authorized() -> None:
    result = manifest()

    assert 0x401040 not in {item.address for item in result.instructions}
    assert "dead" not in {entry.name for entry in result.function_entries}


def test_selected_range_and_full_sweep_have_identical_manifest() -> None:
    full = manifest()
    ranged_text = OBJDUMP.split("0000000000401040 <dead>:", 1)[0]
    ranged = manifest(objdump_text=ranged_text, elf_bytes=make_elf())

    assert ranged.canonical_bytes() == full.canonical_bytes()
    assert ranged.digest() == full.digest()
    assert resolve_function_spans(NM, ("root", "helper")) == (
        (0x401000, 0x40100B),
        (0x401020, 0x401026),
    )


def test_selected_span_resolver_deduplicates_aliases_and_rejects_bad_names() -> None:
    aliased = NM + "0000000000401000 000000000000000b T root_alias\n"
    assert resolve_function_spans(aliased, ("root", "root_alias")) == (
        (0x401000, 0x40100B),
    )
    with pytest.raises(ManifestError, match="missing selected"):
        resolve_function_spans(NM, ("missing",))
    ambiguous = NM + "0000000000401060 0000000000000002 T root\n"
    with pytest.raises(ManifestError, match="ambiguous selected"):
        resolve_function_spans(ambiguous, ("root",))


def test_max_capacity_exact_alias_group_resolves_in_linear_time() -> None:
    nm_text = "".join(
        f"0000000000401000 000000000000000b T alias_{index:05d}\n"
        for index in range(fed._MAX_FUNCTION_ENTRIES)
    )
    started = time.perf_counter()

    spans = resolve_function_spans(nm_text, ("alias_00000",))

    assert spans == ((0x401000, 0x40100B),)
    assert time.perf_counter() - started < 2.5


def test_max_exact_span_lookup_shape_is_logarithmic() -> None:
    spans = tuple(
        ExactSpan(0x400000 + index * 0x20, 0x400000 + index * 0x20 + 0x10)
        for index in range(fed._MAX_EXACT_SPANS)
    )
    starts = tuple(span.start_virtual_address for span in spans)
    started = time.perf_counter()

    for index in range(100_000):
        span = spans[index % len(spans)]
        assert fed._exact_span_owner(
            span.start_virtual_address,
            span.start_virtual_address + 1,
            spans,
            starts,
        ) is span

    assert time.perf_counter() - started < 2.5


def test_max_shape_manifest_serialization_obeys_absolute_deadline() -> None:
    decoded_spans = []
    for index in range(fed._MAX_EXACT_SPANS):
        start = 0x400000 + index * 0x10
        instructions = tuple(
            fed.ExactDecodedInstruction(
                start + offset,
                b"\x90",
                "nop",
                "",
                0,
                "none",
                start + offset + 1,
                None,
                "none",
                hashlib.sha256(b"\x90").hexdigest(),
            )
            for offset in range(2)
        )
        decoded_spans.append(
            fed.ExactDecodedSpan(
                ExactSpan(start, start + 2),
                instructions,
                hashlib.sha256(b"\x90\x90").hexdigest(),
            )
        )
    size = decoded_spans[-1].span.end_virtual_address - 0x400000
    manifest = fed.ExactSpanManifest(
        image_sha256=IMAGE,
        tool_versions=TOOLS,
        elf_sha256="2" * 64,
        elf_type="ET_EXEC",
        executable_segments=(
            fed.ExecutableSegment(0x400000, size, 0, size, "RE", 0x1000),
        ),
        decoded_spans=tuple(decoded_spans),
    )
    started = time.monotonic()

    with pytest.raises(ManifestError, match="deadline expired"):
        manifest.canonical_bytes(time.monotonic() + 0.005)

    assert time.monotonic() - started < 0.5


def test_exact_manifest_rejects_huge_or_multiline_mutated_operand_before_json() -> None:
    result = exact_span_manifest()
    instruction = result.decoded_spans[0].instructions[0]
    object.__setattr__(instruction, "operands", "x" * (1024 * 1024))

    with pytest.raises(ValueError, match="operands exceeds hard byte capacity"):
        result.canonical_bytes()

    object.__setattr__(instruction, "operands", "rax\nforged")
    with pytest.raises(ValueError, match="bounded printable ASCII"):
        result.canonical_bytes()


def test_exact_manifest_preflights_aggregate_instruction_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = exact_span_manifest()
    monkeypatch.setattr(fed, "_MAX_EXACT_DECODE_TEXT_BYTES", 1)

    with pytest.raises(ManifestError, match="instruction text"):
        result.canonical_bytes()


def test_max_selected_indirect_entries_are_scheduled_once() -> None:
    count = 4_096
    code_size = count * 2
    data = bytearray(0x1000 + code_size)
    data[:4] = b"\x7fELF"
    data[4:7] = bytes((2, 1, 1))
    data[16:20] = bytes((2, 0, 62, 0))
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HHH", data, 52, 64, 56, 1)
    struct.pack_into(
        "<IIQQQQQQ",
        data,
        64,
        1,
        5,
        0x1000,
        0x401000,
        0x401000,
        code_size,
        code_size,
        0x1000,
    )
    data[0x1000:] = b"\xff\xe0" * count
    names = tuple(f"indirect_{index:04d}" for index in range(count))
    nm_text = "".join(
        f"{0x401000 + index * 2:016x} 0000000000000002 T {name}\n"
        for index, name in enumerate(names)
    )
    objdump_text = "".join(
        f"  {0x401000 + index * 2:x}: ff e0                         jmp    rax\n"
        for index in range(count)
    )
    readelf_text = f"""
ELF Header:
  Class:                             ELF64
  Data:                              2's complement, little endian
  Type:                              EXEC (Executable file)
  Machine:                           Advanced Micro Devices X86-64
Elf file type is EXEC (Executable file)
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  LOAD           0x001000 0x0000000000401000 0x0000000000401000 0x{code_size:06x} 0x{code_size:06x} R E 0x1000
"""
    started = time.perf_counter()

    result = build_manifest(
        readelf_text,
        objdump_text,
        nm_text,
        elf_bytes=bytes(data),
        image_sha256=IMAGE,
        tool_versions=TOOLS,
        objdump_profile=OBJDUMP_PROFILE,
        root_symbols=(names[0],),
        indirect_entry_symbols=names,
    )

    assert len(result.instructions) == count
    assert time.perf_counter() - started < 2.5


def test_stack_effects_are_explicit() -> None:
    effects = {
        instruction.address: instruction.stack_delta
        for instruction in manifest().instructions
    }

    assert effects[0x401000] == -8
    assert effects[0x401004] == -8
    assert effects[0x401009] == 8
    assert effects[0x40100A] == 8


def test_fixed_stack_subtraction_is_modeled() -> None:
    with_sub = OBJDUMP.replace(
        "  401000: 55                            push   rbp\n"
        "  401001: 48 89 e5                      mov    rbp,rsp",
        "  401000: 48 83 ec 08                   sub    rsp,0x8",
    )

    effects = {
        instruction.address: instruction.stack_delta
        for instruction in manifest(objdump_text=with_sub).instructions
    }

    assert effects[0x401000] == -8


def test_32_bit_stack_arithmetic_is_not_a_simple_delta() -> None:
    with_esp = OBJDUMP.replace(
        "48 89 e5                      mov    rbp,rsp",
        "83 ec 08                      sub    esp,0x8",
    )

    with pytest.raises(ManifestError, match="non-64-bit"):
        manifest(objdump_text=with_esp)


def test_rsp_compare_is_read_only() -> None:
    with_compare = OBJDUMP.replace(
        "  401000: 55                            push   rbp\n"
        "  401001: 48 89 e5                      mov    rbp,rsp",
        "  401000: 48 83 fc 08                   cmp    rsp,0x8",
    )

    effects = {
        instruction.address: instruction.stack_delta
        for instruction in manifest(objdump_text=with_compare).instructions
    }

    assert effects[0x401000] == 0


def test_sign_extended_rsp_immediate_uses_raw_semantics() -> None:
    negative_add = OBJDUMP.replace(
        "  401000: 55                            push   rbp\n"
        "  401001: 48 89 e5                      mov    rbp,rsp",
        "  401000: 48 83 c4 f8                   "
        "add    rsp,0xfffffffffffffff8",
    )

    effects = {
        instruction.address: instruction.stack_delta
        for instruction in manifest(objdump_text=negative_add).instructions
    }

    assert effects[0x401000] == -8


def test_16_bit_push_is_not_modeled_as_an_eight_byte_push() -> None:
    push_ax = OBJDUMP.replace(
        "  401000: 55                            push   rbp\n"
        "  401001: 48 89 e5                      mov    rbp,rsp",
        "  401000: 66 50                         push   ax\n"
        "  401002: 90                            nop\n"
        "  401003: 90                            nop",
    )

    with pytest.raises(ManifestError, match="legacy-prefixed|operand-size"):
        manifest(objdump_text=push_ax)


@pytest.mark.parametrize(
    "replacement",
    [
        "55                            nop",
        "90                            push   rbp",
    ],
)
def test_rendered_stack_semantics_must_match_raw_opcode(
        replacement: str,
) -> None:
    forged = OBJDUMP.replace("55                            push   rbp", replacement)

    with pytest.raises(ManifestError, match="stack effect disagrees"):
        manifest(objdump_text=forged)


def test_unsized_gnu_nm_rows_are_ignored_but_not_selectable() -> None:
    result = manifest()

    assert "_init" not in {
        name
        for entry in result.function_entries
        for name in entry.names
    }
    with pytest.raises(ManifestError, match="missing root"):
        manifest(root_symbols=("_init",))


def test_canonical_serialization_and_digest_are_deterministic() -> None:
    first = manifest()
    reordered = manifest(
        nm_text="\n".join(reversed(NM.splitlines())),
        objdump_text="\n".join(reversed(OBJDUMP.splitlines())),
    )

    assert first.canonical_bytes() == reordered.canonical_bytes()
    assert first.digest() == reordered.digest()
    payload = json.loads(first.canonical_bytes())
    assert payload["tool_versions"]["objdump"].endswith("2.42")
    assert payload["instructions"][2]["raw_bytes"] == "e817000000"


def test_manifest_digest_binds_tool_and_elf_identity() -> None:
    first = manifest()
    changed_tool = manifest(tool_versions=ToolVersions(
        readelf=TOOLS.readelf,
        objdump=TOOLS.objdump + ".1",
        nm=TOOLS.nm,
    ))
    changed_bytes = bytearray(make_elf())
    changed_bytes[-1] = 3
    changed_elf = manifest(elf_bytes=bytes(changed_bytes))

    assert first.digest() != changed_tool.digest()
    assert first.digest() != changed_elf.digest()


def test_manifest_rejects_role_flag_and_rip_set_disagreement() -> None:
    rooted = manifest()
    helper_rip = 0x401020
    with pytest.raises(ValueError, match="root entry flags differ"):
        replace(
            rooted,
            root_entry_rips=tuple(sorted((*rooted.root_entry_rips, helper_rip))),
        )

    indirect = manifest(indirect_entry_symbols=("helper",))
    changed_entries = tuple(
        replace(entry, indirect_allowed=False)
        if entry.address == helper_rip
        else entry
        for entry in indirect.function_entries
    )
    with pytest.raises(ValueError, match="indirect entry flags differ"):
        replace(indirect, function_entries=changed_entries)


def test_manifest_serialization_rechecks_role_flag_and_rip_sets() -> None:
    changed = manifest()
    object.__setattr__(changed, "root_entry_rips", (0x401020,))
    with pytest.raises(ManifestError, match="root entry flags differ"):
        changed.canonical_bytes()


def test_manifest_rejects_geometry_the_builder_cannot_emit() -> None:
    valid = manifest()
    duplicate_segment = tuple(sorted((
        *valid.executable_segments,
        valid.executable_segments[0],
    )))
    with pytest.raises(ValueError, match="executable segments overlap"):
        replace(valid, executable_segments=duplicate_segment)

    helper = next(
        entry for entry in valid.function_entries if entry.name == "helper"
    )
    duplicate_function = tuple(sorted((
        *valid.function_entries,
        replace(helper, name="helper_duplicate"),
    )))
    with pytest.raises(ValueError, match="function spans overlap"):
        replace(valid, function_entries=duplicate_function)

    duplicate_instruction = tuple(sorted((
        *valid.instructions,
        replace(valid.instructions[0], operands="forged"),
    )))
    with pytest.raises(ValueError, match="instruction spans overlap"):
        replace(valid, instructions=duplicate_instruction)

    outside = tuple(
        replace(entry, address=0x501020)
        if entry.name == "helper"
        else entry
        for entry in valid.function_entries
    )
    with pytest.raises(ValueError, match="function lacks unique executable"):
        replace(valid, function_entries=outside)

    unowned_instruction = tuple(sorted((
        replace(valid.instructions[0], address=0x401010),
        *valid.instructions[1:],
    )))
    with pytest.raises(ValueError, match="instruction lacks unique function"):
        replace(valid, instructions=unowned_instruction)

    missing_entry_decode = tuple(
        instruction
        for instruction in valid.instructions
        if instruction.address != helper.address
    )
    with pytest.raises(ValueError, match="entry lacks a decoded instruction"):
        replace(valid, instructions=missing_entry_decode)


def test_manifest_serialization_rechecks_geometry() -> None:
    changed = manifest()
    object.__setattr__(
        changed,
        "instructions",
        tuple(sorted((*changed.instructions, changed.instructions[0]))),
    )
    with pytest.raises(ManifestError, match="instruction spans overlap"):
        changed.canonical_bytes()


def test_manifest_rejects_control_flow_the_builder_cannot_emit() -> None:
    valid = manifest()
    call = next(
        instruction
        for instruction in valid.instructions
        if instruction.terminator == "call_direct"
    )

    externalized = tuple(
        replace(instruction, target_scope="external")
        if instruction is call
        else instruction
        for instruction in valid.instructions
    )
    with pytest.raises(ValueError, match="external target enters"):
        replace(valid, instructions=externalized)

    bad_fallthrough = tuple(
        replace(instruction, fallthrough_rip=0x401020)
        if instruction is call
        else instruction
        for instruction in valid.instructions
    )
    with pytest.raises(ValueError, match="fallthrough disagrees with instruction bytes"):
        replace(valid, instructions=bad_fallthrough)

    mid_target_raw = b"\xe8\x1a\x00\x00\x00"
    mid_function_target = tuple(
        replace(
            instruction,
            raw_bytes=mid_target_raw,
            operands="0x401023 <helper+0x3>",
            direct_target_rip=0x401023,
            byte_digest=hashlib.sha256(mid_target_raw).hexdigest(),
        )
        if instruction is call
        else instruction
        for instruction in valid.instructions
    )
    with pytest.raises(ValueError, match="cross-function target is not an entry"):
        replace(valid, instructions=mid_function_target)

    widened_entries = tuple(
        replace(entry, size=0x10)
        if entry.selected_root
        else entry
        for entry in valid.function_entries
    )
    unreachable = fed.DecodedInstruction(
        address=0x40100B,
        raw_bytes=b"\xc3",
        mnemonic="ret",
        operands="",
        stack_delta=8,
        terminator="ret",
        fallthrough_rip=None,
        direct_target_rip=None,
        target_scope="none",
        byte_digest=hashlib.sha256(b"\xc3").hexdigest(),
    )
    with pytest.raises(ValueError, match="contains unreachable instructions"):
        replace(
            valid,
            function_entries=widened_entries,
            instructions=tuple(sorted((*valid.instructions, unreachable))),
        )


def test_manifest_serialization_rechecks_control_flow() -> None:
    changed = manifest()
    call = next(
        instruction
        for instruction in changed.instructions
        if instruction.terminator == "call_direct"
    )
    object.__setattr__(
        changed,
        "instructions",
        tuple(
            replace(instruction, target_scope="external")
            if instruction is call
            else instruction
            for instruction in changed.instructions
        ),
    )
    with pytest.raises(ManifestError, match="external target enters"):
        changed.canonical_bytes()


@pytest.mark.parametrize(
    "changes",
    (
        {"direct_target_rip": 0x401000},
        {"stack_delta": 0},
        {"terminator": "jump_direct", "fallthrough_rip": None},
        {"mnemonic": "jmp"},
        {"operands": "0x401000 <root>"},
        {"operands": "rax"},
    ),
)
def test_manifest_rejects_decoded_semantics_unbound_from_bytes(
    changes: dict[str, object],
) -> None:
    valid = manifest()
    call = next(
        instruction
        for instruction in valid.instructions
        if instruction.terminator == "call_direct"
    )
    changed = tuple(
        replace(instruction, **changes)
        if instruction is call
        else instruction
        for instruction in valid.instructions
    )
    with pytest.raises(ValueError, match="decoded semantics disagree with bytes"):
        replace(valid, instructions=changed)


def test_manifest_serialization_rechecks_byte_semantics() -> None:
    changed = manifest()
    call = next(
        instruction
        for instruction in changed.instructions
        if instruction.terminator == "call_direct"
    )
    object.__setattr__(
        changed,
        "instructions",
        tuple(
            replace(instruction, stack_delta=0)
            if instruction is call
            else instruction
            for instruction in changed.instructions
        ),
    )
    with pytest.raises(ManifestError, match="decoded semantics disagree with bytes"):
        changed.canonical_bytes()


@pytest.mark.parametrize(
    ("address", "changes"),
    (
        (0x401000, {"mnemonic": "nop", "operands": ""}),
        (0x401001, {"mnemonic": "sub", "operands": "rsp,0x8"}),
        (0x401009, {"mnemonic": "push", "operands": "rbp"}),
    ),
)
def test_manifest_rejects_rendered_stack_semantics_unbound_from_bytes(
    address: int,
    changes: dict[str, object],
) -> None:
    valid = manifest()
    changed = tuple(
        replace(instruction, **changes)
        if instruction.address == address
        else instruction
        for instruction in valid.instructions
    )
    with pytest.raises(ValueError, match="decoded semantics disagree with bytes"):
        replace(valid, instructions=changed)


def test_manifest_components_reject_uint64_overflow() -> None:
    with pytest.raises(ValueError, match="memory span exceeds uint64"):
        fed.ExecutableSegment(
            virtual_address=(1 << 64) - 1,
            memory_size=2,
            file_offset=0,
            file_size=1,
            flags="RE",
            alignment=1,
        )
    with pytest.raises(ValueError, match="file span exceeds uint64"):
        fed.ExecutableSegment(
            virtual_address=1,
            memory_size=2,
            file_offset=(1 << 64) - 1,
            file_size=2,
            flags="RE",
            alignment=1,
        )
    with pytest.raises(ValueError, match="function span exceeds uint64"):
        fed.FunctionEntry((1 << 64) - 1, 2, "overflow", "T")
    with pytest.raises(ValueError, match="instruction span exceeds uint64"):
        fed.DecodedInstruction(
            address=(1 << 64) - 1,
            raw_bytes=b"\x90\x90",
            mnemonic="nop",
            operands="",
            stack_delta=0,
            terminator="none",
            fallthrough_rip=None,
            direct_target_rip=None,
            target_scope="none",
            byte_digest=hashlib.sha256(b"\x90\x90").hexdigest(),
        )
    with pytest.raises(ValueError, match="direct_target_rip must fit uint64"):
        fed.DecodedInstruction(
            address=1,
            raw_bytes=b"\xe9\x00\x00\x00\x00",
            mnemonic="jmp",
            operands="0x6",
            stack_delta=0,
            terminator="jump_direct",
            fallthrough_rip=None,
            direct_target_rip=1 << 64,
            target_scope="external",
            byte_digest=hashlib.sha256(b"\xe9\x00\x00\x00\x00").hexdigest(),
        )


def test_manifest_serialization_rechecks_uint64_bounds() -> None:
    changed = manifest()
    object.__setattr__(changed.instructions[0], "address", 1 << 64)
    with pytest.raises(ValueError, match="instruction address must fit uint64"):
        changed.canonical_bytes()


def test_manifest_components_reject_noncanonical_fields() -> None:
    with pytest.raises(ValueError, match="canonical executable flags"):
        fed.ExecutableSegment(1, 1, 0, 1, "RWE", 1)
    with pytest.raises(ValueError, match="aliases must be unique and canonical"):
        fed.FunctionEntry(
            1,
            1,
            "entry",
            "T",
            aliases=("bad\nalias",),
            alias_symbol_types=("T",),
        )
    with pytest.raises(ValueError, match="name must be canonical"):
        fed.FunctionEntry(1, 1, " entry ", "T")
    with pytest.raises(ValueError, match="name must be canonical"):
        fed.FunctionEntry(1, 1, "entry alias", "T")
    with pytest.raises(ValueError, match="name must be canonical"):
        fed.FunctionEntry(1, 1, "entry\0alias", "T")
    with pytest.raises(ValueError, match="aliases must be unique and canonical"):
        fed.FunctionEntry(
            1,
            1,
            "entry",
            "T",
            aliases=(" alias ",),
            alias_symbol_types=("T",),
        )
    with pytest.raises(ValueError, match="aliases must be unique and canonical"):
        fed.FunctionEntry(
            1,
            1,
            "entry",
            "T",
            aliases=("bad\talias",),
            alias_symbol_types=("T",),
        )
    with pytest.raises(ValueError, match="aliases must be unique and canonical"):
        fed.FunctionEntry(
            1,
            1,
            "entry",
            "T",
            aliases=("bad\0alias",),
            alias_symbol_types=("T",),
        )
    with pytest.raises(ValueError, match="role flags must be booleans"):
        fed.FunctionEntry(1, 1, "entry", "T", selected_root=1)  # type: ignore[arg-type]

    valid = manifest().instructions[0]
    with pytest.raises(ValueError, match="operands must be one canonical line"):
        replace(valid, operands=" forged\noperand ")
    with pytest.raises(ValueError, match="operands must be one canonical line"):
        replace(valid, operands="rbp\0forged")
    for separator in (
        "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029",
    ):
        with pytest.raises(
            ValueError,
            match="operands must be one canonical line",
        ):
            replace(valid, operands=f"rbp{separator}forged")
    with pytest.raises(ValueError, match="must be one nonempty line"):
        fed.ToolVersions(
            readelf=TOOLS.readelf,
            objdump=TOOLS.objdump + "\0forged",
            nm=TOOLS.nm,
        )
    with pytest.raises(ValueError, match="must be one nonempty line"):
        fed.ToolVersions(
            readelf=TOOLS.readelf,
            objdump=TOOLS.objdump + "\u2028forged",
            nm=TOOLS.nm,
        )


def test_manifest_serialization_rechecks_canonical_fields() -> None:
    changed = manifest()
    object.__setattr__(changed.executable_segments[0], "flags", "RWE")
    with pytest.raises(ValueError, match="canonical executable flags"):
        changed.canonical_bytes()

    changed = manifest()
    object.__setattr__(changed.function_entries[0], "name", "root alias")
    with pytest.raises(ValueError, match="name must be canonical"):
        changed.canonical_bytes()

    changed = manifest()
    object.__setattr__(changed.function_entries[0], "name", "root\0alias")
    with pytest.raises(ValueError, match="name must be canonical"):
        changed.canonical_bytes()

    changed = manifest()
    object.__setattr__(changed.instructions[0], "operands", "rbp\0forged")
    with pytest.raises(ValueError, match="operands must be one canonical line"):
        changed.canonical_bytes()

    changed = manifest()
    object.__setattr__(changed.instructions[0], "operands", "rbp\u2028forged")
    with pytest.raises(ValueError, match="operands must be one canonical line"):
        changed.canonical_bytes()


def test_executable_segments_require_elf_alignment_geometry() -> None:
    with pytest.raises(ValueError, match="alignment must be a power of two"):
        fed.ExecutableSegment(0x1000, 1, 0, 1, "RE", 3)
    with pytest.raises(ValueError, match="alignment is incongruent"):
        fed.ExecutableSegment(0x1001, 1, 0, 1, "RE", 0x1000)

    malformed_elf = bytearray(make_elf())
    struct.pack_into("<Q", malformed_elf, 64 + 48, 3)
    malformed_readelf = READELF.replace("R E 0x1000", "R E 0x3")
    with pytest.raises(ManifestError, match="PT_LOAD is malformed"):
        manifest(
            elf_bytes=bytes(malformed_elf),
            readelf_text=malformed_readelf,
        )


def test_manifest_serialization_rechecks_segment_alignment() -> None:
    changed = manifest()
    object.__setattr__(changed.executable_segments[0], "alignment", 3)
    with pytest.raises(ValueError, match="alignment must be a power of two"):
        changed.canonical_bytes()


def test_indirect_edges_need_explicit_function_entries() -> None:
    indirect = OBJDUMP.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "ff d0                         call   rax",
    ).replace("401009:", "401006:").replace("40100a:", "401007:")
    indirect_nm = NM.replace("000000000000000b T root", "0000000000000008 T root")

    with pytest.raises(ManifestError, match="no explicit entries"):
        manifest(
            objdump_text=indirect,
            nm_text=indirect_nm,
            direct_entry_symbols=(),
        )

    result = manifest(
        objdump_text=indirect,
        nm_text=indirect_nm,
        direct_entry_symbols=(),
        indirect_entry_symbols=("helper",),
    )
    assert result.allows_indirect_target(0x401020) is True
    assert result.allows_indirect_target(0x401023) is False
    call = next(item for item in result.instructions if item.address == 0x401004)
    assert call.terminator == "call_indirect"
    assert call.direct_target_rip is None


def test_mid_instruction_direct_target_is_rejected() -> None:
    corrupted = OBJDUMP.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "e8 18 00 00 00                call   401021 <helper+0x1>",
    )

    with pytest.raises(ManifestError, match="mid-instruction"):
        manifest(objdump_text=corrupted)


def test_decode_gap_is_rejected() -> None:
    corrupted = OBJDUMP.replace(
        "  401023: 89 f8                         mov    eax,edi\n", ""
    )

    with pytest.raises(ManifestError, match="decode gap"):
        manifest(objdump_text=corrupted)


def test_overlapping_objdump_instructions_are_rejected() -> None:
    corrupted = OBJDUMP + "  401002: 90                            nop\n"

    with pytest.raises(ManifestError, match="overlapping"):
        manifest(objdump_text=corrupted)


def test_streaming_line_decoder_reuses_exact_span_semantics() -> None:
    decoded = fed.decode_exact_objdump_instruction_line(
        b"  401006: e8 15 00 00 00                call   401020 <helper>"
    )
    assert decoded is not None
    assert decoded.address == 0x401006
    assert decoded.raw_bytes == b"\xe8\x15\x00\x00\x00"
    assert decoded.terminator == "call_direct"
    assert decoded.fallthrough_rip == 0x40100B
    assert decoded.direct_target_rip == 0x401020

    assert (
        fed.decode_exact_objdump_instruction_line(
            b"0000000000401000 <wrapper>:"
        )
        is None
    )


def test_streaming_control_line_runs_one_corroboration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = fed._corroborate_control
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fed, "_corroborate_control", counted)
    decoded = fed.decode_exact_objdump_instruction_line(
        b"  401006: e8 15 00 00 00                call   401020 <helper>"
    )

    assert decoded is not None
    assert decoded.terminator == "call_direct"
    assert calls == 1


def test_streaming_control_line_reuses_rendered_stack_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = fed._stack_delta
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fed, "_stack_delta", counted)
    decoded = fed.decode_exact_objdump_instruction_line(
        b"  401006: e8 15 00 00 00                call   401020 <helper>"
    )

    assert decoded is not None
    assert decoded.terminator == "call_direct"
    assert calls == 1


def test_streaming_control_line_reuses_raw_control_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = fed._raw_control
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fed, "_raw_control", counted)
    decoded = fed.decode_exact_objdump_instruction_line(
        b"  401006: e8 15 00 00 00                call   401020 <helper>"
    )

    assert decoded is not None
    assert decoded.terminator == "call_direct"
    assert calls == 1


def test_streaming_control_line_reuses_rendered_control_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = fed._rendered_control
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fed, "_rendered_control", counted)
    decoded = fed.decode_exact_objdump_instruction_line(
        b"  401006: e8 15 00 00 00                call   401020 <helper>"
    )

    assert decoded is not None
    assert decoded.terminator == "call_direct"
    assert calls == 1


def test_decode_rejects_unminted_or_foreign_control_evidence() -> None:
    raw = fed._RawInstruction(0x401000, b"\x90", "nop", "")
    other = fed._RawInstruction(0x401000, b"\x90", "nop", "")
    with pytest.raises(TypeError, match="classifier-minted"):
        fed._ControlEvidence(
            object(),
            raw,
            ("jump_direct", 0x401001),
            ("jump_direct", 0x401001),
        )

    evidence = fed._classify_control_evidence(raw)
    with pytest.raises(ManifestError, match="source disagrees"):
        fed._decode(other, control_evidence=evidence)


@pytest.mark.parametrize(
    "raw_line",
    [
        b"  401000: zz                            nop",
        b"  401000: 90                            nop\r",
        b"  401000: 90                            nop\x00",
        b"  401000: 90                            n\xc3\xb8p",
        b"x" * (8 * 1024 + 1),
    ],
)
def test_streaming_line_decoder_rejects_malformed_transport_rows(
    raw_line: bytes,
) -> None:
    with pytest.raises(ManifestError):
        fed.decode_exact_objdump_instruction_line(raw_line)


def test_streaming_line_decoder_rejects_nonbytes_and_att_syntax() -> None:
    with pytest.raises(TypeError, match="exact bytes"):
        fed.decode_exact_objdump_instruction_line("header")  # type: ignore[arg-type]
    with pytest.raises(ManifestError, match="Intel"):
        fed.decode_exact_objdump_instruction_line(
            b"  401000: 48 89 e5                      mov    %rsp,%rbp"
        )


def test_streaming_line_decoder_classifies_linear_prefixes_and_traps() -> None:
    ordinary = fed.decode_exact_objdump_instruction_line(
        b"  2a1d6: f0 83 2d f2 8e 1d 00 01    lock sub DWORD PTR [rip+0x1d8ef2],0x1"
    )
    assert ordinary is not None
    assert ordinary.terminator == "none"
    assert ordinary.fallthrough_rip == 0x2A1DE

    trap = fed.decode_exact_objdump_instruction_line(
        b"  28b45: 0f 0b                         ud2"
    )
    assert trap is not None
    assert trap.terminator == "trap"
    assert trap.fallthrough_rip is None

    notrack = fed.decode_exact_objdump_instruction_line(
        b"  401000: 3e ff e0                      notrack jmp rax"
    )
    assert notrack is not None
    assert notrack.terminator == "jump_indirect"


def test_streaming_line_decoder_rejects_raw_rendered_control_disagreement() -> None:
    with pytest.raises(ManifestError, match="control"):
        fed.decode_exact_objdump_instruction_line(
            b"  401000: e8 00 00 00 00                nop"
        )
    with pytest.raises(ManifestError, match="prefixed control"):
        fed.decode_exact_objdump_instruction_line(
            b"  401000: 3e ff e0                      lock sub DWORD PTR [rax],0x1"
        )
    with pytest.raises(ManifestError, match="trap"):
        fed.decode_exact_objdump_instruction_line(
            b"  401000: 0f 0b                         nop"
        )
    with pytest.raises(ManifestError, match="trap"):
        fed.decode_exact_objdump_instruction_line(
            b"  401000: 0f 0b 90                      ud2"
        )
    for forged in (
        b"  401000: f3 90                         call 401000",
        b"  401000: 3e e8 00 00 00 00             notrack call rax",
        b"  401000: f0 90                         lock nop",
        b"  401000: f3 f2 90                      repnz nop",
        b"  401000: 0f 05                         ud2",
        b"  401000: 0f 0b                         syscall",
        b"  401000: f3 90                         rep ud2",
        b"  401000: f0 90                         lock add DWORD PTR [rax],0x1",
        b"  401000: f0 01 c0                      lock add eax,eax",
        b"  401000: 3e 90                         ds hlt",
    ):
        with pytest.raises(ManifestError):
            fed.decode_exact_objdump_instruction_line(forged)


@pytest.mark.parametrize(
    ("raw_line", "terminator"),
    [
        (b"  401000: 0f 05                         syscall", "syscall"),
        (b"  401000: 0f 34                         sysenter", "trap"),
        (b"  401000: 0f 35                         sysexit", "trap"),
        (b"  401000: 48 0f 07                      sysretq", "trap"),
        (b"  401000: 48 0f 35                      sysexitq", "trap"),
        (b"  401000: 48 cf                         iretq", "trap"),
        (b"  401000: cd 80                         int 0x80", "trap"),
    ],
)
def test_streaming_line_decoder_classifies_exact_system_transfers(
    raw_line: bytes, terminator: str
) -> None:
    decoded = fed.decode_exact_objdump_instruction_line(raw_line)
    assert decoded is not None
    assert decoded.terminator == terminator
    assert decoded.fallthrough_rip == (
        decoded.end_rip if terminator == "syscall" else None
    )


def test_streaming_line_decoder_unwraps_bounded_gnu_prefix_heads() -> None:
    for raw_line in (
        b"  401000: 66 48 cf                      data16 iretq",
        b"  401000: 3e f4                         ds hlt",
    ):
        decoded = fed.decode_exact_objdump_instruction_line(raw_line)
        assert decoded is not None
        assert decoded.terminator == "trap"


def test_streaming_boundary_type_enforces_packed_uint64_invariants() -> None:
    with pytest.raises(ValueError, match="malformed"):
        fed.ExactObjdumpInstructionBoundary(2**64 - 1, b"\x90\x90", "none", None)
    with pytest.raises(ValueError, match="malformed"):
        fed.ExactObjdumpInstructionBoundary(1, b"\x90", "call_direct", None)
    with pytest.raises(ValueError, match="malformed"):
        fed.ExactObjdumpInstructionBoundary(1, b"\x90", "none", 2)
    with pytest.raises(ManifestError, match="malformed"):
        fed.decode_exact_objdump_instruction_line(
            b"10000000000000000: 90 nop"
        )


@pytest.mark.parametrize(
    ("needle", "replacement", "reason"),
    [
        (
            "e8 17 00 00 00                call   401020 <helper>",
            "0f 0b 90 90 90                ud2",
            "trap/syscall",
        ),
        (
            "48 89 e5                      mov    rbp,rsp",
            "48 89 c4                      mov    rsp,rax",
            "stack-pointer write",
        ),
        (
            "5d                            pop    rbp",
            "c9                            leave",
            "dynamic stack instruction",
        ),
        (
            "89 f8                         mov    eax,edi",
            "d9 ee                         fldz",
            "unsupported instruction",
        ),
        (
            "e8 17 00 00 00                call   401020 <helper>",
            "f3 0f ae e8 90                incsspq eax",
            "shadow-stack control|raw CET",
        ),
    ],
)
def test_reachable_unsupported_instruction_fails_closed(
        needle: str,
        replacement: str,
        reason: str,
) -> None:
    corrupted = OBJDUMP.replace(needle, replacement)

    with pytest.raises(ManifestError, match=reason):
        manifest(objdump_text=corrupted)


def test_selected_entry_must_be_file_backed_executable() -> None:
    bad_nm = NM.replace("0000000000401000", "0000000000402000", 1)

    with pytest.raises(ManifestError, match="outside executable"):
        manifest(nm_text=bad_nm)


def test_missing_or_duplicate_selected_symbols_are_rejected() -> None:
    with pytest.raises(ManifestError, match="missing root"):
        manifest(root_symbols=("absent",))
    with pytest.raises(ManifestError, match="duplicate root"):
        manifest(root_symbols=("root", "root"))


def test_missing_executable_segment_and_bad_identities_are_rejected() -> None:
    with pytest.raises(ManifestError, match="no executable PT_LOAD"):
        manifest(readelf_text=READELF.replace("R E", "R  "))
    with pytest.raises(ManifestError, match="image_sha256"):
        manifest(image_sha256="latest")
    with pytest.raises(ManifestError, match="ELF magic"):
        manifest(elf_bytes=b"bad" + make_elf()[3:])
    with pytest.raises(ManifestError, match="objdump profile"):
        manifest(objdump_profile="objdump -d")


def test_objdump_bytes_must_match_parent_supplied_elf() -> None:
    corrupted = bytearray(make_elf())
    corrupted[0x1000] ^= 0xFF

    with pytest.raises(ManifestError, match="disagree with ELF"):
        manifest(elf_bytes=bytes(corrupted))


def test_writable_executable_segment_is_rejected() -> None:
    with pytest.raises(ManifestError, match="writable executable"):
        manifest(readelf_text=READELF.replace("R E 0x1000", "RWE 0x1000"))


@pytest.mark.parametrize(
    ("offset", "value", "reason"),
    [
        (4, 1, "ELF64"),
        (5, 2, "little-endian"),
        (16, 3, "ET_EXEC"),
        (18, 3, "x86-64"),
    ],
)
def test_elf_class_endianness_type_and_machine_are_bound(
        offset: int,
        value: int,
        reason: str,
) -> None:
    corrupted = bytearray(make_elf())
    corrupted[offset] = value

    with pytest.raises(ManifestError, match=reason):
        manifest(elf_bytes=bytes(corrupted))


def test_exact_symbol_aliases_group_but_partial_overlap_rejects() -> None:
    aliases = NM + "0000000000401020 0000000000000006 t helper_alias\n"
    result = manifest(nm_text=aliases, direct_entry_symbols=("helper_alias",))
    helper = next(
        entry for entry in result.function_entries
        if entry.address == 0x401020
    )

    assert helper.names == ("helper", "helper_alias")
    assert helper.direct_scope is True

    overlap = NM + "0000000000401022 0000000000000004 t partial\n"
    with pytest.raises(ManifestError, match="partially overlap"):
        manifest(nm_text=overlap)


def test_weak_exact_alias_and_duplicate_local_names_are_unambiguous_only_by_scope(
) -> None:
    weak_alias = NM + "0000000000401020 0000000000000006 W weak_helper\n"
    result = manifest(
        nm_text=weak_alias,
        direct_entry_symbols=("weak_helper",),
    )
    helper = next(
        entry for entry in result.function_entries
        if entry.address == 0x401020
    )

    assert helper.names == ("helper", "weak_helper")
    assert helper.alias_symbol_types == ("W",)

    duplicate_local = NM + "0000000000401060 0000000000000002 t helper\n"
    result = manifest(
        nm_text=duplicate_local,
        direct_entry_symbols=(),
    )
    assert {entry.name for entry in result.function_entries} == {"root"}
    with pytest.raises(ManifestError, match="ambiguous direct"):
        manifest(nm_text=duplicate_local)


def test_external_direct_target_is_recorded_but_not_recursed() -> None:
    external_call = OBJDUMP.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "e8 37 00 00 00                call   401040 <dead>",
    )
    result = manifest(
        objdump_text=external_call,
        direct_entry_symbols=(),
    )
    call = next(item for item in result.instructions if item.address == 0x401004)

    assert call.direct_target_rip == 0x401040
    assert call.target_scope == "external"
    assert 0x401040 not in {item.address for item in result.instructions}


def test_ranged_decode_leaves_omitted_mid_instruction_target_external() -> None:
    full_mid = OBJDUMP.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "e8 38 00 00 00                call   401041 <dead+0x1>",
    )
    ranged_mid = full_mid.split("0000000000401040 <dead>:", 1)[0]
    result = manifest(
        objdump_text=ranged_mid,
        elf_bytes=make_elf(full_mid),
        direct_entry_symbols=(),
    )
    call = next(item for item in result.instructions if item.address == 0x401004)

    assert call.direct_target_rip == 0x401041
    assert call.target_scope == "external"
    with pytest.raises(ManifestError, match="mid-instruction"):
        manifest(objdump_text=full_mid, direct_entry_symbols=())


def test_legacy_prefixed_syscall_and_raw_rsp_write_cannot_hide_as_nop() -> None:
    prefixed_syscall = OBJDUMP.replace(
        "48 89 e5                      mov    rbp,rsp",
        "66 0f 05                      nop",
    )
    raw_rsp_write = OBJDUMP.replace(
        "48 89 e5                      mov    rbp,rsp",
        "48 89 c4                      nop",
    )

    with pytest.raises(ManifestError, match="legacy-prefixed"):
        manifest(objdump_text=prefixed_syscall)
    with pytest.raises(ManifestError, match="writes the stack pointer"):
        manifest(objdump_text=raw_rsp_write)


@pytest.mark.parametrize(
    "replacement",
    [
        "48 0f 05                      nop",
        "48 c3 90                      nop",
        "48 e8 00                      nop",
    ],
)
def test_rex_cannot_hide_control_or_trap_bytes(replacement: str) -> None:
    forged = OBJDUMP.replace(
        "48 89 e5                      mov    rbp,rsp",
        replacement,
    )

    with pytest.raises(ManifestError, match="REX-prefixed control/trap"):
        manifest(objdump_text=forged)


def test_missing_target_lookup_uses_sorted_index_not_linear_scan() -> None:
    class NoValues(dict):
        def values(self):
            raise AssertionError("linear instruction scan")

    instructions = NoValues({
        0x1000: fed._RawInstruction(0x1000, b"\x66\x90", "nop", ""),
        0x2000: fed._RawInstruction(0x2000, b"\xc3", "ret", ""),
    })
    starts = (0x1000, 0x2000)

    assert fed._instruction_at_or_external(
        0x3000, instructions, starts
    ) is None
    with pytest.raises(ManifestError, match="mid-instruction"):
        fed._instruction_at_or_external(0x1001, instructions, starts)


def test_scope_owner_lookup_uses_sorted_index_not_linear_scan() -> None:
    class NoIteration(tuple):
        def __iter__(self):
            raise AssertionError("linear scope scan")

    entry = fed.FunctionEntry(0x1000, 0x20, "root", "T")
    entries = NoIteration((entry,))

    assert fed._scope_owner(0x1008, 0x1009, entries, (0x1000,)) == entry
    assert fed._scope_owner(0x2000, 0x2001, entries, (0x1000,)) is None


def test_instruction_capacity_is_hard_bounded(monkeypatch) -> None:
    monkeypatch.setattr(fed, "_MAX_DECODED_INSTRUCTIONS", 2)

    with pytest.raises(ManifestError, match="count exceeds hard capacity"):
        manifest()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="live GNU ELF grammar is a Linux reference-lane check",
)
def test_live_gnu_binutils_elf_builds_recursive_manifest(
        tmp_path: Path,
) -> None:
    tools = ("gcc", "readelf", "objdump", "nm")
    if any(shutil.which(tool) is None for tool in tools):
        pytest.skip("live GNU compiler/binutils are unavailable")
    source = tmp_path / "map_probe.c"
    binary = tmp_path / "map_probe"
    source.write_text(
        "__attribute__((noinline)) int helper(int x) { return x + 1; }\n"
        "__attribute__((noinline)) int root(int x) { return helper(x); }\n"
        "int main(void) { return root(1) != 2; }\n",
        encoding="ascii",
    )
    environment = {**os.environ, "LC_ALL": "C"}

    def run(*args: str) -> str:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=environment,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stderr == ""
        return completed.stdout

    run(
        "gcc", "-std=c11", "-O1", "-fno-inline",
        "-fno-optimize-sibling-calls", "-fcf-protection=full", "-mshstk",
        "-no-pie", "-Wl,-z,shstk", "-Wl,--build-id=none",
        str(source), "-o", str(binary),
    )
    versions = ToolVersions(
        readelf=run("readelf", "--version").splitlines()[0],
        objdump=run("objdump", "--version").splitlines()[0],
        nm=run("nm", "--version").splitlines()[0],
    )
    result = build_manifest(
        run("readelf", "-hW", "-lW", str(binary)),
        run(
            "objdump", "-d", "-w", "-M", "intel", "--show-raw-insn",
            "--disassemble-zeroes", str(binary),
        ),
        run("nm", "-n", "-S", "--defined-only", str(binary)),
        elf_bytes=binary.read_bytes(),
        image_sha256=IMAGE,
        tool_versions=versions,
        objdump_profile=OBJDUMP_PROFILE,
        root_symbols=("root",),
        direct_entry_symbols=("helper",),
    )

    names = {entry.name for entry in result.function_entries}
    assert names == {"root", "helper"}
    assert any(
        instruction.terminator == "call_direct"
        and instruction.target_scope == "candidate"
        for instruction in result.instructions
    )


@pytest.mark.parametrize("elf_type", ["ET_EXEC", "ET_DYN"])
def test_exact_span_manifest_supports_exec_and_dyn_without_v1_schema_drift(
    elf_type: str,
) -> None:
    before = manifest().canonical_bytes()

    result = exact_span_manifest(elf_type=elf_type)

    assert result.backend == EXACT_SPAN_BACKEND
    assert result.elf_type == elf_type
    assert result.spans == (ExactSpan(0x401000, 0x40100B),)
    assert [item.address for item in result.instructions] == [
        0x401000,
        0x401001,
        0x401004,
        0x401009,
        0x40100A,
    ]
    assert result.selected_spans_complete is True
    assert result.whole_object_complete is False
    assert result.non_authoritative is True
    assert manifest().canonical_bytes() == before


def test_exact_span_manifest_is_canonical_and_binds_raw_span_bytes() -> None:
    first = exact_span_manifest()
    payload = json.loads(first.canonical_bytes())

    assert payload["decoded_spans"][0]["raw_sha256"] == hashlib.sha256(
        make_elf()[0x1000:0x100B]
    ).hexdigest()
    assert first.digest() == exact_span_manifest().digest()
    assert first.instructions[2].target_scope == "external"


def test_exact_span_manifest_rejects_gaps_extras_and_mid_instruction_targets() -> None:
    root_text = OBJDUMP.split("0000000000401020 <helper>:", 1)[0]
    with pytest.raises(ManifestError, match="exactly tile"):
        exact_span_manifest(
            objdump_text=root_text.replace(
                "  401001: 48 89 e5                      mov    rbp,rsp\n", ""
            )
        )
    with pytest.raises(ManifestError, match="outside the exact"):
        exact_span_manifest(objdump_text=OBJDUMP)
    forged = root_text.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "e8 f9 ff ff ff                call   401002 <root+0x2>",
    )
    with pytest.raises(ManifestError, match="mid-instruction"):
        exact_span_manifest(
            objdump_text=forged,
            elf_bytes=make_elf(forged),
        )


def test_exact_span_manifest_rejects_readelf_type_and_elf_byte_disagreement() -> None:
    with pytest.raises(ManifestError, match="header disagrees"):
        exact_span_manifest(
            elf_type="ET_DYN",
            readelf_text=READELF,
        )
    corrupted = bytearray(make_elf())
    corrupted[0x1000] ^= 0xFF
    with pytest.raises(ManifestError, match="disagree with ELF"):
        exact_span_manifest(elf_bytes=bytes(corrupted))


def test_exact_span_manifest_rejects_noncanonical_or_non_rx_spans() -> None:
    with pytest.raises(ManifestError, match="canonical"):
        exact_span_manifest(
            spans=(
                ExactSpan(0x401009, 0x40100B),
                ExactSpan(0x401000, 0x401004),
            )
        )
    with pytest.raises(ManifestError, match="file-backed RX"):
        exact_span_manifest(spans=(ExactSpan(0x402000, 0x402001),))


def test_exact_span_additively_models_returning_syscall_without_relaxing_v1() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1002] = b"\x0f\x05"
    result = exact_span_manifest(
        objdump_text="  401000: 0f 05                         syscall\n",
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401002),),
    )

    instruction = result.instructions[0]
    assert instruction.terminator == "syscall"
    assert instruction.fallthrough_rip == 0x401002
    assert instruction.stack_delta == 0
    with pytest.raises(ValueError, match="SYSCALL rendering disagrees"):
        fed.ExactDecodedInstruction(
            0x401000,
            b"\x0f\x05",
            "syscall",
            "",
            8,
            "ret",
            None,
            None,
            "none",
            hashlib.sha256(b"\x0f\x05").hexdigest(),
        )
    with pytest.raises(ManifestError, match="trap/syscall"):
        manifest(
            objdump_text=OBJDUMP.replace(
                "e8 17 00 00 00                call   401020 <helper>",
                "0f 05 90 90 90                syscall",
            )
        )


def test_exact_span_models_terminal_hlt_without_relaxing_recursive_lane() -> None:
    raw = bytearray(make_elf())
    raw[0x1000] = 0xF4
    result = exact_span_manifest(
        objdump_text="  401000: f4                            hlt\n",
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401001),),
    )

    instruction = result.instructions[0]
    assert instruction.terminator == "trap"
    assert instruction.fallthrough_rip is None
    assert instruction.direct_target_rip is None
    assert instruction.stack_delta == 0

    with pytest.raises(ValueError, match="terminal trap disagrees"):
        fed.ExactDecodedInstruction(
            0x401000,
            b"\x90",
            "hlt",
            "",
            0,
            "trap",
            None,
            None,
            "none",
            hashlib.sha256(b"\x90").hexdigest(),
        )
    with pytest.raises(ValueError, match="terminal trap disagrees"):
        fed.ExactDecodedInstruction(
            0x401000,
            b"\xf4",
            "hlt",
            "",
            8,
            "ret",
            None,
            None,
            "none",
            hashlib.sha256(b"\xf4").hexdigest(),
        )

    forged_raw = bytearray(make_elf())
    forged_raw[0x1000:0x1002] = b"\xf4\x90"
    with pytest.raises(ManifestError, match="terminal trap disagrees"):
        exact_span_manifest(
            objdump_text="  401000: f4 90                         hlt\n",
            elf_bytes=bytes(forged_raw),
            spans=(ExactSpan(0x401000, 0x401002),),
        )

    trap_text = OBJDUMP.replace(
        "e8 17 00 00 00                call   401020 <helper>",
        "f4                            hlt",
    )
    with pytest.raises(ManifestError, match="trap/syscall"):
        manifest(objdump_text=trap_text)


@pytest.mark.parametrize(
    ("raw_bytes", "rendered", "mnemonic", "register", "stack_delta"),
    [
        (b"\x3e\xff\xe0", "notrack jmp rax", "jmp", "rax", 0),
        (b"\x3e\xff\xe1", "notrack jmp rcx", "jmp", "rcx", 0),
        (b"\x3e\x41\xff\xe2", "notrack jmp r10", "jmp", "r10", 0),
        (b"\x3e\xff\xd0", "notrack call rax", "call", "rax", -8),
    ],
)
def test_exact_span_narrowly_normalizes_register_notrack_control(
    raw_bytes: bytes,
    rendered: str,
    mnemonic: str,
    register: str,
    stack_delta: int,
) -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1000 + len(raw_bytes)] = raw_bytes
    result = exact_span_manifest(
        objdump_text=(
            f"  401000: {raw_bytes.hex(' '):<30} {rendered}\n"
        ),
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401000 + len(raw_bytes)),),
    )

    instruction = result.instructions[0]
    assert instruction.raw_bytes == raw_bytes
    assert instruction.mnemonic == mnemonic
    assert instruction.operands == register
    assert instruction.terminator == (
        "call_indirect" if mnemonic == "call" else "jump_indirect"
    )
    assert instruction.target_scope == "explicit_indirect"
    assert instruction.stack_delta == stack_delta
    assert instruction.fallthrough_rip == (
        instruction.end_rip if mnemonic == "call" else None
    )


def test_exact_span_notrack_bytes_and_rendering_fail_closed() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1003] = b"\x3e\xff\xe0"
    with pytest.raises(ManifestError, match="NOTRACK control disagrees"):
        exact_span_manifest(
            objdump_text="  401000: 3e ff e0                      jmp rax\n",
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401003),),
        )
    with pytest.raises(ManifestError, match="NOTRACK control disagrees"):
        exact_span_manifest(
            objdump_text="  401000: 3e ff e0                      notrack jmp rcx\n",
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401003),),
        )

    memory = bytearray(raw)
    memory[0x1000:0x1003] = b"\x3e\xff\x20"
    with pytest.raises(ManifestError, match="NOTRACK control disagrees"):
        exact_span_manifest(
            objdump_text=(
                "  401000: 3e ff 20                      "
                "notrack jmp QWORD PTR [rax]\n"
            ),
            elf_bytes=bytes(memory),
            spans=(ExactSpan(0x401000, 0x401003),),
        )


@pytest.mark.parametrize(
    ("raw_bytes", "rendered"),
    [
        (b"\x64\x48\x8b\x04\x25\x28\x00\x00\x00", "mov rax,QWORD PTR fs:0x28"),
        (b"\x66\x0f\xef\xc0", "pxor xmm0,xmm0"),
        (b"\x66\x0f\x16\x4f\x08", "movhpd xmm1,QWORD PTR [rdi+0x8]"),
        (b"\x66\x0f\x73\xfa\x02", "pslldq xmm2,0x2"),
        (b"\x66\x0f\x61\xc9", "punpcklwd xmm1,xmm1"),
        (b"\x66\x0f\x70\xc9\x00", "pshufd xmm1,xmm1,0x0"),
        (b"\x66\x0f\xc6\xca\x01", "shufpd xmm1,xmm2,0x1"),
        (b"\x66\x90", "xchg ax,ax"),
        (b"\xf3\x48\xab", "rep stos QWORD PTR es:[rdi],rax"),
        (
            b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
            "cs nop WORD PTR [rax+rax*1+0x0]",
        ),
        (
            b"\x66\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
            "data16 cs nop WORD PTR [rax+rax*1+0x0]",
        ),
        (
            b"\x66\x66\x66\x64\x48\x8b\x04\x25\x00\x00\x00\x00",
            "data16 data16 data16 mov rax,QWORD PTR fs:0x0",
        ),
        (
            b"\xf0\x49\x0f\xb1\x55\x00",
            "lock cmpxchg QWORD PTR [r13+0x0],rdx",
        ),
        (b"\xf2\x4c\x89\xe6", "repnz mov rsi,r12"),
    ],
)
def test_exact_span_accepts_byte_screened_prefixed_ordinary_rows(
    raw_bytes: bytes,
    rendered: str,
) -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1000 + len(raw_bytes)] = raw_bytes
    result = exact_span_manifest(
        objdump_text=(
            f"  401000: {raw_bytes.hex(' '):<44} {rendered}\n"
        ),
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401000 + len(raw_bytes)),),
    )

    instruction = result.instructions[0]
    assert instruction.raw_bytes == raw_bytes
    assert instruction.stack_delta == 0
    assert instruction.terminator == "none"
    assert instruction.fallthrough_rip == instruction.end_rip


def test_exact_span_normalizes_byte_bound_repnz_register_mov() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1004] = b"\xf2\x4c\x89\xe6"
    result = exact_span_manifest(
        objdump_text=(
            "  401000: f2 4c 89 e6                   repnz mov rsi,r12\n"
        ),
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401004),),
    )
    instruction = result.instructions[0]

    assert instruction.mnemonic == "mov"
    assert instruction.operands == "rsi,r12"
    assert instruction.raw_bytes == b"\xf2\x4c\x89\xe6"
    assert instruction.stack_delta == 0
    assert instruction.fallthrough_rip == 0x401004


@pytest.mark.parametrize(
    ("raw_bytes", "rendered", "mnemonic", "operands"),
    (
        (
            b"\xf3\x48\xab",
            "rep stos QWORD PTR es:[rdi],rax",
            "stosq",
            "qword ptr es:[rdi],rax",
        ),
        (
            b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
            "cs nop WORD PTR [rax+rax*1+0x0]",
            "nop",
            "word ptr [rax+rax*1+0x0]",
        ),
        (
            b"\xf0\x49\x0f\xb1\x55\x00",
            "lock cmpxchg QWORD PTR [r13+0x0],rdx",
            "cmpxchg",
            "qword ptr [r13+0x0],rdx",
        ),
    ),
)
def test_exact_span_normalizes_prefixed_operations_for_policy_consumers(
    raw_bytes: bytes,
    rendered: str,
    mnemonic: str,
    operands: str,
) -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1000 + len(raw_bytes)] = raw_bytes
    result = exact_span_manifest(
        objdump_text=f"  401000: {raw_bytes.hex(' '):<44} {rendered}\n",
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401000 + len(raw_bytes)),),
    )

    instruction = result.instructions[0]
    assert instruction.mnemonic == mnemonic
    assert instruction.operands == operands


def test_exact_span_reports_authenticated_trailing_rex_boundary() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1002] = b"\x90\x48"

    with pytest.raises(fed.TruncatedExactSpanError) as observed:
        exact_span_manifest(
            objdump_text=(
                "  401000: 90                            nop\n"
                "  401001: 48                            rex.W\n"
            ),
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401002),),
        )

    assert observed.value.retry_end == 0x401001


def test_exact_span_reports_unsupported_suffix_boundary() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1003] = b"\x90\x66\xd9"

    with pytest.raises(fed.UnsupportedExactSpanSuffixError) as observed:
        exact_span_manifest(
            objdump_text=(
                "  401000: 90                            nop\n"
                "  401001: 66 d9                         fldz\n"
            ),
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401003),),
        )

    assert observed.value.retry_end == 0x401001
    assert observed.value.mnemonic == "fldz"
    prefix = observed.value.prefix_manifest
    assert type(prefix) is fed.ExactSpanManifest
    assert prefix.spans == (ExactSpan(0x401000, 0x401001),)
    assert tuple(row.address for row in prefix.instructions) == (0x401000,)


def test_exact_span_reports_contiguous_decoded_prefix_boundary() -> None:
    root_text = OBJDUMP.split("0000000000401020 <helper>:", 1)[0]

    with pytest.raises(fed.TruncatedExactSpanError) as observed:
        exact_span_manifest(
            objdump_text=root_text.replace(
                "  40100a: c3                            ret\n",
                "",
            ),
        )

    assert observed.value.retry_end == 0x40100A


@pytest.mark.parametrize(
    ("raw_bytes", "rendered", "reason"),
    [
        (b"\x66\x50", "push ax", "legacy-prefixed stack"),
        (b"\x66\xe8\x00\x00\x00\x00", "call 401006", "legacy-prefixed control"),
        (b"\xf3\x0f\x1e\xc8", "nop", "shadow-stack control"),
        (
            b"\xf0\x48\x01\x18",
            "lock add QWORD PTR [rax],rbx",
            "unsupported legacy-prefixed",
        ),
        (b"\x66\x48\x89\xc4", "mov rsp,rax", "stack pointer|stack-pointer"),
        (b"\x66\x66\x90", "xchg ax,ax", "prefix sequence"),
        (b"\x66\x90", "fldz", "unsupported legacy-prefixed"),
        (
            b"\xf0\x48\x0f\xb1\xd0",
            "lock cmpxchg rax,rdx",
            "unsupported legacy-prefixed",
        ),
        (
            b"\x66\x66\x90",
            "data16 data16 mov rax,rax",
            "unsupported legacy-prefixed",
        ),
        (
            b"\xf2\x4c\x89\xe6",
            "repnz mov rax,rbx",
            "unsupported legacy-prefixed",
        ),
        (
            b"\xf2\x48\x89\x00",
            "repnz mov QWORD PTR [rax],rax",
            "unsupported legacy-prefixed",
        ),
    ],
)
def test_exact_span_prefixed_control_stack_and_forgery_fail_closed(
    raw_bytes: bytes,
    rendered: str,
    reason: str,
) -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1000 + len(raw_bytes)] = raw_bytes
    with pytest.raises(ManifestError, match=reason):
        exact_span_manifest(
            objdump_text=(
                f"  401000: {raw_bytes.hex(' '):<44} {rendered}\n"
            ),
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401000 + len(raw_bytes)),),
        )


def test_exact_span_rejects_forged_rep_string_width() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1003] = b"\xf3\x48\xab"

    with pytest.raises(ManifestError, match="REP string width disagrees"):
        exact_span_manifest(
            objdump_text=(
                "  401000: f3 48 ab                      "
                "rep stos BYTE PTR es:[rdi],al\n"
            ),
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401000, 0x401003),),
        )


def test_recursive_v1_rejects_exact_span_only_xchg_vocabulary() -> None:
    xchg = OBJDUMP.replace(
        "48 89 e5                      mov    rbp,rsp",
        "91                            xchg   ecx,eax\n"
        "  401002: 90                            nop\n"
        "  401003: 90                            nop",
    )

    with pytest.raises(ManifestError, match="unsupported instruction"):
        manifest(objdump_text=xchg)


@pytest.mark.parametrize(
    ("raw_bytes", "rendered"),
    [
        (b"\xc4\xe2\x70\xf3\xd1", "blsmsk ecx,ecx"),
        (b"\x0f\x16\x45\xd8", "movhps xmm0,QWORD PTR [rbp-0x28]"),
        (b"\xc5\xfe\x7f\x07", "vmovdqu YMMWORD PTR [rdi],ymm0"),
        (b"\xc5\xfd\x74\xf1", "vpcmpeqb ymm6,ymm0,ymm1"),
        (b"\xc5\xfd\xd7\xce", "vpmovmskb ecx,ymm6"),
        (b"\xc5\xf8\x77", "vzeroupper"),
    ],
)
def test_exact_span_accepts_bounded_unprefixed_vector_vocabulary(
    raw_bytes: bytes,
    rendered: str,
) -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1000 + len(raw_bytes)] = raw_bytes
    result = exact_span_manifest(
        objdump_text=f"  401000: {raw_bytes.hex(' '):<30} {rendered}\n",
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401000 + len(raw_bytes)),),
    )

    instruction = result.instructions[0]
    assert instruction.terminator == "none"
    assert instruction.stack_delta == 0
    assert instruction.fallthrough_rip == instruction.end_rip


def test_exact_span_narrowly_accepts_cpuid_and_xgetbv_bytes() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1005] = b"\x0f\xa2\x0f\x01\xd0"
    result = exact_span_manifest(
        objdump_text=(
            "  401000: 0f a2                         cpuid\n"
            "  401002: 0f 01 d0                      xgetbv\n"
        ),
        elf_bytes=bytes(raw),
        spans=(ExactSpan(0x401000, 0x401005),),
    )

    assert [item.mnemonic for item in result.instructions] == ["cpuid", "xgetbv"]
    assert [item.stack_delta for item in result.instructions] == [0, 0]
    assert [item.terminator for item in result.instructions] == ["none", "none"]
    assert [item.fallthrough_rip for item in result.instructions] == [
        0x401002,
        0x401005,
    ]

    forged = bytearray(raw)
    forged[0x1001] = 0xA3
    with pytest.raises(ManifestError, match="CPUID disagrees"):
        exact_span_manifest(
            objdump_text="  401000: 0f a3                         cpuid\n",
            elf_bytes=bytes(forged),
            spans=(ExactSpan(0x401000, 0x401002),),
        )
    with pytest.raises(ManifestError, match="XGETBV disagrees"):
        exact_span_manifest(
            objdump_text="  401002: 0f 01 d0                      xgetbv eax\n",
            elf_bytes=bytes(raw),
            spans=(ExactSpan(0x401002, 0x401005),),
        )


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic"),
    [(b"\x0f\xa2", "cpuid"), (b"\x0f\x01\xd0", "xgetbv")],
)
def test_recursive_v1_rejects_exact_span_cpu_state_extensions(
    raw_bytes: bytes,
    mnemonic: str,
) -> None:
    objdump_text = (
        "0000000000401000 <root>:\n"
        f"  401000: {raw_bytes.hex(' '):<29} {mnemonic}\n"
        "  401003: c3                            ret\n"
    )
    if len(raw_bytes) == 2:
        objdump_text = objdump_text.replace("401003", "401002")
    with pytest.raises(ManifestError, match="unsupported instruction"):
        manifest(
            objdump_text=objdump_text,
            nm_text=(
                "0000000000401000 0000000000000004 T root\n"
                "0000000000401020 0000000000000006 t helper\n"
            ),
            direct_entry_symbols=(),
        )


def test_instruction_stack_deltas_must_fit_signed_64_bits() -> None:
    with pytest.raises(ValueError, match="stack_delta must fit int64"):
        fed.DecodedInstruction(
            0x401000,
            b"\x90",
            "nop",
            "",
            1 << 63,
            "none",
            None,
            None,
            "none",
            hashlib.sha256(b"\x90").hexdigest(),
        )
    with pytest.raises(ValueError, match="stack delta must fit int64"):
        fed.ExactDecodedInstruction(
            0x401000,
            b"\x90",
            "nop",
            "",
            -(1 << 63) - 1,
            "none",
            0x401001,
            None,
            "none",
            hashlib.sha256(b"\x90").hexdigest(),
        )
