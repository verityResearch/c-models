"""Hostile contracts for the planning-only G6I10S RIP census."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.verification import forward_edge_relocation_absent_rip_census as census
from src.verification.forward_edge_independent_rule_reachability import (
    IndirectSiteDisposition,
)
from src.verification.forward_edge_lazy_jump_slot_rule_reachability import (
    LazyJumpSlotRuleReachabilityInventory,
)
from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification import forward_edge_loader_relro_hook_plan as hook_plan
from src.verification import (
    forward_edge_relocation_absent_terminal_zero_plan as zero_plan,
)
from src.verification import (
    forward_edge_asan_interceptor_writer_plan as asan_writer_plan,
)
from src.verification import (
    forward_edge_asan_interceptor_terminal_binding as asan_terminal,
)
from src.verification import (
    forward_edge_asan_interceptor_write_history_plan as asan_history,
)
from src.verification import (
    forward_edge_asan_interceptor_write_history_binding as asan_history_binding,
)
from src.verification import forward_edge_tool_runner as tool_runner
from src.verification.forward_edge_asan_interceptor_write_block import (
    bind_asan_interceptor_write_block,
)
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    PRE_INSTRUCTION_REGISTER_NAMES,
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
from src.verification.forward_edge_nonzero_addend_rip_slot_plan import (
    RELOCATION_ABSENT,
    NonzeroAddendRipSlotDisposition,
    NonzeroAddendRipSlotMonitorPlan,
)
from src.verification.forward_edge_pre_root_indirect import ExactIndirectOperand
from src.verification.forward_edge_resolver_rip_frontier_provenance import (
    RETAINED_ABSENT,
    ResolverRipFrontierDisposition,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
)


def _elf(
    path,
    size: int,
    sites: list[tuple[int, str, int]],
    writers: list[tuple[int, int, int]],
    *,
    writer_damage: str | None = None,
    layout_damage: str | None = None,
    bss_slots: bool = False,
    asan_writer: bool = False,
    asan_damage: str | None = None,
) -> bytes:
    raw = bytearray(size)
    ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    raw[:64] = ident + struct.pack(
        "<HHIQQQIHHHHHH", 2, 62, 1, 0, 64, 0, 0, 64, 56, 3, 0, 0, 0
    )
    for site, terminator, slot in sites:
        opcode = b"\xff\x15" if terminator == "call_indirect" else b"\xff\x25"
        raw[site : site + 6] = opcode + (slot - site - 6).to_bytes(
            4, "little", signed=True
        )
    for ordinal, (slot, writer, source) in enumerate(writers):
        rex = 0x4C if source >= 8 else 0x48
        modrm = ((source & 7) << 3) | 0x05
        destination = slot + (1 if writer_damage == "destination" and ordinal == 0 else 0)
        instruction = bytes((rex, 0x89, modrm)) + (
            destination - writer - 7
        ).to_bytes(4, "little", signed=True)
        if writer_damage == "opcode" and ordinal == 0:
            instruction = instruction[:1] + b"\x88" + instruction[2:]
        elif writer_damage == "source" and ordinal == 0:
            instruction = instruction[:2] + bytes((instruction[2] ^ 0x08,)) + instruction[3:]
        raw[writer : writer + 7] = instruction
    if asan_writer:
        for address, slot, kind in asan_writer_plan._MATERIALIZATIONS:
            instruction = asan_writer_plan._rip_bytes(address, slot, kind)
            raw[address : address + len(instruction)] = instruction
            call_address = asan_writer_plan._REGISTRATION_CALLS.get(address)
            if call_address is not None:
                if call_address == address + 10:
                    raw[address + 7 : address + 10] = b"\x4c\x89\xe7"
                call = asan_writer_plan._direct_call_bytes(call_address)
                raw[call_address : call_address + len(call)] = call
        raw[
            asan_writer_plan.WRITER_ENTRY_VIRTUAL_ADDRESS :
            asan_writer_plan.WRITER_ENTRY_VIRTUAL_ADDRESS + 4
        ] = b"\xf3\x0f\x1e\xfa"
        raw[0x4F9954 : 0x4F9957] = b"\x49\x89\xf4"
        for address in asan_writer_plan.WRITER_STORE_VIRTUAL_ADDRESSES:
            raw[address : address + 4] = b"\x49\x89\x04\x24"
        damage_offsets = {
            "materialization": asan_writer_plan._MATERIALIZATIONS[0][0],
            "call": next(iter(asan_writer_plan._REGISTRATION_CALLS.values())),
            "handoff": next(iter(asan_writer_plan._REGISTRATION_CALLS)) + 7,
            "entry": asan_writer_plan.WRITER_ENTRY_VIRTUAL_ADDRESS,
            "retain": 0x4F9954,
            "store": asan_writer_plan.WRITER_STORE_VIRTUAL_ADDRESSES[0],
            "elf_type": 16,
        }
        if asan_damage is not None:
            raw[damage_offsets[asan_damage]] ^= 1
    rx_end = max(
        [site + 6 for site, _terminator, _slot in sites]
        + [writer + 7 for _slot, writer, _source in writers]
        + (
            [asan_writer_plan.WRITER_STORE_VIRTUAL_ADDRESSES[-1] + 4]
            if asan_writer
            else []
        )
    )
    if writer_damage == "bounds" and writers:
        rx_end = writers[0][1] + 3
    slots = [slot for _site, _terminator, slot in sites]
    rw_start = (
        min(slots) // 4096 * 4096 - 4096
        if bss_slots
        else min(slots)
    )
    rw_end = max(slots) + 8
    rw_file_end = rw_start + 4096 if bss_slots else rw_end
    rx_flags = 4 if layout_damage == "writer_flags" else 5
    rw_flags = 4 if layout_damage == "destination_flags" else 6
    relro_start = rw_end + 16 if layout_damage == "relro" else rw_start
    headers = (
        struct.pack("<IIQQQQQQ", 1, rx_flags, 0, 0, 0, rx_end, rx_end, 4096),
        struct.pack(
            "<IIQQQQQQ",
            1,
            rw_flags,
            rw_start,
            rw_start,
            rw_start,
            rw_file_end - rw_start,
            rw_end - rw_start,
            4096,
        ),
        struct.pack(
            "<IIQQQQQQ",
            0x6474E552,
            4,
            rw_start,
            relro_start,
            relro_start,
            rw_end - rw_start,
            rw_end - rw_start,
            1,
        ),
    )
    for ordinal, header in enumerate(headers):
        start = 64 + ordinal * 56
        raw[start : start + 56] = header
    path.write_bytes(raw)
    return bytes(raw)


def _sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    writer_damage: str | None = None,
    layout_damage: str | None = None,
    asan_damage: str | None = None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = census._EXPECTED_ROWS
    by_object = {
        index: [(site, term, slot) for obj, site, term, slot, _kind in rows if obj == index]
        for index in (0, 1)
    }
    app_path = tmp_path / "app"
    loader_path = tmp_path / "loader"
    app_raw = _elf(
        app_path,
        11_100_000,
        by_object[0],
        [],
        bss_slots=True,
        asan_writer=True,
        asan_damage=asan_damage,
    )
    loader_raw = _elf(
        loader_path,
        300_000,
        by_object[1],
        [
            (slot, writer, source)
            for obj, slot, writer, source in census._INITIALIZER_WRITES
            if obj == 1
        ],
        writer_damage=writer_damage,
        layout_damage=layout_damage,
    )
    library_paths = tuple(tmp_path / name for name in ("libm", "libc", "libgcc"))
    library_raw = tuple(
        _elf(path, 0x3000, [(0x1100, "call_indirect", 0x2100)], [])
        for path in library_paths
    )
    paths = (app_path, loader_path, *library_paths)
    raws = (app_raw, loader_raw, *library_raw)
    descriptors = tuple(os.open(path, os.O_RDWR) for path in paths)
    held = []
    for index, (path, raw, descriptor) in enumerate(
        zip(paths, raws, descriptors, strict=True)
    ):
        stat = os.fstat(descriptor)
        held.append(RuntimeHeldObject(
            index,
            str(path),
            hashlib.sha256(raw).hexdigest(),
            len(raw),
            f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}",
            stat.st_ino,
            descriptor,
        ))
    monkeypatch.setattr(census, "_APP_SHA256", held[0].sha256)
    monkeypatch.setattr(asan_writer_plan, "_APP_SHA256", held[0].sha256)
    monkeypatch.setattr(
        asan_writer_plan,
        "EXPECTED_WRITER_ENTRY_CALL_COUNT",
        asan_writer_plan.EXPECTED_SLOT_COUNT,
    )
    monkeypatch.setattr(
        asan_writer_plan,
        "EXPECTED_DYNAMIC_WRITER_ENTRY_CALL_COUNT",
        0,
    )
    monkeypatch.setattr(census, "_LOADER_SHA256", held[1].sha256)
    monkeypatch.setattr(census, "_LIBC_SHA256", held[3].sha256)

    frontier = []
    dispositions = []
    reachable = []
    for obj, site_value, terminator, slot, _kind in rows:
        site = ObjectRelativeLocation(obj, site_value)
        operand = ExactIndirectOperand(
            terminator,
            "memory",
            None,
            None,
            None,
            1,
            slot - site_value - 6,
            True,
            6,
        )
        frontier.append(ResolverRipFrontierDisposition(
            site, terminator, operand, slot, RETAINED_ABSENT, (), ()
        ))
        dispositions.append(NonzeroAddendRipSlotDisposition(
            site,
            terminator,
            slot,
            RETAINED_ABSENT,
            RELOCATION_ABSENT,
            1,
            (RETAINED_ABSENT,),
            False,
            None,
            None,
            None,
            None,
            None,
        ))
        reachable.append(IndirectSiteDisposition(
            site, terminator, "missing_family", None
        ))

    plan = object.__new__(NonzeroAddendRipSlotMonitorPlan)
    object.__setattr__(plan, "plan_sha256", "a" * 64)
    object.__setattr__(plan, "dispositions", tuple(dispositions))
    object.__setattr__(plan, "_frontier", SimpleNamespace(dispositions=tuple(frontier)))
    root_seal = object.__new__(census.RuntimeObjectSeal)
    object.__setattr__(root_seal, "held_objects", tuple(held))
    loader_bias = 0x70000000
    libc_bias = 0x71000000
    loader_slots = [
        slot
        for obj, _site, _term, slot, kind in rows
        if obj == 1 and kind == census.LOADER_RELRO_RUNTIME_HOOK
    ]
    loader_map_start = loader_bias + min(loader_slots) // 4096 * 4096
    loader_map_end = loader_bias + (max(loader_slots) + 8 + 4095) // 4096 * 4096
    app_slots = [slot for _site, _terminator, slot in by_object[0]]
    app_file_start = min(app_slots) // 4096 * 4096 - 4096
    app_bss_start = app_file_start + 4096
    app_bss_end = (max(app_slots) + 8 + 4095) // 4096 * 4096
    object.__setattr__(
        root_seal,
        "maps",
        (
            RuntimeObjectMap(
                loader_bias + 0x1000,
                loader_bias + 0x2000,
                "r-xp",
                0x1000,
                held[1].device,
                held[1].inode,
                str(loader_path),
            ),
            RuntimeObjectMap(
                loader_map_start,
                loader_map_end,
                "r--p",
                loader_map_start - loader_bias,
                held[1].device,
                held[1].inode,
                str(loader_path),
            ),
            RuntimeObjectMap(
                0x401000,
                0x403000,
                "r-xp",
                0x1000,
                held[0].device,
                held[0].inode,
                str(app_path),
            ),
            RuntimeObjectMap(
                app_file_start,
                app_bss_start,
                "rw-p",
                app_file_start,
                held[0].device,
                held[0].inode,
                str(app_path),
            ),
            RuntimeObjectMap(
                app_bss_start,
                app_bss_end,
                "rw-p",
                0,
                "00:00",
                0,
                "",
            ),
            RuntimeObjectMap(
                libc_bias + 0x1000,
                libc_bias + 0x3000,
                "r-xp",
                0x1000,
                held[3].device,
                held[3].inode,
                str(library_paths[1]),
            ),
        ),
    )
    object.__setattr__(
        root_seal,
        "load_biases",
        (
            (0, 0),
            (1, loader_bias),
            (2, 0x72000000),
            (3, libc_bias),
            (4, 0x73000000),
        ),
    )
    object.__setattr__(root_seal, "seal_sha256", "c" * 64)
    object.__setattr__(
        plan, "_inventory", SimpleNamespace(_root_seal=root_seal)
    )
    terminal = SimpleNamespace(
        _planning_plan=SimpleNamespace(_g6i10m_plan=plan),
        session_sha256="d" * 64,
    )
    reachability = object.__new__(LazyJumpSlotRuleReachabilityInventory)
    object.__setattr__(reachability, "inventory_sha256", "b" * 64)
    object.__setattr__(reachability, "dispositions", tuple(reachable))
    object.__setattr__(
        reachability, "_binding", SimpleNamespace(_terminal=terminal)
    )
    monkeypatch.setattr(
        NonzeroAddendRipSlotMonitorPlan,
        "canonical_bytes",
        lambda self, _deadline=None: b"g6i10m",
    )
    monkeypatch.setattr(
        LazyJumpSlotRuleReachabilityInventory,
        "canonical_bytes",
        lambda self, _deadline=None: b"g6i10r",
    )
    monkeypatch.setattr(
        census.RuntimeObjectSeal,
        "canonical_bytes",
        lambda self: b"root",
    )
    return reachability, plan, descriptors


def _static_asan_target_values(root) -> tuple[int, ...]:
    biases = dict(root.load_biases)
    return (
        biases[0] + 0x401100,
        biases[0] + 0x401110,
        biases[0] + 0x401120,
        biases[3] + 0x1100,
        biases[3] + 0x1110,
    )


def test_loader_relro_hook_plan_mints_five_reads_without_targets_or_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        result = hook_plan.build_loader_relro_hook_read_plan(source)
        assert result.site_count == 7
        assert result.slot_count == 5
        assert result.initializer_write_count == 10
        assert [len(row.sites) for row in result.reads] == [1, 3, 1, 1, 1]
        assert all(row.map_permissions == "r--p" for row in result.reads)
        payload = result.canonical_payload()
        wire = json.dumps(payload, sort_keys=True)
        assert payload["flags"]["runtime_words_observed"] is False
        assert payload["flags"]["runtime_targets_bound"] is False
        assert payload["flags"]["initializer_branch_observed"] is False
        assert payload["flags"]["independent_rules_emitted"] is False
        assert payload["flags"]["verifier_authority"] is False
        assert '"runtime_value"' not in wire
        assert '"target"' not in wire
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_plan_mints_three_reads_without_observation_or_disposition(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        result = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        assert result.site_count == 3
        assert result.slot_count == 3
        assert tuple(
            read.slot.virtual_address for read in result.reads
        ) == zero_plan.EXPECTED_SLOT_VIRTUAL_ADDRESSES
        assert all(read.map_permissions == "rw-p" for read in result.reads)
        payload = result.canonical_payload()
        wire = json.dumps(payload, sort_keys=True)
        assert payload["flags"]["runtime_words_observed"] is False
        assert (
            payload["flags"]["terminal_zero_dispositions_bound"] is False
        )
        assert payload["flags"]["independent_rules_emitted"] is False
        assert payload["flags"]["target_inference_performed"] is False
        assert payload["flags"]["verifier_authority"] is False
        assert '"runtime_value"' not in wire
        assert '"disposition"' not in wire
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_writer_plan_binds_complete_static_catalog_without_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        result = asan_writer_plan.build_asan_interceptor_writer_plan(source)
        assert result.site_count == 17
        assert result.slot_count == 11
        assert result.materialization_count == 37
        assert sum(
            row.kind == "registration" for row in result.materializations
        ) == 11
        assert {
            row.slot_virtual_address
            for row in result.materializations
            if row.kind == "registration"
        } == {
            row.slot_virtual_address
            for row in source.rows
            if row.classification == census.ASAN_WRITABLE_INTERCEPTOR
        }
        payload = result.canonical_payload()
        assert payload["flags"]["whole_application_materialization_catalog_bound"]
        assert payload["flags"]["shared_writer_entry_bound"]
        assert payload["flags"]["retained_rsi_writer_stores_bound"]
        assert payload["flags"]["runtime_writes_observed"] is False
        assert payload["flags"]["complete_write_history_bound"] is False
        assert payload["flags"]["terminal_targets_bound"] is False
        assert payload["flags"]["independent_rules_emitted"] is False
        assert payload["flags"]["verifier_authority"] is False
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
        monitor = (
            asan_writer_plan.build_asan_interceptor_writer_monitor_plan(result)
        )
        assert monitor.registration_count == 11
        assert monitor.slot_count == 11
        assert monitor.writer_entry_call_count == 11
        assert len(monitor.writer_entry_calls) == 11
        assert {
            row.target_ordinal for row in monitor.writer_entry_calls
        } == set(range(11))
        assert not any(
            row.dynamic_slot for row in monitor.writer_entry_calls
        )
        assert monitor.writer_entry_runtime_address == 0x4F9940
        assert monitor.writer_post_store_rips == (0x4F997A, 0x4F99A6)
        monitor_payload = monitor.canonical_payload()
        assert monitor_payload["flags"][
            "complete_writer_entry_call_catalog_bound"
        ]
        assert monitor_payload["flags"][
            "non_target_entry_passthrough_authenticated"
        ]
        assert monitor_payload["flags"][
            "one_phase_armed_write_watchpoint_required"
        ]
        assert monitor_payload["flags"]["runtime_writes_observed"] is False
        assert monitor_payload["flags"]["complete_write_history_bound"] is False
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(monitor)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _asan_terminal_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    source = census.build_relocation_absent_rip_census(
        reachability, source_plan
    )
    static = asan_writer_plan.build_asan_interceptor_writer_plan(source)
    monitor = asan_writer_plan.build_asan_interceptor_writer_monitor_plan(
        static
    )
    root = source._plan._inventory._root_seal
    held_bytes = tuple(
        os.pread(row.descriptor_number, row.size, 0)
        for row in root.held_objects
    )
    values = tuple(0x401100 + ordinal * 8 for ordinal in range(11))
    value_by_slot = {
        registration.runtime_slot_address: values[ordinal]
        for ordinal, registration in enumerate(monitor.registrations)
    }
    observation = asan_terminal.capture_asan_interceptor_terminal_words(
        monitor,
        root,
        held_bytes,
        lambda address, size: value_by_slot[address].to_bytes(size, "little"),
    )
    runtime_rows = [
        {
            "ordinal": ordinal,
            "runtime_slot_address": registration.runtime_slot_address,
            "writer_return_runtime_address":
                registration.writer_return_runtime_address,
            "written_value": values[ordinal],
            "post_store_rip": monitor.writer_post_store_rips[ordinal & 1],
            "entry_trap_code": 128,
            "write_trap_code": 4,
        }
        for ordinal, registration in enumerate(monitor.registrations)
    ]
    return monitor, root, held_bytes, observation, runtime_rows, descriptors


@pytest.mark.parametrize("write_trap_code", (2, 4))
def test_asan_terminal_binding_joins_writer_values_to_held_executable_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path, write_trap_code: int
) -> None:
    (
        monitor,
        _root,
        _held_bytes,
        observation,
        runtime_rows,
        descriptors,
    ) = _asan_terminal_sources(monkeypatch, tmp_path)
    try:
        for row in runtime_rows:
            row["write_trap_code"] = write_trap_code
        result = asan_terminal.bind_asan_interceptor_terminal_targets(
            monitor, observation, runtime_rows
        )
        assert result.target_count == 11
        assert result.runtime_writes_observed is True
        assert result.terminal_words_observed is True
        assert result.writer_terminal_equality_bound is True
        assert result.every_target_unique_executable_owner is True
        assert result.target_bytes_descriptor_bound is True
        assert result.terminal_targets_bound is True
        assert result.complete_write_history_bound is False
        assert result.independent_rules_emitted is False
        assert result.verifier_authority is False
        assert {row.target.object_index for row in result.targets} == {0}
        assert all(
            row.writer_value == row.terminal_value
            for row in result.targets
        )
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_terminal_capture_rejects_changed_descriptor_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (
        monitor,
        root,
        held_bytes,
        _observation,
        _runtime_rows,
        descriptors,
    ) = _asan_terminal_sources(monkeypatch, tmp_path)
    try:
        damaged = (held_bytes[0][:-1] + b"\x01", *held_bytes[1:])
        with pytest.raises(
            asan_terminal.AsanInterceptorTerminalBindingError,
            match="bytes differ",
        ):
            asan_terminal.capture_asan_interceptor_terminal_words(
                monitor,
                root,
                damaged,
                lambda _address, size: (0x401100).to_bytes(
                    size, "little"
                ),
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_terminal_binding_rejects_writer_terminal_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (
        monitor,
        _root,
        _held_bytes,
        observation,
        runtime_rows,
        descriptors,
    ) = _asan_terminal_sources(monkeypatch, tmp_path)
    try:
        runtime_rows[0] = dict(runtime_rows[0])
        runtime_rows[0]["written_value"] += 1
        with pytest.raises(
            asan_terminal.AsanInterceptorTerminalBindingError,
            match="differs from terminal root word",
        ):
            asan_terminal.bind_asan_interceptor_terminal_targets(
                monitor, observation, runtime_rows
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_terminal_binding_rejects_cross_spliced_monitor_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (
        monitor,
        _root,
        _held_bytes,
        observation,
        runtime_rows,
        descriptors,
    ) = _asan_terminal_sources(monkeypatch, tmp_path)
    try:
        replacement = (
            asan_writer_plan.build_asan_interceptor_writer_monitor_plan(
                monitor._static_plan
            )
        )
        with pytest.raises(
            asan_terminal.AsanInterceptorTerminalBindingError,
            match="cross-spliced",
        ):
            asan_terminal.bind_asan_interceptor_terminal_targets(
                replacement, observation, runtime_rows
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_terminal_binding_rejects_non_executable_target_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (
        monitor,
        root,
        held_bytes,
        _observation,
        runtime_rows,
        descriptors,
    ) = _asan_terminal_sources(monkeypatch, tmp_path)
    try:
        values = tuple(0x90000000 + ordinal * 8 for ordinal in range(11))
        value_by_slot = {
            registration.runtime_slot_address: values[ordinal]
            for ordinal, registration in enumerate(monitor.registrations)
        }
        observation = asan_terminal.capture_asan_interceptor_terminal_words(
            monitor,
            root,
            held_bytes,
            lambda address, size: value_by_slot[address].to_bytes(
                size, "little"
            ),
        )
        for ordinal, row in enumerate(runtime_rows):
            row["written_value"] = values[ordinal]
        with pytest.raises(
            asan_terminal.AsanInterceptorTerminalBindingError,
            match="lacks one executable held owner",
        ):
            asan_terminal.bind_asan_interceptor_terminal_targets(
                monitor, observation, runtime_rows
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_plan_binds_selective_step_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, _observation, _rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        result = asan_history.build_asan_interceptor_write_history_plan(
            monitor
        )
        assert result.schema_version == 3
        assert result.backend == (
            "asan-interceptor-selective-step-history-plan-x86_64-v3"
        )
        assert result.page_count == 2
        assert result.slot_count == 11
        assert tuple(page.page_start for page in result.pages) == (
            0x55A000,
            0x55B000,
        )
        assert tuple(len(page.slots) for page in result.pages) == (2, 9)
        assert {
            slot
            for page in result.pages
            for slot in page.slots
        } == {row.slot for row in monitor.registrations}
        payload = result.canonical_payload()
        assert payload["default_resume_mode"] == "single_block"
        assert payload["write_block_resume_mode"] == "single_step"
        assert payload["disjoint_write_block_resume_mode"] == "single_block"
        assert payload["write_block_classification_backend"] == (
            "asan-interceptor-on-demand-write-block-x86_64-v1"
        )
        assert payload["write_trace_protocol_backend"] == (
            "asan-interceptor-write-trace-protocol-v4"
        )
        assert len(payload["write_classification_policy_sha256"]) == 64
        assert payload["flags"]["gap_free_interval_required"]
        assert payload["flags"]["store_free_blocks_singleblock_required"]
        assert payload["flags"][
            "uncertified_write_capable_blocks_singlestep_required"
        ]
        assert payload["flags"][
            "exact_disjoint_write_blocks_singleblock_required"
        ]
        assert payload["flags"][
            "only_allowlisted_store_free_instructions_required"
        ]
        assert payload["flags"]["unknown_instructions_singlestep_required"]
        assert payload["flags"]["single_owner_protocol_required"]
        assert payload["flags"]["resume_permit_before_ptrace_required"]
        assert payload["flags"]["pre_instruction_registers_required"]
        assert payload["flags"]["exact_instruction_bytes_required"]
        assert payload["flags"]["decoded_write_footprint_required"]
        assert payload["flags"]["same_value_write_detection_required"]
        assert payload["flags"]["memory_permissions_unchanged_required"]
        assert payload["flags"]["post_filter_syscalls_forbidden"]
        assert payload["flags"]["runtime_steps_observed"] is False
        assert payload["flags"]["complete_write_history_bound"] is False
        assert payload["flags"]["independent_rules_emitted"] is False
        assert payload["flags"]["verifier_authority"] is False
        encoded = result.canonical_bytes()
        assert b"mprotect" not in encoded
        assert b"fault_signal" not in encoded
        assert b"armed_permissions" not in encoded
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_plan_rejects_page_partition_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, _observation, _rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        monkeypatch.setattr(
            asan_history,
            "EXPECTED_PAGE_STARTS",
            (0x55A000, 0x55C000),
        )
        with pytest.raises(
            asan_history.AsanInterceptorWriteHistoryPlanError,
            match="page partition drifted",
        ):
            asan_history.build_asan_interceptor_write_history_plan(monitor)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_plan_rejects_stale_source_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, _observation, _rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        result = asan_history.build_asan_interceptor_write_history_plan(
            monitor
        )
        original = monitor.plan_sha256
        object.__setattr__(monitor, "plan_sha256", "0" * 64)
        with pytest.raises(
            asan_history.AsanInterceptorWriteHistoryPlanError,
            match="stale or forged",
        ):
            result.canonical_bytes()
        object.__setattr__(monitor, "plan_sha256", original)
        assert result._fast_validate()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_page_rejects_cross_page_or_unaligned_slots() -> None:
    with pytest.raises(ValueError, match="malformed"):
        asan_history.AsanWriteHistoryPage(
            page_start=0x55A000,
            page_size=4096,
            slots=(ObjectRelativeLocation(0, 0x55B000),),
        )
    with pytest.raises(ValueError, match="malformed"):
        asan_history.AsanWriteHistoryPage(
            page_start=0x55A000,
            page_size=4096,
            slots=(ObjectRelativeLocation(0, 0x55ABD1),),
        )


def test_asan_write_history_plan_requires_exact_monitor_type() -> None:
    with pytest.raises(TypeError, match="exact ASan writer monitor"):
        asan_history.build_asan_interceptor_write_history_plan(
            SimpleNamespace()
        )


def _asan_write_block(address: int, ordinal: int):
    store = b"\x49\x89\x04\x24"
    ret = b"\xc3"
    rows = (
        ExactDecodedInstruction(
            address, store, "mov", "QWORD PTR [r12],rax", 0, "none",
            address + 4, None, "none", hashlib.sha256(store).hexdigest(),
        ),
        ExactDecodedInstruction(
            address + 4, ret, "ret", "", 8, "ret", None, None, "none",
            hashlib.sha256(ret).hexdigest(),
        ),
    )
    span = ExactSpan(address, address + 5)
    digest = hashlib.sha256(f"history-{ordinal}".encode()).hexdigest()
    request = ImmutableObjectDecodeRequest(
        0, "/tmp/application", digest, "ET_EXEC", (span,)
    )
    manifest = ExactSpanManifest(
        "sha256:" + "1" * 64,
        ToolVersions("GNU readelf 2.42", "GNU objdump 2.42", "GNU nm 2.42"),
        digest,
        "ET_EXEC",
        (ExecutableSegment(0x400000, 0x200000, 0, 0x200000, "RE", 0x1000),),
        (ExactDecodedSpan(
            span, rows, hashlib.sha256(store + ret).hexdigest()
        ),),
    )
    decoded = ImmutableObjectDecodeResult(
        tool_runner._DECODE_RESULT_TOKEN, request, manifest
    )
    return bind_asan_interceptor_write_block(decoded, load_bias=0)


def _asan_write_transcript(
    monitor, runtime_rows, ordinals=None, register_damage: str | None = None
):
    session = WriteTraceProtocolSession(
        session_nonce="a" * 32,
        tracee_pid=4242,
        monitor_plan=monitor,
        whole_interval_bound=True,
    )
    selected = range(len(runtime_rows)) if ordinals is None else ordinals
    for sequence_ordinal, ordinal in enumerate(selected):
        registration = monitor.registrations[ordinal]
        runtime_row = runtime_rows[ordinal]
        address = runtime_row["post_store_rip"] - 4
        block = _asan_write_block(address, sequence_ordinal)
        registers = dict.fromkeys(PRE_INSTRUCTION_REGISTER_NAMES, 0)
        registers.update({
            "rip": address,
            "r12": registration.runtime_slot_address,
            "rax": runtime_row["written_value"],
        })
        if sequence_ordinal == 0 and register_damage == "slot":
            registers["r12"] += 1
        if sequence_ordinal == 0 and register_damage == "value":
            registers["rax"] += 1
        request = session.begin_stopped_block(
            stopped_rip=address,
            object_index=block.object_index,
            load_bias=block.load_bias,
            virtual_start=block.virtual_start,
            virtual_end=block.virtual_end,
            decoder_request_sha256=block.decoder_request_sha256,
            pre_instruction_registers=WritePreInstructionRegisters(tuple(
                registers[name] for name in PRE_INSTRUCTION_REGISTER_NAMES
            )),
        )
        permit = session.accept_response(
            answer_write_block_request(request, block), block
        )
        session.consume_resume_permit(permit)
    return session.finish_observed_stop(
        stopped_rip=monitor.writer_entry_runtime_address
    )


def test_asan_write_history_binding_joins_exact_eleven_slot_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, observation, runtime_rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        plan = asan_history.build_asan_interceptor_write_history_plan(monitor)
        terminal = asan_terminal.bind_asan_interceptor_terminal_targets(
            monitor, observation, runtime_rows
        )
        transcript = _asan_write_transcript(monitor, runtime_rows)
        result = asan_history_binding.bind_asan_interceptor_write_history(
            plan, transcript, terminal
        )

        assert result.slot_count == 11
        assert result.overlap_count == 11
        assert result.complete_write_history_bound is True
        assert result.exactly_one_write_per_slot_bound is True
        assert result.no_competing_slot_writes_bound is True
        assert result.terminal_targets_bound is True
        assert result.verifier_authority is False
        assert result.rollout_authority is False
        assert result.test_evolution_authority is False
        assert tuple(row.transition_sequence for row in result.writes) == tuple(
            range(1, 12)
        )
        assert len(result.canonical_bytes()) > 0
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_binding_rejects_missing_or_competing_overlap(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, observation, runtime_rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        plan = asan_history.build_asan_interceptor_write_history_plan(monitor)
        terminal = asan_terminal.bind_asan_interceptor_terminal_targets(
            monitor, observation, runtime_rows
        )
        missing = _asan_write_transcript(
            monitor, runtime_rows, tuple(range(10))
        )
        with pytest.raises(
            asan_history_binding.AsanInterceptorWriteHistoryBindingError,
            match="exactly one",
        ):
            asan_history_binding.bind_asan_interceptor_write_history(
                plan, missing, terminal
            )
        competing = _asan_write_transcript(
            monitor, runtime_rows, (*range(11), 0)
        )
        with pytest.raises(
            asan_history_binding.AsanInterceptorWriteHistoryBindingError,
            match="exactly one",
        ):
            asan_history_binding.bind_asan_interceptor_write_history(
                plan, competing, terminal
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("damage", ("slot", "value"))
def test_asan_write_history_binding_rejects_register_lineage_damage(
    monkeypatch: pytest.MonkeyPatch, tmp_path, damage: str
) -> None:
    monitor, _root, _held, observation, runtime_rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        plan = asan_history.build_asan_interceptor_write_history_plan(monitor)
        terminal = asan_terminal.bind_asan_interceptor_terminal_targets(
            monitor, observation, runtime_rows
        )
        transcript = _asan_write_transcript(
            monitor, runtime_rows, register_damage=damage
        )
        with pytest.raises(
            asan_history_binding.AsanInterceptorWriteHistoryBindingError,
            match="exactly one|differs",
        ):
            asan_history_binding.bind_asan_interceptor_write_history(
                plan, transcript, terminal
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_write_history_binding_rejects_equal_digest_monitor_splice(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monitor, _root, _held, observation, runtime_rows, descriptors = (
        _asan_terminal_sources(monkeypatch, tmp_path)
    )
    try:
        plan = asan_history.build_asan_interceptor_write_history_plan(monitor)
        terminal = asan_terminal.bind_asan_interceptor_terminal_targets(
            monitor, observation, runtime_rows
        )
        replacement = (
            asan_writer_plan.build_asan_interceptor_writer_monitor_plan(
                monitor._static_plan
            )
        )
        assert replacement is not monitor
        assert replacement.plan_sha256 == monitor.plan_sha256
        transcript = _asan_write_transcript(replacement, runtime_rows)
        with pytest.raises(
            asan_history_binding.AsanInterceptorWriteHistoryBindingError,
            match="cross-spliced",
        ):
            asan_history_binding.bind_asan_interceptor_write_history(
                plan, transcript, terminal
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_writer_plans_reuse_exact_validated_states(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        source_state = source._state
        monkeypatch.setattr(
            census.RelocationAbsentRipCensus,
            "_fast_validate",
            lambda self: (_ for _ in ()).throw(
                AssertionError("validated builder repeated deep census walk")
            ),
        )
        static, static_state = (
            asan_writer_plan
            ._build_asan_interceptor_writer_plan_from_validated_census(
                source,
                source_state,
            )
        )
        assert static_state is static._state
        assert static._local_validate()
        monitor, monitor_state = (
            asan_writer_plan
            ._build_asan_interceptor_writer_monitor_plan_from_validated_static_plan(
                static,
                static_state,
            )
        )
        assert monitor_state is monitor._state
        assert monitor._local_validate()
        monkeypatch.setattr(
            asan_writer_plan.AsanInterceptorWriterMonitorPlan,
            "canonical_bytes",
            lambda self: (_ for _ in ()).throw(
                AssertionError("retained monitor state repeated deep walk")
            ),
        )
        assert (
            asan_writer_plan
            ._validate_asan_interceptor_writer_monitor_plan_state(
                monitor,
                monitor_state,
            )
            is monitor_state
        )
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match="exact retained state",
        ):
            asan_writer_plan._validate_asan_interceptor_writer_monitor_plan_state(
                monitor,
                bytes(bytearray(monitor_state)),
            )
        with pytest.raises(TypeError, match="retained state must be exact bytes"):
            asan_writer_plan._validate_asan_interceptor_writer_monitor_plan_state(
                monitor,
                bytearray(monitor_state),
            )
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match="exact retained state",
        ):
            asan_writer_plan._build_asan_interceptor_writer_plan_from_validated_census(
                source,
                bytes(bytearray(source_state)),
            )
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match="exact retained state",
        ):
            asan_writer_plan._build_asan_interceptor_writer_monitor_plan_from_validated_static_plan(
                static,
                bytes(bytearray(static_state)),
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("damage", "message"),
    (
        ("materialization", "materialization bytes differ"),
        ("call", "registration call target differs"),
        ("handoff", "lost its exact RDI handoff"),
        ("entry", "shared writer entry differs"),
        ("retain", "no longer retains RSI"),
        ("store", "store no longer uses retained RSI"),
    ),
)
def test_asan_writer_plan_rejects_static_byte_drift(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    damage: str,
    message: str,
) -> None:
    reachability, source_plan, descriptors = _sources(
        monkeypatch, tmp_path, asan_damage=damage
    )
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match=message,
        ):
            asan_writer_plan.build_asan_interceptor_writer_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_writer_plan_rejects_catalog_or_registration_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        monkeypatch.setattr(
            asan_writer_plan,
            "_MATERIALIZATIONS",
            asan_writer_plan._MATERIALIZATIONS[:-1],
        )
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match="catalog drifted",
        ):
            asan_writer_plan.build_asan_interceptor_writer_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_asan_writer_monitor_plan_rejects_position_independent_application(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(
        monkeypatch, tmp_path, asan_damage="elf_type"
    )
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        static = asan_writer_plan.build_asan_interceptor_writer_plan(source)
        with pytest.raises(
            asan_writer_plan.AsanInterceptorWriterPlanError,
            match="exact non-PIE",
        ):
            asan_writer_plan.build_asan_interceptor_writer_monitor_plan(static)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_plan_reuses_exact_validated_census_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        source_state = source._state
        monkeypatch.setattr(
            census.RelocationAbsentRipCensus,
            "_fast_validate",
            lambda self: (_ for _ in ()).throw(
                AssertionError("validated builder repeated deep census walk")
            ),
        )
        result, publication = (
            zero_plan
            ._build_relocation_absent_terminal_zero_read_plan_from_validated_census(
                source,
                source_state,
            )
        )
        assert publication == result._state
        assert result._local_validate()
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="exact snapshot",
        ):
            zero_plan._build_relocation_absent_terminal_zero_read_plan_from_validated_census(
                source,
                bytes(bytearray(source_state)),
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_plan_rejects_wrong_validated_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="exact snapshot",
        ):
            zero_plan._build_relocation_absent_terminal_zero_read_plan_from_validated_census(
                source,
                b"wrong",
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_plan_rejects_missing_adjacent_application_file_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        root = source_plan._inventory._root_seal
        object.__setattr__(
            root,
            "maps",
            tuple(
                row
                for row in root.maps
                if not (
                    row.device == root.held_objects[0].device
                    and row.inode == root.held_objects[0].inode
                    and row.permissions == "rw-p"
                )
            ),
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="adjacent application file tail",
        ):
            zero_plan.build_relocation_absent_terminal_zero_read_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("map_kind", "changes", "match"),
    (
        ("anonymous", {"permissions": "r--p"}, "anonymous application BSS"),
        ("anonymous", {"file_offset": 4096}, "anonymous application BSS"),
        ("anonymous", {"device": "00:01"}, "anonymous application BSS"),
        ("anonymous", {"inode": 1}, "anonymous application BSS"),
        ("anonymous", {"path": "/wrong"}, "anonymous application BSS"),
        ("anonymous", {"start_delta": 4096}, "anonymous application BSS"),
        ("anonymous", {"end_delta": 4096}, "anonymous application BSS"),
        ("file", {"permissions": "r--p"}, "adjacent application file tail"),
        ("file", {"file_offset_delta": 4096}, "adjacent application file tail"),
        ("file", {"device": "00:01"}, "adjacent application file tail"),
        ("file", {"inode_delta": 1}, "adjacent application file tail"),
        ("file", {"path": "/wrong"}, "adjacent application file tail"),
        ("file", {"end_delta": -1}, "adjacent application file tail"),
    ),
)
def test_terminal_zero_plan_rejects_damaged_bss_map_geometry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    map_kind: str,
    changes: dict[str, object],
    match: str,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        root = source_plan._inventory._root_seal
        held = root.held_objects[0]
        target = next(
            row
            for row in root.maps
            if (
                row.device == "00:00"
                if map_kind == "anonymous"
                else row.device == held.device
                and row.inode == held.inode
                and row.permissions == "rw-p"
            )
        )
        replacements = dict(changes)
        for field_name in ("start", "end", "file_offset", "inode"):
            delta_name = f"{field_name}_delta"
            if delta_name in replacements:
                replacements[field_name] = getattr(target, field_name) + int(
                    replacements.pop(delta_name)
                )
        damaged = replace(target, **replacements)
        object.__setattr__(
            root,
            "maps",
            tuple(damaged if row is target else row for row in root.maps),
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match=match,
        ):
            zero_plan.build_relocation_absent_terminal_zero_read_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_plan_rejects_duplicate_anonymous_bss_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        root = source_plan._inventory._root_seal
        anonymous = next(row for row in root.maps if row.device == "00:00")
        object.__setattr__(root, "maps", (*root.maps, anonymous))
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="anonymous application BSS",
        ):
            zero_plan.build_relocation_absent_terminal_zero_read_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("field_offset", (32, 40))
def test_terminal_zero_map_binder_rejects_damaged_elf_bss_geometry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    field_offset: int,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        root = source_plan._inventory._root_seal
        held = root.held_objects[0]
        raw = bytearray(source._object_bytes[0])
        program_header = 64 + 56
        original = struct.unpack_from("<Q", raw, program_header + field_offset)[0]
        struct.pack_into(
            "<Q",
            raw,
            program_header + field_offset,
            original - 4096,
        )
        damaged = bytes(raw)
        damaged_held = replace(
            held,
            sha256=hashlib.sha256(damaged).hexdigest(),
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="zero-fill PT_LOAD|anonymous application BSS",
        ):
            zero_plan._application_writable_map(
                root,
                damaged_held,
                damaged,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _retained_root_bytes(root) -> tuple[bytes, ...]:
    return tuple(
        os.pread(row.descriptor_number, row.size, 0)
        for row in root.held_objects
    )


def test_terminal_zero_root_observation_requires_exact_zero_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        result = (
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                lambda _address, size: b"\0" * size,
            )
        )
        assert result.word_count == 3
        assert result.runtime_words_observed is True
        assert result.root_words_zero is True
        assert result.terminal_words_observed is False
        assert result.terminal_zero_dispositions_bound is False
        assert result.independent_rules_emitted is False
        assert result.verifier_authority is False
        assert all(word.runtime_value == 0 for word in result.words)
        assert result.canonical_bytes()
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_root_observation_uses_retained_host_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        retained = _retained_root_bytes(plan._root_seal)
        for descriptor in descriptors:
            os.close(descriptor)
        descriptors = ()

        result = zero_plan.capture_relocation_absent_terminal_zero_root_words(
            plan._root_seal,
            retained,
            lambda _address, size: b"\0" * size,
        )

        assert result.word_count == 3
        assert result.root_words_zero is True
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("reader", "match"),
    (
        (lambda _address, _size: b"", "malformed bytes"),
        (lambda _address, size: bytearray(size), "malformed bytes"),
        (lambda _address, size: b"\1" + b"\0" * (size - 1), "nonzero"),
    ),
)
def test_terminal_zero_root_observation_rejects_bad_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    reader,
    match: str,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match=match,
        ):
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                reader,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_binding_mints_only_three_terminal_dispositions(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        root_observation = (
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                lambda _address, size: b"\0" * size,
            )
        )
        proof = (
            zero_plan
            ._mint_relocation_absent_terminal_zero_post_filter_proof(
                root_observation,
                session_sha256=plan.session_sha256,
                combined_monitor_word_count=9,
            )
        )
        result = zero_plan.bind_relocation_absent_terminal_zero(
            plan,
            root_observation,
            proof,
        )
        assert result.disposition_count == 3
        assert all(
            row.outcome == zero_plan.BOUND_TERMINAL_ZERO
            and row.instruction_reachability_status == "unknown"
            and row.instruction_reachable is False
            and row.instruction_unreachable is False
            and row.executable_successor_count == 0
            and row.indirect_rule_emitted is False
            for row in result.dispositions
        )
        assert result.root_words_zero is True
        assert result.terminal_words_zero is True
        assert result.terminal_zero_dispositions_bound is True
        assert result.instruction_reachability_bound is False
        assert result.post_root_slot_immutability_bound is False
        assert result.independent_rules_emitted is False
        assert result.target_inference_performed is False
        assert result.verifier_authority is False
        assert result.canonical_bytes()
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(proof)
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_validated_terminal_zero_binding_avoids_deep_census_walks(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        root_observation = (
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                lambda _address, size: b"\0" * size,
            )
        )
        proof = (
            zero_plan
            ._mint_relocation_absent_terminal_zero_post_filter_proof(
                root_observation,
                session_sha256=plan.session_sha256,
                combined_monitor_word_count=9,
            )
        )
        monkeypatch.setattr(
            census.RelocationAbsentRipCensus,
            "_fast_validate",
            lambda self: pytest.fail(
                "validated terminal-zero join walked census ancestry"
            ),
        )
        result, result_state = (
            zero_plan
            ._bind_relocation_absent_terminal_zero_from_validated_sources(
                plan,
                plan._state,
                root_observation,
                root_observation._state,
                proof,
                proof._state,
            )
        )
        assert result_state is result._state
        assert result._local_validate()
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="stale or cross-spliced",
        ):
            zero_plan._bind_relocation_absent_terminal_zero_from_validated_sources(
                plan,
                bytes(bytearray(plan._state)),
                root_observation,
                root_observation._state,
                proof,
                proof._state,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_post_filter_proof_rejects_wrong_protocol_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        root_observation = (
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                lambda _address, size: b"\0" * size,
            )
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="post-filter proof",
        ):
            zero_plan._mint_relocation_absent_terminal_zero_post_filter_proof(
                root_observation,
                session_sha256=plan.session_sha256,
                combined_monitor_word_count=8,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_terminal_zero_binding_rejects_cross_spliced_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        plan = zero_plan.build_relocation_absent_terminal_zero_read_plan(
            source
        )
        root_observation = (
            zero_plan.capture_relocation_absent_terminal_zero_root_words(
                plan._root_seal,
                _retained_root_bytes(plan._root_seal),
                lambda _address, size: b"\0" * size,
            )
        )
        proof = (
            zero_plan
            ._mint_relocation_absent_terminal_zero_post_filter_proof(
                root_observation,
                session_sha256=(
                    "0" * 64
                    if plan.session_sha256 != "0" * 64
                    else "1" * 64
                ),
                combined_monitor_word_count=9,
            )
        )
        with pytest.raises(
            zero_plan.RelocationAbsentTerminalZeroPlanError,
            match="cross-spliced",
        ):
            zero_plan.bind_relocation_absent_terminal_zero(
                plan,
                root_observation,
                proof,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_loader_relro_root_observation_reads_exact_five_words_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        root = source_plan._inventory._root_seal
        loader_bias = dict(root.load_biases)[1]
        values = {
            loader_bias + slot: 0x71000000 + ordinal * 16
            for ordinal, slot in enumerate(
                hook_plan.EXPECTED_SLOT_VIRTUAL_ADDRESSES,
                start=1,
            )
        }
        reads: list[tuple[int, int]] = []

        def read_memory(address: int, size: int) -> bytes:
            reads.append((address, size))
            return values[address].to_bytes(size, "little")

        result = hook_plan.capture_loader_relro_hook_root_words(
            root,
            read_memory,
        )
        assert reads == [(address, 8) for address in values]
        assert result.word_count == 5
        assert tuple(word.runtime_value for word in result.words) == tuple(
            values.values()
        )
        assert result.runtime_words_observed is True
        assert result.runtime_targets_bound is False
        assert result.initializer_branch_observed is False
        assert result.independent_rules_emitted is False
        assert result.verifier_authority is False
        assert result.canonical_bytes() == result.canonical_bytes()
        forged = object.__new__(hook_plan.LoaderRelroHookRootObservation)
        for item in fields(result):
            object.__setattr__(forged, item.name, getattr(result, item.name))
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="stale or forged",
        ):
            forged.canonical_bytes()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_loader_relro_hook_plan_reuses_one_validated_census_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        source_state = source._state
        expected = hook_plan.build_loader_relro_hook_read_plan(source)
        expected_state = expected.canonical_bytes()

        def reject_deep_revalidation(*_args: object, **_kwargs: object) -> bytes:
            raise AssertionError("validated fast path recanonicalized a source")

        monkeypatch.setattr(
            census.RelocationAbsentRipCensus,
            "_fast_validate",
            reject_deep_revalidation,
        )
        monkeypatch.setattr(
            type(source._plan._inventory._root_seal),
            "canonical_bytes",
            reject_deep_revalidation,
        )
        result, publication = (
            hook_plan._build_loader_relro_hook_read_plan_from_validated_census(
                source,
                source_state,
            )
        )
        assert publication == expected_state
        assert publication == result._state
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="exact snapshot",
        ):
            hook_plan._build_loader_relro_hook_read_plan_from_validated_census(
                source,
                bytes(bytearray(source_state)),
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_loader_relro_hook_plan_rejects_wrong_validated_census_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="stale or lacks its exact snapshot",
        ):
            hook_plan._build_loader_relro_hook_read_plan_from_validated_census(
                source,
                source.canonical_bytes() + b"\n",
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_loader_relro_target_binding_uses_exact_static_asan_owner_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability,
            source_plan,
        )
        plan = hook_plan.build_loader_relro_hook_read_plan(source)
        values = _static_asan_target_values(
            source_plan._inventory._root_seal
        )
        observation = hook_plan.capture_loader_relro_hook_root_words(
            source_plan._inventory._root_seal,
            lambda address, size: values[
                tuple(read.runtime_address for read in plan.reads).index(address)
            ].to_bytes(size, "little"),
        )
        result = hook_plan.bind_loader_relro_hook_targets(plan, observation)
        assert result.site_count == 7
        assert result.slot_count == 5
        assert tuple(row.target.object_index for row in result.targets) == (
            0,
            0,
            0,
            3,
            3,
        )
        assert tuple(row.target.virtual_address for row in result.targets) == (
            0x401100,
            0x401110,
            0x401120,
            0x1100,
            0x1110,
        )
        assert tuple(row.target_file_offset for row in result.targets) == (
            0x1100,
            0x1110,
            0x1120,
            0x1100,
            0x1110,
        )
        assert result.every_target_required_owner_executable is True
        assert result.runtime_words_observed is True
        assert result.runtime_targets_bound is True
        assert result.post_root_slot_immutability_bound is False
        assert result.independent_rules_emitted is False
        assert result.target_inference_performed is False
        assert result.verifier_authority is False
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_validated_loader_relro_target_binding_avoids_deep_source_walks(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability,
            source_plan,
        )
        plan = hook_plan.build_loader_relro_hook_read_plan(source)
        values = _static_asan_target_values(
            source_plan._inventory._root_seal
        )
        observation = hook_plan.capture_loader_relro_hook_root_words(
            source_plan._inventory._root_seal,
            lambda address, size: values[
                tuple(read.runtime_address for read in plan.reads).index(address)
            ].to_bytes(size, "little"),
        )
        expected = hook_plan.bind_loader_relro_hook_targets(plan, observation)
        plan_state = plan._state
        observation_state = observation._state
        monkeypatch.setattr(
            hook_plan.LoaderRelroHookReadPlan,
            "canonical_bytes",
            lambda self: pytest.fail("validated target join walked plan ancestry"),
        )
        monkeypatch.setattr(
            hook_plan.LoaderRelroHookRootObservation,
            "canonical_bytes",
            lambda self: pytest.fail(
                "validated target join revalidated root observation"
            ),
        )
        result, result_state = (
            hook_plan._bind_loader_relro_hook_targets_from_validated_sources(
                plan,
                observation,
                plan_state=plan_state,
                observation_state=observation_state,
            )
        )
        assert result.binding_sha256 == expected.binding_sha256
        assert result_state == result._state
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="stale or cross-spliced",
        ):
            hook_plan._bind_loader_relro_hook_targets_from_validated_sources(
                plan,
                observation,
                plan_state=plan_state + b"\n",
                observation_state=observation_state,
            )
        object.__setattr__(
            observation,
            "_root_seal",
            object(),
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="stale or cross-spliced",
        ):
            hook_plan._bind_loader_relro_hook_targets_from_validated_sources(
                plan,
                observation,
                plan_state=plan_state,
                observation_state=observation_state,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("ordinal", "wrong_owner_index"),
    ((0, 3), (4, 0)),
)
def test_loader_relro_target_binding_rejects_wrong_slot_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    ordinal: int,
    wrong_owner_index: int,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability,
            source_plan,
        )
        plan = hook_plan.build_loader_relro_hook_read_plan(source)
        root = source_plan._inventory._root_seal
        wrong_values = list(_static_asan_target_values(root))
        wrong_values[ordinal] = _static_asan_target_values(root)[
            0 if wrong_owner_index == 0 else 3
        ]
        addresses = tuple(read.runtime_address for read in plan.reads)
        observation = hook_plan.capture_loader_relro_hook_root_words(
            root,
            lambda address, size: wrong_values[
                addresses.index(address)
            ].to_bytes(size, "little"),
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="executable required-owner map",
        ):
            hook_plan.bind_loader_relro_hook_targets(plan, observation)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("target_index", (0, 3))
def test_loader_relro_target_binding_rejects_writable_code_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    target_index: int,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability,
            source_plan,
        )
        plan = hook_plan.build_loader_relro_hook_read_plan(source)
        root = source_plan._inventory._root_seal
        values = _static_asan_target_values(root)
        addresses = tuple(read.runtime_address for read in plan.reads)
        observation = hook_plan.capture_loader_relro_hook_root_words(
            root,
            lambda address, size: values[addresses.index(address)].to_bytes(
                size, "little"
            ),
        )
        executable = next(
            row
            for row in root.maps
            if row.device == root.held_objects[target_index].device
            and row.inode == root.held_objects[target_index].inode
            and row.permissions == "r-xp"
        )
        alias_start = 0x73000000
        object.__setattr__(
            root,
            "maps",
            root.maps
            + (
                RuntimeObjectMap(
                    alias_start,
                    alias_start + executable.end - executable.start,
                    "rw-p",
                    executable.file_offset,
                    executable.device,
                    executable.inode,
                    executable.path,
                ),
            ),
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="aliases held owner bytes",
        ):
            hook_plan.bind_loader_relro_hook_targets(plan, observation)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_loader_relro_terminal_binding_requires_unchanged_same_session_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability,
            source_plan,
        )
        plan = hook_plan.build_loader_relro_hook_read_plan(source)
        values = _static_asan_target_values(
            source_plan._inventory._root_seal
        )
        addresses = tuple(read.runtime_address for read in plan.reads)

        def reader(address: int, size: int) -> bytes:
            return values[addresses.index(address)].to_bytes(size, "little")

        root_observation = hook_plan.capture_loader_relro_hook_root_words(
            source_plan._inventory._root_seal,
            reader,
        )
        post_filter_proof = (
            hook_plan._mint_loader_relro_hook_post_filter_proof(
                root_observation,
                session_sha256=plan.session_sha256,
                combined_monitor_word_count=6,
            )
        )
        assert post_filter_proof.protocol_version == "v5d9k"
        assert post_filter_proof.monitored_word_count == 5
        assert post_filter_proof.combined_monitor_word_count == 6
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(post_filter_proof)
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="post-filter proof",
        ):
            hook_plan._mint_loader_relro_hook_post_filter_proof(
                root_observation,
                session_sha256=plan.session_sha256,
                combined_monitor_word_count=5,
            )
        targets = hook_plan.bind_loader_relro_hook_targets(
            plan,
            root_observation,
        )
        lazy_terminal = object.__new__(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence
        )
        for name, value in {
            "result_sha256": "e" * 64,
            "session_sha256": plan.session_sha256,
            "extra_mprotect_call_count": 0,
            "no_extra_mprotect_executed": True,
            "post_root_slot_immutability_bound": True,
            "independent_rules_emitted": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
        }.items():
            object.__setattr__(lazy_terminal, name, value)
        monkeypatch.setattr(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence,
            "canonical_bytes",
            lambda self: b"lazy-terminal",
        )
        result = hook_plan.bind_loader_relro_hook_terminal(
            targets,
            post_filter_proof,
            lazy_terminal,
        )
        assert result.site_count == 7
        assert result.slot_count == 5
        assert result.post_root_words_revalidated is True
        assert result.post_root_slot_immutability_bound is True
        assert result.no_extra_mprotect_executed is True
        assert result.independent_rules_emitted is False
        assert result.verifier_authority is False
        monkeypatch.setattr(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence,
            "_fast_validate",
            lambda self: True,
        )
        monkeypatch.setattr(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence,
            "_state_bytes",
            lambda self: b"lazy-terminal",
        )
        validated_result, validated_state = (
            hook_plan._bind_loader_relro_hook_terminal_from_validated_sources(
                targets,
                post_filter_proof,
                lazy_terminal,
                binding_state=targets._state,
                post_filter_proof_state=post_filter_proof._state,
                lazy_terminal_state=b"lazy-terminal",
            )
        )
        monkeypatch.setattr(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence,
            "canonical_bytes",
            lambda self: pytest.fail(
                "validated terminal join revalidated deep lineage"
            ),
        )
        validated_rules, validated_rule_state = (
            hook_plan._bind_loader_relro_hook_rules_from_validated_terminal(
                validated_result,
                terminal_state=validated_state,
            )
        )
        assert validated_state == validated_result._state
        assert validated_rule_state == validated_rules._state
        assert validated_result.terminal_sha256 == result.terminal_sha256
        monkeypatch.setattr(
            hook_plan.LazyJumpSlotTerminalImmutabilityEvidence,
            "canonical_bytes",
            lambda self: b"lazy-terminal",
        )
        rules = hook_plan.bind_loader_relro_hook_rules(result)
        assert rules.rule_count == 7
        assert len({rule.site for rule in rules.indirect_site_rules}) == 7
        assert all(
            rule.terminator == "call_indirect"
            and rule.authority_kind == "independent_trusted"
            and len(rule.allowed_targets) == 1
            for rule in rules.indirect_site_rules
        )
        assert rules.independent_rules_emitted is True
        assert rules.independent_indirect_rules_complete is False
        assert rules.verifier_authority is False
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(rules)

        changed = hook_plan.capture_loader_relro_hook_root_words(
            source_plan._inventory._root_seal,
            lambda address, size: (
                values[addresses.index(address)]
                + (1 if address == addresses[0] else 0)
            ).to_bytes(size, "little"),
        )
        changed_proof = hook_plan._mint_loader_relro_hook_post_filter_proof(
            changed,
            session_sha256=plan.session_sha256,
            combined_monitor_word_count=6,
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="terminal sources differ",
        ):
            hook_plan.bind_loader_relro_hook_terminal(
                targets,
                changed_proof,
                lazy_terminal,
            )
        wrong_session = hook_plan._mint_loader_relro_hook_post_filter_proof(
            root_observation,
            session_sha256="f" * 64,
            combined_monitor_word_count=6,
        )
        with pytest.raises(
            hook_plan.LoaderRelroHookPlanError,
            match="terminal sources differ",
        ):
            hook_plan.bind_loader_relro_hook_terminal(
                targets,
                wrong_session,
                lazy_terminal,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("raw", "match"),
    (
        (b"\x00" * 8, "word is zero"),
        (b"\x01" * 7, "malformed bytes"),
        (bytearray(b"\x01" * 8), "malformed bytes"),
    ),
)
def test_loader_relro_root_observation_rejects_bad_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    raw,
    match: str,
) -> None:
    _reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        with pytest.raises(hook_plan.LoaderRelroHookPlanError, match=match):
            hook_plan.capture_loader_relro_hook_root_words(
                source_plan._inventory._root_seal,
                lambda _address, _size: raw,
            )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    ("damage", "match"),
    (
        ("writable", "read-only root map"),
        ("missing", "read-only root map"),
        ("duplicate", "read-only root map"),
        ("writable_alias", "writable file-offset alias"),
        ("bias", "runtime address overflows"),
        ("session", "root or session lineage"),
    ),
)
def test_loader_relro_hook_plan_rejects_root_geometry_and_lineage_damage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    damage: str,
    match: str,
) -> None:
    reachability, source_plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        source = census.build_relocation_absent_rip_census(
            reachability, source_plan
        )
        root = source_plan._inventory._root_seal
        if damage == "writable":
            object.__setattr__(
                root,
                "maps",
                (root.maps[0], replace(root.maps[1], permissions="rw-p")),
            )
        elif damage == "missing":
            object.__setattr__(root, "maps", ())
        elif damage == "duplicate":
            object.__setattr__(
                root,
                "maps",
                (root.maps[0], root.maps[1], root.maps[1]),
            )
        elif damage == "writable_alias":
            selected = root.maps[1]
            alias_start = 0x72000000
            object.__setattr__(
                root,
                "maps",
                root.maps
                + (
                    RuntimeObjectMap(
                        alias_start,
                        alias_start + selected.end - selected.start,
                        "rw-p",
                        selected.file_offset,
                        selected.device,
                        selected.inode,
                        selected.path,
                    ),
                ),
            )
        elif damage == "bias":
            object.__setattr__(root, "load_biases", ((0, 0x400000), (1, 1 << 64)))
        else:
            source._reachability._binding._terminal.session_sha256 = "short"
        with pytest.raises(hook_plan.LoaderRelroHookPlanError, match=match):
            hook_plan.build_loader_relro_hook_read_plan(source)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_mints_exact_27_rows_and_atomic_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        result = census.build_relocation_absent_rip_census(reachability, plan)
        assert result.site_count == 27
        assert result.slot_count == 19
        assert result.classification_counts == (
            (census.ASAN_WRITABLE_INTERCEPTOR, 17, 11),
            (census.TERMINAL_ZERO_CANDIDATE, 3, 3),
            (census.LOADER_RELRO_RUNTIME_HOOK, 7, 5),
        )
        assert result.retained_object_indexes == (0, 1, 3)
        assert result.retained_object_sha256s == tuple(
            plan._inventory._root_seal.held_objects[index].sha256
            for index in (0, 1, 3)
        )
        assert sum(bool(row.initialization_writes) for row in result.rows) == 7
        assert sum(len(row.initialization_writes) for row in result.rows) == 14
        assert len({
            write.instruction_sha256
            for row in result.rows
            for write in row.initialization_writes
        }) == 10
        payload = result.canonical_payload()
        wire = json.dumps(payload, sort_keys=True)
        assert '"rules"' not in wire
        assert '"targets"' not in wire
        assert "authority" not in wire
        destination = tmp_path / "out" / "census.json"
        census.write_relocation_absent_rip_census_atomic(result, destination)
        assert destination.read_bytes() == result.canonical_bytes() + b"\n"
        with pytest.raises(TypeError, match="cannot be serialized"):
            pickle.dumps(result)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("damage", ("reordered", "missing", "libc_digest"))
def test_rejects_root_object_profile_damage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    damage: str,
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        root = plan._inventory._root_seal
        held = root.held_objects
        if damage == "reordered":
            object.__setattr__(
                root,
                "held_objects",
                (held[0], held[1], held[3], held[2], held[4]),
            )
        elif damage == "missing":
            object.__setattr__(root, "held_objects", held[:-1])
        else:
            object.__setattr__(
                root,
                "held_objects",
                (*held[:3], replace(held[3], sha256="f" * 64), held[4]),
            )
        with pytest.raises(
            census.RelocationAbsentRipCensusError,
            match="exact closure|profile or lineage",
        ):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_fast_source_validation_distinguishes_publication_from_private_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        object.__setattr__(reachability, "_state", b"wrapped-g6i10r")
        object.__setattr__(reachability, "_witness", object())
        object.__setattr__(plan, "_state", b"g6i10m")
        monkeypatch.setattr(
            LazyJumpSlotRuleReachabilityInventory,
            "_state_bytes",
            lambda self, _deadline=None: b"wrapped-g6i10r",
        )
        monkeypatch.setattr(
            LazyJumpSlotRuleReachabilityInventory,
            "_unsigned_bytes",
            lambda self, _deadline=None: b"g6i10r",
        )
        monkeypatch.setattr(
            LazyJumpSlotRuleReachabilityInventory,
            "_sources",
            lambda self: (),
        )
        monkeypatch.setattr(
            NonzeroAddendRipSlotMonitorPlan,
            "_state_bytes",
            lambda self, _deadline=None: b"g6i10m",
        )
        monkeypatch.setattr(
            NonzeroAddendRipSlotMonitorPlan,
            "_fast_validate",
            lambda self: True,
        )
        monkeypatch.setattr(
            census._reachability_module,
            "_current",
            lambda *_args: True,
        )

        assert census._fast_source_state_is_current(
            reachability,
            b"g6i10r",
            plan,
            b"g6i10m",
            None,
        )
        result = census.build_relocation_absent_rip_census(
            reachability,
            plan,
            _validated_source_states=(b"g6i10r", b"g6i10m"),
        )
        assert result.site_count == 27
        assert result.slot_count == 19
        assert not census._fast_source_state_is_current(
            reachability,
            b"wrapped-g6i10r",
            plan,
            b"g6i10m",
            None,
        )
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("damage", ["count", "post_r", "operand", "alias"])
def test_rejects_drift_malformed_rows_and_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path, damage: str
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        if damage == "count":
            object.__setattr__(plan, "dispositions", plan.dispositions[:-1])
        elif damage == "post_r":
            row = reachability.dispositions[0]
            object.__setattr__(
                reachability,
                "dispositions",
                (replace(row, status="bound", rule_sha256="1" * 64), *reachability.dispositions[1:]),
            )
        elif damage == "operand":
            row = plan._frontier.dispositions[0]
            bad = replace(
                row,
                operand=replace(row.operand, displacement=row.operand.displacement + 1),
                slot_virtual_address=row.slot_virtual_address + 1,
            )
            object.__setattr__(
                plan._frontier, "dispositions", (bad, *plan._frontier.dispositions[1:])
            )
        else:
            object.__setattr__(
                plan._frontier,
                "dispositions",
                (*plan._frontier.dispositions, plan._frontier.dispositions[0]),
            )
        with pytest.raises(census.RelocationAbsentRipCensusError):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_rejects_wrong_lineage_and_changed_held_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        other = object.__new__(NonzeroAddendRipSlotMonitorPlan)
        object.__setattr__(
            reachability._binding._terminal._planning_plan, "_g6i10m_plan", other
        )
        with pytest.raises(census.RelocationAbsentRipCensusError, match="cross-spliced"):
            census.build_relocation_absent_rip_census(reachability, plan)
        object.__setattr__(
            reachability._binding._terminal._planning_plan, "_g6i10m_plan", plan
        )
        os.pwrite(descriptors[0], b"X", 500)
        with pytest.raises(census.RelocationAbsentRipCensusError, match="digest"):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("damage", ["destination", "opcode", "source"])
def test_rejects_inexact_loader_store_semantics(
    monkeypatch: pytest.MonkeyPatch, tmp_path, damage: str
) -> None:
    reachability, plan, descriptors = _sources(
        monkeypatch, tmp_path, writer_damage=damage
    )
    try:
        with pytest.raises(
            census.RelocationAbsentRipCensusError,
            match="opcode|destination or source",
        ):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_rejects_writer_loss_and_out_of_bounds_writer(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(
        census, "_INITIALIZER_WRITES", census._INITIALIZER_WRITES[:-1]
    )
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        with pytest.raises(
            census.RelocationAbsentRipCensusError, match="lost duplicates"
        ):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)

    monkeypatch.undo()
    reachability, plan, descriptors = _sources(
        monkeypatch, tmp_path / "bounds", writer_damage="bounds"
    )
    try:
        with pytest.raises(
            census.RelocationAbsentRipCensusError,
            match="file-backed mapping",
        ):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize(
    "damage", ["writer_flags", "destination_flags", "relro"]
)
def test_rejects_wrong_elf_writer_or_destination_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path, damage: str
) -> None:
    reachability, plan, descriptors = _sources(
        monkeypatch, tmp_path, layout_damage=damage
    )
    try:
        with pytest.raises(
            census.RelocationAbsentRipCensusError,
            match="file-backed mapping|writable RELRO",
        ):
            census.build_relocation_absent_rip_census(reachability, plan)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_publication_retains_authenticated_bytes_after_descriptors_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    result = census.build_relocation_absent_rip_census(reachability, plan)
    expected = result.canonical_bytes()
    for descriptor in descriptors:
        os.close(descriptor)
    assert result.canonical_bytes() == expected
    census.write_relocation_absent_rip_census_atomic(
        result, tmp_path / "retained.json"
    )
    assert (tmp_path / "retained.json").read_bytes() == expected + b"\n"


def test_snapshot_mints_after_source_descriptors_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    snapshot = census._capture_relocation_absent_rip_object_bytes(
        plan._inventory._root_seal
    )
    for descriptor in descriptors:
        os.close(descriptor)
    result = census.build_relocation_absent_rip_census(
        reachability,
        plan,
        _validated_object_bytes_snapshot=snapshot,
    )
    assert result.site_count == 27
    assert result.slot_count == 19
    assert result.canonical_bytes()


def test_live_snapshot_binding_never_rereads_closed_descriptors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    root_seal = plan._inventory._root_seal
    snapshot = tuple(
        os.pread(descriptor, os.fstat(descriptor).st_size, 0)
        for descriptor in descriptors
    )
    for descriptor in descriptors:
        os.close(descriptor)
    assert (
        census._bind_relocation_absent_rip_object_bytes(root_seal, snapshot)
        == (snapshot[0], snapshot[1], snapshot[3])
    )


@pytest.mark.parametrize("retained_index", (0, 2))
def test_rejects_forged_retained_object_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    retained_index: int,
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        result = census.build_relocation_absent_rip_census(reachability, plan)
        damaged = list(result._object_bytes)
        damaged[retained_index] = damaged[retained_index][:-1] + b"X"
        object.__setattr__(result, "_object_bytes", tuple(damaged))
        with pytest.raises(
            census.RelocationAbsentRipCensusError, match="stale or forged"
        ):
            result.canonical_bytes()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def test_exact_host_loader_decodes_all_ten_initialization_writers() -> None:
    path = Path("/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
    if not path.is_file():
        pytest.skip("pinned loader is absent")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != census._LOADER_SHA256:
        pytest.skip("host loader differs from pinned G6I10S profile")
    segments = census._elf_segments(raw)
    fingerprints = tuple(
        census._decode_initialization_write(
            raw,
            segments,
            object_index=object_index,
            destination_slot=slot,
            writer_address=writer,
            expected_source_register=source,
        )
        for object_index, slot, writer, source in census._INITIALIZER_WRITES
    )
    assert len(fingerprints) == 10
    assert len({row.instruction_sha256 for row in fingerprints}) == 10
    assert {row.destination_slot_virtual_address for row in fingerprints} == {
        227848,
        227856,
        227864,
        227880,
        227888,
    }


def test_rejects_forged_result_and_direct_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    reachability, plan, descriptors = _sources(monkeypatch, tmp_path)
    try:
        result = census.build_relocation_absent_rip_census(reachability, plan)
        with pytest.raises(TypeError, match="factory-minted"):
            census.RelocationAbsentRipCensus(
                object(), reachability, plan, (), (b"a", b"b"), (b"a", b"b"), ()
            )
        object.__setattr__(result, "site_count", 26)
        with pytest.raises(census.RelocationAbsentRipCensusError, match="stale or forged"):
            result.canonical_bytes()
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


@pytest.mark.parametrize("deadline", [True, float("nan")])
def test_rejects_malformed_deadline(deadline: object) -> None:
    with pytest.raises(ValueError, match="finite"):
        census.build_relocation_absent_rip_census(  # type: ignore[arg-type]
            object(), object(), deadline_monotonic=deadline
        )


def test_rejects_expired_deadline() -> None:
    with pytest.raises(census.RelocationAbsentRipCensusError, match="expired"):
        census.build_relocation_absent_rip_census(  # type: ignore[arg-type]
            object(), object(), deadline_monotonic=0.0
        )
