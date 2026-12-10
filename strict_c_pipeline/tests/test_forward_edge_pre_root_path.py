"""Focused next-taken-path binding over runner-minted held object bytes."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import struct
import time

import pytest

from src.verification import forward_edge_tool_runner as runner
from src.verification import forward_edge_pre_root_path as pre_root_path
from src.verification.forward_edge_disassembly import ExactSpan, ToolVersions
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_pre_root_history import (
    build_pre_root_history_coverage_graph,
    compact_pre_root_history_capture,
)
from src.verification.forward_edge_pre_root_indirect import (
    ExactIndirectOperand,
    PreRootIndirectCaptureRegistry,
    PreRootIndirectTargetBinding,
    REGISTER_NAMES,
    bind_pre_root_indirect_targets,
    build_pre_root_indirect_capture_registry,
    decode_exact_indirect_operand,
    indirect_route_id_for_history_row,
    indirect_route_ids_for_history_rows,
    indirect_route_occurrences,
    indirect_route_occurrences_for_history,
)
from src.verification.forward_edge_pre_root_path import (
    PreRootPathBinding,
    PreRootPathError,
    PreRootReturnCaptureRegistry,
    PreRootReturnWordBinding,
    PreRootTransformCaptureRegistry,
    PreRootTransformInputBinding,
    bind_pre_root_transform_inputs,
    bind_pre_root_next_taken_paths,
    bind_pre_root_return_words,
    build_pre_root_return_capture_registry,
    build_pre_root_transform_capture_registry,
)
from src.verification.forward_edge_pre_root_r13 import (
    bind_pre_root_r13_evolution,
    build_pre_root_r13_capture_registry,
    validate_pre_root_r13_evolution_capture,
)
from src.verification.forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
)
from src.verification.forward_edge_tool_runner import (
    CommandResult,
    ImmutableObjectDecodeRequest,
    RunnerContract,
    decode_immutable_object_spans,
)


IMAGE = "sha256:" + "7" * 64
PATH = "/sbx/app"
BASE = 0x401000
TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
CODE = (
    (0x401000, b"\x75\x0e\x90\xeb\x1b"),  # untaken JNE, NOP, taken JMP
    (0x401020, b"\xe8\x0b\x00\x00\x00"),  # CALL 0x401030
    (0x401030, b"\x0f\x05"),                # returning SYSCALL
    (0x401032, b"\xff\xe0"),                # indirect JMP rax
    (0x401040, b"\xc3"),                    # dynamic RET
    (0x401050, b"\xf4"),                    # authenticated terminal HLT
)
CONDITIONAL_TARGET_CODE = (0x401010, b"\xeb\x3e")  # JMP 0x401050
SYSCALL_AMBIGUOUS_CODE = (
    0x401060,
    b"\x74\x07\xb8\x01\x00\x00\x00\x0f\x05",
)  # taken target equals the untaken path's SYSCALL fallthrough
SYSCALL_TARGET_CODE = (0x401069, b"\xf4")
DYNAMIC_CODE = (
    (0x401070, b"\x83\xe0\x0f\x48\x29\xc4\xeb\x18"),
    (0x401090, b"\xbb\x02\x00\x00\x00\xf3\x48\x0f\xae\xeb\xeb\x14"),
    (0x4010B0, b"\x48\x8b\x65\xa8\xeb\x1a"),
    (0x4010D0, b"\x31\xc0\xf3\x48\x0f\x1e\xc8\xeb\x07"),
    (0x4010E0, b"\xf4"),
)
DYNAMIC_RET_CODE = (0x4010F0, b"\x48\x29\xc4\xc3")
ALL_CODE = tuple(sorted((
    *CODE,
    CONDITIONAL_TARGET_CODE,
    *DYNAMIC_CODE,
    DYNAMIC_RET_CODE,
    SYSCALL_AMBIGUOUS_CODE,
    SYSCALL_TARGET_CODE,
)))
SPANS = tuple(ExactSpan(address, address + len(raw)) for address, raw in ALL_CODE)


def _make_elf(code: tuple[tuple[int, bytes], ...] = ALL_CODE) -> bytes:
    data = bytearray(0x1200)
    data[:4] = b"\x7fELF"
    data[4:7] = b"\x02\x01\x01"
    struct.pack_into("<HHI", data, 16, 2, 62, 1)
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HHH", data, 52, 64, 56, 1)
    struct.pack_into(
        "<IIQQQQQQ",
        data,
        64,
        1,
        5,
        0x1000,
        BASE,
        BASE,
        0x100,
        0x100,
        0x1000,
    )
    for address, raw in code:
        offset = 0x1000 + address - BASE
        data[offset:offset + len(raw)] = raw
    return bytes(data)


ELF = _make_elf()
ELF_SHA = hashlib.sha256(ELF).hexdigest()
READELF = f"""
ELF Header:
  Class:                             ELF64
  Data:                              2's complement, little endian
  Type:                              EXEC (Executable file)
  Machine:                           Advanced Micro Devices X86-64
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  LOAD           0x001000 0x{BASE:016x} 0x{BASE:016x} 0x000100 0x000100 R E 0x1000
"""
OBJDUMP = """
  401000: 75 0e                         jne    401010
  401002: 90                            nop
  401003: eb 1b                         jmp    401020
  401010: eb 3e                         jmp    401050
  401020: e8 0b 00 00 00                call   401030
  401030: 0f 05                         syscall
  401032: ff e0                         jmp    rax
  401040: c3                            ret
  401050: f4                            hlt
  401060: 74 07                         je     401069
  401062: b8 01 00 00 00                mov    eax,0x1
  401067: 0f 05                         syscall
  401069: f4                            hlt
  401070: 83 e0 0f                      and    eax,0xf
  401073: 48 29 c4                      sub    rsp,rax
  401076: eb 18                         jmp    401090
  401090: bb 02 00 00 00                mov    ebx,0x2
  401095: f3 48 0f ae eb                incsspq rbx
  40109a: eb 14                         jmp    4010b0
  4010b0: 48 8b 65 a8                   mov    rsp,QWORD PTR [rbp-0x58]
  4010b4: eb 1a                         jmp    4010d0
  4010d0: 31 c0                         xor    eax,eax
  4010d2: f3 48 0f 1e c8                rdsspq rax
  4010d7: eb 07                         jmp    4010e0
  4010e0: f4                            hlt
  4010f0: 48 29 c4                      sub    rsp,rax
  4010f3: c3                            ret
"""


def _version_batch() -> bytes:
    return (
        "__CMODELS_READELF__\n"
        f"{TOOLS.readelf}\nlicense\n"
        "__CMODELS_OBJDUMP__\n"
        f"{TOOLS.objdump}\nlicense\n"
        "__CMODELS_NM__\n"
        f"{TOOLS.nm}\nlicense\n"
        "__CMODELS_VERSIONS_END__\n"
    ).encode("ascii")


class _Executor:
    def __call__(self, argv, **_kwargs) -> CommandResult:
        command = tuple(argv)
        mount = next(item for item in command if item.endswith(":/sbx/final.elf:ro"))
        assert Path(mount.removesuffix(":/sbx/final.elf:ro")).read_bytes() == ELF
        if runner._VERSION_SCRIPT in command:
            return CommandResult(0, _version_batch(), b"")
        tool = next(
            item
            for item in command
            if item in {"/usr/bin/readelf", "/usr/bin/objdump"}
        )
        text = READELF if tool == "/usr/bin/readelf" else OBJDUMP
        return CommandResult(0, text.encode("ascii"), b"")


def _decoded_result():
    request = ImmutableObjectDecodeRequest(
        0,
        PATH,
        ELF_SHA,
        "ET_EXEC",
        SPANS,
    )
    return decode_immutable_object_spans(
        ELF,
        request=request,
        contract=RunnerContract(IMAGE, TOOLS),
        _executor=_Executor(),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )


def _row(
    ordinal: int,
    source: tuple[int, bytes],
    target: int,
    *,
    stop_class: str = "branch",
    trap_code: int = 2,
    rsp_delta: int = 0,
    ssp_delta: int = 0,
    repeat_count: int = 1,
) -> dict[str, object]:
    address, window = source
    return {
        "after": {
            "object_index": 0,
            "object_path": PATH,
            "object_sha256": ELF_SHA,
            "virtual_address": target,
        },
        "before": {
            "file_offset": 0x1000 + address - BASE,
            "object_index": 0,
            "object_path": PATH,
            "object_sha256": ELF_SHA,
            "virtual_address": address,
        },
        "held_window_hex": window.hex(),
        "held_window_sha256": hashlib.sha256(window).hexdigest(),
        "ordinal": ordinal,
        "r13_changed": False,
        "repeat_count": repeat_count,
        "rsp_relation": {"delta": rsp_delta, "kind": "observed_fixed"},
        "ssp_relation": {"delta": ssp_delta, "kind": "observed_fixed"},
        "stop_class": stop_class,
        "trap_code": trap_code,
    }


def _capture(*, counted_first: bool = False) -> dict[str, object]:
    rows = [
        _row(
            0,
            CODE[0],
            0x401020,
            stop_class="counted_loop" if counted_first else "branch",
            trap_code=4 if counted_first else 2,
            repeat_count=2 if counted_first else 1,
        ),
        _row(1, CODE[1], 0x401030, rsp_delta=-8, ssp_delta=-8),
        _row(2, CODE[2], 0x401032, stop_class="syscall", trap_code=0),
        _row(3, CODE[3], 0x401040),
        _row(4, CODE[4], 0x401050, rsp_delta=8, ssp_delta=8),
        _row(5, CODE[5], 0x401050, stop_class="root", trap_code=4),
    ]
    counted = [rows[0]] if counted_first else []
    return {
        "backend": "linux-ptrace-pre-root-singleblock-x86_64-v1",
        "block_start_sites_bound": True,
        "branch_transitions_decoded": False,
        "branch_transitions_observed": True,
        "confinement_complete": False,
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "counted_iteration_count": sum(item["repeat_count"] for item in counted),
        "counted_loop_count": len(counted),
        "counted_loop_site_count": len(counted),
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "raw_transcript_sha256": "c" * 64,
        "register_restore_candidate_count": 0,
        "rollout_authority": False,
        "row_count": len(rows),
        "schema": "forward-edge-pre-root-history-capture-v1",
        "ssp_activation_count": 0,
        "ssp_history_observed": True,
        "syscall_stop_count": 1,
        "transform_aware_rsp_history_bound": False,
        "verifier_authority": False,
    }


def _rule(target: int = 0x401040) -> IndirectSiteRule:
    source = "d" * 64
    site = ObjectRelativeLocation(0, 0x401032)
    targets = (ObjectRelativeLocation(0, target),)
    return IndirectSiteRule(
        site,
        "jump_indirect",
        targets,
        "independent_trusted",
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator="jump_indirect",
            allowed_targets=targets,
            authority_kind="independent_trusted",
        ),
    )


def _binding(*, capture=None, rules=None):
    graph = compact_pre_root_history_capture(capture or _capture())
    return bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),) if rules is None else rules,
    )


def _synthetic_r13_evolution_capture():
    history = _capture()
    rows = history["normalized_rows"]
    assert isinstance(rows, list) and isinstance(rows[3], dict)
    rows[3]["r13_changed"] = True
    history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_r13_capture_registry(graph, binding)
    assert len(registry.routes) == 1
    initial_r13 = 0x1300
    after_values = [initial_r13] * len(rows)
    after_values[3:] = [0x1313] * (len(rows) - 3)
    chain = [initial_r13, *after_values]
    capture = {
        "after_r13_values": after_values,
        "backend": "linux-ptrace-pre-root-r13-chain-x86_64-v1",
        "confinement_complete": False,
        "gap_free_history": False,
        "history_normalized_sequence_sha256": history[
            "normalized_sequence_sha256"
        ],
        "history_raw_transcript_sha256": history["raw_transcript_sha256"],
        "history_row_count": len(rows),
        "initial_r13": initial_r13,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "r13_chain_sha256": hashlib.sha256(
            json.dumps(chain, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "r13_changed_ordinals": [3],
        "r13_changed_ordinals_sha256": hashlib.sha256(b"[3]").hexdigest(),
        "r13_history_bound": False,
        "r13_occurrence_count": 1,
        "rollout_authority": False,
        "runtime_r13_values_observed": True,
        "schema": "forward-edge-pre-root-r13-evolution-capture-v1",
        "verifier_authority": False,
    }
    carrier = {
        "pre_root_history_capture": history,
        "pre_root_r13_evolution_capture": capture,
    }
    carrier_sha256 = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    return history, binding, registry, capture, carrier, carrier_sha256


def test_r13_evolution_binding_replays_exact_chain_and_route() -> None:
    history, binding, registry, capture, carrier, carrier_sha256 = (
        _synthetic_r13_evolution_capture()
    )

    validated = validate_pre_root_r13_evolution_capture(
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=None,
    )
    result = bind_pre_root_r13_evolution(
        binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )
    coverage_result = bind_pre_root_r13_evolution(
        binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
        require_complete_registry_coverage=False,
    )

    assert validated["occurrence_count"] == 1
    assert result.r13_path_ids == (registry.routes[0].path_id,)
    assert result.r13_occurrence_count == 1
    assert result.route_occurrence_count == 1
    assert result.runtime_r13_values_observed is True
    assert result.r13_history_bound is True
    assert result.evidence_carrier_sha256 == carrier_sha256
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    assert result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-r13-evolution-binding-v1"
    )
    assert "registry_coverage_complete" not in result.canonical_payload()["flags"]
    assert coverage_result.registry_coverage_complete is False
    assert coverage_result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-r13-evolution-binding-v2"
    )
    assert coverage_result.canonical_payload()["flags"][
        "registry_coverage_complete"
    ] is False


def test_r13_evolution_binding_rejects_boolean_and_carrier_forgery() -> None:
    history, binding, registry, capture, carrier, carrier_sha256 = (
        _synthetic_r13_evolution_capture()
    )
    with pytest.raises(ValueError, match="external carrier digest"):
        bind_pre_root_r13_evolution(
            binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=carrier,
            evidence_carrier_sha256="",
        )

    forged_capture = copy.deepcopy(capture)
    forged_carrier = copy.deepcopy(carrier)
    after_values = forged_capture["after_r13_values"]
    assert isinstance(after_values, list)
    after_values[1] += 1
    chain = [forged_capture["initial_r13"], *after_values]
    forged_capture["r13_chain_sha256"] = hashlib.sha256(
        json.dumps(chain, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    forged_carrier["pre_root_r13_evolution_capture"] = forged_capture
    forged_sha256 = hashlib.sha256(
        json.dumps(
            forged_carrier, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    with pytest.raises(PreRootPathError, match="change flag differs"):
        bind_pre_root_r13_evolution(
            binding,
            registry,
            forged_capture,
            history_capture=history,
            evidence_carrier=forged_carrier,
            evidence_carrier_sha256=forged_sha256,
        )

    with pytest.raises(PreRootPathError, match="carrier differs"):
        bind_pre_root_r13_evolution(
            binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier={"pre_root_history_capture": history},
            evidence_carrier_sha256=carrier_sha256,
        )


def test_r13_evolution_binding_replays_registry_from_same_capture() -> None:
    history, _binding, _registry, capture, carrier, _carrier_sha256 = (
        _synthetic_r13_evolution_capture()
    )
    rows = history["normalized_rows"]
    values = capture["after_r13_values"]
    assert isinstance(rows, list) and isinstance(rows[1], dict)
    assert isinstance(values, list)
    rows[1]["r13_changed"] = True
    values[1] += 1
    values[2] = values[1]
    history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    capture["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]
    capture["r13_chain_sha256"] = hashlib.sha256(
        json.dumps(
            [capture["initial_r13"], *values],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    capture["r13_occurrence_count"] = 2
    capture["r13_changed_ordinals"] = [1, 3]
    capture["r13_changed_ordinals_sha256"] = hashlib.sha256(
        b"[1,3]"
    ).hexdigest()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_r13_capture_registry(graph, binding)
    carrier_sha256 = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()

    result = bind_pre_root_r13_evolution(
        binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )

    assert result.r13_occurrence_count == 2
    assert result.route_occurrence_count == 2
    assert len(result.r13_path_ids) == 2


def test_held_elf_bytes_bind_site_window_across_decode_gap() -> None:
    capture = _capture()
    address = CODE[5][0]
    offset = 0x1000 + address - BASE
    window = ELF[offset:offset + 16]
    row = capture["normalized_rows"][5]
    row["held_window_hex"] = window.hex()
    row["held_window_sha256"] = hashlib.sha256(window).hexdigest()
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(
            capture["normalized_rows"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    graph = compact_pre_root_history_capture(capture)

    with pytest.raises(PreRootPathError, match="do not cover a held site window"):
        bind_pre_root_next_taken_paths(graph, (_decoded_result(),), (_rule(),))
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )

    assert binding.held_site_windows_bound is True
    with pytest.raises(PreRootPathError, match="differ from site graph"):
        bind_pre_root_next_taken_paths(
            graph,
            (_decoded_result(),),
            (_rule(),),
            held_object_bytes=(ELF[:-1] + b"\x01",),
        )


def _taken_conditional_capture() -> dict[str, object]:
    rows = [
        _row(0, CODE[0], 0x401010),
        _row(1, CONDITIONAL_TARGET_CODE, 0x401050),
        _row(2, CODE[5], 0x401050, stop_class="root", trap_code=4),
    ]
    capture = _capture()
    capture.update({
        "counted_iteration_count": 0,
        "counted_loop_count": 0,
        "counted_loop_site_count": 0,
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "row_count": len(rows),
        "syscall_stop_count": 0,
    })
    return capture


def _bootstrap_boundary_capture() -> dict[str, object]:
    capture = _capture()
    rows = capture["normalized_rows"]
    assert isinstance(rows, list)
    bootstrap = _row(0, CODE[0], CODE[0][0], trap_code=1)
    for row in rows:
        row["ordinal"] += 1
    rows.insert(0, bootstrap)
    capture["row_count"] = len(rows)
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    return capture


def _dynamic_transform_capture() -> dict[str, object]:
    rows = [
        _row(0, DYNAMIC_CODE[0], DYNAMIC_CODE[1][0], rsp_delta=-5),
        _row(1, DYNAMIC_CODE[1], DYNAMIC_CODE[2][0], ssp_delta=16),
        _row(2, DYNAMIC_CODE[2], DYNAMIC_CODE[3][0], rsp_delta=64),
        _row(3, DYNAMIC_CODE[3], DYNAMIC_CODE[4][0]),
        _row(
            4,
            DYNAMIC_CODE[4],
            DYNAMIC_CODE[4][0],
            stop_class="root",
            trap_code=4,
        ),
    ]
    capture = _capture()
    capture.update({
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "row_count": len(rows),
        "syscall_stop_count": 0,
    })
    return capture


def _ambiguous_syscall_capture() -> dict[str, object]:
    rows = [
        _row(
            0,
            SYSCALL_AMBIGUOUS_CODE,
            SYSCALL_TARGET_CODE[0],
            stop_class="syscall",
            trap_code=0,
        ),
        _row(
            1,
            SYSCALL_TARGET_CODE,
            SYSCALL_TARGET_CODE[0],
            stop_class="root",
            trap_code=4,
        ),
    ]
    capture = _capture()
    capture.update({
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "row_count": len(rows),
        "syscall_stop_count": 1,
    })
    return capture


def _dynamic_return_capture() -> dict[str, object]:
    rows = [
        _row(
            0,
            DYNAMIC_RET_CODE,
            CODE[5][0],
            rsp_delta=4,
            ssp_delta=8,
        ),
        _row(
            1,
            CODE[5],
            CODE[5][0],
            stop_class="root",
            trap_code=4,
        ),
    ]
    capture = _capture()
    capture.update({
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "row_count": len(rows),
        "syscall_stop_count": 0,
    })
    return capture


def test_binding_follows_untaken_conditionals_and_keeps_ret_unresolved() -> None:
    binding = _binding()

    assert isinstance(binding, PreRootPathBinding)
    assert len(binding.paths) == 6
    assert binding.transition_path_ids == tuple(range(6))
    assert binding.paths[0].terminator == "jump_direct"
    assert binding.paths[0].instruction_count == 3
    assert binding.paths[0].target_bound is True
    assert binding.paths[2].terminator == "syscall"
    assert binding.paths[3].terminator == "jump_indirect"
    assert binding.paths[3].target_bound is True
    assert binding.paths[4].terminator == "ret"
    assert binding.paths[4].target_bound is False
    assert binding.paths[4].unresolved_reasons == ("ret_ordinary_shadow_words",)
    assert binding.paths[5].terminator == "root_breakpoint"
    assert binding.paths[5].instruction_count == 0
    assert binding.paths[5].target_bound is True
    assert binding.branch_transition_paths_decoded is True
    assert binding.held_decoder_provenance_bound is True
    assert binding.held_site_windows_bound is True
    assert binding.transition_targets_bound is False
    assert binding.fixed_rsp_history_bound is True
    assert binding.fixed_ssp_history_bound is True
    assert binding.gap_free_history is False
    assert binding.verifier_authority is False
    assert binding.rollout_authority is False
    assert binding.non_authoritative is True
    assert binding.digest() == binding.binding_sha256


def test_binding_accepts_a_taken_conditional_only_at_observed_target() -> None:
    binding = _binding(capture=_taken_conditional_capture())

    assert binding.paths[0].terminator == "conditional"
    assert binding.paths[0].instruction_count == 1
    assert binding.paths[0].target_bound is True
    assert binding.paths[1].terminator == "jump_direct"


def test_bootstrap_software_breakpoint_is_a_zero_instruction_boundary() -> None:
    binding = _binding(capture=_bootstrap_boundary_capture())
    path = binding.paths[0]

    assert path.terminator == "bootstrap_breakpoint"
    assert path.instruction_count == 0
    assert path.byte_count == 0
    assert path.target_bound is True
    assert "bootstrap_software_breakpoint" in path.unresolved_reasons


def test_syscall_stop_disambiguates_equal_conditional_target_as_untaken() -> None:
    binding = _binding(capture=_ambiguous_syscall_capture(), rules=())
    path = binding.paths[0]

    assert path.terminator == "syscall"
    assert path.instruction_count == 3
    assert path.target_bound is True
    assert binding.paths[1].terminator == "root_breakpoint"


def test_breakpoint_boundaries_reject_motion_and_register_changes() -> None:
    capture = _capture()
    rows = capture["normalized_rows"]
    assert isinstance(rows, list)
    moved = _row(0, CODE[0], CODE[1][0], trap_code=1)
    rows = [moved, *rows[1:]]
    for ordinal, row in enumerate(rows):
        row["ordinal"] = ordinal
    capture["normalized_rows"] = rows
    capture["row_count"] = len(rows)
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    with pytest.raises(PreRootPathError, match="software-breakpoint boundary"):
        _binding(capture=capture)

    changed_root = _capture()
    root_rows = changed_root["normalized_rows"]
    assert isinstance(root_rows, list)
    root_rows[-1]["rsp_relation"]["delta"] = 1
    changed_root["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(root_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    with pytest.raises(PreRootPathError, match="hardware boundary"):
        _binding(capture=changed_root)


def test_missing_indirect_rule_is_explicitly_unresolved() -> None:
    binding = _binding(rules=())
    path = binding.paths[3]

    assert path.structure_decoded is True
    assert path.target_bound is False
    assert path.unresolved_reasons == ("indirect_target_authority",)


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        (
            bytes.fromhex("ffd0"),
            ExactIndirectOperand(
                "call_indirect", "register", 0, None, None, 1, 0, False, 2
            ),
        ),
        (
            bytes.fromhex("41ffd1"),
            ExactIndirectOperand(
                "call_indirect", "register", 9, None, None, 1, 0, False, 3
            ),
        ),
        (
            bytes.fromhex("3e41ffe2"),
            ExactIndirectOperand(
                "jump_indirect", "register", 10, None, None, 1, 0, False, 4
            ),
        ),
        (
            bytes.fromhex("ff1534120000"),
            ExactIndirectOperand(
                "call_indirect", "memory", None, None, None, 1,
                0x1234, True, 6,
            ),
        ),
        (
            bytes.fromhex("41ff9578030000"),
            ExactIndirectOperand(
                "call_indirect", "memory", None, 13, None, 1,
                0x378, False, 7,
            ),
        ),
        (
            bytes.fromhex("ff10"),
            ExactIndirectOperand(
                "call_indirect", "memory", None, 0, None, 1, 0, False, 2
            ),
        ),
    ),
)
def test_exact_indirect_operand_decoder_covers_current_forms(
    raw: bytes,
    expected: ExactIndirectOperand,
) -> None:
    assert decode_exact_indirect_operand(raw) == expected


@pytest.mark.parametrize(
    "raw",
    (
        b"",
        bytes.fromhex("ffe8"),
        bytes.fromhex("3eff20"),
        bytes.fromhex("ffd000"),
        bytes.fromhex("67ffd0"),
    ),
)
def test_exact_indirect_operand_decoder_rejects_outside_contract(raw: bytes) -> None:
    with pytest.raises(PreRootPathError):
        decode_exact_indirect_operand(raw)


def test_indirect_registry_binds_unresolved_path_to_held_operand() -> None:
    graph = compact_pre_root_history_capture(_capture())
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )

    registry = build_pre_root_indirect_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )

    assert isinstance(registry, PreRootIndirectCaptureRegistry)
    assert len(registry.routes) == 1
    assert len(registry.sites) == 1
    route = registry.routes[0]
    site = registry.sites[0]
    assert route.path_id == 3
    assert route.source_location == ObjectRelativeLocation(0, 0x401032)
    assert route.target_location == ObjectRelativeLocation(0, 0x401040)
    assert site.location == route.source_location
    assert site.raw_bytes == b"\xff\xe0"
    assert site.operand.terminator == "jump_indirect"
    assert site.operand.operand_kind == "register"
    assert site.operand.register_index == 0
    assert registry.exact_operand_capture_planned is True
    assert registry.runtime_operand_values_observed is False
    assert registry.non_authoritative is True
    assert registry.digest() == registry.registry_sha256


def test_indirect_occurrences_use_exact_bound_path_ids() -> None:
    graph = compact_pre_root_history_capture(_capture())
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_indirect_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )

    assert indirect_route_occurrences(
        binding,
        registry,
        history_row_count=len(binding.transition_path_ids),
    ) == ((3, 0),)
    with pytest.raises(PreRootPathError, match="path binding differs"):
        indirect_route_occurrences(
            binding,
            registry,
            history_row_count=len(binding.transition_path_ids) - 1,
        )

    live_rows = copy.deepcopy(_capture()["normalized_rows"])
    assert isinstance(live_rows, list) and isinstance(live_rows[0], dict)
    duplicate_non_indirect = copy.deepcopy(live_rows[0])
    duplicate_non_indirect["ordinal"] = len(live_rows)
    live_rows.append(duplicate_non_indirect)
    assert indirect_route_occurrences_for_history(
        binding,
        registry,
        live_rows,
    ) == ((3, 0),)


def test_indirect_live_route_mapper_accepts_normalized_r13_restore() -> None:
    history = _capture()
    rows = history["normalized_rows"]
    assert isinstance(rows, list) and isinstance(rows[3], dict)
    rows[3]["rsp_relation"] = {
        "kind": "observed_register_restore",
        "source_register": "r13",
    }
    history["register_restore_candidate_count"] = 1
    history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_indirect_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )

    assert indirect_route_id_for_history_row(registry, rows[3]) == 0
    alternate = copy.deepcopy(rows[3])
    alternate["after"]["virtual_address"] += 0x10
    assert indirect_route_id_for_history_row(registry, alternate) is None


def test_indirect_live_route_mapper_validates_registry_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_indirect_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    calls = 0
    original = PreRootIndirectCaptureRegistry.canonical_payload

    def counted(value: PreRootIndirectCaptureRegistry):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(
        PreRootIndirectCaptureRegistry,
        "canonical_payload",
        counted,
    )
    rows = history["normalized_rows"]
    assert isinstance(rows, list)

    route_ids = indirect_route_ids_for_history_rows(registry, rows * 1_000)

    assert calls == 1
    assert sum(route_id is not None for route_id in route_ids) == 1_000


def _synthetic_indirect_target_capture():
    history, _old_binding, _old_registry, r13_capture, _carrier, _sha256 = (
        _synthetic_r13_evolution_capture()
    )
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_indirect_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    assert len(registry.routes) == 1
    route = registry.routes[0]
    site = registry.sites[route.indirect_site_id]
    assert site.operand.operand_kind == "register"
    ordinal = route.path_id
    load_bias = 0x700000
    load_biases = [[0, load_bias]]
    registers = {name: 0 for name in REGISTER_NAMES}
    registers["rax"] = load_bias + route.target_location.virtual_address
    values = r13_capture["after_r13_values"]
    assert isinstance(values, list)
    registers["r13"] = values[ordinal]
    registers["rsp"] = 0x800000
    observations = [{
        "memory_address": 0,
        "memory_available": False,
        "memory_word": 0,
        "ordinal": ordinal,
        "post_rip": load_bias + route.target_location.virtual_address,
        "registers": registers,
        "route_id": 7,
        "runtime_terminal_rip": load_bias + site.location.virtual_address,
        "site_id": 8,
    }]
    decoder_seal = {
        "backend": "runtime-object-bound-live-decoder-x86_64-v1",
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "load_biases": load_biases,
        "load_biases_bound": True,
        "non_authoritative": True,
        "policy_sha256": "d" * 64,
        "rollout_authority": False,
        "runtime_object_seal_bound": True,
        "runtime_object_seal_sha256": "e" * 64,
        "runtime_spans": [{}],
        "schema_version": 1,
        "snapshot_pid": 7,
        "snapshot_sha256": "f" * 64,
        "snapshot_start_time_ticks": 11,
        "verifier_authority": False,
    }
    decoder_seal_sha256 = hashlib.sha256(
        json.dumps(decoder_seal, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    observation_sha256 = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    load_biases_sha256 = hashlib.sha256(
        json.dumps(load_biases, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    capture = {
        "backend": "linux-ptrace-post-branch-indirect-operand-x86_64-v1",
        "confinement_complete": False,
        "decoder_seal_sha256": decoder_seal_sha256,
        "gap_free_history": False,
        "history_normalized_sequence_sha256": history[
            "normalized_sequence_sha256"
        ],
        "history_raw_transcript_sha256": history["raw_transcript_sha256"],
        "history_row_count": history["row_count"],
        "indirect_target_history_bound": False,
        "live_collector_provenance_bound": False,
        "load_biases": load_biases,
        "load_biases_sha256": load_biases_sha256,
        "memory_operand_occurrence_count": 0,
        "non_authoritative": True,
        "normalized_observations": observations,
        "normalized_observations_sha256": observation_sha256,
        "path_binding_sha256": "2" * 64,
        "register_operand_occurrence_count": 1,
        "registry_sha256": "3" * 64,
        "rollout_authority": False,
        "route_occurrence_count": 1,
        "runtime_object_seal_sha256": "e" * 64,
        "runtime_operand_values_observed": True,
        "schema": "forward-edge-pre-root-indirect-target-capture-v1",
        "site_graph_sha256": "1" * 64,
        "verifier_authority": False,
    }
    carrier = {
        "decoder_policy_sha256": "d" * 64,
        "decoder_seal_evidence": decoder_seal,
        "decoder_seal_sha256": decoder_seal_sha256,
        "pre_root_history_capture": history,
        "pre_root_indirect_target_capture": capture,
        "pre_root_r13_evolution_capture": r13_capture,
    }
    carrier_sha256 = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    return (
        history, binding, registry, r13_capture, capture, decoder_seal,
        decoder_seal_sha256, carrier, carrier_sha256,
    )


def _bind_synthetic_indirect_target(
    values: tuple[object, ...],
    *,
    require_complete_registry_coverage: bool = True,
) -> PreRootIndirectTargetBinding:
    (
        history, binding, registry, r13_capture, capture, decoder_seal,
        decoder_seal_sha256, carrier, carrier_sha256,
    ) = values
    return bind_pre_root_indirect_targets(
        binding,
        registry,
        capture,
        history_capture=history,
        r13_capture=r13_capture,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
        require_complete_registry_coverage=require_complete_registry_coverage,
    )


def test_indirect_target_binding_replays_exact_register_operand() -> None:
    values = _synthetic_indirect_target_capture()

    result = _bind_synthetic_indirect_target(values)
    coverage_result = _bind_synthetic_indirect_target(
        values,
        require_complete_registry_coverage=False,
    )

    assert isinstance(result, PreRootIndirectTargetBinding)
    assert result.indirect_path_ids == (3,)
    assert result.indirect_site_ids == (0,)
    assert result.capture_site_graph_sha256 == "1" * 64
    assert result.capture_path_binding_sha256 == "2" * 64
    assert result.capture_registry_sha256 == "3" * 64
    assert result.route_occurrence_count == 1
    assert result.memory_operand_occurrence_count == 0
    assert result.register_operand_occurrence_count == 1
    assert result.runtime_operand_values_observed is True
    assert result.exact_operand_values_bound is True
    assert result.indirect_target_history_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    assert result.digest() == result.binding_sha256
    assert result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-indirect-target-binding-v1"
    )
    assert "registry_coverage_complete" not in result.canonical_payload()
    assert coverage_result.registry_coverage_complete is False
    assert coverage_result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-indirect-target-binding-v2"
    )
    assert coverage_result.canonical_payload()["registry_coverage_complete"] is False


def test_partial_indirect_binding_allows_union_only_registry_route() -> None:
    values = list(_synthetic_indirect_target_capture())
    first_history = values[0]
    assert isinstance(first_history, dict)
    second_history = copy.deepcopy(first_history)
    second_rows = second_history["normalized_rows"]
    assert isinstance(second_rows, list)
    assert isinstance(second_rows[3], dict)
    second_rows[3]["after"]["virtual_address"] = 0x401050
    root = copy.deepcopy(second_rows[5])
    root["ordinal"] = 4
    second_rows[:] = second_rows[:4] + [root]
    second_history["row_count"] = len(second_rows)
    second_history["raw_transcript_sha256"] = "b" * 64
    second_history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(second_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    coverage_graph = build_pre_root_history_coverage_graph((
        (compact_pre_root_history_capture(first_history), "1" * 64),
        (compact_pre_root_history_capture(second_history), "2" * 64),
    ))
    path_binding = bind_pre_root_next_taken_paths(
        coverage_graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_indirect_capture_registry(
        coverage_graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=path_binding,
    )
    assert len(registry.routes) == 2
    values[1] = path_binding
    values[2] = registry

    result = _bind_synthetic_indirect_target(
        tuple(values),
        require_complete_registry_coverage=False,
    )

    observed_route = next(
        route
        for route in registry.routes
        if route.target_location.virtual_address == 0x401040
    )
    assert result.indirect_path_ids == (observed_route.path_id,)
    assert result.registry_coverage_complete is False
    with pytest.raises(PreRootPathError, match="occurrence coverage is stale"):
        _bind_synthetic_indirect_target(tuple(values))


def test_indirect_binding_rejects_omitted_unrecognized_source_route() -> None:
    values = list(_synthetic_indirect_target_capture())
    history = copy.deepcopy(values[0])
    r13_capture = copy.deepcopy(values[3])
    capture = copy.deepcopy(values[4])
    carrier = copy.deepcopy(values[7])
    history_rows = history["normalized_rows"]
    assert isinstance(history_rows, list)
    hostile = copy.deepcopy(history_rows[3])
    hostile["ordinal"] = len(history_rows)
    hostile["rsp_relation"]["delta"] += 8
    hostile["r13_changed"] = False
    history_rows.append(hostile)
    history["row_count"] = len(history_rows)
    history_sha256 = hashlib.sha256(
        json.dumps(history_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    history["normalized_sequence_sha256"] = history_sha256
    after_r13_values = r13_capture["after_r13_values"]
    assert isinstance(after_r13_values, list)
    after_r13_values.append(after_r13_values[-1])
    r13_capture["history_normalized_sequence_sha256"] = history_sha256
    r13_capture["history_row_count"] = len(history_rows)
    r13_capture["r13_chain_sha256"] = hashlib.sha256(
        json.dumps(
            [r13_capture["initial_r13"], *after_r13_values],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    capture["history_normalized_sequence_sha256"] = history_sha256
    capture["history_row_count"] = len(history_rows)
    carrier["pre_root_history_capture"] = history
    carrier["pre_root_r13_evolution_capture"] = r13_capture
    carrier["pre_root_indirect_target_capture"] = capture
    values[0] = history
    values[3] = r13_capture
    values[4] = capture
    values[7] = carrier
    values[8] = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()

    with pytest.raises(PreRootPathError, match="history route state differs"):
        _bind_synthetic_indirect_target(
            tuple(values),
            require_complete_registry_coverage=False,
        )


@pytest.mark.parametrize(
    ("field", "message"),
    (
        ("register", "operand value differs"),
        ("r13", "observation route differs"),
    ),
)
def test_indirect_target_binding_rejects_forged_observation(
    field: str,
    message: str,
) -> None:
    values = list(_synthetic_indirect_target_capture())
    capture = copy.deepcopy(values[4])
    carrier = copy.deepcopy(values[7])
    observations = capture["normalized_observations"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    observation = observations[0]
    registers = observation["registers"]
    assert isinstance(registers, dict)
    if field == "register":
        registers["rax"] += 1
    else:
        registers["r13"] += 1
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    carrier["pre_root_indirect_target_capture"] = capture
    values[4] = capture
    values[7] = carrier
    values[8] = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()

    with pytest.raises(PreRootPathError, match=message):
        _bind_synthetic_indirect_target(tuple(values))


def test_indirect_target_binding_rejects_malformed_capture_plan_id() -> None:
    values = list(_synthetic_indirect_target_capture())
    capture = copy.deepcopy(values[4])
    carrier = copy.deepcopy(values[7])
    observations = capture["normalized_observations"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    observations[0]["site_id"] = -1
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    carrier["pre_root_indirect_target_capture"] = capture
    values[4] = capture
    values[7] = carrier
    values[8] = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()

    with pytest.raises(PreRootPathError, match="observation is malformed"):
        _bind_synthetic_indirect_target(tuple(values))


def test_indirect_target_binding_requires_external_whole_carrier_digest() -> None:
    values = list(_synthetic_indirect_target_capture())
    values[8] = "0" * 64

    with pytest.raises(PreRootPathError, match="evidence carrier differs"):
        _bind_synthetic_indirect_target(tuple(values))


def test_counted_loop_stays_unresolved_without_register_evolution() -> None:
    binding = _binding(capture=_capture(counted_first=True))
    path = binding.paths[0]

    assert path.structure_decoded is False
    assert path.target_bound is False
    assert path.terminator == "counted_aggregate"
    assert "counted_register_evolution" in path.unresolved_reasons
    assert binding.counted_evolution_bound is False


def test_binding_rejects_mismatched_fixed_stack_observation() -> None:
    capture = _capture()
    capture["normalized_rows"][1]["rsp_relation"]["delta"] = 0
    rows = capture["normalized_rows"]
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()

    with pytest.raises(PreRootPathError, match="RSP delta"):
        _binding(capture=capture)


def test_binding_rejects_indirect_target_outside_exact_rule() -> None:
    with pytest.raises(PreRootPathError, match="violates its exact rule"):
        _binding(rules=(_rule(0x401050),))


def test_binding_enforces_the_instruction_walk_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = _capture()
    short_window = CODE[0][1][:2]
    capture["normalized_rows"][0]["held_window_hex"] = short_window.hex()
    capture["normalized_rows"][0]["held_window_sha256"] = hashlib.sha256(
        short_window
    ).hexdigest()
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(
            capture["normalized_rows"],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    monkeypatch.setattr(pre_root_path, "MAX_PATH_INSTRUCTIONS", 2)
    with pytest.raises(PreRootPathError, match="instruction capacity"):
        _binding(capture=capture)


def test_binding_rejects_stale_site_graph_and_decoder_provenance() -> None:
    graph = compact_pre_root_history_capture(_capture())
    forged = copy.deepcopy(graph)
    forged["sites"][0][4] = "00"
    with pytest.raises(PreRootPathError, match="site graph is invalid"):
        bind_pre_root_next_taken_paths(forged, (_decoded_result(),), (_rule(),))

    decoded = _decoded_result()
    object.__setattr__(decoded, "request_sha256", "0" * 64)
    with pytest.raises(PreRootPathError, match="provenance is stale"):
        bind_pre_root_next_taken_paths(graph, (decoded,), (_rule(),))


def test_binding_rejects_expired_deadline_and_forged_result() -> None:
    graph = compact_pre_root_history_capture(_capture())
    with pytest.raises(PreRootPathError, match="deadline expired"):
        bind_pre_root_next_taken_paths(
            graph,
            (_decoded_result(),),
            (_rule(),),
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(TypeError, match="builder-minted"):
        PreRootPathBinding(
            object(),
            site_graph_sha256="0" * 64,
            decoded_object_result_sha256s=(),
            indirect_site_rule_sha256s=(),
            paths=(),
            transition_path_ids=(),
        )


def test_binding_recomputes_derived_flags_and_path_register_reasons() -> None:
    binding = _binding()
    object.__setattr__(binding, "branch_transition_paths_decoded", False)
    with pytest.raises(PreRootPathError, match="derived flags"):
        binding.canonical_payload()

    path = _binding().paths[0]
    object.__setattr__(path, "rsp_relation", ("x",))
    with pytest.raises(ValueError, match="omits unresolved register"):
        path.canonical_payload()

    assert pre_root_path._valid_relation(("r13&", 16, -8)) is True
    assert pre_root_path._valid_relation(("r13a", 16, -8)) is False
    assert pre_root_path._relation_reason("rsp", ("r13&", 16, -8)) == (
        "rsp_register_align_down"
    )


def test_return_registry_binds_exact_ret_slots_without_granting_authority() -> None:
    graph = compact_pre_root_history_capture(_capture())
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )

    assert isinstance(registry, PreRootReturnCaptureRegistry)
    assert registry.path_binding_sha256 == binding.binding_sha256
    assert registry.transform_registry_sha256 is None
    assert len(registry.routes) == 1
    route = registry.routes[0]
    assert route.path_id == 4
    assert route.ret_location == ObjectRelativeLocation(0, 0x401040)
    assert route.ret_file_offset == 0x1040
    assert route.ret_raw_bytes == b"\xc3"
    assert route.ret_rsp_delta == 8
    assert route.ret_ssp_delta == 8
    assert route.pre_ret_rsp_delta == 0
    assert route.pre_ret_ssp_delta == 0
    assert route.shadow_capture_class == "available"
    assert route.instruction_step_required is False
    assert route.transform_route_id is None
    assert registry.exact_return_sites_bound is True
    assert registry.ordinary_return_word_capture_planned is True
    assert registry.shadow_return_word_capture_planned is True
    assert registry.unavailable_shadow_routes_classified is True
    assert registry.runtime_return_words_observed is False
    assert registry.live_collector_provenance_bound is False
    assert registry.gap_free_history is False
    assert registry.verifier_authority is False
    assert registry.rollout_authority is False
    assert registry.non_authoritative is True
    assert registry.digest() == registry.registry_sha256


def test_return_registry_rejects_foreign_inputs_and_forged_routes() -> None:
    graph = compact_pre_root_history_capture(_capture())
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    object.__setattr__(registry.routes[0], "ret_raw_bytes", b"\x90")
    with pytest.raises(ValueError, match="not a near RET"):
        registry.canonical_payload()

    with pytest.raises(TypeError, match="wrong exact type"):
        build_pre_root_return_capture_registry(
            graph,
            (_decoded_result(),),
            (_rule(),),
            held_object_bytes=(ELF,),
            path_binding=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(PreRootPathError, match="deadline expired"):
        build_pre_root_return_capture_registry(
            graph,
            (_decoded_result(),),
            (_rule(),),
            held_object_bytes=(ELF,),
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(TypeError, match="builder-minted"):
        PreRootReturnCaptureRegistry(
            object(),
            site_graph_sha256="0" * 64,
            path_binding_sha256="0" * 64,
            transform_registry_sha256=None,
            object_identities=(),
            decoded_object_result_sha256s=(),
            routes=(),
        )


def test_dynamic_return_registry_requires_exact_transform_route() -> None:
    graph = compact_pre_root_history_capture(_dynamic_return_capture())
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    with pytest.raises(PreRootPathError, match="lacks one exact transform"):
        build_pre_root_return_capture_registry(
            graph,
            (_decoded_result(),),
            held_object_bytes=(ELF,),
            path_binding=binding,
        )
    transform_registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
        transform_registry=transform_registry,
    )

    route = registry.routes[0]
    assert route.ret_location == ObjectRelativeLocation(0, 0x4010F3)
    assert route.pre_ret_rsp_delta is None
    assert route.pre_ret_ssp_delta == 0
    assert route.instruction_step_required is True
    assert route.transform_route_id == 0
    assert registry.transform_registry_sha256 == (
        transform_registry.registry_sha256
    )


def test_return_registry_classifies_unavailable_shadow_without_inventing_word() -> None:
    capture = _capture()
    rows = capture["normalized_rows"]
    assert isinstance(rows, list)
    rows[4]["ssp_relation"] = {"kind": "unavailable"}
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    registry = build_pre_root_return_capture_registry(
        compact_pre_root_history_capture(capture),
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )

    assert registry.routes[0].shadow_capture_class == "unavailable"
    assert registry.ordinary_return_word_capture_planned is True
    assert registry.shadow_return_word_capture_planned is False
    assert registry.unavailable_shadow_routes_classified is True

    rows[4]["ssp_relation"] = {"kind": "activated"}
    capture["ssp_activation_count"] = 1
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    with pytest.raises(PreRootPathError, match="not capture-safe"):
        build_pre_root_return_capture_registry(
            compact_pre_root_history_capture(capture),
            (_decoded_result(),),
            (_rule(),),
            held_object_bytes=(ELF,),
        )


def _synthetic_return_word_capture(
    binding: PreRootPathBinding,
    registry: PreRootReturnCaptureRegistry,
    history: dict[str, object],
) -> tuple[
    dict[str, object], dict[str, object], dict[str, object], str,
    dict[str, object], str,
]:
    rows = history["normalized_rows"]
    assert isinstance(rows, list)
    route_id_by_path_id = {
        route.path_id: route_id for route_id, route in enumerate(registry.routes)
    }
    observations: list[dict[str, object]] = []
    history_register_rows: list[dict[str, object]] = []
    available_count = 0
    unavailable_count = 0
    for ordinal, path_id in enumerate(binding.transition_path_ids):
        route_id = route_id_by_path_id.get(path_id)
        if route_id is None:
            continue
        route = registry.routes[route_id]
        before_rsp = 0x1000 + ordinal * 0x100
        pre_ret_rsp = before_rsp + (route.pre_ret_rsp_delta or 0)
        post_rsp = pre_ret_rsp + route.ret_rsp_delta
        before_ssp = 0x4000 + ordinal * 0x100
        available = route.shadow_capture_class == "available"
        pre_ret_ssp = before_ssp + (route.pre_ret_ssp_delta or 0) if available else 0
        post_ssp = pre_ret_ssp + route.ret_ssp_delta if available else 0
        before_rip = 0x700000 + route.source_location.virtual_address
        pre_ret_rip = 0x700000 + route.ret_location.virtual_address
        post_rip = 0x700000 + route.target_location.virtual_address
        if available:
            available_count += 1
        else:
            unavailable_count += 1
            before_ssp = 0
        observations.append({
            "before_rsp": before_rsp,
            "before_ssp": before_ssp,
            "before_ssp_available": available,
            "ordinary_address": pre_ret_rsp,
            "ordinary_word": post_rip,
            "ordinal": ordinal,
            "path_id": path_id,
            "post_location": route.target_location.canonical_payload(),
            "post_rip": post_rip,
            "post_rsp": post_rsp,
            "post_ssp": post_ssp,
            "post_ssp_available": available,
            "pre_ret_location": route.ret_location.canonical_payload(),
            "pre_ret_rip": pre_ret_rip,
            "pre_ret_rsp": pre_ret_rsp,
            "pre_ret_ssp": pre_ret_ssp,
            "pre_ret_ssp_available": available,
            "route_id": route_id,
            "shadow_address": pre_ret_ssp if available else 0,
            "shadow_available": available,
            "shadow_word": post_rip if available else 0,
        })
        history_register_rows.append({
            "after_r13": 0x56 if route.r13_changed else 0x55,
            "after_rip": post_rip,
            "after_rsp": post_rsp,
            "after_ssp": post_ssp,
            "after_ssp_available": available,
            "before_r13": 0x55,
            "before_rip": before_rip,
            "before_rsp": before_rsp,
            "before_ssp": before_ssp,
            "before_ssp_available": available,
            "ordinal": ordinal,
        })
    digest = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    register_digest = hashlib.sha256(
        json.dumps(
            history_register_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    load_biases = [[0, 0x700000]]
    load_biases_digest = hashlib.sha256(
        json.dumps(load_biases, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    decoder_seal = {
        "backend": "runtime-object-bound-live-decoder-x86_64-v1",
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "load_biases": load_biases,
        "load_biases_bound": True,
        "non_authoritative": True,
        "policy_sha256": "d" * 64,
        "rollout_authority": False,
        "runtime_object_seal_bound": True,
        "runtime_object_seal_sha256": "e" * 64,
        "runtime_spans": [{}],
        "schema_version": 1,
        "snapshot_pid": 7,
        "snapshot_sha256": "f" * 64,
        "snapshot_start_time_ticks": 11,
        "verifier_authority": False,
    }
    decoder_seal_sha256 = hashlib.sha256(
        json.dumps(
            decoder_seal, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    capture = {
        "available_shadow_word_count": available_count,
        "available_shadow_words_observed": available_count > 0,
        "backend": "linux-ptrace-pre-ret-return-word-x86_64-v1",
        "confinement_complete": False,
        "decoder_seal_sha256": decoder_seal_sha256,
        "gap_free_history": False,
        "history_raw_transcript_sha256": history["raw_transcript_sha256"],
        "history_register_rows_sha256": register_digest,
        "history_normalized_sequence_sha256": history[
            "normalized_sequence_sha256"
        ],
        "history_row_count": history["row_count"],
        "live_collector_provenance_bound": False,
        "load_biases": load_biases,
        "load_biases_sha256": load_biases_digest,
        "non_authoritative": True,
        "normalized_observations": observations,
        "normalized_observations_sha256": digest,
        "ordinary_return_target_history_bound": False,
        "ordinary_return_word_count": len(observations),
        "path_binding_sha256": binding.binding_sha256,
        "registry_sha256": registry.registry_sha256,
        "return_word_paths_evaluated": True,
        "rollout_authority": False,
        "route_occurrence_count": len(observations),
        "runtime_return_words_observed": True,
        "runtime_object_seal_sha256": "e" * 64,
        "schema": "forward-edge-pre-root-return-word-capture-v1",
        "site_graph_sha256": binding.site_graph_sha256,
        "transform_registry_sha256": registry.transform_registry_sha256,
        "unavailable_shadow_occurrence_count": unavailable_count,
        "verifier_authority": False,
    }
    register_capture = {
        "backend": "linux-ptrace-pre-root-register-snapshot-x86_64-v1",
        "confinement_complete": False,
        "gap_free_history": False,
        "history_normalized_sequence_sha256": history[
            "normalized_sequence_sha256"
        ],
        "history_raw_transcript_sha256": history["raw_transcript_sha256"],
        "history_register_rows": history_register_rows,
        "history_register_rows_sha256": register_digest,
        "history_row_count": history["row_count"],
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "registry_sha256": registry.registry_sha256,
        "rollout_authority": False,
        "schema": "forward-edge-pre-root-return-register-capture-v1",
        "verifier_authority": False,
    }
    carrier = {
        "decoder_policy_sha256": "d" * 64,
        "decoder_seal_evidence": decoder_seal,
        "decoder_seal_sha256": decoder_seal_sha256,
        "pre_root_history_capture": history,
        "pre_root_return_register_capture": register_capture,
        "pre_root_return_word_capture": capture,
    }
    carrier_sha256 = hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    return (
        capture, register_capture, decoder_seal, decoder_seal_sha256,
        carrier, carrier_sha256,
    )


def _return_carrier_sha256(carrier: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()


def test_return_word_binding_closes_fixed_ordinary_and_shadow_slots() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    capture, registers, decoder_seal, decoder_seal_sha256, carrier, carrier_sha = (
        _synthetic_return_word_capture(binding, registry, history)
    )

    result = bind_pre_root_return_words(
        binding,
        registry,
        capture,
        history_capture=history,
        history_register_capture=registers,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha,
    )
    coverage_result = bind_pre_root_return_words(
        binding,
        registry,
        capture,
        history_capture=history,
        history_register_capture=registers,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha,
        require_complete_registry_coverage=False,
    )
    validated = pre_root_path.validate_pre_root_return_word_capture(
        registry,
        capture,
        history_capture=history,
        history_register_capture=registers,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=None,
    )
    with pytest.raises(ValueError, match="coverage selector"):
        pre_root_path.validate_pre_root_return_word_capture(
            registry,
            capture,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=None,
            require_complete_registry_coverage=1,
        )

    assert isinstance(result, PreRootReturnWordBinding)
    assert validated["evidence_carrier_sha256"] == carrier_sha
    assert result.return_path_ids == (4,)
    assert result.shadow_evaluated_path_ids == (4,)
    assert result.shadow_unavailable_path_ids == ()
    assert result.route_occurrence_count == 1
    assert result.ordinary_return_word_count == 1
    assert result.available_shadow_word_count == 1
    assert result.unavailable_shadow_occurrence_count == 0
    assert result.runtime_return_words_observed is True
    assert result.ordinary_return_target_history_bound is True
    assert result.available_shadow_return_words_bound is True
    assert result.shadow_return_target_history_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.verifier_authority is False
    assert result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-return-word-binding-v1"
    )
    assert "registry_coverage_complete" not in result.canonical_payload()["flags"]
    assert coverage_result.registry_coverage_complete is False
    assert coverage_result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-return-word-binding-v2"
    )
    assert coverage_result.canonical_payload()["flags"][
        "registry_coverage_complete"
    ] is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    assert result.digest() == result.binding_sha256


def test_return_binding_rejects_omitted_unrecognized_source_route() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    capture, registers, decoder_seal, decoder_seal_sha256, carrier, _sha256 = (
        _synthetic_return_word_capture(binding, registry, history)
    )
    history = copy.deepcopy(history)
    capture = copy.deepcopy(capture)
    registers = copy.deepcopy(registers)
    carrier = copy.deepcopy(carrier)
    history_rows = history["normalized_rows"]
    assert isinstance(history_rows, list)
    hostile = copy.deepcopy(history_rows[4])
    hostile["ordinal"] = len(history_rows)
    hostile["rsp_relation"]["delta"] += 8
    history_rows.append(hostile)
    history_sha256 = hashlib.sha256(
        json.dumps(history_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    history["normalized_sequence_sha256"] = history_sha256
    history["row_count"] = len(history_rows)
    capture["history_normalized_sequence_sha256"] = history_sha256
    capture["history_row_count"] = len(history_rows)
    registers["history_normalized_sequence_sha256"] = history_sha256
    registers["history_row_count"] = len(history_rows)
    carrier["pre_root_history_capture"] = history
    carrier["pre_root_return_word_capture"] = capture
    carrier["pre_root_return_register_capture"] = registers
    carrier_sha256 = _return_carrier_sha256(carrier)

    with pytest.raises(PreRootPathError, match="history route state differs"):
        bind_pre_root_return_words(
            binding,
            registry,
            capture,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=carrier_sha256,
            require_complete_registry_coverage=False,
        )


def test_return_history_ignores_dynamic_state_on_unrelated_edges() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    mutated = copy.deepcopy(history)
    rows = mutated["normalized_rows"]
    assert isinstance(rows, list) and isinstance(rows[0], dict)
    unrelated = copy.deepcopy(rows[4])
    unrelated["ordinal"] = len(rows)
    unrelated["after"]["virtual_address"] += 0x10
    unrelated["rsp_relation"] = {
        "kind": "observed_register_restore",
        "source_register": "r13",
    }
    unrelated["ssp_relation"] = {"kind": "activated"}
    rows.append(unrelated)
    mutated["row_count"] = len(rows)
    mutated["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()

    occurrences = pre_root_path._snapshot_return_history_routes(
        mutated,
        expected_digest=mutated["normalized_sequence_sha256"],
        expected_row_count=len(rows),
        return_registry=registry,
        deadline_monotonic=None,
    )

    assert occurrences
    assert len(rows) - 1 not in occurrences


def test_dynamic_return_binding_matches_transform_terminals_after_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dynamic_return = (
        0x4010F0,
        b"\x48\x29\xc4"          # sub rsp, rax
        b"\xbb\x02\x00\x00\x00"  # mov ebx, 2
        b"\xf3\x48\x0f\xae\xeb"  # incsspq rbx
        b"\x50"                  # push rax: fixed post-transform RSP suffix
        b"\xc3",                 # ret
    )
    target = CODE[5]
    held_elf = _make_elf((dynamic_return, target))
    held_sha256 = hashlib.sha256(held_elf).hexdigest()
    monkeypatch.setitem(globals(), "ELF", held_elf)
    monkeypatch.setitem(globals(), "ELF_SHA", held_sha256)
    monkeypatch.setitem(globals(), "SPANS", (
        ExactSpan(target[0], target[0] + len(target[1])),
        ExactSpan(
            dynamic_return[0],
            dynamic_return[0] + len(dynamic_return[1]),
        ),
    ))
    monkeypatch.setitem(globals(), "OBJDUMP", """
  401050: f4                            hlt
  4010f0: 48 29 c4                      sub    rsp,rax
  4010f3: bb 02 00 00 00                mov    ebx,0x2
  4010f8: f3 48 0f ae eb                incsspq rbx
  4010fd: 50                            push   rax
  4010fe: c3                            ret
""")
    rows = [
        _row(0, dynamic_return, target[0], rsp_delta=-5, ssp_delta=24),
        _row(1, target, target[0], stop_class="root", trap_code=4),
    ]
    history = _capture()
    history.update({
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "row_count": len(rows),
        "syscall_stop_count": 0,
    })
    graph = compact_pre_root_history_capture(history)
    decoded = _decoded_result()
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (decoded,),
        held_object_bytes=(held_elf,),
    )
    transform_registry = build_pre_root_transform_capture_registry(
        graph,
        (decoded,),
        held_object_bytes=(held_elf,),
        path_binding=path_binding,
    )
    return_registry = build_pre_root_return_capture_registry(
        graph,
        (decoded,),
        held_object_bytes=(held_elf,),
        path_binding=path_binding,
        transform_registry=transform_registry,
    )
    route = return_registry.routes[0]
    assert route.pre_ret_rsp_delta is None
    assert route.pre_ret_ssp_delta is None
    assert route.post_transform_rsp_delta == -8
    assert route.post_transform_ssp_delta == 0

    transform_capture = _synthetic_transform_input_capture(transform_registry)
    transform_observations = transform_capture["normalized_observations"]
    assert isinstance(transform_observations, list)
    assert isinstance(transform_observations[0], dict)
    transform_inputs = transform_observations[0]["inputs"]
    assert isinstance(transform_inputs, list)
    assert len(transform_inputs) == 2
    assert isinstance(transform_inputs[1], dict)
    transform_inputs[1]["pre_rsp"] = 0xFFB
    transform_inputs[1]["post_rsp"] = 0xFFB
    transform_observations[0]["ordinal"] = 0
    transform_capture["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]
    transform_capture["history_row_count"] = history["row_count"]
    transform_capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(
            transform_observations,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    (
        capture,
        registers,
        decoder_seal,
        decoder_seal_sha256,
        carrier,
        _carrier_sha256,
    ) = _synthetic_return_word_capture(path_binding, return_registry, history)
    observations = capture["normalized_observations"]
    register_rows = registers["history_register_rows"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    assert isinstance(register_rows, list) and isinstance(register_rows[0], dict)
    observation = observations[0]
    register_row = register_rows[0]
    observation.update({
        "before_rsp": 0x1000,
        "pre_ret_rsp": 0xFF3,
        "ordinary_address": 0xFF3,
        "post_rsp": 0xFFB,
        "before_ssp": 0x2000,
        "pre_ret_ssp": 0x2010,
        "shadow_address": 0x2010,
        "post_ssp": 0x2018,
    })
    register_row.update({
        "before_rsp": 0x1000,
        "after_rsp": 0xFFB,
        "before_ssp": 0x2000,
        "after_ssp": 0x2018,
    })

    def rehash_return_carrier(
        return_capture: dict[str, object],
        register_capture: dict[str, object],
    ) -> None:
        return_capture["normalized_observations_sha256"] = hashlib.sha256(
            json.dumps(
                return_capture["normalized_observations"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest()
        register_capture["history_register_rows_sha256"] = hashlib.sha256(
            json.dumps(
                register_capture["history_register_rows"],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        ).hexdigest()
        return_capture["history_register_rows_sha256"] = register_capture[
            "history_register_rows_sha256"
        ]

    rehash_return_carrier(capture, registers)
    carrier["pre_root_transform_input_capture"] = transform_capture
    carrier_sha256 = _return_carrier_sha256(carrier)
    transform_binding = bind_pre_root_transform_inputs(
        path_binding,
        transform_registry,
        transform_capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )
    assert transform_binding.transform_route_occurrences == (
        (0, 0, 0xFFB, 0x2010, True),
    )
    bind_pre_root_return_words(
        path_binding,
        return_registry,
        capture,
        history_capture=history,
        history_register_capture=registers,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
        transform_input_binding=transform_binding,
    )

    for observation_fields, register_fields, message in (
        (
            ("before_rsp", "pre_ret_rsp", "post_rsp", "ordinary_address"),
            ("before_rsp", "after_rsp"),
            "dynamic pre-RET RSP differs",
        ),
        (
            ("before_ssp", "pre_ret_ssp", "post_ssp", "shadow_address"),
            ("before_ssp", "after_ssp"),
            "dynamic pre-RET SSP differs",
        ),
    ):
        forged_capture = copy.deepcopy(capture)
        forged_registers = copy.deepcopy(registers)
        forged_carrier = copy.deepcopy(carrier)
        forged_observations = forged_capture["normalized_observations"]
        forged_register_rows = forged_registers["history_register_rows"]
        assert isinstance(forged_observations, list)
        assert isinstance(forged_observations[0], dict)
        assert isinstance(forged_register_rows, list)
        assert isinstance(forged_register_rows[0], dict)
        for field in observation_fields:
            forged_observations[0][field] += 0x80
        for field in register_fields:
            forged_register_rows[0][field] += 0x80
        rehash_return_carrier(forged_capture, forged_registers)
        forged_carrier["pre_root_return_word_capture"] = forged_capture
        forged_carrier["pre_root_return_register_capture"] = forged_registers
        forged_carrier_sha256 = _return_carrier_sha256(forged_carrier)
        forged_transform_binding = bind_pre_root_transform_inputs(
            path_binding,
            transform_registry,
            transform_capture,
            history_capture=history,
            evidence_carrier=forged_carrier,
            evidence_carrier_sha256=forged_carrier_sha256,
        )
        with pytest.raises(PreRootPathError, match=message):
            bind_pre_root_return_words(
                path_binding,
                return_registry,
                forged_capture,
                history_capture=history,
                history_register_capture=forged_registers,
                decoder_seal_evidence=decoder_seal,
                decoder_seal_sha256=decoder_seal_sha256,
                decoder_policy_sha256="d" * 64,
                evidence_carrier=forged_carrier,
                evidence_carrier_sha256=forged_carrier_sha256,
                transform_input_binding=forged_transform_binding,
            )


def test_return_word_binding_rejects_word_forgery_and_missing_occurrence() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    forged, registers, decoder_seal, decoder_seal_sha256, carrier, _carrier_sha = (
        _synthetic_return_word_capture(binding, registry, history)
    )
    observations = forged["normalized_observations"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    observations[0]["ordinary_word"] += 1
    forged["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    with pytest.raises(PreRootPathError, match="ordinary return word"):
        bind_pre_root_return_words(
            binding,
            registry,
            forged,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=_return_carrier_sha256(carrier),
        )

    (
        coordinated, coordinated_registers, _, _, coordinated_carrier,
        _coordinated_carrier_sha,
    ) = _synthetic_return_word_capture(binding, registry, history)
    coordinated_rows = coordinated["normalized_observations"]
    carrier_rows = coordinated_registers["history_register_rows"]
    assert (
        isinstance(coordinated_rows, list)
        and isinstance(coordinated_rows[0], dict)
        and isinstance(carrier_rows, list)
        and isinstance(carrier_rows[0], dict)
    )
    coordinated_rows[0]["post_rip"] += 1
    coordinated_rows[0]["ordinary_word"] += 1
    coordinated_rows[0]["shadow_word"] += 1
    carrier_rows[0]["after_rip"] += 1
    coordinated["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(
            coordinated_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    coordinated_registers["history_register_rows_sha256"] = hashlib.sha256(
        json.dumps(
            carrier_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    coordinated["history_register_rows_sha256"] = coordinated_registers[
        "history_register_rows_sha256"
    ]
    with pytest.raises(PreRootPathError, match="runtime history differs"):
        bind_pre_root_return_words(
            binding,
            registry,
            coordinated,
            history_capture=history,
            history_register_capture=coordinated_registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=coordinated_carrier,
            evidence_carrier_sha256=_return_carrier_sha256(
                coordinated_carrier
            ),
        )

    missing, missing_registers, _, _, missing_carrier, _missing_carrier_sha = (
        _synthetic_return_word_capture(binding, registry, history)
    )
    missing["normalized_observations"] = []
    missing["normalized_observations_sha256"] = hashlib.sha256(b"[]").hexdigest()
    missing["ordinary_return_word_count"] = 0
    missing["route_occurrence_count"] = 0
    missing["available_shadow_word_count"] = 0
    missing["available_shadow_words_observed"] = False
    with pytest.raises(PreRootPathError, match="observation table is empty"):
        bind_pre_root_return_words(
            binding,
            registry,
            missing,
            history_capture=history,
            history_register_capture=missing_registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=missing_carrier,
            evidence_carrier_sha256=_return_carrier_sha256(missing_carrier),
        )

    with pytest.raises(TypeError, match="builder-minted"):
        PreRootReturnWordBinding(
            object(),
            site_graph_sha256="0" * 64,
            path_binding_sha256="0" * 64,
            return_registry_sha256="0" * 64,
            transform_input_binding_sha256=None,
            evidence_carrier_sha256="0" * 64,
            decoder_policy_sha256="0" * 64,
            decoder_seal_sha256="0" * 64,
            runtime_object_seal_sha256="0" * 64,
            load_biases_sha256="0" * 64,
            normalized_observations_sha256="0" * 64,
            history_normalized_sequence_sha256="0" * 64,
            history_raw_transcript_sha256="0" * 64,
            history_register_rows_sha256="0" * 64,
            history_row_count=1,
            return_path_ids=(),
            shadow_evaluated_path_ids=(),
            shadow_unavailable_path_ids=(),
            route_occurrence_count=1,
            ordinary_return_word_count=1,
            available_shadow_word_count=1,
            unavailable_shadow_occurrence_count=0,
        )


def test_return_word_binding_rejects_forgery_outside_pinned_carrier() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    capture, registers, decoder_seal, decoder_sha, carrier, carrier_sha = (
        _synthetic_return_word_capture(binding, registry, history)
    )
    observations = capture["normalized_observations"]
    register_rows = registers["history_register_rows"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    assert isinstance(register_rows, list) and isinstance(register_rows[0], dict)
    observations[0]["before_rsp"] += 0x80
    observations[0]["pre_ret_rsp"] += 0x80
    observations[0]["ordinary_address"] += 0x80
    observations[0]["post_rsp"] += 0x80
    register_rows[0]["before_rsp"] += 0x80
    register_rows[0]["after_rsp"] += 0x80
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    registers["history_register_rows_sha256"] = hashlib.sha256(
        json.dumps(register_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    capture["history_register_rows_sha256"] = registers[
        "history_register_rows_sha256"
    ]

    with pytest.raises(PreRootPathError, match="carrier digest differs"):
        bind_pre_root_return_words(
            binding,
            registry,
            capture,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_sha,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=carrier_sha,
        )


def test_return_word_binding_rejects_unmatched_ret_history_state() -> None:
    history = _capture()
    graph = compact_pre_root_history_capture(history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    capture, registers, decoder_seal, decoder_seal_sha256, carrier, _carrier_sha = (
        _synthetic_return_word_capture(binding, registry, history)
    )
    rows = history["normalized_rows"]
    assert isinstance(rows, list)
    ret_ordinal = binding.transition_path_ids.index(registry.routes[0].path_id)
    relation = rows[ret_ordinal]["rsp_relation"]
    assert isinstance(relation, dict) and isinstance(relation["delta"], int)
    relation["delta"] += 8
    history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    capture["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]
    registers["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]

    with pytest.raises(PreRootPathError, match="route state differs"):
        bind_pre_root_return_words(
            binding,
            registry,
            capture,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=_return_carrier_sha256(carrier),
        )


def test_return_word_binding_joins_expanded_history_without_compact_ordinals() -> None:
    base_history = _capture()
    graph = compact_pre_root_history_capture(base_history)
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_return_capture_registry(
        graph,
        (_decoded_result(),),
        (_rule(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )
    history = copy.deepcopy(base_history)
    rows = history["normalized_rows"]
    assert isinstance(rows, list)
    rows.insert(5, copy.deepcopy(rows[4]))
    for ordinal, row in enumerate(rows):
        row["ordinal"] = ordinal
    history["row_count"] = len(rows)
    history["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    capture, registers, decoder_seal, decoder_seal_sha256, carrier, _carrier_sha = (
        _synthetic_return_word_capture(binding, registry, base_history)
    )
    carrier["pre_root_history_capture"] = history
    observations = capture["normalized_observations"]
    assert isinstance(observations, list) and isinstance(observations[0], dict)
    duplicate = copy.deepcopy(observations[0])
    duplicate["ordinal"] = 5
    observations.append(duplicate)
    register_rows = registers["history_register_rows"]
    assert isinstance(register_rows, list)
    duplicate_registers = copy.deepcopy(register_rows[0])
    duplicate_registers["ordinal"] = 5
    register_rows.append(duplicate_registers)
    capture["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]
    capture["history_row_count"] = len(rows)
    capture["route_occurrence_count"] = 2
    capture["ordinary_return_word_count"] = 2
    capture["available_shadow_word_count"] = 2
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    registers["history_normalized_sequence_sha256"] = history[
        "normalized_sequence_sha256"
    ]
    registers["history_row_count"] = len(rows)
    registers["history_register_rows_sha256"] = hashlib.sha256(
        json.dumps(
            register_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    capture["history_register_rows_sha256"] = registers[
        "history_register_rows_sha256"
    ]

    result = bind_pre_root_return_words(
        binding,
        registry,
        capture,
        history_capture=history,
        history_register_capture=registers,
        decoder_seal_evidence=decoder_seal,
        decoder_seal_sha256=decoder_seal_sha256,
        decoder_policy_sha256="d" * 64,
        evidence_carrier=carrier,
        evidence_carrier_sha256=_return_carrier_sha256(carrier),
    )

    assert len(binding.transition_path_ids) == 6
    assert result.history_row_count == 7
    assert result.route_occurrence_count == 2

    observations.pop()
    register_rows.pop()
    capture["route_occurrence_count"] = 1
    capture["ordinary_return_word_count"] = 1
    capture["available_shadow_word_count"] = 1
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    registers["history_register_rows_sha256"] = hashlib.sha256(
        json.dumps(
            register_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    capture["history_register_rows_sha256"] = registers[
        "history_register_rows_sha256"
    ]
    with pytest.raises(PreRootPathError, match="occurrence coverage is stale"):
        bind_pre_root_return_words(
            binding,
            registry,
            capture,
            history_capture=history,
            history_register_capture=registers,
            decoder_seal_evidence=decoder_seal,
            decoder_seal_sha256=decoder_seal_sha256,
            decoder_policy_sha256="d" * 64,
            evidence_carrier=carrier,
            evidence_carrier_sha256=_return_carrier_sha256(carrier),
        )


def test_transform_registry_selects_instruction_local_effect_sites() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )

    assert isinstance(registry, PreRootTransformCaptureRegistry)
    assert len(registry.effects) == 4
    assert len(registry.routes) == 4
    assert [effect.location.virtual_address for effect in registry.effects] == [
        0x401073,
        0x401095,
        0x4010B0,
        0x4010D2,
    ]
    assert registry.effects[0].rsp_transform.canonical_payload() == {
        "displacement": 0,
        "kind": "rsp_sub",
        "source_register": "rax",
    }
    assert registry.effects[1].ssp_transform.canonical_payload() == {
        "kind": "increment_register",
        "register": "rbx",
    }
    assert registry.effects[2].rsp_transform.canonical_payload() == {
        "displacement": -88,
        "kind": "memory_load",
        "source_register": "rbp",
    }
    assert registry.effects[3].ssp_transform.canonical_payload() == {
        "kind": "read_register",
        "register": "rax",
    }
    assert [route.effect_ids for route in registry.routes] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]
    assert registry.exact_effect_sites_bound is True
    assert registry.effect_bearing_routes_bound is True
    assert registry.selective_instruction_step_planned is True
    assert registry.runtime_transform_inputs_observed is False
    assert registry.live_collector_provenance_bound is False
    assert registry.gap_free_history is False
    assert registry.verifier_authority is False
    assert registry.rollout_authority is False
    assert registry.non_authoritative is True
    assert registry.digest() == registry.registry_sha256


def test_transform_registry_reuses_only_the_exact_matching_path_binding() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    rebuilt = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    reused = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
        path_binding=binding,
    )

    assert reused.canonical_bytes() == rebuilt.canonical_bytes()
    assert reused.registry_sha256 == rebuilt.registry_sha256

    with pytest.raises(TypeError, match="wrong exact type"):
        build_pre_root_transform_capture_registry(
            graph,
            (_decoded_result(),),
            held_object_bytes=(ELF,),
            path_binding=object(),  # type: ignore[arg-type]
        )

    foreign_binding = _binding()
    with pytest.raises(PreRootPathError, match="binding graph differs"):
        build_pre_root_transform_capture_registry(
            graph,
            (_decoded_result(),),
            held_object_bytes=(ELF,),
            path_binding=foreign_binding,
        )


def test_transform_registry_rejects_forgery_absence_and_expired_deadline() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    object.__setattr__(registry.effects[0], "raw_bytes", b"\x90")
    with pytest.raises(ValueError, match="disagrees with exact instruction bytes"):
        registry.canonical_payload()

    with pytest.raises(PreRootPathError, match="no typed transform routes"):
        build_pre_root_transform_capture_registry(
            compact_pre_root_history_capture(_capture()),
            (_decoded_result(),),
            held_object_bytes=(ELF,),
        )
    with pytest.raises(PreRootPathError, match="deadline expired"):
        build_pre_root_transform_capture_registry(
            graph,
            (_decoded_result(),),
            held_object_bytes=(ELF,),
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(TypeError, match="builder-minted"):
        PreRootTransformCaptureRegistry(
            object(),
            site_graph_sha256="0" * 64,
            path_binding_sha256="0" * 64,
            object_identities=(),
            decoded_object_result_sha256s=(),
            effects=(),
            routes=(),
        )


def _synthetic_transform_input_capture(
    registry: PreRootTransformCaptureRegistry,
) -> dict[str, object]:
    observations = []
    effect_kind_counts: dict[str, int] = {}
    transform_kind_counts: dict[str, int] = {}
    for route_id, route in enumerate(registry.routes):
        inputs = []
        for input_index, effect_id in enumerate(route.effect_ids):
            effect = registry.effects[effect_id]
            effect_kind_counts[effect.effect_kind] = (
                effect_kind_counts.get(effect.effect_kind, 0) + 1
            )
            transform = effect.rsp_transform or effect.ssp_transform
            assert transform is not None
            kind = transform.canonical_payload()["kind"]
            assert isinstance(kind, str)
            transform_kind_counts[kind] = transform_kind_counts.get(kind, 0) + 1
            pre_rsp = 0x1000
            pre_ssp = 0x2000
            pre_register = 2
            post_rsp = pre_rsp
            post_ssp = pre_ssp
            post_register = pre_register
            memory_address = 0
            memory_value = 0
            memory_available = False
            if type(transform) is ExactRspTransform:
                pre_register = pre_rsp
                post_rsp = transform.apply(pre_rsp)
                post_register = post_rsp
            elif type(transform) is ExactRegisterRspTransform:
                pre_register = 0x3000
                post_register = pre_register
                post_rsp = transform.apply(pre_register)
            elif type(transform) is ExactDynamicRspTransform:
                pre_register = 5 if transform.kind == "rsp_sub" else 0x3000
                post_register = pre_register
                registers = {transform.source_register: pre_register}
                if transform.kind == "memory_load":
                    memory_address = transform.source_address(registers) or 0
                    memory_value = 0x4000
                    memory_available = True
                post_rsp = transform.apply(
                    pre_rsp,
                    registers,
                    memory_value=(memory_value if memory_available else None),
                )
            elif type(transform) is ExactSspTransform:
                post_ssp = transform.apply(pre_ssp, pre_register)
                if transform.kind == "read_register":
                    post_register = pre_ssp
            else:  # pragma: no cover - registry validation forbids it
                raise AssertionError("unsupported synthetic transform")
            inputs.append({
                "effect_id": effect_id,
                "effect_kind": effect.effect_kind,
                "input_index": input_index,
                "memory_address": memory_address,
                "memory_available": memory_available,
                "memory_value": memory_value,
                "post_register_value": post_register,
                "post_rsp": post_rsp,
                "post_ssp": post_ssp,
                "post_ssp_available": True,
                "pre_register_value": pre_register,
                "pre_rsp": pre_rsp,
                "pre_ssp": pre_ssp,
                "pre_ssp_available": True,
            })
        observations.append({
            "inputs": inputs,
            "ordinal": (route_id + 1) * 10,
            "route_id": route_id,
        })
    observations_sha256 = hashlib.sha256(
        json.dumps(
            observations, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    return {
        "backend": "linux-ptrace-instruction-local-transform-input-x86_64-v1",
        "confinement_complete": False,
        "effect_site_count": len(registry.effects),
        "evaluated_effect_kind_counts": dict(sorted(effect_kind_counts.items())),
        "evaluated_effect_site_count": len(registry.effects),
        "gap_free_history": False,
        "history_normalized_sequence_sha256": "e" * 64,
        "history_row_count": 50,
        "input_count": sum(len(row["inputs"]) for row in observations),
        "kind_counts": dict(sorted(transform_kind_counts.items())),
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "normalized_observations": observations,
        "normalized_observations_sha256": observations_sha256,
        "path_binding_sha256": registry.path_binding_sha256,
        "registry_sha256": registry.registry_sha256,
        "rollout_authority": False,
        "route_occurrence_count": len(observations),
        "runtime_transform_inputs_observed": True,
        "schema": "forward-edge-pre-root-transform-input-capture-v1",
        "site_graph_sha256": registry.site_graph_sha256,
        "transform_aware_rsp_history_bound": False,
        "transform_input_paths_evaluated": True,
        "unavailable_ssp_effect_occurrence_count": 0,
        "unavailable_ssp_effect_site_count": 0,
        "verifier_authority": False,
    }


def _synthetic_transform_input_history(
    registry: PreRootTransformCaptureRegistry,
    capture: dict[str, object],
    path_binding: PreRootPathBinding,
) -> dict[str, object]:
    def relation(value: tuple[object, ...]) -> dict[str, object]:
        if value[0] == "f":
            return {"delta": value[1], "kind": "observed_fixed"}
        if value[0] in {"a", "u", "x"}:
            return {
                "kind": {"a": "activated", "u": "unavailable", "x": "unresolved"}[
                    value[0]
                ]
            }
        if value[0] == "r13":
            return {"kind": "observed_register_restore", "source_register": "r13"}
        if value[0] == "r13&":
            return {
                "alignment": value[1],
                "kind": "observed_register_align_down",
                "post_add": value[2],
                "source_register": "r13",
            }
        raise AssertionError("unsupported synthetic history relation")

    rows: list[dict[str, object]] = [
        {"ordinal": ordinal} for ordinal in range(50)
    ]
    observations = capture["normalized_observations"]
    assert isinstance(observations, list)
    for observation in observations:
        assert isinstance(observation, dict)
        ordinal = observation["ordinal"]
        route_id = observation["route_id"]
        assert isinstance(ordinal, int) and isinstance(route_id, int)
        route = registry.routes[route_id]
        path = next(
            item
            for item in path_binding.paths
            if item.source_site_id == route.source_site_id
            and item.target_site_id == route.target_site_id
            and item.path_sha256 == route.path_sha256
        )
        rows[ordinal] = {
            "after": {
                "object_index": route.target_location.object_index,
                "virtual_address": route.target_location.virtual_address,
            },
            "before": {
                "file_offset": route.source_file_offset,
                "object_index": route.source_location.object_index,
                "virtual_address": route.source_location.virtual_address,
            },
            "ordinal": ordinal,
            "r13_changed": path.r13_changed,
            "repeat_count": 1,
            "rsp_relation": relation(path.rsp_relation),
            "ssp_relation": relation(path.ssp_relation),
            "stop_class": route.stop_class,
            "trap_code": route.trap_code,
        }
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    capture["history_normalized_sequence_sha256"] = digest
    return {
        "normalized_rows": rows,
        "normalized_sequence_sha256": digest,
        "row_count": len(rows),
    }


def _transform_carrier(
    capture: dict[str, object],
    history: dict[str, object],
) -> tuple[dict[str, object], str]:
    carrier = {
        "pre_root_history_capture": history,
        "pre_root_transform_input_capture": capture,
    }
    return carrier, hashlib.sha256(
        json.dumps(carrier, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def test_transform_input_binding_closes_exact_synthetic_effect_paths() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    carrier, carrier_sha256 = _transform_carrier(capture, history)

    binding = bind_pre_root_transform_inputs(
        path_binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )
    coverage_binding = bind_pre_root_transform_inputs(
        path_binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
        require_complete_registry_coverage=False,
    )

    assert isinstance(binding, PreRootTransformInputBinding)
    assert binding.rsp_transform_path_ids == (0, 2)
    assert binding.ssp_transform_path_ids == (1, 3)
    assert binding.ssp_evaluated_path_ids == (1, 3)
    assert binding.ssp_unavailable_path_ids == ()
    assert binding.rsp_transform_occurrence_count == 2
    assert binding.ssp_transform_occurrence_count == 2
    assert binding.transform_aware_rsp_history_bound is True
    assert binding.transform_aware_ssp_history_bound is True
    assert binding.evidence_carrier_sha256 == carrier_sha256
    assert len(binding.ordered_transform_inputs()) == binding.transform_input_count
    assert binding.ordered_transform_inputs()[0].ordinal == 10
    assert binding.transform_input_rows_sha256 == hashlib.sha256(
        json.dumps(
            [row.canonical_payload() for row in binding.ordered_transform_inputs()],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    assert binding.transform_input_paths_evaluated is True
    assert binding.gap_free_history is False
    assert binding.verifier_authority is False
    assert binding.rollout_authority is False
    assert binding.digest() == binding.binding_sha256
    assert binding.canonical_payload()["schema"] == (
        "forward-edge-pre-root-transform-input-binding-v2"
    )
    assert "registry_coverage_complete" not in binding.canonical_payload()["flags"]
    assert coverage_binding.registry_coverage_complete is False
    assert coverage_binding.canonical_payload()["schema"] == (
        "forward-edge-pre-root-transform-input-binding-v3"
    )
    assert coverage_binding.canonical_payload()["flags"][
        "registry_coverage_complete"
    ] is False


def test_transform_input_binding_rejects_cross_carrier_and_row_mutation() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    carrier, carrier_sha256 = _transform_carrier(capture, history)

    with pytest.raises(ValueError, match="external carrier digest"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=carrier,
            evidence_carrier_sha256="",
        )
    forged_carrier = copy.deepcopy(carrier)
    forged_carrier["unrelated_same_run_claim"] = True
    with pytest.raises(PreRootPathError, match="carrier differs"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=forged_carrier,
            evidence_carrier_sha256=carrier_sha256,
        )

    binding = bind_pre_root_transform_inputs(
        path_binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )
    exported_row = binding.ordered_transform_inputs()[0]
    object.__setattr__(exported_row, "post_rsp", exported_row.post_rsp + 1)
    assert binding.ordered_transform_inputs()[0].post_rsp != exported_row.post_rsp
    row = binding._transform_input_rows[0]
    object.__setattr__(row, "post_rsp", row.post_rsp + 1)
    with pytest.raises(PreRootPathError, match="input rows are stale"):
        binding.ordered_transform_inputs()


def _omit_first_transform_observation(
    capture: dict[str, object],
    registry: PreRootTransformCaptureRegistry,
) -> dict[str, object]:
    observations = capture["normalized_observations"]
    assert isinstance(observations, list)
    omitted = observations.pop(0)
    assert isinstance(omitted, dict)
    inputs = [item for row in observations for item in row["inputs"]]
    effect_ids = {item["effect_id"] for item in inputs}
    effect_kind_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    for item in inputs:
        effect_kind = item["effect_kind"]
        effect_kind_counts[effect_kind] = effect_kind_counts.get(effect_kind, 0) + 1
        effect = registry.effects[item["effect_id"]]
        transform = effect.rsp_transform or effect.ssp_transform
        assert transform is not None
        kind = transform.canonical_payload()["kind"]
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    capture.update({
        "evaluated_effect_kind_counts": dict(sorted(effect_kind_counts.items())),
        "evaluated_effect_site_count": len(effect_ids),
        "input_count": len(inputs),
        "kind_counts": dict(sorted(kind_counts.items())),
        "normalized_observations_sha256": hashlib.sha256(
            json.dumps(observations, sort_keys=True, separators=(",", ":")).encode(
                "ascii"
            )
        ).hexdigest(),
        "route_occurrence_count": len(observations),
    })
    return omitted


def test_partial_transform_binding_rejects_omitted_carrier_occurrence() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    _omit_first_transform_observation(capture, registry)
    carrier, carrier_sha256 = _transform_carrier(capture, history)

    with pytest.raises(PreRootPathError, match="occurrence coverage differs"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=carrier,
            evidence_carrier_sha256=carrier_sha256,
            require_complete_registry_coverage=False,
        )


def test_partial_transform_binding_rejects_unrecognized_transform_route() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    omitted = _omit_first_transform_observation(capture, registry)
    ordinal = omitted["ordinal"]
    assert isinstance(ordinal, int)
    history_rows = history["normalized_rows"]
    assert isinstance(history_rows, list)
    history_rows[ordinal]["repeat_count"] = 2
    history_sha256 = hashlib.sha256(
        json.dumps(history_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    history["normalized_sequence_sha256"] = history_sha256
    capture["history_normalized_sequence_sha256"] = history_sha256
    carrier, carrier_sha256 = _transform_carrier(capture, history)

    with pytest.raises(PreRootPathError, match="route is unrecognized"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=carrier,
            evidence_carrier_sha256=carrier_sha256,
            require_complete_registry_coverage=False,
        )


def test_transform_input_binding_does_not_snapshot_full_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    carrier, carrier_sha256 = _transform_carrier(capture, history)
    canonical_bytes = pre_root_path._canonical_bytes

    def reject_full_history_snapshot(value: object, label: str) -> bytes:
        if label == "transform input history":
            raise AssertionError("large history must be hashed incrementally")
        return canonical_bytes(value, label)

    monkeypatch.setattr(
        pre_root_path,
        "_canonical_bytes",
        reject_full_history_snapshot,
    )

    binding = bind_pre_root_transform_inputs(
        path_binding,
        registry,
        capture,
        history_capture=history,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha256,
    )

    assert binding.transform_aware_rsp_history_bound is True


def test_transform_input_binding_rejects_missing_rsp_and_forgery() -> None:
    graph = compact_pre_root_history_capture(_dynamic_transform_capture())
    path_binding = bind_pre_root_next_taken_paths(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    registry = build_pre_root_transform_capture_registry(
        graph,
        (_decoded_result(),),
        held_object_bytes=(ELF,),
    )
    capture = _synthetic_transform_input_capture(registry)
    history = _synthetic_transform_input_history(registry, capture, path_binding)
    carrier, carrier_sha256 = _transform_carrier(capture, history)
    rows = capture["normalized_observations"]
    assert isinstance(rows, list)
    first = rows[0]
    assert isinstance(first, dict)
    first["inputs"] = []
    capture["input_count"] = 3
    capture["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    carrier, carrier_sha256 = _transform_carrier(capture, history)
    with pytest.raises(PreRootPathError, match="omitted one RSP"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            capture,
            history_capture=history,
            evidence_carrier=carrier,
            evidence_carrier_sha256=carrier_sha256,
        )

    forged_values = _synthetic_transform_input_capture(registry)
    forged_history = _synthetic_transform_input_history(
        registry, forged_values, path_binding
    )
    forged_rows = forged_values["normalized_observations"]
    assert isinstance(forged_rows, list)
    forged_first = forged_rows[0]
    assert isinstance(forged_first, dict)
    forged_inputs = forged_first["inputs"]
    assert isinstance(forged_inputs, list)
    forged_inputs[0]["post_rsp"] += 1
    forged_values["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(
            forged_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    forged_carrier, forged_carrier_sha256 = _transform_carrier(
        forged_values, forged_history
    )
    with pytest.raises(PreRootPathError, match="RSP result differs"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            forged_values,
            history_capture=forged_history,
            evidence_carrier=forged_carrier,
            evidence_carrier_sha256=forged_carrier_sha256,
        )

    reassigned = _synthetic_transform_input_capture(registry)
    reassigned_history = _synthetic_transform_input_history(
        registry, reassigned, path_binding
    )
    reassigned_rows = reassigned["normalized_observations"]
    assert isinstance(reassigned_rows, list)
    reassigned_first = reassigned_rows[0]
    assert isinstance(reassigned_first, dict)
    reassigned_first["ordinal"] = 9
    reassigned["normalized_observations_sha256"] = hashlib.sha256(
        json.dumps(
            reassigned_rows, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    reassigned_carrier, reassigned_carrier_sha256 = _transform_carrier(
        reassigned, reassigned_history
    )
    with pytest.raises(PreRootPathError, match="occurrence coverage differs"):
        bind_pre_root_transform_inputs(
            path_binding,
            registry,
            reassigned,
            history_capture=reassigned_history,
            evidence_carrier=reassigned_carrier,
            evidence_carrier_sha256=reassigned_carrier_sha256,
        )

    with pytest.raises(TypeError, match="builder-minted"):
        PreRootTransformInputBinding(
            object(),
            site_graph_sha256="0" * 64,
            path_binding_sha256="0" * 64,
            transform_registry_sha256="0" * 64,
            evidence_carrier_sha256="0" * 64,
            normalized_observations_sha256="0" * 64,
            transform_input_rows=(),
            history_normalized_sequence_sha256="0" * 64,
            history_row_count=1,
            transform_route_occurrences=(),
            rsp_transform_path_ids=(),
            ssp_transform_path_ids=(),
            ssp_evaluated_path_ids=(),
            ssp_unavailable_path_ids=(),
            rsp_transform_occurrence_count=0,
            ssp_transform_occurrence_count=0,
            transform_route_occurrence_count=0,
            transform_input_count=0,
            evaluated_effect_site_count=0,
            unavailable_ssp_effect_occurrence_count=0,
        )
