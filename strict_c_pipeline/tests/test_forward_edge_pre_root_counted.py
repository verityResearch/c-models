"""Focused counted-loop boundary capture and pure replay tests."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from src.verification import forward_edge_pre_root_path as path_module
from src.verification.forward_edge_pre_root_counted import (
    bind_pre_root_counted_evolution,
    build_pre_root_counted_capture_registry,
    validate_pre_root_counted_evolution_capture,
)
from src.verification.forward_edge_pre_root_history import (
    compact_pre_root_history_capture,
)
from src.verification.forward_edge_pre_root_path import (
    PreRootDecodedPath,
    PreRootPathBinding,
    PreRootPathError,
)


APP = "/sbx/app"
SOURCE = 0x400100
FILE_OFFSET = 0x100
LOOP = bytes.fromhex("4088384883c002408878ff4c39c075f0")
REGISTERS = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def _fixture():
    held = bytearray(0x200)
    held[FILE_OFFSET:FILE_OFFSET + len(LOOP)] = LOOP
    held[FILE_OFFSET + len(LOOP)] = 0xF4
    held_bytes = bytes(held)
    held_sha = hashlib.sha256(held_bytes).hexdigest()
    rows = [
        {
            "after": {
                "object_index": 0,
                "object_path": APP,
                "object_sha256": held_sha,
                "virtual_address": SOURCE + len(LOOP),
            },
            "before": {
                "file_offset": FILE_OFFSET,
                "object_index": 0,
                "object_path": APP,
                "object_sha256": held_sha,
                "virtual_address": SOURCE,
            },
            "held_window_hex": LOOP.hex(),
            "held_window_sha256": hashlib.sha256(LOOP).hexdigest(),
            "ordinal": 0,
            "r13_changed": False,
            "repeat_count": 2,
            "rsp_relation": {"delta": 0, "kind": "observed_fixed"},
            "ssp_relation": {"delta": 0, "kind": "observed_fixed"},
            "stop_class": "counted_loop",
            "trap_code": 4,
        },
        {
            "after": {
                "object_index": 0,
                "object_path": APP,
                "object_sha256": held_sha,
                "virtual_address": SOURCE + len(LOOP),
            },
            "before": {
                "file_offset": FILE_OFFSET + len(LOOP),
                "object_index": 0,
                "object_path": APP,
                "object_sha256": held_sha,
                "virtual_address": SOURCE + len(LOOP),
            },
            "held_window_hex": "f4",
            "held_window_sha256": hashlib.sha256(b"\xf4").hexdigest(),
            "ordinal": 1,
            "r13_changed": False,
            "repeat_count": 1,
            "rsp_relation": {"delta": 0, "kind": "observed_fixed"},
            "ssp_relation": {"delta": 0, "kind": "observed_fixed"},
            "stop_class": "root",
            "trap_code": 4,
        },
    ]
    history = {
        "backend": "linux-ptrace-pre-root-singleblock-x86_64-v1",
        "block_start_sites_bound": True,
        "branch_transitions_decoded": False,
        "branch_transitions_observed": True,
        "confinement_complete": False,
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "counted_iteration_count": 2,
        "counted_loop_count": 1,
        "counted_loop_site_count": 1,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "normalized_rows": rows,
        "normalized_sequence_sha256": _digest(rows),
        "raw_transcript_sha256": "c" * 64,
        "register_restore_candidate_count": 0,
        "rollout_authority": False,
        "row_count": 2,
        "schema": "forward-edge-pre-root-history-capture-v1",
        "ssp_activation_count": 0,
        "ssp_history_observed": True,
        "syscall_stop_count": 0,
        "transform_aware_rsp_history_bound": False,
        "verifier_authority": False,
    }
    graph = compact_pre_root_history_capture(history)
    paths = (
        PreRootDecodedPath(
            0, 1, "counted_loop", 4, False, ("f", 0), ("f", 0),
            False, False, "counted_aggregate", 1, 3, None, None,
            ("counted_register_evolution",), "a" * 64,
        ),
        PreRootDecodedPath(
            1, 1, "root", 4, False, ("f", 0), ("f", 0),
            True, True, "root_breakpoint", 0, 0, 0, 0,
            ("root_hardware_breakpoint",), "b" * 64,
        ),
    )
    binding = PreRootPathBinding(
        path_module._TOKEN,
        site_graph_sha256=graph["site_graph_sha256"],
        decoded_object_result_sha256s=((0, "d" * 64),),
        indirect_site_rule_sha256s=(),
        paths=paths,
        transition_path_ids=(0, 1),
    )
    registry = build_pre_root_counted_capture_registry(
        graph, binding, held_object_bytes=(held_bytes,)
    )
    before = {name: 0x20 + index for index, name in enumerate(REGISTERS)}
    before.update({"rax": 0x100, "r8": 0x104, "r13": 0x1300, "rsp": 0x8000})
    before.update({"ssp": 0x9000, "ssp_available": True})
    after = dict(before)
    after["rax"] = 0x104
    counted_rows = [{
        "after": after,
        "before": before,
        "loop_kind": "byte_store_step2",
        "ordinal": 0,
        "repeat_count": 2,
    }]
    r13_chain = [0x1300, 0x1300, 0x1300]
    r13_capture = {
        "after_r13_values": r13_chain[1:],
        "initial_r13": r13_chain[0],
        "r13_chain_sha256": _digest(r13_chain),
    }
    counted_capture = {
        "backend": "linux-ptrace-pre-root-counted-boundaries-x86_64-v1",
        "confinement_complete": False,
        "counted_evolution_bound": False,
        "counted_iteration_count": 2,
        "counted_occurrence_count": 1,
        "counted_rows": counted_rows,
        "counted_rows_sha256": _digest(counted_rows),
        "exact_boundary_registers_bound": False,
        "gap_free_history": False,
        "history_normalized_sequence_sha256": history[
            "normalized_sequence_sha256"
        ],
        "history_raw_transcript_sha256": history["raw_transcript_sha256"],
        "history_row_count": 2,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "rollout_authority": False,
        "runtime_counted_values_observed": True,
        "schema": "forward-edge-pre-root-counted-evolution-capture-v1",
        "verifier_authority": False,
    }
    carrier = {
        "pre_root_counted_evolution_capture": counted_capture,
        "pre_root_history_capture": history,
        "pre_root_r13_evolution_capture": r13_capture,
    }
    return (
        history,
        binding,
        registry,
        counted_capture,
        r13_capture,
        carrier,
        _digest(carrier),
    )


def test_counted_binding_replays_exact_boundary_and_loop_algebra() -> None:
    history, binding, registry, capture, r13, carrier, carrier_sha = _fixture()

    validated = validate_pre_root_counted_evolution_capture(
        capture,
        history_capture=history,
        r13_capture=r13,
        evidence_carrier=carrier,
        evidence_carrier_sha256=None,
    )
    result = bind_pre_root_counted_evolution(
        binding,
        registry,
        capture,
        history_capture=history,
        r13_capture=r13,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha,
    )
    coverage_result = bind_pre_root_counted_evolution(
        binding,
        registry,
        capture,
        history_capture=history,
        r13_capture=r13,
        evidence_carrier=carrier,
        evidence_carrier_sha256=carrier_sha,
        require_complete_registry_coverage=False,
    )

    assert validated["iteration_count"] == 2
    assert result.counted_occurrence_count == 1
    assert result.counted_iteration_count == 2
    assert result.counted_evolution_bound is True
    assert result.exact_boundary_registers_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.non_authoritative is True
    assert result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-counted-evolution-binding-v1"
    )
    assert "registry_coverage_complete" not in result.canonical_payload()["flags"]
    assert coverage_result.registry_coverage_complete is False
    assert coverage_result.canonical_payload()["schema"] == (
        "forward-edge-pre-root-counted-evolution-binding-v2"
    )
    assert coverage_result.canonical_payload()["flags"][
        "registry_coverage_complete"
    ] is False


def test_counted_binding_rejects_endpoint_and_carrier_forgery() -> None:
    history, binding, registry, capture, r13, carrier, carrier_sha = _fixture()
    with pytest.raises(ValueError, match="external carrier digest"):
        bind_pre_root_counted_evolution(
            binding,
            registry,
            capture,
            history_capture=history,
            r13_capture=r13,
            evidence_carrier=carrier,
            evidence_carrier_sha256="",
        )

    forged_capture = copy.deepcopy(capture)
    forged_carrier = copy.deepcopy(carrier)
    forged_rows = forged_capture["counted_rows"]
    assert isinstance(forged_rows, list)
    forged_rows[0]["after"]["rax"] += 2
    forged_capture["counted_rows_sha256"] = _digest(forged_rows)
    forged_carrier["pre_root_counted_evolution_capture"] = forged_capture
    with pytest.raises(PreRootPathError, match="step2 algebra differs"):
        bind_pre_root_counted_evolution(
            binding,
            registry,
            forged_capture,
            history_capture=history,
            r13_capture=r13,
            evidence_carrier=forged_carrier,
            evidence_carrier_sha256=_digest(forged_carrier),
        )

    with pytest.raises(PreRootPathError, match="carrier differs"):
        bind_pre_root_counted_evolution(
            binding,
            registry,
            capture,
            history_capture=history,
            r13_capture=r13,
            evidence_carrier=carrier,
            evidence_carrier_sha256="f" * 64,
        )

    extra_capture = copy.deepcopy(capture)
    extra_carrier = copy.deepcopy(carrier)
    extra_rows = extra_capture["counted_rows"]
    assert isinstance(extra_rows, list)
    extra_rows.append(copy.deepcopy(extra_rows[0]))
    extra_capture["counted_rows_sha256"] = _digest(extra_rows)
    extra_capture["counted_occurrence_count"] = 2
    extra_capture["counted_iteration_count"] = 4
    extra_carrier["pre_root_counted_evolution_capture"] = extra_capture
    with pytest.raises(PreRootPathError, match="row coverage differs"):
        validate_pre_root_counted_evolution_capture(
            extra_capture,
            history_capture=history,
            r13_capture=r13,
            evidence_carrier=extra_carrier,
            evidence_carrier_sha256=_digest(extra_carrier),
        )


def test_counted_registry_rejects_held_loop_byte_drift() -> None:
    history, binding, _registry, _capture, _r13, _carrier, _sha = _fixture()
    graph = compact_pre_root_history_capture(history)
    changed = bytearray(0x200)
    changed[FILE_OFFSET:FILE_OFFSET + len(LOOP)] = LOOP
    changed[FILE_OFFSET] ^= 1

    with pytest.raises(PreRootPathError, match="held object identity differs"):
        build_pre_root_counted_capture_registry(
            graph, binding, held_object_bytes=(bytes(changed),)
        )
