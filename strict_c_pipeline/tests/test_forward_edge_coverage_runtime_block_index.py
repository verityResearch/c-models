"""Focused pure coverage-derived runtime block-index tests."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
import copy
import hashlib
import json
import time

import pytest

from src.verification import forward_edge_runtime_block_index as block_index
from src.verification.forward_edge_disassembly import ExactDecodedInstruction, ExactSpan
from src.verification.forward_edge_live_decoder import (
    ObjectRelativeLocation,
    RuntimeDecoderInstruction,
)
from src.verification.forward_edge_pre_root_indirect import (
    PreRootIndirectTargetBinding,
)
from src.verification.forward_edge_pre_root_path import (
    PreRootPathBinding,
    PreRootReturnWordBinding,
    PreRootTransformCaptureRegistry,
    PreRootTransformEffect,
)
from src.verification.forward_edge_rsp_transform import ExactRspTransform
from src.verification.forward_edge_runtime_block_index import (
    COVERAGE_BACKEND,
    COVERAGE_SCHEMA_VERSION,
    CoverageRuntimeDecoderBlockIndex,
    RuntimeBlockIndexError,
    build_coverage_runtime_decoder_block_index,
)
from src.verification.forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _shell(cls: type[object], **values: object) -> object:
    result = object.__new__(cls)
    for name, value in values.items():
        object.__setattr__(result, name, value)
    return result


def _inputs(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    location = ObjectRelativeLocation(0, 0x1000)
    tail_location = ObjectRelativeLocation(0, 0x1004)
    transform = ExactRspTransform.align_down(
        pre_add=0, alignment=16, post_add=0
    )
    first = ExactDecodedInstruction(
        0x1000,
        bytes.fromhex("4883e4f0"),
        "and",
        "rsp,0xfffffffffffffff0",
        0,
        "none",
        0x1004,
        None,
        "none",
        hashlib.sha256(bytes.fromhex("4883e4f0")).hexdigest(),
        transform,
    )
    tail = ExactDecodedInstruction(
        0x1004,
        bytes.fromhex("75fa"),
        "jne",
        "1000",
        0,
        "conditional",
        0x1006,
        0x1000,
        "candidate",
        hashlib.sha256(bytes.fromhex("75fa")).hexdigest(),
    )
    raw = first.raw_bytes + tail.raw_bytes
    object_sha256 = hashlib.sha256(raw).hexdigest()
    graph_sha256 = _digest("coverage-graph")
    graph = {
        "schema": "forward-edge-pre-root-history-coverage-graph-v2",
        "site_graph_sha256": graph_sha256,
        "objects": [[0, "/app", object_sha256]],
        "sites": [[0, 0, 0x1000, 0, "00", _digest("site-window")]],
        "transitions": [
            [0, 0, 1, "branch", 2, False, ["x"], ["x"]],
            [0, 0, 1, "root", 4, False, ["f", 0], ["f", 0]],
        ],
    }
    decoded_digest = hashlib.sha256(b"decoded").hexdigest()
    branch_path = SimpleNamespace(
        source_site_id=0,
        target_site_id=0,
        instruction_count=2,
        structure_decoded=True,
        path_sha256=_digest("path"),
    )
    root_path = SimpleNamespace(
        source_site_id=0,
        target_site_id=0,
        instruction_count=0,
        structure_decoded=True,
        path_sha256=_digest("root-path"),
    )
    path_binding = _shell(
        PreRootPathBinding,
        site_graph_sha256=graph_sha256,
        binding_sha256=_digest("path-binding"),
        decoded_object_result_sha256s=((0, decoded_digest),),
        transition_path_ids=(0, 1),
        paths=(branch_path, root_path),
    )
    effect = PreRootTransformEffect(
        location,
        0,
        first.raw_bytes,
        first.mnemonic,
        first.operands,
        transform,
        None,
    )
    registry = _shell(
        PreRootTransformCaptureRegistry,
        site_graph_sha256=graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        registry_sha256=_digest("transform-registry"),
        decoded_object_result_sha256s=((0, decoded_digest),),
        object_identities=((0, "/app", object_sha256),),
        effects=(effect,),
    )
    policy_sha256 = _digest("decoder-policy")
    runtime_seal_sha256 = _digest("runtime-object-seal")
    load_rows = [[0, 0]]
    load_biases_sha256 = hashlib.sha256(
        json.dumps(load_rows, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    evidence = {
        "backend": "runtime-object-bound-live-decoder-x86_64-v1",
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "load_biases": load_rows,
        "load_biases_bound": True,
        "non_authoritative": True,
        "policy_sha256": policy_sha256,
        "rollout_authority": False,
        "runtime_object_seal_bound": True,
        "runtime_object_seal_sha256": runtime_seal_sha256,
        "runtime_spans": [{
            "decode_manifest_sha256": _digest("saved-narrow-decode-manifest"),
            "end_virtual_address": 0x1006,
            "load_bias": 0,
            "object_index": 0,
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "runtime_end": 0x1006,
            "runtime_start": 0x1000,
            "start_virtual_address": 0x1000,
        }],
        "schema_version": 1,
        "snapshot_pid": 7,
        "snapshot_sha256": _digest("snapshot"),
        "snapshot_start_time_ticks": 11,
        "verifier_authority": False,
    }
    decoder_seal_sha256 = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    carrier = {
        "decoder_policy_sha256": policy_sha256,
        "decoder_seal_sha256": decoder_seal_sha256,
        "trace": {
            "decoder_policy_sha256": policy_sha256,
            "decoder_seal_evidence": evidence,
            "decoder_seal_sha256": decoder_seal_sha256,
        },
    }
    carrier_bytes = json.dumps(
        carrier, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    carrier_sha256 = hashlib.sha256(carrier_bytes).hexdigest()
    common = {
        "site_graph_sha256": graph_sha256,
        "path_binding_sha256": path_binding.binding_sha256,
        "evidence_carrier_sha256": carrier_sha256,
        "decoder_policy_sha256": policy_sha256,
        "decoder_seal_sha256": decoder_seal_sha256,
        "runtime_object_seal_sha256": runtime_seal_sha256,
        "load_biases_sha256": load_biases_sha256,
        "registry_coverage_complete": False,
    }
    return_binding = _shell(PreRootReturnWordBinding, **common)
    indirect_binding = _shell(PreRootIndirectTargetBinding, **common)
    request = ImmutableObjectDecodeRequest(
        0,
        "/app",
        object_sha256,
        "ET_EXEC",
        (ExactSpan(0x1000, 0x1006),),
    )
    decoded = _shell(ImmutableObjectDecodeResult, request=request)

    monkeypatch.setattr(
        block_index, "_snapshot_site_graph", lambda value: graph
    )
    monkeypatch.setattr(
        block_index,
        "_instruction_index",
        lambda *_args: (
            {location: first, tail_location: tail},
            ((0, decoded_digest),),
            {0: (SimpleNamespace(
                virtual_address=0x1000,
                file_offset=0,
                file_size=len(raw),
            ),)},
        ),
    )
    monkeypatch.setattr(
        block_index, "_bind_site_windows", lambda *_args: (location,)
    )
    monkeypatch.setattr(
        block_index,
        "_bound_path_rows",
        lambda *_args: ((location, first), (tail_location, tail)),
    )
    monkeypatch.setattr(
        ImmutableObjectDecodeResult,
        "canonical_bytes",
        lambda self, deadline_monotonic=None: b"decoded",
    )
    for cls in (
        PreRootPathBinding,
        PreRootTransformCaptureRegistry,
        PreRootReturnWordBinding,
        PreRootIndirectTargetBinding,
    ):
        monkeypatch.setattr(cls, "canonical_payload", lambda self: {})
    return {
        "coverage_graph": graph,
        "path_binding": path_binding,
        "transform_registry": registry,
        "decoded_objects": (decoded,),
        "held_object_bytes": (raw,),
        "evidence_carrier": carrier_bytes,
        "evidence_carrier_snapshot": carrier,
        "evidence_carrier_sha256": carrier_sha256,
        "return_binding": return_binding,
        "indirect_binding": indirect_binding,
    }


def _resign_carrier_evidence(
    inputs: dict[str, object],
    mutate: Callable[[dict[str, object]], object],
) -> None:
    snapshot = copy.deepcopy(inputs["evidence_carrier_snapshot"])
    assert isinstance(snapshot, dict)
    trace = snapshot["trace"]
    assert isinstance(trace, dict)
    evidence = trace["decoder_seal_evidence"]
    assert isinstance(evidence, dict)
    mutate(evidence)
    decoder_seal_sha256 = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    ).hexdigest()
    snapshot["decoder_seal_sha256"] = decoder_seal_sha256
    trace["decoder_seal_sha256"] = decoder_seal_sha256
    carrier_bytes = json.dumps(
        snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    carrier_sha256 = hashlib.sha256(carrier_bytes).hexdigest()
    load_biases_sha256 = hashlib.sha256(
        json.dumps(
            evidence["load_biases"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    inputs["evidence_carrier_snapshot"] = snapshot
    inputs["evidence_carrier"] = carrier_bytes
    inputs["evidence_carrier_sha256"] = carrier_sha256
    for name in ("return_binding", "indirect_binding"):
        binding = inputs[name]
        object.__setattr__(
            binding, "evidence_carrier_sha256", carrier_sha256
        )
        object.__setattr__(
            binding, "decoder_seal_sha256", decoder_seal_sha256
        )
        object.__setattr__(
            binding, "load_biases_sha256", load_biases_sha256
        )


def test_coverage_runtime_index_builds_once_and_revalidates_without_carrier_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    original = block_index._coverage_carrier_snapshot
    original_dumps = block_index.json.dumps
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(block_index, "_coverage_carrier_snapshot", counted)
    monkeypatch.setattr(
        block_index.json,
        "loads",
        lambda *_args, **_kwargs: pytest.fail(
            "builder must consume the caller's SHA-first carrier snapshot"
        ),
    )
    monkeypatch.setattr(
        block_index.json,
        "dumps",
        lambda value, *args, **kwargs: (
            pytest.fail("builder must not reserialize the full carrier")
            if value is inputs["evidence_carrier_snapshot"]
            else original_dumps(value, *args, **kwargs)
        ),
    )
    index = build_coverage_runtime_decoder_block_index(**inputs)

    assert type(index) is CoverageRuntimeDecoderBlockIndex
    assert index.schema_version == COVERAGE_SCHEMA_VERSION
    assert index.backend == COVERAGE_BACKEND
    assert index.observed_coverage_graph_bound is True
    assert index.observed_route_transitions_bound is True
    assert index.counted_aggregate_rips == ()
    assert index.counted_path_ids == ()
    assert index.counted_aggregate_roles_bound is True
    assert index.counted_aggregate_body_decoded is False
    assert index.counted_aggregate_successor_closure_complete is False
    assert index.counted_repeat_counts_bound is False
    assert index.registry_coverage_complete is False
    assert index.complete_runtime_graph_bound is False
    assert index.root_rips == (0x1000,)
    assert index.route_entry_rips == (0x1000,)
    assert index.coverage_executed_rips == (0x1000, 0x1004)
    assert index.ordered_stack_effect_program_bound is True
    assert index.terminator_successor_closure_complete is False
    assert index.terminator_transitions_bound is False
    assert len(index.stack_effects) == 2
    assert len(index.blocks) == 1
    assert index.blocks[0].terminator == "conditional"
    assert index.blocks[0].fallthrough_rip == 0x1006
    assert index.blocks[0].direct_target_rip == 0x1000
    assert "observed_root_stop" not in index.blocks[0].canonical_payload()
    assert "root_instruction_executed" not in index.blocks[0].canonical_payload()
    assert index.canonical_payload()["route_entry_rips"] == [0x1000]
    assert calls == 1

    index.canonical_bytes()
    collector = index.coverage_collector_inputs()
    assert calls == 1
    assert collector.evidence_carrier_sha256 == inputs[
        "evidence_carrier_sha256"
    ]
    assert collector.load_biases == ((0, 0),)
    assert collector.object_paths == ("/app",)


def test_coverage_derivation_does_not_weaken_complete_successor_closure() -> None:
    transform = ExactRspTransform.align_down(
        pre_add=0, alignment=16, post_add=0
    )
    rows = (
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1000),
            4,
            None,
            0,
            0x1000,
            "none",
            0x1004,
            None,
            hashlib.sha256(bytes.fromhex("4883e4f0")).hexdigest(),
            transform,
        ),
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1004),
            2,
            0,
            0,
            0x1004,
            "conditional",
            0x1006,
            0x1000,
            hashlib.sha256(bytes.fromhex("75fa")).hexdigest(),
        ),
    )

    with pytest.raises(RuntimeBlockIndexError, match="successors leave"):
        block_index._derive_runtime_block_rows(rows, (0x1000,), ())

    _indexed, _effects, blocks, _instruction_digest, _effect_digest = (
        block_index._derive_runtime_block_rows(
            rows,
            (0x1000,),
            (),
            route_entry_rips=(0x1000,),
            require_successor_closure=False,
        )
    )
    assert len(blocks) == 1
    assert blocks[0].fallthrough_rip == 0x1006
    assert blocks[0].direct_target_rip == 0x1000


def test_coverage_index_distinguishes_root_stop_from_all_route_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    monkeypatch.setattr(
        block_index,
        "_bind_site_windows",
        lambda *_args: (
            ObjectRelativeLocation(0, 0x1000),
            ObjectRelativeLocation(0, 0x1004),
        ),
    )

    index = build_coverage_runtime_decoder_block_index(**inputs)

    assert index.root_rips == (0x1000,)
    assert index.route_entry_rips == (0x1000, 0x1004)
    assert tuple(block.start_rip for block in index.blocks) == (
        0x1000,
        0x1004,
    )
    predecessor, route_entry = index.blocks
    assert predecessor.first_instruction_index == 0
    assert predecessor.instruction_count == 1
    assert predecessor.end_rip == route_entry.start_rip
    assert predecessor.terminator == "none"
    assert predecessor.fallthrough_rip == route_entry.start_rip
    assert predecessor.coverage_structural_partition is True
    predecessor_payload = predecessor.canonical_payload()
    assert predecessor_payload[
        "coverage_union_source_instruction_executed"
    ] is True
    assert predecessor_payload[
        "fallthrough_is_coverage_structural_partition_start"
    ] is True
    assert predecessor_payload["observed_transition_claimed"] is False
    assert predecessor_payload["successor_closure_complete"] is False
    assert route_entry.first_instruction_index == 1
    assert route_entry.instruction_count == 1
    assert {
        effect_index
        for block in index.blocks
        for effect_index in range(
            block.first_instruction_index,
            block.first_instruction_index + block.instruction_count,
        )
    } == set(range(len(index.stack_effects)))
    payload = index.canonical_payload()
    assert payload["root_rips"] == [0x1000]
    assert payload["route_entry_rips"] == [0x1000, 0x1004]
    assert payload["observed_route_transitions_bound"] is True
    assert payload["terminator_successor_closure_complete"] is False
    assert payload["terminator_transitions_bound"] is False


def test_coverage_partition_separates_one_authenticated_route_join() -> None:
    rows = (
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1000),
            1,
            0,
            0,
            0x1000,
            "none",
            0x1001,
            None,
            _digest("predecessor"),
        ),
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1001),
            1,
            0,
            0,
            0x1001,
            "trap",
            None,
            None,
            _digest("route-entry"),
        ),
    )
    coverage = block_index._derive_runtime_block_rows(
        rows,
        (0x1000,),
        (),
        route_entry_rips=(0x1000, 0x1001),
        coverage_executed_rips=(0x1000, 0x1001),
        require_successor_closure=False,
        partition_at_block_starts=True,
    )[2]

    assert [
        (block.first_instruction_index, block.instruction_count)
        for block in coverage
    ] == [(0, 1), (1, 1)]
    assert coverage[0].coverage_structural_partition is True
    assert coverage[1].coverage_structural_partition is False
    assert block_index._blocks_form_exact_instruction_partition(
        coverage, len(rows)
    ) is True


def test_coverage_partition_rejects_topology_only_source() -> None:
    rows = (
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1100),
            1,
            0,
            0,
            0x1100,
            "none",
            0x1101,
            None,
            _digest("hostile-source"),
        ),
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1101),
            1,
            0,
            0,
            0x1101,
            "trap",
            None,
            None,
            _digest("authenticated-target"),
        ),
    )

    with pytest.raises(
        RuntimeBlockIndexError,
        match="structural partition source is absent",
    ):
        block_index._derive_runtime_block_rows(
            rows,
            (0x1100,),
            (),
            route_entry_rips=(0x1100, 0x1101),
            coverage_executed_rips=(0x1101,),
            require_successor_closure=False,
            partition_at_block_starts=True,
        )


def test_coverage_partition_rejects_adjacent_zero_row_root() -> None:
    rows = (
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1200),
            1,
            0,
            0,
            0x1200,
            "none",
            0x1201,
            None,
            _digest("zero-row-root"),
        ),
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1201),
            1,
            0,
            0,
            0x1201,
            "trap",
            None,
            None,
            _digest("adjacent-site"),
        ),
    )

    with pytest.raises(
        RuntimeBlockIndexError,
        match="structural partition source is absent",
    ):
        block_index._derive_runtime_block_rows(
            rows,
            (0x1200,),
            (),
            route_entry_rips=(0x1200, 0x1201),
            coverage_executed_rips=(),
            require_successor_closure=False,
            partition_at_block_starts=True,
        )


def test_coverage_partition_separates_three_authenticated_starts() -> None:
    rows = tuple(
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x1300 + index),
            1,
            0,
            0,
            0x1300 + index,
            "none" if index < 2 else "trap",
            0x1301 + index if index < 2 else None,
            None,
            _digest(f"three-start-{index}"),
        )
        for index in range(3)
    )
    blocks = block_index._derive_runtime_block_rows(
        rows,
        (0x1300,),
        (),
        route_entry_rips=(0x1300, 0x1301, 0x1302),
        coverage_executed_rips=(0x1300, 0x1301, 0x1302),
        require_successor_closure=False,
        partition_at_block_starts=True,
    )[2]

    assert [
        (block.first_instruction_index, block.instruction_count)
        for block in blocks
    ] == [(0, 1), (1, 1), (2, 1)]
    assert [block.coverage_structural_partition for block in blocks] == [
        True,
        True,
        False,
    ]


def test_coverage_derivation_marks_only_an_external_root_fallthrough_stop() -> None:
    root = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x1000),
        1,
        0,
        0,
        0x1000,
        "none",
        0x1001,
        None,
        hashlib.sha256(b"\x90").hexdigest(),
    )

    with pytest.raises(
        RuntimeBlockIndexError,
        match=r"external_interior=1.*observed_root_stops=0",
    ):
        block_index._derive_runtime_block_rows((root,), (0x1000,), ())
    with pytest.raises(
        RuntimeBlockIndexError,
        match=r"external_interior=1.*observed_root_stops=0",
    ):
        block_index._derive_runtime_block_rows(
            (root,),
            (0x1000,),
            (),
            require_successor_closure=False,
        )

    _indexed, _effects, blocks, _instruction_digest, _effect_digest = (
        block_index._derive_runtime_block_rows(
            (root,),
            (0x1000,),
            (),
            route_entry_rips=(0x1000,),
            require_successor_closure=False,
            allow_external_root_stops=True,
        )
    )
    assert len(blocks) == 1
    assert blocks[0].terminator == "none"
    assert blocks[0].fallthrough_rip == 0x1001
    assert blocks[0].observed_root_stop is True
    assert blocks[0].canonical_payload()["observed_root_stop"] is True
    assert blocks[0].canonical_payload()["root_instruction_executed"] is False


def test_runtime_block_closure_diagnostics_bound_external_edge_samples() -> None:
    root = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x1000),
        1,
        0,
        0,
        0x1000,
        "trap",
        None,
        None,
        hashlib.sha256(b"root").hexdigest(),
    )
    external_rows = tuple(
        RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 0x2000 + index * 0x10),
            1,
            0,
            0,
            0x2000 + index * 0x10,
            "none",
            0x2001 + index * 0x10,
            None,
            hashlib.sha256(f"external-{index}".encode("ascii")).hexdigest(),
        )
        for index in range(block_index.MAX_CLOSURE_DIAGNOSTIC_SAMPLES + 2)
    )
    route_entries = (0x1000,) + tuple(
        row.runtime_address for row in external_rows
    )

    with pytest.raises(RuntimeBlockIndexError) as caught:
        block_index._derive_runtime_block_rows(
            (root, *external_rows),
            (0x1000,),
            (),
            route_entry_rips=route_entries,
            require_successor_closure=False,
            allow_external_root_stops=True,
        )

    message = str(caught.value)
    assert "external_interior=10" in message
    assert message.count("->") == block_index.MAX_CLOSURE_DIAGNOSTIC_SAMPLES
    assert "0x2070->0x2071" in message
    assert "0x2080->0x2081" not in message


def test_coverage_derivation_marks_exact_counted_aggregate_source() -> None:
    root = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x1000),
        1,
        0,
        0,
        0x1000,
        "trap",
        None,
        None,
        hashlib.sha256(b"root").hexdigest(),
    )
    counted_source = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x4D0798),
        3,
        0,
        0,
        0x4D0798,
        "none",
        0x4D079B,
        None,
        hashlib.sha256(bytes.fromhex("4d01d4")).hexdigest(),
    )
    rows = (root, counted_source)
    entries = (0x1000, 0x4D0798)

    with pytest.raises(
        RuntimeBlockIndexError,
        match="external_interior_samples=\\[0x4d0798->0x4d079b\\]",
    ):
        block_index._derive_runtime_block_rows(
            rows,
            (0x1000,),
            (),
            route_entry_rips=entries,
            require_successor_closure=False,
            allow_external_root_stops=True,
        )

    _indexed, _effects, blocks, _instruction_digest, _effect_digest = (
        block_index._derive_runtime_block_rows(
            rows,
            (0x1000,),
            (),
            route_entry_rips=entries,
            counted_aggregate_rips=(0x4D0798,),
            require_successor_closure=False,
            allow_external_root_stops=True,
        )
    )
    counted_block = next(
        block for block in blocks if block.start_rip == 0x4D0798
    )
    payload = counted_block.canonical_payload()
    assert counted_block.terminator == "none"
    assert counted_block.fallthrough_rip == 0x4D079B
    assert counted_block.observed_counted_aggregate is True
    assert payload["observed_counted_aggregate"] is True
    assert payload["source_instruction_executed"] is True
    assert payload["aggregate_body_decoded"] is False
    assert payload["aggregate_successor_closure_complete"] is False
    assert not any("repeat" in key for key in payload)
    assert block_index._replay_block(counted_block) == counted_block


def test_counted_aggregate_in_graph_fallthrough_is_only_partition_start() -> None:
    root = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x4D07CF),
        1,
        None,
        0,
        0x4D07CF,
        "none",
        0x4D07D0,
        None,
        hashlib.sha256(b"predecessor").hexdigest(),
        ExactRspTransform.align_down(
            pre_add=0, alignment=16, post_add=0
        ),
    )
    counted_source = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x4D07D0),
        4,
        0,
        0,
        0x4D07D0,
        "none",
        0x4D07D4,
        None,
        hashlib.sha256(bytes.fromhex("4883c308")).hexdigest(),
    )
    retained_fallthrough = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x4D07D4),
        1,
        0,
        0,
        0x4D07D4,
        "trap",
        None,
        None,
        hashlib.sha256(b"tail").hexdigest(),
    )
    route_entries = (0x4D07CF, 0x4D07D0)

    _indexed, effects, blocks, _instruction_digest, _effect_digest = (
        block_index._derive_runtime_block_rows(
            (root, counted_source, retained_fallthrough),
            (0x4D07CF,),
            (),
            route_entry_rips=route_entries,
            counted_aggregate_rips=(0x4D07D0,),
            coverage_executed_rips=(0x4D07CF, 0x4D07D0, 0x4D07D4),
            require_successor_closure=False,
            allow_external_root_stops=True,
            partition_at_block_starts=True,
        )
    )

    assert route_entries == (0x4D07CF, 0x4D07D0)
    assert tuple(block.start_rip for block in blocks) == (
        0x4D07CF,
        0x4D07D0,
        0x4D07D4,
    )
    predecessor = blocks[0]
    assert predecessor.coverage_structural_partition is True
    assert predecessor.end_rip == 0x4D07D0
    counted_block = blocks[1]
    assert counted_block.observed_counted_aggregate is True
    assert counted_block.coverage_structural_partition is False
    assert counted_block.canonical_payload()[
        "aggregate_successor_closure_complete"
    ] is False
    retained_start = blocks[2]
    assert retained_start.start_rip == 0x4D07D4
    assert retained_start.start_rip not in route_entries
    slices = [
        (block.first_instruction_index, block.instruction_count)
        for block in blocks
    ]
    assert slices == [(0, 1), (1, 1), (2, 1)]
    assert len(effects) == 3


def test_coverage_components_derive_exact_counted_path_role_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    graph = inputs["coverage_graph"]
    assert isinstance(graph, dict)
    transitions = graph["transitions"]
    assert isinstance(transitions, list)
    transitions.append(
        [0, 0, 47, "counted_loop", 4, False, ["f", 0], ["f", 0]]
    )
    path_binding = inputs["path_binding"]
    assert isinstance(path_binding, PreRootPathBinding)
    instruction_map, _digests, _segments = block_index._instruction_index(
        None, None, None
    )
    location = ObjectRelativeLocation(0, 0x1000)
    counted_path = SimpleNamespace(
        source_site_id=0,
        target_site_id=0,
        instruction_count=1,
        structure_decoded=False,
        stop_class="counted_loop",
        terminator="counted_aggregate",
        path_sha256=block_index._path_digest(
            ((location, instruction_map[location]),)
        ),
    )
    object.__setattr__(
        path_binding,
        "paths",
        (*path_binding.paths, counted_path),
    )
    object.__setattr__(path_binding, "transition_path_ids", (0, 1, 2))
    original_derive = block_index._derive_runtime_block_rows
    captured: dict[str, object] = {}

    def capture_roles(*args: object, **kwargs: object):
        captured["counted_aggregate_rips"] = kwargs[
            "counted_aggregate_rips"
        ]
        kwargs["counted_aggregate_rips"] = ()
        return original_derive(*args, **kwargs)

    monkeypatch.setattr(
        block_index,
        "_derive_runtime_block_rows",
        capture_roles,
    )
    components = block_index._coverage_index_components(
        graph,
        path_binding,
        inputs["transform_registry"],
        inputs["decoded_objects"],
        held_object_bytes=inputs["held_object_bytes"],
        evidence_carrier=inputs["evidence_carrier"],
        evidence_carrier_snapshot=inputs["evidence_carrier_snapshot"],
        evidence_carrier_sha256=inputs["evidence_carrier_sha256"],
        return_binding=inputs["return_binding"],
        indirect_binding=inputs["indirect_binding"],
        deadline_monotonic=None,
    )

    assert captured["counted_aggregate_rips"] == (0x1000,)
    assert components.counted_aggregate_rips == (0x1000,)
    assert components.counted_path_ids == (2,)


def test_coverage_root_stop_exemption_does_not_hide_nonroot_decode_gap() -> None:
    root = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x1000),
        1,
        0,
        0,
        0x1000,
        "trap",
        None,
        None,
        hashlib.sha256(b"\xf4").hexdigest(),
    )
    nonroot = RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 0x2000),
        1,
        0,
        0,
        0x2000,
        "none",
        0x2001,
        None,
        hashlib.sha256(b"\x90").hexdigest(),
    )

    with pytest.raises(
        RuntimeBlockIndexError,
        match=r"external_interior=1.*observed_root_stops=0",
    ) as caught:
        block_index._derive_runtime_block_rows(
            (root, nonroot),
            (0x1000,),
            (),
            route_entry_rips=(0x1000, 0x2000),
            require_successor_closure=False,
            allow_external_root_stops=True,
        )
    assert "external_interior_samples=[0x2000->0x2001]" in str(caught.value)


def test_coverage_runtime_index_rejects_carrier_digest_before_snapshot_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    inputs["evidence_carrier_sha256"] = _digest("wrong-carrier")
    touched = False

    class ExplosiveSnapshot:
        def get(self, *_args, **_kwargs):
            nonlocal touched
            touched = True
            pytest.fail("carrier snapshot touched before raw digest matched")

    inputs["evidence_carrier_snapshot"] = ExplosiveSnapshot()
    with pytest.raises(RuntimeBlockIndexError, match="carrier digest differs"):
        build_coverage_runtime_decoder_block_index(**inputs)
    assert touched is False


def test_coverage_runtime_index_rejects_missing_union_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    original = block_index._instruction_index
    instructions, digests, segments = original(None, None, None)
    extra_location = ObjectRelativeLocation(0, 0x1006)
    instructions[extra_location] = ExactDecodedInstruction(
        0x1006,
        b"\xf4",
        "hlt",
        "",
        0,
        "trap",
        None,
        None,
        "none",
        hashlib.sha256(b"\xf4").hexdigest(),
    )
    monkeypatch.setattr(
        block_index,
        "_instruction_index",
        lambda *_args: (instructions, digests, segments),
    )

    with pytest.raises(
        RuntimeBlockIndexError, match="route instruction coverage differs"
    ):
        build_coverage_runtime_decoder_block_index(**inputs)


def test_coverage_runtime_index_rejects_post_mint_public_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = build_coverage_runtime_decoder_block_index(**_inputs(monkeypatch))
    object.__setattr__(index, "runtime_graph_sha256", _digest("forged"))
    with pytest.raises(RuntimeBlockIndexError, match="state is stale"):
        index.canonical_bytes()


def test_coverage_runtime_index_replays_executed_rips_after_component_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = build_coverage_runtime_decoder_block_index(**_inputs(monkeypatch))
    forged = index._components_snapshot._replace(coverage_executed_rips=())
    object.__setattr__(index, "_components_snapshot", forged)

    with pytest.raises(RuntimeBlockIndexError, match="source binding differs"):
        index.canonical_bytes()


@pytest.mark.parametrize(
    "mutate",
    (
        lambda evidence: evidence["runtime_spans"][0].pop("raw_sha256"),
        lambda evidence: evidence["runtime_spans"][0].update(
            {"object_index": 1}
        ),
        lambda evidence: evidence["runtime_spans"][0].update(
            {"runtime_start": 0x1001}
        ),
        lambda evidence: evidence["runtime_spans"][0].update(
            {"raw_sha256": _digest("cross-spliced-bytes")}
        ),
        lambda evidence: evidence["runtime_spans"][0].update(
            {"end_virtual_address": 0x1007, "runtime_end": 0x1007}
        ),
        lambda evidence: evidence.update(
            {"runtime_spans": evidence["runtime_spans"] * 2}
        ),
    ),
    ids=(
        "missing-key",
        "foreign-object",
        "runtime-arithmetic",
        "raw-byte-splice",
        "outside-union-decode",
        "duplicate-span",
    ),
)
def test_coverage_runtime_index_rejects_authenticated_runtime_span_splices(
    monkeypatch: pytest.MonkeyPatch,
    mutate: Callable[[dict[str, object]], object],
) -> None:
    inputs = _inputs(monkeypatch)
    _resign_carrier_evidence(inputs, mutate)

    with pytest.raises(RuntimeBlockIndexError, match="runtime span"):
        build_coverage_runtime_decoder_block_index(**inputs)


def test_coverage_runtime_index_rejects_runtime_span_uint64_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)

    def overflow(evidence: dict[str, object]) -> None:
        bias = (1 << 64) - 0x1005
        evidence["load_biases"] = [[0, bias]]
        row = evidence["runtime_spans"][0]  # type: ignore[index]
        row.update(  # type: ignore[union-attr]
            {
                "load_bias": bias,
                "runtime_start": bias + 0x1000,
                "runtime_end": bias + 0x1006,
            }
        )

    _resign_carrier_evidence(inputs, overflow)

    with pytest.raises(RuntimeBlockIndexError, match="runtime span differs"):
        build_coverage_runtime_decoder_block_index(**inputs)


def test_coverage_runtime_index_rejects_short_load_bias_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    _resign_carrier_evidence(
        inputs,
        lambda evidence: evidence.update({"load_biases": []}),
    )

    with pytest.raises(RuntimeBlockIndexError, match="load-bias table"):
        build_coverage_runtime_decoder_block_index(**inputs)


def test_coverage_runtime_index_rejects_expired_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeBlockIndexError, match="deadline expired"):
        build_coverage_runtime_decoder_block_index(
            **_inputs(monkeypatch),
            deadline_monotonic=time.monotonic() - 1.0,
        )


@pytest.mark.parametrize(
    "target_stage",
    ("during coverage carrier hashing", "during coverage block payload"),
)
def test_coverage_runtime_index_honors_inner_deadline_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    target_stage: str,
) -> None:
    original = block_index._check_deadline

    def expire_at_stage(deadline: float | None, stage: str) -> None:
        if stage == target_stage:
            raise RuntimeBlockIndexError(
                f"runtime block-index deadline expired {stage}"
            )
        original(deadline, stage)

    monkeypatch.setattr(block_index, "_check_deadline", expire_at_stage)
    with pytest.raises(RuntimeBlockIndexError, match=target_stage):
        build_coverage_runtime_decoder_block_index(
            **_inputs(monkeypatch),
            deadline_monotonic=time.monotonic() + 60.0,
        )


def test_coverage_runtime_index_rejects_collector_mutation_during_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = build_coverage_runtime_decoder_block_index(**_inputs(monkeypatch))
    original = CoverageRuntimeDecoderBlockIndex.canonical_bytes
    forged = index._collector._replace(snapshot_pid=99)

    def mutate_after_validation(
        self: CoverageRuntimeDecoderBlockIndex,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        encoded = original(self, deadline_monotonic)
        object.__setattr__(self, "_collector", forged)
        return encoded

    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "canonical_bytes",
        mutate_after_validation,
    )
    with pytest.raises(RuntimeBlockIndexError, match="changed while captured"):
        index.coverage_collector_inputs()


@pytest.mark.parametrize(
    "field",
    (
        "coverage_site_graph_sha256",
        "path_binding_sha256",
        "transform_registry_sha256",
        "evidence_carrier_sha256",
        "decoder_policy_sha256",
        "decoder_seal_sha256",
        "runtime_object_seal_sha256",
        "load_biases_sha256",
    ),
)
def test_coverage_runtime_index_rejects_provenance_splices(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    index = build_coverage_runtime_decoder_block_index(**_inputs(monkeypatch))
    object.__setattr__(index, field, _digest(f"forged-{field}"))
    with pytest.raises(RuntimeBlockIndexError, match="state is stale"):
        index.canonical_bytes()


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("schema_version", 99),
        ("backend", "forged"),
        ("observed_coverage_graph_bound", False),
        ("observed_route_transitions_bound", False),
        ("counted_aggregate_roles_bound", False),
        ("counted_aggregate_body_decoded", True),
        ("counted_aggregate_successor_closure_complete", True),
        ("counted_repeat_counts_bound", True),
        ("registry_coverage_complete", True),
        ("complete_runtime_graph_bound", True),
        ("instruction_byte_checks_bound", False),
        ("typed_stack_effects_bound", False),
        ("ordered_stack_effect_program_bound", False),
        ("terminator_successor_closure_complete", True),
        ("terminator_transitions_bound", True),
        ("live_collector_provenance_bound", True),
        ("gap_free_history", True),
        ("confinement_complete", True),
        ("non_authoritative", False),
        ("verifier_authority", True),
        ("rollout_authority", True),
    ),
)
def test_coverage_runtime_index_rejects_schema_flag_and_authority_mutation(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    index = build_coverage_runtime_decoder_block_index(**_inputs(monkeypatch))
    object.__setattr__(index, field, value)
    with pytest.raises(RuntimeBlockIndexError, match="state is stale"):
        index.canonical_bytes()


def test_coverage_runtime_index_rejects_unresolved_non_counted_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs(monkeypatch)
    path = inputs["path_binding"].paths[0]  # type: ignore[union-attr]
    location = ObjectRelativeLocation(0, 0x1000)
    instructions, _digests, _segments = block_index._instruction_index(
        None, None, None
    )
    path.structure_decoded = False
    path.instruction_count = 1
    path.stop_class = "branch"
    path.terminator = "jump_direct"
    path.path_sha256 = block_index._path_digest(
        ((location, instructions[location]),)
    )

    with pytest.raises(RuntimeBlockIndexError):
        build_coverage_runtime_decoder_block_index(**inputs)
