from __future__ import annotations

import hashlib
import json

import pytest

from src.verification.forward_edge_live_decoder import ObjectRelativeLocation
from src.verification.forward_edge_pre_root_counted import (
    PreRootCountedEvolutionBinding,
)
from src.verification.forward_edge_pre_root_indirect import (
    PreRootIndirectTargetBinding,
)
from src.verification.forward_edge_pre_root_path import (
    PreRootReturnWordBinding,
    PreRootTransformCaptureRegistry,
    PreRootTransformEffect,
    PreRootTransformInputBinding,
    PreRootTransformInputRow,
    PreRootTransformRoute,
)
from src.verification.forward_edge_pre_root_r13 import (
    PreRootR13EvolutionBinding,
)
from src.verification.forward_edge_rsp_transform import (
    ExactRspTransform,
    ExactSspTransform,
)
from src.verification.forward_edge_runtime_block_index import (
    COVERAGE_BACKEND as COVERAGE_INDEX_BACKEND,
    COVERAGE_SCHEMA_VERSION as COVERAGE_INDEX_SCHEMA_VERSION,
    CoverageRuntimeCollectorBinding,
    CoverageRuntimeDecoderBlockIndex,
    DYNAMIC_BACKEND,
    DYNAMIC_SCHEMA_VERSION,
    RuntimeCollectorBinding,
    RuntimeDecoderBlock,
    RuntimeDecoderBlockIndex,
    RuntimeStackEffect,
)
from src.verification.forward_edge_runtime_effect_program import (
    RuntimeEffectProgramError,
    SameCarrierRuntimeEffectProgram,
    build_same_carrier_runtime_effect_program,
    same_carrier_pre_root_input_summary,
)


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _shell(cls: type[object], **values: object) -> object:
    result = object.__new__(cls)
    for name, value in values.items():
        object.__setattr__(result, name, value)
    return result


def _sources(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    RuntimeDecoderBlockIndex,
    PreRootTransformCaptureRegistry,
    PreRootTransformInputBinding,
    PreRootReturnWordBinding,
    PreRootR13EvolutionBinding,
    PreRootCountedEvolutionBinding,
    PreRootIndirectTargetBinding,
]:
    transform = ExactRspTransform.align_down(
        pre_add=0,
        alignment=16,
        post_add=0,
    )
    source_location = ObjectRelativeLocation(0, 0x1000)
    transform_location = ObjectRelativeLocation(0, 0x1001)
    ssp_location = ObjectRelativeLocation(0, 0x1005)
    target_location = ObjectRelativeLocation(0, 0x1010)
    source_effect = PreRootTransformEffect(
        location=transform_location,
        file_offset=0x1001,
        raw_bytes=bytes.fromhex("4883e4f0"),
        mnemonic="and",
        operands="rsp,0xfffffffffffffff0",
        rsp_transform=transform,
        ssp_transform=None,
    )
    ssp_transform = ExactSspTransform("increment_register", "rbx")
    ssp_effect = PreRootTransformEffect(
        location=ssp_location,
        file_offset=0x1005,
        raw_bytes=bytes.fromhex("f3480faeeb"),
        mnemonic="incsspq",
        operands="rbx",
        rsp_transform=None,
        ssp_transform=ssp_transform,
    )
    route = PreRootTransformRoute(
        source_site_id=0,
        target_site_id=1,
        source_location=source_location,
        source_file_offset=0x1000,
        target_location=target_location,
        target_file_offset=0x1010,
        stop_class="branch",
        trap_code=2,
        instruction_count=3,
        byte_count=10,
        instruction_locations=(source_location, transform_location, ssp_location),
        instruction_file_offsets=(0x1000, 0x1001, 0x1005),
        instruction_rsp_deltas=(-8, None, 0),
        instruction_ssp_deltas=(0, 0, None),
        path_sha256=_digest("path"),
        effect_ids=(0, 1),
    )
    site_graph = _digest("site-graph")
    path_binding = _digest("path-binding")
    registry_sha = _digest("registry")
    carrier = _digest("carrier")
    history = _digest("history")
    raw_history = _digest("raw-history")
    runtime_seal = _digest("runtime-seal")
    decoder_policy = _digest("decoder-policy")
    decoder_seal = _digest("decoder-seal")
    object_sha = _digest("object")
    load_biases = ((0, 0x400000),)
    load_biases_sha = hashlib.sha256(
        json.dumps(
            [[0, 0x400000]], sort_keys=True, separators=(",", ":")
        ).encode("ascii")
    ).hexdigest()
    runtime_address = 0x401001
    fixed_runtime_effect = RuntimeStackEffect(
        runtime_address=0x401000,
        stack_delta=-8,
    )
    runtime_effect = RuntimeStackEffect(
        runtime_address=runtime_address,
        stack_delta=None,
        rsp_transform=transform,
    )
    runtime_ssp_effect = RuntimeStackEffect(
        runtime_address=0x401005,
        stack_delta=None,
        ssp_transform=ssp_transform,
    )
    block = RuntimeDecoderBlock(
        start_rip=0x401000,
        end_rip=0x40100A,
        first_instruction_index=0,
        instruction_count=3,
        terminator_rip=0x401005,
        terminator_size=5,
        terminator="jump_direct",
        rsp_delta=None,
        fallthrough_rip=None,
        direct_target_rip=0x401010,
        indirect_target_rips=(),
        byte_checks_sha256=_digest("bytes"),
        stack_effect_program_sha256=_digest("program-slice"),
    )
    collector = RuntimeCollectorBinding(
        policy_sha256=_digest("policy"),
        runtime_object_seal_sha256=runtime_seal,
        snapshot_pid=10,
        snapshot_start_time_ticks=20,
        snapshot_sha256=_digest("snapshot"),
        image_sha256=_digest("image"),
        object_paths=("/app",),
        object_sha256s=(object_sha,),
        object_elf_types=("ET_DYN",),
        load_biases=load_biases,
        root_startup_rip=runtime_address,
        libc_start_main_rip=runtime_address,
        libc_main_call_rip=runtime_address,
        main_target_rip=runtime_address,
    )
    runtime_index = _shell(
        RuntimeDecoderBlockIndex,
        schema_version=DYNAMIC_SCHEMA_VERSION,
        backend=DYNAMIC_BACKEND,
        ordered_stack_effect_program_bound=True,
        stack_effects=(fixed_runtime_effect, runtime_effect, runtime_ssp_effect),
        blocks=(block,),
        index_sha256=_digest("index"),
        runtime_graph_sha256=_digest("runtime-graph"),
    )
    monkeypatch.setattr(
        RuntimeDecoderBlockIndex,
        "canonical_bytes",
        lambda self, deadline_monotonic=None: b"index",
    )
    monkeypatch.setattr(
        RuntimeDecoderBlockIndex,
        "collector_snapshot_inputs",
        lambda self, deadline_monotonic=None: collector,
    )
    monkeypatch.setattr(
        RuntimeDecoderBlockIndex,
        "stack_effect_program_for",
        lambda self, candidate: pytest.fail(
            "runtime program must not revalidate the full index per block"
        ),
    )
    registry = _shell(
        PreRootTransformCaptureRegistry,
        site_graph_sha256=site_graph,
        path_binding_sha256=path_binding,
        registry_sha256=registry_sha,
        object_identities=((0, "/app", object_sha),),
        effects=(source_effect, ssp_effect),
        routes=(route,),
    )
    monkeypatch.setattr(
        PreRootTransformCaptureRegistry,
        "canonical_payload",
        lambda self: {},
    )
    input_row = PreRootTransformInputRow(
        ordinal=3,
        route_id=0,
        input_index=0,
        effect_id=0,
        pre_rsp=0x1008,
        post_rsp=0x1000,
        pre_ssp=0x2000,
        post_ssp=0x2000,
        pre_ssp_available=True,
        post_ssp_available=True,
        pre_register_value=0x1008,
        post_register_value=0x1000,
        memory_address=0,
        memory_value=0,
        memory_available=False,
    )
    ssp_input_row = PreRootTransformInputRow(
        ordinal=3,
        route_id=0,
        input_index=1,
        effect_id=1,
        pre_rsp=0x1000,
        post_rsp=0x1000,
        pre_ssp=0x2000,
        post_ssp=0x2010,
        pre_ssp_available=True,
        post_ssp_available=True,
        pre_register_value=2,
        post_register_value=2,
        memory_address=0,
        memory_value=0,
        memory_available=False,
    )
    transform_binding = _shell(
        PreRootTransformInputBinding,
        site_graph_sha256=site_graph,
        path_binding_sha256=path_binding,
        transform_registry_sha256=registry_sha,
        evidence_carrier_sha256=carrier,
        history_normalized_sequence_sha256=history,
        history_row_count=8,
        binding_sha256=_digest("transform-binding"),
        transform_route_occurrences=((3, 0, 0x1000, 0x2010, True),),
        transform_route_occurrence_count=1,
        transform_input_count=2,
        unavailable_ssp_effect_occurrence_count=0,
        registry_coverage_complete=True,
        _transform_input_rows=(input_row, ssp_input_row),
    )
    monkeypatch.setattr(
        PreRootTransformInputBinding,
        "canonical_payload",
        lambda self: {},
    )
    monkeypatch.setattr(
        PreRootTransformInputBinding,
        "ordered_transform_inputs",
        lambda self: self._transform_input_rows,
    )

    common = {
        "site_graph_sha256": site_graph,
        "path_binding_sha256": path_binding,
        "evidence_carrier_sha256": carrier,
        "history_normalized_sequence_sha256": history,
        "history_raw_transcript_sha256": raw_history,
        "history_row_count": 8,
        "registry_coverage_complete": True,
    }
    return_binding = _shell(
        PreRootReturnWordBinding,
        **common,
        binding_sha256=_digest("return-binding"),
        transform_input_binding_sha256=transform_binding.binding_sha256,
        decoder_policy_sha256=decoder_policy,
        decoder_seal_sha256=decoder_seal,
        runtime_object_seal_sha256=runtime_seal,
        load_biases_sha256=load_biases_sha,
    )
    r13_binding = _shell(
        PreRootR13EvolutionBinding,
        **common,
        binding_sha256=_digest("r13-binding"),
    )
    counted_binding = _shell(
        PreRootCountedEvolutionBinding,
        **common,
        binding_sha256=_digest("counted-binding"),
        counted_path_ids=(),
        counted_occurrence_count=0,
        counted_iteration_count=0,
        counted_evolution_bound=True,
        exact_boundary_registers_bound=True,
        runtime_counted_values_observed=True,
    )
    indirect_binding = _shell(
        PreRootIndirectTargetBinding,
        **common,
        binding_sha256=_digest("indirect-binding"),
        decoder_policy_sha256=decoder_policy,
        decoder_seal_sha256=decoder_seal,
        runtime_object_seal_sha256=runtime_seal,
        load_biases_sha256=load_biases_sha,
    )
    for cls in (
        PreRootReturnWordBinding,
        PreRootR13EvolutionBinding,
        PreRootCountedEvolutionBinding,
        PreRootIndirectTargetBinding,
    ):
        monkeypatch.setattr(cls, "canonical_payload", lambda self: {})
    return (
        runtime_index,
        registry,
        transform_binding,
        return_binding,
        r13_binding,
        counted_binding,
        indirect_binding,
    )  # type: ignore[return-value]


def _coverage_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[
    CoverageRuntimeDecoderBlockIndex,
    PreRootTransformCaptureRegistry,
    PreRootTransformInputBinding,
    PreRootReturnWordBinding,
    PreRootR13EvolutionBinding,
    PreRootCountedEvolutionBinding,
    PreRootIndirectTargetBinding,
]:
    complete_sources = _sources(monkeypatch)
    complete_index = complete_sources[0]
    registry = complete_sources[1]
    transform_binding = complete_sources[2]
    return_binding = complete_sources[3]
    for binding in complete_sources[2:]:
        object.__setattr__(binding, "registry_coverage_complete", False)
    complete_collector = complete_index.collector_snapshot_inputs()
    coverage_collector = CoverageRuntimeCollectorBinding(
        coverage_site_graph_sha256=transform_binding.site_graph_sha256,
        path_binding_sha256=transform_binding.path_binding_sha256,
        transform_registry_sha256=registry.registry_sha256,
        evidence_carrier_sha256=transform_binding.evidence_carrier_sha256,
        decoder_policy_sha256=return_binding.decoder_policy_sha256,
        decoder_seal_sha256=return_binding.decoder_seal_sha256,
        runtime_object_seal_sha256=return_binding.runtime_object_seal_sha256,
        load_biases_sha256=return_binding.load_biases_sha256,
        snapshot_pid=complete_collector.snapshot_pid,
        snapshot_start_time_ticks=complete_collector.snapshot_start_time_ticks,
        snapshot_sha256=complete_collector.snapshot_sha256,
        object_paths=complete_collector.object_paths,
        object_sha256s=complete_collector.object_sha256s,
        object_elf_types=complete_collector.object_elf_types,
        load_biases=complete_collector.load_biases,
    )
    coverage_index = _shell(
        CoverageRuntimeDecoderBlockIndex,
        schema_version=COVERAGE_INDEX_SCHEMA_VERSION,
        backend=COVERAGE_INDEX_BACKEND,
        coverage_site_graph_sha256=transform_binding.site_graph_sha256,
        path_binding_sha256=transform_binding.path_binding_sha256,
        transform_registry_sha256=registry.registry_sha256,
        evidence_carrier_sha256=transform_binding.evidence_carrier_sha256,
        decoder_policy_sha256=return_binding.decoder_policy_sha256,
        decoder_seal_sha256=return_binding.decoder_seal_sha256,
        runtime_object_seal_sha256=return_binding.runtime_object_seal_sha256,
        load_biases_sha256=return_binding.load_biases_sha256,
        observed_coverage_graph_bound=True,
        observed_route_transitions_bound=True,
        counted_aggregate_rips=(),
        counted_path_ids=(),
        counted_aggregate_roles_bound=True,
        counted_aggregate_body_decoded=False,
        counted_aggregate_successor_closure_complete=False,
        counted_repeat_counts_bound=False,
        registry_coverage_complete=False,
        complete_runtime_graph_bound=False,
        instruction_byte_checks_bound=True,
        typed_stack_effects_bound=True,
        ordered_stack_effect_program_bound=True,
        terminator_successor_closure_complete=False,
        terminator_transitions_bound=False,
        live_collector_provenance_bound=False,
        gap_free_history=False,
        confinement_complete=False,
        non_authoritative=True,
        verifier_authority=False,
        rollout_authority=False,
        stack_effects=complete_index.stack_effects,
        blocks=complete_index.blocks,
        index_sha256=_digest("coverage-index"),
        runtime_graph_sha256=_digest("coverage-runtime-graph"),
    )
    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "canonical_bytes",
        lambda self, deadline_monotonic=None: b"coverage-index",
    )
    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "coverage_collector_inputs",
        lambda self, deadline_monotonic=None, value=coverage_collector: value,
    )
    return (
        coverage_index,
        *complete_sources[1:],
    )  # type: ignore[return-value]


def _add_all_unavailable_ssp_occurrence(
    sources: tuple[object, ...],
    *,
    omit_present_ssp: bool = False,
) -> None:
    registry = sources[1]
    binding = sources[2]
    assert isinstance(registry, PreRootTransformCaptureRegistry)
    assert isinstance(binding, PreRootTransformInputBinding)
    ssp_effect = registry.effects[1]
    ssp_route = PreRootTransformRoute(
        source_site_id=2,
        target_site_id=3,
        source_location=ssp_effect.location,
        source_file_offset=ssp_effect.file_offset,
        target_location=ObjectRelativeLocation(0, 0x1020),
        target_file_offset=0x1020,
        stop_class="branch",
        trap_code=2,
        instruction_count=1,
        byte_count=len(ssp_effect.raw_bytes),
        instruction_locations=(ssp_effect.location,),
        instruction_file_offsets=(ssp_effect.file_offset,),
        instruction_rsp_deltas=(0,),
        instruction_ssp_deltas=(None,),
        path_sha256=_digest("all-unavailable-ssp-path"),
        effect_ids=(1,),
    )
    object.__setattr__(registry, "routes", registry.routes + (ssp_route,))
    occurrences = list(binding.transform_route_occurrences)
    unavailable_count = 1
    if omit_present_ssp:
        object.__setattr__(
            binding,
            "_transform_input_rows",
            binding._transform_input_rows[:1],
        )
        object.__setattr__(binding, "transform_input_count", 1)
        occurrences[0] = (3, 0, 0x1000, None, False)
        unavailable_count += 1
    occurrences.append((4, 1, None, None, False))
    object.__setattr__(binding, "transform_route_occurrences", tuple(occurrences))
    object.__setattr__(binding, "transform_route_occurrence_count", 2)
    object.__setattr__(
        binding,
        "unavailable_ssp_effect_occurrence_count",
        unavailable_count,
    )


def test_runtime_effect_program_maps_and_replays_same_carrier_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    program = build_same_carrier_runtime_effect_program(*sources)

    assert isinstance(program, SameCarrierRuntimeEffectProgram)
    assert program.same_carrier_i3m_i3p_bound is True
    assert program.runtime_effect_addresses_bound is True
    assert program.ordered_transform_occurrences_evaluated is True
    assert program.complete_ssp_occurrences_evaluated is True
    assert program.occurrence_count == 2
    assert program.rsp_evaluated_occurrence_count == 1
    assert program.ssp_evaluated_occurrence_count == 1
    row = program.ordered_occurrences()[0]
    assert row.runtime_address == 0x401001
    assert row.stack_effect_index == 1
    assert row.pre_rsp == 0x1008
    assert row.post_rsp == 0x1000
    ssp_row = program.ordered_occurrences()[1]
    assert ssp_row.runtime_address == 0x401005
    assert ssp_row.stack_effect_index == 2
    assert ssp_row.post_ssp == 0x2010
    assert program.verifier_authority is False
    assert program.rollout_authority is False
    assert program.digest() == program.program_sha256
    assert program.program_sha256 == (
        "ad647d6551b85064c99dde552b7930277e116af3d18b91c769debe4e935e7862"
    )
    payload = program.canonical_payload()
    assert payload["schema_version"] == 1
    assert "registry_coverage_complete" not in payload["flags"]
    assert "transform_registry_route_count" not in payload["counts"]
    assert "carrier_observed_transform_route_count" not in payload["counts"]
    assert (
        "coverage_only_unevaluated_transform_route_count"
        not in payload["counts"]
    )

    summary = same_carrier_pre_root_input_summary(*sources[2:])
    assert summary["same_carrier_i3m_i3p_bound"] is True
    assert summary["evidence_carrier_sha256"] == _digest("carrier")
    assert summary["verifier_authority"] is False
    assert summary["schema_version"] == 1
    assert summary["input_set_sha256"] == (
        "25e834b1f1f4db2c090166164b10e87568fb36cb3d2ee7041fdd42f6018ad493"
    )
    assert "registry_coverage_complete" not in summary

    object.__setattr__(row, "post_rsp", 0x1001)
    assert program.ordered_occurrences()[0].post_rsp == 0x1000


def test_runtime_effect_program_marks_coverage_backed_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)

    program = build_same_carrier_runtime_effect_program(*sources)
    payload = program.canonical_payload()
    summary = same_carrier_pre_root_input_summary(*sources[2:])

    assert program.registry_coverage_complete is False
    assert payload["schema_version"] == 3
    assert payload["backend"] == (
        "same-carrier-coverage-runtime-effect-program-x86_64-v3"
    )
    assert payload["flags"]["registry_coverage_complete"] is False
    assert program.program_sha256 == (
        "82703b34b696b3ba5daeeac27b561b0d294887e7ee24288e66e7ef2d9a05b1a9"
    )
    assert payload["flags"]["counted_aggregate_evolution_bound"] is True
    assert (
        payload["flags"]["counted_source_instruction_execution_bound"]
        is True
    )
    assert payload["flags"]["counted_repeat_counts_bound"] is True
    assert (
        payload["flags"]["counted_aggregate_body_effects_evaluated"]
        is False
    )
    assert payload["counts"]["counted_occurrence_count"] == 0
    assert payload["counts"]["counted_iteration_count"] == 0
    assert payload["counts"]["transform_registry_route_count"] == 1
    assert payload["counts"]["carrier_observed_transform_route_count"] == 1
    assert (
        payload["counts"]["coverage_only_unevaluated_transform_route_count"]
        == 0
    )
    assert payload["coverage_index_binding"] == {
        "coverage_site_graph_sha256": sources[2].site_graph_sha256,
        "decoder_policy_sha256": sources[3].decoder_policy_sha256,
        "decoder_seal_sha256": sources[3].decoder_seal_sha256,
        "evidence_carrier_sha256": sources[2].evidence_carrier_sha256,
        "load_biases_sha256": sources[3].load_biases_sha256,
        "path_binding_sha256": sources[2].path_binding_sha256,
        "runtime_object_seal_sha256": sources[3].runtime_object_seal_sha256,
        "transform_registry_sha256": sources[1].registry_sha256,
    }
    assert summary["schema_version"] == 2
    assert summary["registry_coverage_complete"] is False
    assert summary["input_set_sha256"] == (
        "3242206abee7a2770952a6190d7e289b5f3e93a3e84445402bd4fa0a89fc8449"
    )
    private_row = program._rows[0]
    object.__setattr__(private_row, "post_rsp", 0x1001)
    with pytest.raises(RuntimeEffectProgramError, match="program state is stale"):
        program.canonical_payload()


def test_runtime_effect_program_reports_partial_transform_route_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)
    registry = sources[1]
    registry_route = registry.routes[0]
    object.__setattr__(registry, "routes", (registry_route, registry_route))

    program = build_same_carrier_runtime_effect_program(*sources)
    payload = program.canonical_payload()

    assert program.transform_registry_route_count == 2
    assert program.carrier_observed_transform_route_count == 1
    assert program.coverage_only_unevaluated_transform_route_count == 1
    assert payload["counts"]["transform_registry_route_count"] == 2
    assert payload["counts"]["carrier_observed_transform_route_count"] == 1
    assert (
        payload["counts"]["coverage_only_unevaluated_transform_route_count"]
        == 1
    )

    object.__setattr__(
        program,
        "coverage_only_unevaluated_transform_route_count",
        0,
    )
    with pytest.raises(RuntimeEffectProgramError, match="program state is stale"):
        program.canonical_payload()


def test_runtime_effect_program_rejects_route_coverage_source_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)
    program = build_same_carrier_runtime_effect_program(*sources)
    registry = sources[1]
    object.__setattr__(registry, "routes", registry.routes + (registry.routes[0],))

    with pytest.raises(RuntimeEffectProgramError, match="program state is stale"):
        program.canonical_payload()


def test_runtime_effect_program_build_revalidates_coverage_index_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)
    collector = sources[0].coverage_collector_inputs()
    calls = {"collector": 0, "canonical": 0}

    def collector_inputs(
        self: CoverageRuntimeDecoderBlockIndex,
        deadline_monotonic: float | None = None,
    ) -> CoverageRuntimeCollectorBinding:
        del self, deadline_monotonic
        calls["collector"] += 1
        return collector

    def canonical_bytes(
        self: CoverageRuntimeDecoderBlockIndex,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        del self, deadline_monotonic
        calls["canonical"] += 1
        return b"coverage-index"

    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "coverage_collector_inputs",
        collector_inputs,
    )
    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "canonical_bytes",
        canonical_bytes,
    )

    build_same_carrier_runtime_effect_program(*sources)

    assert calls == {"collector": 1, "canonical": 1}


def test_runtime_effect_program_requires_matching_index_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    for binding in sources[2:]:
        object.__setattr__(binding, "registry_coverage_complete", False)
    with pytest.raises(RuntimeEffectProgramError, match="exact coverage block index"):
        build_same_carrier_runtime_effect_program(*sources)

    sources = _coverage_sources(monkeypatch)
    for binding in sources[2:]:
        object.__setattr__(binding, "registry_coverage_complete", True)
    with pytest.raises(RuntimeEffectProgramError, match="exact complete block index"):
        build_same_carrier_runtime_effect_program(*sources)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("schema_version", 99),
        ("backend", "wrong"),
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
def test_runtime_effect_program_rejects_coverage_index_contract_mutation(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    sources = _coverage_sources(monkeypatch)
    object.__setattr__(sources[0], field, value)
    with pytest.raises(RuntimeEffectProgramError, match="contract differs"):
        build_same_carrier_runtime_effect_program(*sources)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("counted_evolution_bound", False),
        ("exact_boundary_registers_bound", False),
        ("runtime_counted_values_observed", False),
        ("counted_path_ids", (1,)),
    ),
)
def test_runtime_effect_program_rejects_counted_aggregate_binding_drift(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    sources = _coverage_sources(monkeypatch)
    object.__setattr__(sources[5], field, value)
    with pytest.raises(
        RuntimeEffectProgramError,
        match="counted aggregate cross-binding differs",
    ):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_accepts_saved_counted_path_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)
    object.__setattr__(sources[0], "counted_path_ids", (1, 2))
    object.__setattr__(sources[5], "counted_path_ids", (2,))
    object.__setattr__(sources[5], "counted_occurrence_count", 1)
    object.__setattr__(sources[5], "counted_iteration_count", 47)

    program = build_same_carrier_runtime_effect_program(*sources)
    payload = program.canonical_payload()

    assert payload["counts"]["counted_occurrence_count"] == 1
    assert payload["counts"]["counted_iteration_count"] == 47
    assert payload["flags"]["counted_repeat_counts_bound"] is True
    assert (
        payload["flags"]["counted_aggregate_body_effects_evaluated"]
        is False
    )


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
def test_runtime_effect_program_rejects_coverage_index_cross_splice(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    sources = _coverage_sources(monkeypatch)
    object.__setattr__(sources[0], field, _digest("other"))
    with pytest.raises(RuntimeEffectProgramError, match="cross-binding differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_rejects_coverage_collector_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _coverage_sources(monkeypatch)
    collector = sources[0].coverage_collector_inputs()._replace(
        decoder_seal_sha256=_digest("other")
    )
    monkeypatch.setattr(
        CoverageRuntimeDecoderBlockIndex,
        "coverage_collector_inputs",
        lambda self, deadline_monotonic=None: collector,
    )
    with pytest.raises(RuntimeEffectProgramError, match="cross-binding differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_rejects_cross_carrier_and_result_forgery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    r13_binding = sources[4]
    object.__setattr__(r13_binding, "evidence_carrier_sha256", _digest("other"))
    with pytest.raises(RuntimeEffectProgramError, match="cross-binding differs"):
        build_same_carrier_runtime_effect_program(*sources)

    sources = _sources(monkeypatch)
    transform_binding = sources[2]
    row = transform_binding._transform_input_rows[0]
    object.__setattr__(row, "post_rsp", 0x1001)
    with pytest.raises(RuntimeEffectProgramError, match="RSP result differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_preserves_unavailable_ssp_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    transform_binding = sources[2]
    object.__setattr__(
        transform_binding,
        "_transform_input_rows",
        transform_binding._transform_input_rows[:1],
    )
    object.__setattr__(transform_binding, "transform_input_count", 1)
    object.__setattr__(
        transform_binding,
        "transform_route_occurrences",
        ((3, 0, 0x1000, None, False),),
    )
    object.__setattr__(
        transform_binding,
        "unavailable_ssp_effect_occurrence_count",
        1,
    )

    program = build_same_carrier_runtime_effect_program(*sources)

    assert program.occurrence_count == 1
    assert program.rsp_evaluated_occurrence_count == 1
    assert program.ssp_evaluated_occurrence_count == 0
    assert program.unavailable_ssp_effect_occurrence_count == 1
    assert program.complete_ssp_occurrences_evaluated is False
    assert program.non_authoritative is True


@pytest.mark.parametrize("coverage_mode", (False, True), ids=("complete", "coverage"))
@pytest.mark.parametrize("omit_present_ssp", (False, True))
def test_runtime_effect_program_accepts_all_unavailable_ssp_occurrence(
    monkeypatch: pytest.MonkeyPatch,
    coverage_mode: bool,
    omit_present_ssp: bool,
) -> None:
    sources = (
        _coverage_sources(monkeypatch)
        if coverage_mode
        else _sources(monkeypatch)
    )
    _add_all_unavailable_ssp_occurrence(
        sources,
        omit_present_ssp=omit_present_ssp,
    )

    program = build_same_carrier_runtime_effect_program(*sources)

    expected_unavailable = 2 if omit_present_ssp else 1
    assert program.route_occurrence_count == 2
    assert program.occurrence_count == (1 if omit_present_ssp else 2)
    assert program.unavailable_ssp_effect_occurrence_count == expected_unavailable
    assert program.complete_ssp_occurrences_evaluated is False
    assert program.carrier_observed_transform_route_count == 2
    if coverage_mode:
        assert program.coverage_only_unevaluated_transform_route_count == 0


def test_runtime_effect_program_rejects_missing_rsp_occurrence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    binding = sources[2]
    object.__setattr__(binding, "_transform_input_rows", ())
    object.__setattr__(binding, "transform_input_count", 0)
    object.__setattr__(binding, "unavailable_ssp_effect_occurrence_count", 2)

    with pytest.raises(RuntimeEffectProgramError, match="missing occurrence omitted RSP"):
        build_same_carrier_runtime_effect_program(*sources)


@pytest.mark.parametrize(
    "boundary",
    (
        (0x1000, None, False),
        (None, 0x2000, True),
        (None, None, True),
    ),
)
def test_runtime_effect_program_rejects_malformed_missing_ssp_boundary(
    monkeypatch: pytest.MonkeyPatch,
    boundary: tuple[int | None, int | None, bool],
) -> None:
    sources = _coverage_sources(monkeypatch)
    _add_all_unavailable_ssp_occurrence(sources)
    binding = sources[2]
    object.__setattr__(
        binding,
        "transform_route_occurrences",
        (binding.transform_route_occurrences[0], (4, 1, *boundary)),
    )

    with pytest.raises(RuntimeEffectProgramError, match="SSP occurrence boundary"):
        build_same_carrier_runtime_effect_program(*sources)


@pytest.mark.parametrize("forged_count", (0, 2, True))
def test_runtime_effect_program_rejects_unavailable_ssp_count_forgery(
    monkeypatch: pytest.MonkeyPatch,
    forged_count: object,
) -> None:
    sources = _coverage_sources(monkeypatch)
    _add_all_unavailable_ssp_occurrence(sources)
    object.__setattr__(
        sources[2],
        "unavailable_ssp_effect_occurrence_count",
        forged_count,
    )

    with pytest.raises(RuntimeEffectProgramError, match="SSP occurrence count differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_rejects_input_row_outside_occurrences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    object.__setattr__(sources[2]._transform_input_rows[0], "ordinal", 4)

    with pytest.raises(RuntimeEffectProgramError, match="occurrence coverage differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_rejects_registry_and_runtime_splices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    registry = sources[1]
    object.__setattr__(registry, "object_identities", ((0, "/other", _digest("object")),))
    with pytest.raises(RuntimeEffectProgramError, match="registry or object seal"):
        build_same_carrier_runtime_effect_program(*sources)

    sources = _sources(monkeypatch)
    runtime_index = sources[0]
    effect = runtime_index.stack_effects[1]
    object.__setattr__(effect, "rsp_transform", ExactRspTransform.fixed(-8))
    with pytest.raises(RuntimeEffectProgramError, match="transform differs"):
        build_same_carrier_runtime_effect_program(*sources)


def test_runtime_effect_program_requires_exact_builder_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources(monkeypatch)
    with pytest.raises(TypeError, match="exact block index"):
        build_same_carrier_runtime_effect_program(object(), *sources[1:])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="builder-minted"):
        SameCarrierRuntimeEffectProgram(
            object(),
            runtime_index=sources[0],
            transform_registry=sources[1],
            transform_binding=sources[2],
            return_binding=sources[3],
            r13_binding=sources[4],
            counted_binding=sources[5],
            indirect_binding=sources[6],
            collector=sources[0].collector_snapshot_inputs(),
            rows=(),
            rsp_evaluated=0,
            ssp_evaluated=0,
        )
