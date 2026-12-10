"""Join one same-carrier pre-root input set to an ordered runtime program.

This module performs pure replay only.  It maps I3M instruction-local inputs
onto the exact I3V runtime effect rows, re-evaluates every available transform
in observed route order, and cross-binds the I3N1/I3N2/I3O/I3P evidence from
the identical external carrier.  It does not read or resume a process, mint a
collector snapshot, establish confinement, or grant verifier/rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import NoReturn

from .forward_edge_pre_root_counted import PreRootCountedEvolutionBinding
from .forward_edge_pre_root_indirect import PreRootIndirectTargetBinding
from .forward_edge_pre_root_path import (
    PreRootReturnWordBinding,
    PreRootTransformCaptureRegistry,
    PreRootTransformInputBinding,
    PreRootTransformInputRow,
)
from .forward_edge_pre_root_r13 import PreRootR13EvolutionBinding
from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
)
from .forward_edge_runtime_block_index import (
    COVERAGE_BACKEND as COVERAGE_INDEX_BACKEND,
    COVERAGE_SCHEMA_VERSION as COVERAGE_INDEX_SCHEMA_VERSION,
    CoverageRuntimeCollectorBinding,
    CoverageRuntimeDecoderBlockIndex,
    DYNAMIC_SCHEMA_VERSION,
    RuntimeBlockIndexError,
    RuntimeCollectorBinding,
    RuntimeDecoderBlock,
    RuntimeDecoderBlockIndex,
    RuntimeStackEffect,
)


SCHEMA_VERSION = 1
BACKEND = "same-carrier-runtime-effect-program-x86_64-v1"
COVERAGE_SCHEMA_VERSION = 3
COVERAGE_BACKEND = "same-carrier-coverage-runtime-effect-program-x86_64-v3"
INPUT_SET_SCHEMA_VERSION = 1
INPUT_SET_BACKEND = "same-carrier-pre-root-input-set-x86_64-v1"
INPUT_SET_COVERAGE_SCHEMA_VERSION = 2
INPUT_SET_COVERAGE_BACKEND = "same-carrier-coverage-pre-root-input-set-x86_64-v2"
MAX_CANONICAL_BYTES = 64 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()


class RuntimeEffectProgramError(RuntimeError):
    """One exact same-carrier runtime effect program cannot be established."""


def _canonical_bytes(value: object, label: str) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise RuntimeEffectProgramError(
            f"runtime effect {label} is not canonical JSON"
        ) from exc
    if len(encoded) > MAX_CANONICAL_BYTES:
        raise RuntimeEffectProgramError(
            f"runtime effect {label} exceeds hard byte capacity"
        )
    return encoded


def _payload_digest(value: object, label: str) -> str:
    return hashlib.sha256(_canonical_bytes(value, label)).hexdigest()


def _uint64_add(value: int, delta: int, label: str) -> int:
    if (
        type(value) is not int
        or not 0 <= value <= _UINT64_MAX
        or type(delta) is not int
    ):
        raise RuntimeEffectProgramError(f"runtime effect {label} is malformed")
    result = value + delta
    if not 0 <= result <= _UINT64_MAX:
        raise RuntimeEffectProgramError(f"runtime effect {label} overflows")
    return result


@dataclass(frozen=True, order=True, slots=True)
class RuntimeTransformOccurrence:
    """One I3W transform occurrence resolved to its exact I3V effect row."""

    ordinal: int
    route_id: int
    input_index: int
    effect_id: int
    runtime_address: int
    stack_effect_index: int
    pre_rsp: int
    post_rsp: int
    pre_ssp: int
    post_ssp: int
    pre_ssp_available: bool
    post_ssp_available: bool
    pre_register_value: int
    post_register_value: int
    memory_address: int
    memory_value: int
    memory_available: bool

    def __post_init__(self) -> None:
        identifiers = (
            self.ordinal,
            self.route_id,
            self.input_index,
            self.effect_id,
            self.stack_effect_index,
        )
        values = (
            self.runtime_address,
            self.pre_rsp,
            self.post_rsp,
            self.pre_ssp,
            self.post_ssp,
            self.pre_register_value,
            self.post_register_value,
            self.memory_address,
            self.memory_value,
        )
        if (
            any(type(value) is not int or value < 0 for value in identifiers)
            or any(
                type(value) is not int or not 0 <= value <= _UINT64_MAX
                for value in values
            )
            or self.runtime_address == 0
            or any(
                type(value) is not bool
                for value in (
                    self.pre_ssp_available,
                    self.post_ssp_available,
                    self.memory_available,
                )
            )
        ):
            raise ValueError("runtime transform occurrence is malformed")

    @classmethod
    def from_input(
        cls,
        row: PreRootTransformInputRow,
        *,
        runtime_address: int,
        stack_effect_index: int,
    ) -> RuntimeTransformOccurrence:
        if type(row) is not PreRootTransformInputRow:
            raise TypeError("runtime transform input row has the wrong exact type")
        return cls(
            row.ordinal,
            row.route_id,
            row.input_index,
            row.effect_id,
            runtime_address,
            stack_effect_index,
            row.pre_rsp,
            row.post_rsp,
            row.pre_ssp,
            row.post_ssp,
            row.pre_ssp_available,
            row.post_ssp_available,
            row.pre_register_value,
            row.post_register_value,
            row.memory_address,
            row.memory_value,
            row.memory_available,
        )

    def canonical_payload(self) -> list[object]:
        self.__post_init__()
        return [
            self.ordinal,
            self.route_id,
            self.input_index,
            self.effect_id,
            self.runtime_address,
            self.stack_effect_index,
            self.pre_rsp,
            self.post_rsp,
            self.pre_ssp,
            self.post_ssp,
            self.pre_ssp_available,
            self.post_ssp_available,
            self.pre_register_value,
            self.post_register_value,
            self.memory_address,
            self.memory_value,
            self.memory_available,
        ]


def _apply_rsp(
    effect: RuntimeStackEffect,
    row: PreRootTransformInputRow,
) -> int:
    transform = effect.rsp_transform
    try:
        if type(transform) is ExactRspTransform:
            result = transform.apply(row.pre_rsp)
        elif type(transform) is ExactRegisterRspTransform:
            result = transform.apply(row.pre_register_value)
        elif type(transform) is ExactDynamicRspTransform:
            registers = {transform.source_register: row.pre_register_value}
            memory_value = row.memory_value if row.memory_available else None
            result = transform.apply(
                row.pre_rsp,
                registers,
                memory_value=memory_value,
            )
        else:
            raise RuntimeEffectProgramError(
                "runtime effect RSP transform type differs"
            )
    except (KeyError, ValueError) as exc:
        raise RuntimeEffectProgramError(
            "runtime effect RSP transform input is stale"
        ) from exc
    if result != row.post_rsp:
        raise RuntimeEffectProgramError("runtime effect RSP result differs")
    return result


def _apply_ssp(
    effect: RuntimeStackEffect,
    row: PreRootTransformInputRow,
) -> int:
    transform = effect.ssp_transform
    if type(transform) is not ExactSspTransform:
        raise RuntimeEffectProgramError("runtime effect SSP transform type differs")
    if row.pre_ssp_available is not True or row.post_ssp_available is not True:
        raise RuntimeEffectProgramError("runtime effect SSP availability differs")
    try:
        result = transform.apply(row.pre_ssp, row.pre_register_value)
    except ValueError as exc:
        raise RuntimeEffectProgramError(
            "runtime effect SSP transform input is stale"
        ) from exc
    if result != row.post_ssp:
        raise RuntimeEffectProgramError("runtime effect SSP result differs")
    return result


def _validate_cross_bindings(
    transform_binding: PreRootTransformInputBinding,
    return_binding: PreRootReturnWordBinding,
    r13_binding: PreRootR13EvolutionBinding,
    counted_binding: PreRootCountedEvolutionBinding,
    indirect_binding: PreRootIndirectTargetBinding,
) -> tuple[str, str, int, str]:
    expected_types = (
        (transform_binding, PreRootTransformInputBinding),
        (return_binding, PreRootReturnWordBinding),
        (r13_binding, PreRootR13EvolutionBinding),
        (counted_binding, PreRootCountedEvolutionBinding),
        (indirect_binding, PreRootIndirectTargetBinding),
    )
    if any(type(value) is not expected for value, expected in expected_types):
        raise TypeError("runtime effect binding has the wrong exact type")
    for value, _expected in expected_types:
        value.canonical_payload()
    carrier = transform_binding.evidence_carrier_sha256
    site_graph = transform_binding.site_graph_sha256
    path_binding = transform_binding.path_binding_sha256
    history = transform_binding.history_normalized_sequence_sha256
    row_count = transform_binding.history_row_count
    registry_coverage_complete = transform_binding.registry_coverage_complete
    if (
        any(
            value.evidence_carrier_sha256 != carrier
            for value in (
                return_binding,
                r13_binding,
                counted_binding,
                indirect_binding,
            )
        )
        or any(
            value.site_graph_sha256 != site_graph
            or value.path_binding_sha256 != path_binding
            or value.history_normalized_sequence_sha256 != history
            or value.history_row_count != row_count
            for value in (
                return_binding,
                r13_binding,
                counted_binding,
                indirect_binding,
            )
        )
        or return_binding.transform_input_binding_sha256
        != transform_binding.binding_sha256
        or len({
            return_binding.history_raw_transcript_sha256,
            r13_binding.history_raw_transcript_sha256,
            counted_binding.history_raw_transcript_sha256,
            indirect_binding.history_raw_transcript_sha256,
        }) != 1
        or return_binding.decoder_policy_sha256
        != indirect_binding.decoder_policy_sha256
        or return_binding.decoder_seal_sha256
        != indirect_binding.decoder_seal_sha256
        or return_binding.runtime_object_seal_sha256
        != indirect_binding.runtime_object_seal_sha256
        or return_binding.load_biases_sha256
        != indirect_binding.load_biases_sha256
        or any(
            value.registry_coverage_complete
            is not registry_coverage_complete
            for value in (
                return_binding,
                r13_binding,
                counted_binding,
                indirect_binding,
            )
        )
    ):
        raise RuntimeEffectProgramError(
            "runtime effect same-carrier cross-binding differs"
        )
    return (
        carrier,
        history,
        row_count,
        return_binding.history_raw_transcript_sha256,
    )


def same_carrier_pre_root_input_summary(
    transform_binding: PreRootTransformInputBinding,
    return_binding: PreRootReturnWordBinding,
    r13_binding: PreRootR13EvolutionBinding,
    counted_binding: PreRootCountedEvolutionBinding,
    indirect_binding: PreRootIndirectTargetBinding,
) -> dict[str, object]:
    """Return a canonical non-authoritative summary of one I3M-I3P carrier."""
    carrier, history, row_count, raw_history = _validate_cross_bindings(
        transform_binding,
        return_binding,
        r13_binding,
        counted_binding,
        indirect_binding,
    )
    payload: dict[str, object] = {
        "backend": (
            INPUT_SET_BACKEND
            if transform_binding.registry_coverage_complete
            else INPUT_SET_COVERAGE_BACKEND
        ),
        "binding_sha256s": {
            "counted": counted_binding.binding_sha256,
            "indirect": indirect_binding.binding_sha256,
            "r13": r13_binding.binding_sha256,
            "return": return_binding.binding_sha256,
            "transform": transform_binding.binding_sha256,
        },
        "evidence_carrier_sha256": carrier,
        "history_normalized_sequence_sha256": history,
        "history_raw_transcript_sha256": raw_history,
        "history_row_count": row_count,
        "non_authoritative": True,
        "rollout_authority": False,
        "same_carrier_i3m_i3p_bound": True,
        "schema_version": (
            INPUT_SET_SCHEMA_VERSION
            if transform_binding.registry_coverage_complete
            else INPUT_SET_COVERAGE_SCHEMA_VERSION
        ),
        "verifier_authority": False,
    }
    if not transform_binding.registry_coverage_complete:
        payload["registry_coverage_complete"] = False
    payload["input_set_sha256"] = _payload_digest(payload, "input set")
    return payload


def _validate_runtime_sources(
    runtime_index: RuntimeDecoderBlockIndex | CoverageRuntimeDecoderBlockIndex,
    transform_registry: PreRootTransformCaptureRegistry,
    transform_binding: PreRootTransformInputBinding,
    return_binding: PreRootReturnWordBinding,
    r13_binding: PreRootR13EvolutionBinding,
    counted_binding: PreRootCountedEvolutionBinding,
    indirect_binding: PreRootIndirectTargetBinding,
) -> tuple[
    RuntimeCollectorBinding | CoverageRuntimeCollectorBinding,
    tuple[RuntimeTransformOccurrence, ...],
    int,
    int,
]:
    if type(runtime_index) not in {
        RuntimeDecoderBlockIndex,
        CoverageRuntimeDecoderBlockIndex,
    }:
        raise TypeError("runtime effect program requires an exact block index")
    if type(transform_registry) is not PreRootTransformCaptureRegistry:
        raise TypeError("runtime effect program requires an exact transform registry")
    carrier, history, row_count, _raw_history = _validate_cross_bindings(
        transform_binding,
        return_binding,
        r13_binding,
        counted_binding,
        indirect_binding,
    )
    coverage_mode = transform_binding.registry_coverage_complete is False
    if coverage_mode:
        if type(runtime_index) is not CoverageRuntimeDecoderBlockIndex:
            raise RuntimeEffectProgramError(
                "coverage bindings require one exact coverage block index"
            )
        if (
            runtime_index.schema_version != COVERAGE_INDEX_SCHEMA_VERSION
            or runtime_index.backend != COVERAGE_INDEX_BACKEND
            or runtime_index.observed_coverage_graph_bound is not True
            or runtime_index.observed_route_transitions_bound is not True
            or runtime_index.counted_aggregate_roles_bound is not True
            or runtime_index.counted_aggregate_body_decoded is not False
            or runtime_index.counted_aggregate_successor_closure_complete
            is not False
            or runtime_index.counted_repeat_counts_bound is not False
            or runtime_index.registry_coverage_complete is not False
            or runtime_index.complete_runtime_graph_bound is not False
            or runtime_index.instruction_byte_checks_bound is not True
            or runtime_index.typed_stack_effects_bound is not True
            or runtime_index.ordered_stack_effect_program_bound is not True
            or runtime_index.terminator_successor_closure_complete is not False
            or runtime_index.terminator_transitions_bound is not False
            or runtime_index.live_collector_provenance_bound is not False
            or runtime_index.gap_free_history is not False
            or runtime_index.confinement_complete is not False
            or runtime_index.non_authoritative is not True
            or runtime_index.verifier_authority is not False
            or runtime_index.rollout_authority is not False
        ):
            raise RuntimeEffectProgramError(
                "runtime effect coverage block-index contract differs"
            )
        if (
            counted_binding.counted_evolution_bound is not True
            or counted_binding.exact_boundary_registers_bound is not True
            or counted_binding.runtime_counted_values_observed is not True
            or type(counted_binding.counted_path_ids) is not tuple
            or counted_binding.counted_path_ids
            != tuple(sorted(set(counted_binding.counted_path_ids)))
            or not set(counted_binding.counted_path_ids).issubset(
                runtime_index.counted_path_ids
            )
        ):
            raise RuntimeEffectProgramError(
                "runtime effect counted aggregate cross-binding differs"
            )
    else:
        if type(runtime_index) is not RuntimeDecoderBlockIndex:
            raise RuntimeEffectProgramError(
                "complete bindings require one exact complete block index"
            )
        if (
            runtime_index.schema_version != DYNAMIC_SCHEMA_VERSION
            or runtime_index.ordered_stack_effect_program_bound is not True
        ):
            raise RuntimeEffectProgramError(
                "runtime effect program requires one ordered typed block index"
            )
    try:
        collector = (
            runtime_index.coverage_collector_inputs()
            if coverage_mode
            else runtime_index.collector_snapshot_inputs()
        )
    except RuntimeBlockIndexError as exc:
        raise RuntimeEffectProgramError(
            "runtime effect block index is stale"
        ) from exc
    transform_registry.canonical_payload()
    del carrier, history, row_count
    if coverage_mode:
        if type(collector) is not CoverageRuntimeCollectorBinding:
            raise RuntimeEffectProgramError(
                "runtime effect coverage collector has the wrong exact type"
            )
        if (
            runtime_index.coverage_site_graph_sha256
            != transform_binding.site_graph_sha256
            or runtime_index.path_binding_sha256
            != transform_binding.path_binding_sha256
            or runtime_index.transform_registry_sha256
            != transform_registry.registry_sha256
            or runtime_index.evidence_carrier_sha256
            != transform_binding.evidence_carrier_sha256
            or runtime_index.decoder_policy_sha256
            != return_binding.decoder_policy_sha256
            or runtime_index.decoder_seal_sha256
            != return_binding.decoder_seal_sha256
            or runtime_index.runtime_object_seal_sha256
            != return_binding.runtime_object_seal_sha256
            or runtime_index.load_biases_sha256
            != return_binding.load_biases_sha256
            or collector.coverage_site_graph_sha256
            != runtime_index.coverage_site_graph_sha256
            or collector.path_binding_sha256 != runtime_index.path_binding_sha256
            or collector.transform_registry_sha256
            != runtime_index.transform_registry_sha256
            or collector.evidence_carrier_sha256
            != runtime_index.evidence_carrier_sha256
            or collector.decoder_policy_sha256
            != runtime_index.decoder_policy_sha256
            or collector.decoder_seal_sha256
            != runtime_index.decoder_seal_sha256
            or collector.runtime_object_seal_sha256
            != runtime_index.runtime_object_seal_sha256
            or collector.load_biases_sha256 != runtime_index.load_biases_sha256
        ):
            raise RuntimeEffectProgramError(
                "runtime effect coverage index cross-binding differs"
            )
    elif type(collector) is not RuntimeCollectorBinding:
        raise RuntimeEffectProgramError(
            "runtime effect complete collector has the wrong exact type"
        )
    if (
        transform_registry.site_graph_sha256
        != transform_binding.site_graph_sha256
        or transform_registry.path_binding_sha256
        != transform_binding.path_binding_sha256
        or transform_registry.registry_sha256
        != transform_binding.transform_registry_sha256
        or transform_registry.object_identities
        != tuple(
            (index, path, sha256)
            for index, (path, sha256) in enumerate(
                zip(
                    collector.object_paths,
                    collector.object_sha256s,
                    strict=True,
                )
            )
        )
        or collector.runtime_object_seal_sha256
        != return_binding.runtime_object_seal_sha256
    ):
        raise RuntimeEffectProgramError(
            "runtime effect registry or object seal differs"
        )
    load_rows = [list(row) for row in collector.load_biases]
    if _payload_digest(load_rows, "load biases") != return_binding.load_biases_sha256:
        raise RuntimeEffectProgramError("runtime effect load biases differ")
    biases = dict(collector.load_biases)
    stack_effects = runtime_index.stack_effects
    blocks = runtime_index.blocks
    runtime_effect_by_address = {
        effect.runtime_address: (index, effect)
        for index, effect in enumerate(stack_effects)
    }
    if len(runtime_effect_by_address) != len(stack_effects):
        raise RuntimeEffectProgramError("runtime effect table has duplicate addresses")
    block_by_effect_index: dict[int, RuntimeDecoderBlock] = {}
    for block in blocks:
        first = block.first_instruction_index
        program = stack_effects[first:first + block.instruction_count]
        if len(program) != block.instruction_count:
            raise RuntimeEffectProgramError("runtime effect block program is stale")
        for offset, effect in enumerate(program):
            effect_index = first + offset
            if (
                stack_effects[effect_index] is not effect
                or effect_index in block_by_effect_index
            ):
                raise RuntimeEffectProgramError(
                    "runtime effect block slice is cross-spliced"
                )
            block_by_effect_index[effect_index] = block
    if set(block_by_effect_index) != set(range(len(stack_effects))):
        raise RuntimeEffectProgramError("runtime effect block coverage differs")

    mapped_effects: dict[int, tuple[int, int, RuntimeStackEffect]] = {}
    effect_id_by_location = {
        effect.location: effect_id
        for effect_id, effect in enumerate(transform_registry.effects)
    }
    for effect_id, source_effect in enumerate(transform_registry.effects):
        bias = biases.get(source_effect.location.object_index)
        if (
            type(bias) is not int
            or source_effect.location.virtual_address > _UINT64_MAX - bias
        ):
            raise RuntimeEffectProgramError(
                "runtime effect object-relative address is malformed"
            )
        runtime_address = bias + source_effect.location.virtual_address
        found = runtime_effect_by_address.get(runtime_address)
        if found is None:
            raise RuntimeEffectProgramError(
                "runtime effect registry site is absent from I3V"
            )
        effect_index, runtime_effect = found
        if (
            source_effect.rsp_transform != runtime_effect.rsp_transform
            or source_effect.ssp_transform != runtime_effect.ssp_transform
            or runtime_effect.stack_delta is not None
        ):
            raise RuntimeEffectProgramError(
                "runtime effect registry transform differs from I3V"
            )
        mapped_effects[effect_id] = (
            runtime_address,
            effect_index,
            runtime_effect,
        )

    source_rows = transform_binding.ordered_transform_inputs()
    rows_by_route: dict[tuple[int, int], list[PreRootTransformInputRow]] = {}
    for row in source_rows:
        rows_by_route.setdefault((row.ordinal, row.route_id), []).append(row)
    occurrences = transform_binding.transform_route_occurrences
    if (
        type(occurrences) is not tuple
        or not occurrences
        or type(transform_binding.transform_route_occurrence_count) is not int
        or transform_binding.transform_route_occurrence_count != len(occurrences)
        or any(
            type(row) is not tuple
            or len(row) != 5
            or type(row[0]) is not int
            or type(row[1]) is not int
            or type(row[4]) is not bool
            for row in occurrences
        )
    ):
        raise RuntimeEffectProgramError(
            "runtime effect occurrence table is malformed"
        )
    occurrence_by_key = {
        (row[0], row[1]): row for row in occurrences
    }
    if (
        len(occurrence_by_key) != len(occurrences)
        or occurrences != tuple(sorted(occurrences))
    ):
        raise RuntimeEffectProgramError(
            "runtime effect occurrence table is malformed"
        )
    expected_occurrences = set(occurrence_by_key)
    row_occurrences = set(rows_by_route)
    if not row_occurrences <= expected_occurrences:
        raise RuntimeEffectProgramError("runtime effect occurrence coverage differs")
    unavailable_ssp_effect_occurrences = 0
    for occurrence_key in sorted(expected_occurrences - row_occurrences):
        _ordinal, route_id = occurrence_key
        occurrence = occurrence_by_key[occurrence_key]
        if not 0 <= route_id < len(transform_registry.routes):
            raise RuntimeEffectProgramError("runtime effect route id is stale")
        route = transform_registry.routes[route_id]
        effect_ids = route.effect_ids
        if (
            type(effect_ids) is not tuple
            or not effect_ids
            or any(
                type(effect_id) is not int
                or not 0 <= effect_id < len(transform_registry.effects)
                or transform_registry.effects[effect_id].effect_kind != "ssp"
                for effect_id in effect_ids
            )
        ):
            raise RuntimeEffectProgramError(
                "runtime effect missing occurrence omitted RSP"
            )
        if occurrence[2:] != (None, None, False):
            raise RuntimeEffectProgramError(
                "runtime effect missing SSP occurrence boundary differs"
            )
        unavailable_ssp_effect_occurrences += len(effect_ids)

    results: list[RuntimeTransformOccurrence] = []
    rsp_evaluated = 0
    ssp_evaluated = 0
    for occurrence_key in sorted(rows_by_route):
        ordinal, route_id = occurrence_key
        if not 0 <= route_id < len(transform_registry.routes):
            raise RuntimeEffectProgramError("runtime effect route id is stale")
        route = transform_registry.routes[route_id]
        input_rows = rows_by_route[occurrence_key]
        if (
            input_rows != sorted(input_rows, key=lambda row: row.input_index)
            or [row.input_index for row in input_rows]
            != list(range(len(input_rows)))
        ):
            raise RuntimeEffectProgramError("runtime effect input order differs")
        try:
            effect_positions = [
                route.effect_ids.index(row.effect_id) for row in input_rows
            ]
        except ValueError as exc:
            raise RuntimeEffectProgramError(
                "runtime effect input is outside its route"
            ) from exc
        if effect_positions != sorted(effect_positions) or len(set(effect_positions)) != len(
            effect_positions
        ):
            raise RuntimeEffectProgramError("runtime effect route order differs")
        row_by_effect = {row.effect_id: row for row in input_rows}
        first_input_position = min(
            route.instruction_locations.index(
                transform_registry.effects[row.effect_id].location
            )
            for row in input_rows
        )
        rsp_state = input_rows[0].pre_rsp
        for position in range(first_input_position - 1, -1, -1):
            source_delta = route.instruction_rsp_deltas[position]
            location = route.instruction_locations[position]
            earlier_effect_id = effect_id_by_location.get(location)
            if source_delta is None:
                if earlier_effect_id is None:
                    raise RuntimeEffectProgramError(
                        "runtime effect RSP prefix is unresolved"
                    )
                earlier_effect = transform_registry.effects[earlier_effect_id]
                if earlier_effect.rsp_transform is not None:
                    raise RuntimeEffectProgramError(
                        "runtime effect RSP prefix lacks one input"
                    )
                source_delta = 0
            rsp_state = _uint64_add(
                rsp_state,
                -source_delta,
                "RSP prefix reconstruction",
            )
        ssp_state: int | None = None
        ssp_available = False
        route_effect_order: list[int] = []
        for position, location in enumerate(route.instruction_locations):
            bias = biases.get(location.object_index)
            if type(bias) is not int or location.virtual_address > _UINT64_MAX - bias:
                raise RuntimeEffectProgramError(
                    "runtime effect route address is malformed"
                )
            runtime_address = bias + location.virtual_address
            found = runtime_effect_by_address.get(runtime_address)
            if found is None:
                raise RuntimeEffectProgramError(
                    "runtime effect route instruction is absent from I3V"
                )
            effect_index, runtime_effect = found
            block = block_by_effect_index[effect_index]
            if (
                not block.first_instruction_index
                <= effect_index
                < block.first_instruction_index + block.instruction_count
                or runtime_effect is not stack_effects[effect_index]
            ):
                raise RuntimeEffectProgramError(
                    "runtime effect route left its I3V block program"
                )
            source_rsp_delta = route.instruction_rsp_deltas[position]
            source_ssp_delta = route.instruction_ssp_deltas[position]
            effect_id = effect_id_by_location.get(location)
            source_effect = (
                transform_registry.effects[effect_id]
                if effect_id is not None
                else None
            )
            input_row = row_by_effect.get(effect_id) if effect_id is not None else None
            if source_effect is None:
                if (
                    source_rsp_delta is None
                    or runtime_effect.stack_delta != source_rsp_delta
                    or runtime_effect.rsp_transform is not None
                    or runtime_effect.ssp_transform is not None
                ):
                    raise RuntimeEffectProgramError(
                        "runtime fixed effect differs from its route"
                    )
                rsp_state = _uint64_add(
                    rsp_state,
                    source_rsp_delta,
                    "ordered fixed RSP effect",
                )
            else:
                route_effect_order.append(effect_id)
                mapped_address, mapped_index, mapped_effect = mapped_effects[effect_id]
                if (
                    mapped_address != runtime_address
                    or mapped_index != effect_index
                    or mapped_effect is not runtime_effect
                ):
                    raise RuntimeEffectProgramError(
                        "runtime typed effect mapping is stale"
                    )
                if source_effect.rsp_transform is not None:
                    if (
                        source_rsp_delta is not None
                        or input_row is None
                        or input_row.pre_rsp != rsp_state
                    ):
                        raise RuntimeEffectProgramError(
                            "runtime ordered RSP input differs"
                        )
                    rsp_state = _apply_rsp(runtime_effect, input_row)
                else:
                    if (
                        source_rsp_delta != 0
                        or runtime_effect.ssp_transform is None
                    ):
                        raise RuntimeEffectProgramError(
                            "runtime ordered SSP effect differs"
                        )
                    if input_row is not None and (
                        input_row.pre_rsp != rsp_state
                        or input_row.post_rsp != rsp_state
                    ):
                        raise RuntimeEffectProgramError(
                            "runtime SSP row changed RSP"
                        )
            if source_ssp_delta is not None:
                if ssp_available:
                    assert ssp_state is not None
                    ssp_state = _uint64_add(
                        ssp_state,
                        source_ssp_delta,
                        "ordered fixed SSP effect",
                    )
                if input_row is not None and input_row.post_ssp_available:
                    if not ssp_available:
                        ssp_state = input_row.pre_ssp
                        ssp_available = input_row.pre_ssp_available
                    if (
                        ssp_available
                        and (
                            input_row.pre_ssp != ssp_state
                            or input_row.post_ssp != ssp_state
                        )
                    ):
                        raise RuntimeEffectProgramError(
                            "runtime fixed SSP continuity differs"
                        )
            else:
                if source_effect is None or source_effect.ssp_transform is None:
                    raise RuntimeEffectProgramError(
                        "runtime dynamic SSP route is stale"
                    )
                if input_row is None:
                    ssp_state = None
                    ssp_available = False
                else:
                    if ssp_available and input_row.pre_ssp != ssp_state:
                        raise RuntimeEffectProgramError(
                            "runtime ordered SSP input differs"
                        )
                    ssp_state = _apply_ssp(runtime_effect, input_row)
                    ssp_available = True
        if tuple(route_effect_order) != route.effect_ids:
            raise RuntimeEffectProgramError(
                "runtime effect route program order differs"
            )
        for row in input_rows:
            runtime_address, effect_index, runtime_effect = mapped_effects[
                row.effect_id
            ]
            block = block_by_effect_index[effect_index]
            if (
                not block.first_instruction_index
                <= effect_index
                < block.first_instruction_index + block.instruction_count
                or runtime_effect is not stack_effects[effect_index]
            ):
                raise RuntimeEffectProgramError(
                    "runtime effect occurrence left its I3V block program"
                )
            if runtime_effect.rsp_transform is not None:
                _apply_rsp(runtime_effect, row)
                rsp_evaluated += 1
            else:
                _apply_ssp(runtime_effect, row)
                ssp_evaluated += 1
            results.append(RuntimeTransformOccurrence.from_input(
                row,
                runtime_address=runtime_address,
                stack_effect_index=effect_index,
            ))
        omitted = set(route.effect_ids) - set(row_by_effect)
        if any(
            transform_registry.effects[effect_id].effect_kind != "ssp"
            for effect_id in omitted
        ):
            raise RuntimeEffectProgramError("runtime effect occurrence omitted RSP")
        unavailable_ssp_effect_occurrences += len(omitted)

    result = tuple(results)
    if (
        type(transform_binding.unavailable_ssp_effect_occurrence_count) is not int
        or transform_binding.unavailable_ssp_effect_occurrence_count
        != unavailable_ssp_effect_occurrences
    ):
        raise RuntimeEffectProgramError(
            "runtime effect unavailable SSP occurrence count differs"
        )
    if (
        result != tuple(sorted(result))
        or len(result) != transform_binding.transform_input_count
        or rsp_evaluated + ssp_evaluated != len(result)
    ):
        raise RuntimeEffectProgramError("runtime effect result table differs")
    try:
        runtime_index.canonical_bytes()
    except RuntimeBlockIndexError as exc:
        raise RuntimeEffectProgramError(
            "runtime effect block index changed during evaluation"
        ) from exc
    if (
        runtime_index.stack_effects is not stack_effects
        or runtime_index.blocks is not blocks
    ):
        raise RuntimeEffectProgramError(
            "runtime effect block index changed during evaluation"
        )
    return collector, result, rsp_evaluated, ssp_evaluated


def _transform_route_coverage_counts(
    transform_registry: PreRootTransformCaptureRegistry,
    transform_binding: PreRootTransformInputBinding,
) -> tuple[int, int, int]:
    total = len(transform_registry.routes)
    occurrences = transform_binding.transform_route_occurrences
    if (
        type(occurrences) is not tuple
        or any(
            type(row) is not tuple
            or len(row) != 5
            or type(row[1]) is not int
            or not 0 <= row[1] < total
            for row in occurrences
        )
    ):
        raise RuntimeEffectProgramError(
            "runtime effect transform-route coverage is stale"
        )
    observed = len({row[1] for row in occurrences})
    return total, observed, total - observed


@dataclass(frozen=True, slots=True, init=False)
class SameCarrierRuntimeEffectProgram:
    """Builder-minted non-authoritative I3M-I3P runtime occurrence program."""

    runtime_index_sha256: str
    runtime_graph_sha256: str
    runtime_object_seal_sha256: str
    transform_registry_sha256: str
    transform_binding_sha256: str
    return_binding_sha256: str
    r13_binding_sha256: str
    counted_binding_sha256: str
    indirect_binding_sha256: str
    evidence_carrier_sha256: str
    history_normalized_sequence_sha256: str
    history_raw_transcript_sha256: str
    history_row_count: int
    occurrence_rows_sha256: str
    occurrence_count: int
    route_occurrence_count: int
    transform_registry_route_count: int
    carrier_observed_transform_route_count: int
    coverage_only_unevaluated_transform_route_count: int
    rsp_evaluated_occurrence_count: int
    ssp_evaluated_occurrence_count: int
    unavailable_ssp_effect_occurrence_count: int
    counted_occurrence_count: int
    counted_iteration_count: int
    counted_aggregate_evolution_bound: bool
    counted_source_instruction_execution_bound: bool
    counted_aggregate_body_effects_evaluated: bool
    counted_repeat_counts_bound: bool
    same_carrier_i3m_i3p_bound: bool
    runtime_effect_addresses_bound: bool
    ordered_transform_occurrences_evaluated: bool
    complete_ssp_occurrences_evaluated: bool
    registry_coverage_complete: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    program_sha256: str
    _rows: tuple[RuntimeTransformOccurrence, ...] = field(
        repr=False, compare=False
    )
    _sources: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        runtime_index: RuntimeDecoderBlockIndex | CoverageRuntimeDecoderBlockIndex,
        transform_registry: PreRootTransformCaptureRegistry,
        transform_binding: PreRootTransformInputBinding,
        return_binding: PreRootReturnWordBinding,
        r13_binding: PreRootR13EvolutionBinding,
        counted_binding: PreRootCountedEvolutionBinding,
        indirect_binding: PreRootIndirectTargetBinding,
        collector: RuntimeCollectorBinding | CoverageRuntimeCollectorBinding,
        rows: tuple[RuntimeTransformOccurrence, ...],
        rsp_evaluated: int,
        ssp_evaluated: int,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("SameCarrierRuntimeEffectProgram is builder-minted")
        carrier, history, row_count, raw_history = _validate_cross_bindings(
            transform_binding,
            return_binding,
            r13_binding,
            counted_binding,
            indirect_binding,
        )
        rows_sha256 = _payload_digest(
            [row.canonical_payload() for row in rows],
            "occurrence rows",
        )
        (
            transform_registry_route_count,
            carrier_observed_transform_route_count,
            coverage_only_unevaluated_transform_route_count,
        ) = _transform_route_coverage_counts(
            transform_registry,
            transform_binding,
        )
        values: dict[str, object] = {
            "runtime_index_sha256": runtime_index.index_sha256,
            "runtime_graph_sha256": runtime_index.runtime_graph_sha256,
            "runtime_object_seal_sha256": collector.runtime_object_seal_sha256,
            "transform_registry_sha256": transform_registry.registry_sha256,
            "transform_binding_sha256": transform_binding.binding_sha256,
            "return_binding_sha256": return_binding.binding_sha256,
            "r13_binding_sha256": r13_binding.binding_sha256,
            "counted_binding_sha256": counted_binding.binding_sha256,
            "indirect_binding_sha256": indirect_binding.binding_sha256,
            "evidence_carrier_sha256": carrier,
            "history_normalized_sequence_sha256": history,
            "history_raw_transcript_sha256": raw_history,
            "history_row_count": row_count,
            "occurrence_rows_sha256": rows_sha256,
            "occurrence_count": len(rows),
            "route_occurrence_count": (
                transform_binding.transform_route_occurrence_count
            ),
            "transform_registry_route_count": transform_registry_route_count,
            "carrier_observed_transform_route_count": (
                carrier_observed_transform_route_count
            ),
            "coverage_only_unevaluated_transform_route_count": (
                coverage_only_unevaluated_transform_route_count
            ),
            "rsp_evaluated_occurrence_count": rsp_evaluated,
            "ssp_evaluated_occurrence_count": ssp_evaluated,
            "unavailable_ssp_effect_occurrence_count": (
                transform_binding.unavailable_ssp_effect_occurrence_count
            ),
            "counted_occurrence_count": counted_binding.counted_occurrence_count,
            "counted_iteration_count": counted_binding.counted_iteration_count,
            "counted_aggregate_evolution_bound": True,
            "counted_source_instruction_execution_bound": True,
            "counted_aggregate_body_effects_evaluated": False,
            "counted_repeat_counts_bound": True,
            "same_carrier_i3m_i3p_bound": True,
            "runtime_effect_addresses_bound": True,
            "ordered_transform_occurrences_evaluated": True,
            "complete_ssp_occurrences_evaluated": (
                transform_binding.unavailable_ssp_effect_occurrence_count == 0
            ),
            "registry_coverage_complete": (
                transform_binding.registry_coverage_complete
            ),
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "program_sha256": "",
            "_rows": rows,
            "_sources": (
                runtime_index,
                transform_registry,
                transform_binding,
                return_binding,
                r13_binding,
                counted_binding,
                indirect_binding,
            ),
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "program_sha256",
            hashlib.sha256(
                _canonical_bytes(
                    self._current_state_payload(runtime_index),
                    "program metadata",
                )
            ).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _TOKEN or len(self._sources) != 7:
            raise RuntimeEffectProgramError("runtime effect provenance is stale")
        (
            runtime_index,
            transform_registry,
            transform_binding,
            return_binding,
            r13_binding,
            counted_binding,
            indirect_binding,
        ) = self._sources
        collector, rows, rsp_evaluated, ssp_evaluated = _validate_runtime_sources(
            runtime_index,  # type: ignore[arg-type]
            transform_registry,  # type: ignore[arg-type]
            transform_binding,  # type: ignore[arg-type]
            return_binding,  # type: ignore[arg-type]
            r13_binding,  # type: ignore[arg-type]
            counted_binding,  # type: ignore[arg-type]
            indirect_binding,  # type: ignore[arg-type]
        )
        carrier, history, row_count, raw_history = _validate_cross_bindings(
            transform_binding,  # type: ignore[arg-type]
            return_binding,  # type: ignore[arg-type]
            r13_binding,  # type: ignore[arg-type]
            counted_binding,  # type: ignore[arg-type]
            indirect_binding,  # type: ignore[arg-type]
        )
        rows_sha256 = _payload_digest(
            [row.canonical_payload() for row in rows],
            "occurrence rows",
        )
        (
            transform_registry_route_count,
            carrier_observed_transform_route_count,
            coverage_only_unevaluated_transform_route_count,
        ) = _transform_route_coverage_counts(
            transform_registry,  # type: ignore[arg-type]
            transform_binding,  # type: ignore[arg-type]
        )
        digest_fields = (
            self.runtime_index_sha256,
            self.runtime_graph_sha256,
            self.runtime_object_seal_sha256,
            self.transform_registry_sha256,
            self.transform_binding_sha256,
            self.return_binding_sha256,
            self.r13_binding_sha256,
            self.counted_binding_sha256,
            self.indirect_binding_sha256,
            self.evidence_carrier_sha256,
            self.history_normalized_sequence_sha256,
            self.history_raw_transcript_sha256,
            self.occurrence_rows_sha256,
        )
        if (
            any(_SHA256_RE.fullmatch(value) is None for value in digest_fields)
            or rows != self._rows
            or rows_sha256 != self.occurrence_rows_sha256
            or runtime_index.index_sha256 != self.runtime_index_sha256
            or runtime_index.runtime_graph_sha256 != self.runtime_graph_sha256
            or collector.runtime_object_seal_sha256
            != self.runtime_object_seal_sha256
            or carrier != self.evidence_carrier_sha256
            or history != self.history_normalized_sequence_sha256
            or row_count != self.history_row_count
            or raw_history != self.history_raw_transcript_sha256
            or transform_registry.registry_sha256
            != self.transform_registry_sha256
            or transform_binding.binding_sha256 != self.transform_binding_sha256
            or return_binding.binding_sha256 != self.return_binding_sha256
            or r13_binding.binding_sha256 != self.r13_binding_sha256
            or counted_binding.binding_sha256 != self.counted_binding_sha256
            or indirect_binding.binding_sha256 != self.indirect_binding_sha256
            or self.occurrence_count != len(rows)
            or self.route_occurrence_count
            != transform_binding.transform_route_occurrence_count
            or self.transform_registry_route_count
            != transform_registry_route_count
            or self.carrier_observed_transform_route_count
            != carrier_observed_transform_route_count
            or self.coverage_only_unevaluated_transform_route_count
            != coverage_only_unevaluated_transform_route_count
            or self.rsp_evaluated_occurrence_count != rsp_evaluated
            or self.ssp_evaluated_occurrence_count != ssp_evaluated
            or self.unavailable_ssp_effect_occurrence_count
            != transform_binding.unavailable_ssp_effect_occurrence_count
            or self.counted_occurrence_count
            != counted_binding.counted_occurrence_count
            or self.counted_iteration_count
            != counted_binding.counted_iteration_count
            or self.counted_aggregate_evolution_bound is not True
            or self.counted_source_instruction_execution_bound is not True
            or self.counted_aggregate_body_effects_evaluated is not False
            or self.counted_repeat_counts_bound is not True
            or self.complete_ssp_occurrences_evaluated
            is not (self.unavailable_ssp_effect_occurrence_count == 0)
        ):
            raise RuntimeEffectProgramError("runtime effect program state is stale")
        return self._current_state_payload(runtime_index)

    def _current_state_payload(
        self,
        runtime_index: RuntimeDecoderBlockIndex | CoverageRuntimeDecoderBlockIndex,
    ) -> dict[str, object]:
        """Render already-validated state without replaying graph-sized sources."""
        flags = {
            "complete_ssp_occurrences_evaluated": (
                self.complete_ssp_occurrences_evaluated
            ),
            "confinement_complete": self.confinement_complete,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": (
                self.live_collector_provenance_bound
            ),
            "non_authoritative": self.non_authoritative,
            "ordered_transform_occurrences_evaluated": (
                self.ordered_transform_occurrences_evaluated
            ),
            "rollout_authority": self.rollout_authority,
            "runtime_effect_addresses_bound": self.runtime_effect_addresses_bound,
            "same_carrier_i3m_i3p_bound": self.same_carrier_i3m_i3p_bound,
            "verifier_authority": self.verifier_authority,
        }
        if not self.registry_coverage_complete:
            flags["registry_coverage_complete"] = False
            flags.update({
                "counted_aggregate_body_effects_evaluated": (
                    self.counted_aggregate_body_effects_evaluated
                ),
                "counted_aggregate_evolution_bound": (
                    self.counted_aggregate_evolution_bound
                ),
                "counted_repeat_counts_bound": self.counted_repeat_counts_bound,
                "counted_source_instruction_execution_bound": (
                    self.counted_source_instruction_execution_bound
                ),
            })
        expected_true = {
            "non_authoritative",
            "ordered_transform_occurrences_evaluated",
            "runtime_effect_addresses_bound",
            "same_carrier_i3m_i3p_bound",
        }
        if self.unavailable_ssp_effect_occurrence_count == 0:
            expected_true.add("complete_ssp_occurrences_evaluated")
        if not self.registry_coverage_complete:
            expected_true.update({
                "counted_aggregate_evolution_bound",
                "counted_repeat_counts_bound",
                "counted_source_instruction_execution_bound",
            })
        if (
            any(type(value) is not bool for value in flags.values())
            or type(self.registry_coverage_complete) is not bool
            or any(flags[name] is not True for name in expected_true)
            or any(flags[name] is not False for name in set(flags) - expected_true)
        ):
            raise RuntimeEffectProgramError("runtime effect flags are stale")
        counts = {
            "history_row_count": self.history_row_count,
            "occurrence_count": self.occurrence_count,
            "route_occurrence_count": self.route_occurrence_count,
            "rsp_evaluated_occurrence_count": (
                self.rsp_evaluated_occurrence_count
            ),
            "ssp_evaluated_occurrence_count": (
                self.ssp_evaluated_occurrence_count
            ),
            "unavailable_ssp_effect_occurrence_count": (
                self.unavailable_ssp_effect_occurrence_count
            ),
        }
        payload: dict[str, object] = {
            "backend": (
                BACKEND
                if self.registry_coverage_complete
                else COVERAGE_BACKEND
            ),
            "binding_sha256s": {
                "counted": self.counted_binding_sha256,
                "indirect": self.indirect_binding_sha256,
                "r13": self.r13_binding_sha256,
                "return": self.return_binding_sha256,
                "transform": self.transform_binding_sha256,
            },
            "counts": counts,
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "flags": flags,
            "history_normalized_sequence_sha256": (
                self.history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": (
                self.history_raw_transcript_sha256
            ),
            "occurrence_rows_sha256": self.occurrence_rows_sha256,
            "runtime_graph_sha256": self.runtime_graph_sha256,
            "runtime_index_sha256": self.runtime_index_sha256,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "schema_version": (
                SCHEMA_VERSION
                if self.registry_coverage_complete
                else COVERAGE_SCHEMA_VERSION
            ),
            "transform_registry_sha256": self.transform_registry_sha256,
        }
        if not self.registry_coverage_complete:
            if type(runtime_index) is not CoverageRuntimeDecoderBlockIndex:
                raise RuntimeEffectProgramError(
                    "runtime effect coverage index type changed"
                )
            counts.update({
                "carrier_observed_transform_route_count": (
                    self.carrier_observed_transform_route_count
                ),
                "coverage_only_unevaluated_transform_route_count": (
                    self.coverage_only_unevaluated_transform_route_count
                ),
                "transform_registry_route_count": (
                    self.transform_registry_route_count
                ),
                "counted_iteration_count": self.counted_iteration_count,
                "counted_occurrence_count": self.counted_occurrence_count,
            })
            payload["coverage_index_binding"] = {
                "coverage_site_graph_sha256": (
                    runtime_index.coverage_site_graph_sha256
                ),
                "decoder_policy_sha256": runtime_index.decoder_policy_sha256,
                "decoder_seal_sha256": runtime_index.decoder_seal_sha256,
                "evidence_carrier_sha256": (
                    runtime_index.evidence_carrier_sha256
                ),
                "load_biases_sha256": runtime_index.load_biases_sha256,
                "path_binding_sha256": runtime_index.path_binding_sha256,
                "runtime_object_seal_sha256": (
                    runtime_index.runtime_object_seal_sha256
                ),
                "transform_registry_sha256": (
                    runtime_index.transform_registry_sha256
                ),
            }
        return payload

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(),
            "program metadata",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        encoded = _canonical_bytes(payload, "program metadata")
        if hashlib.sha256(encoded).hexdigest() != self.program_sha256:
            raise RuntimeEffectProgramError("runtime effect program digest is stale")
        payload["program_sha256"] = self.program_sha256
        return payload

    def ordered_occurrences(self) -> tuple[RuntimeTransformOccurrence, ...]:
        """Return defensive copies after revalidating all I3M-I3P sources."""
        self.canonical_payload()
        return tuple(
            RuntimeTransformOccurrence(*row.canonical_payload())
            for row in self._rows
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.program_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("SameCarrierRuntimeEffectProgram cannot be serialized")


def build_same_carrier_runtime_effect_program(
    runtime_index: RuntimeDecoderBlockIndex | CoverageRuntimeDecoderBlockIndex,
    transform_registry: PreRootTransformCaptureRegistry,
    transform_binding: PreRootTransformInputBinding,
    return_binding: PreRootReturnWordBinding,
    r13_binding: PreRootR13EvolutionBinding,
    counted_binding: PreRootCountedEvolutionBinding,
    indirect_binding: PreRootIndirectTargetBinding,
) -> SameCarrierRuntimeEffectProgram:
    """Build one non-authoritative ordered runtime replay from exact sources."""
    collector, rows, rsp_evaluated, ssp_evaluated = _validate_runtime_sources(
        runtime_index,
        transform_registry,
        transform_binding,
        return_binding,
        r13_binding,
        counted_binding,
        indirect_binding,
    )
    program = SameCarrierRuntimeEffectProgram(
        _TOKEN,
        runtime_index=runtime_index,
        transform_registry=transform_registry,
        transform_binding=transform_binding,
        return_binding=return_binding,
        r13_binding=r13_binding,
        counted_binding=counted_binding,
        indirect_binding=indirect_binding,
        collector=collector,
        rows=rows,
        rsp_evaluated=rsp_evaluated,
        ssp_evaluated=ssp_evaluated,
    )
    return program
