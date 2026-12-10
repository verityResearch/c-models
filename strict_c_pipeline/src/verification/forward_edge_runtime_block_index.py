"""Bounded immutable basic-block index derived from a sealed runtime graph.

The index performs no decoding, process reads, or tracee resumes.  It groups
the provenance-minted runtime instruction graph into exact basic blocks while
retaining per-instruction byte digests, aggregate fixed RSP effects or an exact
ordered typed effect program, and every static terminator transition.  Live
observation, occurrence inputs, the ordered root alignment transform,
confinement, and all verifier or rollout authority remain separate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import time
from typing import NamedTuple, NoReturn

from .forward_edge_live_decoder import (
    LiveDecoderError,
    LiveDecoderSeal,
    MAX_DECODED_INSTRUCTIONS,
    MAX_INDIRECT_SITES,
    MAX_POLICY_BYTES,
    MAX_SPANS,
    MAX_TARGETS_PER_SITE,
    MAX_TOTAL_INDIRECT_TARGETS,
    RuntimeDecoderInstruction,
)
from .forward_edge_pre_root_history import COVERAGE_SCHEMA
from .forward_edge_pre_root_indirect import PreRootIndirectTargetBinding
from .forward_edge_pre_root_path import (
    MAX_HELD_OBJECT_BYTES,
    PreRootPathBinding,
    PreRootReturnWordBinding,
    PreRootTransformCaptureRegistry,
    PreRootPathError,
    _bind_site_windows,
    _bound_path_rows,
    _instruction_index,
    _path_digest,
    _snapshot_site_graph,
)
from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
)
from .forward_edge_tool_runner import ImmutableObjectDecodeResult


FIXED_SCHEMA_VERSION = 1
FIXED_BACKEND = "sealed-runtime-basic-block-index-x86_64-v1"
DYNAMIC_SCHEMA_VERSION = 2
DYNAMIC_BACKEND = "sealed-runtime-typed-block-program-x86_64-v2"
COVERAGE_SCHEMA_VERSION = 1
COVERAGE_BACKEND = "observed-coverage-runtime-typed-block-program-x86_64-v1"
# Historical public names remain the fixed-schema contract.
SCHEMA_VERSION = FIXED_SCHEMA_VERSION
BACKEND = FIXED_BACKEND
MAX_BLOCK_BYTES = 4_096
MAX_COVERAGE_CARRIER_BYTES = 384 * 1024 * 1024
MAX_CLOSURE_DIAGNOSTIC_SAMPLES = 8
_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_TERMINATORS = frozenset({
    "call_direct",
    "call_indirect",
    "jump_direct",
    "jump_indirect",
    "conditional",
    "ret",
    "syscall",
    "trap",
})


class RuntimeBlockIndexError(RuntimeError):
    """A sealed runtime graph cannot produce one exact bounded block index."""


def _sealed_inputs(
    seal: LiveDecoderSeal,
    deadline_monotonic: float | None,
) -> tuple[
    tuple[RuntimeDecoderInstruction, ...],
    tuple[int, ...],
    tuple[tuple[int, tuple[int, ...]], ...],
]:
    try:
        graph, roots, sites = seal.complete_runtime_block_inputs(
            deadline_monotonic
        )
    except (AttributeError, LiveDecoderError, TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError(
            "runtime block index requires a current complete decoder seal"
        ) from exc
    return graph, roots, sites


def _index_contract(
    graph: tuple[RuntimeDecoderInstruction, ...],
) -> tuple[int, str, bool]:
    typed = any(
        instruction.rsp_transform is not None
        or instruction.ssp_transform is not None
        for instruction in graph
    )
    if typed:
        return DYNAMIC_SCHEMA_VERSION, DYNAMIC_BACKEND, True
    return FIXED_SCHEMA_VERSION, FIXED_BACKEND, False


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("runtime block-index deadline must be finite")
    return float(value)


def _check_deadline(value: float | None, stage: str) -> None:
    deadline = _deadline(value)
    if deadline is not None and time.monotonic() >= deadline:
        raise RuntimeBlockIndexError(
            f"runtime block-index deadline expired {stage}"
        )


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise ValueError(f"{label} must be a positive uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


def _bound_digest(value: object, label: str) -> str:
    try:
        return _digest(value, label)
    except ValueError as exc:
        raise RuntimeBlockIndexError(
            f"runtime block-index {label} is stale"
        ) from exc


def _same_exact_primitive_row(
    observed: tuple[object, ...],
    expected: tuple[object, ...],
) -> bool:
    return (
        type(observed) is tuple
        and type(expected) is tuple
        and len(observed) == len(expected)
        and all(
            type(left) is type(right) and left == right
            for left, right in zip(observed, expected, strict=True)
        )
    )


def _canonical_bytes(
    payload: object,
    *,
    deadline_monotonic: float | None,
) -> bytes:
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before serialization")
    if deadline is None:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    else:
        chunks: list[bytes] = []
        encoded_size = 0
        encoder = json.JSONEncoder(
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        for index, chunk in enumerate(encoder.iterencode(payload)):
            if index % 256 == 0:
                _check_deadline(deadline, "during serialization")
            encoded_chunk = chunk.encode("ascii")
            encoded_size += len(encoded_chunk)
            if encoded_size > MAX_POLICY_BYTES:
                raise RuntimeBlockIndexError(
                    "runtime block index exceeds hard byte capacity"
                )
            chunks.append(encoded_chunk)
        encoded = b"".join(chunks)
    if len(encoded) > MAX_POLICY_BYTES:
        raise RuntimeBlockIndexError(
            "runtime block index exceeds hard byte capacity"
        )
    _check_deadline(deadline, "after serialization")
    return encoded


@dataclass(frozen=True, order=True, slots=True)
class RuntimeIndexedInstruction:
    """One runtime instruction retained once for live-byte comparison."""

    runtime_address: int
    size: int
    byte_sha256: str

    def __post_init__(self) -> None:
        _positive_uint64(self.runtime_address, "indexed instruction address")
        if type(self.size) is not int or not 1 <= self.size <= 15:
            raise ValueError("indexed instruction size must be 1..15")
        if self.runtime_address > _UINT64_MAX - self.size:
            raise ValueError("indexed instruction span exceeds uint64")
        _digest(self.byte_sha256, "indexed instruction byte digest")

    @property
    def runtime_end(self) -> int:
        return self.runtime_address + self.size

    def canonical_payload(self) -> dict[str, object]:
        return {
            "byte_sha256": self.byte_sha256,
            "runtime_address": self.runtime_address,
            "runtime_end": self.runtime_end,
            "size": self.size,
        }


@dataclass(frozen=True, order=True, slots=True)
class RuntimeStackEffect:
    """One exact instruction-local stack effect in runtime execution order."""

    runtime_address: int
    stack_delta: int | None
    rsp_transform: (
        ExactRspTransform
        | ExactRegisterRspTransform
        | ExactDynamicRspTransform
        | None
    ) = None
    ssp_transform: ExactSspTransform | None = None

    def __post_init__(self) -> None:
        _positive_uint64(self.runtime_address, "runtime stack-effect address")
        if self.rsp_transform is not None and type(self.rsp_transform) not in {
            ExactRspTransform,
            ExactRegisterRspTransform,
            ExactDynamicRspTransform,
        }:
            raise ValueError("runtime RSP effect has the wrong exact type")
        if (
            self.ssp_transform is not None
            and type(self.ssp_transform) is not ExactSspTransform
        ):
            raise ValueError("runtime SSP effect has the wrong exact type")
        typed_count = int(self.rsp_transform is not None) + int(
            self.ssp_transform is not None
        )
        if typed_count:
            if typed_count != 1 or self.stack_delta is not None:
                raise ValueError("runtime typed effect must own one transform")
        elif (
            type(self.stack_delta) is not int
            or not _INT64_MIN <= self.stack_delta <= _INT64_MAX
        ):
            raise ValueError("runtime fixed stack effect must fit int64")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        payload: dict[str, object] = {
            "runtime_address": self.runtime_address,
            "stack_delta": self.stack_delta,
        }
        if self.rsp_transform is not None:
            payload["rsp_transform"] = self.rsp_transform.canonical_payload()
        if self.ssp_transform is not None:
            payload["ssp_transform"] = self.ssp_transform.canonical_payload()
        return payload


@dataclass(frozen=True, order=True, slots=True)
class RuntimeDecoderBlock:
    """One exact block or coverage-only authenticated pseudo-boundary."""

    start_rip: int
    end_rip: int
    first_instruction_index: int
    instruction_count: int
    terminator_rip: int
    terminator_size: int
    terminator: str
    rsp_delta: int | None
    fallthrough_rip: int | None
    direct_target_rip: int | None
    indirect_target_rips: tuple[int, ...]
    byte_checks_sha256: str
    stack_effect_program_sha256: str | None = None
    observed_root_stop: bool = False
    observed_counted_aggregate: bool = False
    coverage_structural_partition: bool = False
    block_sha256: str = field(init=False, compare=True)

    def __post_init__(self) -> None:
        _positive_uint64(self.start_rip, "runtime block start")
        _positive_uint64(self.end_rip, "runtime block end")
        if (
            self.end_rip <= self.start_rip
            or self.end_rip - self.start_rip > MAX_BLOCK_BYTES
        ):
            raise ValueError("runtime block span exceeds its hard capacity")
        if (
            type(self.first_instruction_index) is not int
            or not 0
            <= self.first_instruction_index
            < MAX_DECODED_INSTRUCTIONS
            or type(self.instruction_count) is not int
            or not 1 <= self.instruction_count <= MAX_DECODED_INSTRUCTIONS
            or self.first_instruction_index
            > MAX_DECODED_INSTRUCTIONS - self.instruction_count
        ):
            raise ValueError("runtime block instruction slice is malformed")
        _positive_uint64(self.terminator_rip, "runtime block terminator")
        if (
            type(self.terminator_size) is not int
            or not 1 <= self.terminator_size <= 15
            or not self.start_rip <= self.terminator_rip < self.end_rip
            or self.terminator_rip + self.terminator_size != self.end_rip
        ):
            raise ValueError("runtime block terminator span is malformed")
        if type(self.observed_root_stop) is not bool:
            raise ValueError("runtime block root-stop marker is malformed")
        if type(self.observed_counted_aggregate) is not bool:
            raise ValueError("runtime block counted marker is malformed")
        if type(self.coverage_structural_partition) is not bool:
            raise ValueError("runtime block structural marker is malformed")
        if sum((
            self.observed_root_stop,
            self.observed_counted_aggregate,
            self.coverage_structural_partition,
        )) > 1:
            raise ValueError("runtime block boundary markers overlap")
        if type(self.terminator) is not str or (
            self.terminator not in _TERMINATORS
            and not (
                (
                    self.observed_root_stop
                    or self.observed_counted_aggregate
                    or self.coverage_structural_partition
                )
                and self.terminator == "none"
            )
        ):
            raise ValueError("runtime block terminator is unsupported")
        if self.observed_root_stop and self.terminator != "none":
            raise ValueError("runtime block root-stop marker is inconsistent")
        if self.observed_counted_aggregate and self.terminator != "none":
            raise ValueError("runtime block counted marker is inconsistent")
        if self.coverage_structural_partition and self.terminator != "none":
            raise ValueError("runtime block structural marker is inconsistent")
        if self.rsp_delta is not None and (
            type(self.rsp_delta) is not int
            or not _INT64_MIN <= self.rsp_delta <= _INT64_MAX
        ):
            raise ValueError("runtime block RSP delta must fit int64 or be unknown")
        if self.stack_effect_program_sha256 is not None:
            _digest(
                self.stack_effect_program_sha256,
                "runtime block stack-effect program digest",
            )
        if self.rsp_delta is None and self.stack_effect_program_sha256 is None:
            raise ValueError("dynamic runtime block lacks its effect program")
        if self.terminator in {
            "call_direct",
            "call_indirect",
            "conditional",
            "syscall",
        } or any((
            self.observed_root_stop,
            self.observed_counted_aggregate,
            self.coverage_structural_partition,
        )):
            if (
                type(self.fallthrough_rip) is not int
                or self.fallthrough_rip != self.end_rip
            ):
                raise ValueError(
                    "runtime continuing block lacks exact fallthrough"
                )
        elif self.fallthrough_rip is not None:
            raise ValueError("runtime terminal block cannot fall through")
        if self.terminator in {
            "call_direct",
            "jump_direct",
            "conditional",
        }:
            _positive_uint64(
                self.direct_target_rip,
                "runtime block direct target",
            )
        elif self.direct_target_rip is not None:
            raise ValueError("runtime nondirect block has a direct target")
        if (
            type(self.indirect_target_rips) is not tuple
            or len(self.indirect_target_rips) > MAX_TARGETS_PER_SITE
            or any(
                type(target) is not int or not 0 < target <= _UINT64_MAX
                for target in self.indirect_target_rips
            )
            or self.indirect_target_rips
            != tuple(sorted(set(self.indirect_target_rips)))
        ):
            raise ValueError("runtime block indirect targets are malformed")
        if self.terminator in {"call_indirect", "jump_indirect"}:
            if not self.indirect_target_rips:
                raise ValueError("runtime indirect block lacks exact targets")
        elif self.indirect_target_rips:
            raise ValueError("runtime nonindirect block gained indirect targets")
        _digest(self.byte_checks_sha256, "runtime block byte-check digest")
        object.__setattr__(
            self,
            "block_sha256",
            hashlib.sha256(
                (
                    b"c-models-pre-execution-root-stop-runtime-decoder-block-v1\0"
                    if self.observed_root_stop
                    else (
                        b"c-models-observed-counted-aggregate-runtime-decoder-block-v1\0"
                        if self.observed_counted_aggregate
                        else (
                            b"c-models-coverage-structural-partition-"
                            b"runtime-decoder-block-v1\0"
                            if self.coverage_structural_partition
                            else (
                                b"c-models-runtime-decoder-block-v2\0"
                                if self.stack_effect_program_sha256 is not None
                                else b"c-models-runtime-decoder-block-v1\0"
                            )
                        )
                    )
                )
                + json.dumps(
                    self._payload(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                ).encode("ascii")
            ).hexdigest(),
        )

    def _payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "byte_checks_sha256": self.byte_checks_sha256,
            "direct_target_rip": self.direct_target_rip,
            "end_rip": self.end_rip,
            "fallthrough_rip": self.fallthrough_rip,
            "first_instruction_index": self.first_instruction_index,
            "indirect_target_rips": list(self.indirect_target_rips),
            "instruction_count": self.instruction_count,
            "rsp_delta": self.rsp_delta,
            "start_rip": self.start_rip,
            "terminator": self.terminator,
            "terminator_rip": self.terminator_rip,
            "terminator_size": self.terminator_size,
        }
        if self.stack_effect_program_sha256 is not None:
            payload["stack_effect_program_sha256"] = (
                self.stack_effect_program_sha256
            )
        if self.observed_root_stop:
            payload["observed_root_stop"] = True
            payload["root_instruction_executed"] = False
        if self.observed_counted_aggregate:
            payload.update({
                "aggregate_body_decoded": False,
                "aggregate_successor_closure_complete": False,
                "observed_counted_aggregate": True,
                "source_instruction_executed": True,
            })
        if self.coverage_structural_partition:
            payload.update({
                "coverage_structural_partition": True,
                "coverage_union_source_instruction_executed": True,
                "fallthrough_is_coverage_structural_partition_start": True,
                "observed_transition_claimed": False,
                "successor_closure_complete": False,
            })
        return payload

    def canonical_payload(self) -> dict[str, object]:
        return {**self._payload(), "block_sha256": self.block_sha256}


class _BlockTail(NamedTuple):
    end_rip: int
    terminator_rip: int
    terminator_size: int
    terminator: str
    rsp_delta: int | None
    fallthrough_rip: int | None
    direct_target_rip: int | None
    indirect_target_rips: tuple[int, ...]
    instruction_count: int
    observed_root_stop: bool
    observed_counted_aggregate: bool
    coverage_structural_partition: bool


def _blocks_form_exact_instruction_partition(
    blocks: tuple[RuntimeDecoderBlock, ...] | list[RuntimeDecoderBlock],
    instruction_count: int,
) -> bool:
    """Return whether ordered block slices cover every instruction once."""
    next_instruction_index = 0
    for block in blocks:
        if block.first_instruction_index != next_instruction_index:
            return False
        next_instruction_index += block.instruction_count
    return next_instruction_index == instruction_count


def _coverage_structural_partitions_are_grounded(
    blocks: tuple[RuntimeDecoderBlock, ...],
    coverage_executed_rips: tuple[int, ...],
) -> bool:
    """Bind each coverage-only boundary to its source row and local edge."""
    starts = {block.start_rip for block in blocks}
    executed = set(coverage_executed_rips)
    return all(
        not block.coverage_structural_partition
        or (
            block.terminator_rip in executed
            and block.fallthrough_rip in starts
        )
        for block in blocks
    )


class RuntimeCollectorBinding(NamedTuple):
    """Primitive runtime anchors exposed to one collector snapshot mint."""

    policy_sha256: str
    runtime_object_seal_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    image_sha256: str
    object_paths: tuple[str, ...]
    object_sha256s: tuple[str, ...]
    object_elf_types: tuple[str, ...]
    load_biases: tuple[tuple[int, int], ...]
    root_startup_rip: int
    libc_start_main_rip: int
    libc_main_call_rip: int
    main_target_rip: int


class CoverageRuntimeCollectorBinding(NamedTuple):
    """Primitive saved-carrier anchors exposed only to pure I3X replay."""

    coverage_site_graph_sha256: str
    path_binding_sha256: str
    transform_registry_sha256: str
    evidence_carrier_sha256: str
    decoder_policy_sha256: str
    decoder_seal_sha256: str
    runtime_object_seal_sha256: str
    load_biases_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    snapshot_sha256: str
    object_paths: tuple[str, ...]
    object_sha256s: tuple[str, ...]
    object_elf_types: tuple[str, ...]
    load_biases: tuple[tuple[int, int], ...]


def _instruction_table_digest(
    instructions: tuple[RuntimeIndexedInstruction, ...],
    deadline_monotonic: float | None,
) -> str:
    hasher = hashlib.sha256(b"c-models-runtime-indexed-instructions-v1\0")
    for index, instruction in enumerate(instructions):
        if index % 256 == 0:
            _check_deadline(
                deadline_monotonic,
                "during instruction-table hashing",
            )
        hasher.update(
            instruction.runtime_address.to_bytes(8, "little")
            + instruction.size.to_bytes(1, "little")
            + bytes.fromhex(instruction.byte_sha256)
        )
    return hasher.hexdigest()


def _instruction_check_digest(
    instruction_table_sha256: str,
    first: int,
    count: int,
) -> str:
    _digest(instruction_table_sha256, "runtime instruction-table digest")
    return hashlib.sha256(
        b"c-models-runtime-block-byte-checks-v2\0"
        + bytes.fromhex(instruction_table_sha256)
        + first.to_bytes(8, "little")
        + count.to_bytes(8, "little")
    ).hexdigest()


def _stack_effect_table_digest(
    effects: tuple[RuntimeStackEffect, ...],
    deadline_monotonic: float | None,
) -> str:
    hasher = hashlib.sha256(b"c-models-runtime-stack-effect-table-v1\0")
    for index, effect in enumerate(effects):
        if index % 256 == 0:
            _check_deadline(deadline_monotonic, "during stack-effect hashing")
        encoded = json.dumps(
            effect.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        hasher.update(len(encoded).to_bytes(8, "little") + encoded)
    return hasher.hexdigest()


def _stack_effect_check_digest(
    effect_table_sha256: str,
    first: int,
    count: int,
) -> str:
    _digest(effect_table_sha256, "runtime stack-effect table digest")
    return hashlib.sha256(
        b"c-models-runtime-block-stack-effects-v1\0"
        + bytes.fromhex(effect_table_sha256)
        + first.to_bytes(8, "little")
        + count.to_bytes(8, "little")
    ).hexdigest()


def _replay_indexed_instruction(
    instruction: RuntimeIndexedInstruction,
) -> RuntimeIndexedInstruction:
    if type(instruction) is not RuntimeIndexedInstruction:
        raise RuntimeBlockIndexError(
            "runtime indexed instruction has the wrong exact type"
        )
    try:
        replay = RuntimeIndexedInstruction(
            instruction.runtime_address,
            instruction.size,
            instruction.byte_sha256,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError(
            "runtime indexed instruction is stale"
        ) from exc
    if replay != instruction:
        raise RuntimeBlockIndexError(
            "runtime indexed instruction canonical fields are stale"
        )
    return replay


def _replay_stack_effect(effect: RuntimeStackEffect) -> RuntimeStackEffect:
    if type(effect) is not RuntimeStackEffect:
        raise RuntimeBlockIndexError(
            "runtime stack effect has the wrong exact type"
        )
    try:
        replay = RuntimeStackEffect(
            effect.runtime_address,
            effect.stack_delta,
            effect.rsp_transform,
            effect.ssp_transform,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError("runtime stack effect is stale") from exc
    if replay != effect:
        raise RuntimeBlockIndexError(
            "runtime stack-effect canonical fields are stale"
        )
    return replay


def _replay_block(block: RuntimeDecoderBlock) -> RuntimeDecoderBlock:
    if type(block) is not RuntimeDecoderBlock:
        raise RuntimeBlockIndexError("runtime block has the wrong exact type")
    try:
        replay = RuntimeDecoderBlock(
            block.start_rip,
            block.end_rip,
            block.first_instruction_index,
            block.instruction_count,
            block.terminator_rip,
            block.terminator_size,
            block.terminator,
            block.rsp_delta,
            block.fallthrough_rip,
            block.direct_target_rip,
            block.indirect_target_rips,
            block.byte_checks_sha256,
            block.stack_effect_program_sha256,
            block.observed_root_stop,
            block.observed_counted_aggregate,
            block.coverage_structural_partition,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError("runtime block is stale") from exc
    if replay != block:
        raise RuntimeBlockIndexError(
            "runtime block canonical fields are stale"
        )
    return replay


def _instruction_rsp_delta(
    instruction: RuntimeDecoderInstruction,
) -> int | None:
    """Return the exact RSP delta when this effect leaves it affine."""
    if instruction.stack_delta is not None:
        return instruction.stack_delta
    if instruction.ssp_transform is not None:
        return 0
    return None


def _derive_runtime_block_rows(
    graph: tuple[RuntimeDecoderInstruction, ...],
    root_rips: tuple[int, ...],
    site_targets: tuple[tuple[int, tuple[int, ...]], ...],
    *,
    route_entry_rips: tuple[int, ...] = (),
    counted_aggregate_rips: tuple[int, ...] = (),
    coverage_executed_rips: tuple[int, ...] = (),
    require_successor_closure: bool = True,
    allow_external_root_stops: bool = False,
    partition_at_block_starts: bool = False,
    deadline_monotonic: float | None = None,
) -> tuple[
    tuple[RuntimeIndexedInstruction, ...],
    tuple[RuntimeStackEffect, ...],
    tuple[RuntimeDecoderBlock, ...],
    str,
    str,
]:
    """Derive one linear-space block table without decoding instruction bytes."""
    deadline = _deadline(deadline_monotonic)
    if (
        type(graph) is not tuple
        or not 0 < len(graph) <= MAX_DECODED_INSTRUCTIONS
        or any(type(item) is not RuntimeDecoderInstruction for item in graph)
        or graph != tuple(sorted(graph, key=lambda item: item.runtime_address))
        or type(root_rips) is not tuple
        or not root_rips
        or len(root_rips) > MAX_SPANS
        or any(
            type(root) is not int or not 0 < root <= _UINT64_MAX
            for root in root_rips
        )
        or root_rips != tuple(sorted(set(root_rips)))
        or type(route_entry_rips) is not tuple
        or len(route_entry_rips) > MAX_DECODED_INSTRUCTIONS
        or any(
            type(entry) is not int or not 0 < entry <= _UINT64_MAX
            for entry in route_entry_rips
        )
        or route_entry_rips != tuple(sorted(set(route_entry_rips)))
        or type(counted_aggregate_rips) is not tuple
        or len(counted_aggregate_rips) > MAX_DECODED_INSTRUCTIONS
        or any(
            type(entry) is not int or not 0 < entry <= _UINT64_MAX
            for entry in counted_aggregate_rips
        )
        or counted_aggregate_rips
        != tuple(sorted(set(counted_aggregate_rips)))
        or type(coverage_executed_rips) is not tuple
        or len(coverage_executed_rips) > MAX_DECODED_INSTRUCTIONS
        or any(
            type(entry) is not int or not 0 < entry <= _UINT64_MAX
            for entry in coverage_executed_rips
        )
        or coverage_executed_rips
        != tuple(sorted(set(coverage_executed_rips)))
        or type(require_successor_closure) is not bool
        or type(allow_external_root_stops) is not bool
        or type(partition_at_block_starts) is not bool
        or (allow_external_root_stops and require_successor_closure)
        or (counted_aggregate_rips and require_successor_closure)
        or (partition_at_block_starts and require_successor_closure)
        or (coverage_executed_rips and not partition_at_block_starts)
        or type(site_targets) is not tuple
        or len(site_targets) > MAX_INDIRECT_SITES
        or any(
            type(row) is not tuple
            or len(row) != 2
            or type(row[0]) is not int
            or type(row[1]) is not tuple
            or any(type(target) is not int for target in row[1])
            for row in site_targets
        )
        or site_targets != tuple(sorted(site_targets))
        or len({site for site, _targets in site_targets}) != len(site_targets)
    ):
        raise RuntimeBlockIndexError("runtime block-index inputs are malformed")
    typed_program = any(
        instruction.rsp_transform is not None
        or instruction.ssp_transform is not None
        for instruction in graph
    )
    node_by_address: dict[int, RuntimeDecoderInstruction] = {}
    ordinal_by_address: dict[int, int] = {}
    indexed: list[RuntimeIndexedInstruction] = []
    effects: list[RuntimeStackEffect] = []
    previous_end = 0
    for ordinal, instruction in enumerate(graph):
        if ordinal % 256 == 0:
            _check_deadline(deadline, "during instruction indexing")
        try:
            instruction.__post_init__()
        except (TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "runtime block-index instruction is stale"
            ) from exc
        if instruction.runtime_address < previous_end:
            raise RuntimeBlockIndexError(
                "runtime block-index instructions overlap"
            )
        previous_end = instruction.runtime_end
        node_by_address[instruction.runtime_address] = instruction
        ordinal_by_address[instruction.runtime_address] = ordinal
        indexed.append(RuntimeIndexedInstruction(
            instruction.runtime_address,
            instruction.size,
            instruction.byte_digest,
        ))
        if typed_program:
            effects.append(RuntimeStackEffect(
                instruction.runtime_address,
                instruction.stack_delta,
                instruction.rsp_transform,
                instruction.ssp_transform,
            ))
    if len(node_by_address) != len(graph):
        raise RuntimeBlockIndexError(
            "runtime block-index instruction addresses are duplicated"
        )
    target_by_site: dict[int, tuple[int, ...]] = {}
    total_targets = 0
    for site_index, (site, targets) in enumerate(site_targets):
        if site_index % 256 == 0:
            _check_deadline(deadline, "during site-target indexing")
        if (
            type(site) is not int
            or not 0 < site <= _UINT64_MAX
            or type(targets) is not tuple
            or not targets
            or len(targets) > MAX_TARGETS_PER_SITE
            or targets != tuple(sorted(set(targets)))
            or any(
                type(target) is not int or not 0 < target <= _UINT64_MAX
                for target in targets
            )
        ):
            raise RuntimeBlockIndexError(
                "runtime block-index site targets are malformed"
            )
        total_targets += len(targets)
        if total_targets > MAX_TOTAL_INDIRECT_TARGETS:
            raise RuntimeBlockIndexError(
                "runtime block-index targets exceed graph capacity"
            )
        target_by_site[site] = targets

    addresses = set(node_by_address)
    starts = set(root_rips) | set(route_entry_rips)
    counted_aggregate_set = set(counted_aggregate_rips)
    coverage_executed_set = set(coverage_executed_rips)
    if (
        not counted_aggregate_set <= addresses
        or not counted_aggregate_set <= set(route_entry_rips)
        or counted_aggregate_set & set(root_rips)
    ):
        raise RuntimeBlockIndexError(
            "runtime counted aggregate source role differs"
        )
    if not coverage_executed_set <= addresses:
        raise RuntimeBlockIndexError(
            "coverage-executed instruction lies outside the runtime graph"
        )
    interior = set()
    observed_root_stops: set[int] = set()
    observed_counted_aggregates: set[int] = set()
    external_interior_samples: list[tuple[int, int]] = []
    for node_index, (address, instruction) in enumerate(node_by_address.items()):
        if node_index % 256 == 0:
            _check_deadline(deadline, "during block-entry derivation")
        if instruction.terminator == "none":
            if instruction.fallthrough_rip is None:
                raise RuntimeBlockIndexError(
                    "runtime straight-line instruction lacks fallthrough"
                )
            if address in counted_aggregate_set:
                observed_counted_aggregates.add(address)
                if instruction.fallthrough_rip in addresses:
                    # The aggregate severs execution semantics at this source.
                    # Retained bytes after it still need their own structural
                    # partition; this does not make the fallthrough an observed
                    # route entry or a closed aggregate successor.
                    starts.add(instruction.fallthrough_rip)
            elif (
                allow_external_root_stops
                and address in root_rips
                and instruction.fallthrough_rip not in addresses
            ):
                observed_root_stops.add(address)
            else:
                interior.add(instruction.fallthrough_rip)
                if (
                    instruction.fallthrough_rip not in addresses
                    and len(external_interior_samples)
                    < MAX_CLOSURE_DIAGNOSTIC_SAMPLES
                ):
                    external_interior_samples.append(
                        (address, instruction.fallthrough_rip)
                    )
        else:
            if instruction.fallthrough_rip is not None:
                if (
                    require_successor_closure
                    or instruction.fallthrough_rip in addresses
                ):
                    starts.add(instruction.fallthrough_rip)
            if instruction.direct_target_rip is not None:
                if (
                    require_successor_closure
                    or instruction.direct_target_rip in addresses
                ):
                    starts.add(instruction.direct_target_rip)
        if instruction.terminator in {"call_indirect", "jump_indirect"}:
            targets = target_by_site.get(address)
            if targets is None:
                raise RuntimeBlockIndexError(
                    "runtime indirect instruction lacks one exact site rule"
                )
            starts.update(targets)
        elif address in target_by_site:
            raise RuntimeBlockIndexError(
                "runtime site rule names a nonindirect instruction"
            )
    if observed_counted_aggregates != counted_aggregate_set:
        raise RuntimeBlockIndexError(
            "runtime counted aggregate source instruction differs"
        )
    if set(target_by_site) != {
        address
        for address, instruction in node_by_address.items()
        if instruction.terminator in {"call_indirect", "jump_indirect"}
    }:
        raise RuntimeBlockIndexError(
            "runtime block-index site rules do not exactly cover indirect nodes"
        )
    external_starts = starts - addresses
    external_interior = interior - addresses
    uncovered_addresses = addresses - (starts | interior)
    if external_starts or external_interior or uncovered_addresses:
        raise RuntimeBlockIndexError(
            "runtime block-index roots or successors leave the graph "
            f"(external_starts={len(external_starts)}, "
            f"external_interior={len(external_interior)}, "
            f"uncovered_addresses={len(uncovered_addresses)}, "
            f"observed_root_stops={len(observed_root_stops)}, "
            "observed_counted_aggregates="
            f"{len(observed_counted_aggregates)}, "
            "external_interior_samples=["
            + ",".join(
                f"0x{source:x}->0x{target:x}"
                for source, target in external_interior_samples
            )
            + "])"
        )
    if len(starts) > MAX_DECODED_INSTRUCTIONS:
        raise RuntimeBlockIndexError(
            "runtime block count exceeds graph capacity"
        )

    tails: dict[int, _BlockTail] = {}

    def summarize(start: int) -> _BlockTail:
        current = start
        path: list[RuntimeDecoderInstruction] = []
        traversed = 0
        while current not in tails:
            if traversed % 256 == 0:
                _check_deadline(deadline, "during basic-block traversal")
            traversed += 1
            instruction = node_by_address.get(current)
            if instruction is None:
                raise RuntimeBlockIndexError(
                    "runtime block crosses a decode gap"
                )
            if (
                instruction.terminator != "none"
                or current in observed_root_stops
                or current in observed_counted_aggregates
            ):
                tails[current] = _BlockTail(
                    instruction.runtime_end,
                    instruction.runtime_address,
                    instruction.size,
                    instruction.terminator,
                    _instruction_rsp_delta(instruction),
                    instruction.fallthrough_rip,
                    instruction.direct_target_rip,
                    target_by_site.get(instruction.runtime_address, ()),
                    1,
                    current in observed_root_stops,
                    current in observed_counted_aggregates,
                    False,
                )
                break
            if (
                partition_at_block_starts
                and instruction.fallthrough_rip in starts
            ):
                if current not in coverage_executed_set:
                    raise RuntimeBlockIndexError(
                        "coverage structural partition source is absent from "
                        "authenticated nonempty path rows"
                    )
                tails[current] = _BlockTail(
                    instruction.runtime_end,
                    instruction.runtime_address,
                    instruction.size,
                    instruction.terminator,
                    _instruction_rsp_delta(instruction),
                    instruction.fallthrough_rip,
                    instruction.direct_target_rip,
                    (),
                    1,
                    False,
                    False,
                    True,
                )
                break
            path.append(instruction)
            current = instruction.runtime_end
        tail = tails[current]
        for reverse_index, instruction in enumerate(reversed(path)):
            if reverse_index % 256 == 0:
                _check_deadline(deadline, "during basic-block tail caching")
            aggregate: int | None = None
            instruction_rsp_delta = _instruction_rsp_delta(instruction)
            if instruction_rsp_delta is not None and tail.rsp_delta is not None:
                aggregate = instruction_rsp_delta + tail.rsp_delta
                if not _INT64_MIN <= aggregate <= _INT64_MAX:
                    raise RuntimeBlockIndexError(
                        "runtime block aggregate RSP delta exceeds int64"
                    )
            tail = _BlockTail(
                tail.end_rip,
                tail.terminator_rip,
                tail.terminator_size,
                tail.terminator,
                aggregate,
                tail.fallthrough_rip,
                tail.direct_target_rip,
                tail.indirect_target_rips,
                tail.instruction_count + 1,
                tail.observed_root_stop,
                tail.observed_counted_aggregate,
                tail.coverage_structural_partition,
            )
            tails[instruction.runtime_address] = tail
        return tails[start]

    indexed_rows = tuple(indexed)
    effect_rows = tuple(effects)
    instruction_table_sha256 = _instruction_table_digest(
        indexed_rows,
        deadline,
    )
    stack_effect_table_sha256 = _stack_effect_table_digest(
        effect_rows,
        deadline,
    )
    blocks: list[RuntimeDecoderBlock] = []
    for index, start in enumerate(sorted(starts)):
        if index % 256 == 0:
            _check_deadline(deadline, "during basic-block indexing")
        tail = summarize(start)
        first = ordinal_by_address[start]
        if (
            tail.end_rip - start > MAX_BLOCK_BYTES
            or first > len(indexed_rows) - tail.instruction_count
        ):
            raise RuntimeBlockIndexError(
                "runtime block span exceeds its hard capacity"
            )
        slice_rows = indexed_rows[first:first + tail.instruction_count]
        if (
            not slice_rows
            or slice_rows[0].runtime_address != start
            or slice_rows[-1].runtime_end != tail.end_rip
            or any(
                left.runtime_end != right.runtime_address
                for left, right in zip(slice_rows, slice_rows[1:])
            )
        ):
            raise RuntimeBlockIndexError(
                "runtime block instruction slice is not contiguous"
            )
        blocks.append(RuntimeDecoderBlock(
            start,
            tail.end_rip,
            first,
            tail.instruction_count,
            tail.terminator_rip,
            tail.terminator_size,
            tail.terminator,
            tail.rsp_delta,
            tail.fallthrough_rip,
            tail.direct_target_rip,
            tail.indirect_target_rips,
            _instruction_check_digest(
                instruction_table_sha256,
                first,
                tail.instruction_count,
            ),
            (
                _stack_effect_check_digest(
                    stack_effect_table_sha256,
                    first,
                    tail.instruction_count,
                )
                if typed_program
                else None
            ),
            tail.observed_root_stop,
            tail.observed_counted_aggregate,
            tail.coverage_structural_partition,
        ))
    if partition_at_block_starts:
        if not _blocks_form_exact_instruction_partition(
            blocks, len(indexed_rows)
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime block slices do not form one exact partition"
            )
    _check_deadline(deadline, "after basic-block indexing")
    return (
        indexed_rows,
        effect_rows,
        tuple(blocks),
        instruction_table_sha256,
        stack_effect_table_sha256,
    )


def _payload(
    *,
    schema_version: int,
    backend: str,
    decoder_seal_sha256: str,
    runtime_graph_sha256: str,
    root_rips: tuple[int, ...],
    instructions: tuple[RuntimeIndexedInstruction, ...],
    instruction_table_sha256: str,
    stack_effects: tuple[RuntimeStackEffect, ...],
    stack_effect_table_sha256: str,
    blocks: tuple[RuntimeDecoderBlock, ...],
    deadline_monotonic: float | None,
) -> dict[str, object]:
    _digest(instruction_table_sha256, "runtime instruction-table digest")
    block_rows: list[dict[str, object]] = []
    for index, block in enumerate(blocks):
        if index % 256 == 0:
            _check_deadline(deadline_monotonic, "during block payload construction")
        block_rows.append(block.canonical_payload())
    instruction_rows: list[dict[str, object]] = []
    for index, instruction in enumerate(instructions):
        if index % 256 == 0:
            _check_deadline(
                deadline_monotonic,
                "during indexed-instruction payload construction",
            )
        instruction_rows.append(instruction.canonical_payload())
    payload: dict[str, object] = {
        "backend": backend,
        "blocks": block_rows,
        "complete_runtime_graph_bound": True,
        "confinement_complete": False,
        "decoder_seal_sha256": decoder_seal_sha256,
        "fixed_rsp_effects_bound": schema_version == FIXED_SCHEMA_VERSION,
        "gap_free_history": False,
        "instruction_byte_checks_bound": True,
        "instruction_table_sha256": instruction_table_sha256,
        "instructions": instruction_rows,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "ordered_root_transform_bound": False,
        "root_rips": list(root_rips),
        "rollout_authority": False,
        "runtime_graph_sha256": runtime_graph_sha256,
        "schema_version": schema_version,
        "terminator_transitions_bound": True,
        "verifier_authority": False,
    }
    if schema_version == DYNAMIC_SCHEMA_VERSION:
        effect_rows: list[dict[str, object]] = []
        for index, effect in enumerate(stack_effects):
            if index % 256 == 0:
                _check_deadline(
                    deadline_monotonic,
                    "during stack-effect payload construction",
                )
            effect_rows.append(effect.canonical_payload())
        payload.update({
            "ordered_stack_effect_program_bound": True,
            "stack_effect_table_sha256": stack_effect_table_sha256,
            "stack_effects": effect_rows,
            "typed_stack_effects_bound": True,
        })
    return payload


@dataclass(frozen=True, slots=True, init=False)
class RuntimeDecoderBlockIndex:
    """Provenance-bound immutable lookup over one complete runtime graph."""

    decoder_seal_sha256: str
    runtime_graph_sha256: str
    root_rips: tuple[int, ...]
    instructions: tuple[RuntimeIndexedInstruction, ...]
    instruction_table_sha256: str
    stack_effects: tuple[RuntimeStackEffect, ...]
    stack_effect_table_sha256: str
    blocks: tuple[RuntimeDecoderBlock, ...]
    instruction_count: int
    block_count: int
    index_sha256: str
    schema_version: int
    backend: str
    complete_runtime_graph_bound: bool
    instruction_byte_checks_bound: bool
    fixed_rsp_effects_bound: bool
    typed_stack_effects_bound: bool
    ordered_stack_effect_program_bound: bool
    terminator_transitions_bound: bool
    ordered_root_transform_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _source_seal: LiveDecoderSeal = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        source_seal: LiveDecoderSeal,
        root_rips: tuple[int, ...],
        instructions: tuple[RuntimeIndexedInstruction, ...],
        instruction_table_sha256: str,
        stack_effects: tuple[RuntimeStackEffect, ...],
        stack_effect_table_sha256: str,
        blocks: tuple[RuntimeDecoderBlock, ...],
        index_sha256: str,
        schema_version: int,
        backend: str,
        typed_program: bool,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("RuntimeDecoderBlockIndex is builder-minted")
        if (
            type(schema_version) is not int
            or type(backend) is not str
            or type(typed_program) is not bool
            or (schema_version, backend, typed_program)
            not in {
                (FIXED_SCHEMA_VERSION, FIXED_BACKEND, False),
                (DYNAMIC_SCHEMA_VERSION, DYNAMIC_BACKEND, True),
            }
        ):
            raise TypeError("runtime block-index contract is malformed")
        values = {
            "decoder_seal_sha256": _bound_digest(
                source_seal.seal_sha256,
                "decoder seal digest",
            ),
            "runtime_graph_sha256": _bound_digest(
                source_seal.runtime_graph_sha256,
                "runtime graph digest",
            ),
            "root_rips": root_rips,
            "instructions": instructions,
            "instruction_table_sha256": _bound_digest(
                instruction_table_sha256,
                "instruction-table digest",
            ),
            "stack_effects": stack_effects,
            "stack_effect_table_sha256": _bound_digest(
                stack_effect_table_sha256,
                "stack-effect table digest",
            ),
            "blocks": blocks,
            "instruction_count": len(instructions),
            "block_count": len(blocks),
            "index_sha256": index_sha256,
            "schema_version": schema_version,
            "backend": backend,
            "complete_runtime_graph_bound": True,
            "instruction_byte_checks_bound": True,
            "fixed_rsp_effects_bound": not typed_program,
            "typed_stack_effects_bound": typed_program,
            "ordered_stack_effect_program_bound": typed_program,
            "terminator_transitions_bound": True,
            "ordered_root_transform_bound": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_source_seal": source_seal,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        deadline = _deadline(deadline_monotonic)
        if (
            self._provenance is not _TOKEN
            or type(self._source_seal) is not LiveDecoderSeal
            or type(self.schema_version) is not int
            or type(self.backend) is not str
            or (self.schema_version, self.backend) not in {
                (FIXED_SCHEMA_VERSION, FIXED_BACKEND),
                (DYNAMIC_SCHEMA_VERSION, DYNAMIC_BACKEND),
            }
            or type(self.decoder_seal_sha256) is not str
            or _SHA256_RE.fullmatch(self.decoder_seal_sha256) is None
            or type(self.runtime_graph_sha256) is not str
            or _SHA256_RE.fullmatch(self.runtime_graph_sha256) is None
            or type(self.index_sha256) is not str
            or _SHA256_RE.fullmatch(self.index_sha256) is None
            or type(self.instruction_table_sha256) is not str
            or _SHA256_RE.fullmatch(self.instruction_table_sha256) is None
            or type(self.stack_effect_table_sha256) is not str
            or _SHA256_RE.fullmatch(self.stack_effect_table_sha256) is None
            or self.complete_runtime_graph_bound is not True
            or self.instruction_byte_checks_bound is not True
            or self.fixed_rsp_effects_bound
            is not (self.schema_version == FIXED_SCHEMA_VERSION)
            or self.typed_stack_effects_bound
            is not (self.schema_version == DYNAMIC_SCHEMA_VERSION)
            or self.ordered_stack_effect_program_bound
            is not (self.schema_version == DYNAMIC_SCHEMA_VERSION)
            or self.terminator_transitions_bound is not True
            or self.ordered_root_transform_bound is not False
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.non_authoritative is not True
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or type(self.root_rips) is not tuple
            or type(self.instructions) is not tuple
            or type(self.stack_effects) is not tuple
            or type(self.blocks) is not tuple
            or any(type(root) is not int for root in self.root_rips)
            or any(
                type(instruction) is not RuntimeIndexedInstruction
                for instruction in self.instructions
            )
            or any(
                type(effect) is not RuntimeStackEffect
                for effect in self.stack_effects
            )
            or any(type(block) is not RuntimeDecoderBlock for block in self.blocks)
            or type(self.instruction_count) is not int
            or type(self.block_count) is not int
            or not 0 < self.instruction_count <= MAX_DECODED_INSTRUCTIONS
            or not 0 < self.block_count <= MAX_DECODED_INSTRUCTIONS
            or self.instruction_count != len(self.instructions)
            or len(self.stack_effects)
            != (
                self.instruction_count
                if self.schema_version == DYNAMIC_SCHEMA_VERSION
                else 0
            )
            or self.block_count != len(self.blocks)
        ):
            raise RuntimeBlockIndexError(
                "runtime block-index provenance or flags are stale"
            )
        replayed_instruction_rows: list[RuntimeIndexedInstruction] = []
        for index, instruction in enumerate(self.instructions):
            if index % 256 == 0:
                _check_deadline(deadline, "during private instruction replay")
            replayed_instruction_rows.append(
                _replay_indexed_instruction(instruction)
            )
        replayed_instructions = tuple(replayed_instruction_rows)
        replayed_effect_rows: list[RuntimeStackEffect] = []
        for index, effect in enumerate(self.stack_effects):
            if index % 256 == 0:
                _check_deadline(deadline, "during private stack-effect replay")
            replayed_effect_rows.append(_replay_stack_effect(effect))
        replayed_effects = tuple(replayed_effect_rows)
        replayed_block_rows: list[RuntimeDecoderBlock] = []
        for index, block in enumerate(self.blocks):
            if index % 256 == 0:
                _check_deadline(deadline, "during private block replay")
            replayed_block_rows.append(_replay_block(block))
        replayed_blocks = tuple(replayed_block_rows)
        if (
            replayed_instructions != self.instructions
            or replayed_effects != self.stack_effects
            or replayed_blocks != self.blocks
            or self.root_rips != tuple(sorted(set(self.root_rips)))
            or self.instructions
            != tuple(sorted(
                self.instructions,
                key=lambda instruction: instruction.runtime_address,
            ))
            or self.blocks
            != tuple(sorted(self.blocks, key=lambda block: block.start_rip))
            or (
                self.schema_version == DYNAMIC_SCHEMA_VERSION
                and tuple(
                    effect.runtime_address for effect in self.stack_effects
                )
                != tuple(
                    instruction.runtime_address
                    for instruction in self.instructions
                )
            )
        ):
            raise RuntimeBlockIndexError(
                "runtime block-index containers are stale"
            )
        graph, roots, sites = _sealed_inputs(self._source_seal, deadline)
        (
            expected_instructions,
            expected_stack_effects,
            expected_blocks,
            expected_instruction_table_sha256,
            expected_stack_effect_table_sha256,
        ) = _derive_runtime_block_rows(
            graph,
            roots,
            sites,
            deadline_monotonic=deadline,
        )
        decoder_seal_sha256 = _bound_digest(
            self._source_seal.seal_sha256,
            "decoder seal digest",
        )
        runtime_graph_sha256 = _bound_digest(
            self._source_seal.runtime_graph_sha256,
            "runtime graph digest",
        )
        expected_schema, expected_backend, _typed_program = _index_contract(graph)
        payload = _payload(
            schema_version=expected_schema,
            backend=expected_backend,
            decoder_seal_sha256=decoder_seal_sha256,
            runtime_graph_sha256=runtime_graph_sha256,
            root_rips=roots,
            instructions=expected_instructions,
            instruction_table_sha256=expected_instruction_table_sha256,
            stack_effects=expected_stack_effects,
            stack_effect_table_sha256=expected_stack_effect_table_sha256,
            blocks=expected_blocks,
            deadline_monotonic=deadline,
        )
        encoded = _canonical_bytes(payload, deadline_monotonic=deadline)
        expected_digest = hashlib.sha256(
            (
                b"c-models-runtime-decoder-block-index-v2\0"
                if expected_schema == DYNAMIC_SCHEMA_VERSION
                else b"c-models-runtime-decoder-block-index-v1\0"
            )
            + encoded
        ).hexdigest()
        if (
            self.schema_version != expected_schema
            or self.backend != expected_backend
            or self.decoder_seal_sha256 != decoder_seal_sha256
            or self.runtime_graph_sha256 != runtime_graph_sha256
            or self.root_rips != roots
            or self.instructions != expected_instructions
            or self.instruction_table_sha256
            != expected_instruction_table_sha256
            or self.stack_effects != expected_stack_effects
            or self.stack_effect_table_sha256
            != expected_stack_effect_table_sha256
            or self.blocks != expected_blocks
            or self.index_sha256 != expected_digest
        ):
            raise RuntimeBlockIndexError(
                "runtime block-index binding is stale"
            )
        return encoded

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_bytes(deadline_monotonic)
        return self.index_sha256

    def block_at(self, rip: int) -> RuntimeDecoderBlock | None:
        """Return a row by binary search after the caller validates the index."""
        if type(rip) is not int:
            return None
        low = 0
        high = len(self.blocks)
        while low < high:
            middle = (low + high) // 2
            if self.blocks[middle].start_rip < rip:
                low = middle + 1
            else:
                high = middle
        if low < len(self.blocks) and self.blocks[low].start_rip == rip:
            return self.blocks[low]
        return None

    def stack_effect_program_for(
        self,
        block: RuntimeDecoderBlock,
    ) -> tuple[RuntimeStackEffect, ...] | None:
        """Return one validated typed block program, never a fixed surrogate."""
        if (
            type(block) is not RuntimeDecoderBlock
            or self.ordered_stack_effect_program_bound is not True
        ):
            return None
        try:
            self.canonical_bytes()
        except (RuntimeBlockIndexError, TypeError, ValueError):
            return None
        canonical = self.block_at(block.start_rip)
        if canonical is not block:
            return None
        first = block.first_instruction_index
        effects = self.stack_effects[first:first + block.instruction_count]
        if (
            len(effects) != block.instruction_count
            or block.stack_effect_program_sha256
            != _stack_effect_check_digest(
                self.stack_effect_table_sha256,
                first,
                block.instruction_count,
            )
        ):
            return None
        return effects

    def attests_live_bytes(
        self,
        block: RuntimeDecoderBlock,
        live_bytes: bytes,
    ) -> bool:
        """Revalidate and check one block's live bytes without decoding again.

        This correctness helper revalidates the complete source seal.  A live
        collector must instead snapshot the validated primitive rows once and
        protect that hot state across every resume/stop transition.
        """
        if type(block) is not RuntimeDecoderBlock or type(live_bytes) is not bytes:
            return False
        try:
            self.canonical_bytes()
        except (RuntimeBlockIndexError, TypeError, ValueError):
            return False
        canonical = self.block_at(block.start_rip)
        if canonical is not block:
            return False
        first = block.first_instruction_index
        rows = self.instructions[first:first + block.instruction_count]
        if len(live_bytes) != block.end_rip - block.start_rip:
            return False
        for instruction in rows:
            offset = instruction.runtime_address - block.start_rip
            if (
                offset < 0
                or offset + instruction.size > len(live_bytes)
                or hashlib.sha256(
                    live_bytes[offset:offset + instruction.size]
                ).hexdigest()
                != instruction.byte_sha256
            ):
                return False
        return True

    def collector_snapshot_inputs(
        self,
        deadline_monotonic: float | None = None,
    ) -> RuntimeCollectorBinding:
        """Return revalidated primitive anchors for one immutable snapshot.

        This does not mint a collector or make observation claims.  The
        consumer must deep-copy these rows, bind any exceptional transition,
        and protect its own hot state before a tracee resume.
        """
        deadline = _deadline(deadline_monotonic)

        def source_state() -> tuple[
            tuple[object, ...],
            tuple[object, ...],
        ]:
            seal = self._source_seal
            policy = seal._policy
            values = (
                self.index_sha256,
                self.decoder_seal_sha256,
                self.runtime_graph_sha256,
                self.instruction_table_sha256,
                self.stack_effect_table_sha256,
                self.instruction_count,
                self.block_count,
                self.schema_version,
                self.backend,
                self.complete_runtime_graph_bound,
                self.instruction_byte_checks_bound,
                self.fixed_rsp_effects_bound,
                self.typed_stack_effects_bound,
                self.ordered_stack_effect_program_bound,
                self.terminator_transitions_bound,
                self.ordered_root_transform_bound,
                self.live_collector_provenance_bound,
                self.gap_free_history,
                self.confinement_complete,
                self.non_authoritative,
                self.verifier_authority,
                self.rollout_authority,
                seal.policy_sha256,
                seal.runtime_object_seal_sha256,
                seal.snapshot_pid,
                seal.snapshot_start_time_ticks,
                seal.snapshot_sha256,
                seal.schema_version,
                seal.backend,
                policy.policy_sha256,
                policy.image_sha256,
                policy.root_startup_site.object_index,
                policy.root_startup_site.virtual_address,
                policy.libc_start_main_target.object_index,
                policy.libc_start_main_target.virtual_address,
                policy.libc_main_call_site.object_index,
                policy.libc_main_call_site.virtual_address,
                policy.main_target.object_index,
                policy.main_target.virtual_address,
            )
            references = (
                self._source_seal,
                self.root_rips,
                self.instructions,
                self.stack_effects,
                self.blocks,
                seal._policy,
                seal.load_biases,
                policy.object_paths,
                policy.object_sha256s,
                policy.object_elf_types,
                policy.root_startup_site,
                policy.libc_start_main_target,
                policy.libc_main_call_site,
                policy.main_target,
            )
            return values, references

        try:
            before_values, before_references = source_state()
            self.canonical_bytes(deadline)
            validated_values, validated_references = source_state()
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "runtime collector-snapshot source state is stale"
            ) from exc
        if (
            not _same_exact_primitive_row(
                validated_values,
                before_values,
            )
            or any(
                observed is not expected
                for observed, expected in zip(
                    validated_references,
                    before_references,
                    strict=True,
                )
            )
        ):
            raise RuntimeBlockIndexError(
                "runtime collector-snapshot source changed while validated"
            )
        seal = self._source_seal
        policy = seal._policy
        result = RuntimeCollectorBinding(
            policy_sha256=str(seal.policy_sha256),
            runtime_object_seal_sha256=str(
                seal.runtime_object_seal_sha256
            ),
            snapshot_pid=int(seal.snapshot_pid),
            snapshot_start_time_ticks=int(seal.snapshot_start_time_ticks),
            snapshot_sha256=str(seal.snapshot_sha256),
            image_sha256=str(policy.image_sha256),
            object_paths=tuple(str(value) for value in policy.object_paths),
            object_sha256s=tuple(
                str(value) for value in policy.object_sha256s
            ),
            object_elf_types=tuple(
                str(value) for value in policy.object_elf_types
            ),
            load_biases=tuple(
                (int(index), int(bias)) for index, bias in seal.load_biases
            ),
            root_startup_rip=seal.absolute(policy.root_startup_site),
            libc_start_main_rip=seal.absolute(
                policy.libc_start_main_target
            ),
            libc_main_call_rip=seal.absolute(policy.libc_main_call_site),
            main_target_rip=seal.absolute(policy.main_target),
        )
        try:
            after_values, after_references = source_state()
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "runtime collector-snapshot source changed while captured"
            ) from exc
        if (
            not _same_exact_primitive_row(after_values, validated_values)
            or any(
                observed is not expected
                for observed, expected in zip(
                    after_references,
                    validated_references,
                    strict=True,
                )
            )
        ):
            raise RuntimeBlockIndexError(
                "runtime collector-snapshot source changed while captured"
            )
        _check_deadline(deadline, "after collector-snapshot input binding")
        return result

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("RuntimeDecoderBlockIndex cannot be serialized as authority")


def build_runtime_decoder_block_index(
    seal: LiveDecoderSeal,
    deadline_monotonic: float | None = None,
) -> RuntimeDecoderBlockIndex:
    """Build and self-validate a non-authoritative index from one exact seal."""
    deadline = _deadline(deadline_monotonic)
    if type(seal) is not LiveDecoderSeal:
        raise TypeError("runtime block index requires an exact decoder seal")
    graph, roots, sites = _sealed_inputs(seal, deadline)
    (
        instructions,
        stack_effects,
        blocks,
        instruction_table_sha256,
        stack_effect_table_sha256,
    ) = _derive_runtime_block_rows(
        graph,
        roots,
        sites,
        deadline_monotonic=deadline,
    )
    decoder_seal_sha256 = _bound_digest(
        seal.seal_sha256,
        "decoder seal digest",
    )
    runtime_graph_sha256 = _bound_digest(
        seal.runtime_graph_sha256,
        "runtime graph digest",
    )
    schema_version, backend, typed_program = _index_contract(graph)
    payload = _payload(
        schema_version=schema_version,
        backend=backend,
        decoder_seal_sha256=decoder_seal_sha256,
        runtime_graph_sha256=runtime_graph_sha256,
        root_rips=roots,
        instructions=instructions,
        instruction_table_sha256=instruction_table_sha256,
        stack_effects=stack_effects,
        stack_effect_table_sha256=stack_effect_table_sha256,
        blocks=blocks,
        deadline_monotonic=deadline,
    )
    encoded = _canonical_bytes(payload, deadline_monotonic=deadline)
    result = RuntimeDecoderBlockIndex(
        _TOKEN,
        source_seal=seal,
        root_rips=roots,
        instructions=instructions,
        instruction_table_sha256=instruction_table_sha256,
        stack_effects=stack_effects,
        stack_effect_table_sha256=stack_effect_table_sha256,
        blocks=blocks,
        index_sha256=hashlib.sha256(
            (
                b"c-models-runtime-decoder-block-index-v2\0"
                if schema_version == DYNAMIC_SCHEMA_VERSION
                else b"c-models-runtime-decoder-block-index-v1\0"
            )
            + encoded
        ).hexdigest(),
        schema_version=schema_version,
        backend=backend,
        typed_program=typed_program,
    )
    result.canonical_bytes(deadline)
    _check_deadline(deadline, "after index construction")
    return result


class _CoverageIndexComponents(NamedTuple):
    coverage_site_graph_sha256: str
    path_binding_sha256: str
    transform_registry_sha256: str
    evidence_carrier_sha256: str
    decoder_policy_sha256: str
    decoder_seal_sha256: str
    runtime_object_seal_sha256: str
    load_biases_sha256: str
    runtime_graph_sha256: str
    root_rips: tuple[int, ...]
    route_entry_rips: tuple[int, ...]
    coverage_executed_rips: tuple[int, ...]
    counted_aggregate_rips: tuple[int, ...]
    counted_path_ids: tuple[int, ...]
    runtime_instructions: tuple[RuntimeDecoderInstruction, ...]
    instructions: tuple[RuntimeIndexedInstruction, ...]
    instruction_table_sha256: str
    stack_effects: tuple[RuntimeStackEffect, ...]
    stack_effect_table_sha256: str
    blocks: tuple[RuntimeDecoderBlock, ...]
    collector: CoverageRuntimeCollectorBinding


def _coverage_carrier_snapshot(
    evidence_carrier: bytes,
    evidence_carrier_snapshot: object,
    evidence_carrier_sha256: str,
    return_binding: PreRootReturnWordBinding,
    indirect_binding: PreRootIndirectTargetBinding,
    *,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    held_object_bytes: tuple[bytes, ...],
    executable_segments: dict[int, tuple[object, ...]],
    deadline_monotonic: float | None,
) -> tuple[dict[str, object], dict[str, object], CoverageRuntimeCollectorBinding]:
    """Authenticate canonical carrier bytes before decoding their JSON."""
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before coverage carrier authentication")
    if (
        type(evidence_carrier) is not bytes
        or not evidence_carrier
        or len(evidence_carrier) > MAX_COVERAGE_CARRIER_BYTES
        or type(evidence_carrier_sha256) is not str
        or _SHA256_RE.fullmatch(evidence_carrier_sha256) is None
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index evidence carrier digest differs"
        )
    carrier_hasher = hashlib.sha256()
    for offset in range(0, len(evidence_carrier), 1 << 20):
        _check_deadline(deadline, "during coverage carrier hashing")
        carrier_hasher.update(evidence_carrier[offset:offset + (1 << 20)])
    if carrier_hasher.hexdigest() != evidence_carrier_sha256:
        raise RuntimeBlockIndexError(
            "coverage runtime index evidence carrier digest differs"
        )
    _check_deadline(deadline, "before coverage carrier snapshot binding")
    if type(evidence_carrier_snapshot) is not dict:
        raise RuntimeBlockIndexError(
            "coverage runtime index evidence carrier snapshot is malformed"
        )
    carrier = evidence_carrier_snapshot
    try:
        return_binding.canonical_payload()
        indirect_binding.canonical_payload()
    except (PreRootPathError, TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError(
            "coverage runtime index saved-carrier binding is stale"
        ) from exc
    shared = (
        return_binding.evidence_carrier_sha256,
        return_binding.decoder_policy_sha256,
        return_binding.decoder_seal_sha256,
        return_binding.runtime_object_seal_sha256,
        return_binding.load_biases_sha256,
    )
    if (
        return_binding.registry_coverage_complete is not False
        or indirect_binding.registry_coverage_complete is not False
        or shared
        != (
            indirect_binding.evidence_carrier_sha256,
            indirect_binding.decoder_policy_sha256,
            indirect_binding.decoder_seal_sha256,
            indirect_binding.runtime_object_seal_sha256,
            indirect_binding.load_biases_sha256,
        )
        or shared[0] != evidence_carrier_sha256
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index return/indirect binding differs"
        )
    decoder_source = carrier.get("trace")
    if type(decoder_source) is not dict:
        decoder_source = carrier
    if (
        type(decoder_source) is not dict
        or decoder_source.get("decoder_policy_sha256") != shared[1]
        or decoder_source.get("decoder_seal_sha256") != shared[2]
        or carrier.get("decoder_policy_sha256") != shared[1]
        or carrier.get("decoder_seal_sha256") != shared[2]
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index carrier decoder binding differs"
        )
    evidence = decoder_source.get("decoder_seal_evidence")
    evidence_keys = {
        "backend",
        "confinement_complete",
        "gap_free_history",
        "live_collector_provenance_bound",
        "load_biases",
        "load_biases_bound",
        "non_authoritative",
        "policy_sha256",
        "rollout_authority",
        "runtime_object_seal_bound",
        "runtime_object_seal_sha256",
        "runtime_spans",
        "schema_version",
        "snapshot_pid",
        "snapshot_sha256",
        "snapshot_start_time_ticks",
        "verifier_authority",
    }
    if type(evidence) is not dict or set(evidence) != evidence_keys:
        raise RuntimeBlockIndexError(
            "coverage runtime index decoder-seal evidence is malformed"
        )
    try:
        encoded_evidence = json.dumps(
            evidence,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise RuntimeBlockIndexError(
            "coverage runtime index decoder-seal evidence is malformed"
        ) from exc
    if (
        hashlib.sha256(encoded_evidence).hexdigest() != shared[2]
        or evidence.get("backend")
        != "runtime-object-bound-live-decoder-x86_64-v1"
        or evidence.get("schema_version") != 1
        or evidence.get("policy_sha256") != shared[1]
        or evidence.get("runtime_object_seal_sha256") != shared[3]
        or type(evidence.get("runtime_spans")) is not list
        or not evidence["runtime_spans"]
        or type(evidence.get("snapshot_pid")) is not int
        or evidence["snapshot_pid"] <= 0
        or type(evidence.get("snapshot_start_time_ticks")) is not int
        or evidence["snapshot_start_time_ticks"] <= 0
        or type(evidence.get("snapshot_sha256")) is not str
        or _SHA256_RE.fullmatch(evidence["snapshot_sha256"]) is None
        or any(
            evidence.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "load_biases_bound": True,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_object_seal_bound": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index decoder-seal evidence differs"
        )
    load_rows = evidence.get("load_biases")
    if type(load_rows) is not list or not load_rows:
        raise RuntimeBlockIndexError(
            "coverage runtime index load-bias table is malformed"
        )
    load_biases: list[tuple[int, int]] = []
    for object_index, row in enumerate(load_rows):
        if (
            type(row) is not list
            or len(row) != 2
            or row[0] != object_index
            or type(row[1]) is not int
            or not 0 <= row[1] <= _UINT64_MAX
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index load-bias row is malformed"
            )
        load_biases.append((object_index, row[1]))
    load_biases_sha256 = hashlib.sha256(
        json.dumps(
            load_rows,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    if load_biases_sha256 != shared[4]:
        raise RuntimeBlockIndexError(
            "coverage runtime index load-bias digest differs"
        )
    if (
        len(load_biases) != len(decoded_objects)
        or len(load_biases) != len(held_object_bytes)
        or set(executable_segments) != set(range(len(load_biases)))
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index load-bias/object table differs"
        )
    runtime_spans = evidence["runtime_spans"]
    runtime_span_keys = {
        "decode_manifest_sha256",
        "end_virtual_address",
        "load_bias",
        "object_index",
        "raw_sha256",
        "runtime_end",
        "runtime_start",
        "start_virtual_address",
    }
    previous_span: tuple[int, int, int] | None = None
    for span_index, row in enumerate(runtime_spans):
        if span_index % 64 == 0:
            _check_deadline(deadline, "during decoder runtime-span binding")
        if type(row) is not dict or set(row) != runtime_span_keys:
            raise RuntimeBlockIndexError(
                "coverage runtime index decoder runtime span is malformed"
            )
        object_index = row.get("object_index")
        start = row.get("start_virtual_address")
        end = row.get("end_virtual_address")
        if (
            type(object_index) is not int
            or not 0 <= object_index < len(decoded_objects)
            or type(start) is not int
            or type(end) is not int
            or not 0 < start < end <= _UINT64_MAX
            or load_biases[object_index][1] > _UINT64_MAX - end
            or row.get("load_bias") != load_biases[object_index][1]
            or row.get("runtime_start")
            != load_biases[object_index][1] + start
            or row.get("runtime_end") != load_biases[object_index][1] + end
            or type(row.get("raw_sha256")) is not str
            or _SHA256_RE.fullmatch(row["raw_sha256"]) is None
            or type(row.get("decode_manifest_sha256")) is not str
            or _SHA256_RE.fullmatch(row["decode_manifest_sha256"]) is None
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index decoder runtime span differs"
            )
        span_key = (object_index, start, end)
        if previous_span is not None and span_key <= previous_span:
            raise RuntimeBlockIndexError(
                "coverage runtime index decoder runtime spans are noncanonical"
            )
        previous_span = span_key
        # The saved graphless decoder and the coverage decoder intentionally
        # select different span sets, so their exact-span manifest digests are
        # not interchangeable.  The saved digest is authenticated by the
        # decoder-seal digest above; independently bind its range here to the
        # same exact held object and one file-backed executable segment.
        matching_segments = tuple(
            segment
            for segment in executable_segments.get(object_index, ())
            if segment.virtual_address <= start
            and end <= segment.virtual_address + segment.file_size
        )
        if len(matching_segments) != 1:
            raise RuntimeBlockIndexError(
                "coverage runtime index decoder runtime span lacks held bytes"
            )
        segment = matching_segments[0]
        file_start = segment.file_offset + start - segment.virtual_address
        file_end = file_start + end - start
        raw = held_object_bytes[object_index][file_start:file_end]
        if (
            len(raw) != end - start
            or hashlib.sha256(raw).hexdigest() != row["raw_sha256"]
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index decoder runtime span bytes differ"
            )
    _check_deadline(deadline, "after decoder runtime-span binding")
    collector = CoverageRuntimeCollectorBinding(
        "", "", "", evidence_carrier_sha256,
        shared[1], shared[2], shared[3], shared[4],
        evidence["snapshot_pid"],
        evidence["snapshot_start_time_ticks"],
        evidence["snapshot_sha256"],
        (), (), (), tuple(load_biases),
    )
    return carrier, evidence, collector


def _coverage_bound_path_rows(
    path: object,
    source: object,
    instruction_map: dict[object, object],
) -> tuple[tuple[object, object], ...]:
    """Recover only rows authenticated by one nonempty bound coverage path."""
    instruction_count = getattr(path, "instruction_count", None)
    if instruction_count == 0:
        return ()
    if getattr(path, "structure_decoded", None) is True:
        try:
            return _bound_path_rows(path, source, instruction_map)
        except PreRootPathError as exc:
            raise RuntimeBlockIndexError(
                "coverage runtime index route reconstruction differs"
            ) from exc
    if (
        getattr(path, "stop_class", None)
        not in {"counted_cycle", "counted_loop"}
        or getattr(path, "terminator", None) != "counted_aggregate"
        or instruction_count != 1
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index unresolved route is unsupported"
        )
    instruction = instruction_map.get(source)
    if instruction is None or _path_digest(((source, instruction),)) != getattr(
        path, "path_sha256", None
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index counted route differs"
        )
    return ((source, instruction),)


def _coverage_index_components(
    coverage_graph: object,
    path_binding: PreRootPathBinding,
    transform_registry: PreRootTransformCaptureRegistry,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    *,
    held_object_bytes: tuple[bytes, ...],
    evidence_carrier: bytes,
    evidence_carrier_snapshot: object,
    evidence_carrier_sha256: str,
    return_binding: PreRootReturnWordBinding,
    indirect_binding: PreRootIndirectTargetBinding,
    deadline_monotonic: float | None,
) -> _CoverageIndexComponents:
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before coverage runtime-index binding")
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("coverage runtime index requires an exact path binding")
    if type(transform_registry) is not PreRootTransformCaptureRegistry:
        raise TypeError(
            "coverage runtime index requires an exact transform registry"
        )
    if type(return_binding) is not PreRootReturnWordBinding:
        raise TypeError("coverage runtime index requires an exact return binding")
    if type(indirect_binding) is not PreRootIndirectTargetBinding:
        raise TypeError("coverage runtime index requires an exact indirect binding")
    try:
        graph = _snapshot_site_graph(coverage_graph)
        path_binding.canonical_payload()
        transform_registry.canonical_payload()
    except (PreRootPathError, TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError(
            "coverage runtime index graph/path provenance is stale"
        ) from exc
    if graph.get("schema") != COVERAGE_SCHEMA:
        raise RuntimeBlockIndexError(
            "coverage runtime index requires an authenticated coverage graph"
        )
    graph_sha256 = graph.get("site_graph_sha256")
    if (
        type(graph_sha256) is not str
        or graph_sha256 != path_binding.site_graph_sha256
        or graph_sha256 != transform_registry.site_graph_sha256
        or path_binding.binding_sha256
        != transform_registry.path_binding_sha256
        or return_binding.site_graph_sha256 != graph_sha256
        or indirect_binding.site_graph_sha256 != graph_sha256
        or return_binding.path_binding_sha256 != path_binding.binding_sha256
        or indirect_binding.path_binding_sha256 != path_binding.binding_sha256
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index graph/path cross-binding differs"
        )
    objects = graph.get("objects")
    sites = graph.get("sites")
    transitions = graph.get("transitions")
    if (
        type(objects) is not list
        or type(sites) is not list
        or type(transitions) is not list
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index graph tables are unavailable"
        )
    if (
        type(held_object_bytes) is not tuple
        or len(held_object_bytes) != len(objects)
        or any(
            type(raw) is not bytes or len(raw) > MAX_HELD_OBJECT_BYTES
            for raw in held_object_bytes
        )
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index held-object table is malformed"
        )
    for object_index, (row, raw) in enumerate(zip(objects, held_object_bytes)):
        if (
            type(row) is not list
            or len(row) != 3
            or row[0] != object_index
            or type(row[2]) is not str
            or hashlib.sha256(raw).hexdigest() != row[2]
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index held object differs"
            )
    try:
        instruction_map, decoded_digests, segments = _instruction_index(
            objects, decoded_objects, deadline
        )
        locations = _bind_site_windows(
            sites,
            instruction_map,
            segments,
            deadline,
            held_object_bytes,
        )
    except (PreRootPathError, TypeError, ValueError) as exc:
        raise RuntimeBlockIndexError(
            "coverage runtime index decoded objects are stale"
        ) from exc
    identities = tuple(
        (index, row[1], row[2])
        for index, row in enumerate(objects)
        if type(row) is list and len(row) == 3
    )
    if (
        decoded_digests != path_binding.decoded_object_result_sha256s
        or decoded_digests
        != transform_registry.decoded_object_result_sha256s
        or identities != transform_registry.object_identities
        or len(decoded_objects) != len(objects)
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index object/decoder binding differs"
        )
    carrier, _evidence, blank_collector = _coverage_carrier_snapshot(
        evidence_carrier,
        evidence_carrier_snapshot,
        evidence_carrier_sha256,
        return_binding,
        indirect_binding,
        decoded_objects=decoded_objects,
        held_object_bytes=held_object_bytes,
        executable_segments=segments,
        deadline_monotonic=deadline,
    )
    del carrier, _evidence
    if len(blank_collector.load_biases) != len(objects):
        raise RuntimeBlockIndexError(
            "coverage runtime index load-bias table is incomplete"
        )
    object_paths = tuple(row[1] for row in objects)
    object_sha256s = tuple(row[2] for row in objects)
    object_elf_types = tuple(item.request.elf_type for item in decoded_objects)
    collector = blank_collector._replace(
        coverage_site_graph_sha256=graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        transform_registry_sha256=transform_registry.registry_sha256,
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
    )

    if len(path_binding.transition_path_ids) != len(transitions):
        raise RuntimeBlockIndexError(
            "coverage runtime index transition/path table differs"
        )
    used_locations: set[object] = set(locations)
    coverage_executed_locations: set[object] = set()
    indirect_targets: dict[int, set[int]] = {}
    root_locations: set[object] = set()
    counted_aggregate_locations: set[object] = set()
    counted_path_ids: set[int] = set()
    for transition_index, (transition, path_id) in enumerate(
        zip(transitions, path_binding.transition_path_ids, strict=True)
    ):
        if transition_index % 256 == 0:
            _check_deadline(deadline, "during coverage route reconstruction")
        if (
            type(transition) is not list
            or len(transition) != 8
            or type(path_id) is not int
            or not 0 <= path_id < len(path_binding.paths)
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index transition row is malformed"
            )
        source_id, target_id = transition[0], transition[1]
        if (
            type(source_id) is not int
            or type(target_id) is not int
            or not 0 <= source_id < len(locations)
            or not 0 <= target_id < len(locations)
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index transition site is malformed"
            )
        path = path_binding.paths[path_id]
        if path.source_site_id != source_id or path.target_site_id != target_id:
            raise RuntimeBlockIndexError(
                "coverage runtime index transition/path identity differs"
            )
        source = locations[source_id]
        target = locations[target_id]
        if (
            path.structure_decoded is False
            and getattr(path, "stop_class", None)
            in {"counted_cycle", "counted_loop"}
            and getattr(path, "terminator", None) == "counted_aggregate"
        ):
            counted_aggregate_locations.add(source)
            counted_path_ids.add(path_id)
        rows = _coverage_bound_path_rows(path, source, instruction_map)
        used_locations.update(location for location, _instruction in rows)
        coverage_executed_locations.update(
            location for location, _instruction in rows
        )
        if rows:
            terminal_location, terminal_instruction = rows[-1]
            if terminal_instruction.terminator in {
                "call_direct",
                "jump_direct",
                "conditional",
            } and (
                target.object_index != terminal_location.object_index
                or terminal_instruction.direct_target_rip
                != target.virtual_address
            ):
                raise RuntimeBlockIndexError(
                    "coverage runtime index direct route target differs"
                )
            if terminal_instruction.terminator == "syscall" and (
                target.object_index != terminal_location.object_index
                or terminal_instruction.fallthrough_rip
                != target.virtual_address
            ):
                raise RuntimeBlockIndexError(
                    "coverage runtime index syscall route target differs"
                )
        if transition[3] == "root":
            root_locations.add(source)
        if rows and rows[-1][1].terminator in {
            "call_indirect",
            "jump_indirect",
        }:
            terminal_location = rows[-1][0]
            load_bias = blank_collector.load_biases[
                terminal_location.object_index
            ][1]
            terminal_rip = load_bias + terminal_location.virtual_address
            target_bias = blank_collector.load_biases[target.object_index][1]
            target_rip = target_bias + target.virtual_address
            indirect_targets.setdefault(terminal_rip, set()).add(target_rip)
    if len(root_locations) != 1 or used_locations != set(instruction_map):
        raise RuntimeBlockIndexError(
            "coverage runtime index route instruction coverage differs"
        )
    expected_counted_path_ids = {
        path_id
        for path_id, path in enumerate(path_binding.paths)
        if path.structure_decoded is False
        and getattr(path, "stop_class", None)
        in {"counted_cycle", "counted_loop"}
        and getattr(path, "terminator", None) == "counted_aggregate"
    }
    if counted_path_ids != expected_counted_path_ids:
        raise RuntimeBlockIndexError(
            "coverage runtime index counted path roles differ"
        )
    effect_by_location = {
        effect.location: effect for effect in transform_registry.effects
    }
    typed_locations = {
        location
        for location in used_locations
        if instruction_map[location].rsp_transform is not None
        or instruction_map[location].ssp_transform is not None
    }
    if typed_locations != set(effect_by_location):
        raise RuntimeBlockIndexError(
            "coverage runtime index typed-effect coverage differs"
        )
    for location, effect in effect_by_location.items():
        instruction = instruction_map[location]
        if (
            instruction.raw_bytes != effect.raw_bytes
            or instruction.mnemonic != effect.mnemonic
            or instruction.operands != effect.operands
            or instruction.rsp_transform != effect.rsp_transform
            or instruction.ssp_transform != effect.ssp_transform
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime index transform registry differs"
            )
    biases = dict(blank_collector.load_biases)
    runtime_rows: list[RuntimeDecoderInstruction] = []
    for location in sorted(used_locations):
        instruction = instruction_map[location]
        bias = biases[location.object_index]
        if location.virtual_address > _UINT64_MAX - bias:
            raise RuntimeBlockIndexError(
                "coverage runtime index instruction address overflows"
            )

        def absolute(value: int | None) -> int | None:
            if value is None:
                return None
            if value > _UINT64_MAX - bias:
                raise RuntimeBlockIndexError(
                    "coverage runtime index edge address overflows"
                )
            return bias + value

        runtime_rows.append(RuntimeDecoderInstruction(
            location,
            len(instruction.raw_bytes),
            (
                None
                if instruction.rsp_transform is not None
                or instruction.ssp_transform is not None
                else instruction.stack_delta
            ),
            bias,
            bias + location.virtual_address,
            instruction.terminator,
            absolute(instruction.fallthrough_rip),
            absolute(instruction.direct_target_rip),
            instruction.byte_digest,
            instruction.rsp_transform,
            instruction.ssp_transform,
        ))
    runtime_instructions = tuple(sorted(
        runtime_rows, key=lambda item: item.runtime_address
    ))
    if not any(
        row.rsp_transform is not None or row.ssp_transform is not None
        for row in runtime_instructions
    ):
        raise RuntimeBlockIndexError(
            "coverage runtime index requires one typed effect"
        )
    root_rips = tuple(sorted(
        biases[location.object_index] + location.virtual_address
        for location in root_locations
    ))
    route_entry_rips = tuple(sorted({
        biases[location.object_index] + location.virtual_address
        for location in locations
    }))
    coverage_executed_rips = tuple(sorted({
        biases[location.object_index] + location.virtual_address
        for location in coverage_executed_locations
    }))
    counted_aggregate_rips = tuple(sorted(
        biases[location.object_index] + location.virtual_address
        for location in counted_aggregate_locations
    ))
    canonical_counted_path_ids = tuple(sorted(counted_path_ids))
    site_targets = tuple(sorted(
        (site, tuple(sorted(targets)))
        for site, targets in indirect_targets.items()
    ))
    (
        indexed,
        effects,
        blocks,
        instruction_table_sha256,
        stack_effect_table_sha256,
    ) = _derive_runtime_block_rows(
        runtime_instructions,
        root_rips,
        site_targets,
        route_entry_rips=route_entry_rips,
        counted_aggregate_rips=counted_aggregate_rips,
        coverage_executed_rips=coverage_executed_rips,
        require_successor_closure=False,
        allow_external_root_stops=True,
        partition_at_block_starts=True,
        deadline_monotonic=deadline,
    )
    runtime_instruction_payloads: list[dict[str, object]] = []
    for instruction_index, row in enumerate(runtime_instructions):
        if instruction_index % 256 == 0:
            _check_deadline(deadline, "during coverage runtime-graph payload")
        runtime_instruction_payloads.append(row.canonical_payload())
    site_target_payloads: list[list[object]] = []
    for site_index, (site, targets) in enumerate(site_targets):
        if site_index % 256 == 0:
            _check_deadline(deadline, "during coverage site-target payload")
        site_target_payloads.append([site, list(targets)])
    graph_payload = {
        "coverage_site_graph_sha256": graph_sha256,
        "coverage_executed_rips": list(coverage_executed_rips),
        "counted_aggregate_rips": list(counted_aggregate_rips),
        "counted_path_ids": list(canonical_counted_path_ids),
        "decoder_policy_sha256": return_binding.decoder_policy_sha256,
        "decoder_seal_sha256": return_binding.decoder_seal_sha256,
        "evidence_carrier_sha256": evidence_carrier_sha256,
        "instructions": runtime_instruction_payloads,
        "load_biases_sha256": return_binding.load_biases_sha256,
        "path_binding_sha256": path_binding.binding_sha256,
        "root_rips": list(root_rips),
        "route_entry_rips": list(route_entry_rips),
        "runtime_object_seal_sha256": return_binding.runtime_object_seal_sha256,
        "site_targets": site_target_payloads,
        "transform_registry_sha256": transform_registry.registry_sha256,
    }
    runtime_graph_sha256 = hashlib.sha256(
        b"c-models-observed-coverage-runtime-decoder-graph-v1\0"
        + _canonical_bytes(graph_payload, deadline_monotonic=deadline)
    ).hexdigest()
    _check_deadline(deadline, "after coverage runtime-index binding")
    return _CoverageIndexComponents(
        graph_sha256,
        path_binding.binding_sha256,
        transform_registry.registry_sha256,
        evidence_carrier_sha256,
        return_binding.decoder_policy_sha256,
        return_binding.decoder_seal_sha256,
        return_binding.runtime_object_seal_sha256,
        return_binding.load_biases_sha256,
        runtime_graph_sha256,
        root_rips,
        route_entry_rips,
        coverage_executed_rips,
        counted_aggregate_rips,
        canonical_counted_path_ids,
        runtime_instructions,
        indexed,
        instruction_table_sha256,
        effects,
        stack_effect_table_sha256,
        blocks,
        collector,
    )


def _coverage_index_payload(
    components: _CoverageIndexComponents,
    *,
    deadline_monotonic: float | None,
) -> dict[str, object]:
    deadline = _deadline(deadline_monotonic)
    block_rows: list[dict[str, object]] = []
    for index, row in enumerate(components.blocks):
        if index % 256 == 0:
            _check_deadline(deadline, "during coverage block payload")
        block_rows.append(row.canonical_payload())
    instruction_rows: list[dict[str, object]] = []
    for index, row in enumerate(components.instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during coverage instruction payload")
        instruction_rows.append(row.canonical_payload())
    effect_rows: list[dict[str, object]] = []
    for index, row in enumerate(components.stack_effects):
        if index % 256 == 0:
            _check_deadline(deadline, "during coverage effect payload")
        effect_rows.append(row.canonical_payload())
    _check_deadline(deadline, "after coverage index payload construction")
    return {
        "backend": COVERAGE_BACKEND,
        "blocks": block_rows,
        "complete_runtime_graph_bound": False,
        "confinement_complete": False,
        "counted_aggregate_body_decoded": False,
        "counted_aggregate_rips": list(components.counted_aggregate_rips),
        "counted_aggregate_roles_bound": True,
        "counted_aggregate_successor_closure_complete": False,
        "counted_path_ids": list(components.counted_path_ids),
        "counted_repeat_counts_bound": False,
        "coverage_executed_rips": list(components.coverage_executed_rips),
        "coverage_site_graph_sha256": components.coverage_site_graph_sha256,
        "decoder_policy_sha256": components.decoder_policy_sha256,
        "decoder_seal_sha256": components.decoder_seal_sha256,
        "evidence_carrier_sha256": components.evidence_carrier_sha256,
        "gap_free_history": False,
        "instruction_byte_checks_bound": True,
        "instruction_table_sha256": components.instruction_table_sha256,
        "instructions": instruction_rows,
        "live_collector_provenance_bound": False,
        "load_biases_sha256": components.load_biases_sha256,
        "non_authoritative": True,
        "observed_coverage_graph_bound": True,
        "observed_route_transitions_bound": True,
        "ordered_stack_effect_program_bound": True,
        "path_binding_sha256": components.path_binding_sha256,
        "registry_coverage_complete": False,
        "rollout_authority": False,
        "root_rips": list(components.root_rips),
        "route_entry_rips": list(components.route_entry_rips),
        "runtime_graph_sha256": components.runtime_graph_sha256,
        "runtime_object_seal_sha256": components.runtime_object_seal_sha256,
        "schema_version": COVERAGE_SCHEMA_VERSION,
        "stack_effect_table_sha256": components.stack_effect_table_sha256,
        "stack_effects": effect_rows,
        "terminator_successor_closure_complete": False,
        "terminator_transitions_bound": False,
        "transform_registry_sha256": components.transform_registry_sha256,
        "typed_stack_effects_bound": True,
        "verifier_authority": False,
    }


@dataclass(frozen=True, slots=True, init=False)
class CoverageRuntimeDecoderBlockIndex:
    """Pure typed block index over one authenticated observed-route union."""

    schema_version: int
    backend: str
    coverage_site_graph_sha256: str
    path_binding_sha256: str
    transform_registry_sha256: str
    evidence_carrier_sha256: str
    decoder_policy_sha256: str
    decoder_seal_sha256: str
    runtime_object_seal_sha256: str
    load_biases_sha256: str
    runtime_graph_sha256: str
    root_rips: tuple[int, ...]
    route_entry_rips: tuple[int, ...]
    coverage_executed_rips: tuple[int, ...]
    counted_aggregate_rips: tuple[int, ...]
    counted_path_ids: tuple[int, ...]
    instructions: tuple[RuntimeIndexedInstruction, ...]
    instruction_table_sha256: str
    stack_effects: tuple[RuntimeStackEffect, ...]
    stack_effect_table_sha256: str
    blocks: tuple[RuntimeDecoderBlock, ...]
    instruction_count: int
    block_count: int
    index_sha256: str
    observed_coverage_graph_bound: bool
    observed_route_transitions_bound: bool
    counted_aggregate_roles_bound: bool
    counted_aggregate_body_decoded: bool
    counted_aggregate_successor_closure_complete: bool
    counted_repeat_counts_bound: bool
    registry_coverage_complete: bool
    complete_runtime_graph_bound: bool
    instruction_byte_checks_bound: bool
    typed_stack_effects_bound: bool
    ordered_stack_effect_program_bound: bool
    terminator_successor_closure_complete: bool
    terminator_transitions_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    _sources: tuple[object, ...] = field(repr=False, compare=False)
    _components_snapshot: _CoverageIndexComponents = field(
        repr=False, compare=False
    )
    _carrier_bytes: bytes = field(repr=False, compare=False)
    _carrier_snapshot: object = field(repr=False, compare=False)
    _held_object_bytes: tuple[bytes, ...] = field(repr=False, compare=False)
    _collector: CoverageRuntimeCollectorBinding = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        components: _CoverageIndexComponents,
        index_sha256: str,
        sources: tuple[object, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("CoverageRuntimeDecoderBlockIndex is builder-minted")
        values: dict[str, object] = {
            "schema_version": COVERAGE_SCHEMA_VERSION,
            "backend": COVERAGE_BACKEND,
            "coverage_site_graph_sha256": components.coverage_site_graph_sha256,
            "path_binding_sha256": components.path_binding_sha256,
            "transform_registry_sha256": components.transform_registry_sha256,
            "evidence_carrier_sha256": components.evidence_carrier_sha256,
            "decoder_policy_sha256": components.decoder_policy_sha256,
            "decoder_seal_sha256": components.decoder_seal_sha256,
            "runtime_object_seal_sha256": components.runtime_object_seal_sha256,
            "load_biases_sha256": components.load_biases_sha256,
            "runtime_graph_sha256": components.runtime_graph_sha256,
            "root_rips": components.root_rips,
            "route_entry_rips": components.route_entry_rips,
            "coverage_executed_rips": components.coverage_executed_rips,
            "counted_aggregate_rips": components.counted_aggregate_rips,
            "counted_path_ids": components.counted_path_ids,
            "instructions": components.instructions,
            "instruction_table_sha256": components.instruction_table_sha256,
            "stack_effects": components.stack_effects,
            "stack_effect_table_sha256": components.stack_effect_table_sha256,
            "blocks": components.blocks,
            "instruction_count": len(components.instructions),
            "block_count": len(components.blocks),
            "index_sha256": index_sha256,
            "observed_coverage_graph_bound": True,
            "observed_route_transitions_bound": True,
            "counted_aggregate_roles_bound": True,
            "counted_aggregate_body_decoded": False,
            "counted_aggregate_successor_closure_complete": False,
            "counted_repeat_counts_bound": False,
            "registry_coverage_complete": False,
            "complete_runtime_graph_bound": False,
            "instruction_byte_checks_bound": True,
            "typed_stack_effects_bound": True,
            "ordered_stack_effect_program_bound": True,
            "terminator_successor_closure_complete": False,
            "terminator_transitions_bound": False,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "_sources": sources,
            "_components_snapshot": components,
            "_carrier_bytes": sources[5],
            "_carrier_snapshot": sources[6],
            "_held_object_bytes": sources[4],
            "_collector": components.collector,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def _components(
        self,
        deadline_monotonic: float | None,
    ) -> _CoverageIndexComponents:
        deadline = _deadline(deadline_monotonic)
        if (
            self._provenance is not _TOKEN
            or len(self._sources) != 10
            or type(self._components_snapshot) is not _CoverageIndexComponents
            or type(self._carrier_bytes) is not bytes
            or self._sources[5] is not self._carrier_bytes
            or self._sources[6] is not self._carrier_snapshot
            or self._sources[4] is not self._held_object_bytes
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index provenance is stale"
            )
        (
            coverage_graph,
            path_binding,
            transform_registry,
            decoded_objects,
            held_object_bytes,
            _carrier_bytes,
            _carrier_snapshot,
            evidence_carrier_sha256,
            return_binding,
            indirect_binding,
        ) = self._sources
        if (
            type(path_binding) is not PreRootPathBinding
            or type(transform_registry) is not PreRootTransformCaptureRegistry
            or type(return_binding) is not PreRootReturnWordBinding
            or type(indirect_binding) is not PreRootIndirectTargetBinding
            or type(decoded_objects) is not tuple
            or type(held_object_bytes) is not tuple
            or evidence_carrier_sha256
            != self._components_snapshot.evidence_carrier_sha256
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index source types are stale"
            )
        try:
            graph = _snapshot_site_graph(coverage_graph)
            path_binding.canonical_payload()
            transform_registry.canonical_payload()
            return_binding.canonical_payload()
            indirect_binding.canonical_payload()
            decoded_digests = tuple(
                (
                    index,
                    hashlib.sha256(item.canonical_bytes(deadline)).hexdigest(),
                )
                for index, item in enumerate(decoded_objects)
                if type(item) is ImmutableObjectDecodeResult
            )
        except (PreRootPathError, TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "coverage runtime-index source binding is stale"
            ) from exc
        components = self._components_snapshot
        objects = graph.get("objects")
        sites = graph.get("sites")
        transitions = graph.get("transitions")
        if (
            type(objects) is not list
            or type(sites) is not list
            or type(transitions) is not list
            or len(path_binding.transition_path_ids) != len(transitions)
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index route sources are stale"
            )
        try:
            instruction_map, _source_digests, segments = _instruction_index(
                objects, decoded_objects, deadline
            )
            locations = _bind_site_windows(
                sites,
                instruction_map,
                segments,
                deadline,
                held_object_bytes,
            )
        except (PreRootPathError, TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "coverage runtime-index route sources are stale"
            ) from exc
        coverage_executed_locations: set[object] = set()
        for transition_index, (transition, path_id) in enumerate(zip(
            transitions,
            path_binding.transition_path_ids,
            strict=True,
        )):
            if transition_index % 256 == 0:
                _check_deadline(
                    deadline, "during coverage executed-source replay"
                )
            if (
                type(transition) is not list
                or len(transition) != 8
                or type(path_id) is not int
                or not 0 <= path_id < len(path_binding.paths)
                or type(transition[0]) is not int
                or type(transition[1]) is not int
                or not 0 <= transition[0] < len(locations)
                or not 0 <= transition[1] < len(locations)
            ):
                raise RuntimeBlockIndexError(
                    "coverage runtime-index route sources are stale"
                )
            path = path_binding.paths[path_id]
            if (
                path.source_site_id != transition[0]
                or path.target_site_id != transition[1]
            ):
                raise RuntimeBlockIndexError(
                    "coverage runtime-index route sources are stale"
                )
            rows = _coverage_bound_path_rows(
                path,
                locations[transition[0]],
                instruction_map,
            )
            coverage_executed_locations.update(
                location for location, _instruction in rows
            )
        biases = dict(components.collector.load_biases)
        try:
            replayed_coverage_executed_rips = tuple(sorted({
                biases[location.object_index] + location.virtual_address
                for location in coverage_executed_locations
            }))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeBlockIndexError(
                "coverage runtime-index route sources are stale"
            ) from exc
        carrier_snapshot = self._carrier_snapshot
        decoder_source = (
            carrier_snapshot.get("trace")
            if type(carrier_snapshot) is dict
            else None
        )
        if type(decoder_source) is not dict:
            decoder_source = carrier_snapshot
        decoder_evidence = (
            decoder_source.get("decoder_seal_evidence")
            if type(decoder_source) is dict
            else None
        )
        try:
            decoder_evidence_sha256 = (
                hashlib.sha256(json.dumps(
                    decoder_evidence,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ).encode("ascii")).hexdigest()
                if type(decoder_evidence) is dict
                else None
            )
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise RuntimeBlockIndexError(
                "coverage runtime-index carrier snapshot is stale"
            ) from exc
        if (
            graph.get("site_graph_sha256")
            != components.coverage_site_graph_sha256
            or path_binding.site_graph_sha256
            != components.coverage_site_graph_sha256
            or path_binding.binding_sha256 != components.path_binding_sha256
            or transform_registry.registry_sha256
            != components.transform_registry_sha256
            or return_binding.evidence_carrier_sha256
            != components.evidence_carrier_sha256
            or indirect_binding.evidence_carrier_sha256
            != components.evidence_carrier_sha256
            or return_binding.decoder_policy_sha256
            != components.decoder_policy_sha256
            or indirect_binding.decoder_policy_sha256
            != components.decoder_policy_sha256
            or return_binding.decoder_seal_sha256
            != components.decoder_seal_sha256
            or indirect_binding.decoder_seal_sha256
            != components.decoder_seal_sha256
            or return_binding.runtime_object_seal_sha256
            != components.runtime_object_seal_sha256
            or indirect_binding.runtime_object_seal_sha256
            != components.runtime_object_seal_sha256
            or return_binding.load_biases_sha256
            != components.load_biases_sha256
            or indirect_binding.load_biases_sha256
            != components.load_biases_sha256
            or type(carrier_snapshot) is not dict
            or carrier_snapshot.get("decoder_policy_sha256")
            != components.decoder_policy_sha256
            or carrier_snapshot.get("decoder_seal_sha256")
            != components.decoder_seal_sha256
            or type(decoder_source) is not dict
            or decoder_source.get("decoder_policy_sha256")
            != components.decoder_policy_sha256
            or decoder_source.get("decoder_seal_sha256")
            != components.decoder_seal_sha256
            or decoder_evidence_sha256 != components.decoder_seal_sha256
            or decoder_evidence.get("runtime_object_seal_sha256")
            != components.runtime_object_seal_sha256
            or decoded_digests != path_binding.decoded_object_result_sha256s
            or decoded_digests
            != transform_registry.decoded_object_result_sha256s
            or replayed_coverage_executed_rips
            != components.coverage_executed_rips
            or held_object_bytes is not self._held_object_bytes
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index source binding differs"
            )
        _check_deadline(deadline, "after coverage runtime-index source validation")
        return components

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        components = self._components(deadline_monotonic)
        payload = _coverage_index_payload(
            components,
            deadline_monotonic=deadline_monotonic,
        )
        encoded = _canonical_bytes(payload, deadline_monotonic=deadline_monotonic)
        expected_digest = hashlib.sha256(
            b"c-models-observed-coverage-runtime-decoder-block-index-v1\0"
            + encoded
        ).hexdigest()
        expected = (
            components.coverage_site_graph_sha256,
            components.path_binding_sha256,
            components.transform_registry_sha256,
            components.evidence_carrier_sha256,
            components.decoder_policy_sha256,
            components.decoder_seal_sha256,
            components.runtime_object_seal_sha256,
            components.load_biases_sha256,
            components.runtime_graph_sha256,
            components.root_rips,
            components.route_entry_rips,
            components.coverage_executed_rips,
            components.counted_aggregate_rips,
            components.counted_path_ids,
            components.instructions,
            components.instruction_table_sha256,
            components.stack_effects,
            components.stack_effect_table_sha256,
            components.blocks,
            len(components.instructions),
            len(components.blocks),
            expected_digest,
            components.collector,
        )
        observed = (
            self.coverage_site_graph_sha256,
            self.path_binding_sha256,
            self.transform_registry_sha256,
            self.evidence_carrier_sha256,
            self.decoder_policy_sha256,
            self.decoder_seal_sha256,
            self.runtime_object_seal_sha256,
            self.load_biases_sha256,
            self.runtime_graph_sha256,
            self.root_rips,
            self.route_entry_rips,
            self.coverage_executed_rips,
            self.counted_aggregate_rips,
            self.counted_path_ids,
            self.instructions,
            self.instruction_table_sha256,
            self.stack_effects,
            self.stack_effect_table_sha256,
            self.blocks,
            self.instruction_count,
            self.block_count,
            self.index_sha256,
            self._collector,
        )
        if (
            observed != expected
            or self.schema_version != COVERAGE_SCHEMA_VERSION
            or self.backend != COVERAGE_BACKEND
            or self.observed_coverage_graph_bound is not True
            or self.observed_route_transitions_bound is not True
            or self.counted_aggregate_roles_bound is not True
            or self.counted_aggregate_body_decoded is not False
            or self.counted_aggregate_successor_closure_complete is not False
            or self.counted_repeat_counts_bound is not False
            or not _blocks_form_exact_instruction_partition(
                components.blocks, len(components.instructions)
            )
            or not _coverage_structural_partitions_are_grounded(
                components.blocks, components.coverage_executed_rips
            )
            or set(self.counted_aggregate_rips)
            != {
                block.terminator_rip
                for block in self.blocks
                if block.observed_counted_aggregate
            }
            or self.registry_coverage_complete is not False
            or self.complete_runtime_graph_bound is not False
            or self.instruction_byte_checks_bound is not True
            or self.typed_stack_effects_bound is not True
            or self.ordered_stack_effect_program_bound is not True
            or self.terminator_successor_closure_complete is not False
            or self.terminator_transitions_bound is not False
            or self.live_collector_provenance_bound is not False
            or self.gap_free_history is not False
            or self.confinement_complete is not False
            or self.verifier_authority is not False
            or self.rollout_authority is not False
            or self.non_authoritative is not True
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index state is stale"
            )
        return encoded

    def canonical_payload(self) -> dict[str, object]:
        self.canonical_bytes()
        payload = _coverage_index_payload(
            self._components_snapshot, deadline_monotonic=None
        )
        payload["index_sha256"] = self.index_sha256
        return payload

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_bytes(deadline_monotonic)
        return self.index_sha256

    def block_at(self, rip: int) -> RuntimeDecoderBlock | None:
        if type(rip) is not int:
            return None
        low = 0
        high = len(self.blocks)
        while low < high:
            middle = (low + high) // 2
            if self.blocks[middle].start_rip < rip:
                low = middle + 1
            else:
                high = middle
        if low < len(self.blocks) and self.blocks[low].start_rip == rip:
            return self.blocks[low]
        return None

    def coverage_collector_inputs(
        self,
        deadline_monotonic: float | None = None,
    ) -> CoverageRuntimeCollectorBinding:
        before_collector = self._collector
        before_sources = self._sources
        before_components = self._components_snapshot
        self.canonical_bytes(deadline_monotonic)
        if (
            self._collector is not before_collector
            or self._sources is not before_sources
            or self._components_snapshot is not before_components
        ):
            raise RuntimeBlockIndexError(
                "coverage runtime-index source changed while captured"
            )
        return CoverageRuntimeCollectorBinding(*before_collector)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "CoverageRuntimeDecoderBlockIndex cannot be serialized as authority"
        )


def build_coverage_runtime_decoder_block_index(
    coverage_graph: object,
    path_binding: PreRootPathBinding,
    transform_registry: PreRootTransformCaptureRegistry,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    *,
    held_object_bytes: tuple[bytes, ...],
    evidence_carrier: bytes,
    evidence_carrier_snapshot: object,
    evidence_carrier_sha256: str,
    return_binding: PreRootReturnWordBinding,
    indirect_binding: PreRootIndirectTargetBinding,
    deadline_monotonic: float | None = None,
) -> CoverageRuntimeDecoderBlockIndex:
    """Build one pure typed index over an authenticated observed-route union."""
    components = _coverage_index_components(
        coverage_graph,
        path_binding,
        transform_registry,
        decoded_objects,
        held_object_bytes=held_object_bytes,
        evidence_carrier=evidence_carrier,
        evidence_carrier_snapshot=evidence_carrier_snapshot,
        evidence_carrier_sha256=evidence_carrier_sha256,
        return_binding=return_binding,
        indirect_binding=indirect_binding,
        deadline_monotonic=deadline_monotonic,
    )
    payload = _coverage_index_payload(
        components,
        deadline_monotonic=deadline_monotonic,
    )
    encoded = _canonical_bytes(payload, deadline_monotonic=deadline_monotonic)
    index = CoverageRuntimeDecoderBlockIndex(
        _TOKEN,
        components=components,
        index_sha256=hashlib.sha256(
            b"c-models-observed-coverage-runtime-decoder-block-index-v1\0"
            + encoded
        ).hexdigest(),
        sources=(
            coverage_graph,
            path_binding,
            transform_registry,
            decoded_objects,
            held_object_bytes,
            evidence_carrier,
            evidence_carrier_snapshot,
            evidence_carrier_sha256,
            return_binding,
            indirect_binding,
        ),
    )
    index.canonical_bytes(deadline_monotonic)
    return index
