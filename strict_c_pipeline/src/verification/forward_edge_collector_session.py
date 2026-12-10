"""Immutable primitive hot state for a future live forward-edge collector.

This module combines one revalidated fixed-delta runtime block index with the
separately modeled non-affine ``_start`` stack transform.  It performs no
process reads, resumes, stop collection, or confinement and grants no verdict
or rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import re
import time
from typing import NamedTuple, NoReturn

from .forward_edge_ordered_startup import (
    OrderedStartupError,
    OrderedStartupPolicy,
)
from .forward_edge_runtime_block_index import (
    DYNAMIC_SCHEMA_VERSION,
    RuntimeBlockIndexError,
    RuntimeCollectorBinding,
    RuntimeDecoderBlockIndex,
    RuntimeStackEffect,
)
from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
)


SCHEMA_VERSION = 1
BACKEND = "immutable-collector-session-snapshot-x86_64-v1"
TYPED_SCHEMA_VERSION = 2
TYPED_BACKEND = "immutable-typed-collector-session-snapshot-x86_64-v2"
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_ROOT_INSTRUCTION_COUNT = 12
_ROOT_PRE_ADD = 8
_ROOT_ALIGNMENT = 16
_ROOT_POST_ADD = -24
_ROOT_CALL_BYTES = bytes.fromhex("ff15233a1400")
_ROOT_TRAP_BYTES = b"\xf4"
_MAX_CANONICAL_BYTES = 64 * 1024


class CollectorSessionError(RuntimeError):
    """One collector-session snapshot cannot be minted or revalidated."""


class CollectorInstruction(NamedTuple):
    """One session-owned immutable live-byte check."""

    runtime_address: int
    size: int
    byte_sha256: str


class TypedCollectorInstruction(NamedTuple):
    """One typed-session byte check paired with its effect-table row."""

    runtime_address: int
    size: int
    byte_sha256: str
    stack_effect_index: int


class CollectorStackEffect(NamedTuple):
    """One detached, primitive-only instruction-local stack effect."""

    runtime_address: int
    stack_delta: int | None
    rsp_transform_type: str | None
    rsp_transform_kind: str | None
    rsp_source_register: str | None
    rsp_pre_add: int | None
    rsp_alignment: int | None
    rsp_post_add: int | None
    rsp_displacement: int | None
    ssp_transform_kind: str | None
    ssp_register: str | None


class CollectorBlock(NamedTuple):
    """One session-owned block with a canonical checked RSP transform."""

    start_rip: int
    end_rip: int
    terminator_rip: int
    terminator_size: int
    terminator: str
    rsp_transform_kind: str
    rsp_pre_add: int
    rsp_alignment: int
    rsp_post_add: int
    fallthrough_rip: int | None
    direct_target_rip: int | None
    indirect_target_rips: tuple[int, ...]
    first_instruction_index: int | None
    instruction_count: int
    byte_checks_sha256: str
    source_kind: str
    source_block_sha256: str
    raw_bytes: bytes | None


class TypedCollectorBlock(NamedTuple):
    """One typed-session block with an exact ordered effect-table slice."""

    start_rip: int
    end_rip: int
    terminator_rip: int
    terminator_size: int
    terminator: str
    rsp_transform_kind: str
    rsp_pre_add: int
    rsp_alignment: int
    rsp_post_add: int
    fallthrough_rip: int | None
    direct_target_rip: int | None
    indirect_target_rips: tuple[int, ...]
    first_instruction_index: int | None
    instruction_count: int
    byte_checks_sha256: str
    source_kind: str
    source_block_sha256: str
    raw_bytes: bytes | None
    first_stack_effect_index: int | None
    stack_effect_count: int
    stack_effect_program_sha256: str | None


class _ValidatedComponents(NamedTuple):
    binding: RuntimeCollectorBinding
    instructions: (
        tuple[CollectorInstruction, ...]
        | tuple[TypedCollectorInstruction, ...]
    )
    stack_effects: tuple[CollectorStackEffect, ...]
    blocks: tuple[CollectorBlock, ...] | tuple[TypedCollectorBlock, ...]
    stack_effect_programs: tuple[
        tuple[CollectorStackEffect, ...] | None, ...
    ]
    root_transform_sha256: str


def _deadline(value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError("collector-session deadline must be finite")
    return float(value)


def _check_deadline(value: float | None, stage: str) -> None:
    deadline = _deadline(value)
    if deadline is not None and time.monotonic() >= deadline:
        raise CollectorSessionError(
            f"collector-session deadline expired {stage}"
        )


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise CollectorSessionError(
            f"collector-session {label} must be lowercase SHA-256"
        )
    return value


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise CollectorSessionError(
            f"collector-session {label} must be a positive uint64"
        )
    return value


def _checked_add(value: int, delta: int, label: str) -> int:
    _positive_uint64(value, label)
    if type(delta) is not int:
        raise CollectorSessionError(f"collector-session {label} delta is stale")
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise CollectorSessionError(
            f"collector-session {label} transition exceeds uint64"
        )
    return result


def _same_exact_primitives(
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


def _collector_contract(runtime_index: RuntimeDecoderBlockIndex) -> tuple[int, str]:
    if (
        type(runtime_index.schema_version) is int
        and runtime_index.schema_version == SCHEMA_VERSION
    ):
        if (
            runtime_index.typed_stack_effects_bound is not False
            or runtime_index.ordered_stack_effect_program_bound is not False
        ):
            raise CollectorSessionError(
                "collector-session fixed runtime index gained typed effects"
            )
        return SCHEMA_VERSION, BACKEND
    if (
        type(runtime_index.schema_version) is int
        and runtime_index.schema_version == DYNAMIC_SCHEMA_VERSION
    ):
        if (
            runtime_index.complete_runtime_graph_bound is not True
            or runtime_index.typed_stack_effects_bound is not True
            or runtime_index.ordered_stack_effect_program_bound is not True
            or runtime_index.fixed_rsp_effects_bound is not False
        ):
            raise CollectorSessionError(
                "collector-session typed runtime-index contract is stale"
            )
        return TYPED_SCHEMA_VERSION, TYPED_BACKEND
    raise CollectorSessionError(
        "collector-session runtime-index schema is unsupported"
    )


def _snapshot_digest_domain(schema_version: int) -> bytes:
    if schema_version == SCHEMA_VERSION:
        return b"c-models-collector-session-snapshot-v1\0"
    if schema_version == TYPED_SCHEMA_VERSION:
        return b"c-models-typed-collector-session-snapshot-v2\0"
    raise CollectorSessionError(
        "collector-session snapshot schema is unsupported"
    )


def _collector_stack_effect(effect: RuntimeStackEffect) -> CollectorStackEffect:
    if type(effect) is not RuntimeStackEffect:
        raise CollectorSessionError(
            "collector-session stack effect has the wrong exact type"
        )
    try:
        effect.__post_init__()
    except (TypeError, ValueError) as exc:
        raise CollectorSessionError(
            "collector-session stack effect is stale"
        ) from exc
    rsp_type: str | None = None
    rsp_kind: str | None = None
    source_register: str | None = None
    pre_add: int | None = None
    alignment: int | None = None
    post_add: int | None = None
    displacement: int | None = None
    transform = effect.rsp_transform
    if type(transform) is ExactRspTransform:
        rsp_type = "rsp"
        rsp_kind = transform.kind
        pre_add = transform.pre_add
        alignment = transform.alignment
        post_add = transform.post_add
    elif type(transform) is ExactRegisterRspTransform:
        rsp_type = "register_rsp"
        rsp_kind = transform.kind
        source_register = transform.source_register
        pre_add = transform.pre_add
        alignment = transform.alignment
        post_add = transform.post_add
    elif type(transform) is ExactDynamicRspTransform:
        rsp_type = "dynamic_rsp"
        rsp_kind = transform.kind
        source_register = transform.source_register
        displacement = transform.displacement
    elif transform is not None:
        raise CollectorSessionError(
            "collector-session RSP transform has the wrong exact type"
        )
    ssp_kind: str | None = None
    ssp_register: str | None = None
    if type(effect.ssp_transform) is ExactSspTransform:
        ssp_kind = effect.ssp_transform.kind
        ssp_register = effect.ssp_transform.register
    elif effect.ssp_transform is not None:
        raise CollectorSessionError(
            "collector-session SSP transform has the wrong exact type"
        )
    return CollectorStackEffect(
        runtime_address=effect.runtime_address,
        stack_delta=effect.stack_delta,
        rsp_transform_type=rsp_type,
        rsp_transform_kind=rsp_kind,
        rsp_source_register=source_register,
        rsp_pre_add=pre_add,
        rsp_alignment=alignment,
        rsp_post_add=post_add,
        rsp_displacement=displacement,
        ssp_transform_kind=ssp_kind,
        ssp_register=ssp_register,
    )


def _canonical_bytes(payload: object) -> bytes:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_CANONICAL_BYTES:
        raise CollectorSessionError(
            "collector-session metadata exceeds hard byte capacity"
        )
    return encoded


def _root_transform_payload(
    policy: OrderedStartupPolicy,
    *,
    indirect_target_rips: tuple[int, ...],
) -> dict[str, object]:
    return {
        "byte_sha256": policy.root_block_sha256,
        "end_rip": policy.root_return_rip,
        "fallthrough_rip": policy.root_return_rip,
        "indirect_target_rips": list(indirect_target_rips),
        "instruction_count": _ROOT_INSTRUCTION_COUNT,
        "raw_bytes": policy.root_block_bytes.hex(),
        "rsp_transform": {
            "alignment": _ROOT_ALIGNMENT,
            "kind": "align_down",
            "post_add": _ROOT_POST_ADD,
            "pre_add": _ROOT_PRE_ADD,
        },
        "start_rip": policy.root_entry_rip,
        "terminator": "call_indirect",
        "terminator_rip": policy.root_call_rip,
        "terminator_size": len(_ROOT_CALL_BYTES),
    }


def _collector_payload(
    *,
    runtime_index: RuntimeDecoderBlockIndex,
    ordered_policy: OrderedStartupPolicy,
    binding: RuntimeCollectorBinding,
    root_transform_sha256: str,
    instruction_count: int,
    stack_effect_count: int,
    block_count: int,
) -> dict[str, object]:
    schema_version, backend = _collector_contract(runtime_index)
    payload: dict[str, object] = {
        "backend": backend,
        "block_count": block_count,
        "complete_runtime_graph_bound": True,
        "confinement_complete": False,
        "decoder_seal_sha256": runtime_index.decoder_seal_sha256,
        "gap_free_history": False,
        "instruction_count": instruction_count,
        "instruction_table_sha256": runtime_index.instruction_table_sha256,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "ordered_root_transform_bound": True,
        "ordered_startup_policy_sha256": ordered_policy.policy_sha256,
        "primitive_hot_state_bound": True,
        "root_transform_sha256": root_transform_sha256,
        "rollout_authority": False,
        "runtime_block_index_bound": True,
        "runtime_index_sha256": runtime_index.index_sha256,
        "runtime_object_seal_sha256": binding.runtime_object_seal_sha256,
        "runtime_graph_sha256": runtime_index.runtime_graph_sha256,
        "runtime_snapshot_sha256": binding.snapshot_sha256,
        "schema_version": schema_version,
        "snapshot_pid": binding.snapshot_pid,
        "snapshot_start_time_ticks": binding.snapshot_start_time_ticks,
        "verifier_authority": False,
    }
    if schema_version == TYPED_SCHEMA_VERSION:
        payload.update({
            "ordered_stack_effect_program_bound": True,
            "stack_effect_count": stack_effect_count,
            "stack_effect_table_sha256": (
                runtime_index.stack_effect_table_sha256
            ),
            "typed_stack_effects_bound": True,
        })
    return payload


def _instruction_at(
    instructions: (
        tuple[CollectorInstruction, ...]
        | tuple[TypedCollectorInstruction, ...]
    ),
    index: int,
) -> CollectorInstruction | TypedCollectorInstruction:
    if type(index) is not int or not 0 <= index < len(instructions):
        raise CollectorSessionError(
            "collector-session source instruction slice is malformed"
        )
    return instructions[index]


def _validated_components(
    runtime_index: RuntimeDecoderBlockIndex,
    ordered_policy: OrderedStartupPolicy,
    deadline_monotonic: float | None,
) -> _ValidatedComponents:
    deadline = _deadline(deadline_monotonic)
    _check_deadline(deadline, "before source validation")
    if type(runtime_index) is not RuntimeDecoderBlockIndex:
        raise TypeError("collector session requires an exact runtime block index")
    if type(ordered_policy) is not OrderedStartupPolicy:
        raise TypeError("collector session requires an exact ordered-startup policy")
    collector_schema, _collector_backend = _collector_contract(runtime_index)
    try:
        binding = runtime_index.collector_snapshot_inputs(deadline)
        ordered_policy.canonical_bytes()
    except RuntimeBlockIndexError as exc:
        if "deadline expired" in str(exc):
            raise CollectorSessionError(
                "collector-session deadline expired during source validation"
            ) from exc
        raise CollectorSessionError(
            "collector-session source binding is stale"
        ) from exc
    except (OrderedStartupError, TypeError, ValueError) as exc:
        raise CollectorSessionError(
            "collector-session source binding is stale"
        ) from exc
    if type(binding) is not RuntimeCollectorBinding:
        raise CollectorSessionError(
            "collector-session runtime binding has the wrong exact type"
        )
    paths = binding.object_paths
    hashes = binding.object_sha256s
    elf_types = binding.object_elf_types
    if (
        binding.image_sha256 != ordered_policy.image_sha256
        or paths.count(ordered_policy.root_path) != 1
        or paths.count(ordered_policy.libc_path) != 1
        or not (len(paths) == len(hashes) == len(elf_types))
    ):
        raise CollectorSessionError(
            "collector-session ordered objects differ from decoder closure"
        )
    root_index = paths.index(ordered_policy.root_path)
    libc_index = paths.index(ordered_policy.libc_path)
    biases = dict(binding.load_biases)
    libc_bias = biases.get(libc_index)
    if (
        hashes[root_index] != ordered_policy.root_sha256
        or hashes[libc_index] != ordered_policy.libc_sha256
        or elf_types[root_index] != "ET_EXEC"
        or elf_types[libc_index] != "ET_DYN"
        or biases.get(root_index) != 0
        or type(libc_bias) is not int
        or not 0 <= libc_bias <= _UINT64_MAX
        or ordered_policy.libc_start_main_offset > _UINT64_MAX - libc_bias
        or ordered_policy.main_call_offset > _UINT64_MAX - libc_bias
        or binding.root_startup_rip != ordered_policy.root_call_rip
        or binding.libc_start_main_rip
        != libc_bias + ordered_policy.libc_start_main_offset
        or binding.libc_main_call_rip
        != libc_bias + ordered_policy.main_call_offset
        or binding.main_target_rip != ordered_policy.caller_rip
    ):
        raise CollectorSessionError(
            "collector-session ordered anchors differ from runtime decoder"
        )

    stack_effect_rows: list[CollectorStackEffect] = []
    if collector_schema == TYPED_SCHEMA_VERSION:
        if len(runtime_index.stack_effects) != len(runtime_index.instructions):
            raise CollectorSessionError(
                "collector-session typed effect table is incomplete"
            )
        for index, effect in enumerate(runtime_index.stack_effects):
            if index % 256 == 0:
                _check_deadline(deadline, "during typed effect snapshot")
            copied = _collector_stack_effect(effect)
            if copied.runtime_address != runtime_index.instructions[
                index
            ].runtime_address:
                raise CollectorSessionError(
                    "collector-session typed effect order differs from bytes"
                )
            stack_effect_rows.append(copied)
    elif runtime_index.stack_effects:
        raise CollectorSessionError(
            "collector-session fixed runtime index gained effect rows"
        )
    stack_effects = tuple(stack_effect_rows)

    instruction_rows: list[
        CollectorInstruction | TypedCollectorInstruction
    ] = []
    for index, instruction in enumerate(runtime_index.instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during primitive instruction snapshot")
        if collector_schema == TYPED_SCHEMA_VERSION:
            instruction_rows.append(TypedCollectorInstruction(
                instruction.runtime_address,
                instruction.size,
                instruction.byte_sha256,
                index,
            ))
        else:
            instruction_rows.append(CollectorInstruction(
                instruction.runtime_address,
                instruction.size,
                instruction.byte_sha256,
            ))
    instructions = tuple(instruction_rows)
    call_block = runtime_index.block_at(ordered_policy.root_call_rip)
    trap_block = runtime_index.block_at(ordered_policy.root_return_rip)
    call_offset = ordered_policy.root_call_rip - ordered_policy.root_entry_rip
    call_bytes = ordered_policy.root_block_bytes[call_offset:]
    if (
        ordered_policy.root_entry_rip + len(ordered_policy.root_block_bytes)
        != ordered_policy.root_return_rip
        or call_bytes != _ROOT_CALL_BYTES
        or call_block is None
        or call_block.start_rip != ordered_policy.root_call_rip
        or call_block.end_rip != ordered_policy.root_return_rip
        or call_block.terminator_rip != ordered_policy.root_call_rip
        or call_block.terminator_size != len(_ROOT_CALL_BYTES)
        or call_block.terminator != "call_indirect"
        or call_block.rsp_delta != -8
        or call_block.fallthrough_rip != ordered_policy.root_return_rip
        or call_block.direct_target_rip is not None
        or call_block.indirect_target_rips != (binding.libc_start_main_rip,)
        or call_block.instruction_count != 1
        or ordered_policy.root_call_rip not in runtime_index.root_rips
    ):
        raise CollectorSessionError(
            "collector-session indexed startup CALL differs from ordered root"
        )
    call_instruction = _instruction_at(
        instructions,
        call_block.first_instruction_index,
    )
    if (
        call_instruction.runtime_address != ordered_policy.root_call_rip
        or call_instruction.size != len(_ROOT_CALL_BYTES)
        or call_instruction.byte_sha256
        != hashlib.sha256(_ROOT_CALL_BYTES).hexdigest()
        or trap_block is None
        or trap_block.start_rip != ordered_policy.root_return_rip
        or trap_block.end_rip != ordered_policy.root_return_rip + 1
        or trap_block.terminator_rip != ordered_policy.root_return_rip
        or trap_block.terminator_size != 1
        or trap_block.terminator != "trap"
        or trap_block.rsp_delta != 0
        or trap_block.fallthrough_rip is not None
        or trap_block.direct_target_rip is not None
        or trap_block.indirect_target_rips
        or trap_block.instruction_count != 1
    ):
        raise CollectorSessionError(
            "collector-session root CALL or exact HLT continuation is stale"
        )
    trap_instruction = _instruction_at(
        instructions,
        trap_block.first_instruction_index,
    )
    if (
        trap_instruction.runtime_address != ordered_policy.root_return_rip
        or trap_instruction.size != 1
        or trap_instruction.byte_sha256
        != hashlib.sha256(_ROOT_TRAP_BYTES).hexdigest()
    ):
        raise CollectorSessionError(
            "collector-session exact HLT byte binding is stale"
        )
    for index, instruction in enumerate(instructions):
        if index % 256 == 0:
            _check_deadline(deadline, "during ordered-root overlap validation")
        if (
            instruction.runtime_address < ordered_policy.root_call_rip
            and instruction.runtime_address + instruction.size
            > ordered_policy.root_entry_rip
        ):
            raise CollectorSessionError(
                "collector-session fixed graph overlaps ordered-root prefix"
            )

    blocks: list[CollectorBlock | TypedCollectorBlock] = []
    for index, block in enumerate(runtime_index.blocks):
        if index % 256 == 0:
            _check_deadline(deadline, "during primitive block snapshot")
        if block is call_block:
            root_block_values = dict(
                start_rip=ordered_policy.root_entry_rip,
                end_rip=ordered_policy.root_return_rip,
                terminator_rip=ordered_policy.root_call_rip,
                terminator_size=len(_ROOT_CALL_BYTES),
                terminator="call_indirect",
                rsp_transform_kind="align_down",
                rsp_pre_add=_ROOT_PRE_ADD,
                rsp_alignment=_ROOT_ALIGNMENT,
                rsp_post_add=_ROOT_POST_ADD,
                fallthrough_rip=ordered_policy.root_return_rip,
                direct_target_rip=None,
                indirect_target_rips=tuple(call_block.indirect_target_rips),
                first_instruction_index=None,
                instruction_count=_ROOT_INSTRUCTION_COUNT,
                byte_checks_sha256=ordered_policy.root_block_sha256,
                source_kind="ordered_root",
                source_block_sha256=call_block.block_sha256,
                raw_bytes=bytes(ordered_policy.root_block_bytes),
            )
            if collector_schema == TYPED_SCHEMA_VERSION:
                blocks.append(TypedCollectorBlock(
                    **root_block_values,
                    first_stack_effect_index=None,
                    stack_effect_count=0,
                    stack_effect_program_sha256=None,
                ))
            else:
                blocks.append(CollectorBlock(**root_block_values))
            continue
        typed_block = collector_schema == TYPED_SCHEMA_VERSION
        block_values = dict(
            start_rip=block.start_rip,
            end_rip=block.end_rip,
            terminator_rip=block.terminator_rip,
            terminator_size=block.terminator_size,
            terminator=block.terminator,
            rsp_transform_kind="ordered_typed" if typed_block else "fixed",
            rsp_pre_add=0,
            rsp_alignment=1,
            rsp_post_add=block.rsp_delta if not typed_block else 0,
            fallthrough_rip=block.fallthrough_rip,
            direct_target_rip=block.direct_target_rip,
            indirect_target_rips=tuple(block.indirect_target_rips),
            first_instruction_index=block.first_instruction_index,
            instruction_count=block.instruction_count,
            byte_checks_sha256=block.byte_checks_sha256,
            source_kind="runtime_index",
            source_block_sha256=block.block_sha256,
            raw_bytes=None,
        )
        if typed_block:
            blocks.append(TypedCollectorBlock(
                **block_values,
                first_stack_effect_index=block.first_instruction_index,
                stack_effect_count=block.instruction_count,
                stack_effect_program_sha256=block.stack_effect_program_sha256,
            ))
        else:
            blocks.append(CollectorBlock(**block_values))
    canonical_blocks = tuple(sorted(blocks, key=lambda block: block.start_rip))
    if (
        len(canonical_blocks) != runtime_index.block_count
        or any(
            left.start_rip >= right.start_rip or left.end_rip > right.start_rip
            for left, right in zip(canonical_blocks, canonical_blocks[1:])
        )
    ):
        raise CollectorSessionError(
            "collector-session combined block map overlaps or is incomplete"
        )
    stack_effect_programs: list[
        tuple[CollectorStackEffect, ...] | None
    ] = []
    for block_index, block in enumerate(canonical_blocks):
        if block_index % 256 == 0:
            _check_deadline(deadline, "during typed block-program snapshot")
        if (
            type(block) is not TypedCollectorBlock
            or block.source_kind == "ordered_root"
        ):
            stack_effect_programs.append(None)
            continue
        first = block.first_stack_effect_index
        if (
            type(first) is not int
            or first < 0
            or block.stack_effect_count != block.instruction_count
            or type(block.stack_effect_program_sha256) is not str
        ):
            raise CollectorSessionError(
                "collector-session typed block effect slice is malformed"
            )
        program = stack_effects[first:first + block.stack_effect_count]
        if (
            len(program) != block.stack_effect_count
            or not program
            or program[0].runtime_address != block.start_rip
            or program[-1].runtime_address != block.terminator_rip
        ):
            raise CollectorSessionError(
                "collector-session typed block effect slice differs from bytes"
            )
        stack_effect_programs.append(program)
    root_payload = _root_transform_payload(
        ordered_policy,
        indirect_target_rips=call_block.indirect_target_rips,
    )
    root_transform_sha256 = hashlib.sha256(
        b"c-models-ordered-root-transform-v1\0"
        + _canonical_bytes(root_payload)
    ).hexdigest()
    _check_deadline(deadline, "after primitive hot-state snapshot")
    return _ValidatedComponents(
        binding,
        instructions,
        stack_effects,
        canonical_blocks,
        tuple(stack_effect_programs),
        root_transform_sha256,
    )


@dataclass(frozen=True, slots=True, init=False)
class CollectorSessionSnapshot:
    """Builder-minted immutable hot state for a future resume/stop owner."""

    runtime_index_sha256: str
    decoder_seal_sha256: str
    runtime_graph_sha256: str
    instruction_table_sha256: str
    ordered_startup_policy_sha256: str
    root_transform_sha256: str
    runtime_object_seal_sha256: str
    runtime_snapshot_sha256: str
    snapshot_pid: int
    snapshot_start_time_ticks: int
    instruction_count: int
    block_count: int
    snapshot_sha256: str
    schema_version: int
    backend: str
    complete_runtime_graph_bound: bool
    runtime_block_index_bound: bool
    ordered_root_transform_bound: bool
    primitive_hot_state_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _instructions: (
        tuple[CollectorInstruction, ...]
        | tuple[TypedCollectorInstruction, ...]
    ) = field(repr=False)
    _stack_effects: tuple[CollectorStackEffect, ...] = field(repr=False)
    _blocks: (
        tuple[CollectorBlock, ...] | tuple[TypedCollectorBlock, ...]
    ) = field(repr=False)
    _stack_effect_programs: tuple[
        tuple[CollectorStackEffect, ...] | None, ...
    ] = field(repr=False)
    _instructions_identity: object = field(repr=False, compare=False)
    _stack_effects_identity: object = field(repr=False, compare=False)
    _blocks_identity: object = field(repr=False, compare=False)
    _stack_effect_programs_identity: object = field(repr=False, compare=False)
    _runtime_index: RuntimeDecoderBlockIndex = field(repr=False, compare=False)
    _ordered_policy: OrderedStartupPolicy = field(repr=False, compare=False)
    _source_index_instructions: object = field(repr=False, compare=False)
    _source_index_stack_effects: object = field(repr=False, compare=False)
    _source_index_blocks: object = field(repr=False, compare=False)
    _source_policy_root_bytes: object = field(repr=False, compare=False)
    _source_index_seal: tuple[object, ...] = field(repr=False, compare=False)
    _source_policy_seal: tuple[object, ...] = field(repr=False, compare=False)
    _hot_seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        runtime_index: RuntimeDecoderBlockIndex,
        ordered_policy: OrderedStartupPolicy,
        components: _ValidatedComponents,
        snapshot_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("CollectorSessionSnapshot is builder-minted")
        schema_version, backend = _collector_contract(runtime_index)
        values = {
            "runtime_index_sha256": runtime_index.index_sha256,
            "decoder_seal_sha256": runtime_index.decoder_seal_sha256,
            "runtime_graph_sha256": runtime_index.runtime_graph_sha256,
            "instruction_table_sha256": runtime_index.instruction_table_sha256,
            "ordered_startup_policy_sha256": ordered_policy.policy_sha256,
            "root_transform_sha256": components.root_transform_sha256,
            "runtime_object_seal_sha256": (
                components.binding.runtime_object_seal_sha256
            ),
            "runtime_snapshot_sha256": components.binding.snapshot_sha256,
            "snapshot_pid": components.binding.snapshot_pid,
            "snapshot_start_time_ticks": (
                components.binding.snapshot_start_time_ticks
            ),
            "instruction_count": len(components.instructions),
            "block_count": len(components.blocks),
            "snapshot_sha256": snapshot_sha256,
            "schema_version": schema_version,
            "backend": backend,
            "complete_runtime_graph_bound": True,
            "runtime_block_index_bound": True,
            "ordered_root_transform_bound": True,
            "primitive_hot_state_bound": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_instructions": components.instructions,
            "_stack_effects": components.stack_effects,
            "_blocks": components.blocks,
            "_stack_effect_programs": components.stack_effect_programs,
            "_instructions_identity": components.instructions,
            "_stack_effects_identity": components.stack_effects,
            "_blocks_identity": components.blocks,
            "_stack_effect_programs_identity": components.stack_effect_programs,
            "_runtime_index": runtime_index,
            "_ordered_policy": ordered_policy,
            "_source_index_instructions": runtime_index.instructions,
            "_source_index_stack_effects": runtime_index.stack_effects,
            "_source_index_blocks": runtime_index.blocks,
            "_source_policy_root_bytes": ordered_policy.root_block_bytes,
            "_source_index_seal": (
                runtime_index.index_sha256,
                runtime_index.decoder_seal_sha256,
                runtime_index.runtime_graph_sha256,
                runtime_index.instruction_table_sha256,
                runtime_index.stack_effect_table_sha256,
                runtime_index.instruction_count,
                len(runtime_index.stack_effects),
                runtime_index.block_count,
                runtime_index.schema_version,
                runtime_index.backend,
                runtime_index.complete_runtime_graph_bound,
                runtime_index.typed_stack_effects_bound,
                runtime_index.ordered_stack_effect_program_bound,
            ),
            "_source_policy_seal": (
                ordered_policy.policy_sha256,
                ordered_policy.image_sha256,
                ordered_policy.root_sha256,
                ordered_policy.libc_sha256,
                ordered_policy.root_entry_rip,
                ordered_policy.root_call_rip,
                ordered_policy.root_return_rip,
                ordered_policy.root_block_sha256,
            ),
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_hot_seal", self._current_hot_seal())

    def _current_hot_seal(self) -> tuple[object, ...]:
        return (
            self.runtime_index_sha256,
            self.decoder_seal_sha256,
            self.runtime_graph_sha256,
            self.instruction_table_sha256,
            self.ordered_startup_policy_sha256,
            self.root_transform_sha256,
            self.runtime_object_seal_sha256,
            self.runtime_snapshot_sha256,
            self.snapshot_pid,
            self.snapshot_start_time_ticks,
            self.instruction_count,
            self.block_count,
            self.snapshot_sha256,
            self.schema_version,
            self.backend,
            self.complete_runtime_graph_bound,
            self.runtime_block_index_bound,
            self.ordered_root_transform_bound,
            self.primitive_hot_state_bound,
            self.live_collector_provenance_bound,
            self.gap_free_history,
            self.confinement_complete,
            self.non_authoritative,
            self.verifier_authority,
            self.rollout_authority,
        )

    def _require_hot_state(self) -> None:
        try:
            source_index_seal = (
                self._runtime_index.index_sha256,
                self._runtime_index.decoder_seal_sha256,
                self._runtime_index.runtime_graph_sha256,
                self._runtime_index.instruction_table_sha256,
                self._runtime_index.stack_effect_table_sha256,
                self._runtime_index.instruction_count,
                len(self._runtime_index.stack_effects),
                self._runtime_index.block_count,
                self._runtime_index.schema_version,
                self._runtime_index.backend,
                self._runtime_index.complete_runtime_graph_bound,
                self._runtime_index.typed_stack_effects_bound,
                self._runtime_index.ordered_stack_effect_program_bound,
            )
            source_policy_seal = (
                self._ordered_policy.policy_sha256,
                self._ordered_policy.image_sha256,
                self._ordered_policy.root_sha256,
                self._ordered_policy.libc_sha256,
                self._ordered_policy.root_entry_rip,
                self._ordered_policy.root_call_rip,
                self._ordered_policy.root_return_rip,
                self._ordered_policy.root_block_sha256,
            )
            valid = (
                type(self) is CollectorSessionSnapshot
                and self._provenance is _TOKEN
                and type(self._instructions) is tuple
                and type(self._stack_effects) is tuple
                and type(self._blocks) is tuple
                and type(self._stack_effect_programs) is tuple
                and self._instructions is self._instructions_identity
                and self._stack_effects is self._stack_effects_identity
                and self._blocks is self._blocks_identity
                and self._stack_effect_programs
                is self._stack_effect_programs_identity
                and type(self._runtime_index) is RuntimeDecoderBlockIndex
                and type(self._ordered_policy) is OrderedStartupPolicy
                and self._runtime_index.instructions
                is self._source_index_instructions
                and self._runtime_index.stack_effects
                is self._source_index_stack_effects
                and self._runtime_index.blocks is self._source_index_blocks
                and self._ordered_policy.root_block_bytes
                is self._source_policy_root_bytes
                and _same_exact_primitives(
                    source_index_seal,
                    self._source_index_seal,
                )
                and _same_exact_primitives(
                    source_policy_seal,
                    self._source_policy_seal,
                )
                and type(self._hot_seal) is tuple
                and _same_exact_primitives(
                    self._current_hot_seal(),
                    self._hot_seal,
                )
                and self.instruction_count == len(self._instructions)
                and len(self._stack_effects)
                == (
                    self.instruction_count
                    if self.schema_version == TYPED_SCHEMA_VERSION
                    else 0
                )
                and self.block_count == len(self._blocks)
                and self.block_count == len(self._stack_effect_programs)
            )
        except (AttributeError, TypeError, ValueError):
            valid = False
        if not valid:
            raise CollectorSessionError(
                "collector-session primitive hot-state seal changed"
            )

    def typed_trace_components(
        self,
    ) -> tuple[
        tuple[TypedCollectorInstruction, ...],
        tuple[CollectorStackEffect, ...],
        tuple[TypedCollectorBlock, ...],
        tuple[tuple[CollectorStackEffect, ...] | None, ...],
    ]:
        """Return one validated identity-preserving typed trace handoff."""
        self._require_hot_state()
        if (
            self.schema_version != TYPED_SCHEMA_VERSION
            or self.backend != TYPED_BACKEND
        ):
            raise CollectorSessionError(
                "collector-session typed trace needs schema-v2 hot state"
            )
        return (
            self._instructions,
            self._stack_effects,
            self._blocks,
            self._stack_effect_programs,
        )

    @property
    def instructions(
        self,
    ) -> (
        tuple[CollectorInstruction, ...]
        | tuple[TypedCollectorInstruction, ...]
    ):
        self._require_hot_state()
        return self._instructions

    @property
    def stack_effects(self) -> tuple[CollectorStackEffect, ...]:
        self._require_hot_state()
        return self._stack_effects

    @property
    def blocks(
        self,
    ) -> tuple[CollectorBlock, ...] | tuple[TypedCollectorBlock, ...]:
        self._require_hot_state()
        return self._blocks

    def block_at(
        self,
        rip: int,
    ) -> CollectorBlock | TypedCollectorBlock | None:
        """Return one exact session-owned row without source revalidation."""
        self._require_hot_state()
        position = self._block_position(rip)
        return None if position is None else self._blocks[position]

    def _block_position(self, rip: int) -> int | None:
        """Find one owned block after the public caller validates hot state."""
        if type(rip) is not int:
            return None
        low = 0
        high = len(self._blocks)
        while low < high:
            middle = (low + high) // 2
            if self._blocks[middle].start_rip < rip:
                low = middle + 1
            else:
                high = middle
        if low < len(self._blocks) and self._blocks[low].start_rip == rip:
            return low
        return None

    def stack_effect_at(self, rip: int) -> CollectorStackEffect | None:
        """Return one exact instruction-local effect from typed hot state."""
        self._require_hot_state()
        if (
            type(rip) is not int
            or self.schema_version != TYPED_SCHEMA_VERSION
        ):
            return None
        low = 0
        high = len(self._stack_effects)
        while low < high:
            middle = (low + high) // 2
            if self._stack_effects[middle].runtime_address < rip:
                low = middle + 1
            else:
                high = middle
        if (
            low < len(self._stack_effects)
            and self._stack_effects[low].runtime_address == rip
        ):
            return self._stack_effects[low]
        return None

    def stack_effect_program_for(
        self,
        block: TypedCollectorBlock,
    ) -> tuple[CollectorStackEffect, ...] | None:
        """Return one owned typed block slice, never a fixed surrogate."""
        self._require_hot_state()
        if type(block) is not TypedCollectorBlock:
            return None
        position = self._block_position(block.start_rip)
        if (
            position is None
            or self._blocks[position] is not block
            or block.source_kind != "runtime_index"
            or block.rsp_transform_kind != "ordered_typed"
            or type(block.first_stack_effect_index) is not int
            or block.stack_effect_count != block.instruction_count
            or type(block.stack_effect_program_sha256) is not str
        ):
            return None
        return self._stack_effect_programs[position]

    def attests_live_bytes(
        self,
        block: CollectorBlock | TypedCollectorBlock,
        live_bytes: bytes,
    ) -> bool:
        """Check one live block against session-owned immutable primitives."""
        try:
            self._require_hot_state()
        except CollectorSessionError:
            return False
        expected_block_type = (
            TypedCollectorBlock
            if self.schema_version == TYPED_SCHEMA_VERSION
            else CollectorBlock
        )
        if type(block) is not expected_block_type or type(live_bytes) is not bytes:
            return False
        position = self._block_position(block.start_rip)
        if (
            position is None
            or self._blocks[position] is not block
            or len(live_bytes) != block.end_rip - block.start_rip
        ):
            return False
        if block.source_kind == "ordered_root":
            return (
                type(block.raw_bytes) is bytes
                and hmac.compare_digest(live_bytes, block.raw_bytes)
                and hashlib.sha256(live_bytes).hexdigest()
                == block.byte_checks_sha256
            )
        if (
            block.source_kind != "runtime_index"
            or block.raw_bytes is not None
            or type(block.first_instruction_index) is not int
        ):
            return False
        first = block.first_instruction_index
        last = first + block.instruction_count
        if last > len(self._instructions):
            return False
        for ordinal in range(first, last):
            instruction = self._instructions[ordinal]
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

    def rsp_after(
        self,
        block: CollectorBlock | TypedCollectorBlock,
        rsp_before: int,
    ) -> int:
        """Apply the row's exact fixed or ordered-root RSP transition."""
        self._require_hot_state()
        if type(block) not in {CollectorBlock, TypedCollectorBlock}:
            raise CollectorSessionError(
                "collector-session RSP transition needs one owned block"
            )
        position = self._block_position(block.start_rip)
        if (
            position is None
            or self._blocks[position] is not block
        ):
            raise CollectorSessionError(
                "collector-session RSP transition needs one owned block"
            )
        _positive_uint64(rsp_before, "RSP")
        if block.rsp_transform_kind == "fixed":
            if block.rsp_pre_add != 0 or block.rsp_alignment != 1:
                raise CollectorSessionError(
                    "collector-session fixed RSP transform is stale"
                )
            return _checked_add(rsp_before, block.rsp_post_add, "RSP")
        if block.rsp_transform_kind == "ordered_typed":
            raise CollectorSessionError(
                "collector-session typed block needs instruction-local inputs"
            )
        if (
            block.rsp_transform_kind != "align_down"
            or block.rsp_pre_add != _ROOT_PRE_ADD
            or block.rsp_alignment != _ROOT_ALIGNMENT
            or block.rsp_post_add != _ROOT_POST_ADD
            or block.source_kind != "ordered_root"
        ):
            raise CollectorSessionError(
                "collector-session ordered-root RSP transform is stale"
            )
        adjusted = _checked_add(rsp_before, block.rsp_pre_add, "RSP pre-alignment")
        aligned = adjusted & -block.rsp_alignment
        if aligned == 0:
            raise CollectorSessionError(
                "collector-session RSP alignment produced a nonpositive pointer"
            )
        return _checked_add(aligned, block.rsp_post_add, "RSP post-alignment")

    def canonical_bytes(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        deadline = _deadline(deadline_monotonic)
        self._require_hot_state()
        components = _validated_components(
            self._runtime_index,
            self._ordered_policy,
            deadline,
        )
        if (
            components.instructions != self._instructions
            or components.stack_effects != self._stack_effects
            or components.blocks != self._blocks
            or components.stack_effect_programs != self._stack_effect_programs
            or components.root_transform_sha256 != self.root_transform_sha256
        ):
            raise CollectorSessionError(
                "collector-session primitive snapshot differs from sources"
            )
        payload = _collector_payload(
            runtime_index=self._runtime_index,
            ordered_policy=self._ordered_policy,
            binding=components.binding,
            root_transform_sha256=components.root_transform_sha256,
            instruction_count=len(components.instructions),
            stack_effect_count=len(components.stack_effects),
            block_count=len(components.blocks),
        )
        encoded = _canonical_bytes(payload)
        digest_domain = _snapshot_digest_domain(self.schema_version)
        expected = hashlib.sha256(
            digest_domain + encoded
        ).hexdigest()
        if expected != self.snapshot_sha256:
            raise CollectorSessionError(
                "collector-session snapshot digest is stale"
            )
        _check_deadline(deadline, "after snapshot validation")
        return encoded

    def digest(self, deadline_monotonic: float | None = None) -> str:
        self.canonical_bytes(deadline_monotonic)
        return self.snapshot_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("CollectorSessionSnapshot cannot be serialized as authority")


def mint_collector_session_snapshot(
    runtime_index: RuntimeDecoderBlockIndex,
    ordered_policy: OrderedStartupPolicy,
    deadline_monotonic: float | None = None,
) -> CollectorSessionSnapshot:
    """Validate both sources once and mint detached primitive hot state."""
    deadline = _deadline(deadline_monotonic)
    components = _validated_components(runtime_index, ordered_policy, deadline)
    payload = _collector_payload(
        runtime_index=runtime_index,
        ordered_policy=ordered_policy,
        binding=components.binding,
        root_transform_sha256=components.root_transform_sha256,
        instruction_count=len(components.instructions),
        stack_effect_count=len(components.stack_effects),
        block_count=len(components.blocks),
    )
    encoded = _canonical_bytes(payload)
    schema_version, _backend = _collector_contract(runtime_index)
    digest_domain = _snapshot_digest_domain(schema_version)
    result = CollectorSessionSnapshot(
        _TOKEN,
        runtime_index=runtime_index,
        ordered_policy=ordered_policy,
        components=components,
        snapshot_sha256=hashlib.sha256(
            digest_domain + encoded
        ).hexdigest(),
    )
    result._require_hot_state()
    if result.snapshot_sha256 != hashlib.sha256(
        digest_domain + encoded
    ).hexdigest():
        raise CollectorSessionError(
            "collector-session minted snapshot digest is stale"
        )
    if schema_version == TYPED_SCHEMA_VERSION:
        # Typed rows are copied from a second private table. Revalidate both
        # sources after the copy and require the detached result to replay
        # exactly before it can become hot state. Legacy v1 retains its
        # historical one-validation mint path and timing.
        result.canonical_bytes(deadline)
    _check_deadline(deadline, "after snapshot mint")
    return result
