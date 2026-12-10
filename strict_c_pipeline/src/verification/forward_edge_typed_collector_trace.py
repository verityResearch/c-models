"""Pure schema-v2 transition contract for one typed collector snapshot.

Blocks whose effects depend only on the current RSP use one modeled
``PTRACE_SINGLEBLOCK`` resume.  Any block requiring a register, memory word,
or SSP input is modeled as an exact ``PTRACE_SINGLESTEP`` sequence so every
input belongs to the instruction that consumes it.  This module performs no
process reads or resumes itself and grants no live, confinement, verifier, or
rollout authority.

The historical schema-v1 trace contract intentionally remains in
``forward_edge_collector_trace.py`` with unchanged types and digest domains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Callable, NamedTuple, NoReturn

from .forward_edge_collector_session import (
    TYPED_BACKEND as TYPED_SNAPSHOT_BACKEND,
    TYPED_SCHEMA_VERSION as TYPED_SNAPSHOT_SCHEMA_VERSION,
    CollectorSessionError,
    CollectorSessionSnapshot,
    CollectorStackEffect,
    TypedCollectorBlock,
    TypedCollectorInstruction,
)


SCHEMA_VERSION = 2
BACKEND = "host-typed-collector-transition-contract-x86_64-v2"
RESUME_SINGLE_BLOCK = "single_block"
RESUME_SINGLE_STEP = "single_step"
_UINT64_MAX = (1 << 64) - 1
_MAX_TRANSITIONS = 100_000
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SESSION_TOKEN = object()
_TICKET_TOKEN = object()
_RESULT_TOKEN = object()
_NODE_TOKEN = object()
_ReadWord = Callable[[int], int]

_INPUT_DOMAIN = b"c-models-typed-collector-input-v1\0"
_CHAIN_DOMAIN = b"c-models-typed-collector-transition-chain-v1\0"
_TICKET_DOMAIN = b"c-models-typed-collector-resume-ticket-v1\0"
_LINK_DOMAIN = b"c-models-typed-collector-transition-link-v1\0"
_TICKET_SEAL_FIELDS = (
    "resume_ordinal",
    "block_ordinal",
    "before",
    "resume_mode",
    "block_start_rip",
    "block_end_rip",
    "instruction_index",
    "instruction_rip",
    "instruction_input_sha256",
    "live_span_start_rip",
    "live_span_size",
    "live_span_sha256",
    "expected_rsp",
    "expected_ssp",
    "expected_ssp_available",
    "expected_post_register_name",
    "expected_post_register_value",
    "expected_next_rips",
    "return_slot_rip",
    "block_completed",
    "source_block_sha256",
    "stack_effect_program_sha256",
    "snapshot_sha256",
    "session_binding_sha256",
    "chain_sha256",
    "ticket_sha256",
)


class TypedCollectorTraceError(RuntimeError):
    """One typed modeled resume/stop transition failed closed."""


class TypedCollectorStopState(NamedTuple):
    """Exact stopped state; unavailable SSP is represented only as ``0``."""

    tid: int
    rip: int
    rsp: int
    ssp: int
    ssp_available: bool


class TypedCollectorInstructionInput(NamedTuple):
    """Fresh pre-instruction values required by one external-input effect."""

    instruction_index: int
    runtime_address: int
    pre_rsp: int
    pre_ssp: int
    pre_ssp_available: bool
    source_register: str | None
    source_register_value: int | None
    memory_address: int | None
    memory_value: int | None


class TypedCollectorPostObservation(NamedTuple):
    """Immediate post-stop state and an optional effect-register result."""

    stop: TypedCollectorStopState
    register_name: str | None
    register_value: int | None


class TypedCollectorInputRequest(NamedTuple):
    """Non-authoritative description of the next exact input capture."""

    resume_mode: str
    block_start_rip: int
    instruction_index: int | None
    runtime_address: int | None
    input_required: bool
    source_register: str | None
    memory_required: bool
    post_register_required: bool


class TypedCollectorTransition(NamedTuple):
    """One accepted schema-v2 resume/stop pair in primitive form."""

    resume_ordinal: int
    block_ordinal: int
    before: TypedCollectorStopState
    after: TypedCollectorStopState
    resume_mode: str
    block_start_rip: int
    block_end_rip: int
    instruction_index: int | None
    instruction_rip: int | None
    block_completed: bool
    source_block_sha256: str
    stack_effect_program_sha256: str | None
    instruction_input_sha256: str | None
    live_span_start_rip: int
    live_span_size: int
    live_span_sha256: str
    ticket_sha256: str


@dataclass(frozen=True, slots=True, init=False)
class _TransitionNode:
    previous: _TransitionNode | None
    transition: TypedCollectorTransition
    count: int
    completed_block_count: int
    chain_sha256: str
    _seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        previous: _TransitionNode | None,
        transition: TypedCollectorTransition,
        count: int,
        completed_block_count: int,
        chain_sha256: str,
    ) -> None:
        if token is not _NODE_TOKEN:
            raise TypeError("typed collector transition node is session-minted")
        object.__setattr__(self, "previous", previous)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "completed_block_count", completed_block_count)
        object.__setattr__(self, "chain_sha256", chain_sha256)
        object.__setattr__(self, "_seal", (
            previous,
            transition,
            (count, completed_block_count, chain_sha256),
        ))
        object.__setattr__(self, "_provenance", token)


def _canonical_bytes(value: object) -> bytes:
    """Encode one exact primitive tree without JSON or type coercion."""
    if value is None:
        return b"\x00"
    if type(value) is bool:
        return b"\x02" if value else b"\x01"
    if type(value) is int:
        if not 0 <= value <= _UINT64_MAX:
            raise TypedCollectorTraceError(
                "typed collector canonical integer must be uint64"
            )
        return b"\x03" + value.to_bytes(8, "big")
    if type(value) is str:
        try:
            encoded = value.encode("ascii")
        except UnicodeEncodeError as exc:
            raise TypedCollectorTraceError(
                "typed collector canonical string must be ASCII"
            ) from exc
        return b"\x04" + _canonical_length(len(encoded)) + encoded
    if type(value) is list:
        return (
            b"\x05"
            + _canonical_length(len(value))
            + b"".join(_canonical_bytes(item) for item in value)
        )
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypedCollectorTraceError(
                "typed collector canonical dict keys must be exact strings"
            )
        keys = sorted(value)
        return (
            b"\x06"
            + _canonical_length(len(keys))
            + b"".join(
                _canonical_bytes(key) + _canonical_bytes(value[key])
                for key in keys
            )
        )
    raise TypedCollectorTraceError(
        "typed collector canonical value has unsupported type"
    )


def _canonical_length(value: int) -> bytes:
    if type(value) is not int or not 0 <= value <= (1 << 32) - 1:
        raise TypedCollectorTraceError(
            "typed collector canonical length exceeds uint32"
        )
    return value.to_bytes(4, "big")


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise TypedCollectorTraceError(
            f"typed collector {label} must be lowercase SHA-256"
        )
    return value


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise TypedCollectorTraceError(
            f"typed collector {label} must be a positive uint64"
        )
    return value


def _uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise TypedCollectorTraceError(
            f"typed collector {label} must be uint64"
        )
    return value


def _checked_add(value: int, delta: int, label: str) -> int:
    _positive_uint64(value, label)
    if type(delta) is not int:
        raise TypedCollectorTraceError(
            f"typed collector {label} delta is malformed"
        )
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise TypedCollectorTraceError(
            f"typed collector {label} transition exceeds uint64"
        )
    return result


def _stop(value: object, label: str) -> TypedCollectorStopState:
    if type(value) is not TypedCollectorStopState:
        raise TypedCollectorTraceError(
            f"typed collector {label} has the wrong exact type"
        )
    if type(value.tid) is not int or not 0 < value.tid <= (1 << 32) - 1:
        raise TypedCollectorTraceError(f"typed collector {label} TID is malformed")
    _positive_uint64(value.rip, f"{label} RIP")
    _positive_uint64(value.rsp, f"{label} RSP")
    if type(value.ssp_available) is not bool:
        raise TypedCollectorTraceError(
            f"typed collector {label} SSP availability is malformed"
        )
    if value.ssp_available:
        _positive_uint64(value.ssp, f"{label} SSP")
    elif type(value.ssp) is not int or value.ssp != 0:
        raise TypedCollectorTraceError(
            f"typed collector {label} unavailable SSP must be zero"
        )
    return value


def _stop_payload(value: TypedCollectorStopState) -> list[object]:
    return [value.tid, value.rip, value.rsp, value.ssp, value.ssp_available]


def _read_word(reader: _ReadWord, address: int, label: str) -> int:
    if not callable(reader):
        raise TypedCollectorTraceError(
            f"typed collector {label} reader is not callable"
        )
    _positive_uint64(address, f"{label} address")
    try:
        value = reader(address)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise TypedCollectorTraceError(
            f"typed collector {label} read failed: {type(exc).__name__}"
        ) from exc
    return _positive_uint64(value, f"{label} word")


def _block_at(
    blocks: tuple[TypedCollectorBlock, ...],
    rip: int,
) -> TypedCollectorBlock | None:
    if type(rip) is not int:
        return None
    low = 0
    high = len(blocks)
    while low < high:
        middle = (low + high) // 2
        if blocks[middle].start_rip < rip:
            low = middle + 1
        else:
            high = middle
    if low < len(blocks) and blocks[low].start_rip == rip:
        return blocks[low]
    return None


def _block_position(
    blocks: tuple[TypedCollectorBlock, ...],
    rip: int,
) -> int | None:
    low = 0
    high = len(blocks)
    while low < high:
        middle = (low + high) // 2
        if blocks[middle].start_rip < rip:
            low = middle + 1
        else:
            high = middle
    if low < len(blocks) and blocks[low].start_rip == rip:
        return low
    return None


def _attests_resume_bytes(
    block: TypedCollectorBlock,
    instructions: tuple[TypedCollectorInstruction, ...],
    live_bytes: bytes,
    instruction: TypedCollectorInstruction | None,
) -> bool:
    if type(live_bytes) is not bytes:
        return False
    if instruction is not None:
        return (
            type(instruction) is TypedCollectorInstruction
            and len(live_bytes) == instruction.size
            and hashlib.sha256(live_bytes).hexdigest() == instruction.byte_sha256
        )
    if len(live_bytes) != block.end_rip - block.start_rip:
        return False
    if block.source_kind == "ordered_root":
        return (
            type(block.raw_bytes) is bytes
            and live_bytes == block.raw_bytes
            and hashlib.sha256(live_bytes).hexdigest()
            == block.byte_checks_sha256
        )
    if type(block.first_instruction_index) is not int:
        return False
    first = block.first_instruction_index
    last = first + block.instruction_count
    if first < 0 or last > len(instructions):
        return False
    live_view = memoryview(live_bytes)
    return all(
        type(row := instructions[ordinal]) is TypedCollectorInstruction
        and 0 <= (offset := row.runtime_address - block.start_rip)
        and offset + row.size <= len(live_view)
        and hashlib.sha256(live_view[offset:offset + row.size]).hexdigest()
        == row.byte_sha256
        for ordinal in range(first, last)
    )


def _initial_chain(
    snapshot_sha256: str,
    initial_stop: TypedCollectorStopState,
    session_binding_sha256: str,
) -> str:
    return hashlib.sha256(
        _CHAIN_DOMAIN
        + _canonical_bytes({
            "initial_stop": _stop_payload(initial_stop),
            "session_binding_sha256": _digest(
                session_binding_sha256, "session binding"
            ),
            "snapshot_sha256": _digest(snapshot_sha256, "snapshot digest"),
        })
    ).hexdigest()


def _input_payload(value: TypedCollectorInstructionInput) -> list[object]:
    return [
        value.instruction_index,
        value.runtime_address,
        value.pre_rsp,
        value.pre_ssp,
        value.pre_ssp_available,
        value.source_register,
        value.source_register_value,
        value.memory_address,
        value.memory_value,
    ]


def _input_digest(value: TypedCollectorInstructionInput) -> str:
    return hashlib.sha256(_INPUT_DOMAIN + _canonical_bytes(
        _input_payload(value)
    )).hexdigest()


def _effect_requires_external_input(effect: CollectorStackEffect) -> bool:
    return (
        effect.rsp_transform_type in {"register_rsp", "dynamic_rsp"}
        or effect.ssp_transform_kind is not None
    )


def _input_request(
    mode: str,
    block: TypedCollectorBlock,
    instruction: TypedCollectorInstruction | None,
    effect: CollectorStackEffect | None,
) -> TypedCollectorInputRequest:
    external = effect is not None and _effect_requires_external_input(effect)
    source = None
    if external:
        source = (
            effect.ssp_register
            if effect.ssp_transform_kind is not None
            else effect.rsp_source_register
        )
    return TypedCollectorInputRequest(
        mode,
        block.start_rip,
        instruction.stack_effect_index if instruction is not None else None,
        instruction.runtime_address if instruction is not None else None,
        external,
        source,
        effect is not None and effect.rsp_transform_kind == "memory_load",
        effect is not None and effect.ssp_transform_kind is not None,
    )


def _validate_instruction_input(
    value: object,
    *,
    request: TypedCollectorInputRequest,
    before: TypedCollectorStopState,
) -> TypedCollectorInstructionInput | None:
    if not request.input_required:
        if value is not None:
            raise TypedCollectorTraceError(
                "typed collector input-free instruction gained input values"
            )
        return None
    if type(value) is not TypedCollectorInstructionInput:
        raise TypedCollectorTraceError(
            "typed collector instruction input has the wrong exact type"
        )
    if (
        value.instruction_index != request.instruction_index
        or value.runtime_address != request.runtime_address
        or value.pre_rsp != before.rsp
        or value.pre_ssp != before.ssp
        or value.pre_ssp_available is not before.ssp_available
        or value.source_register != request.source_register
        or type(value.source_register_value) is not int
    ):
        raise TypedCollectorTraceError(
            "typed collector instruction input differs from current stop"
        )
    _uint64(value.source_register_value, "source register")
    if request.memory_required:
        _positive_uint64(value.memory_address, "memory address")
        _positive_uint64(value.memory_value, "memory word")
    elif value.memory_address is not None or value.memory_value is not None:
        raise TypedCollectorTraceError(
            "typed collector non-memory effect gained memory input"
        )
    return value


def _apply_rsp_primitives(
    effect: CollectorStackEffect,
    before_rsp: int,
    input_row: TypedCollectorInstructionInput | None,
) -> int:
    if effect.stack_delta is not None:
        if (
            type(effect.stack_delta) is not int
            or effect.rsp_transform_type is not None
            or effect.ssp_transform_kind is not None
            or input_row is not None
        ):
            raise TypedCollectorTraceError(
                "typed collector fixed effect primitives are malformed"
            )
        return _checked_add(before_rsp, effect.stack_delta, "RSP")
    transform_type = effect.rsp_transform_type
    kind = effect.rsp_transform_kind
    if transform_type == "rsp":
        if input_row is not None:
            raise TypedCollectorTraceError(
                "typed collector current-RSP effect gained external input"
            )
        if kind == "fixed":
            if (
                effect.rsp_pre_add != 0
                or effect.rsp_alignment != 1
                or type(effect.rsp_post_add) is not int
            ):
                raise TypedCollectorTraceError(
                    "typed collector fixed RSP transform is malformed"
                )
            return _checked_add(before_rsp, effect.rsp_post_add, "RSP")
        if (
            kind != "align_down"
            or type(effect.rsp_pre_add) is not int
            or type(effect.rsp_alignment) is not int
            or type(effect.rsp_post_add) is not int
            or effect.rsp_alignment < 2
            or effect.rsp_alignment & (effect.rsp_alignment - 1)
        ):
            raise TypedCollectorTraceError(
                "typed collector aligned RSP transform is malformed"
            )
        adjusted = _checked_add(before_rsp, effect.rsp_pre_add, "RSP pre-align")
        aligned = adjusted & -effect.rsp_alignment
        if aligned == 0:
            raise TypedCollectorTraceError(
                "typed collector aligned RSP became nonpositive"
            )
        return _checked_add(aligned, effect.rsp_post_add, "RSP post-align")
    if transform_type == "register_rsp":
        if input_row is None:
            raise TypedCollectorTraceError(
                "typed collector register RSP effect lacks fresh input"
            )
        source = _uint64(input_row.source_register_value, "source register")
        if source == 0:
            raise TypedCollectorTraceError(
                "typed collector register RSP source is nonpositive"
            )
        if (
            kind not in {"register_restore", "register_align_down"}
            or type(effect.rsp_pre_add) is not int
            or type(effect.rsp_alignment) is not int
            or type(effect.rsp_post_add) is not int
            or effect.rsp_alignment < 1
            or effect.rsp_alignment & (effect.rsp_alignment - 1)
        ):
            raise TypedCollectorTraceError(
                "typed collector register RSP transform is malformed"
            )
        adjusted = _checked_add(source, effect.rsp_pre_add, "register RSP pre-align")
        aligned = adjusted & -effect.rsp_alignment
        if aligned == 0:
            raise TypedCollectorTraceError(
                "typed collector register RSP alignment became nonpositive"
            )
        return _checked_add(aligned, effect.rsp_post_add, "register RSP post-align")
    if transform_type == "dynamic_rsp":
        if input_row is None:
            raise TypedCollectorTraceError(
                "typed collector dynamic RSP effect lacks fresh input"
            )
        source = _uint64(input_row.source_register_value, "source register")
        displacement = effect.rsp_displacement
        if type(displacement) is not int:
            raise TypedCollectorTraceError(
                "typed collector dynamic RSP displacement is malformed"
            )
        if kind == "register_add":
            return _checked_add(source, displacement, "dynamic register RSP")
        if kind == "rsp_sub":
            if displacement != 0 or source >= before_rsp:
                raise TypedCollectorTraceError(
                    "typed collector RSP subtraction is malformed"
                )
            return before_rsp - source
        if kind == "memory_load":
            expected_address = _checked_add(
                source, displacement, "dynamic RSP memory address"
            )
            if input_row.memory_address != expected_address:
                raise TypedCollectorTraceError(
                    "typed collector dynamic RSP memory address differs"
                )
            return _positive_uint64(input_row.memory_value, "dynamic RSP memory word")
        raise TypedCollectorTraceError(
            "typed collector dynamic RSP transform kind is malformed"
        )
    if effect.ssp_transform_kind is not None:
        if input_row is None:
            raise TypedCollectorTraceError(
                "typed collector SSP effect lacks fresh input"
            )
        return before_rsp
    raise TypedCollectorTraceError("typed collector stack effect axis is malformed")


def _apply_effect(
    effect: CollectorStackEffect,
    before: TypedCollectorStopState,
    input_row: TypedCollectorInstructionInput | None,
) -> tuple[int, int, bool, str | None, int | None]:
    if type(effect) is not CollectorStackEffect:
        raise TypedCollectorTraceError(
            "typed collector effect has the wrong exact type"
        )
    rsp = _apply_rsp_primitives(effect, before.rsp, input_row)
    if effect.ssp_transform_kind is None:
        return rsp, before.ssp, before.ssp_available, None, None
    if (
        input_row is None
        or not before.ssp_available
        or input_row.source_register != effect.ssp_register
    ):
        raise TypedCollectorTraceError(
            "typed collector SSP effect lacks available exact input"
        )
    register_value = _uint64(input_row.source_register_value, "SSP register")
    if effect.ssp_transform_kind == "read_register":
        return rsp, before.ssp, True, effect.ssp_register, before.ssp
    if effect.ssp_transform_kind == "increment_register":
        ssp = _checked_add(before.ssp, (register_value & 0xFF) * 8, "SSP")
        return rsp, ssp, True, effect.ssp_register, register_value
    raise TypedCollectorTraceError(
        "typed collector SSP transform kind is malformed"
    )


def _execution_successors(
    block: TypedCollectorBlock,
    *,
    return_rip: int | None = None,
) -> tuple[int, ...]:
    if type(block) is not TypedCollectorBlock:
        raise TypedCollectorTraceError(
            "typed collector block has the wrong exact type"
        )
    if block.terminator == "call_direct":
        values = (block.direct_target_rip,)
    elif block.terminator == "call_indirect":
        values = block.indirect_target_rips
    elif block.terminator == "jump_direct":
        values = (block.direct_target_rip,)
    elif block.terminator == "jump_indirect":
        values = block.indirect_target_rips
    elif block.terminator == "conditional":
        values = (block.fallthrough_rip, block.direct_target_rip)
    elif block.terminator == "syscall":
        values = (block.fallthrough_rip,)
    elif block.terminator == "ret":
        values = (return_rip,)
    elif block.terminator == "trap":
        values = ()
    else:
        raise TypedCollectorTraceError(
            "typed collector block terminator is unsupported"
        )
    if any(type(value) is not int or not 0 < value <= _UINT64_MAX for value in values):
        raise TypedCollectorTraceError(
            "typed collector execution successor is malformed"
        )
    canonical = tuple(sorted(set(values)))
    if block.terminator != "trap" and not canonical:
        raise TypedCollectorTraceError(
            "typed collector block has no execution successor"
        )
    return canonical


def _branch_ssp(
    block: TypedCollectorBlock,
    ssp: int,
    available: bool,
) -> tuple[int, bool]:
    if block.terminator not in {"call_direct", "call_indirect", "ret"}:
        return ssp, available
    if not available:
        raise TypedCollectorTraceError(
            "typed collector CALL/RET requires available SSP"
        )
    delta = -8 if block.terminator.startswith("call_") else 8
    return _checked_add(ssp, delta, "SSP"), True


def _read_return_target(
    blocks: tuple[TypedCollectorBlock, ...],
    reader: _ReadWord,
    rsp: int,
    ssp: int,
    ssp_available: bool,
) -> int:
    if not ssp_available:
        raise TypedCollectorTraceError(
            "typed collector RET requires available SSP"
        )
    stack_rip = _read_word(reader, rsp, "RET stack")
    shadow_rip = _read_word(reader, ssp, "RET shadow")
    if stack_rip != shadow_rip:
        raise TypedCollectorTraceError(
            "typed collector RET ordinary and shadow slots differ"
        )
    if _block_at(blocks, stack_rip) is None:
        raise TypedCollectorTraceError(
            "typed collector RET target lacks one sealed block"
        )
    return stack_rip


def _ordered_root_rsp_after(
    block: TypedCollectorBlock,
    rsp_before: int,
) -> int:
    """Apply one cold-captured ordered-root transform without source access."""
    if (
        type(block) is not TypedCollectorBlock
        or block.source_kind != "ordered_root"
        or block.rsp_transform_kind != "align_down"
        or type(block.rsp_pre_add) is not int
        or type(block.rsp_alignment) is not int
        or type(block.rsp_post_add) is not int
        or block.rsp_alignment < 2
        or block.rsp_alignment & (block.rsp_alignment - 1)
    ):
        raise TypedCollectorTraceError(
            "typed collector ordered-root transform is stale"
        )
    adjusted = _checked_add(rsp_before, block.rsp_pre_add, "RSP pre-alignment")
    aligned = adjusted & -block.rsp_alignment
    if aligned == 0:
        raise TypedCollectorTraceError(
            "typed collector ordered-root alignment became nonpositive"
        )
    return _checked_add(aligned, block.rsp_post_add, "RSP post-alignment")


def _transition_chain(
    previous_chain: str,
    transition: TypedCollectorTransition,
) -> str:
    return hashlib.sha256(
        _LINK_DOMAIN
        + bytes.fromhex(previous_chain)
        + _canonical_bytes({
            "after": _stop_payload(transition.after),
            "before": _stop_payload(transition.before),
            "block_completed": transition.block_completed,
            "block_end_rip": transition.block_end_rip,
            "block_ordinal": transition.block_ordinal,
            "block_start_rip": transition.block_start_rip,
            "instruction_input_sha256": transition.instruction_input_sha256,
            "instruction_index": transition.instruction_index,
            "instruction_rip": transition.instruction_rip,
            "live_span_sha256": transition.live_span_sha256,
            "live_span_size": transition.live_span_size,
            "live_span_start_rip": transition.live_span_start_rip,
            "resume_mode": transition.resume_mode,
            "resume_ordinal": transition.resume_ordinal,
            "source_block_sha256": transition.source_block_sha256,
            "stack_effect_program_sha256": (
                transition.stack_effect_program_sha256
            ),
            "ticket_sha256": transition.ticket_sha256,
        })
    ).hexdigest()


def _ticket_payload_from_values(
    *,
    snapshot_sha256: str,
    session_binding_sha256: str,
    chain_sha256: str,
    resume_ordinal: int,
    block_ordinal: int,
    before: TypedCollectorStopState,
    resume_mode: str,
    block: TypedCollectorBlock,
    instruction: TypedCollectorInstruction | None,
    input_sha256: str | None,
    live_span_start_rip: int,
    live_span_size: int,
    live_span_sha256: str,
    expected_rsp: int,
    expected_ssp: int,
    expected_ssp_available: bool,
    expected_post_register_name: str | None,
    expected_post_register_value: int | None,
    expected_next_rips: tuple[int, ...],
    return_slot_rip: int | None,
    block_completed: bool,
) -> dict[str, object]:
    return {
        "before": _stop_payload(before),
        "block_completed": block_completed,
        "block_end_rip": block.end_rip,
        "block_ordinal": block_ordinal,
        "block_start_rip": block.start_rip,
        "chain_sha256": chain_sha256,
        "expected_next_rips": list(expected_next_rips),
        "expected_post_register_name": expected_post_register_name,
        "expected_post_register_value": expected_post_register_value,
        "expected_rsp": expected_rsp,
        "expected_ssp": expected_ssp,
        "expected_ssp_available": expected_ssp_available,
        "instruction_byte_sha256": (
            instruction.byte_sha256 if instruction is not None else None
        ),
        "instruction_index": (
            instruction.stack_effect_index if instruction is not None else None
        ),
        "instruction_input_sha256": input_sha256,
        "instruction_rip": (
            instruction.runtime_address if instruction is not None else None
        ),
        "live_span_sha256": live_span_sha256,
        "live_span_size": live_span_size,
        "live_span_start_rip": live_span_start_rip,
        "instruction_size": instruction.size if instruction is not None else None,
        "resume_mode": resume_mode,
        "resume_ordinal": resume_ordinal,
        "return_slot_rip": return_slot_rip,
        "session_binding_sha256": session_binding_sha256,
        "snapshot_sha256": snapshot_sha256,
        "source_block_sha256": block.source_block_sha256,
        "stack_effect_program_sha256": block.stack_effect_program_sha256,
        "terminator": block.terminator,
    }


@dataclass(frozen=True, slots=True, init=False)
class TypedCollectorResumeTicket:
    """One session-minted, one-shot schema-v2 resume permission."""

    resume_ordinal: int
    block_ordinal: int
    before: TypedCollectorStopState
    resume_mode: str
    block_start_rip: int
    block_end_rip: int
    instruction_index: int | None
    instruction_rip: int | None
    instruction_input_sha256: str | None
    live_span_start_rip: int
    live_span_size: int
    live_span_sha256: str
    expected_rsp: int
    expected_ssp: int
    expected_ssp_available: bool
    expected_post_register_name: str | None
    expected_post_register_value: int | None
    expected_next_rips: tuple[int, ...]
    return_slot_rip: int | None
    block_completed: bool
    source_block_sha256: str
    stack_effect_program_sha256: str | None
    snapshot_sha256: str
    session_binding_sha256: str
    chain_sha256: str
    ticket_sha256: str
    _block: TypedCollectorBlock = field(repr=False, compare=False)
    _instruction: TypedCollectorInstruction | None = field(
        repr=False, compare=False
    )
    _input: TypedCollectorInstructionInput | None = field(
        repr=False, compare=False
    )
    _session_token: object = field(repr=False, compare=False)
    _seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        resume_ordinal: int,
        block_ordinal: int,
        before: TypedCollectorStopState,
        resume_mode: str,
        block: TypedCollectorBlock,
        instruction: TypedCollectorInstruction | None,
        input_row: TypedCollectorInstructionInput | None,
        live_span_start_rip: int,
        live_span_size: int,
        live_span_sha256: str,
        expected_rsp: int,
        expected_ssp: int,
        expected_ssp_available: bool,
        expected_post_register_name: str | None,
        expected_post_register_value: int | None,
        expected_next_rips: tuple[int, ...],
        return_slot_rip: int | None,
        block_completed: bool,
        snapshot_sha256: str,
        session_binding_sha256: str,
        chain_sha256: str,
        session_token: object,
    ) -> None:
        if token is not _TICKET_TOKEN:
            raise TypeError("TypedCollectorResumeTicket is session-minted")
        input_sha256 = _input_digest(input_row) if input_row is not None else None
        payload = _ticket_payload_from_values(
            snapshot_sha256=snapshot_sha256,
            session_binding_sha256=session_binding_sha256,
            chain_sha256=chain_sha256,
            resume_ordinal=resume_ordinal,
            block_ordinal=block_ordinal,
            before=before,
            resume_mode=resume_mode,
            block=block,
            instruction=instruction,
            input_sha256=input_sha256,
            live_span_start_rip=live_span_start_rip,
            live_span_size=live_span_size,
            live_span_sha256=live_span_sha256,
            expected_rsp=expected_rsp,
            expected_ssp=expected_ssp,
            expected_ssp_available=expected_ssp_available,
            expected_post_register_name=expected_post_register_name,
            expected_post_register_value=expected_post_register_value,
            expected_next_rips=expected_next_rips,
            return_slot_rip=return_slot_rip,
            block_completed=block_completed,
        )
        values = {
            "resume_ordinal": resume_ordinal,
            "block_ordinal": block_ordinal,
            "before": before,
            "resume_mode": resume_mode,
            "block_start_rip": block.start_rip,
            "block_end_rip": block.end_rip,
            "instruction_index": (
                instruction.stack_effect_index if instruction is not None else None
            ),
            "instruction_rip": (
                instruction.runtime_address if instruction is not None else None
            ),
            "instruction_input_sha256": input_sha256,
            "live_span_start_rip": live_span_start_rip,
            "live_span_size": live_span_size,
            "live_span_sha256": live_span_sha256,
            "expected_rsp": expected_rsp,
            "expected_ssp": expected_ssp,
            "expected_ssp_available": expected_ssp_available,
            "expected_post_register_name": expected_post_register_name,
            "expected_post_register_value": expected_post_register_value,
            "expected_next_rips": expected_next_rips,
            "return_slot_rip": return_slot_rip,
            "block_completed": block_completed,
            "source_block_sha256": block.source_block_sha256,
            "stack_effect_program_sha256": block.stack_effect_program_sha256,
            "snapshot_sha256": snapshot_sha256,
            "session_binding_sha256": session_binding_sha256,
            "chain_sha256": chain_sha256,
            "ticket_sha256": hashlib.sha256(
                _TICKET_DOMAIN + _canonical_bytes(payload)
            ).hexdigest(),
            "_block": block,
            "_instruction": instruction,
            "_input": input_row,
            "_session_token": session_token,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_seal", (
            block,
            instruction,
            input_row,
            session_token,
            tuple(values[name] for name in _TICKET_SEAL_FIELDS),
        ))

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("TypedCollectorResumeTicket cannot be serialized as authority")


def _ticket_has_valid_seal(
    ticket: object,
    session_token: object,
) -> bool:
    try:
        return (
            type(ticket) is TypedCollectorResumeTicket
            and ticket._provenance is _TICKET_TOKEN
            and ticket._session_token is session_token
            and type(ticket._block) is TypedCollectorBlock
            and (
                ticket._instruction is None
                or type(ticket._instruction) is TypedCollectorInstruction
            )
            and (
                ticket._input is None
                or type(ticket._input) is TypedCollectorInstructionInput
            )
            and type(ticket._seal) is tuple
            and len(ticket._seal) == 5
            and ticket._seal[0] is ticket._block
            and ticket._seal[1] is ticket._instruction
            and ticket._seal[2] is ticket._input
            and ticket._seal[3] is session_token
            and ticket._seal[4]
            == tuple(getattr(ticket, name) for name in _TICKET_SEAL_FIELDS)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _node_has_valid_seal(node: object) -> bool:
    try:
        return (
            type(node) is _TransitionNode
            and node._provenance is _NODE_TOKEN
            and type(node.transition) is TypedCollectorTransition
            and type(node._seal) is tuple
            and len(node._seal) == 3
            and node._seal[0] is node.previous
            and node._seal[1] is node.transition
            and node._seal[2]
            == (node.count, node.completed_block_count, node.chain_sha256)
        )
    except (AttributeError, TypeError, ValueError):
        return False


@dataclass(frozen=True, slots=True, init=False)
class TypedCollectorTraceResult:
    """Terminal pure typed transcript; every authority remains false."""

    snapshot_sha256: str
    session_binding_sha256: str
    initial_stop: TypedCollectorStopState
    final_stop: TypedCollectorStopState
    resume_count: int
    completed_block_count: int
    transcript_sha256: str
    terminal_block_sha256: str
    schema_version: int
    backend: str
    resume_stop_contract_bound: bool
    typed_stack_effect_program_bound: bool
    instruction_local_inputs_evaluated: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        snapshot_sha256: str,
        session_binding_sha256: str,
        initial_stop: TypedCollectorStopState,
        final_stop: TypedCollectorStopState,
        resume_count: int,
        completed_block_count: int,
        transcript_sha256: str,
        terminal_block_sha256: str,
    ) -> None:
        if token is not _RESULT_TOKEN:
            raise TypeError("TypedCollectorTraceResult is session-minted")
        values = {
            "snapshot_sha256": snapshot_sha256,
            "session_binding_sha256": session_binding_sha256,
            "initial_stop": initial_stop,
            "final_stop": final_stop,
            "resume_count": resume_count,
            "completed_block_count": completed_block_count,
            "transcript_sha256": transcript_sha256,
            "terminal_block_sha256": terminal_block_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "resume_stop_contract_bound": True,
            "typed_stack_effect_program_bound": True,
            "instruction_local_inputs_evaluated": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("TypedCollectorTraceResult cannot be serialized as authority")


@dataclass(frozen=True, slots=True, init=False)
class TypedCollectorTraceSession:
    """Mutable-by-method schema-v2 state with one exact pending resume."""

    snapshot_sha256: str
    session_binding_sha256: str
    initial_stop: TypedCollectorStopState
    current_stop: TypedCollectorStopState
    resume_count: int
    completed_block_count: int
    transcript_sha256: str
    schema_version: int
    backend: str
    resume_stop_contract_bound: bool
    typed_stack_effect_program_bound: bool
    instruction_local_inputs_evaluated: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    poisoned: bool
    _snapshot: CollectorSessionSnapshot = field(repr=False, compare=False)
    _snapshot_identity: object = field(repr=False, compare=False)
    _instructions: tuple[TypedCollectorInstruction, ...] = field(
        repr=False, compare=False
    )
    _effects: tuple[CollectorStackEffect, ...] = field(
        repr=False, compare=False
    )
    _blocks: tuple[TypedCollectorBlock, ...] = field(
        repr=False, compare=False
    )
    _programs: tuple[
        tuple[CollectorStackEffect, ...] | None, ...
    ] = field(repr=False, compare=False)
    _component_identities: tuple[object, ...] = field(
        repr=False, compare=False
    )
    _pending: TypedCollectorResumeTicket | None = field(
        repr=False, compare=False
    )
    _active_block: TypedCollectorBlock | None = field(
        repr=False, compare=False
    )
    _next_instruction_index: int | None = field(repr=False, compare=False)
    _node: _TransitionNode | None = field(repr=False, compare=False)
    _session_token: object = field(repr=False, compare=False)
    _session_binding_identity: str = field(repr=False, compare=False)
    _initial_chain_identity: str = field(repr=False, compare=False)
    _state_seal: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        snapshot: CollectorSessionSnapshot,
        initial_stop: TypedCollectorStopState,
        session_binding_sha256: str,
        instructions: tuple[TypedCollectorInstruction, ...],
        effects: tuple[CollectorStackEffect, ...],
        blocks: tuple[TypedCollectorBlock, ...],
        programs: tuple[tuple[CollectorStackEffect, ...] | None, ...],
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("TypedCollectorTraceSession is builder-minted")
        seed = _initial_chain(
            snapshot.snapshot_sha256,
            initial_stop,
            session_binding_sha256,
        )
        values = {
            "snapshot_sha256": snapshot.snapshot_sha256,
            "session_binding_sha256": session_binding_sha256,
            "initial_stop": initial_stop,
            "current_stop": initial_stop,
            "resume_count": 0,
            "completed_block_count": 0,
            "transcript_sha256": seed,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "resume_stop_contract_bound": True,
            "typed_stack_effect_program_bound": True,
            "instruction_local_inputs_evaluated": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "poisoned": False,
            "_snapshot": snapshot,
            "_snapshot_identity": snapshot,
            "_instructions": instructions,
            "_effects": effects,
            "_blocks": blocks,
            "_programs": programs,
            "_component_identities": (
                instructions, effects, blocks, programs,
            ),
            "_pending": None,
            "_active_block": None,
            "_next_instruction_index": None,
            "_node": None,
            "_session_token": object(),
            "_session_binding_identity": session_binding_sha256,
            "_initial_chain_identity": seed,
            "_state_seal": (),
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self._refresh_state_seal()
        self._require_state()

    def _current_state_seal(self) -> tuple[object, ...]:
        public = (
            self.snapshot_sha256,
            self.session_binding_sha256,
            self.initial_stop,
            self.current_stop,
            self.resume_count,
            self.completed_block_count,
            self.transcript_sha256,
            self.schema_version,
            self.backend,
            self.resume_stop_contract_bound,
            self.typed_stack_effect_program_bound,
            self.instruction_local_inputs_evaluated,
            self.live_collector_provenance_bound,
            self.gap_free_history,
            self.confinement_complete,
            self.non_authoritative,
            self.verifier_authority,
            self.rollout_authority,
            self.poisoned,
        )
        snapshot_state = (
            self._snapshot.snapshot_sha256,
            self._snapshot.schema_version,
            self._snapshot.backend,
            self._snapshot.snapshot_pid,
            self._snapshot.instruction_count,
            self._snapshot.block_count,
        )
        return (
            public,
            tuple(type(value) for value in public),
            snapshot_state,
            tuple(type(value) for value in snapshot_state),
            id(self._snapshot),
            id(self._snapshot_identity),
            id(self._instructions),
            len(self._instructions),
            id(self._effects),
            len(self._effects),
            id(self._blocks),
            len(self._blocks),
            id(self._programs),
            len(self._programs),
            id(self._component_identities),
            tuple(id(value) for value in self._component_identities),
            0 if self._pending is None else id(self._pending),
            0 if self._active_block is None else id(self._active_block),
            self._next_instruction_index,
            0 if self._node is None else id(self._node),
            id(self._session_token),
            self._session_binding_identity,
            self._initial_chain_identity,
            id(self._provenance),
        )

    def _refresh_state_seal(self) -> None:
        object.__setattr__(self, "_state_seal", self._current_state_seal())

    def _require_state(self) -> None:
        try:
            valid = (
                type(self) is TypedCollectorTraceSession
                and self._provenance is _SESSION_TOKEN
                and type(self._state_seal) is tuple
                and self._state_seal == self._current_state_seal()
                and (
                    self._pending is None
                    or _ticket_has_valid_seal(
                        self._pending, self._session_token
                    )
                )
                and (
                    self._node is None
                    or _node_has_valid_seal(self._node)
                )
            )
        except (AttributeError, TypeError, ValueError):
            valid = False
        if not valid:
            raise TypedCollectorTraceError(
                "typed collector session state seal changed"
            )

    def _require_active(self) -> None:
        self._require_state()
        if self.poisoned:
            raise TypedCollectorTraceError("typed collector session is poisoned")

    def _current_plan(
        self,
    ) -> tuple[
        TypedCollectorInputRequest,
        TypedCollectorBlock,
        TypedCollectorInstruction | None,
        CollectorStackEffect | None,
        tuple[CollectorStackEffect, ...] | None,
    ]:
        if self._active_block is not None:
            block = self._active_block
            index = self._next_instruction_index
            if type(index) is not int or not 0 <= index < len(self._instructions):
                raise TypedCollectorTraceError(
                    "typed collector active instruction index is malformed"
                )
            instruction = self._instructions[index]
            effect = self._effects[index]
            position = _block_position(self._blocks, block.start_rip)
            if (
                type(instruction) is not TypedCollectorInstruction
                or type(effect) is not CollectorStackEffect
                or instruction.stack_effect_index != index
                or instruction.runtime_address != self.current_stop.rip
                or effect.runtime_address != instruction.runtime_address
                or position is None
                or self._blocks[position] is not block
                or not block.first_instruction_index
                <= index
                < block.first_instruction_index + block.instruction_count
            ):
                raise TypedCollectorTraceError(
                    "typed collector active instruction differs from block"
                )
            return (
                _input_request(RESUME_SINGLE_STEP, block, instruction, effect),
                block,
                instruction,
                effect,
                self._programs[position],
            )
        position = _block_position(self._blocks, self.current_stop.rip)
        block = None if position is None else self._blocks[position]
        if type(block) is not TypedCollectorBlock:
            raise TypedCollectorTraceError(
                "typed collector current RIP lacks one typed sealed block"
            )
        if block.terminator == "trap":
            raise TypedCollectorTraceError(
                "typed collector terminal trap cannot be resumed"
            )
        program = self._programs[position]
        if block.source_kind == "ordered_root":
            return (
                _input_request(RESUME_SINGLE_BLOCK, block, None, None),
                block,
                None,
                None,
                None,
            )
        if program is None or len(program) != block.instruction_count:
            raise TypedCollectorTraceError(
                "typed collector block lacks one exact effect program"
            )
        if any(_effect_requires_external_input(effect) for effect in program):
            first = block.first_instruction_index
            if type(first) is not int:
                raise TypedCollectorTraceError(
                    "typed collector dependent block lacks an instruction slice"
                )
            instruction = self._instructions[first]
            effect = self._effects[first]
            if (
                type(instruction) is not TypedCollectorInstruction
                or instruction.runtime_address != block.start_rip
                or effect.runtime_address != instruction.runtime_address
            ):
                raise TypedCollectorTraceError(
                    "typed collector dependent block entry is malformed"
                )
            return (
                _input_request(RESUME_SINGLE_STEP, block, instruction, effect),
                block,
                instruction,
                effect,
                program,
            )
        return (
            _input_request(RESUME_SINGLE_BLOCK, block, None, None),
            block,
            None,
            None,
            program,
        )

    def next_input_request(self) -> TypedCollectorInputRequest:
        """Describe the next resume and exact fresh input, without minting it."""
        self._require_active()
        if self._pending is not None:
            raise TypedCollectorTraceError(
                "typed collector resume ticket is already pending"
            )
        request, _block, _instruction, _effect, _program = self._current_plan()
        return request

    def prepare_resume(
        self,
        live_span_bytes: bytes,
        instruction_input: TypedCollectorInstructionInput | None,
        read_word: _ReadWord,
    ) -> TypedCollectorResumeTicket:
        """Attest the exact resume span and mint one typed resume ticket."""
        self._require_active()
        if self._pending is not None:
            raise TypedCollectorTraceError(
                "typed collector resume ticket is already pending"
            )
        if self.resume_count >= _MAX_TRANSITIONS:
            raise TypedCollectorTraceError(
                "typed collector transition capacity exceeded"
            )
        request, block, instruction, effect, program = self._current_plan()
        if not _attests_resume_bytes(
            block,
            self._instructions,
            live_span_bytes,
            instruction,
        ):
            raise TypedCollectorTraceError(
                "typed collector live resume span differs from snapshot"
            )
        input_row = _validate_instruction_input(
            instruction_input,
            request=request,
            before=self.current_stop,
        )
        live_span_start_rip = (
            instruction.runtime_address
            if instruction is not None
            else block.start_rip
        )
        live_span_size = (
            instruction.size
            if instruction is not None
            else block.end_rip - block.start_rip
        )
        if instruction is not None:
            live_span_sha256 = instruction.byte_sha256
        else:
            # Runtime blocks retain a domain-bound commitment to the exact
            # instruction-table slice rather than reconstructible raw bytes.
            # The accepted bytes were just checked instruction by instruction;
            # carrying the sealed slice commitment makes audit replay exact.
            live_span_sha256 = block.byte_checks_sha256
        if input_row is not None and request.memory_required:
            observed_memory = _read_word(
                read_word,
                input_row.memory_address,
                "dynamic RSP memory",
            )
            if observed_memory != input_row.memory_value:
                raise TypedCollectorTraceError(
                    "typed collector dynamic RSP memory word differs"
                )
        before = self.current_stop
        return_slot_rip: int | None = None
        expected_post_register_name: str | None = None
        expected_post_register_value: int | None = None
        block_completed = request.resume_mode == RESUME_SINGLE_BLOCK
        if request.resume_mode == RESUME_SINGLE_BLOCK:
            if block.source_kind == "ordered_root":
                expected_rsp = _ordered_root_rsp_after(block, before.rsp)
                expected_ssp, expected_ssp_available = _branch_ssp(
                    block, before.ssp, before.ssp_available
                )
            else:
                if program is None:
                    raise TypedCollectorTraceError(
                        "typed collector single-block program is absent"
                    )
                state = before
                for offset, current_effect in enumerate(program):
                    current_index = block.first_instruction_index + offset
                    current_instruction = self._instructions[current_index]
                    if block.terminator == "ret" and offset == len(program) - 1:
                        return_slot_rip = _read_return_target(
                            self._blocks,
                            read_word,
                            state.rsp,
                            state.ssp,
                            state.ssp_available,
                        )
                    rsp, ssp, available, post_name, post_value = _apply_effect(
                        current_effect, state, None
                    )
                    if post_name is not None or post_value is not None:
                        raise TypedCollectorTraceError(
                            "typed collector single-block program needs live input"
                        )
                    if offset == len(program) - 1:
                        ssp, available = _branch_ssp(block, ssp, available)
                    state = TypedCollectorStopState(
                        state.tid,
                        current_instruction.runtime_address
                        + current_instruction.size,
                        rsp,
                        ssp,
                        available,
                    )
                expected_rsp = state.rsp
                expected_ssp = state.ssp
                expected_ssp_available = state.ssp_available
            expected_next_rips = _execution_successors(
                block, return_rip=return_slot_rip
            )
        else:
            if instruction is None or effect is None:
                raise TypedCollectorTraceError(
                    "typed collector single-step instruction is absent"
                )
            is_terminator = instruction.runtime_address == block.terminator_rip
            if block.terminator == "ret" and is_terminator:
                return_slot_rip = _read_return_target(
                    self._blocks,
                    read_word,
                    before.rsp,
                    before.ssp,
                    before.ssp_available,
                )
            (
                expected_rsp,
                expected_ssp,
                expected_ssp_available,
                expected_post_register_name,
                expected_post_register_value,
            ) = _apply_effect(effect, before, input_row)
            if is_terminator:
                expected_ssp, expected_ssp_available = _branch_ssp(
                    block, expected_ssp, expected_ssp_available
                )
                expected_next_rips = _execution_successors(
                    block, return_rip=return_slot_rip
                )
                block_completed = True
            else:
                expected_next_rips = (
                    instruction.runtime_address + instruction.size,
                )
                block_completed = False
        ticket = TypedCollectorResumeTicket(
            _TICKET_TOKEN,
            resume_ordinal=self.resume_count,
            block_ordinal=self.completed_block_count,
            before=before,
            resume_mode=request.resume_mode,
            block=block,
            instruction=instruction,
            input_row=input_row,
            live_span_start_rip=live_span_start_rip,
            live_span_size=live_span_size,
            live_span_sha256=live_span_sha256,
            expected_rsp=expected_rsp,
            expected_ssp=expected_ssp,
            expected_ssp_available=expected_ssp_available,
            expected_post_register_name=expected_post_register_name,
            expected_post_register_value=expected_post_register_value,
            expected_next_rips=expected_next_rips,
            return_slot_rip=return_slot_rip,
            block_completed=block_completed,
            snapshot_sha256=self.snapshot_sha256,
            session_binding_sha256=self.session_binding_sha256,
            chain_sha256=self.transcript_sha256,
            session_token=self._session_token,
        )
        object.__setattr__(self, "_pending", ticket)
        self._refresh_state_seal()
        return ticket

    def _poison(self, *, refresh_seal: bool) -> None:
        object.__setattr__(self, "_pending", None)
        object.__setattr__(self, "poisoned", True)
        if refresh_seal:
            self._refresh_state_seal()

    def complete_stop(
        self,
        ticket: TypedCollectorResumeTicket,
        observation: TypedCollectorPostObservation,
        read_word: _ReadWord,
    ) -> TypedCollectorTransition:
        """Consume one ticket; any failed post-resume check poisons the session."""
        pending = self._pending
        if pending is None:
            self._require_active()
            raise TypedCollectorTraceError(
                "typed collector has no pending resume ticket"
            )
        state_validated = False
        try:
            self._require_active()
            state_validated = True
            # From this point permission is spent even when validation fails.
            object.__setattr__(self, "_pending", None)
            if (
                not _ticket_has_valid_seal(ticket, self._session_token)
                or ticket is not pending
            ):
                raise TypedCollectorTraceError(
                    "typed collector resume ticket is stale or foreign"
                )
            if type(observation) is not TypedCollectorPostObservation:
                raise TypedCollectorTraceError(
                    "typed collector post observation has the wrong exact type"
                )
            after = _stop(observation.stop, "post-stop")
            if (
                after.tid != ticket.before.tid
                or after.rip not in ticket.expected_next_rips
                or after.rsp != ticket.expected_rsp
                or after.ssp != ticket.expected_ssp
                or after.ssp_available is not ticket.expected_ssp_available
            ):
                raise TypedCollectorTraceError(
                    "typed collector post-stop transition differs from ticket"
                )
            if ticket.expected_post_register_name is None:
                if (
                    observation.register_name is not None
                    or observation.register_value is not None
                ):
                    raise TypedCollectorTraceError(
                        "typed collector post-stop gained register evidence"
                    )
            elif (
                observation.register_name != ticket.expected_post_register_name
                or observation.register_value
                != ticket.expected_post_register_value
            ):
                raise TypedCollectorTraceError(
                    "typed collector post-stop register differs from ticket"
                )
            block = _block_at(self._blocks, ticket.block_start_rip)
            if block is not ticket._block:
                raise TypedCollectorTraceError(
                    "typed collector ticket block changed before stop"
                )
            instruction = ticket._instruction
            expected_span_start = (
                instruction.runtime_address
                if instruction is not None
                else block.start_rip
            )
            expected_span_size = (
                instruction.size
                if instruction is not None
                else block.end_rip - block.start_rip
            )
            if (
                ticket.resume_ordinal != self.resume_count
                or ticket.block_ordinal != self.completed_block_count
                or ticket.before != self.current_stop
                or ticket.snapshot_sha256 != self.snapshot_sha256
                or ticket.session_binding_sha256 != self.session_binding_sha256
                or ticket.chain_sha256 != self.transcript_sha256
                or ticket.block_start_rip != block.start_rip
                or ticket.block_end_rip != block.end_rip
                or ticket.source_block_sha256 != block.source_block_sha256
                or ticket.stack_effect_program_sha256
                != block.stack_effect_program_sha256
                or ticket.instruction_index
                != (
                    ticket._instruction.stack_effect_index
                    if ticket._instruction is not None
                    else None
                )
                or ticket.instruction_rip
                != (
                    instruction.runtime_address
                    if instruction is not None
                    else None
                )
                or ticket.live_span_start_rip != expected_span_start
                or ticket.live_span_size != expected_span_size
                or _SHA256_RE.fullmatch(ticket.live_span_sha256) is None
                or _SHA256_RE.fullmatch(ticket.ticket_sha256) is None
            ):
                raise TypedCollectorTraceError(
                    "typed collector resume ticket binding is stale"
                )
            if block.terminator in {"call_direct", "call_indirect"} and (
                ticket.block_completed
            ):
                return_rip = block.fallthrough_rip
                if type(return_rip) is not int or not after.ssp_available:
                    raise TypedCollectorTraceError(
                        "typed collector CALL lacks exact return state"
                    )
                stack_rip = _read_word(read_word, after.rsp, "CALL stack")
                shadow_rip = _read_word(read_word, after.ssp, "CALL shadow")
                if stack_rip != return_rip or shadow_rip != return_rip:
                    raise TypedCollectorTraceError(
                        "typed collector CALL return slots differ from fallthrough"
                    )
            transition = TypedCollectorTransition(
                ticket.resume_ordinal,
                ticket.block_ordinal,
                ticket.before,
                after,
                ticket.resume_mode,
                block.start_rip,
                block.end_rip,
                ticket.instruction_index,
                ticket.instruction_rip,
                ticket.block_completed,
                block.source_block_sha256,
                block.stack_effect_program_sha256,
                ticket.instruction_input_sha256,
                ticket.live_span_start_rip,
                ticket.live_span_size,
                ticket.live_span_sha256,
                ticket.ticket_sha256,
            )
            next_resume_count = self.resume_count + 1
            next_block_count = self.completed_block_count + int(
                ticket.block_completed
            )
            next_chain = _transition_chain(self.transcript_sha256, transition)
            node = _TransitionNode(
                _NODE_TOKEN,
                previous=self._node,
                transition=transition,
                count=next_resume_count,
                completed_block_count=next_block_count,
                chain_sha256=next_chain,
            )
            object.__setattr__(self, "current_stop", after)
            object.__setattr__(self, "resume_count", next_resume_count)
            object.__setattr__(self, "completed_block_count", next_block_count)
            object.__setattr__(self, "transcript_sha256", next_chain)
            object.__setattr__(self, "_node", node)
            if ticket.resume_mode == RESUME_SINGLE_STEP and not ticket.block_completed:
                object.__setattr__(self, "_active_block", block)
                object.__setattr__(
                    self,
                    "_next_instruction_index",
                    ticket.instruction_index + 1,
                )
            else:
                object.__setattr__(self, "_active_block", None)
                object.__setattr__(self, "_next_instruction_index", None)
            self._refresh_state_seal()
            self._require_state()
            return transition
        except BaseException as exc:
            self._poison(refresh_seal=state_validated)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, TypedCollectorTraceError):
                raise
            raise TypedCollectorTraceError(
                f"typed collector post-resume validation failed: {type(exc).__name__}"
            ) from exc

    def finish_terminal(self, live_block_bytes: bytes) -> TypedCollectorTraceResult:
        """Finish only at one exact sealed terminal trap."""
        self._require_active()
        if self._pending is not None:
            raise TypedCollectorTraceError(
                "typed collector cannot finish with a pending resume"
            )
        if self._active_block is not None:
            raise TypedCollectorTraceError(
                "typed collector cannot finish inside one active block"
            )
        block = _block_at(self._blocks, self.current_stop.rip)
        if (
            type(block) is not TypedCollectorBlock
            or block.terminator != "trap"
            or _execution_successors(block)
            or not _attests_resume_bytes(
                block, self._instructions, live_block_bytes, None
            )
        ):
            raise TypedCollectorTraceError(
                "typed collector terminal stop is not one sealed trap"
            )
        # Terminal result minting is an explicit audit boundary. Replay every
        # accepted link so corruption behind the hot-state head cannot survive
        # into a result that claims a bound transcript.
        self.transitions()
        return TypedCollectorTraceResult(
            _RESULT_TOKEN,
            snapshot_sha256=self.snapshot_sha256,
            session_binding_sha256=self.session_binding_sha256,
            initial_stop=self.initial_stop,
            final_stop=self.current_stop,
            resume_count=self.resume_count,
            completed_block_count=self.completed_block_count,
            transcript_sha256=self.transcript_sha256,
            terminal_block_sha256=block.source_block_sha256,
        )

    def transitions(self) -> tuple[TypedCollectorTransition, ...]:
        """Materialize accepted links, including those before a poisoned stop."""
        self._require_state()
        nodes: list[_TransitionNode] = []
        node = self._node
        while node is not None:
            if (
                type(node) is not _TransitionNode
                or node._provenance is not _NODE_TOKEN
            ):
                raise TypedCollectorTraceError(
                    "typed collector transcript node is stale"
                )
            nodes.append(node)
            node = node.previous
            if len(nodes) > _MAX_TRANSITIONS:
                raise TypedCollectorTraceError(
                    "typed collector transcript exceeds capacity"
                )
        nodes.reverse()
        if len(nodes) != self.resume_count:
            raise TypedCollectorTraceError(
                "typed collector transcript count is stale"
            )
        rows: list[TypedCollectorTransition] = []
        previous_chain = self._initial_chain_identity
        previous_stop = self.initial_stop
        previous_node: _TransitionNode | None = None
        completed_blocks = 0
        for ordinal, current in enumerate(nodes):
            transition = current.transition
            if type(transition) is not TypedCollectorTransition:
                raise TypedCollectorTraceError(
                    "typed collector transcript transition is stale"
                )
            _stop(transition.before, "transcript before stop")
            _stop(transition.after, "transcript after stop")
            position = _block_position(
                self._blocks, transition.block_start_rip
            )
            block = None if position is None else self._blocks[position]
            instruction: TypedCollectorInstruction | None = None
            effect: CollectorStackEffect | None = None
            shape_valid = type(transition.block_completed) is bool
            if type(block) is TypedCollectorBlock:
                if transition.resume_mode == RESUME_SINGLE_BLOCK:
                    program = self._programs[position]
                    shape_valid = shape_valid and (
                        transition.block_completed
                        and transition.instruction_index is None
                        and transition.instruction_rip is None
                        and transition.instruction_input_sha256 is None
                        and transition.live_span_start_rip == block.start_rip
                        and transition.live_span_size
                        == block.end_rip - block.start_rip
                        and transition.live_span_sha256
                        == block.byte_checks_sha256
                        and (
                            block.source_kind == "ordered_root"
                            or (
                                type(program) is tuple
                                and not any(
                                    _effect_requires_external_input(row)
                                    for row in program
                                )
                            )
                        )
                    )
                elif transition.resume_mode == RESUME_SINGLE_STEP:
                    index = transition.instruction_index
                    if type(index) is int and 0 <= index < len(self._instructions):
                        instruction = self._instructions[index]
                        effect = self._effects[index]
                    shape_valid = shape_valid and (
                        instruction is not None
                        and effect is not None
                        and transition.instruction_rip
                        == instruction.runtime_address
                        and instruction.stack_effect_index == index
                        and effect.runtime_address == instruction.runtime_address
                        and type(block.first_instruction_index) is int
                        and block.first_instruction_index
                        <= index
                        < block.first_instruction_index + block.instruction_count
                        and transition.block_completed
                        is (instruction.runtime_address == block.terminator_rip)
                        and transition.live_span_start_rip
                        == instruction.runtime_address
                        and transition.live_span_size == instruction.size
                        and transition.live_span_sha256
                        == instruction.byte_sha256
                        and (
                            transition.instruction_input_sha256 is not None
                        )
                        is _effect_requires_external_input(effect)
                    )
                else:
                    shape_valid = False
            if shape_valid and type(block) is TypedCollectorBlock:
                if not transition.block_completed:
                    shape_valid = (
                        instruction is not None
                        and transition.after.rip
                        == instruction.runtime_address + instruction.size
                    )
                elif block.terminator == "ret":
                    shape_valid = _block_at(self._blocks, transition.after.rip) is not None
                else:
                    shape_valid = transition.after.rip in _execution_successors(block)
            if (
                type(block) is not TypedCollectorBlock
                or not shape_valid
                or transition.after.tid != transition.before.tid
                or current.previous is not previous_node
                or type(current._seal) is not tuple
                or len(current._seal) != 3
                or current._seal[0] is not current.previous
                or current._seal[1] is not transition
                or current._seal[2]
                != (
                    current.count,
                    current.completed_block_count,
                    current.chain_sha256,
                )
                or current.count != ordinal + 1
                or current.completed_block_count
                != completed_blocks + int(transition.block_completed)
                or transition.resume_ordinal != ordinal
                or transition.block_ordinal != completed_blocks
                or transition.before != previous_stop
                or transition.block_end_rip != block.end_rip
                or transition.source_block_sha256 != block.source_block_sha256
                or transition.stack_effect_program_sha256
                != block.stack_effect_program_sha256
                or _SHA256_RE.fullmatch(transition.live_span_sha256) is None
                or _SHA256_RE.fullmatch(transition.ticket_sha256) is None
                or _SHA256_RE.fullmatch(current.chain_sha256) is None
                or (
                    transition.instruction_input_sha256 is not None
                    and _SHA256_RE.fullmatch(
                        transition.instruction_input_sha256
                    ) is None
                )
                or current.chain_sha256
                != _transition_chain(previous_chain, transition)
            ):
                raise TypedCollectorTraceError(
                    "typed collector transcript link is stale"
                )
            completed_blocks += int(transition.block_completed)
            rows.append(transition)
            previous_chain = current.chain_sha256
            previous_stop = transition.after
            previous_node = current
        if (
            completed_blocks != self.completed_block_count
            or previous_chain != self.transcript_sha256
            or previous_stop != self.current_stop
        ):
            raise TypedCollectorTraceError(
                "typed collector transcript head is stale"
            )
        return tuple(rows)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("TypedCollectorTraceSession cannot be serialized as authority")


def begin_typed_collector_trace(
    snapshot: CollectorSessionSnapshot,
    initial_stop: TypedCollectorStopState,
    *,
    session_binding_sha256: str,
) -> TypedCollectorTraceSession:
    """Start one non-authoritative typed trace at the ordered-root entry."""
    if type(snapshot) is not CollectorSessionSnapshot:
        raise TypeError("typed collector trace requires an exact collector snapshot")
    if (
        snapshot.schema_version != TYPED_SNAPSHOT_SCHEMA_VERSION
        or snapshot.backend != TYPED_SNAPSHOT_BACKEND
    ):
        raise TypedCollectorTraceError(
            "typed collector trace requires one exact schema-v2 snapshot"
        )
    _digest(session_binding_sha256, "session binding")
    initial_stop = _stop(initial_stop, "initial stop")
    try:
        instructions, effects, blocks, programs = (
            snapshot.typed_trace_components()
        )
        if (
            type(instructions) is not tuple
            or type(effects) is not tuple
            or type(blocks) is not tuple
            or type(programs) is not tuple
            or len(instructions) != snapshot.instruction_count
            or len(effects) != len(instructions)
            or len(blocks) != snapshot.block_count
            or len(programs) != len(blocks)
            or any(type(row) is not TypedCollectorInstruction for row in instructions)
            or any(type(row) is not CollectorStackEffect for row in effects)
            or any(type(row) is not TypedCollectorBlock for row in blocks)
        ):
            raise TypedCollectorTraceError(
                "typed collector snapshot tables are malformed"
            )
        if (
            any(
                instruction.stack_effect_index != ordinal
                or effect.runtime_address != instruction.runtime_address
                for ordinal, (instruction, effect) in enumerate(
                    zip(instructions, effects, strict=True)
                )
            )
            or any(
                (
                    program is not None
                    or block.first_stack_effect_index is not None
                    or block.stack_effect_count != 0
                    or block.stack_effect_program_sha256 is not None
                )
                if block.source_kind == "ordered_root"
                else (
                    type(program) is not tuple
                    or type(block.first_instruction_index) is not int
                    or type(block.first_stack_effect_index) is not int
                    or block.first_instruction_index
                    != block.first_stack_effect_index
                    or len(program) != block.instruction_count
                    or program
                    != effects[
                        block.first_stack_effect_index:
                        block.first_stack_effect_index + block.stack_effect_count
                    ]
                )
                for block, program in zip(blocks, programs, strict=True)
            )
        ):
            raise TypedCollectorTraceError(
                "typed collector snapshot tables changed during capture"
            )
        roots = tuple(
            block
            for block in blocks
            if block.source_kind == "ordered_root"
        )
    except CollectorSessionError as exc:
        raise TypedCollectorTraceError(
            "typed collector snapshot is stale"
        ) from exc
    if (
        len(roots) != 1
        or type(roots[0]) is not TypedCollectorBlock
        or initial_stop.tid != snapshot.snapshot_pid
        or initial_stop.rip != roots[0].start_rip
    ):
        raise TypedCollectorTraceError(
            "typed collector initial stop differs from snapshot root"
        )
    return TypedCollectorTraceSession(
        _SESSION_TOKEN,
        snapshot=snapshot,
        initial_stop=initial_stop,
        session_binding_sha256=session_binding_sha256,
        instructions=instructions,
        effects=effects,
        blocks=blocks,
        programs=programs,
    )
