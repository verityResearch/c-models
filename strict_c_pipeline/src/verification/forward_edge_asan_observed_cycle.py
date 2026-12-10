"""Authenticate one exact locally observed loader cycle.

Unlike a counted-loop permit, this certificate predicts no graph result and
authorizes no unchecked continuation.  It only proves that the four pinned
loader blocks may be observed by the stopped C owner while every intermediate
stop remains credential-, topology-, register-, SSP-, and watchpoint-checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re

from .forward_edge_asan_interceptor_write_block import AsanInterceptorWriteBlock
from .forward_edge_asan_interceptor_write_protocol import (
    PRE_INSTRUCTION_REGISTER_NAMES,
    WritePreInstructionRegisters,
)


SCHEMA_VERSION = 1
BACKEND = "asan-observed-loader-cycle-disjoint-certificate-x86_64-v1"
_DOMAIN = b"c-models/asan-observed-loader-cycle-disjoint-certificate/v1\0"
_TOKEN = object()
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1
_SLOT_BYTES = 8
LOADER_ELF_SHA256 = (
    "1cd555ac46b7887edeaf3c42aac5408c8135e52f6b37870da2cf82d5fe14e829"
)
LOADER_CYCLE_OFFSETS = (0xA651, 0xA590, 0xA5C2, 0xA639, 0xA651)
LOADER_CYCLE_ENTRY = LOADER_CYCLE_OFFSETS[0]
LOADER_CYCLE_BLOCK_END = 0xA65E
LOADER_CYCLE_LOCAL_STEPS = 4
_ENTRY_ROWS = (
    (
        b"\xf6\x05\x48\xd4\x02\x00\x08",
        "test",
        "BYTE PTR [rip+0x2d448],0x8        "
        "# 37aa0 <_rtld_global_ro@@GLIBC_PRIVATE>",
    ),
    (b"\x0f\x84\x32\xff\xff\xff", "je", None),
)
_ENTRY_OFFSETS = (0, 7)


class AsanObservedCycleError(RuntimeError):
    """Stopped state cannot authorize local observation of one exact cycle."""


def _exact_loaded_generation(value: object, module_leaf: str, name: str) -> bool:
    """Accept exact class generations across deliberate package eviction."""

    cls = type(value)
    return bool(
        cls.__name__ == name
        and cls.__qualname__ == name
        and cls.__module__.endswith(module_leaf)
    )


def _canonical(payload: object) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _register(registers: WritePreInstructionRegisters, name: str) -> int:
    return registers.values[PRE_INSTRUCTION_REGISTER_NAMES.index(name)]


def _protected_spans(plan: object) -> tuple[tuple[int, int], ...]:
    try:
        state = plan.canonical_bytes()
        digest = plan.plan_sha256
        registrations = plan.registrations
        spans = tuple(sorted(
            (row.runtime_slot_address, row.runtime_slot_address + _SLOT_BYTES)
            for row in registrations
        ))
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise AsanObservedCycleError("observed-cycle monitor plan is stale") from exc
    if (
        type(state) is not bytes or not state
        or type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None
        or type(registrations) is not tuple or len(registrations) != 11
        or len(spans) != 11
        or any(not 0 < start < end <= 1 << 64 for start, end in spans)
        or any(left[1] > right[0] for left, right in zip(spans, spans[1:]))
    ):
        raise AsanObservedCycleError("observed-cycle monitor plan differs")
    return spans


def asan_observed_cycle_candidate_rejection(block: object) -> str | None:
    """Return stable reason code when exact loader entry cannot qualify."""

    if not _exact_loaded_generation(
        block, ".forward_edge_asan_interceptor_write_block",
        "AsanInterceptorWriteBlock",
    ):
        return "block_type"
    try:
        rows = block.classifications
        start = block.runtime_start
        checks = (
            (type(rows) is tuple, "classification_type"),
            (len(rows) == len(_ENTRY_ROWS), "classification_count"),
            (block.object_index == 1, "object_index"),
            (block.load_bias > 0, "load_bias"),
            (block.virtual_start == LOADER_CYCLE_ENTRY, "virtual_start"),
            (block.virtual_end == LOADER_CYCLE_BLOCK_END, "virtual_end"),
            (
                start == block.load_bias + LOADER_CYCLE_ENTRY,
                "runtime_start",
            ),
            (
                block.runtime_end == block.load_bias + LOADER_CYCLE_BLOCK_END,
                "runtime_end",
            ),
            (
                block._source_result.request.elf_sha256 == LOADER_ELF_SHA256,
                "loader_digest",
            ),
            (
                tuple(row.raw_bytes for row in rows)
                == tuple(raw for raw, _mnemonic, _operands in _ENTRY_ROWS),
                "entry_bytes",
            ),
            (
                tuple(row.address for row in rows)
                == tuple(start + offset for offset in _ENTRY_OFFSETS),
                "entry_addresses",
            ),
        )
        return next((reason for passed, reason in checks if not passed), None)
    except (AttributeError, TypeError, ValueError):
        return "block_shape"


def is_asan_observed_cycle_candidate(block: object) -> bool:
    """Cheap exact-entry filter; never grants a local-observation permit."""

    return asan_observed_cycle_candidate_rejection(block) is None


def asan_observed_cycle_entry_rejection(block: object) -> str | None:
    """Return stable reason code for exact entry semantic drift."""

    try:
        block.canonical_bytes()
        rows = block.classifications
        decoded = block._source_result.manifest.decoded_spans[0].instructions
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
        return "canonical_state"
    candidate_rejection = asan_observed_cycle_candidate_rejection(block)
    if candidate_rejection is not None:
        return f"candidate_{candidate_rejection}"
    if len(decoded) != len(_ENTRY_ROWS):
        return "decoded_count"
    for index, (row, (raw, mnemonic, operands)) in enumerate(
        zip(rows, _ENTRY_ROWS, strict=True)
    ):
        if row.raw_bytes != raw:
            return f"row_{index}_bytes"
        if row.mnemonic != mnemonic:
            return f"row_{index}_mnemonic"
        if operands is not None and row.operands != operands:
            return f"row_{index}_operands"
    if decoded[-1].terminator != "conditional":
        return "terminator"
    if decoded[-1].direct_target_rip != LOADER_CYCLE_OFFSETS[1]:
        return "direct_target"
    if decoded[-1].fallthrough_rip != LOADER_CYCLE_BLOCK_END:
        return "fallthrough"
    return None


def asan_observed_cycle_certificate_rejection(
    block: object,
    registers: object,
    monitor_plan: object,
) -> str | None:
    """Return bounded reason code when exact entry state cannot certify."""

    candidate_rejection = asan_observed_cycle_candidate_rejection(block)
    if candidate_rejection is not None:
        return f"candidate_{candidate_rejection}"
    entry_rejection = asan_observed_cycle_entry_rejection(block)
    if entry_rejection is not None:
        return f"entry_{entry_rejection}"
    if not _exact_loaded_generation(
        registers, ".forward_edge_asan_interceptor_write_protocol",
        "WritePreInstructionRegisters",
    ):
        return "register_type"
    try:
        registers.__post_init__()
    except (AttributeError, TypeError, ValueError):
        return "register_state"
    try:
        spans = _protected_spans(monitor_plan)
    except AsanObservedCycleError:
        return "monitor_plan"
    try:
        rbp = _register(registers, "rbp")
        rsp = _register(registers, "rsp")
        rip = _register(registers, "rip")
        load_bias = block.load_bias
    except (AttributeError, IndexError, TypeError, ValueError):
        return "register_shape"
    if rbp < 0x3C:
        return "stack_underflow"
    stack_start = rbp - 0x3C
    stack_end = rbp - 0x30
    if not 0 < rsp <= stack_start < stack_end <= _UINT64_MAX:
        return "stack_order"
    if rbp - rsp > 0x10000:
        return "stack_distance"
    if any(
        stack_start < slot_end and slot_start < stack_end
        for slot_start, slot_end in spans
    ):
        return "slot_overlap"
    if rip != load_bias + LOADER_CYCLE_ENTRY:
        return "stopped_rip"
    return None


def _validate_entry_block(block: AsanInterceptorWriteBlock) -> None:
    rejection = asan_observed_cycle_entry_rejection(block)
    if rejection == "canonical_state":
        raise AsanObservedCycleError("observed-cycle entry block is stale")
    if rejection is not None:
        raise AsanObservedCycleError(
            "observed-cycle entry bytes or control flow differ"
        )


@dataclass(frozen=True, slots=True, init=False)
class AsanObservedCycleDisjointCertificate:
    """Bound one-cycle local observer plus exact disjoint stack writes."""

    monitor_plan_sha256: str
    block_sha256: str
    pre_instruction_register_values: tuple[int, ...]
    protected_spans: tuple[tuple[int, int], ...]
    runtime_cycle_rips: tuple[int, ...]
    stack_write_start: int
    stack_write_end: int
    local_step_count: int
    schema_version: int
    backend: str
    certificate_sha256: str
    _block: AsanInterceptorWriteBlock = field(repr=False, compare=False)
    _registers: WritePreInstructionRegisters = field(repr=False, compare=False)
    _monitor_plan: object = field(repr=False, compare=False)

    def __init__(
        self, token: object, *, block: AsanInterceptorWriteBlock,
        registers: WritePreInstructionRegisters, monitor_plan: object,
        spans: tuple[tuple[int, int], ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("observed-cycle certificate is builder-minted")
        rbp = _register(registers, "rbp")
        values = {
            "monitor_plan_sha256": monitor_plan.plan_sha256,
            "block_sha256": block.block_sha256,
            "pre_instruction_register_values": registers.values,
            "protected_spans": spans,
            "runtime_cycle_rips": tuple(
                block.load_bias + offset for offset in LOADER_CYCLE_OFFSETS
            ),
            "stack_write_start": rbp - 0x3C,
            "stack_write_end": rbp - 0x30,
            "local_step_count": LOADER_CYCLE_LOCAL_STEPS,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "_block": block,
            "_registers": registers,
            "_monitor_plan": monitor_plan,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "certificate_sha256", hashlib.sha256(
            _DOMAIN + _canonical(self._payload())
        ).hexdigest())
        self.__post_init__()

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "block_sha256": self.block_sha256,
            "local_step_count": self.local_step_count,
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "pre_instruction_register_values": list(
                self.pre_instruction_register_values
            ),
            "protected_spans": [list(row) for row in self.protected_spans],
            "runtime_cycle_rips": list(self.runtime_cycle_rips),
            "schema_version": self.schema_version,
            "stack_write_end": self.stack_write_end,
            "stack_write_start": self.stack_write_start,
        }

    def __post_init__(self) -> None:
        _validate_entry_block(self._block)
        self._registers.__post_init__()
        expected_spans = _protected_spans(self._monitor_plan)
        rbp = _register(self._registers, "rbp")
        rsp = _register(self._registers, "rsp")
        expected_start = rbp - 0x3C if rbp >= 0x3C else 0
        expected_end = rbp - 0x30 if rbp >= 0x30 else 0
        expected_rips = tuple(
            self._block.load_bias + offset for offset in LOADER_CYCLE_OFFSETS
        )
        if (
            self.schema_version != SCHEMA_VERSION or self.backend != BACKEND
            or self.monitor_plan_sha256 != self._monitor_plan.plan_sha256
            or self.block_sha256 != self._block.block_sha256
            or self.pre_instruction_register_values != self._registers.values
            or self.protected_spans != expected_spans
            or self.runtime_cycle_rips != expected_rips
            or self.local_step_count != LOADER_CYCLE_LOCAL_STEPS
            or not 0 < rsp <= expected_start < expected_end <= _UINT64_MAX
            or rbp - rsp > 0x10000
            or self.stack_write_start != expected_start
            or self.stack_write_end != expected_end
            or any(
                expected_start < slot_end and slot_start < expected_end
                for slot_start, slot_end in expected_spans
            )
            or _register(self._registers, "rip") != expected_rips[0]
            or not _DIGEST_RE.fullmatch(self.certificate_sha256)
            or self.certificate_sha256 != hashlib.sha256(
                _DOMAIN + _canonical(self._payload())
            ).hexdigest()
        ):
            raise ValueError("observed-cycle certificate is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "certificate_sha256": self.certificate_sha256}

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())


def bind_asan_observed_cycle_disjoint_certificate(
    block: AsanInterceptorWriteBlock,
    registers: WritePreInstructionRegisters,
    monitor_plan: object,
) -> AsanObservedCycleDisjointCertificate:
    """Bind exact cycle identity and stack-write disjointness or fail closed."""

    if (
        not _exact_loaded_generation(
            block, ".forward_edge_asan_interceptor_write_block",
            "AsanInterceptorWriteBlock",
        )
        or not _exact_loaded_generation(
            registers, ".forward_edge_asan_interceptor_write_protocol",
            "WritePreInstructionRegisters",
        )
    ):
        raise AsanObservedCycleError("observed-cycle inputs differ")
    try:
        _validate_entry_block(block)
        registers.__post_init__()
        spans = _protected_spans(monitor_plan)
        return AsanObservedCycleDisjointCertificate(
            _TOKEN, block=block, registers=registers,
            monitor_plan=monitor_plan, spans=spans,
        )
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise AsanObservedCycleError(
            "observed-cycle state is not exactly bounded"
        ) from exc
