"""Digest-chained STOP-to-resume contract for selective write tracing.

This pure protocol layer requires a stopped tracee to remain stopped while one
exact block is decoded and classified. Only a response bound to the request,
current RIP, and any exact all-slot-disjoint write certificate can mint the
next resume permit. Pipe I/O, ptrace, and live gap-free evidence remain
renderer responsibilities.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import TYPE_CHECKING

from .forward_edge_asan_interceptor_write_block import (
    AsanInterceptorWriteBlock,
    WriteBlockClassificationError,
)
from .forward_edge_x86_write_footprint import (
    ExactX86WriteFootprint,
    X86WriteFootprintError,
    bind_current_block_write_footprint,
    bind_exact_x86_block_write_footprints,
    bind_exact_x86_write_footprint,
)

if TYPE_CHECKING:
    from .forward_edge_asan_counted_loop import (
        AsanCountedLoopDisjointCertificate,
    )
    from .forward_edge_asan_observed_cycle import (
        AsanObservedCycleDisjointCertificate,
    )


SCHEMA_VERSION = 4
BACKEND = "asan-interceptor-write-trace-protocol-v4"
MAX_FRAME_BYTES = 4_096
SINGLEBLOCK = "single_block"
SINGLESTEP = "single_step"
COUNTED_LOOP = "counted_loop"
OBSERVED_CYCLE = "observed_cycle"
GENESIS_SHA256 = hashlib.sha256(
    b"c-models/asan-interceptor/write-trace-protocol/genesis/v4\0"
).hexdigest()
_DOMAIN_REQUEST = b"c-models/asan-interceptor/write-request/v4\0"
_DOMAIN_RESPONSE = b"c-models/asan-interceptor/write-response/v4\0"
_DOMAIN_PERMIT = b"c-models/asan-interceptor/write-resume-permit/v4\0"
_DOMAIN_DISJOINT_CERTIFICATE = (
    b"c-models/asan-interceptor/write-block-disjoint-certificate/v1\0"
)
TRANSCRIPT_SCHEMA_VERSION = 6
TRANSCRIPT_BACKEND = "asan-interceptor-write-trace-transcript-v6"
_DOMAIN_TRANSCRIPT_V6 = (
    b"c-models/asan-interceptor/write-trace-transcript/v6\0"
)
_TRANSCRIPT_TOKEN = object()
_DISJOINT_CERTIFICATE_TOKEN = object()
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_NONCE_RE = re.compile(r"[0-9a-f]{32}\Z")
_UINT64_MAX = (1 << 64) - 1
_BLOCKSTEP_SAFE_STACK_WRITES = frozenset({
    "call", "callq", "push", "pushf", "pushfq",
})
_MONITORED_SLOT_BYTES = 8
PRE_INSTRUCTION_REGISTER_NAMES = (
    "r15", "r14", "r13", "r12", "rbp", "rbx", "r11", "r10",
    "r9", "r8", "rax", "rcx", "rdx", "rsi", "rdi", "orig_rax",
    "rip", "cs", "eflags", "rsp", "ss", "fs_base", "gs_base",
    "ds", "es", "fs", "gs",
)


class WriteTraceProtocolError(RuntimeError):
    """A selective write-trace protocol transition is invalid."""


@dataclass(frozen=True, slots=True)
class WritePreInstructionRegisters:
    """Exact Linux x86_64 PTRACE_GETREGS snapshot at one held stop."""

    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.values) is not tuple
            or len(self.values) != len(PRE_INSTRUCTION_REGISTER_NAMES)
            or any(type(value) is not int or not 0 <= value <= _UINT64_MAX
                   for value in self.values)
            or self.values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")] == 0
        ):
            raise ValueError("write pre-instruction registers are malformed")

    @property
    def rip(self) -> int:
        self.__post_init__()
        return self.values[PRE_INSTRUCTION_REGISTER_NAMES.index("rip")]

    def canonical_payload(self) -> dict[str, int]:
        self.__post_init__()
        return dict(zip(PRE_INSTRUCTION_REGISTER_NAMES, self.values, strict=True))


@dataclass(frozen=True, slots=True, init=False)
class WriteBlockDisjointCertificate:
    """Exact whole-block writes proven disjoint from every monitored slot."""

    monitor_plan_sha256: str
    block_sha256: str
    pre_instruction_register_values: tuple[int, ...]
    protected_spans: tuple[tuple[int, int], ...]
    footprints: tuple[ExactX86WriteFootprint, ...]
    certificate_sha256: str
    _block: AsanInterceptorWriteBlock = field(repr=False, compare=False)
    _registers: WritePreInstructionRegisters = field(repr=False, compare=False)
    _monitor_plan: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        block: AsanInterceptorWriteBlock,
        registers: WritePreInstructionRegisters,
        monitor_plan: object,
        monitor_plan_sha256: str,
        protected_spans: tuple[tuple[int, int], ...],
        footprints: tuple[ExactX86WriteFootprint, ...],
        certificate_sha256: str,
    ) -> None:
        if token is not _DISJOINT_CERTIFICATE_TOKEN:
            raise TypeError("write-block disjoint certificate is builder-minted")
        for name, value in {
            "monitor_plan_sha256": monitor_plan_sha256,
            "block_sha256": block.block_sha256,
            "pre_instruction_register_values": registers.values,
            "protected_spans": protected_spans,
            "footprints": footprints,
            "certificate_sha256": certificate_sha256,
            "_block": block,
            "_registers": registers,
            "_monitor_plan": monitor_plan,
        }.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    def _payload(self) -> dict[str, object]:
        return {
            "block_sha256": self.block_sha256,
            "footprints": [row.canonical_payload() for row in self.footprints],
            "monitor_plan_sha256": self.monitor_plan_sha256,
            "pre_instruction_register_values": list(
                self.pre_instruction_register_values
            ),
            "protected_spans": [list(row) for row in self.protected_spans],
        }

    def __post_init__(self) -> None:
        try:
            self._block.canonical_bytes()
            self._registers.__post_init__()
            self._monitor_plan.canonical_bytes()
            expected_spans = tuple(sorted(
                (
                    row.runtime_slot_address,
                    row.runtime_slot_address + _MONITORED_SLOT_BYTES,
                )
                for row in self._monitor_plan.registrations
            ))
            expected_footprints = bind_exact_x86_block_write_footprints(
                self._block,
                self._registers.canonical_payload(),
            )
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "write-block disjoint certificate source is stale"
            ) from exc
        if (
            type(self._block) is not AsanInterceptorWriteBlock
            or type(self._registers) is not WritePreInstructionRegisters
            or self.monitor_plan_sha256
            != getattr(self._monitor_plan, "plan_sha256", None)
            or self.block_sha256 != self._block.block_sha256
            or self.pre_instruction_register_values != self._registers.values
            or self.protected_spans != expected_spans
            or self.footprints != expected_footprints
            or not _valid_digest(self.monitor_plan_sha256)
            or not _valid_digest(self.block_sha256)
            or type(self.pre_instruction_register_values) is not tuple
            or len(self.pre_instruction_register_values)
            != len(PRE_INSTRUCTION_REGISTER_NAMES)
            or any(
                type(value) is not int or not 0 <= value <= _UINT64_MAX
                for value in self.pre_instruction_register_values
            )
            or type(self.protected_spans) is not tuple
            or len(self.protected_spans) != 11
            or tuple(sorted(self.protected_spans)) != self.protected_spans
            or any(
                type(row) is not tuple
                or len(row) != 2
                or type(row[0]) is not int
                or type(row[1]) is not int
                or not 0 < row[0] < row[1] <= 1 << 64
                or row[1] - row[0] != _MONITORED_SLOT_BYTES
                for row in self.protected_spans
            )
            or any(
                left[1] > right[0]
                for left, right in zip(
                    self.protected_spans,
                    self.protected_spans[1:],
                )
            )
            or type(self.footprints) is not tuple
            or not self.footprints
            or any(
                type(row) is not ExactX86WriteFootprint
                for row in self.footprints
            )
            or any(
                footprint.write_start < span_end
                and span_start < footprint.write_end
                for footprint in self.footprints
                for span_start, span_end in self.protected_spans
            )
            or not _valid_digest(self.certificate_sha256)
            or self.certificate_sha256
            != _digest(_DOMAIN_DISJOINT_CERTIFICATE, self._payload())
        ):
            raise ValueError("write-block disjoint certificate is malformed")
        for footprint in self.footprints:
            footprint.__post_init__()

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "certificate_sha256": self.certificate_sha256}


def bind_write_block_disjoint_certificate(
    block: AsanInterceptorWriteBlock,
    registers: WritePreInstructionRegisters,
    monitor_plan: object,
) -> WriteBlockDisjointCertificate:
    """Bind all block writes and reject any overlap with eleven exact slots."""

    try:
        block.canonical_bytes()
        registers.__post_init__()
        plan_state = monitor_plan.canonical_bytes()
        plan_sha256 = monitor_plan.plan_sha256
        registrations = monitor_plan.registrations
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise WriteTraceProtocolError(
            "write-block disjoint certificate inputs are stale"
        ) from exc
    if (
        type(plan_state) is not bytes
        or not _valid_digest(plan_sha256)
        or type(registrations) is not tuple
        or len(registrations) != 11
    ):
        raise WriteTraceProtocolError(
            "write-block disjoint certificate monitor differs"
        )
    try:
        spans = tuple(sorted(
            (
                row.runtime_slot_address,
                row.runtime_slot_address + _MONITORED_SLOT_BYTES,
            )
            for row in registrations
        ))
        footprints = bind_exact_x86_block_write_footprints(
            block,
            registers.canonical_payload(),
        )
    except (AttributeError, TypeError, ValueError, X86WriteFootprintError) as exc:
        raise WriteTraceProtocolError(
            "write-block disjoint certificate cannot bind every write"
        ) from exc
    payload = {
        "block_sha256": block.block_sha256,
        "footprints": [row.canonical_payload() for row in footprints],
        "monitor_plan_sha256": plan_sha256,
        "pre_instruction_register_values": list(registers.values),
        "protected_spans": [list(row) for row in spans],
    }
    try:
        return WriteBlockDisjointCertificate(
            _DISJOINT_CERTIFICATE_TOKEN,
            block,
            registers,
            monitor_plan,
            plan_sha256,
            spans,
            footprints,
            _digest(_DOMAIN_DISJOINT_CERTIFICATE, payload),
        )
    except ValueError as exc:
        raise WriteTraceProtocolError(
            "write-block writes are not disjoint from every monitored slot"
        ) from exc


@dataclass(frozen=True, slots=True, init=False)
class WriteTraceTranscriptEvidence:
    """Completed linear STOP/resume transcript; not write-history authority."""

    session_nonce: str
    tracee_pid: int
    transitions: tuple[
        tuple[WriteBlockRequest, WriteBlockResponse, WriteResumePermit,
              WritePreInstructionRegisters, AsanInterceptorWriteBlock,
              ExactX86WriteFootprint | WriteBlockDisjointCertificate | None], ...
    ]
    terminal_stopped_rip: int
    resume_count: int
    final_transition_sha256: str
    source_monitor_plan_sha256: str | None
    transcript_sha256: str
    runtime_protocol_observed: bool
    terminal_stop_observed: bool
    gap_free_resume_ledger_bound: bool
    classified_blocks_bound: bool
    pre_instruction_registers_bound: bool
    decoded_write_footprints_bound: bool
    whole_interval_bound: bool
    complete_write_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _monitor_plan: object | None
    _monitor_plan_state: bytes | None

    def __init__(
        self,
        token: object,
        *,
        session_nonce: str,
        tracee_pid: int,
        transitions: tuple[
            tuple[WriteBlockRequest, WriteBlockResponse, WriteResumePermit,
                  WritePreInstructionRegisters, AsanInterceptorWriteBlock,
                  ExactX86WriteFootprint | WriteBlockDisjointCertificate |
                  AsanCountedLoopDisjointCertificate |
                  AsanObservedCycleDisjointCertificate | None], ...
        ],
        terminal_stopped_rip: int,
        monitor_plan: object | None,
        monitor_plan_state: bytes | None,
        whole_interval_bound: bool,
    ) -> None:
        if token is not _TRANSCRIPT_TOKEN:
            raise TypeError("write-trace transcript is session-minted")
        final_transition = (
            GENESIS_SHA256
            if not transitions
            else transitions[-1][2].transition_sha256
        )
        values: dict[str, object] = {
            "session_nonce": session_nonce,
            "tracee_pid": tracee_pid,
            "transitions": transitions,
            "terminal_stopped_rip": terminal_stopped_rip,
            "resume_count": len(transitions),
            "final_transition_sha256": final_transition,
            "source_monitor_plan_sha256": (
                None
                if monitor_plan is None
                else getattr(monitor_plan, "plan_sha256", None)
            ),
            "transcript_sha256": "",
            "runtime_protocol_observed": True,
            "terminal_stop_observed": True,
            "gap_free_resume_ledger_bound": True,
            "classified_blocks_bound": True,
            "pre_instruction_registers_bound": True,
            "decoded_write_footprints_bound": True,
            "whole_interval_bound": whole_interval_bound,
            "complete_write_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_monitor_plan": monitor_plan,
            "_monitor_plan_state": monitor_plan_state,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "transcript_sha256",
            _digest(_DOMAIN_TRANSCRIPT_V6, self._payload(include_digest=False)),
        )
        self.__post_init__()

    def _payload(self, *, include_digest: bool) -> dict[str, object]:
        from .forward_edge_asan_counted_loop import (
            AsanCountedLoopDisjointCertificate,
        )
        from .forward_edge_asan_observed_cycle import (
            AsanObservedCycleDisjointCertificate,
        )

        blocks: dict[str, AsanInterceptorWriteBlock] = {}
        for _request, _response, _permit, _registers, block, _footprint in self.transitions:
            blocks.setdefault(block.block_sha256, block)
        payload: dict[str, object] = {
            "backend": TRANSCRIPT_BACKEND,
            "classified_blocks": [
                json.loads(block.canonical_bytes())
                for block in blocks.values()
            ],
            "final_transition_sha256": self.final_transition_sha256,
            "flags": {
                "complete_write_history_bound":
                    self.complete_write_history_bound,
                "classified_blocks_bound": self.classified_blocks_bound,
                "decoded_write_footprints_bound":
                    self.decoded_write_footprints_bound,
                "gap_free_resume_ledger_bound":
                    self.gap_free_resume_ledger_bound,
                "non_authoritative": self.non_authoritative,
                "pre_instruction_registers_bound":
                    self.pre_instruction_registers_bound,
                "rollout_authority": self.rollout_authority,
                "runtime_protocol_observed": self.runtime_protocol_observed,
                "terminal_stop_observed": self.terminal_stop_observed,
                "test_evolution_authority": self.test_evolution_authority,
                "verifier_authority": self.verifier_authority,
                "whole_interval_bound": self.whole_interval_bound,
            },
            "resume_count": self.resume_count,
            "pre_instruction_register_names": list(
                PRE_INSTRUCTION_REGISTER_NAMES
            ),
            "schema_version": TRANSCRIPT_SCHEMA_VERSION,
            "session_nonce": self.session_nonce,
            "source_monitor_plan_sha256": self.source_monitor_plan_sha256,
            "terminal_stopped_rip": self.terminal_stopped_rip,
            "tracee_pid": self.tracee_pid,
            "transitions": [
                {
                    "permit": permit.canonical_payload(),
                    "pre_instruction_register_values": list(registers.values),
                    "request": request.canonical_payload(),
                    "response": response.canonical_payload(),
                    "write_block_sha256": block.block_sha256,
                    "write_footprint": (
                        None
                        if type(footprint) is not ExactX86WriteFootprint
                        else footprint.canonical_payload()
                    ),
                    "write_block_disjoint_certificate": (
                        None
                        if type(footprint) is not WriteBlockDisjointCertificate
                        else footprint.canonical_payload()
                    ),
                    "counted_loop_disjoint_certificate": (
                        footprint.canonical_payload()
                        if type(footprint)
                        is AsanCountedLoopDisjointCertificate
                        else None
                    ),
                    "observed_cycle_disjoint_certificate": (
                        footprint.canonical_payload()
                        if type(footprint)
                        is AsanObservedCycleDisjointCertificate
                        else None
                    ),
                }
                for request, response, permit, registers, block, footprint
                in self.transitions
            ],
        }
        if include_digest:
            payload["transcript_sha256"] = self.transcript_sha256
        return payload

    def __post_init__(self) -> None:
        self._validate_payload(self._payload(include_digest=False))

    def _validate_payload(self, unsigned_payload: dict[str, object]) -> None:
        """Validate structure and lineage against one prebuilt payload."""

        previous = GENESIS_SHA256
        validated_block_ids: set[int] = set()
        from .forward_edge_asan_counted_loop import (
            AsanCountedLoopDisjointCertificate,
            bind_asan_counted_loop_disjoint_certificate,
        )
        from .forward_edge_asan_observed_cycle import (
            AsanObservedCycleDisjointCertificate,
            bind_asan_observed_cycle_disjoint_certificate,
        )
        if (
            type(self.session_nonce) is not str
            or _NONCE_RE.fullmatch(self.session_nonce) is None
            or type(self.tracee_pid) is not int
            or self.tracee_pid <= 0
            or type(self.transitions) is not tuple
            or not self.transitions
            or type(self.terminal_stopped_rip) is not int
            or not 0 < self.terminal_stopped_rip <= _UINT64_MAX
            or self.resume_count != len(self.transitions)
            or type(self.whole_interval_bound) is not bool
            or (
                (self._monitor_plan is None)
                is not (self._monitor_plan_state is None)
            )
            or (
                self._monitor_plan is None
                and (
                    self.source_monitor_plan_sha256 is not None
                    or self.whole_interval_bound is not False
                )
            )
            or (
                self._monitor_plan is not None
                and (
                    type(self._monitor_plan_state) is not bytes
                    or not self._monitor_plan_state
                    or getattr(self._monitor_plan, "_state", None)
                    is not self._monitor_plan_state
                    or self.source_monitor_plan_sha256
                    != getattr(self._monitor_plan, "plan_sha256", None)
                    or not _valid_digest(self.source_monitor_plan_sha256)
                    or self.whole_interval_bound is not True
                )
            )
            or any(
                type(value) is not bool
                for value in (
                    self.runtime_protocol_observed,
                    self.terminal_stop_observed,
                    self.gap_free_resume_ledger_bound,
                    self.classified_blocks_bound,
                    self.pre_instruction_registers_bound,
                    self.decoded_write_footprints_bound,
                    self.complete_write_history_bound,
                    self.verifier_authority,
                    self.rollout_authority,
                    self.test_evolution_authority,
                    self.non_authoritative,
                )
            )
            or (
                self.runtime_protocol_observed,
                self.terminal_stop_observed,
                self.gap_free_resume_ledger_bound,
                self.classified_blocks_bound,
                self.pre_instruction_registers_bound,
                self.decoded_write_footprints_bound,
                self.complete_write_history_bound,
                self.verifier_authority,
                self.rollout_authority,
                self.test_evolution_authority,
                self.non_authoritative,
            ) != (
                True, True, True, True, True, True, False,
                False, False, False, True,
            )
        ):
            raise ValueError("write-trace transcript is malformed")
        for index, row in enumerate(self.transitions, 1):
            if (
                type(row) is not tuple
                or len(row) != 6
                or type(row[0]) is not WriteBlockRequest
                or type(row[1]) is not WriteBlockResponse
                or type(row[2]) is not WriteResumePermit
                or type(row[3]) is not WritePreInstructionRegisters
                or type(row[4]) is not AsanInterceptorWriteBlock
                or (
                    row[5] is not None
                    and type(row[5]) not in {
                        ExactX86WriteFootprint,
                        WriteBlockDisjointCertificate,
                        AsanCountedLoopDisjointCertificate,
                        AsanObservedCycleDisjointCertificate,
                    }
                )
            ):
                raise ValueError("write-trace transcript row is malformed")
            request, response, permit, registers, block, footprint = row
            request.__post_init__()
            response.__post_init__()
            permit.__post_init__()
            registers.__post_init__()
            if id(block) not in validated_block_ids:
                block.canonical_bytes()
                validated_block_ids.add(id(block))
            current = block.classifications[0]
            if type(footprint) is ExactX86WriteFootprint:
                footprint.__post_init__()
            elif type(footprint) is WriteBlockDisjointCertificate:
                footprint.__post_init__()
                if self._monitor_plan is None:
                    raise ValueError(
                        "write-trace disjoint certificate lacks monitor plan"
                    )
                expected_certificate = bind_write_block_disjoint_certificate(
                    block, registers, self._monitor_plan,
                )
                if expected_certificate != footprint:
                    raise ValueError(
                        "write-trace disjoint certificate differs"
                    )
            elif type(footprint) is AsanCountedLoopDisjointCertificate:
                try:
                    footprint.__post_init__()
                    if self._monitor_plan is None:
                        raise ValueError(
                            "counted-loop certificate lacks monitor plan"
                        )
                    expected_counted = bind_asan_counted_loop_disjoint_certificate(
                        block, registers, self._monitor_plan,
                        entry_memory=footprint.retained_entry_memory(),
                    )
                    if expected_counted != footprint:
                        raise ValueError("counted-loop certificate differs")
                except RuntimeError as exc:
                    raise ValueError(
                        "counted-loop certificate is malformed"
                    ) from exc
            elif type(footprint) is AsanObservedCycleDisjointCertificate:
                try:
                    footprint.__post_init__()
                    if self._monitor_plan is None:
                        raise ValueError(
                            "observed-cycle certificate lacks monitor plan"
                        )
                    expected_cycle = (
                        bind_asan_observed_cycle_disjoint_certificate(
                            block, registers, self._monitor_plan,
                        )
                    )
                    if expected_cycle != footprint:
                        raise ValueError("observed-cycle certificate differs")
                except RuntimeError as exc:
                    raise ValueError(
                        "observed-cycle certificate is malformed"
                    ) from exc
            if (
                request.sequence != index
                or request.session_nonce != self.session_nonce
                or request.tracee_pid != self.tracee_pid
                or request.previous_transition_sha256 != previous
                or response.request_sha256 != request.request_sha256
                or response.runtime_start != request.stopped_rip
                or registers.rip != request.stopped_rip
                or block.object_index != request.object_index
                or block.load_bias != request.load_bias
                or block.virtual_start != request.virtual_start
                or block.virtual_end != request.virtual_end
                or block.decoder_request_sha256 != request.decoder_request_sha256
                or block.block_sha256 != response.block_sha256
                or current.address != request.stopped_rip
                or (
                    type(footprint) is ExactX86WriteFootprint
                    and not current.requires_single_step
                )
                or (
                    footprint is None
                    and current.requires_single_step
                )
                or (
                    type(footprint) is ExactX86WriteFootprint
                    and (
                        footprint._source_row is not current
                        or footprint.registers
                        != tuple(sorted(registers.canonical_payload().items()))
                    )
                )
                or (
                    type(footprint) is WriteBlockDisjointCertificate
                    and (
                        response.resume_mode != SINGLEBLOCK
                        or response.disjoint_certificate_sha256
                        != footprint.certificate_sha256
                    )
                )
                or (
                    type(footprint) is AsanCountedLoopDisjointCertificate
                    and (
                        response.resume_mode != COUNTED_LOOP
                        or response.counted_loop_certificate_sha256
                        != footprint.certificate_sha256
                    )
                )
                or (
                    type(footprint) is AsanObservedCycleDisjointCertificate
                    and (
                        response.resume_mode != OBSERVED_CYCLE
                        or response.observed_cycle_certificate_sha256
                        != footprint.certificate_sha256
                    )
                )
                or (
                    type(footprint) is not WriteBlockDisjointCertificate
                    and response.disjoint_certificate_sha256 is not None
                )
                or (
                    type(footprint) is not AsanCountedLoopDisjointCertificate
                    and response.counted_loop_certificate_sha256 is not None
                )
                or (
                    type(footprint) is not AsanObservedCycleDisjointCertificate
                    and response.observed_cycle_certificate_sha256 is not None
                )
                or permit.sequence != request.sequence
                or permit.session_nonce != self.session_nonce
                or permit.tracee_pid != self.tracee_pid
                or permit.stopped_rip != request.stopped_rip
                or permit.request_sha256 != request.request_sha256
                or permit.response_sha256 != response.response_sha256
                or permit.resume_mode != response.resume_mode
                or permit.previous_transition_sha256 != previous
            ):
                raise ValueError("write-trace transcript chain differs")
            previous = permit.transition_sha256
        if (
            self.final_transition_sha256 != previous
            or not _valid_digest(self.transcript_sha256)
            or self.transcript_sha256
            != _digest(_DOMAIN_TRANSCRIPT_V6, unsigned_payload)
        ):
            raise ValueError("write-trace transcript digest differs")

    def canonical_payload(self) -> dict[str, object]:
        payload = self._payload(include_digest=False)
        self._validate_payload(payload)
        payload["transcript_sha256"] = self.transcript_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())


def _canonical(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def _digest(domain: bytes, payload: object) -> str:
    return hashlib.sha256(domain + _canonical(payload)).hexdigest()


def _valid_digest(value: object) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _response_requires_single_step(block: AsanInterceptorWriteBlock) -> bool:
    """Step explicit/unknown writes; block-step bounded stack-only effects."""

    classifications = block.classifications
    return any(
        row.requires_single_step
        and not (
            row.reason == "implicit_memory_write"
            and row.mnemonic in _BLOCKSTEP_SAFE_STACK_WRITES
            and (
                row.mnemonic not in {"call", "callq"}
                or index == len(classifications) - 1
            )
        )
        for index, row in enumerate(classifications)
    )


def _bind_prevalidated_current_write_footprint(
    block: AsanInterceptorWriteBlock,
    registers: dict[str, int],
) -> ExactX86WriteFootprint | None:
    """Bind current write after caller validated this exact block."""

    current = block.classifications[0]
    if current.address != block.runtime_start:
        raise X86WriteFootprintError(
            "current write classification is not at RIP"
        )
    if not current.requires_single_step:
        return None
    return bind_exact_x86_write_footprint(current, registers)


def _reject_duplicate_pairs(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("write-trace frame has duplicate keys")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class WriteBlockRequest:
    """One stopped-RIP request for an exact object-relative block."""

    session_nonce: str
    sequence: int
    tracee_pid: int
    stopped_rip: int
    object_index: int
    load_bias: int
    virtual_start: int
    virtual_end: int
    decoder_request_sha256: str
    previous_transition_sha256: str
    request_sha256: str

    def _payload(self) -> dict[str, object]:
        return {
            "backend": BACKEND,
            "decoder_request_sha256": self.decoder_request_sha256,
            "load_bias": self.load_bias,
            "object_index": self.object_index,
            "previous_transition_sha256": self.previous_transition_sha256,
            "schema_version": SCHEMA_VERSION,
            "sequence": self.sequence,
            "session_nonce": self.session_nonce,
            "stopped_rip": self.stopped_rip,
            "tracee_pid": self.tracee_pid,
            "tracee_stopped": True,
            "virtual_end": self.virtual_end,
            "virtual_start": self.virtual_start,
        }

    def __post_init__(self) -> None:
        if (
            type(self.session_nonce) is not str
            or _NONCE_RE.fullmatch(self.session_nonce) is None
            or type(self.sequence) is not int
            or self.sequence <= 0
            or type(self.tracee_pid) is not int
            or self.tracee_pid <= 0
            or type(self.stopped_rip) is not int
            or not 0 < self.stopped_rip <= _UINT64_MAX
            or type(self.object_index) is not int
            or not 0 <= self.object_index < 64
            or type(self.load_bias) is not int
            or not 0 <= self.load_bias <= _UINT64_MAX
            or type(self.virtual_start) is not int
            or type(self.virtual_end) is not int
            or not 0 < self.virtual_start < self.virtual_end <= 1 << 64
            or self.virtual_start > _UINT64_MAX - self.load_bias
            or self.virtual_end > _UINT64_MAX - self.load_bias
            or self.stopped_rip != self.load_bias + self.virtual_start
            or not _valid_digest(self.decoder_request_sha256)
            or not _valid_digest(self.previous_transition_sha256)
            or (
                (self.sequence == 1)
                is not (self.previous_transition_sha256 == GENESIS_SHA256)
            )
            or not _valid_digest(self.request_sha256)
            or self.request_sha256 != _digest(_DOMAIN_REQUEST, self._payload())
        ):
            raise ValueError("write-block request is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "request_sha256": self.request_sha256}


def make_write_block_request(
    *,
    session_nonce: str,
    sequence: int,
    tracee_pid: int,
    stopped_rip: int,
    object_index: int,
    load_bias: int,
    virtual_start: int,
    virtual_end: int,
    decoder_request_sha256: str,
    previous_transition_sha256: str,
) -> WriteBlockRequest:
    payload = {
        "backend": BACKEND,
        "decoder_request_sha256": decoder_request_sha256,
        "load_bias": load_bias,
        "object_index": object_index,
        "previous_transition_sha256": previous_transition_sha256,
        "schema_version": SCHEMA_VERSION,
        "sequence": sequence,
        "session_nonce": session_nonce,
        "stopped_rip": stopped_rip,
        "tracee_pid": tracee_pid,
        "tracee_stopped": True,
        "virtual_end": virtual_end,
        "virtual_start": virtual_start,
    }
    return WriteBlockRequest(
        session_nonce,
        sequence,
        tracee_pid,
        stopped_rip,
        object_index,
        load_bias,
        virtual_start,
        virtual_end,
        decoder_request_sha256,
        previous_transition_sha256,
        _digest(_DOMAIN_REQUEST, payload),
    )


@dataclass(frozen=True, slots=True)
class WriteBlockResponse:
    """Trusted decoder response bound to one exact stopped request."""

    request_sha256: str
    block_sha256: str
    runtime_start: int
    runtime_end: int
    resume_mode: str
    response_sha256: str
    disjoint_certificate_sha256: str | None = None
    counted_loop_certificate_sha256: str | None = None
    observed_cycle_certificate_sha256: str | None = None

    def _payload(self) -> dict[str, object]:
        return {
            "backend": BACKEND,
            "block_sha256": self.block_sha256,
            "disjoint_certificate_sha256": self.disjoint_certificate_sha256,
            "counted_loop_certificate_sha256":
                self.counted_loop_certificate_sha256,
            "observed_cycle_certificate_sha256":
                self.observed_cycle_certificate_sha256,
            "request_sha256": self.request_sha256,
            "resume_mode": self.resume_mode,
            "runtime_end": self.runtime_end,
            "runtime_start": self.runtime_start,
            "schema_version": SCHEMA_VERSION,
        }

    def __post_init__(self) -> None:
        if (
            not _valid_digest(self.request_sha256)
            or not _valid_digest(self.block_sha256)
            or type(self.runtime_start) is not int
            or type(self.runtime_end) is not int
            or not 0 < self.runtime_start < self.runtime_end <= 1 << 64
            or self.resume_mode not in {
                SINGLEBLOCK, SINGLESTEP, COUNTED_LOOP, OBSERVED_CYCLE,
            }
            or (
                self.disjoint_certificate_sha256 is not None
                and not _valid_digest(self.disjoint_certificate_sha256)
            )
            or (
                self.disjoint_certificate_sha256 is not None
                and self.resume_mode != SINGLEBLOCK
            )
            or (
                self.counted_loop_certificate_sha256 is not None
                and not _valid_digest(self.counted_loop_certificate_sha256)
            )
            or (
                self.counted_loop_certificate_sha256 is not None
                and self.resume_mode != COUNTED_LOOP
            )
            or (
                self.observed_cycle_certificate_sha256 is not None
                and not _valid_digest(self.observed_cycle_certificate_sha256)
            )
            or (
                self.observed_cycle_certificate_sha256 is not None
                and self.resume_mode != OBSERVED_CYCLE
            )
            or (
                (self.resume_mode == COUNTED_LOOP)
                is not (self.counted_loop_certificate_sha256 is not None)
            )
            or (
                (self.resume_mode == OBSERVED_CYCLE)
                is not (self.observed_cycle_certificate_sha256 is not None)
            )
            or (
                self.disjoint_certificate_sha256 is not None
                and self.counted_loop_certificate_sha256 is not None
            )
            or sum(
                value is not None
                for value in (
                    self.disjoint_certificate_sha256,
                    self.counted_loop_certificate_sha256,
                    self.observed_cycle_certificate_sha256,
                )
            ) > 1
            or not _valid_digest(self.response_sha256)
            or self.response_sha256
            != _digest(_DOMAIN_RESPONSE, self._payload())
        ):
            raise ValueError("write-block response is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "response_sha256": self.response_sha256}


def encode_write_trace_frame(
    value: WriteBlockRequest | WriteBlockResponse,
) -> bytes:
    """Encode one bounded newline-terminated canonical protocol frame."""

    if type(value) is WriteBlockRequest:
        payload = {
            "kind": "write_block_request",
            **value.canonical_payload(),
        }
    elif type(value) is WriteBlockResponse:
        payload = {
            "kind": "write_block_response",
            **value.canonical_payload(),
        }
    else:
        raise WriteTraceProtocolError("write-trace frame type is unsupported")
    encoded = _canonical(payload) + b"\n"
    if len(encoded) > MAX_FRAME_BYTES:
        raise WriteTraceProtocolError("write-trace frame exceeds hard capacity")
    return encoded


def parse_write_trace_frame(
    raw: bytes,
) -> WriteBlockRequest | WriteBlockResponse:
    """Parse one exact bounded frame and reject extensions or duplicate keys."""

    if (
        type(raw) is not bytes
        or not raw.endswith(b"\n")
        or raw.count(b"\n") != 1
        or len(raw) > MAX_FRAME_BYTES
        or b"\0" in raw
        or b"\r" in raw
    ):
        raise WriteTraceProtocolError("write-trace frame is malformed")
    try:
        payload = json.loads(
            raw[:-1].decode("ascii", "strict"),
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise WriteTraceProtocolError(
            "write-trace frame JSON is malformed"
        ) from exc
    if type(payload) is not dict:
        raise WriteTraceProtocolError("write-trace frame must be one object")
    kind = payload.get("kind")
    common = {"backend", "kind", "schema_version"}
    if kind == "write_block_request":
        expected = common | {
            "decoder_request_sha256",
            "load_bias",
            "object_index",
            "previous_transition_sha256",
            "request_sha256",
            "sequence",
            "session_nonce",
            "stopped_rip",
            "tracee_pid",
            "tracee_stopped",
            "virtual_end",
            "virtual_start",
        }
        if (
            set(payload) != expected
            or payload.get("backend") != BACKEND
            or payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("tracee_stopped") is not True
        ):
            raise WriteTraceProtocolError(
                "write-block request frame contract differs"
            )
        try:
            return WriteBlockRequest(
                payload["session_nonce"],
                payload["sequence"],
                payload["tracee_pid"],
                payload["stopped_rip"],
                payload["object_index"],
                payload["load_bias"],
                payload["virtual_start"],
                payload["virtual_end"],
                payload["decoder_request_sha256"],
                payload["previous_transition_sha256"],
                payload["request_sha256"],
            )
        except (TypeError, ValueError) as exc:
            raise WriteTraceProtocolError(
                "write-block request frame is stale"
            ) from exc
    if kind == "write_block_response":
        expected = common | {
            "block_sha256",
            "counted_loop_certificate_sha256",
            "disjoint_certificate_sha256",
            "observed_cycle_certificate_sha256",
            "request_sha256",
            "response_sha256",
            "resume_mode",
            "runtime_end",
            "runtime_start",
        }
        if (
            set(payload) != expected
            or payload.get("backend") != BACKEND
            or payload.get("schema_version") != SCHEMA_VERSION
        ):
            raise WriteTraceProtocolError(
                "write-block response frame contract differs"
            )
        try:
            return WriteBlockResponse(
                payload["request_sha256"],
                payload["block_sha256"],
                payload["runtime_start"],
                payload["runtime_end"],
                payload["resume_mode"],
                payload["response_sha256"],
                payload["disjoint_certificate_sha256"],
                payload["counted_loop_certificate_sha256"],
                payload["observed_cycle_certificate_sha256"],
            )
        except (TypeError, ValueError) as exc:
            raise WriteTraceProtocolError(
                "write-block response frame is stale"
            ) from exc
    raise WriteTraceProtocolError("write-trace frame kind is unsupported")


def answer_write_block_request(
    request: WriteBlockRequest,
    block: AsanInterceptorWriteBlock,
    *,
    stack_only_nonstack_watchpoint_bound: bool = False,
    disjoint_certificate: WriteBlockDisjointCertificate | None = None,
    counted_loop_certificate: AsanCountedLoopDisjointCertificate | None = None,
    observed_cycle_certificate: AsanObservedCycleDisjointCertificate | None = None,
) -> WriteBlockResponse:
    """Bind a current request to its exact immutable write-block result."""

    try:
        request.__post_init__()
        block.canonical_bytes()
    except (AttributeError, TypeError, ValueError, WriteBlockClassificationError) as exc:
        raise WriteTraceProtocolError(
            "write-block request or classification is stale"
        ) from exc
    from .forward_edge_asan_counted_loop import (
        AsanCountedLoopDisjointCertificate,
        AsanCountedLoopError,
    )
    from .forward_edge_asan_observed_cycle import (
        AsanObservedCycleDisjointCertificate,
        AsanObservedCycleError,
    )
    if (
        type(stack_only_nonstack_watchpoint_bound) is not bool
        or (
            disjoint_certificate is not None
            and type(disjoint_certificate)
            is not WriteBlockDisjointCertificate
        )
        or (
            counted_loop_certificate is not None
            and type(counted_loop_certificate)
            is not AsanCountedLoopDisjointCertificate
        )
        or (
            observed_cycle_certificate is not None
            and type(observed_cycle_certificate)
            is not AsanObservedCycleDisjointCertificate
        )
        or sum(
            value is not None
            for value in (
                disjoint_certificate,
                counted_loop_certificate,
                observed_cycle_certificate,
            )
        ) > 1
        or request.object_index != block.object_index
        or request.load_bias != block.load_bias
        or request.virtual_start != block.virtual_start
        or request.virtual_end != block.virtual_end
        or request.decoder_request_sha256 != block.decoder_request_sha256
        or request.stopped_rip != block.runtime_start
    ):
        raise WriteTraceProtocolError(
            "write-block response differs from stopped request"
        )
    if disjoint_certificate is not None:
        try:
            disjoint_certificate.__post_init__()
        except ValueError as exc:
            raise WriteTraceProtocolError(
                "write-block disjoint certificate is stale"
            ) from exc
        if (
            disjoint_certificate.block_sha256 != block.block_sha256
            or disjoint_certificate.pre_instruction_register_values[
                PRE_INSTRUCTION_REGISTER_NAMES.index("rip")
            ]
            != request.stopped_rip
        ):
            raise WriteTraceProtocolError(
                "write-block disjoint certificate differs from request"
            )
    if counted_loop_certificate is not None:
        try:
            counted_loop_certificate.__post_init__()
        except (ValueError, AsanCountedLoopError) as exc:
            raise WriteTraceProtocolError(
                "counted-loop certificate is stale"
            ) from exc
        if (
            counted_loop_certificate.block_sha256 != block.block_sha256
            or counted_loop_certificate.loop_start != request.stopped_rip
            or counted_loop_certificate.loop_exit <= block.runtime_start
        ):
            raise WriteTraceProtocolError(
                "counted-loop certificate differs from request"
            )
    if observed_cycle_certificate is not None:
        try:
            observed_cycle_certificate.__post_init__()
        except (ValueError, AsanObservedCycleError) as exc:
            raise WriteTraceProtocolError(
                "observed-cycle certificate is stale"
            ) from exc
        if (
            observed_cycle_certificate.block_sha256 != block.block_sha256
            or observed_cycle_certificate.runtime_cycle_rips[0]
            != request.stopped_rip
        ):
            raise WriteTraceProtocolError(
                "observed-cycle certificate differs from request"
            )
    mode = (
        OBSERVED_CYCLE
        if observed_cycle_certificate is not None
        else COUNTED_LOOP
        if counted_loop_certificate is not None
        else SINGLESTEP
        if block.requires_single_step
        and disjoint_certificate is None
        and not (
            stack_only_nonstack_watchpoint_bound
            and not _response_requires_single_step(block)
        )
        else SINGLEBLOCK
    )
    runtime_end = (
        counted_loop_certificate.loop_exit
        if counted_loop_certificate is not None
        else block.runtime_end
    )
    payload = {
        "backend": BACKEND,
        "block_sha256": block.block_sha256,
        "counted_loop_certificate_sha256": (
            None if counted_loop_certificate is None
            else counted_loop_certificate.certificate_sha256
        ),
        "observed_cycle_certificate_sha256": (
            None if observed_cycle_certificate is None
            else observed_cycle_certificate.certificate_sha256
        ),
        "disjoint_certificate_sha256": (
            None
            if disjoint_certificate is None
            else disjoint_certificate.certificate_sha256
        ),
        "request_sha256": request.request_sha256,
        "resume_mode": mode,
        "runtime_end": runtime_end,
        "runtime_start": block.runtime_start,
        "schema_version": SCHEMA_VERSION,
    }
    return WriteBlockResponse(
        request.request_sha256,
        block.block_sha256,
        block.runtime_start,
        runtime_end,
        mode,
        _digest(_DOMAIN_RESPONSE, payload),
        None
        if disjoint_certificate is None
        else disjoint_certificate.certificate_sha256,
        None
        if counted_loop_certificate is None
        else counted_loop_certificate.certificate_sha256,
        None
        if observed_cycle_certificate is None
        else observed_cycle_certificate.certificate_sha256,
    )


@dataclass(frozen=True, slots=True)
class WriteResumePermit:
    """Only valid transition that permits the stopped tracee to resume."""

    session_nonce: str
    sequence: int
    tracee_pid: int
    stopped_rip: int
    request_sha256: str
    response_sha256: str
    resume_mode: str
    previous_transition_sha256: str
    transition_sha256: str
    tracee_stopped_until_permit: bool = True
    next_stop_required_before_next_request: bool = True

    def _payload(self) -> dict[str, object]:
        return {
            "backend": BACKEND,
            "next_stop_required_before_next_request":
                self.next_stop_required_before_next_request,
            "previous_transition_sha256": self.previous_transition_sha256,
            "request_sha256": self.request_sha256,
            "response_sha256": self.response_sha256,
            "resume_mode": self.resume_mode,
            "schema_version": SCHEMA_VERSION,
            "sequence": self.sequence,
            "session_nonce": self.session_nonce,
            "stopped_rip": self.stopped_rip,
            "tracee_pid": self.tracee_pid,
            "tracee_stopped_until_permit": self.tracee_stopped_until_permit,
        }

    def __post_init__(self) -> None:
        if (
            type(self.session_nonce) is not str
            or _NONCE_RE.fullmatch(self.session_nonce) is None
            or type(self.sequence) is not int
            or self.sequence <= 0
            or type(self.tracee_pid) is not int
            or self.tracee_pid <= 0
            or type(self.stopped_rip) is not int
            or not 0 < self.stopped_rip <= _UINT64_MAX
            or not _valid_digest(self.request_sha256)
            or not _valid_digest(self.response_sha256)
            or self.resume_mode not in {
                SINGLEBLOCK, SINGLESTEP, COUNTED_LOOP, OBSERVED_CYCLE,
            }
            or not _valid_digest(self.previous_transition_sha256)
            or self.tracee_stopped_until_permit is not True
            or self.next_stop_required_before_next_request is not True
            or not _valid_digest(self.transition_sha256)
            or self.transition_sha256 != _digest(_DOMAIN_PERMIT, self._payload())
        ):
            raise ValueError("write resume permit is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {**self._payload(), "transition_sha256": self.transition_sha256}


def authorize_write_trace_resume(
    request: WriteBlockRequest,
    response: WriteBlockResponse,
) -> WriteResumePermit:
    """Mint the sole resume permit after an exact bound response."""

    try:
        request.__post_init__()
        response.__post_init__()
    except ValueError as exc:
        raise WriteTraceProtocolError(
            "write-trace request or response is stale"
        ) from exc
    if (
        response.request_sha256 != request.request_sha256
        or response.runtime_start != request.stopped_rip
    ):
        raise WriteTraceProtocolError(
            "write-trace response does not bind the current stop"
        )
    payload = {
        "backend": BACKEND,
        "next_stop_required_before_next_request": True,
        "previous_transition_sha256": request.previous_transition_sha256,
        "request_sha256": request.request_sha256,
        "response_sha256": response.response_sha256,
        "resume_mode": response.resume_mode,
        "schema_version": SCHEMA_VERSION,
        "sequence": request.sequence,
        "session_nonce": request.session_nonce,
        "stopped_rip": request.stopped_rip,
        "tracee_pid": request.tracee_pid,
        "tracee_stopped_until_permit": True,
    }
    return WriteResumePermit(
        request.session_nonce,
        request.sequence,
        request.tracee_pid,
        request.stopped_rip,
        request.request_sha256,
        response.response_sha256,
        response.resume_mode,
        request.previous_transition_sha256,
        _digest(_DOMAIN_PERMIT, payload),
    )


def make_next_write_block_request(
    previous: WriteResumePermit,
    *,
    stopped_rip: int,
    object_index: int,
    load_bias: int,
    virtual_start: int,
    virtual_end: int,
    decoder_request_sha256: str,
) -> WriteBlockRequest:
    """Chain the next observed stop to the immediately preceding permit."""

    try:
        previous.__post_init__()
    except ValueError as exc:
        raise WriteTraceProtocolError("previous resume permit is stale") from exc
    return make_write_block_request(
        session_nonce=previous.session_nonce,
        sequence=previous.sequence + 1,
        tracee_pid=previous.tracee_pid,
        stopped_rip=stopped_rip,
        object_index=object_index,
        load_bias=load_bias,
        virtual_start=virtual_start,
        virtual_end=virtual_end,
        decoder_request_sha256=decoder_request_sha256,
        previous_transition_sha256=previous.transition_sha256,
    )


class WriteTraceProtocolSession:
    """Single-owner linear protocol state for one stopped tracee."""

    __slots__ = (
        "_session_nonce",
        "_tracee_pid",
        "_state",
        "_sequence",
        "_previous_transition_sha256",
        "_pending_request",
        "_pending_response",
        "_pending_permit",
        "_pending_registers",
        "_pending_block",
        "_pending_footprint",
        "_pending_counted_loop_certificate",
        "_pending_observed_cycle_certificate",
        "_pending_prevalidated_block",
        "_resume_count",
        "_transitions",
        "_monitor_plan",
        "_monitor_plan_state",
        "_whole_interval_bound",
    )

    def __init__(
        self,
        *,
        session_nonce: str,
        tracee_pid: int,
        monitor_plan: object | None = None,
        whole_interval_bound: bool = False,
    ) -> None:
        if (
            type(session_nonce) is not str
            or _NONCE_RE.fullmatch(session_nonce) is None
            or type(tracee_pid) is not int
            or tracee_pid <= 0
            or type(whole_interval_bound) is not bool
            or (monitor_plan is None and whole_interval_bound is not False)
            or (
                monitor_plan is not None
                and (
                    type(getattr(monitor_plan, "_state", None)) is not bytes
                    or not _valid_digest(
                        getattr(monitor_plan, "plan_sha256", None)
                    )
                    or whole_interval_bound is not True
                )
            )
        ):
            raise ValueError("write-trace session identity is malformed")
        self._session_nonce = session_nonce
        self._tracee_pid = tracee_pid
        self._state = "awaiting_stop"
        self._sequence = 1
        self._previous_transition_sha256 = GENESIS_SHA256
        self._pending_request: WriteBlockRequest | None = None
        self._pending_response: WriteBlockResponse | None = None
        self._pending_permit: WriteResumePermit | None = None
        self._pending_registers: WritePreInstructionRegisters | None = None
        self._pending_block: AsanInterceptorWriteBlock | None = None
        self._pending_footprint: (
            ExactX86WriteFootprint | WriteBlockDisjointCertificate |
            AsanCountedLoopDisjointCertificate |
            AsanObservedCycleDisjointCertificate | None
        ) = None
        self._pending_counted_loop_certificate: (
            AsanCountedLoopDisjointCertificate | None
        ) = None
        self._pending_observed_cycle_certificate: (
            AsanObservedCycleDisjointCertificate | None
        ) = None
        self._pending_prevalidated_block: AsanInterceptorWriteBlock | None = None
        self._resume_count = 0
        self._monitor_plan = monitor_plan
        self._monitor_plan_state = (
            None if monitor_plan is None else monitor_plan._state
        )
        self._whole_interval_bound = whole_interval_bound
        self._transitions: list[
            tuple[WriteBlockRequest, WriteBlockResponse, WriteResumePermit,
                  WritePreInstructionRegisters | None,
                  AsanInterceptorWriteBlock,
                  ExactX86WriteFootprint | WriteBlockDisjointCertificate |
                  AsanCountedLoopDisjointCertificate |
                  AsanObservedCycleDisjointCertificate | None]
        ] = []

    @property
    def state(self) -> str:
        return self._state

    @property
    def resume_count(self) -> int:
        return self._resume_count

    @property
    def tracee_pid(self) -> int:
        return self._tracee_pid

    def _poison(self, message: str) -> WriteTraceProtocolError:
        self._state = "poisoned"
        self._pending_request = None
        self._pending_response = None
        self._pending_permit = None
        self._pending_registers = None
        self._pending_block = None
        self._pending_footprint = None
        self._pending_counted_loop_certificate = None
        self._pending_observed_cycle_certificate = None
        self._pending_prevalidated_block = None
        return WriteTraceProtocolError(message)

    def begin_stopped_block(
        self,
        *,
        stopped_rip: int,
        object_index: int,
        load_bias: int,
        virtual_start: int,
        virtual_end: int,
        decoder_request_sha256: str,
        pre_instruction_registers: WritePreInstructionRegisters | None = None,
    ) -> WriteBlockRequest:
        """Consume one new ptrace stop and open exactly one decode request."""

        if self._state not in {"awaiting_stop", "awaiting_next_stop"}:
            raise self._poison(
                "write-trace session received a stop out of order"
            )
        try:
            request = make_write_block_request(
                session_nonce=self._session_nonce,
                sequence=self._sequence,
                tracee_pid=self._tracee_pid,
                stopped_rip=stopped_rip,
                object_index=object_index,
                load_bias=load_bias,
                virtual_start=virtual_start,
                virtual_end=virtual_end,
                decoder_request_sha256=decoder_request_sha256,
                previous_transition_sha256=(
                    self._previous_transition_sha256
                ),
            )
        except (TypeError, ValueError) as exc:
            raise self._poison(
                "write-trace session stop identity is invalid"
            ) from exc
        if (pre_instruction_registers is not None
                and (type(pre_instruction_registers)
                     is not WritePreInstructionRegisters
                     or pre_instruction_registers.rip != stopped_rip)):
            raise self._poison("write-trace session stop registers differ")
        self._pending_request = request
        self._pending_registers = pre_instruction_registers
        self._state = "awaiting_response"
        return request

    def accept_response(
        self,
        response: WriteBlockResponse,
        block: AsanInterceptorWriteBlock,
        disjoint_certificate: WriteBlockDisjointCertificate | None = None,
        counted_loop_certificate: AsanCountedLoopDisjointCertificate | None = None,
        observed_cycle_certificate: AsanObservedCycleDisjointCertificate | None = None,
    ) -> WriteResumePermit:
        """Consume the sole response and mint a not-yet-consumed permit."""

        from .forward_edge_asan_counted_loop import (
            AsanCountedLoopDisjointCertificate,
            AsanCountedLoopError,
            bind_asan_counted_loop_disjoint_certificate,
        )
        from .forward_edge_asan_observed_cycle import (
            AsanObservedCycleDisjointCertificate,
            AsanObservedCycleError,
            bind_asan_observed_cycle_disjoint_certificate,
        )
        request = self._pending_request
        if (
            self._state != "awaiting_response"
            or type(request) is not WriteBlockRequest
            or type(response) is not WriteBlockResponse
            or type(block) is not AsanInterceptorWriteBlock
            or (
                disjoint_certificate is not None
                and type(disjoint_certificate)
                is not WriteBlockDisjointCertificate
            )
            or (
                counted_loop_certificate is not None
                and type(counted_loop_certificate)
                is not AsanCountedLoopDisjointCertificate
            )
            or (
                observed_cycle_certificate is not None
                and type(observed_cycle_certificate)
                is not AsanObservedCycleDisjointCertificate
            )
            or sum(
                value is not None
                for value in (
                    disjoint_certificate,
                    counted_loop_certificate,
                    observed_cycle_certificate,
                )
            ) > 1
        ):
            raise self._poison(
                "write-trace session received a response out of order"
            )
        try:
            if self._pending_prevalidated_block is not block:
                block.canonical_bytes()
            expected_runtime_end = (
                counted_loop_certificate.loop_exit
                if counted_loop_certificate is not None
                else block.runtime_end
            )
            if (block.block_sha256 != response.block_sha256
                    or block.runtime_start != response.runtime_start
                    or expected_runtime_end != response.runtime_end
                    or block.object_index != request.object_index
                    or block.load_bias != request.load_bias
                    or block.virtual_start != request.virtual_start
                    or block.virtual_end != request.virtual_end
                    or block.decoder_request_sha256
                    != request.decoder_request_sha256):
                raise WriteTraceProtocolError("write block differs from response")
            footprint: (
                ExactX86WriteFootprint |
                WriteBlockDisjointCertificate |
                AsanCountedLoopDisjointCertificate |
                AsanObservedCycleDisjointCertificate | None
            )
            if observed_cycle_certificate is not None:
                if self._pending_registers is None or self._monitor_plan is None:
                    raise WriteTraceProtocolError(
                        "observed-cycle certificate lacks session evidence"
                    )
                if (
                    observed_cycle_certificate
                    is not self._pending_observed_cycle_certificate
                ):
                    raise WriteTraceProtocolError(
                        "observed-cycle certificate differs from session"
                    )
                expected_cycle = bind_asan_observed_cycle_disjoint_certificate(
                    block, self._pending_registers, self._monitor_plan,
                )
                if expected_cycle != observed_cycle_certificate:
                    raise WriteTraceProtocolError(
                        "observed-cycle certificate differs from session"
                    )
                footprint = observed_cycle_certificate
            elif counted_loop_certificate is not None:
                if self._pending_registers is None or self._monitor_plan is None:
                    raise WriteTraceProtocolError(
                        "counted-loop certificate lacks session evidence"
                    )
                if (
                    counted_loop_certificate
                    is not self._pending_counted_loop_certificate
                ):
                    raise WriteTraceProtocolError(
                        "counted-loop certificate differs from session"
                    )
                expected_counted = bind_asan_counted_loop_disjoint_certificate(
                    block, self._pending_registers, self._monitor_plan,
                    entry_memory=(
                        counted_loop_certificate.retained_entry_memory()
                    ),
                )
                if expected_counted != counted_loop_certificate:
                    raise WriteTraceProtocolError(
                        "counted-loop certificate differs from session"
                    )
                footprint = counted_loop_certificate
            elif disjoint_certificate is None:
                registers = (
                    {}
                    if self._pending_registers is None
                    else self._pending_registers.canonical_payload()
                )
                if self._pending_prevalidated_block is block:
                    footprint = _bind_prevalidated_current_write_footprint(
                        block, registers,
                    )
                else:
                    footprint = bind_current_block_write_footprint(
                        block, registers,
                    )
            else:
                if (
                    self._pending_registers is None
                    or self._monitor_plan is None
                ):
                    raise WriteTraceProtocolError(
                        "write-block disjoint certificate lacks session evidence"
                    )
                expected_certificate = bind_write_block_disjoint_certificate(
                    block,
                    self._pending_registers,
                    self._monitor_plan,
                )
                if expected_certificate != disjoint_certificate:
                    raise WriteTraceProtocolError(
                        "write-block disjoint certificate differs from session"
                    )
                footprint = disjoint_certificate
            if (
                response.disjoint_certificate_sha256
                != (
                    None
                    if disjoint_certificate is None
                    else disjoint_certificate.certificate_sha256
                )
            ):
                raise WriteTraceProtocolError(
                    "write-block response certificate differs"
                )
            if (
                response.counted_loop_certificate_sha256
                != (
                    None if counted_loop_certificate is None
                    else counted_loop_certificate.certificate_sha256
                )
            ):
                raise WriteTraceProtocolError(
                    "counted-loop response certificate differs"
                )
            if (
                response.observed_cycle_certificate_sha256
                != (
                    None if observed_cycle_certificate is None
                    else observed_cycle_certificate.certificate_sha256
                )
            ):
                raise WriteTraceProtocolError(
                    "observed-cycle response certificate differs"
                )
            permit = authorize_write_trace_resume(request, response)
        except (
            TypeError, ValueError, WriteTraceProtocolError,
            X86WriteFootprintError, AsanCountedLoopError,
            AsanObservedCycleError,
        ) as exc:
            context = (
                f"sequence={request.sequence} "
                f"stopped_rip=0x{request.stopped_rip:x} "
                f"virtual_rip=0x{request.stopped_rip - request.load_bias:x} "
                f"object_index={request.object_index}"
            )
            try:
                current = block.classifications[0]
                context += (
                    f" mnemonic={current.mnemonic}"
                    f" operands={current.operands!r}"
                    f" instruction_hex={current.raw_bytes.hex()}"
                )
            except (AttributeError, IndexError, TypeError):
                pass
            raise self._poison(
                "write-trace session response does not bind the stop: "
                f"{type(exc).__name__}: {exc}; {context}"
            ) from exc
        self._pending_response = response
        self._pending_block = block
        self._pending_footprint = footprint
        self._pending_permit = permit
        self._state = "permit_ready"
        return permit

    def answer_pending_block(
        self,
        block: AsanInterceptorWriteBlock,
        *,
        stack_only_nonstack_watchpoint_bound: bool = False,
        disjoint_certificate: WriteBlockDisjointCertificate | None = None,
        counted_loop_certificate: AsanCountedLoopDisjointCertificate | None = None,
        observed_cycle_certificate: AsanObservedCycleDisjointCertificate | None = None,
    ) -> tuple[WriteBlockResponse, WriteResumePermit]:
        """Answer and accept one pending block with one shared validation.

        Response construction validates the complete immutable block. No
        caller-controlled operation occurs before acceptance uses that same
        object. Permit consumption still revalidates before tracee resume.
        """

        request = self._pending_request
        if (
            self._state != "awaiting_response"
            or type(request) is not WriteBlockRequest
        ):
            raise self._poison(
                "write-trace session received an answer out of order"
            )
        response = answer_write_block_request(
            request,
            block,
            stack_only_nonstack_watchpoint_bound=(
                stack_only_nonstack_watchpoint_bound
            ),
            disjoint_certificate=disjoint_certificate,
            counted_loop_certificate=counted_loop_certificate,
            observed_cycle_certificate=observed_cycle_certificate,
        )
        self._pending_prevalidated_block = block
        try:
            permit = self.accept_response(
                response,
                block,
                disjoint_certificate,
                counted_loop_certificate=counted_loop_certificate,
                observed_cycle_certificate=observed_cycle_certificate,
            )
        finally:
            self._pending_prevalidated_block = None
        return response, permit

    def bind_pending_disjoint_certificate(
        self,
        block: AsanInterceptorWriteBlock,
    ) -> WriteBlockDisjointCertificate:
        """Bind one optional fast permit without changing session state."""

        if (
            self._state != "awaiting_response"
            or type(self._pending_request) is not WriteBlockRequest
            or type(self._pending_registers) is not WritePreInstructionRegisters
            or self._monitor_plan is None
            or type(block) is not AsanInterceptorWriteBlock
        ):
            raise WriteTraceProtocolError(
                "write-block disjoint certificate lacks pending evidence"
            )
        return bind_write_block_disjoint_certificate(
            block,
            self._pending_registers,
            self._monitor_plan,
        )

    def bind_pending_counted_loop_certificate(
        self,
        block: AsanInterceptorWriteBlock,
        *,
        read_memory: Callable[[int, int], bytes] | None = None,
    ) -> AsanCountedLoopDisjointCertificate:
        """Bind one exact finite loop permit without changing session state."""

        from .forward_edge_asan_counted_loop import (
            AsanCountedLoopError,
            bind_asan_counted_loop_disjoint_certificate,
            counted_loop_entry_memory_span,
        )
        if (
            self._state != "awaiting_response"
            or type(self._pending_request) is not WriteBlockRequest
            or type(self._pending_registers) is not WritePreInstructionRegisters
            or self._monitor_plan is None
            or type(block) is not AsanInterceptorWriteBlock
            or self._pending_counted_loop_certificate is not None
        ):
            raise WriteTraceProtocolError(
                "counted-loop certificate lacks pending evidence"
            )
        try:
            span = counted_loop_entry_memory_span(
                block, self._pending_registers,
            )
            if span is None:
                entry_memory = None
            else:
                if not callable(read_memory):
                    raise AsanCountedLoopError(
                        "counted-loop entry memory reader is unavailable"
                    )
                entry_memory = read_memory(*span)
            certificate = bind_asan_counted_loop_disjoint_certificate(
                block, self._pending_registers, self._monitor_plan,
                entry_memory=entry_memory,
            )
            self._pending_counted_loop_certificate = certificate
            return certificate
        except (AsanCountedLoopError, TypeError, ValueError) as exc:
            raise WriteTraceProtocolError(
                "counted-loop certificate is unavailable"
            ) from exc

    def bind_pending_observed_cycle_certificate(
        self,
        block: AsanInterceptorWriteBlock,
    ) -> AsanObservedCycleDisjointCertificate:
        """Bind one exact locally observed cycle without changing state."""

        from .forward_edge_asan_observed_cycle import (
            AsanObservedCycleDisjointCertificate,
            AsanObservedCycleError,
            bind_asan_observed_cycle_disjoint_certificate,
        )
        if (
            self._state != "awaiting_response"
            or type(self._pending_request) is not WriteBlockRequest
            or type(self._pending_registers) is not WritePreInstructionRegisters
            or self._monitor_plan is None
            or type(block) is not AsanInterceptorWriteBlock
            or self._pending_observed_cycle_certificate is not None
            or self._pending_counted_loop_certificate is not None
        ):
            raise WriteTraceProtocolError(
                "observed-cycle certificate lacks pending evidence"
            )
        try:
            certificate = bind_asan_observed_cycle_disjoint_certificate(
                block, self._pending_registers, self._monitor_plan,
            )
            self._pending_observed_cycle_certificate = certificate
            return certificate
        except (AsanObservedCycleError, TypeError, ValueError) as exc:
            raise WriteTraceProtocolError(
                "observed-cycle certificate is unavailable"
            ) from exc

    def consume_resume_permit(self, permit: WriteResumePermit) -> str:
        """Consume the exact permit once immediately before ptrace resume."""

        if (
            self._state != "permit_ready"
            or type(self._pending_request) is not WriteBlockRequest
            or type(self._pending_response) is not WriteBlockResponse
            or type(self._pending_block) is not AsanInterceptorWriteBlock
            or type(permit) is not WriteResumePermit
            or permit is not self._pending_permit
        ):
            raise self._poison(
                "write-trace session resume permit is absent or replayed"
            )
        try:
            permit.__post_init__()
            self._pending_block.canonical_bytes()
            if self._pending_footprint is not None:
                self._pending_footprint.__post_init__()
            if self._pending_registers is not None:
                self._pending_registers.__post_init__()
                if self._pending_registers.rip != self._pending_request.stopped_rip:
                    raise ValueError("write stop registers changed")
        except (ValueError, WriteBlockClassificationError) as exc:
            raise self._poison(
                "write-trace session resume permit is stale"
            ) from exc
        self._previous_transition_sha256 = permit.transition_sha256
        self._sequence += 1
        self._resume_count += 1
        self._transitions.append(
            (self._pending_request, self._pending_response, permit,
             self._pending_registers, self._pending_block,
             self._pending_footprint)
        )
        self._pending_request = None
        self._pending_response = None
        self._pending_permit = None
        self._pending_registers = None
        self._pending_block = None
        self._pending_footprint = None
        self._pending_counted_loop_certificate = None
        self._pending_observed_cycle_certificate = None
        self._pending_prevalidated_block = None
        self._state = "awaiting_next_stop"
        return permit.resume_mode

    def finish_observed_stop(
        self, *, stopped_rip: int
    ) -> WriteTraceTranscriptEvidence:
        """Consume a terminal ptrace stop without opening another request."""

        if (
            self._state not in {"awaiting_stop", "awaiting_next_stop"}
            or not self._transitions
            or any(
                type(row[3]) is not WritePreInstructionRegisters
                for row in self._transitions
            )
            or type(stopped_rip) is not int
            or not 0 < stopped_rip <= _UINT64_MAX
        ):
            raise self._poison(
                "write-trace session terminal stop is absent or out of order, "
                "or bound evidence is absent"
            )
        self._state = "complete"
        return WriteTraceTranscriptEvidence(
            _TRANSCRIPT_TOKEN,
            session_nonce=self._session_nonce,
            tracee_pid=self._tracee_pid,
            transitions=tuple(self._transitions),
            terminal_stopped_rip=stopped_rip,
            monitor_plan=self._monitor_plan,
            monitor_plan_state=self._monitor_plan_state,
            whole_interval_bound=self._whole_interval_bound,
        )

    def abort(self) -> None:
        """Poison the owner; no later request or resume may succeed."""

        self._state = "poisoned"
        self._pending_request = None
        self._pending_response = None
        self._pending_permit = None
        self._pending_registers = None
        self._pending_block = None
        self._pending_footprint = None
        self._pending_counted_loop_certificate = None
        self._pending_observed_cycle_certificate = None
        self._pending_prevalidated_block = None


__all__ = [
    "BACKEND",
    "GENESIS_SHA256",
    "MAX_FRAME_BYTES",
    "SCHEMA_VERSION",
    "COUNTED_LOOP",
    "SINGLEBLOCK",
    "SINGLESTEP",
    "WriteBlockRequest",
    "WriteBlockResponse",
    "WritePreInstructionRegisters",
    "PRE_INSTRUCTION_REGISTER_NAMES",
    "TRANSCRIPT_BACKEND",
    "TRANSCRIPT_SCHEMA_VERSION",
    "WriteBlockDisjointCertificate",
    "WriteResumePermit",
    "WriteTraceProtocolSession",
    "WriteTraceTranscriptEvidence",
    "WriteTraceProtocolError",
    "answer_write_block_request",
    "authorize_write_trace_resume",
    "bind_write_block_disjoint_certificate",
    "encode_write_trace_frame",
    "make_next_write_block_request",
    "make_write_block_request",
    "parse_write_trace_frame",
]
