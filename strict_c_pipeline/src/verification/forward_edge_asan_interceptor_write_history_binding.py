"""Exact whole-interval write-history binding for mutable ASan slots.

This pure boundary joins the selective-step plan, its completed transcript,
and the retained terminal-target binding.  It accepts only one exact eight-byte
shared-writer store per planned slot and rejects every additional overlap.
Complete history here describes those eleven slots only; it grants no rule,
verifier, rollout, or test-evolution authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import threading
import weakref
from typing import NoReturn

from .forward_edge_asan_interceptor_terminal_binding import (
    AsanTerminalTargetBinding,
)
from .forward_edge_asan_interceptor_write_history_plan import (
    AsanInterceptorWriteHistoryPlan,
    WORD_SIZE,
)
from .forward_edge_asan_interceptor_write_protocol import (
    WriteBlockDisjointCertificate,
    WriteTraceTranscriptEvidence,
)
from .forward_edge_asan_interceptor_writer_plan import EXPECTED_SLOT_COUNT
from .forward_edge_live_decoder import ObjectRelativeLocation


SCHEMA_VERSION = 1
BACKEND = "asan-interceptor-exact-write-history-binding-x86_64-v1"
_DOMAIN = b"c-models/g6i10s3/asan-interceptor-write-history-binding/v1\0"
_TOKEN = object()
_MINT_LOCK = threading.Lock()
_MINTS: dict[
    int,
    tuple[weakref.ReferenceType[object], object, tuple[object, ...], bytes],
] = {}


class AsanInterceptorWriteHistoryBindingError(RuntimeError):
    """Whole-interval write evidence is malformed, stale, or incomplete."""


def _fail(message: str) -> NoReturn:
    raise AsanInterceptorWriteHistoryBindingError(message)


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise AsanInterceptorWriteHistoryBindingError(
            "ASan write-history binding is not canonical JSON"
        ) from exc


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _retain(owner: object, sources: tuple[object, ...], state: bytes) -> object:
    witness = object()
    key = id(owner)

    def release(reference: weakref.ReferenceType[object]) -> None:
        with _MINT_LOCK:
            retained = _MINTS.get(key)
            if retained is not None and retained[0] is reference:
                _MINTS.pop(key, None)

    reference = weakref.ref(owner, release)
    with _MINT_LOCK:
        if key in _MINTS:
            _fail("ASan write-history binding mint identity collided")
        _MINTS[key] = (reference, witness, sources, state)
    return witness


def _current(
    owner: object,
    witness: object,
    sources: tuple[object, ...],
    state: bytes,
) -> bool:
    with _MINT_LOCK:
        retained = _MINTS.get(id(owner))
    return bool(
        retained is not None
        and retained[0]() is owner
        and retained[1] is witness
        and len(retained[2]) == len(sources)
        and all(
            left is right
            for left, right in zip(retained[2], sources, strict=True)
        )
        and hmac.compare_digest(retained[3], state)
    )


@dataclass(frozen=True, order=True, slots=True)
class AsanSlotWriteHistory:
    ordinal: int
    slot: ObjectRelativeLocation
    transition_sequence: int
    instruction_address: int
    post_store_rip: int
    write_start: int
    write_end: int
    write_size: int
    footprint_sha256: str
    writer_value: int
    terminal_value: int

    def __post_init__(self) -> None:
        if (
            type(self.ordinal) is not int
            or not 0 <= self.ordinal < EXPECTED_SLOT_COUNT
            or type(self.slot) is not ObjectRelativeLocation
            or self.slot.object_index != 0
            or type(self.transition_sequence) is not int
            or self.transition_sequence <= 0
            or type(self.instruction_address) is not int
            or self.instruction_address <= 0
            or type(self.post_store_rip) is not int
            or self.post_store_rip <= self.instruction_address
            or self.write_start != self.slot.virtual_address
            or self.write_end != self.write_start + WORD_SIZE
            or self.write_size != WORD_SIZE
            or type(self.footprint_sha256) is not str
            or len(self.footprint_sha256) != 64
            or type(self.writer_value) is not int
            or self.writer_value <= 0
            or self.terminal_value != self.writer_value
        ):
            raise ValueError("ASan slot write-history row is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "footprint_sha256": self.footprint_sha256,
            "instruction_address": self.instruction_address,
            "ordinal": self.ordinal,
            "post_store_rip": self.post_store_rip,
            "slot": self.slot.canonical_payload(),
            "terminal_value": self.terminal_value,
            "transition_sequence": self.transition_sequence,
            "write_end": self.write_end,
            "write_size": self.write_size,
            "write_start": self.write_start,
            "writer_value": self.writer_value,
        }


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class AsanInterceptorWriteHistoryBinding:
    source_history_plan_sha256: str
    source_transcript_sha256: str
    source_terminal_binding_sha256: str
    writes: tuple[AsanSlotWriteHistory, ...]
    slot_count: int
    overlap_count: int
    schema_version: int
    backend: str
    binding_sha256: str
    gap_free_resume_ledger_bound: bool
    decoded_write_footprints_bound: bool
    exactly_one_write_per_slot_bound: bool
    no_competing_slot_writes_bound: bool
    writer_register_values_bound: bool
    post_store_rips_bound: bool
    terminal_targets_bound: bool
    complete_write_history_bound: bool
    independent_rules_emitted: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    non_authoritative: bool
    _plan: AsanInterceptorWriteHistoryPlan = field(repr=False)
    _transcript: WriteTraceTranscriptEvidence = field(repr=False)
    _terminal: AsanTerminalTargetBinding = field(repr=False)
    _source_states: tuple[bytes, bytes, bytes] = field(repr=False)
    _state: bytes = field(repr=False)
    _witness: object = field(repr=False)

    def __init__(
        self,
        token: object,
        plan: AsanInterceptorWriteHistoryPlan,
        transcript: WriteTraceTranscriptEvidence,
        terminal: AsanTerminalTargetBinding,
        writes: tuple[AsanSlotWriteHistory, ...],
        source_states: tuple[bytes, bytes, bytes],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ASan write-history binding is binder-minted")
        values: dict[str, object] = {
            "source_history_plan_sha256": plan.plan_sha256,
            "source_transcript_sha256": transcript.transcript_sha256,
            "source_terminal_binding_sha256": terminal.binding_sha256,
            "writes": writes,
            "slot_count": len(writes),
            "overlap_count": len(writes),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "binding_sha256": "",
            "gap_free_resume_ledger_bound": True,
            "decoded_write_footprints_bound": True,
            "exactly_one_write_per_slot_bound": True,
            "no_competing_slot_writes_bound": True,
            "writer_register_values_bound": True,
            "post_store_rips_bound": True,
            "terminal_targets_bound": True,
            "complete_write_history_bound": True,
            "independent_rules_emitted": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "non_authoritative": True,
            "_plan": plan,
            "_transcript": transcript,
            "_terminal": terminal,
            "_source_states": source_states,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            _sha(_DOMAIN + self._unsigned_bytes()),
        )
        state = _canonical(self.canonical_payload(validate=False))
        object.__setattr__(self, "_state", state)
        object.__setattr__(
            self, "_witness", _retain(self, self._sources(), state)
        )

    def _sources(self) -> tuple[object, ...]:
        return (
            self._plan,
            self._transcript,
            self._terminal,
            self._source_states,
            self.writes,
            self._state,
        )

    def _unsigned_bytes(self) -> bytes:
        return _canonical(
            self.canonical_payload(validate=False, include_digest=False)
        )

    def canonical_payload(
        self, *, validate: bool = True, include_digest: bool = True
    ) -> dict[str, object]:
        if (
            type(self.writes) is not tuple
            or len(self.writes) != EXPECTED_SLOT_COUNT
            or any(type(row) is not AsanSlotWriteHistory for row in self.writes)
            or tuple(row.ordinal for row in self.writes)
            != tuple(range(EXPECTED_SLOT_COUNT))
            or self.slot_count != EXPECTED_SLOT_COUNT
            or self.overlap_count != EXPECTED_SLOT_COUNT
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or any(
                getattr(self, name) is not True
                for name in (
                    "gap_free_resume_ledger_bound",
                    "decoded_write_footprints_bound",
                    "exactly_one_write_per_slot_bound",
                    "no_competing_slot_writes_bound",
                    "writer_register_values_bound",
                    "post_store_rips_bound",
                    "terminal_targets_bound",
                    "complete_write_history_bound",
                )
            )
            or any(
                getattr(self, name) is not False
                for name in (
                    "independent_rules_emitted",
                    "verifier_authority",
                    "rollout_authority",
                    "test_evolution_authority",
                )
            )
            or self.non_authoritative is not True
        ):
            _fail("ASan write-history binding is malformed")
        payload: dict[str, object] = {
            "backend": self.backend,
            "flags": {
                name: getattr(self, name)
                for name in (
                    "complete_write_history_bound",
                    "decoded_write_footprints_bound",
                    "exactly_one_write_per_slot_bound",
                    "gap_free_resume_ledger_bound",
                    "independent_rules_emitted",
                    "no_competing_slot_writes_bound",
                    "non_authoritative",
                    "post_store_rips_bound",
                    "rollout_authority",
                    "terminal_targets_bound",
                    "test_evolution_authority",
                    "verifier_authority",
                    "writer_register_values_bound",
                )
            },
            "overlap_count": self.overlap_count,
            "schema_version": self.schema_version,
            "slot_count": self.slot_count,
            "source_history_plan_sha256": self.source_history_plan_sha256,
            "source_terminal_binding_sha256":
                self.source_terminal_binding_sha256,
            "source_transcript_sha256": self.source_transcript_sha256,
            "writes": [row.canonical_payload() for row in self.writes],
        }
        if include_digest:
            payload["binding_sha256"] = self.binding_sha256
        if validate:
            state = _canonical(payload)
            if (
                self._plan.canonical_bytes() != self._source_states[0]
                or self._transcript.canonical_bytes() != self._source_states[1]
                or self._terminal.canonical_bytes() != self._source_states[2]
                or self._terminal._plan is not self._plan._monitor
                or self._transcript._monitor_plan is not self._plan._monitor
                or self._transcript._monitor_plan_state
                is not self._plan._monitor._state
                or self.binding_sha256 != _sha(_DOMAIN + self._unsigned_bytes())
                or not _current(self, self._witness, self._sources(), state)
                or not hmac.compare_digest(state, self._state)
            ):
                _fail("ASan write-history binding is stale or forged")
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical(self.canonical_payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("AsanInterceptorWriteHistoryBinding cannot be serialized")


def bind_asan_interceptor_write_history(
    plan: AsanInterceptorWriteHistoryPlan,
    transcript: WriteTraceTranscriptEvidence,
    terminal: AsanTerminalTargetBinding,
) -> AsanInterceptorWriteHistoryBinding:
    """Bind exactly one full-word shared-writer overlap for every ASan slot."""

    if type(plan) is not AsanInterceptorWriteHistoryPlan:
        raise TypeError("plan must be one exact ASan write-history plan")
    if type(transcript) is not WriteTraceTranscriptEvidence:
        raise TypeError("transcript must be exact write-trace evidence")
    if type(terminal) is not AsanTerminalTargetBinding:
        raise TypeError("terminal must be one exact ASan terminal binding")
    try:
        source_states = (
            plan.canonical_bytes(),
            transcript.canonical_bytes(),
            terminal.canonical_bytes(),
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise AsanInterceptorWriteHistoryBindingError(
            "ASan write-history source evidence is stale or forged"
        ) from exc
    monitor = plan._monitor
    if (
        terminal._plan is not monitor
        or transcript._monitor_plan is not monitor
        or transcript._monitor_plan_state is not monitor._state
        or transcript.source_monitor_plan_sha256 != monitor.plan_sha256
        or transcript.whole_interval_bound is not True
        or terminal.terminal_targets_bound is not True
        or terminal.complete_write_history_bound is not False
        or transcript.gap_free_resume_ledger_bound is not True
        or transcript.decoded_write_footprints_bound is not True
        or transcript.complete_write_history_bound is not False
    ):
        _fail("ASan write-history sources are cross-spliced or overclaim")

    slots = tuple(row.runtime_slot_address for row in monitor.registrations)
    overlaps: dict[int, list[tuple[int, object]]] = {
        ordinal: [] for ordinal in range(EXPECTED_SLOT_COUNT)
    }
    for transition in transcript.transitions:
        request, _response, _permit, _registers, _block, evidence = transition
        footprints = (
            evidence.footprints
            if type(evidence) is WriteBlockDisjointCertificate
            else () if evidence is None else (evidence,)
        )
        for footprint in footprints:
            for ordinal, slot_start in enumerate(slots):
                slot_end = slot_start + WORD_SIZE
                if (
                    footprint.write_start < slot_end
                    and slot_start < footprint.write_end
                ):
                    overlaps[ordinal].append((request.sequence, footprint))

    writes: list[AsanSlotWriteHistory] = []
    for ordinal, (registration, target, normalized) in enumerate(zip(
        monitor.registrations,
        terminal.targets,
        terminal._runtime_observations,
        strict=True,
    )):
        matches = overlaps[ordinal]
        if len(matches) != 1:
            _fail("ASan slot lacks exactly one transcript write overlap")
        sequence, footprint = matches[0]
        runtime_row = dict(normalized)
        registers = dict(footprint.registers)
        instruction_end = (
            footprint.instruction_address + len(footprint._source_row.raw_bytes)
        )
        if (
            footprint.write_start != registration.runtime_slot_address
            or footprint.write_size != WORD_SIZE
            or footprint.write_end
            != registration.runtime_slot_address + WORD_SIZE
            or footprint.instruction_address
            not in monitor._static_plan.writer_store_virtual_addresses
            or instruction_end != runtime_row["post_store_rip"]
            or registers.get("r12") != registration.runtime_slot_address
            or registers.get("rax") != runtime_row["written_value"]
            or target.ordinal != ordinal
            or target.slot != registration.slot
            or target.writer_value != runtime_row["written_value"]
            or target.terminal_value != runtime_row["written_value"]
        ):
            _fail("ASan slot transcript write differs from live writer evidence")
        writes.append(AsanSlotWriteHistory(
            ordinal=ordinal,
            slot=registration.slot,
            transition_sequence=sequence,
            instruction_address=footprint.instruction_address,
            post_store_rip=instruction_end,
            write_start=footprint.write_start,
            write_end=footprint.write_end,
            write_size=footprint.write_size,
            footprint_sha256=footprint.footprint_sha256,
            writer_value=runtime_row["written_value"],
            terminal_value=target.terminal_value,
        ))
    if len({row.transition_sequence for row in writes}) != EXPECTED_SLOT_COUNT:
        _fail("one transcript write overlaps multiple ASan slots")
    result = AsanInterceptorWriteHistoryBinding(
        _TOKEN, plan, transcript, terminal, tuple(writes), source_states
    )
    result.canonical_bytes()
    return result


__all__ = [
    "AsanInterceptorWriteHistoryBinding",
    "AsanInterceptorWriteHistoryBindingError",
    "AsanSlotWriteHistory",
    "BACKEND",
    "SCHEMA_VERSION",
    "bind_asan_interceptor_write_history",
]
