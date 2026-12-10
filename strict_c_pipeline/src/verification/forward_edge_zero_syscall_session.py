"""Pure contract for one uninterrupted root-to-protected zero-syscall session.

The builder independently replays every D8A resume ticket against one immutable
collector snapshot and binds the complete classified-stop ledger.  It performs
no ptrace operation, so the resulting contract deliberately does not claim live
collector provenance or a phase-bound zero-syscall observation.  The live
parent transport must supply that final provenance layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import NoReturn

from .forward_edge_collector_session import CollectorSessionSnapshot
from .forward_edge_collector_trace import (
    CollectorStopState,
    CollectorTransition,
    begin_collector_trace,
)


SCHEMA_VERSION = 1
BACKEND = "root-to-protected-zero-syscall-session-contract-x86_64-v1"
PTRACE_OPTIONS = 0x1000FF
TRACE_TAG = 0x0D8E
OUTER_SECCOMP_PROFILE = "docker-unconfined+self-installed-allow-all-v1"
MAX_STEPS = 100_000
MAX_LIVE_BYTES = 4_096
_UINT64_MAX = (1 << 64) - 1
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_NONCE_RE = re.compile(r"[0-9a-f]{32}\Z")
_STOP_KINDS = frozenset({
    "singleblock",
    "seccomp",
    "signal",
    "ptrace_event",
    "exit",
})
_TOKEN = object()


class ZeroSyscallSessionError(RuntimeError):
    """One zero-syscall session contract cannot be bound exactly."""


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise ZeroSyscallSessionError(f"zero-session {label} is not SHA-256")
    return value


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise ZeroSyscallSessionError(
            f"zero-session {label} must be a positive uint64"
        )
    return value


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ZeroSyscallSessionError(
            "zero-session payload is not canonical JSON"
        ) from exc


def _stop_payload(stop: CollectorStopState) -> list[int]:
    return [stop.tid, stop.rip, stop.rsp, stop.ssp]


def _derive_session_binding(
    *,
    session_nonce: str,
    parent_pid: int,
    parent_start_time_ticks: int,
    tracee_pid: int,
    tracee_start_time_ticks: int,
    plan_sha256: str,
    pre_root_policy_sha256: str,
    pre_root_policy_match_sha256: str,
    calibration_zero_observation_sha256: str,
    collector_snapshot_sha256: str,
    runtime_snapshot_sha256: str,
    runtime_object_seal_sha256: str,
    decoder_seal_sha256: str,
    runtime_graph_sha256: str,
    runtime_index_sha256: str,
    initial_stop: CollectorStopState,
    protected_start_rip: int,
) -> str:
    return hashlib.sha256(
        b"c-models-zero-session-identity-v1\0"
        + _canonical_bytes({
            "calibration_zero_observation_sha256": (
                calibration_zero_observation_sha256
            ),
            "collector_snapshot_sha256": collector_snapshot_sha256,
            "decoder_seal_sha256": decoder_seal_sha256,
            "initial_stop": _stop_payload(initial_stop),
            "parent_pid": parent_pid,
            "parent_start_time_ticks": parent_start_time_ticks,
            "plan_sha256": plan_sha256,
            "pre_root_policy_match_sha256": pre_root_policy_match_sha256,
            "pre_root_policy_sha256": pre_root_policy_sha256,
            "protected_start_rip": protected_start_rip,
            "runtime_graph_sha256": runtime_graph_sha256,
            "runtime_index_sha256": runtime_index_sha256,
            "runtime_object_seal_sha256": runtime_object_seal_sha256,
            "runtime_snapshot_sha256": runtime_snapshot_sha256,
            "session_nonce": session_nonce,
            "tracee_pid": tracee_pid,
            "tracee_start_time_ticks": tracee_start_time_ticks,
        })
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ZeroSessionReplayStep:
    """Exact live inputs and classified wait-stop for one D8A transition."""

    live_bytes: bytes
    word_reads: tuple[tuple[int, int], ...]
    stop_kind: str
    stop_signal: int
    siginfo_code: int

    def __post_init__(self) -> None:
        if (
            type(self.live_bytes) is not bytes
            or not 0 < len(self.live_bytes) <= MAX_LIVE_BYTES
            or type(self.word_reads) is not tuple
            or len(self.word_reads) > 2
            or any(
                type(row) is not tuple
                or len(row) != 2
                or any(
                    type(value) is not int or not 0 < value <= _UINT64_MAX
                    for value in row
                )
                for row in self.word_reads
            )
            or type(self.stop_kind) is not str
            or self.stop_kind not in _STOP_KINDS
            or type(self.stop_signal) is not int
            or not 0 <= self.stop_signal <= 255
            or type(self.siginfo_code) is not int
            or not -(1 << 31) <= self.siginfo_code < (1 << 31)
        ):
            raise ValueError("zero-session replay step is malformed")


def derive_zero_syscall_session_binding(
    snapshot: CollectorSessionSnapshot,
    initial_stop: CollectorStopState,
    *,
    session_nonce: str,
    parent_pid: int,
    parent_start_time_ticks: int,
    plan_sha256: str,
    pre_root_policy_sha256: str,
    pre_root_policy_match_sha256: str,
    calibration_zero_observation_sha256: str,
    protected_start_rip: int,
) -> str:
    """Derive the identity seal that must be supplied before the first ticket."""
    if type(snapshot) is not CollectorSessionSnapshot:
        raise TypeError("zero-session requires one exact collector snapshot")
    if type(initial_stop) is not CollectorStopState:
        raise ZeroSyscallSessionError("zero-session initial stop is malformed")
    snapshot.canonical_bytes()
    if type(session_nonce) is not str or _NONCE_RE.fullmatch(session_nonce) is None:
        raise ZeroSyscallSessionError("zero-session nonce is malformed")
    _positive_uint64(parent_pid, "parent PID")
    _positive_uint64(parent_start_time_ticks, "parent start ticks")
    _positive_uint64(protected_start_rip, "protected start RIP")
    for value, label in (
        (plan_sha256, "plan"),
        (pre_root_policy_sha256, "pre-root policy"),
        (pre_root_policy_match_sha256, "pre-root policy match"),
        (calibration_zero_observation_sha256, "calibration zero observation"),
    ):
        _digest(value, label)
    initial_block = snapshot.block_at(initial_stop.rip)
    if (
        initial_stop.tid != snapshot.snapshot_pid
        or parent_pid == snapshot.snapshot_pid
        or initial_block is None
        or initial_block.source_kind != "ordered_root"
    ):
        raise ZeroSyscallSessionError("zero-session anchors differ from snapshot")
    return _derive_session_binding(
        session_nonce=session_nonce,
        parent_pid=parent_pid,
        parent_start_time_ticks=parent_start_time_ticks,
        tracee_pid=snapshot.snapshot_pid,
        tracee_start_time_ticks=snapshot.snapshot_start_time_ticks,
        plan_sha256=plan_sha256,
        pre_root_policy_sha256=pre_root_policy_sha256,
        pre_root_policy_match_sha256=pre_root_policy_match_sha256,
        calibration_zero_observation_sha256=(
            calibration_zero_observation_sha256
        ),
        collector_snapshot_sha256=snapshot.snapshot_sha256,
        runtime_snapshot_sha256=snapshot.runtime_snapshot_sha256,
        runtime_object_seal_sha256=snapshot.runtime_object_seal_sha256,
        decoder_seal_sha256=snapshot.decoder_seal_sha256,
        runtime_graph_sha256=snapshot.runtime_graph_sha256,
        runtime_index_sha256=snapshot.runtime_index_sha256,
        initial_stop=initial_stop,
        protected_start_rip=protected_start_rip,
    )


def _stop_chain(
    previous: str,
    *,
    ordinal: int,
    transition: CollectorTransition,
    step: ZeroSessionReplayStep,
) -> str:
    return hashlib.sha256(
        b"c-models-zero-session-stop-link-v1\0"
        + bytes.fromhex(previous)
        + _canonical_bytes({
            "after": _stop_payload(transition.after),
            "ordinal": ordinal,
            "siginfo_code": step.siginfo_code,
            "stop_kind": step.stop_kind,
            "stop_signal": step.stop_signal,
            "ticket_sha256": transition.ticket_sha256,
        })
    ).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class ZeroSyscallSessionContract:
    """Replay-bound session prerequisite with all live authority kept false."""

    session_nonce: str
    parent_pid: int
    parent_start_time_ticks: int
    tracee_pid: int
    tracee_start_time_ticks: int
    plan_sha256: str
    pre_root_policy_sha256: str
    pre_root_policy_match_sha256: str
    calibration_zero_observation_sha256: str
    collector_snapshot_sha256: str
    runtime_snapshot_sha256: str
    runtime_object_seal_sha256: str
    decoder_seal_sha256: str
    runtime_graph_sha256: str
    runtime_index_sha256: str
    initial_stop: CollectorStopState
    protected_start: CollectorStopState
    transition_count: int
    collector_transcript_sha256: str
    stop_classification_sha256: str
    session_binding_sha256: str
    contract_sha256: str
    schema_version: int
    backend: str
    ptrace_options: int
    trace_tag: int
    outer_seccomp_profile: str
    supervisor_seccomp_filters: int
    candidate_seccomp_filters: int
    seccomp_entry_count: int
    all_wait_stops_classified: bool
    uninterrupted_ticket_chain_bound: bool
    resume_stop_contract_bound: bool
    zero_syscall_session_contract_bound: bool
    root_to_protected_zero_syscall_phase_bound: bool
    root_to_protected_gap_free_ticket_history: bool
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
        session_nonce: str,
        parent_pid: int,
        parent_start_time_ticks: int,
        tracee_pid: int,
        tracee_start_time_ticks: int,
        plan_sha256: str,
        pre_root_policy_sha256: str,
        pre_root_policy_match_sha256: str,
        calibration_zero_observation_sha256: str,
        collector_snapshot_sha256: str,
        runtime_snapshot_sha256: str,
        runtime_object_seal_sha256: str,
        decoder_seal_sha256: str,
        runtime_graph_sha256: str,
        runtime_index_sha256: str,
        initial_stop: CollectorStopState,
        protected_start: CollectorStopState,
        transition_count: int,
        collector_transcript_sha256: str,
        stop_classification_sha256: str,
        session_binding_sha256: str,
        current_run_pre_root_policy_match_bound: bool = False,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ZeroSyscallSessionContract is builder-minted")
        supplied = locals()
        for name in (
            "session_nonce",
            "parent_pid",
            "parent_start_time_ticks",
            "tracee_pid",
            "tracee_start_time_ticks",
            "plan_sha256",
            "pre_root_policy_sha256",
            "pre_root_policy_match_sha256",
            "calibration_zero_observation_sha256",
            "collector_snapshot_sha256",
            "runtime_snapshot_sha256",
            "runtime_object_seal_sha256",
            "decoder_seal_sha256",
            "runtime_graph_sha256",
            "runtime_index_sha256",
            "initial_stop",
            "protected_start",
            "transition_count",
            "collector_transcript_sha256",
            "stop_classification_sha256",
            "session_binding_sha256",
        ):
            object.__setattr__(self, name, supplied[name])
        fixed = {
            "contract_sha256": "",
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "ptrace_options": PTRACE_OPTIONS,
            "trace_tag": TRACE_TAG,
            "outer_seccomp_profile": OUTER_SECCOMP_PROFILE,
            "supervisor_seccomp_filters": 1,
            "candidate_seccomp_filters": 2,
            "seccomp_entry_count": 0,
            "all_wait_stops_classified": True,
            "uninterrupted_ticket_chain_bound": True,
            "resume_stop_contract_bound": True,
            "zero_syscall_session_contract_bound": True,
            "root_to_protected_zero_syscall_phase_bound": (
                current_run_pre_root_policy_match_bound
            ),
            "root_to_protected_gap_free_ticket_history": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "_provenance": token,
        }
        for name, value in fixed.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "contract_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _TOKEN:
            raise ZeroSyscallSessionError("zero-session provenance is stale")
        if (
            type(self.session_nonce) is not str
            or _NONCE_RE.fullmatch(self.session_nonce) is None
            or type(self.initial_stop) is not CollectorStopState
            or type(self.protected_start) is not CollectorStopState
            or self.parent_pid == self.tracee_pid
            or self.tracee_pid != self.initial_stop.tid
            or self.tracee_pid != self.protected_start.tid
            or not 0 < self.transition_count <= MAX_STEPS
        ):
            raise ZeroSyscallSessionError("zero-session identity is stale")
        for value, label in (
            (self.parent_pid, "parent PID"),
            (self.parent_start_time_ticks, "parent start ticks"),
            (self.tracee_pid, "tracee PID"),
            (self.tracee_start_time_ticks, "tracee start ticks"),
            (self.initial_stop.rip, "initial RIP"),
            (self.initial_stop.rsp, "initial RSP"),
            (self.initial_stop.ssp, "initial SSP"),
            (self.protected_start.rip, "protected RIP"),
            (self.protected_start.rsp, "protected RSP"),
            (self.protected_start.ssp, "protected SSP"),
        ):
            _positive_uint64(value, label)
        for value, label in (
            (self.plan_sha256, "plan"),
            (self.pre_root_policy_sha256, "pre-root policy"),
            (self.pre_root_policy_match_sha256, "pre-root policy match"),
            (
                self.calibration_zero_observation_sha256,
                "calibration zero observation",
            ),
            (self.collector_snapshot_sha256, "collector snapshot"),
            (self.runtime_snapshot_sha256, "runtime snapshot"),
            (self.runtime_object_seal_sha256, "runtime object seal"),
            (self.decoder_seal_sha256, "decoder seal"),
            (self.runtime_graph_sha256, "runtime graph"),
            (self.runtime_index_sha256, "runtime index"),
            (self.collector_transcript_sha256, "collector transcript"),
            (self.stop_classification_sha256, "stop classification"),
            (self.session_binding_sha256, "session binding"),
        ):
            _digest(value, label)
        expected_session_binding = _derive_session_binding(
            session_nonce=self.session_nonce,
            parent_pid=self.parent_pid,
            parent_start_time_ticks=self.parent_start_time_ticks,
            tracee_pid=self.tracee_pid,
            tracee_start_time_ticks=self.tracee_start_time_ticks,
            plan_sha256=self.plan_sha256,
            pre_root_policy_sha256=self.pre_root_policy_sha256,
            pre_root_policy_match_sha256=self.pre_root_policy_match_sha256,
            calibration_zero_observation_sha256=(
                self.calibration_zero_observation_sha256
            ),
            collector_snapshot_sha256=self.collector_snapshot_sha256,
            runtime_snapshot_sha256=self.runtime_snapshot_sha256,
            runtime_object_seal_sha256=self.runtime_object_seal_sha256,
            decoder_seal_sha256=self.decoder_seal_sha256,
            runtime_graph_sha256=self.runtime_graph_sha256,
            runtime_index_sha256=self.runtime_index_sha256,
            initial_stop=self.initial_stop,
            protected_start_rip=self.protected_start.rip,
        )
        flags = {
            "all_wait_stops_classified": self.all_wait_stops_classified,
            "confinement_complete": self.confinement_complete,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": (
                self.live_collector_provenance_bound
            ),
            "non_authoritative": self.non_authoritative,
            "resume_stop_contract_bound": self.resume_stop_contract_bound,
            "root_to_protected_gap_free_ticket_history": (
                self.root_to_protected_gap_free_ticket_history
            ),
            "root_to_protected_zero_syscall_phase_bound": (
                self.root_to_protected_zero_syscall_phase_bound
            ),
            "rollout_authority": self.rollout_authority,
            "uninterrupted_ticket_chain_bound": (
                self.uninterrupted_ticket_chain_bound
            ),
            "verifier_authority": self.verifier_authority,
            "zero_syscall_session_contract_bound": (
                self.zero_syscall_session_contract_bound
            ),
        }
        true_flags = {
            "all_wait_stops_classified",
            "non_authoritative",
            "resume_stop_contract_bound",
            "root_to_protected_gap_free_ticket_history",
            "uninterrupted_ticket_chain_bound",
            "zero_syscall_session_contract_bound",
        }
        if self.root_to_protected_zero_syscall_phase_bound:
            true_flags.add("root_to_protected_zero_syscall_phase_bound")
        if (
            any(type(value) is not bool for value in flags.values())
            or any(flags[name] is not True for name in true_flags)
            or any(
                flags[name] is not False for name in set(flags) - true_flags
            )
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.ptrace_options != PTRACE_OPTIONS
            or self.trace_tag != TRACE_TAG
            or self.outer_seccomp_profile != OUTER_SECCOMP_PROFILE
            or self.supervisor_seccomp_filters != 1
            or self.candidate_seccomp_filters != 2
            or self.seccomp_entry_count != 0
            or self.session_binding_sha256 != expected_session_binding
        ):
            raise ZeroSyscallSessionError("zero-session fixed contract is stale")
        return {
            "backend": self.backend,
            "calibration_zero_observation_sha256": (
                self.calibration_zero_observation_sha256
            ),
            "candidate_seccomp_filters": self.candidate_seccomp_filters,
            "collector_snapshot_sha256": self.collector_snapshot_sha256,
            "collector_transcript_sha256": self.collector_transcript_sha256,
            "decoder_seal_sha256": self.decoder_seal_sha256,
            "flags": flags,
            "initial_stop": _stop_payload(self.initial_stop),
            "outer_seccomp_profile": self.outer_seccomp_profile,
            "parent_pid": self.parent_pid,
            "parent_start_time_ticks": self.parent_start_time_ticks,
            "plan_sha256": self.plan_sha256,
            "pre_root_policy_match_sha256": self.pre_root_policy_match_sha256,
            "pre_root_policy_sha256": self.pre_root_policy_sha256,
            "protected_start": _stop_payload(self.protected_start),
            "ptrace_options": self.ptrace_options,
            "runtime_graph_sha256": self.runtime_graph_sha256,
            "runtime_index_sha256": self.runtime_index_sha256,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "runtime_snapshot_sha256": self.runtime_snapshot_sha256,
            "schema_version": self.schema_version,
            "seccomp_entry_count": self.seccomp_entry_count,
            "session_nonce": self.session_nonce,
            "session_binding_sha256": self.session_binding_sha256,
            "stop_classification_sha256": self.stop_classification_sha256,
            "supervisor_seccomp_filters": self.supervisor_seccomp_filters,
            "trace_tag": self.trace_tag,
            "tracee_pid": self.tracee_pid,
            "tracee_start_time_ticks": self.tracee_start_time_ticks,
            "transition_count": self.transition_count,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(self._unsigned_canonical_payload())

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.contract_sha256
        ):
            raise ZeroSyscallSessionError("zero-session contract digest is stale")
        payload["contract_sha256"] = self.contract_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload())

    def digest(self) -> str:
        self.canonical_payload()
        return self.contract_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("ZeroSyscallSessionContract cannot be serialized as authority")


def bind_zero_syscall_session_contract(
    snapshot: CollectorSessionSnapshot,
    transitions: tuple[CollectorTransition, ...],
    replay_steps: tuple[ZeroSessionReplayStep, ...],
    *,
    session_nonce: str,
    parent_pid: int,
    parent_start_time_ticks: int,
    plan_sha256: str,
    pre_root_policy_sha256: str,
    pre_root_policy_match_sha256: str,
    calibration_zero_observation_sha256: str,
    protected_start_rip: int,
    current_run_pre_root_policy_match_bound: bool = False,
) -> ZeroSyscallSessionContract:
    """Replay and bind one caller-fed zero-entry ticket-session prerequisite."""
    if type(snapshot) is not CollectorSessionSnapshot:
        raise TypeError("zero-session requires one exact collector snapshot")
    if (
        type(transitions) is not tuple
        or not 0 < len(transitions) <= MAX_STEPS
        or any(type(row) is not CollectorTransition for row in transitions)
        or type(replay_steps) is not tuple
        or len(replay_steps) != len(transitions)
        or any(type(row) is not ZeroSessionReplayStep for row in replay_steps)
    ):
        raise ZeroSyscallSessionError(
            "zero-session transition evidence is malformed"
        )
    if type(session_nonce) is not str or _NONCE_RE.fullmatch(session_nonce) is None:
        raise ZeroSyscallSessionError("zero-session nonce is malformed")
    _positive_uint64(parent_pid, "parent PID")
    _positive_uint64(parent_start_time_ticks, "parent start ticks")
    _positive_uint64(protected_start_rip, "protected start RIP")
    if type(current_run_pre_root_policy_match_bound) is not bool:
        raise ZeroSyscallSessionError(
            "current-run pre-root match flag is malformed"
        )
    for value, label in (
        (plan_sha256, "plan"),
        (pre_root_policy_sha256, "pre-root policy"),
        (pre_root_policy_match_sha256, "pre-root policy match"),
        (calibration_zero_observation_sha256, "calibration zero observation"),
    ):
        _digest(value, label)
    snapshot.canonical_bytes()
    initial = transitions[0].before
    initial_block = snapshot.block_at(initial.rip)
    if (
        initial.tid != snapshot.snapshot_pid
        or parent_pid == snapshot.snapshot_pid
        or initial_block is None
        or initial_block.source_kind != "ordered_root"
        or transitions[-1].after.rip != protected_start_rip
    ):
        raise ZeroSyscallSessionError("zero-session anchors differ from snapshot")

    session_binding_sha256 = derive_zero_syscall_session_binding(
        snapshot,
        initial,
        session_nonce=session_nonce,
        parent_pid=parent_pid,
        parent_start_time_ticks=parent_start_time_ticks,
        plan_sha256=plan_sha256,
        pre_root_policy_sha256=pre_root_policy_sha256,
        pre_root_policy_match_sha256=pre_root_policy_match_sha256,
        calibration_zero_observation_sha256=(
            calibration_zero_observation_sha256
        ),
        protected_start_rip=protected_start_rip,
    )
    replay = begin_collector_trace(
        snapshot,
        initial,
        session_binding_sha256=session_binding_sha256,
    )
    stop_chain = hashlib.sha256(
        b"c-models-zero-session-stop-chain-v1\0"
        + _canonical_bytes({
            "collector_snapshot_sha256": snapshot.snapshot_sha256,
            "session_nonce": session_nonce,
        })
    ).hexdigest()
    for ordinal, (observed, step) in enumerate(
        zip(transitions, replay_steps, strict=True)
    ):
        if (
            observed.ordinal != ordinal
            or observed.terminator == "syscall"
            or step.stop_kind != "singleblock"
            or step.stop_signal != 5
            or step.siginfo_code != 2
        ):
            raise ZeroSyscallSessionError(
                "zero-session contains a non-singleblock or syscall stop"
            )
        pending_reads = list(step.word_reads)

        def read_word(address: int) -> int:
            if not pending_reads or pending_reads[0][0] != address:
                raise ZeroSyscallSessionError(
                    "zero-session replay word order differs"
                )
            return pending_reads.pop(0)[1]

        try:
            ticket = replay.prepare_resume(step.live_bytes, read_word)
            if ticket.ticket_sha256 != observed.ticket_sha256:
                raise ZeroSyscallSessionError(
                    "zero-session ticket differs from observed transition"
                )
            replayed = replay.complete_stop(ticket, observed.after, read_word)
        except ZeroSyscallSessionError:
            raise
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ZeroSyscallSessionError(
                f"zero-session D8A replay failed: {type(exc).__name__}"
            ) from exc
        if replayed != observed or pending_reads:
            raise ZeroSyscallSessionError(
                "zero-session replay differs from observed transition"
            )
        stop_chain = _stop_chain(
            stop_chain,
            ordinal=ordinal,
            transition=observed,
            step=step,
        )

    contract = ZeroSyscallSessionContract(
        _TOKEN,
        session_nonce=session_nonce,
        parent_pid=parent_pid,
        parent_start_time_ticks=parent_start_time_ticks,
        tracee_pid=snapshot.snapshot_pid,
        tracee_start_time_ticks=snapshot.snapshot_start_time_ticks,
        plan_sha256=plan_sha256,
        pre_root_policy_sha256=pre_root_policy_sha256,
        pre_root_policy_match_sha256=pre_root_policy_match_sha256,
        calibration_zero_observation_sha256=(
            calibration_zero_observation_sha256
        ),
        collector_snapshot_sha256=snapshot.snapshot_sha256,
        runtime_snapshot_sha256=snapshot.runtime_snapshot_sha256,
        runtime_object_seal_sha256=snapshot.runtime_object_seal_sha256,
        decoder_seal_sha256=snapshot.decoder_seal_sha256,
        runtime_graph_sha256=snapshot.runtime_graph_sha256,
        runtime_index_sha256=snapshot.runtime_index_sha256,
        initial_stop=initial,
        protected_start=transitions[-1].after,
        transition_count=len(transitions),
        collector_transcript_sha256=replay.transcript_sha256,
        stop_classification_sha256=stop_chain,
        session_binding_sha256=session_binding_sha256,
        current_run_pre_root_policy_match_bound=(
            current_run_pre_root_policy_match_bound
        ),
    )
    contract.canonical_payload()
    return contract
