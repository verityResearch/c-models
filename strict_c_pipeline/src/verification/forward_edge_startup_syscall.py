"""Pure phase/site startup-syscall contract for the live CFI collector.

The contract binds exactly 102 returning startup calls to runtime-decoder
syscall blocks, pairs one TRACESECCOMP entry with one syscall-exit stop, then
rejects every syscall after the protected candidate window begins.  It owns no
ptrace operation and deliberately grants no provenance or verdict authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import NamedTuple, NoReturn

from .forward_edge_collector_session import (
    CollectorSessionError,
    CollectorSessionSnapshot,
)
from .forward_edge_collector_trace import CollectorStopState


SCHEMA_VERSION = 1
BACKEND = "phase-site-startup-syscall-contract-x86_64-v1"
TRACE_OPTIONS = 0x1000FF
RETURNING_STARTUP_SYSCALLS = 102
AUDIT_ARCH_X86_64 = 0xC000003E
PTRACE_SYSCALL_INFO_EXIT = 2
PTRACE_SYSCALL_INFO_SECCOMP = 3
_UINT64_MAX = (1 << 64) - 1
_MAX_TID = (1 << 32) - 1
_MAX_SYSCALL_NUMBER = (1 << 31) - 1
_MAX_ERRNO = 4095
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_TOKEN = object()
_SESSION_TOKEN = object()
_RESULT_TOKEN = object()


class StartupSyscallError(RuntimeError):
    """The startup-syscall evidence or state machine failed closed."""


class StartupSyscallRule(NamedTuple):
    """One ordered syscall number at one runtime-decoder block site."""

    block_start_rip: int
    syscall_number: int
    expected_errno: int | None = None


class SeccompEntry(NamedTuple):
    """Exact PTRACE_GET_SYSCALL_INFO record at a TRACESECCOMP stop."""

    tid: int
    op: int
    arch: int
    instruction_pointer: int
    stack_pointer: int
    syscall_number: int
    arguments: tuple[int, int, int, int, int, int]
    ret_data: int


class SyscallExit(NamedTuple):
    """Exact PTRACE_GET_SYSCALL_INFO record at the paired exit stop."""

    tid: int
    op: int
    arch: int
    instruction_pointer: int
    stack_pointer: int
    return_value: int
    is_error: bool


def _positive_uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 < value <= _UINT64_MAX:
        raise StartupSyscallError(f"startup-syscall {label} is not a positive uint64")
    return value


def _uint64(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise StartupSyscallError(f"startup-syscall {label} is not a uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise StartupSyscallError(f"startup-syscall {label} is not SHA-256")
    return value


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def _rule(value: object) -> StartupSyscallRule:
    if type(value) is not StartupSyscallRule:
        raise StartupSyscallError("startup-syscall rule has the wrong exact type")
    block_start_rip = _positive_uint64(value.block_start_rip, "rule site")
    syscall_number = _uint64(value.syscall_number, "rule number")
    if syscall_number > _MAX_SYSCALL_NUMBER:
        raise StartupSyscallError("startup-syscall rule number is out of range")
    expected_errno = value.expected_errno
    if expected_errno is not None and (
        type(expected_errno) is not int or not 1 <= expected_errno <= _MAX_ERRNO
    ):
        raise StartupSyscallError("startup-syscall expected errno is malformed")
    return StartupSyscallRule(block_start_rip, syscall_number, expected_errno)


def _rule_payload(value: StartupSyscallRule, syscall_ip: int) -> list[int | None]:
    return [
        value.block_start_rip,
        syscall_ip,
        value.syscall_number,
        value.expected_errno,
    ]


@dataclass(frozen=True, slots=True, init=False)
class StartupSyscallPolicy:
    """Immutable 102-call sequence bound to one collector snapshot."""

    collector_snapshot_sha256: str
    protected_start_rip: int
    trace_tag: int
    rules: tuple[StartupSyscallRule, ...]
    syscall_ips: tuple[int, ...]
    policy_sha256: str
    schema_version: int
    backend: str
    trace_options: int
    returning_syscall_count: int
    phase_site_sequence_specified: bool
    protected_no_syscall_window_specified: bool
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
        collector_snapshot_sha256: str,
        protected_start_rip: int,
        trace_tag: int,
        rules: tuple[StartupSyscallRule, ...],
        syscall_ips: tuple[int, ...],
        policy_sha256: str,
    ) -> None:
        if token is not _POLICY_TOKEN:
            raise TypeError("StartupSyscallPolicy is builder-minted")
        values = {
            "collector_snapshot_sha256": collector_snapshot_sha256,
            "protected_start_rip": protected_start_rip,
            "trace_tag": trace_tag,
            "rules": rules,
            "syscall_ips": syscall_ips,
            "policy_sha256": policy_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "trace_options": TRACE_OPTIONS,
            "returning_syscall_count": RETURNING_STARTUP_SYSCALLS,
            "phase_site_sequence_specified": True,
            "protected_no_syscall_window_specified": True,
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
        self._require_state()

    def _payload(self) -> dict[str, object]:
        return {
            "backend": BACKEND,
            "collector_snapshot_sha256": self.collector_snapshot_sha256,
            "protected_start_rip": self.protected_start_rip,
            "rules": [
                _rule_payload(rule, syscall_ip)
                for rule, syscall_ip in zip(
                    self.rules, self.syscall_ips, strict=True
                )
            ],
            "schema_version": SCHEMA_VERSION,
            "trace_options": TRACE_OPTIONS,
            "trace_tag": self.trace_tag,
        }

    def _require_state(self) -> None:
        try:
            rules = tuple(_rule(value) for value in self.rules)
            valid = (
                type(self) is StartupSyscallPolicy
                and self._provenance is _POLICY_TOKEN
                and _SHA256_RE.fullmatch(self.collector_snapshot_sha256) is not None
                and type(self.protected_start_rip) is int
                and 0 < self.protected_start_rip <= _UINT64_MAX
                and type(self.trace_tag) is int
                and 1 <= self.trace_tag <= 0xFFFF
                and type(self.rules) is tuple
                and rules == self.rules
                and len(rules) == RETURNING_STARTUP_SYSCALLS
                and type(self.syscall_ips) is tuple
                and len(self.syscall_ips) == len(rules)
                and all(
                    type(value) is int and 0 < value <= _UINT64_MAX
                    for value in self.syscall_ips
                )
                and type(self.policy_sha256) is str
                and _SHA256_RE.fullmatch(self.policy_sha256) is not None
                and self.policy_sha256
                == hashlib.sha256(
                    b"c-models-startup-syscall-policy-v1\0"
                    + _canonical_bytes(self._payload())
                ).hexdigest()
                and self.schema_version == SCHEMA_VERSION
                and self.backend == BACKEND
                and self.trace_options == TRACE_OPTIONS
                and self.returning_syscall_count == RETURNING_STARTUP_SYSCALLS
                and self.phase_site_sequence_specified is True
                and self.protected_no_syscall_window_specified is True
                and self.live_collector_provenance_bound is False
                and self.gap_free_history is False
                and self.confinement_complete is False
                and self.non_authoritative is True
                and self.verifier_authority is False
                and self.rollout_authority is False
            )
        except (AttributeError, StartupSyscallError, TypeError, ValueError):
            valid = False
        if not valid:
            raise StartupSyscallError("startup-syscall policy state seal changed")

    def canonical_bytes(self) -> bytes:
        self._require_state()
        return _canonical_bytes(self._payload())

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSyscallPolicy cannot be serialized as authority")


def build_startup_syscall_policy(
    snapshot: CollectorSessionSnapshot,
    *,
    protected_start_rip: int,
    trace_tag: int,
    rules: tuple[StartupSyscallRule, ...],
) -> StartupSyscallPolicy:
    """Bind one exact ordered policy to runtime-decoder syscall blocks."""
    if type(snapshot) is not CollectorSessionSnapshot:
        raise TypeError("startup-syscall policy needs an exact collector snapshot")
    protected_start_rip = _positive_uint64(
        protected_start_rip, "protected-window start"
    )
    if type(trace_tag) is not int or not 1 <= trace_tag <= 0xFFFF:
        raise StartupSyscallError("startup-syscall trace tag is malformed")
    if type(rules) is not tuple or len(rules) != RETURNING_STARTUP_SYSCALLS:
        raise StartupSyscallError("startup-syscall policy must contain exactly 102 rules")
    owned_rules = tuple(_rule(value) for value in rules)
    try:
        before = snapshot.canonical_bytes()
        protected_block = snapshot.block_at(protected_start_rip)
        if protected_block is None or protected_block.terminator == "syscall":
            raise StartupSyscallError(
                "protected-window start lacks one non-syscall collector block"
            )
        syscall_ips: list[int] = []
        for rule in owned_rules:
            block = snapshot.block_at(rule.block_start_rip)
            if block is None or block.terminator != "syscall":
                raise StartupSyscallError(
                    "startup-syscall rule does not name a syscall block"
                )
            syscall_ips.append(block.end_rip)
        after = snapshot.canonical_bytes()
    except CollectorSessionError as exc:
        raise StartupSyscallError("collector snapshot is stale") from exc
    if before != after:
        raise StartupSyscallError("collector snapshot changed during policy build")
    payload = {
        "backend": BACKEND,
        "collector_snapshot_sha256": snapshot.snapshot_sha256,
        "protected_start_rip": protected_start_rip,
        "rules": [
            _rule_payload(rule, syscall_ip)
            for rule, syscall_ip in zip(
                owned_rules, syscall_ips, strict=True
            )
        ],
        "schema_version": SCHEMA_VERSION,
        "trace_options": TRACE_OPTIONS,
        "trace_tag": trace_tag,
    }
    return StartupSyscallPolicy(
        _POLICY_TOKEN,
        collector_snapshot_sha256=snapshot.snapshot_sha256,
        protected_start_rip=protected_start_rip,
        trace_tag=trace_tag,
        rules=owned_rules,
        syscall_ips=tuple(syscall_ips),
        policy_sha256=hashlib.sha256(
            b"c-models-startup-syscall-policy-v1\0" + _canonical_bytes(payload)
        ).hexdigest(),
    )


def _entry(value: object) -> SeccompEntry:
    if type(value) is not SeccompEntry:
        raise StartupSyscallError("seccomp entry has the wrong exact type")
    _positive_uint64(value.tid, "entry TID")
    if value.tid > _MAX_TID:
        raise StartupSyscallError("seccomp entry TID is out of range")
    _positive_uint64(value.instruction_pointer, "entry IP")
    _positive_uint64(value.stack_pointer, "entry SP")
    _uint64(value.syscall_number, "entry syscall number")
    if value.syscall_number > _MAX_SYSCALL_NUMBER:
        raise StartupSyscallError("seccomp entry syscall number is out of range")
    if type(value.arguments) is not tuple or len(value.arguments) != 6:
        raise StartupSyscallError("seccomp entry arguments are malformed")
    for argument in value.arguments:
        _uint64(argument, "entry argument")
    if type(value.op) is not int or type(value.arch) is not int:
        raise StartupSyscallError("seccomp entry metadata is malformed")
    if type(value.ret_data) is not int or not 0 <= value.ret_data <= 0xFFFF:
        raise StartupSyscallError("seccomp entry trace tag is malformed")
    return SeccompEntry(*value)


def _exit(value: object) -> SyscallExit:
    if type(value) is not SyscallExit:
        raise StartupSyscallError("syscall exit has the wrong exact type")
    _positive_uint64(value.tid, "exit TID")
    if value.tid > _MAX_TID:
        raise StartupSyscallError("syscall exit TID is out of range")
    _positive_uint64(value.instruction_pointer, "exit IP")
    _positive_uint64(value.stack_pointer, "exit SP")
    if type(value.op) is not int or type(value.arch) is not int:
        raise StartupSyscallError("syscall exit metadata is malformed")
    if type(value.return_value) is not int or not -(1 << 63) <= value.return_value < (1 << 63):
        raise StartupSyscallError("syscall return value is malformed")
    if type(value.is_error) is not bool:
        raise StartupSyscallError("syscall error flag is malformed")
    return SyscallExit(*value)


def _stop(value: object, label: str) -> CollectorStopState:
    if type(value) is not CollectorStopState:
        raise StartupSyscallError(
            f"startup-syscall {label} has the wrong exact type"
        )
    _positive_uint64(value.tid, f"{label} TID")
    if value.tid > _MAX_TID:
        raise StartupSyscallError(f"startup-syscall {label} TID is out of range")
    _positive_uint64(value.rip, f"{label} RIP")
    _positive_uint64(value.rsp, f"{label} RSP")
    _positive_uint64(value.ssp, f"{label} SSP")
    return CollectorStopState(*value)


def _event_hash(
    previous: str,
    ordinal: int,
    rule: StartupSyscallRule,
    entry: SeccompEntry,
    exit_stop: SyscallExit,
) -> str:
    return hashlib.sha256(
        b"c-models-startup-syscall-event-v1\0"
        + bytes.fromhex(previous)
        + _canonical_bytes({
            "entry": list(entry[:-2]) + [list(entry.arguments), entry.ret_data],
            "exit": list(exit_stop),
            "ordinal": ordinal,
            "rule": list(rule),
        })
    ).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class StartupSyscallResult:
    """Terminal pure evidence; no live or verdict authority is granted."""

    policy_sha256: str
    transcript_sha256: str
    returning_syscall_count: int
    protected_start: CollectorStopState
    final_stop: CollectorStopState
    schema_version: int
    backend: str
    trace_options: int
    phase_site_sequence_contract_bound: bool
    startup_syscall_sequence_live_observed: bool
    protected_no_syscall_window_contract_bound: bool
    protected_no_syscall_window_live_observed: bool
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
        policy_sha256: str,
        transcript_sha256: str,
        protected_start: CollectorStopState,
        final_stop: CollectorStopState,
    ) -> None:
        if token is not _RESULT_TOKEN:
            raise TypeError("StartupSyscallResult is session-minted")
        values = {
            "policy_sha256": policy_sha256,
            "transcript_sha256": transcript_sha256,
            "returning_syscall_count": RETURNING_STARTUP_SYSCALLS,
            "protected_start": protected_start,
            "final_stop": final_stop,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "trace_options": TRACE_OPTIONS,
            "phase_site_sequence_contract_bound": True,
            "startup_syscall_sequence_live_observed": False,
            "protected_no_syscall_window_contract_bound": True,
            "protected_no_syscall_window_live_observed": False,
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
        raise TypeError("StartupSyscallResult cannot be serialized as authority")


@dataclass(frozen=True, slots=True, init=False)
class StartupSyscallSession:
    """O(1)-per-event phase FSM with a fail-closed protected window."""

    policy_sha256: str
    tid: int
    ordinal: int
    phase: str
    transcript_sha256: str
    _rules: tuple[StartupSyscallRule, ...] = field(repr=False, compare=False)
    _syscall_ips: tuple[int, ...] = field(repr=False, compare=False)
    _rules_identity: object = field(repr=False, compare=False)
    _syscall_ips_identity: object = field(repr=False, compare=False)
    _collector_snapshot_sha256: str = field(repr=False, compare=False)
    _policy_state_seal: tuple[object, ...] = field(repr=False, compare=False)
    _trace_tag: int = field(repr=False, compare=False)
    _protected_start_rip: int = field(repr=False, compare=False)
    _pending: SeccompEntry | None = field(repr=False, compare=False)
    _protected_start: CollectorStopState | None = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        policy: StartupSyscallPolicy,
        tid: int,
    ) -> None:
        if token is not _SESSION_TOKEN:
            raise TypeError("StartupSyscallSession is builder-minted")
        seed = hashlib.sha256(
            b"c-models-startup-syscall-session-v1\0"
            + bytes.fromhex(policy.policy_sha256)
            + tid.to_bytes(8, "big")
        ).hexdigest()
        owned_rules = tuple(
            StartupSyscallRule(*rule) for rule in policy.rules
        )
        owned_syscall_ips = tuple(policy.syscall_ips)
        policy_state_seal = (
            policy.policy_sha256,
            policy.collector_snapshot_sha256,
            policy.protected_start_rip,
            policy.trace_tag,
            id(owned_rules),
            id(owned_syscall_ips),
        )
        values = {
            "policy_sha256": policy.policy_sha256,
            "tid": tid,
            "ordinal": 0,
            "phase": "startup",
            "transcript_sha256": seed,
            "_rules": owned_rules,
            "_syscall_ips": owned_syscall_ips,
            "_rules_identity": owned_rules,
            "_syscall_ips_identity": owned_syscall_ips,
            "_collector_snapshot_sha256": policy.collector_snapshot_sha256,
            "_policy_state_seal": policy_state_seal,
            "_trace_tag": policy.trace_tag,
            "_protected_start_rip": policy.protected_start_rip,
            "_pending": None,
            "_protected_start": None,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self._require_state()

    def _require_state(self) -> None:
        try:
            expected_policy_state_seal = (
                self.policy_sha256,
                self._collector_snapshot_sha256,
                self._protected_start_rip,
                self._trace_tag,
                id(self._rules),
                id(self._syscall_ips),
            )
            protected_start_valid = self._protected_start is None or (
                type(self._protected_start.tid) is int
                and 0 < self._protected_start.tid <= _MAX_TID
                and type(self._protected_start.rip) is int
                and 0 < self._protected_start.rip <= _UINT64_MAX
                and type(self._protected_start.rsp) is int
                and 0 < self._protected_start.rsp <= _UINT64_MAX
                and type(self._protected_start.ssp) is int
                and 0 < self._protected_start.ssp <= _UINT64_MAX
            )
            valid = (
                type(self) is StartupSyscallSession
                and self._provenance is _SESSION_TOKEN
                and _SHA256_RE.fullmatch(self.policy_sha256) is not None
                and type(self.tid) is int
                and 0 < self.tid <= _MAX_TID
                and type(self.ordinal) is int
                and 0 <= self.ordinal <= RETURNING_STARTUP_SYSCALLS
                and self.phase in {"startup", "protected", "rejected", "finished"}
                and type(self.transcript_sha256) is str
                and _SHA256_RE.fullmatch(self.transcript_sha256) is not None
                and type(self._rules) is tuple
                and len(self._rules) == RETURNING_STARTUP_SYSCALLS
                and self._rules is self._rules_identity
                and type(self._syscall_ips) is tuple
                and len(self._syscall_ips) == len(self._rules)
                and self._syscall_ips is self._syscall_ips_identity
                and type(self._collector_snapshot_sha256) is str
                and _SHA256_RE.fullmatch(
                    self._collector_snapshot_sha256
                ) is not None
                and type(self._policy_state_seal) is tuple
                and self._policy_state_seal == expected_policy_state_seal
                and type(self._trace_tag) is int
                and 1 <= self._trace_tag <= 0xFFFF
                and type(self._protected_start_rip) is int
                and 0 < self._protected_start_rip <= _UINT64_MAX
                and (self._pending is None or type(self._pending) is SeccompEntry)
                and (
                    self._protected_start is None
                    or type(self._protected_start) is CollectorStopState
                )
                and protected_start_valid
                and (
                    (
                        self.phase == "startup"
                        and self._protected_start is None
                    )
                    or (
                        self.phase in {"protected", "finished"}
                        and self._protected_start is not None
                        and self.ordinal == RETURNING_STARTUP_SYSCALLS
                        and self._pending is None
                    )
                    or (self.phase == "rejected" and self._pending is None)
                )
            )
        except (
            AttributeError,
            StartupSyscallError,
            TypeError,
            ValueError,
        ):
            valid = False
        if not valid:
            raise StartupSyscallError("startup-syscall session state seal changed")

    def _reject(self, reason: str) -> NoReturn:
        object.__setattr__(self, "phase", "rejected")
        object.__setattr__(self, "_pending", None)
        raise StartupSyscallError(reason)

    def observe_seccomp_entry(self, value: SeccompEntry) -> None:
        """Accept only the next exact phase/site syscall entry."""
        self._require_state()
        if self.phase != "startup":
            self._reject("syscall observed outside the startup phase")
        if self._pending is not None:
            self._reject("prior startup syscall lacks an exit stop")
        if self.ordinal >= RETURNING_STARTUP_SYSCALLS:
            self._reject("startup syscall sequence exceeds 102 calls")
        try:
            entry = _entry(value)
        except StartupSyscallError as exc:
            self._reject(str(exc))
        rule = self._rules[self.ordinal]
        if (
            entry.tid != self.tid
            or entry.op != PTRACE_SYSCALL_INFO_SECCOMP
            or entry.arch != AUDIT_ARCH_X86_64
            or entry.instruction_pointer != self._syscall_ips[self.ordinal]
            or entry.syscall_number != rule.syscall_number
            or entry.ret_data != self._trace_tag
        ):
            self._reject("seccomp entry differs from the phase/site rule")
        object.__setattr__(self, "_pending", entry)

    def observe_syscall_exit(self, value: SyscallExit) -> None:
        """Pair one exact syscall-exit stop with the pending entry."""
        self._require_state()
        if self.phase != "startup" or self._pending is None:
            self._reject("syscall exit lacks one pending startup entry")
        try:
            exit_stop = _exit(value)
        except StartupSyscallError as exc:
            self._reject(str(exc))
        entry = self._pending
        rule = self._rules[self.ordinal]
        expected_error = rule.expected_errno
        if (
            exit_stop.tid != entry.tid
            or exit_stop.op != PTRACE_SYSCALL_INFO_EXIT
            or exit_stop.arch != entry.arch
            or exit_stop.instruction_pointer != entry.instruction_pointer
            or exit_stop.stack_pointer != entry.stack_pointer
            or (
                expected_error is None
                and exit_stop.is_error is not False
            )
            or (
                expected_error is not None
                and (
                    exit_stop.is_error is not True
                    or exit_stop.return_value != -expected_error
                )
            )
        ):
            self._reject("syscall exit differs from its seccomp entry or rule")
        next_hash = _event_hash(
            self.transcript_sha256,
            self.ordinal,
            rule,
            entry,
            exit_stop,
        )
        object.__setattr__(self, "ordinal", self.ordinal + 1)
        object.__setattr__(self, "transcript_sha256", next_hash)
        object.__setattr__(self, "_pending", None)
        self._require_state()

    def enter_protected_window(self, stop: CollectorStopState) -> None:
        """Close startup only at the exact protected candidate block."""
        self._require_state()
        try:
            stop = _stop(stop, "protected-window stop")
        except StartupSyscallError as exc:
            self._reject(str(exc))
        if (
            self.phase != "startup"
            or self.ordinal != RETURNING_STARTUP_SYSCALLS
            or self._pending is not None
            or stop.tid != self.tid
            or stop.rip != self._protected_start_rip
        ):
            self._reject("protected window began before the exact startup terminal")
        object.__setattr__(self, "phase", "protected")
        object.__setattr__(self, "_protected_start", stop)
        self._require_state()

    def finish(self, final_stop: CollectorStopState) -> StartupSyscallResult:
        """Finish only after a syscall-free protected interval."""
        self._require_state()
        try:
            final_stop = _stop(final_stop, "protected final stop")
        except StartupSyscallError as exc:
            self._reject(str(exc))
        if (
            self.phase != "protected"
            or self._protected_start is None
            or self._pending is not None
            or final_stop.tid != self.tid
        ):
            self._reject("protected window is incomplete")
        result = StartupSyscallResult(
            _RESULT_TOKEN,
            policy_sha256=self.policy_sha256,
            transcript_sha256=self.transcript_sha256,
            protected_start=self._protected_start,
            final_stop=final_stop,
        )
        object.__setattr__(self, "phase", "finished")
        return result

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("StartupSyscallSession cannot be serialized as authority")


def begin_startup_syscall_session(
    policy: StartupSyscallPolicy,
    *,
    tid: int,
) -> StartupSyscallSession:
    """Mint one detached O(1)-per-event session from an exact policy."""
    if type(policy) is not StartupSyscallPolicy:
        raise TypeError("startup-syscall session needs an exact policy")
    policy._require_state()
    tid = _positive_uint64(tid, "session TID")
    if tid > _MAX_TID:
        raise StartupSyscallError("startup-syscall session TID is out of range")
    return StartupSyscallSession(_SESSION_TOKEN, policy=policy, tid=tid)
