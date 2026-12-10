"""Pure default-off Phase-1D2 host adapter for Phase-1C contracts.

This module parses one bounded line protocol and drives only the pure
``forward_edge_live_parent`` API.  It launches no process, owns no operating-
system tracing primitive, changes no verifier result, and grants no verdict authority.
Its transport is trusted to honor the supplied absolute deadline.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import sys
import time
from typing import Callable, NamedTuple, Protocol

from . import forward_edge_collector_session as _collector_session_module
from . import forward_edge_collector_trace as _collector_trace_module
from . import forward_edge_live_decoder as _live_decoder_module
from . import forward_edge_pre_root_syscall as _pre_root_syscall_module
from . import (
    forward_edge_pre_root_interposition as _pre_root_interposition_module,
)
from . import (
    forward_edge_ordinary_plt_slot_census as _ordinary_plt_slot_census_module,
)
from . import (
    forward_edge_dynamic_plt_slot_trace as _dynamic_plt_slot_trace_module,
)
from . import (
    forward_edge_ordinary_plt_slot_protection as _ordinary_plt_protection_module,
)
from . import (
    forward_edge_ordinary_plt_slot_immutability as _ordinary_plt_immutability_module,
)
from . import (
    forward_edge_missing_rip_resolver_terminal as _resolver_terminal_module,
)
from . import (
    forward_edge_missing_rip_resolver_terminal_immutability as _resolver_terminal_immutability_module,
)
from . import (
    forward_edge_nonzero_addend_terminal as _nonzero_terminal_module,
)
from . import (
    forward_edge_nonzero_addend_terminal_immutability as _nonzero_terminal_immutability_module,
)
from . import forward_edge_glob_dat_terminal as _glob_dat_terminal_module
from . import forward_edge_startup_singleton_rule as _startup_singleton_module
from . import forward_edge_lazy_jump_slot_rule as _lazy_jump_slot_module
from . import (
    forward_edge_loader_relro_hook_plan as _loader_relro_hook_module,
)
from . import (
    forward_edge_relocation_absent_terminal_zero_plan
    as _terminal_zero_callback_module,
)
from . import (
    forward_edge_lazy_jump_slot_terminal_immutability as _lazy_jump_slot_terminal_module,
)
from . import (
    forward_edge_missing_rip_pre_relocation_boundary as _pre_relocation_boundary_module,
)
from . import (
    forward_edge_missing_rip_resolver_causality_trace as _resolver_causality_trace_module,
)
from . import (
    forward_edge_asan_interceptor_writer_plan as _asan_writer_plan_module,
)
from . import (
    forward_edge_asan_interceptor_write_protocol
    as _asan_write_protocol_module,
)
from . import forward_edge_asan_counted_loop as _asan_counted_loop_module
from . import (
    forward_edge_asan_loader_entry_block as _asan_loader_entry_block_module,
)
from . import forward_edge_asan_observed_cycle as _asan_observed_cycle_module
from . import forward_edge_confined_application as _confined_application_module
from . import forward_edge_runtime_block_index as _runtime_block_index_module
from . import forward_edge_runtime_relocations as _runtime_relocations_module
from . import (
    forward_edge_runtime_resolver_candidates as _runtime_resolver_candidates_module,
)
from . import forward_edge_startup_syscall as _startup_syscall_module
from . import forward_edge_typed_collector_trace as _typed_trace_module
from . import forward_edge_zero_syscall_session as _zero_session_module

from .forward_edge_live_parent import (
    LiveParentError,
    LiveParentPlan,
    RuntimeExecutable,
    RuntimeEnvironmentEvidence,
    RuntimeEnvironmentSeal,
    RuntimeCredentials,
    RuntimeFd,
    RuntimeMap,
    RuntimeSnapshot,
    TraceStop,
    attest_launcher,
    attest_next_block,
    begin_trace_attestation,
    bind_runtime_snapshot,
    complete_trace_step,
    runtime_snapshot_digest,
    validate_ordered_startup_transitions,
    validate_outer_call_transition,
    validate_bound_trace,
    _bind_runtime_environment_seal,
    _live_object_policy_is_eager,
    _mint_runtime_environment_seal,
)
from .forward_edge_object_closure import ClosureObject
from .forward_edge_live_object_policy import LiveObjectPolicy
from .forward_edge_ordered_startup import (
    MainEntryAnchor,
    OrderedStartupPolicy,
    OrderedStartupTransition,
)
from .forward_edge_protected_confinement import SingleTaskTopology
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
    RuntimeWritableFd,
    validate_runtime_object_bijection,
)
from .forward_edge_trace_model import TraceEntry, TraceVerdict


ASAN_WRITER_WRITE_TRAP_CODES = (
    _asan_writer_plan_module.ASAN_WRITER_WRITE_TRAP_CODES
)

_LEGACY_VERSION = "v3c1"
_OBJECT_VERSION = "v4c1"
_EAGER_OBJECT_VERSION = "v4e1"
_STARTUP_VERSION = "v5c1"
_DECODER_VERSION = "v5d1"
_COLLECTOR_ROOT_VERSION = "v5d8b"
_COLLECTOR_STARTUP_VERSION = "v5d8c"
_COLLECTOR_MAIN_VERSION = "v5d8d"
_COLLECTOR_SYSCALL_VERSION = "v5d8e"
_COLLECTOR_ZERO_SESSION_VERSION = "v5d8f"
_COLLECTOR_CURRENT_RUN_ZERO_SESSION_VERSION = "v5d8g"
_COLLECTOR_TYPED_VERSION = "v5d8h"
_DYNAMIC_PLT_LIVE_VERSION = "v5d9a"
_DYNAMIC_PLT_INTERPOSITION_VERSION = "v5d9b"
_DYNAMIC_PLT_PROTECTION_VERSION = "v5d9c"
_RESOLVER_SLOT_MONITOR_VERSION = "v5d9d"
_PRE_RELOCATION_BOUNDARY_VERSION = "v5d9e"
_RESOLVER_CAUSALITY_TRACE_VERSION = "v5d9f"
_NONZERO_ADDEND_SLOT_MONITOR_VERSION = "v5d9g"
_GLOB_DAT_TERMINAL_SLOT_MONITOR_VERSION = "v5d9h"
_STARTUP_SINGLETON_SLOT_MONITOR_VERSION = "v5d9i"
_LAZY_JUMP_SLOT_MONITOR_VERSION = "v5d9j"
_LOADER_RELRO_HOOK_MONITOR_VERSION = "v5d9k"
_TERMINAL_ZERO_CALLBACK_MONITOR_VERSION = "v5d9l"
_ASAN_WRITER_MONITOR_VERSION = "v5d9m"
_ASAN_WRITE_PROTOCOL_VERSION = "v5d9r"
# Retained for callers/tests which inspect the legacy protocol literal.
_VERSION = _LEGACY_VERSION
_NONCE_RE = re.compile(r"[0-9a-f]{32}\Z")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_SEQUENCE_RE = re.compile(r"[0-9a-f]{16}\Z")
_UINT_RE = re.compile(r"(?:0|[1-9a-f][0-9a-f]{0,15})\Z")
_HEX_BYTES_RE = re.compile(r"(?:[0-9a-f]{2})*\Z")
_KERNEL_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,127}\Z")
_MAX_UINT64 = (1 << 64) - 1
_MAX_FRAME_BYTES = 16 * 1024
_MAX_WIRE_BYTES = 192 * 1024 * 1024
_MAX_ASAN_WRITE_STOPS = 400_000
_MAX_ASAN_WRITE_WIRE_BYTES = 4 * 1024 * 1024 * 1024


def _asan_extension_version(
    asan_writer_monitor_plan: object | None,
    write_resolver_enabled: bool,
) -> str | None:
    """Select the exact outer wire version for the ASan extension layer."""
    if write_resolver_enabled:
        if asan_writer_monitor_plan is None:
            raise ValueError("ASan write protocol requires its monitor plan")
        return _ASAN_WRITE_PROTOCOL_VERSION
    if asan_writer_monitor_plan is not None:
        return _ASAN_WRITER_MONITOR_VERSION
    return None
_MAX_FRAMES = 500_000
_MAX_ASAN_WRITE_FRAMES = _MAX_FRAMES + 2 * _MAX_ASAN_WRITE_STOPS
_MAX_MAPS = 4_096
_MAX_TIDS = 256
_MAX_FDS = 4_096
_MAX_OBJECTS = 64
_MAX_TEXT_BYTES = 4_096
_MAX_SNAPSHOT_WIRE_BYTES = 16 * 1024 * 1024
_MAX_READ_BYTES = 4_096
_MAX_MEMORY_BYTES = 64 * 1024 * 1024
_MAX_TRACE_STEPS = 100_000
# One typed dependent step can consume ten ordered frames: register request/
# response, two independently checked word reads, one code read, and resume/
# stop.  Keep the opt-in bridge below the shared frame ceiling in that worst
# case rather than relying on an average-path estimate.
_TYPED_FIXED_FRAMES = 8
_TYPED_FRAMES_PER_STEP = 10
_TYPED_FIXED_MEMORY_BYTES = _MAX_READ_BYTES
_TYPED_MEMORY_BYTES_PER_STEP = _MAX_READ_BYTES + 16
_TYPED_FIXED_WIRE_BYTES = _TYPED_FIXED_FRAMES * _MAX_FRAME_BYTES
_TYPED_WIRE_BYTES_PER_STEP = _TYPED_FRAMES_PER_STEP * _MAX_FRAME_BYTES
_MAX_TYPED_PREFLIGHT_STATES = 4_096
_MAX_TYPED_TRACE_STEPS = min(
    (_MAX_FRAMES - _TYPED_FIXED_FRAMES) // _TYPED_FRAMES_PER_STEP,
    (_MAX_WIRE_BYTES - _TYPED_FIXED_WIRE_BYTES)
    // _TYPED_WIRE_BYTES_PER_STEP,
    (_MAX_MEMORY_BYTES - _TYPED_FIXED_MEMORY_BYTES)
    // _TYPED_MEMORY_BYTES_PER_STEP,
    _MAX_TRACE_STEPS,
)
_BOOTSTRAP_SYSCALLS = 28
_MAX_TIMEOUT_SECONDS = 60.0
_EXTENDED_DIAGNOSTIC_TIMEOUT_SECONDS = 600.0
_ASAN_WRITER_DIAGNOSTIC_TIMEOUT_SECONDS = 10800.0
_MAX_SECCOMP_FILTERS = 64
_LEGACY_PARENT_CAPABILITIES = (1 << 2) | (1 << 5) | (1 << 19)
_OBJECT_PARENT_CAPABILITIES = _LEGACY_PARENT_CAPABILITIES | (1 << 40)
_ABORT_REASON_HEX = "70726f746f636f6c5f6572726f72"


class LiveTraceTransportError(RuntimeError):
    """Wire or Phase-1C evidence cannot support a fail-closed trace."""


def _maximum_transport_timeout_seconds(
    *, extended_diagnostic_timeout: bool, asan_writer_monitoring: bool
) -> float:
    if (
        type(extended_diagnostic_timeout) is not bool
        or type(asan_writer_monitoring) is not bool
    ):
        raise ValueError("transport timeout selectors must be exactly bool")
    if asan_writer_monitoring:
        return _ASAN_WRITER_DIAGNOSTIC_TIMEOUT_SECONDS
    if extended_diagnostic_timeout:
        return _EXTENDED_DIAGNOSTIC_TIMEOUT_SECONDS
    return _MAX_TIMEOUT_SECONDS


@dataclass(frozen=True, slots=True)
class ZeroSyscallSessionInputs:
    """Previously authenticated D8H inputs for one live I3Q session."""

    trace_all_launcher_sha256: str
    pre_root_policy_sha256: str
    pre_root_policy_match_sha256: str
    calibration_zero_observation_sha256: str

    def __post_init__(self) -> None:
        if any(
            type(value) is not str or _DIGEST_RE.fullmatch(value) is None
            for value in (
                self.trace_all_launcher_sha256,
                self.pre_root_policy_sha256,
                self.pre_root_policy_match_sha256,
                self.calibration_zero_observation_sha256,
            )
        ):
            raise ValueError("zero-session D8H inputs must be lowercase SHA-256")

    def attest_trace_all_launcher(self, launcher_sha256: str) -> None:
        """Reject cross-splicing the D8H inputs onto another launcher."""
        if (
            type(launcher_sha256) is not str
            or _DIGEST_RE.fullmatch(launcher_sha256) is None
            or launcher_sha256 != self.trace_all_launcher_sha256
        ):
            raise ValueError("zero-session trace-all launcher digest differs")


@dataclass(frozen=True, slots=True)
class CurrentRunZeroSyscallSessionInputs:
    """Pinned inputs whose D8H match must be minted by this stopped run."""

    trace_all_launcher_sha256: str
    pre_root_policy: object
    calibration_zero_observation_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.trace_all_launcher_sha256) is not str
            or _DIGEST_RE.fullmatch(self.trace_all_launcher_sha256) is None
            or type(self.calibration_zero_observation_sha256) is not str
            or _DIGEST_RE.fullmatch(self.calibration_zero_observation_sha256)
            is None
            or type(self.pre_root_policy)
            is not _pre_root_syscall_module.PreRootSyscallPolicy
        ):
            raise ValueError("current-run zero-session inputs are malformed")
        payload = self.pre_root_policy.payload()
        if (
            payload.get("trace_all_launcher_sha256")
            != self.trace_all_launcher_sha256
            or self.pre_root_policy.non_authoritative is not True
            or self.pre_root_policy.verifier_authority is not False
            or self.pre_root_policy.rollout_authority is not False
        ):
            raise ValueError("current-run zero-session policy binding differs")

    def attest_trace_all_launcher(self, launcher_sha256: str) -> None:
        """Reject cross-splicing the current-run D8H policy onto a launcher."""
        if (
            type(launcher_sha256) is not str
            or _DIGEST_RE.fullmatch(launcher_sha256) is None
            or launcher_sha256 != self.trace_all_launcher_sha256
        ):
            raise ValueError("current-run trace-all launcher digest differs")


@dataclass(frozen=True, slots=True)
class LiveTraceCleanupEvidence:
    """Terminal parent-owned tracee cleanup facts from one DONE frame."""

    pidfd_kill_used: bool
    tracee_reaped: bool
    proc_absent: bool
    waitable_tracees_drained: bool

    def __post_init__(self) -> None:
        if any(
            type(value) is not bool or not value
            for value in (
                self.pidfd_kill_used,
                self.tracee_reaped,
                self.proc_absent,
                self.waitable_tracees_drained,
            )
        ):
            raise ValueError("live trace cleanup evidence must be exactly true")


@dataclass(frozen=True, slots=True)
class TypedCollectorHostBridgeResult:
    """One parent-driven v5d8h transcript with no verdict authority."""

    snapshot_sha256: str
    session_binding_sha256: str
    parent_pid: int
    parent_start_time_ticks: int
    transitions: tuple[object, ...]
    replay_evidence: tuple[TypedCollectorStepReplayEvidence, ...]
    terminal_live_bytes: bytes
    trace_result: object
    singleblock_count: int
    singlestep_count: int
    cleanup_evidence: LiveTraceCleanupEvidence
    parent_transport_bound: bool = True
    gap_free_history: bool = False
    confinement_complete: bool = False
    non_authoritative: bool = True
    verifier_authority: bool = False
    rollout_authority: bool = False


@dataclass(frozen=True, slots=True)
class TypedCollectorStepReplayEvidence:
    """Exact parent observations needed to replay one typed transition."""

    capture_token: str
    request: object
    instruction_input: object | None
    live_bytes: bytes
    capture_word_reads: tuple[tuple[int, int], ...]
    prepare_word_reads: tuple[tuple[int, int], ...]
    observation: object
    post_word_reads: tuple[tuple[int, int], ...]
    resume_mode: str
    stop_signal: int = 5
    siginfo_code: int = 2
    ptrace_event: int = 0

    def __post_init__(self) -> None:
        word_tables = (
            self.capture_word_reads,
            self.prepare_word_reads,
            self.post_word_reads,
        )
        if (
            type(self.capture_token) is not str
            or _NONCE_RE.fullmatch(self.capture_token) is None
            or type(self.request)
            is not _typed_trace_module.TypedCollectorInputRequest
            or (
                self.instruction_input is not None
                and type(self.instruction_input)
                is not _typed_trace_module.TypedCollectorInstructionInput
            )
            or type(self.live_bytes) is not bytes
            or not 0 < len(self.live_bytes) <= _MAX_READ_BYTES
            or type(self.observation)
            is not _typed_trace_module.TypedCollectorPostObservation
            or self.resume_mode not in {
                _typed_trace_module.RESUME_SINGLE_BLOCK,
                _typed_trace_module.RESUME_SINGLE_STEP,
            }
            or self.resume_mode != self.request.resume_mode
            or any(
                type(table) is not tuple
                or len(table) > 2
                or any(
                    type(row) is not tuple
                    or len(row) != 2
                    or type(row[0]) is not int
                    or not 0 < row[0] <= _MAX_UINT64
                    or type(row[1]) is not int
                    or not 0 <= row[1] <= _MAX_UINT64
                    for row in table
                )
                for table in word_tables
            )
            or sum(len(table) for table in word_tables) > 2
            or self.stop_signal != 5
            or self.siginfo_code != 2
            or self.ptrace_event != 0
        ):
            raise ValueError("typed collector replay evidence is malformed")
        if self.request.memory_required:
            row = self.instruction_input
            if (
                type(row) is not _typed_trace_module.TypedCollectorInstructionInput
                or self.capture_word_reads
                != ((row.memory_address, row.memory_value),)
            ):
                raise ValueError(
                    "typed collector replay memory capture differs from input"
                )
        elif self.capture_word_reads:
            raise ValueError(
                "typed collector input-free replay gained capture words"
            )


_TYPED_GPR_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
_TYPED_SESSION_DOMAIN = b"c-models-typed-collector-live-transport-v1\0"


class _TypedParentRegisters(NamedTuple):
    tid: int
    rip: int
    rsp: int
    ssp: int
    ssp_available: bool
    gprs: tuple[int, ...]

    def register(self, name: str) -> int:
        if type(name) is not str or name not in _TYPED_GPR_NAMES:
            raise LiveTraceTransportError(
                "typed collector requested an unsupported register"
            )
        return self.gprs[_TYPED_GPR_NAMES.index(name)]


@dataclass(frozen=True, slots=True)
class LiveDecoderRootAnchor:
    """Exact root-entry stop held fixed across the v5d1/v5d8b handshake."""

    tid: int
    rip: int
    rsp: int
    ssp: int
    rbp: int
    libc_load_bias: int
    root_block_sha256: str
    ordered_startup_policy_sha256: str

    def __post_init__(self) -> None:
        for value, label, allow_zero in (
            (self.tid, "tid", False),
            (self.rip, "rip", False),
            (self.rsp, "rsp", False),
            (self.ssp, "ssp", False),
            (self.rbp, "rbp", True),
            (self.libc_load_bias, "libc_load_bias", False),
        ):
            if (
                type(value) is not int
                or not 0 <= value <= _MAX_UINT64
                or (not allow_zero and value == 0)
            ):
                raise ValueError(f"decoder root {label} is not uint64")
        for value, label in (
            (self.root_block_sha256, "root block"),
            (self.ordered_startup_policy_sha256, "startup policy"),
        ):
            if not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
                raise ValueError(f"decoder root {label} digest is malformed")


@dataclass(frozen=True, slots=True)
class LiveTraceTransportResult:
    """Local verdict plus exact supervisor and candidate credential evidence."""

    verdict: TraceVerdict
    supervisor_credentials: RuntimeCredentials
    candidate_credentials: RuntimeCredentials
    outer_call_transition: TraceEntry
    cleanup_evidence: LiveTraceCleanupEvidence
    object_seal: RuntimeObjectSeal | None = None
    environment_seal: RuntimeEnvironmentSeal | None = None
    startup_transition: OrderedStartupTransition | None = None
    main_entry_anchor: MainEntryAnchor | None = None
    decoder_root_anchor: LiveDecoderRootAnchor | None = None
    decoder_root_object_seal: RuntimeObjectSeal | None = None
    runtime_relocation_state: object | None = None
    decoder_seal: object | None = None
    decoder_libc_main_call: TraceEntry | None = None
    trusted_entry_transition: TraceEntry | None = None
    final_candidate_stop: TraceStop | None = None
    collector_snapshot: object | None = None
    collector_root_transition: object | None = None
    collector_startup_transitions: tuple[object, ...] | None = None
    collector_replay_evidence: tuple[CollectorStepReplayEvidence, ...] | None = None
    collector_transcript_sha256: str | None = None
    zero_syscall_session_contract: object | None = None
    zero_syscall_session_inputs: object | None = None
    zero_syscall_parent_pid: int | None = None
    zero_syscall_parent_start_time_ticks: int | None = None
    startup_syscall_policy: object | None = None
    startup_syscall_result: object | None = None
    bootstrap_syscall_count: int = 0
    bootstrap_syscall_sequence_live_observed: bool = False
    bootstrap_syscall_sites_bound: bool = False
    startup_syscall_sequence_live_observed: bool = False
    protected_no_syscall_window_live_observed: bool = False
    collector_max_steps: int = 0
    ordinary_plt_slot_protection_plan: object | None = field(
        default=None,
        kw_only=True,
    )
    ordinary_plt_slot_immutability_evidence: object | None = field(
        default=None,
        kw_only=True,
    )
    decoder_root_environment_seal: RuntimeEnvironmentSeal | None = None
    runtime_resolver_candidate_inventory: object | None = None
    ordinary_plt_slot_census: object | None = None
    dynamic_plt_slot_plan_inventory: object | None = None
    dynamic_plt_live_bridge_result: object | None = None
    pre_root_interposition_inventory: object | None = None


@dataclass(frozen=True, slots=True)
class OrdinaryPltProtectionTransportResult:
    """Early terminal decoder-root result after kill-all installation."""

    supervisor_credentials: RuntimeCredentials
    candidate_credentials: RuntimeCredentials
    decoder_root_anchor: LiveDecoderRootAnchor
    decoder_root_object_seal: RuntimeObjectSeal
    decoder_root_environment_seal: RuntimeEnvironmentSeal
    runtime_relocation_state: object
    runtime_resolver_candidate_inventory: object
    ordinary_plt_slot_census: object
    pre_root_interposition_inventory: object
    dynamic_plt_slot_plan_inventory: object
    dynamic_plt_live_bridge_result: object
    ordinary_plt_slot_protection_plan: object
    ordinary_plt_slot_immutability_evidence: object
    resolver_terminal_monitor_plan: object | None
    resolver_terminal_immutability_evidence: object | None
    nonzero_addend_terminal_monitor_plan: object | None
    nonzero_addend_terminal_pre_observations: tuple[object, ...] | None
    nonzero_addend_terminal_post_observations: tuple[object, ...] | None
    glob_dat_terminal_monitor_plan: object | None
    glob_dat_terminal_pre_observations: tuple[object, ...] | None
    glob_dat_terminal_post_observations: tuple[object, ...] | None
    startup_singleton_monitor_plan: object | None
    startup_singleton_pre_observations: tuple[object, ...] | None
    startup_singleton_post_observations: tuple[object, ...] | None
    lazy_jump_slot_monitor_plan: object | None
    lazy_jump_slot_pre_observations: tuple[object, ...] | None
    lazy_jump_slot_post_observations: tuple[object, ...] | None
    loader_relro_hook_post_filter_proof: object | None
    terminal_zero_root_observation: object | None
    terminal_zero_callback_post_filter_proof: object | None
    pre_relocation_boundary_evidence: object | None
    resolver_causality_trace_evidence: object | None
    asan_writer_runtime_observations: (
        tuple[AsanWriterRuntimeObservation, ...] | None
    )
    decoder_seal: object
    cleanup_evidence: LiveTraceCleanupEvidence


def _runtime_relocation_uses_exact_root_seal(
    state: object,
    root_seal: RuntimeObjectSeal,
) -> bool:
    """Return true only for the binder's retained exact root-seal object."""
    inputs = getattr(state, "_inputs", None)
    return (
        type(state) is _runtime_relocations_module.RuntimeRelocationState
        and type(root_seal) is RuntimeObjectSeal
        and type(inputs) is _runtime_relocations_module._StaticInputs
        and inputs.runtime_seal is root_seal
    )


@dataclass(frozen=True, slots=True)
class CollectorStepReplayEvidence:
    """Bounded live bytes and word reads needed to replay one D8A step."""

    live_bytes: bytes
    word_reads: tuple[tuple[int, int], ...]
    stop_kind: str = "singleblock"
    stop_signal: int = 5
    siginfo_code: int = 2

    def __post_init__(self) -> None:
        if (
            type(self.live_bytes) is not bytes
            or not 0 < len(self.live_bytes) <= _MAX_READ_BYTES
            or type(self.word_reads) is not tuple
            or len(self.word_reads) > 2
            or any(
                type(row) is not tuple
                or len(row) != 2
                or any(
                    type(value) is not int
                    or not 0 < value <= _MAX_UINT64
                    for value in row
                )
                for row in self.word_reads
            )
            or self.stop_kind != "singleblock"
            or self.stop_signal != 5
            or self.siginfo_code != 2
        ):
            raise ValueError("collector replay evidence is malformed")


@dataclass(frozen=True, slots=True)
class _MapFileEvidence:
    map_index: int
    object_index: int
    descriptor_number: int
    device: str
    inode: int
    size: int
    sha256: str


class LiveTraceLineTransport(Protocol):
    """One trusted deadline-aware, newline-frame transport."""

    def read_line(self, deadline: float) -> bytes:
        """Read exactly one newline-terminated frame before ``deadline``."""

    def write(self, payload: bytes, deadline: float) -> None:
        """Write all bytes in one frame before ``deadline``."""


def _canonical_uint(
    text: str,
    label: str,
    *,
    minimum: int = 0,
    maximum: int = _MAX_UINT64,
) -> int:
    if _UINT_RE.fullmatch(text) is None:
        raise LiveTraceTransportError(f"{label} is not canonical lowercase hex")
    value = int(text, 16)
    if not minimum <= value <= maximum:
        raise LiveTraceTransportError(f"{label} exceeds its hard capacity")
    return value


def _uint(value: int) -> str:
    if type(value) is not int or not 0 <= value <= _MAX_UINT64:
        raise LiveTraceTransportError("outbound integer is not uint64")
    return f"{value:x}"


def _signed_int64(text: str, label: str) -> int:
    """Decode one canonical uint64 wire word as signed two's-complement."""
    raw = _canonical_uint(text, label)
    return raw if raw < (1 << 63) else raw - (1 << 64)


def _digest(text: str, label: str) -> str:
    if _DIGEST_RE.fullmatch(text) is None:
        raise LiveTraceTransportError(
            f"{label} must be canonical lowercase SHA-256"
        )
    return text


def _decode_hex_bytes(
    text: str,
    label: str,
    *,
    maximum: int,
) -> bytes:
    if _HEX_BYTES_RE.fullmatch(text) is None:
        raise LiveTraceTransportError(f"{label} is not canonical lowercase hex")
    if len(text) // 2 > maximum:
        raise LiveTraceTransportError(f"{label} exceeds hard byte capacity")
    return bytes.fromhex(text)


def _decode_text(
    text: str,
    label: str,
    *,
    allow_empty: bool = False,
) -> str:
    raw = _decode_hex_bytes(text, label, maximum=_MAX_TEXT_BYTES)
    if not raw and not allow_empty:
        raise LiveTraceTransportError(f"{label} must not be empty")
    try:
        value = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise LiveTraceTransportError(f"{label} is not valid UTF-8") from exc
    if value.encode("utf-8").hex() != text:
        raise LiveTraceTransportError(f"{label} text encoding is not canonical")
    return value


class _Driver:
    def __init__(
        self,
        transport: LiveTraceLineTransport,
        *,
        nonce: str,
        plan_sha256: str,
        version: str,
        deadline: float,
        clock: Callable[[], float],
        decoder_deadline_monotonic: float | None = None,
    ) -> None:
        self.transport = transport
        self.nonce = nonce
        self.plan_sha256 = plan_sha256
        self.version = version
        self.deadline = deadline
        self.clock = clock
        self._decoder_deadline_monotonic = decoder_deadline_monotonic
        self.sequence = 0
        self.frames = 0
        self.wire_bytes = 0
        self.max_wire_bytes = (
            _MAX_ASAN_WRITE_WIRE_BYTES
            if version == _ASAN_WRITE_PROTOCOL_VERSION
            else _MAX_WIRE_BYTES
        )
        self.max_frames = (
            _MAX_ASAN_WRITE_FRAMES
            if version == _ASAN_WRITE_PROTOCOL_VERSION
            else _MAX_FRAMES
        )
        self.interleaved_write_stops = 0
        self.memory_bytes = 0
        self.object_bytes = 0
        self.resume_commands = 0
        self.abort_attempted = False
        self.poisoned = False
        self.observed_cycle_unavailable_reason: str | None = None
        self.interleaved_write_stop: (
            Callable[[tuple[str, ...]], None] | None
        ) = None

    def _check_deadline(self) -> None:
        now = self.clock()
        if (
            isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not math.isfinite(float(now))
        ):
            raise LiveTraceTransportError("transport clock is invalid")
        if float(now) >= self.deadline:
            raise LiveTraceTransportError("live transport deadline expired")

    def decoder_deadline(self) -> float:
        """Convert the remaining transport budget to system monotonic time."""
        if self._decoder_deadline_monotonic is not None:
            self._check_deadline()
            if (
                isinstance(self._decoder_deadline_monotonic, bool)
                or not isinstance(self._decoder_deadline_monotonic, (int, float))
                or not math.isfinite(float(self._decoder_deadline_monotonic))
                or time.monotonic() >= float(self._decoder_deadline_monotonic)
            ):
                raise LiveTraceTransportError("decoder deadline expired")
            return self._decoder_deadline_monotonic
        now = self.clock()
        if (
            isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not math.isfinite(float(now))
        ):
            raise LiveTraceTransportError("transport clock is invalid")
        remaining = self.deadline - float(now)
        if remaining <= 0:
            raise LiveTraceTransportError("live transport deadline expired")
        system_deadline = time.monotonic() + remaining
        if not math.isfinite(system_deadline):
            raise LiveTraceTransportError("decoder deadline is invalid")
        self._decoder_deadline_monotonic = system_deadline
        return system_deadline

    def _charge(self, size: int) -> None:
        self.frames += 1
        self.wire_bytes += size
        if self.frames > self.max_frames:
            raise LiveTraceTransportError("wire frame capacity exceeded")
        if self.wire_bytes > self.max_wire_bytes:
            raise LiveTraceTransportError("wire byte capacity exceeded")

    def _header(self, kind: str) -> tuple[str, ...]:
        if self.sequence > _MAX_UINT64:
            raise LiveTraceTransportError("wire sequence exhausted")
        return (
            kind,
            self.version,
            self.nonce,
            self.plan_sha256,
            f"{self.sequence:016x}",
        )

    def _read_frame(self) -> tuple[str, tuple[str, ...]]:
        if self.poisoned:
            raise LiveTraceTransportError("transport is poisoned")
        self._check_deadline()
        raw = self.transport.read_line(self.deadline)
        self._check_deadline()
        if not isinstance(raw, bytes):
            raise LiveTraceTransportError("transport frame must be bytes")
        if (
            not raw
            or len(raw) > _MAX_FRAME_BYTES
            or not raw.endswith(b"\n")
            or raw.count(b"\n") != 1
            or b"\r" in raw
            or b"\x00" in raw
        ):
            raise LiveTraceTransportError("transport frame shape exceeds bounds")
        self._charge(len(raw))
        try:
            fields = raw[:-1].decode("ascii", "strict").split("\t")
        except UnicodeDecodeError as exc:
            raise LiveTraceTransportError("transport frame is not ASCII") from exc
        if len(fields) < 5:
            raise LiveTraceTransportError("transport frame lacks one header")
        kind = fields[0]
        if not kind or not all(0x21 <= ord(char) <= 0x7E for char in kind):
            raise LiveTraceTransportError("transport frame kind is malformed")
        self._validate_header(fields[1:5])
        self.sequence += 1
        return kind, tuple(fields[5:])

    def read(self, kind: str, field_count: int) -> tuple[str, ...]:
        while True:
            received, fields = self._read_frame()
            if (
                received == "WRITE_BLOCK_STOP"
                and kind != "WRITE_BLOCK_STOP"
                and self.interleaved_write_stop is not None
            ):
                self.interleaved_write_stops += 1
                if self.interleaved_write_stops > _MAX_ASAN_WRITE_STOPS:
                    raise LiveTraceTransportError(
                        "ASan write-stop capacity exceeded"
                    )
                self.interleaved_write_stop(fields)
                continue
            break
        if received != kind:
            raise LiveTraceTransportError(
                f"expected {kind}, received {received}"
            )
        if len(fields) != field_count:
            raise LiveTraceTransportError(f"{kind} field count mismatch")
        return fields

    def read_one_of(
        self,
        expected: tuple[tuple[str, int], ...],
    ) -> tuple[str, tuple[str, ...]]:
        """Read one exact frame from a small caller-owned variant set."""
        if (
            type(expected) is not tuple
            or not expected
            or len(expected) > 4
            or any(
                type(row) is not tuple
                or len(row) != 2
                or type(row[0]) is not str
                or not row[0]
                or type(row[1]) is not int
                or row[1] < 0
                for row in expected
            )
            or len({row[0] for row in expected}) != len(expected)
        ):
            raise LiveTraceTransportError("expected frame set is malformed")
        received, fields = self._read_frame()
        counts = dict(expected)
        if received not in counts:
            raise LiveTraceTransportError(
                "expected " + "/".join(counts) + f", received {received}"
            )
        if len(fields) != counts[received]:
            raise LiveTraceTransportError(
                f"{received} field count mismatch"
            )
        return received, fields

    def _validate_header(self, fields: list[str]) -> None:
        version, nonce, plan_sha256, sequence = fields
        if version != self.version:
            raise LiveTraceTransportError("transport version mismatch")
        if nonce != self.nonce or _NONCE_RE.fullmatch(nonce) is None:
            raise LiveTraceTransportError("transport nonce mismatch")
        if plan_sha256 != self.plan_sha256 or _DIGEST_RE.fullmatch(
            plan_sha256
        ) is None:
            raise LiveTraceTransportError("transport plan digest mismatch")
        if _SEQUENCE_RE.fullmatch(sequence) is None:
            raise LiveTraceTransportError("transport sequence is not fixed hex")
        if sequence != f"{self.sequence:016x}":
            raise LiveTraceTransportError("transport sequence mismatch")

    def write(self, kind: str, *fields: str, resume: bool = False) -> None:
        if self.poisoned:
            raise LiveTraceTransportError("transport is poisoned")
        if resume and kind not in {
            "STARTUP_GO",
            "COLLECTOR_ROOT_STEP",
            "COLLECTOR_STEP",
            "COLLECTOR_SYSCALL_STEP",
            "TYPED_COLLECTOR_SINGLEBLOCK",
            "TYPED_COLLECTOR_SINGLESTEP",
            "SYSCALL_EXIT_GO",
            "TRUSTED_CALL",
            "SINGLEBLOCK",
            "DYNAMIC_PLT_SINGLESTEP",
            "WRITE_BLOCK_RESPONSE",
            "PLT_PROTECTION_SPAN",
            "PLT_PROTECTION_FINISH",
        }:
            raise LiveTraceTransportError("unknown resume command")
        if any(
            not isinstance(field, str)
            or "\t" in field
            or "\n" in field
            or "\r" in field
            or "\x00" in field
            for field in fields
        ):
            raise LiveTraceTransportError("outbound frame field is malformed")
        line = ("\t".join((*self._header(kind), *fields)) + "\n").encode(
            "ascii", "strict"
        )
        if len(line) > _MAX_FRAME_BYTES:
            raise LiveTraceTransportError("outbound frame exceeds hard capacity")
        self._check_deadline()
        self.transport.write(line, self.deadline)
        self._check_deadline()
        self._charge(len(line))
        self.sequence += 1
        if resume:
            self.resume_commands += 1


    def read_memory(self, address: int, size: int) -> bytes:
        if (
            type(address) is not int
            or not 0 < address <= _MAX_UINT64
            or type(size) is not int
            or not 0 < size <= _MAX_READ_BYTES
            or address > _MAX_UINT64 - size
        ):
            raise LiveTraceTransportError(
                "memory read span exceeds Phase-1D2 hard capacity"
            )
        if self.memory_bytes + size > _MAX_MEMORY_BYTES:
            raise LiveTraceTransportError("memory read budget exceeded")
        self.write("READ", _uint(address), _uint(size))
        fields = self.read("MEM", 3)
        observed_address = _canonical_uint(
            fields[0], "memory address", minimum=1
        )
        observed_size = _canonical_uint(
            fields[1], "memory size", minimum=1, maximum=_MAX_READ_BYTES
        )
        data = _decode_hex_bytes(
            fields[2], "memory bytes", maximum=_MAX_READ_BYTES
        )
        if observed_address != address or observed_size != size:
            raise LiveTraceTransportError("memory response span mismatch")
        if len(data) != size:
            raise LiveTraceTransportError("memory response byte count mismatch")
        self.memory_bytes += size
        return data

    def read_object(self, object_index: int, offset: int, size: int) -> bytes:
        """Read one bounded chunk from a parent-held closure-object FD."""
        if (
            type(object_index) is not int
            or not 0 <= object_index < _MAX_OBJECTS
            or type(offset) is not int
            or not 0 <= offset <= _MAX_UINT64
            or type(size) is not int
            or not 0 < size <= _MAX_READ_BYTES
            or offset > _MAX_UINT64 - size
        ):
            raise LiveTraceTransportError(
                "object read span exceeds Phase-1D4 hard capacity"
            )
        if self.object_bytes + size > _MAX_MEMORY_BYTES:
            raise LiveTraceTransportError("object read budget exceeded")
        self.write(
            "READ_OBJECT",
            _uint(object_index),
            _uint(offset),
            _uint(size),
        )
        fields = self.read("OBJECT_MEM", 4)
        observed_index = _canonical_uint(
            fields[0], "object memory index", maximum=_MAX_OBJECTS - 1
        )
        observed_offset = _canonical_uint(fields[1], "object memory offset")
        observed_size = _canonical_uint(
            fields[2],
            "object memory size",
            minimum=1,
            maximum=_MAX_READ_BYTES,
        )
        data = _decode_hex_bytes(
            fields[3], "object memory bytes", maximum=_MAX_READ_BYTES
        )
        if (
            observed_index != object_index
            or observed_offset != offset
            or observed_size != size
        ):
            raise LiveTraceTransportError("object memory response span mismatch")
        if len(data) != size:
            raise LiveTraceTransportError(
                "object memory response byte count mismatch"
            )
        self.object_bytes += size
        return data

    def abort(self) -> None:
        if self.abort_attempted:
            return
        self.abort_attempted = True
        self.poisoned = True
        try:
            line = (
                "\t".join((*self._header("ABORT"), _ABORT_REASON_HEX)) + "\n"
            ).encode("ascii")
            if len(line) <= _MAX_FRAME_BYTES:
                self.transport.write(line, self.deadline)
        except BaseException:
            pass


def _exchange_asan_write_block(
    driver: _Driver,
    session: _asan_write_protocol_module.WriteTraceProtocolSession,
    decoder: Callable[
        [
            _asan_write_protocol_module.WriteBlockRequest,
            float,
        ],
        object,
    ],
) -> _asan_write_protocol_module.WriteResumePermit:
    """Answer one C-parent STOP request before its only resume command."""

    if (
        type(driver) is not _Driver
        or type(session)
        is not _asan_write_protocol_module.WriteTraceProtocolSession
        or not callable(decoder)
    ):
        raise ValueError("write-block exchange inputs are malformed")
    try:
        (encoded_request,) = driver.read("WRITE_BLOCK_REQUEST", 1)
        raw_request = _decode_hex_bytes(
            encoded_request,
            "write-block request",
            maximum=_asan_write_protocol_module.MAX_FRAME_BYTES,
        )
        parsed = _asan_write_protocol_module.parse_write_trace_frame(
            raw_request
        )
        if type(parsed) is not _asan_write_protocol_module.WriteBlockRequest:
            raise LiveTraceTransportError(
                "write-block request frame has the wrong kind"
            )
        expected = session.begin_stopped_block(
            stopped_rip=parsed.stopped_rip,
            object_index=parsed.object_index,
            load_bias=parsed.load_bias,
            virtual_start=parsed.virtual_start,
            virtual_end=parsed.virtual_end,
            decoder_request_sha256=parsed.decoder_request_sha256,
        )
        if expected != parsed:
            raise LiveTraceTransportError(
                "write-block request differs from session chain"
            )
        block = decoder(parsed, driver.decoder_deadline())
        response, permit = session.answer_pending_block(
            block,  # type: ignore[arg-type]
        )
        mode = session.consume_resume_permit(permit)
        if mode != response.resume_mode:
            raise LiveTraceTransportError(
                "write-block permit mode differs from response"
            )
        encoded_response = (
            _asan_write_protocol_module.encode_write_trace_frame(response).hex()
        )
        driver.write(
            "WRITE_BLOCK_RESPONSE",
            encoded_response,
            permit.transition_sha256,
            resume=True,
        )
        return permit
    except Exception as exc:
        session.abort()
        driver.poisoned = True
        if isinstance(exc, LiveTraceTransportError):
            raise
        raise LiveTraceTransportError(
            f"write-block exchange failed: {exc}"
        ) from exc


def _answer_asan_write_stop(
    driver: _Driver,
    session: _asan_write_protocol_module.WriteTraceProtocolSession,
    fields: tuple[str, ...],
    request_resolver: Callable[
        [int, int, int, float],
        tuple[int, int, int, str],
    ],
    decoder: Callable[
        [
            _asan_write_protocol_module.WriteBlockRequest,
            float,
        ],
        object,
    ],
    *,
    stack_only_nonstack_watchpoint_bound: bool = False,
) -> _asan_write_protocol_module.WriteResumePermit:
    """Answer one already-read compact C STOP through the authenticated owner.

    The post-seccomp parent deliberately performs no JSON hashing.  It reports
    only observed stop identity; this trusted host resolves immutable decoder
    geometry, creates the canonical request, and returns both the authenticated
    response and permit transition for independent C-side checks.
    """

    if (
        type(driver) is not _Driver
        or type(session)
        is not _asan_write_protocol_module.WriteTraceProtocolSession
        or not callable(request_resolver)
        or not callable(decoder)
        or type(stack_only_nonstack_watchpoint_bound) is not bool
        or type(fields) is not tuple
        or len(fields) != 31
    ):
        raise ValueError("write-stop exchange inputs are malformed")
    try:
        tracee_pid = _canonical_uint(
            fields[0], "write-stop tracee PID", minimum=1
        )
        if tracee_pid != session.tracee_pid:
            raise LiveTraceTransportError("write-stop tracee PID differs")
        stopped_rip = _canonical_uint(
            fields[1], "write-stop RIP", minimum=1
        )
        object_index = _canonical_uint(
            fields[2], "write-stop object index", maximum=63
        )
        load_bias = _canonical_uint(fields[3], "write-stop load bias")
        registers = _asan_write_protocol_module.WritePreInstructionRegisters(
            tuple(
                _canonical_uint(value, f"write-stop register {name}")
                for name, value in zip(
                    _asan_write_protocol_module.PRE_INSTRUCTION_REGISTER_NAMES,
                    fields[4:],
                    strict=True,
                )
            )
        )
        if stopped_rip <= load_bias:
            raise LiveTraceTransportError(
                "write-stop load bias does not cover RIP"
            )
        resolved = request_resolver(
            stopped_rip,
            object_index,
            load_bias,
            driver.decoder_deadline(),
        )
        if (
            type(resolved) is not tuple
            or len(resolved) != 4
            or type(resolved[0]) is not int
            or type(resolved[1]) is not int
            or type(resolved[2]) is not int
            or type(resolved[3]) is not str
        ):
            raise LiveTraceTransportError(
                "write-stop request resolver result is malformed"
            )
        (
            resolved_load_bias,
            virtual_start,
            virtual_end,
            decoder_request_sha256,
        ) = resolved
        if resolved_load_bias != load_bias:
            raise LiveTraceTransportError(
                "write-stop resolver changed current load bias"
            )
        request = session.begin_stopped_block(
            stopped_rip=stopped_rip,
            object_index=object_index,
            load_bias=resolved_load_bias,
            virtual_start=virtual_start,
            virtual_end=virtual_end,
            decoder_request_sha256=decoder_request_sha256,
            pre_instruction_registers=registers,
        )
        block = decoder(request, driver.decoder_deadline())
        disjoint_certificate = None
        counted_loop_certificate = None
        observed_cycle_certificate = None
        observed_cycle_candidate = False
        # A counted-loop certificate binds the complete exact write interval
        # and proves it disjoint from every monitored slot.  That proof does
        # not depend on non-stack watchpoints already being installed, unlike
        # ordinary block/stack acceleration.  Bootstrap STOPs must therefore
        # be allowed to use it too.
        if _asan_counted_loop_module.is_asan_counted_loop_candidate(block):
            try:
                counted_loop_certificate = (
                    session.bind_pending_counted_loop_certificate(
                        block,  # type: ignore[arg-type]
                        read_memory=driver.read_memory,
                    )
                )
            except _asan_write_protocol_module.WriteTraceProtocolError:
                counted_loop_certificate = None
        observed_cycle_rejection = None
        if (
            object_index == 1
            and virtual_start
            == _asan_observed_cycle_module.LOADER_CYCLE_ENTRY
        ):
            observed_cycle_rejection = (
                _asan_observed_cycle_module
                .asan_observed_cycle_candidate_rejection(block)
            )
            observed_cycle_candidate = observed_cycle_rejection is None
            if (
                observed_cycle_rejection is not None
                and driver.observed_cycle_unavailable_reason is None
            ):
                driver.observed_cycle_unavailable_reason = (
                    observed_cycle_rejection
                )
                print(
                    "asan_write_protocol=observed_cycle_unavailable"
                    f" reason={observed_cycle_rejection}",
                    file=sys.stderr,
                    flush=True,
                )
        if counted_loop_certificate is None and observed_cycle_candidate:
            try:
                observed_cycle_certificate = (
                    session.bind_pending_observed_cycle_certificate(
                        block,  # type: ignore[arg-type]
                    )
                )
            except _asan_write_protocol_module.WriteTraceProtocolError:
                observed_cycle_certificate = None
                if driver.observed_cycle_unavailable_reason is None:
                    certificate_rejection = (
                        _asan_observed_cycle_module
                        .asan_observed_cycle_certificate_rejection(
                            block, registers, session._monitor_plan,
                        )
                    )
                    reason = (
                        "certificate_binding"
                        if certificate_rejection is None
                        else f"certificate_{certificate_rejection}"
                    )
                    driver.observed_cycle_unavailable_reason = reason
                    print(
                        "asan_write_protocol=observed_cycle_unavailable"
                        f" reason={reason}",
                        file=sys.stderr,
                        flush=True,
                    )
        if (
            stack_only_nonstack_watchpoint_bound
            or _asan_loader_entry_block_module
            .is_loader_entry_prewatch_disjoint_candidate(block)
            or _asan_loader_entry_block_module
            .is_loader_prologue_prewatch_disjoint_candidate(block)
            or _asan_loader_entry_block_module
            .is_loader_table_write_prewatch_disjoint_candidate(block)
        ):
            if (
                counted_loop_certificate is None
                and observed_cycle_certificate is None
            ):
                try:
                    disjoint_certificate = (
                        session.bind_pending_disjoint_certificate(
                            block,  # type: ignore[arg-type]
                        )
                    )
                except _asan_write_protocol_module.WriteTraceProtocolError:
                    # Unsupported semantics or overlap retains the
                    # conservative per-instruction resume path.
                    disjoint_certificate = None
        response, permit = session.answer_pending_block(
            block,  # type: ignore[arg-type]
            stack_only_nonstack_watchpoint_bound=(
                stack_only_nonstack_watchpoint_bound
            ),
            disjoint_certificate=disjoint_certificate,
            counted_loop_certificate=counted_loop_certificate,
            observed_cycle_certificate=observed_cycle_certificate,
        )
        mode = session.consume_resume_permit(permit)
        if mode != response.resume_mode:
            raise LiveTraceTransportError(
                "write-stop permit mode differs from response"
            )
        driver.write(
            "WRITE_BLOCK_RESPONSE",
            mode,
            _uint(response.runtime_start),
            _uint(response.runtime_end),
            response.request_sha256,
            response.response_sha256,
            permit.transition_sha256,
            _asan_write_protocol_module.encode_write_trace_frame(
                response
            ).hex(),
            resume=True,
        )
        return permit
    except Exception as exc:
        session.abort()
        driver.poisoned = True
        if isinstance(exc, LiveTraceTransportError):
            raise
        raise LiveTraceTransportError(
            f"write-stop exchange failed: {exc}"
        ) from exc


def _exchange_asan_write_stop(
    driver: _Driver,
    session: _asan_write_protocol_module.WriteTraceProtocolSession,
    request_resolver: Callable[
        [int, int, int, float],
        tuple[int, int, int, str],
    ],
    decoder: Callable[
        [
            _asan_write_protocol_module.WriteBlockRequest,
            float,
        ],
        object,
    ],
    *,
    stack_only_nonstack_watchpoint_bound: bool = False,
) -> _asan_write_protocol_module.WriteResumePermit:
    """Read and answer one compact C STOP frame."""

    try:
        fields = driver.read("WRITE_BLOCK_STOP", 31)
        return _answer_asan_write_stop(
            driver,
            session,
            fields,
            request_resolver,
            decoder,
            stack_only_nonstack_watchpoint_bound=(
                stack_only_nonstack_watchpoint_bound
            ),
        )
    except Exception as exc:
        session.abort()
        driver.poisoned = True
        if isinstance(exc, LiveTraceTransportError):
            raise
        raise LiveTraceTransportError(
            f"write-stop exchange failed: {exc}"
        ) from exc


def _parse_credentials(
    fields: tuple[str, ...],
    *,
    label: str,
) -> RuntimeCredentials:
    if len(fields) != 17:
        raise LiveTraceTransportError(f"{label} field count mismatch")
    group_count = _canonical_uint(
        fields[8], f"{label} supplementary group count", maximum=256
    )
    if group_count != 0:
        raise LiveTraceTransportError(
            f"{label} supplementary groups must be empty"
        )
    try:
        return RuntimeCredentials(
            uids=tuple(
                _canonical_uint(
                    fields[index], f"{label} uid {index}", maximum=(1 << 32) - 2
                )
                for index in range(4)
            ),
            gids=tuple(
                _canonical_uint(
                    fields[index], f"{label} gid {index - 4}",
                    maximum=(1 << 32) - 2,
                )
                for index in range(4, 8)
            ),
            supplementary_groups=(),
            cap_inheritable=_canonical_uint(
                fields[9], f"{label} inheritable capabilities"
            ),
            cap_permitted=_canonical_uint(
                fields[10], f"{label} permitted capabilities"
            ),
            cap_effective=_canonical_uint(
                fields[11], f"{label} effective capabilities"
            ),
            cap_bounding=_canonical_uint(
                fields[12], f"{label} bounding capabilities"
            ),
            cap_ambient=_canonical_uint(
                fields[13], f"{label} ambient capabilities"
            ),
            no_new_privs=_canonical_uint(
                fields[14], f"{label} no_new_privs", maximum=1
            ),
            seccomp_mode=_canonical_uint(
                fields[15], f"{label} seccomp mode", maximum=2
            ),
            seccomp_filters=_canonical_uint(
                fields[16], f"{label} seccomp filter count",
                maximum=_MAX_SECCOMP_FILTERS,
            ),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(f"{label} is malformed: {exc}") from exc


def _parse_ready(
    driver: _Driver,
    plan: LiveParentPlan,
    *,
    kind: str = "READY",
) -> int:
    if kind not in {"READY", "BOOT_READY"}:
        raise LiveTraceTransportError("ready frame kind is invalid")
    fields = driver.read(kind, 6)
    pid = _canonical_uint(fields[0], f"{kind} pid", minimum=1)
    if fields[1] != "1":
        raise LiveTraceTransportError(
            f"{kind} pidfd flag must be canonical one"
        )
    if _digest(fields[2], f"{kind} app digest") != plan.elf_sha256:
        raise LiveTraceTransportError(f"{kind} app digest differs from plan")
    if _digest(fields[3], f"{kind} launcher digest") != plan.launcher_sha256:
        raise LiveTraceTransportError(f"{kind} launcher digest differs from plan")
    kernel = _decode_text(fields[4], f"{kind} kernel")
    machine = _decode_text(fields[5], f"{kind} machine")
    if _KERNEL_RE.fullmatch(kernel) is None:
        raise LiveTraceTransportError(f"{kind} kernel is malformed")
    policy = plan.live_object_policy
    if policy is None:
        if machine != "x86_64":
            raise LiveTraceTransportError("READY machine is not x86_64")
    elif kernel != policy.kernel_release or machine != policy.machine:
        raise LiveTraceTransportError(
            "READY kernel or machine differs from live-object policy"
        )
    return pid


def _parse_decoder_root_anchor(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    expected_pid: int,
) -> LiveDecoderRootAnchor:
    policy = plan.ordered_startup_policy
    if policy is None:
        raise LiveTraceTransportError(
            "decoder protocol requires ordered-startup policy"
        )
    fields = driver.read("ROOT_ENTRY", 8)
    try:
        anchor = LiveDecoderRootAnchor(
            _canonical_uint(fields[0], "ROOT_ENTRY tid", minimum=1),
            _canonical_uint(fields[1], "ROOT_ENTRY rip", minimum=1),
            _canonical_uint(fields[2], "ROOT_ENTRY rsp", minimum=1),
            _canonical_uint(fields[3], "ROOT_ENTRY ssp", minimum=1),
            _canonical_uint(fields[4], "ROOT_ENTRY rbp"),
            _canonical_uint(
                fields[5], "ROOT_ENTRY libc load bias", minimum=1
            ),
            _digest(fields[6], "ROOT_ENTRY root-block digest"),
            _digest(fields[7], "ROOT_ENTRY startup-policy digest"),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"ROOT_ENTRY is malformed: {exc}"
        ) from exc
    if (
        anchor.tid != expected_pid
        or anchor.rip != policy.root_entry_rip
        or anchor.root_block_sha256 != policy.root_block_sha256
        or anchor.ordered_startup_policy_sha256 != policy.policy_sha256
        or anchor.libc_load_bias & 0xFFF
        or anchor.libc_load_bias
        > _MAX_UINT64
        - max(
            policy.libc_start_main_offset,
            policy.helper_return_offset,
            policy.main_call_offset,
            policy.main_return_offset,
        )
    ):
        raise LiveTraceTransportError("ROOT_ENTRY differs from ordered policy")
    return anchor


class _PreRelocationBoundaryWire(NamedTuple):
    tracee_pid: int
    loader_runtime_address: int
    boundary_rsp: int
    trap_code: int
    load_biases: tuple[object, ...]
    slots: tuple[object, ...]
    patches: tuple[object, ...]


def _parse_pre_relocation_boundary(
    driver: _Driver,
    *,
    plan: object,
    expected_pid: int,
) -> _PreRelocationBoundaryWire:
    """Parse one bounded v5d9e boundary transcript before root snapshots."""

    if type(plan) is not _pre_relocation_boundary_module.MissingRipPreRelocationBoundaryPlan:
        raise LiveTraceTransportError("pre-relocation boundary plan type differs")
    fields = driver.read("PRE_RELOC_BEGIN", 9)
    object_count = _canonical_uint(
        fields[6], "pre-relocation object count", minimum=1
    )
    slot_count = _canonical_uint(
        fields[7], "pre-relocation slot count", minimum=1
    )
    patch_count = _canonical_uint(
        fields[8], "pre-relocation patch count", minimum=1
    )
    tracee_pid = _canonical_uint(
        fields[2], "pre-relocation tracee pid", minimum=1
    )
    loader_runtime_address = _canonical_uint(
        fields[3], "pre-relocation loader runtime address", minimum=1
    )
    boundary_rsp = _canonical_uint(
        fields[4], "pre-relocation boundary rsp", minimum=1
    )
    trap_code = _canonical_uint(fields[5], "pre-relocation trap code")
    if (
        _digest(fields[0], "pre-relocation plan digest") != plan.plan_sha256
        or _digest(fields[1], "pre-relocation causality-plan digest")
        != plan.causality_plan_sha256
        or tracee_pid != expected_pid
        or object_count != plan.object_count
        or slot_count != plan.slot_count
        or patch_count != plan.software_patch_count
        or trap_code not in {1, 128}
    ):
        raise LiveTraceTransportError("pre-relocation boundary header differs")
    load_biases: list[object] = []
    for ordinal, anchor in enumerate(plan.load_bias_anchors):
        row = driver.read("PRE_RELOC_BIAS", 5)
        observation = _pre_relocation_boundary_module.PreRelocationLoadBiasObservation(
            _canonical_uint(row[0], "pre-relocation bias ordinal"),
            _canonical_uint(row[1], "pre-relocation load bias"),
            _canonical_uint(row[2], "pre-relocation anchor file offset"),
            _canonical_uint(row[3], "pre-relocation anchor virtual address"),
            _canonical_uint(row[4], "pre-relocation anchor span", minimum=1),
        )
        if (
            observation.object_index != ordinal
            or observation.file_offset != anchor.file_offset
            or observation.virtual_address != anchor.virtual_address
            or observation.span_size != anchor.span_size
        ):
            raise LiveTraceTransportError("pre-relocation load-bias row differs")
        observation.canonical_payload()
        load_biases.append(observation)
    slots: list[object] = []
    for ordinal, selector in enumerate(plan.selectors):
        row = driver.read("PRE_RELOC_SLOT", 8)
        observation = _pre_relocation_boundary_module.PreRelocationSlotObservation(
            _canonical_uint(row[0], "pre-relocation slot ordinal"),
            _canonical_uint(row[1], "pre-relocation slot object"),
            _canonical_uint(row[2], "pre-relocation site virtual address"),
            _canonical_uint(row[3], "pre-relocation slot virtual address"),
            _canonical_uint(row[4], "pre-relocation slot runtime address", minimum=1),
            _canonical_uint(row[5], "pre-relocation slot pre-value"),
            _canonical_uint(row[6], "pre-relocation slot final value", minimum=1),
            row[7],
        )
        if (
            observation.ordinal != ordinal
            or observation.site_object_index != selector.site_object_index
            or observation.site_virtual_address != selector.site_virtual_address
            or observation.slot_virtual_address != selector.slot_virtual_address
        ):
            raise LiveTraceTransportError("pre-relocation slot row differs")
        observation.canonical_payload()
        slots.append(observation)
    patches: list[object] = []
    for ordinal in range(plan.software_patch_count):
        row = driver.read("PRE_RELOC_PATCH", 7)
        observation = _pre_relocation_boundary_module.PreRelocationPatchObservation(
            _canonical_uint(row[0], "pre-relocation patch ordinal"),
            _canonical_uint(row[1], "pre-relocation patch object"),
            _canonical_uint(row[2], "pre-relocation patch virtual address"),
            _canonical_uint(row[3], "pre-relocation patch runtime address", minimum=1),
            _canonical_uint(row[4], "pre-relocation patch word address", minimum=1),
            _canonical_uint(row[5], "pre-relocation patch byte"),
            _canonical_uint(row[6], "pre-relocation patch role"),
        )
        if observation.ordinal != ordinal:
            raise LiveTraceTransportError("pre-relocation patch order differs")
        observation.canonical_payload()
        patches.append(observation)
    ended = driver.read("PRE_RELOC_END", 3)
    if tuple(
        _canonical_uint(value, "pre-relocation terminal count", minimum=1)
        for value in ended
    ) != (object_count, slot_count, patch_count):
        raise LiveTraceTransportError("pre-relocation terminal counts differ")
    return _PreRelocationBoundaryWire(
        tracee_pid,
        loader_runtime_address,
        boundary_rsp,
        trap_code,
        tuple(load_biases),
        tuple(slots),
        tuple(patches),
    )


class _ResolverCausalityWire(NamedTuple):
    tracee_pid: int
    root_entry_runtime_address: int
    root_rsp: int
    root_ssp: int
    root_trap_code: int
    resolver_entry_count: int
    resolver_return_count: int
    irelative: tuple[object, ...]
    interposition: tuple[object, ...]


class AsanWriterRuntimeObservation(NamedTuple):
    """One plan-bound v5d9m writer entry and watched store."""

    ordinal: int
    runtime_slot_address: int
    writer_return_runtime_address: int
    written_value: int
    post_store_rip: int
    entry_trap_code: int
    write_trap_code: int


def _parse_asan_writer_runtime(
    driver: _Driver,
    *,
    plan: object,
    plan_state: bytes | None = None,
) -> tuple[AsanWriterRuntimeObservation, ...]:
    if (
        type(plan)
        is not _asan_writer_plan_module.AsanInterceptorWriterMonitorPlan
    ):
        raise LiveTraceTransportError("ASAN writer monitor plan differs")
    _asan_writer_plan_module._validate_asan_interceptor_writer_monitor_plan_state(
        plan,
        plan_state,
    )
    fields = driver.read("ASAN_WRITER_BEGIN", 2)
    count = _canonical_uint(fields[1], "ASAN writer count", minimum=1)
    if _digest(fields[0], "ASAN writer plan digest") != plan.plan_sha256:
        raise LiveTraceTransportError("ASAN writer plan digest differs")
    if count != plan.registration_count or count != plan.slot_count:
        raise LiveTraceTransportError("ASAN writer header count differs")
    observations: list[AsanWriterRuntimeObservation] = []
    for ordinal, registration in enumerate(plan.registrations):
        row = driver.read("ASAN_WRITER_ROW", 7)
        observation = AsanWriterRuntimeObservation(
            _canonical_uint(row[0], "ASAN writer ordinal"),
            _canonical_uint(row[1], "ASAN writer slot", minimum=1),
            _canonical_uint(row[2], "ASAN writer return", minimum=1),
            _canonical_uint(row[3], "ASAN writer value", minimum=1),
            _canonical_uint(row[4], "ASAN writer post-store RIP", minimum=1),
            _canonical_uint(row[5], "ASAN writer entry trap"),
            _canonical_uint(row[6], "ASAN writer write trap"),
        )
        if observation.ordinal != ordinal:
            raise LiveTraceTransportError(
                "ASAN writer observation differs: ordinal"
            )
        if (
            observation.runtime_slot_address
            != registration.runtime_slot_address
        ):
            raise LiveTraceTransportError(
                "ASAN writer observation differs: slot"
            )
        if (
            observation.writer_return_runtime_address
            != registration.writer_return_runtime_address
        ):
            raise LiveTraceTransportError(
                "ASAN writer observation differs: return"
            )
        if observation.post_store_rip not in plan.writer_post_store_rips:
            raise LiveTraceTransportError(
                "ASAN writer observation differs: post-store RIP"
            )
        if observation.entry_trap_code not in {1, 128}:
            raise LiveTraceTransportError(
                "ASAN writer observation differs: entry trap"
            )
        # Ordinary continuation reports a hardware watchpoint with code 4.
        # The authenticated write protocol uses block-step continuation while
        # a writer registration is active; Linux then reports the same DR3
        # watchpoint stop with code 2.  The rendered parent admits this row
        # only after requiring DR6 == 8 and the exact watched slot/value.
        if observation.write_trap_code not in ASAN_WRITER_WRITE_TRAP_CODES:
            raise LiveTraceTransportError(
                "ASAN writer observation differs: write trap "
                f"(got {observation.write_trap_code}, expected 2 or 4)"
            )
        observations.append(observation)
    ended = driver.read("ASAN_WRITER_END", 2)
    terminal = tuple(
        _canonical_uint(value, "ASAN writer terminal count", minimum=1)
        for value in ended
    )
    if terminal != (count, count):
        raise LiveTraceTransportError("ASAN writer terminal counts differ")
    return tuple(observations)


def _parse_resolver_causality_trace(
    driver: _Driver,
    *,
    plan: object,
    expected_pid: int,
    write_session: (
        _asan_write_protocol_module.WriteTraceProtocolSession | None
    ) = None,
    write_request_resolver: (
        Callable[[int, int, int, float], tuple[int, int, int, str]] | None
    ) = None,
    write_decoder: (
        Callable[
            [
                _asan_write_protocol_module.WriteBlockRequest,
                float,
            ],
            object,
        ]
        | None
    ) = None,
    write_transcript_consumer: (
        Callable[
            [_asan_write_protocol_module.WriteTraceTranscriptEvidence],
            None,
        ]
        | None
    ) = None,
    stack_only_nonstack_watchpoint_bound: bool = False,
) -> _ResolverCausalityWire:
    """Parse the fixed-order v5d9f resolver/return/write transcript."""

    if type(plan) is not _pre_relocation_boundary_module.MissingRipPreRelocationBoundaryPlan:
        raise LiveTraceTransportError("resolver causality boundary plan differs")
    write_enabled = write_session is not None
    if write_enabled is not (
        write_request_resolver is not None and write_decoder is not None
    ) or type(stack_only_nonstack_watchpoint_bound) is not bool or (
        write_transcript_consumer is not None
        and (not write_enabled or not callable(write_transcript_consumer))
    ):
        raise LiveTraceTransportError(
            "resolver causality write dispatcher is incomplete"
        )
    while True:
        kind, fields = driver.read_one_of((
            ("CAUSALITY_BEGIN", 10),
            ("WRITE_BLOCK_STOP", 31),
        ))
        if kind == "CAUSALITY_BEGIN":
            break
        if (
            write_session is None
            or write_request_resolver is None
            or write_decoder is None
        ):
            raise LiveTraceTransportError(
                "unexpected write STOP without dispatcher"
            )
        _answer_asan_write_stop(
            driver,
            write_session,
            fields,
            write_request_resolver,
            write_decoder,
            stack_only_nonstack_watchpoint_bound=(
                stack_only_nonstack_watchpoint_bound
            ),
        )
    tracee_pid = _canonical_uint(fields[2], "causality tracee pid", minimum=1)
    root_entry = _canonical_uint(fields[3], "causality root entry", minimum=1)
    root_rsp = _canonical_uint(fields[4], "causality root rsp", minimum=1)
    root_ssp = _canonical_uint(fields[5], "causality root ssp", minimum=1)
    root_trap = _canonical_uint(fields[6], "causality root trap")
    entry_count = _canonical_uint(fields[7], "causality entry count", minimum=1)
    return_count = _canonical_uint(fields[8], "causality return count", minimum=1)
    write_count = _canonical_uint(fields[9], "causality write count", minimum=1)
    if (
        _digest(fields[0], "causality plan digest") != plan.causality_plan_sha256
        or _digest(fields[1], "causality boundary-plan digest") != plan.plan_sha256
        or tracee_pid != expected_pid
        or root_trap not in {1, 128}
        or not plan._source.unique_irelative_resolver_count
        <= entry_count <= plan._source.irelative_count
        or return_count != entry_count
        or write_count != plan.slot_count
    ):
        raise LiveTraceTransportError("resolver causality header differs")
    if write_session is not None:
        transcript = write_session.finish_observed_stop(
            stopped_rip=root_entry
        )
        if write_transcript_consumer is not None:
            transcript_bytes = transcript.canonical_bytes()
            write_transcript_consumer(transcript)
            if transcript.canonical_bytes() != transcript_bytes:
                raise LiveTraceTransportError(
                    "ASan write transcript consumer changed exact evidence"
                )
    irelative: list[object] = []
    interposition: list[object] = []
    for ordinal, row in enumerate(plan._source.rows):
        if row.method.startswith("observe_irelative"):
            fields = driver.read("CAUSALITY_IREL", 14)
            observation = (
                _resolver_causality_trace_module
                .IrelativeResolverCausalityObservation(
                    _canonical_uint(fields[0], "causality ordinal"),
                    _canonical_uint(fields[1], "causality resolver", minimum=1),
                    _canonical_uint(fields[2], "causality entry rsp", minimum=1),
                    _canonical_uint(fields[3], "causality return address", minimum=1),
                    _canonical_uint(fields[4], "causality return rsp", minimum=1),
                    _canonical_uint(fields[5], "causality returned value", minimum=1),
                    _canonical_uint(fields[6], "causality branch steps", minimum=1),
                    _canonical_uint(fields[7], "causality slot address", minimum=1),
                    _canonical_uint(fields[8], "causality post-write rip", minimum=1),
                    _canonical_uint(fields[9], "causality written value", minimum=1),
                    _canonical_uint(fields[10], "causality hardware slot"),
                    _canonical_uint(fields[11], "causality entry trap"),
                    _canonical_uint(fields[12], "causality return trap"),
                    _canonical_uint(fields[13], "causality write trap"),
                )
            )
            if observation.ordinal != ordinal:
                raise LiveTraceTransportError("causality IRELATIVE order differs")
            observation.canonical_payload()
            irelative.append(observation)
        else:
            fields = driver.read("CAUSALITY_IFUNC", 8)
            observation = (
                _resolver_causality_trace_module
                .IfuncInterpositionWriteObservation(
                    _canonical_uint(fields[0], "causality IFUNC ordinal"),
                    fields[1],
                    fields[2],
                    _canonical_uint(fields[3], "causality IFUNC slot", minimum=1),
                    _canonical_uint(fields[4], "causality IFUNC writer", minimum=1),
                    _canonical_uint(fields[5], "causality IFUNC value", minimum=1),
                    _canonical_uint(fields[6], "causality IFUNC hardware slot"),
                    _canonical_uint(fields[7], "causality IFUNC trap"),
                )
            )
            if observation.ordinal != ordinal:
                raise LiveTraceTransportError("causality IFUNC order differs")
            observation.canonical_payload()
            interposition.append(observation)
    ended = driver.read("CAUSALITY_END", 5)
    terminal = tuple(
        _canonical_uint(value, "causality terminal count", minimum=1)
        for value in ended
    )
    if terminal != (
        plan._source.irelative_count,
        plan._source.interposition_count,
        entry_count,
        return_count,
        write_count,
    ):
        raise LiveTraceTransportError("resolver causality terminal counts differ")
    return _ResolverCausalityWire(
        tracee_pid,
        root_entry,
        root_rsp,
        root_ssp,
        root_trap,
        entry_count,
        return_count,
        tuple(irelative),
        tuple(interposition),
    )


def _resolve_asan_write_request(
    resolver: Callable[[int, int, int, float], tuple[int, int, str]],
    boundary: _PreRelocationBoundaryWire,
    stopped_rip: int,
    object_index: int,
    reported_load_bias: int,
    deadline: float,
) -> tuple[int, int, int, str]:
    """Join one C object hint to its authenticated retained load bias."""

    if (
        not callable(resolver)
        or type(boundary) is not _PreRelocationBoundaryWire
        or type(object_index) is not int
        or not 0 <= object_index < len(boundary.load_biases)
    ):
        raise LiveTraceTransportError(
            "ASan write request lacks one retained object"
        )
    observation = boundary.load_biases[object_index]
    load_bias = getattr(observation, "load_bias", None)
    if (
        type(load_bias) is not int
        or not 0 <= load_bias <= _MAX_UINT64
        or reported_load_bias != load_bias
        or stopped_rip <= load_bias
    ):
        raise LiveTraceTransportError(
            "ASan write request retained load bias differs"
        )
    resolved = resolver(
        stopped_rip,
        object_index,
        load_bias,
        deadline,
    )
    if (
        type(resolved) is not tuple
        or len(resolved) != 3
        or type(resolved[0]) is not int
        or type(resolved[1]) is not int
        or type(resolved[2]) is not str
    ):
        raise LiveTraceTransportError(
            "ASan write request resolver result is malformed"
        )
    return load_bias, resolved[0], resolved[1], resolved[2]


def _resolve_asan_write_request_from_reported_bias(
    resolver: Callable[[int, int, int, float], tuple[int, int, str]],
    stopped_rip: int,
    object_index: int,
    load_bias: int,
    deadline: float,
) -> tuple[int, int, int, str]:
    """Resolve an early STOP from the current sandbox parent's load bias."""
    if (
        not callable(resolver)
        or type(object_index) is not int
        or not 0 <= object_index < 64
    ):
        raise LiveTraceTransportError(
            "ASan bootstrap STOP lacks one bounded object"
        )
    if (
        type(load_bias) is not int
        or not 0 <= load_bias <= _MAX_UINT64
        or stopped_rip <= load_bias
    ):
        raise LiveTraceTransportError(
            "ASan bootstrap current load bias differs"
        )
    resolved = resolver(stopped_rip, object_index, load_bias, deadline)
    if (
        type(resolved) is not tuple
        or len(resolved) != 3
        or type(resolved[0]) is not int
        or type(resolved[1]) is not int
        or type(resolved[2]) is not str
    ):
        raise LiveTraceTransportError(
            "ASan bootstrap resolver result is malformed"
        )
    return load_bias, resolved[0], resolved[1], resolved[2]


def _parse_supervisor_credentials(
    driver: _Driver,
    plan: LiveParentPlan,
) -> RuntimeCredentials:
    credentials = _parse_credentials(
        driver.read("PARENT_CRED", 17), label="supervisor credentials"
    )
    expected_capabilities = (
        _OBJECT_PARENT_CAPABILITIES
        if plan.live_object_policy is not None
        else _LEGACY_PARENT_CAPABILITIES
    )
    if (
        credentials.uids != (0, 0, 0, 0)
        or credentials.gids != (0, 0, 0, 0)
        or credentials.supplementary_groups
        or credentials.cap_inheritable != 0
        or credentials.cap_permitted != expected_capabilities
        or credentials.cap_effective != expected_capabilities
        or credentials.cap_bounding != expected_capabilities
        or credentials.cap_ambient != 0
        or credentials.no_new_privs != 1
        or credentials.seccomp_mode != 2
        or not 0 < credentials.seccomp_filters < _MAX_SECCOMP_FILTERS
    ):
        raise LiveTraceTransportError(
            "supervisor credentials differ from the fixed profile"
        )
    return credentials


def _parse_zero_session_parent_identity(
    driver: _Driver,
    *,
    tracee_pid: int,
) -> tuple[int, int]:
    """Read the supervisor PID reuse identity before any collector resume."""
    fields = driver.read("PARENT_ID", 2)
    parent_pid = _canonical_uint(
        fields[0], "zero-session parent PID", minimum=1
    )
    parent_start_time_ticks = _canonical_uint(
        fields[1], "zero-session parent start ticks", minimum=1
    )
    if parent_pid == tracee_pid:
        raise LiveTraceTransportError(
            "zero-session parent and tracee identities overlap"
        )
    return parent_pid, parent_start_time_ticks


def _parse_current_run_pre_root_match(
    driver: _Driver,
    *,
    inputs: CurrentRunZeroSyscallSessionInputs,
    plan: LiveParentPlan,
    parent_identity: tuple[int, int],
    root_anchor: LiveDecoderRootAnchor,
    object_seal: RuntimeObjectSeal,
) -> ZeroSyscallSessionInputs:
    """Authenticate this stopped run's D8H sequence before root can resume."""
    policy = inputs.pre_root_policy
    if (
        type(policy)
        is not _pre_root_syscall_module.PreRootSyscallPolicy
    ):
        raise LiveTraceTransportError("current-run pre-root policy type changed")
    try:
        metadata = policy.payload()
        object_seal.canonical_bytes()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            "current-run pre-root policy dependencies are stale"
        ) from exc
    object_policy = plan.live_object_policy
    ordered_policy = plan.ordered_startup_policy
    if (
        object_policy is None
        or ordered_policy is None
        or metadata.get("live_object_policy_sha256")
        != object_policy.policy_sha256
        or metadata.get("object_manifest_sha256")
        != object_policy.expected_closure_sha256
        or metadata.get("ordered_startup_policy_sha256")
        != ordered_policy.policy_sha256
        or metadata.get("elf_sha256") != plan.elf_sha256
        or metadata.get("trace_all_launcher_sha256")
        != plan.launcher_sha256
        or metadata.get("root_entry_rip") != root_anchor.rip
        or metadata.get("protected_start_rip") != plan.target_entry_rip
        or metadata.get("trace_tag") != 0x0D8E
        or metadata.get("ptrace_options") != 0x1000FF
    ):
        raise LiveTraceTransportError(
            "current-run pre-root policy differs from the stopped plan"
        )
    begin = driver.read("PRE_ROOT_SYSCALL_BEGIN", 2)
    if _digest(begin[0], "pre-root policy echo") != policy.policy_sha256:
        raise LiveTraceTransportError("pre-root policy echo differs")
    count = _canonical_uint(
        begin[1], "pre-root syscall count", minimum=1, maximum=256
    )
    if count != len(policy.rules) or count != metadata.get(
        "pre_root_returning_syscall_count"
    ):
        raise LiveTraceTransportError("pre-root syscall count differs from policy")

    held_by_index = {row.object_index: row for row in object_seal.held_objects}
    manifest = object_policy.manifest
    raw_rows: list[list[str]] = []
    normalized_rows: list[dict[str, object]] = []
    for ordinal in range(count):
        fields = driver.read("PRE_ROOT_SYSCALL_ROW", 21)
        raw_rows.append(list(fields))
        observed_ordinal = _canonical_uint(
            fields[0], "pre-root syscall ordinal", maximum=count - 1
        )
        post_ip = _canonical_uint(
            fields[1], "pre-root syscall post IP", minimum=2
        )
        _canonical_uint(fields[2], "pre-root syscall stack pointer", minimum=1)
        object_index = _canonical_uint(
            fields[3], "pre-root syscall object index", maximum=_MAX_OBJECTS - 1
        )
        device = (
            f"{_canonical_uint(fields[4], 'pre-root device major', maximum=255):02x}:"
            f"{_canonical_uint(fields[5], 'pre-root device minor', maximum=255):02x}"
        )
        inode = _canonical_uint(fields[6], "pre-root syscall inode", minimum=1)
        object_size = _canonical_uint(
            fields[7], "pre-root syscall object size", minimum=1
        )
        map_start = _canonical_uint(
            fields[8], "pre-root syscall map start", minimum=1
        )
        map_end = _canonical_uint(fields[9], "pre-root syscall map end", minimum=1)
        map_offset = _canonical_uint(fields[10], "pre-root syscall map offset")
        instruction_offset = _canonical_uint(
            fields[11], "pre-root syscall instruction offset"
        )
        syscall_number = _canonical_uint(
            fields[12], "pre-root syscall number", maximum=(1 << 31) - 1
        )
        for argument_index, value in enumerate(fields[13:19]):
            _canonical_uint(value, f"pre-root syscall argument {argument_index}")
        return_value = _signed_int64(fields[19], "pre-root syscall return value")
        is_error = _canonical_uint(
            fields[20], "pre-root syscall error flag", maximum=1
        )
        held = held_by_index.get(object_index)
        if (
            observed_ordinal != ordinal
            or held is None
            or object_index >= len(manifest.objects)
            or held.canonical_path != manifest.objects[object_index].canonical_path
            or held.sha256 != manifest.objects[object_index].sha256
            or held.size != object_size
            or held.device != device
            or held.inode != inode
            or map_end <= map_start
            or not map_start <= post_ip - 2 < post_ip <= map_end
            or map_offset > _MAX_UINT64 - (post_ip - 2 - map_start)
            or instruction_offset != map_offset + post_ip - 2 - map_start
        ):
            raise LiveTraceTransportError(
                "pre-root syscall row differs from held object evidence"
            )
        matching_maps = tuple(
            row
            for row in object_seal.maps
            if row.start == map_start
            and row.end == map_end
            and row.file_offset == map_offset
            and row.device == device
            and row.inode == inode
            and row.path == held.canonical_path
        )
        planned = manifest.objects[object_index]
        matching_segments = tuple(
            segment
            for segment in planned.executable_segments
            if segment.file_offset
            <= instruction_offset
            < instruction_offset + 2
            <= segment.file_offset + segment.file_size
        )
        if len(matching_maps) != 1 or len(matching_segments) != 1:
            raise LiveTraceTransportError(
                "pre-root syscall site lacks one sealed executable mapping"
            )
        if (is_error == 0 and return_value < 0) or (
            is_error == 1 and not -4095 <= return_value <= -1
        ):
            raise LiveTraceTransportError("pre-root syscall return class is invalid")
        segment = matching_segments[0]
        virtual_address = (
            segment.virtual_address + instruction_offset - segment.file_offset
        )
        normalized_rows.append({
            "expected_errno": -return_value if is_error else None,
            "object_index": object_index,
            "object_path": held.canonical_path,
            "object_sha256": held.sha256,
            "ordinal": ordinal,
            "post_instruction_virtual_address": virtual_address + 2,
            "return_class": "errno" if is_error else "success",
            "syscall_instruction_file_offset": instruction_offset,
            "syscall_instruction_virtual_address": virtual_address,
            "syscall_number": syscall_number,
        })
    end = driver.read("PRE_ROOT_SYSCALL_END", 2)
    if (
        _digest(end[0], "pre-root policy terminal echo") != policy.policy_sha256
        or _canonical_uint(end[1], "pre-root terminal count", minimum=1) != count
    ):
        raise LiveTraceTransportError("pre-root syscall terminal frame differs")

    canonical_rows = json.dumps(
        normalized_rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    sequence_sha256 = hashlib.sha256(canonical_rows).hexdigest()
    raw_transcript_sha256 = hashlib.sha256(
        json.dumps(
            raw_rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()
    context_sha256 = hashlib.sha256(
        b"c-models-current-run-pre-root-binding-context-v1\0"
        + json.dumps(
            {
                "launcher_sha256": plan.launcher_sha256,
                "object_seal_sha256": object_seal.digest(),
                "parent_pid": parent_identity[0],
                "parent_start_time_ticks": parent_identity[1],
                "plan_sha256": plan.plan_sha256,
                "policy_sha256": policy.policy_sha256,
                "root": {
                    "rip": root_anchor.rip,
                    "rsp": root_anchor.rsp,
                    "ssp": root_anchor.ssp,
                    "tid": root_anchor.tid,
                },
                "session_nonce": driver.nonce,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()
    try:
        match_sha256 = policy.compare_current_run_observation(
            normalized_rows,
            sequence_sha256,
            raw_transcript_sha256=raw_transcript_sha256,
            binding_context_sha256=context_sha256,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            "current-run pre-root syscall observation did not match D8H"
        ) from exc
    return ZeroSyscallSessionInputs(
        inputs.trace_all_launcher_sha256,
        policy.policy_sha256,
        match_sha256,
        inputs.calibration_zero_observation_sha256,
    )


def _parse_app_exec_environment(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
) -> RuntimeEnvironmentEvidence:
    """Parse one eager-only record captured at the application exec stop."""
    policy = plan.live_object_policy
    if not _live_object_policy_is_eager(policy) or policy is None:
        raise LiveTraceTransportError(
            "historical plan cannot receive app-exec environment evidence"
        )
    fields = driver.read("APP_EXEC_ENV", 11)
    schema_version = _canonical_uint(
        fields[0],
        "app-exec environment schema",
        minimum=1,
        maximum=1,
    )
    tracee_pid = _canonical_uint(
        fields[1], "app-exec environment pid", minimum=1
    )
    start_time_ticks = _canonical_uint(
        fields[2], "app-exec environment start time", minimum=1
    )
    executable_sha256 = _digest(
        fields[3], "app-exec environment executable"
    )
    environment_entry_count = _canonical_uint(
        fields[4],
        "app-exec environment entry count",
        minimum=1,
        maximum=64,
    )
    raw_environment = _decode_hex_bytes(
        fields[5],
        "app-exec environment bytes",
        maximum=4_096,
    )
    environment_sha256 = _digest(
        fields[6], "app-exec environment digest"
    )
    loader_policy_sha256 = _digest(
        fields[7], "app-exec loader-policy digest"
    )
    closure_sha256 = _digest(fields[8], "app-exec closure digest")
    live_object_policy_sha256 = _digest(
        fields[9], "app-exec live-object-policy digest"
    )
    bind_now = _canonical_uint(
        fields[10], "app-exec eager flag", minimum=1, maximum=1
    ) == 1
    try:
        evidence = RuntimeEnvironmentEvidence(
            schema_version=schema_version,
            tracee_pid=tracee_pid,
            start_time_ticks=start_time_ticks,
            executable_sha256=executable_sha256,
            environment_entry_count=environment_entry_count,
            raw_environment=raw_environment,
            environment_sha256=environment_sha256,
            loader_policy_sha256=loader_policy_sha256,
            closure_sha256=closure_sha256,
            live_object_policy_sha256=live_object_policy_sha256,
            bind_now=bind_now,
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"app-exec environment evidence is malformed: {exc}"
        ) from exc
    if (
        evidence.executable_sha256 != plan.elf_sha256
        or evidence.environment
        != policy.loader_policy.environment
        or evidence.environment_entry_count
        != len(policy.loader_policy.environment)
        or evidence.environment_sha256
        != policy.loader_policy.environment_sha256
        or evidence.loader_policy_sha256 != policy.loader_policy.digest()
        or evidence.closure_sha256 != policy.expected_closure_sha256
        or evidence.live_object_policy_sha256 != policy.digest()
        or evidence.bind_now is not True
    ):
        raise LiveTraceTransportError(
            "app-exec environment evidence differs from the eager plan"
        )
    return evidence


def _read_snapshot(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    copy: str,
    expected_pid: int,
    supervisor_credentials: RuntimeCredentials,
) -> RuntimeSnapshot:
    started_bytes = driver.wire_bytes

    def snapshot_read(kind: str, field_count: int) -> tuple[str, ...]:
        fields = driver.read(kind, field_count)
        if driver.wire_bytes - started_bytes > _MAX_SNAPSHOT_WIRE_BYTES:
            raise LiveTraceTransportError(
                "snapshot wire bytes exceed hard capacity"
            )
        return fields

    fields = snapshot_read("SNAP_BEGIN", 10)
    if fields[0] != copy:
        raise LiveTraceTransportError(f"snapshot copy {copy} order mismatch")
    pid = _canonical_uint(fields[1], "snapshot pid", minimum=1)
    start_time = _canonical_uint(fields[2], "snapshot start time", minimum=1)
    executable = RuntimeExecutable(
        _decode_text(fields[3], "snapshot executable target"),
        fields[4],
        _canonical_uint(fields[5], "snapshot executable inode", minimum=1),
        _digest(fields[6], "snapshot executable digest"),
    )
    map_count = _canonical_uint(
        fields[7], "snapshot map count", minimum=1, maximum=_MAX_MAPS
    )
    tid_count = _canonical_uint(
        fields[8], "snapshot tid count", minimum=1, maximum=_MAX_TIDS
    )
    fd_count = _canonical_uint(
        fields[9], "snapshot fd count", maximum=_MAX_FDS
    )
    if pid != expected_pid:
        raise LiveTraceTransportError("snapshot PID differs from READY")

    credential_fields = snapshot_read("CRED", 18)
    if credential_fields[0] != copy:
        raise LiveTraceTransportError("snapshot credential copy mismatch")
    credentials = _parse_credentials(
        credential_fields[1:], label=f"snapshot {copy} credentials"
    )
    expected_filters = (
        supervisor_credentials.seccomp_filters
        + plan.credential_policy.seccomp_filter_delta
    )
    if credentials.seccomp_filters != expected_filters:
        raise LiveTraceTransportError(
            "candidate seccomp filter count differs from supervisor delta"
        )

    maps: list[RuntimeMap] = []
    for index in range(map_count):
        row = snapshot_read("MAP", 9)
        if row[0] != copy:
            raise LiveTraceTransportError("snapshot map copy mismatch")
        if _canonical_uint(row[1], "snapshot map index") != index:
            raise LiveTraceTransportError("snapshot map index is not canonical")
        maps.append(
            RuntimeMap(
                _canonical_uint(row[2], "snapshot map start", minimum=1),
                _canonical_uint(row[3], "snapshot map end", minimum=1),
                row[4],
                _canonical_uint(row[5], "snapshot map offset"),
                row[6],
                _canonical_uint(row[7], "snapshot map inode"),
                _decode_text(row[8], "snapshot map path", allow_empty=True),
            )
        )

    tids: list[int] = []
    for index in range(tid_count):
        row = snapshot_read("TID", 3)
        if row[0] != copy:
            raise LiveTraceTransportError("snapshot tid copy mismatch")
        if _canonical_uint(row[1], "snapshot tid index") != index:
            raise LiveTraceTransportError("snapshot tid index is not canonical")
        tids.append(_canonical_uint(row[2], "snapshot tid", minimum=1))

    fds: list[RuntimeFd] = []
    for index in range(fd_count):
        row = snapshot_read("FD", 7)
        if row[0] != copy:
            raise LiveTraceTransportError("snapshot fd copy mismatch")
        if _canonical_uint(row[1], "snapshot fd index") != index:
            raise LiveTraceTransportError("snapshot fd index is not canonical")
        fds.append(
            RuntimeFd(
                _canonical_uint(
                    row[2], "snapshot fd number", maximum=999_999
                ),
                _decode_text(row[3], "snapshot fd target"),
                _canonical_uint(
                    row[4], "snapshot fd flags", maximum=(1 << 63) - 1
                ),
                row[5],
                _canonical_uint(row[6], "snapshot fd inode"),
            )
        )

    end = snapshot_read("SNAP_END", 1)
    if end[0] != copy:
        raise LiveTraceTransportError("snapshot end copy mismatch")
    try:
        return RuntimeSnapshot(
            pid,
            start_time,
            executable,
            tuple(maps),
            tuple(tids),
            tuple(fds),
            credentials=credentials,
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(f"snapshot is not canonical: {exc}") from exc


def _read_object_evidence(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
) -> tuple[tuple[RuntimeHeldObject, ...], tuple[_MapFileEvidence, ...]]:
    """Parse one canonical held-object/map-files inventory for snapshot A."""
    policy = plan.live_object_policy
    if policy is None:
        raise LiveTraceTransportError("legacy plan cannot receive object evidence")
    fields = driver.read("OBJ_BEGIN", 4)
    closure_sha256 = _digest(fields[0], "object closure digest")
    kernel_policy_sha256 = _digest(fields[1], "object kernel-policy digest")
    object_count = _canonical_uint(
        fields[2], "held object count", minimum=1, maximum=_MAX_OBJECTS
    )
    map_count = _canonical_uint(
        fields[3], "object map count", minimum=1, maximum=_MAX_MAPS
    )
    if (
        closure_sha256 != policy.expected_closure_sha256
        or kernel_policy_sha256 != policy.expected_kernel_policy_sha256
    ):
        raise LiveTraceTransportError("object evidence digest pins differ from plan")
    if object_count != len(policy.manifest.objects):
        raise LiveTraceTransportError("held object count differs from closure")
    if map_count > len(snapshot.maps):
        raise LiveTraceTransportError("object map count exceeds snapshot maps")

    held_objects: list[RuntimeHeldObject] = []
    held_fds: set[int] = set()
    held_identities: set[tuple[str, int]] = set()
    for index, planned in enumerate(policy.manifest.objects):
        row = driver.read("HELD_OBJECT", 7)
        observed_index = _canonical_uint(
            row[0], "held object index", maximum=_MAX_OBJECTS - 1
        )
        path = _decode_text(row[1], "held object path")
        sha256 = _digest(row[2], "held object digest")
        size = _canonical_uint(row[3], "held object size", minimum=1)
        device = row[4]
        inode = _canonical_uint(row[5], "held object inode", minimum=1)
        descriptor = _canonical_uint(
            row[6], "held object descriptor", maximum=999_999
        )
        if observed_index != index:
            raise LiveTraceTransportError("held object index is not canonical")
        if (
            path != planned.canonical_path
            or sha256 != planned.sha256
            or size != planned.size
        ):
            raise LiveTraceTransportError(
                "held object path, digest, or size differs from closure"
            )
        if descriptor in held_fds:
            raise LiveTraceTransportError("held object descriptors are not unique")
        if (device, inode) in held_identities:
            raise LiveTraceTransportError("held object identities are not unique")
        try:
            item = RuntimeHeldObject(
                observed_index,
                path,
                sha256,
                size,
                device,
                inode,
                descriptor,
            )
        except (TypeError, ValueError) as exc:
            raise LiveTraceTransportError(
                f"held object evidence is malformed: {exc}"
            ) from exc
        held_objects.append(item)
        held_fds.add(descriptor)
        held_identities.add((device, inode))

    map_evidence: list[_MapFileEvidence] = []
    map_indices: set[int] = set()
    map_fds: set[int] = set()
    last_map_index = -1
    for _ in range(map_count):
        row = driver.read("OBJECT_MAP", 7)
        map_index = _canonical_uint(
            row[0], "object map index", maximum=len(snapshot.maps) - 1
        )
        object_index = _canonical_uint(
            row[1], "object map object index", maximum=object_count - 1
        )
        descriptor = _canonical_uint(
            row[2], "object map descriptor", maximum=999_999
        )
        device = row[3]
        inode = _canonical_uint(row[4], "object map inode", minimum=1)
        size = _canonical_uint(row[5], "object map size", minimum=1)
        sha256 = _digest(row[6], "object map digest")
        if map_index <= last_map_index or map_index in map_indices:
            raise LiveTraceTransportError(
                "object map indices are not unique canonical order"
            )
        if descriptor in map_fds or descriptor in held_fds:
            raise LiveTraceTransportError(
                "held object and map-files descriptors are not unique"
            )
        held = held_objects[object_index]
        snapshot_row = snapshot.maps[map_index]
        if (
            (snapshot_row.device, snapshot_row.inode) != (device, inode)
            or (device, inode) != (held.device, held.inode)
            or size != held.size
            or sha256 != held.sha256
        ):
            raise LiveTraceTransportError(
                "object map evidence differs from snapshot or held object"
            )
        map_evidence.append(
            _MapFileEvidence(
                map_index,
                object_index,
                descriptor,
                device,
                inode,
                size,
                sha256,
            )
        )
        map_indices.add(map_index)
        map_fds.add(descriptor)
        last_map_index = map_index

    expected_object_maps = {
        index
        for index, row in enumerate(snapshot.maps)
        if (row.device, row.inode) in held_identities
    }
    if map_indices != expected_object_maps:
        raise LiveTraceTransportError(
            "object map evidence is not complete for snapshot identities"
        )
    end = driver.read("OBJ_END", 2)
    if (
        _canonical_uint(end[0], "object end held count", maximum=_MAX_OBJECTS)
        != object_count
        or _canonical_uint(end[1], "object end map count", maximum=_MAX_MAPS)
        != map_count
    ):
        raise LiveTraceTransportError("object evidence end counts differ")
    return tuple(held_objects), tuple(map_evidence)


def _round_up_page(value: int) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_UINT64 - 4_095:
        raise LiveTraceTransportError("object page span overflows uint64")
    return (value + 4_095) & -4_096


def _read_all_held_object_bytes(
    driver: _Driver,
    held_objects: tuple[RuntimeHeldObject, ...],
) -> tuple[bytes, ...]:
    """Read each closure object once, in canonical order, from its held FD."""
    if not held_objects:
        raise LiveTraceTransportError("decoder object inventory is empty")
    total = 0
    output: list[bytes] = []
    for expected_index, held in enumerate(held_objects):
        if held.object_index != expected_index:
            raise LiveTraceTransportError(
                "decoder object inventory is not canonical"
            )
        if held.size > _MAX_MEMORY_BYTES - total:
            raise LiveTraceTransportError(
                "decoder object inventory exceeds hard byte capacity"
            )
        digest = hashlib.sha256()
        chunks: list[bytes] = []
        offset = 0
        while offset < held.size:
            size = min(_MAX_READ_BYTES, held.size - offset)
            chunk = driver.read_object(held.object_index, offset, size)
            digest.update(chunk)
            chunks.append(chunk)
            offset += size
        value = b"".join(chunks)
        if len(value) != held.size or digest.hexdigest() != held.sha256:
            raise LiveTraceTransportError(
                "decoder object bytes differ from held inventory"
            )
        output.append(value)
        total += held.size
    return tuple(output)


def _hash_memory_span(driver: _Driver, start: int, size: int) -> str:
    if (
        type(start) is not int
        or not 0 < start <= _MAX_UINT64
        or type(size) is not int
        or not 0 < size <= _MAX_MEMORY_BYTES
        or start > _MAX_UINT64 - size
    ):
        raise LiveTraceTransportError("live hash span exceeds hard capacity")
    digest = hashlib.sha256()
    cursor = 0
    while cursor < size:
        chunk_size = min(_MAX_READ_BYTES, size - cursor)
        digest.update(driver.read_memory(start + cursor, chunk_size))
        cursor += chunk_size
    return digest.hexdigest()


def _hash_expected_object_span(
    driver: _Driver,
    *,
    held: RuntimeHeldObject,
    planned: ClosureObject,
    file_offset: int,
    size: int,
    object_bytes: bytes | None = None,
) -> str:
    """Hash loader-expected executable bytes from one held object FD."""
    if (
        type(file_offset) is not int
        or not 0 <= file_offset <= _MAX_UINT64
        or type(size) is not int
        or not 0 < size <= _MAX_MEMORY_BYTES
        or file_offset > _MAX_UINT64 - size
    ):
        raise LiveTraceTransportError("expected object span exceeds hard capacity")
    zero_intervals: list[tuple[int, int]] = []
    for segment in planned.executable_segments:
        if segment.memory_size <= segment.file_size:
            continue
        zero_start = segment.file_offset + segment.file_size
        zero_end = segment.file_offset + (
            _round_up_page(segment.virtual_address + segment.memory_size)
            - segment.virtual_address
        )
        zero_intervals.append((zero_start, zero_end))

    digest = hashlib.sha256()
    cursor = 0
    while cursor < size:
        chunk_size = min(_MAX_READ_BYTES, size - cursor)
        absolute = file_offset + cursor
        readable = min(chunk_size, max(0, held.size - absolute))
        if object_bytes is not None:
            if (
                type(object_bytes) is not bytes
                or len(object_bytes) != held.size
            ):
                raise LiveTraceTransportError(
                    "cached held-object bytes differ from inventory"
                )
            chunk = bytearray(object_bytes[absolute:absolute + readable])
        elif readable:
            chunk = bytearray(
                driver.read_object(
                    held.object_index,
                    absolute,
                    readable,
                )
            )
        else:
            chunk = bytearray()
        if len(chunk) < chunk_size:
            chunk.extend(b"\x00" * (chunk_size - len(chunk)))
        chunk_end = absolute + chunk_size
        for zero_start, zero_end in zero_intervals:
            start = max(absolute, zero_start)
            end = min(chunk_end, zero_end)
            if start < end:
                chunk[start - absolute:end - absolute] = b"\x00" * (end - start)
        digest.update(chunk)
        cursor += chunk_size
    return digest.hexdigest()


def _validate_and_seal_runtime_objects(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    snapshot: RuntimeSnapshot,
    held_objects: tuple[RuntimeHeldObject, ...],
    map_evidence: tuple[_MapFileEvidence, ...],
    held_object_bytes: tuple[bytes, ...] | None = None,
) -> RuntimeObjectSeal:
    policy = plan.live_object_policy
    if policy is None:
        raise LiveTraceTransportError("legacy plan cannot validate object evidence")
    if held_object_bytes is not None:
        if len(held_object_bytes) != len(held_objects):
            raise LiveTraceTransportError(
                "cached held-object count differs from inventory"
            )
        for held, value in zip(held_objects, held_object_bytes, strict=True):
            if (
                type(value) is not bytes
                or len(value) != held.size
                or hashlib.sha256(value).hexdigest() != held.sha256
            ):
                raise LiveTraceTransportError(
                    "cached held-object bytes differ from inventory"
                )
    by_map = {item.map_index: item for item in map_evidence}
    maps: list[RuntimeObjectMap] = []
    for index, row in enumerate(snapshot.maps):
        evidence = by_map.get(index)
        expected_live_sha256: str | None = None
        live_sha256: str | None = None
        if evidence is not None and "x" in row.permissions:
            held = held_objects[evidence.object_index]
            planned = policy.manifest.objects[evidence.object_index]
            span = row.end - row.start
            expected_live_sha256 = _hash_expected_object_span(
                driver,
                held=held,
                planned=planned,
                file_offset=row.file_offset,
                size=span,
                object_bytes=(
                    None
                    if held_object_bytes is None
                    else held_object_bytes[evidence.object_index]
                ),
            )
            live_sha256 = _hash_memory_span(driver, row.start, span)
        elif row.path == "[vdso]":
            span = row.end - row.start
            if span != policy.kernel_policy.vdso_size:
                raise LiveTraceTransportError("vDSO size differs from kernel policy")
            expected_live_sha256 = policy.kernel_policy.vdso_sha256
            live_sha256 = _hash_memory_span(driver, row.start, span)

        try:
            maps.append(
                RuntimeObjectMap(
                    row.start,
                    row.end,
                    row.permissions,
                    row.file_offset,
                    row.device,
                    row.inode,
                    row.path,
                    None if evidence is None else evidence.descriptor_number,
                    None if evidence is None else evidence.device,
                    None if evidence is None else evidence.inode,
                    None if evidence is None else evidence.size,
                    None if evidence is None else evidence.sha256,
                    expected_live_sha256,
                    live_sha256,
                )
            )
        except (TypeError, ValueError) as exc:
            raise LiveTraceTransportError(
                f"runtime object map is malformed: {exc}"
            ) from exc
    try:
        writable_fds = tuple(
            sorted(
                RuntimeWritableFd(row.number, row.target, row.device, row.inode)
                for row in snapshot.fds
                if row.writable
            )
        )
        return validate_runtime_object_bijection(
            policy.manifest,
            held_objects,
            tuple(maps),
            writable_fds,
            expected_closure_sha256=policy.expected_closure_sha256,
            expected_kernel_policy_sha256=(
                policy.expected_kernel_policy_sha256
            ),
            kernel_policy=policy.kernel_policy,
            snapshot_pid=snapshot.tracee_pid,
            snapshot_start_time_ticks=snapshot.start_time_ticks,
            snapshot_sha256=runtime_snapshot_digest(snapshot),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"runtime object bijection rejected: {exc}"
        ) from exc


def _parse_call_transition(driver: _Driver, kind: str) -> TraceEntry:
    fields = driver.read(kind, 10)
    try:
        return TraceEntry(
            _canonical_uint(fields[0], f"{kind} tid", minimum=1),
            _canonical_uint(fields[1], f"{kind} rip_before", minimum=1),
            _canonical_uint(fields[2], f"{kind} rip_after", minimum=1),
            _canonical_uint(fields[3], f"{kind} rsp_before", minimum=1),
            _canonical_uint(fields[4], f"{kind} rsp_after", minimum=1),
            _canonical_uint(fields[5], f"{kind} ssp_before", minimum=1),
            _canonical_uint(fields[6], f"{kind} ssp_after", minimum=1),
            _canonical_uint(fields[7], f"{kind} stack return", minimum=1),
            _canonical_uint(fields[8], f"{kind} shadow return", minimum=1),
            _digest(fields[9], f"{kind} byte digest"),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(f"{kind} is malformed: {exc}") from exc


def _parse_ordered_startup_transitions(
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    expected_pid: int,
    decoder_policy: object | None = None,
    decoder_seal: object | None = None,
) -> tuple[OrderedStartupTransition, MainEntryAnchor, TraceEntry | None]:
    """Read and validate the exact v5 startup-to-main evidence sequence."""
    policy = plan.ordered_startup_policy
    if policy is None:
        raise LiveTraceTransportError(
            "legacy plan cannot receive ordered-startup evidence"
        )

    startup_fields = driver.read("STARTUP_CALL", 12)
    try:
        startup = OrderedStartupTransition(
            _canonical_uint(startup_fields[0], "STARTUP_CALL tid", minimum=1),
            _canonical_uint(
                startup_fields[1], "STARTUP_CALL rip_before", minimum=1
            ),
            _canonical_uint(
                startup_fields[2], "STARTUP_CALL rip_after", minimum=1
            ),
            _canonical_uint(
                startup_fields[3], "STARTUP_CALL rsp_before", minimum=1
            ),
            _canonical_uint(
                startup_fields[4], "STARTUP_CALL rsp_after", minimum=1
            ),
            _canonical_uint(
                startup_fields[5], "STARTUP_CALL ssp_before", minimum=1
            ),
            _canonical_uint(
                startup_fields[6], "STARTUP_CALL ssp_after", minimum=1
            ),
            _canonical_uint(
                startup_fields[7], "STARTUP_CALL rbp_after"
            ),
            _canonical_uint(
                startup_fields[8], "STARTUP_CALL stack return", minimum=1
            ),
            _canonical_uint(
                startup_fields[9], "STARTUP_CALL shadow return", minimum=1
            ),
            _canonical_uint(
                startup_fields[10], "STARTUP_CALL libc load bias", minimum=1
            ),
            _digest(startup_fields[11], "STARTUP_CALL root-block digest"),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"STARTUP_CALL is malformed: {exc}"
        ) from exc

    decoder_main_call: TraceEntry | None = None
    if (decoder_policy is None) != (decoder_seal is None):
        raise LiveTraceTransportError(
            "decoder policy and runtime seal must be paired"
        )
    if decoder_policy is not None:
        if (
            type(decoder_policy) is not _live_decoder_module.LiveDecoderPolicy
            or type(decoder_seal) is not _live_decoder_module.LiveDecoderSeal
        ):
            raise LiveTraceTransportError(
                "ordered-startup decoder evidence has the wrong exact type"
            )
        driver._check_deadline()
        decoder_deadline = driver.decoder_deadline()
        decoder_policy.canonical_bytes(decoder_deadline)
        decoder_seal.canonical_bytes(decoder_deadline)
        driver._check_deadline()
        if not decoder_seal.allows_indirect_target(
            startup.rip_before, startup.rip_after
        ):
            raise LiveTraceTransportError(
                "root startup transition is absent from its decoder site rule"
            )
        decoder_main_call = _parse_call_transition(driver, "LIBC_MAIN_CALL")
        matching_span_rows = []
        for index, span in enumerate(decoder_policy.decoder_spans):
            if index % 64 == 0:
                driver._check_deadline()
            if span.location == decoder_policy.libc_main_call_site:
                matching_span_rows.append(span)
        matching_spans = tuple(matching_span_rows)
        if len(matching_spans) != 1:
            raise LiveTraceTransportError(
                "libc main call lacks one exact decoder span"
            )
        expected_return = startup.libc_load_bias + policy.main_return_offset
        if (
            expected_return > _MAX_UINT64
            or decoder_main_call.tid != expected_pid
            or decoder_main_call.rip_before
            != decoder_seal.absolute(decoder_policy.libc_main_call_site)
            or decoder_main_call.rip_after
            != decoder_seal.absolute(decoder_policy.main_target)
            or decoder_main_call.rsp_before < 8
            or decoder_main_call.ssp_before < 8
            or decoder_main_call.rsp_after
            != decoder_main_call.rsp_before - 8
            or decoder_main_call.ssp_after
            != decoder_main_call.ssp_before - 8
            or decoder_main_call.stack_return_rip != expected_return
            or decoder_main_call.shadow_return_rip != expected_return
            or decoder_main_call.byte_digest != matching_spans[0].raw_sha256
            or not decoder_seal.allows_indirect_target(
                decoder_main_call.rip_before, decoder_main_call.rip_after
            )
        ):
            raise LiveTraceTransportError(
                "libc main call differs from its decoder site rule"
            )

    main_fields = driver.read("MAIN_ENTRY", 15)
    observed_policy_sha256 = _digest(
        main_fields[14], "MAIN_ENTRY ordered-startup policy digest"
    )
    if observed_policy_sha256 != policy.policy_sha256:
        raise LiveTraceTransportError(
            "MAIN_ENTRY ordered-startup policy digest differs from plan"
        )
    try:
        main = MainEntryAnchor(
            _canonical_uint(main_fields[0], "MAIN_ENTRY tid", minimum=1),
            _canonical_uint(main_fields[1], "MAIN_ENTRY rip", minimum=1),
            _canonical_uint(main_fields[2], "MAIN_ENTRY rsp", minimum=1),
            _canonical_uint(main_fields[3], "MAIN_ENTRY ssp", minimum=1),
            _canonical_uint(main_fields[4], "MAIN_ENTRY rbp", minimum=1),
            _canonical_uint(
                main_fields[5], "MAIN_ENTRY stack return", minimum=1
            ),
            _canonical_uint(
                main_fields[6], "MAIN_ENTRY shadow main return", minimum=1
            ),
            _canonical_uint(
                main_fields[7], "MAIN_ENTRY shadow helper return", minimum=1
            ),
            _canonical_uint(
                main_fields[8], "MAIN_ENTRY shadow root return", minimum=1
            ),
            _canonical_uint(main_fields[9], "MAIN_ENTRY libc rbp", minimum=1),
            _canonical_uint(
                main_fields[10], "MAIN_ENTRY helper return", minimum=1
            ),
            _canonical_uint(
                main_fields[11], "MAIN_ENTRY libc saved rbp"
            ),
            _canonical_uint(
                main_fields[12], "MAIN_ENTRY libc return", minimum=1
            ),
            _canonical_uint(
                main_fields[13], "MAIN_ENTRY libc load bias", minimum=1
            ),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(f"MAIN_ENTRY is malformed: {exc}") from exc

    if startup.tid != expected_pid or main.tid != expected_pid:
        raise LiveTraceTransportError(
            "ordered-startup evidence belongs to another PID"
        )
    try:
        validate_ordered_startup_transitions(plan, startup, main)
    except (LiveParentError, TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"ordered-startup evidence rejected: {exc}"
        ) from exc
    if decoder_main_call is not None and (
        decoder_main_call.rip_after != main.rip
        or decoder_main_call.rsp_after != main.rsp
        or decoder_main_call.ssp_after != main.ssp
        or decoder_main_call.stack_return_rip != main.stack_return_rip
        or decoder_main_call.shadow_return_rip
        != main.shadow_main_return_rip
    ):
        raise LiveTraceTransportError(
            "libc main call and main-entry anchor disagree"
        )
    return startup, main, decoder_main_call


def _parse_entry(driver: _Driver) -> TraceEntry:
    return _parse_call_transition(driver, "ENTRY")


def _parse_stop(driver: _Driver) -> TraceStop:
    fields = driver.read("STOP", 4)
    try:
        return TraceStop(
            _canonical_uint(fields[0], "STOP tid", minimum=1),
            _canonical_uint(fields[1], "STOP rip", minimum=1),
            _canonical_uint(fields[2], "STOP rsp", minimum=1),
            _canonical_uint(fields[3], "STOP ssp", minimum=1),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(f"STOP is malformed: {exc}") from exc


def _parse_startup_seccomp_entry(
    fields: tuple[str, ...],
    *,
    policy_sha256: str,
    ticket_sha256: str,
) -> object:
    """Parse one exact v5d8e kernel syscall-info seccomp record."""
    if len(fields) != 15:
        raise LiveTraceTransportError("SYSCALL_ENTRY field count mismatch")
    if fields[:2] != (policy_sha256, ticket_sha256):
        raise LiveTraceTransportError("SYSCALL_ENTRY binding echo differs")
    try:
        return _startup_syscall_module.SeccompEntry(
            _canonical_uint(fields[2], "syscall entry tid", minimum=1),
            _canonical_uint(fields[3], "syscall entry op", maximum=0xFF),
            _canonical_uint(
                fields[4], "syscall entry architecture", maximum=(1 << 32) - 1
            ),
            _canonical_uint(fields[5], "syscall entry IP", minimum=1),
            _canonical_uint(fields[6], "syscall entry SP", minimum=1),
            _canonical_uint(
                fields[7],
                "syscall entry number",
                maximum=(1 << 31) - 1,
            ),
            tuple(
                _canonical_uint(value, f"syscall entry argument {index}")
                for index, value in enumerate(fields[8:14])
            ),
            _canonical_uint(
                fields[14], "syscall entry trace tag", maximum=0xFFFF
            ),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"SYSCALL_ENTRY is malformed: {exc}"
        ) from exc


def _parse_bootstrap_syscalls(driver: _Driver) -> int:
    """Validate the bounded pre-root lane without granting site authority."""
    fields = driver.read("BOOTSTRAP_SYSCALLS", 4)
    try:
        count = _canonical_uint(
            fields[0],
            "bootstrap syscall count",
            minimum=_BOOTSTRAP_SYSCALLS,
            maximum=_BOOTSTRAP_SYSCALLS,
        )
        sequence_observed = _canonical_uint(
            fields[1], "bootstrap sequence flag", minimum=1, maximum=1
        )
        sites_bound = _canonical_uint(
            fields[2], "bootstrap site-binding flag", maximum=0
        )
        non_authoritative = _canonical_uint(
            fields[3], "bootstrap authority flag", minimum=1, maximum=1
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"BOOTSTRAP_SYSCALLS is malformed: {exc}"
        ) from exc
    if sequence_observed != 1 or sites_bound != 0 or non_authoritative != 1:
        raise LiveTraceTransportError(
            "bootstrap syscall evidence changed its authority boundary"
        )
    return count


def _parse_startup_syscall_exit(
    fields: tuple[str, ...],
    *,
    policy_sha256: str,
    ticket_sha256: str,
) -> object:
    """Parse one exact v5d8e kernel syscall-info exit record."""
    if len(fields) != 9:
        raise LiveTraceTransportError("SYSCALL_EXIT field count mismatch")
    if fields[:2] != (policy_sha256, ticket_sha256):
        raise LiveTraceTransportError("SYSCALL_EXIT binding echo differs")
    try:
        is_error = _canonical_uint(
            fields[8], "syscall exit error flag", maximum=1
        )
        return _startup_syscall_module.SyscallExit(
            _canonical_uint(fields[2], "syscall exit tid", minimum=1),
            _canonical_uint(fields[3], "syscall exit op", maximum=0xFF),
            _canonical_uint(
                fields[4], "syscall exit architecture", maximum=(1 << 32) - 1
            ),
            _canonical_uint(fields[5], "syscall exit IP", minimum=1),
            _canonical_uint(fields[6], "syscall exit SP", minimum=1),
            _signed_int64(fields[7], "syscall exit return value"),
            bool(is_error),
        )
    except (TypeError, ValueError) as exc:
        raise LiveTraceTransportError(
            f"SYSCALL_EXIT is malformed: {exc}"
        ) from exc


def _parse_protected_stop(
    driver: _Driver,
    *,
    startup_syscall_session: object | None,
) -> TraceStop:
    """Parse an ordinary stop or fail through the D8E protected-window FSM."""
    if startup_syscall_session is None:
        return _parse_stop(driver)

    if (
        type(startup_syscall_session)
        is not _startup_syscall_module.StartupSyscallSession
    ):
        raise LiveTraceTransportError(
            "protected syscall session has the wrong exact type"
        )
    kind, fields = driver.read_one_of((("STOP", 4), ("SYSCALL_ENTRY", 15)))
    if kind == "STOP":
        try:
            return TraceStop(
                _canonical_uint(fields[0], "STOP tid", minimum=1),
                _canonical_uint(fields[1], "STOP rip", minimum=1),
                _canonical_uint(fields[2], "STOP rsp", minimum=1),
                _canonical_uint(fields[3], "STOP ssp", minimum=1),
            )
        except (TypeError, ValueError) as exc:
            raise LiveTraceTransportError(f"STOP is malformed: {exc}") from exc
    entry = _parse_startup_seccomp_entry(
        fields,
        policy_sha256=startup_syscall_session.policy_sha256,
        ticket_sha256="0" * 64,
    )
    try:
        startup_syscall_session.observe_seccomp_entry(entry)
    except _startup_syscall_module.StartupSyscallError as exc:
        raise LiveTraceTransportError(
            "syscall observed in the protected candidate window"
        ) from exc
    raise LiveTraceTransportError(
        "protected syscall was not rejected by the startup policy"
    )


def _bind_startup_syscall_session(
    *,
    collector_snapshot: object,
    decoder_seal: object,
    builder: Callable[[object, object, float], object],
    deadline_monotonic: float,
    tid: int,
) -> tuple[object, object]:
    """Mint and validate one exact post-ASLR D8E policy and session."""
    if (
        type(collector_snapshot)
        is not _collector_session_module.CollectorSessionSnapshot
        or type(decoder_seal) is not _live_decoder_module.LiveDecoderSeal
        or not callable(builder)
    ):
        raise LiveTraceTransportError(
            "startup-syscall binding lacks exact collector inputs"
        )
    try:
        policy = builder(
            collector_snapshot,
            decoder_seal,
            deadline_monotonic,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise LiveTraceTransportError(
            f"startup-syscall policy builder failed: {type(exc).__name__}"
        ) from exc
    if type(policy) is not _startup_syscall_module.StartupSyscallPolicy:
        raise LiveTraceTransportError(
            "startup-syscall builder returned the wrong exact type"
        )
    try:
        policy.canonical_bytes()
        if (
            policy.collector_snapshot_sha256
            != collector_snapshot.snapshot_sha256
            or policy.live_collector_provenance_bound is not False
            or policy.gap_free_history is not False
            or policy.confinement_complete is not False
            or policy.non_authoritative is not True
            or policy.verifier_authority is not False
            or policy.rollout_authority is not False
        ):
            raise LiveTraceTransportError(
                "startup-syscall policy differs from collector snapshot"
            )
        return policy, _startup_syscall_module.begin_startup_syscall_session(
            policy,
            tid=tid,
        )
    except LiveTraceTransportError:
        raise
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            f"startup-syscall policy is invalid: {type(exc).__name__}"
        ) from exc


def _bind_decoder_session(
    driver: _Driver,
    *,
    decoder_policy: object,
    decoder: Callable[[tuple[bytes, ...], RuntimeObjectSeal, float], object],
    object_bytes: tuple[bytes, ...],
    root_object_seal: RuntimeObjectSeal,
) -> object:
    if type(decoder_policy) is not _live_decoder_module.LiveDecoderPolicy:
        raise LiveTraceTransportError("decoder policy has the wrong exact type")
    decoder_deadline = driver.decoder_deadline()
    try:
        seal = decoder(object_bytes, root_object_seal, decoder_deadline)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise LiveTraceTransportError(
            f"held-object decoder callback failed: {type(exc).__name__}"
        ) from exc
    driver._check_deadline()
    if type(seal) is not _live_decoder_module.LiveDecoderSeal:
        raise LiveTraceTransportError(
            "held-object decoder returned the wrong exact seal type"
        )
    try:
        seal.canonical_bytes(decoder_deadline)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            f"held-object decoder seal is invalid: {exc}"
        ) from exc
    driver._check_deadline()
    root_object_seal_sha256 = root_object_seal.digest()
    driver._check_deadline()
    if (
        seal.policy_sha256 != decoder_policy.policy_sha256
        or seal.runtime_object_seal_sha256 != root_object_seal_sha256
        or seal.snapshot_pid != root_object_seal.snapshot_pid
        or seal.snapshot_start_time_ticks
        != root_object_seal.snapshot_start_time_ticks
        or seal.snapshot_sha256 != root_object_seal.snapshot_sha256
        or seal.load_biases != root_object_seal.load_biases
        or seal.complete_decoder_graph
        is not decoder_policy.complete_decoder_graph
        or seal.runtime_complete_graph_bound
        is not decoder_policy.complete_decoder_graph
        or seal.live_collector_provenance_bound is not False
        or seal.gap_free_history is not False
        or seal.confinement_complete is not False
        or seal.non_authoritative is not True
        or seal.verifier_authority is not False
        or seal.rollout_authority is not False
    ):
        raise LiveTraceTransportError(
            "held-object decoder seal differs from root runtime binding"
        )
    if decoder_policy.complete_decoder_graph and (
        seal.complete_graph_sha256 != decoder_policy.complete_graph_sha256
        or type(seal.runtime_graph_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", seal.runtime_graph_sha256) is None
        or type(seal.runtime_graph_instruction_count) is not int
        or seal.runtime_graph_instruction_count <= 0
    ):
        raise LiveTraceTransportError(
            "held-object decoder complete runtime graph is not bound"
        )
    driver.write(
        "BIND_DECODER",
        decoder_policy.policy_sha256,
        root_object_seal_sha256,
        seal.seal_sha256,
    )
    fields = driver.read("DECODER_BOUND", 3)
    if fields != (
        decoder_policy.policy_sha256,
        root_object_seal_sha256,
        seal.seal_sha256,
    ):
        raise LiveTraceTransportError("parent decoder binding echo differs")
    return seal


def _mint_collector_snapshot(
    decoder_seal: object,
    ordered_startup_policy: object,
    deadline_monotonic: float,
) -> object:
    """Mint D8 only from one exact complete runtime decoder seal."""
    if type(decoder_seal) is not _live_decoder_module.LiveDecoderSeal:
        raise LiveTraceTransportError("collector decoder seal has the wrong type")
    if type(ordered_startup_policy) is not OrderedStartupPolicy:
        raise LiveTraceTransportError(
            "collector startup policy has the wrong type"
        )
    if (
        decoder_seal.complete_decoder_graph is not True
        or decoder_seal.runtime_complete_graph_bound is not True
    ):
        raise LiveTraceTransportError(
            "collector requires one complete runtime graph"
        )
    try:
        runtime_index = (
            _runtime_block_index_module.build_runtime_decoder_block_index(
                decoder_seal,
                deadline_monotonic,
            )
        )
        return _collector_session_module.mint_collector_session_snapshot(
            runtime_index,
            ordered_startup_policy,
            deadline_monotonic,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            f"collector snapshot mint failed: {type(exc).__name__}"
        ) from exc


def _drive_collector_root_step(
    driver: _Driver,
    *,
    collector_snapshot: object,
    root_anchor: LiveDecoderRootAnchor,
) -> tuple[object, str]:
    """Execute and D8A-validate only the ordered-root block transition."""
    if (
        type(collector_snapshot)
        is not _collector_session_module.CollectorSessionSnapshot
    ):
        raise LiveTraceTransportError("collector snapshot has the wrong exact type")
    if type(root_anchor) is not LiveDecoderRootAnchor:
        raise LiveTraceTransportError(
            "collector root anchor has the wrong exact type"
        )

    initial = _collector_trace_module.CollectorStopState(
        root_anchor.tid,
        root_anchor.rip,
        root_anchor.rsp,
        root_anchor.ssp,
    )
    try:
        trace = _collector_trace_module.begin_collector_trace(
            collector_snapshot,
            initial,
        )
        block = collector_snapshot.block_at(initial.rip)
        if block is None:
            raise LiveTraceTransportError("collector root lacks one D8 block")
        live_bytes = driver.read_memory(
            block.start_rip,
            block.end_rip - block.start_rip,
        )

        def read_word(address: int) -> int:
            return int.from_bytes(driver.read_memory(address, 8), "little")

        ticket = trace.prepare_resume(live_bytes, read_word)
        if (
            ticket.terminator != "call_indirect"
            or len(ticket.expected_next_rips) != 1
        ):
            raise LiveTraceTransportError(
                "collector ordered root lacks one indirect execution target"
            )
        driver.write(
            "COLLECTOR_ROOT_STEP",
            collector_snapshot.snapshot_sha256,
            ticket.ticket_sha256,
            _uint(ticket.before.tid),
            _uint(ticket.before.rip),
            _uint(ticket.before.rsp),
            _uint(ticket.before.ssp),
            _uint(ticket.expected_next_rips[0]),
            _uint(ticket.expected_rsp),
            _uint(ticket.expected_ssp),
            resume=True,
        )
        fields = driver.read("COLLECTOR_STOP", 6)
        if fields[:2] != (
            collector_snapshot.snapshot_sha256,
            ticket.ticket_sha256,
        ):
            raise LiveTraceTransportError("collector stop binding echo differs")
        after = _collector_trace_module.CollectorStopState(
            _canonical_uint(fields[2], "collector stop tid", minimum=1),
            _canonical_uint(fields[3], "collector stop rip", minimum=1),
            _canonical_uint(fields[4], "collector stop rsp", minimum=1),
            _canonical_uint(fields[5], "collector stop ssp", minimum=1),
        )
        transition = trace.complete_stop(ticket, after, read_word)
        driver.write(
            "STARTUP_GO",
            collector_snapshot.decoder_seal_sha256,
            collector_snapshot.snapshot_sha256,
            trace.transcript_sha256,
            resume=True,
        )
        return transition, trace.transcript_sha256
    except LiveTraceTransportError:
        raise
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            f"collector root transition failed: {type(exc).__name__}"
        ) from exc


def _drive_collector_startup_path(
    driver: _Driver,
    *,
    collector_snapshot: object,
    root_anchor: LiveDecoderRootAnchor,
    main_target_rip: int,
    terminal_target_rip: int | None = None,
    startup_syscall_session: object | None = None,
    session_binding_sha256: str | None = None,
    max_steps: int = _MAX_TRACE_STEPS,
) -> tuple[
    tuple[object, ...],
    tuple[CollectorStepReplayEvidence, ...],
    str,
]:
    """Ticket the sealed ordered-root path through main to one target."""
    if (
        type(collector_snapshot)
        is not _collector_session_module.CollectorSessionSnapshot
    ):
        raise LiveTraceTransportError("collector snapshot has the wrong exact type")
    if type(root_anchor) is not LiveDecoderRootAnchor:
        raise LiveTraceTransportError(
            "collector root anchor has the wrong exact type"
        )
    if type(max_steps) is not int or not 1 <= max_steps <= _MAX_TRACE_STEPS:
        raise LiveTraceTransportError(
            "collector startup step limit exceeds its hard capacity"
        )
    if (
        startup_syscall_session is not None
        and type(startup_syscall_session)
        is not _startup_syscall_module.StartupSyscallSession
    ):
        raise LiveTraceTransportError(
            "collector startup syscall session has the wrong exact type"
        )
    target_rip = (
        main_target_rip
        if terminal_target_rip is None
        else terminal_target_rip
    )
    if (
        type(main_target_rip) is not int
        or not 0 < main_target_rip <= _MAX_UINT64
        or type(target_rip) is not int
        or not 0 < target_rip <= _MAX_UINT64
        or collector_snapshot.snapshot_pid != root_anchor.tid
    ):
        raise LiveTraceTransportError("collector startup target is malformed")
    if session_binding_sha256 is not None and (
        type(session_binding_sha256) is not str
        or _DIGEST_RE.fullmatch(session_binding_sha256) is None
        or startup_syscall_session is not None
    ):
        raise LiveTraceTransportError(
            "collector zero-session binding is malformed"
        )

    initial = _collector_trace_module.CollectorStopState(
        root_anchor.tid,
        root_anchor.rip,
        root_anchor.rsp,
        root_anchor.ssp,
    )
    transitions: list[object] = []
    replay_rows: list[CollectorStepReplayEvidence] = []
    visited_rips: set[int] = set()
    main_reached = False
    try:
        trace = (
            _collector_trace_module.begin_collector_trace(
                collector_snapshot,
                initial,
                session_binding_sha256=session_binding_sha256,
            )
            if session_binding_sha256 is not None
            else _collector_trace_module.begin_collector_trace(
                collector_snapshot,
                initial,
            )
        )
        while trace.current_stop.rip != target_rip:
            current = trace.current_stop
            if len(transitions) >= max_steps:
                raise LiveTraceTransportError(
                    "collector startup path exceeds its step cap"
                )
            if startup_syscall_session is None:
                if current.rip in visited_rips:
                    raise LiveTraceTransportError(
                        "collector startup path repeats without a syscall policy"
                    )
                visited_rips.add(current.rip)
            block = collector_snapshot.block_at(current.rip)
            if block is None:
                raise LiveTraceTransportError(
                    "collector startup RIP lacks one D8 block"
                )
            live_bytes = driver.read_memory(
                block.start_rip,
                block.end_rip - block.start_rip,
            )
            word_reads: list[tuple[int, int]] = []

            def read_word(address: int) -> int:
                value = int.from_bytes(
                    driver.read_memory(address, 8), "little"
                )
                word_reads.append((address, value))
                return value

            ticket = trace.prepare_resume(live_bytes, read_word)
            syscall_ordinal: int | None = None
            if ticket.terminator == "syscall":
                if startup_syscall_session is None:
                    raise LiveTraceTransportError(
                        "collector syscall block lacks one startup policy"
                    )
                syscall_ordinal = startup_syscall_session.ordinal
                driver.write(
                    "COLLECTOR_SYSCALL_STEP",
                    collector_snapshot.snapshot_sha256,
                    ticket.ticket_sha256,
                    startup_syscall_session.policy_sha256,
                    _uint(syscall_ordinal),
                    _uint(ticket.before.tid),
                    _uint(ticket.before.rip),
                    _uint(ticket.before.rsp),
                    _uint(ticket.before.ssp),
                    _uint(ticket.expected_rsp),
                    _uint(ticket.expected_ssp),
                    resume=True,
                )
                entry_fields = driver.read("SYSCALL_ENTRY", 15)
                entry = _parse_startup_seccomp_entry(
                    entry_fields,
                    policy_sha256=startup_syscall_session.policy_sha256,
                    ticket_sha256=ticket.ticket_sha256,
                )
                startup_syscall_session.observe_seccomp_entry(entry)
                driver.write(
                    "SYSCALL_EXIT_GO",
                    startup_syscall_session.policy_sha256,
                    ticket.ticket_sha256,
                    _uint(syscall_ordinal),
                    resume=True,
                )
                exit_fields = driver.read("SYSCALL_EXIT", 9)
                exit_stop = _parse_startup_syscall_exit(
                    exit_fields,
                    policy_sha256=startup_syscall_session.policy_sha256,
                    ticket_sha256=ticket.ticket_sha256,
                )
                startup_syscall_session.observe_syscall_exit(exit_stop)
            elif ticket.ordinal == 0:
                if (
                    ticket.terminator != "call_indirect"
                    or len(ticket.expected_next_rips) != 1
                ):
                    raise LiveTraceTransportError(
                        "collector ordered root lacks one indirect target"
                    )
                driver.write(
                    "COLLECTOR_ROOT_STEP",
                    collector_snapshot.snapshot_sha256,
                    ticket.ticket_sha256,
                    _uint(ticket.before.tid),
                    _uint(ticket.before.rip),
                    _uint(ticket.before.rsp),
                    _uint(ticket.before.ssp),
                    _uint(ticket.expected_next_rips[0]),
                    _uint(ticket.expected_rsp),
                    _uint(ticket.expected_ssp),
                    *(
                        (session_binding_sha256,)
                        if session_binding_sha256 is not None
                        else ()
                    ),
                    resume=True,
                )
            else:
                driver.write(
                    "COLLECTOR_STEP",
                    collector_snapshot.snapshot_sha256,
                    ticket.ticket_sha256,
                    _uint(ticket.before.tid),
                    _uint(ticket.before.rip),
                    _uint(ticket.before.rsp),
                    _uint(ticket.before.ssp),
                    _uint(ticket.expected_rsp),
                    _uint(ticket.expected_ssp),
                    *(
                        (session_binding_sha256,)
                        if session_binding_sha256 is not None
                        else ()
                    ),
                    resume=True,
                )
            fields = driver.read(
                "COLLECTOR_STOP",
                7 if session_binding_sha256 is not None else 6,
            )
            if fields[:2] != (
                collector_snapshot.snapshot_sha256,
                ticket.ticket_sha256,
            ) or (
                session_binding_sha256 is not None
                and fields[6] != session_binding_sha256
            ):
                raise LiveTraceTransportError(
                    "collector stop binding echo differs"
                )
            after = _collector_trace_module.CollectorStopState(
                _canonical_uint(fields[2], "collector stop tid", minimum=1),
                _canonical_uint(fields[3], "collector stop rip", minimum=1),
                _canonical_uint(fields[4], "collector stop rsp", minimum=1),
                _canonical_uint(fields[5], "collector stop ssp", minimum=1),
            )
            transition = trace.complete_stop(ticket, after, read_word)
            transitions.append(transition)
            replay_rows.append(CollectorStepReplayEvidence(
                live_bytes,
                tuple(word_reads),
                "singleblock",
                5,
                2,
            ))
            if after.rip == main_target_rip:
                if main_reached:
                    raise LiveTraceTransportError(
                        "collector startup path repeats main entry"
                    )
                main_reached = True

        if len(transitions) < 2 or not main_reached:
            raise LiveTraceTransportError(
                "collector path reached its target without exact main"
            )
        if startup_syscall_session is None:
            driver.write(
                "STARTUP_GO",
                collector_snapshot.decoder_seal_sha256,
                collector_snapshot.snapshot_sha256,
                trace.transcript_sha256,
                _uint(len(transitions)),
                *(
                    (session_binding_sha256,)
                    if session_binding_sha256 is not None
                    else ()
                ),
                resume=True,
            )
        else:
            if (
                startup_syscall_session.phase != "startup"
                or startup_syscall_session.ordinal
                != _startup_syscall_module.RETURNING_STARTUP_SYSCALLS
            ):
                raise LiveTraceTransportError(
                    "collector path lacks the exact startup syscall sequence"
                )
            driver.write(
                "STARTUP_GO",
                collector_snapshot.decoder_seal_sha256,
                collector_snapshot.snapshot_sha256,
                trace.transcript_sha256,
                _uint(len(transitions)),
                startup_syscall_session.policy_sha256,
                startup_syscall_session.transcript_sha256,
                _uint(startup_syscall_session.ordinal),
                resume=True,
            )
        return (
            tuple(transitions),
            tuple(replay_rows),
            trace.transcript_sha256,
        )
    except LiveTraceTransportError:
        raise
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            f"collector startup path failed: {type(exc).__name__}"
        ) from exc


def _parse_typed_parent_registers(
    fields: tuple[str, ...],
    *,
    offset: int,
    label: str,
) -> _TypedParentRegisters:
    """Parse one fixed-shape x86-64 register row owned by the parent."""
    if len(fields) != offset + 5 + len(_TYPED_GPR_NAMES):
        raise LiveTraceTransportError(
            f"{label} fixed register field count mismatch"
        )
    available_text = fields[offset + 4]
    if available_text not in {"0", "1"}:
        raise LiveTraceTransportError(
            f"{label} SSP availability is not canonical bool"
        )
    row = _TypedParentRegisters(
        _canonical_uint(fields[offset], f"{label} tid", minimum=1),
        _canonical_uint(fields[offset + 1], f"{label} rip", minimum=1),
        _canonical_uint(fields[offset + 2], f"{label} rsp", minimum=1),
        _canonical_uint(fields[offset + 3], f"{label} ssp"),
        available_text == "1",
        tuple(
            _canonical_uint(fields[offset + 5 + ordinal], f"{label} {name}")
            for ordinal, name in enumerate(_TYPED_GPR_NAMES)
        ),
    )
    if row.register("rsp") != row.rsp:
        raise LiveTraceTransportError(
            f"{label} fixed register row has two different RSP values"
        )
    if row.ssp_available is (row.ssp == 0):
        raise LiveTraceTransportError(
            f"{label} SSP value differs from its availability"
        )
    return row


def _typed_transport_session_binding(
    *,
    nonce: str,
    plan_sha256: str,
    snapshot_sha256: str,
    parent_pid: int,
    parent_start_time_ticks: int,
    tracee_start_time_ticks: int,
    initial_stop: object,
    session_inputs: (
        CurrentRunZeroSyscallSessionInputs | ZeroSyscallSessionInputs
    ),
) -> str:
    if type(session_inputs) is CurrentRunZeroSyscallSessionInputs:
        pre_root_policy_sha256 = session_inputs.pre_root_policy.policy_sha256
        pre_root_policy_match_sha256 = None
    elif type(session_inputs) is ZeroSyscallSessionInputs:
        pre_root_policy_sha256 = session_inputs.pre_root_policy_sha256
        pre_root_policy_match_sha256 = (
            session_inputs.pre_root_policy_match_sha256
        )
    else:
        raise ValueError("typed collector session inputs have wrong exact type")
    payload = {
        "initial_stop": list(initial_stop),
        "nonce": nonce,
        "parent_pid": parent_pid,
        "parent_start_time_ticks": parent_start_time_ticks,
        "plan_sha256": plan_sha256,
        "pre_root_policy_sha256": pre_root_policy_sha256,
        "pre_root_policy_match_sha256": pre_root_policy_match_sha256,
        "trace_all_launcher_sha256": (
            session_inputs.trace_all_launcher_sha256
        ),
        "calibration_zero_observation_sha256": (
            session_inputs.calibration_zero_observation_sha256
        ),
        "protocol_version": _COLLECTOR_TYPED_VERSION,
        "snapshot_sha256": snapshot_sha256,
        "tracee_pid": initial_stop.tid,
        "tracee_start_time_ticks": tracee_start_time_ticks,
    }
    return hashlib.sha256(
        _TYPED_SESSION_DOMAIN
        + json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()


def _validate_typed_bridge_plan(
    snapshot: object,
    plan: LiveParentPlan,
    current_run_inputs: CurrentRunZeroSyscallSessionInputs,
) -> None:
    """Bind the isolated bridge to the exact held current-run plan."""
    if type(plan) is not LiveParentPlan:
        raise ValueError("typed collector host bridge requires exact live plan")
    try:
        plan.attest_integrity()
        attest_launcher(plan)
        current_run_inputs.attest_trace_all_launcher(plan.launcher_sha256)
        metadata = current_run_inputs.pre_root_policy.payload()
    except (LiveParentError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            "typed collector current-run launcher attestation failed"
        ) from exc
    object_policy = plan.live_object_policy
    ordered_policy = plan.ordered_startup_policy
    if (
        object_policy is None
        or ordered_policy is None
        or metadata.get("elf_sha256") != plan.elf_sha256
        or metadata.get("live_object_policy_sha256")
        != object_policy.policy_sha256
        or metadata.get("object_manifest_sha256")
        != object_policy.expected_closure_sha256
        or metadata.get("ordered_startup_policy_sha256")
        != ordered_policy.policy_sha256
        or metadata.get("trace_all_launcher_sha256")
        != plan.launcher_sha256
        or metadata.get("root_entry_rip") != ordered_policy.root_entry_rip
        or metadata.get("root_return_rip") != ordered_policy.root_return_rip
        or getattr(snapshot, "ordered_startup_policy_sha256", None)
        != ordered_policy.policy_sha256
    ):
        raise ValueError(
            "typed collector current-run plan binding differs"
        )


def _preflight_typed_bridge(
    blocks: tuple[object, ...],
    instructions: tuple[object, ...],
    initial_rip: int,
    max_steps: int,
) -> None:
    """Reject unsupported graphs and budgets before the first wire frame."""
    if (
        type(blocks) is not tuple
        or type(instructions) is not tuple
        or any(
            type(row) is not _collector_session_module.TypedCollectorBlock
            for row in blocks
        )
        or any(
            type(row)
            is not _collector_session_module.TypedCollectorInstruction
            for row in instructions
        )
    ):
        raise ValueError("typed collector preflight tables are malformed")
    by_start = {block.start_rip: block for block in blocks}
    if len(by_start) != len(blocks) or initial_rip not in by_start:
        raise ValueError("typed collector preflight root is absent")
    if any(
        not 0 < row.size <= _MAX_READ_BYTES
        for row in instructions
    ) or any(
        not 0 < block.end_rip - block.start_rip <= _MAX_READ_BYTES
        for block in blocks
    ):
        raise ValueError("typed collector live span exceeds memory-read capacity")
    pending: list[tuple[int, tuple[int, ...]]] = [(initial_rip, ())]
    visited: set[tuple[int, tuple[int, ...]]] = set()
    all_starts = tuple(by_start)
    while pending:
        rip, return_stack = pending.pop()
        state = (rip, return_stack)
        if state in visited:
            continue
        if len(visited) >= min(
            _MAX_TYPED_PREFLIGHT_STATES,
            max_steps * max(4, len(blocks)),
        ):
            raise ValueError(
                "typed collector preflight graph state capacity exceeded"
            )
        block = by_start.get(rip)
        if block is None:
            raise ValueError("typed collector reachable successor is unsealed")
        visited.add(state)
        if block.terminator == "syscall":
            raise ValueError(
                "typed collector host bridge does not support reachable syscalls"
            )
        if block.terminator == "call_direct":
            successors = (block.direct_target_rip,)
            next_stack = return_stack + (block.fallthrough_rip,)
        elif block.terminator == "call_indirect":
            successors = block.indirect_target_rips
            next_stack = return_stack + (block.fallthrough_rip,)
        elif block.terminator == "jump_direct":
            successors = (block.direct_target_rip,)
            next_stack = return_stack
        elif block.terminator == "jump_indirect":
            successors = block.indirect_target_rips
            next_stack = return_stack
        elif block.terminator == "conditional":
            successors = (block.fallthrough_rip, block.direct_target_rip)
            next_stack = return_stack
        elif block.terminator == "ret":
            if return_stack:
                successors = (return_stack[-1],)
                next_stack = return_stack[:-1]
            else:
                # An entry RET without one modeled caller consumes live data;
                # conservatively treat every sealed block as reachable.
                successors = all_starts
                next_stack = return_stack
        elif block.terminator == "trap":
            successors = ()
            next_stack = return_stack
        else:
            raise ValueError(
                "typed collector preflight terminator is unsupported"
            )
        if len(next_stack) > len(blocks):
            raise ValueError(
                "typed collector preflight recursive call depth is unbounded"
            )
        if any(
            type(successor) is not int or successor not in by_start
            for successor in successors
        ):
            raise ValueError(
                "typed collector reachable successor is unsealed"
            )
        pending.extend(
            (successor, next_stack)
            for successor in successors
            if (successor, next_stack) not in visited
        )
    required_frames = (
        _TYPED_FIXED_FRAMES + max_steps * _TYPED_FRAMES_PER_STEP
    )
    required_wire = (
        _TYPED_FIXED_WIRE_BYTES + max_steps * _TYPED_WIRE_BYTES_PER_STEP
    )
    required_memory = (
        _TYPED_FIXED_MEMORY_BYTES
        + max_steps * _TYPED_MEMORY_BYTES_PER_STEP
    )
    if (
        required_frames > _MAX_FRAMES
        or required_wire > _MAX_WIRE_BYTES
        or required_memory > _MAX_MEMORY_BYTES
    ):
        raise ValueError("typed collector host bridge exceeds preflight capacity")


def _remaining_typed_step_capacity(driver: _Driver) -> int:
    """Return the conservative typed-step budget left on this connection."""
    if type(driver) is not _Driver or any(
        type(value) is not int or value < 0
        for value in (
            getattr(driver, "frames", None),
            getattr(driver, "wire_bytes", None),
            getattr(driver, "memory_bytes", None),
        )
    ):
        raise ValueError("typed collector driver counters are malformed")
    remaining_frames = _MAX_FRAMES - driver.frames
    remaining_wire = _MAX_WIRE_BYTES - driver.wire_bytes
    remaining_memory = _MAX_MEMORY_BYTES - driver.memory_bytes
    if (
        remaining_frames < _TYPED_FIXED_FRAMES
        or remaining_wire < _TYPED_FIXED_WIRE_BYTES
        or remaining_memory < _TYPED_FIXED_MEMORY_BYTES
    ):
        return 0
    return min(
        (remaining_frames - _TYPED_FIXED_FRAMES)
        // _TYPED_FRAMES_PER_STEP,
        (remaining_wire - _TYPED_FIXED_WIRE_BYTES)
        // _TYPED_WIRE_BYTES_PER_STEP,
        (remaining_memory - _TYPED_FIXED_MEMORY_BYTES)
        // _TYPED_MEMORY_BYTES_PER_STEP,
        _MAX_TYPED_TRACE_STEPS,
    )


def _typed_request_fields(
    *,
    snapshot_sha256: str,
    session_binding: str,
    chain_sha256: str,
    resume_ordinal: int,
    block_ordinal: int,
    request: object,
    before: object,
) -> tuple[str, ...]:
    """Encode one exact typed input request for parent capture."""
    if (
        type(request)
        is not _typed_trace_module.TypedCollectorInputRequest
        or type(before) is not _typed_trace_module.TypedCollectorStopState
    ):
        raise LiveTraceTransportError("typed collector capture request is malformed")
    instruction_present = request.instruction_index is not None
    source_present = request.source_register is not None
    if instruction_present is not (request.runtime_address is not None):
        raise LiveTraceTransportError(
            "typed collector capture instruction presence differs"
        )
    if source_present:
        if request.source_register not in _TYPED_GPR_NAMES:
            raise LiveTraceTransportError(
                "typed collector capture source register is unsupported"
            )
        source_index = _TYPED_GPR_NAMES.index(request.source_register)
    else:
        source_index = 0
    return (
        snapshot_sha256,
        session_binding,
        chain_sha256,
        _uint(resume_ordinal),
        _uint(block_ordinal),
        request.resume_mode,
        _uint(request.block_start_rip),
        "1" if instruction_present else "0",
        _uint(request.instruction_index if instruction_present else 0),
        _uint(request.runtime_address if instruction_present else 0),
        "1" if request.input_required else "0",
        "1" if source_present else "0",
        _uint(source_index),
        "1" if request.memory_required else "0",
        "1" if request.post_register_required else "0",
        _uint(before.tid),
        _uint(before.rip),
        _uint(before.rsp),
        _uint(before.ssp),
        "1" if before.ssp_available else "0",
    )


def _replay_typed_bridge_evidence(
    snapshot: object,
    initial_stop: object,
    session_binding: str,
    evidence: tuple[TypedCollectorStepReplayEvidence, ...],
    terminal_live_bytes: bytes,
) -> tuple[tuple[object, ...], object]:
    """Replay all parent evidence before it can escape the bridge."""
    replay = _typed_trace_module.begin_typed_collector_trace(
        snapshot,
        initial_stop,
        session_binding_sha256=session_binding,
    )
    transitions: list[object] = []

    def reader(
        rows: tuple[tuple[int, int], ...],
    ) -> tuple[Callable[[int], int], list[tuple[int, int]]]:
        pending = list(rows)

        def read_word(address: int) -> int:
            if not pending or pending[0][0] != address:
                raise LiveTraceTransportError(
                    "typed collector replay word order differs"
                )
            return pending.pop(0)[1]

        return read_word, pending

    capture_tokens: set[str] = set()
    for row in evidence:
        if row.capture_token in capture_tokens:
            raise LiveTraceTransportError(
                "typed collector replay capture token repeats"
            )
        capture_tokens.add(row.capture_token)
        request = replay.next_input_request()
        if request != row.request:
            raise LiveTraceTransportError(
                "typed collector replay request differs"
            )
        pre_reader, pending_pre = reader(row.prepare_word_reads)
        ticket = replay.prepare_resume(
            row.live_bytes,
            row.instruction_input,
            pre_reader,
        )
        if pending_pre:
            raise LiveTraceTransportError(
                "typed collector replay left pre-stop words"
            )
        if (
            ticket.resume_mode != row.resume_mode
            or row.stop_signal != 5
            or row.siginfo_code != 2
            or row.ptrace_event != 0
        ):
            raise LiveTraceTransportError(
                "typed collector replay resume/stop metadata differs"
            )
        post_reader, pending_post = reader(row.post_word_reads)
        transitions.append(replay.complete_stop(
            ticket,
            row.observation,
            post_reader,
        ))
        if pending_post:
            raise LiveTraceTransportError(
                "typed collector replay left post-stop words"
            )
    result = replay.finish_terminal(terminal_live_bytes)
    return tuple(transitions), result


def _drive_typed_collector_driver(
    snapshot: object,
    initial_stop: object,
    driver: _Driver,
    *,
    plan: LiveParentPlan,
    session_inputs: (
        CurrentRunZeroSyscallSessionInputs | ZeroSyscallSessionInputs
    ),
    expected_parent_identity: tuple[int, int] | None,
    expected_tracee_identity: tuple[int, int],
    max_steps: int = _MAX_TYPED_TRACE_STEPS,
) -> TypedCollectorHostBridgeResult:
    """Drive v5d8h on one existing, already-sequenced parent connection.

    An integrated caller supplies the authenticated D8H session and parent/
    tracee identities from the current-run prelude.  The standalone wrapper
    below uses the stricter raw-policy path only for its isolated handshake.
    """
    if (
        type(snapshot)
        is not _collector_session_module.CollectorSessionSnapshot
        or snapshot.schema_version
        != _collector_session_module.TYPED_SCHEMA_VERSION
    ):
        raise ValueError("typed collector host bridge requires schema-v2 snapshot")
    if (
        type(initial_stop) is not _typed_trace_module.TypedCollectorStopState
        or initial_stop.ssp_available is not True
        or initial_stop.ssp == 0
        or initial_stop.tid != snapshot.snapshot_pid
    ):
        raise ValueError(
            "typed collector host bridge requires an exact SHSTK stop"
        )
    if type(max_steps) is not int or not 1 <= max_steps <= _MAX_TYPED_TRACE_STEPS:
        raise ValueError("typed collector host bridge step cap is malformed")
    if type(driver) is not _Driver:
        raise ValueError("typed collector host bridge driver has wrong type")
    if max_steps > _remaining_typed_step_capacity(driver):
        raise ValueError(
            "typed collector host bridge exceeds remaining transport capacity"
        )
    if (
        driver.version != _COLLECTOR_TYPED_VERSION
        or _NONCE_RE.fullmatch(driver.nonce) is None
        or driver.plan_sha256 != plan.plan_sha256
    ):
        raise ValueError("typed collector host bridge driver binding differs")
    if (
        type(expected_tracee_identity) is not tuple
        or len(expected_tracee_identity) != 2
        or any(
            type(value) is not int or value <= 0
            for value in expected_tracee_identity
        )
        or expected_tracee_identity
        != (snapshot.snapshot_pid, snapshot.snapshot_start_time_ticks)
    ):
        raise ValueError("typed collector expected tracee identity differs")
    if type(session_inputs) is CurrentRunZeroSyscallSessionInputs:
        if expected_parent_identity is not None:
            raise ValueError(
                "typed collector raw session cannot pre-bind a parent"
            )
        _validate_typed_bridge_plan(snapshot, plan, session_inputs)
    elif type(session_inputs) is ZeroSyscallSessionInputs:
        if (
            type(expected_parent_identity) is not tuple
            or len(expected_parent_identity) != 2
            or any(
                type(value) is not int or value <= 0
                for value in expected_parent_identity
            )
        ):
            raise ValueError(
                "typed collector effective session needs parent identity"
            )
        try:
            plan.attest_integrity()
            attest_launcher(plan)
            session_inputs.attest_trace_all_launcher(plan.launcher_sha256)
        except (LiveParentError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "typed collector effective session attestation failed"
            ) from exc
        ordered_policy = plan.ordered_startup_policy
        if (
            ordered_policy is None
            or snapshot.ordered_startup_policy_sha256
            != ordered_policy.policy_sha256
        ):
            raise ValueError(
                "typed collector effective session plan binding differs"
            )
    else:
        raise ValueError("typed collector session inputs have wrong exact type")
    try:
        instructions, _effects, blocks, _programs = (
            snapshot.typed_trace_components()
        )
        _preflight_typed_bridge(
            blocks,
            instructions,
            initial_stop.rip,
            max_steps,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("typed collector host bridge preflight failed") from exc
    try:
        driver.write(
            "TYPED_COLLECTOR_BIND",
            snapshot.snapshot_sha256,
            _uint(snapshot.snapshot_pid),
            _uint(snapshot.snapshot_start_time_ticks),
            _uint(initial_stop.rip),
            _uint(initial_stop.rsp),
            _uint(initial_stop.ssp),
            "1",
        )
        bound = driver.read("TYPED_COLLECTOR_BOUND", 9)
        if bound[0] != snapshot.snapshot_sha256:
            raise LiveTraceTransportError(
                "typed collector parent bound another snapshot"
            )
        parent_pid = _canonical_uint(
            bound[1], "typed collector parent pid", minimum=1
        )
        parent_start_time_ticks = _canonical_uint(
            bound[2], "typed collector parent start time", minimum=1
        )
        if (
            expected_parent_identity is not None
            and (parent_pid, parent_start_time_ticks)
            != expected_parent_identity
        ):
            raise LiveTraceTransportError(
                "typed collector parent identity differs from prelude"
            )
        if parent_pid == initial_stop.tid:
            raise LiveTraceTransportError(
                "typed collector parent and tracee identities overlap"
            )
        tracee_pid = _canonical_uint(
            bound[3], "typed collector tracee pid", minimum=1
        )
        tracee_start_time_ticks = _canonical_uint(
            bound[4], "typed collector tracee start time", minimum=1
        )
        if (
            tracee_pid != snapshot.snapshot_pid
            or tracee_start_time_ticks != snapshot.snapshot_start_time_ticks
        ):
            raise LiveTraceTransportError(
                "typed collector tracee identity differs from snapshot"
            )
        if bound[8] != "1":
            raise LiveTraceTransportError(
                "typed collector bound stop lacks SHSTK"
            )
        bound_stop = _typed_trace_module.TypedCollectorStopState(
            tracee_pid,
            _canonical_uint(bound[5], "typed collector bound rip", minimum=1),
            _canonical_uint(bound[6], "typed collector bound rsp", minimum=1),
            _canonical_uint(bound[7], "typed collector bound ssp", minimum=1),
            True,
        )
        if bound_stop != initial_stop:
            raise LiveTraceTransportError(
                "typed collector parent initial stop differs"
            )
        session_binding = _typed_transport_session_binding(
            nonce=driver.nonce,
            plan_sha256=plan.plan_sha256,
            snapshot_sha256=snapshot.snapshot_sha256,
            parent_pid=parent_pid,
            parent_start_time_ticks=parent_start_time_ticks,
            tracee_start_time_ticks=tracee_start_time_ticks,
            initial_stop=initial_stop,
            session_inputs=session_inputs,
        )
        driver.write(
            "TYPED_COLLECTOR_BOUND_ACK",
            snapshot.snapshot_sha256,
            session_binding,
        )
        trace = _typed_trace_module.begin_typed_collector_trace(
            snapshot,
            initial_stop,
            session_binding_sha256=session_binding,
        )
        transitions: list[object] = []
        replay_rows: list[TypedCollectorStepReplayEvidence] = []
        capture_tokens: set[str] = set()
        singleblock_count = 0
        singlestep_count = 0

        def staged_reader(
            rows: list[tuple[int, int]],
        ) -> Callable[[int], int]:
            def read_word(address: int) -> int:
                value = int.from_bytes(
                    driver.read_memory(address, 8),
                    "little",
                )
                rows.append((address, value))
                return value

            return read_word

        while True:
            entry_block = snapshot.block_at(trace.current_stop.rip)
            if (
                type(entry_block) is _collector_session_module.TypedCollectorBlock
                and entry_block.terminator == "trap"
            ):
                terminal_live_bytes = driver.read_memory(
                    entry_block.start_rip,
                    entry_block.end_rip - entry_block.start_rip,
                )
                trace_result = trace.finish_terminal(terminal_live_bytes)
                break
            if len(transitions) >= max_steps:
                raise LiveTraceTransportError(
                    "typed collector host bridge exceeded its step cap"
                )
            request = trace.next_input_request()
            block = snapshot.block_at(request.block_start_rip)
            if type(block) is not _collector_session_module.TypedCollectorBlock:
                raise LiveTraceTransportError(
                    "typed collector request lacks one sealed block"
                )
            request_fields = _typed_request_fields(
                snapshot_sha256=snapshot.snapshot_sha256,
                session_binding=session_binding,
                chain_sha256=trace.transcript_sha256,
                resume_ordinal=trace.resume_count,
                block_ordinal=trace.completed_block_count,
                request=request,
                before=trace.current_stop,
            )
            driver.write("TYPED_COLLECTOR_PRE_REGS", *request_fields)
            register_fields = driver.read(
                "TYPED_COLLECTOR_REGS",
                len(request_fields) + 1 + 5 + len(_TYPED_GPR_NAMES),
            )
            if register_fields[:len(request_fields)] != request_fields:
                raise LiveTraceTransportError(
                    "typed collector capture request echo differs"
                )
            capture_token = register_fields[len(request_fields)]
            if (
                _NONCE_RE.fullmatch(capture_token) is None
                or capture_token in capture_tokens
            ):
                raise LiveTraceTransportError(
                    "typed collector capture token is malformed or replayed"
                )
            capture_tokens.add(capture_token)
            before_registers = _parse_typed_parent_registers(
                register_fields,
                offset=len(request_fields) + 1,
                label="typed collector pre-register",
            )
            if (
                before_registers.ssp_available is not True
                or before_registers.ssp == 0
            ):
                raise LiveTraceTransportError(
                    "typed collector pre-register lacks SHSTK"
                )
            expected_before = trace.current_stop
            if (
                before_registers.tid,
                before_registers.rip,
                before_registers.rsp,
                before_registers.ssp,
                before_registers.ssp_available,
            ) != tuple(expected_before):
                raise LiveTraceTransportError(
                    "typed collector pre-registers differ from current stop"
                )
            capture_word_reads: list[tuple[int, int]] = []
            input_row = None
            if request.input_required:
                if (
                    type(request.instruction_index) is not int
                    or not 0 <= request.instruction_index < len(instructions)
                    or type(request.runtime_address) is not int
                    or type(request.source_register) is not str
                ):
                    raise LiveTraceTransportError(
                        "typed collector input request is malformed"
                    )
                source_value = before_registers.register(
                    request.source_register
                )
                memory_address: int | None = None
                memory_value: int | None = None
                if request.memory_required:
                    effect = snapshot.stack_effect_at(request.runtime_address)
                    displacement = (
                        None if effect is None else effect.rsp_displacement
                    )
                    if type(displacement) is not int:
                        raise LiveTraceTransportError(
                            "typed collector memory effect lacks displacement"
                        )
                    memory_address = source_value + displacement
                    if not 0 < memory_address <= _MAX_UINT64:
                        raise LiveTraceTransportError(
                            "typed collector memory address exceeds uint64"
                        )
                    memory_value = staged_reader(capture_word_reads)(
                        memory_address
                    )
                input_row = _typed_trace_module.TypedCollectorInstructionInput(
                    request.instruction_index,
                    request.runtime_address,
                    before_registers.rsp,
                    before_registers.ssp,
                    True,
                    request.source_register,
                    source_value,
                    memory_address,
                    memory_value,
                )
            if request.resume_mode == _typed_trace_module.RESUME_SINGLE_STEP:
                if type(request.instruction_index) is not int:
                    raise LiveTraceTransportError(
                        "typed collector single-step lacks instruction index"
                    )
                instruction = instructions[request.instruction_index]
                if (
                    type(instruction)
                    is not _collector_session_module.TypedCollectorInstruction
                ):
                    raise LiveTraceTransportError(
                        "typed collector instruction row has wrong type"
                    )
                span_start = instruction.runtime_address
                span_size = instruction.size
            elif request.resume_mode == _typed_trace_module.RESUME_SINGLE_BLOCK:
                span_start = block.start_rip
                span_size = block.end_rip - block.start_rip
            else:
                raise LiveTraceTransportError(
                    "typed collector requested an unsupported resume mode"
                )
            live_bytes = driver.read_memory(span_start, span_size)
            prepare_word_reads: list[tuple[int, int]] = []
            ticket = trace.prepare_resume(
                live_bytes,
                input_row,
                staged_reader(prepare_word_reads),
            )
            command = (
                "TYPED_COLLECTOR_SINGLESTEP"
                if ticket.resume_mode == _typed_trace_module.RESUME_SINGLE_STEP
                else "TYPED_COLLECTOR_SINGLEBLOCK"
            )
            driver.write(
                command,
                snapshot.snapshot_sha256,
                session_binding,
                capture_token,
                ticket.ticket_sha256,
                ticket.chain_sha256,
                _uint(ticket.resume_ordinal),
                _uint(ticket.block_ordinal),
                "1" if ticket.block_completed else "0",
                _uint(ticket.before.tid),
                _uint(ticket.before.rip),
                _uint(ticket.before.rsp),
                _uint(ticket.before.ssp),
                _uint(ticket.expected_rsp),
                _uint(ticket.expected_ssp),
                "1" if ticket.expected_ssp_available else "0",
                resume=True,
            )
            stop_fields = driver.read(
                "TYPED_COLLECTOR_STOP",
                11 + 5 + len(_TYPED_GPR_NAMES),
            )
            if stop_fields[:8] != (
                snapshot.snapshot_sha256,
                session_binding,
                capture_token,
                ticket.ticket_sha256,
                ticket.resume_mode,
                _uint(ticket.resume_ordinal),
                _uint(ticket.block_ordinal),
                "1" if ticket.block_completed else "0",
            ):
                raise LiveTraceTransportError(
                    "typed collector post-stop binding echo differs"
                )
            if stop_fields[8:11] != ("5", "2", "0"):
                raise LiveTraceTransportError(
                    "typed collector post-stop is not immediate TRAP_TRACE"
                )
            after_registers = _parse_typed_parent_registers(
                stop_fields,
                offset=11,
                label="typed collector post-register",
            )
            if (
                after_registers.ssp_available is not True
                or after_registers.ssp == 0
            ):
                raise LiveTraceTransportError(
                    "typed collector post-register lacks SHSTK"
                )
            after = _typed_trace_module.TypedCollectorStopState(
                after_registers.tid,
                after_registers.rip,
                after_registers.rsp,
                after_registers.ssp,
                True,
            )
            post_name = ticket.expected_post_register_name
            observation = _typed_trace_module.TypedCollectorPostObservation(
                after,
                post_name,
                (
                    None
                    if post_name is None
                    else after_registers.register(post_name)
                ),
            )
            post_word_reads: list[tuple[int, int]] = []
            transition = trace.complete_stop(
                ticket,
                observation,
                staged_reader(post_word_reads),
            )
            transitions.append(transition)
            replay_rows.append(TypedCollectorStepReplayEvidence(
                capture_token,
                request,
                input_row,
                live_bytes,
                tuple(capture_word_reads),
                tuple(prepare_word_reads),
                observation,
                tuple(post_word_reads),
                ticket.resume_mode,
            ))
            if ticket.resume_mode == _typed_trace_module.RESUME_SINGLE_STEP:
                singlestep_count += 1
            else:
                singleblock_count += 1

        replay_transitions, replay_result = _replay_typed_bridge_evidence(
            snapshot,
            initial_stop,
            session_binding,
            tuple(replay_rows),
            terminal_live_bytes,
        )
        if replay_transitions != tuple(transitions) or replay_result != trace_result:
            raise LiveTraceTransportError(
                "typed collector replay result differs from live trace"
            )
        driver.write(
            "TYPED_COLLECTOR_FINISH",
            snapshot.snapshot_sha256,
            session_binding,
            trace_result.transcript_sha256,
            _uint(trace_result.resume_count),
            _uint(trace_result.completed_block_count),
        )
        finished = driver.read("TYPED_COLLECTOR_FINISHED", 9)
        expected_finish = (
            snapshot.snapshot_sha256,
            session_binding,
            trace_result.transcript_sha256,
            _uint(trace_result.resume_count),
            _uint(trace_result.completed_block_count),
        )
        if finished[:5] != expected_finish:
            raise LiveTraceTransportError(
                "typed collector terminal binding echo differs"
            )
        if finished[5:] != ("1", "1", "1", "1"):
            raise LiveTraceTransportError(
                "typed collector terminal cleanup evidence differs"
            )
        cleanup = LiveTraceCleanupEvidence(True, True, True, True)
        if type(session_inputs) is CurrentRunZeroSyscallSessionInputs:
            _validate_typed_bridge_plan(snapshot, plan, session_inputs)
        else:
            plan.attest_integrity()
            attest_launcher(plan)
            session_inputs.attest_trace_all_launcher(plan.launcher_sha256)
        return TypedCollectorHostBridgeResult(
            snapshot_sha256=snapshot.snapshot_sha256,
            session_binding_sha256=session_binding,
            parent_pid=parent_pid,
            parent_start_time_ticks=parent_start_time_ticks,
            transitions=tuple(transitions),
            replay_evidence=tuple(replay_rows),
            terminal_live_bytes=terminal_live_bytes,
            trace_result=trace_result,
            singleblock_count=singleblock_count,
            singlestep_count=singlestep_count,
            cleanup_evidence=cleanup,
        )
    except BaseException as exc:
        driver.abort()
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        if isinstance(exc, LiveTraceTransportError):
            raise
        if isinstance(exc, (TypeError, ValueError, RuntimeError, OSError, EOFError)):
            raise LiveTraceTransportError(str(exc)) from exc
        raise LiveTraceTransportError(
            f"unexpected typed collector bridge fault: {type(exc).__name__}"
        ) from exc


def run_typed_collector_host_bridge(
    snapshot: object,
    initial_stop: object,
    transport: LiveTraceLineTransport,
    *,
    nonce: str,
    plan: LiveParentPlan,
    current_run_inputs: CurrentRunZeroSyscallSessionInputs,
    timeout_seconds: float = 15.0,
    max_steps: int = _MAX_TYPED_TRACE_STEPS,
    clock: Callable[[], float] = time.monotonic,
) -> TypedCollectorHostBridgeResult:
    """Drive one isolated v5d8h typed handshake for focused host use.

    Production lifecycle integration reuses ``_drive_typed_collector_driver``
    with the sequenced driver, authenticated parent identity, and effective
    current-run D8H session minted by the preceding pre-root exchange.
    """
    if type(current_run_inputs) is not CurrentRunZeroSyscallSessionInputs:
        raise ValueError(
            "typed collector host bridge requires exact current-run inputs"
        )
    if type(nonce) is not str or _NONCE_RE.fullmatch(nonce) is None:
        raise ValueError("typed collector host bridge nonce is malformed")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or not 0 < float(timeout_seconds) <= _MAX_TIMEOUT_SECONDS
    ):
        raise ValueError("typed collector host bridge timeout is malformed")
    if not callable(getattr(transport, "read_line", None)) or not callable(
        getattr(transport, "write", None)
    ):
        raise ValueError("typed collector host bridge transport is malformed")
    if not callable(clock):
        raise ValueError("typed collector host bridge clock is malformed")
    started = clock()
    if (
        isinstance(started, bool)
        or not isinstance(started, (int, float))
        or not math.isfinite(float(started))
    ):
        raise ValueError("typed collector host bridge clock is invalid")
    deadline = float(started) + float(timeout_seconds)
    if not math.isfinite(deadline):
        raise ValueError("typed collector host bridge deadline is invalid")
    if type(plan) is not LiveParentPlan:
        raise ValueError("typed collector host bridge requires exact live plan")
    driver = _Driver(
        transport,
        nonce=nonce,
        plan_sha256=plan.plan_sha256,
        version=_COLLECTOR_TYPED_VERSION,
        deadline=deadline,
        clock=clock,
    )
    return _drive_typed_collector_driver(
        snapshot,
        initial_stop,
        driver,
        plan=plan,
        session_inputs=current_run_inputs,
        expected_parent_identity=None,
        expected_tracee_identity=(
            getattr(snapshot, "snapshot_pid", 0),
            getattr(snapshot, "snapshot_start_time_ticks", 0),
        ),
        max_steps=max_steps,
    )


def _candidate_block_site_targets(
    plan: LiveParentPlan,
    decoder_policy: object,
    decoder_seal: object,
    deadline_monotonic: float,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Expand terminator-site authority to every matching candidate block."""
    if (
        type(decoder_policy) is not _live_decoder_module.LiveDecoderPolicy
        or type(decoder_seal) is not _live_decoder_module.LiveDecoderSeal
        or decoder_policy.candidate_graph_complete is not True
        or decoder_policy.candidate_indirect_targets_bound is not True
        or decoder_policy.candidate_manifest_sha256 != plan.manifest_sha256
    ):
        raise LiveTraceTransportError("candidate decoder graph is not bound")
    try:
        decoder_policy.canonical_bytes(deadline_monotonic)
        decoder_seal.canonical_bytes(deadline_monotonic)
        site_rules = tuple(
            (
                decoder_seal.absolute(rule.site),
                rule.terminator,
                tuple(
                    decoder_seal.absolute(target)
                    for target in rule.allowed_targets
                ),
            )
            for rule in decoder_policy.indirect_site_rules
            if rule.authority_kind == "independent_candidate"
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise LiveTraceTransportError(
            "candidate decoder site authority is invalid"
        ) from exc
    if (
        site_rules != tuple(sorted(site_rules))
        or len({site for site, _terminator, _targets in site_rules})
        != len(site_rules)
    ):
        raise LiveTraceTransportError(
            "candidate decoder site authority is not canonical"
        )
    site_addresses = tuple(site for site, _terminator, _targets in site_rules)
    block_starts = {block.start_rip for block in plan.blocks}
    rows: list[tuple[int, tuple[int, ...]]] = []
    used_sites: set[int] = set()
    for index, block in enumerate(plan.blocks):
        if index % 256 == 0:
            if time.monotonic() >= deadline_monotonic:
                raise LiveTraceTransportError(
                    "candidate block-site binding deadline expired"
                )
        if block.edge_kind not in {"call_indirect", "jump_indirect"}:
            continue
        first = bisect_left(site_addresses, block.start_rip)
        last = bisect_left(site_addresses, block.end_rip, lo=first)
        matches = tuple(
            (site, targets)
            for site, terminator, targets in site_rules[first:last]
            if terminator == block.edge_kind
        )
        if len(matches) != 1 or not set(matches[0][1]) <= block_starts:
            raise LiveTraceTransportError(
                "candidate indirect block lacks one exact decoder site rule"
            )
        used_sites.add(matches[0][0])
        rows.append((block.start_rip, matches[0][1]))
    if used_sites != {site for site, _terminator, _targets in site_rules}:
        raise LiveTraceTransportError(
            "candidate decoder site rule lacks a canonical trace block"
        )
    canonical = tuple(sorted(rows))
    if len({site for site, _targets in canonical}) != len(canonical):
        raise LiveTraceTransportError("candidate trace block rules are duplicated")
    return canonical


def _require_done(
    driver: _Driver,
    *,
    decoder_seal_sha256: str | None = None,
) -> LiveTraceCleanupEvidence:
    fields = driver.read("DONE", 5 if decoder_seal_sha256 is not None else 4)
    expected = (
        ("1", "1", "1", "1")
        if decoder_seal_sha256 is None
        else ("1", "1", "1", "1", decoder_seal_sha256)
    )
    if fields != expected:
        raise LiveTraceTransportError(
            "DONE cleanup requires pidfd kill, reap, proc absence, and "
            "waitpid drain to ECHILD with exact decoder-session echo"
        )
    return LiveTraceCleanupEvidence(True, True, True, True)


def _dynamic_plt_topology(tracee_tid: int, session_sha256: str) -> SingleTaskTopology:
    """Represent the parent's exact one-root-task checks on both step edges."""
    task_set_sha256 = hashlib.sha256(
        b"c-models-dynamic-plt-single-task-v1\0"
        + tracee_tid.to_bytes(8, "little")
    ).hexdigest()
    return SingleTaskTopology(
        root_tid=tracee_tid,
        task_set_sha256=task_set_sha256,
        observation_sha256=session_sha256,
        task_count=1,
        clone_event_count=0,
        fork_event_count=0,
        vfork_event_count=0,
    )


def _drive_dynamic_plt_live_bridge(
    driver: _Driver,
    inventory: object,
    *,
    root_anchor: LiveDecoderRootAnchor,
    decoder_seal: object,
    nonce: str,
    live_instructions: tuple[bytes, ...],
) -> object:
    """Drive every safe jump plan through one restored decoder-root tracee."""
    if (
        type(inventory)
        is not _dynamic_plt_slot_trace_module.DynamicPltSlotPlanInventory
        or type(root_anchor) is not LiveDecoderRootAnchor
        or type(getattr(decoder_seal, "seal_sha256", None)) is not str
    ):
        raise LiveTraceTransportError("dynamic PLT live inputs have wrong lineage")
    inventory.canonical_bytes()
    plans = inventory.plans
    if (
        not plans
        or any(item.terminator != "jump_indirect" for item in plans)
        or type(live_instructions) is not tuple
        or len(live_instructions) != len(plans)
    ):
        raise LiveTraceTransportError(
            "dynamic PLT live excursion requires an all-jump nonempty inventory"
        )
    session_sha256 = hashlib.sha256(
        b"c-models-dynamic-plt-live-session-v1\0"
        + bytes.fromhex(inventory.inventory_sha256)
        + bytes.fromhex(decoder_seal.seal_sha256)
        + bytes.fromhex(nonce)
        + root_anchor.tid.to_bytes(8, "little")
        + root_anchor.rip.to_bytes(8, "little")
        + root_anchor.rsp.to_bytes(8, "little")
        + root_anchor.ssp.to_bytes(8, "little")
    ).hexdigest()
    topology = _dynamic_plt_topology(root_anchor.tid, session_sha256)
    session = _dynamic_plt_slot_trace_module.begin_dynamic_plt_slot_session(
        inventory,
        tracee_tid=root_anchor.tid,
        session_sha256=session_sha256,
    )
    for ordinal, (plan, live_instruction) in enumerate(
        zip(plans, live_instructions, strict=True)
    ):
        driver.write(
            "DYNAMIC_PLT_PREPARE",
            inventory.inventory_sha256,
            session_sha256,
            _uint(ordinal),
            _uint(plan.instruction_runtime_address),
            _uint(plan.instruction_size),
            _uint(plan.slot_runtime_address),
            _uint(plan.expected_runtime_target),
        )
        prepared = driver.read("DYNAMIC_PLT_PREPARED", 10)
        if (
            _digest(prepared[0], "dynamic PLT prepared inventory")
            != inventory.inventory_sha256
            or _digest(prepared[1], "dynamic PLT prepared session")
            != session_sha256
            or _canonical_uint(prepared[2], "dynamic PLT prepared ordinal")
            != ordinal
            or _canonical_uint(
                prepared[3], "dynamic PLT prepared TID", minimum=1
            )
            != root_anchor.tid
            or _canonical_uint(
                prepared[4], "dynamic PLT prepared site", minimum=1
            )
            != plan.instruction_runtime_address
            or _canonical_uint(
                prepared[5], "dynamic PLT prepared slot", minimum=1
            )
            != plan.slot_runtime_address
            or _canonical_uint(
                prepared[6], "dynamic PLT prepared target", minimum=1
            )
            != plan.expected_runtime_target
            or _canonical_uint(
                prepared[7], "dynamic PLT restored RIP", minimum=1
            )
            != root_anchor.rip
            or _canonical_uint(
                prepared[8], "dynamic PLT restored RSP", minimum=1
            )
            != root_anchor.rsp
            or _canonical_uint(
                prepared[9], "dynamic PLT restored SSP", minimum=1
            )
            != root_anchor.ssp
        ):
            raise LiveTraceTransportError("dynamic PLT prepared frame differs")
        ticket = session.prepare_resume(
            site_runtime_address=plan.instruction_runtime_address,
            live_instruction_bytes=live_instruction,
            topology=topology,
            read_word=lambda address, expected=plan: (
                expected.expected_runtime_target
                if address == expected.slot_runtime_address
                else (_ for _ in ()).throw(
                    LiveTraceTransportError("dynamic PLT pre-read address differs")
                )
            ),
        )
        driver.write(
            "DYNAMIC_PLT_SINGLESTEP",
            inventory.inventory_sha256,
            session_sha256,
            _uint(ordinal),
            ticket.ticket_sha256,
            _uint(plan.instruction_runtime_address),
            _uint(plan.slot_runtime_address),
            _uint(plan.expected_runtime_target),
            resume=True,
        )
        stopped = driver.read("DYNAMIC_PLT_STOP", 11)
        if (
            _digest(stopped[0], "dynamic PLT stop inventory")
            != inventory.inventory_sha256
            or _digest(stopped[1], "dynamic PLT stop session")
            != session_sha256
            or _canonical_uint(stopped[2], "dynamic PLT stop ordinal")
            != ordinal
            or _digest(stopped[3], "dynamic PLT stop ticket")
            != ticket.ticket_sha256
        ):
            raise LiveTraceTransportError("dynamic PLT stop frame differs")
        after_tid = _canonical_uint(
            stopped[4], "dynamic PLT stop TID", minimum=1
        )
        after_rip = _canonical_uint(
            stopped[5], "dynamic PLT stop RIP", minimum=1
        )
        stopped_slot = _canonical_uint(
            stopped[6], "dynamic PLT stop slot", minimum=1
        )
        stopped_value = _canonical_uint(
            stopped[7], "dynamic PLT stop value", minimum=1
        )
        if (
            stopped_slot != plan.slot_runtime_address
            or stopped_value != plan.expected_runtime_target
            or _canonical_uint(
                stopped[8], "dynamic PLT post-restore RIP", minimum=1
            )
            != root_anchor.rip
            or _canonical_uint(
                stopped[9], "dynamic PLT post-restore RSP", minimum=1
            )
            != root_anchor.rsp
            or _canonical_uint(
                stopped[10], "dynamic PLT post-restore SSP", minimum=1
            )
            != root_anchor.ssp
        ):
            raise LiveTraceTransportError("dynamic PLT stop restoration differs")
        session.complete_stop(
            ticket,
            after_tid=after_tid,
            after_rip=after_rip,
            stop_signal=5,
            signal_code=2,
            ptrace_event=0,
            topology=topology,
            read_word=lambda address, expected=plan, value=stopped_value: (
                value
                if address == expected.slot_runtime_address
                else (_ for _ in ()).throw(
                    LiveTraceTransportError("dynamic PLT post-read address differs")
                )
            ),
        )
    result = _dynamic_plt_slot_trace_module.finish_dynamic_plt_live_bridge(session)
    driver.write(
        "DYNAMIC_PLT_FINISH",
        inventory.inventory_sha256,
        session_sha256,
        _uint(result.transition_count),
        result.final_chain_sha256,
    )
    finished = driver.read("DYNAMIC_PLT_FINISHED", 7)
    if (
        _digest(finished[0], "dynamic PLT finished inventory")
        != inventory.inventory_sha256
        or _digest(finished[1], "dynamic PLT finished session")
        != session_sha256
        or _canonical_uint(finished[2], "dynamic PLT finished count", minimum=1)
        != result.transition_count
        or _digest(finished[3], "dynamic PLT finished chain")
        != result.final_chain_sha256
        or _canonical_uint(finished[4], "dynamic PLT final RIP", minimum=1)
        != root_anchor.rip
        or _canonical_uint(finished[5], "dynamic PLT final RSP", minimum=1)
        != root_anchor.rsp
        or _canonical_uint(finished[6], "dynamic PLT final SSP", minimum=1)
        != root_anchor.ssp
    ):
        raise LiveTraceTransportError("dynamic PLT finished frame differs")
    result.canonical_bytes()
    return result


def _drive_ordinary_plt_slot_protection(
    driver: _Driver,
    protection_plan: object,
    runtime_binding: object,
    resolver_monitor_plan: object | None,
    nonzero_monitor_plan: object | None,
    glob_dat_monitor_plan: object | None,
    startup_singleton_monitor_plan: object | None,
    lazy_jump_slot_monitor_plan: object | None = None,
    loader_relro_root_observation: object | None = None,
    terminal_zero_root_observation: object | None = None,
    *,
    root_anchor: LiveDecoderRootAnchor,
    decoder_seal: object,
    nonce: str,
) -> tuple[
    object,
    object | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    tuple[object, ...] | None,
    object | None,
    object | None,
]:
    """Execute every planned span, restore root, then install kill-all."""

    if (
        type(protection_plan)
        is not _ordinary_plt_protection_module.OrdinaryPltSlotProtectionPlan
        or type(runtime_binding)
        is not _confined_application_module.ConfinementApplicationRuntimeBinding
        or type(root_anchor) is not LiveDecoderRootAnchor
        or type(getattr(decoder_seal, "seal_sha256", None)) is not str
        or (
            resolver_monitor_plan is not None
            and type(resolver_monitor_plan)
            is not _resolver_terminal_module
            .MissingRipResolverTerminalMonitorPlan
        )
        or (
            nonzero_monitor_plan is not None
            and type(nonzero_monitor_plan)
            is not _nonzero_terminal_module.NonzeroAddendTerminalMonitorPlan
        )
        or (
            glob_dat_monitor_plan is not None
            and type(glob_dat_monitor_plan)
            is not _glob_dat_terminal_module.GlobDatTerminalMonitorPlan
        )
        or (
            startup_singleton_monitor_plan is not None
            and type(startup_singleton_monitor_plan)
            is not _startup_singleton_module.StartupSingletonMonitorPlan
        )
        or (
            lazy_jump_slot_monitor_plan is not None
            and type(lazy_jump_slot_monitor_plan)
            is not _lazy_jump_slot_module.LazyJumpSlotLiveMonitorPlan
        )
        or (
            sum(plan is not None for plan in (
                nonzero_monitor_plan,
                glob_dat_monitor_plan,
                startup_singleton_monitor_plan,
            )) > 1
        )
        or (
            lazy_jump_slot_monitor_plan is not None
            and (
                startup_singleton_monitor_plan is None
                or nonzero_monitor_plan is not None
                or glob_dat_monitor_plan is not None
            )
        )
        or (
            loader_relro_root_observation is not None
            and (
                type(loader_relro_root_observation)
                is not _loader_relro_hook_module.LoaderRelroHookRootObservation
                or loader_relro_root_observation.phase != "root"
                or startup_singleton_monitor_plan is None
                or lazy_jump_slot_monitor_plan is None
            )
        )
        or (
            terminal_zero_root_observation is not None
            and (
                type(terminal_zero_root_observation)
                is not _terminal_zero_callback_module
                .RelocationAbsentTerminalZeroRootObservation
                or terminal_zero_root_observation.phase != "root"
                or loader_relro_root_observation is None
                or startup_singleton_monitor_plan is None
                or lazy_jump_slot_monitor_plan is None
            )
        )
    ):
        raise LiveTraceTransportError(
            "ordinary PLT protection inputs have wrong exact lineage"
        )
    plan_state = protection_plan.canonical_bytes()
    resolver_state = b""
    if resolver_monitor_plan is not None:
        if not resolver_monitor_plan._fast_validate():
            raise LiveTraceTransportError(
                "resolver terminal monitor local mint is stale"
            )
        resolver_state = resolver_monitor_plan._state_bytes()
    nonzero_state = b""
    if nonzero_monitor_plan is not None:
        if not nonzero_monitor_plan._fast_validate():
            raise LiveTraceTransportError(
                "nonzero-addend terminal monitor local mint is stale"
            )
        nonzero_state = nonzero_monitor_plan._state_bytes()
    glob_dat_state = b""
    if glob_dat_monitor_plan is not None:
        if not glob_dat_monitor_plan._fast_validate():
            raise LiveTraceTransportError(
                "GLOB_DAT terminal monitor local mint is stale"
            )
        glob_dat_state = glob_dat_monitor_plan._state_bytes()
    startup_singleton_state = b""
    if startup_singleton_monitor_plan is not None:
        if not startup_singleton_monitor_plan._fast_validate():
            raise LiveTraceTransportError(
                "startup singleton monitor local mint is stale"
            )
        startup_singleton_state = startup_singleton_monitor_plan._state_bytes()
    lazy_jump_slot_state = b""
    if lazy_jump_slot_monitor_plan is not None:
        if not lazy_jump_slot_monitor_plan._fast_validate():
            raise LiveTraceTransportError(
                "lazy JUMP_SLOT monitor local mint is stale"
            )
        lazy_jump_slot_state = lazy_jump_slot_monitor_plan._state_bytes()
    loader_relro_root_state = b""
    if loader_relro_root_observation is not None:
        loader_relro_root_state = loader_relro_root_observation.canonical_bytes()
    terminal_zero_root_state = b""
    if terminal_zero_root_observation is not None:
        terminal_zero_root_state = (
            terminal_zero_root_observation.canonical_bytes()
        )
    if (
        resolver_monitor_plan is not None
        and resolver_monitor_plan._ordinary_plan is not protection_plan
    ):
        raise LiveTraceTransportError(
            "resolver terminal monitor crossed ordinary plan lineage"
        )
    if (
        nonzero_monitor_plan is not None
        and nonzero_monitor_plan._ordinary_plan is not protection_plan
    ):
        raise LiveTraceTransportError(
            "nonzero-addend terminal monitor crossed ordinary plan lineage"
        )
    if (
        glob_dat_monitor_plan is not None
        and glob_dat_monitor_plan._ordinary_plan is not protection_plan
    ):
        raise LiveTraceTransportError(
            "GLOB_DAT terminal monitor crossed ordinary plan lineage"
        )
    if (
        startup_singleton_monitor_plan is not None
        and startup_singleton_monitor_plan._ordinary_plan is not protection_plan
    ):
        raise LiveTraceTransportError(
            "startup singleton monitor crossed ordinary plan lineage"
        )
    if (
        lazy_jump_slot_monitor_plan is not None
        and lazy_jump_slot_monitor_plan._ordinary_plan is not protection_plan
    ):
        raise LiveTraceTransportError(
            "lazy JUMP_SLOT monitor crossed ordinary plan lineage"
        )
    runtime_binding.canonical_bytes()
    bridge = _confined_application_module.make_confinement_i4d0_bridge(
        runtime_binding._application_plan,
        runtime_binding,
    )
    bridge.canonical_bytes()
    session_sha256 = hashlib.sha256(
        b"c-models-ordinary-plt-slot-protection-live-v1\0"
        + hashlib.sha256(plan_state).digest()
        + (
            b""
            if resolver_monitor_plan is None
            else b"resolver-monitor-v1\0"
            + hashlib.sha256(resolver_state).digest()
        )
        + (
            b""
            if nonzero_monitor_plan is None
            else b"nonzero-addend-monitor-v1\0"
            + hashlib.sha256(nonzero_state).digest()
        )
        + (
            b""
            if glob_dat_monitor_plan is None
            else b"glob-dat-terminal-zero-monitor-v1\0"
            + hashlib.sha256(glob_dat_state).digest()
        )
        + (
            b""
            if startup_singleton_monitor_plan is None
            else b"startup-singleton-terminal-monitor-v1\0"
            + hashlib.sha256(startup_singleton_state).digest()
        )
        + (
            b""
            if lazy_jump_slot_monitor_plan is None
            else b"lazy-jump-slot-terminal-monitor-v1\0"
            + hashlib.sha256(lazy_jump_slot_state).digest()
        )
        + (
            b""
            if loader_relro_root_observation is None
            else b"loader-relro-hook-monitor-v1\0"
            + hashlib.sha256(loader_relro_root_state).digest()
        )
        + (
            b""
            if terminal_zero_root_observation is None
            else b"terminal-zero-callback-monitor-v1\0"
            + hashlib.sha256(terminal_zero_root_state).digest()
        )
        + bytes.fromhex(runtime_binding.binding_sha256)
        + bytes.fromhex(decoder_seal.seal_sha256)
        + bytes.fromhex(nonce)
        + root_anchor.tid.to_bytes(8, "little")
        + root_anchor.rip.to_bytes(8, "little")
        + root_anchor.rsp.to_bytes(8, "little")
        + root_anchor.ssp.to_bytes(8, "little")
    ).hexdigest()
    driver.write(
        "PLT_PROTECTION_BEGIN",
        protection_plan.plan_sha256,
        session_sha256,
        _uint(protection_plan.slot_count),
        _uint(protection_plan.mprotect_call_count),
        _uint(bridge.syscall_gadget.runtime_address),
        _uint(bridge.kill_all_program.instruction_runtime_address),
        _uint(bridge.kill_all_program.fprog_runtime_address),
    )
    begun = driver.read("PLT_PROTECTION_BEGUN", 7)
    if (
        _digest(begun[0], "ordinary PLT begun plan")
        != protection_plan.plan_sha256
        or _digest(begun[1], "ordinary PLT begun session") != session_sha256
        or _canonical_uint(begun[2], "ordinary PLT root tid", minimum=1)
        != root_anchor.tid
        or _canonical_uint(begun[3], "ordinary PLT root rip", minimum=1)
        != root_anchor.rip
        or _canonical_uint(begun[4], "ordinary PLT root rsp", minimum=1)
        != root_anchor.rsp
        or _canonical_uint(begun[5], "ordinary PLT root ssp", minimum=1)
        != root_anchor.ssp
    ):
        raise LiveTraceTransportError("ordinary PLT protection begin differs")
    filter_count_before = _canonical_uint(
        begun[6], "ordinary PLT pre-filter count", minimum=1
    )
    if resolver_monitor_plan is not None:
        driver.write(
            "RESOLVER_MONITOR_BEGIN",
            protection_plan.plan_sha256,
            session_sha256,
            resolver_monitor_plan.plan_sha256,
            _uint(resolver_monitor_plan.slot_count),
        )
        monitor_begun = driver.read("RESOLVER_MONITOR_BEGUN", 4)
        if (
            _digest(monitor_begun[0], "resolver monitor begun ordinary plan")
            != protection_plan.plan_sha256
            or _digest(monitor_begun[1], "resolver monitor begun session")
            != session_sha256
            or _digest(monitor_begun[2], "resolver monitor begun plan")
            != resolver_monitor_plan.plan_sha256
            or _canonical_uint(
                monitor_begun[3], "resolver monitor begun count", minimum=1
            )
            != resolver_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("resolver monitor begin differs")
        for ordinal, word in enumerate(resolver_monitor_plan.words):
            driver.write(
                "RESOLVER_MONITOR_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                resolver_monitor_plan.plan_sha256,
                _uint(ordinal),
                _uint(word.runtime_address),
                _uint(word.expected_value),
                word.pre_permissions,
            )
            accepted = driver.read("RESOLVER_MONITOR_SLOT_OK", 6)
            if (
                _digest(accepted[0], "resolver monitor slot ordinary plan")
                != protection_plan.plan_sha256
                or _digest(accepted[1], "resolver monitor slot session")
                != session_sha256
                or _digest(accepted[2], "resolver monitor slot plan")
                != resolver_monitor_plan.plan_sha256
                or _canonical_uint(accepted[3], "resolver monitor slot ordinal")
                != ordinal
                or _canonical_uint(
                    accepted[4], "resolver monitor slot address", minimum=1
                )
                != word.runtime_address
                or _canonical_uint(
                    accepted[5], "resolver monitor slot value", minimum=1
                )
                != word.expected_value
            ):
                raise LiveTraceTransportError(
                    "resolver monitor pre-revalidation differs"
                )
    if nonzero_monitor_plan is not None:
        driver.write(
            "NONZERO_MONITOR_BEGIN",
            protection_plan.plan_sha256,
            session_sha256,
            nonzero_monitor_plan.plan_sha256,
            _uint(nonzero_monitor_plan.slot_count),
        )
        monitor_begun = driver.read("NONZERO_MONITOR_BEGUN", 4)
        if (
            _digest(monitor_begun[0], "nonzero monitor begun ordinary plan")
            != protection_plan.plan_sha256
            or _digest(monitor_begun[1], "nonzero monitor begun session")
            != session_sha256
            or _digest(monitor_begun[2], "nonzero monitor begun plan")
            != nonzero_monitor_plan.plan_sha256
            or _canonical_uint(
                monitor_begun[3], "nonzero monitor begun count", minimum=1
            )
            != nonzero_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("nonzero monitor begin differs")
        for ordinal, word in enumerate(nonzero_monitor_plan.words):
            driver.write(
                "NONZERO_MONITOR_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                nonzero_monitor_plan.plan_sha256,
                _uint(ordinal),
                _uint(word.runtime_address),
                _uint(word.expected_value),
                word.pre_permissions,
            )
            accepted = driver.read("NONZERO_MONITOR_SLOT_OK", 6)
            if (
                _digest(accepted[0], "nonzero monitor slot ordinary plan")
                != protection_plan.plan_sha256
                or _digest(accepted[1], "nonzero monitor slot session")
                != session_sha256
                or _digest(accepted[2], "nonzero monitor slot plan")
                != nonzero_monitor_plan.plan_sha256
                or _canonical_uint(accepted[3], "nonzero monitor slot ordinal")
                != ordinal
                or _canonical_uint(
                    accepted[4], "nonzero monitor slot address", minimum=1
                )
                != word.runtime_address
                or _canonical_uint(
                    accepted[5], "nonzero monitor slot value", minimum=1
                )
                != word.expected_value
            ):
                raise LiveTraceTransportError(
                    "nonzero monitor pre-revalidation differs"
                )
    if glob_dat_monitor_plan is not None:
        driver.write(
            "GLOB_DAT_TERMINAL_MONITOR_BEGIN",
            protection_plan.plan_sha256,
            session_sha256,
            glob_dat_monitor_plan.plan_sha256,
            _uint(glob_dat_monitor_plan.slot_count),
        )
        monitor_begun = driver.read("GLOB_DAT_TERMINAL_MONITOR_BEGUN", 4)
        if (
            _digest(monitor_begun[0], "GLOB_DAT monitor begun ordinary plan")
            != protection_plan.plan_sha256
            or _digest(monitor_begun[1], "GLOB_DAT monitor begun session")
            != session_sha256
            or _digest(monitor_begun[2], "GLOB_DAT monitor begun plan")
            != glob_dat_monitor_plan.plan_sha256
            or _canonical_uint(
                monitor_begun[3], "GLOB_DAT monitor begun count", minimum=1
            )
            != glob_dat_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("GLOB_DAT monitor begin differs")
        for ordinal, word in enumerate(glob_dat_monitor_plan.words):
            driver.write(
                "GLOB_DAT_TERMINAL_MONITOR_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                glob_dat_monitor_plan.plan_sha256,
                _uint(ordinal),
                _uint(word.runtime_address),
                _uint(word.expected_value),
                _uint(word.mapping_start),
                _uint(word.mapping_end),
                word.pre_permissions,
            )
            accepted = driver.read("GLOB_DAT_TERMINAL_MONITOR_SLOT_OK", 8)
            if (
                _digest(accepted[0], "GLOB_DAT monitor slot ordinary plan")
                != protection_plan.plan_sha256
                or _digest(accepted[1], "GLOB_DAT monitor slot session")
                != session_sha256
                or _digest(accepted[2], "GLOB_DAT monitor slot plan")
                != glob_dat_monitor_plan.plan_sha256
                or _canonical_uint(
                    accepted[3], "GLOB_DAT monitor slot ordinal"
                )
                != ordinal
                or _canonical_uint(
                    accepted[4], "GLOB_DAT monitor slot address", minimum=1
                )
                != word.runtime_address
                or _canonical_uint(
                    accepted[5], "GLOB_DAT monitor slot value"
                )
                != word.expected_value
                or _canonical_uint(
                    accepted[6], "GLOB_DAT monitor slot map start", minimum=1
                )
                != word.mapping_start
                or _canonical_uint(
                    accepted[7], "GLOB_DAT monitor slot map end", minimum=1
                )
                != word.mapping_end
            ):
                raise LiveTraceTransportError(
                    "GLOB_DAT monitor pre-revalidation differs"
                )
    if startup_singleton_monitor_plan is not None:
        startup_monitor_words = (
            *startup_singleton_monitor_plan.words,
            *(
                ()
                if loader_relro_root_observation is None
                else loader_relro_root_observation.words
            ),
            *(
                ()
                if terminal_zero_root_observation is None
                else terminal_zero_root_observation.words
            ),
        )
        startup_monitor_word_count = len(startup_monitor_words)
        driver.write(
            "STARTUP_SINGLETON_MONITOR_BEGIN",
            protection_plan.plan_sha256,
            session_sha256,
            startup_singleton_monitor_plan.plan_sha256,
            _uint(startup_monitor_word_count),
        )
        monitor_begun = driver.read("STARTUP_SINGLETON_MONITOR_BEGUN", 4)
        if (
            _digest(monitor_begun[0], "startup monitor begun ordinary plan")
            != protection_plan.plan_sha256
            or _digest(monitor_begun[1], "startup monitor begun session")
            != session_sha256
            or _digest(monitor_begun[2], "startup monitor begun plan")
            != startup_singleton_monitor_plan.plan_sha256
            or _canonical_uint(
                monitor_begun[3], "startup monitor begun count", minimum=1
            ) != startup_monitor_word_count
        ):
            raise LiveTraceTransportError("startup singleton monitor begin differs")
        for ordinal, word in enumerate(startup_monitor_words):
            expected_value = (
                word.expected_value
                if hasattr(word, "expected_value")
                else word.runtime_value
            )
            mapping_start = (
                word.mapping_start
                if hasattr(word, "mapping_start")
                else word.map_start
            )
            mapping_end = (
                word.mapping_end
                if hasattr(word, "mapping_end")
                else word.map_end
            )
            driver.write(
                "STARTUP_SINGLETON_MONITOR_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                startup_singleton_monitor_plan.plan_sha256,
                _uint(ordinal),
                _uint(word.runtime_address),
                _uint(expected_value),
                _uint(mapping_start),
                _uint(mapping_end),
                (
                    word.pre_permissions
                    if hasattr(word, "pre_permissions")
                    else word.map_permissions
                ),
            )
            accepted = driver.read("STARTUP_SINGLETON_MONITOR_SLOT_OK", 8)
            if (
                _digest(accepted[0], "startup monitor slot ordinary plan")
                != protection_plan.plan_sha256
                or _digest(accepted[1], "startup monitor slot session")
                != session_sha256
                or _digest(accepted[2], "startup monitor slot plan")
                != startup_singleton_monitor_plan.plan_sha256
                or _canonical_uint(accepted[3], "startup monitor slot ordinal")
                != ordinal
                or _canonical_uint(
                    accepted[4], "startup monitor slot address", minimum=1
                ) != word.runtime_address
                or _canonical_uint(
                    accepted[5], "startup monitor slot value"
                ) != expected_value
                or _canonical_uint(
                    accepted[6], "startup monitor slot map start", minimum=1
                ) != mapping_start
                or _canonical_uint(
                    accepted[7], "startup monitor slot map end", minimum=1
                ) != mapping_end
            ):
                raise LiveTraceTransportError(
                    "startup singleton monitor pre-revalidation differs"
                )
    if lazy_jump_slot_monitor_plan is not None:
        driver.write(
            "LAZY_JUMP_SLOT_MONITOR_BEGIN",
            protection_plan.plan_sha256,
            session_sha256,
            lazy_jump_slot_monitor_plan.plan_sha256,
            _uint(lazy_jump_slot_monitor_plan.slot_count),
        )
        monitor_begun = driver.read(
            "LAZY_JUMP_SLOT_MONITOR_BEGUN", 4
        )
        if (
            _digest(
                monitor_begun[0],
                "lazy JUMP_SLOT monitor begun ordinary plan",
            )
            != protection_plan.plan_sha256
            or _digest(
                monitor_begun[1],
                "lazy JUMP_SLOT monitor begun session",
            )
            != session_sha256
            or _digest(
                monitor_begun[2],
                "lazy JUMP_SLOT monitor begun plan",
            )
            != lazy_jump_slot_monitor_plan.plan_sha256
            or _canonical_uint(
                monitor_begun[3],
                "lazy JUMP_SLOT monitor begun count",
                minimum=1,
            )
            != lazy_jump_slot_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError(
                "lazy JUMP_SLOT monitor begin differs"
            )
        for ordinal, word in enumerate(lazy_jump_slot_monitor_plan.words):
            driver.write(
                "LAZY_JUMP_SLOT_MONITOR_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                lazy_jump_slot_monitor_plan.plan_sha256,
                _uint(ordinal),
                _uint(word.runtime_address),
                _uint(word.expected_value),
                _uint(word.mapping_start),
                _uint(word.mapping_end),
                word.pre_permissions,
                _uint(word.protection_start),
                _uint(word.protection_end),
            )
            accepted = driver.read(
                "LAZY_JUMP_SLOT_MONITOR_SLOT_OK", 8
            )
            if (
                _digest(
                    accepted[0],
                    "lazy JUMP_SLOT monitor slot ordinary plan",
                )
                != protection_plan.plan_sha256
                or _digest(
                    accepted[1],
                    "lazy JUMP_SLOT monitor slot session",
                )
                != session_sha256
                or _digest(
                    accepted[2],
                    "lazy JUMP_SLOT monitor slot plan",
                )
                != lazy_jump_slot_monitor_plan.plan_sha256
                or _canonical_uint(
                    accepted[3],
                    "lazy JUMP_SLOT monitor slot ordinal",
                )
                != ordinal
                or _canonical_uint(
                    accepted[4],
                    "lazy JUMP_SLOT monitor slot address",
                    minimum=1,
                )
                != word.runtime_address
                or _canonical_uint(
                    accepted[5],
                    "lazy JUMP_SLOT monitor slot value",
                    minimum=1,
                )
                != word.expected_value
                or _canonical_uint(
                    accepted[6],
                    "lazy JUMP_SLOT monitor slot map start",
                    minimum=1,
                )
                != word.mapping_start
                or _canonical_uint(
                    accepted[7],
                    "lazy JUMP_SLOT monitor slot map end",
                    minimum=1,
                )
                != word.mapping_end
            ):
                raise LiveTraceTransportError(
                    "lazy JUMP_SLOT monitor pre-revalidation differs"
                )
    nonzero_monitored_slot_count = 0
    if nonzero_monitor_plan is not None:
        driver.write(
            "NONZERO_MONITOR_FINISH",
            protection_plan.plan_sha256,
            session_sha256,
            nonzero_monitor_plan.plan_sha256,
        )
        monitor_finished = driver.read("NONZERO_MONITOR_FINISHED", 4)
        nonzero_monitored_slot_count = _canonical_uint(
            monitor_finished[3], "nonzero monitor finished count", minimum=1
        )
        if (
            _digest(
                monitor_finished[0], "nonzero monitor finished ordinary plan"
            )
            != protection_plan.plan_sha256
            or _digest(monitor_finished[1], "nonzero monitor finished session")
            != session_sha256
            or _digest(monitor_finished[2], "nonzero monitor finished plan")
            != nonzero_monitor_plan.plan_sha256
            or nonzero_monitored_slot_count != nonzero_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("nonzero monitor finish differs")
    glob_dat_monitored_slot_count = 0
    if glob_dat_monitor_plan is not None:
        driver.write(
            "GLOB_DAT_TERMINAL_MONITOR_FINISH",
            protection_plan.plan_sha256,
            session_sha256,
            glob_dat_monitor_plan.plan_sha256,
        )
        monitor_finished = driver.read("GLOB_DAT_TERMINAL_MONITOR_FINISHED", 4)
        glob_dat_monitored_slot_count = _canonical_uint(
            monitor_finished[3], "GLOB_DAT monitor finished count", minimum=1
        )
        if (
            _digest(
                monitor_finished[0], "GLOB_DAT monitor finished ordinary plan"
            )
            != protection_plan.plan_sha256
            or _digest(monitor_finished[1], "GLOB_DAT monitor finished session")
            != session_sha256
            or _digest(monitor_finished[2], "GLOB_DAT monitor finished plan")
            != glob_dat_monitor_plan.plan_sha256
            or glob_dat_monitored_slot_count != glob_dat_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("GLOB_DAT monitor finish differs")
    startup_singleton_monitored_slot_count = 0
    if startup_singleton_monitor_plan is not None:
        driver.write(
            "STARTUP_SINGLETON_MONITOR_FINISH",
            protection_plan.plan_sha256,
            session_sha256,
            startup_singleton_monitor_plan.plan_sha256,
        )
        monitor_finished = driver.read("STARTUP_SINGLETON_MONITOR_FINISHED", 4)
        startup_singleton_monitored_slot_count = _canonical_uint(
            monitor_finished[3], "startup monitor finished count", minimum=1
        )
        if (
            _digest(monitor_finished[0], "startup monitor finished ordinary plan")
            != protection_plan.plan_sha256
            or _digest(monitor_finished[1], "startup monitor finished session")
            != session_sha256
            or _digest(monitor_finished[2], "startup monitor finished plan")
            != startup_singleton_monitor_plan.plan_sha256
            or startup_singleton_monitored_slot_count
            != startup_monitor_word_count
        ):
            raise LiveTraceTransportError("startup singleton monitor finish differs")
    observations: list[
        _ordinary_plt_immutability_module.ProtectedSpanObservation
    ] = []
    slot_ordinal = 0
    for ordinal, span in enumerate(protection_plan.spans):
        slots = tuple(sorted(
            slot
            for page in protection_plan.pages
            if span.start <= page.start and page.end <= span.end
            for slot in page.slots
        ))
        if not slots:
            raise LiveTraceTransportError(
                "ordinary PLT protection span has no exact slots"
            )
        for slot in slots:
            driver.write(
                "PLT_PROTECTION_SLOT",
                protection_plan.plan_sha256,
                session_sha256,
                _uint(ordinal),
                _uint(slot_ordinal),
                _uint(slot.runtime_address),
                _uint(slot.expected_value),
            )
            accepted = driver.read("PLT_PROTECTION_SLOT_OK", 5)
            if (
                _digest(accepted[0], "ordinary PLT slot plan")
                != protection_plan.plan_sha256
                or _digest(accepted[1], "ordinary PLT slot session")
                != session_sha256
                or _canonical_uint(accepted[2], "ordinary PLT slot ordinal")
                != slot_ordinal
                or _canonical_uint(
                    accepted[3], "ordinary PLT slot address", minimum=1
                )
                != slot.runtime_address
                or _canonical_uint(
                    accepted[4], "ordinary PLT slot value", minimum=1
                )
                != slot.expected_value
            ):
                raise LiveTraceTransportError(
                    "ordinary PLT slot pre-revalidation differs"
                )
            slot_ordinal += 1
        driver.write(
            "PLT_PROTECTION_SPAN",
            protection_plan.plan_sha256,
            session_sha256,
            _uint(ordinal),
            _uint(span.start),
            _uint(span.end),
            _uint(span.mapping_start),
            _uint(span.mapping_end),
            _uint(len(slots)),
            resume=True,
        )
        protected = driver.read("PLT_PROTECTION_SPAN_OK", 7)
        if (
            _digest(protected[0], "ordinary PLT protected plan")
            != protection_plan.plan_sha256
            or _digest(protected[1], "ordinary PLT protected session")
            != session_sha256
            or _canonical_uint(protected[2], "ordinary PLT span ordinal")
            != ordinal
            or _canonical_uint(protected[3], "ordinary PLT syscall return")
            != 0
            or _canonical_uint(
                protected[6], "ordinary PLT protected slot count", minimum=1
            )
            != len(slots)
        ):
            raise LiveTraceTransportError(
                "ordinary PLT protected span response differs"
            )
        observations.append(
            _ordinary_plt_immutability_module.ProtectedSpanObservation(
                ordinal=ordinal,
                start=span.start,
                end=span.end,
                original_mapping_start=span.mapping_start,
                original_mapping_end=span.mapping_end,
                post_mapping_start=_canonical_uint(
                    protected[4], "ordinary PLT post-map start", minimum=1
                ),
                post_mapping_end=_canonical_uint(
                    protected[5], "ordinary PLT post-map end", minimum=1
                ),
                slot_addresses=tuple(slot.runtime_address for slot in slots),
                slot_values=tuple(slot.expected_value for slot in slots),
                syscall_return=0,
                before_permissions="rw-p",
                after_permissions="r--p",
            )
        )
    lazy_jump_slot_monitored_slot_count = 0
    if lazy_jump_slot_monitor_plan is not None:
        driver.write(
            "LAZY_JUMP_SLOT_MONITOR_FINISH",
            protection_plan.plan_sha256,
            session_sha256,
            lazy_jump_slot_monitor_plan.plan_sha256,
        )
        monitor_finished = driver.read(
            "LAZY_JUMP_SLOT_MONITOR_FINISHED", 4
        )
        lazy_jump_slot_monitored_slot_count = _canonical_uint(
            monitor_finished[3],
            "lazy JUMP_SLOT monitor finished count",
            minimum=1,
        )
        if (
            _digest(
                monitor_finished[0],
                "lazy JUMP_SLOT monitor finished ordinary plan",
            )
            != protection_plan.plan_sha256
            or _digest(
                monitor_finished[1],
                "lazy JUMP_SLOT monitor finished session",
            )
            != session_sha256
            or _digest(
                monitor_finished[2],
                "lazy JUMP_SLOT monitor finished plan",
            )
            != lazy_jump_slot_monitor_plan.plan_sha256
            or lazy_jump_slot_monitored_slot_count
            != lazy_jump_slot_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError(
                "lazy JUMP_SLOT monitor finish differs"
            )
    monitored_slot_count = 0
    if resolver_monitor_plan is not None:
        driver.write(
            "RESOLVER_MONITOR_FINISH",
            protection_plan.plan_sha256,
            session_sha256,
            resolver_monitor_plan.plan_sha256,
        )
        monitor_finished = driver.read("RESOLVER_MONITOR_FINISHED", 4)
        monitored_slot_count = _canonical_uint(
            monitor_finished[3], "resolver monitor finished count", minimum=1
        )
        if (
            _digest(
                monitor_finished[0], "resolver monitor finished ordinary plan"
            )
            != protection_plan.plan_sha256
            or _digest(monitor_finished[1], "resolver monitor finished session")
            != session_sha256
            or _digest(monitor_finished[2], "resolver monitor finished plan")
            != resolver_monitor_plan.plan_sha256
            or monitored_slot_count != resolver_monitor_plan.slot_count
        ):
            raise LiveTraceTransportError("resolver monitor finish differs")
    kill_program_sha256 = bridge.kill_all_program.digest()
    driver.write(
        "PLT_PROTECTION_FINISH",
        protection_plan.plan_sha256,
        session_sha256,
        "1",
        kill_program_sha256,
        resume=True,
    )
    if nonzero_monitor_plan is not None:
        post_filtered = driver.read("NONZERO_MONITOR_POST_FILTERED", 4)
        if (
            _digest(
                post_filtered[0], "nonzero monitor post-filter ordinary plan"
            )
            != protection_plan.plan_sha256
            or _digest(
                post_filtered[1], "nonzero monitor post-filter session"
            )
            != session_sha256
            or _digest(post_filtered[2], "nonzero monitor post-filter plan")
            != nonzero_monitor_plan.plan_sha256
            or _canonical_uint(
                post_filtered[3], "nonzero monitor post-filter count", minimum=1
            )
            != nonzero_monitored_slot_count
        ):
            raise LiveTraceTransportError(
                "nonzero monitor post-filter revalidation differs"
            )
    if glob_dat_monitor_plan is not None:
        post_filtered = driver.read(
            "GLOB_DAT_TERMINAL_MONITOR_POST_FILTERED", 4
        )
        if (
            _digest(
                post_filtered[0], "GLOB_DAT monitor post-filter ordinary plan"
            )
            != protection_plan.plan_sha256
            or _digest(post_filtered[1], "GLOB_DAT monitor post-filter session")
            != session_sha256
            or _digest(post_filtered[2], "GLOB_DAT monitor post-filter plan")
            != glob_dat_monitor_plan.plan_sha256
            or _canonical_uint(
                post_filtered[3], "GLOB_DAT monitor post-filter count", minimum=1
            )
            != glob_dat_monitored_slot_count
        ):
            raise LiveTraceTransportError(
                "GLOB_DAT monitor post-filter revalidation differs"
            )
    if lazy_jump_slot_monitor_plan is not None:
        post_filtered = driver.read(
            "LAZY_JUMP_SLOT_MONITOR_POST_FILTERED", 4
        )
        if (
            _digest(
                post_filtered[0],
                "lazy JUMP_SLOT monitor post-filter ordinary plan",
            )
            != protection_plan.plan_sha256
            or _digest(
                post_filtered[1],
                "lazy JUMP_SLOT monitor post-filter session",
            )
            != session_sha256
            or _digest(
                post_filtered[2],
                "lazy JUMP_SLOT monitor post-filter plan",
            )
            != lazy_jump_slot_monitor_plan.plan_sha256
            or _canonical_uint(
                post_filtered[3],
                "lazy JUMP_SLOT monitor post-filter count",
                minimum=1,
            )
            != lazy_jump_slot_monitored_slot_count
        ):
            raise LiveTraceTransportError(
                "lazy JUMP_SLOT monitor post-filter revalidation differs"
            )
    if startup_singleton_monitor_plan is not None:
        post_filtered = driver.read(
            "STARTUP_SINGLETON_MONITOR_POST_FILTERED", 4
        )
        if (
            _digest(post_filtered[0], "startup monitor post-filter ordinary plan")
            != protection_plan.plan_sha256
            or _digest(post_filtered[1], "startup monitor post-filter session")
            != session_sha256
            or _digest(post_filtered[2], "startup monitor post-filter plan")
            != startup_singleton_monitor_plan.plan_sha256
            or _canonical_uint(
                post_filtered[3], "startup monitor post-filter count", minimum=1
            ) != startup_singleton_monitored_slot_count
        ):
            raise LiveTraceTransportError(
                "startup singleton monitor post-filter revalidation differs"
            )
    finished = driver.read("PLT_PROTECTION_FINISHED", 11)
    if (
        _digest(finished[0], "ordinary PLT finished plan")
        != protection_plan.plan_sha256
        or _digest(finished[1], "ordinary PLT finished session")
        != session_sha256
        or _canonical_uint(finished[2], "ordinary PLT final tid", minimum=1)
        != root_anchor.tid
        or _canonical_uint(finished[3], "ordinary PLT final rip", minimum=1)
        != root_anchor.rip
        or _canonical_uint(finished[4], "ordinary PLT final rsp", minimum=1)
        != root_anchor.rsp
        or _canonical_uint(finished[5], "ordinary PLT final ssp", minimum=1)
        != root_anchor.ssp
        or _canonical_uint(
            finished[6], "ordinary PLT filter count before", minimum=1
        )
        != filter_count_before
        or _canonical_uint(
            finished[7], "ordinary PLT filter count after", minimum=1
        )
        != filter_count_before + 1
        or _canonical_uint(
            finished[8], "ordinary PLT final slot count", minimum=1
        )
        != protection_plan.slot_count
        or _canonical_uint(
            finished[9], "ordinary PLT final span count", minimum=1
        )
        != protection_plan.mprotect_call_count
        or _digest(finished[10], "ordinary PLT kill program")
        != kill_program_sha256
    ):
        raise LiveTraceTransportError("ordinary PLT protection finish differs")
    loader_relro_post_filter_proof = None
    if loader_relro_root_observation is not None:
        loader_relro_combined_word_count = (
            _loader_relro_hook_module.EXPECTED_SLOT_COUNT + 1
        )
        expected_combined_word_count = loader_relro_combined_word_count
        if terminal_zero_root_observation is not None:
            expected_combined_word_count += (
                _terminal_zero_callback_module.EXPECTED_SLOT_COUNT
            )
        if (
            startup_singleton_monitored_slot_count
            != expected_combined_word_count
            or loader_relro_root_observation.canonical_bytes()
            != loader_relro_root_state
        ):
            raise LiveTraceTransportError(
                "loader RELRO monitor lost exact root lineage"
            )
        loader_relro_post_filter_proof = (
            _loader_relro_hook_module
            ._mint_loader_relro_hook_post_filter_proof(
                loader_relro_root_observation,
                session_sha256=session_sha256,
                combined_monitor_word_count=loader_relro_combined_word_count,
            )
        )
        loader_relro_post_filter_proof.canonical_bytes()
    terminal_zero_post_filter_proof = None
    if terminal_zero_root_observation is not None:
        if (
            startup_singleton_monitored_slot_count
            != (
                _loader_relro_hook_module.EXPECTED_SLOT_COUNT
                + _terminal_zero_callback_module.EXPECTED_SLOT_COUNT
                + 1
            )
            or terminal_zero_root_observation.canonical_bytes()
            != terminal_zero_root_state
        ):
            raise LiveTraceTransportError(
                "terminal-zero monitor lost exact root lineage"
            )
        terminal_zero_post_filter_proof = (
            _terminal_zero_callback_module
            ._mint_relocation_absent_terminal_zero_post_filter_proof(
                terminal_zero_root_observation,
                session_sha256=session_sha256,
                combined_monitor_word_count=(
                    startup_singleton_monitored_slot_count
                ),
            )
        )
        terminal_zero_post_filter_proof.canonical_bytes()
    result = _ordinary_plt_immutability_module.bind_ordinary_plt_slot_immutability(
        protection_plan,
        runtime_binding,
        session_sha256=session_sha256,
        observations=tuple(observations),
        root_tid=root_anchor.tid,
        root_rip=root_anchor.rip,
        root_rsp=root_anchor.rsp,
        root_ssp=root_anchor.ssp,
        seccomp_filter_count_before=filter_count_before,
        seccomp_filter_count_after=filter_count_before + 1,
    )
    ordinary_result_state = result.canonical_bytes()
    resolver_result = (
        None
        if resolver_monitor_plan is None
        else _resolver_terminal_immutability_module._bind_from_validated_sources(
            resolver_monitor_plan,
            result,
            monitored_slot_count=monitored_slot_count,
            plan_state=resolver_state,
            ordinary_state=ordinary_result_state,
        )
    )
    pre_observations = None
    post_observations = None
    if nonzero_monitor_plan is not None:
        observation = (
            _nonzero_terminal_immutability_module
            .NonzeroAddendTerminalObservation
        )
        pre_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "pre",
            )
            for ordinal, word in enumerate(nonzero_monitor_plan.words)
        )
        post_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "post_kill_all",
            )
            for ordinal, word in enumerate(nonzero_monitor_plan.words)
        )
        for row in (*pre_observations, *post_observations):
            row.canonical_payload()
    glob_dat_pre_observations = None
    glob_dat_post_observations = None
    if glob_dat_monitor_plan is not None:
        observation = _glob_dat_terminal_module.GlobDatTerminalObservation
        glob_dat_pre_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "pre",
            )
            for ordinal, word in enumerate(glob_dat_monitor_plan.words)
        )
        glob_dat_post_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "post_kill_all",
            )
            for ordinal, word in enumerate(glob_dat_monitor_plan.words)
        )
        for row in (*glob_dat_pre_observations, *glob_dat_post_observations):
            row.canonical_payload()
    startup_singleton_pre_observations = None
    startup_singleton_post_observations = None
    if startup_singleton_monitor_plan is not None:
        observation = _startup_singleton_module.StartupSingletonObservation
        startup_singleton_pre_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "pre",
            )
            for ordinal, word in enumerate(startup_singleton_monitor_plan.words)
        )
        startup_singleton_post_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "post_kill_all",
            )
            for ordinal, word in enumerate(startup_singleton_monitor_plan.words)
        )
        for row in (
            *startup_singleton_pre_observations,
            *startup_singleton_post_observations,
        ):
            row.canonical_payload()
    lazy_jump_slot_pre_observations = None
    lazy_jump_slot_post_observations = None
    if lazy_jump_slot_monitor_plan is not None:
        observation = (
            _lazy_jump_slot_terminal_module
            .LazyJumpSlotTerminalObservation
        )
        span_maps = {
            (row.start, row.end): (
                row.post_mapping_start,
                row.post_mapping_end,
            )
            for row in observations
        }
        lazy_jump_slot_pre_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.target,
                word.mapping_start,
                word.mapping_end,
                word.pre_permissions,
                session_sha256,
                "pre",
            )
            for ordinal, word in enumerate(
                lazy_jump_slot_monitor_plan.words
            )
        )
        lazy_jump_slot_post_observations = tuple(
            observation(
                ordinal,
                word.runtime_address,
                word.expected_value,
                word.target,
                span_maps[
                    (word.protection_start, word.protection_end)
                ][0],
                span_maps[
                    (word.protection_start, word.protection_end)
                ][1],
                "r--p",
                session_sha256,
                "post_kill_all",
            )
            for ordinal, word in enumerate(
                lazy_jump_slot_monitor_plan.words
            )
        )
        for row in (
            *lazy_jump_slot_pre_observations,
            *lazy_jump_slot_post_observations,
        ):
            row.canonical_payload()
    return (
        result,
        resolver_result,
        pre_observations,
        post_observations,
        glob_dat_pre_observations,
        glob_dat_post_observations,
        startup_singleton_pre_observations,
        startup_singleton_post_observations,
        lazy_jump_slot_pre_observations,
        lazy_jump_slot_post_observations,
        loader_relro_post_filter_proof,
        terminal_zero_post_filter_proof,
    )


def _validate_configuration(
    plan: LiveParentPlan,
    transport: LiveTraceLineTransport,
    nonce: str,
    timeout_seconds: float,
    extended_diagnostic_timeout: bool,
    clock: Callable[[], float],
    decoder_policy: object | None,
    decoder: Callable[[tuple[bytes, ...], RuntimeObjectSeal, float], object] | None,
    runtime_relocation_binder: (
        Callable[
            [
                tuple[bytes, ...],
                RuntimeObjectSeal,
                Callable[[int, int], bytes],
                float,
            ],
            object,
        ]
        | None
    ),
    runtime_resolver_candidate_source: object | None,
    startup_syscall_policy_builder: (
        Callable[[object, object, float], object] | None
    ),
    collector_max_steps: int | None,
    zero_syscall_session_inputs: (
        ZeroSyscallSessionInputs | CurrentRunZeroSyscallSessionInputs | None
    ),
    typed_collector: bool,
    dynamic_plt_live: bool,
    dynamic_plt_interposition: bool,
    ordinary_plt_slot_protection: bool,
    resolver_terminal_selector: object | None,
    nonzero_addend_terminal_selector: object | None,
    glob_dat_terminal_selector: object | None,
    startup_singleton_selector: object | None,
    lazy_jump_slot_selector: object | None,
    pre_relocation_boundary_plan: object | None,
    resolver_causality_trace: bool,
    asan_writer_monitor_plan: object | None,
    asan_writer_monitor_plan_state: bytes | None,
    confinement_application_plan: object | None,
    loader_relro_hook_monitor: bool,
    terminal_zero_callback_monitor: bool,
) -> tuple[float, float, int]:
    if not isinstance(plan, LiveParentPlan):
        raise ValueError("plan must be a LiveParentPlan")
    if not isinstance(nonce, str) or _NONCE_RE.fullmatch(nonce) is None:
        raise ValueError("nonce must be exactly 32 lowercase hex characters")
    if type(extended_diagnostic_timeout) is not bool:
        raise ValueError("extended diagnostic timeout must be exactly bool")
    if type(typed_collector) is not bool:
        raise ValueError("typed collector enablement must be exactly bool")
    if type(dynamic_plt_live) is not bool:
        raise ValueError("dynamic PLT live enablement must be exactly bool")
    if type(dynamic_plt_interposition) is not bool:
        raise ValueError(
            "dynamic PLT interposition enablement must be exactly bool"
        )
    if type(ordinary_plt_slot_protection) is not bool:
        raise ValueError(
            "ordinary PLT slot protection enablement must be exactly bool"
        )
    if type(resolver_causality_trace) is not bool:
        raise ValueError("resolver causality trace selector must be exactly bool")
    if asan_writer_monitor_plan is not None:
        if (
            type(asan_writer_monitor_plan)
            is not _asan_writer_plan_module.AsanInterceptorWriterMonitorPlan
        ):
            raise ValueError("ASAN writer monitor plan has the wrong exact type")
        _asan_writer_plan_module._validate_asan_interceptor_writer_monitor_plan_state(
            asan_writer_monitor_plan,
            asan_writer_monitor_plan_state,
        )
        if (
            not resolver_causality_trace
            or terminal_zero_callback_monitor is not True
            or asan_writer_monitor_plan.application_sha256
            != plan.elf_sha256
        ):
            raise ValueError(
                "ASAN writer monitoring requires the exact held application, "
                "resolver causality, and terminal-zero monitoring"
            )
    elif asan_writer_monitor_plan_state is not None:
        raise ValueError("ASAN writer monitor retained state lacks its plan")
    if type(loader_relro_hook_monitor) is not bool:
        raise ValueError("loader RELRO hook monitor must be exactly bool")
    if type(terminal_zero_callback_monitor) is not bool:
        raise ValueError("terminal-zero callback monitor must be exactly bool")
    maximum_timeout = _maximum_transport_timeout_seconds(
        extended_diagnostic_timeout=extended_diagnostic_timeout,
        asan_writer_monitoring=asan_writer_monitor_plan is not None,
    )
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or not 0 < float(timeout_seconds) <= maximum_timeout
    ):
        raise ValueError(
            f"timeout must be finite and in (0, {maximum_timeout:g}] seconds"
        )
    if not callable(getattr(transport, "read_line", None)) or not callable(
        getattr(transport, "write", None)
    ):
        raise ValueError("transport must expose read_line and write")
    if not callable(clock):
        raise ValueError("clock must be callable")
    if plan.max_steps > _MAX_TRACE_STEPS:
        raise ValueError("plan step budget exceeds Phase-1D2 hard capacity")
    ordered_policy = plan.ordered_startup_policy
    if ordered_policy is not None:
        object_policy = plan.live_object_policy
        try:
            if (
                type(ordered_policy) is not OrderedStartupPolicy
                or type(object_policy) is not LiveObjectPolicy
            ):
                raise ValueError("ordered startup lacks exact policy types")
            ordered_policy.canonical_bytes()
            object_policy.canonical_bytes()
            if (
                ordered_policy.live_object_policy_sha256
                != object_policy.policy_sha256
                or ordered_policy.environment_sha256
                != object_policy.loader_policy.environment_sha256
                or ordered_policy.loader_policy_sha256
                != object_policy.loader_policy.digest()
                or ordered_policy.closure_sha256
                != object_policy.expected_closure_sha256
            ):
                raise ValueError("ordered startup belongs to another profile")
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                "ordered-startup loader-profile binding is stale"
            ) from exc
    started = clock()
    system_started = time.monotonic()
    if (
        isinstance(started, bool)
        or not isinstance(started, (int, float))
        or not math.isfinite(float(started))
    ):
        raise ValueError("clock must return one finite number")
    deadline = float(started) + float(timeout_seconds)
    system_deadline = system_started + float(timeout_seconds)
    if not math.isfinite(deadline) or not math.isfinite(system_deadline):
        raise ValueError("timeout produced a non-finite deadline")
    if (decoder_policy is None) != (decoder is None):
        raise ValueError("decoder policy and decoder callback must be paired")
    if decoder_policy is not None:
        if type(decoder_policy) is not _live_decoder_module.LiveDecoderPolicy:
            raise ValueError("decoder policy has the wrong exact type")
        policy_bytes = decoder_policy.canonical_bytes(system_deadline)
        if hashlib.sha256(policy_bytes).hexdigest() != decoder_policy.policy_sha256:
            raise ValueError("decoder policy digest is stale")
        object_policy = plan.live_object_policy
        if (
            object_policy is None
            or plan.ordered_startup_policy is None
            or decoder_policy.object_policy_sha256
            != object_policy.policy_sha256
            or decoder_policy.object_manifest_sha256
            != object_policy.expected_closure_sha256
        ):
            raise ValueError("decoder policy requires ordered startup")
        if not callable(decoder):
            raise ValueError("decoder callback must be callable")
    if runtime_relocation_binder is not None:
        object_policy = plan.live_object_policy
        if (
            not callable(runtime_relocation_binder)
            or decoder_policy is None
            or object_policy is None
            or object_policy.loader_policy.bind_now is not True
        ):
            raise ValueError(
                "runtime relocation binding requires the eager decoder lane"
            )
    if runtime_resolver_candidate_source is not None:
        object_policy = plan.live_object_policy
        if (
            type(runtime_resolver_candidate_source)
            is not _runtime_resolver_candidates_module.EagerPltCandidateInventory
            or runtime_relocation_binder is None
            or getattr(runtime_resolver_candidate_source, "_eager_policy", None)
            is not object_policy
        ):
            raise ValueError(
                "runtime resolver candidates require one exact eager G6F source"
            )
    if dynamic_plt_live and (
        runtime_resolver_candidate_source is None
        or decoder_policy is None
        or decoder_policy.complete_decoder_graph is not False
        or startup_syscall_policy_builder is not None
        or zero_syscall_session_inputs is not None
        or typed_collector
    ):
        raise ValueError(
            "dynamic PLT live tracing requires isolated root resolver candidates"
        )
    if dynamic_plt_interposition and not dynamic_plt_live:
        raise ValueError(
            "dynamic PLT interposition requires the isolated live bridge"
        )
    if ordinary_plt_slot_protection and (
        not dynamic_plt_interposition
        or type(confinement_application_plan)
        is not _confined_application_module.ConfinementApplicationPlan
    ):
        raise ValueError(
            "ordinary PLT slot protection requires interposition and one "
            "exact confined application plan"
        )
    if resolver_terminal_selector is not None and (
        type(resolver_terminal_selector)
        is not _resolver_terminal_module.ResolverTerminalSelectorPolicy
        or not ordinary_plt_slot_protection
    ):
        raise ValueError(
            "resolver terminal selector requires exact ordinary PLT protection"
        )
    if resolver_terminal_selector is not None:
        resolver_terminal_selector.canonical_bytes()
    if nonzero_addend_terminal_selector is not None and (
        type(nonzero_addend_terminal_selector)
        is not _nonzero_terminal_module.NonzeroAddendTerminalSelectorPolicy
        or not ordinary_plt_slot_protection
        or resolver_terminal_selector is None
        or pre_relocation_boundary_plan is None
        or not resolver_causality_trace
    ):
        raise ValueError(
            "nonzero-addend terminal selector requires exact resolver, "
            "pre-relocation, causality, and ordinary terminal monitoring"
        )
    if nonzero_addend_terminal_selector is not None:
        nonzero_addend_terminal_selector.canonical_bytes()
    if glob_dat_terminal_selector is not None and (
        type(glob_dat_terminal_selector)
        is not _glob_dat_terminal_module.GlobDatTerminalSelectorPolicy
        or not ordinary_plt_slot_protection
        or resolver_terminal_selector is None
        or pre_relocation_boundary_plan is None
        or not resolver_causality_trace
        or nonzero_addend_terminal_selector is not None
    ):
        raise ValueError(
            "GLOB_DAT terminal selector requires isolated exact resolver, "
            "pre-relocation, causality, and ordinary terminal monitoring"
        )
    if glob_dat_terminal_selector is not None:
        glob_dat_terminal_selector.canonical_bytes()
    if startup_singleton_selector is not None and (
        type(startup_singleton_selector)
        is not _startup_singleton_module.StartupSingletonSelectorPolicy
        or not ordinary_plt_slot_protection
        or resolver_terminal_selector is None
        or pre_relocation_boundary_plan is None
        or not resolver_causality_trace
        or nonzero_addend_terminal_selector is not None
        or glob_dat_terminal_selector is not None
    ):
        raise ValueError(
            "startup singleton selector requires isolated exact resolver, "
            "pre-relocation, causality, and ordinary terminal monitoring"
        )
    if startup_singleton_selector is not None:
        startup_singleton_selector.canonical_bytes()
    if lazy_jump_slot_selector is not None and (
        type(lazy_jump_slot_selector)
        is not _lazy_jump_slot_module.LazyJumpSlotSelectorPolicy
        or startup_singleton_selector is None
        or not ordinary_plt_slot_protection
        or resolver_terminal_selector is None
        or pre_relocation_boundary_plan is None
        or not resolver_causality_trace
        or nonzero_addend_terminal_selector is not None
        or glob_dat_terminal_selector is not None
    ):
        raise ValueError(
            "lazy JUMP_SLOT selector requires startup plus isolated exact "
            "resolver, pre-relocation, causality, and ordinary monitoring"
        )
    if lazy_jump_slot_selector is not None:
        lazy_jump_slot_selector.canonical_bytes()
    if terminal_zero_callback_monitor and (
        not loader_relro_hook_monitor
        or lazy_jump_slot_selector is None
        or startup_singleton_selector is None
        or not ordinary_plt_slot_protection
    ):
        raise ValueError(
            "terminal-zero callback monitoring requires loader RELRO, "
            "startup, lazy, and ordinary protection monitoring"
        )
    if pre_relocation_boundary_plan is not None:
        if (
            type(pre_relocation_boundary_plan)
            is not _pre_relocation_boundary_module.MissingRipPreRelocationBoundaryPlan
            or resolver_terminal_selector is None
        ):
            raise ValueError(
                "pre-relocation boundary requires its exact plan and selector"
            )
        pre_relocation_boundary_plan.canonical_bytes()
    if resolver_causality_trace and pre_relocation_boundary_plan is None:
        raise ValueError(
            "resolver causality trace requires its pre-relocation boundary"
        )
    if confinement_application_plan is not None:
        if (
            type(confinement_application_plan)
            is not _confined_application_module.ConfinementApplicationPlan
            or confinement_application_plan._live_parent_plan is not plan
        ):
            raise ValueError("confined application plan crossed live-plan lineage")
        confinement_application_plan.canonical_bytes()
        if not ordinary_plt_slot_protection:
            raise ValueError(
                "confined application plan requires ordinary PLT protection"
            )
    if startup_syscall_policy_builder is not None and (
        not callable(startup_syscall_policy_builder)
        or decoder_policy is None
        or decoder_policy.complete_decoder_graph is not True
    ):
        raise ValueError(
            "startup syscall policy requires one complete decoder graph"
        )
    if zero_syscall_session_inputs is not None:
        if type(zero_syscall_session_inputs) not in {
            ZeroSyscallSessionInputs,
            CurrentRunZeroSyscallSessionInputs,
        }:
            raise ValueError("zero-session inputs have the wrong exact type")
        zero_syscall_session_inputs.attest_trace_all_launcher(
            plan.launcher_sha256
        )
        if (
            decoder_policy is None
            or decoder_policy.complete_decoder_graph is not True
            or startup_syscall_policy_builder is not None
            or plan.ordered_startup_policy is None
        ):
            raise ValueError(
                "zero-session binding requires the syscall-free complete "
                "graph lane"
            )
    if typed_collector and (
        type(zero_syscall_session_inputs)
        is not CurrentRunZeroSyscallSessionInputs
        or decoder_policy is None
        or decoder_policy.complete_decoder_graph is not True
        or startup_syscall_policy_builder is not None
    ):
        raise ValueError(
            "typed collector requires the current-run syscall-free complete "
            "graph lane"
        )
    complete_graph = (
        decoder_policy is not None
        and decoder_policy.complete_decoder_graph is True
    )
    collector_step_cap = (
        _MAX_TYPED_TRACE_STEPS if typed_collector else _MAX_TRACE_STEPS
    )
    if collector_max_steps is None:
        effective_collector_max_steps = collector_step_cap
    elif (
        not complete_graph
        or type(collector_max_steps) is not int
        or not 1 <= collector_max_steps <= collector_step_cap
    ):
        raise ValueError(
            "collector step limit requires one complete graph and hard-bounded int"
        )
    else:
        effective_collector_max_steps = collector_max_steps
    return deadline, system_deadline, effective_collector_max_steps


def run_live_trace_transport(
    plan: LiveParentPlan,
    transport: LiveTraceLineTransport,
    *,
    nonce: str,
    timeout_seconds: float = 15.0,
    extended_diagnostic_timeout: bool = False,
    clock: Callable[[], float] = time.monotonic,
    decoder_policy: object | None = None,
    decoder: Callable[
        [tuple[bytes, ...], RuntimeObjectSeal, float], object
    ] | None = None,
    runtime_relocation_binder: (
        Callable[
            [
                tuple[bytes, ...],
                RuntimeObjectSeal,
                Callable[[int, int], bytes],
                float,
            ],
            object,
        ]
        | None
    ) = None,
    decoder_object_bytes_consumer: (
        Callable[[RuntimeObjectSeal, tuple[bytes, ...]], None] | None
    ) = None,
    decoder_root_memory_consumer: (
        Callable[
            [
                RuntimeObjectSeal,
                tuple[bytes, ...],
                Callable[[int, int], bytes],
            ],
            object | None,
        ]
        | None
    ) = None,
    loader_relro_hook_monitor: bool = False,
    terminal_zero_callback_monitor: bool = False,
    runtime_resolver_candidate_source: object | None = None,
    startup_syscall_policy_builder: (
        Callable[[object, object, float], object] | None
    ) = None,
    collector_max_steps: int | None = None,
    zero_syscall_session_inputs: (
        ZeroSyscallSessionInputs | CurrentRunZeroSyscallSessionInputs | None
    ) = None,
    typed_collector: bool = False,
    dynamic_plt_live: bool = False,
    dynamic_plt_interposition: bool = False,
    ordinary_plt_slot_protection: bool = False,
    resolver_terminal_selector: object | None = None,
    nonzero_addend_terminal_selector: object | None = None,
    glob_dat_terminal_selector: object | None = None,
    startup_singleton_selector: object | None = None,
    lazy_jump_slot_selector: object | None = None,
    pre_relocation_boundary_plan: object | None = None,
    resolver_causality_trace: bool = False,
    asan_writer_monitor_plan: object | None = None,
    asan_writer_monitor_plan_state: bytes | None = None,
    asan_write_request_resolver: (
        Callable[[int, int, int, float], tuple[int, int, str]] | None
    ) = None,
    asan_write_block_decoder: (
        Callable[
            [
                _asan_write_protocol_module.WriteBlockRequest,
                float,
            ],
            object,
        ]
        | None
    ) = None,
    asan_write_transcript_consumer: (
        Callable[
            [_asan_write_protocol_module.WriteTraceTranscriptEvidence],
            None,
        ]
        | None
    ) = None,
    confinement_application_plan: object | None = None,
) -> (
    LiveTraceTransportResult
    | TypedCollectorHostBridgeResult
    | OrdinaryPltProtectionTransportResult
):
    """Drive one non-authoritative held trace through the Phase-1C API."""
    deadline, decoder_deadline, effective_collector_max_steps = _validate_configuration(
        plan,
        transport,
        nonce,
        timeout_seconds,
        extended_diagnostic_timeout,
        clock,
        decoder_policy,
        decoder,
        runtime_relocation_binder,
        runtime_resolver_candidate_source,
        startup_syscall_policy_builder,
        collector_max_steps,
        zero_syscall_session_inputs,
        typed_collector,
        dynamic_plt_live,
        dynamic_plt_interposition,
        ordinary_plt_slot_protection,
        resolver_terminal_selector,
        nonzero_addend_terminal_selector,
        glob_dat_terminal_selector,
        startup_singleton_selector,
        lazy_jump_slot_selector,
        pre_relocation_boundary_plan,
        resolver_causality_trace,
        asan_writer_monitor_plan,
        asan_writer_monitor_plan_state,
        confinement_application_plan,
        loader_relro_hook_monitor,
        terminal_zero_callback_monitor,
    )
    if decoder_object_bytes_consumer is not None and (
        not callable(decoder_object_bytes_consumer) or decoder is None
    ):
        raise ValueError(
            "decoder object byte consumer requires one decoder callback"
        )
    if decoder_root_memory_consumer is not None and (
        not callable(decoder_root_memory_consumer) or decoder is None
    ):
        raise ValueError(
            "decoder root memory consumer requires one decoder callback"
        )
    if type(loader_relro_hook_monitor) is not bool:
        raise ValueError("loader RELRO hook monitor enablement must be bool")
    write_resolver_enabled = callable(asan_write_request_resolver)
    write_decoder_enabled = callable(asan_write_block_decoder)
    if (
        write_resolver_enabled is not write_decoder_enabled
        or (
            write_resolver_enabled
            and asan_writer_monitor_plan is None
        )
    ):
        raise ValueError(
            "ASan write dispatch requires its monitor and paired callbacks"
        )
    if asan_write_transcript_consumer is not None and (
        not callable(asan_write_transcript_consumer)
        or not write_resolver_enabled
    ):
        raise ValueError(
            "ASan write transcript consumer requires live write dispatch"
        )
    if loader_relro_hook_monitor and (
        decoder_root_memory_consumer is None
        or decoder is None
        or not ordinary_plt_slot_protection
        or startup_singleton_selector is None
        or lazy_jump_slot_selector is None
    ):
        raise ValueError(
            "loader RELRO hook monitoring requires root consumer, decoder, "
            "ordinary protection, startup, and lazy selectors"
        )
    asan_extension_version = _asan_extension_version(
        asan_writer_monitor_plan,
        write_resolver_enabled,
    )
    driver = _Driver(
        transport,
        nonce=nonce,
        plan_sha256=plan.plan_sha256,
        version=(
            asan_extension_version
            if asan_extension_version is not None
            else _TERMINAL_ZERO_CALLBACK_MONITOR_VERSION
            if terminal_zero_callback_monitor
            else _LOADER_RELRO_HOOK_MONITOR_VERSION
            if loader_relro_hook_monitor
            else _LAZY_JUMP_SLOT_MONITOR_VERSION
            if lazy_jump_slot_selector is not None
            else _STARTUP_SINGLETON_SLOT_MONITOR_VERSION
            if startup_singleton_selector is not None
            else _GLOB_DAT_TERMINAL_SLOT_MONITOR_VERSION
            if glob_dat_terminal_selector is not None
            else _NONZERO_ADDEND_SLOT_MONITOR_VERSION
            if nonzero_addend_terminal_selector is not None
            else _RESOLVER_CAUSALITY_TRACE_VERSION
            if resolver_causality_trace
            else _PRE_RELOCATION_BOUNDARY_VERSION
            if pre_relocation_boundary_plan is not None
            else _RESOLVER_SLOT_MONITOR_VERSION
            if resolver_terminal_selector is not None
            else _DYNAMIC_PLT_PROTECTION_VERSION
            if ordinary_plt_slot_protection
            else _DYNAMIC_PLT_INTERPOSITION_VERSION
            if dynamic_plt_interposition
            else _DYNAMIC_PLT_LIVE_VERSION
            if dynamic_plt_live
            else _COLLECTOR_TYPED_VERSION
            if typed_collector
            else _COLLECTOR_CURRENT_RUN_ZERO_SESSION_VERSION
            if type(zero_syscall_session_inputs)
            is CurrentRunZeroSyscallSessionInputs
            else _COLLECTOR_ZERO_SESSION_VERSION
            if type(zero_syscall_session_inputs) is ZeroSyscallSessionInputs
            else _COLLECTOR_SYSCALL_VERSION
            if startup_syscall_policy_builder is not None
            else _COLLECTOR_MAIN_VERSION
            if (
                decoder_policy is not None
                and decoder_policy.complete_decoder_graph is True
            )
            else (
                _DECODER_VERSION
                if decoder_policy is not None
                else (
                    _STARTUP_VERSION
                    if plan.ordered_startup_policy is not None
                    else (
                        _EAGER_OBJECT_VERSION
                        if _live_object_policy_is_eager(
                            plan.live_object_policy
                        )
                        else _OBJECT_VERSION
                        if plan.live_object_policy is not None
                        else _LEGACY_VERSION
                    )
                )
            )
        ),
        deadline=deadline,
        clock=clock,
        decoder_deadline_monotonic=decoder_deadline,
    )
    bootstrap_write_session: (
        _asan_write_protocol_module.WriteTraceProtocolSession | None
    ) = None
    bootstrap_write_load_biases: dict[int, int] = {}
    if write_resolver_enabled:
        if (
            asan_write_request_resolver is None
            or asan_write_block_decoder is None
        ):
            raise LiveTraceTransportError(
                "ASan bootstrap write dispatcher disappeared"
            )
        def answer_interleaved_write_stop(
            fields: tuple[str, ...],
        ) -> None:
            nonlocal bootstrap_write_session
            if type(fields) is not tuple or len(fields) != 31:
                raise LiveTraceTransportError(
                    "ASan bootstrap STOP shape differs"
                )
            tracee_pid = _canonical_uint(
                fields[0], "write-stop tracee PID", minimum=1
            )
            if bootstrap_write_session is None:
                bootstrap_write_session = (
                    _asan_write_protocol_module.WriteTraceProtocolSession(
                        session_nonce=nonce,
                        tracee_pid=tracee_pid,
                        monitor_plan=asan_writer_monitor_plan,
                        whole_interval_bound=True,
                    )
                )
            object_index = _canonical_uint(
                fields[2], "write-stop object index", maximum=63
            )
            reported_load_bias = _canonical_uint(
                fields[3], "write-stop load bias"
            )
            if (
                pre_relocation_boundary_plan is None
                or object_index >= pre_relocation_boundary_plan.object_count
                or (
                    object_index in bootstrap_write_load_biases
                    and bootstrap_write_load_biases[object_index]
                    != reported_load_bias
                )
            ):
                raise LiveTraceTransportError(
                    "ASan bootstrap current load bias changed"
                )
            bootstrap_write_load_biases[object_index] = reported_load_bias
            _answer_asan_write_stop(
                driver,
                bootstrap_write_session,
                fields,
                lambda stopped_rip, object_index, load_bias, stop_deadline: (
                    _resolve_asan_write_request_from_reported_bias(
                        asan_write_request_resolver,
                        stopped_rip,
                        object_index,
                        load_bias,
                        stop_deadline,
                    )
                ),
                asan_write_block_decoder,
            )

        driver.interleaved_write_stop = answer_interleaved_write_stop
    try:
        attest_launcher(plan)
        environment_evidence = (
            _parse_app_exec_environment(driver, plan=plan)
            if _live_object_policy_is_eager(plan.live_object_policy)
            else None
        )
        bootstrap_syscall_count = (
            _parse_bootstrap_syscalls(driver)
            if startup_syscall_policy_builder is not None
            else 0
        )
        pid = _parse_ready(
            driver,
            plan,
            kind="BOOT_READY" if decoder_policy is not None else "READY",
        )
        if (
            bootstrap_write_session is not None
            and bootstrap_write_session.tracee_pid != pid
        ):
            raise LiveTraceTransportError(
                "bootstrap write STOP PID differs from BOOT_READY"
            )
        if (
            environment_evidence is not None
            and environment_evidence.tracee_pid != pid
        ):
            raise LiveTraceTransportError(
                "app-exec environment PID differs from READY"
            )
        supervisor_credentials = _parse_supervisor_credentials(driver, plan)
        zero_syscall_parent_identity = (
            _parse_zero_session_parent_identity(driver, tracee_pid=pid)
            if zero_syscall_session_inputs is not None
            else None
        )
        effective_zero_session_inputs = (
            zero_syscall_session_inputs
            if type(zero_syscall_session_inputs) is ZeroSyscallSessionInputs
            else None
        )
        decoder_root_anchor: LiveDecoderRootAnchor | None = None
        decoder_root_object_seal: RuntimeObjectSeal | None = None
        decoder_root_environment_seal: RuntimeEnvironmentSeal | None = None
        runtime_relocation_state: object | None = None
        runtime_resolver_candidate_inventory: object | None = None
        ordinary_plt_slot_census: object | None = None
        pre_root_interposition_inventory: object | None = None
        dynamic_plt_slot_plan_inventory: object | None = None
        dynamic_plt_live_bridge_result: object | None = None
        ordinary_plt_slot_protection_plan_result: object | None = None
        ordinary_plt_slot_immutability_evidence: object | None = None
        resolver_terminal_monitor_plan: object | None = None
        resolver_terminal_immutability_evidence: object | None = None
        nonzero_addend_terminal_monitor_plan: object | None = None
        nonzero_addend_terminal_pre_observations: tuple[object, ...] | None = None
        nonzero_addend_terminal_post_observations: tuple[object, ...] | None = None
        glob_dat_terminal_monitor_plan: object | None = None
        glob_dat_terminal_pre_observations: tuple[object, ...] | None = None
        glob_dat_terminal_post_observations: tuple[object, ...] | None = None
        startup_singleton_monitor_plan: object | None = None
        startup_singleton_pre_observations: tuple[object, ...] | None = None
        startup_singleton_post_observations: tuple[object, ...] | None = None
        lazy_jump_slot_monitor_plan: object | None = None
        lazy_jump_slot_pre_observations: tuple[object, ...] | None = None
        lazy_jump_slot_post_observations: tuple[object, ...] | None = None
        loader_relro_root_observation: object | None = None
        loader_relro_hook_post_filter_proof: object | None = None
        terminal_zero_root_observation: object | None = None
        terminal_zero_callback_post_filter_proof: object | None = None
        pre_relocation_boundary_wire: _PreRelocationBoundaryWire | None = None
        pre_relocation_boundary_evidence: object | None = None
        resolver_causality_wire: _ResolverCausalityWire | None = None
        resolver_causality_trace_evidence: object | None = None
        asan_writer_runtime_observations: (
            tuple[AsanWriterRuntimeObservation, ...] | None
        ) = None
        confinement_runtime_binding: object | None = None
        dynamic_plt_live_instructions: tuple[bytes, ...] | None = None
        decoder_seal: object | None = None
        collector_snapshot: object | None = None
        collector_root_transition: object | None = None
        collector_startup_transitions: tuple[object, ...] | None = None
        collector_replay_evidence: (
            tuple[CollectorStepReplayEvidence, ...] | None
        ) = None
        collector_transcript_sha256: str | None = None
        zero_syscall_session_contract: object | None = None
        startup_syscall_policy: object | None = None
        startup_syscall_session: object | None = None
        startup_syscall_result: object | None = None
        held_object_bytes: tuple[bytes, ...] | None = None
        asan_write_session = (
            bootstrap_write_session
            or _asan_write_protocol_module.WriteTraceProtocolSession(
                session_nonce=nonce,
                tracee_pid=pid,
                monitor_plan=asan_writer_monitor_plan,
                whole_interval_bound=True,
            )
            if asan_writer_monitor_plan is not None
            else None
        )
        if decoder_policy is not None:
            if decoder is None:
                raise LiveTraceTransportError("decoder callback disappeared")
            decoder_root_anchor = _parse_decoder_root_anchor(
                driver,
                plan=plan,
                expected_pid=pid,
            )
            if pre_relocation_boundary_plan is not None:
                pre_relocation_boundary_wire = _parse_pre_relocation_boundary(
                    driver,
                    plan=pre_relocation_boundary_plan,
                    expected_pid=pid,
                )
                if any(
                    object_index >= len(
                        pre_relocation_boundary_wire.load_biases
                    )
                    or getattr(
                        pre_relocation_boundary_wire.load_biases[object_index],
                        "load_bias",
                        None,
                    )
                    != load_bias
                    for object_index, load_bias
                    in bootstrap_write_load_biases.items()
                ):
                    raise LiveTraceTransportError(
                        "ASan bootstrap load bias differs from boundary"
                    )
                if resolver_causality_trace:
                    if (
                        asan_write_session is not None
                        and (
                            pre_relocation_boundary_wire is None
                            or asan_write_request_resolver is None
                        )
                    ):
                        raise LiveTraceTransportError(
                            "ASan write dispatch lacks retained load biases"
                        )
                    effective_write_resolver = (
                        (
                            lambda stopped_rip, object_index, load_bias, deadline: (
                                _resolve_asan_write_request(
                                    asan_write_request_resolver,
                                    pre_relocation_boundary_wire,
                                    stopped_rip,
                                    object_index,
                                    load_bias,
                                    deadline,
                                )
                            )
                        )
                        if asan_write_session is not None
                        and asan_write_request_resolver is not None
                        and pre_relocation_boundary_wire is not None
                        else None
                    )
                    resolver_causality_wire = _parse_resolver_causality_trace(
                        driver,
                        plan=pre_relocation_boundary_plan,
                        expected_pid=pid,
                        write_session=asan_write_session,
                        write_request_resolver=effective_write_resolver,
                        write_decoder=asan_write_block_decoder,
                        write_transcript_consumer=(
                            asan_write_transcript_consumer
                        ),
                        stack_only_nonstack_watchpoint_bound=(
                            asan_writer_monitor_plan is not None
                        ),
                    )
                    if asan_writer_monitor_plan is not None:
                        asan_writer_runtime_observations = (
                            _parse_asan_writer_runtime(
                                driver,
                                plan=asan_writer_monitor_plan,
                                plan_state=asan_writer_monitor_plan_state,
                            )
                        )
            decoder_snapshot_a = _read_snapshot(
                driver,
                plan=plan,
                copy="d0",
                expected_pid=pid,
                supervisor_credentials=supervisor_credentials,
            )
            decoder_object_evidence = _read_object_evidence(
                driver,
                plan=plan,
                snapshot=decoder_snapshot_a,
            )
            decoder_snapshot_b = _read_snapshot(
                driver,
                plan=plan,
                copy="d1",
                expected_pid=pid,
                supervisor_credentials=supervisor_credentials,
            )
            if decoder_snapshot_a != decoder_snapshot_b:
                raise LiveTraceTransportError(
                    "decoder root snapshot copies differ"
                )
            held_object_bytes = _read_all_held_object_bytes(
                driver, decoder_object_evidence[0]
            )
            decoder_root_object_seal = _validate_and_seal_runtime_objects(
                driver,
                plan=plan,
                snapshot=decoder_snapshot_a,
                held_objects=decoder_object_evidence[0],
                map_evidence=decoder_object_evidence[1],
                held_object_bytes=held_object_bytes,
            )
            if decoder_object_bytes_consumer is not None:
                root_seal_bytes = decoder_root_object_seal.canonical_bytes()
                decoder_object_bytes_consumer(
                    decoder_root_object_seal,
                    held_object_bytes,
                )
                if (
                    decoder_root_object_seal.canonical_bytes()
                    != root_seal_bytes
                ):
                    raise LiveTraceTransportError(
                        "decoder object byte consumer changed the root seal"
                    )
            if decoder_root_memory_consumer is not None:
                root_seal_bytes = decoder_root_object_seal.canonical_bytes()
                consumer_result = decoder_root_memory_consumer(
                    decoder_root_object_seal,
                    held_object_bytes,
                    driver.read_memory,
                )
                if loader_relro_hook_monitor:
                    if (
                        type(consumer_result)
                        is not _loader_relro_hook_module
                        .LoaderRelroHookRootObservation
                        or consumer_result.phase != "root"
                        or consumer_result._root_seal
                        is not decoder_root_object_seal
                    ):
                        raise LiveTraceTransportError(
                            "loader RELRO root consumer returned wrong lineage"
                        )
                    loader_relro_root_observation = consumer_result
                elif consumer_result is not None:
                    raise LiveTraceTransportError(
                        "decoder root memory consumer returned unexpected value"
                    )
                if (
                    decoder_root_object_seal.canonical_bytes()
                    != root_seal_bytes
                ):
                    raise LiveTraceTransportError(
                        "decoder root memory consumer changed the root seal"
                    )
            if terminal_zero_callback_monitor:
                root_seal_bytes = decoder_root_object_seal.canonical_bytes()
                terminal_zero_root_observation = (
                    _terminal_zero_callback_module
                    .capture_relocation_absent_terminal_zero_root_words(
                        decoder_root_object_seal,
                        held_object_bytes,
                        driver.read_memory,
                    )
                )
                if (
                    type(terminal_zero_root_observation)
                    is not _terminal_zero_callback_module
                    .RelocationAbsentTerminalZeroRootObservation
                    or terminal_zero_root_observation.phase != "root"
                    or terminal_zero_root_observation._root_seal
                    is not decoder_root_object_seal
                    or decoder_root_object_seal.canonical_bytes()
                    != root_seal_bytes
                ):
                    raise LiveTraceTransportError(
                        "terminal-zero root observation returned wrong lineage"
                    )
            if pre_relocation_boundary_plan is not None:
                if pre_relocation_boundary_wire is None:
                    raise LiveTraceTransportError(
                        "pre-relocation boundary transcript disappeared"
                    )
                try:
                    pre_relocation_boundary_evidence = (
                        _pre_relocation_boundary_module
                        .bind_missing_rip_pre_relocation_boundary_evidence(
                            pre_relocation_boundary_plan,
                            decoder_root_object_seal,
                            tracee_pid=pre_relocation_boundary_wire.tracee_pid,
                            loader_runtime_address=(
                                pre_relocation_boundary_wire.loader_runtime_address
                            ),
                            boundary_rsp=pre_relocation_boundary_wire.boundary_rsp,
                            trap_code=pre_relocation_boundary_wire.trap_code,
                            load_biases=pre_relocation_boundary_wire.load_biases,
                            slots=pre_relocation_boundary_wire.slots,
                            patches=pre_relocation_boundary_wire.patches,
                        )
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise LiveTraceTransportError(
                        f"pre-relocation boundary evidence rejected: {exc}"
                    ) from exc
                if resolver_causality_trace:
                    if resolver_causality_wire is None:
                        raise LiveTraceTransportError(
                            "resolver causality transcript disappeared"
                        )
            if environment_evidence is not None:
                try:
                    decoder_root_environment_seal = (
                        _mint_runtime_environment_seal(
                            plan,
                            decoder_snapshot_a,
                            decoder_root_object_seal,
                            environment_evidence,
                        )
                    )
                    _bind_runtime_environment_seal(
                        plan,
                        decoder_snapshot_a,
                        decoder_root_object_seal,
                        decoder_root_environment_seal,
                    )
                except (LiveParentError, TypeError, ValueError) as exc:
                    raise LiveTraceTransportError(
                        "decoder-root environment seal rejected: "
                        f"{exc}"
                    ) from exc
                if (
                    decoder_root_environment_seal.object_seal_sha256
                    != decoder_root_object_seal.digest()
                    or decoder_root_environment_seal.snapshot_pid
                    != decoder_root_object_seal.snapshot_pid
                    or decoder_root_environment_seal.snapshot_start_time_ticks
                    != decoder_root_object_seal.snapshot_start_time_ticks
                    or decoder_root_environment_seal.snapshot_sha256
                    != decoder_root_object_seal.snapshot_sha256
                ):
                    raise LiveTraceTransportError(
                        "decoder-root environment seal differs from object snapshot"
                    )
            if type(zero_syscall_session_inputs) is CurrentRunZeroSyscallSessionInputs:
                if zero_syscall_parent_identity is None:
                    raise LiveTraceTransportError(
                        "current-run pre-root match lacks parent identity"
                    )
                effective_zero_session_inputs = _parse_current_run_pre_root_match(
                    driver,
                    inputs=zero_syscall_session_inputs,
                    plan=plan,
                    parent_identity=zero_syscall_parent_identity,
                    root_anchor=decoder_root_anchor,
                    object_seal=decoder_root_object_seal,
                )
            if runtime_relocation_binder is not None:
                runtime_relocation_state = runtime_relocation_binder(
                    held_object_bytes,
                    decoder_root_object_seal,
                    driver.read_memory,
                    driver.decoder_deadline(),
                )
                if (
                    type(runtime_relocation_state)
                    is not _runtime_relocations_module.RuntimeRelocationState
                ):
                    raise LiveTraceTransportError(
                        "runtime relocation binder returned the wrong exact type"
                    )
                if runtime_resolver_candidate_source is None:
                    runtime_relocation_state.canonical_bytes()
                if (
                    not _runtime_relocation_uses_exact_root_seal(
                        runtime_relocation_state,
                        decoder_root_object_seal,
                    )
                    or runtime_relocation_state.object_closure_sha256
                    != decoder_root_object_seal.closure_sha256
                    or runtime_relocation_state.runtime_object_seal_sha256
                    != decoder_root_object_seal.digest()
                    or runtime_relocation_state.snapshot_pid
                    != decoder_root_object_seal.snapshot_pid
                    or runtime_relocation_state.snapshot_start_time_ticks
                    != decoder_root_object_seal.snapshot_start_time_ticks
                    or runtime_relocation_state.snapshot_sha256
                    != decoder_root_object_seal.snapshot_sha256
                    or runtime_relocation_state.complete_decoder_graph is not False
                    or runtime_relocation_state.runtime_history_bound is not False
                    or runtime_relocation_state.confinement_complete is not False
                    or runtime_relocation_state.verifier_authority is not False
                    or runtime_relocation_state.rollout_authority is not False
                    or runtime_relocation_state.non_authoritative is not True
                ):
                    raise LiveTraceTransportError(
                        "runtime relocation state differs from the root snapshot"
                    )
                if runtime_resolver_candidate_source is not None:
                    if type(decoder_root_environment_seal) is not RuntimeEnvironmentSeal:
                        raise LiveTraceTransportError(
                            "runtime resolver candidates lack root environment evidence"
                        )
                    runtime_resolver_candidate_inventory = (
                        _runtime_resolver_candidates_module.bind_runtime_resolver_candidates(
                            runtime_resolver_candidate_source,
                            runtime_relocation_state,
                            plan,
                            decoder_root_object_seal,
                            decoder_root_environment_seal,
                            deadline_monotonic=driver.decoder_deadline(),
                        )
                    )
                    if (
                        type(runtime_resolver_candidate_inventory)
                        is not _runtime_resolver_candidates_module.RuntimeResolverCandidateInventory
                        or runtime_resolver_candidate_inventory._source
                        is not runtime_resolver_candidate_source
                        or runtime_resolver_candidate_inventory._runtime
                        is not runtime_relocation_state
                        or runtime_resolver_candidate_inventory._plan is not plan
                        or runtime_resolver_candidate_inventory._root_seal
                        is not decoder_root_object_seal
                        or runtime_resolver_candidate_inventory._environment_seal
                        is not decoder_root_environment_seal
                    ):
                        raise LiveTraceTransportError(
                            "runtime resolver candidate binder crossed root lineage"
                        )
                    if resolver_causality_trace:
                        if (
                            resolver_causality_wire is None
                            or pre_relocation_boundary_evidence is None
                        ):
                            raise LiveTraceTransportError(
                                "resolver causality inputs disappeared before G6H"
                            )
                        try:
                            resolver_causality_trace_evidence = (
                                _resolver_causality_trace_module
                                .bind_missing_rip_resolver_causality_trace(
                                    pre_relocation_boundary_evidence,
                                    root_entry_runtime_address=(
                                        resolver_causality_wire
                                        .root_entry_runtime_address
                                    ),
                                    root_rsp=resolver_causality_wire.root_rsp,
                                    root_ssp=resolver_causality_wire.root_ssp,
                                    root_trap_code=(
                                        resolver_causality_wire.root_trap_code
                                    ),
                                    resolver_entry_count=(
                                        resolver_causality_wire
                                        .resolver_entry_count
                                    ),
                                    resolver_return_count=(
                                        resolver_causality_wire
                                        .resolver_return_count
                                    ),
                                    irelative=resolver_causality_wire.irelative,
                                    interposition=(
                                        resolver_causality_wire.interposition
                                    ),
                                    runtime_resolver_inventory=(
                                        runtime_resolver_candidate_inventory
                                    ),
                                )
                            )
                        except (TypeError, ValueError, RuntimeError) as exc:
                            raise LiveTraceTransportError(
                                "resolver causality evidence rejected: "
                                f"{exc}"
                            ) from exc
                    ordinary_plt_slot_census = (
                        _ordinary_plt_slot_census_module.census_ordinary_plt_slots(
                            runtime_resolver_candidate_inventory,
                            deadline_monotonic=driver.decoder_deadline(),
                        )
                    )
                    if (
                        type(ordinary_plt_slot_census)
                        is not _ordinary_plt_slot_census_module.OrdinaryPltSlotCensus
                        or ordinary_plt_slot_census._source
                        is not runtime_resolver_candidate_inventory
                        or ordinary_plt_slot_census.source_candidate_count
                        != (
                            _ordinary_plt_slot_census_module
                            .EXPECTED_SOURCE_CANDIDATE_COUNT
                        )
                        or (
                            ordinary_plt_slot_census
                            .read_only_matching_slot_count
                        )
                        + ordinary_plt_slot_census.writable_slot_count
                        + ordinary_plt_slot_census.runtime_target_mismatch_count
                        != ordinary_plt_slot_census.source_candidate_count
                        or ordinary_plt_slot_census.post_root_slot_immutability_bound
                        is not False
                        or (
                            ordinary_plt_slot_census
                            .independent_indirect_rules_complete
                        )
                        is not False
                        or ordinary_plt_slot_census.complete_decoder_graph
                        is not False
                        or ordinary_plt_slot_census.verifier_authority is not False
                        or ordinary_plt_slot_census.rollout_authority is not False
                        or ordinary_plt_slot_census.test_evolution_authority
                        is not False
                        or ordinary_plt_slot_census.non_authoritative is not True
                    ):
                        raise LiveTraceTransportError(
                            "ordinary PLT slot census crossed root lineage or authority"
                        )
                    dynamic_plt_slot_plan_inventory = (
                        _dynamic_plt_slot_trace_module.bind_dynamic_plt_slot_plans(
                            ordinary_plt_slot_census,
                            interposition=(
                                _pre_root_interposition_module
                                .bind_pre_root_interpositions(
                                    ordinary_plt_slot_census,
                                    deadline_monotonic=driver.decoder_deadline(),
                                )
                                if dynamic_plt_interposition
                                else None
                            ),
                        )
                    )
                    pre_root_interposition_inventory = (
                        dynamic_plt_slot_plan_inventory._interposition
                    )
                    if (
                        type(dynamic_plt_slot_plan_inventory)
                        is not _dynamic_plt_slot_trace_module.DynamicPltSlotPlanInventory
                        or dynamic_plt_slot_plan_inventory._source
                        is not ordinary_plt_slot_census
                        or dynamic_plt_slot_plan_inventory.matching_writable_plan_count
                        != ordinary_plt_slot_census.writable_slot_count
                        + (
                            ordinary_plt_slot_census.runtime_target_mismatch_count
                            if dynamic_plt_interposition
                            else 0
                        )
                        or dynamic_plt_slot_plan_inventory.causality_blocked_count
                        != (
                            0
                            if dynamic_plt_interposition
                            else ordinary_plt_slot_census.runtime_target_mismatch_count
                        )
                        or dynamic_plt_slot_plan_inventory.read_only_snapshot_count
                        != ordinary_plt_slot_census.read_only_matching_slot_count
                        or dynamic_plt_slot_plan_inventory.runtime_revalidation_observed
                        is not False
                        or dynamic_plt_slot_plan_inventory.runtime_history_bound
                        is not False
                        or dynamic_plt_slot_plan_inventory.single_task_topology_bound
                        is not False
                        or dynamic_plt_slot_plan_inventory.interposition_causality_bound
                        is not dynamic_plt_interposition
                        or (pre_root_interposition_inventory is None)
                        is not (not dynamic_plt_interposition)
                        or (
                            dynamic_plt_interposition
                            and (
                                type(pre_root_interposition_inventory)
                                is not _pre_root_interposition_module.PreRootInterpositionInventory
                                or pre_root_interposition_inventory._source
                                is not ordinary_plt_slot_census
                                or pre_root_interposition_inventory.interposition_count
                                != ordinary_plt_slot_census.runtime_target_mismatch_count
                                or pre_root_interposition_inventory.pre_root_interposition_causality_bound
                                is not True
                                or pre_root_interposition_inventory.runtime_history_bound
                                is not False
                                or pre_root_interposition_inventory.verifier_authority
                                is not False
                                or pre_root_interposition_inventory.non_authoritative
                                is not True
                            )
                        )
                        or dynamic_plt_slot_plan_inventory.independent_indirect_rules_complete
                        is not False
                        or dynamic_plt_slot_plan_inventory.complete_decoder_graph
                        is not False
                        or dynamic_plt_slot_plan_inventory.confinement_bound is not False
                        or dynamic_plt_slot_plan_inventory.verifier_authority is not False
                        or dynamic_plt_slot_plan_inventory.rollout_authority is not False
                        or dynamic_plt_slot_plan_inventory.test_evolution_authority
                        is not False
                        or dynamic_plt_slot_plan_inventory.non_authoritative is not True
                    ):
                        raise LiveTraceTransportError(
                            "dynamic PLT slot plans crossed census lineage or authority"
                        )
                    if dynamic_plt_live:
                        dynamic_plt_live_instructions = tuple(
                            driver.read_memory(
                                item.instruction_runtime_address,
                                item.instruction_size,
                            )
                            for item in dynamic_plt_slot_plan_inventory.plans
                        )
                    if ordinary_plt_slot_protection:
                        ordinary_plt_slot_protection_plan_result = (
                            _ordinary_plt_protection_module
                            .plan_ordinary_plt_slot_protection(
                                dynamic_plt_slot_plan_inventory
                            )
                        )
                        if (
                            type(ordinary_plt_slot_protection_plan_result)
                            is not _ordinary_plt_protection_module
                            .OrdinaryPltSlotProtectionPlan
                            or ordinary_plt_slot_protection_plan_result._source
                            is not dynamic_plt_slot_plan_inventory
                        ):
                            raise LiveTraceTransportError(
                                "ordinary PLT protection plan crossed live lineage"
                            )
                        if resolver_terminal_selector is not None:
                            if runtime_resolver_candidate_inventory is None:
                                raise LiveTraceTransportError(
                                    "resolver terminal monitor lost current G6H"
                                )
                            resolver_terminal_monitor_plan = (
                                _resolver_terminal_module
                                .bind_missing_rip_resolver_terminal_monitor_plan(
                                    resolver_terminal_selector,
                                    runtime_resolver_candidate_inventory,
                                    ordinary_plt_slot_protection_plan_result,
                                )
                            )
                        if nonzero_addend_terminal_selector is not None:
                            if runtime_resolver_candidate_inventory is None:
                                raise LiveTraceTransportError(
                                    "nonzero-addend monitor lost current G6H"
                                )
                            nonzero_addend_terminal_monitor_plan = (
                                _nonzero_terminal_module
                                .bind_nonzero_addend_terminal_monitor_plan(
                                    nonzero_addend_terminal_selector,
                                    runtime_resolver_candidate_inventory,
                                    ordinary_plt_slot_protection_plan_result,
                                )
                            )
                        if glob_dat_terminal_selector is not None:
                            if runtime_resolver_candidate_inventory is None:
                                raise LiveTraceTransportError(
                                    "GLOB_DAT monitor lost current G6H"
                                )
                            glob_dat_terminal_monitor_plan = (
                                _glob_dat_terminal_module
                                .bind_glob_dat_terminal_monitor_plan(
                                    glob_dat_terminal_selector,
                                    runtime_resolver_candidate_inventory,
                                    ordinary_plt_slot_protection_plan_result,
                                )
                            )
                        if startup_singleton_selector is not None:
                            if runtime_resolver_candidate_inventory is None:
                                raise LiveTraceTransportError(
                                    "startup-singleton monitor lost current G6H"
                                )
                            startup_singleton_monitor_plan = (
                                _startup_singleton_module
                                .bind_startup_singleton_monitor_plan(
                                    startup_singleton_selector,
                                    runtime_resolver_candidate_inventory,
                                    ordinary_plt_slot_protection_plan_result,
                                )
                            )
                        if lazy_jump_slot_selector is not None:
                            if runtime_resolver_candidate_inventory is None:
                                raise LiveTraceTransportError(
                                    "lazy JUMP_SLOT monitor lost current G6H"
                                )
                            lazy_jump_slot_monitor_plan = (
                                _lazy_jump_slot_module
                                .bind_lazy_jump_slot_live_monitor_plan(
                                    lazy_jump_slot_selector,
                                    runtime_resolver_candidate_inventory,
                                    ordinary_plt_slot_protection_plan_result,
                                )
                            )
                        if (
                            confinement_application_plan is None
                            or decoder_root_object_seal is None
                        ):
                            raise LiveTraceTransportError(
                                "ordinary PLT protection lost confined anchors"
                            )
                        try:
                            confinement_runtime_binding = (
                                _confined_application_module
                                .bind_confinement_application_runtime(
                                    confinement_application_plan,
                                    decoder_snapshot_a,
                                    decoder_root_object_seal,
                                    driver.read_memory,
                                )
                            )
                        except (TypeError, ValueError, RuntimeError) as exc:
                            raise LiveTraceTransportError(
                                f"confined runtime anchor binding failed: {exc}"
                            ) from exc
            decoder_seal = _bind_decoder_session(
                driver,
                decoder_policy=decoder_policy,
                decoder=decoder,
                object_bytes=held_object_bytes,
                root_object_seal=decoder_root_object_seal,
            )
            if dynamic_plt_live:
                if (
                    dynamic_plt_slot_plan_inventory is None
                    or dynamic_plt_live_instructions is None
                ):
                    raise LiveTraceTransportError(
                        "dynamic PLT live tracing lost its plan inventory"
                    )
                dynamic_plt_live_bridge_result = _drive_dynamic_plt_live_bridge(
                    driver,
                    dynamic_plt_slot_plan_inventory,
                    root_anchor=decoder_root_anchor,
                    decoder_seal=decoder_seal,
                    nonce=nonce,
                    live_instructions=dynamic_plt_live_instructions,
                )
            if ordinary_plt_slot_protection:
                if (
                    ordinary_plt_slot_protection_plan_result is None
                    or confinement_runtime_binding is None
                ):
                    raise LiveTraceTransportError(
                        "ordinary PLT protection lost its exact prerequisites"
                    )
                (
                    ordinary_plt_slot_immutability_evidence,
                    resolver_terminal_immutability_evidence,
                    nonzero_addend_terminal_pre_observations,
                    nonzero_addend_terminal_post_observations,
                    glob_dat_terminal_pre_observations,
                    glob_dat_terminal_post_observations,
                    startup_singleton_pre_observations,
                    startup_singleton_post_observations,
                    lazy_jump_slot_pre_observations,
                    lazy_jump_slot_post_observations,
                    loader_relro_hook_post_filter_proof,
                    terminal_zero_callback_post_filter_proof,
                ) = (
                    _drive_ordinary_plt_slot_protection(
                        driver,
                        ordinary_plt_slot_protection_plan_result,
                        confinement_runtime_binding,
                        resolver_terminal_monitor_plan,
                        nonzero_addend_terminal_monitor_plan,
                        glob_dat_terminal_monitor_plan,
                        startup_singleton_monitor_plan,
                        lazy_jump_slot_monitor_plan,
                        loader_relro_root_observation,
                        terminal_zero_root_observation,
                        root_anchor=decoder_root_anchor,
                        decoder_seal=decoder_seal,
                        nonce=nonce,
                    )
                )
                if (
                    decoder_root_environment_seal is None
                    or runtime_relocation_state is None
                    or runtime_resolver_candidate_inventory is None
                    or ordinary_plt_slot_census is None
                    or pre_root_interposition_inventory is None
                    or dynamic_plt_slot_plan_inventory is None
                    or dynamic_plt_live_bridge_result is None
                    or decoder_seal is None
                ):
                    raise LiveTraceTransportError(
                        "ordinary PLT terminal result lost exact evidence"
                    )
                driver.write("FINISH")
                cleanup_evidence = _require_done(
                    driver,
                    decoder_seal_sha256=decoder_seal.seal_sha256,
                )
                attest_launcher(plan)
                return OrdinaryPltProtectionTransportResult(
                    supervisor_credentials=supervisor_credentials,
                    candidate_credentials=decoder_snapshot_a.credentials,
                    decoder_root_anchor=decoder_root_anchor,
                    decoder_root_object_seal=decoder_root_object_seal,
                    decoder_root_environment_seal=(
                        decoder_root_environment_seal
                    ),
                    runtime_relocation_state=runtime_relocation_state,
                    runtime_resolver_candidate_inventory=(
                        runtime_resolver_candidate_inventory
                    ),
                    ordinary_plt_slot_census=ordinary_plt_slot_census,
                    pre_root_interposition_inventory=(
                        pre_root_interposition_inventory
                    ),
                    dynamic_plt_slot_plan_inventory=(
                        dynamic_plt_slot_plan_inventory
                    ),
                    dynamic_plt_live_bridge_result=(
                        dynamic_plt_live_bridge_result
                    ),
                    ordinary_plt_slot_protection_plan=(
                        ordinary_plt_slot_protection_plan_result
                    ),
                    ordinary_plt_slot_immutability_evidence=(
                        ordinary_plt_slot_immutability_evidence
                    ),
                    resolver_terminal_monitor_plan=(
                        resolver_terminal_monitor_plan
                    ),
                    resolver_terminal_immutability_evidence=(
                        resolver_terminal_immutability_evidence
                    ),
                    nonzero_addend_terminal_monitor_plan=(
                        nonzero_addend_terminal_monitor_plan
                    ),
                    nonzero_addend_terminal_pre_observations=(
                        nonzero_addend_terminal_pre_observations
                    ),
                    nonzero_addend_terminal_post_observations=(
                        nonzero_addend_terminal_post_observations
                    ),
                    glob_dat_terminal_monitor_plan=(
                        glob_dat_terminal_monitor_plan
                    ),
                    glob_dat_terminal_pre_observations=(
                        glob_dat_terminal_pre_observations
                    ),
                    glob_dat_terminal_post_observations=(
                        glob_dat_terminal_post_observations
                    ),
                    startup_singleton_monitor_plan=(
                        startup_singleton_monitor_plan
                    ),
                    startup_singleton_pre_observations=(
                        startup_singleton_pre_observations
                    ),
                    startup_singleton_post_observations=(
                        startup_singleton_post_observations
                    ),
                    lazy_jump_slot_monitor_plan=(
                        lazy_jump_slot_monitor_plan
                    ),
                    lazy_jump_slot_pre_observations=(
                        lazy_jump_slot_pre_observations
                    ),
                    lazy_jump_slot_post_observations=(
                        lazy_jump_slot_post_observations
                    ),
                    loader_relro_hook_post_filter_proof=(
                        loader_relro_hook_post_filter_proof
                    ),
                    terminal_zero_root_observation=(
                        terminal_zero_root_observation
                    ),
                    terminal_zero_callback_post_filter_proof=(
                        terminal_zero_callback_post_filter_proof
                    ),
                    pre_relocation_boundary_evidence=(
                        pre_relocation_boundary_evidence
                    ),
                    resolver_causality_trace_evidence=(
                        resolver_causality_trace_evidence
                    ),
                    asan_writer_runtime_observations=(
                        asan_writer_runtime_observations
                    ),
                    decoder_seal=decoder_seal,
                    cleanup_evidence=cleanup_evidence,
                )
            if decoder_policy.complete_decoder_graph:
                ordered_policy = plan.ordered_startup_policy
                if ordered_policy is None:
                    raise LiveTraceTransportError(
                        "collector root step requires ordered startup"
                    )
                collector_snapshot = _mint_collector_snapshot(
                    decoder_seal,
                    ordered_policy,
                    driver.decoder_deadline(),
                )
                if typed_collector:
                    if (
                        effective_zero_session_inputs is None
                        or zero_syscall_parent_identity is None
                        or decoder_root_object_seal is None
                    ):
                        raise LiveTraceTransportError(
                            "typed collector current-run identity disappeared"
                        )
                    return _drive_typed_collector_driver(
                        collector_snapshot,
                        _typed_trace_module.TypedCollectorStopState(
                            decoder_root_anchor.tid,
                            decoder_root_anchor.rip,
                            decoder_root_anchor.rsp,
                            decoder_root_anchor.ssp,
                            True,
                        ),
                        driver,
                        plan=plan,
                        session_inputs=effective_zero_session_inputs,
                        expected_parent_identity=zero_syscall_parent_identity,
                        expected_tracee_identity=(
                            decoder_root_object_seal.snapshot_pid,
                            decoder_root_object_seal.snapshot_start_time_ticks,
                        ),
                        max_steps=effective_collector_max_steps,
                    )
                if startup_syscall_policy_builder is not None:
                    (
                        startup_syscall_policy,
                        startup_syscall_session,
                    ) = _bind_startup_syscall_session(
                        collector_snapshot=collector_snapshot,
                        decoder_seal=decoder_seal,
                        builder=startup_syscall_policy_builder,
                        deadline_monotonic=driver.decoder_deadline(),
                        tid=decoder_root_anchor.tid,
                    )
                zero_session_binding_sha256: str | None = None
                if effective_zero_session_inputs is not None:
                    if zero_syscall_parent_identity is None:
                        raise LiveTraceTransportError(
                            "zero-session parent identity disappeared"
                        )
                    zero_initial = _collector_trace_module.CollectorStopState(
                        decoder_root_anchor.tid,
                        decoder_root_anchor.rip,
                        decoder_root_anchor.rsp,
                        decoder_root_anchor.ssp,
                    )
                    zero_session_binding_sha256 = (
                        _zero_session_module.derive_zero_syscall_session_binding(
                            collector_snapshot,
                            zero_initial,
                            session_nonce=nonce,
                            parent_pid=zero_syscall_parent_identity[0],
                            parent_start_time_ticks=(
                                zero_syscall_parent_identity[1]
                            ),
                            plan_sha256=plan.plan_sha256,
                            pre_root_policy_sha256=(
                                effective_zero_session_inputs
                                .pre_root_policy_sha256
                            ),
                            pre_root_policy_match_sha256=(
                                effective_zero_session_inputs
                                .pre_root_policy_match_sha256
                            ),
                            calibration_zero_observation_sha256=(
                                effective_zero_session_inputs
                                .calibration_zero_observation_sha256
                            ),
                            protected_start_rip=plan.target_entry_rip,
                        )
                    )
                (
                    collector_startup_transitions,
                    collector_replay_evidence,
                    collector_transcript_sha256,
                ) = _drive_collector_startup_path(
                    driver,
                    collector_snapshot=collector_snapshot,
                    root_anchor=decoder_root_anchor,
                    main_target_rip=ordered_policy.caller_rip,
                    terminal_target_rip=(
                        plan.target_entry_rip
                        if effective_zero_session_inputs is not None
                        else plan.caller_call_rip
                    ),
                    startup_syscall_session=startup_syscall_session,
                    session_binding_sha256=zero_session_binding_sha256,
                    max_steps=effective_collector_max_steps,
                )
                collector_root_transition = collector_startup_transitions[0]
                if effective_zero_session_inputs is not None:
                    zero_syscall_session_contract = (
                        _zero_session_module.bind_zero_syscall_session_contract(
                            collector_snapshot,
                            collector_startup_transitions,
                            tuple(
                                _zero_session_module.ZeroSessionReplayStep(
                                    row.live_bytes,
                                    row.word_reads,
                                    row.stop_kind,
                                    row.stop_signal,
                                    row.siginfo_code,
                                )
                                for row in collector_replay_evidence
                            ),
                            session_nonce=nonce,
                            parent_pid=zero_syscall_parent_identity[0],
                            parent_start_time_ticks=(
                                zero_syscall_parent_identity[1]
                            ),
                            plan_sha256=plan.plan_sha256,
                            pre_root_policy_sha256=(
                                effective_zero_session_inputs
                                .pre_root_policy_sha256
                            ),
                            pre_root_policy_match_sha256=(
                                effective_zero_session_inputs
                                .pre_root_policy_match_sha256
                            ),
                            calibration_zero_observation_sha256=(
                                effective_zero_session_inputs
                                .calibration_zero_observation_sha256
                            ),
                            protected_start_rip=plan.target_entry_rip,
                            current_run_pre_root_policy_match_bound=(
                                type(zero_syscall_session_inputs)
                                is CurrentRunZeroSyscallSessionInputs
                            ),
                        )
                    )
            else:
                driver.write("STARTUP_GO", decoder_seal.seal_sha256, resume=True)
        startup_transition: OrderedStartupTransition | None = None
        main_entry_anchor: MainEntryAnchor | None = None
        decoder_libc_main_call: TraceEntry | None = None
        if plan.ordered_startup_policy is not None:
            (
                startup_transition,
                main_entry_anchor,
                decoder_libc_main_call,
            ) = (
                _parse_ordered_startup_transitions(
                    driver,
                    plan=plan,
                    expected_pid=pid,
                    decoder_policy=decoder_policy,
                    decoder_seal=decoder_seal,
                )
            )
        outer_call_transition = _parse_call_transition(driver, "OUTER_CALL")
        if outer_call_transition.tid != pid:
            raise LiveTraceTransportError(
                "OUTER_CALL transition belongs to another PID"
            )
        validate_outer_call_transition(plan, outer_call_transition)
        snapshot_a = _read_snapshot(
            driver,
            plan=plan,
            copy="a",
            expected_pid=pid,
            supervisor_credentials=supervisor_credentials,
        )
        object_evidence: tuple[
            tuple[RuntimeHeldObject, ...], tuple[_MapFileEvidence, ...]
        ] | None = None
        if plan.live_object_policy is not None:
            object_evidence = _read_object_evidence(
                driver,
                plan=plan,
                snapshot=snapshot_a,
            )
        snapshot_b = _read_snapshot(
            driver,
            plan=plan,
            copy="b",
            expected_pid=pid,
            supervisor_credentials=supervisor_credentials,
        )
        if snapshot_a != snapshot_b:
            raise LiveTraceTransportError("stopped snapshot copies differ")

        object_seal: RuntimeObjectSeal | None = None
        environment_seal: RuntimeEnvironmentSeal | None = None
        if object_evidence is not None:
            object_seal = _validate_and_seal_runtime_objects(
                driver,
                plan=plan,
                snapshot=snapshot_a,
                held_objects=object_evidence[0],
                map_evidence=object_evidence[1],
                held_object_bytes=held_object_bytes,
            )
        if environment_evidence is not None:
            if object_seal is None:
                raise LiveTraceTransportError(
                    "app-exec environment evidence lacks an object seal"
                )
            try:
                environment_seal = _mint_runtime_environment_seal(
                    plan,
                    snapshot_a,
                    object_seal,
                    environment_evidence,
                )
            except (LiveParentError, TypeError, ValueError) as exc:
                raise LiveTraceTransportError(
                    f"app-exec environment seal rejected: {exc}"
                ) from exc
        if object_seal is None:
            binding = bind_runtime_snapshot(
                plan, snapshot_a, driver.read_memory
            )
        elif environment_seal is None:
            binding = bind_runtime_snapshot(
                plan,
                snapshot_a,
                driver.read_memory,
                object_seal=object_seal,
            )
        else:
            binding = bind_runtime_snapshot(
                plan,
                snapshot_a,
                driver.read_memory,
                object_seal=object_seal,
                environment_seal=environment_seal,
            )
        driver.write(
            "TRUSTED_CALL",
            _uint(plan.call_rip),
            _uint(plan.target_entry_rip),
            _uint(plan.root_return_rip),
            resume=True,
        )
        entry = _parse_entry(driver)
        if startup_syscall_session is not None:
            try:
                startup_syscall_session.enter_protected_window(
                    _collector_trace_module.CollectorStopState(
                        entry.tid,
                        entry.rip_after,
                        entry.rsp_after,
                        entry.ssp_after,
                    )
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                raise LiveTraceTransportError(
                    "startup syscall protected-window entry rejected"
                ) from exc
        candidate_site_targets = None
        candidate_site_policy_sha256 = None
        if decoder_policy is not None:
            if (
                type(decoder_policy) is not _live_decoder_module.LiveDecoderPolicy
                or type(decoder_seal) is not _live_decoder_module.LiveDecoderSeal
            ):
                raise LiveTraceTransportError(
                    "candidate decoder policy or seal disappeared"
                )
            if decoder_policy.candidate_graph_complete:
                candidate_site_targets = _candidate_block_site_targets(
                    plan,
                    decoder_policy,
                    decoder_seal,
                    driver.decoder_deadline(),
                )
                candidate_site_policy_sha256 = decoder_policy.policy_sha256
        session = begin_trace_attestation(
            plan,
            binding,
            entry,
            driver.read_memory,
            indirect_site_targets=candidate_site_targets,
            indirect_site_policy_sha256=candidate_site_policy_sha256,
        )
        before = TraceStop(
            entry.tid,
            entry.rip_after,
            entry.rsp_after,
            entry.ssp_after,
        )

        final_candidate_stop: TraceStop | None = None
        for _index in range(_MAX_TRACE_STEPS):
            attest_next_block(session, before, driver.read_memory)
            driver.write(
                "SINGLEBLOCK",
                _uint(before.tid),
                _uint(before.rip),
                resume=True,
            )
            after = _parse_protected_stop(
                driver,
                startup_syscall_session=startup_syscall_session,
            )
            if complete_trace_step(session, after):
                final_candidate_stop = after
                break
            before = after
        else:
            raise LiveTraceTransportError("transport trace step cap exceeded")

        verdict = validate_bound_trace(session)
        if not verdict.clear:
            raise LiveTraceTransportError(
                f"bound trace did not clear: {verdict.reason}"
            )
        if startup_syscall_session is not None:
            if final_candidate_stop is None:
                raise LiveTraceTransportError(
                    "protected syscall window lacks one final candidate stop"
                )
            try:
                startup_syscall_result = startup_syscall_session.finish(
                    _collector_trace_module.CollectorStopState(
                        final_candidate_stop.tid,
                        final_candidate_stop.rip,
                        final_candidate_stop.rsp,
                        final_candidate_stop.ssp,
                    )
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                raise LiveTraceTransportError(
                    "protected syscall window did not finish"
                ) from exc
        driver.write("FINISH")
        cleanup_evidence = _require_done(
            driver,
            decoder_seal_sha256=(
                None
                if decoder_seal is None
                else decoder_seal.seal_sha256
            ),
        )
        attest_launcher(plan)
        return LiveTraceTransportResult(
            verdict=verdict,
            supervisor_credentials=supervisor_credentials,
            candidate_credentials=snapshot_a.credentials,
            outer_call_transition=outer_call_transition,
            object_seal=object_seal,
            environment_seal=environment_seal,
            startup_transition=startup_transition,
            main_entry_anchor=main_entry_anchor,
            decoder_root_anchor=decoder_root_anchor,
            decoder_root_object_seal=decoder_root_object_seal,
            decoder_root_environment_seal=decoder_root_environment_seal,
            runtime_resolver_candidate_inventory=(
                runtime_resolver_candidate_inventory
            ),
            ordinary_plt_slot_census=ordinary_plt_slot_census,
            pre_root_interposition_inventory=pre_root_interposition_inventory,
            dynamic_plt_slot_plan_inventory=dynamic_plt_slot_plan_inventory,
            dynamic_plt_live_bridge_result=dynamic_plt_live_bridge_result,
            ordinary_plt_slot_protection_plan=(
                ordinary_plt_slot_protection_plan_result
            ),
            ordinary_plt_slot_immutability_evidence=(
                ordinary_plt_slot_immutability_evidence
            ),
            runtime_relocation_state=runtime_relocation_state,
            decoder_seal=decoder_seal,
            decoder_libc_main_call=decoder_libc_main_call,
            trusted_entry_transition=entry,
            final_candidate_stop=final_candidate_stop,
            collector_snapshot=collector_snapshot,
            collector_root_transition=collector_root_transition,
            collector_startup_transitions=collector_startup_transitions,
            collector_replay_evidence=collector_replay_evidence,
            collector_transcript_sha256=collector_transcript_sha256,
            zero_syscall_session_contract=zero_syscall_session_contract,
            zero_syscall_session_inputs=effective_zero_session_inputs,
            zero_syscall_parent_pid=(
                None
                if zero_syscall_parent_identity is None
                else zero_syscall_parent_identity[0]
            ),
            zero_syscall_parent_start_time_ticks=(
                None
                if zero_syscall_parent_identity is None
                else zero_syscall_parent_identity[1]
            ),
            startup_syscall_policy=startup_syscall_policy,
            startup_syscall_result=startup_syscall_result,
            bootstrap_syscall_count=bootstrap_syscall_count,
            bootstrap_syscall_sequence_live_observed=(
                bootstrap_syscall_count == _BOOTSTRAP_SYSCALLS
            ),
            bootstrap_syscall_sites_bound=False,
            startup_syscall_sequence_live_observed=(
                startup_syscall_result is not None
            ),
            protected_no_syscall_window_live_observed=(
                startup_syscall_result is not None
            ),
            collector_max_steps=(
                effective_collector_max_steps
                if collector_snapshot is not None
                else 0
            ),
            cleanup_evidence=cleanup_evidence,
        )
    except BaseException as exc:
        driver.abort()
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        if isinstance(exc, LiveTraceTransportError):
            raise
        if isinstance(
            exc,
            (
                LiveParentError,
                TypeError,
                ValueError,
                RuntimeError,
                OSError,
                EOFError,
            ),
        ):
            raise LiveTraceTransportError(str(exc)) from exc
        raise LiveTraceTransportError(
            f"unexpected live transport fault: {type(exc).__name__}"
        ) from exc
