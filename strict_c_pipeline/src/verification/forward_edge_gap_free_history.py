"""Pure Phase-1D5B schema contract for future branch-history evidence.

This module deliberately owns no pidfd, ptrace operation, ``/proc`` read, or
verifier verdict.  It defines the bounded, object-relative policy and the
alternating pre-resume/post-stop state machine that a future protocol-v6 live
parent must satisfy.  Its inputs remain caller-supplied model records, so a
completed session validates the schema only: it is not gap-free live history,
F6, admission, reporter, paired-audit, or rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import posixpath
import re
from types import MappingProxyType
from typing import Mapping, NamedTuple, NoReturn

from .forward_edge_live_parent import (
    CodeInstruction,
    ExecutableSegment,
    LiveParentError,
    LiveParentPlan,
    TraceBlock,
)
from .forward_edge_live_object_policy import LiveObjectPolicy
from .forward_edge_object_closure import ET_DYN, ET_EXEC
from .forward_edge_ordered_startup import OrderedStartupPolicy


SCHEMA_VERSION = 2
BACKEND = "phase1d5b-history-prerequisite-x86_64-v2"

# EXITKILL | TRACESYSGOOD | TRACEFORK | TRACEVFORK | TRACECLONE |
# TRACEEXEC | TRACEVFORKDONE | TRACEEXIT | TRACESECCOMP.
PTRACE_OPTION_MASK = 0x1000FF
PTRACE_SINGLEBLOCK = 33
SIGTRAP = 5
TRAP_TRACE = 2
TRAP_TRACE_WAIT_STATUS = 0x057F

MAX_OBJECTS = 64
MAX_BLOCKS = 200_000
MAX_EVENTS = 1_100_000
MAX_BLOCK_BYTES = 4_096
MAX_ATTESTED_BYTES = 128 * 1024 * 1024
MAX_INSTRUCTIONS = 8_000_000
MAX_POLICY_BYTES = 64 * 1024 * 1024

_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_EDGE_KINDS = frozenset({
    "call_direct",
    "call_indirect",
    "jump_direct",
    "jump_indirect",
    "conditional",
    "ret",
    "syscall",
})

_SECCOMP_LAUNCHER_POLICY_BYTES = json.dumps(
    {
        "architecture": "AUDIT_ARCH_X86_64",
        "backend": "phase1d5b-protected-window-reject-syscalls-v2",
        "bootstrap_syscall_support": "pending_not_modeled",
        "expected_trace_action": "SECCOMP_RET_TRACE",
        "ptrace_option_mask": PTRACE_OPTION_MASK,
        "terminal_action": "parent_freeze_pidfd_kill_reap",
        "unexpected_syscall_action": "SECCOMP_RET_KILL_PROCESS",
    },
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
).encode("ascii")
SECCOMP_LAUNCHER_POLICY_SHA256 = hashlib.sha256(
    _SECCOMP_LAUNCHER_POLICY_BYTES
).hexdigest()

_PINNED_LIBC_HELPER_CALL_BYTES = bytes.fromhex("e8c5feffff")
_PINNED_LIBC_MAIN_CALL_BYTES = bytes.fromhex("ffd0")


class GapFreeHistoryError(RuntimeError):
    """History evidence cannot support another protected resume."""


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        raise ValueError(f"{label} must be {'positive ' if positive else ''}uint64")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


def _one_line(value: object, label: str) -> str:
    if (
        type(value) is not str
        or not value
        or len(value.encode("utf-8", "strict")) > 4_096
        or any(character in value for character in ("\x00", "\n", "\r"))
    ):
        raise ValueError(f"{label} must be one bounded nonempty line")
    return value


def _checked_add(value: int, delta: int, label: str) -> int:
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise GapFreeHistoryError(f"{label} exceeds uint64")
    return result


def _is_int64(value: object) -> bool:
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


def _contains_shadow_stack_control(raw: bytes) -> bool:
    """Recognize the bounded CET control encodings this contract forbids.

    The immutable instruction-map builder remains responsible for exact
    instruction boundaries.  This independent raw-byte screen prevents a
    caller from labelling the named INCSSP/RSTORSSP/WRSS family as ordinary
    code.  False positives fail closed.
    """
    legacy_prefixes = frozenset({
        0xF0, 0xF2, 0xF3,
        0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65,
        0x66, 0x67,
    })

    def decoded_prefixes_and_opcode(suffix: bytes) -> tuple[frozenset[int], int]:
        position = 0
        prefixes: set[int] = set()
        while position < len(suffix) and suffix[position] in legacy_prefixes:
            prefixes.add(suffix[position])
            position += 1
        while position < len(suffix) and 0x40 <= suffix[position] <= 0x4F:
            position += 1
        return frozenset(prefixes), position

    for index in range(len(raw)):
        suffix = raw[index:]
        prefixes, position = decoded_prefixes_and_opcode(suffix)
        if position + 2 < len(suffix):
            opcode = suffix[position:position + 2]
            modrm = suffix[position + 2]
            if 0xF3 in prefixes and opcode == b"\x0f\xae" and (
                (modrm >> 3) & 7
            ) in {5, 6}:
                return True
            if 0xF3 in prefixes and opcode == b"\x0f\x01":
                return True
            if (
                0xF3 in prefixes
                and opcode == b"\x0f\x1e"
                and ((modrm >> 3) & 7) == 1
            ):
                return True
        if position + 3 < len(suffix):
            opcode = suffix[position:position + 3]
            if opcode == b"\x0f\x38\xf6":
                return True
            if 0x66 in prefixes and opcode == b"\x0f\x38\xf5":
                return True
    return False


@dataclass(frozen=True, order=True, slots=True)
class HistoryLocation:
    """One ASLR-independent executable location."""

    object_index: int
    virtual_address: int

    def __post_init__(self) -> None:
        if type(self.object_index) is not int or not 0 <= self.object_index < MAX_OBJECTS:
            raise ValueError("history object index exceeds hard capacity")
        _uint64(self.virtual_address, "history virtual address", positive=True)


@dataclass(frozen=True, slots=True)
class HistoryRspTransform:
    """One canonical checked transform from pre-block to post-block RSP."""

    kind: str
    pre_add: int
    alignment: int
    post_add: int

    def __post_init__(self) -> None:
        if type(self.kind) is not str:
            raise ValueError("history RSP transform kind must be an exact string")
        if not _is_int64(self.pre_add) or not _is_int64(self.post_add):
            raise ValueError("history RSP transform additions must fit int64")
        if self.kind == "fixed":
            if (
                self.pre_add != 0
                or type(self.alignment) is not int
                or self.alignment != 1
            ):
                raise ValueError("fixed history RSP transform must be canonical")
        elif self.kind == "align_down":
            if (
                type(self.alignment) is not int
                or not 2 <= self.alignment <= 1 << 63
                or self.alignment & (self.alignment - 1)
            ):
                raise ValueError(
                    "align-down history RSP transform needs power-of-two alignment"
                )
        else:
            raise ValueError("history RSP transform is unsupported")

    @classmethod
    def fixed(cls, delta: int) -> HistoryRspTransform:
        return cls("fixed", 0, 1, delta)

    @classmethod
    def align_down(
        cls,
        *,
        pre_add: int,
        alignment: int,
        post_add: int,
    ) -> HistoryRspTransform:
        return cls("align_down", pre_add, alignment, post_add)

    def canonical_payload(self) -> dict[str, object]:
        return {
            "alignment": self.alignment,
            "kind": self.kind,
            "post_add": self.post_add,
            "pre_add": self.pre_add,
        }

    def apply(self, rsp: int) -> int:
        _uint64(rsp, "history RSP", positive=True)
        if self.kind == "fixed":
            return _checked_add(rsp, self.post_add, "history RSP transition")
        if self.kind != "align_down":
            raise GapFreeHistoryError("history RSP transform kind became stale")
        adjusted = _checked_add(
            rsp,
            self.pre_add,
            "history RSP pre-alignment transition",
        )
        aligned = adjusted & -self.alignment
        if aligned == 0:
            raise GapFreeHistoryError(
                "history RSP alignment produced a nonpositive stack pointer"
            )
        return _checked_add(
            aligned,
            self.post_add,
            "history RSP post-alignment transition",
        )


@dataclass(frozen=True, slots=True)
class HistoryBlock:
    """One independently decoded branch segment in a held closure object."""

    location: HistoryLocation
    raw_bytes: bytes
    instruction_count: int
    edge_kind: str
    rsp_transform: HistoryRspTransform
    fallthrough: HistoryLocation | None = None
    direct_target: HistoryLocation | None = None
    milestone: str = "none"
    terminator_offset: int = 0
    byte_sha256: str = field(init=False, compare=True)

    def __post_init__(self) -> None:
        if type(self.location) is not HistoryLocation:
            raise ValueError("history block location has the wrong exact type")
        if (
            type(self.raw_bytes) is not bytes
            or not 1 <= len(self.raw_bytes) <= MAX_BLOCK_BYTES
        ):
            raise ValueError("history block bytes exceed hard capacity")
        if _contains_shadow_stack_control(self.raw_bytes):
            raise ValueError("history block contains shadow-stack control")
        if self.location.virtual_address > _UINT64_MAX - len(self.raw_bytes):
            raise ValueError("history block span exceeds uint64")
        if (
            type(self.instruction_count) is not int
            or not 1 <= self.instruction_count <= MAX_INSTRUCTIONS
            or self.instruction_count > len(self.raw_bytes)
        ):
            raise ValueError("history instruction count exceeds bytes or hard capacity")
        if type(self.edge_kind) is not str or self.edge_kind not in _EDGE_KINDS:
            raise ValueError("history edge kind is unsupported")
        if (
            type(self.terminator_offset) is not int
            or not 0 <= self.terminator_offset < len(self.raw_bytes)
        ):
            raise ValueError("history terminator offset is outside block bytes")
        if type(self.rsp_transform) is not HistoryRspTransform:
            raise ValueError("history block needs one exact RSP transform")
        if self.fallthrough is not None and type(self.fallthrough) is not HistoryLocation:
            raise ValueError("history fallthrough has the wrong exact type")
        if self.direct_target is not None and type(self.direct_target) is not HistoryLocation:
            raise ValueError("history direct target has the wrong exact type")
        if self.edge_kind in {"call_direct", "conditional"}:
            if self.fallthrough is None or self.direct_target is None:
                raise ValueError("direct call/conditional needs both successors")
        elif self.edge_kind == "call_indirect":
            if self.fallthrough is None or self.direct_target is not None:
                raise ValueError("indirect call needs only a fallthrough")
        elif self.edge_kind == "jump_direct":
            if self.direct_target is None or self.fallthrough is not None:
                raise ValueError("direct jump needs only a direct target")
        elif self.edge_kind in {"jump_indirect", "ret"}:
            if self.direct_target is not None or self.fallthrough is not None:
                raise ValueError("indirect jump/RET cannot pin a static successor")
        elif self.edge_kind == "syscall":
            if self.fallthrough is None or self.direct_target is not None:
                raise ValueError("syscall block needs only a fallthrough")
        _one_line(self.milestone, "history milestone")
        object.__setattr__(
            self,
            "byte_sha256",
            hashlib.sha256(self.raw_bytes).hexdigest(),
        )

    @property
    def end_virtual_address(self) -> int:
        return self.location.virtual_address + len(self.raw_bytes)

    def canonical_payload(self) -> dict[str, object]:
        def location(value: HistoryLocation | None) -> list[int] | None:
            return None if value is None else [value.object_index, value.virtual_address]

        return {
            "byte_sha256": self.byte_sha256,
            "edge_kind": self.edge_kind,
            "fallthrough": location(self.fallthrough),
            "instruction_count": self.instruction_count,
            "location": location(self.location),
            "milestone": self.milestone,
            "raw_bytes": self.raw_bytes.hex(),
            "rsp_transform": self.rsp_transform.canonical_payload(),
            "terminator_offset": self.terminator_offset,
            "direct_target": location(self.direct_target),
        }

    def transformed_rsp(self, rsp: int) -> int:
        """Apply this block's exact checked ordinary-stack transform."""
        return self.rsp_transform.apply(rsp)


def _clone_history_location(location: HistoryLocation) -> HistoryLocation:
    """Return one exact, session-owned executable location."""
    if type(location) is not HistoryLocation:
        raise ValueError("history nested location has the wrong exact type")
    return HistoryLocation(location.object_index, location.virtual_address)


def _clone_history_block(block: HistoryBlock) -> HistoryBlock:
    """Validate and deep-clone one frozen instruction block."""
    if type(block) is not HistoryBlock:
        raise ValueError("history block has the wrong exact type")
    transform = block.rsp_transform
    if type(transform) is not HistoryRspTransform:
        raise ValueError("history block RSP transform has the wrong exact type")
    replay_transform = HistoryRspTransform(
        kind=transform.kind,
        pre_add=transform.pre_add,
        alignment=transform.alignment,
        post_add=transform.post_add,
    )
    if replay_transform != transform:
        raise ValueError("history block RSP transform is stale")

    replay = HistoryBlock(
        location=_clone_history_location(block.location),
        raw_bytes=bytes(block.raw_bytes),
        instruction_count=block.instruction_count,
        edge_kind=block.edge_kind,
        rsp_transform=replay_transform,
        fallthrough=(
            None
            if block.fallthrough is None
            else _clone_history_location(block.fallthrough)
        ),
        direct_target=(
            None
            if block.direct_target is None
            else _clone_history_location(block.direct_target)
        ),
        milestone=block.milestone,
        terminator_offset=block.terminator_offset,
    )
    if replay != block:
        raise ValueError("history block canonical fields are stale")
    return replay


class _HistoryLocationSnapshot(NamedTuple):
    """Tuple-backed object-relative location owned by one session."""

    object_index: int
    virtual_address: int


class _HistoryRspTransformSnapshot(NamedTuple):
    """Tuple-backed stack transform owned by one session."""

    kind: str
    pre_add: int
    alignment: int
    post_add: int

    def apply(self, rsp: int) -> int:
        _uint64(rsp, "history RSP", positive=True)
        if self.kind == "fixed":
            return _checked_add(rsp, self.post_add, "history RSP transition")
        adjusted = _checked_add(
            rsp,
            self.pre_add,
            "history RSP pre-alignment transition",
        )
        aligned = adjusted & -self.alignment
        if aligned == 0:
            raise GapFreeHistoryError(
                "history RSP alignment produced a nonpositive stack pointer"
            )
        return _checked_add(
            aligned,
            self.post_add,
            "history RSP post-alignment transition",
        )


class _HistoryBlockSnapshot(NamedTuple):
    """Tuple-backed decoded block owned by one session."""

    location: _HistoryLocationSnapshot
    raw_bytes: bytes
    instruction_count: int
    edge_kind: str
    rsp_transform: _HistoryRspTransformSnapshot
    fallthrough: _HistoryLocationSnapshot | None
    direct_target: _HistoryLocationSnapshot | None
    milestone: str
    terminator_offset: int
    byte_sha256: str

    @property
    def end_virtual_address(self) -> int:
        return self.location.virtual_address + len(self.raw_bytes)

    def transformed_rsp(self, rsp: int) -> int:
        return self.rsp_transform.apply(rsp)


def _snapshot_history_location(
    location: HistoryLocation,
) -> _HistoryLocationSnapshot:
    return _HistoryLocationSnapshot(location.object_index, location.virtual_address)


def _snapshot_history_block(block: HistoryBlock) -> _HistoryBlockSnapshot:
    transform = block.rsp_transform
    return _HistoryBlockSnapshot(
        location=_snapshot_history_location(block.location),
        raw_bytes=block.raw_bytes,
        instruction_count=block.instruction_count,
        edge_kind=block.edge_kind,
        rsp_transform=_HistoryRspTransformSnapshot(
            transform.kind,
            transform.pre_add,
            transform.alignment,
            transform.post_add,
        ),
        fallthrough=(
            None
            if block.fallthrough is None
            else _snapshot_history_location(block.fallthrough)
        ),
        direct_target=(
            None
            if block.direct_target is None
            else _snapshot_history_location(block.direct_target)
        ),
        milestone=block.milestone,
        terminator_offset=block.terminator_offset,
        byte_sha256=block.byte_sha256,
    )


def _replay_history_block(block: HistoryBlock) -> None:
    """Reconstruct one frozen block so post-mint mutation cannot be rehashed."""
    _clone_history_block(block)


def _dependency_tables(
    live_object_policy: LiveObjectPolicy,
    ordered_startup_policy: OrderedStartupPolicy,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if type(live_object_policy) is not LiveObjectPolicy:
        raise TypeError("history requires an exact live-object policy")
    if type(ordered_startup_policy) is not OrderedStartupPolicy:
        raise TypeError("history requires an exact ordered-startup policy")
    live_object_policy.canonical_bytes()
    ordered_startup_policy.canonical_bytes()
    if (
        live_object_policy.image_sha256 != ordered_startup_policy.image_sha256
        or live_object_policy.root_path != ordered_startup_policy.root_path
        or live_object_policy.manifest.objects[0].sha256
        != ordered_startup_policy.root_sha256
    ):
        raise ValueError("history dependency policies disagree on the root object")
    libc_rows = tuple(
        item
        for item in live_object_policy.manifest.objects
        if item.canonical_path == ordered_startup_policy.libc_path
    )
    if len(libc_rows) != 1 or libc_rows[0].sha256 != ordered_startup_policy.libc_sha256:
        raise ValueError("history dependency policies disagree on libc")
    objects = live_object_policy.manifest.objects
    if not 1 <= len(objects) <= MAX_OBJECTS:
        raise ValueError("history dependency object table exceeds hard capacity")
    object_paths = tuple(item.canonical_path for item in objects)
    object_sha256s = tuple(item.sha256 for item in objects)
    object_elf_types = tuple(
        "ET_EXEC" if item.elf_type == ET_EXEC else "ET_DYN"
        if item.elf_type == ET_DYN else "unsupported"
        for item in objects
    )
    if "unsupported" in object_elf_types:
        raise ValueError("history dependency object table has an unsupported ELF type")
    return object_paths, object_sha256s, object_elf_types


def _instruction_map_digest(
    object_paths: tuple[str, ...],
    object_sha256s: tuple[str, ...],
    object_elf_types: tuple[str, ...],
    blocks: tuple[HistoryBlock, ...],
) -> str:
    """Hash canonical rows incrementally without materializing a huge JSON map."""
    hasher = hashlib.sha256(b"cmodels-phase1d5b-declared-map-v2\0")
    encoded_bytes = 0
    rows: tuple[dict[str, object], ...] = tuple(
        {
            "elf_type": elf_type,
            "index": index,
            "path": path,
            "sha256": sha256,
        }
        for index, (path, sha256, elf_type) in enumerate(
            zip(object_paths, object_sha256s, object_elf_types, strict=True)
        )
    )
    for kind, values in (("object", rows), ("block", blocks)):
        for value in values:
            payload = value if kind == "object" else value.canonical_payload()
            encoded = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
            encoded_bytes += len(encoded) + len(kind) + 2
            if encoded_bytes > MAX_POLICY_BYTES:
                raise ValueError("history instruction map exceeds hard byte capacity")
            hasher.update(kind.encode("ascii") + b"\0" + encoded + b"\n")
    return hasher.hexdigest()


def _span_is_executable(
    live_object_policy: LiveObjectPolicy,
    location: HistoryLocation,
    size: int,
) -> bool:
    if type(size) is not int or size <= 0:
        return False
    objects = live_object_policy.manifest.objects
    if location.object_index >= len(objects):
        return False
    end = location.virtual_address + size
    if end > _UINT64_MAX:
        return False
    return any(
        segment.virtual_address <= location.virtual_address
        and end <= segment.virtual_address + segment.file_size
        for segment in objects[location.object_index].executable_segments
    )


def _live_parent_containers_are_exact(plan: LiveParentPlan) -> bool:
    """Reassert immutable plan container types without reopening held files."""
    return (
        type(plan.trusted_ranges) is tuple
        and all(
            type(span) is tuple
            and len(span) == 2
            and all(type(value) is int for value in span)
            for span in plan.trusted_ranges
        )
        and type(plan.executable_segments) is tuple
        and all(type(item) is ExecutableSegment for item in plan.executable_segments)
        and type(plan.code_instructions) is tuple
        and all(type(item) is CodeInstruction for item in plan.code_instructions)
        and type(plan.indirect_target_rips) is tuple
        and all(type(item) is int for item in plan.indirect_target_rips)
        and type(plan.blocks) is tuple
        and all(type(item) is TraceBlock for item in plan.blocks)
    )


@dataclass(frozen=True, slots=True, init=False)
class GapFreeHistoryPolicy:
    """Dependency-bound declarative branch-history schema policy."""

    live_object_policy_sha256: str
    ordered_startup_policy_sha256: str
    live_parent_plan_sha256: str
    seccomp_launcher_policy_sha256: str
    object_paths: tuple[str, ...]
    object_sha256s: tuple[str, ...]
    object_elf_types: tuple[str, ...]
    blocks: tuple[HistoryBlock, ...]
    entry: HistoryLocation
    startup_root_return: HistoryLocation
    libc_helper_call_block: HistoryLocation
    libc_main_call_block: HistoryLocation
    caller_wrapper_call_block: HistoryLocation
    protected_call: HistoryLocation
    protected_target: HistoryLocation
    terminal: HistoryLocation
    required_outer_returns: tuple[HistoryLocation, ...]
    required_milestone: HistoryLocation
    indirect_targets: tuple[HistoryLocation, ...]
    candidate_locations: tuple[HistoryLocation, ...]
    candidate_indirect_targets: tuple[HistoryLocation, ...]
    candidate_max_steps: int
    candidate_max_attested_bytes: int
    candidate_max_instructions: int
    ptrace_option_mask: int
    syscall_policy: str
    signal_policy: str
    max_events: int
    max_attested_bytes: int
    max_instructions: int
    instruction_map_sha256: str
    policy_sha256: str
    schema_version: int
    backend: str
    non_authoritative: bool
    declarative_instruction_map: bool
    _live_object_policy: LiveObjectPolicy = field(repr=False, compare=False)
    _ordered_startup_policy: OrderedStartupPolicy = field(repr=False, compare=False)
    _live_parent_plan: LiveParentPlan = field(repr=False, compare=False)
    _minted_instruction_map_sha256: str = field(repr=False, compare=False)
    _minted_policy_sha256: str = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        live_object_policy: LiveObjectPolicy,
        ordered_startup_policy: OrderedStartupPolicy,
        live_parent_plan: LiveParentPlan,
        object_paths: tuple[str, ...],
        object_sha256s: tuple[str, ...],
        object_elf_types: tuple[str, ...],
        blocks: tuple[HistoryBlock, ...],
        entry: HistoryLocation,
        startup_root_return: HistoryLocation,
        libc_helper_call_block: HistoryLocation,
        libc_main_call_block: HistoryLocation,
        caller_wrapper_call_block: HistoryLocation,
        protected_call: HistoryLocation,
        protected_target: HistoryLocation,
        terminal: HistoryLocation,
        required_outer_returns: tuple[HistoryLocation, ...],
        required_milestone: HistoryLocation,
        indirect_targets: tuple[HistoryLocation, ...],
        candidate_locations: tuple[HistoryLocation, ...],
        candidate_indirect_targets: tuple[HistoryLocation, ...],
        candidate_max_steps: int,
        candidate_max_attested_bytes: int,
        candidate_max_instructions: int,
        max_events: int,
        max_attested_bytes: int,
        max_instructions: int,
        instruction_map_sha256: str,
        policy_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("GapFreeHistoryPolicy is minted by its builder")
        arguments = locals()
        values = {
            "live_object_policy_sha256": live_object_policy.policy_sha256,
            "ordered_startup_policy_sha256": ordered_startup_policy.policy_sha256,
            "live_parent_plan_sha256": live_parent_plan.plan_sha256,
            "seccomp_launcher_policy_sha256": SECCOMP_LAUNCHER_POLICY_SHA256,
            **{
                name: arguments[name]
                for name in (
                    "object_paths",
                    "object_sha256s",
                    "object_elf_types",
                    "blocks",
                    "entry",
                    "startup_root_return",
                    "libc_helper_call_block",
                    "libc_main_call_block",
                    "caller_wrapper_call_block",
                    "protected_call",
                    "protected_target",
                    "terminal",
                    "required_outer_returns",
                    "required_milestone",
                    "indirect_targets",
                    "candidate_locations",
                    "candidate_indirect_targets",
                    "candidate_max_steps",
                    "candidate_max_attested_bytes",
                    "candidate_max_instructions",
                    "max_events",
                    "max_attested_bytes",
                    "max_instructions",
                    "instruction_map_sha256",
                    "policy_sha256",
                )
            },
        }
        for name in (
            "live_object_policy_sha256",
            "ordered_startup_policy_sha256",
            "live_parent_plan_sha256",
            "seccomp_launcher_policy_sha256",
            "object_paths",
            "object_sha256s",
            "object_elf_types",
            "blocks",
            "entry",
            "startup_root_return",
            "libc_helper_call_block",
            "libc_main_call_block",
            "caller_wrapper_call_block",
            "protected_call",
            "protected_target",
            "terminal",
            "required_outer_returns",
            "required_milestone",
            "indirect_targets",
            "candidate_locations",
            "candidate_indirect_targets",
            "candidate_max_steps",
            "candidate_max_attested_bytes",
            "candidate_max_instructions",
            "max_events",
            "max_attested_bytes",
            "max_instructions",
            "instruction_map_sha256",
            "policy_sha256",
        ):
            object.__setattr__(self, name, values[name])
        object.__setattr__(self, "ptrace_option_mask", PTRACE_OPTION_MASK)
        object.__setattr__(self, "syscall_policy", "reject_all")
        object.__setattr__(self, "signal_policy", "reject_all")
        object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        object.__setattr__(self, "backend", BACKEND)
        object.__setattr__(self, "non_authoritative", True)
        object.__setattr__(self, "declarative_instruction_map", True)
        object.__setattr__(self, "_live_object_policy", live_object_policy)
        object.__setattr__(self, "_ordered_startup_policy", ordered_startup_policy)
        object.__setattr__(self, "_live_parent_plan", live_parent_plan)
        object.__setattr__(
            self,
            "_minted_instruction_map_sha256",
            instruction_map_sha256,
        )
        object.__setattr__(self, "_minted_policy_sha256", policy_sha256)
        object.__setattr__(self, "_provenance", token)

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or self.non_authoritative is not True
            or self.declarative_instruction_map is not True
            or type(self.ptrace_option_mask) is not int
            or self.ptrace_option_mask != PTRACE_OPTION_MASK
            or type(self.syscall_policy) is not str
            or self.syscall_policy != "reject_all"
            or type(self.signal_policy) is not str
            or self.signal_policy != "reject_all"
            or self.seccomp_launcher_policy_sha256
            != SECCOMP_LAUNCHER_POLICY_SHA256
            or self.instruction_map_sha256
            != self._minted_instruction_map_sha256
            or self.policy_sha256 != self._minted_policy_sha256
        ):
            raise GapFreeHistoryError("history policy provenance or fixed fields are stale")
        if (
            type(self.object_paths) is not tuple
            or not 1 <= len(self.object_paths) <= MAX_OBJECTS
            or len(set(self.object_paths)) != len(self.object_paths)
            or any(type(value) is not str for value in self.object_paths)
            or type(self.object_sha256s) is not tuple
            or len(self.object_sha256s) != len(self.object_paths)
            or any(
                type(value) is not str or _SHA256_RE.fullmatch(value) is None
                for value in self.object_sha256s
            )
            or type(self.object_elf_types) is not tuple
            or len(self.object_elf_types) != len(self.object_paths)
            or any(
                type(value) is not str or value not in {"ET_EXEC", "ET_DYN"}
                for value in self.object_elf_types
            )
            or self.object_elf_types.count("ET_EXEC") != 1
            or type(self.blocks) is not tuple
            or not 1 <= len(self.blocks) <= MAX_BLOCKS
            or any(type(block) is not HistoryBlock for block in self.blocks)
            or any(
                left.location >= right.location
                for left, right in zip(self.blocks, self.blocks[1:])
            )
            or type(self.required_outer_returns) is not tuple
            or any(
                type(location) is not HistoryLocation
                for location in self.required_outer_returns
            )
            or type(self.indirect_targets) is not tuple
            or self.indirect_targets
            != tuple(sorted(set(self.indirect_targets)))
            or any(
                type(location) is not HistoryLocation
                for location in self.indirect_targets
            )
            or type(self.candidate_locations) is not tuple
            or self.candidate_locations
            != tuple(sorted(set(self.candidate_locations)))
            or any(
                type(location) is not HistoryLocation
                for location in self.candidate_locations
            )
            or type(self.candidate_indirect_targets) is not tuple
            or self.candidate_indirect_targets
            != tuple(sorted(set(self.candidate_indirect_targets)))
            or any(
                type(location) is not HistoryLocation
                for location in self.candidate_indirect_targets
            )
            or type(self.candidate_max_steps) is not int
            or not 1 <= self.candidate_max_steps <= MAX_EVENTS
            or type(self.candidate_max_attested_bytes) is not int
            or not 1
            <= self.candidate_max_attested_bytes
            <= MAX_ATTESTED_BYTES
            or type(self.candidate_max_instructions) is not int
            or not 1 <= self.candidate_max_instructions <= MAX_INSTRUCTIONS
            or type(self.max_events) is not int
            or not 1 <= self.max_events <= MAX_EVENTS
            or type(self.max_attested_bytes) is not int
            or not 1 <= self.max_attested_bytes <= MAX_ATTESTED_BYTES
            or type(self.max_instructions) is not int
            or not 1 <= self.max_instructions <= MAX_INSTRUCTIONS
        ):
            raise GapFreeHistoryError(
                "history policy containers or capacities are stale"
            )
        dependency_tables = _dependency_tables(
            self._live_object_policy,
            self._ordered_startup_policy,
        )
        if (
            dependency_tables
            != (self.object_paths, self.object_sha256s, self.object_elf_types)
            or self.live_object_policy_sha256
            != self._live_object_policy.policy_sha256
            or self.ordered_startup_policy_sha256
            != self._ordered_startup_policy.policy_sha256
            or self.live_parent_plan_sha256
            != self._live_parent_plan.plan_sha256
        ):
            raise GapFreeHistoryError("history dependency binding is stale")
        try:
            if not _live_parent_containers_are_exact(self._live_parent_plan):
                raise TypeError("history live-parent containers are mutable")
            self._live_parent_plan.attest_integrity()
        except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
            raise GapFreeHistoryError("history live-parent plan binding is stale") from exc
        if (
            type(self._live_parent_plan) is not LiveParentPlan
            or type(self._live_object_policy) is not LiveObjectPolicy
            or type(self._ordered_startup_policy) is not OrderedStartupPolicy
            or self._live_parent_plan.live_object_policy is None
            or self._live_parent_plan.ordered_startup_policy is None
            or self._live_parent_plan.live_object_policy.canonical_bytes()
            != self._live_object_policy.canonical_bytes()
            or self._live_parent_plan.ordered_startup_policy.canonical_bytes()
            != self._ordered_startup_policy.canonical_bytes()
        ):
            raise GapFreeHistoryError("history live-parent dependency binding is stale")
        try:
            for block in self.blocks:
                _replay_history_block(block)
        except (AttributeError, TypeError, ValueError) as exc:
            raise GapFreeHistoryError("history instruction block is stale") from exc
        try:
            _replay_v2_anchor_binding(self)
        except (AttributeError, TypeError, ValueError) as exc:
            raise GapFreeHistoryError("history v2 anchor binding is stale") from exc
        payload = _policy_payload(
            live_object_policy_sha256=self.live_object_policy_sha256,
            ordered_startup_policy_sha256=self.ordered_startup_policy_sha256,
            live_parent_plan_sha256=self.live_parent_plan_sha256,
            seccomp_launcher_policy_sha256=self.seccomp_launcher_policy_sha256,
            object_paths=self.object_paths,
            object_sha256s=self.object_sha256s,
            object_elf_types=self.object_elf_types,
            entry=self.entry,
            startup_root_return=self.startup_root_return,
            libc_helper_call_block=self.libc_helper_call_block,
            libc_main_call_block=self.libc_main_call_block,
            caller_wrapper_call_block=self.caller_wrapper_call_block,
            protected_call=self.protected_call,
            protected_target=self.protected_target,
            terminal=self.terminal,
            required_outer_returns=self.required_outer_returns,
            required_milestone=self.required_milestone,
            indirect_targets=self.indirect_targets,
            candidate_locations=self.candidate_locations,
            candidate_indirect_targets=self.candidate_indirect_targets,
            candidate_max_steps=self.candidate_max_steps,
            candidate_max_attested_bytes=self.candidate_max_attested_bytes,
            candidate_max_instructions=self.candidate_max_instructions,
            max_events=self.max_events,
            max_attested_bytes=self.max_attested_bytes,
            max_instructions=self.max_instructions,
            instruction_map_sha256=self.instruction_map_sha256,
        )
        current_map_sha256 = _instruction_map_digest(
            self.object_paths,
            self.object_sha256s,
            self.object_elf_types,
            self.blocks,
        )
        if current_map_sha256 != self.instruction_map_sha256:
            raise GapFreeHistoryError("history instruction-map digest mismatch")
        if hashlib.sha256(payload).hexdigest() != self.policy_sha256:
            raise GapFreeHistoryError("history policy digest mismatch")
        return payload

    def block_at(self, location: HistoryLocation) -> HistoryBlock | None:
        low = 0
        high = len(self.blocks)
        while low < high:
            middle = (low + high) // 2
            if self.blocks[middle].location < location:
                low = middle + 1
            else:
                high = middle
        if low < len(self.blocks) and self.blocks[low].location == location:
            return self.blocks[low]
        return None

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("GapFreeHistoryPolicy cannot be serialized as authority")


def _terminating_block_at(
    blocks: tuple[HistoryBlock, ...],
    *,
    object_index: int,
    terminator_virtual_address: int,
) -> HistoryBlock | None:
    candidates = tuple(
        block
        for block in blocks
        if block.location.object_index == object_index
        and block.location.virtual_address
        <= terminator_virtual_address
        < block.end_virtual_address
        and block.terminator_offset
        == terminator_virtual_address - block.location.virtual_address
    )
    return candidates[0] if len(candidates) == 1 else None


def _matches_plan_direct_call_block(
    block: HistoryBlock | None,
    *,
    plan: LiveParentPlan,
    root_index: int,
    entry_rip: int,
    call_rip: int,
    return_rip: int,
    target_rip: int,
    call_byte_digest: str,
    milestone: str,
) -> bool:
    if block is None or block.location != HistoryLocation(root_index, entry_rip):
        return False
    call_instruction = next(
        (
            instruction
            for instruction in plan.code_instructions
            if instruction.address == call_rip
        ),
        None,
    )
    instructions = tuple(
        instruction
        for instruction in plan.code_instructions
        if entry_rip <= instruction.address < return_rip
    )
    call_bytes = block.raw_bytes[block.terminator_offset:]
    return (
        call_instruction is not None
        and bool(instructions)
        and instructions[0].address == entry_rip
        and instructions[-1].end_rip == return_rip
        and all(
            left.end_rip == right.address
            for left, right in zip(instructions, instructions[1:])
        )
        and block.raw_bytes
        == b"".join(instruction.raw_bytes for instruction in instructions)
        and block.instruction_count == len(instructions)
        and block.edge_kind == "call_direct"
        # The parent plan pins bytes and anchors but does not carry a decoded
        # full-block stack delta for these two outer CALL blocks.  Preserve the
        # builder's declarative affine delta while rejecting alignment outside
        # the one specially modeled process-entry block.
        and block.rsp_transform.kind == "fixed"
        and block.terminator_offset == call_rip - entry_rip
        and call_bytes == call_instruction.raw_bytes
        and hashlib.sha256(call_bytes).hexdigest() == call_byte_digest
        and block.fallthrough == HistoryLocation(root_index, return_rip)
        and block.direct_target == HistoryLocation(root_index, target_rip)
        and block.milestone == milestone
    )


def _matches_pinned_libc_call_block(
    block: HistoryBlock | None,
    *,
    object_index: int,
    call_rip: int,
    return_rip: int,
    call_bytes: bytes,
    edge_kind: str,
    direct_target: HistoryLocation | None,
    milestone: str,
) -> bool:
    """Bind one libc branch block by its immutable terminating CALL suffix.

    SINGLEBLOCK begins at the current basic-block entry, which can precede the
    ordered-startup CALL anchor.  The ordered policy pins the CALL instruction,
    not all earlier instructions in that libc block, so accepting only a
    one-instruction synthetic block would make the real trace impossible.
    """
    if block is None:
        return False
    return (
        block.location.object_index == object_index
        and block.location.virtual_address <= call_rip
        and block.terminator_offset
        == call_rip - block.location.virtual_address
        and block.raw_bytes[block.terminator_offset:] == call_bytes
        and block.end_virtual_address == return_rip
        and block.edge_kind == edge_kind
        and block.rsp_transform == HistoryRspTransform.fixed(-8)
        and block.fallthrough == HistoryLocation(object_index, return_rip)
        and block.direct_target == direct_target
        and block.milestone == milestone
    )


def _matches_plan_candidate_blocks(
    blocks: tuple[HistoryBlock, ...],
    *,
    plan: LiveParentPlan,
    root_index: int,
) -> bool:
    history_by_rip = {
        block.location.virtual_address: block
        for block in blocks
        if block.location.object_index == root_index
    }
    code_index = {
        instruction.address: index
        for index, instruction in enumerate(plan.code_instructions)
    }
    saw_return = False
    for trace_block in plan.blocks:
        block = history_by_rip.get(trace_block.start_rip)
        start_index = code_index.get(trace_block.start_rip)
        if (
            block is None
            or start_index is None
            or trace_block.instruction_count != block.instruction_count
            or trace_block.instruction_count > len(block.raw_bytes)
            or start_index + trace_block.instruction_count
            > len(plan.code_instructions)
        ):
            return False
        instructions = plan.code_instructions[
            start_index:start_index + trace_block.instruction_count
        ]
        if not instructions:
            return False
        expected_fallthrough = (
            None
            if trace_block.fallthrough_rip is None
            else HistoryLocation(root_index, trace_block.fallthrough_rip)
        )
        expected_target = (
            None
            if trace_block.direct_target_rip is None
            else HistoryLocation(root_index, trace_block.direct_target_rip)
        )
        if (
            instructions[0].address != trace_block.start_rip
            or instructions[-1].end_rip != trace_block.end_rip
            or any(
                left.end_rip != right.address
                for left, right in zip(instructions, instructions[1:])
            )
            or block.raw_bytes
            != b"".join(instruction.raw_bytes for instruction in instructions)
            or block.instruction_count != trace_block.instruction_count
            or block.edge_kind != trace_block.edge_kind
            or block.rsp_transform
            != HistoryRspTransform.fixed(trace_block.rsp_delta)
            or block.terminator_offset
            != instructions[-1].address - trace_block.start_rip
            or block.fallthrough != expected_fallthrough
            or block.direct_target != expected_target
            or trace_block.has_shadow_stack_control
            or (
                trace_block.edge_kind == "ret"
                and (
                    instructions[-1].raw_bytes != b"\xc3"
                    or block.milestone != "authenticated_target_return"
                )
            )
        ):
            return False
        saw_return |= trace_block.edge_kind == "ret"
    return saw_return and plan.target_entry_rip in history_by_rip


def _replay_v2_anchor_binding(policy: GapFreeHistoryPolicy) -> None:
    """Fail closed if a minted policy's v2 anchors were later recanonicalized."""
    ordered = policy._ordered_startup_policy
    plan = policy._live_parent_plan
    root_index = policy.object_paths.index(ordered.root_path)
    expected_entry = HistoryLocation(root_index, ordered.root_entry_rip)
    expected_startup_return = HistoryLocation(root_index, ordered.root_return_rip)
    expected_target = HistoryLocation(root_index, plan.target_entry_rip)
    expected_terminal = HistoryLocation(root_index, plan.root_return_rip)
    root_block = policy.block_at(expected_entry)
    libc_index = policy.object_paths.index(ordered.libc_path)
    helper = _terminating_block_at(
        policy.blocks,
        object_index=libc_index,
        terminator_virtual_address=ordered.helper_call_offset,
    )
    main = _terminating_block_at(
        policy.blocks,
        object_index=libc_index,
        terminator_virtual_address=ordered.main_call_offset,
    )
    caller = _terminating_block_at(
        policy.blocks,
        object_index=root_index,
        terminator_virtual_address=plan.caller_call_rip,
    )
    protected = _terminating_block_at(
        policy.blocks,
        object_index=root_index,
        terminator_virtual_address=plan.call_rip,
    )
    helper_return = HistoryLocation(libc_index, ordered.helper_return_offset)
    main_return = HistoryLocation(libc_index, ordered.main_return_offset)
    caller_return = HistoryLocation(root_index, plan.caller_return_rip)
    helper_target = HistoryLocation(
        libc_index,
        ordered.helper_return_offset
        + int.from_bytes(
            _PINNED_LIBC_HELPER_CALL_BYTES[1:],
            "little",
            signed=True,
        ),
    )
    expected_outer_returns = (
        expected_startup_return,
        helper_return,
        main_return,
        caller_return,
    )
    expected_indirect_targets = tuple(sorted({
        HistoryLocation(root_index, address)
        for address in plan.indirect_target_rips
    } | {
        HistoryLocation(libc_index, ordered.libc_start_main_offset),
        HistoryLocation(root_index, plan.caller_rip),
    }))
    expected_candidate_locations = tuple(sorted(
        HistoryLocation(root_index, block.start_rip)
        for block in plan.blocks
    ))
    expected_candidate_indirect_targets = tuple(sorted(
        HistoryLocation(root_index, address)
        for address in plan.indirect_target_rips
    ))
    if (
        policy.entry != expected_entry
        or policy.startup_root_return != expected_startup_return
        or helper is None
        or policy.libc_helper_call_block != helper.location
        or not _matches_pinned_libc_call_block(
            helper,
            object_index=libc_index,
            call_rip=ordered.helper_call_offset,
            return_rip=ordered.helper_return_offset,
            call_bytes=_PINNED_LIBC_HELPER_CALL_BYTES,
            edge_kind="call_direct",
            direct_target=helper_target,
            milestone="libc_helper_call",
        )
        or main is None
        or policy.libc_main_call_block != main.location
        or not _matches_pinned_libc_call_block(
            main,
            object_index=libc_index,
            call_rip=ordered.main_call_offset,
            return_rip=ordered.main_return_offset,
            call_bytes=_PINNED_LIBC_MAIN_CALL_BYTES,
            edge_kind="call_indirect",
            direct_target=None,
            milestone="libc_main_call",
        )
        or policy.caller_wrapper_call_block
        != HistoryLocation(root_index, plan.caller_rip)
        or not _matches_plan_direct_call_block(
            caller,
            plan=plan,
            root_index=root_index,
            entry_rip=plan.caller_rip,
            call_rip=plan.caller_call_rip,
            return_rip=plan.caller_return_rip,
            target_rip=plan.wrapper_rip,
            call_byte_digest=plan.caller_call_byte_digest,
            milestone="caller_wrapper_call",
        )
        or policy.protected_target != expected_target
        or policy.terminal != expected_terminal
        or policy.required_outer_returns != expected_outer_returns
        or policy.indirect_targets != expected_indirect_targets
        or policy.candidate_locations != expected_candidate_locations
        or policy.candidate_indirect_targets
        != expected_candidate_indirect_targets
        or policy.candidate_max_steps != plan.max_steps
        or policy.candidate_max_attested_bytes != plan.max_attested_bytes
        or policy.candidate_max_instructions
        != plan.max_attested_instructions
        or any(
            block.location != expected_entry
            and block.rsp_transform.kind != "fixed"
            for block in policy.blocks
        )
        or any(
            block.edge_kind == "ret"
            and block.raw_bytes[block.terminator_offset:] != b"\xc3"
            for block in policy.blocks
        )
        or root_block is None
        or root_block.raw_bytes != ordered.root_block_bytes
        or root_block.instruction_count != 12
        or root_block.edge_kind != "call_indirect"
        or root_block.rsp_transform
        != HistoryRspTransform.align_down(
            pre_add=8,
            alignment=16,
            post_add=-24,
        )
        or root_block.terminator_offset
        != ordered.root_call_rip - ordered.root_entry_rip
        or root_block.fallthrough != expected_startup_return
        or root_block.direct_target is not None
        or root_block.milestone != "ordered_startup_call"
        or policy.protected_call != HistoryLocation(root_index, plan.wrapper_rip)
        or protected is None
        or policy.required_milestone != protected.location
        or not _matches_plan_direct_call_block(
            protected,
            plan=plan,
            root_index=root_index,
            entry_rip=plan.wrapper_rip,
            call_rip=plan.call_rip,
            return_rip=plan.root_return_rip,
            target_rip=plan.target_entry_rip,
            call_byte_digest=plan.call_byte_digest,
            milestone="protected_target_call",
        )
        or not _matches_plan_candidate_blocks(
            policy.blocks,
            plan=plan,
            root_index=root_index,
        )
        or {
            block.location
            for block in policy.blocks
            if block.location.object_index == root_index
        }
        != {
            expected_entry,
            HistoryLocation(root_index, plan.caller_rip),
            HistoryLocation(root_index, plan.wrapper_rip),
            *(
                HistoryLocation(root_index, block.start_rip)
                for block in plan.blocks
            ),
        }
    ):
        raise GapFreeHistoryError("history v2 anchor binding is stale")


def _policy_payload(
    *,
    live_object_policy_sha256: str,
    ordered_startup_policy_sha256: str,
    live_parent_plan_sha256: str,
    seccomp_launcher_policy_sha256: str,
    object_paths: tuple[str, ...],
    object_sha256s: tuple[str, ...],
    object_elf_types: tuple[str, ...],
    entry: HistoryLocation,
    startup_root_return: HistoryLocation,
    libc_helper_call_block: HistoryLocation,
    libc_main_call_block: HistoryLocation,
    caller_wrapper_call_block: HistoryLocation,
    protected_call: HistoryLocation,
    protected_target: HistoryLocation,
    terminal: HistoryLocation,
    required_outer_returns: tuple[HistoryLocation, ...],
    required_milestone: HistoryLocation,
    indirect_targets: tuple[HistoryLocation, ...],
    candidate_locations: tuple[HistoryLocation, ...],
    candidate_indirect_targets: tuple[HistoryLocation, ...],
    candidate_max_steps: int,
    candidate_max_attested_bytes: int,
    candidate_max_instructions: int,
    max_events: int,
    max_attested_bytes: int,
    max_instructions: int,
    instruction_map_sha256: str,
) -> bytes:
    payload = {
        "backend": BACKEND,
        "candidate_indirect_targets": [
            [item.object_index, item.virtual_address]
            for item in candidate_indirect_targets
        ],
        "candidate_locations": [
            [item.object_index, item.virtual_address]
            for item in candidate_locations
        ],
        "candidate_max_attested_bytes": candidate_max_attested_bytes,
        "candidate_max_instructions": candidate_max_instructions,
        "candidate_max_steps": candidate_max_steps,
        "declarative_instruction_map": True,
        "entry": [entry.object_index, entry.virtual_address],
        "indirect_targets": [
            [item.object_index, item.virtual_address] for item in indirect_targets
        ],
        "instruction_map_sha256": instruction_map_sha256,
        "live_object_policy_sha256": live_object_policy_sha256,
        "live_parent_plan_sha256": live_parent_plan_sha256,
        "libc_helper_call_block": [
            libc_helper_call_block.object_index,
            libc_helper_call_block.virtual_address,
        ],
        "libc_main_call_block": [
            libc_main_call_block.object_index,
            libc_main_call_block.virtual_address,
        ],
        "max_attested_bytes": max_attested_bytes,
        "max_events": max_events,
        "max_instructions": max_instructions,
        "non_authoritative": True,
        "object_paths": list(object_paths),
        "object_sha256s": list(object_sha256s),
        "object_elf_types": list(object_elf_types),
        "ordered_startup_policy_sha256": ordered_startup_policy_sha256,
        "ptrace_option_mask": PTRACE_OPTION_MASK,
        "caller_wrapper_call_block": [
            caller_wrapper_call_block.object_index,
            caller_wrapper_call_block.virtual_address,
        ],
        "protected_call": [
            protected_call.object_index,
            protected_call.virtual_address,
        ],
        "protected_target": [
            protected_target.object_index,
            protected_target.virtual_address,
        ],
        "required_milestone": [
            required_milestone.object_index,
            required_milestone.virtual_address,
        ],
        "required_outer_returns": [
            [item.object_index, item.virtual_address]
            for item in required_outer_returns
        ],
        "schema_version": SCHEMA_VERSION,
        "seccomp_launcher_policy_sha256": seccomp_launcher_policy_sha256,
        "signal_policy": "reject_all",
        "startup_root_return": [
            startup_root_return.object_index,
            startup_root_return.virtual_address,
        ],
        "syscall_policy": "reject_all",
        "terminal": [terminal.object_index, terminal.virtual_address],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > MAX_POLICY_BYTES:
        raise ValueError("history policy exceeds hard byte capacity")
    return encoded


def mint_gap_free_history_policy(
    *,
    live_object_policy: LiveObjectPolicy,
    ordered_startup_policy: OrderedStartupPolicy,
    live_parent_plan: LiveParentPlan,
    blocks: tuple[HistoryBlock, ...],
    entry: HistoryLocation,
    terminal: HistoryLocation,
    required_milestone: HistoryLocation,
    indirect_targets: tuple[HistoryLocation, ...] = (),
    max_events: int = MAX_EVENTS,
    max_attested_bytes: int = MAX_ATTESTED_BYTES,
    max_instructions: int = MAX_INSTRUCTIONS,
) -> GapFreeHistoryPolicy:
    """Validate dependencies and mint one non-authoritative schema policy."""
    if type(live_parent_plan) is not LiveParentPlan:
        raise TypeError("history requires an exact live-parent plan")
    if not _live_parent_containers_are_exact(live_parent_plan):
        raise ValueError("history live-parent plan containers are not immutable")
    try:
        live_parent_plan.attest_integrity()
    except (AttributeError, LiveParentError, TypeError, ValueError) as exc:
        raise ValueError("history live-parent plan is forged or stale") from exc
    if (
        live_parent_plan.live_object_policy is None
        or live_parent_plan.ordered_startup_policy is None
        or live_parent_plan.live_object_policy.canonical_bytes()
        != live_object_policy.canonical_bytes()
        or live_parent_plan.ordered_startup_policy.canonical_bytes()
        != ordered_startup_policy.canonical_bytes()
    ):
        raise ValueError("history live-parent plan dependency policies disagree")
    object_paths, object_sha256s, object_elf_types = _dependency_tables(
        live_object_policy,
        ordered_startup_policy,
    )
    if (
        type(object_paths) is not tuple
        or not 1 <= len(object_paths) <= MAX_OBJECTS
        or len(set(object_paths)) != len(object_paths)
        or any(
            type(path) is not str
            or not path.startswith("/")
            or path.startswith("//")
            or path.endswith("/")
            or posixpath.normpath(path) != path
            or len(path.encode("utf-8", "strict")) > 4_096
            or any(character in path for character in ("\x00", "\n", "\r"))
            for path in object_paths
        )
    ):
        raise ValueError("history object paths must be canonical and unique")
    if (
        type(object_sha256s) is not tuple
        or len(object_sha256s) != len(object_paths)
        or any(
            type(value) is not str or _SHA256_RE.fullmatch(value) is None
            for value in object_sha256s
        )
    ):
        raise ValueError("history object digest table is malformed")
    if (
        type(object_elf_types) is not tuple
        or len(object_elf_types) != len(object_paths)
        or object_elf_types.count("ET_EXEC") != 1
        or any(value not in {"ET_EXEC", "ET_DYN"} for value in object_elf_types)
    ):
        raise ValueError("history object ELF-type table is malformed")
    if (
        type(blocks) is not tuple
        or not 1 <= len(blocks) <= MAX_BLOCKS
        or any(type(block) is not HistoryBlock for block in blocks)
        or any(
            left.location >= right.location
            for left, right in zip(blocks, blocks[1:])
        )
    ):
        raise ValueError("history blocks must be exact, unique, and canonical")
    for block in blocks:
        _replay_history_block(block)
    locations = {block.location for block in blocks}
    if any(block.location.object_index >= len(object_sha256s) for block in blocks):
        raise ValueError("history block names an absent object")
    for value, label in (
        (entry, "entry"),
        (terminal, "terminal"),
        (required_milestone, "required milestone"),
    ):
        if type(value) is not HistoryLocation:
            raise ValueError(f"history {label} has the wrong exact type")
        if value.object_index >= len(object_sha256s):
            raise ValueError(f"history {label} names an absent object")
    if entry not in locations:
        raise ValueError("history entry is not a decoded block")
    if required_milestone not in locations:
        raise ValueError("history milestone is not a decoded block")
    milestone_block = next(
        block for block in blocks if block.location == required_milestone
    )
    if milestone_block.milestone == "none":
        raise ValueError("history required milestone lacks semantic identity")
    root_index = object_paths.index(ordered_startup_policy.root_path)
    libc_index = object_paths.index(ordered_startup_policy.libc_path)
    expected_entry = HistoryLocation(
        root_index,
        ordered_startup_policy.root_entry_rip,
    )
    startup_root_return = HistoryLocation(
        root_index,
        ordered_startup_policy.root_return_rip,
    )
    protected_target = HistoryLocation(
        root_index,
        live_parent_plan.target_entry_rip,
    )
    expected_terminal = HistoryLocation(
        root_index,
        live_parent_plan.root_return_rip,
    )
    expected_libc_start = HistoryLocation(
        libc_index,
        ordered_startup_policy.libc_start_main_offset,
    )
    entry_block = next(block for block in blocks if block.location == entry)
    if (
        entry != expected_entry
        or terminal != expected_terminal
        or entry_block.raw_bytes != ordered_startup_policy.root_block_bytes
        or entry_block.instruction_count != 12
        or entry_block.edge_kind != "call_indirect"
        or entry_block.rsp_transform
        != HistoryRspTransform.align_down(
            pre_add=8,
            alignment=16,
            post_add=-24,
        )
        or entry_block.terminator_offset
        != ordered_startup_policy.root_call_rip
        - ordered_startup_policy.root_entry_rip
        or entry_block.fallthrough != startup_root_return
        or entry_block.direct_target is not None
        or entry_block.milestone != "ordered_startup_call"
    ):
        raise ValueError(
            "history root entry transform or protected terminal anchors differ"
        )
    helper_call_block = _terminating_block_at(
        blocks,
        object_index=libc_index,
        terminator_virtual_address=ordered_startup_policy.helper_call_offset,
    )
    main_call_block = _terminating_block_at(
        blocks,
        object_index=libc_index,
        terminator_virtual_address=ordered_startup_policy.main_call_offset,
    )
    caller_call_block = _terminating_block_at(
        blocks,
        object_index=root_index,
        terminator_virtual_address=live_parent_plan.caller_call_rip,
    )
    protected_call_block = _terminating_block_at(
        blocks,
        object_index=root_index,
        terminator_virtual_address=live_parent_plan.call_rip,
    )
    if any(
        block is None
        for block in (
            helper_call_block,
            main_call_block,
            caller_call_block,
            protected_call_block,
        )
    ):
        raise ValueError("history mandatory CALL block is missing or ambiguous")
    assert helper_call_block is not None
    assert main_call_block is not None
    assert caller_call_block is not None
    assert protected_call_block is not None
    protected_call = protected_call_block.location
    helper_return = HistoryLocation(
        libc_index,
        ordered_startup_policy.helper_return_offset,
    )
    main_return = HistoryLocation(
        libc_index,
        ordered_startup_policy.main_return_offset,
    )
    caller_return = HistoryLocation(
        root_index,
        live_parent_plan.caller_return_rip,
    )
    required_outer_returns = (
        startup_root_return,
        helper_return,
        main_return,
        caller_return,
    )
    if required_milestone != protected_call:
        raise ValueError("history milestone must be the protected CALL block")
    if type(indirect_targets) is not tuple or (
        indirect_targets != tuple(sorted(set(indirect_targets)))
        or any(
            type(item) is not HistoryLocation or item not in locations
            for item in indirect_targets
        )
    ):
        raise ValueError("history indirect targets are not canonical blocks")
    expected_main_entry = HistoryLocation(root_index, live_parent_plan.caller_rip)
    expected_indirect_targets = tuple(sorted({
        HistoryLocation(root_index, address)
        for address in live_parent_plan.indirect_target_rips
    } | {expected_libc_start, expected_main_entry}))
    if indirect_targets != expected_indirect_targets:
        raise ValueError("history indirect targets differ from exact dependencies")
    candidate_locations = tuple(sorted(
        HistoryLocation(root_index, block.start_rip)
        for block in live_parent_plan.blocks
    ))
    candidate_indirect_targets = tuple(sorted(
        HistoryLocation(root_index, address)
        for address in live_parent_plan.indirect_target_rips
    ))
    if any(location not in locations for location in candidate_locations):
        raise ValueError("history candidate locations differ from exact dependencies")
    reserved_returns = {
        startup_root_return: entry,
        helper_return: helper_call_block.location,
        main_return: main_call_block.location,
        caller_return: caller_call_block.location,
        terminal: protected_call,
    }
    for block in blocks:
        if not _span_is_executable(
            live_object_policy,
            block.location,
            len(block.raw_bytes),
        ):
            raise ValueError("history block is outside its object executable span")
        if block.edge_kind == "syscall":
            raise ValueError("reject-all history policy cannot contain a syscall block")
        if block.location != entry and block.rsp_transform.kind != "fixed":
            raise ValueError("only history root entry may align RSP")
        if (
            block.edge_kind == "ret"
            and block.raw_bytes[block.terminator_offset:] != b"\xc3"
        ):
            raise ValueError("history RET terminator must be exact plain C3")
        for successor_name, successor in (
            ("fallthrough", block.fallthrough),
            ("direct target", block.direct_target),
        ):
            if successor in reserved_returns and not (
                block.location == reserved_returns[successor]
                and successor_name == "fallthrough"
                and block.edge_kind in {"call_direct", "call_indirect"}
            ):
                raise ValueError(
                    "history mandatory return is reserved for its anchored CALL"
                )
            if (
                successor is not None
                and successor not in reserved_returns
                and successor not in locations
            ):
                raise ValueError("history successor is outside the pinned code map")
        if block.fallthrough is not None and (
            block.fallthrough.object_index != block.location.object_index
            or block.fallthrough.virtual_address != block.end_virtual_address
        ):
            raise ValueError("history fallthrough differs from decoded block end")
    for location in (
        entry,
        startup_root_return,
        helper_call_block.location,
        helper_return,
        main_call_block.location,
        main_return,
        caller_call_block.location,
        caller_return,
        protected_call,
        protected_target,
        terminal,
        required_milestone,
        *indirect_targets,
    ):
        if not _span_is_executable(live_object_policy, location, 1):
            raise ValueError("history anchor is outside its object executable span")
    for left, right in zip(blocks, blocks[1:]):
        if (
            left.location.object_index == right.location.object_index
            and right.location.virtual_address < left.end_virtual_address
        ):
            raise ValueError("history block spans overlap")
    for value, maximum, label in (
        (max_events, MAX_EVENTS, "event"),
        (max_attested_bytes, MAX_ATTESTED_BYTES, "byte"),
        (max_instructions, MAX_INSTRUCTIONS, "instruction"),
    ):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"history {label} budget exceeds hard capacity")
    raw_bytes = 0
    declared_instructions = 0
    for block in blocks:
        raw_bytes += len(block.raw_bytes)
        declared_instructions += block.instruction_count
        if raw_bytes > MAX_ATTESTED_BYTES:
            raise ValueError("history declared bytes exceed hard capacity")
        if declared_instructions > MAX_INSTRUCTIONS:
            raise ValueError("history declared instructions exceed hard capacity")
    instruction_map_sha256 = _instruction_map_digest(
        object_paths,
        object_sha256s,
        object_elf_types,
        blocks,
    )
    payload = _policy_payload(
        live_object_policy_sha256=live_object_policy.policy_sha256,
        ordered_startup_policy_sha256=ordered_startup_policy.policy_sha256,
        live_parent_plan_sha256=live_parent_plan.plan_sha256,
        seccomp_launcher_policy_sha256=SECCOMP_LAUNCHER_POLICY_SHA256,
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        entry=entry,
        startup_root_return=startup_root_return,
        libc_helper_call_block=helper_call_block.location,
        libc_main_call_block=main_call_block.location,
        caller_wrapper_call_block=caller_call_block.location,
        protected_call=protected_call,
        protected_target=protected_target,
        terminal=terminal,
        required_outer_returns=required_outer_returns,
        required_milestone=required_milestone,
        indirect_targets=indirect_targets,
        candidate_locations=candidate_locations,
        candidate_indirect_targets=candidate_indirect_targets,
        candidate_max_steps=live_parent_plan.max_steps,
        candidate_max_attested_bytes=live_parent_plan.max_attested_bytes,
        candidate_max_instructions=live_parent_plan.max_attested_instructions,
        max_events=max_events,
        max_attested_bytes=max_attested_bytes,
        max_instructions=max_instructions,
        instruction_map_sha256=instruction_map_sha256,
    )
    policy = GapFreeHistoryPolicy(
        _TOKEN,
        live_object_policy=live_object_policy,
        ordered_startup_policy=ordered_startup_policy,
        live_parent_plan=live_parent_plan,
        object_paths=object_paths,
        object_sha256s=object_sha256s,
        object_elf_types=object_elf_types,
        blocks=blocks,
        entry=entry,
        startup_root_return=startup_root_return,
        libc_helper_call_block=helper_call_block.location,
        libc_main_call_block=main_call_block.location,
        caller_wrapper_call_block=caller_call_block.location,
        protected_call=protected_call,
        protected_target=protected_target,
        terminal=terminal,
        required_outer_returns=required_outer_returns,
        required_milestone=required_milestone,
        indirect_targets=indirect_targets,
        candidate_locations=candidate_locations,
        candidate_indirect_targets=candidate_indirect_targets,
        candidate_max_steps=live_parent_plan.max_steps,
        candidate_max_attested_bytes=live_parent_plan.max_attested_bytes,
        candidate_max_instructions=live_parent_plan.max_attested_instructions,
        max_events=max_events,
        max_attested_bytes=max_attested_bytes,
        max_instructions=max_instructions,
        instruction_map_sha256=instruction_map_sha256,
        policy_sha256=hashlib.sha256(payload).hexdigest(),
    )
    try:
        policy.canonical_bytes()
    except GapFreeHistoryError as exc:
        raise ValueError("history mandatory anchor binding is invalid") from exc
    return policy


@dataclass(frozen=True, slots=True)
class HistoryRegisters:
    tid: int
    rip: int
    rsp: int
    ssp: int

    def __post_init__(self) -> None:
        _uint64(self.tid, "history TID", positive=True)
        for value, label in (
            (self.rip, "RIP"),
            (self.rsp, "RSP"),
            (self.ssp, "SSP"),
        ):
            _uint64(value, f"history {label}", positive=True)


@dataclass(frozen=True, slots=True)
class HistoryResume:
    """One pre-SINGLEBLOCK row.

    ``ordinary_top`` is the logical modeled frame top; it does not claim that
    the slot is physically at ``RSP`` inside a framed function.  A nonzero
    ``ordinary_slot_address`` names the physical effective slot only for RET.
    ``shadow_top`` is the physical value at the current SSP.
    """

    ordinal: int
    registers: HistoryRegisters
    location: HistoryLocation
    live_bytes: bytes
    snapshot_sha256: str
    object_seal_sha256: str
    executable_map_sha256: str
    task_set_sha256: str
    fd_set_sha256: str
    credential_sha256: str
    ordinary_slot_address: int = 0
    ordinary_top: int = 0
    shadow_top: int = 0
    request: int = PTRACE_SINGLEBLOCK
    signal_number: int = 0

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("history resume ordinal must be nonnegative")
        if type(self.registers) is not HistoryRegisters:
            raise ValueError("history resume registers have the wrong exact type")
        if type(self.location) is not HistoryLocation:
            raise ValueError("history resume location has the wrong exact type")
        if type(self.live_bytes) is not bytes or len(self.live_bytes) > MAX_BLOCK_BYTES:
            raise ValueError("history live bytes exceed hard capacity")
        for value, label in (
            (self.snapshot_sha256, "snapshot"),
            (self.object_seal_sha256, "object seal"),
            (self.executable_map_sha256, "executable map"),
            (self.task_set_sha256, "task set"),
            (self.fd_set_sha256, "FD set"),
            (self.credential_sha256, "credential"),
        ):
            _digest(value, f"history {label} digest")
        for value, label in (
            (self.ordinary_slot_address, "ordinary slot address"),
            (self.ordinary_top, "ordinary top"),
            (self.shadow_top, "shadow top"),
        ):
            _uint64(value, f"history {label}")
        if (
            type(self.request) is not int
            or self.request != PTRACE_SINGLEBLOCK
            or type(self.signal_number) is not int
            or self.signal_number != 0
        ):
            raise ValueError("history resume must be signal-free SINGLEBLOCK")


class _HistoryRegistersSnapshot(NamedTuple):
    """Tuple-backed registers owned by one history session."""

    tid: int
    rip: int
    rsp: int
    ssp: int


class _HistoryResumeSnapshot(NamedTuple):
    """Tuple-backed pre-resume row immune to caller mutation callbacks."""

    ordinal: int
    registers: _HistoryRegistersSnapshot
    location: _HistoryLocationSnapshot
    live_bytes: bytes
    snapshot_sha256: str
    object_seal_sha256: str
    executable_map_sha256: str
    task_set_sha256: str
    fd_set_sha256: str
    credential_sha256: str
    ordinary_slot_address: int
    ordinary_top: int
    shadow_top: int
    request: int
    signal_number: int


def _validate_history_registers_snapshot(
    registers: _HistoryRegistersSnapshot,
) -> None:
    if type(registers) is not _HistoryRegistersSnapshot:
        raise ValueError("history owned registers have the wrong exact type")
    _uint64(registers.tid, "history TID", positive=True)
    _uint64(registers.rip, "history RIP", positive=True)
    _uint64(registers.rsp, "history RSP", positive=True)
    _uint64(registers.ssp, "history SSP", positive=True)


def _snapshot_history_registers(
    registers: HistoryRegisters,
    label: str,
) -> _HistoryRegistersSnapshot:
    """Copy exact external registers into immutable session-owned storage."""
    if type(registers) is not HistoryRegisters:
        raise ValueError(f"{label} registers have the wrong exact type")
    values = (
        registers.tid,
        registers.rip,
        registers.rsp,
        registers.ssp,
    )
    snapshot = _HistoryRegistersSnapshot(*values)
    _validate_history_registers_snapshot(snapshot)
    if values != (
        registers.tid,
        registers.rip,
        registers.rsp,
        registers.ssp,
    ):
        raise ValueError(f"{label} registers changed while they were snapshotted")
    return snapshot


def _validate_history_resume_snapshot(resume: _HistoryResumeSnapshot) -> None:
    """Replay every resume invariant on the immutable owned row."""
    if type(resume.ordinal) is not int or resume.ordinal < 0:
        raise ValueError("history resume ordinal must be nonnegative")
    _validate_history_registers_snapshot(resume.registers)
    if (
        type(resume.location) is not _HistoryLocationSnapshot
        or type(resume.location.object_index) is not int
        or not 0 <= resume.location.object_index < MAX_OBJECTS
    ):
        raise ValueError("history resume location has the wrong exact type")
    _uint64(
        resume.location.virtual_address,
        "history virtual address",
        positive=True,
    )
    if type(resume.live_bytes) is not bytes or len(resume.live_bytes) > MAX_BLOCK_BYTES:
        raise ValueError("history live bytes exceed hard capacity")
    for value, label in (
        (resume.snapshot_sha256, "snapshot"),
        (resume.object_seal_sha256, "object seal"),
        (resume.executable_map_sha256, "executable map"),
        (resume.task_set_sha256, "task set"),
        (resume.fd_set_sha256, "FD set"),
        (resume.credential_sha256, "credential"),
    ):
        _digest(value, f"history {label} digest")
    for value, label in (
        (resume.ordinary_slot_address, "ordinary slot address"),
        (resume.ordinary_top, "ordinary top"),
        (resume.shadow_top, "shadow top"),
    ):
        _uint64(value, f"history {label}")
    if (
        type(resume.request) is not int
        or resume.request != PTRACE_SINGLEBLOCK
        or type(resume.signal_number) is not int
        or resume.signal_number != 0
    ):
        raise ValueError("history resume must be signal-free SINGLEBLOCK")


def _snapshot_history_resume(resume: HistoryResume) -> _HistoryResumeSnapshot:
    """Copy one validated external resume row into primitive session storage."""
    if (
        type(resume.registers) is not HistoryRegisters
        or type(resume.location) is not HistoryLocation
    ):
        raise ValueError("history resume nested rows have the wrong exact type")
    snapshot = _HistoryResumeSnapshot(
        resume.ordinal,
        _snapshot_history_registers(resume.registers, "history resume"),
        _HistoryLocationSnapshot(
            resume.location.object_index,
            resume.location.virtual_address,
        ),
        resume.live_bytes,
        resume.snapshot_sha256,
        resume.object_seal_sha256,
        resume.executable_map_sha256,
        resume.task_set_sha256,
        resume.fd_set_sha256,
        resume.credential_sha256,
        resume.ordinary_slot_address,
        resume.ordinary_top,
        resume.shadow_top,
        resume.request,
        resume.signal_number,
    )
    if _event_payload("resume", resume) != _event_payload("resume", snapshot):
        raise ValueError("history resume changed while it was snapshotted")
    return snapshot


@dataclass(frozen=True, slots=True)
class HistoryStop:
    """One post-SINGLEBLOCK row with logical and physical stack evidence.

    ``ordinary_top`` remains the logical modeled frame top.  A nonzero
    ``ordinary_slot_address`` authenticates the physical CALL-written slot;
    no other stop row implies that the logical top resides at current RSP.
    ``shadow_top`` is the physical value exposed at the current SSP.
    """

    ordinal: int
    registers: HistoryRegisters
    snapshot_sha256: str
    object_seal_sha256: str
    executable_map_sha256: str
    task_set_sha256: str
    fd_set_sha256: str
    credential_sha256: str
    ordinary_slot_address: int = 0
    ordinary_top: int = 0
    shadow_top: int = 0
    wait_status: int = TRAP_TRACE_WAIT_STATUS
    stop_class: str = "trap_trace"
    stop_signal: int = SIGTRAP
    ptrace_event: int = 0
    si_code: int = TRAP_TRACE
    si_pid: int = 0
    si_uid: int = 0
    event_msg: int = 0
    syscall_op: int = 0
    syscall_arch: int = 0
    syscall_number: int = 0
    syscall_ip: int = 0
    syscall_sp: int = 0
    syscall_args: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    syscall_return: int = 0
    syscall_error: int = 0
    topology_tid: int = 0
    exit_code: int = 0

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("history stop ordinal must be nonnegative")
        if type(self.registers) is not HistoryRegisters:
            raise ValueError("history stop registers have the wrong exact type")
        for value, label in (
            (self.snapshot_sha256, "snapshot"),
            (self.object_seal_sha256, "object seal"),
            (self.executable_map_sha256, "executable map"),
            (self.task_set_sha256, "task set"),
            (self.fd_set_sha256, "FD set"),
            (self.credential_sha256, "credential"),
        ):
            _digest(value, f"history {label} digest")
        for value, label in (
            (self.ordinary_slot_address, "ordinary slot address"),
            (self.ordinary_top, "ordinary top"),
            (self.shadow_top, "shadow top"),
        ):
            _uint64(value, f"history {label}")
        if type(self.syscall_args) is not tuple or len(self.syscall_args) != 6:
            raise ValueError("history syscall args must contain six values")
        for value in (
            self.wait_status,
            self.stop_signal,
            self.ptrace_event,
            self.si_code,
            self.si_pid,
            self.si_uid,
            self.event_msg,
            self.syscall_op,
            self.syscall_arch,
            self.syscall_number,
            self.syscall_ip,
            self.syscall_sp,
            *self.syscall_args,
            self.syscall_return,
            self.syscall_error,
            self.topology_tid,
            self.exit_code,
        ):
            if type(value) is not int or not -(1 << 63) <= value <= _UINT64_MAX:
                raise ValueError("history stop metadata exceeds bounded integer range")
        _one_line(self.stop_class, "history stop class")


class _HistoryStopSnapshot(NamedTuple):
    """Tuple-backed post-stop row immune to caller mutation callbacks."""

    ordinal: int
    registers: _HistoryRegistersSnapshot
    snapshot_sha256: str
    object_seal_sha256: str
    executable_map_sha256: str
    task_set_sha256: str
    fd_set_sha256: str
    credential_sha256: str
    ordinary_slot_address: int
    ordinary_top: int
    shadow_top: int
    wait_status: int
    stop_class: str
    stop_signal: int
    ptrace_event: int
    si_code: int
    si_pid: int
    si_uid: int
    event_msg: int
    syscall_op: int
    syscall_arch: int
    syscall_number: int
    syscall_ip: int
    syscall_sp: int
    syscall_args: tuple[int, int, int, int, int, int]
    syscall_return: int
    syscall_error: int
    topology_tid: int
    exit_code: int


def _snapshot_history_stop(stop: HistoryStop) -> _HistoryStopSnapshot:
    """Copy one validated external stop row into primitive session storage."""
    if type(stop.registers) is not HistoryRegisters:
        raise ValueError("history stop registers have the wrong exact type")
    snapshot = _HistoryStopSnapshot(
        stop.ordinal,
        _snapshot_history_registers(stop.registers, "history stop"),
        stop.snapshot_sha256,
        stop.object_seal_sha256,
        stop.executable_map_sha256,
        stop.task_set_sha256,
        stop.fd_set_sha256,
        stop.credential_sha256,
        stop.ordinary_slot_address,
        stop.ordinary_top,
        stop.shadow_top,
        stop.wait_status,
        stop.stop_class,
        stop.stop_signal,
        stop.ptrace_event,
        stop.si_code,
        stop.si_pid,
        stop.si_uid,
        stop.event_msg,
        stop.syscall_op,
        stop.syscall_arch,
        stop.syscall_number,
        stop.syscall_ip,
        stop.syscall_sp,
        stop.syscall_args,
        stop.syscall_return,
        stop.syscall_error,
        stop.topology_tid,
        stop.exit_code,
    )
    if _event_payload("stop", stop) != _event_payload("stop", snapshot):
        raise ValueError("history stop changed while it was snapshotted")
    return snapshot


def _validate_history_stop_snapshot(stop: _HistoryStopSnapshot) -> None:
    """Replay every stop invariant on the immutable owned row."""
    if type(stop.ordinal) is not int or stop.ordinal < 0:
        raise ValueError("history stop ordinal must be nonnegative")
    _validate_history_registers_snapshot(stop.registers)
    for value, label in (
        (stop.snapshot_sha256, "snapshot"),
        (stop.object_seal_sha256, "object seal"),
        (stop.executable_map_sha256, "executable map"),
        (stop.task_set_sha256, "task set"),
        (stop.fd_set_sha256, "FD set"),
        (stop.credential_sha256, "credential"),
    ):
        _digest(value, f"history {label} digest")
    for value, label in (
        (stop.ordinary_slot_address, "ordinary slot address"),
        (stop.ordinary_top, "ordinary top"),
        (stop.shadow_top, "shadow top"),
    ):
        _uint64(value, f"history {label}")
    if type(stop.syscall_args) is not tuple or len(stop.syscall_args) != 6:
        raise ValueError("history syscall args must contain six values")
    for value in (
        stop.wait_status,
        stop.stop_signal,
        stop.ptrace_event,
        stop.si_code,
        stop.si_pid,
        stop.si_uid,
        stop.event_msg,
        stop.syscall_op,
        stop.syscall_arch,
        stop.syscall_number,
        stop.syscall_ip,
        stop.syscall_sp,
        *stop.syscall_args,
        stop.syscall_return,
        stop.syscall_error,
        stop.topology_tid,
        stop.exit_code,
    ):
        if type(value) is not int or not -(1 << 63) <= value <= _UINT64_MAX:
            raise ValueError("history stop metadata exceeds bounded integer range")
    _one_line(stop.stop_class, "history stop class")


@dataclass(frozen=True, slots=True)
class HistoryCleanup:
    pidfd_kill: bool
    reaped: bool
    proc_absent: bool
    container_absent: bool
    live_tracees: int

    def __post_init__(self) -> None:
        if any(type(value) is not bool for value in (
            self.pidfd_kill,
            self.reaped,
            self.proc_absent,
            self.container_absent,
        )):
            raise ValueError("history cleanup facts must be booleans")
        if type(self.live_tracees) is not int or self.live_tracees < 0:
            raise ValueError("history live-tracee count must be nonnegative")


class _HistoryCleanupSnapshot(NamedTuple):
    """Tuple-backed cleanup facts owned by one history session."""

    pidfd_kill: bool
    reaped: bool
    proc_absent: bool
    container_absent: bool
    live_tracees: int


def _snapshot_and_validate_history_cleanup(
    cleanup: HistoryCleanup,
) -> _HistoryCleanupSnapshot:
    snapshot = _HistoryCleanupSnapshot(
        cleanup.pidfd_kill,
        cleanup.reaped,
        cleanup.proc_absent,
        cleanup.container_absent,
        cleanup.live_tracees,
    )
    if any(
        type(value) is not bool
        for value in (
            snapshot.pidfd_kill,
            snapshot.reaped,
            snapshot.proc_absent,
            snapshot.container_absent,
        )
    ):
        raise ValueError("history cleanup facts must be booleans")
    if type(snapshot.live_tracees) is not int or snapshot.live_tracees < 0:
        raise ValueError("history live-tracee count must be nonnegative")
    return snapshot


class _HistoryCallFrame(NamedTuple):
    return_rip: int
    rsp_before_call: int
    ssp_before_call: int
    parent: _HistoryCallFrame | None
    depth: int


@dataclass(frozen=True, slots=True, init=False)
class GapFreeHistoryContractResult:
    """Schema-model result with explicit negative live-authority facts."""

    policy_sha256: str
    final_event_sha256: str
    events: int
    attested_bytes: int
    instructions: int
    calls: int
    returns: int
    milestone_ordinal: int
    terminal_return_ordinal: int
    terminal_outer_return_depth: int
    resume_stop_schema_validated: bool
    branch_transition_model_validated: bool
    terminal_return_model_validated: bool
    cleanup_model_validated: bool
    decoder_provenance_bound: bool
    live_collector_provenance_bound: bool
    syscall_confinement_observed: bool
    signal_confinement_observed: bool
    topology_confinement_observed: bool
    executable_map_history_observed: bool
    gap_free_history: bool
    non_authoritative: bool
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        policy_sha256: str,
        final_event_sha256: str,
        events: int,
        attested_bytes: int,
        instructions: int,
        calls: int,
        returns: int,
        milestone_ordinal: int,
        terminal_return_ordinal: int,
        terminal_outer_return_depth: int,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError(
                "GapFreeHistoryContractResult is minted by a completed session"
            )
        _digest(policy_sha256, "history result policy")
        _digest(final_event_sha256, "history result event")
        values = {
            "policy_sha256": policy_sha256,
            "final_event_sha256": final_event_sha256,
            "events": events,
            "attested_bytes": attested_bytes,
            "instructions": instructions,
            "calls": calls,
            "returns": returns,
            "milestone_ordinal": milestone_ordinal,
            "terminal_return_ordinal": terminal_return_ordinal,
            "terminal_outer_return_depth": terminal_outer_return_depth,
        }
        if any(type(value) is not int or value < 0 for value in values.values()
               if type(value) is not str):
            raise ValueError("history result counters must be nonnegative integers")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        for name in (
            "resume_stop_schema_validated",
            "branch_transition_model_validated",
            "terminal_return_model_validated",
            "cleanup_model_validated",
        ):
            object.__setattr__(self, name, True)
        for name in (
            "decoder_provenance_bound",
            "live_collector_provenance_bound",
            "syscall_confinement_observed",
            "signal_confinement_observed",
            "topology_confinement_observed",
            "executable_map_history_observed",
            "gap_free_history",
        ):
            object.__setattr__(self, name, False)
        object.__setattr__(self, "non_authoritative", True)
        object.__setattr__(self, "_provenance", token)

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "GapFreeHistoryContractResult cannot be serialized as authority"
        )


def _event_payload(
    kind: str,
    value: (
        HistoryResume
        | _HistoryResumeSnapshot
        | HistoryStop
        | _HistoryStopSnapshot
    ),
) -> bytes:
    payload: dict[str, object] = {
        "kind": kind,
        "ordinal": value.ordinal,
        "registers": [
            value.registers.tid,
            value.registers.rip,
            value.registers.rsp,
            value.registers.ssp,
        ],
        "snapshot_sha256": value.snapshot_sha256,
        "object_seal_sha256": value.object_seal_sha256,
        "executable_map_sha256": value.executable_map_sha256,
        "task_set_sha256": value.task_set_sha256,
        "fd_set_sha256": value.fd_set_sha256,
        "credential_sha256": value.credential_sha256,
        "ordinary_slot_address": value.ordinary_slot_address,
        "ordinary_top": value.ordinary_top,
        "shadow_top": value.shadow_top,
    }
    if type(value) in {HistoryResume, _HistoryResumeSnapshot}:
        payload.update({
            "location": [value.location.object_index, value.location.virtual_address],
            "live_bytes": value.live_bytes.hex(),
            "request": value.request,
            "signal_number": value.signal_number,
        })
    else:
        payload.update({
            "event_msg": value.event_msg,
            "exit_code": value.exit_code,
            "ptrace_event": value.ptrace_event,
            "si_code": value.si_code,
            "si_pid": value.si_pid,
            "si_uid": value.si_uid,
            "stop_class": value.stop_class,
            "stop_signal": value.stop_signal,
            "syscall_arch": value.syscall_arch,
            "syscall_args": list(value.syscall_args),
            "syscall_error": value.syscall_error,
            "syscall_ip": value.syscall_ip,
            "syscall_number": value.syscall_number,
            "syscall_op": value.syscall_op,
            "syscall_return": value.syscall_return,
            "syscall_sp": value.syscall_sp,
            "topology_tid": value.topology_tid,
            "wait_status": value.wait_status,
        })
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


class _HistorySessionPolicySnapshot(NamedTuple):
    """Immutable policy-derived configuration for one transcript session."""

    blocks: tuple[_HistoryBlockSnapshot, ...]
    block_index: Mapping[_HistoryLocationSnapshot, _HistoryBlockSnapshot]
    entry: _HistoryLocationSnapshot
    terminal: _HistoryLocationSnapshot
    required_milestone: _HistoryLocationSnapshot
    libc_main_call_block: _HistoryLocationSnapshot
    caller_wrapper_call_block: _HistoryLocationSnapshot
    protected_call: _HistoryLocationSnapshot
    required_outer_returns: tuple[_HistoryLocationSnapshot, ...]
    max_events: int
    max_attested_bytes: int
    max_instructions: int
    startup_target_rip: int
    main_target_rip: int
    candidate_locations: frozenset[_HistoryLocationSnapshot]
    candidate_indirect_target_rips: frozenset[int]
    candidate_max_steps: int
    candidate_max_attested_bytes: int
    candidate_max_instructions: int


class _HistorySessionConfig(NamedTuple):
    """Immutable runtime identity and seal inputs for one history session."""

    policy_sha256: str
    instruction_map_sha256: str
    tid: int
    load_biases: tuple[int, ...]
    digests: tuple[str, ...]


def _history_session_config_seal(
    config: _HistorySessionConfig,
) -> tuple[object, ...]:
    """Return the primitive values that must remain fixed for one session."""
    return (
        config.policy_sha256,
        config.instruction_map_sha256,
        config.tid,
        config.load_biases,
        config.digests,
        id(config.load_biases),
        id(config.digests),
    )


def _history_policy_hot_state(
    policy: GapFreeHistoryPolicy,
) -> tuple[object, ...]:
    """Capture fixed source-policy fields without scanning its block graph."""
    def location(value: HistoryLocation) -> tuple[int, int, int]:
        return (value.object_index, value.virtual_address, id(value))

    return (
        policy.policy_sha256,
        policy._minted_policy_sha256,
        policy.instruction_map_sha256,
        policy._minted_instruction_map_sha256,
        policy.live_object_policy_sha256,
        policy.ordered_startup_policy_sha256,
        policy.live_parent_plan_sha256,
        policy.seccomp_launcher_policy_sha256,
        policy.candidate_max_steps,
        policy.candidate_max_attested_bytes,
        policy.candidate_max_instructions,
        policy.max_events,
        policy.max_attested_bytes,
        policy.max_instructions,
        policy.ptrace_option_mask,
        policy.syscall_policy,
        policy.signal_policy,
        policy.schema_version,
        policy.backend,
        policy.non_authoritative,
        policy.declarative_instruction_map,
        location(policy.entry),
        location(policy.terminal),
        location(policy.required_milestone),
        location(policy.protected_call),
        id(policy.object_paths),
        id(policy.object_sha256s),
        id(policy.object_elf_types),
        id(policy.blocks),
        id(policy.required_outer_returns),
        id(policy.indirect_targets),
        id(policy.candidate_locations),
        id(policy.candidate_indirect_targets),
        id(policy._live_object_policy),
        id(policy._ordered_startup_policy),
        id(policy._live_parent_plan),
    )


def _history_policy_snapshot_seal(
    snapshot: _HistorySessionPolicySnapshot,
) -> tuple[object, ...]:
    """Return a constant-time value/container seal for immutable policy state."""
    return (
        snapshot.entry,
        snapshot.terminal,
        snapshot.required_milestone,
        snapshot.libc_main_call_block,
        snapshot.caller_wrapper_call_block,
        snapshot.protected_call,
        snapshot.max_events,
        snapshot.max_attested_bytes,
        snapshot.max_instructions,
        snapshot.startup_target_rip,
        snapshot.main_target_rip,
        snapshot.candidate_max_steps,
        snapshot.candidate_max_attested_bytes,
        snapshot.candidate_max_instructions,
        id(snapshot.blocks),
        id(snapshot.block_index),
        id(snapshot.required_outer_returns),
        id(snapshot.candidate_locations),
        id(snapshot.candidate_indirect_target_rips),
    )


def _validate_history_location_snapshot(
    location: _HistoryLocationSnapshot,
    label: str,
) -> None:
    """Require one exact primitive location before session use."""
    if (
        type(location) is not _HistoryLocationSnapshot
        or type(location.object_index) is not int
        or not 0 <= location.object_index < MAX_OBJECTS
    ):
        raise ValueError(f"{label} has the wrong exact type")
    _uint64(location.virtual_address, label, positive=True)


def _validate_history_policy_snapshot_hot(
    snapshot: _HistorySessionPolicySnapshot,
) -> None:
    """Validate fixed-size policy fields before equality or arithmetic."""
    if type(snapshot) is not _HistorySessionPolicySnapshot:
        raise ValueError("history policy snapshot has the wrong exact type")
    for location, label in (
        (snapshot.entry, "history entry"),
        (snapshot.terminal, "history terminal"),
        (snapshot.required_milestone, "history milestone"),
        (snapshot.libc_main_call_block, "history libc main call"),
        (snapshot.caller_wrapper_call_block, "history caller wrapper call"),
        (snapshot.protected_call, "history protected call"),
    ):
        _validate_history_location_snapshot(location, label)
    for value, label in (
        (snapshot.startup_target_rip, "history startup target RIP"),
        (snapshot.main_target_rip, "history main target RIP"),
    ):
        _uint64(value, label, positive=True)
    capacities = (
        (snapshot.max_events, MAX_EVENTS),
        (snapshot.max_attested_bytes, MAX_ATTESTED_BYTES),
        (snapshot.max_instructions, MAX_INSTRUCTIONS),
        (snapshot.candidate_max_steps, MAX_EVENTS),
        (snapshot.candidate_max_attested_bytes, MAX_ATTESTED_BYTES),
        (snapshot.candidate_max_instructions, MAX_INSTRUCTIONS),
    )
    if any(
        type(value) is not int or not 1 <= value <= hard_limit
        for value, hard_limit in capacities
    ):
        raise ValueError("history policy snapshot capacities are malformed")
    if (
        type(snapshot.blocks) is not tuple
        or not snapshot.blocks
        or type(snapshot.block_index) is not MappingProxyType
        or type(snapshot.required_outer_returns) is not tuple
        or not snapshot.required_outer_returns
        or type(snapshot.candidate_locations) is not frozenset
        or not snapshot.candidate_locations
        or type(snapshot.candidate_indirect_target_rips) is not frozenset
    ):
        raise ValueError("history policy snapshot containers or bounds are malformed")


def _validate_history_session_config(config: _HistorySessionConfig) -> None:
    """Require exact immutable runtime identity fields before comparisons."""
    if type(config) is not _HistorySessionConfig:
        raise ValueError("history session config has the wrong exact type")
    _digest(config.policy_sha256, "history policy")
    _digest(config.instruction_map_sha256, "history instruction map")
    _uint64(config.tid, "history session TID", positive=True)
    if (
        type(config.load_biases) is not tuple
        or not config.load_biases
        or len(config.load_biases) > MAX_OBJECTS
        or any(
            type(value) is not int or not 0 <= value <= _UINT64_MAX
            for value in config.load_biases
        )
        or type(config.digests) is not tuple
        or len(config.digests) != 6
    ):
        raise ValueError("history session config containers are malformed")
    for value in config.digests:
        _digest(value, "history baseline")


class GapFreeHistorySession:
    """Alternating, bounded pre-resume/post-stop contract state."""

    __slots__ = (
        "_policy",
        "_policy_identity",
        "_policy_hot_state",
        "_policy_snapshot",
        "_policy_snapshot_identity",
        "_policy_snapshot_seal",
        "_session_config",
        "_session_config_identity",
        "_session_config_seal",
        "_registers",
        "_pending",
        "_pending_payload",
        "_pending_expected_rsp",
        "_closed",
        "_return_stack",
        "_protected_outer_returns",
        "_protected_stack_registers",
        "_steps",
        "_attested_bytes",
        "_instructions",
        "_candidate_steps",
        "_candidate_bytes",
        "_candidate_instructions",
        "_calls",
        "_returns",
        "_milestone_ordinal",
        "_terminal_return_ordinal",
        "_event_sha256",
        "_state_seal",
    )

    def __init__(
        self,
        policy: GapFreeHistoryPolicy,
        *,
        tid: int,
        load_biases: tuple[int, ...],
        initial_registers: HistoryRegisters,
        snapshot_sha256: str,
        object_seal_sha256: str,
        executable_map_sha256: str,
        task_set_sha256: str,
        fd_set_sha256: str,
        credential_sha256: str,
    ) -> None:
        if (
            type(policy) is not GapFreeHistoryPolicy
            or getattr(policy, "_provenance", None) is not _TOKEN
        ):
            raise TypeError("history session requires an exact minted policy")
        source_payload_before = policy.canonical_bytes()
        if (
            type(policy.blocks) is not tuple
            or not 1 <= len(policy.blocks) <= MAX_BLOCKS
            or any(type(block) is not HistoryBlock for block in policy.blocks)
        ):
            raise ValueError("history session policy block container is malformed")
        live_object_policy_sha256 = policy.live_object_policy_sha256
        ordered_startup_policy_sha256 = policy.ordered_startup_policy_sha256
        live_parent_plan_sha256 = policy.live_parent_plan_sha256
        seccomp_launcher_policy_sha256 = policy.seccomp_launcher_policy_sha256
        object_paths = tuple(policy.object_paths)
        object_sha256s = tuple(policy.object_sha256s)
        object_elf_types = tuple(policy.object_elf_types)
        blocks = tuple(_clone_history_block(block) for block in policy.blocks)
        block_index = {block.location: block for block in blocks}
        if len(block_index) != len(blocks):
            raise ValueError("history session block index is not one-to-one")
        entry = _clone_history_location(policy.entry)
        startup_root_return = _clone_history_location(policy.startup_root_return)
        libc_helper_call_block = _clone_history_location(
            policy.libc_helper_call_block
        )
        terminal = _clone_history_location(policy.terminal)
        required_milestone = _clone_history_location(policy.required_milestone)
        libc_main_call_block = _clone_history_location(policy.libc_main_call_block)
        caller_wrapper_call_block = _clone_history_location(
            policy.caller_wrapper_call_block
        )
        protected_call = _clone_history_location(policy.protected_call)
        protected_target = _clone_history_location(policy.protected_target)
        required_outer_returns = tuple(
            _clone_history_location(location)
            for location in policy.required_outer_returns
        )
        indirect_targets = tuple(
            _clone_history_location(location)
            for location in policy.indirect_targets
        )
        candidate_locations = frozenset(
            _clone_history_location(location)
            for location in policy.candidate_locations
        )
        candidate_indirect_targets = tuple(
            _clone_history_location(location)
            for location in policy.candidate_indirect_targets
        )
        max_events = policy.max_events
        max_attested_bytes = policy.max_attested_bytes
        max_instructions = policy.max_instructions
        candidate_max_steps = policy.candidate_max_steps
        candidate_max_attested_bytes = policy.candidate_max_attested_bytes
        candidate_max_instructions = policy.candidate_max_instructions
        startup_targets = set(indirect_targets) - set(candidate_indirect_targets) - {
            caller_wrapper_call_block,
        }
        if len(startup_targets) != 1:
            raise ValueError("history session startup target is not uniquely bound")
        startup_target = startup_targets.pop()
        snapshot_instruction_map_sha256 = _instruction_map_digest(
            object_paths,
            object_sha256s,
            object_elf_types,
            blocks,
        )
        snapshot_payload = _policy_payload(
            live_object_policy_sha256=live_object_policy_sha256,
            ordered_startup_policy_sha256=ordered_startup_policy_sha256,
            live_parent_plan_sha256=live_parent_plan_sha256,
            seccomp_launcher_policy_sha256=seccomp_launcher_policy_sha256,
            object_paths=object_paths,
            object_sha256s=object_sha256s,
            object_elf_types=object_elf_types,
            entry=entry,
            startup_root_return=startup_root_return,
            libc_helper_call_block=libc_helper_call_block,
            libc_main_call_block=libc_main_call_block,
            caller_wrapper_call_block=caller_wrapper_call_block,
            protected_call=protected_call,
            protected_target=protected_target,
            terminal=terminal,
            required_outer_returns=required_outer_returns,
            required_milestone=required_milestone,
            indirect_targets=indirect_targets,
            candidate_locations=tuple(sorted(candidate_locations)),
            candidate_indirect_targets=candidate_indirect_targets,
            candidate_max_steps=candidate_max_steps,
            candidate_max_attested_bytes=candidate_max_attested_bytes,
            candidate_max_instructions=candidate_max_instructions,
            max_events=max_events,
            max_attested_bytes=max_attested_bytes,
            max_instructions=max_instructions,
            instruction_map_sha256=snapshot_instruction_map_sha256,
        )
        source_payload_after = policy.canonical_bytes()
        policy_hot_state = _history_policy_hot_state(policy)
        source_payload_final = policy.canonical_bytes()
        policy_sha256 = hashlib.sha256(snapshot_payload).hexdigest()
        instruction_map_sha256 = snapshot_instruction_map_sha256
        if (
            source_payload_before != snapshot_payload
            or source_payload_after != snapshot_payload
            or source_payload_final != snapshot_payload
            or _history_policy_hot_state(policy) != policy_hot_state
            or policy.policy_sha256 != policy_sha256
            or policy._minted_policy_sha256 != policy_sha256
            or policy.instruction_map_sha256 != instruction_map_sha256
            or policy._minted_instruction_map_sha256
            != instruction_map_sha256
        ):
            raise ValueError("history session snapshot differs from minted policy")
        _uint64(tid, "history session TID", positive=True)
        initial_register_snapshot = _snapshot_history_registers(
            initial_registers,
            "history initial",
        )
        if initial_register_snapshot.tid != tid:
            raise ValueError("history initial registers do not bind the root TID")
        if (
            type(load_biases) is not tuple
            or len(load_biases) != len(object_sha256s)
            or any(
                type(value) is not int or not 0 <= value <= _UINT64_MAX
                for value in load_biases
            )
        ):
            raise ValueError("history load biases are malformed")
        for index, elf_type in enumerate(object_elf_types):
            if elf_type == "ET_EXEC" and load_biases[index] != 0:
                raise ValueError("history ET_EXEC object must have zero load bias")
        bound_locations = {
            entry,
            startup_root_return,
            libc_helper_call_block,
            libc_main_call_block,
            caller_wrapper_call_block,
            protected_call,
            protected_target,
            terminal,
            required_milestone,
            startup_target,
            *required_outer_returns,
            *indirect_targets,
            *candidate_locations,
            *candidate_indirect_targets,
            *(block.location for block in blocks),
            *(
                successor
                for block in blocks
                for successor in (block.fallthrough, block.direct_target)
                if successor is not None
            ),
        }
        for location in bound_locations:
            if load_biases[location.object_index] > _UINT64_MAX - location.virtual_address:
                raise ValueError("history load bias exceeds uint64")
        for block in blocks:
            last_byte = block.end_virtual_address - 1
            if load_biases[block.location.object_index] > _UINT64_MAX - last_byte:
                raise ValueError("history block span exceeds uint64")
        if initial_register_snapshot.rip != self._absolute_for(entry, load_biases):
            raise ValueError("history initial RIP differs from policy entry")
        digest_values = (
            snapshot_sha256,
            object_seal_sha256,
            executable_map_sha256,
            task_set_sha256,
            fd_set_sha256,
            credential_sha256,
        )
        for value in digest_values:
            _digest(value, "history baseline digest")
        owned_blocks = tuple(_snapshot_history_block(block) for block in blocks)
        owned_block_index = MappingProxyType({
            block.location: block for block in owned_blocks
        })
        policy_snapshot = _HistorySessionPolicySnapshot(
            blocks=owned_blocks,
            block_index=owned_block_index,
            entry=_snapshot_history_location(entry),
            terminal=_snapshot_history_location(terminal),
            required_milestone=_snapshot_history_location(required_milestone),
            libc_main_call_block=_snapshot_history_location(
                libc_main_call_block
            ),
            caller_wrapper_call_block=_snapshot_history_location(
                caller_wrapper_call_block
            ),
            protected_call=_snapshot_history_location(protected_call),
            required_outer_returns=tuple(
                _snapshot_history_location(location)
                for location in required_outer_returns
            ),
            max_events=max_events,
            max_attested_bytes=max_attested_bytes,
            max_instructions=max_instructions,
            startup_target_rip=self._absolute_for(startup_target, load_biases),
            main_target_rip=self._absolute_for(
                caller_wrapper_call_block,
                load_biases,
            ),
            candidate_locations=frozenset(
                _snapshot_history_location(location)
                for location in candidate_locations
            ),
            candidate_indirect_target_rips=frozenset(
                self._absolute_for(location, load_biases)
                for location in candidate_indirect_targets
            ),
            candidate_max_steps=candidate_max_steps,
            candidate_max_attested_bytes=candidate_max_attested_bytes,
            candidate_max_instructions=candidate_max_instructions,
        )
        self._policy = policy
        self._policy_identity = policy
        self._policy_hot_state = policy_hot_state
        self._policy_snapshot = policy_snapshot
        self._policy_snapshot_identity = policy_snapshot
        self._policy_snapshot_seal = _history_policy_snapshot_seal(
            policy_snapshot
        )
        session_config = _HistorySessionConfig(
            policy_sha256,
            instruction_map_sha256,
            tid,
            tuple(load_biases),
            tuple(digest_values),
        )
        self._session_config = session_config
        self._session_config_identity = session_config
        self._session_config_seal = _history_session_config_seal(session_config)
        self._registers = initial_register_snapshot
        self._pending: _HistoryResumeSnapshot | None = None
        self._pending_payload: bytes | None = None
        self._pending_expected_rsp: int | None = None
        self._closed = False
        self._return_stack: _HistoryCallFrame | None = None
        self._protected_outer_returns: tuple[int, ...] | None = None
        self._protected_stack_registers: tuple[int, int] | None = None
        self._steps = 0
        self._attested_bytes = 0
        self._instructions = 0
        self._candidate_steps = 0
        self._candidate_bytes = 0
        self._candidate_instructions = 0
        self._calls = 0
        self._returns = 0
        self._milestone_ordinal = -1
        self._terminal_return_ordinal = -1
        seed = (
            b"cmodels-phase1d5b-history-v2\0"
            + bytes.fromhex(policy_sha256)
            + b"".join(bytes.fromhex(value) for value in digest_values)
            + len(load_biases).to_bytes(2, "little")
            + b"".join(value.to_bytes(8, "little") for value in load_biases)
            + b"".join(
                value.to_bytes(8, "little")
                for value in (
                    initial_register_snapshot.tid,
                    initial_register_snapshot.rip,
                    initial_register_snapshot.rsp,
                    initial_register_snapshot.ssp,
                )
            )
        )
        self._event_sha256 = hashlib.sha256(seed).hexdigest()
        self._state_seal = self._current_state_seal()

    @staticmethod
    def _absolute_for(
        location: HistoryLocation | _HistoryLocationSnapshot,
        load_biases: tuple[int, ...],
    ) -> int:
        return load_biases[location.object_index] + location.virtual_address

    def _block_at(
        self,
        location: HistoryLocation | _HistoryLocationSnapshot,
    ) -> _HistoryBlockSnapshot | None:
        key = (
            location
            if type(location) is _HistoryLocationSnapshot
            else _HistoryLocationSnapshot(
                location.object_index,
                location.virtual_address,
            )
        )
        return self._policy_snapshot.block_index.get(key)

    def _poison(self, message: str) -> NoReturn:
        self._close_poisoned()
        raise GapFreeHistoryError(message)

    def _close_poisoned(self) -> None:
        """Irreversibly seal one rejected session before surfacing its error."""
        self._closed = True
        self._pending = None
        self._pending_payload = None
        self._pending_expected_rsp = None
        try:
            self._state_seal = self._current_state_seal()
        except (AttributeError, TypeError, ValueError):
            self._state_seal = ("closed-malformed-history-session", True)

    def _current_state_seal(self) -> tuple[object, ...]:
        """Return the complete mutable transcript state for O(1) drift checks."""
        top = self._return_stack
        pending = self._pending
        return (
            (
                id(self._registers),
                self._registers.tid,
                self._registers.rip,
                self._registers.rsp,
                self._registers.ssp,
            ),
            self._pending_payload,
            self._pending_expected_rsp,
            None
            if pending is None
            else (
                id(pending),
                id(pending.registers),
                id(pending.location),
                pending.ordinal,
            ),
            None
            if top is None
            else (
                id(top),
                top.return_rip,
                top.rsp_before_call,
                top.ssp_before_call,
                top.depth,
            ),
            (
                None
                if self._protected_outer_returns is None
                else (id(self._protected_outer_returns), self._protected_outer_returns)
            ),
            (
                None
                if self._protected_stack_registers is None
                else (
                    id(self._protected_stack_registers),
                    self._protected_stack_registers,
                )
            ),
            self._steps,
            self._attested_bytes,
            self._instructions,
            self._candidate_steps,
            self._candidate_bytes,
            self._candidate_instructions,
            self._calls,
            self._returns,
            self._milestone_ordinal,
            self._terminal_return_ordinal,
            self._event_sha256,
            self._closed,
        )

    def _validate_hot_state(self) -> None:
        """Reject non-primitive or structurally inconsistent mutable state."""
        _validate_history_policy_snapshot_hot(self._policy_snapshot)
        _validate_history_session_config(self._session_config)
        _validate_history_registers_snapshot(self._registers)

        pending = self._pending
        if pending is None:
            if self._pending_payload is not None or self._pending_expected_rsp is not None:
                raise ValueError("history pending state is incomplete")
        else:
            _validate_history_resume_snapshot(pending)
            if (
                type(self._pending_payload) is not bytes
                or self._pending_payload != _event_payload("resume", pending)
                or type(self._pending_expected_rsp) is not int
            ):
                raise ValueError("history pending state is malformed")
            _uint64(
                self._pending_expected_rsp,
                "history pending expected RSP",
                positive=True,
            )
            if pending.ordinal != self._steps or pending.registers != self._registers:
                raise ValueError("history pending state is discontinuous")

        top = self._return_stack
        if top is not None:
            if type(top) is not _HistoryCallFrame:
                raise ValueError("history return stack has the wrong exact type")
            for value, label in (
                (top.return_rip, "return RIP"),
                (top.rsp_before_call, "pre-call RSP"),
                (top.ssp_before_call, "pre-call SSP"),
            ):
                _uint64(value, f"history {label}", positive=True)
            if type(top.depth) is not int or top.depth <= 0:
                raise ValueError("history return depth is malformed")
            if top.parent is not None and type(top.parent) is not _HistoryCallFrame:
                raise ValueError("history return parent has the wrong exact type")

        outer_returns = self._protected_outer_returns
        if outer_returns is not None:
            if type(outer_returns) is not tuple or not outer_returns:
                raise ValueError("history protected returns are malformed")
            for value in outer_returns:
                _uint64(value, "history protected return RIP", positive=True)
        stack_registers = self._protected_stack_registers
        if stack_registers is not None:
            if type(stack_registers) is not tuple or len(stack_registers) != 2:
                raise ValueError("history protected stack registers are malformed")
            _uint64(stack_registers[0], "history protected RSP", positive=True)
            _uint64(stack_registers[1], "history protected SSP", positive=True)
        if (outer_returns is None) != (stack_registers is None):
            raise ValueError("history protected state is incomplete")

        counters = (
            self._steps,
            self._attested_bytes,
            self._instructions,
            self._candidate_steps,
            self._candidate_bytes,
            self._candidate_instructions,
            self._calls,
            self._returns,
        )
        if any(type(value) is not int or value < 0 for value in counters):
            raise ValueError("history counters must be exact nonnegative integers")
        if (
            self._steps > self._policy_snapshot.max_events
            or self._attested_bytes > self._policy_snapshot.max_attested_bytes
            or self._instructions > self._policy_snapshot.max_instructions
            or self._candidate_steps > self._policy_snapshot.candidate_max_steps
            or self._candidate_bytes
            > self._policy_snapshot.candidate_max_attested_bytes
            or self._candidate_instructions
            > self._policy_snapshot.candidate_max_instructions
            or self._returns > self._calls
            or self._calls > self._steps
        ):
            raise ValueError("history counters exceed their authenticated bounds")
        for ordinal in (self._milestone_ordinal, self._terminal_return_ordinal):
            if type(ordinal) is not int or not -1 <= ordinal < self._steps:
                raise ValueError("history milestone ordinal is malformed")
        _digest(self._event_sha256, "history event")
        if type(self._closed) is not bool or type(self._state_seal) is not tuple:
            raise ValueError("history session flags or seal are malformed")

    def _return_rips_bottom_to_top(self) -> tuple[int, ...]:
        """Materialize return RIPS only at bounded semantic milestones."""
        values: list[int] = []
        frame = self._return_stack
        while frame is not None:
            values.append(frame.return_rip)
            frame = frame.parent
        values.reverse()
        return tuple(values)

    def _attest_policy(self) -> None:
        try:
            self._validate_hot_state()
            if (
                type(self._policy) is not GapFreeHistoryPolicy
                or self._policy is not self._policy_identity
                or _history_policy_hot_state(self._policy)
                != self._policy_hot_state
                or type(self._policy_snapshot) is not _HistorySessionPolicySnapshot
                or self._policy_snapshot is not self._policy_snapshot_identity
                or _history_policy_snapshot_seal(self._policy_snapshot)
                != self._policy_snapshot_seal
                or self._policy._provenance is not _TOKEN
                or self._policy.policy_sha256
                != self._session_config.policy_sha256
                or self._policy._minted_policy_sha256
                != self._session_config.policy_sha256
                or self._policy.instruction_map_sha256
                != self._session_config.instruction_map_sha256
                or self._policy._minted_instruction_map_sha256
                != self._session_config.instruction_map_sha256
                or type(self._session_config) is not _HistorySessionConfig
                or self._session_config is not self._session_config_identity
                or _history_session_config_seal(self._session_config)
                != self._session_config_seal
                or self._current_state_seal() != self._state_seal
            ):
                raise GapFreeHistoryError(
                    "history policy differs from the session baseline"
                )
        except (AttributeError, GapFreeHistoryError, TypeError, ValueError) as exc:
            self._close_poisoned()
            raise GapFreeHistoryError("history policy drifted during session") from exc

    def _same_digests(
        self,
        value: _HistoryResumeSnapshot | _HistoryStopSnapshot,
    ) -> bool:
        return (
            value.snapshot_sha256,
            value.object_seal_sha256,
            value.executable_map_sha256,
            value.task_set_sha256,
            value.fd_set_sha256,
            value.credential_sha256,
        ) == self._session_config.digests

    def _chain(
        self,
        kind: str,
        value: _HistoryResumeSnapshot | _HistoryStopSnapshot,
    ) -> None:
        self._event_sha256 = hashlib.sha256(
            b"cmodels-phase1d5b-event-v2\0"
            + bytes.fromhex(self._event_sha256)
            + _event_payload(kind, value)
        ).hexdigest()

    def prepare(self, resume: HistoryResume) -> None:
        """Bind one exact stopped block immediately before a SINGLEBLOCK."""
        if self._closed:
            raise GapFreeHistoryError("history session is closed")
        self._attest_policy()
        if self._terminal_return_ordinal >= 0:
            self._poison("history cannot resume after the terminal modeled RET")
        if self._pending is not None:
            self._poison("history already has an outstanding resume")
        if type(resume) is not HistoryResume:
            self._poison("history resume has the wrong exact type")
        try:
            owned_resume = _snapshot_history_resume(resume)
            _validate_history_resume_snapshot(owned_resume)
        except (AttributeError, TypeError, ValueError) as exc:
            self._close_poisoned()
            raise GapFreeHistoryError("history resume record is stale") from exc
        resume = owned_resume
        if resume.ordinal != self._steps:
            self._poison("history resume ordinal is not contiguous")
        if (
            tuple(resume.registers)
            != (
                self._registers.tid,
                self._registers.rip,
                self._registers.rsp,
                self._registers.ssp,
            )
            or resume.registers.tid != self._session_config.tid
        ):
            self._poison("history resume registers are discontinuous")
        if not self._same_digests(resume):
            self._poison("history pre-resume seal drifted")
        expected_logical_top = (
            self._return_stack.return_rip if self._return_stack else 0
        )
        if (
            resume.ordinary_top != expected_logical_top
            or resume.shadow_top != expected_logical_top
        ):
            self._poison("history pre-resume logical stack tops are discontinuous")
        expected_rip = self._absolute_for(
            resume.location,
            self._session_config.load_biases,
        )
        block = self._block_at(resume.location)
        if block is None or expected_rip != resume.registers.rip:
            self._poison("history resume is outside the pinned block map")
        if resume.live_bytes != block.raw_bytes:
            self._poison("history live bytes differ from the held instruction map")
        try:
            expected_rsp = block.transformed_rsp(resume.registers.rsp)
        except GapFreeHistoryError as exc:
            self._poison(str(exc))
        if block.edge_kind == "syscall":
            self._poison("history reject-all syscall policy forbids this resume")
        if block.edge_kind == "ret":
            if not self._return_stack:
                self._poison("history RET has no modeled caller")
            expected = self._return_stack
            try:
                expected_slot_address = _checked_add(
                    expected_rsp,
                    -8,
                    "history RET effective slot",
                )
            except GapFreeHistoryError as exc:
                self._poison(str(exc))
            if (
                resume.ordinary_slot_address != expected_slot_address
                or resume.ordinary_top != expected.return_rip
                or resume.shadow_top != expected.return_rip
            ):
                self._poison("history RET slots do not match the modeled caller")
        elif resume.ordinary_slot_address != 0:
            self._poison("history non-RET cannot claim an effective RET slot")
        if _snapshot_history_location(resume.location) == self._policy_snapshot.protected_call:
            expected_outer_returns = tuple(
                self._absolute_for(location, self._session_config.load_biases)
                for location in self._policy_snapshot.required_outer_returns
            )
            if (
                self._return_rips_bottom_to_top() != expected_outer_returns
                or resume.ordinary_top != expected_outer_returns[-1]
                or resume.shadow_top != expected_outer_returns[-1]
            ):
                self._poison(
                    "history protected CALL mandatory outer prefix is not authenticated"
                )
        if block.edge_kind in {"call_direct", "call_indirect"}:
            try:
                _checked_add(
                    expected_rsp,
                    8,
                    "history CALL pre-call RSP",
                )
            except GapFreeHistoryError as exc:
                self._poison(str(exc))
        next_bytes = self._attested_bytes + len(block.raw_bytes)
        next_instructions = self._instructions + block.instruction_count
        if (
            self._steps >= self._policy_snapshot.max_events
            or next_bytes > self._policy_snapshot.max_attested_bytes
            or next_instructions > self._policy_snapshot.max_instructions
        ):
            self._poison("history budget exhausted before resume")
        if _snapshot_history_location(resume.location) in self._policy_snapshot.candidate_locations:
            next_candidate_steps = self._candidate_steps + 1
            next_candidate_bytes = self._candidate_bytes + len(block.raw_bytes)
            next_candidate_instructions = (
                self._candidate_instructions + block.instruction_count
            )
            if (
                next_candidate_steps > self._policy_snapshot.candidate_max_steps
                or next_candidate_bytes
                > self._policy_snapshot.candidate_max_attested_bytes
                or next_candidate_instructions
                > self._policy_snapshot.candidate_max_instructions
            ):
                self._poison("history candidate trace exceeds live-parent budget")
            self._candidate_steps = next_candidate_steps
            self._candidate_bytes = next_candidate_bytes
            self._candidate_instructions = next_candidate_instructions
        self._attested_bytes = next_bytes
        self._instructions = next_instructions
        self._pending = resume
        self._pending_payload = _event_payload("resume", resume)
        self._pending_expected_rsp = expected_rsp
        self._chain("resume", resume)
        self._state_seal = self._current_state_seal()

    def complete(self, stop: HistoryStop) -> None:
        """Consume the one immediate classified stop for the pending resume."""
        if self._closed:
            raise GapFreeHistoryError("history session is closed")
        self._attest_policy()
        pending = self._pending
        if pending is None:
            self._poison("history stop lacks an outstanding resume")
        pending_payload = _event_payload("resume", pending)
        if pending_payload != self._pending_payload:
            self._poison("history pending resume record drifted after prepare")
        if type(stop) is not HistoryStop:
            self._poison("history stop has the wrong exact type")
        try:
            owned_stop = _snapshot_history_stop(stop)
            _validate_history_stop_snapshot(owned_stop)
        except (AttributeError, TypeError, ValueError) as exc:
            self._close_poisoned()
            raise GapFreeHistoryError("history stop record is stale") from exc
        stop = owned_stop
        if (
            stop.ordinal != pending.ordinal
            or stop.registers.tid != self._session_config.tid
        ):
            self._poison("history stop does not match the outstanding resume")
        if not self._same_digests(stop):
            self._poison("history post-stop seal drifted")
        neutral_union = (
            stop.ptrace_event,
            stop.si_pid,
            stop.si_uid,
            stop.event_msg,
            stop.syscall_op,
            stop.syscall_arch,
            stop.syscall_number,
            stop.syscall_ip,
            stop.syscall_sp,
            *stop.syscall_args,
            stop.syscall_return,
            stop.syscall_error,
            stop.topology_tid,
            stop.exit_code,
        )
        if (
            stop.wait_status != TRAP_TRACE_WAIT_STATUS
            or stop.stop_class != "trap_trace"
            or stop.stop_signal != SIGTRAP
            or stop.si_code != TRAP_TRACE
            or any(value != 0 for value in neutral_union)
        ):
            self._poison("history stop is not one exact neutral TRAP_TRACE")
        block = self._block_at(pending.location)
        if block is None:
            self._poison("history pending block disappeared")
        expected_rsp = self._pending_expected_rsp
        if expected_rsp is None:
            self._poison("history pending RSP transform disappeared")
        if stop.registers.rsp != expected_rsp:
            self._poison("history RSP transition differs from decoded block")
        after_rip = stop.registers.rip
        if block.edge_kind in {"call_direct", "call_indirect"}:
            if pending.registers.ssp < 8 or stop.registers.ssp != pending.registers.ssp - 8:
                self._poison("history CALL has an invalid SSP transition")
            if block.fallthrough is None:
                self._poison("history CALL lacks a fallthrough")
            return_rip = self._absolute_for(
                block.fallthrough,
                self._session_config.load_biases,
            )
            if (
                stop.ordinary_slot_address != stop.registers.rsp
                or stop.ordinary_top != return_rip
                or stop.shadow_top != return_rip
            ):
                self._poison("history CALL return slots are not authenticated")
            if block.edge_kind == "call_direct":
                assert block.direct_target is not None
                target = self._absolute_for(
                    block.direct_target,
                    self._session_config.load_biases,
                )
                if after_rip != target:
                    self._poison("history direct CALL target differs from policy")
            else:
                if (
                    _snapshot_history_location(pending.location)
                    == self._policy_snapshot.entry
                    and after_rip != self._policy_snapshot.startup_target_rip
                ):
                    self._poison(
                        "history startup CALL skipped pinned libc startup"
                    )
                if not self._allowed_indirect(after_rip, pending.location):
                    self._poison("history indirect CALL target is outside policy")
                if (
                    _snapshot_history_location(pending.location)
                    == self._policy_snapshot.libc_main_call_block
                    and after_rip != self._policy_snapshot.main_target_rip
                ):
                    self._poison("history libc main CALL skipped pinned main entry")
            call_frame = _HistoryCallFrame(
                return_rip,
                _checked_add(
                    stop.registers.rsp,
                    8,
                    "history CALL pre-call RSP",
                ),
                pending.registers.ssp,
                self._return_stack,
                1 if self._return_stack is None else self._return_stack.depth + 1,
            )
            if (
                _snapshot_history_location(pending.location)
                == self._policy_snapshot.protected_call
            ):
                if self._protected_outer_returns is not None:
                    self._poison("history protected CALL repeated")
                expected_outer_returns = tuple(
                    self._absolute_for(
                        location,
                        self._session_config.load_biases,
                    )
                    for location in self._policy_snapshot.required_outer_returns
                )
                if self._return_rips_bottom_to_top() != expected_outer_returns:
                    self._poison(
                        "history protected CALL lacks mandatory outer returns"
                    )
                self._protected_outer_returns = expected_outer_returns
                self._protected_stack_registers = (
                    call_frame.rsp_before_call,
                    call_frame.ssp_before_call,
                )
            self._return_stack = call_frame
            self._calls += 1
        elif block.edge_kind == "ret":
            if stop.ordinary_slot_address != 0:
                self._poison("history RET stop cannot claim a second ordinary slot")
            expected = self._return_stack
            if expected is None:
                self._poison("history RET has no modeled caller")
            if (
                stop.registers.rsp != expected.rsp_before_call
                or stop.registers.ssp != expected.ssp_before_call
                or after_rip != expected.return_rip
            ):
                self._poison("history RET does not consume the modeled caller")
            self._return_stack = expected.parent
            self._returns += 1
            exposed_logical_top = (
                self._return_stack.return_rip if self._return_stack else 0
            )
            if (
                stop.ordinary_top != exposed_logical_top
                or stop.shadow_top != exposed_logical_top
            ):
                self._poison(
                    "history RET did not expose the modeled outer stack tops"
                )
            terminal_rip = self._absolute_for(
                self._policy_snapshot.terminal,
                self._session_config.load_biases,
            )
            if after_rip == terminal_rip:
                if (
                    self._protected_outer_returns is None
                    or self._protected_stack_registers is None
                    or self._return_rips_bottom_to_top()
                    != self._protected_outer_returns
                    or not self._return_stack
                    or self._terminal_return_ordinal >= 0
                ):
                    self._poison(
                        "history terminal RET lacks its authenticated outer prefix"
                    )
                if (
                    stop.registers.rsp,
                    stop.registers.ssp,
                ) != self._protected_stack_registers:
                    self._poison(
                        "history terminal RET did not restore protected stack registers"
                    )
                self._terminal_return_ordinal = pending.ordinal
        else:
            if stop.ordinary_slot_address != 0:
                self._poison("history non-CALL stop cannot claim an ordinary slot")
            if stop.registers.ssp != pending.registers.ssp:
                self._poison("history non-CALL/RET changed SSP")
            expected_logical_top = (
                self._return_stack.return_rip if self._return_stack else 0
            )
            if (
                stop.ordinary_top != expected_logical_top
                or stop.shadow_top != expected_logical_top
            ):
                self._poison("history non-CALL/RET changed logical stack tops")
            if block.edge_kind == "jump_direct":
                assert block.direct_target is not None
                allowed = {
                    self._absolute_for(
                        block.direct_target,
                        self._session_config.load_biases,
                    )
                }
            elif block.edge_kind == "conditional":
                assert block.direct_target is not None and block.fallthrough is not None
                allowed = {
                    self._absolute_for(
                        block.direct_target,
                        self._session_config.load_biases,
                    ),
                    self._absolute_for(
                        block.fallthrough,
                        self._session_config.load_biases,
                    ),
                }
            elif block.edge_kind == "jump_indirect":
                allowed = set()
                if not self._allowed_indirect(after_rip, pending.location):
                    self._poison("history indirect jump target is outside policy")
            else:
                self._poison("history accepted an unsupported edge")
            if allowed and after_rip not in allowed:
                self._poison("history branch target differs from policy")
        self._chain("stop", stop)
        self._registers = stop.registers
        self._pending = None
        self._pending_payload = None
        self._pending_expected_rsp = None
        if (
            _snapshot_history_location(pending.location)
            == self._policy_snapshot.required_milestone
        ):
            if self._milestone_ordinal != -1:
                self._poison("history required milestone repeated")
            self._milestone_ordinal = pending.ordinal
        self._steps += 1
        self._state_seal = self._current_state_seal()

    def _allowed_indirect(
        self,
        absolute_rip: int,
        source: HistoryLocation,
    ) -> bool:
        source_key = _snapshot_history_location(source)
        if source_key == self._policy_snapshot.entry:
            return absolute_rip == self._policy_snapshot.startup_target_rip
        if source_key == self._policy_snapshot.libc_main_call_block:
            return absolute_rip == self._policy_snapshot.main_target_rip
        return absolute_rip in self._policy_snapshot.candidate_indirect_target_rips

    def finalize(self, cleanup: HistoryCleanup) -> GapFreeHistoryContractResult:
        """Close only an authenticated target return and zero-residue session."""
        if self._closed:
            raise GapFreeHistoryError("history session is closed")
        self._attest_policy()
        if type(cleanup) is not HistoryCleanup:
            self._poison("history cleanup has the wrong exact type")
        try:
            cleanup = _snapshot_and_validate_history_cleanup(cleanup)
        except (AttributeError, TypeError, ValueError) as exc:
            self._close_poisoned()
            raise GapFreeHistoryError("history cleanup record is stale") from exc
        terminal_rip = self._absolute_for(
            self._policy_snapshot.terminal,
            self._session_config.load_biases,
        )
        if self._pending is not None:
            self._poison("history cannot finalize with an outstanding resume")
        if self._steps == 0 or self._registers.rip != terminal_rip:
            self._poison("history did not reach the exact terminal continuation")
        if self._terminal_return_ordinal < 0:
            self._poison("history terminal continuation was not reached by modeled RET")
        if (
            self._protected_outer_returns is None
            or self._protected_stack_registers is None
            or not self._protected_outer_returns
            or self._return_rips_bottom_to_top()
            != self._protected_outer_returns
        ):
            self._poison("history authenticated outer return prefix drifted")
        if self._milestone_ordinal < 0:
            self._poison("history required milestone was not traversed")
        if not (
            cleanup.pidfd_kill
            and cleanup.reaped
            and cleanup.proc_absent
            and cleanup.container_absent
            and cleanup.live_tracees == 0
        ):
            self._poison("history cleanup does not prove zero residue")
        self._closed = True
        self._state_seal = self._current_state_seal()
        return GapFreeHistoryContractResult(
            _TOKEN,
            policy_sha256=self._session_config.policy_sha256,
            final_event_sha256=self._event_sha256,
            events=self._steps,
            attested_bytes=self._attested_bytes,
            instructions=self._instructions,
            calls=self._calls,
            returns=self._returns,
            milestone_ordinal=self._milestone_ordinal,
            terminal_return_ordinal=self._terminal_return_ordinal,
            terminal_outer_return_depth=(
                0 if self._return_stack is None else self._return_stack.depth
            ),
        )
