"""Pure held-application and stopped-runtime binding for confinement setup.

This module is additive to the historical forward-edge fixture and plan.  It
binds three deliberately tiny symbols in a separately built application to an
existing :class:`LiveParentPlan`, then binds those symbols to one stopped
runtime snapshot.  It performs no ELF parsing, ptrace operation, or process
read itself.  Those observations remain trusted-parent obligations, and every
authority-bearing flag remains false.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
from typing import Callable, NoReturn

from .forward_edge_live_parent import (
    LiveParentPlan,
    RuntimeCredentials,
    RuntimeExecutable,
    RuntimeFd,
    RuntimeMap,
    RuntimeSnapshot,
    _reattest_runtime_object_seal,
    runtime_snapshot_digest,
)
from .forward_edge_live_object_policy import LiveObjectPolicy
from .forward_edge_protected_confinement import (
    CBPF_RET_K,
    SECCOMP_RET_KILL_PROCESS,
    ClassicBpfInstruction,
    HeldKillAllSeccompProgram,
    HeldObjectLoadSegment as ProtectedHeldObjectLoadSegment,
    HeldSyscallGadget,
    ProtectedWindowConfinementError,
)
from .forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeObjectMap,
    RuntimeObjectSeal,
    RuntimeWritableFd,
)
from .forward_edge_tool_runner import HeldConfinementAnchorManifest, ToolRunnerError


SCHEMA_VERSION = 1
PLAN_BACKEND = "phase1d5d8i4d1-confined-application-plan-x86_64-v1"
RUNTIME_BACKEND = "phase1d5d8i4d1-confined-application-runtime-x86_64-v1"
SYSCALL_GADGET_SYMBOL = "cmodels_phase1d5_syscall_gadget"
KILL_FILTER_SYMBOL = "cmodels_phase1d5_kill_filter"
FILTER_PROGRAM_SYMBOL = "cmodels_phase1d5_kill_fprog"
SYSCALL_GADGET_BYTES = b"\x0f\x05"
KILL_FILTER_BYTES = bytes.fromhex("0600000000000080")
_UINT64_MAX = (1 << 64) - 1
_MAX_CANONICAL_BYTES = 64 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()
_I4D0_BRIDGE_TOKEN = object()


class ConfinedApplicationError(ValueError):
    """Held or runtime application evidence is malformed, stale, or spliced."""


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        raise ConfinedApplicationError(f"{label} must be {'positive ' if positive else ''}uint64")
    return value


def _checked_end(start: object, size: object, label: str) -> int:
    start_value = _uint64(start, f"{label} start")
    size_value = _uint64(size, f"{label} size", positive=True)
    if size_value > _UINT64_MAX - start_value:
        raise ConfinedApplicationError(f"{label} overflows uint64")
    return start_value + size_value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ConfinedApplicationError(f"{label} must be lowercase SHA-256")
    return value


def _exact_false(value: object, label: str) -> None:
    if type(value) is not bool or value is not False:
        raise ConfinedApplicationError(f"{label} must remain false")


def _canonical(payload: dict[str, object], label: str) -> bytes:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_CANONICAL_BYTES:
        raise ConfinedApplicationError(f"{label} exceeds hard byte capacity")
    return encoded


@dataclass(frozen=True, slots=True)
class HeldLoadSegment:
    """Exact held PT_LOAD geometry used to translate file offsets to VAs."""

    segment_index: int
    file_offset: int
    virtual_address: int
    file_size: int
    memory_size: int
    readable: bool
    writable: bool
    executable: bool

    def canonical_payload(self) -> dict[str, object]:
        _uint64(self.segment_index, "held load-segment index")
        _uint64(
            self.virtual_address,
            "held load-segment virtual address",
            positive=True,
        )
        file_end = _checked_end(
            self.file_offset, self.file_size, "held load-segment file span"
        )
        virtual_end = _checked_end(
            self.virtual_address,
            self.memory_size,
            "held load-segment virtual span",
        )
        if self.memory_size < self.file_size:
            raise ConfinedApplicationError(
                "held load segment has less memory than file data"
            )
        for value, label in (
            (self.readable, "held load-segment readable flag"),
            (self.writable, "held load-segment writable flag"),
            (self.executable, "held load-segment executable flag"),
        ):
            if type(value) is not bool:
                raise ConfinedApplicationError(f"{label} must be exact bool")
        if self.readable is not True:
            raise ConfinedApplicationError("held anchor load segments must be readable")
        return {
            "executable": self.executable,
            "file_end": file_end,
            "file_offset": self.file_offset,
            "file_size": self.file_size,
            "memory_size": self.memory_size,
            "readable": self.readable,
            "segment_index": self.segment_index,
            "virtual_address": self.virtual_address,
            "virtual_end": virtual_end,
            "writable": self.writable,
        }


@dataclass(frozen=True, slots=True)
class HeldSyscallGadgetAnchor:
    """Exact descriptor-held ``syscall`` symbol metadata and bytes."""

    symbol_name: str
    symbol_type: str
    load_segment_index: int
    file_offset: int
    virtual_address: int
    symbol_size: int
    raw_bytes: bytes
    executable: bool
    writable: bool

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.symbol_name) is not str
            or self.symbol_name != SYSCALL_GADGET_SYMBOL
            or type(self.symbol_type) is not str
            or self.symbol_type != "STT_FUNC"
            or type(self.symbol_size) is not int
            or self.symbol_size != len(SYSCALL_GADGET_BYTES)
            or type(self.raw_bytes) is not bytes
            or self.raw_bytes != SYSCALL_GADGET_BYTES
            or type(self.executable) is not bool
            or self.executable is not True
            or type(self.writable) is not bool
            or self.writable is not False
        ):
            raise ConfinedApplicationError("held syscall gadget is not the exact symbol")
        _checked_end(self.file_offset, self.symbol_size, "held syscall file span")
        _uint64(self.virtual_address, "held syscall virtual address", positive=True)
        _checked_end(self.virtual_address, self.symbol_size, "held syscall virtual span")
        _uint64(self.load_segment_index, "held syscall load-segment index")
        return {
            "executable": self.executable,
            "file_offset": self.file_offset,
            "load_segment_index": self.load_segment_index,
            "raw_bytes_hex": self.raw_bytes.hex(),
            "symbol_name": self.symbol_name,
            "symbol_size": self.symbol_size,
            "symbol_type": self.symbol_type,
            "virtual_address": self.virtual_address,
            "writable": self.writable,
        }


@dataclass(frozen=True, slots=True)
class HeldKillFilterAnchor:
    """Exact read-only one-instruction KILL_PROCESS cBPF symbol."""

    symbol_name: str
    symbol_type: str
    load_segment_index: int
    file_offset: int
    virtual_address: int
    symbol_size: int
    raw_bytes: bytes
    executable: bool
    writable: bool

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.symbol_name) is not str
            or self.symbol_name != KILL_FILTER_SYMBOL
            or type(self.symbol_type) is not str
            or self.symbol_type != "STT_OBJECT"
            or type(self.symbol_size) is not int
            or self.symbol_size != len(KILL_FILTER_BYTES)
            or type(self.raw_bytes) is not bytes
            or self.raw_bytes != KILL_FILTER_BYTES
            or type(self.executable) is not bool
            or self.executable is not False
            or type(self.writable) is not bool
            or self.writable is not False
        ):
            raise ConfinedApplicationError("held kill filter is not the exact symbol")
        _checked_end(self.file_offset, self.symbol_size, "held filter file span")
        _uint64(self.virtual_address, "held filter virtual address", positive=True)
        _checked_end(self.virtual_address, self.symbol_size, "held filter virtual span")
        _uint64(self.load_segment_index, "held filter load-segment index")
        return {
            "executable": self.executable,
            "file_offset": self.file_offset,
            "load_segment_index": self.load_segment_index,
            "raw_bytes_hex": self.raw_bytes.hex(),
            "symbol_name": self.symbol_name,
            "symbol_size": self.symbol_size,
            "symbol_type": self.symbol_type,
            "virtual_address": self.virtual_address,
            "writable": self.writable,
        }


@dataclass(frozen=True, slots=True)
class HeldFilterProgramAnchor:
    """Exact read-only ``sock_fprog`` whose sole pointer names the filter."""

    symbol_name: str
    symbol_type: str
    load_segment_index: int
    file_offset: int
    virtual_address: int
    symbol_size: int
    raw_bytes: bytes
    executable: bool
    writable: bool

    def canonical_payload(self) -> dict[str, object]:
        if (
            type(self.symbol_name) is not str
            or self.symbol_name != FILTER_PROGRAM_SYMBOL
            or type(self.symbol_type) is not str
            or self.symbol_type != "STT_OBJECT"
            or type(self.symbol_size) is not int
            or self.symbol_size != 16
            or type(self.raw_bytes) is not bytes
            or len(self.raw_bytes) != 16
            or self.raw_bytes[:8] != b"\x01\x00" + b"\x00" * 6
            or type(self.executable) is not bool
            or self.executable is not False
            or type(self.writable) is not bool
            or self.writable is not False
        ):
            raise ConfinedApplicationError("held filter program is not the exact symbol")
        _checked_end(self.file_offset, self.symbol_size, "held fprog file span")
        _uint64(self.virtual_address, "held fprog virtual address", positive=True)
        _checked_end(self.virtual_address, self.symbol_size, "held fprog virtual span")
        _uint64(self.load_segment_index, "held fprog load-segment index")
        return {
            "executable": self.executable,
            "file_offset": self.file_offset,
            "load_segment_index": self.load_segment_index,
            "raw_bytes_hex": self.raw_bytes.hex(),
            "symbol_name": self.symbol_name,
            "symbol_size": self.symbol_size,
            "symbol_type": self.symbol_type,
            "virtual_address": self.virtual_address,
            "writable": self.writable,
        }

    @property
    def filter_pointer(self) -> int:
        return int.from_bytes(self.raw_bytes[8:], "little")


_HeldAnchor = HeldSyscallGadgetAnchor | HeldKillFilterAnchor | HeldFilterProgramAnchor


def _anchor_end(anchor: _HeldAnchor, *, virtual: bool = False) -> int:
    start = anchor.virtual_address if virtual else anchor.file_offset
    return _checked_end(start, anchor.symbol_size, "held anchor span")


def _validate_anchors(
    syscall_gadget: HeldSyscallGadgetAnchor,
    kill_filter: HeldKillFilterAnchor,
    filter_program: HeldFilterProgramAnchor,
    held_load_segments: tuple[HeldLoadSegment, ...],
    held_elf_size: int,
) -> None:
    if (
        type(syscall_gadget) is not HeldSyscallGadgetAnchor
        or type(kill_filter) is not HeldKillFilterAnchor
        or type(filter_program) is not HeldFilterProgramAnchor
    ):
        raise ConfinedApplicationError("held anchors have the wrong exact types")
    if (
        type(held_load_segments) is not tuple
        or not 1 <= len(held_load_segments) <= 32
        or any(type(item) is not HeldLoadSegment for item in held_load_segments)
        or held_load_segments
        != tuple(sorted(held_load_segments, key=lambda item: item.segment_index))
        or len({item.segment_index for item in held_load_segments})
        != len(held_load_segments)
    ):
        raise ConfinedApplicationError(
            "held load segments must be exact, canonical, and bounded"
        )
    segment_by_index: dict[int, HeldLoadSegment] = {}
    for segment in held_load_segments:
        segment.canonical_payload()
        if _checked_end(
            segment.file_offset,
            segment.file_size,
            "held load-segment file span",
        ) > held_elf_size:
            raise ConfinedApplicationError("held load segment exceeds the held ELF")
        segment_by_index[segment.segment_index] = segment
    for anchor in (syscall_gadget, kill_filter, filter_program):
        anchor.canonical_payload()
        if _anchor_end(anchor) > held_elf_size:
            raise ConfinedApplicationError("held anchor lies outside the held ELF")
    for left, right in (
        (syscall_gadget, kill_filter),
        (syscall_gadget, filter_program),
        (kill_filter, filter_program),
    ):
        if max(left.file_offset, right.file_offset) < min(
            _anchor_end(left), _anchor_end(right)
        ):
            raise ConfinedApplicationError("held anchor file spans overlap")
        if max(left.virtual_address, right.virtual_address) < min(
            _anchor_end(left, virtual=True), _anchor_end(right, virtual=True)
        ):
            raise ConfinedApplicationError("held anchor virtual spans overlap")
    for anchor in (syscall_gadget, kill_filter, filter_program):
        segment = segment_by_index.get(anchor.load_segment_index)
        if segment is None:
            raise ConfinedApplicationError("held anchor lacks one exact load segment")
        if (
            anchor.file_offset < segment.file_offset
            or _anchor_end(anchor)
            > segment.file_offset + segment.file_size
            or anchor.virtual_address
            != segment.virtual_address
            + anchor.file_offset
            - segment.file_offset
            or _anchor_end(anchor, virtual=True)
            > segment.virtual_address + segment.file_size
            or anchor.executable is not segment.executable
            or anchor.writable is not segment.writable
        ):
            raise ConfinedApplicationError(
                "held anchor file offset and object VA do not match PT_LOAD geometry"
            )
    if filter_program.filter_pointer != kill_filter.virtual_address:
        raise ConfinedApplicationError("held fprog pointer does not name the held filter")


@dataclass(frozen=True, slots=True, init=False)
class ConfinementApplicationPlan:
    """One confined fixture extension bound to an unchanged live-parent plan."""

    live_parent_plan_sha256: str
    held_elf_sha256: str
    held_elf_size: int
    held_manifest_sha256: str
    held_anchor_manifest_sha256: str
    held_load_segments: tuple[HeldLoadSegment, ...]
    syscall_gadget: HeldSyscallGadgetAnchor
    kill_filter: HeldKillFilterAnchor
    filter_program: HeldFilterProgramAnchor
    plan_sha256: str
    schema_version: int
    backend: str
    observed: bool
    global_confinement: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _live_parent_plan: LiveParentPlan = field(repr=False, compare=False)
    _anchor_manifest: HeldConfinementAnchorManifest = field(repr=False, compare=False)
    _minted_state: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        live_parent_plan: LiveParentPlan,
        anchor_manifest: HeldConfinementAnchorManifest,
        held_load_segments: tuple[HeldLoadSegment, ...],
        syscall_gadget: HeldSyscallGadgetAnchor,
        kill_filter: HeldKillFilterAnchor,
        filter_program: HeldFilterProgramAnchor,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ConfinementApplicationPlan is minted by its factory")
        values: dict[str, object] = {
            "live_parent_plan_sha256": live_parent_plan.plan_sha256,
            "held_elf_sha256": live_parent_plan.elf_sha256,
            "held_elf_size": live_parent_plan.elf_identity.size,
            "held_manifest_sha256": live_parent_plan.manifest_sha256,
            "held_anchor_manifest_sha256": anchor_manifest.manifest_sha256,
            "held_load_segments": held_load_segments,
            "syscall_gadget": syscall_gadget,
            "kill_filter": kill_filter,
            "filter_program": filter_program,
            "schema_version": SCHEMA_VERSION,
            "backend": PLAN_BACKEND,
            "observed": False,
            "global_confinement": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_live_parent_plan": live_parent_plan,
            "_anchor_manifest": anchor_manifest,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "plan_sha256", hashlib.sha256(self._payload_bytes()).hexdigest())
        object.__setattr__(self, "_minted_state", self._source_state())

    def _source_state(self) -> tuple[object, ...]:
        segment_state = tuple(
            tuple(getattr(row, name) for name in (
                "segment_index", "file_offset", "virtual_address", "file_size",
                "memory_size", "readable", "writable", "executable",
            ))
            for row in self.held_load_segments
        )
        anchor_state = tuple(
            tuple(getattr(row, name) for name in (
                "symbol_name", "symbol_type", "load_segment_index",
                "file_offset", "virtual_address", "symbol_size", "raw_bytes",
                "executable", "writable",
            ))
            for row in (self.syscall_gadget, self.kill_filter, self.filter_program)
        )
        return (
            self.live_parent_plan_sha256,
            self.held_elf_sha256,
            self.held_elf_size,
            self.held_manifest_sha256,
            self.held_anchor_manifest_sha256,
            segment_state,
            anchor_state,
            self.plan_sha256,
            self.schema_version,
            self.backend,
            self.observed,
            self.global_confinement,
            self.verifier_authority,
            self.rollout_authority,
            self.test_evolution_authority,
            id(self._live_parent_plan),
            id(self._anchor_manifest),
            id(self._provenance),
        )

    def _payload_bytes(self) -> bytes:
        return _canonical({
            "backend": self.backend,
            "filter_program": self.filter_program.canonical_payload(),
            "global_confinement": self.global_confinement,
            "held_elf_sha256": self.held_elf_sha256,
            "held_elf_size": self.held_elf_size,
            "held_manifest_sha256": self.held_manifest_sha256,
            "held_anchor_manifest_sha256": self.held_anchor_manifest_sha256,
            "held_load_segments": [
                segment.canonical_payload()
                for segment in self.held_load_segments
            ],
            "kill_filter": self.kill_filter.canonical_payload(),
            "live_parent_plan_sha256": self.live_parent_plan_sha256,
            "observed": self.observed,
            "rollout_authority": self.rollout_authority,
            "schema_version": self.schema_version,
            "syscall_gadget": self.syscall_gadget.canonical_payload(),
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
        }, "confined application plan")

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or self._source_state() != self._minted_state
            or type(self._live_parent_plan) is not LiveParentPlan
            or type(self._anchor_manifest) is not HeldConfinementAnchorManifest
            or self.schema_version != SCHEMA_VERSION
            or self.backend != PLAN_BACKEND
        ):
            raise ConfinedApplicationError("confined application plan provenance is stale")
        _digest(self.live_parent_plan_sha256, "live-parent plan digest")
        _digest(self.held_elf_sha256, "held ELF digest")
        _digest(self.held_manifest_sha256, "held manifest digest")
        _digest(self.held_anchor_manifest_sha256, "held anchor manifest digest")
        _uint64(self.held_elf_size, "held ELF size", positive=True)
        for value, label in (
            (self.observed, "plan observed flag"),
            (self.global_confinement, "plan global flag"),
            (self.verifier_authority, "plan verifier authority"),
            (self.rollout_authority, "plan rollout authority"),
            (self.test_evolution_authority, "plan test-evolution authority"),
        ):
            _exact_false(value, label)
        try:
            self._live_parent_plan.attest_integrity()
            self._anchor_manifest.canonical_bytes()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ConfinedApplicationError(
                "bound live-parent plan or anchor manifest is stale"
            ) from exc
        if (
            self._live_parent_plan.plan_sha256 != self.live_parent_plan_sha256
            or self._live_parent_plan.elf_sha256 != self.held_elf_sha256
            or self._live_parent_plan.elf_identity.size != self.held_elf_size
            or self._live_parent_plan.manifest_sha256 != self.held_manifest_sha256
            or self._anchor_manifest.held_elf_sha256 != self.held_elf_sha256
            or self._anchor_manifest.held_elf_size != self.held_elf_size
            or self._anchor_manifest.disassembly_manifest_sha256
            != self.held_manifest_sha256
            or self._anchor_manifest.manifest_sha256
            != self.held_anchor_manifest_sha256
        ):
            raise ConfinedApplicationError("held application differs from the live-parent plan")
        expected_segments = tuple(
            HeldLoadSegment(
                row.segment_index,
                row.file_offset,
                row.virtual_address,
                row.file_size,
                row.memory_size,
                row.readable,
                row.writable,
                row.executable,
            )
            for row in self._anchor_manifest.load_segments
        )

        if (
            self.held_load_segments != expected_segments
            or self.syscall_gadget
            != HeldSyscallGadgetAnchor(
                self._anchor_manifest.syscall_gadget.symbol_name,
                self._anchor_manifest.syscall_gadget.symbol_type,
                self._anchor_manifest.syscall_gadget.load_segment_index,
                self._anchor_manifest.syscall_gadget.file_offset,
                self._anchor_manifest.syscall_gadget.virtual_address,
                self._anchor_manifest.syscall_gadget.symbol_size,
                bytes(self._anchor_manifest.syscall_gadget.raw_bytes),
                self._anchor_manifest.syscall_gadget.executable,
                self._anchor_manifest.syscall_gadget.writable,
            )
            or self.kill_filter
            != HeldKillFilterAnchor(
                self._anchor_manifest.kill_filter.symbol_name,
                self._anchor_manifest.kill_filter.symbol_type,
                self._anchor_manifest.kill_filter.load_segment_index,
                self._anchor_manifest.kill_filter.file_offset,
                self._anchor_manifest.kill_filter.virtual_address,
                self._anchor_manifest.kill_filter.symbol_size,
                bytes(self._anchor_manifest.kill_filter.raw_bytes),
                self._anchor_manifest.kill_filter.executable,
                self._anchor_manifest.kill_filter.writable,
            )
            or self.filter_program
            != HeldFilterProgramAnchor(
                self._anchor_manifest.filter_program.symbol_name,
                self._anchor_manifest.filter_program.symbol_type,
                self._anchor_manifest.filter_program.load_segment_index,
                self._anchor_manifest.filter_program.file_offset,
                self._anchor_manifest.filter_program.virtual_address,
                self._anchor_manifest.filter_program.symbol_size,
                bytes(self._anchor_manifest.filter_program.raw_bytes),
                self._anchor_manifest.filter_program.executable,
                self._anchor_manifest.filter_program.writable,
            )
        ):
            raise ConfinedApplicationError(
                "confined application plan differs from held runner evidence"
            )
        _validate_anchors(
            self.syscall_gadget,
            self.kill_filter,
            self.filter_program,
            self.held_load_segments,
            self.held_elf_size,
        )
        encoded = self._payload_bytes()
        if hashlib.sha256(encoded).hexdigest() != self.plan_sha256:
            raise ConfinedApplicationError("confined application plan digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.plan_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("confined application plans cannot be pickled")


def make_confinement_application_plan(
    live_parent_plan: LiveParentPlan,
    anchor_manifest: HeldConfinementAnchorManifest,
) -> ConfinementApplicationPlan:
    """Bind runner-minted held evidence to one exact existing plan and ELF."""
    if type(live_parent_plan) is not LiveParentPlan:
        raise ConfinedApplicationError("live-parent plan has the wrong exact type")
    try:
        live_parent_plan.attest_integrity()
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ConfinedApplicationError("live-parent plan is forged or stale") from exc
    size = _uint64(live_parent_plan.elf_identity.size, "held ELF size", positive=True)
    _digest(live_parent_plan.plan_sha256, "live-parent plan digest")
    _digest(live_parent_plan.elf_sha256, "held ELF digest")
    _digest(live_parent_plan.manifest_sha256, "held manifest digest")
    if type(anchor_manifest) is not HeldConfinementAnchorManifest:
        raise ConfinedApplicationError(
            "held confinement evidence is not runner-minted"
        )
    try:
        anchor_manifest.canonical_bytes()
    except (AttributeError, TypeError, ValueError, RuntimeError, ToolRunnerError) as exc:
        raise ConfinedApplicationError(
            "held confinement evidence is forged or stale"
        ) from exc
    if (
        anchor_manifest.held_elf_sha256 != live_parent_plan.elf_sha256
        or anchor_manifest.held_elf_size != size
        or anchor_manifest.disassembly_manifest_sha256
        != live_parent_plan.manifest_sha256
    ):
        raise ConfinedApplicationError(
            "held confinement evidence differs from the live-parent plan"
        )
    held_load_segments = tuple(
        HeldLoadSegment(
            item.segment_index,
            item.file_offset,
            item.virtual_address,
            item.file_size,
            item.memory_size,
            item.readable,
            item.writable,
            item.executable,
        )
        for item in anchor_manifest.load_segments
    )
    syscall_gadget = HeldSyscallGadgetAnchor(
        anchor_manifest.syscall_gadget.symbol_name,
        anchor_manifest.syscall_gadget.symbol_type,
        anchor_manifest.syscall_gadget.load_segment_index,
        anchor_manifest.syscall_gadget.file_offset,
        anchor_manifest.syscall_gadget.virtual_address,
        anchor_manifest.syscall_gadget.symbol_size,
        bytes(anchor_manifest.syscall_gadget.raw_bytes),
        anchor_manifest.syscall_gadget.executable,
        anchor_manifest.syscall_gadget.writable,
    )
    kill_filter = HeldKillFilterAnchor(
        anchor_manifest.kill_filter.symbol_name,
        anchor_manifest.kill_filter.symbol_type,
        anchor_manifest.kill_filter.load_segment_index,
        anchor_manifest.kill_filter.file_offset,
        anchor_manifest.kill_filter.virtual_address,
        anchor_manifest.kill_filter.symbol_size,
        bytes(anchor_manifest.kill_filter.raw_bytes),
        anchor_manifest.kill_filter.executable,
        anchor_manifest.kill_filter.writable,
    )
    filter_program = HeldFilterProgramAnchor(
        anchor_manifest.filter_program.symbol_name,
        anchor_manifest.filter_program.symbol_type,
        anchor_manifest.filter_program.load_segment_index,
        anchor_manifest.filter_program.file_offset,
        anchor_manifest.filter_program.virtual_address,
        anchor_manifest.filter_program.symbol_size,
        bytes(anchor_manifest.filter_program.raw_bytes),
        anchor_manifest.filter_program.executable,
        anchor_manifest.filter_program.writable,
    )
    _validate_anchors(
        syscall_gadget,
        kill_filter,
        filter_program,
        held_load_segments,
        size,
    )
    result = ConfinementApplicationPlan(
        _TOKEN,
        live_parent_plan=live_parent_plan,
        anchor_manifest=anchor_manifest,
        held_load_segments=held_load_segments,
        syscall_gadget=syscall_gadget,
        kill_filter=kill_filter,
        filter_program=filter_program,
    )
    result.canonical_bytes()
    return result


@dataclass(frozen=True, slots=True)
class RuntimeAnchorBinding:
    """One held symbol's exact root-map relation and two live observations."""

    symbol_name: str
    load_segment_index: int
    file_offset: int
    object_virtual_address: int
    runtime_start: int
    runtime_end: int
    map_start: int
    map_end: int
    map_permissions: str
    map_file_offset: int
    load_bias: int
    expected_live_bytes: bytes
    first_live_bytes: bytes
    second_live_bytes: bytes

    def canonical_payload(self) -> dict[str, object]:
        if type(self.symbol_name) is not str or self.symbol_name not in {
            SYSCALL_GADGET_SYMBOL, KILL_FILTER_SYMBOL, FILTER_PROGRAM_SYMBOL
        }:
            raise ConfinedApplicationError("runtime anchor symbol is unknown")
        _uint64(self.load_segment_index, "runtime anchor load-segment index")
        _uint64(self.file_offset, "runtime anchor file offset")
        _uint64(self.object_virtual_address, "runtime anchor object virtual address", positive=True)
        if type(self.expected_live_bytes) is not bytes or not self.expected_live_bytes:
            raise ConfinedApplicationError("runtime anchor expected bytes are malformed")
        if _checked_end(self.runtime_start, len(self.expected_live_bytes), "runtime anchor") != self.runtime_end:
            raise ConfinedApplicationError("runtime anchor span has the wrong length")
        _uint64(self.map_start, "runtime anchor map start", positive=True)
        _uint64(self.map_end, "runtime anchor map end", positive=True)
        if (
            self.map_end <= self.map_start
            or not self.map_start <= self.runtime_start < self.runtime_end <= self.map_end
            or type(self.map_permissions) is not str
            or re.fullmatch(r"[r-][w-][x-][ps]", self.map_permissions) is None
        ):
            raise ConfinedApplicationError("runtime anchor map relation is malformed")
        _uint64(self.map_file_offset, "runtime anchor map offset")
        _uint64(self.load_bias, "runtime anchor load bias")
        if (
            self.object_virtual_address > _UINT64_MAX - self.load_bias
            or self.object_virtual_address + self.load_bias != self.runtime_start
            or self.file_offset < self.map_file_offset
            or self.file_offset - self.map_file_offset > _UINT64_MAX - self.map_start
            or self.map_start + self.file_offset - self.map_file_offset
            != self.runtime_start
            or self.map_file_offset > _UINT64_MAX - (self.map_end - self.map_start)
            or self.file_offset > _UINT64_MAX - len(self.expected_live_bytes)
            or self.file_offset + len(self.expected_live_bytes)
            > self.map_file_offset + self.map_end - self.map_start
        ):
            raise ConfinedApplicationError("runtime anchor file, virtual, and map relations differ")
        expected_permissions = (
            "r-xp" if self.symbol_name == SYSCALL_GADGET_SYMBOL else "r--p"
        )
        if self.map_permissions != expected_permissions:
            raise ConfinedApplicationError("runtime anchor map permissions are wrong")
        if (
            type(self.first_live_bytes) is not bytes
            or type(self.second_live_bytes) is not bytes
            or self.first_live_bytes != self.expected_live_bytes
            or self.second_live_bytes != self.expected_live_bytes
        ):
            raise ConfinedApplicationError("runtime anchor live reads differ")
        return {
            "expected_live_bytes_hex": self.expected_live_bytes.hex(),
            "first_live_bytes_sha256": hashlib.sha256(self.first_live_bytes).hexdigest(),
            "load_bias": self.load_bias,
            "load_segment_index": self.load_segment_index,
            "map_end": self.map_end,
            "map_file_offset": self.map_file_offset,
            "map_permissions": self.map_permissions,
            "map_start": self.map_start,
            "file_offset": self.file_offset,
            "object_virtual_address": self.object_virtual_address,
            "runtime_end": self.runtime_end,
            "runtime_start": self.runtime_start,
            "second_live_bytes_sha256": hashlib.sha256(self.second_live_bytes).hexdigest(),
            "symbol_name": self.symbol_name,
        }


def _runtime_anchor_state(anchor: RuntimeAnchorBinding) -> tuple[object, ...]:
    """Capture every primitive row field for post-mint mutation detection."""
    if type(anchor) is not RuntimeAnchorBinding:
        raise ConfinedApplicationError("runtime anchor has the wrong exact type")
    return (
        anchor.symbol_name,
        anchor.load_segment_index,
        anchor.file_offset,
        anchor.object_virtual_address,
        anchor.runtime_start,
        anchor.runtime_end,
        anchor.map_start,
        anchor.map_end,
        anchor.map_permissions,
        anchor.map_file_offset,
        anchor.load_bias,
        anchor.expected_live_bytes,
        anchor.first_live_bytes,
        anchor.second_live_bytes,
    )


@dataclass(frozen=True, slots=True, init=False)
class ConfinementApplicationRuntimeBinding:
    """Snapshot-only runtime placement of the three held application anchors."""

    application_plan_sha256: str
    live_parent_plan_sha256: str
    snapshot_sha256: str
    object_seal_sha256: str
    tracee_pid: int
    start_time_ticks: int
    root_object_index: int
    root_load_bias: int
    syscall_gadget: RuntimeAnchorBinding
    kill_filter: RuntimeAnchorBinding
    filter_program: RuntimeAnchorBinding
    binding_sha256: str
    schema_version: int
    backend: str
    observed: bool
    global_confinement: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _application_plan: ConfinementApplicationPlan = field(repr=False, compare=False)
    _snapshot: RuntimeSnapshot = field(repr=False, compare=False)
    _object_seal: RuntimeObjectSeal = field(repr=False, compare=False)
    _minted_state: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(self, token: object, *, application_plan: ConfinementApplicationPlan, snapshot: RuntimeSnapshot, object_seal: RuntimeObjectSeal, root_object_index: int, root_load_bias: int, syscall_gadget: RuntimeAnchorBinding, kill_filter: RuntimeAnchorBinding, filter_program: RuntimeAnchorBinding) -> None:
        if token is not _TOKEN:
            raise TypeError("ConfinementApplicationRuntimeBinding is minted by its factory")
        values: dict[str, object] = {
            "application_plan_sha256": application_plan.plan_sha256,
            "live_parent_plan_sha256": application_plan.live_parent_plan_sha256,
            "snapshot_sha256": runtime_snapshot_digest(snapshot),
            "object_seal_sha256": object_seal.digest(),
            "tracee_pid": snapshot.tracee_pid,
            "start_time_ticks": snapshot.start_time_ticks,
            "root_object_index": root_object_index,
            "root_load_bias": root_load_bias,
            "syscall_gadget": syscall_gadget,
            "kill_filter": kill_filter,
            "filter_program": filter_program,
            "schema_version": SCHEMA_VERSION,
            "backend": RUNTIME_BACKEND,
            "observed": False,
            "global_confinement": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_application_plan": application_plan,
            "_snapshot": snapshot,
            "_object_seal": object_seal,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            hashlib.sha256(self._payload_bytes()).hexdigest(),
        )
        object.__setattr__(self, "_minted_state", self._source_state())

    def _source_state(self) -> tuple[object, ...]:
        return (
            self.application_plan_sha256, self.live_parent_plan_sha256,
            self.snapshot_sha256, self.object_seal_sha256, self.tracee_pid,
            self.start_time_ticks, self.root_object_index, self.root_load_bias,
            self.binding_sha256,
            id(self.syscall_gadget), _runtime_anchor_state(self.syscall_gadget),
            id(self.kill_filter), _runtime_anchor_state(self.kill_filter),
            id(self.filter_program), _runtime_anchor_state(self.filter_program),
            self.schema_version, self.backend, self.observed,
            self.global_confinement, self.verifier_authority,
            self.rollout_authority, self.test_evolution_authority,
            id(self._application_plan), id(self._snapshot), id(self._object_seal),
            id(self._provenance),
        )

    def _payload_bytes(self) -> bytes:
        return _canonical({
            "application_plan_sha256": self.application_plan_sha256,
            "backend": self.backend,
            "filter_program": self.filter_program.canonical_payload(),
            "global_confinement": self.global_confinement,
            "kill_filter": self.kill_filter.canonical_payload(),
            "live_parent_plan_sha256": self.live_parent_plan_sha256,
            "object_seal_sha256": self.object_seal_sha256,
            "observed": self.observed,
            "rollout_authority": self.rollout_authority,
            "root_load_bias": self.root_load_bias,
            "root_object_index": self.root_object_index,
            "schema_version": self.schema_version,
            "snapshot_sha256": self.snapshot_sha256,
            "start_time_ticks": self.start_time_ticks,
            "syscall_gadget": self.syscall_gadget.canonical_payload(),
            "test_evolution_authority": self.test_evolution_authority,
            "tracee_pid": self.tracee_pid,
            "verifier_authority": self.verifier_authority,
        }, "confined application runtime binding")

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or self._source_state() != self._minted_state
            or type(self._application_plan) is not ConfinementApplicationPlan
            or type(self._snapshot) is not RuntimeSnapshot
            or type(self._object_seal) is not RuntimeObjectSeal
            or self.schema_version != SCHEMA_VERSION
            or self.backend != RUNTIME_BACKEND
        ):
            raise ConfinedApplicationError("runtime application binding provenance is stale")
        self._application_plan.canonical_bytes()
        if (
            self._application_plan.plan_sha256 != self.application_plan_sha256
            or self._application_plan.live_parent_plan_sha256
            != self.live_parent_plan_sha256
        ):
            raise ConfinedApplicationError(
                "runtime application plan binding differs"
            )
        try:
            snapshot_sha256 = runtime_snapshot_digest(self._snapshot)
            seal_sha256 = self._object_seal.digest()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ConfinedApplicationError("runtime application evidence is stale") from exc
        if (
            snapshot_sha256 != self.snapshot_sha256
            or seal_sha256 != self.object_seal_sha256
            or self._object_seal.snapshot_pid != self.tracee_pid
            or self._object_seal.snapshot_start_time_ticks != self.start_time_ticks
            or self._object_seal.snapshot_sha256 != self.snapshot_sha256
        ):
            raise ConfinedApplicationError("runtime application snapshot binding differs")
        root = _bind_runtime_object_evidence(
            self._application_plan, self._snapshot, self._object_seal
        )
        if root.object_index != self.root_object_index:
            raise ConfinedApplicationError(
                "runtime root object differs from the minted binding"
            )
        _uint64(self.root_object_index, "runtime root object index")
        if type(self.root_load_bias) is not int or self.root_load_bias != 0:
            raise ConfinedApplicationError("confined ET_EXEC root load bias must be zero")
        held_rows = (
            (self.syscall_gadget, self._application_plan.syscall_gadget),
            (self.kill_filter, self._application_plan.kill_filter),
            (self.filter_program, self._application_plan.filter_program),
        )
        for runtime_anchor, held_anchor in held_rows:
            if type(runtime_anchor) is not RuntimeAnchorBinding:
                raise ConfinedApplicationError("runtime anchor has the wrong exact type")
            runtime_anchor.canonical_payload()
            if (
                runtime_anchor.symbol_name != held_anchor.symbol_name
                or runtime_anchor.load_segment_index
                != held_anchor.load_segment_index
                or runtime_anchor.file_offset != held_anchor.file_offset
                or runtime_anchor.object_virtual_address
                != held_anchor.virtual_address
                or runtime_anchor.load_bias != self.root_load_bias
            ):
                raise ConfinedApplicationError("runtime anchor differs from held metadata")
        if (
            self.syscall_gadget.expected_live_bytes
            != self._application_plan.syscall_gadget.raw_bytes
            or self.kill_filter.expected_live_bytes
            != self._application_plan.kill_filter.raw_bytes
            or self.filter_program.expected_live_bytes[:8]
            != self._application_plan.filter_program.raw_bytes[:8]
            or self.filter_program.expected_live_bytes[8:]
            != self.kill_filter.runtime_start.to_bytes(8, "little")
        ):
            raise ConfinedApplicationError("runtime anchor bytes differ from held application")
        for value, label in (
            (self.observed, "runtime observed flag"),
            (self.global_confinement, "runtime global flag"),
            (self.verifier_authority, "runtime verifier authority"),
            (self.rollout_authority, "runtime rollout authority"),
            (self.test_evolution_authority, "runtime test-evolution authority"),
        ):
            _exact_false(value, label)
        encoded = self._payload_bytes()
        if hashlib.sha256(encoded).hexdigest() != self.binding_sha256:
            raise ConfinedApplicationError("runtime application binding digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("runtime application bindings cannot be pickled")


def _clone_snapshot(snapshot: RuntimeSnapshot) -> RuntimeSnapshot:
    if type(snapshot) is not RuntimeSnapshot:
        raise ConfinedApplicationError("runtime snapshot has the wrong exact type")
    try:
        return RuntimeSnapshot(
            snapshot.tracee_pid,
            snapshot.start_time_ticks,
            RuntimeExecutable(snapshot.executable.target, snapshot.executable.device, snapshot.executable.inode, snapshot.executable.sha256),
            tuple(RuntimeMap(row.start, row.end, row.permissions, row.file_offset, row.device, row.inode, row.path) for row in snapshot.maps),
            tuple(snapshot.tids),
            tuple(RuntimeFd(row.number, row.target, row.flags, row.device, row.inode) for row in snapshot.fds),
            credentials=RuntimeCredentials(
                tuple(snapshot.credentials.uids), tuple(snapshot.credentials.gids),
                tuple(snapshot.credentials.supplementary_groups),
                snapshot.credentials.cap_inheritable, snapshot.credentials.cap_permitted,
                snapshot.credentials.cap_effective, snapshot.credentials.cap_bounding,
                snapshot.credentials.cap_ambient, snapshot.credentials.no_new_privs,
                snapshot.credentials.seccomp_mode, snapshot.credentials.seccomp_filters,
            ),
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfinedApplicationError("runtime snapshot is forged or stale") from exc


def _runtime_anchor(
    anchor: _HeldAnchor,
    root_maps: tuple[RuntimeObjectMap, ...],
    snapshot_maps: tuple[RuntimeMap, ...],
    load_bias: int,
    expected_bytes: bytes,
    read_memory: Callable[[int, int], bytes],
) -> RuntimeAnchorBinding:
    runtime_start = anchor.virtual_address + load_bias
    if runtime_start > _UINT64_MAX:
        raise ConfinedApplicationError("runtime anchor load relation overflows uint64")
    runtime_end = _checked_end(runtime_start, anchor.symbol_size, "runtime anchor")
    matching = tuple(row for row in root_maps if row.file_offset <= anchor.file_offset and _anchor_end(anchor) <= row.file_end)
    if len(matching) != 1:
        raise ConfinedApplicationError("runtime anchor lacks one root object map")
    row = matching[0]
    mapped_start = row.start + anchor.file_offset - row.file_offset
    if mapped_start != runtime_start or runtime_end > row.end:
        raise ConfinedApplicationError("runtime anchor map and load-bias relations differ")
    expected_permissions = "r-xp" if anchor.executable else "r--p"
    if row.permissions != expected_permissions:
        raise ConfinedApplicationError("runtime anchor map permissions are wrong")
    if sum(
        item.start == row.start and item.end == row.end
        and item.permissions == row.permissions and item.file_offset == row.file_offset
        and item.device == row.device and item.inode == row.inode
        for item in snapshot_maps
    ) != 1:
        raise ConfinedApplicationError("object-seal map differs from runtime snapshot")
    reads: list[bytes] = []
    for _ordinal in range(2):
        try:
            value = read_memory(runtime_start, anchor.symbol_size)
        except Exception as exc:
            raise ConfinedApplicationError("runtime anchor read failed") from exc
        if type(value) is not bytes or value != expected_bytes:
            raise ConfinedApplicationError("runtime anchor read was short or changed")
        reads.append(bytes(value))
    return RuntimeAnchorBinding(
        anchor.symbol_name, anchor.load_segment_index,
        anchor.file_offset, anchor.virtual_address,
        runtime_start, runtime_end,
        row.start, row.end, row.permissions, row.file_offset, load_bias,
        bytes(expected_bytes), reads[0], reads[1],
    )


def _bind_runtime_object_evidence(
    application_plan: ConfinementApplicationPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal,
) -> RuntimeHeldObject:
    """Reattest one full stopped snapshot against the plan's exact policy."""
    live_parent_plan = application_plan._live_parent_plan
    policy = live_parent_plan.live_object_policy
    if type(policy) is not LiveObjectPolicy:
        raise ConfinedApplicationError(
            "confined application requires one exact live-object policy"
        )
    try:
        policy.canonical_bytes()
        _reattest_runtime_object_seal(policy, object_seal)
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise ConfinedApplicationError(
            "runtime object seal policy or provenance is forged or stale"
        ) from exc
    if (
        object_seal.closure_sha256 != policy.expected_closure_sha256
        or object_seal.kernel_policy != policy.kernel_policy
        or object_seal.kernel_policy.digest()
        != policy.expected_kernel_policy_sha256
    ):
        raise ConfinedApplicationError(
            "runtime object seal differs from the live-parent policy"
        )

    runtime_path = live_parent_plan.runtime_app_path
    executable = snapshot.executable
    try:
        manifest_root = policy.manifest.objects[0]
    except (AttributeError, IndexError, TypeError) as exc:
        raise ConfinedApplicationError(
            "live-object policy lacks one exact root manifest object"
        ) from exc
    if (
        policy.root_path != runtime_path
        or manifest_root.role != "root"
        or manifest_root.canonical_path != runtime_path
        or manifest_root.sha256 != application_plan.held_elf_sha256
        or manifest_root.size != application_plan.held_elf_size
        or executable.target != runtime_path
        or executable.sha256 != application_plan.held_elf_sha256
    ):
        raise ConfinedApplicationError(
            "runtime executable or policy root differs from the application plan"
        )
    if not object_seal.held_objects:
        raise ConfinedApplicationError("runtime object seal lacks the root held object")
    root = object_seal.held_objects[0]
    if (
        type(root) is not RuntimeHeldObject
        or root.object_index != 0
        or root.canonical_path != runtime_path
        or root.canonical_path != executable.target
        or root.sha256 != application_plan.held_elf_sha256
        or root.sha256 != executable.sha256
        or root.size != application_plan.held_elf_size
        or root.device != executable.device
        or root.inode != executable.inode
    ):
        raise ConfinedApplicationError(
            "runtime root held object differs from the executed image"
        )

    try:
        projected_maps = tuple(
            RuntimeMap(
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            )
            for row in object_seal.maps
        )
        projected_writable_fds = tuple(
            RuntimeWritableFd(row.number, row.target, row.device, row.inode)
            for row in snapshot.fds
            if row.flags & os.O_ACCMODE in {os.O_WRONLY, os.O_RDWR}
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfinedApplicationError(
            "runtime object seal projection is malformed"
        ) from exc
    if projected_maps != snapshot.maps:
        raise ConfinedApplicationError(
            "runtime object seal maps differ from the complete runtime snapshot"
        )
    if projected_writable_fds != object_seal.writable_fds:
        raise ConfinedApplicationError(
            "runtime object seal writable fds differ from complete fd flags"
        )
    root_maps = tuple(
        row
        for row in object_seal.maps
        if row.device == root.device and row.inode == root.inode
    )
    snapshot_root_maps = tuple(
        row
        for row in snapshot.maps
        if row.device == root.device and row.inode == root.inode
    )
    if (
        not root_maps
        or any(row.path != runtime_path for row in root_maps)
        or tuple(
            RuntimeMap(
                row.start,
                row.end,
                row.permissions,
                row.file_offset,
                row.device,
                row.inode,
                row.path,
            )
            for row in root_maps
        )
        != snapshot_root_maps
    ):
        raise ConfinedApplicationError(
            "runtime root maps are not the canonical complete snapshot subset"
        )
    return root


def bind_confinement_application_runtime(
    application_plan: ConfinementApplicationPlan,
    snapshot: RuntimeSnapshot,
    object_seal: RuntimeObjectSeal,
    read_memory: Callable[[int, int], bytes],
) -> ConfinementApplicationRuntimeBinding:
    """Bind exact root-object maps and two reads per anchor at one stop."""
    if (
        type(application_plan) is not ConfinementApplicationPlan
        or type(snapshot) is not RuntimeSnapshot
        or type(object_seal) is not RuntimeObjectSeal
        or not callable(read_memory)
    ):
        raise ConfinedApplicationError("runtime binding inputs have wrong exact types")
    application_plan.canonical_bytes()
    try:
        source_snapshot_sha256 = runtime_snapshot_digest(snapshot)
        owned_snapshot = _clone_snapshot(snapshot)
        snapshot_sha256 = runtime_snapshot_digest(owned_snapshot)
        if (
            runtime_snapshot_digest(snapshot) != source_snapshot_sha256
            or snapshot_sha256 != source_snapshot_sha256
        ):
            raise ConfinedApplicationError(
                "runtime snapshot changed while it was defensively copied"
            )
    except (AttributeError, TypeError, ValueError) as exc:
        if type(exc) is ConfinedApplicationError:
            raise
        raise ConfinedApplicationError("runtime snapshot is forged or stale") from exc
    if (
        object_seal.snapshot_pid != owned_snapshot.tracee_pid
        or object_seal.snapshot_start_time_ticks != owned_snapshot.start_time_ticks
        or object_seal.snapshot_sha256 != snapshot_sha256
    ):
        raise ConfinedApplicationError("runtime seal does not bind the application snapshot")
    root = _bind_runtime_object_evidence(
        application_plan, owned_snapshot, object_seal
    )
    biases = tuple(value for index, value in object_seal.load_biases if index == root.object_index)
    if len(biases) != 1:
        raise ConfinedApplicationError("runtime root object lacks one load bias")
    load_bias = _uint64(biases[0], "root load bias")
    if load_bias != 0:
        raise ConfinedApplicationError("confined ET_EXEC root load bias must be zero")
    root_maps = tuple(row for row in object_seal.maps if row.device == root.device and row.inode == root.inode)
    if not root_maps:
        raise ConfinedApplicationError("runtime root object has no maps")
    gadget = _runtime_anchor(application_plan.syscall_gadget, root_maps, owned_snapshot.maps, load_bias, application_plan.syscall_gadget.raw_bytes, read_memory)
    kill_filter = _runtime_anchor(application_plan.kill_filter, root_maps, owned_snapshot.maps, load_bias, application_plan.kill_filter.raw_bytes, read_memory)
    runtime_filter_pointer = application_plan.kill_filter.virtual_address + load_bias
    if runtime_filter_pointer > _UINT64_MAX:
        raise ConfinedApplicationError("runtime fprog pointer overflows uint64")
    fprog_bytes = application_plan.filter_program.raw_bytes[:8] + runtime_filter_pointer.to_bytes(8, "little")
    filter_program = _runtime_anchor(application_plan.filter_program, root_maps, owned_snapshot.maps, load_bias, fprog_bytes, read_memory)
    result = ConfinementApplicationRuntimeBinding(
        _TOKEN,
        application_plan=application_plan,
        snapshot=owned_snapshot,
        object_seal=object_seal,
        root_object_index=root.object_index,
        root_load_bias=load_bias,
        syscall_gadget=gadget,
        kill_filter=kill_filter,
        filter_program=filter_program,
    )
    result.canonical_bytes()
    return result


def _protected_load_segment(
    application_plan: ConfinementApplicationPlan,
    segment_index: int,
) -> ProtectedHeldObjectLoadSegment:
    matches = tuple(
        row
        for row in application_plan.held_load_segments
        if row.segment_index == segment_index
    )
    if len(matches) != 1:
        raise ConfinedApplicationError(
            "I4D0 anchor lacks one exact held load segment"
        )
    row = matches[0]
    return ProtectedHeldObjectLoadSegment(
        row.file_offset,
        row.virtual_address,
        row.file_size,
    )


def _materialize_i4d0_anchors(
    application_plan: ConfinementApplicationPlan,
    runtime_binding: ConfinementApplicationRuntimeBinding,
) -> tuple[HeldSyscallGadget, HeldKillAllSeccompProgram]:
    """Convert already-attested held/runtime rows to exact I4D0 values."""
    gadget = HeldSyscallGadget(
        held_object_sha256=application_plan.held_elf_sha256,
        held_object_size=application_plan.held_elf_size,
        object_virtual_address=application_plan.syscall_gadget.virtual_address,
        file_offset=application_plan.syscall_gadget.file_offset,
        load_segment=_protected_load_segment(
            application_plan,
            application_plan.syscall_gadget.load_segment_index,
        ),
        runtime_address=runtime_binding.syscall_gadget.runtime_start,
        instruction_bytes=bytes(runtime_binding.syscall_gadget.expected_live_bytes),
    )
    program = HeldKillAllSeccompProgram(
        held_object_sha256=application_plan.held_elf_sha256,
        held_object_size=application_plan.held_elf_size,
        fprog_object_virtual_address=application_plan.filter_program.virtual_address,
        fprog_file_offset=application_plan.filter_program.file_offset,
        fprog_load_segment=_protected_load_segment(
            application_plan,
            application_plan.filter_program.load_segment_index,
        ),
        fprog_runtime_address=runtime_binding.filter_program.runtime_start,
        instruction_object_virtual_address=application_plan.kill_filter.virtual_address,
        instruction_file_offset=application_plan.kill_filter.file_offset,
        instruction_load_segment=_protected_load_segment(
            application_plan,
            application_plan.kill_filter.load_segment_index,
        ),
        instruction_runtime_address=runtime_binding.kill_filter.runtime_start,
        held_fprog_bytes=bytes(application_plan.filter_program.raw_bytes),
        runtime_fprog_bytes=bytes(runtime_binding.filter_program.expected_live_bytes),
        instruction_bytes=bytes(runtime_binding.kill_filter.expected_live_bytes),
        instructions=(
            ClassicBpfInstruction(
                CBPF_RET_K,
                0,
                0,
                SECCOMP_RET_KILL_PROCESS,
            ),
        ),
    )
    try:
        gadget.canonical_bytes()
        program.canonical_bytes()
    except (TypeError, ValueError, RuntimeError, ProtectedWindowConfinementError) as exc:
        raise ConfinedApplicationError(
            "confined application cannot materialize exact I4D0 anchors"
        ) from exc
    return gadget, program


@dataclass(frozen=True, slots=True, init=False)
class ConfinementI4D0Bridge:
    """Provenance-minted conversion from exact I4D1A evidence to I4D0."""

    application_plan_sha256: str
    runtime_binding_sha256: str
    syscall_gadget: HeldSyscallGadget
    kill_all_program: HeldKillAllSeccompProgram
    bridge_sha256: str
    observed: bool
    global_confinement: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _application_plan: ConfinementApplicationPlan = field(repr=False, compare=False)
    _runtime_binding: ConfinementApplicationRuntimeBinding = field(
        repr=False, compare=False
    )
    _minted_state: tuple[object, ...] = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        application_plan: ConfinementApplicationPlan,
        runtime_binding: ConfinementApplicationRuntimeBinding,
        syscall_gadget: HeldSyscallGadget,
        kill_all_program: HeldKillAllSeccompProgram,
    ) -> None:
        if token is not _I4D0_BRIDGE_TOKEN:
            raise TypeError("ConfinementI4D0Bridge is minted by its factory")
        values: dict[str, object] = {
            "application_plan_sha256": application_plan.plan_sha256,
            "runtime_binding_sha256": runtime_binding.binding_sha256,
            "syscall_gadget": syscall_gadget,
            "kill_all_program": kill_all_program,
            "observed": False,
            "global_confinement": False,
            "non_authoritative": True,
            "verifier_authority": False,
            "rollout_authority": False,
            "test_evolution_authority": False,
            "_application_plan": application_plan,
            "_runtime_binding": runtime_binding,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "bridge_sha256", hashlib.sha256(self._payload_bytes()).hexdigest())
        object.__setattr__(self, "_minted_state", self._source_state())

    def _source_state(self) -> tuple[object, ...]:
        return (
            self.application_plan_sha256,
            self.runtime_binding_sha256,
            self.syscall_gadget.digest(),
            self.kill_all_program.digest(),
            self.bridge_sha256,
            self.observed,
            self.global_confinement,
            self.non_authoritative,
            self.verifier_authority,
            self.rollout_authority,
            self.test_evolution_authority,
            id(self._application_plan),
            id(self._runtime_binding),
            id(self._provenance),
        )

    def _payload_bytes(self) -> bytes:
        return _canonical({
            "application_plan_sha256": self.application_plan_sha256,
            "global_confinement": self.global_confinement,
            "kill_all_program_sha256": self.kill_all_program.digest(),
            "non_authoritative": self.non_authoritative,
            "observed": self.observed,
            "rollout_authority": self.rollout_authority,
            "runtime_binding_sha256": self.runtime_binding_sha256,
            "syscall_gadget_sha256": self.syscall_gadget.digest(),
            "test_evolution_authority": self.test_evolution_authority,
            "verifier_authority": self.verifier_authority,
        }, "confinement I4D0 bridge")

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _I4D0_BRIDGE_TOKEN
            or type(self._application_plan) is not ConfinementApplicationPlan
            or type(self._runtime_binding) is not ConfinementApplicationRuntimeBinding
        ):
            raise ConfinedApplicationError("confinement I4D0 bridge provenance is stale")
        self._application_plan.canonical_bytes()
        self._runtime_binding.canonical_bytes()
        if (
            self._runtime_binding._application_plan is not self._application_plan
            or self.application_plan_sha256 != self._application_plan.plan_sha256
            or self.runtime_binding_sha256 != self._runtime_binding.binding_sha256
        ):
            raise ConfinedApplicationError("confinement I4D0 retained sources differ")
        expected_gadget, expected_program = _materialize_i4d0_anchors(
            self._application_plan,
            self._runtime_binding,
        )
        if (
            self.syscall_gadget != expected_gadget
            or self.kill_all_program != expected_program
            or self._source_state() != self._minted_state
        ):
            raise ConfinedApplicationError("confinement I4D0 bridge is stale")
        for value, label in (
            (self.observed, "bridge observed flag"),
            (self.global_confinement, "bridge global flag"),
            (self.verifier_authority, "bridge verifier authority"),
            (self.rollout_authority, "bridge rollout authority"),
            (self.test_evolution_authority, "bridge test-evolution authority"),
        ):
            _exact_false(value, label)
        if type(self.non_authoritative) is not bool or self.non_authoritative is not True:
            raise ConfinedApplicationError("bridge non-authoritative flag must remain true")
        encoded = self._payload_bytes()
        if hashlib.sha256(encoded).hexdigest() != self.bridge_sha256:
            raise ConfinedApplicationError("confinement I4D0 bridge digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.bridge_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("confinement I4D0 bridges cannot be pickled")


def make_confinement_i4d0_bridge(
    application_plan: ConfinementApplicationPlan,
    runtime_binding: ConfinementApplicationRuntimeBinding,
) -> ConfinementI4D0Bridge:
    """Cross-bind exact held and live anchor bytes into I4D0 evidence."""
    if (
        type(application_plan) is not ConfinementApplicationPlan
        or type(runtime_binding) is not ConfinementApplicationRuntimeBinding
    ):
        raise ConfinedApplicationError("I4D0 bridge inputs have wrong exact types")
    application_plan.canonical_bytes()
    runtime_binding.canonical_bytes()
    if (
        runtime_binding._application_plan is not application_plan
        or runtime_binding.application_plan_sha256 != application_plan.plan_sha256
    ):
        raise ConfinedApplicationError("I4D0 bridge inputs belong to different plans")
    gadget, program = _materialize_i4d0_anchors(application_plan, runtime_binding)
    result = ConfinementI4D0Bridge(
        _I4D0_BRIDGE_TOKEN,
        application_plan=application_plan,
        runtime_binding=runtime_binding,
        syscall_gadget=gadget,
        kill_all_program=program,
    )
    result.canonical_bytes()
    return result
