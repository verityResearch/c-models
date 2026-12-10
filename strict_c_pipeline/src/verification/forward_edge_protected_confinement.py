"""Pure evidence contract for one protected typed-collector window.

This module does not observe a process.  A live parent may use the contract to
bind already-collected evidence that its protected window admitted no syscall,
signal/ucontext, topology, executable-map, descriptor, or text mutation.  The
contract is deliberately local to that window and carries no verifier or
rollout authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import NoReturn


SCHEMA_VERSION = 3
BACKEND = "protected-window-confinement-contract-x86_64-v3"
# Match the current v5d8h transport's exact worst-case frame/wire/memory cap.
# Keeping the pure schema at that bound also guarantees its canonical record
# fits below MAX_CANONICAL_BYTES; a nominally accepted count must not fail only
# when the final transcript is materialized.
MAX_STEPS = 1_222
MAX_CANONICAL_BYTES = 8 * 1024 * 1024
SECCOMP_SYSCALL_NR_X86_64 = 317
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_TSYNC = 1
SECCOMP_RET_KILL_PROCESS = 0x80000000
MAX_BPF_INSTRUCTIONS = 4_096
CBPF_RET_K = 0x06
PTRACE_EVENT_SECCOMP = 7
PTRACE_SECCOMP_TAG = 0x0D8E
SIGTRAP = 5
PTRACE_O_TRACESYSGOOD_BIT = 0x80
SYSCALL_GADGET_BYTES = b"\x0f\x05"
KILL_PROCESS_INSTRUCTION_BYTES = bytes.fromhex("0600000000000080")
_UINT64_MAX = (1 << 64) - 1
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = object()


class ProtectedWindowConfinementError(RuntimeError):
    """Protected-window evidence cannot be bound exactly."""


@dataclass(frozen=True, slots=True)
class RestoredStateSeal:
    """Exact pre/post digest and restoration truth for one setup-state domain."""

    domain: str
    before_sha256: str
    after_sha256: str
    restored: bool

    def canonical_bytes(self, expected_domain: str) -> bytes:
        if type(self.domain) is not str or self.domain != expected_domain:
            raise ProtectedWindowConfinementError(
                "protected-window setup restoration domain is missing or duplicated"
            )
        _digest(self.before_sha256, f"{expected_domain} before state")
        _digest(self.after_sha256, f"{expected_domain} after state")
        _exact_bool(self.restored, f"{expected_domain} restored flag", True)
        if self.before_sha256 != self.after_sha256:
            raise ProtectedWindowConfinementError(
                f"protected-window setup did not restore {expected_domain}"
            )
        return _record(f"setup-restoration-{expected_domain}", (
            ("domain", self.domain.encode("ascii")),
            ("before_sha256", _d(self.before_sha256)),
            ("after_sha256", _d(self.after_sha256)),
            ("restored", _b(self.restored)),
        ))


@dataclass(frozen=True, slots=True)
class CredentialBoundaryRestoration:
    """Credential identity restoration with the intentional filter delta."""

    uid: RestoredStateSeal
    gid: RestoredStateSeal
    groups: RestoredStateSeal
    capabilities: RestoredStateSeal
    no_new_privs: RestoredStateSeal
    seccomp_mode: RestoredStateSeal
    filter_count_before: int
    filter_count_after: int

    def canonical_bytes(self) -> bytes:
        fields: list[tuple[str, bytes]] = []
        for domain, value in (
            ("uid", self.uid),
            ("gid", self.gid),
            ("groups", self.groups),
            ("capabilities", self.capabilities),
            ("no_new_privs", self.no_new_privs),
            ("seccomp_mode", self.seccomp_mode),
        ):
            if type(value) is not RestoredStateSeal:
                raise ProtectedWindowConfinementError(
                    f"protected-window credential {domain} has the wrong exact type"
                )
            fields.append((domain, value.canonical_bytes(domain)))
        _uint64(self.filter_count_before, "credential filter count before", positive=True)
        _uint64(self.filter_count_after, "credential filter count after", positive=True)
        if (
            self.filter_count_before >= _UINT64_MAX
            or self.filter_count_after != self.filter_count_before + 1
        ):
            raise ProtectedWindowConfinementError(
                "protected-window credential boundary has the wrong filter delta"
            )
        fields.extend((
            ("filter_count_before", _u(self.filter_count_before)),
            ("filter_count_after", _u(self.filter_count_after)),
        ))
        return _record("credential-boundary-restoration", tuple(fields))


@dataclass(frozen=True, slots=True)
class SetupRestorationEvidence:
    """Tracee state restored except for the explicit seccomp-filter increment."""

    gprs: RestoredStateSeal
    flags: RestoredStateSeal
    ssp: RestoredStateSeal
    xstate: RestoredStateSeal
    signal_mask: RestoredStateSeal
    executable_maps: RestoredStateSeal
    fd_table: RestoredStateSeal
    tasks: RestoredStateSeal
    credential_boundary: CredentialBoundaryRestoration
    text: RestoredStateSeal

    def canonical_bytes(self) -> bytes:
        fields: list[tuple[str, bytes]] = []
        expected = (
            ("gprs", self.gprs),
            ("flags", self.flags),
            ("ssp", self.ssp),
            ("xstate", self.xstate),
            ("signal_mask", self.signal_mask),
            ("executable_maps", self.executable_maps),
            ("fd_table", self.fd_table),
            ("tasks", self.tasks),
            ("text", self.text),
        )
        for domain, value in expected:
            if type(value) is not RestoredStateSeal:
                raise ProtectedWindowConfinementError(
                    f"protected-window setup {domain} has the wrong exact type"
                )
            fields.append((domain, value.canonical_bytes(domain)))
        if type(self.credential_boundary) is not CredentialBoundaryRestoration:
            raise ProtectedWindowConfinementError(
                "protected-window credential boundary has the wrong exact type"
            )
        fields.append((
            "credential_boundary",
            self.credential_boundary.canonical_bytes(),
        ))
        return _record("setup-restoration", tuple(fields))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class HeldObjectLoadSegment:
    """Exact held PT_LOAD geometry translating file offsets to object VAs."""

    file_offset: int
    virtual_address: int
    file_size: int

    def canonical_bytes(self) -> bytes:
        _uint64(self.file_offset, "held load-segment file offset")
        _uint64(self.virtual_address, "held load-segment virtual address")
        _uint64(self.file_size, "held load-segment file size", positive=True)
        if (
            self.file_offset > _UINT64_MAX - self.file_size
            or self.virtual_address > _UINT64_MAX - self.file_size
        ):
            raise ProtectedWindowConfinementError(
                "protected-window held load segment overflows uint64"
            )
        return _record("held-object-load-segment", (
            ("file_offset", _u(self.file_offset)),
            ("virtual_address", _u(self.virtual_address)),
            ("file_size", _u(self.file_size)),
        ))

    def binds(
        self,
        *,
        file_offset: int,
        object_virtual_address: int,
        span_size: int,
        held_object_size: int,
    ) -> bool:
        """Return whether one file-backed anchor has this exact translation."""
        self.canonical_bytes()
        _uint64(file_offset, "held anchor file offset")
        _uint64(object_virtual_address, "held anchor object virtual address")
        _uint64(span_size, "held anchor span size", positive=True)
        _uint64(held_object_size, "held anchor object size", positive=True)
        if (
            self.file_offset + self.file_size > held_object_size
            or file_offset > _UINT64_MAX - span_size
            or object_virtual_address > _UINT64_MAX - span_size
            or file_offset < self.file_offset
            or file_offset + span_size > self.file_offset + self.file_size
        ):
            return False
        delta = file_offset - self.file_offset
        return (
            delta <= _UINT64_MAX - self.virtual_address
            and object_virtual_address == self.virtual_address + delta
        )


@dataclass(frozen=True, slots=True)
class HeldSyscallGadget:
    """Descriptor-held identity and exact two-byte syscall instruction."""

    held_object_sha256: str
    held_object_size: int
    object_virtual_address: int
    file_offset: int
    load_segment: HeldObjectLoadSegment
    runtime_address: int
    instruction_bytes: bytes

    def canonical_bytes(self) -> bytes:
        _digest(self.held_object_sha256, "held gadget object")
        _uint64(self.held_object_size, "held gadget object size", positive=True)
        _uint64(self.object_virtual_address, "held gadget object virtual address")
        _uint64(self.file_offset, "held gadget file offset")
        _uint64(self.runtime_address, "held gadget runtime address", positive=True)
        if (
            type(self.load_segment) is not HeldObjectLoadSegment
            or type(self.instruction_bytes) is not bytes
            or self.instruction_bytes != SYSCALL_GADGET_BYTES
            or self.file_offset > self.held_object_size - len(SYSCALL_GADGET_BYTES)
            or self.object_virtual_address > _UINT64_MAX - len(SYSCALL_GADGET_BYTES)
            or self.runtime_address > _UINT64_MAX - len(SYSCALL_GADGET_BYTES)
            or self.runtime_address < self.object_virtual_address
            or not self.load_segment.binds(
                file_offset=self.file_offset,
                object_virtual_address=self.object_virtual_address,
                span_size=len(SYSCALL_GADGET_BYTES),
                held_object_size=self.held_object_size,
            )
        ):
            raise ProtectedWindowConfinementError(
                "protected-window held gadget is not exact syscall bytes"
            )
        return _record("held-syscall-gadget", (
            ("held_object_sha256", _d(self.held_object_sha256)),
            ("held_object_size", _u(self.held_object_size)),
            ("object_virtual_address", _u(self.object_virtual_address)),
            ("file_offset", _u(self.file_offset)),
            ("load_segment", self.load_segment.canonical_bytes()),
            ("runtime_address", _u(self.runtime_address)),
            ("instruction_bytes", self.instruction_bytes),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class CanonicalSeccompArguments:
    """Exact x86_64 seccomp install register arguments."""

    syscall_number: int
    mode: int
    flags: int
    fprog_address: int

    def canonical_bytes(self) -> bytes:
        for value, label in (
            (self.syscall_number, "setup syscall number"),
            (self.mode, "setup mode"),
            (self.flags, "setup flags"),
            (self.fprog_address, "setup fprog address"),
        ):
            _uint64(value, label, positive=label.endswith("address"))
        if (
            self.syscall_number != SECCOMP_SYSCALL_NR_X86_64
            or self.mode != SECCOMP_SET_MODE_FILTER
            or self.flags != SECCOMP_FILTER_FLAG_TSYNC
        ):
            raise ProtectedWindowConfinementError(
                "protected-window seccomp arguments are not exact"
            )
        return _record("canonical-seccomp-arguments", (
            ("syscall_number", _u(self.syscall_number)),
            ("mode", _u(self.mode)),
            ("flags", _u(self.flags)),
            ("fprog_address", _u(self.fprog_address)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class ClassicBpfInstruction:
    """One canonical classic-BPF instruction."""

    code: int
    jt: int
    jf: int
    k: int

    def canonical_bytes(self) -> bytes:
        _uint64(self.code, "cBPF code")
        _uint64(self.jt, "cBPF true jump")
        _uint64(self.jf, "cBPF false jump")
        _uint64(self.k, "cBPF constant")
        if self.code > 0xFFFF or self.jt > 0xFF or self.jf > 0xFF or self.k > 0xFFFFFFFF:
            raise ProtectedWindowConfinementError(
                "protected-window cBPF instruction exceeds its field width"
            )
        return _record("classic-bpf-instruction", (
            ("code", self.code.to_bytes(2, "big")),
            ("jt", self.jt.to_bytes(1, "big")),
            ("jf", self.jf.to_bytes(1, "big")),
            ("k", self.k.to_bytes(4, "big")),
        ))


@dataclass(frozen=True, slots=True)
class HeldKillAllSeccompProgram:
    """Descriptor-held D0 program: exactly RET KILL_PROCESS."""

    held_object_sha256: str
    held_object_size: int
    fprog_object_virtual_address: int
    fprog_file_offset: int
    fprog_load_segment: HeldObjectLoadSegment
    fprog_runtime_address: int
    instruction_object_virtual_address: int
    instruction_file_offset: int
    instruction_load_segment: HeldObjectLoadSegment
    instruction_runtime_address: int
    held_fprog_bytes: bytes
    runtime_fprog_bytes: bytes
    instruction_bytes: bytes
    instructions: tuple[ClassicBpfInstruction, ...]

    def canonical_bytes(self) -> bytes:
        _digest(self.held_object_sha256, "held fprog object")
        _uint64(self.held_object_size, "held fprog object size", positive=True)
        _uint64(
            self.fprog_object_virtual_address,
            "held fprog object virtual address",
        )
        _uint64(self.fprog_file_offset, "held fprog file offset")
        _uint64(
            self.fprog_runtime_address,
            "held fprog runtime address",
            positive=True,
        )
        _uint64(
            self.instruction_object_virtual_address,
            "held BPF instruction object virtual address",
        )
        _uint64(self.instruction_file_offset, "held BPF instruction file offset")
        _uint64(
            self.instruction_runtime_address,
            "held BPF instruction runtime address",
            positive=True,
        )
        exact = ClassicBpfInstruction(CBPF_RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS)
        held_pointer = self.instruction_object_virtual_address.to_bytes(8, "little")
        runtime_pointer = self.instruction_runtime_address.to_bytes(8, "little")
        decoded_instruction = None
        if type(self.instruction_bytes) is bytes and len(self.instruction_bytes) == 8:
            decoded_instruction = ClassicBpfInstruction(
                int.from_bytes(self.instruction_bytes[:2], "little"),
                self.instruction_bytes[2],
                self.instruction_bytes[3],
                int.from_bytes(self.instruction_bytes[4:], "little"),
            )
        if (
            type(self.fprog_load_segment) is not HeldObjectLoadSegment
            or type(self.instruction_load_segment) is not HeldObjectLoadSegment
            or type(self.instructions) is not tuple
            or len(self.instructions) != 1
            or type(self.instructions[0]) is not ClassicBpfInstruction
            or self.instructions[0] != exact
            or self.fprog_file_offset > self.held_object_size - 16
            or self.instruction_file_offset > self.held_object_size - 8
            or self.fprog_object_virtual_address > _UINT64_MAX - 16
            or self.instruction_object_virtual_address > _UINT64_MAX - 8
            or self.fprog_runtime_address > _UINT64_MAX - 16
            or self.instruction_runtime_address > _UINT64_MAX - 8
            or type(self.held_fprog_bytes) is not bytes
            or self.held_fprog_bytes
            != b"\x01\x00" + b"\x00" * 6 + held_pointer
            or type(self.runtime_fprog_bytes) is not bytes
            or self.runtime_fprog_bytes
            != b"\x01\x00" + b"\x00" * 6 + runtime_pointer
            or type(self.instruction_bytes) is not bytes
            or self.instruction_bytes != KILL_PROCESS_INSTRUCTION_BYTES
            or decoded_instruction != exact
            or self.instructions[0] != decoded_instruction
            or self.fprog_runtime_address < self.fprog_object_virtual_address
            or self.instruction_runtime_address
            < self.instruction_object_virtual_address
            or self.fprog_runtime_address - self.fprog_object_virtual_address
            != self.instruction_runtime_address
            - self.instruction_object_virtual_address
            or not (
                self.fprog_file_offset + 16 <= self.instruction_file_offset
                or self.instruction_file_offset + 8 <= self.fprog_file_offset
            )
            or not (
                self.fprog_object_virtual_address + 16
                <= self.instruction_object_virtual_address
                or self.instruction_object_virtual_address + 8
                <= self.fprog_object_virtual_address
            )
            or not (
                self.fprog_runtime_address + 16
                <= self.instruction_runtime_address
                or self.instruction_runtime_address + 8
                <= self.fprog_runtime_address
            )
            or not self.fprog_load_segment.binds(
                file_offset=self.fprog_file_offset,
                object_virtual_address=self.fprog_object_virtual_address,
                span_size=16,
                held_object_size=self.held_object_size,
            )
            or not self.instruction_load_segment.binds(
                file_offset=self.instruction_file_offset,
                object_virtual_address=self.instruction_object_virtual_address,
                span_size=8,
                held_object_size=self.held_object_size,
            )
        ):
            raise ProtectedWindowConfinementError(
                "protected-window program is not exactly RET KILL_PROCESS"
            )
        instruction = self.instructions[0].canonical_bytes()
        return _record("held-kill-all-seccomp-program", (
            ("held_object_sha256", _d(self.held_object_sha256)),
            ("held_object_size", _u(self.held_object_size)),
            ("fprog_object_virtual_address", _u(self.fprog_object_virtual_address)),
            ("fprog_file_offset", _u(self.fprog_file_offset)),
            ("fprog_load_segment", self.fprog_load_segment.canonical_bytes()),
            ("fprog_runtime_address", _u(self.fprog_runtime_address)),
            (
                "instruction_object_virtual_address",
                _u(self.instruction_object_virtual_address),
            ),
            ("instruction_file_offset", _u(self.instruction_file_offset)),
            (
                "instruction_load_segment",
                self.instruction_load_segment.canonical_bytes(),
            ),
            ("instruction_runtime_address", _u(self.instruction_runtime_address)),
            ("held_fprog_bytes", self.held_fprog_bytes),
            ("runtime_fprog_bytes", self.runtime_fprog_bytes),
            ("instruction_bytes", self.instruction_bytes),
            ("instruction_count", _u(len(self.instructions))),
            ("instructions", _lp(instruction)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class TracedSeccompEntry:
    """Authenticated PTRACE_EVENT_SECCOMP stop at the held gadget."""

    tid: int
    stop_signal: int
    ptrace_event: int
    seccomp_tag: int
    rip: int
    gadget: HeldSyscallGadget
    arguments: CanonicalSeccompArguments

    def canonical_bytes(self) -> bytes:
        for value, label in (
            (self.tid, "entry TID"),
            (self.stop_signal, "entry stop signal"),
            (self.ptrace_event, "entry ptrace event"),
            (self.seccomp_tag, "entry seccomp tag"),
            (self.rip, "entry RIP"),
        ):
            _uint64(value, label, positive=label in {"entry TID", "entry RIP"})
        if type(self.gadget) is not HeldSyscallGadget or type(self.arguments) is not CanonicalSeccompArguments:
            raise ProtectedWindowConfinementError(
                "protected-window traced entry has the wrong exact type"
            )
        if (
            self.stop_signal != SIGTRAP
            or self.ptrace_event != PTRACE_EVENT_SECCOMP
            or self.seccomp_tag != PTRACE_SECCOMP_TAG
            or self.rip != self.gadget.runtime_address + len(SYSCALL_GADGET_BYTES)
        ):
            raise ProtectedWindowConfinementError(
                "protected-window traced seccomp entry is not exact"
            )
        return _record("traced-seccomp-entry", (
            ("tid", _u(self.tid)),
            ("stop_signal", _u(self.stop_signal)),
            ("ptrace_event", _u(self.ptrace_event)),
            ("seccomp_tag", _u(self.seccomp_tag)),
            ("rip", _u(self.rip)),
            ("gadget", self.gadget.canonical_bytes()),
            ("arguments", self.arguments.canonical_bytes()),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class TracedSeccompExit:
    """Exact syscall-exit stop proving install success and filter delta."""

    tid: int
    stop_signal: int
    ptrace_event: int
    rip: int
    rax: int
    filter_count_before: int
    filter_count_after: int

    def canonical_bytes(self) -> bytes:
        for value, label in (
            (self.tid, "exit TID"),
            (self.stop_signal, "exit stop signal"),
            (self.ptrace_event, "exit ptrace event"),
            (self.rip, "exit RIP"),
            (self.rax, "exit RAX"),
            (self.filter_count_before, "exit filter count before"),
            (self.filter_count_after, "exit filter count after"),
        ):
            _uint64(value, label, positive=label in {"exit TID", "exit RIP", "exit filter count before", "exit filter count after"})
        if (
            self.stop_signal != SIGTRAP | PTRACE_O_TRACESYSGOOD_BIT
            or self.ptrace_event != 0
            or self.rax != 0
            or self.filter_count_before >= _UINT64_MAX
            or self.filter_count_after != self.filter_count_before + 1
        ):
            raise ProtectedWindowConfinementError(
                "protected-window traced seccomp exit is not exact"
            )
        return _record("traced-seccomp-exit", (
            ("tid", _u(self.tid)),
            ("stop_signal", _u(self.stop_signal)),
            ("ptrace_event", _u(self.ptrace_event)),
            ("rip", _u(self.rip)),
            ("rax", _u(self.rax)),
            ("filter_count_before", _u(self.filter_count_before)),
            ("filter_count_after", _u(self.filter_count_after)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class SetupExcursionEvidence:
    """The sole authenticated root-stop syscall used to install confinement."""

    parent_setup_syscall_count: int
    gadget: HeldSyscallGadget
    program: HeldKillAllSeccompProgram
    arguments: CanonicalSeccompArguments
    traced_entry: TracedSeccompEntry
    traced_exit: TracedSeccompExit
    restoration: SetupRestorationEvidence

    def canonical_bytes(self) -> bytes:
        _uint64(self.parent_setup_syscall_count, "parent setup-syscall count")
        typed = (
            (self.gadget, HeldSyscallGadget, "gadget"),
            (self.program, HeldKillAllSeccompProgram, "program"),
            (self.arguments, CanonicalSeccompArguments, "arguments"),
            (self.traced_entry, TracedSeccompEntry, "traced entry"),
            (self.traced_exit, TracedSeccompExit, "traced exit"),
            (self.restoration, SetupRestorationEvidence, "restoration"),
        )
        if self.parent_setup_syscall_count != 1 or any(
            type(value) is not exact_type for value, exact_type, _label in typed
        ):
            raise ProtectedWindowConfinementError(
                "protected-window setup excursion is not one exact typed install"
            )
        self.gadget.canonical_bytes()
        self.program.canonical_bytes()
        self.arguments.canonical_bytes()
        self.traced_entry.canonical_bytes()
        self.traced_exit.canonical_bytes()
        self.restoration.canonical_bytes()
        credential = self.restoration.credential_boundary
        gadget_size = len(SYSCALL_GADGET_BYTES)
        if (
            self.arguments.fprog_address != self.program.fprog_runtime_address
            or self.gadget.held_object_sha256
            != self.program.held_object_sha256
            or self.gadget.held_object_size != self.program.held_object_size
            or self.gadget.runtime_address - self.gadget.object_virtual_address
            != self.program.fprog_runtime_address
            - self.program.fprog_object_virtual_address
            or not _disjoint(
                self.gadget.file_offset,
                gadget_size,
                self.program.fprog_file_offset,
                16,
            )
            or not _disjoint(
                self.gadget.file_offset,
                gadget_size,
                self.program.instruction_file_offset,
                8,
            )
            or not _disjoint(
                self.gadget.object_virtual_address,
                gadget_size,
                self.program.fprog_object_virtual_address,
                16,
            )
            or not _disjoint(
                self.gadget.object_virtual_address,
                gadget_size,
                self.program.instruction_object_virtual_address,
                8,
            )
            or not _disjoint(
                self.gadget.runtime_address,
                gadget_size,
                self.program.fprog_runtime_address,
                16,
            )
            or not _disjoint(
                self.gadget.runtime_address,
                gadget_size,
                self.program.instruction_runtime_address,
                8,
            )
            or self.traced_entry.gadget != self.gadget
            or self.traced_entry.arguments != self.arguments
            or self.traced_exit.tid != self.traced_entry.tid
            or self.traced_exit.rip != self.gadget.runtime_address + len(SYSCALL_GADGET_BYTES)
            or credential.filter_count_before != self.traced_exit.filter_count_before
            or credential.filter_count_after != self.traced_exit.filter_count_after
        ):
            raise ProtectedWindowConfinementError(
                "protected-window setup records are not exactly cross-bound"
            )
        return _record("setup-excursion", (
            ("parent_setup_syscall_count", _u(self.parent_setup_syscall_count)),
            ("gadget", self.gadget.canonical_bytes()),
            ("program", self.program.canonical_bytes()),
            ("arguments", self.arguments.canonical_bytes()),
            ("traced_entry", self.traced_entry.canonical_bytes()),
            ("traced_exit", self.traced_exit.canonical_bytes()),
            ("restoration", self.restoration.canonical_bytes()),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def installation_stop_digest(self) -> str:
        return self.traced_exit.digest()


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise ProtectedWindowConfinementError(
            f"protected-window {label} is not SHA-256"
        )
    return value


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    lower = 1 if positive else 0
    if type(value) is not int or not lower <= value <= _UINT64_MAX:
        qualifier = "positive " if positive else ""
        raise ProtectedWindowConfinementError(
            f"protected-window {label} must be a {qualifier}uint64"
        )
    return value


def _disjoint(left: int, left_size: int, right: int, right_size: int) -> bool:
    """Return whether two already-validated uint64 half-open spans are disjoint."""
    return left + left_size <= right or right + right_size <= left


def _exact_bool(value: object, label: str, expected: bool) -> None:
    if type(value) is not bool or value is not expected:
        raise ProtectedWindowConfinementError(
            f"protected-window {label} must be exactly {expected}"
        )


def _lp(value: bytes) -> bytes:
    if type(value) is not bytes or len(value) > MAX_CANONICAL_BYTES:
        raise ProtectedWindowConfinementError(
            "protected-window canonical field exceeds its hard cap"
        )
    return len(value).to_bytes(8, "big") + value


def _field(name: str, value: bytes) -> bytes:
    try:
        encoded_name = name.encode("ascii")
    except UnicodeEncodeError as exc:  # pragma: no cover - internal constants
        raise ProtectedWindowConfinementError(
            "protected-window canonical field name is not ASCII"
        ) from exc
    return _lp(encoded_name) + _lp(value)


def _record(domain: str, fields: tuple[tuple[str, bytes], ...]) -> bytes:
    names = tuple(name for name, _value in fields)
    if len(set(names)) != len(names):
        raise ProtectedWindowConfinementError(
            "protected-window canonical record has duplicate fields"
        )
    body = b"".join(_field(name, value) for name, value in fields)
    result = b"CMPC1" + _lp(domain.encode("ascii")) + len(fields).to_bytes(4, "big") + body
    if len(result) > MAX_CANONICAL_BYTES:
        raise ProtectedWindowConfinementError(
            "protected-window canonical record exceeds its hard cap"
        )
    return result


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _d(value: str) -> bytes:
    return bytes.fromhex(value)


def _u(value: int) -> bytes:
    return value.to_bytes(8, "big")


def _b(value: bool) -> bytes:
    return b"\x01" if value else b"\x00"


@dataclass(frozen=True, slots=True)
class PostLoaderKillAllSyscallFilter:
    """Identity and observation for the post-loader kill-all filter."""

    program: HeldKillAllSeccompProgram
    installation_stop: TracedSeccompExit
    observation_sha256: str
    filter_count: int
    installed_before_window: bool
    locked: bool
    allow_rule_count: int
    forbidden_syscall_events: int

    def canonical_bytes(self) -> bytes:
        if type(self.program) is not HeldKillAllSeccompProgram or type(self.installation_stop) is not TracedSeccompExit:
            raise ProtectedWindowConfinementError(
                "protected-window installed filter record has the wrong exact type"
            )
        self.program.canonical_bytes()
        self.installation_stop.canonical_bytes()
        _digest(self.observation_sha256, "syscall-filter observation")
        _exact_bool(self.installed_before_window, "filter installed-before flag", True)
        _exact_bool(self.locked, "filter locked flag", True)
        _uint64(self.allow_rule_count, "filter allow-rule count")
        _uint64(self.filter_count, "installed filter count", positive=True)
        _uint64(self.forbidden_syscall_events, "forbidden syscall count")
        if (
            self.allow_rule_count != 0
            or self.forbidden_syscall_events != 0
            or self.filter_count != self.installation_stop.filter_count_after
        ):
            raise ProtectedWindowConfinementError(
                "protected-window syscall filter is not kill-all and quiet"
            )
        return _record("syscall-filter", (
            ("program", self.program.canonical_bytes()),
            ("installation_stop", self.installation_stop.canonical_bytes()),
            ("observation_sha256", _d(self.observation_sha256)),
            ("filter_count", _u(self.filter_count)),
            ("installed_before_window", _b(self.installed_before_window)),
            ("locked", _b(self.locked)),
            ("allow_rule_count", _u(self.allow_rule_count)),
            ("forbidden_syscall_events", _u(self.forbidden_syscall_events)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())

    def policy_digest(self) -> str:
        return self.program.digest()

    def installation_stop_digest(self) -> str:
        return self.installation_stop.digest()


@dataclass(frozen=True, slots=True)
class SignalUcontextIsolation:
    """Signal disposition/mask identity and zero delivery evidence."""

    disposition_sha256: str
    blocked_mask_sha256: str
    observation_sha256: str
    signal_delivery_count: int
    ucontext_write_count: int

    def canonical_bytes(self) -> bytes:
        for value, label in (
            (self.disposition_sha256, "signal disposition"),
            (self.blocked_mask_sha256, "signal mask"),
            (self.observation_sha256, "signal observation"),
        ):
            _digest(value, label)
        _uint64(self.signal_delivery_count, "signal-delivery count")
        _uint64(self.ucontext_write_count, "ucontext-write count")
        if self.signal_delivery_count != 0 or self.ucontext_write_count != 0:
            raise ProtectedWindowConfinementError(
                "protected-window signal or ucontext event is nonzero"
            )
        return _record("signal-ucontext", (
            ("disposition_sha256", _d(self.disposition_sha256)),
            ("blocked_mask_sha256", _d(self.blocked_mask_sha256)),
            ("observation_sha256", _d(self.observation_sha256)),
            ("signal_delivery_count", _u(self.signal_delivery_count)),
            ("ucontext_write_count", _u(self.ucontext_write_count)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class SingleTaskTopology:
    """One-root-task identity with no descendant creation event."""

    root_tid: int
    task_set_sha256: str
    observation_sha256: str
    task_count: int
    clone_event_count: int
    fork_event_count: int
    vfork_event_count: int

    def canonical_bytes(self) -> bytes:
        _uint64(self.root_tid, "root TID", positive=True)
        _digest(self.task_set_sha256, "task set")
        _digest(self.observation_sha256, "topology observation")
        for value, label in (
            (self.task_count, "task count"),
            (self.clone_event_count, "clone-event count"),
            (self.fork_event_count, "fork-event count"),
            (self.vfork_event_count, "vfork-event count"),
        ):
            _uint64(value, label)
        if self.task_count != 1 or any((
            self.clone_event_count,
            self.fork_event_count,
            self.vfork_event_count,
        )):
            raise ProtectedWindowConfinementError(
                "protected-window topology is not one quiet root task"
            )
        return _record("single-task-topology", (
            ("root_tid", _u(self.root_tid)),
            ("task_set_sha256", _d(self.task_set_sha256)),
            ("observation_sha256", _d(self.observation_sha256)),
            ("task_count", _u(self.task_count)),
            ("clone_event_count", _u(self.clone_event_count)),
            ("fork_event_count", _u(self.fork_event_count)),
            ("vfork_event_count", _u(self.vfork_event_count)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class ExecutableResourceStability:
    """Canonical executable-map, descriptor, and live-text stability."""

    executable_maps_sha256: str
    fd_table_sha256: str
    text_bytes_sha256: str
    observation_sha256: str
    writable_executable_map_count: int
    self_memory_fd_count: int
    executable_map_drift_count: int
    fd_table_drift_count: int
    text_drift_count: int

    def canonical_bytes(self) -> bytes:
        for value, label in (
            (self.executable_maps_sha256, "executable maps"),
            (self.fd_table_sha256, "descriptor table"),
            (self.text_bytes_sha256, "live text"),
            (self.observation_sha256, "resource observation"),
        ):
            _digest(value, label)
        counters = (
            (self.writable_executable_map_count, "writable-executable count"),
            (self.self_memory_fd_count, "self-memory descriptor count"),
            (self.executable_map_drift_count, "executable-map drift count"),
            (self.fd_table_drift_count, "descriptor drift count"),
            (self.text_drift_count, "text drift count"),
        )
        for value, label in counters:
            _uint64(value, label)
        if any(value for value, _label in counters):
            raise ProtectedWindowConfinementError(
                "protected-window executable resource state is unsafe or changed"
            )
        return _record("executable-resource-stability", (
            ("executable_maps_sha256", _d(self.executable_maps_sha256)),
            ("fd_table_sha256", _d(self.fd_table_sha256)),
            ("text_bytes_sha256", _d(self.text_bytes_sha256)),
            ("observation_sha256", _d(self.observation_sha256)),
            ("writable_executable_map_count", _u(self.writable_executable_map_count)),
            ("self_memory_fd_count", _u(self.self_memory_fd_count)),
            ("executable_map_drift_count", _u(self.executable_map_drift_count)),
            ("fd_table_drift_count", _u(self.fd_table_drift_count)),
            ("text_drift_count", _u(self.text_drift_count)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class ProtectedWindowSeal:
    """Four independently domain-separated protected-window seals."""

    syscall_filter: PostLoaderKillAllSyscallFilter
    signal_ucontext: SignalUcontextIsolation
    topology: SingleTaskTopology
    executable_resources: ExecutableResourceStability

    def canonical_bytes(self) -> bytes:
        expected = (
            (self.syscall_filter, PostLoaderKillAllSyscallFilter, "syscall filter"),
            (self.signal_ucontext, SignalUcontextIsolation, "signal/ucontext"),
            (self.topology, SingleTaskTopology, "topology"),
            (self.executable_resources, ExecutableResourceStability, "resources"),
        )
        for value, exact_type, label in expected:
            if type(value) is not exact_type:
                raise ProtectedWindowConfinementError(
                    f"protected-window {label} evidence has the wrong exact type"
                )
        return _record("protected-window-seal", (
            ("syscall_filter", self.syscall_filter.canonical_bytes()),
            ("signal_ucontext", self.signal_ucontext.canonical_bytes()),
            ("topology", self.topology.canonical_bytes()),
            ("executable_resources", self.executable_resources.canonical_bytes()),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class ProtectedWindowStepEvidence:
    """One exact resume-to-stop interval with pre/post domain seals."""

    ordinal: int
    resume_ticket_sha256: str
    classified_stop_sha256: str
    pre_seal: ProtectedWindowSeal
    post_seal: ProtectedWindowSeal
    syscall_event_count: int
    signal_event_count: int
    ucontext_write_count: int
    topology_event_count: int
    executable_map_drift_count: int
    fd_table_drift_count: int
    text_drift_count: int

    def canonical_bytes(self) -> bytes:
        _uint64(self.ordinal, "step ordinal")
        _digest(self.resume_ticket_sha256, "resume ticket")
        _digest(self.classified_stop_sha256, "classified stop")
        if type(self.pre_seal) is not ProtectedWindowSeal or type(self.post_seal) is not ProtectedWindowSeal:
            raise ProtectedWindowConfinementError(
                "protected-window step seal has the wrong exact type"
            )
        counters = (
            (self.syscall_event_count, "step syscall-event count"),
            (self.signal_event_count, "step signal-event count"),
            (self.ucontext_write_count, "step ucontext-write count"),
            (self.topology_event_count, "step topology-event count"),
            (self.executable_map_drift_count, "step executable-map drift count"),
            (self.fd_table_drift_count, "step descriptor drift count"),
            (self.text_drift_count, "step text drift count"),
        )
        for value, label in counters:
            _uint64(value, label)
        if any(value for value, _label in counters):
            raise ProtectedWindowConfinementError(
                "protected-window step contains a forbidden event"
            )
        if self.pre_seal.canonical_bytes() != self.post_seal.canonical_bytes():
            raise ProtectedWindowConfinementError(
                "protected-window step pre/post seals differ"
            )
        return _record("protected-window-step", (
            ("ordinal", _u(self.ordinal)),
            ("resume_ticket_sha256", _d(self.resume_ticket_sha256)),
            ("classified_stop_sha256", _d(self.classified_stop_sha256)),
            ("pre_seal", self.pre_seal.canonical_bytes()),
            ("post_seal", self.post_seal.canonical_bytes()),
            ("syscall_event_count", _u(self.syscall_event_count)),
            ("signal_event_count", _u(self.signal_event_count)),
            ("ucontext_write_count", _u(self.ucontext_write_count)),
            ("topology_event_count", _u(self.topology_event_count)),
            ("executable_map_drift_count", _u(self.executable_map_drift_count)),
            ("fd_table_drift_count", _u(self.fd_table_drift_count)),
            ("text_drift_count", _u(self.text_drift_count)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True)
class ProtectedWindowCleanupEvidence:
    """Terminal cleanup evidence required before a positive local claim."""

    observation_sha256: str
    pidfd_kill_used: bool
    tracee_reaped: bool
    procfs_identity_absent: bool
    waitables_drained_to_echild: bool
    no_live_descendants: bool
    ptrace_state_cleared: bool
    resources_closed: bool

    def canonical_bytes(self) -> bytes:
        _digest(self.observation_sha256, "cleanup observation")
        for value, label in (
            (self.pidfd_kill_used, "pidfd-kill-used flag"),
            (self.tracee_reaped, "tracee-reaped flag"),
            (self.procfs_identity_absent, "procfs-identity-absent flag"),
            (self.waitables_drained_to_echild, "waitables-drained flag"),
            (self.no_live_descendants, "no-live-descendants flag"),
            (self.ptrace_state_cleared, "ptrace-cleared flag"),
            (self.resources_closed, "resources-closed flag"),
        ):
            _exact_bool(value, label, True)
        return _record("protected-window-cleanup", (
            ("observation_sha256", _d(self.observation_sha256)),
            ("pidfd_kill_used", _b(self.pidfd_kill_used)),
            ("tracee_reaped", _b(self.tracee_reaped)),
            ("procfs_identity_absent", _b(self.procfs_identity_absent)),
            ("waitables_drained_to_echild", _b(self.waitables_drained_to_echild)),
            ("no_live_descendants", _b(self.no_live_descendants)),
            ("ptrace_state_cleared", _b(self.ptrace_state_cleared)),
            ("resources_closed", _b(self.resources_closed)),
        ))

    def digest(self) -> str:
        return _sha(self.canonical_bytes())


@dataclass(frozen=True, slots=True, init=False)
class ProtectedWindowConfinementContract:
    """Builder-minted, non-authoritative protected-window claim."""

    session_sha256: str
    setup_excursion: SetupExcursionEvidence
    baseline_seal: ProtectedWindowSeal
    steps: tuple[ProtectedWindowStepEvidence, ...]
    cleanup: ProtectedWindowCleanupEvidence
    step_count: int
    transcript_sha256: str
    contract_sha256: str
    schema_version: int
    backend: str
    protected_window_confinement_contract_bound: bool
    protected_window_confinement_observed: bool
    protected_window_confinement_bound: bool
    live_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    non_authoritative: bool
    verifier_authority: bool
    rollout_authority: bool
    test_evolution_authority: bool
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        session_sha256: str,
        setup_excursion: SetupExcursionEvidence,
        baseline_seal: ProtectedWindowSeal,
        steps: tuple[ProtectedWindowStepEvidence, ...],
        cleanup: ProtectedWindowCleanupEvidence,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ProtectedWindowConfinementContract is builder-minted")
        object.__setattr__(self, "session_sha256", session_sha256)
        object.__setattr__(self, "setup_excursion", setup_excursion)
        object.__setattr__(self, "baseline_seal", baseline_seal)
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "cleanup", cleanup)
        object.__setattr__(self, "step_count", len(steps))
        object.__setattr__(self, "transcript_sha256", _steps_digest(steps))
        object.__setattr__(self, "contract_sha256", "")
        object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        object.__setattr__(self, "backend", BACKEND)
        object.__setattr__(self, "protected_window_confinement_contract_bound", True)
        object.__setattr__(self, "protected_window_confinement_observed", False)
        object.__setattr__(self, "protected_window_confinement_bound", False)
        object.__setattr__(self, "live_provenance_bound", False)
        object.__setattr__(self, "gap_free_history", False)
        object.__setattr__(self, "confinement_complete", False)
        object.__setattr__(self, "non_authoritative", True)
        object.__setattr__(self, "verifier_authority", False)
        object.__setattr__(self, "rollout_authority", False)
        object.__setattr__(self, "test_evolution_authority", False)
        object.__setattr__(self, "_provenance", token)
        object.__setattr__(self, "contract_sha256", _sha(self._unsigned_canonical_bytes()))

    def _unsigned_canonical_bytes(self) -> bytes:
        _validate_contract(self)
        step_rows = b"".join(_lp(step.canonical_bytes()) for step in self.steps)
        return _record("protected-window-confinement-contract", (
            ("schema_version", _u(self.schema_version)),
            ("backend", self.backend.encode("ascii")),
            ("session_sha256", _d(self.session_sha256)),
            ("setup_excursion", self.setup_excursion.canonical_bytes()),
            ("baseline_seal", self.baseline_seal.canonical_bytes()),
            ("step_count", _u(self.step_count)),
            ("steps", step_rows),
            ("transcript_sha256", _d(self.transcript_sha256)),
            ("cleanup", self.cleanup.canonical_bytes()),
            ("protected_window_confinement_contract_bound", _b(self.protected_window_confinement_contract_bound)),
            ("protected_window_confinement_observed", _b(self.protected_window_confinement_observed)),
            ("protected_window_confinement_bound", _b(self.protected_window_confinement_bound)),
            ("live_provenance_bound", _b(self.live_provenance_bound)),
            ("gap_free_history", _b(self.gap_free_history)),
            ("confinement_complete", _b(self.confinement_complete)),
            ("non_authoritative", _b(self.non_authoritative)),
            ("verifier_authority", _b(self.verifier_authority)),
            ("rollout_authority", _b(self.rollout_authority)),
            ("test_evolution_authority", _b(self.test_evolution_authority)),
        ))

    def canonical_bytes(self) -> bytes:
        unsigned = self._unsigned_canonical_bytes()
        if _sha(unsigned) != self.contract_sha256:
            raise ProtectedWindowConfinementError(
                "protected-window contract digest is stale"
            )
        return unsigned

    def digest(self) -> str:
        self.canonical_bytes()
        return self.contract_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "ProtectedWindowConfinementContract cannot be serialized as authority"
        )


def _steps_digest(steps: tuple[ProtectedWindowStepEvidence, ...]) -> str:
    if (
        type(steps) is not tuple
        or len(steps) > MAX_STEPS
        or any(type(step) is not ProtectedWindowStepEvidence for step in steps)
    ):
        raise ProtectedWindowConfinementError(
            "protected-window transcript has the wrong exact type or exceeds its hard cap"
        )
    return _sha(_record("protected-window-transcript", tuple(
        (str(index), step.canonical_bytes()) for index, step in enumerate(steps)
    )))


def _validate_contract(contract: ProtectedWindowConfinementContract) -> None:
    if contract._provenance is not _TOKEN:
        raise ProtectedWindowConfinementError(
            "protected-window contract provenance is stale"
        )
    _digest(contract.session_sha256, "session")
    if type(contract.setup_excursion) is not SetupExcursionEvidence:
        raise ProtectedWindowConfinementError(
            "protected-window setup excursion has the wrong exact type"
        )
    contract.setup_excursion.canonical_bytes()
    if type(contract.baseline_seal) is not ProtectedWindowSeal:
        raise ProtectedWindowConfinementError(
            "protected-window baseline seal has the wrong exact type"
        )
    baseline = contract.baseline_seal.canonical_bytes()
    installed_filter = contract.baseline_seal.syscall_filter
    if (
        installed_filter.program.canonical_bytes()
        != contract.setup_excursion.program.canonical_bytes()
        or installed_filter.installation_stop.canonical_bytes()
        != contract.setup_excursion.traced_exit.canonical_bytes()
        or installed_filter.filter_count
        != contract.setup_excursion.traced_exit.filter_count_after
        or contract.baseline_seal.topology.root_tid
        != contract.setup_excursion.traced_entry.tid
    ):
        raise ProtectedWindowConfinementError(
            "protected-window baseline filter is not bound to the setup excursion"
        )
    if (
        type(contract.steps) is not tuple
        or not 0 < len(contract.steps) <= MAX_STEPS
        or any(type(step) is not ProtectedWindowStepEvidence for step in contract.steps)
        or type(contract.cleanup) is not ProtectedWindowCleanupEvidence
    ):
        raise ProtectedWindowConfinementError(
            "protected-window evidence collection is malformed"
        )
    previous_post = baseline
    seen_tickets: set[str] = set()
    seen_stops: set[str] = set()
    for expected_ordinal, step in enumerate(contract.steps):
        encoded = step.canonical_bytes()
        del encoded
        if step.ordinal != expected_ordinal:
            raise ProtectedWindowConfinementError(
                "protected-window ordinals are not exact and contiguous"
            )
        if step.resume_ticket_sha256 in seen_tickets or step.classified_stop_sha256 in seen_stops:
            raise ProtectedWindowConfinementError(
                "protected-window transcript contains duplicate evidence"
            )
        seen_tickets.add(step.resume_ticket_sha256)
        seen_stops.add(step.classified_stop_sha256)
        pre = step.pre_seal.canonical_bytes()
        post = step.post_seal.canonical_bytes()
        if pre != baseline or post != baseline or pre != previous_post:
            raise ProtectedWindowConfinementError(
                "protected-window seal chain drifted"
            )
        previous_post = post
    contract.cleanup.canonical_bytes()
    flags = (
        (contract.protected_window_confinement_contract_bound, True),
        (contract.protected_window_confinement_observed, False),
        (contract.protected_window_confinement_bound, False),
        (contract.live_provenance_bound, False),
        (contract.gap_free_history, False),
        (contract.confinement_complete, False),
        (contract.non_authoritative, True),
        (contract.verifier_authority, False),
        (contract.rollout_authority, False),
        (contract.test_evolution_authority, False),
    )
    if (
        type(contract.schema_version) is not int
        or contract.schema_version != SCHEMA_VERSION
        or type(contract.backend) is not str
        or contract.backend != BACKEND
        or type(contract.step_count) is not int
        or contract.step_count != len(contract.steps)
        or type(contract.transcript_sha256) is not str
        or contract.transcript_sha256 != _steps_digest(contract.steps)
        or any(type(value) is not bool or value is not expected for value, expected in flags)
    ):
        raise ProtectedWindowConfinementError(
            "protected-window fixed contract is stale"
        )


def bind_protected_window_confinement(
    *,
    session_sha256: str,
    setup_excursion: SetupExcursionEvidence,
    baseline_seal: ProtectedWindowSeal,
    steps: tuple[ProtectedWindowStepEvidence, ...],
    cleanup: ProtectedWindowCleanupEvidence,
) -> ProtectedWindowConfinementContract:
    """Validate and bind a complete, locally confined protected window."""
    _digest(session_sha256, "session")
    if type(setup_excursion) is not SetupExcursionEvidence:
        raise TypeError("protected-window setup excursion has the wrong exact type")
    if type(baseline_seal) is not ProtectedWindowSeal:
        raise TypeError("protected-window baseline seal has the wrong exact type")
    if type(steps) is not tuple:
        raise TypeError("protected-window steps have the wrong exact type")
    if type(cleanup) is not ProtectedWindowCleanupEvidence:
        raise TypeError("protected-window cleanup has the wrong exact type")
    contract = ProtectedWindowConfinementContract(
        _TOKEN,
        session_sha256=session_sha256,
        setup_excursion=setup_excursion,
        baseline_seal=baseline_seal,
        steps=steps,
        cleanup=cleanup,
    )
    contract.canonical_bytes()
    return contract


__all__ = [
    "BACKEND",
    "CBPF_RET_K",
    "MAX_STEPS",
    "CanonicalSeccompArguments",
    "ClassicBpfInstruction",
    "CredentialBoundaryRestoration",
    "HeldKillAllSeccompProgram",
    "HeldObjectLoadSegment",
    "HeldSyscallGadget",
    "KILL_PROCESS_INSTRUCTION_BYTES",
    "ProtectedWindowCleanupEvidence",
    "ProtectedWindowConfinementContract",
    "ProtectedWindowConfinementError",
    "ProtectedWindowSeal",
    "ProtectedWindowStepEvidence",
    "RestoredStateSeal",
    "SetupExcursionEvidence",
    "SetupRestorationEvidence",
    "PostLoaderKillAllSyscallFilter",
    "SignalUcontextIsolation",
    "SingleTaskTopology",
    "TracedSeccompEntry",
    "TracedSeccompExit",
    "ExecutableResourceStability",
    "bind_protected_window_confinement",
]
