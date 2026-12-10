"""Pure manifest builder for the default-off forward-edge CFI reference.

The module consumes text emitted by a controlled GNU binutils invocation.  It
does not run tools, inspect a live process, or make a verification decision.
Only instructions reached recursively from caller-selected function entries
are admitted to the manifest; objdump's linear sweep is never an authority.

The immutable GNU decoder output is a trusted input to this pure layer, not an
attacker-supplied disassembly language. Raw-byte checks bind that output to the
ELF and independently corroborate supported control and RSP effects, but they
are intentionally not a second complete x86 decoder. A future live adapter
must produce all three tool outputs from the held final-ELF identity.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import InitVar, dataclass, replace
import hashlib
from itertools import islice
import json
import math
import re
import struct
import time
from typing import Callable, Iterable

from .forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
    RspTransformError,
    classify_dynamic_rsp_write,
    decode_raw_rsp_and,
    decode_raw_rsp_effect,
    decode_raw_ssp_effect,
)


SCHEMA_VERSION = 1
BACKEND = "gnu-binutils-recursive-x86_64-v1"
EXACT_SPAN_SCHEMA_VERSION = 1
EXACT_SPAN_BACKEND = "gnu-binutils-exact-span-x86_64-v1"
OBJDUMP_PROFILE = (
    "GNU objdump -d -w -M intel --show-raw-insn --disassemble-zeroes"
)

_MAX_INPUT_TEXT_BYTES = 8 * 1024 * 1024
_MAX_ELF_BYTES = 64 * 1024 * 1024
_MAX_EXECUTABLE_SEGMENTS = 32
_MAX_FUNCTION_ENTRIES = 16_384
_MAX_EXACT_SPANS = 4_096
_MAX_DECODED_INSTRUCTIONS = 100_000
_MAX_MANIFEST_BYTES = 32 * 1024 * 1024
_MAX_EXACT_MNEMONIC_BYTES = 64
_MAX_EXACT_OPERAND_BYTES = 4_096
_MAX_EXACT_DECODE_TEXT_BYTES = 8 * 1024 * 1024
_MAX_OBJDUMP_LINE_BYTES = 8 * 1024

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_LINE_BREAK_RE = re.compile(r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_NM_RE = re.compile(
    r"^\s*([0-9A-Fa-f]+)(?:\s+([0-9A-Fa-f]+))?\s+"
    r"([A-Za-z?])\s+(\S+)\s*$"
)
_OBJDUMP_RE = re.compile(
    r"^\s*([0-9A-Fa-f]+):\s*"
    r"((?:[0-9A-Fa-f]{2}(?:\s+|$)){1,15})"
    r"([A-Za-z][A-Za-z0-9_.]*)(?:\s+(.*?))?\s*$"
)
_LOAD_RE = re.compile(
    r"^\s*LOAD\s+"
    r"(0x[0-9A-Fa-f]+)\s+"  # Offset
    r"(0x[0-9A-Fa-f]+)\s+"  # VirtAddr
    r"(0x[0-9A-Fa-f]+)\s+"  # PhysAddr
    r"(0x[0-9A-Fa-f]+)\s+"  # FileSiz
    r"(0x[0-9A-Fa-f]+)\s+"  # MemSiz
    r"(.+?)\s+"              # Flags, e.g. R E
    r"(0x[0-9A-Fa-f]+)\s*$"  # Align
)
_DIRECT_TARGET_RE = re.compile(
    r"^(?:0x)?([0-9A-Fa-f]+)(?:\s+<[^>]+>)?(?:\s*(?:#.*)?)?$"
)
_CONDITIONAL_JUMP_RE = re.compile(
    r"j(?:a|ae|b|be|c|e|g|ge|l|le|na|nae|nb|nbe|nc|ne|ng|nge|"
    r"nl|nle|no|np|ns|nz|o|p|pe|po|s|z|cxz|ecxz|rcxz)\Z"
)
_SET_RE = re.compile(r"set[a-z]+\Z")
_CMOV_RE = re.compile(r"cmov[a-z]+\Z")

_CALL_MNEMONICS = frozenset({"call", "callq"})
_RETURN_MNEMONICS = frozenset({"ret", "retq"})
_PUSH_MNEMONICS = frozenset({"push", "pushq", "pushf", "pushfq"})
_POP_MNEMONICS = frozenset({"pop", "popq", "popf", "popfq"})
_UNCONDITIONAL_JUMP_MNEMONICS = frozenset({"jmp", "jmpq"})
_LOOP_MNEMONICS = frozenset({"loop", "loope", "loopne"})
_CONTROL_EVIDENCE_TOKEN = object()

_FUNCTION_TYPES = frozenset("TtWw")
_NO_STACK_EFFECT = frozenset({
    "adc", "add", "and", "bsf", "bsr", "bswap", "bt", "btc", "btr",
    "bts", "cdq", "cdqe", "clc", "cld", "cmc", "cmp", "cqo", "cwd",
    "cwde", "dec", "div", "endbr64", "idiv", "imul", "inc", "lea",
    "mov", "movabs", "movsx", "movsxd", "movzx", "mul", "neg", "nop",
    "nopl", "nopw", "not", "or", "rol", "ror", "sal", "sar", "sbb",
    "shl", "shr", "stc", "std", "sub", "test", "xadd", "xor",
})
_EXACT_SPAN_NO_STACK_EFFECT = frozenset({
    # Bounded additions used only by the held-object exact-span lane.  The
    # recursive v1 manifest intentionally retains its smaller vocabulary.
    "blsmsk", "movaps", "movd", "movdqa", "movdqu", "movhpd", "movhps",
    "movlpd", "movq", "movups", "paddq", "pcmpeqb", "pminub", "pmovmskb",
    "por", "prefetchnta", "pshufd", "pslldq", "psrldq", "psubb",
    "punpcklbw", "punpckldq", "punpcklqdq", "punpcklwd", "pxor", "rdtsc",
    "shufpd", "tzcnt", "vmovd", "vmovdqa", "vmovdqu", "vpbroadcastb",
    "vpcmpeqb", "vpmovmskb", "vpxor", "vzeroupper", "xchg",
})
_EXACT_SPAN_KNOWN_NO_STACK_EFFECT = (
    _NO_STACK_EFFECT | _EXACT_SPAN_NO_STACK_EFFECT
)
_FIRST_OPERAND_READ_ONLY = frozenset({"cmp", "test", "bt"})
_SHADOW_STACK_CONTROL = frozenset({
    "clrssbsy", "incsspd", "incsspq", "rdsspd", "rdsspq", "rstorssp",
    "saveprevssp", "setssbsy", "wrssd", "wrssq", "wrussd", "wrussq",
})
_ARCHITECTURAL_TRAPS = frozenset({
    "hlt", "int", "int1", "int3", "into", "iret", "iretd", "iretq",
    "syscall", "sysenter", "sysexit", "sysret", "ud2",
})
_LINEAR_TRAP_MNEMONICS = _ARCHITECTURAL_TRAPS | frozenset(
    {"sysexitq", "sysretl", "sysretq"}
)
_EXACT_TERMINAL_HLT_BYTES = b"\xf4"
_LEGACY_PREFIXES = frozenset({
    0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67,
    0xF0, 0xF2, 0xF3,
})


class ManifestError(ValueError):
    """Controlled metadata cannot support a fail-closed instruction map."""


class TruncatedExactSpanError(ManifestError):
    """An exact span ends after an authenticated complete instruction prefix."""

    def __init__(self, retry_end: int) -> None:
        if type(retry_end) is not int or not 0 < retry_end <= _UINT64_MAX:
            raise ValueError("truncated exact-span retry end is malformed")
        self.retry_end = retry_end
        super().__init__(
            f"exact span has an incomplete tail after 0x{retry_end:x}"
        )


class UnsupportedExactSpanSuffixError(ManifestError):
    """An authenticated later instruction cannot extend a usable prefix."""

    def __init__(
        self,
        retry_end: int,
        mnemonic: str,
        *,
        prefix_manifest: object | None = None,
    ) -> None:
        if type(retry_end) is not int or not 0 < retry_end <= _UINT64_MAX:
            raise ValueError("unsupported exact-span retry end is malformed")
        if type(mnemonic) is not str or not mnemonic:
            raise ValueError("unsupported exact-span mnemonic is malformed")
        self.retry_end = retry_end
        self.mnemonic = mnemonic
        self.prefix_manifest = prefix_manifest
        super().__init__(
            f"unsupported legacy-prefixed instruction at 0x{retry_end:x}: "
            f"{mnemonic}"
        )


def _positive_int(value: int, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _uint64(value: int, label: str) -> None:
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise ValueError(f"{label} must fit uint64")


def _uint64_span(start: int, size: int, label: str) -> None:
    if start + size > _UINT64_MAX + 1:
        raise ValueError(f"{label} exceeds uint64 address space")


def _one_line(value: str, label: str) -> None:
    if (not isinstance(value, str) or not value.strip()
            or "\0" in value or _LINE_BREAK_RE.search(value) is not None):
        raise ValueError(f"{label} must be one nonempty line")


@dataclass(frozen=True, order=True)
class ExecutableSegment:
    """One file-backed executable PT_LOAD span from GNU readelf."""

    virtual_address: int
    memory_size: int
    file_offset: int
    file_size: int
    flags: str
    alignment: int

    def __post_init__(self) -> None:
        _positive_int(self.virtual_address, "segment virtual_address")
        _positive_int(self.memory_size, "segment memory_size")
        _uint64(self.virtual_address, "segment virtual_address")
        _uint64(self.memory_size, "segment memory_size")
        _uint64_span(
            self.virtual_address,
            self.memory_size,
            "segment memory span",
        )
        if type(self.file_offset) is not int or self.file_offset < 0:
            raise ValueError("segment file_offset must be nonnegative")
        _positive_int(self.file_size, "segment file_size")
        _uint64(self.file_offset, "segment file_offset")
        _uint64(self.file_size, "segment file_size")
        _uint64_span(self.file_offset, self.file_size, "segment file span")
        if self.file_size > self.memory_size:
            raise ValueError("segment file_size exceeds memory_size")
        if not isinstance(self.flags, str) or self.flags not in {"E", "RE", "R E"}:
            raise ValueError("segment flags must be canonical executable flags")
        _positive_int(self.alignment, "segment alignment")
        _uint64(self.alignment, "segment alignment")
        if self.alignment & (self.alignment - 1):
            raise ValueError("segment alignment must be a power of two")
        if (
            self.virtual_address % self.alignment
            != self.file_offset % self.alignment
        ):
            raise ValueError(
                "segment virtual_address/file_offset alignment is incongruent"
            )

    @property
    def memory_end(self) -> int:
        return self.virtual_address + self.memory_size

    @property
    def file_end_rip(self) -> int:
        return self.virtual_address + self.file_size


@dataclass(frozen=True, order=True)
class FunctionEntry:
    """One positive-size function symbol bound to executable bytes."""

    address: int
    size: int
    name: str
    symbol_type: str
    aliases: tuple[str, ...] = ()
    alias_symbol_types: tuple[str, ...] = ()
    selected_root: bool = False
    direct_scope: bool = False
    indirect_allowed: bool = False

    def __post_init__(self) -> None:
        _positive_int(self.address, "function address")
        _positive_int(self.size, "function size")
        _uint64(self.address, "function address")
        _uint64(self.size, "function size")
        _uint64_span(self.address, self.size, "function span")
        if "\0" in self.name:
            raise ValueError("function name must be canonical")
        _one_line(self.name, "function name")
        if (
            self.name != self.name.strip()
            or any(character.isspace() for character in self.name)
        ):
            raise ValueError("function name must be canonical")
        if self.symbol_type not in _FUNCTION_TYPES:
            raise ValueError("unsupported function symbol type")
        if (self.aliases != tuple(sorted(set(self.aliases)))
                or self.name in self.aliases
                or any(
                    not isinstance(alias, str)
                    or not alias.strip()
                    or alias != alias.strip()
                    or any(character.isspace() for character in alias)
                    or "\0" in alias
                    or "\n" in alias
                    or "\r" in alias
                    for alias in self.aliases
                )):
            raise ValueError("function aliases must be unique and canonical")
        if (len(self.aliases) != len(self.alias_symbol_types)
                or any(kind not in _FUNCTION_TYPES
                       for kind in self.alias_symbol_types)):
            raise ValueError("function alias symbol types are malformed")
        if any(
            type(value) is not bool
            for value in (
                self.selected_root,
                self.direct_scope,
                self.indirect_allowed,
            )
        ):
            raise ValueError("function role flags must be booleans")

    @property
    def end_rip(self) -> int:
        return self.address + self.size

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True, order=True)
class DecodedInstruction:
    """One recursively reachable, nonoverlapping instruction."""

    address: int
    raw_bytes: bytes
    mnemonic: str
    operands: str
    stack_delta: int
    terminator: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    target_scope: str
    byte_digest: str

    def __post_init__(self) -> None:
        _positive_int(self.address, "instruction address")
        _uint64(self.address, "instruction address")
        if (not isinstance(self.raw_bytes, bytes)
                or not 1 <= len(self.raw_bytes) <= 15):
            raise ValueError("instruction bytes must contain 1..15 bytes")
        _uint64_span(
            self.address,
            len(self.raw_bytes),
            "instruction span",
        )
        _one_line(self.mnemonic, "instruction mnemonic")
        if (
            not isinstance(self.operands, str)
            or "\0" in self.operands
            or _LINE_BREAK_RE.search(self.operands) is not None
            or self.operands != self.operands.strip()
        ):
            raise ValueError("instruction operands must be one canonical line")
        if (
            type(self.stack_delta) is not int
            or not _INT64_MIN <= self.stack_delta <= _INT64_MAX
        ):
            raise ValueError("instruction stack_delta must fit int64")
        if self.terminator not in {
            "none", "call_direct", "call_indirect", "jump_direct",
            "jump_indirect", "conditional", "ret",
        }:
            raise ValueError("unsupported terminator")
        if self.target_scope not in {
            "none", "candidate", "external", "explicit_indirect",
        }:
            raise ValueError("unsupported target_scope")
        if not _SHA256_RE.fullmatch(self.byte_digest):
            raise ValueError("instruction byte_digest must be lowercase SHA-256")
        if self.byte_digest != hashlib.sha256(self.raw_bytes).hexdigest():
            raise ValueError("instruction byte_digest does not bind raw_bytes")
        if self.terminator in {"call_direct", "call_indirect", "conditional"}:
            _positive_int(self.fallthrough_rip, "instruction fallthrough_rip")
            _uint64(self.fallthrough_rip, "instruction fallthrough_rip")
        elif self.fallthrough_rip is not None:
            raise ValueError("terminator cannot define fallthrough_rip")
        if self.terminator in {"call_direct", "jump_direct", "conditional"}:
            _positive_int(self.direct_target_rip, "instruction direct_target_rip")
            _uint64(self.direct_target_rip, "instruction direct_target_rip")
            if self.target_scope not in {"candidate", "external"}:
                raise ValueError("direct edge needs candidate/external scope")
        elif self.direct_target_rip is not None:
            raise ValueError("non-direct instruction has direct_target_rip")
        if (self.terminator in {"call_indirect", "jump_indirect"}
                and self.target_scope != "explicit_indirect"):
            raise ValueError("indirect edge needs explicit target scope")
        if (self.terminator not in {
                "call_direct", "jump_direct", "conditional",
                "call_indirect", "jump_indirect",
        } and self.target_scope != "none"):
            raise ValueError("non-edge instruction cannot define target scope")

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)


@dataclass(frozen=True)
class ToolVersions:
    """Exact GNU binutils identities used to produce controlled text."""

    readelf: str
    objdump: str
    nm: str

    def __post_init__(self) -> None:
        _one_line(self.readelf, "readelf version")
        _one_line(self.objdump, "objdump version")
        _one_line(self.nm, "nm version")
        if ("GNU readelf" not in self.readelf
                or "GNU objdump" not in self.objdump
                or "GNU nm" not in self.nm):
            raise ValueError("tool versions must identify GNU binutils")


def _manifest_geometry_error(
    executable_segments: tuple[ExecutableSegment, ...],
    function_entries: tuple[FunctionEntry, ...],
    instructions: tuple[DecodedInstruction, ...],
    check_deadline: Callable[[], None] | None = None,
) -> str | None:
    """Return first divergence from builder-authenticated span geometry."""
    for left, right in zip(executable_segments, executable_segments[1:]):
        if right.virtual_address < left.memory_end:
            return "manifest executable segments overlap"
    for left, right in zip(function_entries, function_entries[1:]):
        if right.address < left.end_rip:
            return "manifest function spans overlap"
    for left, right in zip(instructions, instructions[1:]):
        if right.address < left.end_rip:
            return "manifest instruction spans overlap"

    segment_index = 0
    for index, entry in enumerate(function_entries):
        if check_deadline is not None and index % 256 == 0:
            check_deadline()
        while (
            segment_index + 1 < len(executable_segments)
            and executable_segments[segment_index + 1].virtual_address
            <= entry.address
        ):
            segment_index += 1
        segment = executable_segments[segment_index]
        if not (
            segment.virtual_address <= entry.address
            and entry.end_rip <= segment.file_end_rip
        ):
            return "manifest function lacks unique executable provenance"

    segment_index = 0
    entry_index = 0
    for index, instruction in enumerate(instructions):
        if check_deadline is not None and index % 256 == 0:
            check_deadline()
        while (
            segment_index + 1 < len(executable_segments)
            and executable_segments[segment_index + 1].virtual_address
            <= instruction.address
        ):
            segment_index += 1
        segment = executable_segments[segment_index]
        if not (
            segment.virtual_address <= instruction.address
            and instruction.end_rip <= segment.file_end_rip
        ):
            return "manifest instruction lacks unique executable provenance"
        while (
            entry_index + 1 < len(function_entries)
            and function_entries[entry_index + 1].address <= instruction.address
        ):
            entry_index += 1
        entry = function_entries[entry_index]
        if not (
            entry.address <= instruction.address
            and instruction.end_rip <= entry.end_rip
        ):
            return "manifest instruction lacks unique function provenance"

    instruction_rips = {instruction.address for instruction in instructions}
    if any(entry.address not in instruction_rips for entry in function_entries):
        return "manifest function entry lacks a decoded instruction"
    return None


def _manifest_control_flow_error(
    function_entries: tuple[FunctionEntry, ...],
    instructions: tuple[DecodedInstruction, ...],
    check_deadline: Callable[[], None] | None = None,
) -> str | None:
    """Return first divergence from recursive builder control-flow closure."""
    instruction_by_rip = {
        instruction.address: instruction for instruction in instructions
    }
    owner_by_rip: dict[int, FunctionEntry] = {}
    entry_index = 0
    for index, instruction in enumerate(instructions):
        if check_deadline is not None and index % 256 == 0:
            check_deadline()
        while (
            entry_index + 1 < len(function_entries)
            and function_entries[entry_index + 1].address <= instruction.address
        ):
            entry_index += 1
        owner_by_rip[instruction.address] = function_entries[entry_index]

    entry_starts = tuple(entry.address for entry in function_entries)

    def containing_entry(address: int) -> FunctionEntry | None:
        index = bisect_right(entry_starts, address) - 1
        if index < 0:
            return None
        entry = function_entries[index]
        return entry if entry.address <= address < entry.end_rip else None

    successors_by_rip: dict[int, tuple[int, ...]] = {}
    for index, instruction in enumerate(instructions):
        if check_deadline is not None and index % 256 == 0:
            check_deadline()
        owner = owner_by_rip[instruction.address]
        successors: list[int] = []
        if instruction.terminator == "none":
            successor = instruction.end_rip
            if (
                successor in instruction_by_rip
                and owner_by_rip[successor] != owner
            ):
                return "manifest fallthrough lacks same-function provenance"
            if successor in instruction_by_rip:
                successors.append(successor)
            elif successor != owner.end_rip:
                return "manifest fallthrough has an interior decode gap"
        elif instruction.terminator in {
            "call_direct", "call_indirect", "conditional",
        }:
            if instruction.fallthrough_rip is None:
                return "manifest call/conditional lacks fallthrough"
            if (
                instruction.fallthrough_rip in instruction_by_rip
                and owner_by_rip[instruction.fallthrough_rip] != owner
            ):
                return "manifest fallthrough lacks same-function provenance"
            if instruction.fallthrough_rip in instruction_by_rip:
                successors.append(instruction.fallthrough_rip)
            elif instruction.fallthrough_rip != owner.end_rip:
                return "manifest fallthrough has an interior decode gap"

        if instruction.terminator in {
            "call_direct", "jump_direct", "conditional",
        }:
            target = instruction.direct_target_rip
            if target is None:
                return "manifest direct edge lacks target"
            target_owner = containing_entry(target)
            if instruction.target_scope == "candidate":
                if target not in instruction_by_rip or target_owner is None:
                    return "manifest candidate target lacks decoded provenance"
                if target_owner != owner and target != target_owner.address:
                    return "manifest cross-function target is not an entry"
                successors.append(target)
            elif target_owner is not None:
                return "manifest external target enters a selected function"
        successors_by_rip[instruction.address] = tuple(set(successors))

    pending = [entry.address for entry in function_entries]
    reachable: set[int] = set()
    while pending:
        if check_deadline is not None and len(reachable) % 256 == 0:
            check_deadline()
        address = pending.pop()
        if address in reachable:
            continue
        reachable.add(address)
        pending.extend(successors_by_rip[address])
    if len(reachable) != len(instructions):
        return "manifest contains unreachable instructions"
    return None


def _manifest_byte_semantics_error(
    instructions: tuple[DecodedInstruction, ...],
    check_deadline: Callable[[], None] | None = None,
) -> str | None:
    """Return first decoded control/stack field not bound by raw bytes."""
    for index, instruction in enumerate(instructions):
        if check_deadline is not None and index % 256 == 0:
            check_deadline()
        raw = _RawInstruction(
            instruction.address,
            instruction.raw_bytes,
            instruction.mnemonic,
            instruction.operands,
        )
        try:
            _corroborate_control(raw, instruction)
        except ManifestError as exc:
            return f"manifest decoded semantics disagree with bytes: {exc}"
        if (
            instruction.terminator in {
                "call_direct", "call_indirect", "conditional",
            }
            and instruction.fallthrough_rip != instruction.end_rip
        ):
            return "manifest fallthrough disagrees with instruction bytes"
    return None


@dataclass(frozen=True)
class DisassemblyManifest:
    """Deterministic Phase-1 metadata; never a production verdict by itself."""

    image_sha256: str
    tool_versions: ToolVersions
    elf_sha256: str
    executable_segments: tuple[ExecutableSegment, ...]
    function_entries: tuple[FunctionEntry, ...]
    root_entry_rips: tuple[int, ...]
    indirect_entry_rips: tuple[int, ...]
    instructions: tuple[DecodedInstruction, ...]
    objdump_profile: str = OBJDUMP_PROFILE
    schema_version: int = SCHEMA_VERSION
    backend: str = BACKEND

    def __post_init__(self) -> None:
        if not _IMAGE_RE.fullmatch(self.image_sha256):
            raise ValueError("image_sha256 must be an immutable image id")
        if not _SHA256_RE.fullmatch(self.elf_sha256):
            raise ValueError("elf_sha256 must be lowercase SHA-256")
        if self.schema_version != SCHEMA_VERSION or self.backend != BACKEND:
            raise ValueError("manifest schema/backend mismatch")
        if self.objdump_profile != OBJDUMP_PROFILE:
            raise ValueError("manifest objdump profile mismatch")
        if not self.executable_segments or not self.function_entries:
            raise ValueError("manifest needs executable segments and functions")
        if not self.root_entry_rips or not self.instructions:
            raise ValueError("manifest needs roots and reachable instructions")
        if (len(self.executable_segments) > _MAX_EXECUTABLE_SEGMENTS
                or len(self.function_entries) > _MAX_FUNCTION_ENTRIES
                or len(self.instructions) > _MAX_DECODED_INSTRUCTIONS):
            raise ValueError("manifest exceeds hard capacity")
        if self.executable_segments != tuple(sorted(self.executable_segments)):
            raise ValueError("executable segments must be canonical")
        if self.function_entries != tuple(sorted(self.function_entries)):
            raise ValueError("function entries must be canonical")
        if self.instructions != tuple(sorted(self.instructions)):
            raise ValueError("instructions must be canonical")
        if self.root_entry_rips != tuple(sorted(set(self.root_entry_rips))):
            raise ValueError("root entries must be canonical")
        if self.indirect_entry_rips != tuple(
                sorted(set(self.indirect_entry_rips))):
            raise ValueError("indirect entries must be canonical")
        entry_rips = {entry.address for entry in self.function_entries}
        if (not set(self.root_entry_rips) <= entry_rips
                or not set(self.indirect_entry_rips) <= entry_rips):
            raise ValueError("selected entries must name manifest functions")
        if self.root_entry_rips != tuple(
            entry.address for entry in self.function_entries
            if entry.selected_root
        ):
            raise ValueError("root entry flags differ from root_entry_rips")
        if self.indirect_entry_rips != tuple(
            entry.address for entry in self.function_entries
            if entry.indirect_allowed
        ):
            raise ValueError(
                "indirect entry flags differ from indirect_entry_rips"
            )
        geometry_error = _manifest_geometry_error(
            self.executable_segments,
            self.function_entries,
            self.instructions,
        )
        if geometry_error is not None:
            raise ValueError(geometry_error)
        byte_semantics_error = _manifest_byte_semantics_error(
            self.instructions,
        )
        if byte_semantics_error is not None:
            raise ValueError(byte_semantics_error)
        control_flow_error = _manifest_control_flow_error(
            self.function_entries,
            self.instructions,
        )
        if control_flow_error is not None:
            raise ValueError(control_flow_error)

    def allows_indirect_target(self, address: int) -> bool:
        """Return whether caller explicitly selected this function entry."""
        return type(address) is int and address in self.indirect_entry_rips

    def canonical_bytes_bounded(
        self,
        deadline_monotonic: float | None = None,
    ) -> bytes:
        """Return D2 exact-type JSON under bounded text, work, and deadline."""
        if deadline_monotonic is not None and (
            isinstance(deadline_monotonic, bool)
            or not isinstance(deadline_monotonic, (int, float))
            or not math.isfinite(float(deadline_monotonic))
        ):
            raise ValueError("manifest deadline must be finite")

        def check_deadline() -> None:
            if (
                deadline_monotonic is not None
                and time.monotonic() >= float(deadline_monotonic)
            ):
                raise ManifestError("manifest deadline expired during serialization")

        check_deadline()
        if (
            type(self.tool_versions) is not ToolVersions
            or type(self.image_sha256) is not str
            or _IMAGE_RE.fullmatch(self.image_sha256) is None
            or type(self.elf_sha256) is not str
            or _SHA256_RE.fullmatch(self.elf_sha256) is None
            or type(self.objdump_profile) is not str
            or self.objdump_profile != OBJDUMP_PROFILE
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or type(self.executable_segments) is not tuple
            or not 0 < len(self.executable_segments) <= _MAX_EXECUTABLE_SEGMENTS
            or type(self.function_entries) is not tuple
            or not 0 < len(self.function_entries) <= _MAX_FUNCTION_ENTRIES
            or type(self.root_entry_rips) is not tuple
            or not 0 < len(self.root_entry_rips) <= len(self.function_entries)
            or type(self.indirect_entry_rips) is not tuple
            or len(self.indirect_entry_rips) > len(self.function_entries)
            or type(self.instructions) is not tuple
            or not 0 < len(self.instructions) <= _MAX_DECODED_INSTRUCTIONS
            or any(type(item) is not int for item in self.root_entry_rips)
            or any(type(item) is not int for item in self.indirect_entry_rips)
        ):
            raise ManifestError("manifest containers have the wrong exact types")

        aggregate_text_bytes = 0

        def bounded_text(value: object, label: str, maximum: int) -> str:
            nonlocal aggregate_text_bytes
            if type(value) is not str or len(value) > maximum:
                raise ManifestError(f"{label} exceeds hard text capacity")
            encoded_size = len(value.encode("utf-8", "strict"))
            if encoded_size > maximum:
                raise ManifestError(f"{label} exceeds hard text capacity")
            aggregate_text_bytes += encoded_size
            if aggregate_text_bytes > _MAX_INPUT_TEXT_BYTES:
                raise ManifestError("manifest text exceeds aggregate capacity")
            return value

        bounded_text(self.image_sha256, "manifest image", 71)
        bounded_text(self.elf_sha256, "manifest ELF digest", 64)
        bounded_text(self.objdump_profile, "manifest objdump profile", 256)
        bounded_text(self.backend, "manifest backend", 256)
        if (
            type(self.tool_versions.readelf) is not str
            or type(self.tool_versions.objdump) is not str
            or type(self.tool_versions.nm) is not str
        ):
            raise ManifestError("manifest tool versions have the wrong exact types")
        bounded_text(self.tool_versions.readelf, "readelf version", 4_096)
        bounded_text(self.tool_versions.objdump, "objdump version", 4_096)
        bounded_text(self.tool_versions.nm, "nm version", 4_096)
        self.tool_versions.__post_init__()
        segment_rows: list[dict[str, object]] = []
        for index, segment in enumerate(self.executable_segments):
            if index % 64 == 0:
                check_deadline()
            if type(segment) is not ExecutableSegment:
                raise ManifestError("manifest segment has the wrong exact type")
            if type(segment.flags) is not str:
                raise ManifestError("manifest segment flags have the wrong exact type")
            bounded_text(segment.flags, "segment flags", 64)
            segment.__post_init__()
            segment_rows.append({
                "alignment": segment.alignment,
                "file_offset": segment.file_offset,
                "file_size": segment.file_size,
                "flags": segment.flags,
                "memory_size": segment.memory_size,
                "virtual_address": segment.virtual_address,
            })
        function_rows: list[dict[str, object]] = []
        for index, entry in enumerate(self.function_entries):
            if index % 128 == 0:
                check_deadline()
            if type(entry) is not FunctionEntry:
                raise ManifestError("manifest function has the wrong exact type")
            if (
                type(entry.name) is not str
                or type(entry.symbol_type) is not str
                or type(entry.aliases) is not tuple
                or type(entry.alias_symbol_types) is not tuple
                or len(entry.aliases) > 256
                or len(entry.alias_symbol_types) != len(entry.aliases)
                or any(type(alias) is not str for alias in entry.aliases)
                or any(type(kind) is not str for kind in entry.alias_symbol_types)
                or type(entry.selected_root) is not bool
                or type(entry.direct_scope) is not bool
                or type(entry.indirect_allowed) is not bool
            ):
                raise ManifestError("manifest function fields have wrong exact types")
            bounded_text(entry.name, "function name", 4_096)
            bounded_text(entry.symbol_type, "function symbol type", 64)
            for alias in entry.aliases:
                bounded_text(alias, "function alias", 4_096)
            for kind in entry.alias_symbol_types:
                bounded_text(kind, "function alias symbol type", 64)
            entry.__post_init__()
            function_rows.append({
                "address": entry.address,
                "aliases": list(entry.aliases),
                "alias_symbol_types": list(entry.alias_symbol_types),
                "direct_scope": entry.direct_scope,
                "indirect_allowed": entry.indirect_allowed,
                "name": entry.name,
                "selected_root": entry.selected_root,
                "size": entry.size,
                "symbol_type": entry.symbol_type,
            })
        instruction_rows: list[dict[str, object]] = []
        for index, instruction in enumerate(self.instructions):
            if index % 256 == 0:
                check_deadline()
            if type(instruction) is not DecodedInstruction:
                raise ManifestError("manifest instruction has the wrong exact type")
            if (
                type(instruction.raw_bytes) is not bytes
                or type(instruction.mnemonic) is not str
                or type(instruction.operands) is not str
                or type(instruction.stack_delta) is not int
                or type(instruction.terminator) is not str
                or (
                    instruction.fallthrough_rip is not None
                    and type(instruction.fallthrough_rip) is not int
                )
                or (
                    instruction.direct_target_rip is not None
                    and type(instruction.direct_target_rip) is not int
                )
                or type(instruction.target_scope) is not str
                or type(instruction.byte_digest) is not str
            ):
                raise ManifestError("manifest instruction fields have wrong exact types")
            bounded_text(instruction.mnemonic, "instruction mnemonic", 64)
            bounded_text(instruction.operands, "instruction operands", 4_096)
            bounded_text(instruction.target_scope, "instruction target scope", 64)
            bounded_text(instruction.terminator, "instruction terminator", 64)
            instruction.__post_init__()
            instruction_rows.append({
                "address": instruction.address,
                "byte_digest": instruction.byte_digest,
                "direct_target_rip": instruction.direct_target_rip,
                "fallthrough_rip": instruction.fallthrough_rip,
                "mnemonic": instruction.mnemonic,
                "operands": instruction.operands,
                "raw_bytes": instruction.raw_bytes.hex(),
                "stack_delta": instruction.stack_delta,
                "target_scope": instruction.target_scope,
                "terminator": instruction.terminator,
            })
        for rows, label in (
            (self.executable_segments, "executable segments"),
            (self.function_entries, "function entries"),
            (self.instructions, "instructions"),
        ):
            for index, (left, right) in enumerate(zip(rows, rows[1:])):
                if index % 256 == 0:
                    check_deadline()
                if right < left:
                    raise ManifestError(f"{label} must be canonical")
        for rows, label in (
            (self.root_entry_rips, "root entries"),
            (self.indirect_entry_rips, "indirect entries"),
        ):
            for index, (left, right) in enumerate(zip(rows, rows[1:])):
                if index % 256 == 0:
                    check_deadline()
                if right <= left:
                    raise ManifestError(f"{label} must be canonical")
        entry_rips: set[int] = set()
        for index, entry in enumerate(self.function_entries):
            if index % 256 == 0:
                check_deadline()
            entry_rips.add(entry.address)
        if (
            any(address not in entry_rips for address in self.root_entry_rips)
            or any(
                address not in entry_rips for address in self.indirect_entry_rips
            )
        ):
            raise ManifestError("selected entries must name manifest functions")
        if self.root_entry_rips != tuple(
            entry.address for entry in self.function_entries
            if entry.selected_root
        ):
            raise ManifestError(
                "root entry flags differ from root_entry_rips"
            )
        if self.indirect_entry_rips != tuple(
            entry.address for entry in self.function_entries
            if entry.indirect_allowed
        ):
            raise ManifestError(
                "indirect entry flags differ from indirect_entry_rips"
            )
        geometry_error = _manifest_geometry_error(
            self.executable_segments,
            self.function_entries,
            self.instructions,
            check_deadline,
        )
        if geometry_error is not None:
            raise ManifestError(geometry_error)
        byte_semantics_error = _manifest_byte_semantics_error(
            self.instructions,
            check_deadline,
        )
        if byte_semantics_error is not None:
            raise ManifestError(byte_semantics_error)
        control_flow_error = _manifest_control_flow_error(
            self.function_entries,
            self.instructions,
            check_deadline,
        )
        if control_flow_error is not None:
            raise ManifestError(control_flow_error)
        payload = {
            "backend": self.backend,
            "elf_sha256": self.elf_sha256,
            "executable_segments": segment_rows,
            "function_entries": function_rows,
            "image_sha256": self.image_sha256,
            "indirect_entry_rips": list(self.indirect_entry_rips),
            "instructions": instruction_rows,
            "objdump_profile": self.objdump_profile,
            "root_entry_rips": list(self.root_entry_rips),
            "schema_version": self.schema_version,
            "tool_versions": {
                "nm": self.tool_versions.nm,
                "objdump": self.tool_versions.objdump,
                "readelf": self.tool_versions.readelf,
            },
        }
        if deadline_monotonic is None:
            encoded = json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("ascii")
        else:
            encoded_buffer = bytearray()
            encoder = json.JSONEncoder(
                sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
            for index, chunk in enumerate(encoder.iterencode(payload)):
                if index % 256 == 0:
                    check_deadline()
                encoded_chunk = chunk.encode("ascii")
                if len(encoded_buffer) > _MAX_MANIFEST_BYTES - len(encoded_chunk):
                    raise ManifestError("canonical manifest exceeds hard byte capacity")
                encoded_buffer.extend(encoded_chunk)
            encoded = bytes(encoded_buffer)
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise ValueError("canonical manifest exceeds hard byte capacity")
        check_deadline()
        return encoded

    def canonical_bytes(self) -> bytes:
        """Return legacy stable ASCII JSON excluding no load-bearing field."""
        return self.canonical_bytes_bounded()

    def digest(self) -> str:
        """SHA-256 identity of canonical manifest serialization."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class _RawInstruction:
    address: int
    raw_bytes: bytes
    mnemonic: str
    operands: str

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)


@dataclass(frozen=True, slots=True, init=False)
class _ControlEvidence:
    source: _RawInstruction
    raw_control: tuple[str, int | None]
    rendered_control: tuple[str, int | None]

    def __init__(
        self,
        token: object,
        source: _RawInstruction,
        raw_control: tuple[str, int | None],
        rendered_control: tuple[str, int | None],
    ) -> None:
        if token is not _CONTROL_EVIDENCE_TOKEN:
            raise TypeError("control evidence is classifier-minted")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "raw_control", raw_control)
        object.__setattr__(self, "rendered_control", rendered_control)


@dataclass(frozen=True, slots=True)
class ExactObjdumpInstructionBoundary:
    """One linear-sweep boundary hint with raw-corroborated control class."""

    address: int
    raw_bytes: bytes
    terminator: str
    direct_target_rip: int | None

    def __post_init__(self) -> None:
        direct = {"call_direct", "jump_direct", "conditional"}
        allowed = {
            "none", "call_direct", "call_indirect", "jump_direct",
            "jump_indirect", "conditional", "ret", "syscall", "trap",
        }
        if (
            type(self.address) is not int
            or type(self.raw_bytes) is not bytes
            or not 1 <= len(self.raw_bytes) <= 15
            or not 0 < self.address <= _UINT64_MAX - len(self.raw_bytes)
            or type(self.terminator) is not str
            or self.terminator not in allowed
            or (
                self.terminator in direct
                and (
                    type(self.direct_target_rip) is not int
                    or not 0 <= self.direct_target_rip <= _UINT64_MAX
                )
            )
            or (
                self.terminator not in direct
                and self.direct_target_rip is not None
            )
        ):
            raise ValueError("objdump boundary fields are malformed")

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)

    @property
    def fallthrough_rip(self) -> int | None:
        if self.terminator in {
            "none",
            "call_direct",
            "call_indirect",
            "conditional",
            "syscall",
        }:
            return self.end_rip
        return None


def _bounded_text(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{label} must be text")
    if len(value.encode("utf-8", "strict")) > _MAX_INPUT_TEXT_BYTES:
        raise ManifestError(f"{label} exceeds hard byte capacity")
    return value


def _parse_elf_executable_segments(
        elf_bytes: bytes,
        readelf_text: str,
) -> tuple[ExecutableSegment, ...]:
    if not isinstance(elf_bytes, bytes):
        raise ManifestError("elf_bytes must be immutable bytes")
    if len(elf_bytes) < 64 or len(elf_bytes) > _MAX_ELF_BYTES:
        raise ManifestError("ELF byte length is outside hard capacity")
    if elf_bytes[:4] != b"\x7fELF":
        raise ManifestError("ELF magic is missing")
    if elf_bytes[4] != 2 or elf_bytes[5] != 1 or elf_bytes[6] != 1:
        raise ManifestError("ELF must be ELF64 little-endian version 1")
    elf_type, machine = struct.unpack_from("<HH", elf_bytes, 16)
    if elf_type != 2:
        raise ManifestError("ELF must be ET_EXEC/non-PIE")
    if machine != 62:
        raise ManifestError("ELF machine must be x86-64")
    required_headers = (
        r"(?m)^\s*Class:\s+ELF64\s*$",
        r"(?m)^\s*Data:\s+2's complement, little endian\s*$",
        r"(?m)^\s*Type:\s+EXEC\b",
        r"(?m)^\s*Machine:\s+Advanced Micro Devices X86-64\s*$",
    )
    if any(re.search(pattern, readelf_text) is None
           for pattern in required_headers):
        raise ManifestError("GNU readelf header is not ELF64 x86-64 ET_EXEC")
    program_offset = struct.unpack_from("<Q", elf_bytes, 32)[0]
    header_size, entry_size, entry_count = struct.unpack_from(
        "<HHH", elf_bytes, 52
    )
    if (header_size != 64 or entry_size != 56
            or not 1 <= entry_count <= _MAX_EXECUTABLE_SEGMENTS
            or program_offset < header_size
            or program_offset + entry_size * entry_count > len(elf_bytes)):
        raise ManifestError("ELF program-header table is malformed or unbounded")
    segments = []
    for index in range(entry_count):
        fields = struct.unpack_from(
            "<IIQQQQQQ", elf_bytes, program_offset + index * entry_size
        )
        kind, flags, offset, address, _physical, file_size, memory_size, align = (
            fields
        )
        if kind != 1 or not flags & 1:
            continue
        if flags & 2:
            raise ManifestError("ELF contains writable executable PT_LOAD")
        flag_text = "".join(
            letter for bit, letter in ((4, "R"), (2, "W"), (1, "E"))
            if flags & bit
        )
        try:
            segments.append(ExecutableSegment(
                virtual_address=address,
                memory_size=memory_size,
                file_offset=offset,
                file_size=file_size,
                flags=flag_text,
                alignment=align,
            ))
        except ValueError as exc:
            raise ManifestError("ELF executable PT_LOAD is malformed") from exc
    if not segments:
        raise ManifestError("ELF has no executable PT_LOAD")
    canonical = tuple(sorted(segments))
    for left, right in zip(canonical, canonical[1:]):
        if right.virtual_address < left.memory_end:
            raise ManifestError("ELF executable PT_LOAD segments overlap")
    return canonical


def _parse_segments(text: str) -> tuple[ExecutableSegment, ...]:
    segments = []
    for line in text.splitlines():
        match = _LOAD_RE.fullmatch(line)
        if match is None:
            if re.match(r"^\s*LOAD\b", line):
                raise ManifestError(
                    f"malformed GNU readelf LOAD row: {line.strip()}"
                )
            continue
        offset, address, _physical, file_size, memory_size, flags, align = (
            match.groups()
        )
        normalized_flags = "".join(flags.split())
        if "E" not in normalized_flags:
            continue
        if "W" in normalized_flags:
            raise ManifestError("writable executable PT_LOAD is forbidden")
        try:
            segment = ExecutableSegment(
                virtual_address=int(address, 16),
                memory_size=int(memory_size, 16),
                file_offset=int(offset, 16),
                file_size=int(file_size, 16),
                flags=normalized_flags,
                alignment=int(align, 16),
            )
        except ValueError as exc:
            raise ManifestError(
                f"malformed executable PT_LOAD: {line.strip()}"
            ) from exc
        segments.append(segment)
        if len(segments) > _MAX_EXECUTABLE_SEGMENTS:
            raise ManifestError("executable PT_LOAD count exceeds hard capacity")
    if not segments:
        raise ManifestError("GNU readelf text has no executable PT_LOAD")
    canonical = tuple(sorted(segments))
    for left, right in zip(canonical, canonical[1:]):
        if right.virtual_address < left.memory_end:
            raise ManifestError("executable PT_LOAD segments overlap")
    return canonical


def _parse_symbols(text: str) -> tuple[FunctionEntry, ...]:
    raw_symbols = []
    seen_rows = set()
    for line in text.splitlines():
        match = _NM_RE.fullmatch(line)
        if match is None:
            if re.match(r"^\s*[0-9A-Fa-f]+\s+", line):
                raise ManifestError(f"malformed GNU nm row: {line.strip()}")
            continue
        address_text, size_text, symbol_type, name = match.groups()
        row = (address_text.casefold(), size_text, symbol_type, name)
        if row in seen_rows:
            raise ManifestError(f"duplicate GNU nm symbol row: {name}")
        seen_rows.add(row)
        if symbol_type not in _FUNCTION_TYPES or size_text is None:
            continue
        address = int(address_text, 16)
        size = int(size_text, 16)
        if address <= 0 or size <= 0:
            continue
        raw_symbols.append((address, size, name, symbol_type))
        if len(raw_symbols) > _MAX_FUNCTION_ENTRIES:
            raise ManifestError("function symbol count exceeds hard capacity")
    if not raw_symbols:
        raise ManifestError("GNU nm text has no positive-size function symbols")
    grouped = {}
    for address, size, name, symbol_type in raw_symbols:
        group = grouped.setdefault(address, [])
        # Every prior append passed this same comparison, so the first row is
        # the canonical size witness.  Rescanning all aliases here is quadratic
        # on a legal max-cap same-address symbol table.
        if group and group[0][0] != size:
            raise ManifestError(
                f"conflicting exact-address symbol alias at 0x{address:x}"
            )
        group.append((size, name, symbol_type))
    symbols = []
    for address, group in grouped.items():
        ordered = sorted(group, key=lambda item: item[1])
        size, name, symbol_type = ordered[0]
        symbols.append(FunctionEntry(
            address,
            size,
            name,
            symbol_type,
            aliases=tuple(item[1] for item in ordered[1:]),
            alias_symbol_types=tuple(item[2] for item in ordered[1:]),
        ))
    canonical = tuple(sorted(symbols))
    for left, right in zip(canonical, canonical[1:]):
        if right.address < left.end_rip:
            raise ManifestError(
                f"function symbol spans partially overlap at 0x{right.address:x}"
            )
    return canonical


def _parse_instructions(
    text: str,
    check_deadline: Callable[[], None] | None = None,
) -> dict[int, _RawInstruction]:
    instructions = {}
    for line_index, line in enumerate(text.splitlines()):
        if check_deadline is not None and line_index % 256 == 0:
            check_deadline()
        match = _OBJDUMP_RE.fullmatch(line)
        if match is None:
            if re.match(r"^\s*[0-9A-Fa-f]+:\s*", line):
                raise ManifestError(
                    f"malformed GNU objdump instruction: {line.strip()}"
                )
            continue
        address_text, byte_text, mnemonic, operands = match.groups()
        address = int(address_text, 16)
        raw_bytes = bytes.fromhex(byte_text)
        if address <= 0 or not raw_bytes or len(raw_bytes) > 15:
            raise ManifestError(f"malformed objdump instruction: {line.strip()}")
        if address in instructions:
            raise ManifestError(f"duplicate objdump instruction at 0x{address:x}")
        normalized_operands = (operands or "").strip()
        if "%" in normalized_operands:
            raise ManifestError("AT&T-style operands violate Intel objdump profile")
        instructions[address] = _RawInstruction(
            address,
            raw_bytes,
            mnemonic.casefold(),
            normalized_operands,
        )
        if len(instructions) > _MAX_DECODED_INSTRUCTIONS:
            raise ManifestError("objdump instruction count exceeds hard capacity")
    if not instructions:
        raise ManifestError("GNU objdump text has no decoded instructions")
    if check_deadline is not None:
        check_deadline()
    ordered = sorted(instructions.values(), key=lambda item: item.address)
    for left, right in zip(ordered, ordered[1:]):
        if right.address < left.end_rip:
            raise ManifestError(
                f"overlapping objdump instructions at 0x{right.address:x}"
            )
    return instructions


def _inside_file_backed_segment(
        address: int,
        end_rip: int,
        segments: tuple[ExecutableSegment, ...],
) -> bool:
    return any(
        segment.virtual_address <= address < end_rip <= segment.file_end_rip
        for segment in segments
    )


def _bind_instruction_bytes(
        instructions: dict[int, _RawInstruction],
        segments: tuple[ExecutableSegment, ...],
        elf_bytes: bytes,
        check_deadline: Callable[[], None] | None = None,
) -> None:
    for segment in segments:
        if segment.file_offset + segment.file_size > len(elf_bytes):
            raise ManifestError("executable PT_LOAD exceeds ELF byte length")
    for instruction_index, instruction in enumerate(instructions.values()):
        if check_deadline is not None and instruction_index % 256 == 0:
            check_deadline()
        matches = [
            segment for segment in segments
            if segment.virtual_address <= instruction.address
            and instruction.end_rip <= segment.file_end_rip
        ]
        if len(matches) != 1:
            raise ManifestError(
                f"objdump span 0x{instruction.address:x} lacks unique RX mapping"
            )
        segment = matches[0]
        offset = (
            segment.file_offset
            + instruction.address
            - segment.virtual_address
        )
        actual = elf_bytes[offset:offset + len(instruction.raw_bytes)]
        if actual != instruction.raw_bytes:
            raise ManifestError(
                f"objdump bytes disagree with ELF at 0x{instruction.address:x}"
            )


def _resolve_names(
        names: Iterable[str],
        symbols: tuple[FunctionEntry, ...],
        label: str,
) -> tuple[FunctionEntry, ...]:
    try:
        normalized = tuple(islice(iter(names), _MAX_FUNCTION_ENTRIES + 1))
    except TypeError as exc:
        raise ManifestError(f"{label} entry names must be iterable") from exc
    if len(normalized) > _MAX_FUNCTION_ENTRIES:
        raise ManifestError(f"{label} entry count exceeds hard capacity")
    if label == "root" and not normalized:
        raise ManifestError("at least one root entry symbol is required")
    if any(not isinstance(name, str) or not name for name in normalized):
        raise ManifestError(f"{label} entry names must be nonempty strings")
    if len(set(normalized)) != len(normalized):
        raise ManifestError(f"duplicate {label} entry symbol")
    by_name_lists: dict[str, list[FunctionEntry]] = {}
    for symbol in symbols:
        for name in symbol.names:
            by_name_lists.setdefault(name, []).append(symbol)
    by_name = {
        name: tuple(by_name_lists.get(name, ()))
        for name in set(normalized)
    }
    missing = sorted(name for name, matches in by_name.items() if not matches)
    if missing:
        raise ManifestError(
            f"missing {label} function symbol(s): {', '.join(missing)}"
        )
    ambiguous = sorted(
        name for name, matches in by_name.items() if len(matches) != 1
    )
    if ambiguous:
        raise ManifestError(
            f"ambiguous {label} function symbol(s): {', '.join(ambiguous)}"
        )
    resolved = {
        by_name[name][0].address: by_name[name][0]
        for name in sorted(normalized)
    }
    return tuple(sorted(resolved.values()))


def resolve_function_spans(
        nm_text: str,
        symbol_names: Iterable[str],
) -> tuple[tuple[int, int], ...]:
    """Resolve exact, nonoverlapping GNU-nm spans for selected symbols.

    Tool adapters use this before ranged disassembly so large static or
    sanitizer-linked executables never require a whole-image linear sweep.
    ``build_manifest`` parses the same nm text again and remains authoritative
    for symbol type, alias, and scope validation.
    """
    bounded = _bounded_text(nm_text, "nm_text")
    entries = _resolve_names(symbol_names, _parse_symbols(bounded), "selected")
    return tuple((entry.address, entry.end_rip) for entry in entries)


def _instruction_at(
        address: int,
        instructions: dict[int, _RawInstruction],
        starts: tuple[int, ...],
) -> _RawInstruction:
    instruction = instructions.get(address)
    if instruction is not None:
        return instruction
    index = bisect_right(starts, address) - 1
    if index >= 0:
        candidate = instructions[starts[index]]
        if candidate.address < address < candidate.end_rip:
            raise ManifestError(
                f"control-flow target 0x{address:x} is mid-instruction"
            )
    raise ManifestError(f"control-flow target 0x{address:x} has a decode gap")


def _instruction_at_or_external(
        address: int,
        instructions: dict[int, _RawInstruction],
        starts: tuple[int, ...],
) -> _RawInstruction | None:
    """Reject known mid-instruction targets; allow unscoped external gaps.

    A ranged tool adapter intentionally supplies only selected function spans,
    so targets in omitted spans remain ``external`` whether or not a broader
    linear sweep could decode them.  A live consumer must reject every executed
    external edge; this pure helper never authorizes one.
    """
    instruction = instructions.get(address)
    if instruction is not None:
        return instruction
    index = bisect_right(starts, address) - 1
    if index >= 0:
        candidate = instructions[starts[index]]
        if candidate.address < address < candidate.end_rip:
            raise ManifestError(
                f"control-flow target 0x{address:x} is mid-instruction"
            )
    return None


def _scope_owner(
        address: int,
        end_rip: int,
        entries: tuple[FunctionEntry, ...],
        starts: tuple[int, ...],
) -> FunctionEntry | None:
    """Find one nonoverlapping selected function in logarithmic time."""
    index = bisect_right(starts, address) - 1
    if index < 0:
        return None
    entry = entries[index]
    if entry.address <= address < end_rip <= entry.end_rip:
        return entry
    return None


def _parse_direct_target(operands: str) -> int | None:
    match = _DIRECT_TARGET_RE.fullmatch(operands.strip())
    return int(match.group(1), 16) if match is not None else None


def _rendered_control(raw: _RawInstruction) -> tuple[str, int | None]:
    """Classify canonical objdump control text without consulting raw bytes."""
    mnemonic = raw.mnemonic
    direct_target = _parse_direct_target(raw.operands)
    if mnemonic in _CALL_MNEMONICS:
        return (
            "call_direct" if direct_target is not None else "call_indirect",
            direct_target,
        )
    if mnemonic in _UNCONDITIONAL_JUMP_MNEMONICS:
        return (
            "jump_direct" if direct_target is not None else "jump_indirect",
            direct_target,
        )
    if (
        _CONDITIONAL_JUMP_RE.fullmatch(mnemonic) is not None
        or mnemonic in _LOOP_MNEMONICS
    ):
        if direct_target is None:
            raise ManifestError(
                f"conditional branch lacks direct target at 0x{raw.address:x}"
            )
        return "conditional", direct_target
    if mnemonic in _RETURN_MNEMONICS:
        return "ret", None
    return "none", None


def _classify_control_evidence(raw: _RawInstruction) -> _ControlEvidence:
    return _ControlEvidence(
        _CONTROL_EVIDENCE_TOKEN,
        raw,
        _raw_control(raw),
        _rendered_control(raw),
    )


def _first_operand(operands: str) -> str:
    return operands.split(",", 1)[0].strip().casefold()


def _signed_displacement(raw: bytes) -> int:
    return int.from_bytes(raw, "little", signed=True)


def _raw_control(
        raw: _RawInstruction,
) -> tuple[str, int | None]:
    """Independently classify bounded x86-64 control opcodes."""
    code = raw.raw_bytes
    if code == b"\xf3\x0f\x1e\xfa":
        return "none", None
    if code[0] in _LEGACY_PREFIXES:
        raise ManifestError(
            f"unsupported legacy-prefixed instruction at 0x{raw.address:x}"
        )
    if (len(code) > 1 and 0x40 <= code[0] <= 0x4F
            and 0x40 <= code[1] <= 0x4F):
        raise ManifestError(
            f"repeated REX prefix at 0x{raw.address:x}"
        )
    if 0x40 <= code[0] <= 0x4F and len(code) > 1:
        body = code[1:]
        if (body[0] in _LEGACY_PREFIXES
                or body[0] in {
                    0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77,
                    0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F,
                    0x9A, 0xC2, 0xC3, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE,
                    0xCF, 0xE0, 0xE1, 0xE2, 0xE3, 0xE8, 0xE9, 0xEA,
                    0xEB, 0xF1, 0xF4,
                }
                or body.startswith((
                    b"\x0f\x05", b"\x0f\x0b", b"\x0f\x34",
                ))
                or (
                    len(body) > 1
                    and body[0] == 0x0F
                    and 0x80 <= body[1] <= 0x8F
                )):
            raise ManifestError(
                f"unsupported REX-prefixed control/trap at 0x{raw.address:x}"
            )
    if (len(code) >= 4 and code[:3] == b"\xf3\x0f\xae"
            and ((code[3] >> 3) & 7) == 5):
        raise ManifestError(
            f"raw CET shadow-stack control at 0x{raw.address:x}"
        )
    if (code.startswith(b"\x0f\x05") or code.startswith(b"\x0f\x34")
            or code[0] in {0xCC, 0xCD, 0xCE, 0xCF, 0xF1, 0xF4}
            or code.startswith(b"\x0f\x0b")):
        raise ManifestError(
            f"raw trap/syscall opcode at 0x{raw.address:x}"
        )
    if code[0] in {0x9A, 0xCA, 0xCB, 0xEA}:
        raise ManifestError(
            f"far control transfer at 0x{raw.address:x} is unsupported"
        )
    if code[0] == 0xE8:
        if len(code) != 5:
            raise ManifestError("malformed raw direct CALL")
        return "call_direct", raw.end_rip + _signed_displacement(code[1:])
    if code[0] == 0xE9:
        if len(code) != 5:
            raise ManifestError("malformed raw near JMP")
        return "jump_direct", raw.end_rip + _signed_displacement(code[1:])
    if code[0] == 0xEB:
        if len(code) != 2:
            raise ManifestError("malformed raw short JMP")
        return "jump_direct", raw.end_rip + _signed_displacement(code[1:])
    if 0x70 <= code[0] <= 0x7F or 0xE0 <= code[0] <= 0xE3:
        if len(code) != 2:
            raise ManifestError("malformed raw short conditional branch")
        return "conditional", raw.end_rip + _signed_displacement(code[1:])
    if len(code) >= 2 and code[0] == 0x0F and 0x80 <= code[1] <= 0x8F:
        if len(code) != 6:
            raise ManifestError("malformed raw near conditional branch")
        return "conditional", raw.end_rip + _signed_displacement(code[2:])
    prefix = 1 if 0x40 <= code[0] <= 0x4F else 0
    if len(code) > prefix + 1 and code[prefix] == 0xFF:
        extension = (code[prefix + 1] >> 3) & 7
        if extension == 2:
            return "call_indirect", None
        if extension == 4:
            return "jump_indirect", None
        if extension in {3, 5}:
            raise ManifestError("far indirect control transfer is unsupported")
    if code[0] == 0xC3 and len(code) == 1:
        return "ret", None
    if code[0] == 0xC2 and len(code) == 3:
        return "ret", None
    return "none", None


def _raw_contains_shadow_stack_control(raw_bytes: bytes) -> bool:
    """Recognize CET shadow-stack control beneath bounded legacy prefixes."""
    position = 0
    prefixes: set[int] = set()
    while position < len(raw_bytes) and raw_bytes[position] in _LEGACY_PREFIXES:
        prefixes.add(raw_bytes[position])
        position += 1
    if position < len(raw_bytes) and 0x40 <= raw_bytes[position] <= 0x4F:
        position += 1
    if position + 2 < len(raw_bytes):
        opcode = raw_bytes[position:position + 2]
        modrm = raw_bytes[position + 2]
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
    if position + 3 < len(raw_bytes):
        opcode = raw_bytes[position:position + 3]
        if opcode == b"\x0f\x38\xf6":
            return True
        if 0x66 in prefixes and opcode == b"\x0f\x38\xf5":
            return True
    return False


def _raw_rsp_arithmetic_delta(raw: _RawInstruction) -> int | None:
    code = raw.raw_bytes
    if len(code) not in {4, 7} or code[0] != 0x48:
        return None
    opcode = code[1]
    extension = (code[2] >> 3) & 7
    if code[2] & 0xC7 != 0xC4 or opcode not in {0x81, 0x83}:
        return None
    if extension not in {0, 5}:
        return None
    immediate = int.from_bytes(
        code[3:], "little", signed=True
    )
    return immediate if extension == 0 else -immediate


def _raw_rsp_lea_delta(raw: _RawInstruction) -> int | None:
    code = raw.raw_bytes
    if (len(code) == 5 and code[:4] == b"\x48\x8d\x64\x24"):
        return int.from_bytes(code[4:], "little", signed=True)
    if (len(code) == 8 and code[:4] == b"\x48\x8d\xa4\x24"):
        return int.from_bytes(code[4:], "little", signed=True)
    return None


def _reject_raw_rsp_destination(raw: _RawInstruction) -> None:
    """Reject common register writes that a forged rendering could conceal."""
    code = raw.raw_bytes
    cursor = 0
    rex = 0
    if 0x40 <= code[0] <= 0x4F:
        rex = code[0]
        cursor = 1
    if cursor >= len(code):
        return
    opcode = code[cursor]
    if 0xB8 <= opcode <= 0xBF:
        register = (opcode & 7) + (8 if rex & 1 else 0)
        if register == 4:
            raise ManifestError("raw MOV writes the stack pointer")
        return
    if 0x91 <= opcode <= 0x97:
        register = (opcode & 7) + (8 if rex & 1 else 0)
        if register == 4:
            raise ManifestError("raw XCHG writes the stack pointer")
        return
    if cursor + 1 >= len(code):
        return
    modrm = code[cursor + 1]
    register = ((modrm >> 3) & 7) + (8 if rex & 4 else 0)
    rm_register = None
    if modrm >> 6 == 3:
        rm_register = (modrm & 7) + (8 if rex & 1 else 0)
    writes_rm = opcode in {
        0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31,
        0x89, 0xC1, 0xD1, 0xD3,
    }
    writes_register = opcode in {
        0x03, 0x0B, 0x13, 0x1B, 0x23, 0x2B, 0x33,
        0x63, 0x69, 0x6B, 0x8B, 0x8D,
    }
    if opcode in {0x86, 0x87} and (register == 4 or rm_register == 4):
        raise ManifestError("raw XCHG writes the stack pointer")
    if writes_rm and rm_register == 4:
        raise ManifestError("raw instruction writes the stack pointer")
    if (opcode in {0x81, 0x83}
            and (modrm >> 3) & 7 != 7
            and rm_register == 4):
        raise ManifestError("raw instruction writes the stack pointer")
    if writes_register and register == 4:
        raise ManifestError("raw instruction writes the stack pointer")
    if opcode == 0xC7 and (modrm >> 3) & 7 == 0 and rm_register == 4:
        raise ManifestError("raw MOV writes the stack pointer")
    if opcode == 0xF7 and (modrm >> 3) & 7 in {2, 3} and rm_register == 4:
        raise ManifestError("raw unary instruction writes the stack pointer")
    if opcode == 0xFF and (modrm >> 3) & 7 in {0, 1} and rm_register == 4:
        raise ManifestError("raw unary instruction writes the stack pointer")
    if opcode != 0x0F or cursor + 2 >= len(code):
        return
    second = code[cursor + 1]
    modrm = code[cursor + 2]
    register = ((modrm >> 3) & 7) + (8 if rex & 4 else 0)
    rm_register = None
    if modrm >> 6 == 3:
        rm_register = (modrm & 7) + (8 if rex & 1 else 0)
    if (second in {0xAF, 0xBC, 0xBD, 0xB6, 0xB7, 0xBE, 0xBF}
            or 0x40 <= second <= 0x4F):
        if register == 4:
            raise ManifestError("raw instruction writes the stack pointer")
    if second in {0xAB, 0xB3, 0xBB, 0xC1}:
        if rm_register == 4 or (second == 0xC1 and register == 4):
            raise ManifestError("raw instruction writes the stack pointer")
    if 0x90 <= second <= 0x9F and rex and rm_register == 4:
        raise ManifestError("raw SETcc writes the stack pointer")


def _raw_stack_delta(
        raw: _RawInstruction,
        raw_control_kind: str,
) -> int | None:
    """Corroborate every supported implicit or explicit RSP change."""
    code = raw.raw_bytes
    if code[0] == 0x66:
        cursor = 1
        if cursor < len(code) and 0x40 <= code[cursor] <= 0x4F:
            cursor += 1
        if cursor < len(code) and (
                0x50 <= code[cursor] <= 0x5F
                or code[cursor] in {
                    0x68, 0x6A, 0x8F, 0x9C, 0x9D, 0xC2, 0xC3, 0xE8, 0xFF,
                }):
            raise ManifestError(
                f"operand-size-prefixed stack/control instruction at "
                f"0x{raw.address:x}"
            )
    if raw_control_kind in {"call_direct", "call_indirect"}:
        return -8
    if raw_control_kind == "ret":
        if code[0] == 0xC3:
            return 8
        return 8 + int.from_bytes(code[1:3], "little")

    cursor = 0
    rex = None
    if 0x40 <= code[0] <= 0x4F:
        rex = code[0]
        cursor = 1
    if cursor >= len(code):
        return None
    opcode = code[cursor]
    if 0x50 <= opcode <= 0x57:
        return -8
    if 0x58 <= opcode <= 0x5F:
        register = (opcode & 7) + (8 if rex is not None and rex & 1 else 0)
        if register == 4:
            raise ManifestError("raw POP into stack pointer is unsupported")
        return 8
    if opcode in {0x68, 0x6A, 0x9C}:
        return -8
    if opcode == 0x9D:
        return 8
    if opcode == 0xFF and cursor + 1 < len(code):
        extension = (code[cursor + 1] >> 3) & 7
        if extension == 6:
            return -8
    if opcode == 0x8F and cursor + 1 < len(code):
        modrm = code[cursor + 1]
        if (modrm >> 3) & 7 == 0:
            if (modrm >> 6 == 3
                    and (modrm & 7) + (
                        8 if rex is not None and rex & 1 else 0
                    ) == 4):
                raise ManifestError("raw POP into stack pointer is unsupported")
            return 8
    arithmetic = _raw_rsp_arithmetic_delta(raw)
    if arithmetic is not None:
        return arithmetic
    lea = _raw_rsp_lea_delta(raw)
    if lea is not None:
        return lea
    if opcode in {0xC8, 0xC9}:
        raise ManifestError("raw dynamic stack instruction is unsupported")
    _reject_raw_rsp_destination(raw)
    return None


def _corroborate_control(
    raw: _RawInstruction,
    decoded: DecodedInstruction,
    *,
    exact_span_extensions: bool = False,
    rendered_stack_delta: int | None = None,
    control_evidence: _ControlEvidence | None = None,
) -> None:
    if control_evidence is not None and (
        type(control_evidence) is not _ControlEvidence
        or control_evidence.source is not raw
    ):
        raise ManifestError("control evidence source disagrees")
    rendered_kind, rendered_target = (
        _rendered_control(raw)
        if control_evidence is None
        else control_evidence.rendered_control
    )
    if rendered_kind != decoded.terminator:
        raise ManifestError(
            f"objdump rendered control class disagrees at 0x{raw.address:x}"
        )
    if rendered_target != decoded.direct_target_rip:
        raise ManifestError(
            f"objdump rendered direct target disagrees at 0x{raw.address:x}"
        )
    if rendered_stack_delta is None:
        rendered_stack_delta = _stack_delta(
            raw,
            rendered_kind,
            exact_span_extensions=exact_span_extensions,
        )
    if rendered_stack_delta != decoded.stack_delta:
        raise ManifestError(
            f"objdump rendered stack effect disagrees at 0x{raw.address:x}"
        )
    raw_kind, raw_target = (
        _raw_control(raw)
        if control_evidence is None
        else control_evidence.raw_control
    )
    if raw_kind != decoded.terminator:
        raise ManifestError(
            f"objdump control class disagrees with bytes at 0x{raw.address:x}"
        )
    if raw_target != decoded.direct_target_rip:
        raise ManifestError(
            f"objdump direct target disagrees with bytes at 0x{raw.address:x}"
        )
    if raw.raw_bytes[0] == 0xC2:
        encoded_adjustment = int.from_bytes(raw.raw_bytes[1:3], "little")
        if decoded.stack_delta != 8 + encoded_adjustment:
            raise ManifestError("RET immediate disagrees with raw bytes")
    raw_stack_delta = _raw_stack_delta(raw, raw_kind)
    if raw_stack_delta != decoded.stack_delta and (
            raw_stack_delta is not None or decoded.stack_delta != 0):
        raise ManifestError(
            f"objdump stack effect disagrees with bytes at 0x{raw.address:x}"
        )


def _stack_delta(
    raw: _RawInstruction,
    terminator: str,
    *,
    exact_span_extensions: bool = False,
) -> int:
    mnemonic = raw.mnemonic
    operands = raw.operands.casefold()
    first = _first_operand(operands)
    if mnemonic == "cpuid":
        if not exact_span_extensions:
            raise ManifestError(
                f"unsupported instruction at 0x{raw.address:x}: {mnemonic}"
            )
        if raw.raw_bytes != b"\x0f\xa2" or operands:
            raise ManifestError(
                f"objdump CPUID disagrees with bytes at 0x{raw.address:x}"
            )
        return 0
    if mnemonic == "xgetbv":
        if not exact_span_extensions:
            raise ManifestError(
                f"unsupported instruction at 0x{raw.address:x}: {mnemonic}"
            )
        if raw.raw_bytes != b"\x0f\x01\xd0" or operands:
            raise ManifestError(
                f"objdump XGETBV disagrees with bytes at 0x{raw.address:x}"
            )
        return 0
    if mnemonic in _SHADOW_STACK_CONTROL:
        raise ManifestError(
            f"shadow-stack control instruction at 0x{raw.address:x}: {mnemonic}"
        )
    if mnemonic in _ARCHITECTURAL_TRAPS:
        raise ManifestError(
            f"unsupported trap/syscall at 0x{raw.address:x}: {mnemonic}"
        )
    if mnemonic in _CALL_MNEMONICS:
        return -8
    if mnemonic in _RETURN_MNEMONICS:
        if not operands:
            return 8
        try:
            immediate = int(operands, 0)
        except ValueError as exc:
            raise ManifestError("unsupported RET operand") from exc
        if immediate < 0:
            raise ManifestError("negative RET stack adjustment")
        return 8 + immediate
    if mnemonic in _PUSH_MNEMONICS:
        return -8
    if mnemonic in _POP_MNEMONICS:
        if first in {"rsp", "esp", "sp", "spl"}:
            raise ManifestError("POP into stack pointer is unsupported")
        return 8
    if mnemonic in {"leave", "leaveq", "enter"}:
        raise ManifestError(
            f"dynamic stack instruction at 0x{raw.address:x}: {mnemonic}"
        )
    known = (
        mnemonic in _NO_STACK_EFFECT
        or exact_span_extensions and mnemonic in _EXACT_SPAN_NO_STACK_EFFECT
        or _SET_RE.fullmatch(mnemonic) is not None
        or _CMOV_RE.fullmatch(mnemonic) is not None
        or _CONDITIONAL_JUMP_RE.fullmatch(mnemonic) is not None
        or mnemonic in _UNCONDITIONAL_JUMP_MNEMONICS | _LOOP_MNEMONICS
    )
    if not known:
        raise ManifestError(
            f"unsupported instruction at 0x{raw.address:x}: {mnemonic}"
        )
    stack_register = first in {"rsp", "esp", "sp", "spl"}
    if not stack_register or mnemonic in _FIRST_OPERAND_READ_ONLY:
        return 0
    if mnemonic == "and":
        try:
            transform = decode_raw_rsp_and(
                raw.raw_bytes,
                mnemonic=mnemonic,
                operands=raw.operands,
            )
        except RspTransformError as exc:
            raise ManifestError(
                f"stack-pointer alignment disagrees at 0x{raw.address:x}"
            ) from exc
        if transform.fixed_delta is None:
            raise ManifestError(
                f"non-fixed stack-pointer transform at 0x{raw.address:x}: "
                f"{mnemonic}"
            )
    dynamic_kind = classify_dynamic_rsp_write(mnemonic, raw.operands)
    if dynamic_kind is not None:
        raise ManifestError(
            f"dynamic stack-pointer write ({dynamic_kind}) at "
            f"0x{raw.address:x}: {mnemonic}"
        )
    if mnemonic in {"add", "sub"}:
        if first != "rsp":
            raise ManifestError("non-64-bit stack-pointer arithmetic")
        parts = [part.strip() for part in operands.split(",")]
        if len(parts) != 2:
            raise ManifestError("malformed stack-pointer arithmetic")
        try:
            immediate = int(parts[1], 0)
        except ValueError as exc:
            raise ManifestError("dynamic stack-pointer arithmetic") from exc
        if not -(1 << 63) <= immediate < (1 << 64):
            raise ManifestError("stack-pointer immediate is outside 64 bits")
        if immediate >= 1 << 63:
            immediate -= 1 << 64
        rendered_delta = immediate if mnemonic == "add" else -immediate
        raw_delta = _raw_rsp_arithmetic_delta(raw)
        if raw_delta is None or raw_delta != rendered_delta:
            raise ManifestError("stack-pointer immediate disagrees with bytes")
        return raw_delta
    if mnemonic == "lea":
        if first != "rsp":
            raise ManifestError("non-64-bit stack-pointer LEA")
        match = re.fullmatch(
            r"rsp\s*,\s*\[\s*rsp\s*([+-])\s*(0x[0-9a-f]+|[0-9]+)\s*\]",
            operands,
        )
        if match is None:
            raise ManifestError("unsupported stack-pointer LEA")
        amount = int(match.group(2), 0)
        rendered_delta = amount if match.group(1) == "+" else -amount
        raw_delta = _raw_rsp_lea_delta(raw)
        if raw_delta is None or raw_delta != rendered_delta:
            raise ManifestError("stack-pointer LEA disagrees with bytes")
        return raw_delta
    raise ManifestError(
        f"unsupported stack-pointer write at 0x{raw.address:x}: {mnemonic}"
    )


def _decode(
    raw: _RawInstruction,
    *,
    exact_span_extensions: bool = False,
    control_evidence: _ControlEvidence | None = None,
) -> DecodedInstruction:
    mnemonic = raw.mnemonic
    if control_evidence is not None and (
        type(control_evidence) is not _ControlEvidence
        or control_evidence.source is not raw
    ):
        raise ManifestError("control evidence source disagrees")
    rendered_control = (
        _rendered_control(raw)
        if control_evidence is None
        else control_evidence.rendered_control
    )
    terminator, direct_target = rendered_control
    rendered_stack_delta = _stack_delta(
        raw,
        terminator,
        exact_span_extensions=exact_span_extensions,
    )
    decoded = DecodedInstruction(
        address=raw.address,
        raw_bytes=raw.raw_bytes,
        mnemonic=mnemonic,
        operands=raw.operands,
        stack_delta=rendered_stack_delta,
        terminator=terminator,
        fallthrough_rip=(
            raw.end_rip
            if terminator in {"call_direct", "call_indirect", "conditional"}
            else None
        ),
        direct_target_rip=direct_target,
        target_scope=(
            "candidate"
            if terminator in {"call_direct", "jump_direct", "conditional"}
            else (
                "explicit_indirect"
                if terminator in {"call_indirect", "jump_indirect"}
                else "none"
            )
        ),
        byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
    )
    _corroborate_control(
        raw,
        decoded,
        exact_span_extensions=exact_span_extensions,
        rendered_stack_delta=rendered_stack_delta,
        control_evidence=control_evidence,
    )
    return decoded


def build_manifest(
        readelf_text: str,
        objdump_text: str,
        nm_text: str,
        *,
        elf_bytes: bytes,
        image_sha256: str,
        tool_versions: ToolVersions,
        objdump_profile: str,
        root_symbols: Iterable[str],
        direct_entry_symbols: Iterable[str] = (),
        indirect_entry_symbols: Iterable[str] = (),
) -> DisassemblyManifest:
    """Build a bounded recursive map from controlled GNU binutils text.

    Direct edges recurse only inside caller-selected function ranges. External
    direct targets remain represented but never become canonical candidate
    instructions. Indirect edges require an explicitly selected exact function
    entry; a live adapter must validate the observed RIP with
    :meth:`DisassemblyManifest.allows_indirect_target`.

    The caller is responsible for invoking the pinned GNU tools against the
    same held final ELF represented by ``elf_bytes``. This function binds and
    cross-checks their results but does not establish pathname or subprocess
    provenance by itself.
    """
    readelf_text = _bounded_text(readelf_text, "readelf_text")
    objdump_text = _bounded_text(objdump_text, "objdump_text")
    nm_text = _bounded_text(nm_text, "nm_text")
    if not _IMAGE_RE.fullmatch(image_sha256):
        raise ManifestError("image_sha256 must be sha256:<64 lowercase hex>")
    if not isinstance(tool_versions, ToolVersions):
        raise ManifestError("tool_versions must be ToolVersions")
    if objdump_profile != OBJDUMP_PROFILE:
        raise ManifestError("objdump profile must be exact Intel/raw bounded profile")
    elf_segments = _parse_elf_executable_segments(elf_bytes, readelf_text)
    segments = _parse_segments(readelf_text)
    if segments != elf_segments:
        raise ManifestError(
            "GNU readelf executable PT_LOAD rows disagree with ELF headers"
        )
    parsed_symbols = _parse_symbols(nm_text)
    raw_instructions = _parse_instructions(objdump_text)
    instruction_starts = tuple(sorted(raw_instructions))
    _bind_instruction_bytes(raw_instructions, segments, elf_bytes)
    roots = _resolve_names(root_symbols, parsed_symbols, "root")
    direct_entries = _resolve_names(
        direct_entry_symbols, parsed_symbols, "direct"
    )
    indirect_entries = _resolve_names(
        indirect_entry_symbols, parsed_symbols, "indirect"
    )
    selected_by_address = {
        entry.address: entry
        for entry in roots + direct_entries + indirect_entries
    }
    selected = set(selected_by_address)
    scope_entries = tuple(sorted(selected_by_address.values()))
    scope_starts = tuple(entry.address for entry in scope_entries)

    for symbol in scope_entries:
        if not _inside_file_backed_segment(
                symbol.address, symbol.end_rip, segments):
            raise ManifestError(
                f"selected function {symbol.name} is outside executable PT_LOAD"
            )
        _instruction_at(symbol.address, raw_instructions, instruction_starts)

    pending = list(sorted(selected, reverse=True))
    scheduled = set(pending)
    reachable = {}
    allowed_indirect = tuple(sorted(entry.address for entry in indirect_entries))
    root_addresses = {entry.address for entry in roots}
    direct_addresses = {entry.address for entry in direct_entries}
    indirect_addresses = {entry.address for entry in indirect_entries}
    while pending:
        if len(reachable) >= _MAX_DECODED_INSTRUCTIONS:
            raise ManifestError("recursive instruction count exceeds hard capacity")
        address = pending.pop()
        if address in reachable:
            continue
        raw = _instruction_at(address, raw_instructions, instruction_starts)
        if not _inside_file_backed_segment(raw.address, raw.end_rip, segments):
            raise ManifestError(
                f"instruction 0x{raw.address:x} is outside executable PT_LOAD"
            )
        owner = _scope_owner(
            raw.address,
            raw.end_rip,
            scope_entries,
            scope_starts,
        )
        if owner is None:
            raise ManifestError(
                f"instruction 0x{raw.address:x} lacks unique selected provenance"
            )
        decoded = _decode(raw)

        successors = []
        if decoded.terminator == "none":
            if not owner.address <= decoded.end_rip < owner.end_rip:
                raise ManifestError(
                    f"selected function {owner.name} falls through without terminator"
                )
            successors.append(decoded.end_rip)
        elif decoded.terminator == "call_direct":
            target_owner = _scope_owner(
                decoded.direct_target_rip,
                decoded.direct_target_rip + 1,
                scope_entries,
                scope_starts,
            )
            if target_owner is not None:
                _instruction_at(
                    decoded.direct_target_rip,
                    raw_instructions,
                    instruction_starts,
                )
                if decoded.direct_target_rip != target_owner.address:
                    raise ManifestError(
                        "direct call target is not selected function entry"
                    )
                decoded = replace(decoded, target_scope="candidate")
                successors.append(decoded.direct_target_rip)
            else:
                _instruction_at_or_external(
                    decoded.direct_target_rip,
                    raw_instructions,
                    instruction_starts,
                )
                decoded = replace(decoded, target_scope="external")
            if not owner.address <= decoded.fallthrough_rip < owner.end_rip:
                raise ManifestError("direct call fallthrough leaves selected function")
            successors.append(decoded.fallthrough_rip)
        elif decoded.terminator == "call_indirect":
            if not allowed_indirect:
                raise ManifestError(
                    f"indirect call at 0x{decoded.address:x} has no explicit entries"
                )
            if not owner.address <= decoded.fallthrough_rip < owner.end_rip:
                raise ManifestError(
                    "indirect call fallthrough leaves selected function"
                )
            # Explicit indirect entries are all selected and scheduled before
            # traversal. Re-adding the full allowlist at every indirect site is
            # quadratic in legal max-cap manifests.
            successors.append(decoded.fallthrough_rip)
        elif decoded.terminator == "jump_direct":
            target_owner = _scope_owner(
                decoded.direct_target_rip,
                decoded.direct_target_rip + 1,
                scope_entries,
                scope_starts,
            )
            if target_owner is not None:
                if (target_owner.address != owner.address
                        and decoded.direct_target_rip != target_owner.address):
                    raise ManifestError(
                        "cross-function jump target is not an entry"
                    )
                decoded = replace(decoded, target_scope="candidate")
                successors.append(decoded.direct_target_rip)
            else:
                _instruction_at_or_external(
                    decoded.direct_target_rip,
                    raw_instructions,
                    instruction_starts,
                )
                decoded = replace(decoded, target_scope="external")
        elif decoded.terminator == "jump_indirect":
            if not allowed_indirect:
                raise ManifestError(
                    f"indirect jump at 0x{decoded.address:x} has no explicit entries"
                )
            # All explicit indirect entries are already in ``scheduled``.
            pass
        elif decoded.terminator == "conditional":
            target_owner = _scope_owner(
                decoded.direct_target_rip,
                decoded.direct_target_rip + 1,
                scope_entries,
                scope_starts,
            )
            if target_owner is not None:
                if (target_owner.address != owner.address
                        and decoded.direct_target_rip != target_owner.address):
                    raise ManifestError(
                        "cross-function branch target is not an entry"
                    )
                decoded = replace(decoded, target_scope="candidate")
                successors.append(decoded.direct_target_rip)
            else:
                _instruction_at_or_external(
                    decoded.direct_target_rip,
                    raw_instructions,
                    instruction_starts,
                )
                decoded = replace(decoded, target_scope="external")
            if not owner.address <= decoded.fallthrough_rip < owner.end_rip:
                raise ManifestError("conditional fallthrough leaves selected function")
            successors.append(decoded.fallthrough_rip)
        reachable[address] = decoded
        for successor in sorted(set(successors), reverse=True):
            if successor is None:
                raise ManifestError("decoded control-flow successor is missing")
            if successor not in scheduled:
                scheduled.add(successor)
                pending.append(successor)

    reachable_spans = sorted(reachable.values())
    for left, right in zip(reachable_spans, reachable_spans[1:]):
        if right.address < left.end_rip:
            raise ManifestError("reachable instruction spans overlap")

    manifest_symbols = []
    for symbol in scope_entries:
        manifest_symbols.append(FunctionEntry(
            symbol.address,
            symbol.size,
            symbol.name,
            symbol.symbol_type,
            aliases=symbol.aliases,
            alias_symbol_types=symbol.alias_symbol_types,
            selected_root=symbol.address in root_addresses,
            direct_scope=symbol.address in direct_addresses,
            indirect_allowed=symbol.address in indirect_addresses,
        ))

    return DisassemblyManifest(
        image_sha256=image_sha256,
        tool_versions=tool_versions,
        elf_sha256=hashlib.sha256(elf_bytes).hexdigest(),
        executable_segments=segments,
        function_entries=tuple(sorted(manifest_symbols)),
        root_entry_rips=tuple(sorted(entry.address for entry in roots)),
        indirect_entry_rips=allowed_indirect,
        instructions=tuple(reachable_spans),
        objdump_profile=objdump_profile,
    )


@dataclass(frozen=True, order=True, slots=True)
class ExactSpan:
    """One caller-selected, object-relative half-open decoder span."""

    start_virtual_address: int
    end_virtual_address: int

    def __post_init__(self) -> None:
        if (
            type(self.start_virtual_address) is not int
            or type(self.end_virtual_address) is not int
            or not 0 < self.start_virtual_address < self.end_virtual_address
            or self.end_virtual_address > 1 << 64
        ):
            raise ValueError("exact decoder span must be a positive uint64 interval")

    @property
    def size(self) -> int:
        return self.end_virtual_address - self.start_virtual_address


@dataclass(frozen=True, order=True, slots=True)
class ExactDecodedInstruction:
    """One exact-span instruction, including returning SYSCALL and terminal HLT."""

    address: int
    raw_bytes: bytes
    mnemonic: str
    operands: str
    stack_delta: int
    terminator: str
    fallthrough_rip: int | None
    direct_target_rip: int | None
    target_scope: str
    byte_digest: str
    rsp_transform: (
        ExactRspTransform
        | ExactRegisterRspTransform
        | ExactDynamicRspTransform
        | None
    ) = None
    ssp_transform: ExactSspTransform | None = None

    def __post_init__(self) -> None:
        _positive_int(self.address, "exact instruction address")
        if type(self.raw_bytes) is not bytes or not 1 <= len(self.raw_bytes) <= 15:
            raise ValueError("exact instruction bytes must contain 1..15 bytes")
        for value, label, maximum, allow_empty in (
            (
                self.mnemonic,
                "exact instruction mnemonic",
                _MAX_EXACT_MNEMONIC_BYTES,
                False,
            ),
            (
                self.operands,
                "exact instruction operands",
                _MAX_EXACT_OPERAND_BYTES,
                True,
            ),
        ):
            if type(value) is not str or (not allow_empty and not value):
                raise ValueError(f"{label} must be bounded printable ASCII")
            # Accepted text is ASCII, so its character and encoded byte lengths
            # are identical.  Reject an oversized hostile value before scanning
            # or allocating an encoded copy of it.
            if len(value) > maximum:
                raise ValueError(f"{label} exceeds hard byte capacity")
            if any(not 0x20 <= ord(character) <= 0x7E for character in value):
                raise ValueError(f"{label} must be bounded printable ASCII")
        if (
            type(self.stack_delta) is not int
            or not _INT64_MIN <= self.stack_delta <= _INT64_MAX
        ):
            raise ValueError("exact instruction stack delta must fit int64")
        if (
            self.rsp_transform is not None
            and type(self.rsp_transform) not in {
                ExactRspTransform,
                ExactRegisterRspTransform,
                ExactDynamicRspTransform,
            }
        ):
            raise ValueError("exact instruction RSP transform has wrong exact type")
        if (
            self.ssp_transform is not None
            and type(self.ssp_transform) is not ExactSspTransform
        ):
            raise ValueError("exact instruction SSP transform has wrong exact type")
        try:
            expected_rsp_transform = decode_raw_rsp_effect(
                self.raw_bytes,
                mnemonic=self.mnemonic,
                operands=self.operands,
            )
            expected_ssp_transform = decode_raw_ssp_effect(
                self.raw_bytes,
                mnemonic=self.mnemonic,
                operands=self.operands,
            )
        except RspTransformError as exc:
            raise ValueError("exact instruction effect disagrees with raw bytes") from exc
        if self.rsp_transform != expected_rsp_transform:
            raise ValueError("exact instruction RSP transform disagrees with raw bytes")
        if self.ssp_transform != expected_ssp_transform:
            raise ValueError("exact instruction SSP transform disagrees with raw bytes")
        if (
            self.rsp_transform is not None or self.ssp_transform is not None
        ) and self.stack_delta != 0:
            raise ValueError("dynamic instruction effect cannot forge a fixed stack delta")
        continuing = {
            "none",
            "call_direct",
            "call_indirect",
            "conditional",
            "syscall",
        }
        if self.terminator not in continuing | {
            "jump_direct",
            "jump_indirect",
            "ret",
            "trap",
        }:
            raise ValueError("exact instruction terminator is unsupported")
        if self.terminator in continuing:
            if self.fallthrough_rip != self.end_rip:
                raise ValueError("exact continuing instruction needs exact fallthrough")
        elif self.fallthrough_rip is not None:
            raise ValueError("exact terminating instruction cannot fall through")
        if self.terminator in {"call_direct", "jump_direct", "conditional"}:
            _positive_int(self.direct_target_rip, "exact direct target")
            if self.target_scope not in {"candidate", "external"}:
                raise ValueError("exact direct edge needs candidate/external scope")
        elif self.direct_target_rip is not None:
            raise ValueError("exact non-direct instruction has a direct target")
        if (
            self.terminator in {"call_indirect", "jump_indirect"}
            and self.target_scope != "explicit_indirect"
        ):
            raise ValueError("exact indirect edge needs explicit target scope")
        if (
            self.terminator
            not in {
                "call_direct",
                "jump_direct",
                "conditional",
                "call_indirect",
                "jump_indirect",
            }
            and self.target_scope != "none"
        ):
            raise ValueError("exact non-edge instruction cannot define target scope")
        if (
            type(self.byte_digest) is not str
            or _SHA256_RE.fullmatch(self.byte_digest) is None
            or hashlib.sha256(self.raw_bytes).hexdigest() != self.byte_digest
        ):
            raise ValueError("exact instruction digest does not bind raw bytes")
        if (
            self.terminator == "syscall"
            or self.mnemonic == "syscall"
            or self.raw_bytes == b"\x0f\x05"
        ) and (
            self.terminator != "syscall"
            or self.raw_bytes != b"\x0f\x05"
            or self.mnemonic != "syscall"
            or self.operands
            or self.stack_delta != 0
        ):
            raise ValueError("exact SYSCALL rendering disagrees with raw bytes")
        if (
            self.terminator == "trap"
            or self.mnemonic == "hlt"
            or self.raw_bytes == _EXACT_TERMINAL_HLT_BYTES
        ) and (
            self.terminator != "trap"
            or self.raw_bytes != _EXACT_TERMINAL_HLT_BYTES
            or self.mnemonic != "hlt"
            or self.operands
            or self.stack_delta != 0
        ):
            raise ValueError("exact terminal trap disagrees with raw bytes")

    @property
    def end_rip(self) -> int:
        return self.address + len(self.raw_bytes)


@dataclass(frozen=True, order=True, slots=True)
class ExactDecodedSpan:
    """A gap-free exact-span decode bound to the selected ELF bytes."""

    span: ExactSpan
    instructions: tuple[ExactDecodedInstruction, ...]
    raw_sha256: str

    def _validate(self, check_deadline: Callable[[], None] | None = None) -> int:
        if type(self.span) is not ExactSpan:
            raise ValueError("decoded span needs one exact span")
        if (
            type(self.instructions) is not tuple
            or not self.instructions
            or any(
                type(item) is not ExactDecodedInstruction
                for item in self.instructions
            )
            or self.instructions != tuple(sorted(self.instructions))
        ):
            raise ValueError("decoded span instructions must be canonical and nonempty")
        cursor = self.span.start_virtual_address
        raw = bytearray()
        text_bytes = 0
        for index, instruction in enumerate(self.instructions):
            if check_deadline is not None and index % 256 == 0:
                check_deadline()
            instruction.__post_init__()
            text_bytes += len(instruction.mnemonic.encode("ascii"))
            text_bytes += len(instruction.operands.encode("ascii"))
            if instruction.address != cursor:
                raise ValueError("decoded span has an instruction gap or overlap")
            raw.extend(instruction.raw_bytes)
            cursor = instruction.end_rip
        if cursor != self.span.end_virtual_address:
            raise ValueError("decoded instructions do not exactly tile the span")
        if (
            type(self.raw_sha256) is not str
            or _SHA256_RE.fullmatch(self.raw_sha256) is None
            or hashlib.sha256(raw).hexdigest() != self.raw_sha256
        ):
            raise ValueError("decoded span digest does not bind its raw bytes")
        return text_bytes

    def __post_init__(self) -> None:
        self._validate()


@dataclass(frozen=True, slots=True)
class ExactSpanManifest:
    """Additive ET_EXEC/ET_DYN exact-span decoder evidence.

    This is intentionally separate from :class:`DisassemblyManifest`.  It
    neither changes that manifest's schema nor turns a bounded selected-span
    decode into whole-object or live-history authority.
    """

    image_sha256: str
    tool_versions: ToolVersions
    elf_sha256: str
    elf_type: str
    executable_segments: tuple[ExecutableSegment, ...]
    decoded_spans: tuple[ExactDecodedSpan, ...]
    objdump_profile: str = OBJDUMP_PROFILE
    schema_version: int = EXACT_SPAN_SCHEMA_VERSION
    backend: str = EXACT_SPAN_BACKEND
    selected_spans_complete: bool = True
    whole_object_complete: bool = False
    non_authoritative: bool = True
    _validation_deadline_monotonic: InitVar[float | None] = None

    def __post_init__(self, _validation_deadline_monotonic: float | None = None) -> None:
        if _validation_deadline_monotonic is not None and (
            isinstance(_validation_deadline_monotonic, bool)
            or not isinstance(_validation_deadline_monotonic, (int, float))
            or not math.isfinite(float(_validation_deadline_monotonic))
        ):
            raise ValueError("exact-span validation deadline must be finite")

        def check_deadline() -> None:
            if (
                _validation_deadline_monotonic is not None
                and time.monotonic() >= float(_validation_deadline_monotonic)
            ):
                raise ManifestError("exact decoder deadline expired during validation")

        check_deadline()
        if type(self.image_sha256) is not str or _IMAGE_RE.fullmatch(
            self.image_sha256
        ) is None:
            raise ValueError("exact-span image_sha256 must be immutable")
        if type(self.tool_versions) is not ToolVersions:
            raise ValueError("exact-span tool versions have the wrong type")
        if type(self.elf_sha256) is not str or _SHA256_RE.fullmatch(
            self.elf_sha256
        ) is None:
            raise ValueError("exact-span ELF digest must be lowercase SHA-256")
        if self.elf_type not in {"ET_EXEC", "ET_DYN"}:
            raise ValueError("exact-span ELF type is unsupported")
        if (
            type(self.executable_segments) is not tuple
            or not self.executable_segments
            or len(self.executable_segments) > _MAX_EXECUTABLE_SEGMENTS
            or any(type(item) is not ExecutableSegment for item in self.executable_segments)
            or self.executable_segments != tuple(sorted(self.executable_segments))
        ):
            raise ValueError("exact-span executable segments are not canonical")
        if (
            type(self.decoded_spans) is not tuple
            or not self.decoded_spans
            or len(self.decoded_spans) > _MAX_EXACT_SPANS
            or any(type(item) is not ExactDecodedSpan for item in self.decoded_spans)
            or self.decoded_spans != tuple(sorted(self.decoded_spans))
        ):
            raise ValueError("exact decoded spans are not canonical and bounded")
        for segment in self.executable_segments:
            segment.__post_init__()
        aggregate_text_bytes = 0
        for index, decoded_span in enumerate(self.decoded_spans):
            if index % 64 == 0:
                check_deadline()
            aggregate_text_bytes += decoded_span._validate(check_deadline)
            if aggregate_text_bytes > _MAX_EXACT_DECODE_TEXT_BYTES:
                raise ManifestError(
                    "exact decoded instruction text exceeds hard byte capacity"
                )
        for left, right in zip(self.decoded_spans, self.decoded_spans[1:]):
            if right.span.start_virtual_address < left.span.end_virtual_address:
                raise ValueError("exact decoded spans overlap")
        if (
            self.objdump_profile != OBJDUMP_PROFILE
            or type(self.schema_version) is not int
            or self.schema_version != EXACT_SPAN_SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != EXACT_SPAN_BACKEND
            or self.selected_spans_complete is not True
            or self.whole_object_complete is not False
            or self.non_authoritative is not True
        ):
            raise ValueError("exact-span schema or authority flags are stale")
        check_deadline()

    @property
    def spans(self) -> tuple[ExactSpan, ...]:
        return tuple(item.span for item in self.decoded_spans)

    @property
    def instructions(self) -> tuple[ExactDecodedInstruction, ...]:
        return tuple(
            instruction
            for span in self.decoded_spans
            for instruction in span.instructions
        )

    def instruction_at(
        self, virtual_address: int
    ) -> ExactDecodedInstruction | None:
        if type(virtual_address) is not int:
            return None
        for instruction in self.instructions:
            if instruction.address == virtual_address:
                return instruction
        return None

    def canonical_bytes(self, deadline_monotonic: float | None = None) -> bytes:
        """Return standalone canonical bytes without touching v1 serialization."""
        # Re-run exact-type and tiling checks after possible hostile mutation.
        self.__post_init__(deadline_monotonic)
        decoded_rows: list[dict[str, object]] = []
        for span_index, item in enumerate(self.decoded_spans):
            if (
                deadline_monotonic is not None
                and span_index % 64 == 0
                and time.monotonic() >= float(deadline_monotonic)
            ):
                raise ManifestError(
                    "exact decoder deadline expired during serialization"
                )
            instruction_rows: list[dict[str, object]] = []
            for instruction_index, instruction in enumerate(item.instructions):
                if (
                    deadline_monotonic is not None
                    and instruction_index % 256 == 0
                    and time.monotonic() >= float(deadline_monotonic)
                ):
                    raise ManifestError(
                        "exact decoder deadline expired during serialization"
                    )
                instruction_row: dict[str, object] = {
                    "address": instruction.address,
                    "byte_digest": instruction.byte_digest,
                    "direct_target_rip": instruction.direct_target_rip,
                    "fallthrough_rip": instruction.fallthrough_rip,
                    "mnemonic": instruction.mnemonic,
                    "operands": instruction.operands,
                    "raw_bytes": instruction.raw_bytes.hex(),
                    "stack_delta": instruction.stack_delta,
                    "target_scope": instruction.target_scope,
                    "terminator": instruction.terminator,
                }
                if instruction.rsp_transform is not None:
                    instruction_row["rsp_transform"] = (
                        instruction.rsp_transform.canonical_payload()
                    )
                if instruction.ssp_transform is not None:
                    instruction_row["ssp_transform"] = (
                        instruction.ssp_transform.canonical_payload()
                    )
                instruction_rows.append(instruction_row)
            decoded_rows.append({
                "end_virtual_address": item.span.end_virtual_address,
                "instructions": instruction_rows,
                "raw_sha256": item.raw_sha256,
                "start_virtual_address": item.span.start_virtual_address,
            })
        payload = {
            "backend": self.backend,
            "decoded_spans": decoded_rows,
            "elf_sha256": self.elf_sha256,
            "elf_type": self.elf_type,
            "executable_segments": [
                {
                    "alignment": segment.alignment,
                    "file_offset": segment.file_offset,
                    "file_size": segment.file_size,
                    "flags": segment.flags,
                    "memory_size": segment.memory_size,
                    "virtual_address": segment.virtual_address,
                }
                for segment in self.executable_segments
            ],
            "image_sha256": self.image_sha256,
            "non_authoritative": self.non_authoritative,
            "objdump_profile": self.objdump_profile,
            "schema_version": self.schema_version,
            "selected_spans_complete": self.selected_spans_complete,
            "tool_versions": {
                "nm": self.tool_versions.nm,
                "objdump": self.tool_versions.objdump,
                "readelf": self.tool_versions.readelf,
            },
            "whole_object_complete": self.whole_object_complete,
        }
        if deadline_monotonic is None:
            encoded = json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("ascii")
        else:
            chunks: list[bytes] = []
            encoded_size = 0
            encoder = json.JSONEncoder(
                sort_keys=True, separators=(",", ":"), ensure_ascii=True
            )
            for chunk_index, chunk in enumerate(encoder.iterencode(payload)):
                if chunk_index % 256 == 0 and time.monotonic() >= float(
                    deadline_monotonic
                ):
                    raise ManifestError(
                        "exact decoder deadline expired during serialization"
                    )
                encoded_chunk = chunk.encode("ascii")
                encoded_size += len(encoded_chunk)
                if encoded_size > _MAX_MANIFEST_BYTES:
                    raise ManifestError(
                        "exact-span manifest exceeds hard byte capacity"
                    )
                chunks.append(encoded_chunk)
            encoded = b"".join(chunks)
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise ManifestError("exact-span manifest exceeds hard byte capacity")
        return encoded

    def digest(self, deadline_monotonic: float | None = None) -> str:
        return hashlib.sha256(
            self.canonical_bytes(deadline_monotonic)
        ).hexdigest()


def _parse_exact_span_elf_segments(
    elf_bytes: bytes,
    readelf_text: str,
) -> tuple[str, tuple[ExecutableSegment, ...]]:
    """Parse one ELF64 x86-64 ET_EXEC/ET_DYN executable-segment table."""
    if type(elf_bytes) is not bytes:
        raise ManifestError("elf_bytes must be immutable bytes")
    if not 64 <= len(elf_bytes) <= _MAX_ELF_BYTES:
        raise ManifestError("ELF byte length is outside hard capacity")
    if elf_bytes[:4] != b"\x7fELF" or elf_bytes[4:7] != b"\x02\x01\x01":
        raise ManifestError("ELF must be ELF64 little-endian version 1")
    elf_type_value, machine = struct.unpack_from("<HH", elf_bytes, 16)
    type_names = {2: "ET_EXEC", 3: "ET_DYN"}
    elf_type = type_names.get(elf_type_value)
    if elf_type is None:
        raise ManifestError("ELF must be ET_EXEC or ET_DYN")
    if machine != 62:
        raise ManifestError("ELF machine must be x86-64")
    expected_readelf_type = "EXEC" if elf_type == "ET_EXEC" else "DYN"
    type_rows = re.findall(r"(?m)^\s*Type:\s+(EXEC|DYN)\b", readelf_text)
    if (
        re.search(r"(?m)^\s*Class:\s+ELF64\s*$", readelf_text) is None
        or re.search(
            r"(?m)^\s*Data:\s+2's complement, little endian\s*$",
            readelf_text,
        ) is None
        or re.search(
            r"(?m)^\s*Machine:\s+Advanced Micro Devices X86-64\s*$",
            readelf_text,
        ) is None
        or type_rows != [expected_readelf_type]
    ):
        raise ManifestError("GNU readelf header disagrees with exact ELF type")
    program_offset = struct.unpack_from("<Q", elf_bytes, 32)[0]
    header_size, entry_size, entry_count = struct.unpack_from(
        "<HHH", elf_bytes, 52
    )
    if (
        header_size != 64
        or entry_size != 56
        or not 1 <= entry_count <= _MAX_EXECUTABLE_SEGMENTS
        or program_offset < header_size
        or program_offset + entry_size * entry_count > len(elf_bytes)
    ):
        raise ManifestError("ELF program-header table is malformed or unbounded")
    parsed: list[ExecutableSegment] = []
    for index in range(entry_count):
        kind, flags, offset, address, _physical, file_size, memory_size, align = (
            struct.unpack_from(
                "<IIQQQQQQ", elf_bytes, program_offset + index * entry_size
            )
        )
        if kind != 1 or not flags & 1:
            continue
        if flags & 2:
            raise ManifestError("ELF contains writable executable PT_LOAD")
        flag_text = "".join(
            letter
            for bit, letter in ((4, "R"), (2, "W"), (1, "E"))
            if flags & bit
        )
        try:
            parsed.append(
                ExecutableSegment(
                    virtual_address=address,
                    memory_size=memory_size,
                    file_offset=offset,
                    file_size=file_size,
                    flags=flag_text,
                    alignment=align,
                )
            )
        except ValueError as exc:
            raise ManifestError("ELF executable PT_LOAD is malformed") from exc
    if not parsed:
        raise ManifestError("ELF has no executable PT_LOAD")
    segments = tuple(sorted(parsed))
    for left, right in zip(segments, segments[1:]):
        if right.virtual_address < left.memory_end:
            raise ManifestError("ELF executable PT_LOAD segments overlap")
    return elf_type, segments


def _freeze_exact_spans(spans: Iterable[ExactSpan]) -> tuple[ExactSpan, ...]:
    if isinstance(spans, (str, bytes)):
        raise ManifestError("exact spans must be a bounded iterable")
    try:
        frozen = tuple(islice(iter(spans), _MAX_EXACT_SPANS + 1))
    except TypeError as exc:
        raise ManifestError("exact spans must be a bounded iterable") from exc
    if (
        not frozen
        or len(frozen) > _MAX_EXACT_SPANS
        or any(type(item) is not ExactSpan for item in frozen)
        or frozen != tuple(sorted(frozen))
        or len(set(frozen)) != len(frozen)
        or any(
            right.start_virtual_address < left.end_virtual_address
            for left, right in zip(frozen, frozen[1:])
        )
    ):
        raise ManifestError("exact spans must be canonical, unique, and nonoverlapping")
    return frozen


def _exact_span_owner(
    address: int,
    end_rip: int,
    spans: tuple[ExactSpan, ...],
    starts: tuple[int, ...],
) -> ExactSpan | None:
    """Find one nonoverlapping exact span without scanning the span table."""
    index = bisect_right(starts, address) - 1
    if index < 0:
        return None
    span = spans[index]
    if span.start_virtual_address <= address < end_rip <= span.end_virtual_address:
        return span
    return None


_GPR64_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)


def _exact_ordinary_instruction(raw: _RawInstruction) -> ExactDecodedInstruction:
    """Mint one exact no-stack, non-control instruction result."""
    return ExactDecodedInstruction(
        address=raw.address,
        raw_bytes=raw.raw_bytes,
        mnemonic=raw.mnemonic,
        operands=raw.operands,
        stack_delta=0,
        terminator="none",
        fallthrough_rip=raw.end_rip,
        direct_target_rip=None,
        target_scope="none",
        byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
    )


def _decode_exact_stack_effect(
    raw: _RawInstruction,
) -> ExactDecodedInstruction | None:
    """Mint one byte-corroborated non-fixed RSP or CET SSP effect row."""
    try:
        rsp_transform = decode_raw_rsp_effect(
            raw.raw_bytes,
            mnemonic=raw.mnemonic,
            operands=raw.operands,
        )
        ssp_transform = decode_raw_ssp_effect(
            raw.raw_bytes,
            mnemonic=raw.mnemonic,
            operands=raw.operands,
        )
    except RspTransformError as exc:
        raise ManifestError(
            f"exact stack effect disagrees with bytes at 0x{raw.address:x}"
        ) from exc
    if rsp_transform is None and ssp_transform is None:
        return None
    if rsp_transform is not None and ssp_transform is not None:
        raise ManifestError(
            f"exact instruction has conflicting stack effects at 0x{raw.address:x}"
        )
    return ExactDecodedInstruction(
        address=raw.address,
        raw_bytes=raw.raw_bytes,
        mnemonic=raw.mnemonic,
        operands=raw.operands,
        stack_delta=0,
        terminator="none",
        fallthrough_rip=raw.end_rip,
        direct_target_rip=None,
        target_scope="none",
        byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
        rsp_transform=rsp_transform,
        ssp_transform=ssp_transform,
    )


def _decode_exact_notrack(
    raw: _RawInstruction,
) -> ExactDecodedInstruction | None:
    """Decode one exact register-direct NOTRACK CALL/JMP, if selected."""
    code = raw.raw_bytes
    cursor = 0
    if code and code[0] == 0x3E:
        cursor = 1
    rex = 0
    if cursor < len(code) and 0x40 <= code[cursor] <= 0x4F:
        rex = code[cursor]
        cursor += 1
    looks_like_notrack = (
        code[0] == 0x3E
        and cursor + 2 == len(code)
        and cursor > 0
        and code[cursor] == 0xFF
        and code[cursor + 1] >> 6 == 3
        and ((code[cursor + 1] >> 3) & 7) in {2, 4}
    )
    if raw.mnemonic != "notrack" and not looks_like_notrack:
        return None
    if raw.mnemonic != "notrack" or not looks_like_notrack or code[0] != 0x3E:
        raise ManifestError(
            f"objdump NOTRACK control disagrees with bytes at 0x{raw.address:x}"
        )
    modrm = code[cursor + 1]
    extension = (modrm >> 3) & 7
    register_index = (modrm & 7) + (8 if rex & 1 else 0)
    register = _GPR64_NAMES[register_index]
    operation = "call" if extension == 2 else "jmp"
    if re.fullmatch(
        rf"{operation}\s+{register}", raw.operands.casefold()
    ) is None:
        raise ManifestError(
            f"objdump NOTRACK control disagrees with bytes at 0x{raw.address:x}"
        )
    terminator = "call_indirect" if operation == "call" else "jump_indirect"
    return ExactDecodedInstruction(
        address=raw.address,
        raw_bytes=raw.raw_bytes,
        mnemonic=operation,
        operands=register,
        stack_delta=-8 if operation == "call" else 0,
        terminator=terminator,
        fallthrough_rip=raw.end_rip if operation == "call" else None,
        direct_target_rip=None,
        target_scope="explicit_indirect",
        byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
    )


def _decode_exact_prefixed_ordinary(
    raw: _RawInstruction,
) -> ExactDecodedInstruction | None:
    """Accept bounded legacy-prefixed rows only after raw control/stack checks."""
    code = raw.raw_bytes
    if not code or code[0] not in _LEGACY_PREFIXES:
        return None
    if _raw_contains_shadow_stack_control(code):
        raise ManifestError(
            f"raw CET shadow-stack control at 0x{raw.address:x}"
        )

    cursor = 0
    seen_groups: set[str] = set()
    prefix_counts: dict[int, int] = {}
    groups = {
        **{value: "segment" for value in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65)},
        0x66: "operand_size",
        0x67: "address_size",
        0xF0: "lock_rep",
        0xF2: "lock_rep",
        0xF3: "lock_rep",
    }
    while cursor < len(code) and code[cursor] in _LEGACY_PREFIXES:
        prefix = code[cursor]
        group = groups[prefix]
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
        repeated_data16 = (
            prefix == 0x66
            and raw.mnemonic == "data16"
            and prefix_counts[prefix] <= 3
        )
        exact_lock = prefix == 0xF0 and raw.mnemonic == "lock"
        if (
            group in seen_groups and not repeated_data16
            or prefix == 0xF0 and not exact_lock
        ):
            raise ManifestError(
                f"unsupported legacy-prefix sequence at 0x{raw.address:x}"
            )
        seen_groups.add(group)
        cursor += 1
    if cursor < len(code) and 0x40 <= code[cursor] <= 0x4F:
        cursor += 1
        if cursor < len(code) and 0x40 <= code[cursor] <= 0x4F:
            raise ManifestError(f"repeated REX prefix at 0x{raw.address:x}")
    if cursor >= len(code):
        raise ManifestError(
            f"legacy-prefixed instruction lacks an opcode at 0x{raw.address:x}"
        )

    # Rebase after the legacy prefixes, retaining any REX prefix.  Relative
    # control targets still resolve against the original end RIP.  Every
    # control, implicit stack effect, dynamic RSP write, or forged RSP
    # destination remains rejected before an ordinary result is minted.
    legacy_count = cursor
    if code[cursor - 1] >= 0x40 and code[cursor - 1] <= 0x4F:
        legacy_count -= 1
    stripped = _RawInstruction(
        raw.address + legacy_count,
        code[legacy_count:],
        raw.mnemonic,
        raw.operands,
    )
    raw_kind, _target = _raw_control(stripped)
    if raw_kind != "none":
        raise ManifestError(
            f"legacy-prefixed control instruction at 0x{raw.address:x}"
        )
    raw_stack_delta = _raw_stack_delta(stripped, raw_kind)
    if raw_stack_delta is not None:
        raise ManifestError(
            f"legacy-prefixed stack instruction at 0x{raw.address:x}"
        )
    first = _first_operand(raw.operands.casefold())
    if (
        first in {"rsp", "esp", "sp", "spl"}
        and raw.mnemonic not in _FIRST_OPERAND_READ_ONLY
    ):
        raise ManifestError(
            f"legacy-prefixed instruction writes stack pointer at 0x{raw.address:x}"
        )
    known = raw.mnemonic in _EXACT_SPAN_KNOWN_NO_STACK_EFFECT
    normalized = raw
    if raw.mnemonic == "rep":
        rendered = re.match(
            r"(cmps|movs|scas|stos)\b\s*(.*)", raw.operands.casefold()
        )
        body = stripped.raw_bytes
        rex = body[0] if body and 0x40 <= body[0] <= 0x4F else 0
        opcode_cursor = 1 if rex else 0
        opcode = body[opcode_cursor] if opcode_cursor < len(body) else -1
        family_opcodes = {
            "movs": {0xA4, 0xA5},
            "cmps": {0xA6, 0xA7},
            "stos": {0xAA, 0xAB},
            "scas": {0xAE, 0xAF},
        }
        family = rendered.group(1) if rendered is not None else ""
        known = (
            prefix_counts.get(0xF3) == 1
            and rendered is not None
            and opcode in family_opcodes.get(family, set())
            and opcode_cursor + 1 == len(body)
        )
        if known:
            suffix = (
                "b" if (opcode & 1) == 0
                else "w" if prefix_counts.get(0x66) == 1
                else "q" if rex & 0x08
                else "d"
            )
            width = {
                "b": "byte", "w": "word", "d": "dword", "q": "qword",
            }[suffix]
            if re.search(
                rf"\b{width}\s+ptr\b", rendered.group(2),
            ) is None:
                raise ManifestError(
                    f"REP string width disagrees with bytes at 0x{raw.address:x}"
                )
            normalized = _RawInstruction(
                raw.address,
                raw.raw_bytes,
                f"{family}{suffix}",
                rendered.group(2),
            )
    elif raw.mnemonic == "repnz":
        # F2 is architecturally ignored for this exact register-only MOV
        # encoding.  Validate every REX/ModRM register bit against objdump
        # before normalizing away the ignored prefix; memory, control, stack,
        # and every other REPNE-prefixed form remain fail-closed.
        rendered = re.fullmatch(
            r"mov\s+([a-z0-9]+)\s*,\s*([a-z0-9]+)",
            raw.operands.casefold(),
        )
        body = stripped.raw_bytes
        if (
            prefix_counts == {0xF2: 1}
            and rendered is not None
            and len(body) == 3
            and 0x48 <= body[0] <= 0x4F
            and body[0] & 0x08
            and body[1] in {0x89, 0x8B}
            and body[2] >> 6 == 3
        ):
            destination, source = rendered.groups()
            rex, opcode, modrm = body
            reg_index = ((modrm >> 3) & 7) | (8 if rex & 0x04 else 0)
            rm_index = (modrm & 7) | (8 if rex & 0x01 else 0)
            expected = (
                (_GPR64_NAMES[rm_index], _GPR64_NAMES[reg_index])
                if opcode == 0x89
                else (_GPR64_NAMES[reg_index], _GPR64_NAMES[rm_index])
            )
            if (destination, source) == expected and destination != "rsp":
                return ExactDecodedInstruction(
                    address=raw.address,
                    raw_bytes=raw.raw_bytes,
                    mnemonic="mov",
                    operands=f"{destination},{source}",
                    stack_delta=0,
                    terminator="none",
                    fallthrough_rip=raw.end_rip,
                    direct_target_rip=None,
                    target_scope="none",
                    byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
                )
        known = False
    elif raw.mnemonic == "cs":
        rendered = re.match(r"nop\b\s*(.*)", raw.operands.casefold())
        known = (
            rendered is not None
            and code[cursor:].startswith(b"\x0f\x1f")
        )
        if known:
            normalized = _RawInstruction(
                raw.address, raw.raw_bytes, "nop", rendered.group(1),
            )
    elif raw.mnemonic == "data16":
        operands = raw.operands.casefold()
        nop = re.match(r"(?:data16\s+)*cs\s+nop\b\s*(.*)", operands)
        mov = re.match(r"(?:data16\s+)+mov\b\s*(.*)", operands)
        known = (
            prefix_counts.get(0x66) in {2, 3}
            and (
                (
                    nop is not None
                    and stripped.raw_bytes.startswith(b"\x0f\x1f")
                )
                or (
                    mov is not None
                    and stripped.raw_bytes.startswith(b"\x48\x8b")
                )
            )
        )
        if known:
            operation = "nop" if nop is not None else "mov"
            rendered_operands = (
                nop.group(1) if nop is not None else mov.group(1)
            )
            normalized = _RawInstruction(
                raw.address, raw.raw_bytes, operation, rendered_operands,
            )
    elif raw.mnemonic == "lock":
        operands = raw.operands.casefold()
        body = stripped.raw_bytes
        opcode_cursor = 1 if 0x40 <= body[0] <= 0x4F else 0
        opcode = body[opcode_cursor:]
        known = (
            prefix_counts.get(0xF0) == 1
            and (
                (
                    re.match(r"cmpxchg\b", operands) is not None
                    and opcode.startswith(b"\x0f\xb1")
                    and len(opcode) >= 3
                    and opcode[2] >> 6 != 3
                )
                or (
                    re.match(r"xadd\b", operands) is not None
                    and opcode.startswith(b"\x0f\xc1")
                    and len(opcode) >= 3
                    and opcode[2] >> 6 != 3
                )
                or (
                    re.match(r"add\b", operands) is not None
                    and opcode[:1] in {b"\x81", b"\x83"}
                    and len(opcode) >= 2
                    and (opcode[1] >> 3) & 7 == 0
                    and opcode[1] >> 6 != 3
                )
            )
        )
        if known:
            rendered = re.match(
                r"(cmpxchg|xadd|add)\b\s*(.*)", operands,
            )
            if rendered is None:
                raise ManifestError(
                    f"LOCK rendering is malformed at 0x{raw.address:x}"
                )
            normalized = _RawInstruction(
                raw.address,
                raw.raw_bytes,
                rendered.group(1),
                rendered.group(2),
            )
    if not known:
        raise UnsupportedExactSpanSuffixError(
            raw.address,
            raw.mnemonic,
        )
    return _exact_ordinary_instruction(normalized)


def _decode_exact_instruction(raw: _RawInstruction) -> ExactDecodedInstruction:
    """Decode one selected-span row without weakening the recursive v1 lane."""
    notrack = _decode_exact_notrack(raw)
    if notrack is not None:
        return notrack
    if raw.mnemonic == "hlt":
        if raw.raw_bytes != _EXACT_TERMINAL_HLT_BYTES or raw.operands:
            raise ManifestError(
                f"objdump terminal trap disagrees with bytes at 0x{raw.address:x}"
            )
        return ExactDecodedInstruction(
            address=raw.address,
            raw_bytes=raw.raw_bytes,
            mnemonic=raw.mnemonic,
            operands=raw.operands,
            stack_delta=0,
            terminator="trap",
            fallthrough_rip=None,
            direct_target_rip=None,
            target_scope="none",
            byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
        )
    if raw.mnemonic == "syscall":
        if raw.raw_bytes != b"\x0f\x05" or raw.operands:
            raise ManifestError(
                f"objdump SYSCALL disagrees with bytes at 0x{raw.address:x}"
            )
        return ExactDecodedInstruction(
            address=raw.address,
            raw_bytes=raw.raw_bytes,
            mnemonic=raw.mnemonic,
            operands=raw.operands,
            stack_delta=0,
            terminator="syscall",
            fallthrough_rip=raw.end_rip,
            direct_target_rip=None,
            target_scope="none",
            byte_digest=hashlib.sha256(raw.raw_bytes).hexdigest(),
        )
    stack_effect = _decode_exact_stack_effect(raw)
    if stack_effect is not None:
        return stack_effect
    prefixed = _decode_exact_prefixed_ordinary(raw)
    if prefixed is not None:
        return prefixed
    decoded = _decode(raw, exact_span_extensions=True)
    return ExactDecodedInstruction(
        address=decoded.address,
        raw_bytes=decoded.raw_bytes,
        mnemonic=decoded.mnemonic,
        operands=decoded.operands,
        stack_delta=decoded.stack_delta,
        terminator=decoded.terminator,
        fallthrough_rip=(
            decoded.end_rip
            if decoded.terminator == "none"
            else decoded.fallthrough_rip
        ),
        direct_target_rip=decoded.direct_target_rip,
        target_scope=decoded.target_scope,
        byte_digest=decoded.byte_digest,
    )


def _linear_trap_kind(raw_bytes: bytes) -> str | None:
    """Classify exact architectural trap/system-transfer encodings."""

    if raw_bytes == b"\x0f\x05":
        return "syscall"
    if raw_bytes in {
        b"\x0f\x34", b"\x0f\x35", b"\x48\x0f\x35",
        b"\x0f\x07", b"\x48\x0f\x07",
    }:
        return "trap"
    if raw_bytes in {
        b"\x0f\x0b",
        b"\xcc",
        b"\xce",
        b"\xcf",
        b"\x48\xcf",
        b"\xf1",
        b"\xf4",
    } or (len(raw_bytes) == 2 and raw_bytes[0] == 0xCD):
        return "trap"
    return None


def _rendered_linear_trap_kind(raw: _RawInstruction) -> str | None:
    tokens = re.findall(
        r"[a-z][a-z0-9]*(?:\.[a-z0-9]+)?",
        f"{raw.mnemonic} {raw.operands}".casefold(),
    )
    prefix_heads = {
        "addr16", "addr32", "bnd", "cs", "data16", "ds", "es", "fs",
        "gs", "lock", "notrack", "rep", "repe", "repne", "repnz", "repz",
        "rex", "rex.w", "ss",
    }
    index = 0
    while index < min(len(tokens), 8) and tokens[index] in prefix_heads:
        index += 1
    mnemonic = tokens[index] if index < len(tokens) else None
    if mnemonic == "syscall":
        return "syscall"
    if mnemonic in _LINEAR_TRAP_MNEMONICS:
        return "trap"
    return None


def _lock_raw_is_valid(raw_bytes: bytes) -> bool:
    cursor = 1 if raw_bytes and 0x40 <= raw_bytes[0] <= 0x4F else 0
    if cursor >= len(raw_bytes):
        return False
    opcode = raw_bytes[cursor]
    modrm_offset = cursor + 1
    allowed_extension: set[int] | None = None
    if opcode in {
        0x00, 0x01, 0x08, 0x09, 0x10, 0x11, 0x18, 0x19,
        0x20, 0x21, 0x28, 0x29, 0x30, 0x31, 0x86, 0x87,
    }:
        pass
    elif opcode in {0x80, 0x81, 0x83}:
        allowed_extension = set(range(7))
    elif opcode in {0xFE, 0xFF}:
        allowed_extension = {0, 1}
    elif opcode in {0xF6, 0xF7}:
        allowed_extension = {2, 3}
    elif opcode == 0x0F and cursor + 1 < len(raw_bytes):
        second = raw_bytes[cursor + 1]
        modrm_offset = cursor + 2
        if second in {0xAB, 0xB0, 0xB1, 0xB3, 0xBB, 0xC0, 0xC1}:
            pass
        elif second == 0xBA:
            allowed_extension = {5, 6, 7}
        else:
            return False
    else:
        return False
    if modrm_offset >= len(raw_bytes):
        return False
    modrm = raw_bytes[modrm_offset]
    return modrm >> 6 != 3 and (
        allowed_extension is None or ((modrm >> 3) & 7) in allowed_extension
    )


def _rendered_prefixed_control(
    raw: _RawInstruction,
) -> tuple[str, int | None]:
    rendered = f"{raw.mnemonic} {raw.operands}".strip().casefold()
    for token, direct_kind, indirect_kind in (
        ("call", "call_direct", "call_indirect"),
        ("jmp", "jump_direct", "jump_indirect"),
    ):
        match = re.search(rf"\b{token}\s+(.+)$", rendered)
        if match is not None:
            target = _parse_direct_target(match.group(1))
            return (
                (direct_kind, target)
                if target is not None
                else (indirect_kind, None)
            )
    words = re.findall(r"[a-z]+", rendered)
    for word in words:
        if _CONDITIONAL_JUMP_RE.fullmatch(word):
            match = re.search(rf"\b{re.escape(word)}\s+(.+)$", rendered)
            target = _parse_direct_target(match.group(1)) if match else None
            if target is None:
                raise ManifestError("prefixed conditional target is malformed")
            return "conditional", target
    if "ret" in words:
        return "ret", None
    return "none", None


def decode_exact_objdump_instruction_line(
    raw_line: bytes,
) -> ExactObjdumpInstructionBoundary | None:
    """Decode one bounded GNU objdump line with exact-span semantics.

    Non-instruction headers return ``None``. Instruction-looking malformed
    rows fail closed. The caller remains responsible for binding the returned
    bytes and address to exactly one held executable segment.
    """

    if type(raw_line) is not bytes:
        raise TypeError("objdump line must be exact bytes")
    if (
        len(raw_line) > _MAX_OBJDUMP_LINE_BYTES
        or b"\x00" in raw_line
        or b"\r" in raw_line
        or b"\n" in raw_line
    ):
        raise ManifestError("objdump line is malformed or exceeds hard capacity")
    try:
        line = raw_line.decode("ascii", "strict")
    except UnicodeDecodeError as exc:
        raise ManifestError("objdump line is not strict ASCII") from exc
    match = _OBJDUMP_RE.fullmatch(line)
    if match is None:
        if re.match(r"^\s*[0-9A-Fa-f]+:\s*", line):
            raise ManifestError(
                f"malformed GNU objdump instruction: {line.strip()}"
            )
        return None
    address_text, byte_text, mnemonic, operands = match.groups()
    address = int(address_text, 16)
    raw_bytes = bytes.fromhex(byte_text)
    if (
        address <= 0
        or not raw_bytes
        or len(raw_bytes) > 15
        or address > _UINT64_MAX - len(raw_bytes)
    ):
        raise ManifestError(f"malformed objdump instruction: {line.strip()}")
    normalized_operands = (operands or "").strip()
    if "%" in normalized_operands:
        raise ManifestError("AT&T-style operands violate Intel objdump profile")
    raw = _RawInstruction(
        address,
        raw_bytes,
        mnemonic.casefold(),
        normalized_operands,
    )
    trap_kind = _linear_trap_kind(raw_bytes)
    rendered_trap_kind = _rendered_linear_trap_kind(raw)
    if raw_bytes[0] not in _LEGACY_PREFIXES and (
        trap_kind is not None or rendered_trap_kind is not None
    ):
        if trap_kind != rendered_trap_kind:
            raise ManifestError(
                f"objdump trap/syscall disagrees with bytes at 0x{address:x}"
            )
        return ExactObjdumpInstructionBoundary(
            address, raw_bytes, trap_kind, None
        )
    if raw_bytes[0] in _LEGACY_PREFIXES:
        cursor = 0
        seen_groups: set[str] = set()
        counts: dict[int, int] = {}
        groups = {
            **{value: "segment" for value in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65)},
            0x66: "operand_size",
            0x67: "address_size",
            0xF0: "lock_rep",
            0xF2: "lock_rep",
            0xF3: "lock_rep",
        }
        while cursor < len(raw_bytes) and raw_bytes[cursor] in _LEGACY_PREFIXES:
            prefix = raw_bytes[cursor]
            group = groups[prefix]
            counts[prefix] = counts.get(prefix, 0) + 1
            repeated_data16 = (
                prefix == 0x66
                and raw.mnemonic == "data16"
                and counts[prefix] <= 3
            )
            if group in seen_groups and not repeated_data16:
                raise ManifestError(
                    f"unsupported legacy-prefix sequence at 0x{address:x}"
                )
            seen_groups.add(group)
            cursor += 1
        if cursor >= len(raw_bytes):
            raise ManifestError(
                f"legacy-prefixed instruction lacks an opcode at 0x{address:x}"
            )
        stripped = _RawInstruction(
            address + cursor,
            raw_bytes[cursor:],
            raw.mnemonic,
            raw.operands,
        )
        stripped_trap = _linear_trap_kind(stripped.raw_bytes)
        rendered = f"{raw.mnemonic} {raw.operands}".casefold()
        rendered_trap_kind = _rendered_linear_trap_kind(raw)
        if 0xF0 in counts and raw.mnemonic != "lock":
            raise ManifestError(
                f"LOCK prefix rendering disagrees with bytes at 0x{address:x}"
            )
        if 0xF0 in counts:
            operation = raw.operands.split(None, 1)[0].casefold() if raw.operands else ""
            if operation not in {
                "adc", "add", "and", "btc", "btr", "bts", "cmpxchg",
                "dec", "inc", "neg", "not", "or", "sbb", "sub", "xadd",
                "xchg", "xor",
            }:
                raise ManifestError(
                    f"LOCK operation is unsupported at 0x{address:x}"
                )
            if not _lock_raw_is_valid(stripped.raw_bytes):
                raise ManifestError(
                    f"LOCK encoding is unsupported at 0x{address:x}"
                )
        if stripped_trap is not None or rendered_trap_kind is not None:
            if stripped_trap != rendered_trap_kind:
                raise ManifestError(
                    f"prefixed trap/syscall disagrees with bytes at 0x{address:x}"
                )
            return ExactObjdumpInstructionBoundary(
                address, raw_bytes, rendered_trap_kind, None
            )
        raw_kind, raw_target = _raw_control(stripped)
        rendered_kind, rendered_target = _rendered_prefixed_control(raw)
        if raw_kind != rendered_kind or raw_target != rendered_target:
            raise ManifestError(
                f"prefixed control disagrees with bytes at 0x{address:x}"
            )
        return ExactObjdumpInstructionBoundary(
            address,
            raw_bytes,
            raw_kind,
            raw_target,
        )
    control_evidence = _classify_control_evidence(raw)
    raw_kind, _raw_target = control_evidence.raw_control
    rendered_kind, _rendered_target = control_evidence.rendered_control
    if rendered_kind != "none" or raw_kind != "none":
        decoded = _decode(
            raw,
            exact_span_extensions=True,
            control_evidence=control_evidence,
        )
        terminator = decoded.terminator
        direct_target = decoded.direct_target_rip
    else:
        terminator = "none"
        direct_target = None
    return ExactObjdumpInstructionBoundary(
        address,
        raw_bytes,
        terminator,
        direct_target,
    )


def build_exact_span_manifest(
    readelf_text: str,
    objdump_text: str,
    *,
    elf_bytes: bytes,
    image_sha256: str,
    tool_versions: ToolVersions,
    objdump_profile: str,
    spans: Iterable[ExactSpan],
    deadline_monotonic: float | None = None,
) -> ExactSpanManifest:
    """Build a complete decode for exact selected ET_EXEC/ET_DYN spans.

    GNU output is accepted only when every reported instruction is inside one
    requested span, every requested byte is decoded exactly once, and every
    reported byte equals the raw ELF mapping.  Direct targets outside selected
    spans remain external; indirect instructions receive no target authority.
    """
    if deadline_monotonic is not None and (
        isinstance(deadline_monotonic, bool)
        or not isinstance(deadline_monotonic, (int, float))
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise ManifestError("exact decoder deadline must be finite")

    def check_deadline() -> None:
        if (
            deadline_monotonic is not None
            and time.monotonic() >= float(deadline_monotonic)
        ):
            raise ManifestError("exact decoder deadline expired during construction")

    check_deadline()
    readelf_text = _bounded_text(readelf_text, "readelf_text")
    objdump_text = _bounded_text(objdump_text, "objdump_text")
    if type(image_sha256) is not str or _IMAGE_RE.fullmatch(image_sha256) is None:
        raise ManifestError("image_sha256 must be sha256:<64 lowercase hex>")
    if type(tool_versions) is not ToolVersions:
        raise ManifestError("tool_versions must be ToolVersions")
    if objdump_profile != OBJDUMP_PROFILE:
        raise ManifestError("objdump profile must be exact Intel/raw bounded profile")
    frozen_spans = _freeze_exact_spans(spans)
    check_deadline()
    elf_type, elf_segments = _parse_exact_span_elf_segments(
        elf_bytes, readelf_text
    )
    text_segments = _parse_segments(readelf_text)
    if text_segments != elf_segments:
        raise ManifestError(
            "GNU readelf executable PT_LOAD rows disagree with ELF headers"
        )
    for span in frozen_spans:
        if not _inside_file_backed_segment(
            span.start_virtual_address,
            span.end_virtual_address,
            elf_segments,
        ):
            raise ManifestError("exact decoder span is outside file-backed RX bytes")

    raw_instructions = _parse_instructions(objdump_text, check_deadline)
    _bind_instruction_bytes(
        raw_instructions, elf_segments, elf_bytes, check_deadline
    )
    span_starts = tuple(span.start_virtual_address for span in frozen_spans)
    instructions_by_span: dict[ExactSpan, list[_RawInstruction]] = {
        span: [] for span in frozen_spans
    }
    for instruction_index, instruction in enumerate(raw_instructions.values()):
        if instruction_index % 256 == 0:
            check_deadline()
        owner = _exact_span_owner(
            instruction.address,
            instruction.end_rip,
            frozen_spans,
            span_starts,
        )
        if owner is None:
            raise ManifestError("objdump emitted bytes outside the exact requested spans")
        instructions_by_span[owner].append(instruction)

    all_starts = tuple(sorted(raw_instructions))

    def selected_target(target: int) -> bool:
        return _exact_span_owner(
            target,
            target + 1,
            frozen_spans,
            span_starts,
        ) is not None

    decoded_spans: list[ExactDecodedSpan] = []
    for span_index, span in enumerate(frozen_spans):
        if span_index % 64 == 0:
            check_deadline()
        rows = tuple(sorted(instructions_by_span[span], key=lambda item: item.address))
        cursor = span.start_virtual_address
        decoded_rows: list[ExactDecodedInstruction] = []
        raw = bytearray()
        for row_index, row in enumerate(rows):
            if row_index % 256 == 0:
                check_deadline()
            if row.address != cursor:
                raise ManifestError("objdump does not exactly tile requested span")
            if (
                row_index == len(rows) - 1
                and row.end_rip == span.end_virtual_address
                and len(row.raw_bytes) == 1
                and 0x40 <= row.raw_bytes[0] <= 0x4F
                and row.mnemonic in {"rex", "rex.w"}
                and not row.operands
            ):
                raise TruncatedExactSpanError(row.address)
            try:
                decoded = _decode_exact_instruction(row)
            except UnsupportedExactSpanSuffixError as exc:
                if (
                    len(frozen_spans) != 1
                    or span_index != 0
                    or not decoded_rows
                    or row.address != exc.retry_end
                ):
                    raise
                prefix_span = ExactSpan(
                    span.start_virtual_address,
                    row.address,
                )
                prefix_rows = tuple(
                    replace(item, target_scope="external")
                    if (
                        item.direct_target_rip is not None
                        and not (
                            prefix_span.start_virtual_address
                            <= item.direct_target_rip
                            < prefix_span.end_virtual_address
                        )
                    )
                    else item
                    for item in decoded_rows
                )
                prefix_manifest = ExactSpanManifest(
                    image_sha256=image_sha256,
                    tool_versions=tool_versions,
                    elf_sha256=hashlib.sha256(elf_bytes).hexdigest(),
                    elf_type=elf_type,
                    executable_segments=elf_segments,
                    decoded_spans=(ExactDecodedSpan(
                        prefix_span,
                        prefix_rows,
                        hashlib.sha256(raw).hexdigest(),
                    ),),
                    objdump_profile=objdump_profile,
                    _validation_deadline_monotonic=deadline_monotonic,
                )
                raise UnsupportedExactSpanSuffixError(
                    exc.retry_end,
                    exc.mnemonic,
                    prefix_manifest=prefix_manifest,
                ) from exc
            if decoded.direct_target_rip is not None:
                if selected_target(decoded.direct_target_rip):
                    _instruction_at(
                        decoded.direct_target_rip,
                        raw_instructions,
                        all_starts,
                    )
                    decoded = replace(decoded, target_scope="candidate")
                else:
                    decoded = replace(decoded, target_scope="external")
            decoded_rows.append(decoded)
            raw.extend(row.raw_bytes)
            cursor = row.end_rip
        if (
            span.start_virtual_address < cursor
            < span.end_virtual_address
        ):
            raise TruncatedExactSpanError(cursor)
        if cursor != span.end_virtual_address:
            raise ManifestError("objdump does not exactly tile requested span")
        decoded_spans.append(
            ExactDecodedSpan(
                span,
                tuple(decoded_rows),
                hashlib.sha256(raw).hexdigest(),
            )
        )

    check_deadline()
    return ExactSpanManifest(
        image_sha256=image_sha256,
        tool_versions=tool_versions,
        elf_sha256=hashlib.sha256(elf_bytes).hexdigest(),
        elf_type=elf_type,
        executable_segments=elf_segments,
        decoded_spans=tuple(decoded_spans),
        objdump_profile=objdump_profile,
        _validation_deadline_monotonic=deadline_monotonic,
    )
