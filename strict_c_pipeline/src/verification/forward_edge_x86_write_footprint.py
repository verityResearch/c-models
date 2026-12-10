"""Fail-closed x86-64 write-footprint binding from stopped registers."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Mapping

from .forward_edge_asan_interceptor_write_block import (
    AsanInterceptorWriteBlock,
)

from .forward_edge_x86_memory_write_classification import (
    WRITE_CAPABLE,
    X86MemoryWriteClassification,
)

SCHEMA_VERSION = 1
BACKEND = "x86-64-exact-write-footprint-v1"
_DOMAIN = b"c-models/x86-64/exact-write-footprint/v1\0"
_UINT64_MASK = (1 << 64) - 1
_TOKEN = object()
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_MEMORY_RE = re.compile(
    r"(?:(?P<segment>fs|gs|es):)?\[(?P<expression>[^\[\]]+)\]",
    re.IGNORECASE,
)
_TERM_RE = re.compile(
    r"(?P<sign>[+-]?)(?P<value>0x[0-9a-f]+|[0-9]+|"
    r"[a-z][a-z0-9]*(?:\*(?:1|2|4|8))?)",
    re.IGNORECASE,
)
_WIDTHS = {
    "BYTE PTR": 1,
    "WORD PTR": 2,
    "DWORD PTR": 4,
    "QWORD PTR": 8,
    "XMMWORD PTR": 16,
    "YMMWORD PTR": 32,
    "ZMMWORD PTR": 64,
}
_ALIASES = {
    "eax": "rax", "ecx": "rcx", "edx": "rdx", "ebx": "rbx",
    "esp": "rsp", "ebp": "rbp", "esi": "rsi", "edi": "rdi",
    **{f"r{index}d": f"r{index}" for index in range(8, 16)},
}
_IMPLICIT_WIDTHS = {
    "push": 8, "pushq": 8, "pushf": 8, "pushfq": 8,
    "call": 8, "callq": 8,
    "stosb": 1, "stosw": 2, "stosd": 4, "stosq": 8,
    "movsb": 1, "movsw": 2, "movsd": 4, "movsq": 8,
    "insb": 1, "insw": 2, "insd": 4,
}
_STRING_DESTINATION_MNEMONICS = frozenset({
    "stosb", "stosw", "stosd", "stosq",
    "movsb", "movsw", "movsd", "movsq",
    "insb", "insw", "insd",
})
_BLOCK_REGISTER_NAMES = frozenset({
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    *(f"r{index}" for index in range(8, 16)),
})
_BLOCK_REGISTER_STABLE = frozenset({
    "cmp", "test", "nop", "nopl", "nopw", "endbr64",
    "jmp", "jmpq", "ret", "retq",
    *(f"j{suffix}" for suffix in (
        "a", "ae", "b", "be", "c", "e", "g", "ge", "l", "le",
        "na", "nae", "nb", "nbe", "nc", "ne", "ng", "nge", "nl",
        "nle", "no", "np", "ns", "nz", "o", "p", "pe", "po", "s",
        "z", "cxz", "ecxz", "rcxz",
    )),
})


class X86WriteFootprintError(RuntimeError):
    """The exact instruction/register pair has no supported footprint."""


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _register(registers: Mapping[str, int], name: str) -> int:
    canonical = _ALIASES.get(name, name)
    value = registers.get(canonical)
    if type(value) is not int or not 0 <= value <= _UINT64_MASK:
        raise X86WriteFootprintError(f"register {canonical} is unavailable")
    return value & (0xFFFFFFFF if name in _ALIASES else _UINT64_MASK)


def _explicit_address(
    row: X86MemoryWriteClassification,
    registers: Mapping[str, int],
) -> tuple[int, int, str]:
    operand = row.operands.split(",", 1)[0].strip()
    width = next(
        (size for prefix, size in _WIDTHS.items() if operand.upper().startswith(prefix)),
        None,
    )
    match = _MEMORY_RE.search(operand)
    if width is None or match is None or match.end() != len(operand):
        raise X86WriteFootprintError("explicit write operand is unsupported")
    expression = match.group("expression").replace(" ", "").casefold()
    position = 0
    address = 0
    for term in _TERM_RE.finditer(expression):
        if term.start() != position:
            raise X86WriteFootprintError("effective-address expression is ambiguous")
        position = term.end()
        sign = -1 if term.group("sign") == "-" else 1
        value_text = term.group("value")
        if "*" in value_text:
            register_name, scale_text = value_text.split("*", 1)
            value = _register(registers, register_name) * int(scale_text)
        elif value_text.startswith("0x") or value_text.isdecimal():
            value = int(value_text, 0)
        elif value_text == "rip":
            value = row.address + len(row.raw_bytes)
        else:
            value = _register(registers, value_text)
        address = (address + sign * value) & _UINT64_MASK
    if position != len(expression) or position == 0:
        raise X86WriteFootprintError("effective-address expression is malformed")
    segment = (match.group("segment") or "").casefold()
    if segment in {"fs", "gs"}:
        address = (address + _register(registers, f"{segment}_base")) & _UINT64_MASK
    if address > _UINT64_MASK - width + 1:
        raise X86WriteFootprintError("write footprint wraps address space")
    return address, width, operand


@dataclass(frozen=True, slots=True, init=False)
class ExactX86WriteFootprint:
    instruction_address: int
    instruction_sha256: str
    classification_sha256: str
    write_start: int
    write_size: int
    write_end: int
    addressing: str
    registers: tuple[tuple[str, int], ...]
    schema_version: int
    backend: str
    footprint_sha256: str
    _source_row: X86MemoryWriteClassification = field(
        repr=False, compare=False,
    )

    def __init__(
        self, token: object, *, row: X86MemoryWriteClassification,
        write_start: int, write_size: int, addressing: str,
        registers: tuple[tuple[str, int], ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("write footprint is binder-minted")
        payload = {
            "addressing": addressing,
            "backend": BACKEND,
            "classification_sha256": row.classification_sha256,
            "instruction_address": row.address,
            "instruction_sha256": row.instruction_sha256,
            "pre_instruction_registers": dict(registers),
            "schema_version": SCHEMA_VERSION,
            "write_end": write_start + write_size,
            "write_size": write_size,
            "write_start": write_start,
        }
        for name, value in payload.items():
            if name != "pre_instruction_registers":
                object.__setattr__(self, name, value)
        object.__setattr__(self, "registers", registers)
        object.__setattr__(self, "_source_row", row)
        object.__setattr__(
            self, "footprint_sha256",
            hashlib.sha256(_DOMAIN + _canonical(payload)).hexdigest(),
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        if type(self._source_row) is not X86MemoryWriteClassification:
            raise ValueError("exact x86 write footprint source is malformed")
        self._source_row.__post_init__()
        payload = self.canonical_payload(include_digest=False)
        if (
            self.instruction_address != self._source_row.address
            or self.instruction_sha256 != self._source_row.instruction_sha256
            or self.classification_sha256
            != self._source_row.classification_sha256
            or type(self.registers) is not tuple
            or tuple(sorted(self.registers)) != self.registers
            or len({name for name, _value in self.registers})
            != len(self.registers)
            or any(
                type(name) is not str
                or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None
                or type(value) is not int
                or not 0 <= value <= _UINT64_MASK
                for name, value in self.registers
            )
            or type(self.instruction_address) is not int
            or self.instruction_address <= 0
            or _DIGEST_RE.fullmatch(self.instruction_sha256) is None
            or _DIGEST_RE.fullmatch(self.classification_sha256) is None
            or type(self.write_start) is not int
            or type(self.write_size) is not int
            or not 0 <= self.write_start <= _UINT64_MASK
            or not 1 <= self.write_size <= 64
            or self.write_end != self.write_start + self.write_size
            or self.write_end > 1 << 64
            or type(self.addressing) is not str
            or not self.addressing
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or _DIGEST_RE.fullmatch(self.footprint_sha256) is None
            or self.footprint_sha256
            != hashlib.sha256(_DOMAIN + _canonical(payload)).hexdigest()
        ):
            raise ValueError("exact x86 write footprint is malformed")

    def canonical_payload(self, *, include_digest: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "addressing": self.addressing,
            "backend": self.backend,
            "classification_sha256": self.classification_sha256,
            "instruction_address": self.instruction_address,
            "instruction_sha256": self.instruction_sha256,
            "pre_instruction_registers": dict(self.registers),
            "schema_version": self.schema_version,
            "write_end": self.write_end,
            "write_size": self.write_size,
            "write_start": self.write_start,
        }
        if include_digest:
            payload["footprint_sha256"] = self.footprint_sha256
        return payload


def bind_exact_x86_write_footprint(
    row: X86MemoryWriteClassification,
    registers: Mapping[str, int],
) -> ExactX86WriteFootprint:
    """Bind one supported write or reject ambiguity without inference."""

    if type(row) is not X86MemoryWriteClassification or not isinstance(registers, Mapping):
        raise X86WriteFootprintError("write footprint inputs are malformed")
    row.__post_init__()
    normalized_registers = tuple(sorted(registers.items()))
    if (
        any(
            type(name) is not str
            or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None
            or type(value) is not int
            or not 0 <= value <= _UINT64_MASK
            for name, value in normalized_registers
        )
    ):
        raise X86WriteFootprintError("write footprint registers are malformed")
    if row.decision != WRITE_CAPABLE:
        raise X86WriteFootprintError("store-free instruction has no write footprint")
    if row.reason == "explicit_memory_destination":
        start, size, addressing = _explicit_address(row, registers)
    elif row.mnemonic in _IMPLICIT_WIDTHS:
        size = _IMPLICIT_WIDTHS[row.mnemonic]
        if row.mnemonic.startswith(("push", "call")):
            rsp = _register(registers, "rsp")
            if rsp < size:
                raise X86WriteFootprintError("stack write underflows address space")
            start = rsp - size
            addressing = "implicit_rsp_predecrement"
        else:
            destination = row.operands.split(",", 1)[0].casefold()
            memory = _MEMORY_RE.search(destination)
            if (
                row.mnemonic not in _STRING_DESTINATION_MNEMONICS
                or memory is None
                or memory.group("expression").replace(" ", "").casefold()
                != "rdi"
            ):
                raise X86WriteFootprintError(
                    "implicit string destination is unsupported"
                )
            start = _register(registers, "rdi")
            addressing = "implicit_rdi"
    else:
        raise X86WriteFootprintError("write-capable instruction footprint is unsupported")
    if start > _UINT64_MASK - size + 1:
        raise X86WriteFootprintError("write footprint wraps address space")
    return ExactX86WriteFootprint(
        _TOKEN, row=row, write_start=start, write_size=size,
        addressing=addressing, registers=normalized_registers,
    )


def bind_current_block_write_footprint(
    block: AsanInterceptorWriteBlock,
    registers: Mapping[str, int],
) -> ExactX86WriteFootprint | None:
    """Bind only the instruction at the current stopped block start."""

    if type(block) is not AsanInterceptorWriteBlock:
        raise X86WriteFootprintError("current write block has the wrong type")
    block.canonical_bytes()
    current = block.classifications[0]
    if current.address != block.runtime_start:
        raise X86WriteFootprintError("current write classification is not at RIP")
    if not current.requires_single_step:
        return None
    return bind_exact_x86_write_footprint(current, registers)


def _apply_block_register_effect(
    row: X86MemoryWriteClassification,
    registers: dict[str, int],
    required_registers: frozenset[str],
) -> None:
    """Apply effects needed by later write addresses; reject ambiguity."""

    mnemonic = row.mnemonic
    if mnemonic in _BLOCK_REGISTER_STABLE:
        return
    operands = tuple(part.strip().casefold() for part in row.operands.split(","))
    if mnemonic in {"mov", "movl", "movq"} and len(operands) == 2:
        destination_name, source_name = operands
        destination = _ALIASES.get(destination_name, destination_name)
        source = _ALIASES.get(source_name, source_name)
        if (
            destination in _BLOCK_REGISTER_NAMES
            and source in _BLOCK_REGISTER_NAMES
        ):
            if destination in required_registers:
                value = _register(registers, source_name)
                registers[destination] = value
            return
    if mnemonic in {"add", "sub"} and len(operands) == 2:
        destination_name, immediate_text = operands
        destination = _ALIASES.get(destination_name, destination_name)
        if destination not in _BLOCK_REGISTER_NAMES:
            raise X86WriteFootprintError(
                "block register destination is unsupported"
            )
        if destination not in required_registers:
            return
        try:
            immediate = int(immediate_text, 0)
        except ValueError as exc:
            raise X86WriteFootprintError(
                "block register immediate is unsupported"
            ) from exc
        current = _register(registers, destination_name)
        result = (
            current + immediate if mnemonic == "add" else current - immediate
        )
        # Every 32-bit GPR destination wraps at 32 bits and zero-extends into
        # its architectural 64-bit register.  Using the canonical 64-bit name
        # here would retain stale high bits and could misbind a later store.
        registers[destination] = result & (
            0xFFFFFFFF if destination_name in _ALIASES else _UINT64_MASK
        )
        return
    if mnemonic in {"inc", "dec"} and len(operands) == 1:
        destination_name = operands[0]
        destination = _ALIASES.get(destination_name, destination_name)
        if destination not in _BLOCK_REGISTER_NAMES:
            raise X86WriteFootprintError(
                "block register destination is unsupported"
            )
        if destination not in required_registers:
            return
        current = _register(registers, destination_name)
        result = (
            current + (1 if mnemonic == "inc" else -1)
        )
        registers[destination] = result & (
            0xFFFFFFFF if destination_name in _ALIASES else _UINT64_MASK
        )
        return
    if (
        row.reason == "explicit_memory_destination"
        and mnemonic in {"mov", "movb", "movw", "movl", "movq"}
    ):
        # Plain stores do not change their address registers. Read-modify-write
        # instructions remain unsupported because they may also change a GPR.
        return
    if row.mnemonic in {"push", "pushq"}:
        if "rsp" not in required_registers:
            return
        rsp = _register(registers, "rsp")
        if rsp < 8:
            raise X86WriteFootprintError(
                "block stack write underflows address space"
            )
        registers["rsp"] = rsp - 8
        return
    if (
        mnemonic in {"and", "lea", "mov", "movzx", "shr"}
        and operands
    ):
        destination = _ALIASES.get(operands[0], operands[0])
        if (
            destination in _BLOCK_REGISTER_NAMES
            and destination not in required_registers
        ):
            return
    raise X86WriteFootprintError(
        "block register evolution is unsupported"
    )


def _write_address_registers(
    row: X86MemoryWriteClassification,
) -> frozenset[str]:
    """Return exact GPR dependencies of one supported write destination."""

    if row.decision != WRITE_CAPABLE:
        return frozenset()
    if row.reason == "explicit_memory_destination":
        destination = row.operands.split(",", 1)[0]
        memory = _MEMORY_RE.search(destination)
        if memory is None:
            raise X86WriteFootprintError(
                "write destination register dependencies are unsupported"
            )
        names = re.findall(r"[a-z][a-z0-9]*", memory.group("expression").casefold())
        return frozenset(
            _ALIASES.get(name, name)
            for name in names
            if _ALIASES.get(name, name) in _BLOCK_REGISTER_NAMES
        )
    if row.mnemonic in {"push", "pushq", "pushf", "pushfq", "call", "callq"}:
        return frozenset({"rsp"})
    if row.mnemonic in _STRING_DESTINATION_MNEMONICS:
        return frozenset({"rdi"})
    raise X86WriteFootprintError(
        "write destination register dependencies are unsupported"
    )


def bind_exact_x86_block_write_footprints(
    block: AsanInterceptorWriteBlock,
    registers: Mapping[str, int],
) -> tuple[ExactX86WriteFootprint, ...]:
    """Bind every write in one block while evolving supported GPR state.

    This is intentionally narrower than an x86 emulator. Any instruction that
    may change registers before a later write must have explicit semantics
    here; otherwise the whole block fails closed.
    """

    if type(block) is not AsanInterceptorWriteBlock or not isinstance(
        registers, Mapping
    ):
        raise X86WriteFootprintError("block write footprint inputs are malformed")
    block.canonical_bytes()
    state = dict(registers)
    if any(
        type(name) is not str
        or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None
        or type(value) is not int
        or not 0 <= value <= _UINT64_MASK
        for name, value in state.items()
    ):
        raise X86WriteFootprintError("block write footprint registers are malformed")
    rows = block.classifications
    required_after: list[frozenset[str]] = [frozenset()] * len(rows)
    required: frozenset[str] = frozenset()
    for index in range(len(rows) - 1, -1, -1):
        required_after[index] = required
        required = required | _write_address_registers(rows[index])
    footprints: list[ExactX86WriteFootprint] = []
    for index, row in enumerate(rows):
        if row.decision == WRITE_CAPABLE:
            footprints.append(bind_exact_x86_write_footprint(row, state))
        if required_after[index]:
            _apply_block_register_effect(
                row, state, required_after[index],
            )
    return tuple(footprints)


__all__ = [
    "BACKEND", "ExactX86WriteFootprint", "SCHEMA_VERSION",
    "X86WriteFootprintError", "bind_current_block_write_footprint",
    "bind_exact_x86_block_write_footprints",
    "bind_exact_x86_write_footprint",
]
