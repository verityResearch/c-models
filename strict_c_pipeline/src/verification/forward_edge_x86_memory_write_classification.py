"""Conservative x86-64 memory-write classification for exact instructions.

This policy chooses tracing mode; it does not prove a write footprint.  Only
known mnemonics with no implicit memory destination and a non-memory explicit
destination may use SINGLEBLOCK.  Everything unknown or potentially writing
memory uses SINGLESTEP, so decoder growth fails toward slower observation
rather than a missed write.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re


SCHEMA_VERSION = 1
BACKEND = "x86-64-conservative-memory-write-classifier-v1"
STORE_FREE = "store_free"
WRITE_CAPABLE = "write_capable"
_DOMAIN = b"c-models/x86-64/memory-write-classifier/v1\0"
_MNEMONIC_RE = re.compile(r"[a-z][a-z0-9_.]{0,63}\Z")
_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONDITION_CODES = frozenset({
    "a", "ae", "b", "be", "c", "e", "g", "ge", "l", "le", "na",
    "nae", "nb", "nbe", "nc", "ne", "ng", "nge", "nl", "nle", "no",
    "np", "ns", "nz", "o", "p", "pe", "po", "s", "z",
})
_CONDITIONAL_MOVE_MNEMONICS = frozenset(
    f"cmov{condition}" for condition in _CONDITION_CODES
)
_CONDITIONAL_SET_MNEMONICS = frozenset(
    f"set{condition}" for condition in _CONDITION_CODES
)
_CONDITIONAL_JUMP_MNEMONICS = (
    frozenset(f"j{condition}" for condition in _CONDITION_CODES)
    | frozenset({"jcxz", "jecxz", "jrcxz"})
)

# These instructions have no implicit memory destination.  A memory first
# operand still makes them write-capable unless the operation is read-only.
_EXPLICIT_DESTINATION_MNEMONICS = frozenset({
    "adc", "add", "and", "bextr", "blsi", "blsmsk", "blsr", "bsf",
    "bsr", "bswap", "bt", "btc", "btr", "bts", "bzhi",
    "cmp", "cmpxchg", "dec", "imul", "inc", "lea", "lzcnt", "mov",
    "movabs", "movaps", "movbe", "movd", "movdqa", "movdqu", "movhpd", "movhps",
    "movlpd", "movq", "movsx", "movsxd", "movups", "movzx", "neg",
    "not", "or", "paddq", "pcmpeqb", "pminub", "pmovmskb", "pop", "popq", "por", "pshufd",
    "pslldq", "psrldq", "psubb", "punpcklbw", "punpckldq",
    "punpcklqdq", "punpcklwd", "pxor", "rol", "ror", "sal", "sar", "sbb",
    "shl", "shr", "shufpd", "sub", "test", "tzcnt", "vmovd",
    "vmovdqa", "vmovdqu", "vpbroadcastb", "vpcmpeqb", "vpmovmskb",
    "vpxor", "xadd", "xchg", "xor",
}) | _CONDITIONAL_MOVE_MNEMONICS | _CONDITIONAL_SET_MNEMONICS
_READ_ONLY_FIRST_OPERAND = frozenset({
    "bt", "cmp", "prefetchnta", "test",
})
_NO_DESTINATION_STORE_FREE = frozenset({
    "cdq", "cdqe", "clc", "cld", "cmc", "cpuid", "cqo", "cwd", "cwde",
    "cmpsb", "cmpsd", "cmpsq", "cmpsw", "div", "endbr64", "hlt",
    "idiv", "jmp", "jmpq", "leave", "leaveq", "lfence", "mfence",
    "incsspq", "mul", "nop",
    "nopl", "nopw", "pause", "popf", "popfq", "rdtsc", "ret", "retq",
    "scasb", "scasd", "scasq", "scasw", "stc", "std", "syscall", "ud2",
    "rdsspq", "vzeroupper", "xgetbv",
})
_CONDITIONAL_CONTROL_STORE_FREE = _CONDITIONAL_JUMP_MNEMONICS | frozenset({
    "loop", "loope", "loopne", "loopnz", "loopz",
})
_IMPLICIT_WRITE_MNEMONICS = frozenset({
    "call", "callq", "enter", "ins", "insb", "insd", "insw", "movs",
    "movsb", "movsd", "movsq", "movsw", "push", "pushq", "pushf", "pushfq",
    "stos", "stosb", "stosd", "stosq", "stosw",
})
_POLICY_PAYLOAD = {
    "conditional_control_store_free": sorted(
        _CONDITIONAL_CONTROL_STORE_FREE
    ),
    "explicit_destination_mnemonics": sorted(
        _EXPLICIT_DESTINATION_MNEMONICS
    ),
    "implicit_write_mnemonics": sorted(_IMPLICIT_WRITE_MNEMONICS),
    "no_destination_store_free": sorted(_NO_DESTINATION_STORE_FREE),
    "read_only_first_operand": sorted(_READ_ONLY_FIRST_OPERAND),
    "unknown_is_write_capable": True,
}
POLICY_SHA256 = hashlib.sha256(
    _DOMAIN
    + json.dumps(
        _POLICY_PAYLOAD,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
).hexdigest()


def _first_operand(operands: str) -> str:
    return operands.split(",", 1)[0].strip().casefold()


def _memory_operand(operand: str) -> bool:
    return "[" in operand or "]" in operand


@dataclass(frozen=True, slots=True)
class X86MemoryWriteClassification:
    address: int
    raw_bytes: bytes
    mnemonic: str
    operands: str
    decision: str
    reason: str
    policy_sha256: str
    instruction_sha256: str
    classification_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.address) is not int
            or self.address <= 0
            or type(self.raw_bytes) is not bytes
            or not 1 <= len(self.raw_bytes) <= 15
            or self.address > (1 << 64) - 1 - len(self.raw_bytes)
            or type(self.mnemonic) is not str
            or _MNEMONIC_RE.fullmatch(self.mnemonic) is None
            or type(self.operands) is not str
            or len(self.operands) > 4096
            or any(character in self.operands for character in "\0\r\n%")
            or self.decision not in {STORE_FREE, WRITE_CAPABLE}
            or self.reason not in {
                "known_no_destination_store",
                "known_register_destination",
                "read_only_memory_operand",
                "explicit_memory_destination",
                "implicit_memory_write",
                "unknown_instruction",
            }
            or self.policy_sha256 != POLICY_SHA256
            or _HEX_RE.fullmatch(self.instruction_sha256) is None
            or self.instruction_sha256
            != hashlib.sha256(self.raw_bytes).hexdigest()
            or _HEX_RE.fullmatch(self.classification_sha256) is None
            or self.classification_sha256 != _classification_digest(
                self.address,
                self.raw_bytes,
                self.mnemonic,
                self.operands,
                self.decision,
                self.reason,
            )
        ):
            raise ValueError("x86 memory-write classification is malformed")

    @property
    def requires_single_step(self) -> bool:
        return self.decision == WRITE_CAPABLE

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "address": self.address,
            "backend": BACKEND,
            "classification_sha256": self.classification_sha256,
            "decision": self.decision,
            "instruction_hex": self.raw_bytes.hex(),
            "instruction_sha256": self.instruction_sha256,
            "mnemonic": self.mnemonic,
            "operands": self.operands,
            "policy_sha256": self.policy_sha256,
            "reason": self.reason,
            "schema_version": SCHEMA_VERSION,
        }


def _classification_digest(
    address: int,
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    decision: str,
    reason: str,
) -> str:
    payload = {
        "address": address,
        "decision": decision,
        "instruction_hex": raw_bytes.hex(),
        "mnemonic": mnemonic,
        "operands": operands,
        "policy_sha256": POLICY_SHA256,
        "reason": reason,
    }
    return hashlib.sha256(
        _DOMAIN
        + json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).hexdigest()


def classify_x86_memory_write_requirement(
    address: int,
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
) -> X86MemoryWriteClassification:
    """Classify one exact rendered instruction, failing unknowns to stepping."""

    if (
        type(address) is not int
        or address <= 0
        or type(raw_bytes) is not bytes
        or not 1 <= len(raw_bytes) <= 15
        or type(mnemonic) is not str
        or _MNEMONIC_RE.fullmatch(mnemonic) is None
        or type(operands) is not str
        or len(operands) > 4096
        or any(character in operands for character in "\0\r\n%")
    ):
        raise ValueError("x86 instruction classification input is malformed")
    mnemonic = mnemonic.casefold()
    first = _first_operand(operands)
    if mnemonic in _IMPLICIT_WRITE_MNEMONICS:
        decision, reason = WRITE_CAPABLE, "implicit_memory_write"
    elif mnemonic in _READ_ONLY_FIRST_OPERAND:
        decision, reason = STORE_FREE, "read_only_memory_operand"
    elif mnemonic in _EXPLICIT_DESTINATION_MNEMONICS:
        if _memory_operand(first):
            decision, reason = WRITE_CAPABLE, "explicit_memory_destination"
        else:
            decision, reason = STORE_FREE, "known_register_destination"
    elif (
        mnemonic in _NO_DESTINATION_STORE_FREE
        or mnemonic in _CONDITIONAL_CONTROL_STORE_FREE
    ):
        decision, reason = STORE_FREE, "known_no_destination_store"
    else:
        decision, reason = WRITE_CAPABLE, "unknown_instruction"
    return X86MemoryWriteClassification(
        address=address,
        raw_bytes=raw_bytes,
        mnemonic=mnemonic,
        operands=operands,
        decision=decision,
        reason=reason,
        policy_sha256=POLICY_SHA256,
        instruction_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        classification_sha256=_classification_digest(
            address,
            raw_bytes,
            mnemonic,
            operands,
            decision,
            reason,
        ),
    )


__all__ = [
    "BACKEND",
    "POLICY_SHA256",
    "SCHEMA_VERSION",
    "STORE_FREE",
    "WRITE_CAPABLE",
    "X86MemoryWriteClassification",
    "classify_x86_memory_write_requirement",
]
