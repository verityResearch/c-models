"""Hostile tests for conservative x86 memory-write trace selection."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.verification import (
    forward_edge_disassembly as disassembly,
    forward_edge_x86_memory_write_classification as classifier,
)


@pytest.mark.parametrize(
    ("mnemonic", "operands", "decision", "reason"),
    (
        ("mov", "rax,rbx", "store_free", "known_register_destination"),
        ("mov", "rax,QWORD PTR [rbx]", "store_free",
         "known_register_destination"),
        ("movsxd", "rax,ebx", "store_free", "known_register_destination"),
        ("mov", "QWORD PTR [rbx],rax", "write_capable",
         "explicit_memory_destination"),
        ("movaps", "XMMWORD PTR [rbp-0x60],xmm1", "write_capable",
         "explicit_memory_destination"),
        ("pmovmskb", "r9d,xmm2", "store_free",
         "known_register_destination"),
        ("cmova", "rbx,r13", "store_free", "known_register_destination"),
        ("cmovpo", "rax,QWORD PTR [rbx]", "store_free",
         "known_register_destination"),
        ("cmovz", "QWORD PTR [rbx],rax", "write_capable",
         "explicit_memory_destination"),
        ("sal", "rax,1", "store_free", "known_register_destination"),
        ("shufpd", "xmm0,xmm1,0x1", "store_free",
         "known_register_destination"),
        ("seto", "al", "store_free", "known_register_destination"),
        ("setp", "BYTE PTR [rax]", "write_capable",
         "explicit_memory_destination"),
        ("jno", "0x401010", "store_free", "known_no_destination_store"),
        ("cmp", "QWORD PTR [rbx],0x1", "store_free",
         "read_only_memory_operand"),
        ("cmpxchg", "QWORD PTR [rbx],rax", "write_capable",
         "explicit_memory_destination"),
        ("push", "rax", "write_capable", "implicit_memory_write"),
        ("call", "0x401000", "write_capable", "implicit_memory_write"),
        ("stosq", "QWORD PTR es:[rdi],rax", "write_capable",
         "implicit_memory_write"),
        ("ret", "", "store_free", "known_no_destination_store"),
        ("je", "0x401010", "store_free", "known_no_destination_store"),
        ("jne", "0x401010", "store_free", "known_no_destination_store"),
        ("jrcxz", "0x401010", "store_free", "known_no_destination_store"),
        ("loopne", "0x401010", "store_free", "known_no_destination_store"),
        ("retq", "", "store_free", "known_no_destination_store"),
        ("jmpq", "rax", "store_free", "known_no_destination_store"),
        ("popq", "rax", "store_free", "known_register_destination"),
        ("popf", "", "store_free", "known_no_destination_store"),
        ("popfq", "", "store_free", "known_no_destination_store"),
        ("hlt", "", "store_free", "known_no_destination_store"),
        ("pushq", "rax", "write_capable", "implicit_memory_write"),
        ("rdsspq", "rax", "store_free", "known_no_destination_store"),
        ("incsspq", "rbx", "store_free", "known_no_destination_store"),
        ("futureop", "rax,rbx", "write_capable", "unknown_instruction"),
    ),
)
def test_classifier_fails_potential_writes_to_single_step(
    mnemonic: str,
    operands: str,
    decision: str,
    reason: str,
) -> None:
    result = classifier.classify_x86_memory_write_requirement(
        0x401000,
        b"\x90",
        mnemonic,
        operands,
    )
    assert result.decision == decision
    assert result.reason == reason
    assert result.requires_single_step is (decision == "write_capable")
    assert result.canonical_payload()["policy_sha256"] == (
        classifier.POLICY_SHA256
    )


@pytest.mark.parametrize(
    ("address", "raw_bytes", "mnemonic", "operands"),
    (
        (0, b"\x90", "nop", ""),
        (0x401000, b"", "nop", ""),
        (0x401000, b"\x90" * 16, "nop", ""),
        (0x401000, b"\x90", "MOV", "rax,rbx"),
        (0x401000, b"\x90", "mov", "%rax,%rbx"),
        (0x401000, b"\x90", "mov", "rax,\nrbx"),
    ),
)
def test_classifier_rejects_malformed_instruction_identity(
    address: int,
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
) -> None:
    with pytest.raises(ValueError, match="input is malformed"):
        classifier.classify_x86_memory_write_requirement(
            address,
            raw_bytes,
            mnemonic,
            operands,
        )


def test_classification_rejects_digest_or_decision_tampering() -> None:
    result = classifier.classify_x86_memory_write_requirement(
        0x401000,
        b"\x48\x89\x03",
        "mov",
        "QWORD PTR [rbx],rax",
    )
    with pytest.raises(ValueError, match="malformed"):
        replace(result, decision="store_free")
    with pytest.raises(ValueError, match="malformed"):
        replace(result, instruction_sha256="0" * 64)
    with pytest.raises(ValueError, match="malformed"):
        replace(result, policy_sha256="0" * 64)


def test_exact_span_decoder_vocabulary_has_classifier_coverage() -> None:
    covered = (
        classifier._EXPLICIT_DESTINATION_MNEMONICS
        | classifier._READ_ONLY_FIRST_OPERAND
        | classifier._NO_DESTINATION_STORE_FREE
        | classifier._CONDITIONAL_CONTROL_STORE_FREE
        | classifier._IMPLICIT_WRITE_MNEMONICS
    )
    assert disassembly._EXACT_SPAN_KNOWN_NO_STACK_EFFECT <= covered


def test_exact_control_and_stack_vocabulary_has_classifier_coverage() -> None:
    covered = (
        classifier._EXPLICIT_DESTINATION_MNEMONICS
        | classifier._NO_DESTINATION_STORE_FREE
        | classifier._CONDITIONAL_CONTROL_STORE_FREE
        | classifier._IMPLICIT_WRITE_MNEMONICS
    )
    accepted = (
        disassembly._CALL_MNEMONICS
        | disassembly._RETURN_MNEMONICS
        | disassembly._PUSH_MNEMONICS
        | disassembly._POP_MNEMONICS
        | disassembly._UNCONDITIONAL_JUMP_MNEMONICS
        | disassembly._LOOP_MNEMONICS
        | {"hlt", "syscall"}
    )
    assert accepted <= covered


def test_condition_code_families_share_one_complete_vocabulary() -> None:
    assert classifier._CONDITIONAL_MOVE_MNEMONICS == {
        f"cmov{condition}" for condition in classifier._CONDITION_CODES
    }
    assert classifier._CONDITIONAL_SET_MNEMONICS == {
        f"set{condition}" for condition in classifier._CONDITION_CODES
    }
    assert {
        f"j{condition}" for condition in classifier._CONDITION_CODES
    } <= classifier._CONDITIONAL_JUMP_MNEMONICS


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands"),
    (
        (b"\xf3\x48\x0f\x1e\xc8", "rdsspq", "rax"),
        (b"\xf3\x48\x0f\xae\xeb", "incsspq", "rbx"),
    ),
)
def test_exact_ssp_register_effects_are_store_free(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
) -> None:
    decoded = disassembly._decode_exact_instruction(
        disassembly._RawInstruction(0x26000, raw_bytes, mnemonic, operands)
    )
    result = classifier.classify_x86_memory_write_requirement(
        0x26000,
        raw_bytes,
        decoded.mnemonic,
        decoded.operands,
    )

    assert decoded.ssp_transform is not None
    assert result.decision == classifier.STORE_FREE
    assert result.reason == "known_no_destination_store"


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "normalized", "decision"),
    (
        (
            b"\xf3\x48\xab",
            "rep",
            "stos QWORD PTR es:[rdi],rax",
            "stosq",
            classifier.WRITE_CAPABLE,
        ),
        (
            b"\xf3\x48\xa7",
            "rep",
            "cmps QWORD PTR ds:[rsi],QWORD PTR es:[rdi]",
            "cmpsq",
            classifier.STORE_FREE,
        ),
        (
            b"\xf0\x49\x0f\xb1\x55\x00",
            "lock",
            "cmpxchg QWORD PTR [r13+0x0],rdx",
            "cmpxchg",
            classifier.WRITE_CAPABLE,
        ),
        (
            b"\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00",
            "cs",
            "nop WORD PTR [rax+rax*1+0x0]",
            "nop",
            classifier.STORE_FREE,
        ),
    ),
)
def test_prefixed_exact_operations_reach_semantic_classifier_policy(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    normalized: str,
    decision: str,
) -> None:
    decoded = disassembly._decode_exact_instruction(
        disassembly._RawInstruction(0x26000, raw_bytes, mnemonic, operands)
    )
    result = classifier.classify_x86_memory_write_requirement(
        decoded.address,
        decoded.raw_bytes,
        decoded.mnemonic,
        decoded.operands,
    )

    assert decoded.mnemonic == normalized
    assert result.decision == decision
