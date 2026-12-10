"""Exact x86-64 ordinary-stack transform contract tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from src.verification import forward_edge_disassembly as disassembly
from src.verification.forward_edge_disassembly import ManifestError
from src.verification.forward_edge_rsp_transform import (
    ExactDynamicRspTransform,
    ExactRegisterRspTransform,
    ExactRspTransform,
    ExactSspTransform,
    RspTransformError,
    classify_dynamic_rsp_write,
    decode_raw_rsp_and,
    decode_raw_rsp_effect,
    decode_raw_rsp_register_restore,
    decode_raw_ssp_effect,
)


UINT64_MAX = (1 << 64) - 1


def test_fixed_and_aligned_transforms_apply_exact_checked_formula() -> None:
    fixed = ExactRspTransform.fixed(-8)
    aligned = ExactRspTransform.align_down(
        pre_add=8,
        alignment=16,
        post_add=-24,
    )

    assert fixed.fixed_delta == -8
    assert fixed.apply(0x1008) == 0x1000
    assert aligned.fixed_delta is None
    assert aligned.apply(0x1007) == 0xFE8
    assert aligned.canonical_payload() == {
        "alignment": 16,
        "kind": "align_down",
        "post_add": -24,
        "pre_add": 8,
    }


@pytest.mark.parametrize("alignment", [True, 0, 1, 3, (1 << 63) + 1])
def test_alignment_must_be_a_bounded_power_of_two(alignment: int) -> None:
    with pytest.raises(ValueError, match="power-of-two alignment"):
        ExactRspTransform.align_down(
            pre_add=0,
            alignment=alignment,
            post_add=0,
        )


def test_current_pinned_ld_1f56f_rsp_alignment_decodes_from_exact_bytes() -> None:
    # Current pinned ld-linux-x86-64.so.2 at object-relative 0x1f56f:
    #   48 83 e4 f0    and rsp,0xfffffffffffffff0
    transform = decode_raw_rsp_and(
        b"\x48\x83\xe4\xf0",
        mnemonic="and",
        operands="rsp,0xfffffffffffffff0",
    )

    assert transform == ExactRspTransform.align_down(
        pre_add=0,
        alignment=16,
        post_add=0,
    )
    assert transform.apply(0x100F) == 0x1000


def test_pinned_loader_register_restore_composes_without_becoming_a_delta() -> None:
    # Current pinned ld-linux-x86-64.so.2 has exact ``mov rsp,r13`` rows at
    # object-relative 0x1f57b and 0x1f5a7.  The first is followed by an RSP
    # alignment and CALL push; the second jumps to the application root.
    restored = decode_raw_rsp_register_restore(
        b"\x4c\x89\xec",
        mnemonic="mov",
        operands="rsp,r13",
    )
    aligned_call = restored.then(
        ExactRspTransform.align_down(
            pre_add=0,
            alignment=16,
            post_add=0,
        )
    )
    assert aligned_call is not None
    aligned_call = aligned_call.then(ExactRspTransform.fixed(-8))

    assert restored == ExactRegisterRspTransform.restore("r13")
    assert restored.kind == "register_restore"
    assert restored.apply(0x1007) == 0x1007
    assert restored.canonical_payload() == {
        "alignment": 1,
        "kind": "register_restore",
        "post_add": 0,
        "pre_add": 0,
        "source_register": "r13",
    }
    assert aligned_call == ExactRegisterRspTransform(
        "r13",
        0,
        16,
        -8,
    )
    assert aligned_call.kind == "register_align_down"
    assert aligned_call.apply(0x1007) == 0xFF8


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "message"),
    [
        (b"\x49\x89\xec", "mov", "rsp,r13", "unsupported raw"),
        (b"\x4c\x89\xec", "mov", "rsp,r12", "operands disagree"),
        (b"\x4c\x89\xec", "lea", "rsp,r13", "mnemonic disagrees"),
        (b"\x4c\x89\xec\x90", "mov", "rsp,r13", "unsupported raw"),
    ],
)
def test_register_restore_requires_exact_pinned_bytes_and_rendering(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    message: str,
) -> None:
    with pytest.raises(RspTransformError, match=message):
        decode_raw_rsp_register_restore(
            raw_bytes,
            mnemonic=mnemonic,
            operands=operands,
        )


def test_register_restore_arithmetic_and_composition_fail_closed() -> None:
    restored = ExactRegisterRspTransform.restore("r13")
    aligned = ExactRegisterRspTransform("r13", 0, 16, 0)

    with pytest.raises(ValueError, match="source is unsupported"):
        ExactRegisterRspTransform.restore("r12")
    with pytest.raises(ValueError, match="must be canonical"):
        ExactRegisterRspTransform("r13", 8, 1, 0)
    with pytest.raises(RspTransformError, match="positive uint64"):
        restored.apply(0)
    with pytest.raises(RspTransformError, match="post-alignment.*overflows"):
        ExactRegisterRspTransform("r13", 0, 16, 32).apply(UINT64_MAX)
    assert restored.then(ExactRspTransform.fixed(8)) is not None
    assert restored.then(ExactRspTransform.fixed(-8)) is not None
    assert restored.then(None) is None
    assert aligned.then(
        ExactRspTransform.align_down(pre_add=0, alignment=32, post_add=0)
    ) is None


def test_rsp_and_accepts_sign_extended_imm32_and_signed_rendering() -> None:
    assert decode_raw_rsp_and(
        b"\x48\x81\xe4\x00\x00\x00\x80",
        mnemonic="AND",
        operands="rsp,-0x80000000",
    ).alignment == 1 << 31


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "message"),
    [
        (
            b"\x48\x83\xe4\xf0",
            "and",
            "rsp,0xffffffffffffffe0",
            "disagrees with raw bytes",
        ),
        (
            b"\x48\x83\xe4\xf0",
            "sub",
            "rsp,0x10",
            "mnemonic disagrees",
        ),
        (
            b"\x49\x83\xe4\xf0",
            "and",
            "rsp,0xfffffffffffffff0",
            "unsupported raw",
        ),
        (
            b"\x48\x83\xec\xf0",
            "and",
            "rsp,0xfffffffffffffff0",
            "unsupported raw",
        ),
        (
            b"\x48\x83\xe4\xf1",
            "and",
            "rsp,0xfffffffffffffff1",
            "negative power-of-two",
        ),
        (
            b"\x48\x83\xe4\x10",
            "and",
            "rsp,0x10",
            "negative power-of-two",
        ),
        (
            b"\x48\x83\xe4\xf0\x90",
            "and",
            "rsp,0xfffffffffffffff0",
            "unsupported raw",
        ),
        (
            b"\x48\x83\xe4\xf0",
            "and",
            "rsp,010",
            "mask is malformed",
        ),
        (
            b"\x48\x83\xe4\xf0",
            "and",
            "rsp," + "1" * 5000,
            "mask is malformed",
        ),
    ],
)
def test_rsp_and_raw_rendering_disagreement_and_mutations_fail_closed(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    message: str,
) -> None:
    with pytest.raises(RspTransformError, match=message):
        decode_raw_rsp_and(
            raw_bytes,
            mnemonic=mnemonic,
            operands=operands,
        )


def test_checked_transform_arithmetic_rejects_underflow_and_overflow() -> None:
    with pytest.raises(RspTransformError, match="overflows positive uint64"):
        ExactRspTransform.fixed(1).apply(UINT64_MAX)
    with pytest.raises(RspTransformError, match="overflows positive uint64"):
        ExactRspTransform.fixed(-2).apply(1)
    with pytest.raises(RspTransformError, match="pre-alignment.*overflows"):
        ExactRspTransform.align_down(
            pre_add=1,
            alignment=16,
            post_add=0,
        ).apply(UINT64_MAX)
    with pytest.raises(RspTransformError, match="nonpositive"):
        ExactRspTransform.align_down(
            pre_add=0,
            alignment=16,
            post_add=0,
        ).apply(8)


def test_composition_preserves_fixed_and_single_alignment_formulas() -> None:
    fixed = ExactRspTransform.fixed(-8).then(ExactRspTransform.fixed(-16))
    pre_aligned = ExactRspTransform.fixed(8).then(
        ExactRspTransform.align_down(
            pre_add=8,
            alignment=16,
            post_add=-16,
        )
    )
    post_aligned = ExactRspTransform.align_down(
        pre_add=8,
        alignment=16,
        post_add=-16,
    ).then(ExactRspTransform.fixed(-8))

    assert fixed == ExactRspTransform.fixed(-24)
    assert pre_aligned == ExactRspTransform.align_down(
        pre_add=16,
        alignment=16,
        post_add=-16,
    )
    assert post_aligned == ExactRspTransform.align_down(
        pre_add=8,
        alignment=16,
        post_add=-24,
    )
    assert fixed is not None and fixed.apply(0x1020) == 0x1008
    assert pre_aligned is not None and pre_aligned.apply(0x1001) == 0x1000
    assert post_aligned is not None and post_aligned.apply(0x1017) == 0xFF8


def test_noncomposable_or_dynamic_transforms_never_become_fixed() -> None:
    aligned = ExactRspTransform.align_down(
        pre_add=0,
        alignment=16,
        post_add=0,
    )

    # Collapsing opposite checked adds would widen the accepted input domain.
    assert ExactRspTransform.fixed(8).then(ExactRspTransform.fixed(-8)) is None
    assert aligned.then(aligned) is None
    assert aligned.then(None) is None
    assert classify_dynamic_rsp_write("mov", "rsp,r13") == "register_restore"
    assert classify_dynamic_rsp_write("leave", "") == "frame_restore"
    assert classify_dynamic_rsp_write("mov", "rax,rsp") is None


def test_frozen_and_bypass_mutated_transforms_are_revalidated_on_use() -> None:
    transform = ExactRspTransform.fixed(-8)
    with pytest.raises(FrozenInstanceError):
        transform.post_add = 0  # type: ignore[misc]

    object.__setattr__(transform, "alignment", 16)
    with pytest.raises(ValueError, match="fixed.*canonical"):
        transform.apply(0x1000)
    with pytest.raises(ValueError, match="fixed.*canonical"):
        transform.canonical_payload()
    with pytest.raises(ValueError, match="fixed.*canonical"):
        _ = transform.fixed_delta


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "message"),
    [
        (
            b"\x48\x83\xe4\xf0",
            "and",
            "rsp,0xfffffffffffffff0",
            "non-fixed stack-pointer transform",
        ),
        (
            b"\x48\x83\xe4\xf0",
            "and",
            "rsp,0xffffffffffffffe0",
            "stack-pointer alignment disagrees",
        ),
        (
            b"\x4c\x89\xec",
            "mov",
            "rsp,r13",
            "dynamic stack-pointer write.*register_restore",
        ),
        (b"\xc9", "leave", "", "dynamic stack instruction"),
    ],
)
def test_exact_decoder_publishes_byte_selected_effect_without_fixed_delta(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    message: str,
) -> None:
    raw = disassembly._RawInstruction(
        0x1F56F,
        raw_bytes,
        mnemonic,
        operands,
    )

    if "disagrees" in message:
        with pytest.raises(ManifestError, match="effect disagrees with bytes"):
            disassembly._decode_exact_instruction(raw)
        return
    decoded = disassembly._decode_exact_instruction(raw)
    assert decoded.stack_delta == 0
    assert decoded.rsp_transform is not None
    assert decoded.ssp_transform is None


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "expected"),
    [
        (
            b"\xc9",
            "leave",
            "",
            ExactDynamicRspTransform("register_add", "rbp", 8),
        ),
        (
            b"\x48\x8d\x65\xd8",
            "lea",
            "rsp,[rbp-0x28]",
            ExactDynamicRspTransform("register_add", "rbp", -40),
        ),
        (
            b"\x48\x29\xcc",
            "sub",
            "rsp,rcx",
            ExactDynamicRspTransform("rsp_sub", "rcx", 0),
        ),
        (
            b"\x4c\x89\xc4",
            "mov",
            "rsp,r8",
            ExactDynamicRspTransform("register_add", "r8", 0),
        ),
        (
            b"\x48\x8b\xa5\xd8\xfe\xff\xff",
            "mov",
            "rsp,QWORD PTR [rbp-0x128]",
            ExactDynamicRspTransform("memory_load", "rbp", -0x128),
        ),
        (
            b"\x48\x8b\x65\xa8",
            "mov",
            "rsp,QWORD PTR [rbp-0x58]",
            ExactDynamicRspTransform("memory_load", "rbp", -0x58),
        ),
    ],
)
def test_held_dynamic_rsp_forms_decode_from_bytes(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    expected: ExactDynamicRspTransform,
) -> None:
    transform = decode_raw_rsp_effect(
        raw_bytes,
        mnemonic=mnemonic,
        operands=operands,
    )
    assert transform == expected


def test_dynamic_rsp_effects_require_separately_observed_inputs() -> None:
    frame = ExactDynamicRspTransform("register_add", "rbp", -0x28)
    subtract = ExactDynamicRspTransform("rsp_sub", "rax", 0)
    load = ExactDynamicRspTransform("memory_load", "rbp", -0x58)

    assert frame.apply(0x2000, {"rbp": 0x1800}) == 0x17D8
    assert subtract.apply(0x2000, {"rax": 0x80}) == 0x1F80
    assert load.source_address({"rbp": 0x1800}) == 0x17A8
    assert load.apply(
        0x2000,
        {"rbp": 0x1800},
        memory_value=0x2400,
    ) == 0x2400
    with pytest.raises(RspTransformError, match="observed positive uint64 word"):
        load.apply(0x2000, {"rbp": 0x1800})
    with pytest.raises(RspTransformError, match="register rax"):
        subtract.apply(0x2000, {})
    with pytest.raises(RspTransformError, match="nonpositive"):
        subtract.apply(0x80, {"rax": 0x80})


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands", "expected"),
    [
        (
            b"\xf3\x48\x0f\x1e\xc8",
            "rdsspq",
            "rax",
            ExactSspTransform("read_register", "rax"),
        ),
        (
            b"\xf3\x48\x0f\xae\xeb",
            "incsspq",
            "rbx",
            ExactSspTransform("increment_register", "rbx"),
        ),
    ],
)
def test_held_cet_effects_decode_without_forging_fixed_ssp_delta(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
    expected: ExactSspTransform,
) -> None:
    transform = decode_raw_ssp_effect(
        raw_bytes,
        mnemonic=mnemonic,
        operands=operands,
    )
    decoded = disassembly._decode_exact_instruction(
        disassembly._RawInstruction(0x26000, raw_bytes, mnemonic, operands)
    )

    assert transform == expected
    assert decoded.ssp_transform == expected
    assert decoded.rsp_transform is None
    assert decoded.stack_delta == 0
    assert expected.apply(0x1000, 3) == (
        0x1000 if expected.kind == "read_register" else 0x1018
    )


@pytest.mark.parametrize(
    ("raw_bytes", "mnemonic", "operands"),
    [
        (b"\x48\x8d\x65\xd8", "lea", "rsp,[rbp-0x18]"),
        (b"\x48\x29\xd4", "sub", "rsp,rax"),
        (b"\xf3\x48\x0f\xae\xeb", "incsspq", "rax"),
        (b"\xf3\x48\x0f\x1e\xc8", "incsspq", "rax"),
    ],
)
def test_dynamic_effect_rendering_disagreement_fails_closed(
    raw_bytes: bytes,
    mnemonic: str,
    operands: str,
) -> None:
    raw = disassembly._RawInstruction(0x26000, raw_bytes, mnemonic, operands)
    with pytest.raises(ManifestError, match="effect disagrees with bytes"):
        disassembly._decode_exact_instruction(raw)
