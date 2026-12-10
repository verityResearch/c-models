"""Pure, non-authoritative x86-64 ordinary-stack transform algebra.

The decoder and runtime block index currently publish only fixed signed
``stack_delta`` values.  This module is the schema-independent prerequisite
for representing loader blocks that align RSP.  It deliberately does not
convert an aligned or register-restored RSP write into a fixed delta.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re


_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_GPR64_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
_GPR64_SET = frozenset(_GPR64_NAMES)


class RspTransformError(ValueError):
    """An instruction or value cannot support one exact checked transform."""


def _int64(value: int, label: str) -> None:
    if type(value) is not int or not _INT64_MIN <= value <= _INT64_MAX:
        raise ValueError(f"{label} must fit signed 64 bits")


def _checked_add(value: int, delta: int, label: str) -> int:
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise RspTransformError(f"{label} overflows positive uint64")
    return result


def _same_direction(left: int, right: int) -> bool:
    """Return whether collapsing two checked adds preserves their domain."""
    return left == 0 or right == 0 or (left < 0) == (right < 0)


def _composable_add(left: int, right: int) -> int | None:
    # Opposite-sign checked additions cannot be collapsed: cancellation would
    # admit inputs for which the first addition overflows.  Keep that sequence
    # unrepresented instead of weakening the transform's accepted domain.
    if not _same_direction(left, right):
        return None
    result = left + right
    if not _INT64_MIN <= result <= _INT64_MAX:
        return None
    return result


@dataclass(frozen=True, order=True, slots=True)
class ExactRspTransform:
    """One exact checked ``RSP`` transform expressible in the bounded algebra.

    ``fixed`` means ``rsp + post_add``.  ``align_down`` means
    ``((rsp + pre_add) & -alignment) + post_add``.  All additions are checked
    in order and the result must remain a positive uint64 stack pointer.
    """

    kind: str
    pre_add: int
    alignment: int
    post_add: int

    def __post_init__(self) -> None:
        if type(self.kind) is not str:
            raise ValueError("RSP transform kind must be an exact string")
        _int64(self.pre_add, "RSP transform pre-add")
        _int64(self.post_add, "RSP transform post-add")
        if self.kind == "fixed":
            if (
                self.pre_add != 0
                or type(self.alignment) is not int
                or self.alignment != 1
            ):
                raise ValueError("fixed RSP transform must be canonical")
            return
        if self.kind != "align_down":
            raise ValueError("RSP transform kind is unsupported")
        if (
            type(self.alignment) is not int
            or not 2 <= self.alignment <= 1 << 63
            or self.alignment & (self.alignment - 1)
        ):
            raise ValueError(
                "align-down RSP transform needs a power-of-two alignment"
            )

    @classmethod
    def fixed(cls, delta: int) -> ExactRspTransform:
        """Build the canonical fixed-add transform."""
        return cls("fixed", 0, 1, delta)

    @classmethod
    def align_down(
        cls,
        *,
        pre_add: int,
        alignment: int,
        post_add: int,
    ) -> ExactRspTransform:
        """Build one checked pre-add, align-down, post-add transform."""
        return cls("align_down", pre_add, alignment, post_add)

    @property
    def fixed_delta(self) -> int | None:
        """Return a fixed delta only when this transform truly is fixed."""
        self.__post_init__()
        return self.post_add if self.kind == "fixed" else None

    def canonical_payload(self) -> dict[str, object]:
        """Return a stable payload for future decoder/index schema binding."""
        self.__post_init__()
        return {
            "alignment": self.alignment,
            "kind": self.kind,
            "post_add": self.post_add,
            "pre_add": self.pre_add,
        }

    def apply(self, rsp: int) -> int:
        """Apply this transform with checked positive-uint64 arithmetic."""
        self.__post_init__()
        if type(rsp) is not int or not 0 < rsp <= _UINT64_MAX:
            raise RspTransformError("RSP must be a positive uint64")
        if self.kind == "fixed":
            return _checked_add(rsp, self.post_add, "fixed RSP transform")
        adjusted = _checked_add(
            rsp,
            self.pre_add,
            "RSP pre-alignment transform",
        )
        aligned = adjusted & -self.alignment
        if aligned == 0:
            raise RspTransformError(
                "RSP alignment produced a nonpositive stack pointer"
            )
        return _checked_add(
            aligned,
            self.post_add,
            "RSP post-alignment transform",
        )

    def then(
        self,
        following: ExactRspTransform | None,
    ) -> ExactRspTransform | None:
        """Compose checked transforms when one formula preserves exact domain.

        ``None`` denotes a dynamic/non-composable effect, including a register
        restore such as ``mov rsp,r13``.  Returning ``None`` is intentional:
        such an effect must never be recast as a fixed zero delta.
        """
        self.__post_init__()
        if type(following) is not ExactRspTransform:
            return None
        following.__post_init__()
        if self.kind == "fixed" and following.kind == "fixed":
            delta = _composable_add(self.post_add, following.post_add)
            return None if delta is None else ExactRspTransform.fixed(delta)
        if self.kind == "fixed" and following.kind == "align_down":
            pre_add = _composable_add(self.post_add, following.pre_add)
            if pre_add is None:
                return None
            return ExactRspTransform.align_down(
                pre_add=pre_add,
                alignment=following.alignment,
                post_add=following.post_add,
            )
        if self.kind == "align_down" and following.kind == "fixed":
            post_add = _composable_add(self.post_add, following.post_add)
            if post_add is None:
                return None
            return ExactRspTransform.align_down(
                pre_add=self.pre_add,
                alignment=self.alignment,
                post_add=post_add,
            )
        # Two alignments require a richer composition form to preserve both
        # checked intermediate domains.  Do not claim a fixed/affine result.
        return None


@dataclass(frozen=True, order=True, slots=True)
class ExactRegisterRspTransform:
    """One exact RSP transform whose base is a captured general register.

    This additive form is intentionally separate from ``ExactRspTransform``:
    a saved-register restore is not a delta from the current RSP.  The first
    supported source is the pinned loader's retained ``r13`` value.  Alignment
    and additions are applied to that captured value with the same checked
    arithmetic used by the ordinary-RSP algebra.
    """

    source_register: str
    pre_add: int
    alignment: int
    post_add: int

    def __post_init__(self) -> None:
        if type(self.source_register) is not str or self.source_register != "r13":
            raise ValueError("register RSP transform source is unsupported")
        _int64(self.pre_add, "register RSP transform pre-add")
        _int64(self.post_add, "register RSP transform post-add")
        if (
            type(self.alignment) is not int
            or not 1 <= self.alignment <= 1 << 63
            or self.alignment & (self.alignment - 1)
        ):
            raise ValueError(
                "register RSP transform needs a bounded power-of-two alignment"
            )
        if self.alignment == 1 and self.pre_add != 0:
            raise ValueError("unaligned register RSP transform must be canonical")

    @classmethod
    def restore(cls, source_register: str) -> ExactRegisterRspTransform:
        """Build an exact ``RSP = captured_register`` transform."""
        return cls(source_register, 0, 1, 0)

    @property
    def kind(self) -> str:
        """Return the stable schema label without obscuring the source."""
        self.__post_init__()
        return (
            "register_restore"
            if self.alignment == 1
            else "register_align_down"
        )

    def canonical_payload(self) -> dict[str, object]:
        """Return the exact additive register-source schema payload."""
        self.__post_init__()
        return {
            "alignment": self.alignment,
            "kind": self.kind,
            "post_add": self.post_add,
            "pre_add": self.pre_add,
            "source_register": self.source_register,
        }

    def apply(self, source_value: int) -> int:
        """Apply the transform to the separately captured source register."""
        self.__post_init__()
        if type(source_value) is not int or not 0 < source_value <= _UINT64_MAX:
            raise RspTransformError(
                "register RSP transform source must be a positive uint64"
            )
        if self.alignment == 1:
            return _checked_add(
                source_value,
                self.post_add,
                "register RSP restore",
            )
        adjusted = _checked_add(
            source_value,
            self.pre_add,
            "register RSP pre-alignment transform",
        )
        aligned = adjusted & -self.alignment
        if aligned == 0:
            raise RspTransformError(
                "register RSP alignment produced a nonpositive stack pointer"
            )
        return _checked_add(
            aligned,
            self.post_add,
            "register RSP post-alignment transform",
        )

    def then(
        self,
        following: ExactRspTransform | None,
    ) -> ExactRegisterRspTransform | None:
        """Compose one ordinary-RSP transform without losing the source."""
        self.__post_init__()
        if type(following) is not ExactRspTransform:
            return None
        following.__post_init__()
        if following.kind == "fixed":
            post_add = _composable_add(self.post_add, following.post_add)
            return None if post_add is None else ExactRegisterRspTransform(
                self.source_register,
                self.pre_add,
                self.alignment,
                post_add,
            )
        if self.alignment != 1:
            return None
        pre_add = _composable_add(self.post_add, following.pre_add)
        if pre_add is None:
            return None
        return ExactRegisterRspTransform(
            self.source_register,
            pre_add,
            following.alignment,
            following.post_add,
        )


@dataclass(frozen=True, order=True, slots=True)
class ExactDynamicRspTransform:
    """One exact non-fixed RSP effect selected from held x86-64 bytes.

    ``register_add`` sets ``RSP = register + displacement``.  ``rsp_sub``
    sets ``RSP = RSP - register``.  ``memory_load`` sets RSP to the separately
    observed 64-bit word at ``register + displacement``.  The latter never
    treats a computed address as evidence for the word stored there.
    """

    kind: str
    source_register: str
    displacement: int

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in {
            "memory_load", "register_add", "rsp_sub",
        }:
            raise ValueError("dynamic RSP transform kind is unsupported")
        if (
            type(self.source_register) is not str
            or self.source_register not in _GPR64_SET
            or self.source_register == "rsp"
        ):
            raise ValueError("dynamic RSP source register is unsupported")
        _int64(self.displacement, "dynamic RSP displacement")
        if self.kind == "rsp_sub" and self.displacement != 0:
            raise ValueError("RSP subtraction transform must be canonical")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "displacement": self.displacement,
            "kind": self.kind,
            "source_register": self.source_register,
        }

    def source_address(self, registers: Mapping[str, int]) -> int | None:
        """Return the checked memory source address, when this is a load."""
        self.__post_init__()
        if self.kind != "memory_load":
            return None
        source = _register_value(registers, self.source_register)
        return _checked_add(
            source,
            self.displacement,
            "dynamic RSP memory address",
        )

    def apply(
        self,
        rsp: int,
        registers: Mapping[str, int],
        *,
        memory_value: int | None = None,
    ) -> int:
        """Apply the effect using separately captured register/memory state."""
        self.__post_init__()
        if type(rsp) is not int or not 0 < rsp <= _UINT64_MAX:
            raise RspTransformError("RSP must be a positive uint64")
        source = _register_value(registers, self.source_register)
        if self.kind == "register_add":
            return _checked_add(
                source,
                self.displacement,
                "dynamic RSP register transform",
            )
        if self.kind == "rsp_sub":
            if source >= rsp:
                raise RspTransformError(
                    "dynamic RSP subtraction produced a nonpositive value"
                )
            return rsp - source
        if type(memory_value) is not int or not 0 < memory_value <= _UINT64_MAX:
            raise RspTransformError(
                "dynamic RSP memory load needs an observed positive uint64 word"
            )
        return memory_value


@dataclass(frozen=True, order=True, slots=True)
class ExactSspTransform:
    """One exact CET SSP read or register-counted increment effect."""

    kind: str
    register: str

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in {
            "increment_register", "read_register",
        }:
            raise ValueError("SSP transform kind is unsupported")
        if type(self.register) is not str or self.register not in _GPR64_SET:
            raise ValueError("SSP transform register is unsupported")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {"kind": self.kind, "register": self.register}

    def apply(self, ssp: int, register_value: int) -> int:
        """Apply the SSP effect to separately observed exact inputs."""
        self.__post_init__()
        if type(ssp) is not int or not 0 < ssp <= _UINT64_MAX:
            raise RspTransformError("SSP must be a positive uint64")
        if type(register_value) is not int or not 0 <= register_value <= _UINT64_MAX:
            raise RspTransformError("SSP transform register must be uint64")
        if self.kind == "read_register":
            return ssp
        return _checked_add(
            ssp,
            (register_value & 0xFF) * 8,
            "register-counted SSP increment",
        )


def _register_value(registers: Mapping[str, int], name: str) -> int:
    if type(registers) is not dict:
        raise RspTransformError("dynamic RSP registers must be one mapping")
    value = registers.get(name)
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise RspTransformError(
            f"dynamic RSP register {name} must be an observed uint64"
        )
    return value


def _rendered_operands(operands: str, label: str) -> list[str]:
    if type(operands) is not str or len(operands) > 4_096:
        raise RspTransformError(f"rendered {label} operands disagree")
    return [part.strip().casefold() for part in operands.split(",")]


def decode_raw_rsp_effect(
    raw_bytes: bytes,
    *,
    mnemonic: str,
    operands: str,
) -> (
    ExactRspTransform
    | ExactRegisterRspTransform
    | ExactDynamicRspTransform
    | None
):
    """Decode one selected exact-byte RSP effect, or return ``None``.

    The bounded forms are the dynamic instructions present in the held
    five-object startup transcript.  Rendered text is corroborative only;
    exact bytes select every register and displacement.
    """
    if type(raw_bytes) is not bytes:
        raise RspTransformError("raw RSP effect encoding must be exact bytes")
    folded = (
        mnemonic.casefold()
        if type(mnemonic) is str and len(mnemonic) <= 64
        else ""
    )

    if raw_bytes == b"\xc9":
        if (
            folded not in {"leave", "leaveq"}
            or type(operands) is not str
            or operands.strip()
        ):
            raise RspTransformError("rendered LEAVE effect disagrees with raw bytes")
        return ExactDynamicRspTransform("register_add", "rbp", 8)

    if (
        len(raw_bytes) == 4
        and raw_bytes[:3] == b"\x48\x8d\x65"
    ):
        displacement = int.from_bytes(raw_bytes[3:], "little", signed=True)
        if folded != "lea" or _rendered_operands(operands, "RSP LEA") != [
            "rsp", f"[rbp{displacement:+#x}]"
        ]:
            raise RspTransformError("rendered RSP LEA disagrees with raw bytes")
        return ExactDynamicRspTransform("register_add", "rbp", displacement)

    if (
        len(raw_bytes) == 3
        and raw_bytes[0] in {0x48, 0x4C}
        and raw_bytes[1] == 0x29
        and raw_bytes[2] >> 6 == 3
        and raw_bytes[2] & 7 == 4
    ):
        register_index = ((raw_bytes[2] >> 3) & 7) + (
            8 if raw_bytes[0] & 4 else 0
        )
        register = _GPR64_NAMES[register_index]
        if register == "rsp":
            raise RspTransformError("RSP subtraction source is unsupported")
        if folded != "sub" or _rendered_operands(operands, "RSP SUB") != [
            "rsp", register
        ]:
            raise RspTransformError("rendered RSP SUB disagrees with raw bytes")
        return ExactDynamicRspTransform("rsp_sub", register, 0)

    if (
        len(raw_bytes) == 3
        and raw_bytes[0] in {0x48, 0x4C}
        and raw_bytes[1] == 0x89
        and raw_bytes[2] >> 6 == 3
        and raw_bytes[2] & 7 == 4
    ):
        register_index = ((raw_bytes[2] >> 3) & 7) + (
            8 if raw_bytes[0] & 4 else 0
        )
        register = _GPR64_NAMES[register_index]
        if register == "rsp":
            return None
        if folded != "mov" or _rendered_operands(operands, "RSP restore") != [
            "rsp", register
        ]:
            raise RspTransformError("rendered RSP restore disagrees with raw bytes")
        if register == "r13":
            return ExactRegisterRspTransform.restore("r13")
        return ExactDynamicRspTransform("register_add", register, 0)

    if (
        len(raw_bytes) in {4, 7}
        and raw_bytes[:2] == b"\x48\x8b"
        and raw_bytes[2] in {0x65, 0xA5}
        and len(raw_bytes) == (4 if raw_bytes[2] == 0x65 else 7)
    ):
        displacement = int.from_bytes(raw_bytes[3:], "little", signed=True)
        expected_source = f"qword ptr [rbp{displacement:+#x}]"
        if folded != "mov" or _rendered_operands(operands, "RSP load") != [
            "rsp", expected_source
        ]:
            raise RspTransformError("rendered RSP load disagrees with raw bytes")
        return ExactDynamicRspTransform("memory_load", "rbp", displacement)

    if (
        len(raw_bytes) in {4, 7}
        and raw_bytes[:3] in {b"\x48\x83\xe4", b"\x48\x81\xe4"}
    ):
        return decode_raw_rsp_and(
            raw_bytes,
            mnemonic=mnemonic,
            operands=operands,
        )
    return None


def decode_raw_ssp_effect(
    raw_bytes: bytes,
    *,
    mnemonic: str,
    operands: str,
) -> ExactSspTransform | None:
    """Decode held register-direct RDSSPQ/INCSSPQ bytes exactly."""
    if type(raw_bytes) is not bytes:
        raise RspTransformError("raw SSP effect encoding must be exact bytes")
    if (
        len(raw_bytes) != 5
        or raw_bytes[0] != 0xF3
        or raw_bytes[1] not in {0x48, 0x49}
        or raw_bytes[2] != 0x0F
        or raw_bytes[4] >> 6 != 3
    ):
        return None
    extension = (raw_bytes[4] >> 3) & 7
    if (raw_bytes[3], extension) not in {(0x1E, 1), (0xAE, 5)}:
        return None
    register_index = (raw_bytes[4] & 7) + (
        8 if raw_bytes[1] & 1 else 0
    )
    register = _GPR64_NAMES[register_index]
    expected_mnemonic = "rdsspq" if raw_bytes[3] == 0x1E else "incsspq"
    if (
        type(mnemonic) is not str
        or len(mnemonic) > 64
        or mnemonic.casefold() != expected_mnemonic
        or _rendered_operands(operands, "SSP effect") != [register]
    ):
        raise RspTransformError("rendered SSP effect disagrees with raw bytes")
    return ExactSspTransform(
        "read_register" if expected_mnemonic == "rdsspq" else "increment_register",
        register,
    )


def decode_raw_rsp_and(
    raw_bytes: bytes,
    *,
    mnemonic: str,
    operands: str,
) -> ExactRspTransform:
    """Validate exact ``AND rsp,-2**n`` bytes and rendered Intel operands.

    Accepted encodings are ``REX.W 83 /4 ib`` and ``REX.W 81 /4 id`` with a
    register-direct RSP ModRM.  The immediate is sign-extended by x86-64 and
    must be the negative of a power-of-two alignment of at least two.
    """
    if type(raw_bytes) is not bytes:
        raise RspTransformError("raw RSP AND encoding must be exact bytes")
    if type(mnemonic) is not str or mnemonic.casefold() != "and":
        raise RspTransformError("rendered RSP alignment mnemonic disagrees")
    if type(operands) is not str:
        raise RspTransformError("rendered RSP alignment operands disagree")
    if (
        len(raw_bytes) == 4
        and raw_bytes[:3] == b"\x48\x83\xe4"
    ):
        immediate_bytes = raw_bytes[3:]
    elif (
        len(raw_bytes) == 7
        and raw_bytes[:3] == b"\x48\x81\xe4"
    ):
        immediate_bytes = raw_bytes[3:]
    else:
        raise RspTransformError("unsupported raw RSP AND encoding")
    immediate = int.from_bytes(immediate_bytes, "little", signed=True)
    alignment = -immediate
    if (
        immediate >= 0
        or alignment < 2
        or alignment & (alignment - 1)
    ):
        raise RspTransformError(
            "raw RSP AND mask is not a negative power-of-two alignment"
        )

    parts = [part.strip().casefold() for part in operands.split(",")]
    if len(parts) != 2 or parts[0] != "rsp":
        raise RspTransformError("rendered RSP alignment operands disagree")
    if re.fullmatch(r"-?(?:0x[0-9a-f]+|[0-9]+)", parts[1]) is None:
        raise RspTransformError("rendered RSP alignment mask is malformed")
    try:
        rendered = int(parts[1], 0)
    except ValueError as exc:
        raise RspTransformError(
            "rendered RSP alignment mask is malformed"
        ) from exc
    expected_unsigned = (-alignment) & _UINT64_MAX
    if rendered not in {-alignment, expected_unsigned}:
        raise RspTransformError(
            "rendered RSP alignment mask disagrees with raw bytes"
        )
    return ExactRspTransform.align_down(
        pre_add=0,
        alignment=alignment,
        post_add=0,
    )


def decode_raw_rsp_register_restore(
    raw_bytes: bytes,
    *,
    mnemonic: str,
    operands: str,
) -> ExactRegisterRspTransform:
    """Validate the pinned loader's exact ``mov rsp,r13`` instruction."""
    if type(raw_bytes) is not bytes or raw_bytes != b"\x4c\x89\xec":
        raise RspTransformError("unsupported raw RSP register-restore encoding")
    if type(mnemonic) is not str or mnemonic.casefold() != "mov":
        raise RspTransformError("rendered RSP register-restore mnemonic disagrees")
    if type(operands) is not str:
        raise RspTransformError("rendered RSP register-restore operands disagree")
    parts = [part.strip().casefold() for part in operands.split(",")]
    if parts != ["rsp", "r13"]:
        raise RspTransformError("rendered RSP register-restore operands disagree")
    return ExactRegisterRspTransform.restore("r13")


def classify_dynamic_rsp_write(mnemonic: str, operands: str) -> str | None:
    """Name register/frame restores that cannot be a fixed stack delta."""
    if type(mnemonic) is not str or type(operands) is not str:
        raise RspTransformError("RSP write rendering must be exact text")
    folded = mnemonic.casefold()
    first = operands.split(",", 1)[0].strip().casefold()
    if folded in {"leave", "leaveq"}:
        return "frame_restore"
    if folded in {"mov", "movabs", "movsx", "movsxd", "movzx"} and first in {
        "rsp",
        "esp",
        "sp",
        "spl",
    }:
        return "register_restore"
    return None
