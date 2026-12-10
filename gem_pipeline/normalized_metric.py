"""Shared serialization-image contract for bounded producer metrics."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from types import MappingProxyType

import torch


BOOL_TENSOR_DTYPES = frozenset({"bool"})
INTEGER_TENSOR_DTYPES = frozenset({
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
})
FLOAT_TENSOR_DTYPES = frozenset({
    "float16",
    "bfloat16",
    "float32",
    "float64",
})
SUPPORTED_REAL_TENSOR_DTYPES = (
    BOOL_TENSOR_DTYPES | INTEGER_TENSOR_DTYPES | FLOAT_TENSOR_DTYPES
)
MAX_NORMALIZED_TENSOR_RANK = 64
INTEGER_TENSOR_DTYPE_BOUNDS: Mapping[str, tuple[int, int]] = MappingProxyType({
    "uint8": (0, 2**8 - 1),
    "uint16": (0, 2**16 - 1),
    "uint32": (0, 2**32 - 1),
    "uint64": (0, 2**64 - 1),
    "int8": (-(2**7), 2**7 - 1),
    "int16": (-(2**15), 2**15 - 1),
    "int32": (-(2**31), 2**31 - 1),
    "int64": (-(2**63), 2**63 - 1),
})
TENSOR_DTYPE_TO_TORCH: Mapping[str, torch.dtype] = MappingProxyType({
    "bool": torch.bool,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
})


def _canonical_json_sha256(value: object) -> str:
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "normalized metric must be finite canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def _require_exact_keys(
    value: Mapping[str, object],
    expected: set[str],
    label: str,
) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} keys mismatch")


def _require_supported_dtype(value: object, label: str) -> str:
    if type(value) is not str or value not in SUPPORTED_REAL_TENSOR_DTYPES:
        raise ValueError(f"{label} must name a supported real dtype")
    return value


def _validate_tensor_scalar_value(
    value: object,
    dtype: str,
    label: str,
) -> None:
    if dtype in BOOL_TENSOR_DTYPES:
        if type(value) is not bool:
            raise ValueError(f"{label} must be bool for dtype {dtype}")
        return
    if dtype in INTEGER_TENSOR_DTYPES:
        if type(value) is not int:
            raise ValueError(f"{label} must be an integer for dtype {dtype}")
        minimum, maximum = INTEGER_TENSOR_DTYPE_BOUNDS[dtype]
        if not minimum <= value <= maximum:
            raise ValueError(f"{label} is outside the dtype {dtype} range")
        return
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite float for dtype {dtype}")
    try:
        round_trip = torch.tensor(
            value,
            dtype=TENSOR_DTYPE_TO_TORCH[dtype],
            device="cpu",
        ).reshape(()).item()
    except (OverflowError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} must be exactly representable by dtype {dtype}") from exc
    if (
        type(round_trip) is not float
        or not math.isfinite(round_trip)
        or round_trip != value
        or (
            value == 0.0
            and math.copysign(1.0, round_trip) != math.copysign(1.0, value)
        )
    ):
        raise ValueError(
            f"{label} must be exactly representable by dtype {dtype}")


def validate_normalized_metric(
    value: object,
    label: str,
    *,
    max_tensor_elements: int,
) -> None:
    """Validate one primitive or bounded tensor metric declaration."""
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} has an invalid normalized metric shape")

    kind = value.get("kind")
    if kind == "tensor_scalar":
        _require_exact_keys(value, {"kind", "dtype", "value"}, label)
        dtype = _require_supported_dtype(value["dtype"], f"{label}.dtype")
        _validate_tensor_scalar_value(value["value"], dtype, f"{label}.value")
        return
    if kind != "tensor_digest":
        raise ValueError(f"{label}.kind is invalid")

    _require_exact_keys(
        value,
        {"kind", "dtype", "shape", "numel", "values_sha256"},
        label,
    )
    _require_supported_dtype(value["dtype"], f"{label}.dtype")
    shape = value["shape"]
    if not isinstance(shape, list) or not all(
        type(dimension) is int and dimension >= 0 for dimension in shape
    ):
        raise ValueError(f"{label}.shape must contain nonnegative integers")
    if len(shape) > MAX_NORMALIZED_TENSOR_RANK:
        raise ValueError(
            f"{label}.shape rank must not exceed "
            f"{MAX_NORMALIZED_TENSOR_RANK}")
    numel = value["numel"]
    if type(numel) is not int or numel < 2:
        raise ValueError(f"{label}.numel must be an integer >= 2")
    if numel > max_tensor_elements:
        raise ValueError(f"{label} metric exceeds the observation bound")
    if (math.prod(shape) if shape else 1) != numel:
        raise ValueError(f"{label}.shape does not match numel")
    digest = value["values_sha256"]
    if (
        type(digest) is not str
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError(
            f"{label}.values_sha256 must be a lowercase SHA-256 digest")


def normalize_metric_value(
    value: object,
    label: str,
    *,
    max_tensor_elements: int,
) -> object:
    """Normalize one metric while retaining only bounded tensor evidence."""
    if value is None:
        return None
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.layout != torch.strided:
            raise ValueError(f"{label} tensor must use strided layout")
        count = tensor.numel()
        if not (1 <= count <= max_tensor_elements):
            raise ValueError(
                f"{label} tensor must contain 1 to "
                f"{max_tensor_elements} elements")
        if count > 1 and tensor.dim() > MAX_NORMALIZED_TENSOR_RANK:
            raise ValueError(
                f"{label} tensor rank must not exceed "
                f"{MAX_NORMALIZED_TENSOR_RANK}")
        dtype = str(tensor.dtype).removeprefix("torch.")
        _require_supported_dtype(dtype, f"{label} tensor dtype")
        tensor = tensor.to(device="cpu").contiguous()
        if tensor.is_floating_point() and not bool(
            torch.isfinite(tensor).all().item()
        ):
            raise ValueError(f"{label} tensor must be finite")
        if count == 1:
            metric = {
                "kind": "tensor_scalar",
                "dtype": dtype,
                "value": tensor.reshape(()).item(),
            }
        else:
            shape = [int(dimension) for dimension in tensor.shape]
            metric = {
                "kind": "tensor_digest",
                "dtype": dtype,
                "shape": shape,
                "numel": count,
                "values_sha256": _canonical_json_sha256({
                    "dtype": dtype,
                    "shape": shape,
                    "values": tensor.tolist(),
                }),
            }
        validate_normalized_metric(
            metric, label, max_tensor_elements=max_tensor_elements)
        return metric
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(
        f"{label} must be finite numeric, bool, null, or a bounded tensor")
