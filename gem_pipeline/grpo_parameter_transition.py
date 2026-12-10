"""Bounded endpoint-only GRPO parameter-state comparison."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from typing import Any

import torch


GRPO_PARAMETER_NONIDENTITY_CONTRACT = "grpo-parameter-nonidentity-v1"
_COMPARISON_CHUNK_ELEMENTS = 1024 * 1024


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _state_keys(value: object, label: str) -> list[str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} must be a nonempty mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must all be strings")
    return sorted(value)


def _comparable_tensor(value: object, label: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise ValueError(f"{label} must be a tensor")
    if value.layout != torch.strided:
        raise ValueError(f"{label} layout must be torch.strided")
    if not value.is_contiguous():
        raise ValueError(f"{label} must be contiguous")
    return value.detach().view(-1)


def canonical_grpo_parameter_state_transition(
    parent_state: Mapping[str, object],
    output_state: Mapping[str, object],
    *,
    label: str,
) -> dict[str, Any]:
    """Require and summarize numerical nonidentity between exact endpoints.

    Comparison copies at most one bounded tensor chunk per endpoint to CPU at
    a time. It authenticates only endpoint nonidentity, not execution or
    causality.
    """
    parent_keys = _state_keys(parent_state, f"{label} parent state")
    output_keys = _state_keys(output_state, f"{label} output state")
    if parent_keys != output_keys:
        missing = sorted(set(parent_keys) - set(output_keys))
        extra = sorted(set(output_keys) - set(parent_keys))
        raise ValueError(
            f"{label} state keys mismatch: missing={missing!r}, "
            f"extra={extra!r}")

    tensor_count = len(parent_keys)
    element_count = 0
    changed_element_count = 0
    changed_tensor_names: list[str] = []
    for name in parent_keys:
        parent_value = parent_state[name]
        output_value = output_state[name]
        if not torch.is_tensor(parent_value):
            raise ValueError(f"{label} parent state {name!r} must be a tensor")
        if not torch.is_tensor(output_value):
            raise ValueError(f"{label} output state {name!r} must be a tensor")
        if tuple(parent_value.shape) != tuple(output_value.shape):
            raise ValueError(f"{label} state {name!r} shape mismatch")
        if parent_value.dtype != output_value.dtype:
            raise ValueError(f"{label} state {name!r} dtype mismatch")
        if parent_value.layout != output_value.layout:
            raise ValueError(f"{label} state {name!r} layout mismatch")

        parent_flat = _comparable_tensor(
            parent_value, f"{label} parent state {name!r}")
        output_flat = _comparable_tensor(
            output_value, f"{label} output state {name!r}")
        element_count += parent_flat.numel()
        tensor_changed_elements = 0
        try:
            for offset in range(
                0, parent_flat.numel(), _COMPARISON_CHUNK_ELEMENTS,
            ):
                stop = min(
                    offset + _COMPARISON_CHUNK_ELEMENTS,
                    parent_flat.numel(),
                )
                parent_chunk = parent_flat[offset:stop].to(
                    device="cpu").contiguous()
                output_chunk = output_flat[offset:stop].to(
                    device="cpu").contiguous()
                if parent_chunk.is_floating_point() or parent_chunk.is_complex():
                    if not bool(torch.isfinite(parent_chunk).all().item()):
                        raise ValueError(
                            f"{label} parent state {name!r} contains "
                            "non-finite values")
                    if not bool(torch.isfinite(output_chunk).all().item()):
                        raise ValueError(
                            f"{label} output state {name!r} contains "
                            "non-finite values")
                tensor_changed_elements += int(torch.count_nonzero(
                    torch.ne(parent_chunk, output_chunk)).item())
        except ValueError:
            raise
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{label} state {name!r} comparison failed: {exc}") from exc
        if tensor_changed_elements:
            changed_tensor_names.append(name)
            changed_element_count += tensor_changed_elements

    if changed_element_count == 0:
        raise ValueError(
            f"{label}: GRPO output parameter state is numerically identical "
            "to its exact parent")
    return {
        "contract": GRPO_PARAMETER_NONIDENTITY_CONTRACT,
        "comparison_device": "cpu",
        "tensor_count": tensor_count,
        "element_count": element_count,
        "changed_tensor_count": len(changed_tensor_names),
        "changed_element_count": changed_element_count,
        "changed_tensor_names_sha256": _canonical_json_sha256(
            changed_tensor_names),
        "parent_output_numerically_identical": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "causal_process_attested": False,
        "cross_device_parity_attested": False,
    }
