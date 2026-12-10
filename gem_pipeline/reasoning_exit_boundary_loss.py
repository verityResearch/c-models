"""Experiment-only ordinary and boundary-v1 response SFT objectives.

The ordinary production trainer deliberately does not import this module.
Passing ``boundary_multiplier=None`` is the default-off ordinary response-only
objective.  A numeric multiplier enables the frozen boundary-v1 target set:
the generated ``</think>`` token, the first non-whitespace answer token, and
EOS.  Prompt and padding positions always carry zero weight.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


IGNORE_INDEX = -100
MAX_BOUNDARY_MULTIPLIER = 8.0


def _validate_multiplier(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("boundary multiplier must be a finite number")
    multiplier = float(value)
    if (
        not math.isfinite(multiplier)
        or multiplier < 1.0
        or multiplier > MAX_BOUNDARY_MULTIPLIER
    ):
        raise ValueError("boundary multiplier must be finite and in [1, 8]")
    return multiplier


def _validate_token_tensors(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    for name, value in (("input_ids", input_ids), ("labels", labels)):
        if not torch.is_tensor(value) or value.dtype != torch.long or value.ndim != 2:
            raise ValueError(f"{name} must be a rank-2 torch.long tensor")
    if input_ids.shape != labels.shape or input_ids.device != labels.device:
        raise ValueError("input_ids and labels must have the same shape and device")
    effective = labels.ne(IGNORE_INDEX)
    if attention_mask is not None:
        if (
            not torch.is_tensor(attention_mask)
            or attention_mask.dtype != torch.bool
            or attention_mask.shape != labels.shape
            or attention_mask.device != labels.device
        ):
            raise ValueError(
                "attention_mask must be a same-shape, same-device bool tensor"
            )
        effective &= attention_mask
    if not bool(effective.any()):
        raise ValueError("response-only SFT requires at least one supervised token")
    return effective


def _native_boundary_ids(tokenizer: Any) -> tuple[int, int, int]:
    if getattr(tokenizer, "has_native_think_tokens", None) is not True:
        raise ValueError("boundary-v1 requires a native think-v1 tokenizer")
    open_ids = tokenizer.encode("<think>")
    close_ids = tokenizer.encode("</think>")
    eos_id = getattr(tokenizer, "eos_id", None)
    if (
        not isinstance(open_ids, list)
        or len(open_ids) != 1
        or not isinstance(open_ids[0], int)
        or not isinstance(close_ids, list)
        or len(close_ids) != 1
        or not isinstance(close_ids[0], int)
        or isinstance(eos_id, bool)
        or not isinstance(eos_id, int)
    ):
        raise ValueError("boundary-v1 tokenizer control IDs are not atomic integers")
    if len({open_ids[0], close_ids[0], eos_id}) != 3:
        raise ValueError("boundary-v1 tokenizer control IDs must be distinct")
    return open_ids[0], close_ids[0], eos_id


def boundary_v1_target_weights(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    tokenizer: Any,
    multiplier: float,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return full-sequence target weights for one held response-only batch.

    Active ordinary targets receive weight one.  Ignored prompt/padding targets
    receive zero.  Every row must contain one complete native ``think-v1``
    response and exactly one supervised EOS; malformed or truncated rows are
    refused rather than silently receiving a partial treatment.
    """
    multiplier_value = _validate_multiplier(multiplier)
    effective = _validate_token_tensors(input_ids, labels, attention_mask)
    open_id, close_id, eos_id = _native_boundary_ids(tokenizer)
    weights = effective.to(dtype=torch.float32)

    held_ids = input_ids.detach().cpu()
    held_effective = effective.detach().cpu()
    for row in range(input_ids.shape[0]):
        active_columns = torch.nonzero(
            held_effective[row], as_tuple=False
        ).flatten().tolist()
        open_columns = [
            column for column in active_columns
            if int(held_ids[row, column]) == open_id
        ]
        close_columns = [
            column for column in active_columns
            if int(held_ids[row, column]) == close_id
        ]
        eos_columns = [
            column for column in active_columns
            if int(held_ids[row, column]) == eos_id
        ]
        if len(open_columns) != 1 or len(close_columns) != 1:
            raise ValueError(
                f"boundary-v1 row {row} must contain exactly one supervised "
                "<think> and </think> token"
            )
        if len(eos_columns) != 1:
            raise ValueError(
                f"boundary-v1 row {row} must contain exactly one EOS target"
            )
        open_column = open_columns[0]
        close_column = close_columns[0]
        eos_column = eos_columns[0]
        if not 0 < open_column < close_column < eos_column:
            raise ValueError(
                f"boundary-v1 row {row} has reordered or unshiftable boundaries"
            )

        answer_column: int | None = None
        for column in active_columns:
            if column <= close_column or column >= eos_column:
                continue
            piece = tokenizer.decode([int(held_ids[row, column])])
            if not isinstance(piece, str):
                raise ValueError("boundary-v1 tokenizer decode must return text")
            if piece.strip():
                answer_column = column
                break
        if answer_column is None:
            raise ValueError(
                f"boundary-v1 row {row} lacks a non-whitespace answer target"
            )
        for column in (close_column, answer_column, eos_column):
            weights[row, column] = multiplier_value
    return weights


def _ordinary_shifted_loss(
    shifted_logits: torch.Tensor,
    shifted_labels: torch.Tensor,
) -> torch.Tensor:
    return F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def reasoning_exit_sft_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    tokenizer: Any = None,
    boundary_multiplier: float | None = None,
) -> torch.Tensor:
    """Compute causal response-only SFT with boundary-v1 defaulting off.

    ``boundary_multiplier=1`` deliberately routes through the exact ordinary
    reduction after validating the treatment targets.  This makes the required
    identity check bit-for-bit equal in both loss and gradient while the sealed
    experiment definition continues to require a multiplier greater than one.
    """
    effective = _validate_token_tensors(input_ids, labels, attention_mask)
    if (
        not torch.is_tensor(logits)
        or logits.ndim != 3
        or logits.shape[:2] != labels.shape
        or logits.shape[-1] < 1
        or logits.device != labels.device
    ):
        raise ValueError(
            "logits must be a same-device [batch, sequence, vocabulary] tensor"
        )
    if logits.shape[1] < 2:
        raise ValueError("causal response-only SFT requires sequence length >= 2")

    loss_labels = labels.masked_fill(~effective, IGNORE_INDEX)
    shifted_logits = logits[:, :-1, :]
    shifted_labels = loss_labels[:, 1:]
    if not bool(shifted_labels.ne(IGNORE_INDEX).any()):
        raise ValueError("response-only SFT has no shifted supervised target")
    ordinary = _ordinary_shifted_loss(shifted_logits, shifted_labels)
    if boundary_multiplier is None:
        return ordinary

    multiplier = _validate_multiplier(boundary_multiplier)
    full_weights = boundary_v1_target_weights(
        input_ids,
        loss_labels,
        tokenizer=tokenizer,
        multiplier=multiplier,
        attention_mask=attention_mask,
    )
    if multiplier == 1.0:
        return ordinary
    shifted_weights = full_weights[:, 1:].to(
        device=shifted_logits.device, dtype=shifted_logits.dtype
    )
    token_losses = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).reshape_as(shifted_labels)
    denominator = shifted_weights.sum()
    if not bool(denominator > 0):
        raise ValueError("boundary-v1 has zero shifted target weight")
    return (token_losses * shifted_weights).sum() / denominator
