"""Full-window SFT-GO replay; optimizer and checkpoint ownership stay with callers."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from main import SFTGOLoss


@dataclass(frozen=True)
class SFTGOWindowResult:
    """Detached objective and local counts, not applied-update or admission evidence."""

    loss: torch.Tensor | None
    metrics: dict[str, Any]
    rows: int
    supervised_tokens: int
    backward_calls: int


def _capture_rng(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    return (torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore_rng(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def _metadata(labels: torch.Tensor, values: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
    copied = {}
    for name, value in values.items():
        if value is None:
            continue
        shape = labels.shape[:1] if name == "group_importance" else labels.shape
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or value.device != labels.device or value.layout != torch.strided):
            raise ValueError(f"{name} must match the window shape and device")
        if name in ("attention_mask", "doxastele_mask"):
            if value.dtype != torch.bool:
                raise ValueError(f"{name} must be boolean")
        elif name == "group_ids":
            if value.dtype != torch.long:
                raise ValueError("group_ids must be int64")
        elif not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite floating point")
        if name == "group_importance" and bool(((value < 0) | (value > 1)).any()):
            raise ValueError("group_importance must be in [0,1]")
        copied[name] = value.detach().clone()
    return copied


def _check_losses(value: torch.Tensor, labels: torch.Tensor, *, replay: bool) -> None:
    if (not isinstance(value, torch.Tensor) or value.shape != labels.shape
            or value.device != labels.device or value.layout != torch.strided
            or value.dtype not in (torch.float32, torch.float64)):
        raise ValueError("token losses must be FP32/FP64 and match label shape/device")
    if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError("token losses must be finite and nonnegative")
    if value.requires_grad != replay:
        raise RuntimeError("token losses must honor no-grad measurement and grad-enabled replay")


def backward_sftgo_window(
    criterion: SFTGOLoss,
    labels: torch.Tensor,
    token_loss_fn: Callable[[int, int], torch.Tensor],
    backward: Callable[[torch.Tensor], None],
    *,
    microbatch_size: int = 1,
    attention_mask: torch.Tensor | None = None,
    token_importance: torch.Tensor | None = None,
    group_ids: torch.Tensor | None = None,
    doxastele_mask: torch.Tensor | None = None,
    group_importance: torch.Tensor | None = None,
) -> SFTGOWindowResult:
    """Measure one complete objective, then replay one microbatch graph at a time.

    ``token_loss_fn(start, stop)`` supplies causally aligned per-token CE for
    exactly those rows, using these labels and the criterion's ignore index.
    It must be a replayable forward: immutable inputs/weights/model buffers,
    one CPU or CUDA device, and only Torch's default forward RNG generators.
    Python/NumPy/custom generators and stochastic backward are not replayed.
    Call with grad enabled; FP32/FP64 CE is required even with BF16 compute.

    The routine preserves the caller's autocast precision but disables weight
    caching across the no-grad/replay boundary; backward runs outside autocast.
    It advances Torch RNG like the measurement forwards once on success and
    restores entry RNG on failure. Exclusive access to those RNGs is required.

    ``backward`` must accumulate without scaling again, stepping, or retaining
    the graph. DeepSpeed callers need caller-controlled accumulation and
    ``engine.backward(loss, scale_wrt_gas=False)``. This routine never steps,
    clears gradients, changes model mode, or saves a checkpoint. Any exception
    invalidates pending gradients: discard them/reconstruct the backend before
    continuing, even if earlier callbacks completed. Weights/buffers are not
    rolled back. A result with loss=None has no supervised targets and must not
    trigger an optimizer step. Masks/groups are cloned, not admission-validated.
    Successful replay does not establish finite model gradients or permission
    to step: the caller still owns gradient-overflow and admission gates.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("window replay requires grad-enabled, non-inference entry")
    if type(microbatch_size) is not int or microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer")
    if not isinstance(criterion, SFTGOLoss) or not callable(token_loss_fn) or not callable(backward):
        raise ValueError("window replay requires SFTGOLoss and callable forward/backward")
    if (not isinstance(labels, torch.Tensor) or labels.ndim != 2 or labels.shape[1] < 1
            or labels.dtype != torch.long or labels.layout != torch.strided
            or labels.device.type not in ("cpu", "cuda")):
        raise ValueError("labels must be a 2-D int64 window on CPU or one CUDA device")
    if bool(((labels < 0) & labels.ne(criterion.ignore_index)).any()):
        raise ValueError("labels contain a negative non-ignore target")
    labels = labels.detach().clone()
    metadata = _metadata(labels, {
        "attention_mask": attention_mask, "token_importance": token_importance,
        "group_ids": group_ids, "doxastele_mask": doxastele_mask,
        "group_importance": group_importance,
    })
    effective_mask = labels.ne(criterion.ignore_index)
    if "attention_mask" in metadata:
        effective_mask &= metadata["attention_mask"]
    supervised = int(effective_mask.sum().item())
    rows = labels.shape[0]
    if not supervised:
        return SFTGOWindowResult(None, {}, rows, 0, 0)
    device = labels.device
    devices: list[int] = []
    if device.type == "cuda":
        if device.index is None:
            raise ValueError("window replay requires an explicit CUDA index")
        devices.append(device.index)
    measured = []
    rng_states = []
    spans = [(start, min(start + microbatch_size, rows)) for start in range(0, rows, microbatch_size)]
    autocast_enabled = torch.is_autocast_enabled(device.type)
    autocast_dtype = torch.get_autocast_dtype(device.type)
    completed = 0
    try:
        with torch.random.fork_rng(devices=devices, device_type=device.type):
            with torch.autocast(device.type, enabled=autocast_enabled,
                                dtype=autocast_dtype, cache_enabled=False):
                with torch.no_grad():
                    for start, stop in spans:
                        rng_states.append(_capture_rng(device))
                        value = token_loss_fn(start, stop)
                        _check_losses(value, labels[start:stop], replay=False)
                        if measured and value.dtype != measured[0].dtype:
                            raise ValueError("token-loss dtype changed within the window")
                        measured.append(value.detach().clone())
                final_rng = _capture_rng(device)
                leaf = torch.cat(measured).requires_grad_()
                objective, metrics = criterion.from_token_losses(leaf, labels, **metadata)
                coefficients, = torch.autograd.grad(objective, leaf)
                if not bool(torch.isfinite(objective)) or not bool(torch.isfinite(coefficients).all()):
                    raise ValueError("window objective or coefficients are nonfinite")
                objective = objective.detach()
                del leaf
                for index, (start, stop) in enumerate(spans):
                    with torch.random.fork_rng(devices=devices, device_type=device.type):
                        _restore_rng(rng_states[index], device)
                        replay = token_loss_fn(start, stop)
                        _check_losses(replay, labels[start:stop], replay=True)
                        if replay.dtype != measured[index].dtype or not torch.equal(replay.detach(), measured[index]):
                            raise RuntimeError("token-loss replay changed within the window")
                        weighted = (replay * coefficients[start:stop]).sum()
                        with torch.autocast(device.type, enabled=False):
                            backward(weighted)
                        completed += 1
                        del replay, weighted
        _restore_rng(final_rng, device)
    except BaseException as error:
        error.add_note(f"SFT-GO window failed after {completed} completed backward calls; "
                       "discard pending gradients/reconstruct the backend before continuing.")
        raise
    return SFTGOWindowResult(objective, metrics, rows, supervised, completed)
