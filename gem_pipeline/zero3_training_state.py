"""Application state for opt-in ZeRO SFT checkpoints, not admission authority."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import importlib
import json
import math
import random
import sys
from typing import Any

import torch

from checkpoint_metadata import (
    ScaledCheckpointDataOrder, ScaledCheckpointTorchRngState,
    validate_expected_scaled_checkpoint_data_order,
    validate_expected_scaled_checkpoint_torch_rng_state,
    validate_checkpoint_python_rng_state,
)
from main import SFTGOLoss
from reasoning_envelope import CANONICAL_REASONING_FORMAT
from train_scaled import lr_at
from zero3_backend import Zero3SFTBackend, _validate_config

RUN_FORMAT = "c-models-zero3-sft-run-v1"
PROVENANCE_KEYS = {"source_commit", "tokenizer_sha256", "corpus_sha256",
                   "admission_sha256", "lineage_sha256", "prepared_batches_sha256",
                   "reasoning_format"}


def canonical(value: Any) -> bytes:
    """Encode finite JSON without silently changing dictionary keys."""
    def check(item: Any) -> None:
        if isinstance(item, dict):
            if any(type(key) is not str for key in item):
                raise ValueError("checkpoint JSON requires string keys")
            for child in item.values():
                check(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check(child)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise ValueError("checkpoint state must contain only JSON values")
    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require_hash(value: Any, size: int = 64) -> None:
    if type(value) is not str or len(value) != size or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("checkpoint identity requires an exact lowercase hash")


def _integer(value: Any, low: int, high: int, label: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {label}")
    return value


def _numpy() -> Any:
    try:
        return importlib.import_module("numpy")
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        return None


def runtime_identity(device: torch.device) -> dict[str, Any]:
    """Observe runtime policy without initializing an unused CUDA device."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("checkpoint requires CPU or one explicit CUDA device")
    if device.type == "cuda":
        if device.index is None or not torch.cuda.is_initialized():
            raise ValueError("CUDA checkpoint requires an already initialized explicit device")
        if torch.cuda.current_device() != device.index:
            raise ValueError("checkpoint device must be the current CUDA device")
    np = _numpy()
    result = {"python": list(sys.version_info[:3]), "torch": str(torch.__version__),
            "numpy": None if np is None else str(np.__version__), "device": str(device),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "default_dtype": str(torch.get_default_dtype()),
            "default_device": str(torch.get_default_device()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "sdpa": {name: getattr(torch.backends.cuda, name + "_sdp_enabled")()
                     for name in ("flash", "mem_efficient", "math", "cudnn")}}
    if device.type == "cuda":
        result["cuda_math"] = {"matmul": torch.backends.cuda.matmul.fp32_precision,
            "cudnn_conv": getattr(torch.backends.cudnn, "conv").fp32_precision,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}
    return result


@dataclass(frozen=True)
class Zero3RunBinding:
    """Immutable expected run identity built from caller-held input receipts."""

    encoded: bytes

    @property
    def value(self) -> dict[str, Any]:
        return json.loads(self.encoded)


def bind_run(backend: Zero3SFTBackend, criterion: SFTGOLoss, *, provenance: dict[str, Any],
             epochs: int, windows_per_epoch: int, rows: int, warmup_steps: int) -> Zero3RunBinding:
    """Bind actual model/engine settings; provenance hashes are not self-authenticating.

    The production caller must independently admit and hold the corpus,
    tokenizer, prepared batches and lineage before supplying these identities.
    """
    backend._assert_boundary()
    if type(provenance) is not dict or set(provenance) != PROVENANCE_KEYS:
        raise ValueError("complete checkpoint input/source/admission/lineage identity is required")
    for key in PROVENANCE_KEYS - {"reasoning_format"}:
        require_hash(provenance[key], 40 if key == "source_commit" else 64)
    if provenance["reasoning_format"] != CANONICAL_REASONING_FORMAT:
        raise ValueError("ZeRO SFT requires the canonical reasoning envelope")
    for value, name in ((epochs, "epochs"), (windows_per_epoch, "windows"), (rows, "rows")):
        _integer(value, 1, 2**63 - 1, name)
    total = epochs * windows_per_epoch
    _integer(warmup_steps, 0, total, "warmup steps")
    if type(criterion) is not SFTGOLoss:
        raise ValueError("checkpoint requires the canonical SFT-GO objective")
    model = backend.engine.module
    if model.use_moe or not model.activation_checkpointing:
        raise ValueError("checkpoint requires the dense activation-checkpointed backend")
    config = _validate_config(backend._config)
    objective = {name: getattr(criterion, name) for name in (
        "alpha", "doxastele_alpha", "alpha_diff", "num_groups", "ignore_index", "sync_metrics")}
    SFTGOLoss(**objective)
    identity = {"format": RUN_FORMAT, "provenance": provenance,
        "model": {name: getattr(model, name) for name in (
            "vocab_size", "d_model", "num_heads", "n_kv_heads", "n_layers", "seq_len",
            "rope_theta", "d_ff", "activation_checkpointing")},
        "deepspeed": config, "objective": objective,
        "data": {"epochs": epochs, "windows_per_epoch": windows_per_epoch, "rows": rows},
        "schedule": {"name": "scaled-cosine-warmup-v1", "step_unit": "applied_updates",
                     "total_steps": total, "warmup_steps": warmup_steps,
                     "base_lr": config["optimizer"]["params"]["lr"]},
        "runtime": runtime_identity(torch.device(backend.engine.device))}
    return Zero3RunBinding(canonical(identity))


def check_binding(backend: Zero3SFTBackend, criterion: SFTGOLoss, binding: Zero3RunBinding) -> dict[str, Any]:
    """Reject mutable engine/runtime/criterion drift from the prepared binding."""
    if type(binding) is not Zero3RunBinding:
        raise ValueError("expected a prepared ZeRO run binding")
    value = binding.value
    expected = bind_run(backend, criterion, provenance=value["provenance"],
        **value["data"], warmup_steps=value["schedule"]["warmup_steps"])
    if binding.encoded != expected.encoded:
        raise ValueError("current model, objective, runtime or run identity differs")
    return value


def next_learning_rate(binding: Zero3RunBinding, applied_steps: int) -> float:
    """Reuse the scaled trainer's formula with an explicit applied-update clock."""
    schedule = binding.value["schedule"]
    _integer(applied_steps, 0, schedule["total_steps"], "applied steps")
    return float(lr_at(applied_steps, schedule["total_steps"], schedule["base_lr"], schedule["warmup_steps"]))


def set_next_learning_rate(backend: Zero3SFTBackend, binding: Zero3RunBinding) -> float:
    backend._assert_boundary()
    value = next_learning_rate(binding, backend._counts[0] - backend._counts[1])
    for group in backend.engine.optimizer.optimizer.param_groups:
        group["lr"] = value
    return value


def _python_state(value: Any) -> tuple[Any, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != 3 or not isinstance(value[1], (tuple, list)):
        raise ValueError("invalid Python RNG envelope")
    state = (value[0], tuple(value[1]), value[2])
    return validate_checkpoint_python_rng_state(state)


def _tensor_bytes(value: torch.Tensor) -> str:
    return base64.b64encode(bytes(value.cpu().tolist())).decode("ascii")


def _decode_tensor(value: Any) -> torch.Tensor:
    if type(value) is not str or not 0 < len(value) <= 2 * 1024 * 1024:
        raise ValueError("invalid encoded Torch RNG state")
    raw = base64.b64decode(value, validate=True)
    if not raw or base64.b64encode(raw).decode("ascii") != value:
        raise ValueError("noncanonical Torch RNG bytes")
    return torch.tensor(list(raw), dtype=torch.uint8, device="cpu")


def capture_rng(batch_rng: random.Random, device: torch.device) -> dict[str, Any]:
    """Capture default RNGs plus the explicitly owned batch-shuffle generator."""
    if type(batch_rng) is not random.Random:
        raise ValueError("batch RNG must be an explicitly owned random.Random")
    runtime = runtime_identity(device)
    np = _numpy()
    numpy_state = None
    if np is not None:
        name, words, pos, has_gauss, gaussian = np.random.get_state()
        numpy_state = {"name": name, "words": words.tolist(), "pos": pos,
                       "has_gauss": has_gauss, "gaussian": gaussian}
    value = {"runtime": runtime, "python": random.getstate(), "batch": batch_rng.getstate(),
             "numpy": numpy_state, "torch_cpu": _tensor_bytes(torch.get_rng_state()),
             "torch_cuda": _tensor_bytes(torch.cuda.get_rng_state(device)) if device.type == "cuda" else None}
    return json.loads(canonical(value))


def validate_rng(value: Any, device: torch.device) -> dict[str, Any]:
    """Validate in isolated generators before touching any process RNG."""
    keys = {"runtime", "python", "batch", "numpy", "torch_cpu", "torch_cuda"}
    if type(value) is not dict or set(value) != keys or canonical(value["runtime"]) != canonical(runtime_identity(device)):
        raise ValueError("checkpoint RNG runtime or fields differ")
    prepared: dict[str, Any] = {"python": _python_state(value["python"]), "batch": _python_state(value["batch"])}
    cpu = _decode_tensor(value["torch_cpu"])
    validate_expected_scaled_checkpoint_torch_rng_state(ScaledCheckpointTorchRngState(bytes(cpu.tolist())))
    prepared["torch_cpu"] = cpu
    np, state = _numpy(), value["numpy"]
    if np is None:
        if state is not None:
            raise ValueError("NumPy RNG cannot be restored without NumPy")
        prepared["numpy"] = None
    else:
        if (type(state) is not dict or set(state) != {"name", "words", "pos", "has_gauss", "gaussian"}
                or state["name"] != "MT19937" or type(state["words"]) is not list or len(state["words"]) != 624
                or type(state["gaussian"]) is not float or not math.isfinite(state["gaussian"])):
            raise ValueError("invalid NumPy RNG envelope")
        for word in state["words"]:
            _integer(word, 0, 2**32 - 1, "NumPy RNG word")
        _integer(state["pos"], 0, 624, "NumPy RNG position")
        _integer(state["has_gauss"], 0, 1, "NumPy Gaussian flag")
        native = (state["name"], np.array(state["words"], dtype="uint32"),
                  state["pos"], state["has_gauss"], state["gaussian"])
        probe = np.random.RandomState(0)
        probe.set_state(native)
        got = probe.get_state()
        if (got[0] != native[0] or not np.array_equal(got[1], native[1]) or got[2:] != native[2:]):
            raise ValueError("NumPy RNG state did not round-trip exactly")
        prepared["numpy"] = native
    if device.type == "cuda":
        cuda = _decode_tensor(value["torch_cuda"])
        probe = torch.Generator(device=device)
        probe.set_state(cuda)
        if not torch.equal(probe.get_state(), cuda):
            raise ValueError("CUDA RNG state did not round-trip exactly")
        prepared["torch_cuda"] = cuda
    elif value["torch_cuda"] is not None:
        raise ValueError("CPU checkpoints cannot carry CUDA RNG state")
    else:
        prepared["torch_cuda"] = None
    return prepared


def _apply_rng(prepared: dict[str, Any], batch_rng: random.Random, device: torch.device) -> None:
    random.setstate(prepared["python"])
    np = _numpy()
    if np is not None:
        np.random.set_state(prepared["numpy"])
    torch.set_rng_state(prepared["torch_cpu"])
    if prepared["torch_cuda"] is not None:
        torch.cuda.set_rng_state(prepared["torch_cuda"], device)
    batch_rng.setstate(prepared["batch"])


def restore_rng(value: dict[str, Any], batch_rng: random.Random, device: torch.device) -> None:
    """Restore validated RNGs, rolling back the entry states on setter failure."""
    prepared = validate_rng(value, device)
    before = validate_rng(capture_rng(batch_rng, device), device)
    try:
        _apply_rng(prepared, batch_rng, device)
    except BaseException as error:
        try:
            _apply_rng(before, batch_rng, device)
        except BaseException as rollback:
            error.add_note(f"RNG rollback failed; discard the training process: {rollback!r}")
        raise


def validate_progress(value: Any, binding: Zero3RunBinding, counts: tuple[int, int, int],
                      batch_state: Any) -> ScaledCheckpointDataOrder:
    """Keep consumed-window position distinct from attempted or applied updates."""
    if type(value) is not dict or set(value) != {"epoch", "next_window", "order", "row_order"}:
        raise ValueError("checkpoint requires complete data-order progress")
    data = binding.value["data"]
    epoch = _integer(value["epoch"], 0, data["epochs"] - 1, "epoch")
    position = _integer(value["next_window"], 0, data["windows_per_epoch"], "next window")
    if type(value["order"]) is not list or len(value["order"]) != data["windows_per_epoch"]:
        raise ValueError("checkpoint window inventory differs")
    rows = value["row_order"]
    if rows is not None and (type(rows) is not list or len(rows) != data["rows"]):
        raise ValueError("checkpoint row inventory differs")
    state = ScaledCheckpointDataOrder(tuple(value["order"]), None if rows is None else tuple(rows),
                                     _python_state(batch_state))
    validate_expected_scaled_checkpoint_data_order(state)
    if (any(type(count) is not int or count < 0 for count in counts) or counts[1] > counts[0]
            or counts[0] > epoch * data["windows_per_epoch"] + position):
        raise ValueError("engine updates exceed consumed windows")
    return state
