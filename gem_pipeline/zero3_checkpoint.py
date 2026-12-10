"""Held, hash-bound dense ZeRO-3 shard reads, not a production resume sidecar."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import importlib
import json
import math
from pathlib import Path
import pickletools
from typing import Any, BinaryIO, cast
import zipfile

import torch

from checkpoint_metadata import (
    RegularFileSnapshot,
    snapshot_regular_file,
    validate_checkpoint_model_state_schema,
)
from private_5b_profile import DEEPSPEED_VERSION

MODEL_SHARD = "zero_pp_rank_0_mp_rank_00_model_states.pt"
OPTIMIZER_SHARD = "zero_pp_rank_0_mp_rank_00_optim_states.pt"
BF16_OPTIMIZER_SHARD = "bf16_" + OPTIMIZER_SHARD
_MAX_PICKLE_BYTES = 16 * 1024 * 1024
_GLOBALS = {
    "__builtin__ set", "builtins set", "collections OrderedDict", "torch Size", "torch Tensor",
    "torch FloatStorage", "torch BFloat16Storage", "torch ByteStorage", "torch LongStorage",
    "torch IntStorage", "torch BoolStorage", "torch DoubleStorage", "torch HalfStorage",
    "torch._utils _rebuild_tensor_v2", "torch._tensor _rebuild_from_type_v2",
}


def _native_types() -> tuple[type, type]:
    ds = importlib.import_module("deepspeed")
    if ds.__version__ != DEEPSPEED_VERSION:
        raise RuntimeError(f"checkpoint reader requires DeepSpeed {DEEPSPEED_VERSION}")
    return (importlib.import_module("deepspeed.runtime.fp16.loss_scaler").LossScaler,
            importlib.import_module("deepspeed.runtime.zero.config").ZeroStageEnum)


def _inspect_pickle(handle: BinaryIO, native_types: tuple[type, type]) -> None:
    allowed = _GLOBALS | {f"{cls.__module__} {cls.__qualname__}" for cls in native_types}
    with zipfile.ZipFile(handle) as archive:
        names = archive.namelist()
        pickles = [name for name in names if name.endswith("/data.pkl")]
        if len(names) != len(set(names)) or len(pickles) != 1:
            raise ValueError("checkpoint requires a unique Torch ZIP pickle")
        info = archive.getinfo(pickles[0])
        if info.file_size > _MAX_PICKLE_BYTES:
            raise ValueError("checkpoint pickle metadata exceeds the reader bound")
        # Inspect all GLOBAL opcodes, including names ambient Torch allowlists hide.
        with archive.open(info) as source:
            for op, arg, _ in pickletools.genops(source):
                if (op.name == "GLOBAL" and arg not in allowed) or op.name in {
                        "STACK_GLOBAL", "EXT1", "EXT2", "EXT4", "INST", "OBJ"}:
                    raise ValueError(f"unexpected checkpoint pickle global/opcode: {arg or op.name}")


def _load_shard(snapshot: RegularFileSnapshot, native_types: tuple[type, type]) -> dict[str, Any]:
    with snapshot.open_binary() as handle:
        _inspect_pickle(handle, native_types)
        handle.seek(0)
        present = torch.serialization.get_safe_globals()
        expected_globals = {f"{cls.__module__}.{cls.__qualname__}": cls for cls in native_types}
        for item in present:
            obj, name = item if isinstance(item, tuple) else (item, f"{item.__module__}.{item.__qualname__}")
            if name in expected_globals and obj is not expected_globals[name]:
                raise ValueError("ambient checkpoint global conflicts with the pinned native type")
        added: list[Any] = [cls for cls in native_types if cls not in present]
        with torch.serialization.safe_globals(added):
            payload = torch.load(handle, map_location="cpu", weights_only=True)
    if type(payload) is not dict:
        raise ValueError("checkpoint shard must contain a dictionary")
    return payload


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _finite_tensors(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.layout != torch.strided or not value.is_contiguous():
            raise ValueError("checkpoint requires contiguous dense CPU tensors")
        flat = value.reshape(-1)
        for start in range(0, flat.numel(), 1024 * 1024):
            if not bool(torch.isfinite(flat[start:start + 1024 * 1024]).all()):
                raise ValueError("checkpoint contains nonfinite tensor values")
    elif isinstance(value, dict):
        for item in value.values():
            _finite_tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite_tensors(item)


def _validate_cpu_adam(state: dict[str, Any], config: dict[str, Any],
                       masters: list[torch.Tensor], applied: int) -> None:
    if set(state) != {"state", "param_groups", "cpu_adam_native_state"}:
        raise ValueError("checkpoint CPUAdam state fields mismatch")
    groups, moments, native = state["param_groups"], state["state"], state["cpu_adam_native_state"]
    if not isinstance(groups, list) or len(groups) != 1 or type(groups[0]) is not dict:
        raise ValueError("checkpoint requires the configured single AdamW parameter group")
    group = groups[0]
    params = group.get("params")
    expected = config["optimizer"]["params"]
    if (set(group) != {"params", "lr", "betas", "eps", "weight_decay", "bias_correction", "amsgrad"}
            or not isinstance(params, list) or any(type(p) is not int for p in params)
            or params != list(range(len(masters))) or group["bias_correction"] is not True
            or group["amsgrad"] is not False
            or any(_json_bytes(group[key]) != _json_bytes(expected[key]) for key in ("betas", "eps", "weight_decay"))
            or type(group["lr"]) not in (int, float) or not math.isfinite(group["lr"])
            or not 0 <= group["lr"] <= expected["lr"]):
        raise ValueError("checkpoint CPUAdam parameter group mismatch")
    # The caller's scheduler must bind the exact LR; this is only its allowed range.
    if (native["step"] != applied
            or native.get("betas") != [float(torch.tensor(beta, dtype=torch.float32)) for beta in expected["betas"]]
            or type(moments) is not dict
            or any(type(key) is not int for key in moments)
            or set(moments) != (set() if applied == 0 else set(params))):
        raise ValueError("checkpoint CPUAdam step or moment inventory mismatch")
    if applied == 0:
        return
    for index, master in enumerate(masters):
        entry = moments[index]
        if (type(entry) is not dict or set(entry) != {"step", "exp_avg", "exp_avg_sq"}
                or type(entry["step"]) is not int or entry["step"] != applied):
            raise ValueError("checkpoint CPUAdam applied-step mismatch")
        for key in ("exp_avg", "exp_avg_sq"):
            value = entry[key]
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                    or value.shape != master.shape):
                raise ValueError("checkpoint CPUAdam moment shape/dtype mismatch")
        variance = entry["exp_avg_sq"].view(-1)
        for start in range(0, variance.numel(), 1024 * 1024):
            if bool((variance[start:start + 1024 * 1024] < 0).any()):
                raise ValueError("checkpoint CPUAdam variance must be nonnegative")


def _validate_payloads(engine: Any, config: dict[str, Any], model: dict[str, Any],
                       optimizer: dict[str, Any], native_types: tuple[type, type]) -> tuple[int, int, int]:
    for payload in (model, optimizer):
        if (payload.get("ds_version") != DEEPSPEED_VERSION
                or _json_bytes(payload.get("ds_config")) != _json_bytes(config)):
            raise ValueError("checkpoint library version or configuration mismatch")
    if any(type(model.get(key)) is not int or model[key] != 1 for key in ("dp_world_size", "mp_world_size")):
        raise ValueError("checkpoint must use the same single-rank topology")
    shapes = model.get("param_shapes")
    expected_shapes = engine._get_zero_param_shapes()
    if (not isinstance(shapes, list) or any(not isinstance(group, dict) for group in shapes)
            or [list(group.items()) for group in shapes] != [list(group.items()) for group in expected_shapes]):
        raise ValueError("checkpoint parameter shape/order mismatch")
    if any(model.get(key, "missing") is not None for key in ("optimizer", "lr_scheduler", "data_sampler", "random_ltd")):
        raise ValueError("checkpoint contains unsupported auxiliary training state")
    module = model.get("module")
    if not isinstance(module, dict):
        raise ValueError("checkpoint model state is missing")
    expected_module = engine.module.state_dict()
    # ZeRO saves parameters after partitioning, then re-gathers persistent ones.
    # Validate the on-disk placeholders, not that transient live residency.
    for name, parameter in engine.module.named_parameters():
        if hasattr(parameter, "ds_tensor"):
            expected_module[name] = torch.empty(0, dtype=parameter.dtype, device="cpu")
    validate_checkpoint_model_state_schema(module, expected_module,
                                          checkpoint_path=MODEL_SHARD)
    raw_counts = (model.get("global_steps"), model.get("skipped_steps"), model.get("global_samples"))
    if any(type(value) is not int or value < 0 for value in raw_counts):
        raise ValueError("checkpoint has invalid unmanaged update counters")
    counts = cast(tuple[int, int, int], raw_counts)
    if (counts[1] > counts[0]
            or not counts[0] <= counts[2] <= counts[0] * config["gradient_accumulation_steps"]):
        raise ValueError("checkpoint has invalid unmanaged update counters")
    state = optimizer.get("optimizer_state_dict")
    if not isinstance(state, dict):
        raise ValueError("checkpoint optimizer state is missing")
    scaler_type, stage_type = native_types
    scaler = state.get("loss_scaler")
    if (type(state.get("zero_stage")) is not stage_type or int(state["zero_stage"]) != 3
            or type(state.get("partition_count")) is not int or state["partition_count"] != 1
            or state.get("dynamic_loss_scale") is not False or type(state.get("overflow")) is not bool
            or type(scaler) is not scaler_type or vars(scaler) != {"cur_scale": 1.0, "dynamic": False}
            or type(vars(scaler)["cur_scale"]) is not float or vars(scaler)["dynamic"] is not False):
        raise ValueError("checkpoint optimizer topology or static loss scale mismatch")
    groups = state.get("fp32_flat_groups")
    expected = engine.optimizer.fp32_partitioned_groups_flat
    if (not isinstance(groups, list) or len(groups) != len(expected)
            or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                   or value.shape != target.shape for value, target in zip(groups, expected))):
        raise ValueError("checkpoint FP32 master partition shape/dtype mismatch")
    cpu_state = state.get("optimizer_state_dict")
    if type(cpu_state) is not dict:
        raise ValueError("checkpoint CPUAdam state is missing")
    engine.optimizer.optimizer._validated_native_state(cpu_state.get("cpu_adam_native_state"))
    _finite_tensors(model)
    _finite_tensors(optimizer)
    _validate_cpu_adam(cpu_state, config, groups, counts[0] - counts[1])
    return counts


class _PreparedReader:
    def __init__(self, original: Any, model_path: Path, optimizer_path: Path,
                 model: dict[str, Any], optimizer: dict[str, Any]):
        self.original = original
        self.model_path, self.optimizer_path = model_path, optimizer_path
        self.model, self.optimizer = model, optimizer
        self.model_reads = self.optimizer_reads = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def save(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("checkpoint reader cannot write during restore")

    def load(self, path: str | Path, map_location: Any = None) -> dict[str, Any]:
        # DeepSpeed's metadata probe passes an identity callback. Shards are
        # already CPU-loaded; accept its interface without executing callbacks.
        if map_location is not None and not callable(map_location) and str(map_location) != "cpu":
            raise RuntimeError("checkpoint restore requires CPU shard loading")
        target = Path(path).absolute()
        if target == self.model_path:
            self.model_reads += 1
            return copy.deepcopy(self.model)
        if target == self.optimizer_path and self.optimizer_reads == 0:
            self.optimizer_reads += 1
            return self.optimizer
        raise RuntimeError("checkpoint reader refused an unbound or repeated optimizer read")


def restore_engine_shards(engine: Any, config: dict[str, Any], directory: Path, *,
                          model_sha256: str, optimizer_sha256: str,
                          max_shard_bytes: int) -> tuple[dict[str, Any], tuple[int, int, int]]:
    """Restore exact native shards; caller owns lineage, RNG and data-order checks.

    Hashes must come from the caller's independently held receipt. This reader
    does not authenticate that receipt, admit data or authorize training.
    Use an exclusively owned fresh engine and immutable checkpoint inputs.
    """
    if type(max_shard_bytes) is not int or max_shard_bytes < 1:
        raise ValueError("max_shard_bytes must be a positive resource bound")
    for digest in (model_sha256, optimizer_sha256):
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected shard hash must be lowercase SHA256")
    directory = Path(directory).absolute()
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("checkpoint directory must be a direct directory")
    optimizer_name = BF16_OPTIMIZER_SHARD if config.get("bf16", {}).get("enabled", False) else OPTIMIZER_SHARD
    model_path, optimizer_path = directory / MODEL_SHARD, directory / optimizer_name
    with ExitStack() as stack:
        snapshots = [stack.enter_context(snapshot_regular_file(path, label="ZeRO checkpoint shard",
            max_bytes=max_shard_bytes, require_single_link=True)) for path in (model_path, optimizer_path)]
        for snapshot, digest in zip(snapshots, (model_sha256, optimizer_sha256)):
            if snapshot.sha256 != digest:
                raise ValueError("checkpoint shard hash mismatch")
        native_types = _native_types()
        model, optimizer = [_load_shard(snapshot, native_types) for snapshot in snapshots]
        counts = _validate_payloads(engine, config, model, optimizer, native_types)
        original = engine.checkpoint_engine
        reader = _PreparedReader(original, model_path, optimizer_path, model, optimizer)
        engine.checkpoint_engine = reader
        try:
            loaded, client = engine.load_checkpoint(str(directory.parent), tag=directory.name,
                load_module_strict=True, load_optimizer_states=True,
                load_lr_scheduler_states=False, load_module_only=False)
            if (loaded is None or Path(loaded).absolute() != model_path or not isinstance(client, dict)
                    or not reader.model_reads or reader.optimizer_reads != 1
                    or (engine.global_steps, engine.skipped_steps, engine.global_samples) != counts):
                raise RuntimeError("native checkpoint restore did not complete the bound shard transaction")
            return client, counts
        finally:
            engine.checkpoint_engine = original
