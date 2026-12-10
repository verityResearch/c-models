"""Opt-in dense ZeRO-3 initialization and SFT updates, not a training launcher."""
from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any, Literal

import torch

from main import SFTBatch, SFTGOLoss, TinyLanguageModel, cross_entropy_per_token
from private_5b_profile import DEEPSPEED_VERSION, _finite_number
from sftgo_window import SFTGOWindowResult, backward_sftgo_window


@dataclass(frozen=True)
class Zero3WindowUpdate:
    """Engine-local outcome; counts are not a corpus cursor or admission receipt."""

    window: SFTGOWindowResult
    outcome: Literal["applied", "overflow_skipped", "empty"]
    attempted_steps: int
    skipped_steps: int
    engine_samples: int

    @property
    def applied_steps(self) -> int:
        return self.attempted_steps - self.skipped_steps


def _validate_config(value: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(value)
    allowed = {"train_batch_size", "train_micro_batch_size_per_gpu",
               "gradient_accumulation_steps", "managed_gradient_accumulation",
               "gradient_clipping", "steps_per_print", "fp16", "bf16",
               "optimizer", "zero_optimization"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("unsupported ZeRO-3 backend configuration")
    for key in ("train_batch_size", "train_micro_batch_size_per_gpu", "gradient_accumulation_steps"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (config["train_micro_batch_size_per_gpu"] != 1
            or config["train_batch_size"] != config["gradient_accumulation_steps"]
            or config.get("managed_gradient_accumulation") is not False):
        raise ValueError("ZeRO-3 replay requires one-row, single-rank unmanaged accumulation")
    fp16, bf16 = config.get("fp16", {}), config.get("bf16", {})
    if (not isinstance(fp16, dict) or set(fp16) - {"enabled"}
            or fp16.get("enabled", False) is not False
            or not isinstance(bf16, dict)
            or set(bf16) - {"enabled", "bf16_master_weights_and_grads", "bf16_optimizer_states"}
            or type(bf16.get("enabled", False)) is not bool
            or bf16.get("bf16_master_weights_and_grads", False) is not False
            or bf16.get("bf16_optimizer_states", False) is not False):
        raise ValueError("backend requires FP32/BF16 with FP32 master and optimizer state")
    zero = config.get("zero_optimization", {})
    allowed_zero = {"stage", "offload_param", "offload_optimizer", "overlap_comm",
                    "contiguous_gradients", "reduce_bucket_size", "stage3_prefetch_bucket_size",
                    "stage3_param_persistence_threshold", "stage3_max_live_parameters",
                    "stage3_max_reuse_distance", "stage3_gather_16bit_weights_on_model_save",
                    "enable_sanity_checks"}
    if (not isinstance(zero, dict) or set(zero) - allowed_zero or type(zero.get("stage")) is not int
            or zero["stage"] != 3 or zero.get("overlap_comm") is not False
            or zero.get("stage3_gather_16bit_weights_on_model_save") is not False):
        raise ValueError("backend requires non-overlapping ZeRO-3 without gathered saves")
    for key in ("offload_param", "offload_optimizer"):
        offload = zero.get(key, {})
        if (not isinstance(offload, dict) or set(offload) - {"device", "pin_memory"}
                or offload.get("device") not in (("cpu", "none") if key == "offload_param" else ("cpu",))
                or type(offload.get("pin_memory", False)) is not bool
                or (offload.get("device") == "none" and offload.get("pin_memory", False))):
            raise ValueError("backend requires CPU optimizer offload and explicit CPU or unpinned resident parameters")
    optimizer = config.get("optimizer", {})
    params = optimizer.get("params", {}) if isinstance(optimizer, dict) else {}
    if (not isinstance(optimizer, dict) or set(optimizer) != {"type", "params"}
            or optimizer.get("type") != "AdamW" or not isinstance(params, dict)
            or set(params) - {"lr", "betas", "eps", "weight_decay", "torch_adam", "fp32_optimizer_states"}
            or params.get("torch_adam", False) is not False
            or params.get("fp32_optimizer_states", True) is not True):
        raise ValueError("backend requires FP32-state DeepSpeedCPUAdam in AdamW mode")
    for key in ("lr", "eps", "weight_decay"):
        number = _finite_number(params.get(key))
        if number < 0 or (key != "weight_decay" and number == 0):
            raise ValueError(f"invalid optimizer {key}")
    betas = params.get("betas")
    if (not isinstance(betas, list) or len(betas) != 2
            or any(not 0 <= _finite_number(beta) < 1 for beta in betas)
            or _finite_number(config.get("gradient_clipping")) <= 0):
        raise ValueError("invalid optimizer betas or gradient clipping")
    return config


class Zero3SFTBackend:
    """Exclusive owner of one initialized dense engine's complete SFT windows.

    The caller initializes/destroys the process group, supplies admitted batches
    on the engine device, and owns execution permission and checkpoint custody.
    No existing entry point selects this backend. It does not load a corpus or
    mint training-state/export provenance. Any update exception poisons this
    instance: destroy and reconstruct it, never clear a flag to continue.
    """

    def __init__(self, engine: Any, config: dict[str, Any]):
        self.engine = engine
        self._config = copy.deepcopy(config)
        self._failed = False
        self._closed = False
        self._counts = self._engine_counts()
        self._assert_boundary()

    @classmethod
    def initialize(cls, model_factory: Callable[[], TinyLanguageModel], *,
                   config: dict[str, Any], expected_parameters: int) -> Zero3SFTBackend:
        """Construct inside zero.Init; never construct a resident 5B model first.

        Requires an already initialized, single-rank DeepSpeed process group.
        Library version/config/partition dtype checks are integration guards,
        not production or GPU acceptance. Model/optimizer state stays in ZeRO.
        """
        config = _validate_config(config)
        if not callable(model_factory) or type(expected_parameters) is not int or expected_parameters < 1:
            raise ValueError("a model factory and positive expected parameter count are required")
        ds = importlib.import_module("deepspeed")
        if ds.__version__ != DEEPSPEED_VERSION:
            raise RuntimeError(f"backend requires DeepSpeed {DEEPSPEED_VERSION}")
        if not ds.comm.is_initialized() or ds.comm.get_world_size() != 1 or ds.comm.get_rank() != 0:
            raise RuntimeError("caller must initialize a single-rank process group")
        accelerator = importlib.import_module("deepspeed.accelerator").get_accelerator()
        if accelerator.device_name() not in ("cpu", "cuda"):
            raise RuntimeError("backend supports only CPU or CUDA")
        # The library's structured config also validates its ZeRO/offload models.
        importlib.import_module("deepspeed.runtime.config").DeepSpeedConfig(config)
        dtype = torch.bfloat16 if config.get("bf16", {}).get("enabled", False) else torch.float32
        with ds.zero.Init(config_dict_or_path=config, remote_device="cpu"):
            model = model_factory()
        if (not isinstance(model, TinyLanguageModel) or model.use_moe
                or not model.activation_checkpointing):
            raise ValueError("backend requires dense TinyLanguageModel with activation checkpointing")
        parameters: list[Any] = list(model.parameters())
        if (sum(getattr(p, "ds_numel", 0) for p in parameters) != expected_parameters
                or any(not hasattr(p, "ds_tensor") or not p.requires_grad
                       or p.ds_tensor.device.type != "cpu" or p.ds_tensor.dtype != dtype for p in parameters)):
            raise RuntimeError("partitioned model count, CPU placement or dtype differs from the request")
        engine = None
        try:
            engine, _, _, _ = ds.initialize(model=model, config=config, dist_init_required=False)
            cpu_adam = importlib.import_module("deepspeed.ops.adam").DeepSpeedCPUAdam
            stage3 = importlib.import_module("deepspeed.runtime.zero.stage3").DeepSpeedZeroOptimizer_Stage3
            if (not isinstance(engine.optimizer, stage3)
                    or not isinstance(engine.optimizer.optimizer, cpu_adam)
                    or engine.optimizer.master_weights_and_grads_dtype != torch.float32
                    or engine.optimizer.dtype != dtype):
                raise RuntimeError("initialized optimizer or precision does not match the backend")
            engine.train()
            return cls(engine, config)
        except BaseException:
            if engine is not None:
                engine.destroy()
            raise

    def _engine_counts(self) -> tuple[int, int, int]:
        values = (self.engine.global_steps, self.engine.skipped_steps, self.engine.global_samples)
        if any(type(value) is not int or value < 0 for value in values) or values[1] > values[0]:
            raise RuntimeError("invalid engine update counters")
        return values

    def _assert_boundary(self) -> None:
        if self._failed or self._closed:
            raise RuntimeError("backend is failed or closed; reconstruct before use")
        if (self.engine.zero_optimization_stage() != 3
                or self.engine.managed_gradient_accumulation()
                or self.engine.train_micro_batch_size_per_gpu() != 1
                or self.engine.gradient_accumulation_steps() != self._config["gradient_accumulation_steps"]
                or self.engine._unmanaged_backward_count != 0
                or self._engine_counts() != self._counts):
            raise RuntimeError("engine changed outside the owned window boundary")

    def restore_engine_shards(self, directory: Path, *, model_sha256: str,
                              optimizer_sha256: str, max_shard_bytes: int) -> dict[str, Any]:
        """Restore native state into a fresh backend, not external RNG/data order.

        A production caller must separately validate its checkpoint sidecar,
        lineage and input identities before continuing. Failure invalidates
        this backend even when native loading only partly changed its state.
        """
        try:
            self._assert_boundary()
            if self._counts != (0, 0, 0) or self.engine.micro_steps != 0:
                raise RuntimeError("checkpoint restore requires a fresh backend")
            from zero3_checkpoint import restore_engine_shards
            client, counts = restore_engine_shards(self.engine, self._config, directory,
                model_sha256=model_sha256, optimizer_sha256=optimizer_sha256,
                max_shard_bytes=max_shard_bytes)
            self._counts = counts
            self._assert_boundary()
            return client
        except BaseException as error:
            self._failed = True
            error.add_note("ZeRO-3 restore failed; destroy and reconstruct before any further use.")
            raise

    def run_window(self, batch: SFTBatch, criterion: SFTGOLoss) -> Zero3WindowUpdate:
        """Run causal CE replay, explicit overflow checking and exactly one step.

        The library cleans an overflow-skipped update; count it separately from
        an applied step. Invalid/partial execution raises and poisons the backend.
        Input tensors must remain immutable for this call. No LR schedule or
        production checkpoint is synthesized from the returned engine counters.
        """
        try:
            self._assert_boundary()
            if not isinstance(batch, SFTBatch) or not isinstance(criterion, SFTGOLoss):
                raise ValueError("backend requires SFTBatch and SFTGOLoss")
            ids, labels = batch.input_ids, batch.labels
            device = torch.device(self.engine.device)
            model = self.engine.module
            if not model.training or not self.engine.training:
                raise ValueError("backend requires training mode")
            if (not isinstance(ids, torch.Tensor) or not isinstance(labels, torch.Tensor)
                    or ids.ndim != 2 or not 2 <= ids.shape[1] <= model.seq_len
                    or ids.shape[0] > self._config["gradient_accumulation_steps"]
                    or labels.shape != ids.shape or ids.layout != torch.strided or labels.layout != torch.strided
                    or ids.dtype != torch.long or labels.dtype != torch.long
                    or ids.device != device or labels.device != device):
                raise ValueError("invalid batch shape, dtype, device or window/context budget")
            if (bool(((ids < 0) | (ids >= model.vocab_size)).any())
                    or bool((((labels < 0) | (labels >= model.vocab_size)) & labels.ne(criterion.ignore_index)).any())):
                raise ValueError("batch token ID is outside the model vocabulary")
            metadata = {}
            for name in ("attention_mask", "token_importance", "group_ids", "doxastele_mask"):
                value = getattr(batch, name)
                if value is not None:
                    if not isinstance(value, torch.Tensor) or value.shape != ids.shape:
                        raise ValueError(f"{name} must match the complete batch shape")
                    metadata[name] = value[:, 1:]
            attention = batch.attention_mask
            def losses(start: int, stop: int) -> torch.Tensor:
                logits = self.engine(ids[start:stop], attention_mask=(
                    None if attention is None else attention[start:stop]))
                return cross_entropy_per_token(logits[:, :-1].float(), labels[start:stop, 1:],
                                               ignore_index=criterion.ignore_index)
            with torch.autocast(device.type, enabled=False):
                result = backward_sftgo_window(criterion, labels[:, 1:], losses,
                    lambda loss: self.engine.backward(loss, scale_wrt_gas=False),
                    group_importance=batch.difficulty, **metadata)
            if self._engine_counts() != self._counts:
                raise RuntimeError("forward/backward changed engine step counters")
            if result.loss is None:
                self._assert_boundary()
                return Zero3WindowUpdate(result, "empty", *self._counts)
            if result.backward_calls != result.rows or self.engine._unmanaged_backward_count != result.rows:
                raise RuntimeError("engine backward count does not match the complete window")
            # ZeRO-3 0.19.6 only checks automatically for FP16, not BF16/FP32.
            # Use its accumulated partition-buffer check, not param.grad (often None).
            self.engine.optimizer.check_overflow()
            overflow = self.engine.optimizer.overflow
            if type(overflow) is not bool:
                raise RuntimeError("missing explicit optimizer overflow result")
            self.engine.step()
            counts = self._engine_counts()
            expected = (self._counts[0] + 1, self._counts[1] + int(overflow), self._counts[2] + result.rows)
            if (counts != expected or self.engine.was_step_applied() is not (not overflow)
                    or self.engine._unmanaged_backward_count != 0):
                raise RuntimeError("engine applied/skipped outcome or counters are inconsistent")
            self._counts = counts
            return Zero3WindowUpdate(result, "overflow_skipped" if overflow else "applied", *counts)
        except BaseException as error:
            self._failed = True
            error.add_note("ZeRO-3 backend invalidated; destroy and reconstruct before continuing or checkpointing.")
            raise

    def close(self) -> None:
        """Release this engine's hooks; the caller still owns its process group."""
        if not self._closed:
            self._closed = True
            self.engine.destroy()
