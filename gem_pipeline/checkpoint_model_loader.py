"""Shared checkpoint model construction without evaluation/oracle imports."""

import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

# Bare main is shared by pipeline entry points; bind only this file's GEM root.
_GEM_DIR = os.path.dirname(os.path.abspath(__file__))
while _GEM_DIR in sys.path:
    sys.path.remove(_GEM_DIR)
sys.path.insert(0, _GEM_DIR)
_cached_main = sys.modules.get("main")
_cached_main_file = getattr(_cached_main, "__file__", None)
if _cached_main is not None and (
    not isinstance(_cached_main_file, str)
    or Path(_cached_main_file).resolve() != Path(_GEM_DIR, "main.py").resolve()
):
    del sys.modules["main"]

from main import create_train_from_scratch_trainer, TrainingRunConfig
from checkpoint_metadata import (
    CheckpointMetadataError,
    validate_checkpoint_tokenizer,
    validate_checkpoint_tokenizer_bytes,
)
from reasoning_envelope import reasoning_format_from_run_config
from tokenizer import ReasoningTokenizer


class _UnsetCheckpointRunConfig:
    """Distinguish omitted validation data from a validated legacy bundle."""


_RUN_CONFIG_UNSET = _UnsetCheckpointRunConfig()


def load_eval_model_from_state(state, tokenizer_path, *,
                               d_model, num_heads, n_layers, n_kv_heads,
                               seq_len, rope_theta, d_ff, use_mla, use_moe,
                               num_experts, moe_top_k, moe_aux_coef,
                               checkpoint_path="<loaded state>",
                               checkpoint_run_config: (
                                   Mapping[str, Any]
                                   | None
                                   | _UnsetCheckpointRunConfig
                               ) = _RUN_CONFIG_UNSET,
                               actual_tokenizer_sha256: str | None = None,
                               tokenizer_bytes: bytes | None = None,
                               device: torch.device | None = None):
    """Build the eval trainer, honoring an explicit device before allocation."""
    tokenizer = (
        ReasoningTokenizer.from_bytes(
            tokenizer_bytes, source=f"snapshot of {tokenizer_path}")
        if tokenizer_bytes is not None
        else ReasoningTokenizer.load(tokenizer_path)
    )
    try:
        if tokenizer_bytes is not None:
            validate_checkpoint_tokenizer_bytes(
                checkpoint_path,
                tokenizer_bytes,
                run_config=(
                    None if isinstance(
                        checkpoint_run_config, _UnsetCheckpointRunConfig)
                    else checkpoint_run_config
                ),
                actual_tokenizer_sha256=actual_tokenizer_sha256,
            )
        elif isinstance(
                checkpoint_run_config, _UnsetCheckpointRunConfig):
            validate_checkpoint_tokenizer(checkpoint_path, tokenizer_path)
        else:
            validate_checkpoint_tokenizer(
                checkpoint_path,
                tokenizer_path,
                run_config=checkpoint_run_config,
                actual_tokenizer_sha256=actual_tokenizer_sha256,
            )
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    config = TrainingRunConfig(
        mode="scratch",
        d_model=d_model,
        num_heads=num_heads,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        seq_len=seq_len,
        rope_theta=rope_theta,
        d_ff=d_ff,
        use_mla=use_mla,
        moe_aux_coef=moe_aux_coef,
    )
    config.vocab_size = tokenizer.vocab_size
    config.use_moe = bool(use_moe)
    config.num_experts = int(num_experts)
    config.moe_top_k = int(moe_top_k)
    trainer = create_train_from_scratch_trainer(
        config, tokenizer=tokenizer, with_reference=False, device=device)
    try:
        trainer.model.load_state_dict(state)
    except RuntimeError as e:
        raise SystemExit(
            f"Checkpoint {checkpoint_path} does not match the current model config "
            f"(d_model={d_model}, num_heads={num_heads}, n_layers={n_layers}, "
            f"seq_len={seq_len}, vocab={tokenizer.vocab_size}); "
            f"regenerate the checkpoint chain "
            f"(train_synthetic_weights -> train_english_meaning -> train_evolved_weights). "
            f"Underlying error: {e}")
    setattr(
        trainer,
        "reasoning_format",
        reasoning_format_from_run_config(
            None
            if isinstance(checkpoint_run_config, _UnsetCheckpointRunConfig)
            else checkpoint_run_config),
    )
    return trainer, tokenizer
