"""Scaled milestone-1 training: multi-epoch SFT-GO on GPU/MPS (when available).

The default `train_synthetic_weights.py` runs a SINGLE epoch with a fresh optimizer.
This driver keeps ONE optimizer across N epochs (warmup + cosine LR, grad clipping),
shuffles batch order each epoch, and runs on CUDA or Apple MPS automatically -- so a
tiny model can be trained to ~Chinchilla on the verified corpus instead of seeing each
sample once.

Run from the repo root with an accelerated torch:
  .venv/bin/python gem_pipeline/train_scaled.py \
      --dataset strict_c_pipeline/data/verified/dataset.json --epochs 12 --batch-size 16
"""
import argparse
import errno
import fcntl
import importlib
import json
import math
import os
import random
import stat
import sys
import tempfile
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from itertools import islice
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Mapping, cast

import torch

sys.path.insert(0, os.path.abspath("gem_pipeline"))
sys.path.append(os.path.abspath("strict_c_pipeline"))

from main import (create_train_from_scratch_trainer, TrainingRunConfig,
                  SFTGOLoss, SFTBatch, IGNORE_INDEX, make_token_groups,
                  _alpha_diff_curriculum_unlocked, HardBucketEarlyStop,
                  _validate_alpha_diff, assert_difficulty_corpus_gradient,
                  assert_no_sft_truncation, ReasoningModelTrainer,
                  ACTIVE_PREFIX_TRAINING_MODE,
                  ACTIVE_PREFIX_TRAINING_QUANTUM,
                  _validate_active_prefix_training_config)
from src_root_loader import activate_src_root
from tokenizer import ReasoningTokenizer
from reasoning_envelope import (
    CANONICAL_REASONING_FORMAT,
    LEGACY_REASONING_FORMAT,
    normalize_reasoning_format,
    reasoning_format_from_run_config,
)
from train_tokenizer import (
    DEFAULT_OUT as CANONICAL_TOKENIZER_PATH,
    detect_training_jsonl_reasoning_format,
    read_canonical_tokenizer_manifest,
    train_canonical_bundle,
    train_to_file,
    validate_canonical_tokenizer_manifest,
    validate_training_jsonl_reasoning_format,
)
from checkpoint_metadata import (
    ARCHITECTURE_FIELDS,
    SCALED_TRAINING_STATE_SCHEMA,
    ScaledCheckpointCounters,
    ScaledCheckpointDataOrder,
    ScaledCheckpointEarlyStop,
    ScaledCheckpointTorchRngState,
    ScaledHardBucketEarlyStopState,
    architecture_run_config,
    CheckpointMetadataError,
    CheckpointParentLineage,
    SEQUENTIAL_CHECKPOINT_STAGES,
    load_checkpoint_sidecar_snapshot,
    require_canonical_checkpoint_pair_namespace,
    resolve_checkpoint_architecture,
    sha256_file,
    snapshot_checkpoint_bundle,
    snapshot_regular_file,
    snapshot_tokenizer_file,
    validate_checkpoint_sidecar_shape_agreement,
    validate_expected_checkpoint_parent_lineage,
    validate_expected_checkpoint_run_config,
    validate_expected_checkpoint_sidecar_schema,
    validate_expected_scaled_checkpoint_counters,
    validate_expected_scaled_checkpoint_data_order,
    validate_expected_scaled_checkpoint_early_stop,
    validate_expected_scaled_checkpoint_torch_rng_state,
    validate_expected_continuation_observation,
    validate_expected_milestone1_observation,
)
from milestone1_observation import (
    MILESTONE1_OBSERVATION_FIELD,
    MILESTONE1_OBSERVATION_SHA256_FIELD,
    MILESTONE1_SFT_NUM_GROUPS,
    finalize_milestone1_stage_observation,
    normalize_milestone1_update,
    prepare_milestone1_stage_observation,
    milestone1_numpy_seed_words,
    require_milestone1_seed,
    restore_milestone1_stage_observation,
)
from stage_observation_validation import (
    SCALED_INITIALIZATION_RUN_CONFIG_FIELDS,
    canonical_scaled_warmup_steps,
    validate_scaled_initialization_run_config_binding,
)


_CHECKPOINT_PAIR_WRITER_LOCK_TIMEOUT_SECONDS = 30.0
_CHECKPOINT_PAIR_WRITER_LOCK_POLL_SECONDS = 0.05


def _load_c_converter():
    """Load strict-C's converter with strict-C's ``src`` package active."""
    activate_src_root("strict_c_pipeline")
    converter_module = importlib.import_module("src.generation.converter")
    return converter_module.convert_to_jsonl


def _refuse_checkpoint_overwrite(path, overwrite=False, resume=False):
    """Guard named GEM artifacts from accidental fresh-run clobber."""
    if os.path.exists(path) and not overwrite and not resume:
        raise SystemExit(
            f"ERROR: output checkpoint already exists at {path}. Refusing to "
            f"overwrite another GEM artifact from a fresh run; pass --overwrite "
            f"to replace it intentionally, pass --resume to continue it, or "
            f"choose a different --out path.")


def _refuse_missing_resume_checkpoint(path, resume=False):
    """Fail closed when an operator asks to resume a nonexistent run."""
    if not resume:
        return
    missing = [
        candidate
        for candidate in (path, _training_state_path(path))
        if not os.path.isfile(candidate)
    ]
    if missing:
        raise SystemExit(
            "ERROR: resume requested but the complete checkpoint/training-state "
            f"pair is missing: {', '.join(missing)}. Refusing a weights-only or "
            "random-start fallback under --resume; use --init-checkpoint for an "
            "intentional weights-only warm start.")


def _with_precomputed_sft_groups(batch, num_groups):
    if not isinstance(batch, SFTBatch) or batch.group_ids is not None:
        return batch
    if batch.token_importance is None:
        return batch
    effective_mask = batch.labels.ne(IGNORE_INDEX)
    if batch.attention_mask is not None:
        effective_mask = effective_mask & batch.attention_mask.bool()
    group_ids = make_token_groups(
        batch.token_importance, num_groups, effective_mask)
    return SFTBatch(
        batch.input_ids,
        batch.labels,
        batch.attention_mask,
        batch.token_importance,
        group_ids=group_ids,
        doxastele_mask=batch.doxastele_mask,
        difficulty=batch.difficulty,
    )


def _move_sft_batch_with_device_cache(
        trainer, batch, batch_index, cache, cache_size):
    cache_size = max(0, int(cache_size))
    if cache_size <= 0:
        return trainer._move_sft_batch(batch)
    if batch_index in cache:
        moved = cache.pop(batch_index)
        cache[batch_index] = moved
        return moved
    moved = trainer._move_sft_batch(batch)
    cache[batch_index] = moved
    while len(cache) > cache_size:
        cache.pop(next(iter(cache)))
    return moved


def _parse_seq_len_buckets(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        parts = value.split(",")
    else:
        parts = list(value)
    buckets = []
    for part in parts:
        try:
            bucket = int(str(part).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"seq_len_buckets must be comma-separated positive ints, "
                f"got {value!r}") from exc
        if bucket <= 0:
            raise ValueError(
                f"seq_len_buckets must be positive, got {bucket!r}")
        buckets.append(bucket)
    buckets = tuple(sorted(set(buckets)))
    if not buckets:
        return None
    if len(buckets) < 2:
        raise ValueError("seq_len_buckets must contain at least two buckets")
    return buckets


def _validate_seq_len_buckets(seq_len_buckets, seq_len):
    if seq_len_buckets is None:
        return None
    buckets = _parse_seq_len_buckets(seq_len_buckets)
    if buckets is None:
        return None
    if buckets[0] < 2:
        raise ValueError(
            "seq_len buckets must be at least 2 so causal SFT has an "
            "input/target pair")
    if buckets[-1] > int(seq_len):
        raise ValueError(
            f"largest seq_len bucket {buckets[-1]} exceeds --seq-len {seq_len}")
    return buckets


def _validate_training_seq_len(seq_len):
    """Require space for at least one causal input/target pair."""
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
        raise ValueError(
            f"seq_len must be an integer >= 2 for causal SFT, got {seq_len!r}")
    return seq_len


class LazySFTBatches:
    _PREFLIGHT_TOKEN_BATCH_SIZE = 256

    def __init__(self, trainer, rows, seq_len, batch_size, alpha_diff,
                 num_groups, cache_size=2, row_token_cache=False,
                 doxastele_mask_cache=False, seq_len_buckets=None):
        self.trainer = trainer
        self.seq_len = seq_len
        self.seq_len_buckets = _validate_seq_len_buckets(
            seq_len_buckets, seq_len)
        self.batch_size = batch_size
        self.alpha_diff = alpha_diff
        self.num_groups = num_groups
        self.cache_size = max(0, int(cache_size))
        self.row_token_cache = bool(row_token_cache)
        self.doxastele_mask_cache = bool(doxastele_mask_cache)
        if self.row_token_cache and self.doxastele_mask_cache:
            raise ValueError(
                "row_token_cache and doxastele_mask_cache are mutually "
                "exclusive; the full row-token cache already retains the mask"
            )
        self._cache = OrderedDict()
        self._row_batch_cache = {}
        self._row_doxastele_mask_cache = {}
        self._doxastele_cache_hit_rows = 0
        self._doxastele_cache_materialized_rows = 0
        self._row_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        self._offsets = []
        self._row_required_seq_lens = []
        self._row_bucket_seq_lens = []
        self.difficulty_scalars = []
        for row in rows:
            self.difficulty_scalars.append(row[2])
            self._offsets.append(self._row_file.tell())
            self._row_file.write(json.dumps(row, separators=(",", ":")) + "\n")
            required = self._required_seq_len(row[0])
            self._row_required_seq_lens.append(required)
            self._row_bucket_seq_lens.append(self._bucket_for_required(required))
        self._row_file.flush()
        self._row_order = list(range(len(self._offsets)))
        self._rebuild_batch_plan()

    def __len__(self):
        return len(self._batch_plan)

    def close(self):
        cache = getattr(self, "_cache", None)
        if cache is not None:
            cache.clear()
        row_batch_cache = getattr(self, "_row_batch_cache", None)
        if row_batch_cache is not None:
            row_batch_cache.clear()
        row_doxastele_mask_cache = getattr(
            self, "_row_doxastele_mask_cache", None)
        if row_doxastele_mask_cache is not None:
            row_doxastele_mask_cache.clear()
        row_file = getattr(self, "_row_file", None)
        if row_file is not None:
            row_file.close()
            self._row_file = None

    def __del__(self):
        self.close()

    def _row_at(self, index):
        row_file = self._row_file
        assert row_file is not None
        row_file.seek(self._offsets[index])
        text, prompt, diff = json.loads(row_file.readline())
        return text, prompt, diff

    def _required_seq_len(self, text):
        if self.seq_len_buckets is None:
            return self.seq_len
        tokenizer = getattr(self.trainer, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "encode"):
            raise ValueError("seq_len_buckets requires trainer.tokenizer.encode")
        return len(tokenizer.encode(text)) + 1

    def _bucket_for_required(self, required):
        if self.seq_len_buckets is None:
            return self.seq_len
        for bucket in self.seq_len_buckets:
            if required <= bucket:
                return bucket
        return self.seq_len_buckets[-1]

    def _rebuild_batch_plan(self):
        if self.seq_len_buckets is None:
            self._batch_plan = [
                (self.seq_len, self._row_order[start:start + self.batch_size])
                for start in range(0, len(self._row_order), self.batch_size)
            ]
            return
        by_bucket = {bucket: [] for bucket in self.seq_len_buckets}
        for row_index in self._row_order:
            by_bucket[self._row_bucket_seq_lens[row_index]].append(row_index)
        plan = []
        for bucket in self.seq_len_buckets:
            rows = by_bucket[bucket]
            for start in range(0, len(rows), self.batch_size):
                plan.append((bucket, rows[start:start + self.batch_size]))
        self._batch_plan = plan

    def _rows_for_indices(self, row_indices):
        return [
            self._row_at(row_index)
            for row_index in row_indices
        ]

    def _cached_row_sft_batch(self, row_index, seq_len):
        cache_key = (row_index, seq_len)
        if cache_key in self._row_batch_cache:
            return self._row_batch_cache[cache_key]
        text, prompt, diff = self._row_at(row_index)
        difficulties = [diff] if self.alpha_diff > 0.0 else None
        batch = self.trainer.make_sft_batch(
            [text], seq_len=seq_len, prompts=[prompt],
            difficulties=difficulties)
        if not isinstance(batch, SFTBatch):
            return None
        self._row_batch_cache[cache_key] = batch
        return batch

    @staticmethod
    def _cat_optional_tensors(row_batches, field):
        values = [getattr(batch, field) for batch in row_batches]
        if any(value is None for value in values):
            return None
        return torch.cat(values, dim=0)

    def _batch_from_row_token_cache(self, row_indices, seq_len):
        # Production row caching used to populate one row at a time.  For a
        # batch of four that meant four separate native tokenizer calls for the
        # texts and another four for the prompts before concatenating the rows
        # back into the original batch.  Materialize all cache misses together,
        # then retain one-row views of the exact batch tensors.  Restrict this
        # optimization to the repository trainer: duck-typed test/external
        # trainers may intentionally define batch-relative make_sft_batch
        # semantics, so their established scalar-cache fallback stays intact.
        if type(self.trainer) is ReasoningModelTrainer:
            missing = [
                row_index for row_index in row_indices
                if (row_index, seq_len) not in self._row_batch_cache
            ]
            if missing:
                chunk = self._rows_for_indices(missing)
                texts = [text for text, _, _ in chunk]
                prompts = [prompt for _, prompt, _ in chunk]
                difficulties = (
                    [difficulty for _, _, difficulty in chunk]
                    if self.alpha_diff > 0.0 else None
                )
                materialized = self.trainer.make_sft_batch(
                    texts,
                    seq_len=seq_len,
                    prompts=prompts,
                    difficulties=difficulties,
                )
                if not isinstance(materialized, SFTBatch):
                    return None
                fields = (
                    "input_ids",
                    "labels",
                    "attention_mask",
                    "token_importance",
                    "group_ids",
                    "doxastele_mask",
                    "difficulty",
                )
                for field in fields:
                    value = getattr(materialized, field)
                    if value is None:
                        continue
                    if (
                        not torch.is_tensor(value)
                        or value.ndim < 1
                        or value.shape[0] != len(missing)
                    ):
                        shape = (
                            tuple(value.shape)
                            if torch.is_tensor(value) else type(value).__name__
                        )
                        raise ValueError(
                            "bulk row-token cache materialization returned "
                            f"{field} leading shape {shape}; expected batch "
                            f"dimension {len(missing)}"
                        )
                for position, row_index in enumerate(missing):
                    values = []
                    for field in fields:
                        value = getattr(materialized, field)
                        values.append(
                            None if value is None else value[position:position + 1]
                        )
                    self._row_batch_cache[(row_index, seq_len)] = SFTBatch(
                        *values)

        row_batches = []
        for row_index in row_indices:
            row_batch = self._cached_row_sft_batch(row_index, seq_len)
            if row_batch is None:
                return None
            row_batches.append(row_batch)
        if not row_batches:
            return None
        return SFTBatch(
            torch.cat([batch.input_ids for batch in row_batches], dim=0),
            torch.cat([batch.labels for batch in row_batches], dim=0),
            self._cat_optional_tensors(row_batches, "attention_mask"),
            self._cat_optional_tensors(row_batches, "token_importance"),
            group_ids=None,
            doxastele_mask=self._cat_optional_tensors(
                row_batches, "doxastele_mask"),
            difficulty=self._cat_optional_tensors(row_batches, "difficulty"),
        )

    @staticmethod
    def _validate_cached_doxastele_row(mask, row_index, seq_len):
        if not torch.is_tensor(mask):
            raise TypeError(
                "compact Doxastele cache row "
                f"{row_index} must be a torch.Tensor, got "
                f"{type(mask).__name__}"
            )
        if mask.dtype != torch.bool:
            raise ValueError(
                "compact Doxastele cache row "
                f"{row_index} must have dtype torch.bool, got {mask.dtype}"
            )
        if mask.layout != torch.strided:
            raise ValueError(
                "compact Doxastele cache row "
                f"{row_index} must use strided layout, got {mask.layout}"
            )
        expected_shape = (1, seq_len)
        if tuple(mask.shape) != expected_shape:
            raise ValueError(
                "compact Doxastele cache row shape/cardinality "
                f"{tuple(mask.shape)} for row {row_index}; expected "
                f"{expected_shape}"
            )
        if mask.device.type != "cpu":
            raise ValueError(
                "compact Doxastele cache rows must remain on CPU, got "
                f"{mask.device} for row {row_index}"
            )
        return mask

    def _batch_from_doxastele_mask_cache(self, row_indices, seq_len):
        # Do not pass the private precomputed-mask contract through duck-typed
        # or subclass trainers: they may intentionally attach batch-relative
        # semantics to make_sft_batch. Exact production type is the only cache
        # consumer, matching the full row-token cache's safety boundary.
        if type(self.trainer) is not ReasoningModelTrainer:
            return None

        keys = [(row_index, seq_len) for row_index in row_indices]
        cached = [self._row_doxastele_mask_cache.get(key) for key in keys]
        chunk = self._rows_for_indices(row_indices)
        texts = [text for text, _, _ in chunk]
        prompts = [prompt for _, prompt, _ in chunk]
        difficulties = (
            [difficulty for _, _, difficulty in chunk]
            if self.alpha_diff > 0.0 else None
        )
        if all(mask is not None for mask in cached):
            held_rows = [
                self._validate_cached_doxastele_row(
                    mask, row_index, seq_len)
                for mask, row_index in zip(cached, row_indices)
            ]
            precomputed = torch.cat(held_rows, dim=0)
            batch = self.trainer.make_sft_batch(
                texts,
                seq_len=seq_len,
                prompts=prompts,
                difficulties=difficulties,
                _precomputed_doxastele_mask=precomputed,
            )
            self._doxastele_cache_hit_rows += len(row_indices)
            return batch

        materialized = self.trainer.make_sft_batch(
            texts,
            seq_len=seq_len,
            prompts=prompts,
            difficulties=difficulties,
        )
        if not isinstance(materialized, SFTBatch):
            raise TypeError(
                "compact Doxastele cache requires make_sft_batch to return "
                f"SFTBatch, got {type(materialized).__name__}"
            )
        mask = materialized.doxastele_mask
        if not torch.is_tensor(mask):
            raise TypeError(
                "compact Doxastele cache requires a tensor doxastele_mask, got "
                f"{type(mask).__name__}"
            )
        if mask.dtype != torch.bool:
            raise ValueError(
                "compact Doxastele cache requires doxastele_mask dtype "
                f"torch.bool, got {mask.dtype}"
            )
        expected_shape = (len(row_indices), seq_len)
        if tuple(mask.shape) != expected_shape:
            raise ValueError(
                "compact Doxastele cache materialization shape/cardinality "
                f"{tuple(mask.shape)}; expected {expected_shape}"
            )
        if mask.device.type != "cpu":
            raise ValueError(
                "compact Doxastele cache materialization must remain on CPU, "
                f"got {mask.device}"
            )
        # Own the compact cache storage. The first returned batch remains
        # mutable to its caller without being able to corrupt later epochs.
        held = mask.detach().clone()
        for position, key in enumerate(keys):
            self._row_doxastele_mask_cache[key] = held[
                position:position + 1]
        self._doxastele_cache_materialized_rows += len(row_indices)
        return materialized

    def doxastele_cache_stats(self):
        """Return cumulative proof that the compact cache was exercised."""
        storages = {}
        for mask in self._row_doxastele_mask_cache.values():
            storage = mask.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        return {
            "hit_rows": self._doxastele_cache_hit_rows,
            "materialized_rows": self._doxastele_cache_materialized_rows,
            "entries": len(self._row_doxastele_mask_cache),
            "bytes": sum(storages.values()),
            "storages": len(storages),
        }

    def shuffle_rows(self, rng):
        rng.shuffle(self._row_order)
        self._cache.clear()
        self._rebuild_batch_plan()

    def row_order_state(self):
        return list(self._row_order)

    def restore_row_order(self, row_order):
        row_order = list(row_order)
        expected = len(self._offsets)
        if len(row_order) != expected:
            raise RuntimeError(
                f"saved row_order has {len(row_order)} rows; expected {expected}")
        if sorted(row_order) != list(range(expected)):
            raise RuntimeError("saved row_order is not a complete row permutation")
        self._row_order = row_order
        self._cache.clear()
        self._rebuild_batch_plan()

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index in self._cache:
            batch = self._cache.pop(index)
            self._cache[index] = batch
            return batch

        seq_len, row_indices = self._batch_plan[index]
        batch = None
        if self.row_token_cache:
            batch = self._batch_from_row_token_cache(row_indices, seq_len)
        elif self.doxastele_mask_cache:
            batch = self._batch_from_doxastele_mask_cache(
                row_indices, seq_len)
        if batch is None:
            chunk = self._rows_for_indices(row_indices)
            texts = [t for t, _, _ in chunk]
            prompts = [p for _, p, _ in chunk]
            diffs = [d for _, _, d in chunk] if self.alpha_diff > 0.0 else None
            batch = self.trainer.make_sft_batch(
                texts, seq_len=seq_len, prompts=prompts,
                difficulties=diffs)
        batch = _with_precomputed_sft_groups(batch, self.num_groups)
        if self.cache_size > 0:
            self._cache[index] = batch
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return batch

    def preflight_truncation(self, allow_truncation=False, context="SFT"):
        max_seq_len = (
            self.seq_len if self.seq_len_buckets is None
            else self.seq_len_buckets[-1])
        if self.seq_len_buckets is not None:
            over = sum(
                1 for required in self._row_required_seq_lens
                if required > max_seq_len)
        else:
            tokenizer = getattr(self.trainer, "tokenizer", None)
            if tokenizer is None:
                return 0
            encode_batch = getattr(tokenizer, "encode_batch", None)
            if callable(encode_batch):
                # Fixed-length runs used to cross the Python/Rust boundary once
                # per row during this mandatory preflight. Stream bounded chunks
                # through the tokenizer's exact native batch path instead; do not
                # retain encoded corpora or weaken the truncation count.
                over = 0
                for start in range(
                        0, len(self._offsets),
                        self._PREFLIGHT_TOKEN_BATCH_SIZE):
                    stop = min(
                        start + self._PREFLIGHT_TOKEN_BATCH_SIZE,
                        len(self._offsets),
                    )
                    texts = [self._row_at(i)[0] for i in range(start, stop)]
                    encoded_iter = iter(cast(
                        Iterable[Any], encode_batch(texts)))
                    # Consume at most one excess row. A malformed/custom
                    # tokenizer may return an unbounded generator; materializing
                    # it before cardinality validation defeats the input chunk's
                    # memory bound and can hang startup.
                    encoded = list(islice(encoded_iter, len(texts) + 1))
                    if len(encoded) != len(texts):
                        raise ValueError(
                            "tokenizer batch cardinality mismatch during SFT "
                            f"truncation preflight: encoded {len(encoded)} rows "
                            f"for {len(texts)} texts"
                        )
                    over += sum(
                        1 for token_ids in encoded
                        if len(token_ids) > max_seq_len - 1
                    )
            else:
                over = sum(1 for i in range(len(self._offsets))
                           for text, _, _ in (self._row_at(i),)
                           if len(tokenizer.encode(text)) > max_seq_len - 1)
        if over:
            current = int(getattr(self.trainer, "sft_truncation_count", 0) or 0)
            self.trainer.sft_truncation_count = current + over
        return assert_no_sft_truncation(
            self.trainer,
            allow_truncation=allow_truncation,
            context=context,
        )


def _atomic_torch_save_with_sha256(
    obj: Any,
    path: str | os.PathLike[str],
    *,
    staged_validator: Callable[[BinaryIO], None] | None = None,
) -> tuple[str, str]:
    """Publish exactly the serialized bytes whose digest is returned.

    Hashing the live destination after ``os.replace`` leaves a certification
    race: another writer can replace the checkpoint before its sidecar hashes
    it. Serialize and hash in a unique same-directory staging root, then move
    those exact bytes into place atomically. An optional validator receives a
    read-only handle to those staged bytes before publication. A sidecar can
    bind the returned digest without reopening the mutable destination.
    """
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    prefix = f".{os.path.basename(path)}.tmp."
    with tempfile.TemporaryDirectory(prefix=prefix, dir=directory) as stage:
        tmp_path = os.path.join(stage, "checkpoint.pt")
        torch.save(obj, tmp_path)
        if staged_validator is not None:
            with open(tmp_path, "rb") as staged_handle:
                staged_validator(staged_handle)
        digest = sha256_file(tmp_path)
        os.replace(tmp_path, path)
    return path, digest


def _checkpoint_pair_writer_lock_path(
    checkpoint_path: str | os.PathLike[str],
) -> str:
    """Return one stable same-directory lock name for a checkpoint path."""
    checkpoint_path = require_canonical_checkpoint_pair_namespace(
        checkpoint_path)
    basename = os.path.basename(checkpoint_path)
    directory = os.path.dirname(checkpoint_path) or "."
    os.makedirs(directory, exist_ok=True)
    return os.path.join(
        os.path.realpath(directory),
        f".{basename}.writer.lock",
    )


def _assert_checkpoint_pair_writer_lock_identity(
    lock_fd: int,
    lock_path: str,
) -> None:
    """Require the held lock descriptor to name one direct regular path."""
    try:
        descriptor_stat = os.fstat(lock_fd)
        path_stat = os.lstat(lock_path)
    except OSError as exc:
        raise CheckpointMetadataError(
            f"checkpoint writer lock identity failed at {lock_path}: {exc}"
        ) from exc
    if not stat.S_ISREG(descriptor_stat.st_mode):
        raise CheckpointMetadataError(
            f"checkpoint writer lock must be a regular file: {lock_path}")
    if not stat.S_ISREG(path_stat.st_mode):
        raise CheckpointMetadataError(
            "checkpoint writer lock path must be a direct regular "
            f"non-symlink file: {lock_path}")
    if descriptor_stat.st_nlink != 1 or path_stat.st_nlink != 1:
        raise CheckpointMetadataError(
            "checkpoint writer lock must be single-link: "
            f"{lock_path} has descriptor/path link counts "
            f"{descriptor_stat.st_nlink}/{path_stat.st_nlink}")
    if not os.path.samestat(descriptor_stat, path_stat):
        raise CheckpointMetadataError(
            "checkpoint writer lock path changed during acquisition: "
            f"{lock_path}")


@contextmanager
def _checkpoint_pair_writer_lock(
    checkpoint_path: str | os.PathLike[str],
    *,
    timeout_seconds: float = _CHECKPOINT_PAIR_WRITER_LOCK_TIMEOUT_SECONDS,
    poll_seconds: float = _CHECKPOINT_PAIR_WRITER_LOCK_POLL_SECONDS,
) -> Iterator[str]:
    """Serialize cooperating checkpoint finalizers on one persistent inode."""
    try:
        timeout_seconds = float(timeout_seconds)
        poll_seconds = float(poll_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "checkpoint writer lock timing values must be finite numbers"
        ) from exc
    if not math.isfinite(timeout_seconds) or timeout_seconds < 0.0:
        raise ValueError(
            "checkpoint writer lock timeout_seconds must be finite and >= 0")
    if not math.isfinite(poll_seconds) or poll_seconds <= 0.0:
        raise ValueError(
            "checkpoint writer lock poll_seconds must be finite and > 0")

    lock_path = _checkpoint_pair_writer_lock_path(checkpoint_path)
    no_follow = getattr(os, "O_NOFOLLOW", None)
    if no_follow is None:
        raise CheckpointMetadataError(
            "checkpoint writer locking requires O_NOFOLLOW support")
    flags = os.O_RDWR | os.O_CREAT | no_follow
    flags |= getattr(os, "O_CLOEXEC", 0)
    lock_fd = None
    try:
        try:
            lock_fd = os.open(lock_path, flags, 0o600)
        except OSError as exc:
            raise CheckpointMetadataError(
                "failed to open canonical checkpoint writer lock at "
                f"{lock_path}: {exc}") from exc
        _assert_checkpoint_pair_writer_lock_identity(lock_fd, lock_path)

        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except InterruptedError:
                continue
            except OSError as exc:
                if exc.errno not in (
                        errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise CheckpointMetadataError(
                        "checkpoint writer lock acquisition failed at "
                        f"{lock_path}: {exc}") from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise CheckpointMetadataError(
                        "timed out waiting for checkpoint writer lock at "
                        f"{lock_path} after {timeout_seconds:.3f}s") from exc
                time.sleep(min(poll_seconds, remaining))

        _assert_checkpoint_pair_writer_lock_identity(lock_fd, lock_path)
        yield lock_path
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


def _link_live_path_for_pair_rollback(
    live_path: str,
    backup_path: str,
) -> tuple[str, int, int] | None:
    """Privately retain one pre-publication path by exact inode identity."""
    try:
        live_stat = os.lstat(live_path)
    except FileNotFoundError:
        return None
    os.link(live_path, backup_path, follow_symlinks=False)
    backup_stat = os.lstat(backup_path)
    if not os.path.samestat(live_stat, backup_stat):
        raise OSError(
            "private rollback link does not preserve the live path identity: "
            f"{live_path}")
    return backup_path, live_stat.st_dev, live_stat.st_ino


def _restore_live_path_after_pair_failure(
    live_path: str,
    backup: tuple[str, int, int] | None,
) -> None:
    """Restore one prior path, or remove a path that was previously absent."""
    if backup is None:
        try:
            os.unlink(live_path)
        except FileNotFoundError:
            pass
        if os.path.lexists(live_path):
            raise OSError(
                "rollback could not restore prior absence at "
                f"{live_path}")
        return

    backup_path, prior_device, prior_inode = backup
    os.replace(backup_path, live_path)
    restored_stat = os.lstat(live_path)
    if (restored_stat.st_dev, restored_stat.st_ino) != (
            prior_device, prior_inode):
        raise OSError(
            "rollback restored the wrong path identity at "
            f"{live_path}")


def _assert_published_checkpoint_pair_matches(
    checkpoint_path: str,
    sidecar_path: str,
    *,
    checkpoint_sha256: str,
    sidecar_sha256: str,
) -> None:
    """Hold both public names and require the exact final staged bytes."""
    with snapshot_regular_file(
        checkpoint_path,
        label="published checkpoint",
        require_single_link=True,
    ) as checkpoint_snapshot:
        with snapshot_regular_file(
            sidecar_path,
            label="published checkpoint sidecar",
            require_single_link=True,
        ) as sidecar_snapshot:
            if checkpoint_snapshot.sha256 != checkpoint_sha256:
                raise CheckpointMetadataError(
                    "published checkpoint does not match its final staged "
                    f"bytes at {checkpoint_path}: expected "
                    f"{checkpoint_sha256}, got "
                    f"{checkpoint_snapshot.sha256}")
            if sidecar_snapshot.sha256 != sidecar_sha256:
                raise CheckpointMetadataError(
                    "published checkpoint sidecar does not match its final "
                    f"staged bytes at {sidecar_path}: expected "
                    f"{sidecar_sha256}, got {sidecar_snapshot.sha256}")


def _assert_final_published_checkpoint_pair_matches(
    checkpoint_path: str | os.PathLike[str],
    sidecar_path: str | os.PathLike[str],
    *,
    checkpoint_sha256: str,
    sidecar_sha256: str,
) -> None:
    """Require the canonical sidecar and exact pair at producer finalization."""
    checkpoint_path = os.fspath(checkpoint_path)
    supplied_sidecar = os.fspath(sidecar_path)
    canonical_sidecar = _training_state_path(checkpoint_path)
    if os.path.abspath(supplied_sidecar) != os.path.abspath(canonical_sidecar):
        raise CheckpointMetadataError(
            "published checkpoint sidecar is not the canonical training-state "
            f"path {canonical_sidecar}: got {supplied_sidecar}")
    _assert_published_checkpoint_pair_matches(
        checkpoint_path,
        canonical_sidecar,
        checkpoint_sha256=checkpoint_sha256,
        sidecar_sha256=sidecar_sha256,
    )


def _invalidate_canonical_checkpoint_sidecar(
    checkpoint_path: str | os.PathLike[str],
) -> str:
    """Remove and verify absence of only the derived public sidecar path."""
    canonical_sidecar = _training_state_path(os.fspath(checkpoint_path))
    try:
        os.unlink(canonical_sidecar)
    except FileNotFoundError:
        pass
    try:
        os.lstat(canonical_sidecar)
    except FileNotFoundError:
        return canonical_sidecar
    except OSError as absence_error:
        raise OSError(
            "could not verify public sidecar absence at "
            f"{canonical_sidecar}: {absence_error}") from absence_error
    raise OSError(
        "public sidecar remains after invalidation at "
        f"{canonical_sidecar}")


def _assert_published_checkpoint_pair_matches_or_invalidate(
    checkpoint_path: str | os.PathLike[str],
    sidecar_path: str | os.PathLike[str],
    *,
    checkpoint_sha256: str,
    sidecar_sha256: str,
) -> None:
    """Validate a final producer pair or remove its public metadata authority."""
    checkpoint_path = os.fspath(checkpoint_path)
    canonical_sidecar = _training_state_path(checkpoint_path)
    try:
        _assert_final_published_checkpoint_pair_matches(
            checkpoint_path,
            sidecar_path,
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
        )
    except (CheckpointMetadataError, OSError) as validation_error:
        try:
            _invalidate_canonical_checkpoint_sidecar(checkpoint_path)
        except OSError as invalidation_error:
            raise CheckpointMetadataError(
                "final published checkpoint pair validation failed and "
                "public sidecar invalidation failed; validation error: "
                f"{validation_error}; invalidation error: "
                f"{invalidation_error}") from validation_error
        raise CheckpointMetadataError(
            "final published checkpoint pair validation failed; public "
            f"sidecar invalidated at {canonical_sidecar}: "
            f"{validation_error}") from validation_error


@contextmanager
def _checkpoint_pair_finalization_rollback(
    checkpoint_path: str | os.PathLike[str],
) -> Iterator[None]:
    """Retain prior public paths until producer finalization succeeds.

    This outer rollback window complements the pair publisher's narrower
    replacement window. A persistent advisory writer lock serializes
    cooperating producers before either captures a predecessor. Any exception
    raised by publication, producer-local post-publication work, or the final
    exact-pair guard restores the exact prior checkpoint and canonical sidecar
    identities (or their individual absence). If restoration fails,
    canonical-sidecar invalidation is the bounded fail-closed fallback.
    """
    checkpoint_path = require_canonical_checkpoint_pair_namespace(
        checkpoint_path)
    directory = os.path.dirname(checkpoint_path) or "."
    os.makedirs(directory, exist_ok=True)
    canonical_sidecar = _training_state_path(checkpoint_path)
    prefix = f".{os.path.basename(checkpoint_path)}.finalize."
    with _checkpoint_pair_writer_lock(checkpoint_path):
        with tempfile.TemporaryDirectory(prefix=prefix, dir=directory) as stage:
            try:
                prior_checkpoint = _link_live_path_for_pair_rollback(
                    checkpoint_path, os.path.join(stage, "prior-checkpoint"))
                prior_sidecar = _link_live_path_for_pair_rollback(
                    canonical_sidecar, os.path.join(stage, "prior-sidecar"))
            except OSError as exc:
                raise CheckpointMetadataError(
                    "failed to preserve prior live paths for checkpoint pair "
                    f"finalization: {exc}") from exc

            try:
                yield
            except BaseException as finalization_error:
                rollback_errors = []
                for label, live_path, backup in (
                    ("checkpoint", checkpoint_path, prior_checkpoint),
                    ("sidecar", canonical_sidecar, prior_sidecar),
                ):
                    try:
                        _restore_live_path_after_pair_failure(live_path, backup)
                    except OSError as rollback_error:
                        rollback_errors.append(f"{label}: {rollback_error}")

                if rollback_errors:
                    try:
                        invalidated_sidecar = (
                            _invalidate_canonical_checkpoint_sidecar(
                                checkpoint_path))
                    except OSError as invalidation_error:
                        raise CheckpointMetadataError(
                            "checkpoint pair finalization failed, rollback "
                            "failed, and public sidecar invalidation failed; "
                            f"finalization error: {finalization_error}; rollback "
                            f"errors: {'; '.join(rollback_errors)}; invalidation "
                            f"error: {invalidation_error}"
                        ) from finalization_error
                    raise CheckpointMetadataError(
                        "checkpoint pair finalization failed and rollback "
                        "failed; public sidecar invalidated at "
                        f"{invalidated_sidecar}; finalization error: "
                        f"{finalization_error}; rollback errors: "
                        f"{'; '.join(rollback_errors)}"
                    ) from finalization_error

                if isinstance(finalization_error, CheckpointMetadataError):
                    raise CheckpointMetadataError(
                        "checkpoint pair finalization failed; prior live paths "
                        f"restored: {finalization_error}"
                    ) from finalization_error
                finalization_error.add_note(
                    "checkpoint pair finalization failed; prior live paths "
                    "restored")
                raise


def _atomic_torch_save_pair_with_sha256(
    obj: Any,
    path: str | os.PathLike[str],
    *,
    sidecar_writer: Callable[[str, str], str | os.PathLike[str]],
    staged_validator: Callable[[BinaryIO], None] | None = None,
    expected_stage: str | None = None,
    expected_reasoning_format: str | None = None,
    expected_tokenizer_sha256: str | None = None,
    expected_architecture: Mapping[str, Any] | None = None,
    expected_vocab_size: int | None = None,
    expected_parent_lineage: CheckpointParentLineage | None = None,
    expected_milestone1_observation: Mapping[str, Any] | None = None,
    expected_continuation_observation: Mapping[str, Any] | None = None,
    expected_run_config: Mapping[str, Any] | None = None,
    expected_sidecar_schema: str | None = None,
    expected_scaled_counters: ScaledCheckpointCounters | None = None,
    expected_scaled_data_order: ScaledCheckpointDataOrder | None = None,
    expected_scaled_early_stop: ScaledCheckpointEarlyStop | None = None,
    expected_scaled_torch_rng_state: (
        ScaledCheckpointTorchRngState | None
    ) = None,
) -> tuple[str, str, str, str]:
    """Stage a checkpoint and its digest-bound sidecar before exposure.

    ``sidecar_writer`` receives the private staged checkpoint path and its
    SHA-256 digest. It must fully serialize the sidecar at the exact derived
    training-state path and return that path. Neither live destination changes
    until both staged files exist and the checkpoint digest is stable.

    Publishing the two names still requires two ``os.replace`` calls. If either
    call or exact post-publication validation fails, private same-directory
    hard links restore the prior live paths before the helper raises. A crash,
    process exit, later write, or rollback failure can still leave a mismatched
    pair, which checkpoint consumers reject; this helper does not claim
    filesystem-atomic pair commit or crash recovery.
    """
    if not callable(sidecar_writer):
        raise TypeError("sidecar_writer must be callable")
    validated_expected_sidecar_schema = None
    if expected_sidecar_schema is not None:
        validated_expected_sidecar_schema = (
            validate_expected_checkpoint_sidecar_schema(
                expected_sidecar_schema)
        )
    validated_expected_scaled_counters = None
    if expected_scaled_counters is not None:
        if validated_expected_sidecar_schema != SCALED_TRAINING_STATE_SCHEMA:
            raise ValueError(
                "expected_scaled_counters requires expected_sidecar_schema="
                f"{SCALED_TRAINING_STATE_SCHEMA!r}"
            )
        validated_expected_scaled_counters = (
            validate_expected_scaled_checkpoint_counters(
                expected_scaled_counters)
        )
    validated_expected_scaled_data_order = None
    if expected_scaled_data_order is not None:
        if validated_expected_sidecar_schema != SCALED_TRAINING_STATE_SCHEMA:
            raise ValueError(
                "expected_scaled_data_order requires expected_sidecar_schema="
                f"{SCALED_TRAINING_STATE_SCHEMA!r}"
            )
        validated_expected_scaled_data_order = (
            validate_expected_scaled_checkpoint_data_order(
                expected_scaled_data_order)
        )
    validated_expected_scaled_early_stop = None
    if expected_scaled_early_stop is not None:
        if validated_expected_sidecar_schema != SCALED_TRAINING_STATE_SCHEMA:
            raise ValueError(
                "expected_scaled_early_stop requires expected_sidecar_schema="
                f"{SCALED_TRAINING_STATE_SCHEMA!r}"
            )
        validated_expected_scaled_early_stop = (
            validate_expected_scaled_checkpoint_early_stop(
                expected_scaled_early_stop)
        )
    validated_expected_scaled_torch_rng_state = None
    if expected_scaled_torch_rng_state is not None:
        if validated_expected_sidecar_schema != SCALED_TRAINING_STATE_SCHEMA:
            raise ValueError(
                "expected_scaled_torch_rng_state requires "
                "expected_sidecar_schema="
                f"{SCALED_TRAINING_STATE_SCHEMA!r}"
            )
        validated_expected_scaled_torch_rng_state = (
            validate_expected_scaled_checkpoint_torch_rng_state(
                expected_scaled_torch_rng_state)
        )
    if (
        expected_stage is not None
        and expected_stage not in SEQUENTIAL_CHECKPOINT_STAGES
    ):
        raise ValueError(
            "expected_stage must be one of "
            f"{SEQUENTIAL_CHECKPOINT_STAGES!r}, got {expected_stage!r}")
    if (
        expected_reasoning_format is not None
        and (
            not isinstance(expected_reasoning_format, str)
            or expected_reasoning_format not in (
                CANONICAL_REASONING_FORMAT,
                LEGACY_REASONING_FORMAT,
            )
        )
    ):
        raise ValueError(
            "expected_reasoning_format must be "
            f"{CANONICAL_REASONING_FORMAT!r} or "
            f"{LEGACY_REASONING_FORMAT!r}, got "
            f"{expected_reasoning_format!r}")
    if expected_tokenizer_sha256 is not None and (
        not isinstance(expected_tokenizer_sha256, str)
        or len(expected_tokenizer_sha256) != 64
        or any(
            char not in "0123456789abcdef"
            for char in expected_tokenizer_sha256
        )
    ):
        raise ValueError(
            "expected_tokenizer_sha256 must be a lowercase SHA-256 digest, "
            f"got {expected_tokenizer_sha256!r}")
    validated_expected_architecture = None
    if expected_architecture is not None:
        if not isinstance(expected_architecture, Mapping):
            raise TypeError("expected_architecture must be a mapping")
        try:
            normalized_expected_architecture = architecture_run_config(
                expected_architecture)
        except CheckpointMetadataError as exc:
            raise CheckpointMetadataError(
                f"expected_architecture is invalid: {exc}") from exc
        validated_expected_architecture = {
            field: normalized_expected_architecture[field]
            for field in ARCHITECTURE_FIELDS
        }
    if expected_vocab_size is not None and (
        isinstance(expected_vocab_size, bool)
        or not isinstance(expected_vocab_size, int)
        or expected_vocab_size < 1
    ):
        raise ValueError(
            "expected_vocab_size must be a positive integer, got "
            f"{expected_vocab_size!r}")
    validated_expected_parent_lineage = None
    if expected_parent_lineage is not None:
        validated_expected_parent_lineage = (
            validate_expected_checkpoint_parent_lineage(
                expected_parent_lineage)
        )
    validated_expected_milestone1_observation = None
    if expected_milestone1_observation is not None:
        validated_expected_milestone1_observation = (
            validate_expected_milestone1_observation(
                expected_milestone1_observation,
                expected_stage=expected_stage,
            )
        )
    validated_expected_continuation_observation = None
    if expected_continuation_observation is not None:
        validated_expected_continuation_observation = (
            validate_expected_continuation_observation(
                expected_continuation_observation,
                expected_stage=expected_stage,
            )
        )
    validated_expected_run_config = None
    if expected_run_config is not None:
        validated_expected_run_config = validate_expected_checkpoint_run_config(
            expected_run_config,
            expected_stage=expected_stage,
        )
    path = require_canonical_checkpoint_pair_namespace(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    live_sidecar = _training_state_path(path)
    prefix = f".{os.path.basename(path)}.tmp."
    with tempfile.TemporaryDirectory(prefix=prefix, dir=directory) as stage:
        staged_checkpoint = os.path.join(stage, "checkpoint.pt")
        torch.save(obj, staged_checkpoint)
        if staged_validator is not None:
            with open(staged_checkpoint, "rb") as staged_handle:
                staged_validator(staged_handle)
        checkpoint_sha256 = sha256_file(staged_checkpoint)
        staged_sidecar = os.fspath(sidecar_writer(
            staged_checkpoint, checkpoint_sha256))
        expected_sidecar = _training_state_path(staged_checkpoint)
        if os.path.abspath(staged_sidecar) != os.path.abspath(expected_sidecar):
            raise CheckpointMetadataError(
                "sidecar_writer must return the exact staged training-state "
                f"path {expected_sidecar}, got {staged_sidecar}")
        try:
            checkpoint_stat = os.lstat(staged_checkpoint)
        except OSError as exc:
            raise CheckpointMetadataError(
                "staged checkpoint could not be inspected after sidecar "
                f"construction at {staged_checkpoint}: {exc}") from exc
        if not stat.S_ISREG(checkpoint_stat.st_mode):
            raise CheckpointMetadataError(
                "staged checkpoint must be a regular non-symlink file: "
                f"{staged_checkpoint}")
        if checkpoint_stat.st_nlink != 1:
            raise CheckpointMetadataError(
                "staged checkpoint must be a single-link regular non-symlink "
                f"file: {staged_checkpoint} has link count "
                f"{checkpoint_stat.st_nlink}")
        try:
            sidecar_stat = os.lstat(expected_sidecar)
        except OSError as exc:
            raise CheckpointMetadataError(
                "sidecar_writer did not produce the staged training-state "
                f"file at {expected_sidecar}: {exc}") from exc
        if not stat.S_ISREG(sidecar_stat.st_mode):
            raise CheckpointMetadataError(
                "staged training-state sidecar must be a regular non-symlink "
                f"file: {expected_sidecar}")
        if sidecar_stat.st_nlink != 1:
            raise CheckpointMetadataError(
                "staged training-state sidecar must be a single-link regular "
                f"non-symlink file: {expected_sidecar} has link count "
                f"{sidecar_stat.st_nlink}")
        with snapshot_regular_file(
            staged_checkpoint,
            label="staged checkpoint",
            require_single_link=True,
        ) as checkpoint_snapshot:
            if checkpoint_snapshot.sha256 != checkpoint_sha256:
                raise CheckpointMetadataError(
                    "staged checkpoint changed during sidecar construction; "
                    "refusing to publish an unbound pair")
            with snapshot_regular_file(
                expected_sidecar,
                label="staged training-state sidecar",
                require_single_link=True,
            ) as sidecar_snapshot:
                sidecar_payload = load_checkpoint_sidecar_snapshot(
                    sidecar_snapshot,
                    checkpoint_path=staged_checkpoint,
                    actual_checkpoint_sha256=checkpoint_snapshot.sha256,
                )
                validate_checkpoint_sidecar_shape_agreement(
                    checkpoint_snapshot,
                    sidecar_payload,
                    checkpoint_path=staged_checkpoint,
                    expected_stage=expected_stage,
                    expected_reasoning_format=expected_reasoning_format,
                    expected_tokenizer_sha256=expected_tokenizer_sha256,
                    expected_architecture=validated_expected_architecture,
                    expected_vocab_size=expected_vocab_size,
                    expected_parent_lineage=(
                        validated_expected_parent_lineage),
                    expected_milestone1_observation=(
                        validated_expected_milestone1_observation),
                    expected_continuation_observation=(
                        validated_expected_continuation_observation),
                    expected_run_config=validated_expected_run_config,
                    expected_sidecar_schema=(
                        validated_expected_sidecar_schema),
                    expected_scaled_counters=(
                        validated_expected_scaled_counters),
                    expected_scaled_data_order=(
                        validated_expected_scaled_data_order),
                    expected_scaled_early_stop=(
                        validated_expected_scaled_early_stop),
                    expected_scaled_torch_rng_state=(
                        validated_expected_scaled_torch_rng_state),
                )
                checkpoint_snapshot.assert_unchanged()
                sidecar_snapshot.assert_unchanged()
                sidecar_sha256 = sidecar_snapshot.sha256

        try:
            prior_checkpoint = _link_live_path_for_pair_rollback(
                path, os.path.join(stage, "prior-checkpoint"))
            prior_sidecar = _link_live_path_for_pair_rollback(
                live_sidecar, os.path.join(stage, "prior-sidecar"))
        except OSError as exc:
            raise CheckpointMetadataError(
                "failed to preserve prior live paths before publication: "
                f"{exc}") from exc

        publication_phase = "checkpoint publication"
        try:
            os.replace(staged_checkpoint, path)
            publication_phase = "sidecar publication"
            os.replace(expected_sidecar, live_sidecar)
            publication_phase = "post-publication validation"
            _assert_published_checkpoint_pair_matches(
                path,
                live_sidecar,
                checkpoint_sha256=checkpoint_sha256,
                sidecar_sha256=sidecar_sha256,
            )
        except (CheckpointMetadataError, OSError) as publication_error:
            rollback_errors = []
            for label, live_path, backup in (
                ("checkpoint", path, prior_checkpoint),
                ("sidecar", live_sidecar, prior_sidecar),
            ):
                try:
                    _restore_live_path_after_pair_failure(live_path, backup)
                except OSError as rollback_error:
                    rollback_errors.append(f"{label}: {rollback_error}")
            if rollback_errors:
                raise CheckpointMetadataError(
                    f"{publication_phase} failed and rollback "
                    "failed; "
                    f"publication error: {publication_error}; rollback "
                    f"errors: {'; '.join(rollback_errors)}") from publication_error
            raise CheckpointMetadataError(
                f"{publication_phase} failed; prior live paths "
                "restored: "
                f"{publication_error}") from publication_error
    return path, checkpoint_sha256, live_sidecar, sidecar_sha256


def _atomic_torch_save(obj, path):
    published_path, _ = _atomic_torch_save_with_sha256(obj, path)
    return published_path


def _assert_published_checkpoint_sha256(path, expected_sha256):
    """Validate one published checkpoint when no pair contract is available.

    Canonical pair producers use ``_assert_published_checkpoint_pair_matches``
    so their final boundary also authenticates the sidecar and both link
    counts. This narrower helper remains for standalone artifact checks.
    """
    if (not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(char not in "0123456789abcdef"
                   for char in expected_sha256)):
        raise CheckpointMetadataError(
            "expected_sha256 must be a lowercase SHA-256 digest")
    try:
        with snapshot_regular_file(
                path, label="published checkpoint") as checkpoint_snapshot:
            actual_sha256 = checkpoint_snapshot.sha256
    except (CheckpointMetadataError, OSError) as exc:
        raise CheckpointMetadataError(
            f"published checkpoint changed before metadata commit at {path}: "
            f"{exc}; refusing to certify replacement weights"
        ) from exc
    if actual_sha256 != expected_sha256:
        raise CheckpointMetadataError(
            f"published checkpoint changed before metadata commit at {path}: "
            f"expected {expected_sha256}, got {actual_sha256}; refusing to "
            "certify replacement weights"
        )
    return actual_sha256


def _sha256_file(path):
    """Return a stable content identity without loading a large artifact at once."""
    try:
        return sha256_file(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"required resume/warm-start input does not exist: {path}") from exc


def build_batches(trainer, jsonl_path, seq_len, batch_size, alpha_diff=0.0,
                  seed=0, num_groups=4, cache_size=2,
                  row_token_cache=False, doxastele_mask_cache=False,
                  seq_len_buckets=None,
                  pre_shuffle_rows=False, preloaded_rows=None):
    # axis-C F5: when alpha_diff>0, read the per-row difficulty.scalar sidecar + feed it into SFTBatch so the
    # scaled trainer's SFTGOLoss can do worst-difficulty-group DRO. Default 0.0 -> difficulty not loaded/passed
    # (byte-identical to the pre-axis-C path).
    rows = (
        trainer.load_jsonl_pairs_with_difficulty(jsonl_path)
        if preloaded_rows is None else preloaded_rows
    )
    if alpha_diff > 0.0 or pre_shuffle_rows:
        # codex MED 3: worst-difficulty-group DRO groups WITHIN each batch, so a difficulty-sorted/clustered
        # corpus would yield homogeneous batches and the DRO collapses to a per-batch mean add-on (corpus-level
        # N_eff passes but per-step resolution is gone). Deterministically shuffle rows (seeded) before batching
        # so each batch mixes difficulty levels. Standalone alpha_diff=0 stays byte-identical unless a paired
        # A/B caller opts into the same pre-shuffle for both arms.
        import random
        random.Random(seed).shuffle(rows)
    return LazySFTBatches(
        trainer, rows, seq_len, batch_size, alpha_diff, num_groups,
        cache_size=cache_size, row_token_cache=row_token_cache,
        doxastele_mask_cache=doxastele_mask_cache,
        seq_len_buckets=seq_len_buckets), len(rows)


def _assert_corpus_gradient(difficulty_scalars, min_bucket_count, num_groups=4,
                            n_eff_floor=2.0, min_bucket_fraction=0.10):
    """Production gradient gate (codex MED 4): the A/B refuses a no-gradient corpus before spending compute; the
    PRODUCTION trainer must too. Measure at the EXACT make_difficulty_groups robust grouping the DRO sorts on --
    NOT difficulty_gradient_report's half-open edges, which DRIFT from make_difficulty_groups' clip-and-floor on
    boundary scalars (smoke showed bucket 2 = 0 vs 94, N_eff 2.84 vs 3.04). The edges-rule means the gate must
    sort identically to the DRO. RAISE on a degenerate corpus (N_eff < floor or < 2 populated buckets)."""
    return assert_difficulty_corpus_gradient(
        difficulty_scalars,
        min_bucket_count,
        num_groups=num_groups,
        n_eff_floor=n_eff_floor,
        min_bucket_fraction=min_bucket_fraction,
    )


def _assert_finite_checkpoint(model, checkpoint_path):
    """Refuse to save a numerically-poisoned checkpoint (codex audit HIGH #9, 2026-07-02).

    Mirrors run_grpo_reinforcement's pre-save guard: AdamW under a nonfinite LR / a NaN gradient /
    an overflow can leave every parameter NaN/inf, and torch.save has no opinion about that. An SFT
    checkpoint is byte-indistinguishable from a good one until it poisons the next chain stage, so
    fail loudly here instead.
    """
    nonfinite = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if nonfinite:
        raise ValueError(
            f"train_scaled produced a NON-FINITE checkpoint ({len(nonfinite)} param tensor(s) "
            f"have NaN/inf, e.g. {nonfinite[0]}). Refusing to save {checkpoint_path}: a poisoned "
            f"checkpoint must not enter the sequential training chain.")


def _training_state_path(checkpoint_path):
    root, ext = os.path.splitext(checkpoint_path)
    return f"{root}.train_state{ext or '.pt'}"


def _validate_checkpoint_mode(
        checkpoint_path, tokenizer_path, *, resume=False,
        init_checkpoint_path=None, rebuild_tokenizer=False,
        prebuilt_jsonl=False):
    """Keep exact resume and weights-only warm start as distinct operations."""
    if resume and init_checkpoint_path is not None:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    if resume:
        if rebuild_tokenizer:
            raise ValueError(
                "--resume cannot rebuild the tokenizer; resume requires the exact "
                "tokenizer content recorded by the training-state sidecar")
        if not prebuilt_jsonl:
            raise ValueError(
                "--resume requires --prebuilt-jsonl so conversion cannot rewrite "
                "the training corpus before its SHA-256 identity is validated")
    if init_checkpoint_path is not None:
        if rebuild_tokenizer:
            raise ValueError(
                "--init-checkpoint cannot rebuild the tokenizer; warm starts require "
                "the source checkpoint's exact token-to-ID mapping")
        if os.path.abspath(init_checkpoint_path) == os.path.abspath(checkpoint_path):
            raise ValueError(
                "--init-checkpoint must differ from --out; warm start writes a new run")
        if not os.path.isfile(init_checkpoint_path):
            raise FileNotFoundError(
                f"warm-start checkpoint does not exist: {init_checkpoint_path}")
    if rebuild_tokenizer and os.path.lexists(tokenizer_path):
        raise FileExistsError(
            "--rebuild-tokenizer requires an absent/new tokenizer path; "
            f"refusing to replace {tokenizer_path} and silently invalidate "
            "tokenizer-bound checkpoints")
    if (resume or init_checkpoint_path is not None) and not os.path.isfile(tokenizer_path):
        raise FileNotFoundError(
            f"resume/warm-start tokenizer does not exist: {tokenizer_path}")


def _numpy_module():
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _seed_numpy(seed):
    seed_words = milestone1_numpy_seed_words(seed)
    np = _numpy_module()
    if np is not None:
        np.random.seed(seed_words[0] if len(seed_words) == 1 else seed_words)


def _numpy_random_state():
    np = _numpy_module()
    if np is None:
        return None
    name, state, pos, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "name": str(name),
        "state": state.astype("uint32").tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _restore_numpy_random_state(state):
    if state is None:
        return
    np = _numpy_module()
    if np is None:
        return
    if isinstance(state, dict):
        np.random.set_state((
            str(state["name"]),
            np.array(state["state"], dtype="uint32"),
            int(state["pos"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        ))
        return
    # Legacy pre-safe-load sidecars stored numpy's raw tuple. This path is
    # reachable only after an operator has explicitly trusted legacy pickle
    # loading via --trust-training-state.
    np.random.set_state(state)


def _mib(value):
    return f"{float(value) / (1024.0 * 1024.0):.1f}MiB"


def _mps_memory_summary(device):
    if torch.device(device).type != "mps":
        return ""
    mps = getattr(torch, "mps", None)
    if mps is None:
        return ""
    fields = [
        ("current_allocated_memory", "mps_current"),
        ("driver_allocated_memory", "mps_driver"),
        ("recommended_max_memory", "mps_recommended"),
    ]
    parts = []
    for func_name, label in fields:
        fn = getattr(mps, func_name, None)
        if not callable(fn):
            return ""
        try:
            parts.append(f"{label}={_mib(fn())}")
        except RuntimeError:
            return ""
    return " ".join(parts)


def _synchronize_device(device):
    if torch.device(device).type != "mps":
        return
    mps = getattr(torch, "mps", None)
    sync = getattr(mps, "synchronize", None) if mps is not None else None
    if callable(sync):
        sync()


def _maybe_empty_mps_cache(device, enabled):
    if not enabled or torch.device(device).type != "mps":
        return
    mps = getattr(torch, "mps", None)
    empty_cache = getattr(mps, "empty_cache", None) if mps is not None else None
    if callable(empty_cache):
        empty_cache()


def _apply_deterministic_algorithms(enabled):
    if enabled:
        torch.use_deterministic_algorithms(True, warn_only=False)


def _deterministic_sdpa_context(enabled) -> Any:
    if not enabled:
        return nullcontext()
    attention = getattr(getattr(torch, "nn", None), "attention", None)
    sdpa_kernel = getattr(attention, "sdpa_kernel", None) if attention is not None else None
    sdp_backend = getattr(attention, "SDPBackend", None) if attention is not None else None
    math_backend = getattr(sdp_backend, "MATH", None) if sdp_backend is not None else None
    if callable(sdpa_kernel) and math_backend is not None:
        return sdpa_kernel([math_backend])
    return nullcontext()


def _canonical_device_alias(value):
    """Normalize equivalent torch device aliases for resume compatibility checks."""
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError, ValueError):
        return str(value)
    if device.type == "cuda":
        index = 0 if device.index is None else int(device.index)
        return f"cuda:{index}"
    if device.type in ("cpu", "mps"):
        return device.type
    return str(device)


def _validated_experiment_provenance(
        value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Detach an optional JSON-safe experiment identity for exact recovery."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or not value:
        raise ValueError("experiment_provenance must be a non-empty mapping")
    if any(not isinstance(key, str) or not key for key in value):
        raise ValueError("experiment_provenance keys must be non-empty strings")
    try:
        payload = json.dumps(
            dict(value), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("experiment_provenance must be finite JSON") from exc
    clean = json.loads(payload)
    if clean != value:
        raise ValueError(
            "experiment_provenance must use canonical JSON value types")
    return clean


def _run_config_for_state(
        jsonl_path, tokenizer_path, epochs, batch_size, seq_len, d_model,
        num_heads, n_layers, lr, use_moe, num_experts, moe_top_k, bf16,
        prebuilt_jsonl, alpha_diff, seed, device, seq_len_buckets=None,
        pre_shuffle_rows=False, vocab_size=None, jsonl_sha256=None,
        tokenizer_sha256=None, deterministic_algorithms=False,
        n_kv_heads=None, rope_theta=10000.0, d_ff=None, use_mla=False,
        moe_aux_coef=0.01, reasoning_format=None,
        active_prefix_training=True,
        active_prefix_mode=ACTIVE_PREFIX_TRAINING_MODE,
        active_prefix_quantum=ACTIVE_PREFIX_TRAINING_QUANTUM):
    (
        active_prefix_training,
        active_prefix_mode,
        active_prefix_quantum,
    ) = _validate_active_prefix_training_config(
        active_prefix_training,
        active_prefix_mode,
        active_prefix_quantum,
    )
    architecture = {
        "d_model": int(d_model),
        "num_heads": int(num_heads),
        "n_layers": int(n_layers),
        "n_kv_heads": int(num_heads if n_kv_heads in (None, 0) else n_kv_heads),
        "seq_len": int(seq_len),
        "rope_theta": float(rope_theta),
        "d_ff": int(4 * d_model if d_ff in (None, 0) else d_ff),
        "use_mla": bool(use_mla),
        "use_moe": bool(use_moe),
        "num_experts": int(num_experts),
        "moe_top_k": int(moe_top_k),
        "moe_aux_coef": float(moe_aux_coef),
    }
    return architecture_run_config(architecture, source_run_config={
        "jsonl": os.path.abspath(jsonl_path),
        "jsonl_sha256": (
            _sha256_file(jsonl_path) if jsonl_sha256 is None else jsonl_sha256),
        "tokenizer": os.path.abspath(tokenizer_path),
        "reasoning_format": normalize_reasoning_format(reasoning_format),
        "tokenizer_sha256": (
            _sha256_file(tokenizer_path)
            if tokenizer_sha256 is None else tokenizer_sha256),
        "vocab_size": None if vocab_size is None else int(vocab_size),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "bf16": bool(bf16),
        "prebuilt_jsonl": bool(prebuilt_jsonl),
        "response_mask_version": "full-text-offsets-v1",
        "alpha_diff": float(alpha_diff),
        "seed": int(seed),
        "device": _canonical_device_alias(device),
        "seq_len_buckets": (
            None if seq_len_buckets is None else list(seq_len_buckets)),
        "pre_shuffle_rows": bool(pre_shuffle_rows),
        "deterministic_algorithms": bool(deterministic_algorithms),
        "active_prefix_training": active_prefix_training,
        "active_prefix_mode": active_prefix_mode,
        "active_prefix_quantum": active_prefix_quantum,
    }, stage="milestone1")


def _assert_saved_input_fingerprints(
        state, jsonl_path, tokenizer_path, state_path,
        *, jsonl_sha256=None, tokenizer_sha256=None):
    """Validate mutable training inputs before restoring any model/optimizer state."""
    saved_config = state.get("run_config")
    if not isinstance(saved_config, dict):
        raise RuntimeError(f"{state_path}: missing run_config; refusing resume")
    current_fingerprints = {}
    for key, path in (
            ("jsonl_sha256", jsonl_path),
            ("tokenizer_sha256", tokenizer_path)):
        saved = saved_config.get(key)
        if (not isinstance(saved, str) or len(saved) != 64
                or any(char not in "0123456789abcdef" for char in saved)):
            raise RuntimeError(
                f"{state_path}: missing or invalid {key}; legacy path-only "
                "training state cannot be resumed safely")
        current = (
            jsonl_sha256
            if key == "jsonl_sha256" and jsonl_sha256 is not None
            else (
                tokenizer_sha256
                if key == "tokenizer_sha256" and tokenizer_sha256 is not None
                else _sha256_file(path)
            )
        )
        current_fingerprints[key] = current
        if current != saved:
            raise RuntimeError(
                f"{state_path}: {key} mismatch for {path}; refusing resume "
                f"(saved {saved}, current {current})")
    return current_fingerprints


_WARM_START_CONFIG_FIELDS = (
    "tokenizer_sha256", "vocab_size", "seq_len", "d_model", "num_heads",
    "n_layers", "n_kv_heads", "rope_theta", "d_ff", "use_mla",
    "use_moe", "num_experts", "moe_top_k", "moe_aux_coef",
    "reasoning_format",
)


def _assert_warm_start_compatible(state, current_config, state_path):
    """Require architecture and token-ID compatibility, but allow a new corpus."""
    saved_config = state.get("run_config")
    if not isinstance(saved_config, dict):
        raise RuntimeError(
            f"{state_path}: missing run_config; refusing checkpoint warm start")
    mismatches = {}
    for key in _WARM_START_CONFIG_FIELDS:
        saved = saved_config.get(key)
        current = current_config.get(key)
        if saved is None:
            mismatches[key] = ("<missing>", current)
        elif saved != current:
            mismatches[key] = (saved, current)
    if mismatches:
        raise RuntimeError(
            f"{state_path}: warm-start architecture/tokenizer mismatch: {mismatches}")


def _assert_training_state_compatible(state, current_config, state_path):
    saved_config = state.get("run_config")
    if not isinstance(saved_config, dict):
        raise RuntimeError(f"{state_path}: missing run_config; refusing optimizer resume")
    saved_config = dict(saved_config)
    active_prefix_keys = (
        "active_prefix_training",
        "active_prefix_mode",
        "active_prefix_quantum",
    )
    missing_current_active_prefix = [
        key for key in active_prefix_keys if key not in current_config
    ]
    if missing_current_active_prefix:
        raise RuntimeError(
            f"{state_path}: current run_config is missing active-prefix "
            f"identity {missing_current_active_prefix}; refusing optimizer resume"
        )
    missing_saved_active_prefix = [
        key for key in active_prefix_keys if key not in saved_config
    ]
    if (
        len(missing_saved_active_prefix) == len(active_prefix_keys)
        and current_config.get("active_prefix_training") is False
    ):
        # Pre-feature checkpoints always trained at full width.  That behavior
        # is exactly the explicitly disabled mode; mode/quantum are inert while
        # disabled, so bind them to the requested disabled contract for compare.
        saved_config.update(
            {
                key: current_config[key]
                for key in active_prefix_keys
            }
        )
    if (
            "pre_shuffle_rows" not in saved_config
            and not current_config.get("pre_shuffle_rows")):
        saved_config["pre_shuffle_rows"] = False
    mismatches = {}
    for key, value in current_config.items():
        saved_value = saved_config.get(key)
        if key == "prebuilt_jsonl":
            # A fresh run may convert first (False), while safe resume must skip
            # conversion (True). SHA-256 above binds the resulting JSONL bytes;
            # the preparation mode is not part of training-state identity.
            continue
        if key == "device":
            if _canonical_device_alias(saved_value) != _canonical_device_alias(value):
                mismatches[key] = (saved_value, value)
            continue
        if saved_value != value:
            mismatches[key] = (saved_value, value)
    if mismatches:
        raise RuntimeError(
            f"{state_path}: run_config mismatch; refusing optimizer resume: "
            f"{mismatches}")


def _preserve_resume_initialization_lineage(
    saved_run_config: Mapping[str, Any],
    prior_observation: Mapping[str, Any],
    current_run_config: dict[str, Any],
    state_path: str,
) -> None:
    """Validate and retain the original scaled initialization across resume."""
    try:
        binding = validate_scaled_initialization_run_config_binding(
            prior_observation.get("initialization"),
            saved_run_config,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{state_path}: invalid warm-start initialization lineage; "
            f"refusing optimizer resume: {exc}") from exc
    if binding["initialization_run_config_fields_present"]:
        for field in SCALED_INITIALIZATION_RUN_CONFIG_FIELDS:
            current_run_config[field] = saved_run_config[field]


def _tokenizer_manifest_provenance(run_config):
    """Validate optional initial-tokenizer provenance before propagation."""
    if run_config is None:
        return None, None
    path = run_config.get("tokenizer_manifest")
    digest = run_config.get("tokenizer_manifest_sha256")
    if path is None and digest is None:
        return None, None
    if not isinstance(path, str) or not path:
        raise CheckpointMetadataError(
            "checkpoint run_config has invalid tokenizer_manifest path")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise CheckpointMetadataError(
            "checkpoint run_config has invalid tokenizer_manifest_sha256")
    return path, digest


def _optimizer_state_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _hard_bucket_early_stop_state(early_stopper):
    return {
        "best": (
            None if early_stopper.best is None
            else float(early_stopper.best)
        ),
        "epochs_without_improvement": int(
            early_stopper.epochs_without_improvement),
        "patience": int(early_stopper.patience),
        "min_delta": float(early_stopper.min_delta),
    }


def _restore_hard_bucket_early_stop_state(
        early_stopper, state, state_path):
    if state is None:
        return
    if not isinstance(state, dict):
        raise RuntimeError(
            f"{state_path}: hard_bucket_early_stop_state must be a dict")
    saved_patience = state.get("patience")
    if (isinstance(saved_patience, bool)
            or not isinstance(saved_patience, int)
            or saved_patience < 1):
        raise RuntimeError(
            f"{state_path}: invalid hard_bucket early-stop "
            f"patience={saved_patience!r}")
    if int(saved_patience) != int(early_stopper.patience):
        raise RuntimeError(
            f"{state_path}: hard_bucket early-stop patience mismatch; "
            f"saved {state.get('patience')}, current {early_stopper.patience}")
    saved_min_delta = state.get("min_delta", 0.0)
    if (isinstance(saved_min_delta, bool)
            or not isinstance(saved_min_delta, (int, float))
            or not math.isfinite(saved_min_delta)):
        raise RuntimeError(
            f"{state_path}: invalid hard_bucket early-stop "
            f"min_delta={saved_min_delta!r}")
    if float(saved_min_delta) != float(early_stopper.min_delta):
        raise RuntimeError(
            f"{state_path}: hard_bucket early-stop min_delta mismatch; "
            f"saved {state.get('min_delta')}, current {early_stopper.min_delta}")
    best = state.get("best")
    if best is not None:
        if (isinstance(best, bool) or not isinstance(best, (int, float))
                or not math.isfinite(best)):
            raise RuntimeError(
                f"{state_path}: invalid hard_bucket early-stop best={best!r}")
        early_stopper.best = float(best)
    else:
        early_stopper.best = None
    misses = state.get("epochs_without_improvement", 0)
    if (isinstance(misses, bool) or not isinstance(misses, int)
            or misses < 0):
        raise RuntimeError(
            f"{state_path}: invalid hard_bucket early-stop "
            f"epochs_without_improvement={misses!r}")
    early_stopper.epochs_without_improvement = int(misses)


def _save_training_state(
        checkpoint_path, optimizer, completed_epochs, step, total_steps,
        warmup, run_config, order, batch_rng_state, row_order=None,
        hard_bucket_early_stop_state=None, *, checkpoint_sha256):
    """Atomically save model-free resume state paired to the plain checkpoint.

    The primary checkpoint is serialized once.  Its digest makes the two-file
    update fail closed if a crash leaves a new checkpoint beside an old sidecar.
    """
    state_path = _training_state_path(checkpoint_path)
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    tmp_path = state_path + ".tmp"
    torch.save({
        "training_state_format": 2,
        "checkpoint_sha256": checkpoint_sha256,
        "optimizer_state_dict": optimizer.state_dict(),
        "completed_epochs": int(completed_epochs),
        "step": int(step),
        "total_steps": int(total_steps),
        "warmup": int(warmup),
        "run_config": dict(run_config),
        "order": list(order),
        "row_order": list(row_order) if row_order is not None else None,
        "hard_bucket_early_stop_state": hard_bucket_early_stop_state,
        "batch_rng_state": batch_rng_state,
        "python_random_state": random.getstate(),
        "numpy_random_state": _numpy_random_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }, tmp_path)
    os.replace(tmp_path, state_path)
    return state_path


def _replay_row_order(seed, completed_epochs, row_count, batch_count):
    row_order = list(range(row_count))
    rng = random.Random(seed)
    for _ in range(int(completed_epochs)):
        rng.shuffle(row_order)
        order = list(range(batch_count))
        rng.shuffle(order)
    return row_order


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _loss_value_for_log(loss_sum, loss_count):
    if loss_sum is None or loss_count <= 0:
        return 0.0
    return float((loss_sum / loss_count).detach().cpu())


def _last_loss_for_log(last_loss):
    if last_loss is None:
        return 0.0
    return float(last_loss.detach().cpu())


def run(dataset_json, jsonl_path, tokenizer_path, checkpoint_path,
        epochs=12, batch_size=16, seq_len=1152, d_model=256, num_heads=8,  # seq_len 512->1152 (Owner iter-2)
        n_layers=2, lr=3e-4, rebuild_tokenizer=False,
        use_moe=False, num_experts=0, moe_top_k=2, bf16=False, prebuilt_jsonl=False,
        resume=False, require_verification=True, alpha_diff=0.0, seed=0,
        hard_bucket_metric_fn=None, early_stop_patience=3, overwrite=False,
        log_every_batches=0, device=None, log_mps_memory=False,
        mps_empty_cache_after_checkpoint=False,
        deterministic_algorithms=False, allow_truncation=False,
        batch_cache_size=2, device_batch_cache_size=0,
        row_token_cache=False, doxastele_mask_cache=False,
        trust_training_state=False,
        seq_len_buckets=None, pre_shuffle_rows=False,
        init_checkpoint_path=None, n_kv_heads=None, rope_theta=None, d_ff=None,
        use_mla=None, moe_aux_coef=None, experiment_provenance=None,
        active_prefix_training=True,
        active_prefix_mode=ACTIVE_PREFIX_TRAINING_MODE,
        active_prefix_quantum=ACTIVE_PREFIX_TRAINING_QUANTUM):
    seed = require_milestone1_seed(seed)
    experiment_provenance = _validated_experiment_provenance(
        experiment_provenance)
    (
        active_prefix_training,
        active_prefix_mode,
        active_prefix_quantum,
    ) = _validate_active_prefix_training_config(
        active_prefix_training,
        active_prefix_mode,
        active_prefix_quantum,
    )
    if row_token_cache and doxastele_mask_cache:
        raise ValueError(
            "row_token_cache and doxastele_mask_cache are mutually exclusive; "
            "the full row-token cache already retains the mask"
        )
    seq_len = _validate_training_seq_len(seq_len)
    epochs = int(epochs)
    dry_run = epochs <= 0
    _validate_alpha_diff(alpha_diff)  # codex LOW-MED-3: fail-fast BEFORE convert + model setup, not after
    seq_len_buckets = _validate_seq_len_buckets(seq_len_buckets, seq_len)
    if not dry_run:
        checkpoint_path = require_canonical_checkpoint_pair_namespace(
            checkpoint_path)
        _refuse_checkpoint_overwrite(checkpoint_path, overwrite=overwrite, resume=resume)
    _refuse_missing_resume_checkpoint(checkpoint_path, resume=resume)
    _validate_checkpoint_mode(
        checkpoint_path, tokenizer_path, resume=resume,
        init_checkpoint_path=init_checkpoint_path,
        rebuild_tokenizer=rebuild_tokenizer,
        prebuilt_jsonl=prebuilt_jsonl,
    )
    resume_state = None
    init_state = None
    resume_model_state = None
    init_model_state = None
    checkpoint_tokenizer_bytes = None
    checkpoint_tokenizer_sha256 = None
    input_checkpoint_sha256 = None
    init_checkpoint_sha256 = None
    init_checkpoint_training_state_sha256 = None
    active_reasoning_format = None
    active_tokenizer_manifest = None
    active_tokenizer_manifest_sha256 = None
    active_jsonl_sha256 = None
    input_checkpoint = checkpoint_path if resume else init_checkpoint_path
    effective_n_kv_heads = num_heads if n_kv_heads in (None, 0) else n_kv_heads
    effective_rope_theta = 10000.0 if rope_theta is None else rope_theta
    effective_d_ff = 4 * d_model if d_ff in (None, 0) else d_ff
    effective_use_mla = False if use_mla is None else use_mla
    effective_moe_aux_coef = 0.01 if moe_aux_coef is None else moe_aux_coef
    if input_checkpoint is not None:
        try:
            with snapshot_checkpoint_bundle(
                input_checkpoint,
                tokenizer_path=tokenizer_path,
                trust_sidecar=bool(resume and trust_training_state),
                sidecar_map_location="cpu",
            ) as checkpoint_bundle:
                sidecar_payload = checkpoint_bundle.sidecar_payload
                if sidecar_payload is None:
                    raise RuntimeError(
                        f"{_training_state_path(input_checkpoint)}: checkpoint "
                        "requires an exact-byte-bound training-state sidecar")
                loaded_sidecar = dict(sidecar_payload)
                with checkpoint_bundle.open_checkpoint() as checkpoint_handle:
                    loaded_model_state = torch.load(
                        checkpoint_handle,
                        map_location="cpu",
                        weights_only=True,
                    )
                if not isinstance(loaded_model_state, dict):
                    raise RuntimeError(
                        f"{input_checkpoint}: checkpoint must contain a model "
                        "state-dict mapping")
                resolved_input_architecture = resolve_checkpoint_architecture(
                    input_checkpoint,
                    {
                        "d_model": d_model,
                        "num_heads": num_heads,
                        "n_layers": n_layers,
                        "n_kv_heads": n_kv_heads,
                        "seq_len": seq_len,
                        "rope_theta": rope_theta,
                        "d_ff": d_ff,
                        "use_mla": use_mla,
                        "use_moe": use_moe,
                        "num_experts": num_experts,
                        "moe_top_k": moe_top_k,
                        "moe_aux_coef": moe_aux_coef,
                    },
                    prevalidated_run_config=checkpoint_bundle.run_config,
                    preloaded_state=loaded_model_state,
                )
                loaded_sidecar["run_config"] = architecture_run_config(
                    resolved_input_architecture,
                    source_run_config=checkpoint_bundle.run_config,
                )
                effective_n_kv_heads = resolved_input_architecture["n_kv_heads"]
                effective_rope_theta = resolved_input_architecture["rope_theta"]
                effective_d_ff = resolved_input_architecture["d_ff"]
                effective_use_mla = resolved_input_architecture["use_mla"]
                effective_moe_aux_coef = resolved_input_architecture["moe_aux_coef"]
                checkpoint_tokenizer_bytes = (
                    checkpoint_bundle.read_tokenizer_bytes())
                checkpoint_tokenizer_sha256 = (
                    checkpoint_bundle.tokenizer_sha256)
                input_checkpoint_sha256 = checkpoint_bundle.checkpoint_sha256
                if init_checkpoint_path is not None:
                    init_checkpoint_sha256 = (
                        checkpoint_bundle.checkpoint_sha256)
                    if checkpoint_bundle.sidecar_sha256 is None:
                        raise RuntimeError(
                            "warm-start checkpoint lost its training-state sidecar")
                    init_checkpoint_training_state_sha256 = (
                        checkpoint_bundle.sidecar_sha256)
                active_reasoning_format = reasoning_format_from_run_config(
                    checkpoint_bundle.run_config)
                (
                    active_tokenizer_manifest,
                    active_tokenizer_manifest_sha256,
                ) = _tokenizer_manifest_provenance(
                    checkpoint_bundle.run_config)
        except CheckpointMetadataError as exc:
            raise RuntimeError(str(exc)) from exc
        if resume:
            resume_state = loaded_sidecar
            resume_model_state = loaded_model_state
            state_path = _training_state_path(checkpoint_path)
            if resume_state.get("metadata_only") is True:
                raise RuntimeError(
                    f"{state_path}: complete resumable training state is required; "
                    "use --init-checkpoint for a weights-only warm start")
        else:
            init_state = loaded_sidecar
            init_model_state = loaded_model_state
    if prebuilt_jsonl:
        # Prebuilt input skips conversion; its format and custody checks below
        # do not authenticate upstream sample admission.
        print(f"Using prebuilt JSONL {jsonl_path}", flush=True)
        print(
            "WARNING: prebuilt JSONL skips admission verification, including "
            "when require_verification=True. Input hashes and format checks "
            "do not establish verified training data.",
            file=sys.stderr, flush=True)
    else:
        convert_to_jsonl = _load_c_converter()
        print(f"Converting {dataset_json} -> {jsonl_path} (CoT gate)...", flush=True)
        # CONVDEFAULT (c-strict MED-1): fail-closed BY DEFAULT (require_verification=True). A row with NO
        # verification marker is REJECTED; --allow-unverified opts back into admit-on-trust for legacy data.
        convert_to_jsonl(dataset_json, jsonl_path, require_verification=require_verification)

    try:
        with snapshot_regular_file(
            jsonl_path, label="training JSONL"
        ) as jsonl_snapshot:
            if rebuild_tokenizer or not os.path.exists(tokenizer_path):
                with jsonl_snapshot.open_text() as jsonl_handle:
                    build_reasoning_format, _ = (
                        detect_training_jsonl_reasoning_format(
                            jsonl_handle,
                            source_label=jsonl_path,
                        ))
                if os.path.abspath(tokenizer_path) == os.path.abspath(
                        CANONICAL_TOKENIZER_PATH):
                    raise RuntimeError(
                        f"canonical tokenizer is missing or rebuild was "
                        f"requested at {tokenizer_path}; regenerate both "
                        "strict-C and English canonical JSONLs, then run "
                        "python gem_pipeline/train_tokenizer.py so this stage "
                        "cannot silently build a strict-C-only vocabulary")
                print(f"Building tokenizer on {jsonl_path} ...", flush=True)
                if build_reasoning_format == CANONICAL_REASONING_FORMAT:
                    train_canonical_bundle(
                        [os.fsdecode(jsonl_path)],
                        tokenizer_path,
                        vocab_size=4096,
                    )
                else:
                    with jsonl_snapshot.open_text() as jsonl_handle:
                        train_to_file(
                            [jsonl_handle], tokenizer_path, vocab_size=4096)

            if checkpoint_tokenizer_bytes is None:
                with snapshot_tokenizer_file(tokenizer_path) as tokenizer_snapshot:
                    tokenizer_bytes = tokenizer_snapshot.read_bytes()
                    active_tokenizer_sha256 = tokenizer_snapshot.sha256
            else:
                tokenizer_bytes = checkpoint_tokenizer_bytes
                active_tokenizer_sha256 = checkpoint_tokenizer_sha256
            if active_tokenizer_sha256 is None:
                raise RuntimeError(
                    f"{tokenizer_path}: tokenizer snapshot lost its SHA-256")

            if resume:
                state_path = _training_state_path(checkpoint_path)
                _assert_saved_input_fingerprints(
                    resume_state,
                    jsonl_path,
                    tokenizer_path,
                    state_path,
                    jsonl_sha256=jsonl_snapshot.sha256,
                    tokenizer_sha256=active_tokenizer_sha256,
                )

            tokenizer = ReasoningTokenizer.from_bytes(
                tokenizer_bytes,
                source=f"snapshot of {tokenizer_path}",
            )
            if active_reasoning_format is None:
                with jsonl_snapshot.open_text() as jsonl_handle:
                    active_reasoning_format, _ = (
                        detect_training_jsonl_reasoning_format(
                            jsonl_handle,
                            source_label=jsonl_path,
                        ))
            else:
                with jsonl_snapshot.open_text() as jsonl_handle:
                    validate_training_jsonl_reasoning_format(
                        jsonl_handle,
                        active_reasoning_format,
                        source_label=jsonl_path,
                    )
            if active_reasoning_format == CANONICAL_REASONING_FORMAT:
                if not bool(getattr(
                        tokenizer, "has_native_think_tokens", False)):
                    raise ValueError(
                        f"{tokenizer_path}: think-v1 corpus requires native "
                        "<think>/</think> token IDs")
                manifest_path = tokenizer_path + ".manifest.json"
                with snapshot_regular_file(
                    manifest_path,
                    label="canonical tokenizer manifest",
                ) as manifest_snapshot:
                    with manifest_snapshot.open_binary() as manifest_handle:
                        validate_canonical_tokenizer_manifest(
                            read_canonical_tokenizer_manifest(
                                manifest_handle,
                                source_label=manifest_path,
                            ),
                            tokenizer=tokenizer,
                            tokenizer_sha256=active_tokenizer_sha256,
                            required_source_sha256=jsonl_snapshot.sha256,
                            source_label=manifest_path,
                        )
                    active_tokenizer_manifest = os.path.abspath(manifest_path)
                    active_tokenizer_manifest_sha256 = manifest_snapshot.sha256

            # Phase 4 control: seed every RNG before model construction so
            # paired A/B runs share initialization and stochastic schedules.
            torch.manual_seed(seed)
            random.seed(seed)
            _seed_numpy(seed)
            _apply_deterministic_algorithms(deterministic_algorithms)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cfg = TrainingRunConfig(
                mode="scratch",
                vocab_size=tokenizer.vocab_size,
                d_model=d_model,
                num_heads=num_heads,
                n_layers=n_layers,
                n_kv_heads=effective_n_kv_heads,
                seq_len=seq_len,
                rope_theta=effective_rope_theta,
                d_ff=effective_d_ff,
                use_mla=effective_use_mla,
                use_moe=use_moe,
                num_experts=num_experts,
                moe_top_k=moe_top_k,
                moe_aux_coef=effective_moe_aux_coef,
            )
            torch_device = (
                torch.device(device) if device is not None else None)
            trainer = create_train_from_scratch_trainer(
                cfg,
                with_reference=False,
                tokenizer=tokenizer,
                device=torch_device,
                active_prefix_training=active_prefix_training,
                active_prefix_mode=active_prefix_mode,
                active_prefix_quantum=active_prefix_quantum,
            )
            device = trainer.device
            with jsonl_snapshot.open_text() as jsonl_handle:
                if isinstance(trainer, ReasoningModelTrainer):
                    preloaded_jsonl_rows = trainer._load_jsonl_sft_rows(
                        jsonl_handle, source_label=os.fsdecode(jsonl_path))
                else:
                    preloaded_jsonl_rows = (
                        trainer.load_jsonl_pairs_with_difficulty(jsonl_handle))
            active_jsonl_sha256 = jsonl_snapshot.sha256
    except CheckpointMetadataError as exc:
        raise RuntimeError(str(exc)) from exc
    except ValueError as exc:
        raise SystemExit(f"ERROR: invalid training JSONL: {exc}") from exc
    if not isinstance(active_jsonl_sha256, str):
        raise RuntimeError("training JSONL snapshot lost its SHA-256")
    if not isinstance(active_tokenizer_sha256, str):
        raise RuntimeError("training tokenizer snapshot lost its SHA-256")
    if not isinstance(active_reasoning_format, str):
        raise RuntimeError("training reasoning format was not resolved")
    run_config = _run_config_for_state(
        jsonl_path, tokenizer_path, epochs, batch_size, seq_len, d_model,
        num_heads, n_layers, lr, use_moe, num_experts, moe_top_k, bf16,
        prebuilt_jsonl, alpha_diff, seed, device,
        seq_len_buckets=seq_len_buckets,
        pre_shuffle_rows=pre_shuffle_rows,
        vocab_size=tokenizer.vocab_size,
        jsonl_sha256=active_jsonl_sha256,
        tokenizer_sha256=active_tokenizer_sha256,
        deterministic_algorithms=deterministic_algorithms,
        n_kv_heads=effective_n_kv_heads,
        rope_theta=effective_rope_theta,
        d_ff=effective_d_ff,
        use_mla=effective_use_mla,
        moe_aux_coef=effective_moe_aux_coef,
        reasoning_format=active_reasoning_format,
        active_prefix_training=active_prefix_training,
        active_prefix_mode=active_prefix_mode,
        active_prefix_quantum=active_prefix_quantum)
    if active_tokenizer_manifest is not None:
        run_config["tokenizer_manifest"] = active_tokenizer_manifest
    if active_tokenizer_manifest_sha256 is not None:
        run_config["tokenizer_manifest_sha256"] = (
            active_tokenizer_manifest_sha256)
    if init_checkpoint_path is not None:
        run_config["init_checkpoint_sha256"] = init_checkpoint_sha256
        run_config["init_checkpoint_training_state_sha256"] = (
            init_checkpoint_training_state_sha256)
    if experiment_provenance is not None:
        run_config["experiment_provenance"] = experiment_provenance
    elif resume and isinstance(resume_state, dict):
        saved_experiment = resume_state.get("run_config", {}).get(
            "experiment_provenance")
        if saved_experiment is not None:
            raise RuntimeError(
                f"{_training_state_path(checkpoint_path)}: explicit "
                "experiment_provenance is required to resume this run")
    prior_milestone1_observation = None
    if resume:
        state_path = _training_state_path(checkpoint_path)
        if not isinstance(resume_state, dict):
            raise RuntimeError(
                f"{state_path}: complete resumable training state was lost")
        _assert_training_state_compatible(resume_state, run_config, state_path)
        if input_checkpoint_sha256 is None:
            raise RuntimeError(
                f"{checkpoint_path}: immutable resume checkpoint digest was lost")
        try:
            prior_milestone1_observation = (
                restore_milestone1_stage_observation(
                    resume_state["run_config"],
                    producer="train_scaled",
                    checkpoint_sha256=input_checkpoint_sha256,
                    tokenizer_sha256=active_tokenizer_sha256,
                    training_jsonl_sha256=active_jsonl_sha256,
                ))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{state_path}: valid milestone1-stage-observation-v1 is "
                "required for optimizer resume; rebuild legacy checkpoints "
                f"instead of inventing prior update evidence: {exc}") from exc
        _preserve_resume_initialization_lineage(
            resume_state["run_config"],
            prior_milestone1_observation,
            run_config,
            state_path,
        )
        if resume_model_state is None:
            raise RuntimeError(
                f"{checkpoint_path}: immutable resume model state was lost")
        trainer.model.load_state_dict(resume_model_state)
        print(f"resumed full training state from {state_path}", flush=True)
    elif init_checkpoint_path is not None:
        state_path = _training_state_path(init_checkpoint_path)
        _assert_warm_start_compatible(init_state, run_config, state_path)
        if init_model_state is None:
            raise RuntimeError(
                f"{init_checkpoint_path}: immutable warm-start model state was lost")
        trainer.model.load_state_dict(init_model_state)
        print(
            f"warm-started model weights from {init_checkpoint_path}; "
            "optimizer/LR/epoch/data order start fresh",
            flush=True,
        )
    n_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"device={device} params={n_params/1e6:.2f}M d_model={d_model} "
          f"n_layers={n_layers} moe={use_moe} experts={num_experts}", flush=True)

    loss_num_groups = MILESTONE1_SFT_NUM_GROUPS
    batches, n_pairs = build_batches(
        trainer, jsonl_path, seq_len, batch_size, alpha_diff=alpha_diff,
        seed=seed, num_groups=loss_num_groups, cache_size=batch_cache_size,
        row_token_cache=row_token_cache,
        doxastele_mask_cache=doxastele_mask_cache,
        seq_len_buckets=seq_len_buckets,
        pre_shuffle_rows=pre_shuffle_rows,
        preloaded_rows=preloaded_jsonl_rows)
    print(f"{n_pairs} samples -> {len(batches)} batches/epoch x {epochs} epochs", flush=True)
    if not batches:
        # F2 (codex audit): fail CLOSED before the epoch loop. With zero batches the loop still ran and
        # saved an UNTRAINED state_dict -- an artifact byte-indistinguishable from a trained milestone, which
        # downstream automation (keying off file presence) would promote. A no-data run must produce NO file.
        sys.exit(f"ERROR: 0 training batches from {jsonl_path} ({n_pairs} samples). Refusing to save an "
                 f"untrained checkpoint to {checkpoint_path}: a no-data run must not yield an artifact "
                 f"indistinguishable from a trained milestone. Check the dataset/converter output.")
    if hasattr(batches, "preflight_truncation"):
        batches.preflight_truncation(
            allow_truncation=allow_truncation, context=jsonl_path)

    if alpha_diff > 0.0:
        # axis-C gate (c-strict T00:54Z + sp T01:45Z): VISIBILITY warn + STRUCTURAL fail-close. The doctrine
        # "don't enable alpha_diff>0 until compute_difficulty is hardened" is a GATE CONDITION, so refuse
        # unless explicitly unlocked for a measurement run.
        print(f"WARNING: axis-C curriculum ACTIVE (alpha_diff={alpha_diff}): worst-difficulty-group DRO is "
              f"weighting the loss, but compute_difficulty signals are still POC heuristics (potentially "
              f"gameable). Harden them (consume verifier artifacts) before broad production use.", flush=True)
        if not _alpha_diff_curriculum_unlocked():
            raise RuntimeError(
                "axis-C curriculum (alpha_diff>0) is LOCKED pending compute_difficulty hardening; the "
                "difficulty signals are still POC heuristics. Set ALPHA_DIFF_EXPERIMENTAL=1 to unlock for "
                "measurement runs, or PHASE4_DIFFICULTY_HARDENED=1 once hardened (HARDENED subsumes EXPERIMENTAL).")
        # Production gradient gate (codex MED 4): refuse a no-gradient corpus BEFORE training -- the permanent
        # generalization of the A/B's pre-flight, measured at the robust DRO grouping. Raises on a degenerate corpus.
        difficulty_scalars = getattr(batches, "difficulty_scalars", None)
        if difficulty_scalars is None:
            raise RuntimeError(
                "scaled SFT batches lost their held JSONL difficulty rows")
        _gate = _assert_corpus_gradient(
            difficulty_scalars, min_bucket_count=batch_size)
        print(f"production gradient gate PASSED: N_eff={_gate['n_eff']:.3f} pops={_gate['populations']}", flush=True)
    if dry_run:
        print(
            f"dry-run mode: epochs={epochs}; skipping optimizer steps and checkpoint writes",
            flush=True,
        )
        print("dry-run complete: training preflight checks passed", flush=True)
        return
    criterion = SFTGOLoss(
        alpha=0.5, num_groups=loss_num_groups, alpha_diff=alpha_diff,
        sync_metrics=False)
    optimizer = torch.optim.AdamW(trainer.trainable_parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(batches) * epochs
    warmup = canonical_scaled_warmup_steps(total_steps)
    trainer.model.train()

    use_amp = bf16 and device.type in ("cuda", "mps")
    print(f"bf16 autocast: {use_amp}", flush=True)
    if device_batch_cache_size > 0:
        print(
            f"device_batch_cache_size={device_batch_cache_size} "
            f"(moved SFT batches retained on {device})",
            flush=True,
        )
    if row_token_cache:
        print(
            "row_token_cache enabled "
            "(CPU SFT rows retained across epoch reshuffles)",
            flush=True,
        )
    if doxastele_mask_cache:
        print(
            "doxastele_mask_cache enabled "
            "(compact CPU bool masks retained across epoch reshuffles)",
            flush=True,
        )
    if seq_len_buckets is not None:
        print(
            "seq_len_buckets enabled: "
            f"{','.join(str(bucket) for bucket in seq_len_buckets)}",
            flush=True,
        )

    step = 0
    start_epoch = 0
    order = list(range(len(batches)))
    device_batch_cache = OrderedDict()
    rng = random.Random(seed)  # batch-order RNG tied to the run seed (Phase 4 paired-arm control)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        _optimizer_state_to_device(optimizer, device)
        step = int(resume_state["step"])
        start_epoch = int(resume_state["completed_epochs"])
        if int(resume_state["total_steps"]) != total_steps or int(resume_state["warmup"]) != warmup:
            raise RuntimeError(
                f"{_training_state_path(checkpoint_path)}: scheduler shape changed; "
                "refusing optimizer resume")
        saved_order = resume_state.get("order")
        if isinstance(saved_order, list) and len(saved_order) == len(order):
            order = list(saved_order)
        saved_row_order = resume_state.get("row_order")
        if saved_row_order is not None and hasattr(batches, "restore_row_order"):
            batches.restore_row_order(saved_row_order)
        elif start_epoch > 0 and hasattr(batches, "restore_row_order"):
            row_count = len(getattr(batches, "_offsets", []))
            batches.restore_row_order(
                _replay_row_order(
                    seed, start_epoch, row_count=row_count,
                    batch_count=len(batches)))
        saved_rng = resume_state.get("batch_rng_state")
        if saved_rng is not None:
            rng.setstate(saved_rng)
        if resume_state.get("python_random_state") is not None:
            random.setstate(resume_state["python_random_state"])
        _restore_numpy_random_state(resume_state.get("numpy_random_state"))
        if resume_state.get("torch_rng_state") is not None:
            torch.set_rng_state(resume_state["torch_rng_state"].cpu())
        cuda_rng = resume_state.get("cuda_rng_state_all")
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
        print(
            f"resumed optimizer/LR at epoch {start_epoch}/{epochs}, "
            f"step {step}/{total_steps}", flush=True)
    early_stopper = HardBucketEarlyStop(patience=early_stop_patience)  # axis-C PR 3 (active only if metric_fn given)
    if resume_state is not None and hard_bucket_metric_fn is not None:
        _restore_hard_bucket_early_stop_state(
            early_stopper,
            resume_state.get("hard_bucket_early_stop_state"),
            _training_state_path(checkpoint_path),
        )
    milestone1_updates: list[dict[str, Any]] = []
    prior_milestone1_segments: list[dict[str, Any]] = []
    if prior_milestone1_observation is not None:
        milestone1_updates = [
            dict(update)
            for update in prior_milestone1_observation["updates"]
        ]
        prior_milestone1_segments = [
            dict(segment)
            for segment in prior_milestone1_observation["segments"]
        ]
        if (
            len(milestone1_updates) != step
            or prior_milestone1_segments[-1]["end_step"] != step
            or prior_milestone1_segments[-1]["end_epoch"] != start_epoch
        ):
            raise RuntimeError(
                f"{_training_state_path(checkpoint_path)}: milestone1 "
                "observation does not join resumable epoch/step state")
        milestone1_initialization = dict(
            prior_milestone1_observation["initialization"])
    elif init_checkpoint_path is not None:
        if (
            init_checkpoint_sha256 is None
            or init_checkpoint_training_state_sha256 is None
        ):
            raise RuntimeError(
                "warm-start milestone1 observation lost exact parent digests")
        milestone1_initialization = {
            "mode": "warm_start",
            "checkpoint_sha256": init_checkpoint_sha256,
            "sidecar_sha256": init_checkpoint_training_state_sha256,
        }
    else:
        milestone1_initialization = {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        }

    milestone1_runtime = {
        "device": str(device),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "requested_deterministic_algorithms": bool(
            deterministic_algorithms),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "autocast_enabled": bool(use_amp),
    }
    milestone1_execution = {
        "seed": int(seed),
        "python_random_seed": int(seed),
        "numpy_random_seed": int(seed),
        "torch_seed": int(seed),
        "cuda_seed_all": int(seed),
        "requested_epochs": int(epochs),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "pre_shuffle_rows": bool(pre_shuffle_rows),
        "per_epoch_row_shuffle": bool(
            hasattr(batches, "shuffle_rows")),
        "per_epoch_batch_shuffle": True,
        "allow_truncation": bool(allow_truncation),
    }
    milestone1_settings = {
        "optimizer": {
            "name": "AdamW",
            "base_learning_rate": float(lr),
            "weight_decay": 0.01,
            "betas": [
                float(optimizer.param_groups[0]["betas"][0]),
                float(optimizer.param_groups[0]["betas"][1]),
            ],
            "eps": float(optimizer.param_groups[0]["eps"]),
            "amsgrad": bool(optimizer.param_groups[0]["amsgrad"]),
            "maximize": bool(optimizer.param_groups[0]["maximize"]),
            "foreach": optimizer.param_groups[0].get("foreach"),
            "capturable": bool(optimizer.param_groups[0]["capturable"]),
            "differentiable": bool(
                optimizer.param_groups[0]["differentiable"]),
            "fused": optimizer.param_groups[0].get("fused"),
            "constructor_defaults_bound_by_torch_version": True,
            "scheduler": "linear_warmup_cosine_decay",
            "total_steps": int(total_steps),
            "warmup_steps": int(warmup),
        },
        "loss": {
            "name": "SFTGOLoss",
            "alpha": 0.5,
            "num_groups": int(loss_num_groups),
            "doxastele_alpha": 0.3,
            "alpha_diff": float(alpha_diff),
            "sync_metrics": False,
            "gradient_clip_norm": 1.0,
            "response_only_labels": True,
        },
        "precision": {
            "bf16_requested": bool(bf16),
            "autocast_enabled": bool(use_amp),
        },
        "checkpoint_selection": {
            "mode": (
                "latest_epoch"
                if hard_bucket_metric_fn is None
                else "best_hard_bucket"),
            "early_stop_patience": (
                None
                if hard_bucket_metric_fn is None
                else int(early_stop_patience)),
        },
        "active_prefix": {
            "enabled": bool(active_prefix_training),
            "mode": active_prefix_mode,
            "quantum": int(active_prefix_quantum),
        },
    }
    if prior_milestone1_observation is not None and (
        prior_milestone1_observation["execution"] != milestone1_execution
        or prior_milestone1_observation["settings"] != milestone1_settings
    ):
        raise RuntimeError(
            f"{_training_state_path(checkpoint_path)}: milestone1 observation "
            "execution or settings differ from this resume; refusing to "
            "reinterpret prior updates")
    milestone1_segment_start_epoch = int(start_epoch)
    milestone1_segment_start_step = int(step)
    milestone1_segment_start_update = len(milestone1_updates)

    def _prepare_milestone1_observation(
        completed_epochs: int,
    ) -> dict[str, Any]:
        active_segment = {
            "kind": "resume" if resume else "fresh",
            "start_epoch": milestone1_segment_start_epoch,
            "end_epoch": int(completed_epochs),
            "start_step": milestone1_segment_start_step,
            "end_step": int(step),
            "update_start_index": milestone1_segment_start_update,
            "update_end_index": len(milestone1_updates),
            "runtime": milestone1_runtime,
        }
        return prepare_milestone1_stage_observation(
            producer="train_scaled",
            updates=milestone1_updates,
            segments=[*prior_milestone1_segments, active_segment],
            tokenizer_sha256=active_tokenizer_sha256,
            training_jsonl_sha256=active_jsonl_sha256,
            reasoning_format=active_reasoning_format,
            initialization=milestone1_initialization,
            execution=milestone1_execution,
            settings=milestone1_settings,
            run_config=run_config,
        )

    def _bind_milestone1_observation(
        prepared_observation: Mapping[str, Any], checkpoint_sha256: str,
    ) -> None:
        observation = finalize_milestone1_stage_observation(
            prepared_observation, checkpoint_sha256)
        run_config.pop(MILESTONE1_OBSERVATION_FIELD, None)
        run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD, None)
        run_config[MILESTONE1_OBSERVATION_FIELD] = observation
        run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
            "observation_sha256"]

    def _expected_milestone1_run_config() -> dict[str, Any]:
        expected = dict(run_config)
        expected.pop(MILESTONE1_OBSERVATION_FIELD, None)
        expected.pop(MILESTONE1_OBSERVATION_SHA256_FIELD, None)
        return expected

    checkpoint_saved = False
    for epoch in range(start_epoch, epochs):
        if hasattr(batches, "shuffle_rows"):
            batches.shuffle_rows(rng)
            device_batch_cache.clear()
        order = list(range(len(batches)))
        rng.shuffle(order)
        cache_stats_before = (
            batches.doxastele_cache_stats()
            if doxastele_mask_cache
            and hasattr(batches, "doxastele_cache_stats")
            else None
        )
        ep_loss_sum, ep_n = None, 0
        ep_last_loss = None
        sft_group_wins = torch.zeros(
            criterion.num_groups, dtype=torch.long, device=device)
        sft_group_counts = torch.zeros_like(sft_group_wins)
        sft_group_loss_sums = torch.zeros(
            criterion.num_groups, dtype=torch.float32, device=device)
        sft_group_telemetry_batches = 0
        t0 = time.time()
        skipped_empty = 0
        pending_epoch_updates: list[dict[str, Any]] = []
        for bi in order:
            batch = batches[bi]
            # Match the base SFT trainer's fail-closed causal-label guard. An
            # all-IGNORE shifted batch has no supervised target; AdamW would
            # still apply weight decay and move weights despite zero SFT signal.
            # Keep this before the device move and forward pass.
            if not bool(batch.labels[:, 1:].ne(IGNORE_INDEX).any()):
                skipped_empty += 1
                continue
            batch = _move_sft_batch_with_device_cache(
                trainer, batch, bi, device_batch_cache, device_batch_cache_size)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step, total_steps, lr, warmup)
            optimizer.zero_grad()
            amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()
            with _deterministic_sdpa_context(deterministic_algorithms), amp:
                # Batches are right-padded and causal: real tokens never attend to
                # future pad tokens, while pad positions are ignored by the loss.
                # Passing the pad mask forces an explicit [B,T,T] SDPA mask on MPS.
                logits = trainer.forward_logits(batch.input_ids, None)
                shift_logits = logits[:, :-1, :]
                shift_labels = batch.labels[:, 1:]
                loss, loss_metrics = criterion(
                    shift_logits, shift_labels,
                    attention_mask=None if batch.attention_mask is None else batch.attention_mask[:, 1:],
                    token_importance=None if batch.token_importance is None else batch.token_importance[:, 1:],
                    group_ids=None if batch.group_ids is None else batch.group_ids[:, 1:],
                    doxastele_mask=None if batch.doxastele_mask is None else batch.doxastele_mask[:, 1:],
                    group_importance=batch.difficulty,  # axis-C: per-SAMPLE [batch], NOT shifted
                )
                telemetry_values = (
                    loss_metrics.get("worst_group_selector"),
                    loss_metrics.get("group_counts"),
                    loss_metrics.get("group_loss_sums"),
                )
                if all(torch.is_tensor(value) for value in telemetry_values):
                    sft_group_wins.add_(
                        cast(torch.Tensor, telemetry_values[0]).detach().to(
                            dtype=torch.long))
                    sft_group_counts.add_(
                        cast(torch.Tensor, telemetry_values[1]).detach().to(
                            dtype=torch.long))
                    sft_group_loss_sums.add_(
                        cast(torch.Tensor, telemetry_values[2]).detach().to(
                            dtype=torch.float32))
                    sft_group_telemetry_batches += 1
                loss = loss + cast(Any, trainer.model).consume_moe_aux()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.trainable_parameters(), 1.0)
            optimizer.step()
            loss_for_log = loss.detach()
            ep_loss_sum = loss_for_log if ep_loss_sum is None else ep_loss_sum + loss_for_log
            ep_last_loss = loss_for_log
            ep_n += 1; step += 1
            pending_epoch_updates.append({
                "raw": {
                    **{
                        key: value.detach() if torch.is_tensor(value) else value
                        for key, value in loss_metrics.items()
                    },
                    "loss": loss_for_log,
                },
                "epoch": epoch + 1,
                "batch": ep_n,
                "source_batch_index": int(bi),
                "step": step,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            })
            if log_every_batches > 0 and (
                    ep_n % log_every_batches == 0 or ep_n == len(batches)):
                loss_avg = _loss_value_for_log(ep_loss_sum, ep_n)
                loss_last = _last_loss_for_log(ep_last_loss)
                print(
                    f"batch epoch={epoch+1}/{epochs} batch={ep_n}/{len(batches)} "
                    f"loss_avg={loss_avg:.4f} loss_last={loss_last:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        if skipped_empty:
            print(
                f"scaled SFT: skipped {skipped_empty} all-masked batch(es) "
                "(zero shifted response targets)",
                flush=True,
            )
        if ep_n == 0:
            raise RuntimeError(
                f"epoch {epoch + 1} has no trainable shifted response targets; "
                "refusing an AdamW update/checkpoint from all-IGNORE labels")
        normalized_epoch_updates = [
            normalize_milestone1_update(
                pending["raw"],
                index=len(milestone1_updates) + index,
                epoch=pending["epoch"],
                batch=pending["batch"],
                source_batch_index=pending["source_batch_index"],
                step=pending["step"],
                learning_rate=pending["learning_rate"],
            )
            for index, pending in enumerate(pending_epoch_updates)
        ]
        milestone1_updates.extend(normalized_epoch_updates)
        _synchronize_device(device)
        loss_avg = _loss_value_for_log(ep_loss_sum, ep_n)
        print(f"epoch {epoch+1}/{epochs}  loss={loss_avg:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}  {time.time()-t0:.1f}s", flush=True)
        if sft_group_telemetry_batches:
            group_wins = [
                int(value) for value in sft_group_wins.detach().cpu().tolist()
            ]
            group_counts = [
                int(value) for value in sft_group_counts.detach().cpu().tolist()
            ]
            group_loss_sums = (
                sft_group_loss_sums.detach().cpu().tolist())
            group_mean_ce = [
                (None if count == 0 else group_loss_sums[index] / count)
                for index, count in enumerate(group_counts)
            ]
            print(
                "sft_group_telemetry "
                + json.dumps(
                    {
                        "active_groups": [
                            index for index, count in enumerate(group_counts)
                            if count > 0
                        ],
                        "batch_wins": group_wins,
                        "epoch": epoch + 1,
                        "epochs": epochs,
                        "mean_cross_entropy": group_mean_ce,
                        "telemetry_batches": sft_group_telemetry_batches,
                        "token_counts": group_counts,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ),
                flush=True,
            )
        if cache_stats_before is not None:
            cache_stats_after = batches.doxastele_cache_stats()
            print(
                f"doxastele_mask_cache_stats epoch={epoch+1}/{epochs} "
                f"hit_rows={cache_stats_after['hit_rows'] - cache_stats_before['hit_rows']} "
                "materialized_rows="
                f"{cache_stats_after['materialized_rows'] - cache_stats_before['materialized_rows']} "
                f"entries={cache_stats_after['entries']} "
                f"bytes={cache_stats_after['bytes']} "
                f"storages={cache_stats_after['storages']}",
                flush=True,
            )
        if log_mps_memory:
            mps_summary = _mps_memory_summary(device)
            if mps_summary:
                print(f"mps_memory epoch={epoch+1}/{epochs} {mps_summary}", flush=True)
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        _assert_finite_checkpoint(trainer.model, checkpoint_path)  # codex #9: no poisoned checkpoints
        if hard_bucket_metric_fn is None:
            prepared_observation = _prepare_milestone1_observation(
                completed_epochs=epoch + 1)
            expected_run_config = _expected_milestone1_run_config()
            expected_scaled_counters = ScaledCheckpointCounters(
                completed_epochs=epoch + 1,
                step=step,
                total_steps=total_steps,
                warmup=warmup,
            )
            expected_scaled_data_order = ScaledCheckpointDataOrder(
                order=tuple(order),
                row_order=(
                    tuple(batches.row_order_state())
                    if hasattr(batches, "row_order_state") else None),
                batch_rng_state=rng.getstate(),
            )
            expected_scaled_early_stop = ScaledCheckpointEarlyStop(
                hard_bucket_state=None)
            expected_scaled_torch_rng_state = ScaledCheckpointTorchRngState(
                state_bytes=bytes(torch.get_rng_state().tolist()))

            def write_staged_sidecar(
                    staged_checkpoint: str,
                    checkpoint_sha256: str) -> str:
                _bind_milestone1_observation(
                    prepared_observation, checkpoint_sha256)
                return _save_training_state(
                    staged_checkpoint, optimizer,
                    completed_epochs=epoch + 1, step=step,
                    total_steps=total_steps, warmup=warmup,
                    run_config=run_config,
                    order=expected_scaled_data_order.order,
                    batch_rng_state=(
                        expected_scaled_data_order.batch_rng_state),
                    row_order=(
                        expected_scaled_data_order.row_order),
                    checkpoint_sha256=checkpoint_sha256)

            with _checkpoint_pair_finalization_rollback(checkpoint_path):
                _, checkpoint_sha256, sidecar, sidecar_sha256 = (
                    _atomic_torch_save_pair_with_sha256(
                        trainer.model.state_dict(),
                        checkpoint_path,
                        sidecar_writer=write_staged_sidecar,
                        expected_sidecar_schema=SCALED_TRAINING_STATE_SCHEMA,
                        expected_scaled_counters=expected_scaled_counters,
                        expected_scaled_data_order=expected_scaled_data_order,
                        expected_scaled_early_stop=expected_scaled_early_stop,
                        expected_scaled_torch_rng_state=(
                            expected_scaled_torch_rng_state),
                        expected_stage="milestone1",
                        expected_reasoning_format=active_reasoning_format,
                        expected_tokenizer_sha256=active_tokenizer_sha256,
                        expected_architecture=run_config,
                        expected_vocab_size=tokenizer.vocab_size,
                        expected_milestone1_observation=prepared_observation,
                        expected_run_config=expected_run_config,
                    )
                )
                _maybe_empty_mps_cache(
                    device, enabled=mps_empty_cache_after_checkpoint)
                _assert_final_published_checkpoint_pair_matches(
                    checkpoint_path,
                    sidecar,
                    checkpoint_sha256=checkpoint_sha256,
                    sidecar_sha256=sidecar_sha256,
                )
            checkpoint_saved = True
        else:
            # axis-C PR 3: per-epoch HARD-bucket early-stop. The metric source is INJECTED (decoupled from the
            # eval machinery, like the PR 2 harness) -- the caller passes a held-out hard-bucket evaluator
            # returning higher=better. Independent of any global stop: a curriculum run can keep improving GLOBAL
            # loss while STALLING on the hardest samples.
            try:
                metric = hard_bucket_metric_fn()
            finally:
                # Evaluators conventionally call model.eval(). Restore the
                # training contract before the next epoch even if the injected
                # evaluator raises.
                trainer.model.train()
            should_stop = early_stopper.update(metric)
            if early_stopper.epochs_without_improvement == 0:
                # NEW hard-bucket best (or first epoch) -> persist. Saving ONLY on a best (codex residual
                # @3d167e3) means that when early-stop fires `patience` epochs LATER, the on-disk checkpoint is
                # the BEST hard-bucket model, not the last (degraded) epoch -- which is the whole point of
                # early-stopping. (Pre-fix: saved every epoch -> the stop epoch's degraded weights overwrote the best.)
                prepared_observation = _prepare_milestone1_observation(
                    completed_epochs=epoch + 1)
                expected_run_config = _expected_milestone1_run_config()
                expected_scaled_counters = ScaledCheckpointCounters(
                    completed_epochs=epoch + 1,
                    step=step,
                    total_steps=total_steps,
                    warmup=warmup,
                )
                expected_scaled_data_order = ScaledCheckpointDataOrder(
                    order=tuple(order),
                    row_order=(
                        tuple(batches.row_order_state())
                        if hasattr(batches, "row_order_state") else None),
                    batch_rng_state=rng.getstate(),
                )
                hard_bucket_early_stop_state = (
                    _hard_bucket_early_stop_state(early_stopper))
                expected_scaled_early_stop = ScaledCheckpointEarlyStop(
                    hard_bucket_state=ScaledHardBucketEarlyStopState(
                        best=hard_bucket_early_stop_state["best"],
                        epochs_without_improvement=(
                            hard_bucket_early_stop_state[
                                "epochs_without_improvement"]),
                        patience=hard_bucket_early_stop_state["patience"],
                        min_delta=hard_bucket_early_stop_state["min_delta"],
                    )
                )
                expected_scaled_torch_rng_state = (
                    ScaledCheckpointTorchRngState(
                        state_bytes=bytes(torch.get_rng_state().tolist())))

                def write_staged_best_sidecar(
                        staged_checkpoint: str,
                        checkpoint_sha256: str) -> str:
                    _bind_milestone1_observation(
                        prepared_observation, checkpoint_sha256)
                    return _save_training_state(
                        staged_checkpoint, optimizer,
                        completed_epochs=epoch + 1, step=step,
                        total_steps=total_steps, warmup=warmup,
                        run_config=run_config,
                        order=expected_scaled_data_order.order,
                        batch_rng_state=(
                            expected_scaled_data_order.batch_rng_state),
                        row_order=(
                            expected_scaled_data_order.row_order),
                        hard_bucket_early_stop_state=(
                            hard_bucket_early_stop_state),
                        checkpoint_sha256=checkpoint_sha256)

                with _checkpoint_pair_finalization_rollback(checkpoint_path):
                    _, checkpoint_sha256, sidecar, sidecar_sha256 = (
                        _atomic_torch_save_pair_with_sha256(
                            trainer.model.state_dict(),
                            checkpoint_path,
                            sidecar_writer=write_staged_best_sidecar,
                            expected_sidecar_schema=SCALED_TRAINING_STATE_SCHEMA,
                            expected_scaled_counters=expected_scaled_counters,
                            expected_scaled_data_order=expected_scaled_data_order,
                            expected_scaled_early_stop=expected_scaled_early_stop,
                            expected_scaled_torch_rng_state=(
                                expected_scaled_torch_rng_state),
                            expected_stage="milestone1",
                            expected_reasoning_format=active_reasoning_format,
                            expected_tokenizer_sha256=active_tokenizer_sha256,
                            expected_architecture=run_config,
                            expected_vocab_size=tokenizer.vocab_size,
                            expected_milestone1_observation=prepared_observation,
                            expected_run_config=expected_run_config,
                        )
                    )
                    _maybe_empty_mps_cache(
                        device, enabled=mps_empty_cache_after_checkpoint)
                    _assert_final_published_checkpoint_pair_matches(
                        checkpoint_path,
                        sidecar,
                        checkpoint_sha256=checkpoint_sha256,
                        sidecar_sha256=sidecar_sha256,
                    )
                checkpoint_saved = True
            if should_stop:
                print(f"axis-C PR 3: hard-bucket early-stop at epoch {epoch+1}/{epochs} (best hard-bucket "
                      f"metric={early_stopper.best:.4f}, no improvement for {early_stop_patience} epochs; "
                      f"BEST checkpoint preserved)", flush=True)
                break
    if checkpoint_saved:
        print(f"Saved {checkpoint_path}", flush=True)
    elif start_epoch >= epochs:
        print(
            f"no-op: start_epoch={start_epoch} already >= epochs={epochs}; "
            f"checkpoint unchanged at {checkpoint_path}",
            flush=True,
        )
    else:
        print(
            f"training complete with no checkpoint update; existing checkpoint remains at {checkpoint_path}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description="Multi-epoch SFT-GO (GPU/MPS) milestone trainer.")
    ap.add_argument("--dataset", default="strict_c_pipeline/data/verified/dataset.json")
    ap.add_argument("--jsonl", default="strict_c_pipeline/data/verified/dataset.jsonl")
    ap.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json")
    ap.add_argument("--out", default="gem_pipeline/checkpoints/think_v1/milestone1_weights.pt")
    ap.add_argument("--epochs", type=int, default=12,
                    help="Training epochs. Set <=0 for dry-run preflight checks with no checkpoint writes.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1152)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    mla_group = ap.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    ap.set_defaults(use_mla=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None,
                    help="Torch device override such as mps, cuda, cuda:0, or cpu. "
                         "Default is auto via C_MODELS_DEVICE/cuda/mps/cpu.")
    ap.add_argument("--rebuild-tokenizer", action="store_true")
    ap.add_argument("--use-moe", action="store_true")
    ap.add_argument("--num-experts", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-aux-coef", type=float, default=None)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast (CUDA/MPS) -- faster + less memory")
    ap.add_argument("--prebuilt-jsonl", action="store_true",
                    help="skip conversion; this path does not authenticate sample admission, even with require_verification=True")
    ap.add_argument("--resume", action="store_true",
                    help="Exactly resume --out using its complete .train_state sidecar. Requires "
                        "--prebuilt-jsonl and unchanged SHA-256-bound JSONL/tokenizer/checkpoint bytes.")
    ap.add_argument("--init-checkpoint", default=None,
                    help="Start a new --out from another checkpoint's weights with fresh "
                        "optimizer/LR/epoch/RNG state. Architecture and tokenizer content must match.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow replacing an existing --out checkpoint from a fresh run intentionally.")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="Admit corpus rows that carry NO verification marker on trust (legacy/unmarked). "
                         "Default is fail-closed: unmarked rows are REJECTED (CONVDEFAULT; ignored under "
                         "--prebuilt-jsonl, which skips the converter).")
    ap.add_argument("--alpha-diff", type=float, default=0.0,
                    help="axis-C: weight on the worst-difficulty-group DRO term (0.0=off, default). >0 reads "
                         "the per-row difficulty sidecar + activates curriculum-graded weighting. NOTE: the "
                         "difficulty signals are still POC heuristics -- harden compute_difficulty first.")
    ap.add_argument("--log-every-batches", type=int, default=0,
                    help="Print an opt-in per-epoch batch heartbeat every N batches (0=epoch-only).")
    ap.add_argument("--log-mps-memory", action="store_true",
                    help="Print opt-in MPS allocator telemetry after each epoch.")
    ap.add_argument("--mps-empty-cache-after-checkpoint", action="store_true",
                    help="Opt-in: call torch.mps.empty_cache() after checkpoint saves.")
    ap.add_argument("--deterministic-algorithms", action="store_true",
                    help="Opt-in debug/resume-validation mode: strict torch deterministic algorithms "
                         "and math-only SDPA when available.")
    ap.add_argument(
        "--no-active-prefix-training",
        dest="active_prefix_training",
        action="store_false",
        help="Disable the dense CPU right-padding crop optimization.",
    )
    ap.add_argument(
        "--active-prefix-quantum",
        type=int,
        default=ACTIVE_PREFIX_TRAINING_QUANTUM,
        help="Round dense CPU active prefixes up to this token multiple "
             f"(default: {ACTIVE_PREFIX_TRAINING_QUANTUM}).",
    )
    ap.set_defaults(active_prefix_training=True)
    ap.add_argument("--allow-truncation", action="store_true",
                    help="Allow SFT target truncation intentionally. Default refuses truncated training rows.")
    ap.add_argument("--batch-cache-size", type=int, default=0,
                    help="Lazy SFT materialized-batch cache size for repeated direct batch access. "
                         "The epoch loop reshuffles rows and clears this cache, so the default "
                         "disables the no-hit training path.")
    ap.add_argument("--device-batch-cache-size", type=int, default=0,
                    help="Opt-in cache for repeated direct access to already-moved SFT batches. "
                         "The epoch loop clears it after row reshuffle, so it is not a normal "
                         "cross-epoch speedup knob.")
    ap.add_argument("--row-token-cache", action="store_true",
                    help="Opt-in CPU cache for per-row tokenized SFT batches. Reuses row "
                         "tokenization across epoch reshuffles without retaining MPS tensors.")
    ap.add_argument("--doxastele-mask-cache", action="store_true",
                    help="Opt-in compact CPU bool-mask cache for Doxastele rows. "
                         "Avoids repeated token-span scans across epoch reshuffles "
                         "without retaining full tokenized batches.")
    ap.add_argument("--seq-len-buckets", default=None,
                    help="Opt-in comma-separated per-batch seq_len buckets, each <= --seq-len. "
                         "Example: 768,1152,1536,2048,2560,3072.")
    ap.add_argument("--trust-training-state", action="store_true",
                    help="Allow legacy pickle-capable .train_state sidecar loading under --resume. "
                         "Default uses torch weights_only=True and refuses unsafe legacy sidecars.")
    a = ap.parse_args()
    seq_len_buckets = _parse_seq_len_buckets(a.seq_len_buckets)
    run(a.dataset, a.jsonl, a.tokenizer, a.out, epochs=a.epochs, batch_size=a.batch_size,
        seq_len=a.seq_len, d_model=a.d_model, num_heads=a.num_heads, n_layers=a.n_layers,
        n_kv_heads=a.n_kv_heads, rope_theta=a.rope_theta, d_ff=a.d_ff,
        use_mla=a.use_mla, moe_aux_coef=a.moe_aux_coef,
        lr=a.lr, rebuild_tokenizer=a.rebuild_tokenizer, use_moe=a.use_moe,
        num_experts=a.num_experts, moe_top_k=a.moe_top_k, bf16=a.bf16, prebuilt_jsonl=a.prebuilt_jsonl,
        resume=a.resume, require_verification=not a.allow_unverified, alpha_diff=a.alpha_diff,
        overwrite=a.overwrite, log_every_batches=a.log_every_batches, device=a.device,
        log_mps_memory=a.log_mps_memory,
        mps_empty_cache_after_checkpoint=a.mps_empty_cache_after_checkpoint,
        deterministic_algorithms=a.deterministic_algorithms,
        allow_truncation=a.allow_truncation,
        batch_cache_size=a.batch_cache_size,
        device_batch_cache_size=a.device_batch_cache_size,
        row_token_cache=a.row_token_cache,
        doxastele_mask_cache=a.doxastele_mask_cache,
        trust_training_state=a.trust_training_state,
        seq_len_buckets=seq_len_buckets,
        init_checkpoint_path=a.init_checkpoint,
        active_prefix_training=a.active_prefix_training,
        active_prefix_quantum=a.active_prefix_quantum)


if __name__ == "__main__":
    main()
