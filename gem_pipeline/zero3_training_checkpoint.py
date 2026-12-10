"""Private, no-clobber application checkpoints around the native ZeRO shards."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any

import torch

from checkpoint_metadata import ScaledCheckpointDataOrder, snapshot_regular_file
from main import SFTBatch, SFTGOLoss
from zero3_backend import Zero3SFTBackend, Zero3WindowUpdate
from zero3_checkpoint import (
    MODEL_SHARD, OPTIMIZER_SHARD, BF16_OPTIMIZER_SHARD,
    _native_types, _load_shard, _validate_payloads,
)
from zero3_training_state import (
    Zero3RunBinding, canonical, require_hash, check_binding, capture_rng, restore_rng,
    validate_rng, validate_progress, next_learning_rate, set_next_learning_rate,
)

CHECKPOINT_FORMAT = "c-models-zero3-training-checkpoint-v1"
SEAL = "checkpoint.json"
NATIVE_TAG = "native"
CLIENT_KEY = "zero3_application_state_sha256"


@dataclass(frozen=True)
class RestoredProgress:
    epoch: int
    next_window: int
    data_order: ScaledCheckpointDataOrder


def _positive_limit(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("checkpoint byte limits must be positive integers")


def _shard_names(binding: Zero3RunBinding) -> tuple[str, str]:
    bf16 = binding.value["deepspeed"].get("bf16", {}).get("enabled", False)
    return MODEL_SHARD, BF16_OPTIMIZER_SHARD if bf16 else OPTIMIZER_SHARD


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_learning_rate(backend: Zero3SFTBackend, binding: Zero3RunBinding) -> float:
    expected = next_learning_rate(binding, backend._counts[0] - backend._counts[1])
    groups = backend.engine.optimizer.optimizer.param_groups
    if (len(groups) != 1 or type(groups[0]["lr"]) not in (int, float)
            or not math.isfinite(groups[0]["lr"]) or groups[0]["lr"] != expected):
        raise ValueError("optimizer LR is not positioned for the next applied update")
    return expected


def run_scheduled_window(backend: Zero3SFTBackend, criterion: SFTGOLoss,
                         binding: Zero3RunBinding, batch: SFTBatch) -> Zero3WindowUpdate:
    """Schedule by applied updates; the caller advances data position even on no-op."""
    try:
        identity = check_binding(backend, criterion, binding)
        if backend._counts[0] >= identity["schedule"]["total_steps"]:
            raise ValueError("checkpoint run has exhausted its attempted-window budget")
        set_next_learning_rate(backend, binding)
        result = backend.run_window(batch, criterion)
        set_next_learning_rate(backend, binding)
        return result
    except BaseException:
        backend._failed = True
        raise


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_training_checkpoint(backend: Zero3SFTBackend, criterion: SFTGOLoss,
                             binding: Zero3RunBinding, progress: dict[str, Any],
                             batch_rng: random.Random, directory: Path, *,
                             max_shard_bytes: int, max_state_bytes: int) -> str:
    """Save a fresh private directory and return its independently retainable seal hash.

    Partial directories are preserved, never overwritten or automatically retried.
    A missing, unbound or multiply linked seal is not a resumable checkpoint.
    This API neither admits a corpus nor creates model lineage authority.
    """
    rng = None
    device = torch.device(backend.engine.device)
    try:
        _positive_limit(max_shard_bytes)
        _positive_limit(max_state_bytes)
        identity = check_binding(backend, criterion, binding)
        rng = capture_rng(batch_rng, device)
        validate_rng(rng, device)
        counts = backend._counts
        progress = json.loads(canonical(progress))
        validate_progress(progress, binding, counts, rng["batch"])
        body = {"run": identity, "progress": progress, "rng": rng, "counts": list(counts),
                "next_learning_rate": _check_learning_rate(backend, binding)}
        body_hash = _hash(canonical(body))
        if len(canonical(body)) > max_state_bytes:
            raise ValueError("checkpoint application state exceeds its bound")
        directory = Path(directory).absolute()
        directory.mkdir(mode=0o700)
        result = backend.engine.save_checkpoint(str(directory), tag=NATIVE_TAG,
            client_state={CLIENT_KEY: body_hash}, save_latest=False, exclude_frozen_parameters=False)
        if result is not True:
            raise RuntimeError("native checkpoint save did not complete")
        backend._assert_boundary()
        if backend._counts != counts:
            raise RuntimeError("native save changed training progress")
        # Saving must not consume training randomness, including third-party hooks.
        restore_rng(rng, batch_rng, device)
        with ExitStack() as stack:
            shards = {}
            snapshots = []
            for name in _shard_names(binding):
                snapshot = stack.enter_context(snapshot_regular_file(directory / NATIVE_TAG / name,
                    label="saved ZeRO shard", max_bytes=max_shard_bytes, require_single_link=True))
                with snapshot.open_binary() as handle:
                    os.fsync(handle.fileno())
                shards[name] = snapshot.sha256
                snapshots.append(snapshot)
            types = _native_types()
            model_state, optimizer_state = [_load_shard(item, types) for item in snapshots]
            if (_validate_payloads(backend.engine, backend._config, model_state, optimizer_state, types) != counts
                    or model_state.get(CLIENT_KEY) != body_hash):
                raise ValueError("saved native/application checkpoint state join differs")
            del model_state, optimizer_state
            sealed = canonical({"format": CHECKPOINT_FORMAT, "state": body, "shards": shards})
            if len(sealed) > max_state_bytes:
                raise ValueError("checkpoint seal exceeds its bound")
            temporary = directory / ".checkpoint.tmp"
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(sealed)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(directory / NATIVE_TAG)
            _fsync_directory(directory)
            # Atomic no-clobber publication; the reader requires single-link custody.
            os.link(temporary, directory / SEAL)
            temporary.unlink()
            _fsync_directory(directory)
            _fsync_directory(directory.parent)
            return _hash(sealed)
    except BaseException as error:
        backend._failed = True
        if rng is not None:
            try:
                restore_rng(rng, batch_rng, device)
            except BaseException as rollback:
                error.add_note(f"Checkpoint RNG recovery failed; discard the process: {rollback!r}")
        error.add_note("Checkpoint save failed; preserve outputs and reconstruct the backend.")
        raise


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate checkpoint JSON key")
        result[key] = value
    return result


def _constant(value: str) -> Any:
    raise ValueError(f"nonfinite checkpoint JSON value: {value}")


def restore_training_checkpoint(backend: Zero3SFTBackend, criterion: SFTGOLoss,
                                binding: Zero3RunBinding, batch_rng: random.Random,
                                directory: Path, *, expected_sha256: str,
                                max_shard_bytes: int, max_state_bytes: int) -> RestoredProgress:
    """Restore a held application/native transaction into a fresh backend.

    The expected run and seal hash must be independently established by the
    caller. Matching producer records do not prove historical execution,
    current input availability, admission, lineage or permission to train.
    """
    device = torch.device(backend.engine.device)
    before = None
    try:
        _positive_limit(max_shard_bytes)
        _positive_limit(max_state_bytes)
        require_hash(expected_sha256)
        check_binding(backend, criterion, binding)
        before = capture_rng(batch_rng, device)
        directory = Path(directory).absolute()
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("checkpoint must be a direct directory")
        with snapshot_regular_file(directory / SEAL, label="ZeRO application seal",
                                   max_bytes=max_state_bytes, require_single_link=True) as seal:
            if seal.sha256 != expected_sha256:
                raise ValueError("checkpoint seal hash differs from the expected receipt")
            with seal.open_text() as handle:
                payload = json.load(handle, object_pairs_hook=_object, parse_constant=_constant)
            if (type(payload) is not dict or set(payload) != {"format", "state", "shards"}
                    or payload["format"] != CHECKPOINT_FORMAT or _hash(canonical(payload)) != expected_sha256):
                raise ValueError("checkpoint seal format or canonical encoding differs")
            body = payload["state"]
            if (type(body) is not dict or set(body) != {"run", "progress", "rng", "counts", "next_learning_rate"}
                    or canonical(body["run"]) != binding.encoded):
                raise ValueError("checkpoint run identity differs from the prepared run")
            counts = body["counts"]
            if type(counts) is not list or len(counts) != 3:
                raise ValueError("checkpoint requires complete native update counters")
            validate_rng(body["rng"], device)
            order = validate_progress(body["progress"], binding, tuple(counts), body["rng"]["batch"])
            expected_lr = next_learning_rate(binding, counts[0] - counts[1])
            if type(body["next_learning_rate"]) is not float or body["next_learning_rate"] != expected_lr:
                raise ValueError("checkpoint scheduler position differs")
            names = _shard_names(binding)
            if type(payload["shards"]) is not dict or set(payload["shards"]) != set(names):
                raise ValueError("checkpoint native shard inventory differs")
            for digest in payload["shards"].values():
                require_hash(digest)
            client = backend.restore_engine_shards(directory / NATIVE_TAG,
                model_sha256=payload["shards"][names[0]], optimizer_sha256=payload["shards"][names[1]],
                max_shard_bytes=max_shard_bytes)
            if backend._counts != tuple(counts) or client.get(CLIENT_KEY) != _hash(canonical(body)):
                raise ValueError("native/application checkpoint state join differs")
            _check_learning_rate(backend, binding)
            restore_rng(body["rng"], batch_rng, device)
            return RestoredProgress(body["progress"]["epoch"], body["progress"]["next_window"], order)
    except BaseException as error:
        backend._failed = True
        if before is not None:
            try:
                restore_rng(before, batch_rng, device)
            except BaseException as rollback:
                error.add_note(f"Checkpoint RNG rollback failed; discard the process: {rollback!r}")
        error.add_note("Checkpoint restore failed; reconstruct the backend before reuse.")
        raise
