"""Authenticate bounded semantics of sequential-checkpoint sidecars."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import importlib
import math
import random
import struct
from typing import Any

import torch

try:
    from .checkpoint_metadata import (
        METADATA_ONLY_SIDECAR_SCHEMA,
        SCALED_TRAINING_STATE_SCHEMA,
        validate_checkpoint_sidecar_payload_schema,
    )
    from .milestone1_observation import milestone1_numpy_seed_words
    from .stage_observation_validation import (
        validate_continuation_run_config_binding,
        validate_milestone_run_config_binding,
        validate_stage_observation,
    )
except ImportError:  # Direct script execution from the repository root.
    from checkpoint_metadata import (
        METADATA_ONLY_SIDECAR_SCHEMA,
        SCALED_TRAINING_STATE_SCHEMA,
        validate_checkpoint_sidecar_payload_schema,
    )
    from milestone1_observation import milestone1_numpy_seed_words
    from stage_observation_validation import (
        validate_continuation_run_config_binding,
        validate_milestone_run_config_binding,
        validate_stage_observation,
    )

_EARLY_STOP_KEYS = {
    "best",
    "epochs_without_improvement",
    "patience",
    "min_delta",
}
_NUMPY_RNG_KEYS = {
    "name",
    "state",
    "pos",
    "has_gauss",
    "cached_gaussian",
}

_MAX_COUNTER = 10**12
_MAX_ORDER_ITEMS = 1_000_000
_MAX_MODEL_PARAMETERS = 100_000
_MAX_CUDA_RNG_STATES = 64
_MAX_RNG_TENSOR_BYTES = 1024 * 1024
_FINITE_SCAN_CHUNK_ELEMENTS = 1024 * 1024
_MAX_TORCH_SEED = 2**64 - 1


def _exact_keys(
    value: Mapping[object, Any], expected: set[str], label: str,
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected, key=repr)
        raise ValueError(
            f"{label} keys mismatch: missing={missing!r}, extra={extra!r}")


def _mapping(value: object, label: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
    maximum: int = _MAX_COUNTER,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > maximum
    ):
        raise ValueError(
            f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _finite(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be nonempty text")
    return value


def _same_value(left: object, right: object) -> bool:
    """Compare detached metadata without bool/int or list/tuple coercion."""
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(_same_value(left[key], right[key]) for key in left)
    if isinstance(left, list):
        if not isinstance(right, list) or len(left) != len(right):
            return False
        return all(
            _same_value(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if isinstance(left, tuple):
        if not isinstance(right, tuple) or len(left) != len(right):
            return False
        return all(
            _same_value(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if isinstance(right, (list, tuple)):
        return False
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return (
            isinstance(right, float)
            and math.isfinite(left)
            and math.isfinite(right)
            and left == right
        )
    if torch.is_tensor(left) or torch.is_tensor(right):
        return False
    return left == right


def _require_run_config_binding(
    payload: Mapping[Any, Any], run_config: Mapping[str, Any],
) -> None:
    saved = _mapping(payload["run_config"], "sidecar run_config")
    if not _same_value(saved, run_config):
        raise ValueError(
            "sidecar run_config does not exactly match authenticated run_config")


def _permutation(
    value: object,
    label: str,
    *,
    expected_count: int | None = None,
) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list permutation")
    count = len(value)
    if count > _MAX_ORDER_ITEMS:
        raise ValueError(f"{label} exceeds the bounded permutation size")
    if expected_count is not None and count != expected_count:
        raise ValueError(
            f"{label} length {count} does not match {expected_count}")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"{label} must contain only non-bool integers")
    if sorted(value) != list(range(count)):
        raise ValueError(f"{label} must be a complete permutation")
    return value


def _scaled_row_batch_cardinality(
    *,
    run_config: Mapping[str, Any],
    execution: Mapping[Any, Any],
    row_order: list[int] | None,
    batch_count: int,
) -> dict[str, Any]:
    """Bind a recorded row permutation to the producer's batch-plan shape."""
    if row_order is None:
        return {
            "row_batch_cardinality_bound": False,
            "row_batch_cardinality_mode": None,
            "row_order_minimum_count": None,
            "row_order_maximum_count": None,
        }

    if "seq_len_buckets" not in run_config:
        raise ValueError(
            "scaled run_config must record seq_len_buckets when row_order "
            "is present")
    bucket_value = run_config["seq_len_buckets"]
    batch_size = _integer(
        execution.get("batch_size"), "batch_size", minimum=1)
    maximum_count = batch_count * batch_size

    if bucket_value is None:
        mode = "unbucketed_exact"
        minimum_count = (batch_count - 1) * batch_size + 1
    else:
        seq_len = _integer(
            execution.get("seq_len"), "scaled execution seq_len", minimum=2)
        if not isinstance(bucket_value, list) or len(bucket_value) < 2:
            raise ValueError(
                "seq_len_buckets must be null or a list of at least two "
                "integers")
        if any(
            isinstance(bucket, bool)
            or not isinstance(bucket, int)
            or not 2 <= bucket <= seq_len
            for bucket in bucket_value
        ):
            raise ValueError(
                "seq_len_buckets must contain integers within the "
                "authenticated sequence length")
        if bucket_value != sorted(set(bucket_value)):
            raise ValueError(
                "seq_len_buckets must be strictly increasing and unique")
        mode = "bucketed_bounds"
        minimum_count = batch_count

    row_count = len(row_order)
    if row_count < batch_count:
        raise ValueError("row_order cannot populate every observed batch")
    if row_count > maximum_count:
        raise ValueError("row_order exceeds observed batch capacity")
    if row_count < minimum_count:
        raise ValueError(
            "unbucketed row_order does not match observed batch count")
    return {
        "row_batch_cardinality_bound": True,
        "row_batch_cardinality_mode": mode,
        "row_order_minimum_count": minimum_count,
        "row_order_maximum_count": maximum_count,
    }


def _python_rng_state(value: object, label: str) -> tuple[Any, ...]:
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError(f"{label} must be a three-item Python RNG tuple")
    version, internal, gaussian = value
    if version != 3 or isinstance(version, bool):
        raise ValueError(f"{label} version must equal 3")
    if not isinstance(internal, tuple) or len(internal) != 625:
        raise ValueError(f"{label} internal state must contain 625 integers")
    if any(
        isinstance(item, bool)
        or not isinstance(item, int)
        or not 0 <= item <= 2**32 - 1
        for item in internal[:-1]
    ):
        raise ValueError(f"{label} internal words are invalid")
    index = internal[-1]
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index <= 624
    ):
        raise ValueError(f"{label} internal index is invalid")
    if gaussian is not None:
        _finite(gaussian, f"{label} Gaussian cache")
    probe = random.Random(0)
    try:
        probe.setstate(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} is not restorable by the current Python runtime"
        ) from exc
    return value


def _seeded_python_rng_state(seed: object) -> tuple[Any, ...]:
    """Derive the current runtime's isolated post-seed Python RNG state."""
    seed_value = _integer(
        seed,
        "scaled execution seed",
        maximum=_MAX_TORCH_SEED,
    )
    return random.Random(seed_value).getstate()


def _numpy_rng_state(value: object) -> Mapping[Any, Any] | None:
    if value is None:
        return None
    state = _mapping(value, "NumPy RNG state")
    _exact_keys(state, _NUMPY_RNG_KEYS, "NumPy RNG state")
    if state["name"] != "MT19937":
        raise ValueError("NumPy RNG generator must be MT19937")
    words = state["state"]
    if not isinstance(words, list) or len(words) != 624:
        raise ValueError("NumPy RNG state must contain 624 words")
    if any(
        isinstance(word, bool)
        or not isinstance(word, int)
        or not 0 <= word <= 2**32 - 1
        for word in words
    ):
        raise ValueError("NumPy RNG state words are invalid")
    _integer(state["pos"], "NumPy RNG position", maximum=624)
    has_gauss = _integer(
        state["has_gauss"], "NumPy RNG Gaussian marker", maximum=1)
    if has_gauss not in (0, 1):  # Defensive if the integer helper changes.
        raise ValueError("NumPy RNG Gaussian marker must be zero or one")
    _finite(state["cached_gaussian"], "NumPy RNG cached Gaussian")
    try:
        numpy = importlib.import_module("numpy")
    except ImportError as exc:
        raise ValueError(
            "NumPy RNG state is not restorable without the current NumPy runtime"
        ) from exc
    try:
        probe = numpy.random.RandomState(0)
        probe.set_state((
            state["name"],
            numpy.asarray(words, dtype=numpy.uint32),
            state["pos"],
            state["has_gauss"],
            state["cached_gaussian"],
        ))
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "NumPy RNG state is not restorable by the current NumPy runtime"
        ) from exc
    return state


def _seeded_numpy_rng_state(seed: object) -> dict[str, Any]:
    """Derive the current runtime's isolated post-seed MT19937 state."""
    seed_words = milestone1_numpy_seed_words(seed)
    try:
        numpy = importlib.import_module("numpy")
    except ImportError as exc:
        raise ValueError(
            "NumPy seed state cannot replay without the current NumPy runtime"
        ) from exc
    try:
        probe = numpy.random.RandomState(0)
        probe.seed(
            seed_words[0] if len(seed_words) == 1 else seed_words)
        name, state, pos, has_gauss, cached_gaussian = probe.get_state()
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "NumPy seed state cannot replay in the current NumPy runtime"
        ) from exc
    return {
        "name": str(name),
        "state": state.astype("uint32").tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _rng_tensor(value: object, label: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise ValueError(f"{label} must be a tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{label} must be on CPU")
    if value.layout != torch.strided:
        raise ValueError(f"{label} must use strided layout")
    if value.dtype != torch.uint8:
        raise ValueError(f"{label} must use uint8 dtype")
    if value.dim() != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if not value.is_contiguous():
        raise ValueError(f"{label} must be contiguous")
    byte_count = value.numel()
    if not 1 <= byte_count <= _MAX_RNG_TENSOR_BYTES:
        raise ValueError(f"{label} exceeds the bounded byte count")
    return value


def _restore_cpu_torch_rng_state(
    value: torch.Tensor, label: str,
) -> None:
    probe = torch.Generator(device="cpu")
    try:
        probe.set_state(value.clone())
    except RuntimeError as exc:
        raise ValueError(
            f"{label} is not restorable by the current CPU Torch runtime"
        ) from exc


def _cuda_rng_states(value: object) -> list[torch.Tensor] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= _MAX_CUDA_RNG_STATES
    ):
        raise ValueError(
            "CUDA RNG state must contain between 1 and "
            f"{_MAX_CUDA_RNG_STATES} device states")
    return [
        _rng_tensor(item, f"CUDA RNG state {index}")
        for index, item in enumerate(value)
    ]


def _finite_tensor(value: torch.Tensor, label: str) -> None:
    if not (value.is_floating_point() or value.is_complex()):
        return
    flattened = value.detach().view(-1)
    for offset in range(0, flattened.numel(), _FINITE_SCAN_CHUNK_ELEMENTS):
        chunk = flattened[offset:offset + _FINITE_SCAN_CHUNK_ELEMENTS]
        if not bool(torch.isfinite(chunk).all().item()):
            raise ValueError(f"{label} must contain only finite values")


def _validate_adamw_second_moment_domains(
    exp_avg_sq: torch.Tensor,
    *,
    max_exp_avg_sq: torch.Tensor | None,
    label: str,
) -> None:
    if not exp_avg_sq.is_floating_point():
        raise ValueError(f"{label} second moment must be floating-point")
    second_moment = exp_avg_sq.detach().view(-1)
    maximum = (
        None
        if max_exp_avg_sq is None
        else max_exp_avg_sq.detach().view(-1)
    )
    for offset in range(0, second_moment.numel(), _FINITE_SCAN_CHUNK_ELEMENTS):
        chunk = second_moment[offset:offset + _FINITE_SCAN_CHUNK_ELEMENTS]
        if bool((chunk < 0).any().item()):
            raise ValueError(f"{label} second moment must be nonnegative")
        if maximum is not None:
            maximum_chunk = maximum[
                offset:offset + _FINITE_SCAN_CHUNK_ELEMENTS]
            if bool((maximum_chunk < chunk).any().item()):
                raise ValueError(
                    f"{label} AMSGrad maximum must dominate the second moment")


def _probe_isolated_adamw_zero_gradient_steps(
    parameters: list[torch.nn.Parameter],
    *,
    group: Mapping[Any, Any],
    state: Mapping[Any, Any],
) -> None:
    """Exercise saved AdamW state without mutating authenticated objects."""
    for index, parameter in enumerate(parameters):
        isolated_parameter = torch.nn.Parameter(parameter.detach().clone())
        isolated_optimizer = torch.optim.AdamW(
            [isolated_parameter],
            lr=float(group["lr"]),
            weight_decay=float(group["weight_decay"]),
        )
        isolated_group = dict(group)
        isolated_group["params"] = [0]
        parameter_state = _mapping(
            state[index], f"optimizer state for parameter {index}")
        isolated_state = {
            field: value.detach().clone()
            for field, value in parameter_state.items()
        }
        try:
            isolated_optimizer.load_state_dict({
                "state": {0: isolated_state},
                "param_groups": [isolated_group],
            })
            isolated_parameter.grad = torch.zeros_like(isolated_parameter)
            isolated_optimizer.step()
        except Exception as exc:
            raise ValueError(
                "current AdamW zero-gradient step failed for "
                f"parameter {index}"
            ) from exc

        _finite_tensor(
            isolated_parameter,
            f"isolated zero-gradient AdamW step parameter {index}",
        )
        stepped_state = _mapping(
            isolated_optimizer.state[isolated_parameter],
            f"isolated optimizer state for parameter {index}",
        )
        for field, value in stepped_state.items():
            if not torch.is_tensor(value):
                raise ValueError(
                    "isolated AdamW state field "
                    f"{field!r} for parameter {index} must remain a tensor")
            _finite_tensor(
                value,
                "isolated zero-gradient AdamW step state "
                f"{field!r} for parameter {index}",
            )


def _optimizer_tensor(
    value: object,
    parameter: torch.nn.Parameter,
    label: str,
) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise ValueError(f"{label} must be a tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{label} must be on CPU")
    if value.layout != torch.strided:
        raise ValueError(f"{label} must use strided layout")
    if not value.is_contiguous():
        raise ValueError(f"{label} must be contiguous")
    if tuple(value.shape) != tuple(parameter.shape):
        raise ValueError(
            f"{label} shape {tuple(value.shape)!r} does not match model "
            f"parameter shape {tuple(parameter.shape)!r}")
    if value.dtype != parameter.dtype:
        raise ValueError(
            f"{label} dtype {value.dtype} does not match model parameter "
            f"dtype {parameter.dtype}")
    _finite_tensor(value, label)
    return value


def _optimizer_step(value: object, expected_step: int, label: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise ValueError(f"{label} optimizer step must be a tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{label} optimizer step must be on CPU")
    if value.layout != torch.strided:
        raise ValueError(f"{label} optimizer step must use strided layout")
    if not value.is_contiguous():
        raise ValueError(f"{label} optimizer step must be contiguous")
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError(f"{label} optimizer step must be one float32 scalar")
    scalar = float(value.detach().reshape(()).item())
    if not math.isfinite(scalar) or scalar != expected_step:
        raise ValueError(
            f"{label} optimizer step does not match sidecar step")
    return value


def _hash_value(hasher: Any, value: object) -> None:
    """Update a digest with one already-bounded, validated value."""
    if value is None:
        hasher.update(b"N")
    elif isinstance(value, bool):
        hasher.update(b"B1" if value else b"B0")
    elif isinstance(value, int):
        encoded = str(value).encode("ascii")
        hasher.update(b"I" + len(encoded).to_bytes(8, "big") + encoded)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("digest input contains a non-finite float")
        hasher.update(b"F" + struct.pack(">d", value))
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
        hasher.update(b"S" + len(encoded).to_bytes(8, "big") + encoded)
    elif torch.is_tensor(value):
        tensor = value.detach()
        if tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise ValueError("digest tensor must be a CPU strided tensor")
        tensor = tensor.contiguous()
        _hash_value(hasher, str(tensor.dtype))
        _hash_value(hasher, list(tensor.shape))
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        hasher.update(b"T" + len(raw).to_bytes(8, "big") + raw)
    elif isinstance(value, Mapping):
        hasher.update(b"M" + len(value).to_bytes(8, "big"))
        for key in sorted(value, key=lambda item: (type(item).__name__, repr(item))):
            _hash_value(hasher, key)
            _hash_value(hasher, value[key])
    elif isinstance(value, tuple):
        hasher.update(b"U" + len(value).to_bytes(8, "big"))
        for item in value:
            _hash_value(hasher, item)
    elif isinstance(value, list):
        hasher.update(b"L" + len(value).to_bytes(8, "big"))
        for item in value:
            _hash_value(hasher, item)
    else:
        raise ValueError(
            f"digest input contains unsupported {type(value).__name__}")


def _content_sha256(value: object) -> str:
    hasher = hashlib.sha256()
    _hash_value(hasher, value)
    return hasher.hexdigest()


def _scaled_observation(
    run_config: Mapping[str, Any],
) -> tuple[Mapping[Any, Any], Mapping[Any, Any], Mapping[Any, Any]]:
    observation = _mapping(
        run_config.get("milestone1_stage_observation"),
        "scaled milestone1 observation",
    )
    if observation.get("producer") != "train_scaled":
        raise ValueError(
            "scaled sidecar requires a train_scaled milestone1 observation")
    execution = _mapping(
        observation.get("execution"), "scaled milestone1 execution")
    settings = _mapping(
        observation.get("settings"), "scaled milestone1 settings")
    optimizer = _mapping(
        settings.get("optimizer"), "scaled milestone1 optimizer")
    return observation, execution, optimizer


def _terminal_observation_state(
    observation: Mapping[Any, Any],
) -> tuple[Mapping[Any, Any], Mapping[Any, Any], int]:
    updates = observation.get("updates")
    segments = observation.get("segments")
    update_count = _integer(
        observation.get("update_count"), "milestone1 update_count", minimum=1)
    if not isinstance(updates, list) or len(updates) != update_count:
        raise ValueError("milestone1 update_count does not match updates")
    if not isinstance(segments, list) or not segments:
        raise ValueError("milestone1 segments must be a nonempty list")
    terminal_update = _mapping(updates[-1], "terminal milestone1 update")
    terminal_segment = _mapping(segments[-1], "terminal milestone1 segment")
    return terminal_update, terminal_segment, update_count


def _scheduled_learning_rate(
    scheduler_step: int,
    *,
    total_steps: int,
    base_learning_rate: float,
    warmup_steps: int,
) -> float:
    if scheduler_step < warmup_steps:
        return (
            base_learning_rate
            * (scheduler_step + 1)
            / max(1, warmup_steps)
        )
    progress = (
        (scheduler_step - warmup_steps)
        / max(1, total_steps - warmup_steps)
    )
    return (
        0.5
        * base_learning_rate
        * (1.0 + math.cos(math.pi * min(1.0, progress)))
    )


def _replay_scaled_learning_rates(
    observation: Mapping[Any, Any],
    *,
    total_steps: int,
    warmup_steps: int,
    base_learning_rate: float,
) -> float:
    updates = observation.get("updates")
    if not isinstance(updates, list) or not updates:
        raise ValueError("scaled observation updates must be a nonempty list")
    terminal_learning_rate = 0.0
    for index, value in enumerate(updates):
        update = _mapping(value, f"milestone1 update {index}")
        one_based_step = _integer(
            update.get("step"), f"milestone1 update {index} step", minimum=1)
        if one_based_step != index + 1:
            raise ValueError(
                "scaled observation update steps are not contiguous")
        expected = _scheduled_learning_rate(
            one_based_step - 1,
            total_steps=total_steps,
            base_learning_rate=base_learning_rate,
            warmup_steps=warmup_steps,
        )
        recorded = _finite(
            update.get("learning_rate"),
            f"milestone1 update {index} learning rate",
        )
        if recorded != expected:
            raise ValueError(
                f"milestone1 update {index} learning rate does not match "
                "the declared schedule")
        terminal_learning_rate = expected
    return terminal_learning_rate


def _replay_scaled_data_order(
    *,
    execution: Mapping[Any, Any],
    completed_epochs: int,
    batch_count: int,
    order: list[int],
    row_order: list[int] | None,
    batch_rng_state: tuple[Any, ...],
) -> tuple[str, list[list[int]]]:
    seed = _integer(
        execution.get("seed"),
        "scaled execution seed",
        maximum=_MAX_TORCH_SEED,
    )
    row_shuffle = execution.get("per_epoch_row_shuffle")
    if not isinstance(row_shuffle, bool):
        raise ValueError("per_epoch_row_shuffle must be a boolean")
    batch_shuffle = execution.get("per_epoch_batch_shuffle")
    if batch_shuffle is not True:
        raise ValueError("per_epoch_batch_shuffle must be the boolean true")
    pre_shuffle = execution.get("pre_shuffle_rows")
    if not isinstance(pre_shuffle, bool):
        raise ValueError("pre_shuffle_rows must be a boolean")

    replayed_row_order = None
    if row_shuffle:
        if row_order is None:
            raise ValueError(
                "per-epoch row-shuffling producer requires row_order")
        replayed_row_order = list(range(len(row_order)))
    elif row_order is not None:
        raise ValueError(
            "scaled execution without per-epoch row shuffle requires "
            "row_order=null")

    replay_rng = random.Random(seed)
    replayed_order: list[int] = []
    replayed_orders: list[list[int]] = []
    for _ in range(completed_epochs):
        if replayed_row_order is not None:
            replay_rng.shuffle(replayed_row_order)
        replayed_order = list(range(batch_count))
        replay_rng.shuffle(replayed_order)
        replayed_orders.append(replayed_order)

    if replayed_order != order:
        raise ValueError(
            "batch order does not replay from the recorded seed and epochs")
    if replayed_row_order != row_order:
        raise ValueError(
            "row order does not replay from the recorded seed and epochs")
    if not _same_value(replay_rng.getstate(), batch_rng_state):
        raise ValueError(
            "batch RNG state does not replay from the recorded seed and epochs")
    return (
        _content_sha256({
            "seed": seed,
            "completed_epochs": completed_epochs,
            "batch_count": batch_count,
            "row_count": 0 if row_order is None else len(row_order),
            "per_epoch_row_shuffle": row_shuffle,
            "per_epoch_batch_shuffle": True,
            "pre_shuffle_rows_excluded_from_epoch_rng": True,
            "order": replayed_order,
            "row_order": replayed_row_order,
            "batch_rng_state": replay_rng.getstate(),
        }),
        replayed_orders,
    )


def _replay_scaled_successful_update_order(
    observation: Mapping[Any, Any],
    *,
    replayed_orders: list[list[int]],
) -> dict[str, Any]:
    updates = observation.get("updates")
    if not isinstance(updates, list) or not updates:
        raise ValueError("scaled observation updates must be a nonempty list")

    clean_updates = [
        _mapping(value, f"milestone1 update {index}")
        for index, value in enumerate(updates)
    ]
    observed_epochs = [
        _integer(
            update.get("epoch"),
            f"milestone1 update {index} epoch",
            minimum=1,
        )
        for index, update in enumerate(clean_updates)
    ]
    epoch_sequence = [
        epoch
        for index, epoch in enumerate(observed_epochs)
        if index == 0 or epoch != observed_epochs[index - 1]
    ]
    expected_epochs = list(range(1, len(replayed_orders) + 1))
    if epoch_sequence != expected_epochs:
        raise ValueError(
            "scaled observation update epochs must cover exactly "
            "1..completed_epochs")

    schedule = []
    skipped_batch_slots = 0
    update_cursor = 0
    for epoch, replayed_order in enumerate(replayed_orders, start=1):
        epoch_updates = []
        while (
            update_cursor < len(clean_updates)
            and observed_epochs[update_cursor] == epoch
        ):
            epoch_updates.append(clean_updates[update_cursor])
            update_cursor += 1
        if not epoch_updates:  # The exact epoch sequence already guards this.
            raise ValueError(
                "scaled observation update epochs must cover exactly "
                "1..completed_epochs")

        replayed_positions = [0] * len(replayed_order)
        for position, source_batch_index in enumerate(replayed_order):
            replayed_positions[source_batch_index] = position
        sources = []
        positions = []
        seen_sources: set[int] = set()
        for expected_batch, update in enumerate(epoch_updates, start=1):
            batch = _integer(
                update.get("batch"),
                f"milestone1 epoch {epoch} batch counter",
                minimum=1,
            )
            if batch != expected_batch:
                raise ValueError(
                    "scaled observation batch counters must be contiguous "
                    "within each epoch")
            source = _integer(
                update.get("source_batch_index"),
                f"milestone1 epoch {epoch} source_batch_index",
                maximum=len(replayed_order) - 1,
            )
            if source in seen_sources:
                raise ValueError(
                    "scaled observation source batch indices must be "
                    "distinct within each epoch")
            seen_sources.add(source)
            position = replayed_positions[source]
            if positions and position <= positions[-1]:
                raise ValueError(
                    "scaled observation source positions must be strictly "
                    "increasing in replayed batch order")
            sources.append(source)
            positions.append(position)

        skipped = len(replayed_order) - len(epoch_updates)
        skipped_batch_slots += skipped
        schedule.append({
            "epoch": epoch,
            "successful_update_count": len(epoch_updates),
            "source_batch_indices": sources,
            "replayed_positions": positions,
            "skipped_batch_slot_count": skipped,
        })

    if update_cursor != len(clean_updates):
        raise ValueError(
            "scaled observation update epochs must cover exactly "
            "1..completed_epochs")
    return {
        "successful_update_order_replayed": True,
        "successful_update_epoch_count": len(replayed_orders),
        "successful_update_count": len(clean_updates),
        "skipped_batch_slot_count": skipped_batch_slots,
        "successful_update_schedule_sha256": _content_sha256(schedule),
        "successful_batch_counters_replayed": True,
        "source_batch_indices_bounded": True,
        "successful_updates_are_order_subsequence": True,
    }


def _early_stop_state(
    value: object, selection: Mapping[Any, Any],
) -> Mapping[Any, Any] | None:
    mode = selection.get("mode")
    if mode == "latest_epoch":
        if value is not None:
            raise ValueError(
                "latest-epoch scaled sidecar cannot carry early-stop state")
        return None
    if mode != "best_hard_bucket":
        raise ValueError("scaled checkpoint selection mode is invalid")
    state = _mapping(value, "hard-bucket early-stop state")
    _exact_keys(state, _EARLY_STOP_KEYS, "hard-bucket early-stop state")
    _finite(state["best"], "hard-bucket early-stop best")
    misses = _integer(
        state["epochs_without_improvement"],
        "hard-bucket early-stop epochs_without_improvement",
    )
    if misses != 0:
        raise ValueError(
            "published best hard-bucket early-stop state must have zero misses")
    patience = _integer(
        state["patience"], "hard-bucket early-stop patience", minimum=1)
    if patience != selection.get("early_stop_patience"):
        raise ValueError(
            "hard-bucket early-stop patience does not match observation")
    if _finite(state["min_delta"], "hard-bucket early-stop min_delta") != 0.0:
        raise ValueError("hard-bucket early-stop min_delta must equal zero")
    return state


def _validate_adamw_state(
    value: object,
    *,
    model: torch.nn.Module,
    observed_optimizer: Mapping[Any, Any],
    terminal_learning_rate: float,
    step: int,
) -> tuple[Mapping[Any, Any], int, int]:
    optimizer_state = _mapping(value, "optimizer state")
    _exact_keys(optimizer_state, {"state", "param_groups"}, "optimizer state")
    parameters = [parameter for parameter in model.parameters()
                  if parameter.requires_grad]
    if not 1 <= len(parameters) <= _MAX_MODEL_PARAMETERS:
        raise ValueError("optimizer parameter count is outside the bound")
    if any(parameter.device.type != "cpu" for parameter in parameters):
        raise ValueError("canonical model parameters must be on CPU")

    groups = optimizer_state["param_groups"]
    if not isinstance(groups, list) or len(groups) != 1:
        raise ValueError("optimizer must contain exactly one parameter group")
    group = _mapping(groups[0], "optimizer parameter group")

    base_learning_rate = _finite(
        observed_optimizer.get("base_learning_rate"),
        "observed AdamW base learning rate",
    )
    weight_decay = _finite(
        observed_optimizer.get("weight_decay"),
        "observed AdamW weight decay",
    )
    template_optimizer = torch.optim.AdamW(
        parameters,
        lr=base_learning_rate,
        weight_decay=weight_decay,
    )
    template_group = template_optimizer.state_dict()["param_groups"][0]
    _exact_keys(group, set(template_group), "optimizer parameter group")

    indices = group["params"]
    expected_indices = list(range(len(parameters)))
    if not isinstance(indices, list) or indices != expected_indices or any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in indices
    ):
        raise ValueError(
            "optimizer parameter indices must exactly match canonical model order")
    if _finite(group["lr"], "optimizer learning rate") != terminal_learning_rate:
        raise ValueError(
            "optimizer learning rate does not match terminal observation update")

    observed_fields = {
        "weight_decay": observed_optimizer.get("weight_decay"),
        "betas": tuple(observed_optimizer.get("betas", ())),
        "eps": observed_optimizer.get("eps"),
        "amsgrad": observed_optimizer.get("amsgrad"),
        "maximize": observed_optimizer.get("maximize"),
        "foreach": observed_optimizer.get("foreach"),
        "capturable": observed_optimizer.get("capturable"),
        "differentiable": observed_optimizer.get("differentiable"),
        "fused": observed_optimizer.get("fused"),
    }
    for field, observed in observed_fields.items():
        if not _same_value(group[field], observed):
            raise ValueError(
                f"optimizer parameter group {field} does not match observation")

    state = _mapping(optimizer_state["state"], "optimizer tensor state")
    if set(state) != set(expected_indices) or any(
        isinstance(index, bool) or not isinstance(index, int) for index in state
    ):
        raise ValueError(
            "optimizer state parameter indices must exactly match canonical model order")
    amsgrad = group["amsgrad"]
    expected_state_keys = {"step", "exp_avg", "exp_avg_sq"}
    if amsgrad:
        expected_state_keys.add("max_exp_avg_sq")
    for index, parameter in enumerate(parameters):
        parameter_state = _mapping(
            state[index], f"optimizer state for parameter {index}")
        _exact_keys(
            parameter_state,
            expected_state_keys,
            f"optimizer state for parameter {index}",
        )
        _optimizer_step(
            parameter_state["step"], step, f"parameter {index}")
        _optimizer_tensor(
            parameter_state["exp_avg"], parameter,
            f"parameter {index} exp_avg",
        )
        exp_avg_sq = _optimizer_tensor(
            parameter_state["exp_avg_sq"], parameter,
            f"parameter {index} exp_avg_sq",
        )
        max_exp_avg_sq = None
        if amsgrad:
            max_exp_avg_sq = _optimizer_tensor(
                parameter_state["max_exp_avg_sq"], parameter,
                f"parameter {index} max_exp_avg_sq",
            )
        _validate_adamw_second_moment_domains(
            exp_avg_sq,
            max_exp_avg_sq=max_exp_avg_sq,
            label=f"parameter {index}",
        )

    for field, observed in observed_fields.items():
        if not _same_value(template_group[field], observed):
            raise ValueError(
                f"optimizer parameter group {field} is not the producer default")
    for field in set(template_group) - {"params", "lr", *observed_fields}:
        if not _same_value(group[field], template_group[field]):
            raise ValueError(
                f"optimizer parameter group {field} is not the producer default")
    try:
        template_optimizer.load_state_dict(dict(optimizer_state))
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            "optimizer state is not loadable by the current AdamW runtime"
        ) from exc
    _probe_isolated_adamw_zero_gradient_steps(
        parameters,
        group=group,
        state=state,
    )
    return optimizer_state, len(parameters), len(state)


def _validate_metadata_only_payload(
    payload: Mapping[Any, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    validate_checkpoint_sidecar_payload_schema(
        payload,
        expected_schema=METADATA_ONLY_SIDECAR_SCHEMA,
    )
    if payload["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("metadata-only sidecar checkpoint digest mismatch")
    _require_run_config_binding(payload, run_config)
    return {
        "schema": METADATA_ONLY_SIDECAR_SCHEMA,
        "metadata_only": True,
        "exact_keys": True,
        "checkpoint_bound": True,
        "run_config_bound": True,
        "producer_written_current_state": True,
        "historical_execution_attested": False,
        "capability_authority": False,
        "promotion_authority": False,
    }


def _validate_scaled_payload(
    payload: Mapping[Any, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    model: torch.nn.Module,
) -> dict[str, Any]:
    validate_checkpoint_sidecar_payload_schema(
        payload,
        expected_schema=SCALED_TRAINING_STATE_SCHEMA,
    )
    if payload["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("scaled sidecar checkpoint digest mismatch")
    _require_run_config_binding(payload, run_config)

    observation, execution, observed_optimizer = _scaled_observation(run_config)
    run_config_binding = validate_milestone_run_config_binding(
        observation, run_config)
    _terminal_update, terminal_segment, update_count = (
        _terminal_observation_state(observation))
    completed_epochs = _integer(
        payload["completed_epochs"], "completed_epochs", minimum=1)
    step = _integer(payload["step"], "step", minimum=1)
    total_steps = _integer(payload["total_steps"], "total_steps", minimum=1)
    warmup = _integer(payload["warmup"], "warmup")
    if completed_epochs != _integer(
        terminal_segment.get("end_epoch"), "terminal end_epoch", minimum=1
    ):
        raise ValueError("completed_epochs does not match terminal observation")
    if step != _integer(
        terminal_segment.get("end_step"), "terminal end_step", minimum=1
    ) or step != update_count:
        raise ValueError("step does not match terminal observation")
    if completed_epochs > step:
        raise ValueError(
            "completed_epochs exceeds the successful-update count")
    if total_steps != _integer(
        observed_optimizer.get("total_steps"),
        "observed total_steps",
        minimum=1,
    ):
        raise ValueError("total_steps does not match observation scheduler")
    if warmup != _integer(
        observed_optimizer.get("warmup_steps"), "observed warmup", minimum=0
    ):
        raise ValueError("warmup does not match observation scheduler")
    if warmup > total_steps or step > total_steps:
        raise ValueError("scaled sidecar scheduler counters are contradictory")
    base_learning_rate = _finite(
        observed_optimizer.get("base_learning_rate"),
        "observed AdamW base learning rate",
    )
    terminal_learning_rate = _replay_scaled_learning_rates(
        observation,
        total_steps=total_steps,
        warmup_steps=warmup,
        base_learning_rate=base_learning_rate,
    )
    requested_epochs = _integer(
        execution.get("requested_epochs"), "requested_epochs", minimum=1)
    if completed_epochs > requested_epochs:
        raise ValueError("completed_epochs exceeds requested_epochs")
    if total_steps % requested_epochs:
        raise ValueError("total_steps is not divisible by requested_epochs")
    batch_count = total_steps // requested_epochs
    if not 1 <= batch_count <= _MAX_ORDER_ITEMS:
        raise ValueError("batch order count is outside the bound")
    order = _permutation(
        payload["order"], "batch order", expected_count=batch_count)

    row_order_value = payload["row_order"]
    row_order = None
    if row_order_value is not None:
        row_order = _permutation(row_order_value, "row_order")
        if not row_order:
            raise ValueError("row_order must not be empty")
    settings = _mapping(observation.get("settings"), "scaled settings")
    selection = _mapping(
        settings.get("checkpoint_selection"), "checkpoint selection")
    early_stop = _early_stop_state(
        payload["hard_bucket_early_stop_state"], selection)

    batch_rng = _python_rng_state(payload["batch_rng_state"], "batch RNG")
    python_rng = _python_rng_state(
        payload["python_random_state"], "Python RNG")
    seeded_python_rng = _seeded_python_rng_state(execution.get("seed"))
    python_rng_seed_state_replayed = _same_value(
        python_rng, seeded_python_rng)
    if (
        selection.get("mode") == "latest_epoch"
        and not python_rng_seed_state_replayed
    ):
        raise ValueError(
            "Python RNG state does not replay from the authenticated seed")
    python_rng_seed_state_sha256 = (
        _content_sha256(seeded_python_rng)
        if python_rng_seed_state_replayed
        else None
    )
    numpy_rng = _numpy_rng_state(payload["numpy_random_state"])
    numpy_rng_seed_state_replayed = False
    numpy_rng_seed_state_sha256 = None
    if numpy_rng is not None:
        seeded_numpy_rng = _seeded_numpy_rng_state(execution.get("seed"))
        numpy_rng_seed_state_replayed = _same_value(
            numpy_rng, seeded_numpy_rng)
        if (
            selection.get("mode") == "latest_epoch"
            and not numpy_rng_seed_state_replayed
        ):
            raise ValueError(
                "NumPy RNG state does not replay from the authenticated seed")
        if numpy_rng_seed_state_replayed:
            numpy_rng_seed_state_sha256 = _content_sha256(seeded_numpy_rng)
    torch_rng = _rng_tensor(payload["torch_rng_state"], "Torch RNG state")
    _restore_cpu_torch_rng_state(torch_rng, "Torch RNG state")
    cuda_rng = _cuda_rng_states(payload["cuda_rng_state_all"])
    data_order_replay_sha256, replayed_orders = _replay_scaled_data_order(
        execution=execution,
        completed_epochs=completed_epochs,
        batch_count=batch_count,
        order=order,
        row_order=row_order,
        batch_rng_state=batch_rng,
    )
    row_batch_cardinality = _scaled_row_batch_cardinality(
        run_config=run_config,
        execution=execution,
        row_order=row_order,
        batch_count=batch_count,
    )
    successful_update_order = _replay_scaled_successful_update_order(
        observation,
        replayed_orders=replayed_orders,
    )

    optimizer_state, parameter_count, state_count = _validate_adamw_state(
        payload["optimizer_state_dict"],
        model=model,
        observed_optimizer=observed_optimizer,
        terminal_learning_rate=terminal_learning_rate,
        step=step,
    )
    optimizer_state_sha256 = _content_sha256(optimizer_state)
    rng_state_sha256 = _content_sha256({
        "batch": batch_rng,
        "python": python_rng,
        "numpy": numpy_rng,
        "torch": torch_rng,
        "cuda": cuda_rng,
        "order": order,
        "row_order": row_order,
        "early_stop": early_stop,
    })
    return {
        "schema": SCALED_TRAINING_STATE_SCHEMA,
        "metadata_only": False,
        "exact_keys": True,
        "checkpoint_bound": True,
        "run_config_bound": True,
        **run_config_binding,
        "completed_epochs": completed_epochs,
        "step": step,
        "total_steps": total_steps,
        "warmup_steps": warmup,
        "batch_order_count": len(order),
        "row_order_count": 0 if row_order is None else len(row_order),
        **row_batch_cardinality,
        "cuda_rng_state_count": 0 if cuda_rng is None else len(cuda_rng),
        "optimizer_parameter_count": parameter_count,
        "optimizer_state_count": state_count,
        "optimizer_state_sha256": optimizer_state_sha256,
        "rng_state_sha256": rng_state_sha256,
        "data_order_replay_sha256": data_order_replay_sha256,
        "data_order_replayed": True,
        "batch_order_replayed": True,
        "batch_rng_state_replayed": True,
        "row_order_posture_bound": True,
        "row_order_replayed": True,
        "pre_shuffle_rows_excluded_from_epoch_rng": True,
        **successful_update_order,
        "scheduler_replayed": True,
        "python_rng_runtime_restorable": True,
        "python_rng_seed_state_replayed": python_rng_seed_state_replayed,
        "python_rng_seed_state_sha256": python_rng_seed_state_sha256,
        "numpy_rng_runtime_restorable": numpy_rng is not None,
        "numpy_rng_seed_state_replayed": numpy_rng_seed_state_replayed,
        "numpy_rng_seed_state_sha256": numpy_rng_seed_state_sha256,
        "torch_cpu_rng_runtime_restorable": True,
        "cuda_rng_runtime_restorable": False,
        "optimizer_second_moments_nonnegative": True,
        "optimizer_amsgrad_maximum_dominance": True,
        "optimizer_runtime_loadable": True,
        "optimizer_isolated_zero_gradient_steps_finite": True,
        "optimizer_zero_gradient_step_parameter_count": parameter_count,
        "producer_written_current_state": True,
        "historical_execution_attested": False,
        "successful_resume_attested": False,
        "next_optimizer_step_attested": False,
        "cross_device_replay_attested": False,
        "parameter_deltas_attested": False,
        "capability_authority": False,
        "promotion_authority": False,
    }


def validate_stage_sidecar_payload(
    stage: str,
    payload: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    model: torch.nn.Module,
    tokenizer: object | None = None,
    grpo_reward_replayer: object = None,
) -> dict[str, Any]:
    """Validate one held sidecar payload and return compact current evidence.

    Runtime probes use isolated CPU RNG and optimizer objects. They do not
    mutate global RNG or model state, exercise CUDA, or claim that a future
    resume will succeed.
    """
    if stage not in {
        "milestone1", "grpo", "english_continuation", "evolved_continuation",
    }:
        raise ValueError(f"unsupported checkpoint stage {stage!r}")
    payload_mapping = _mapping(payload, "sidecar payload")
    run_config_mapping = _mapping(run_config, "authenticated run_config")
    if run_config_mapping.get("stage") != stage:
        raise ValueError(f"{stage} sidecar run_config stage mismatch")
    held_checkpoint_sha256 = _sha256(
        checkpoint_sha256, "held checkpoint digest")
    if not isinstance(model, torch.nn.Module):
        raise ValueError("canonical model must be a torch module")

    stage_label = {
        "milestone1": "milestone1",
        "grpo": "GRPO",
        "english_continuation": "English",
        "evolved_continuation": "Evolved",
    }[stage]
    reasoning_label = (
        "GRPO sidecar reasoning_format"
        if stage == "grpo"
        else f"{stage_label} run_config reasoning_format"
    )
    parent_checkpoint_sha256 = None
    parent_sidecar_sha256 = None
    if stage != "milestone1":
        parent_checkpoint_sha256 = _sha256(
            run_config_mapping.get("base_checkpoint_sha256"),
            f"{stage_label} sidecar parent checkpoint digest",
        )
        parent_sidecar_sha256 = _sha256(
            run_config_mapping.get("base_checkpoint_training_state_sha256"),
            f"{stage_label} sidecar parent sidecar digest",
        )
    observation_evidence = validate_stage_observation(
        stage,
        run_config_mapping,
        checkpoint_sha256=held_checkpoint_sha256,
        tokenizer_sha256=_sha256(
            run_config_mapping.get("tokenizer_sha256"),
            f"{stage_label} sidecar tokenizer digest",
        ),
        reasoning_format=_text(
            run_config_mapping.get("reasoning_format"),
            reasoning_label,
        ),
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        parent_sidecar_sha256=parent_sidecar_sha256,
        tokenizer=tokenizer,
        grpo_reward_replayer=grpo_reward_replayer,
    )

    if stage == "milestone1":
        observation = _mapping(
            run_config_mapping.get("milestone1_stage_observation"),
            "milestone1 observation",
        )
        if observation_evidence.get("producer") == "train_scaled":
            return _validate_scaled_payload(
                payload_mapping,
                run_config_mapping,
                checkpoint_sha256=held_checkpoint_sha256,
                model=model,
            )
        evidence = _validate_metadata_only_payload(
            payload_mapping,
            run_config_mapping,
            checkpoint_sha256=held_checkpoint_sha256,
        )
        evidence.update(validate_milestone_run_config_binding(
            observation, run_config_mapping))
        return evidence

    evidence = _validate_metadata_only_payload(
        payload_mapping,
        run_config_mapping,
        checkpoint_sha256=held_checkpoint_sha256,
    )
    if stage == "grpo":
        evidence["stage_observation_schema"] = observation_evidence.pop(
            "schema")
        evidence.update(observation_evidence)
        return evidence

    observation_field = {
        "english_continuation": "english_continuation_observation",
        "evolved_continuation": "evolved_continuation_observation",
    }[stage]
    continuation_observation = _mapping(
        run_config_mapping.get(observation_field),
        f"{stage} observation",
    )
    evidence.update(validate_continuation_run_config_binding(
        stage, continuation_observation, run_config_mapping))
    return evidence
