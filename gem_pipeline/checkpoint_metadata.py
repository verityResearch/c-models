"""Safe, shared checkpoint architecture metadata handling.

Weights alone do not encode every model semantic.  In particular, attention
head partitioning, context length, and MoE top-k can change without changing a
state-dict tensor shape.  Every continuation/evaluation/export path must resolve
those values from the checkpoint sidecar (or require explicit values for a
legacy raw checkpoint) before constructing a model.
"""

from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
import pickle
import random
import stat
import tempfile
from types import MappingProxyType
from typing import Any, BinaryIO, Callable, Iterator, Mapping, TextIO, cast

import torch

try:
    from .reasoning_envelope import (
        CANONICAL_REASONING_FORMAT,
        LEGACY_REASONING_FORMAT,
    )
except ImportError:  # Direct script execution from the repository root.
    from reasoning_envelope import (
        CANONICAL_REASONING_FORMAT,
        LEGACY_REASONING_FORMAT,
    )

try:
    from .milestone1_observation import (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
    )
except ImportError:  # Direct script execution from the repository root.
    from milestone1_observation import (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
    )


class CheckpointMetadataError(ValueError):
    """Checkpoint metadata is missing, malformed, or conflicts with the CLI."""


class UnboundCheckpointMetadataError(CheckpointMetadataError):
    """A legacy sidecar is not bound to the adjacent checkpoint bytes."""


@dataclass(frozen=True)
class CheckpointParentLineage:
    """Exact direct-parent identity recorded by one continuation sidecar."""

    checkpoint_path: str
    checkpoint_sha256: str
    sidecar_sha256: str


@dataclass(frozen=True)
class ScaledCheckpointCounters:
    """Exact producer-held progress counters for one scaled sidecar."""

    completed_epochs: int
    step: int
    total_steps: int
    warmup: int


@dataclass(frozen=True)
class ScaledCheckpointDataOrder:
    """Exact producer-held data-order replay state for one scaled sidecar."""

    order: tuple[int, ...]
    row_order: tuple[int, ...] | None
    batch_rng_state: tuple[Any, ...]


@dataclass(frozen=True)
class ScaledHardBucketEarlyStopState:
    """Exact producer-held hard-bucket early-stop state."""

    best: float
    epochs_without_improvement: int
    patience: int
    min_delta: float


@dataclass(frozen=True)
class ScaledCheckpointEarlyStop:
    """Exact producer-held scaled checkpoint early-stop posture."""

    hard_bucket_state: ScaledHardBucketEarlyStopState | None


@dataclass(frozen=True)
class ScaledCheckpointTorchRngState:
    """Immutable producer-held CPU Torch RNG state bytes."""

    state_bytes: bytes


def require_checkpoint_stage(
    run_config: Mapping[str, Any] | None,
    expected_stage: str,
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Require one exact producer stage before a checkpoint can be consumed."""
    if not isinstance(expected_stage, str) or not expected_stage:
        raise ValueError("expected checkpoint stage must be a non-empty string")
    recorded_stage = (
        run_config.get("stage") if isinstance(run_config, Mapping) else None
    )
    if recorded_stage != expected_stage:
        raise CheckpointMetadataError(
            f"{os.fspath(checkpoint_path)}: consumer requires checkpoint stage "
            f"{expected_stage!r}; metadata records {recorded_stage!r}"
        )


def require_checkpoint_parent_lineage(
    run_config: Mapping[str, Any] | None,
    *,
    checkpoint_path: str | os.PathLike[str],
) -> CheckpointParentLineage:
    """Require well-formed direct-parent fields before continuation use."""
    source = f"{training_state_path(checkpoint_path)} run_config"
    if not isinstance(run_config, Mapping):
        raise CheckpointMetadataError(
            f"{source} must record exact direct-parent lineage")

    parent_path = run_config.get("base_checkpoint")
    if (
        not isinstance(parent_path, str)
        or not parent_path
        or "\x00" in parent_path
        or not os.path.isabs(parent_path)
    ):
        raise CheckpointMetadataError(
            f"{source}.base_checkpoint must be a non-empty absolute path, "
            f"got {parent_path!r}")

    def _digest(field: str) -> str:
        value = run_config.get(field)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise CheckpointMetadataError(
                f"{source}.{field} must be a lowercase SHA-256 digest, "
                f"got {value!r}")
        return value

    return CheckpointParentLineage(
        checkpoint_path=parent_path,
        checkpoint_sha256=_digest("base_checkpoint_sha256"),
        sidecar_sha256=_digest("base_checkpoint_training_state_sha256"),
    )


def validate_expected_checkpoint_parent_lineage(
    expected_parent_lineage: object,
) -> CheckpointParentLineage:
    """Validate one producer-held direct-parent identity before serialization."""
    if not isinstance(expected_parent_lineage, CheckpointParentLineage):
        raise TypeError(
            "expected_parent_lineage must be a CheckpointParentLineage, got "
            f"{type(expected_parent_lineage).__name__}"
        )
    parent_path = expected_parent_lineage.checkpoint_path
    if (
        not isinstance(parent_path, str)
        or not parent_path
        or "\x00" in parent_path
        or not os.path.isabs(parent_path)
    ):
        raise ValueError(
            "expected_parent_lineage.checkpoint_path must be a non-empty "
            f"absolute path, got {parent_path!r}"
        )
    for field in ("checkpoint_sha256", "sidecar_sha256"):
        value = getattr(expected_parent_lineage, field)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(
                f"expected_parent_lineage.{field} must be a lowercase "
                f"SHA-256 digest, got {value!r}"
            )
    return expected_parent_lineage


def _reasoning_tokenizer_type():
    """Resolve the tokenizer in package and script-local import modes."""
    if __package__:
        from .tokenizer import ReasoningTokenizer
    else:
        from tokenizer import ReasoningTokenizer
    return ReasoningTokenizer


def _tiny_language_model_type():
    """Resolve the canonical model without creating a module import cycle."""
    if __package__:
        from .main import TinyLanguageModel
    else:
        from main import TinyLanguageModel
    return TinyLanguageModel


ARCHITECTURE_FIELDS = (
    "d_model",
    "num_heads",
    "n_layers",
    "n_kv_heads",
    "seq_len",
    "rope_theta",
    "d_ff",
    "use_mla",
    "use_moe",
    "num_experts",
    "moe_top_k",
    "moe_aux_coef",
)

SEQUENTIAL_CHECKPOINT_STAGES = (
    "milestone1",
    "grpo",
    "english_continuation",
    "evolved_continuation",
)
METADATA_ONLY_SIDECAR_SCHEMA = "metadata-only-sidecar-v1"
SCALED_TRAINING_STATE_SCHEMA = "scaled-training-state-v2"
CHECKPOINT_SIDECAR_SCHEMAS = (
    METADATA_ONLY_SIDECAR_SCHEMA,
    SCALED_TRAINING_STATE_SCHEMA,
)
_METADATA_ONLY_SIDECAR_KEYS = {
    "metadata_only",
    "checkpoint_sha256",
    "run_config",
}
_SCALED_TRAINING_STATE_KEYS = {
    "training_state_format",
    "checkpoint_sha256",
    "optimizer_state_dict",
    "completed_epochs",
    "step",
    "total_steps",
    "warmup",
    "run_config",
    "order",
    "row_order",
    "hard_bucket_early_stop_state",
    "batch_rng_state",
    "python_random_state",
    "numpy_random_state",
    "torch_rng_state",
    "cuda_rng_state_all",
}
CONTINUATION_CHECKPOINT_STAGES = SEQUENTIAL_CHECKPOINT_STAGES[1:]
CONTINUATION_OBSERVATION_FIELDS = {
    "grpo": ("grpo_stage_observation", "grpo_stage_observation_sha256"),
    "english_continuation": (
        "english_continuation_observation",
        "english_continuation_observation_sha256",
    ),
    "evolved_continuation": (
        "evolved_continuation_observation",
        "evolved_continuation_observation_sha256",
    ),
}
SEQUENTIAL_CHECKPOINT_OBSERVATION_FIELDS = {
    "milestone1": (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
    ),
    **CONTINUATION_OBSERVATION_FIELDS,
}
MODEL_STATE_CLASS = "gem_pipeline.main.TinyLanguageModel"
MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS = 1024 * 1024


def validate_expected_checkpoint_sidecar_schema(
    expected_sidecar_schema: object,
) -> str:
    """Validate one producer-selected staged sidecar payload schema."""
    if not isinstance(expected_sidecar_schema, str):
        raise TypeError(
            "expected_sidecar_schema must be a string, got "
            f"{type(expected_sidecar_schema).__name__}"
        )
    if expected_sidecar_schema not in CHECKPOINT_SIDECAR_SCHEMAS:
        raise ValueError(
            "expected_sidecar_schema must be one of "
            f"{CHECKPOINT_SIDECAR_SCHEMAS!r}, got "
            f"{expected_sidecar_schema!r}"
        )
    return expected_sidecar_schema


def validate_expected_scaled_checkpoint_counters(
    expected_scaled_counters: object,
) -> ScaledCheckpointCounters:
    """Validate one immutable scaled-sidecar counter expectation."""
    if not isinstance(expected_scaled_counters, ScaledCheckpointCounters):
        raise TypeError(
            "expected_scaled_counters must be a ScaledCheckpointCounters, "
            f"got {type(expected_scaled_counters).__name__}"
        )
    for field_name, minimum in (
        ("completed_epochs", 1),
        ("step", 1),
        ("total_steps", 1),
        ("warmup", 0),
    ):
        value = getattr(expected_scaled_counters, field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise ValueError(
                f"expected_scaled_counters.{field_name} must be a "
                f"non-boolean integer >= {minimum}, got {value!r}"
            )
    if (
        expected_scaled_counters.completed_epochs
        > expected_scaled_counters.step
    ):
        raise ValueError(
            "expected_scaled_counters must satisfy completed_epochs <= step"
        )
    if expected_scaled_counters.step > expected_scaled_counters.total_steps:
        raise ValueError(
            "expected_scaled_counters must satisfy step <= total_steps"
        )
    if (
        expected_scaled_counters.warmup
        > expected_scaled_counters.total_steps
    ):
        raise ValueError(
            "expected_scaled_counters must satisfy warmup <= total_steps"
        )
    return expected_scaled_counters


def _validate_expected_permutation(
    value: object,
    *,
    field_name: str,
) -> tuple[int, ...]:
    if not isinstance(value, tuple):
        raise ValueError(
            f"expected_scaled_data_order.{field_name} must be a tuple")
    if not value:
        raise ValueError(
            f"expected_scaled_data_order.{field_name} must be nonempty")
    if any(isinstance(item, bool) or not isinstance(item, int)
           for item in value):
        raise ValueError(
            f"expected_scaled_data_order.{field_name} must contain only "
            "non-boolean integers"
        )
    if sorted(value) != list(range(len(value))):
        raise ValueError(
            f"expected_scaled_data_order.{field_name} must be a complete "
            "zero-based permutation"
        )
    return value


def _validate_immutable_random_state_component(
    value: object,
    *,
    path: str,
) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        raise ValueError(f"{path} must not contain booleans")
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite floats")
        return
    if isinstance(value, tuple):
        for index, item in enumerate(value):
            _validate_immutable_random_state_component(
                item, path=f"{path}[{index}]")
        return
    raise ValueError(
        f"{path} must contain only recursively immutable random-state values"
    )


def validate_expected_scaled_checkpoint_data_order(
    expected_scaled_data_order: object,
) -> ScaledCheckpointDataOrder:
    """Validate immutable scaled-sidecar data-order producer intent."""
    if not isinstance(expected_scaled_data_order, ScaledCheckpointDataOrder):
        raise TypeError(
            "expected_scaled_data_order must be a "
            "ScaledCheckpointDataOrder, got "
            f"{type(expected_scaled_data_order).__name__}"
        )
    _validate_expected_permutation(
        expected_scaled_data_order.order,
        field_name="order",
    )
    if expected_scaled_data_order.row_order is not None:
        _validate_expected_permutation(
            expected_scaled_data_order.row_order,
            field_name="row_order",
        )
    validate_checkpoint_python_rng_state(
        expected_scaled_data_order.batch_rng_state,
        label="expected_scaled_data_order.batch_rng_state")
    return expected_scaled_data_order


def validate_checkpoint_python_rng_state(
    state: object, *, label: str = "checkpoint Python RNG state",
) -> tuple[Any, ...]:
    """Validate immutable state using an isolated current-runtime generator."""
    if not isinstance(state, tuple):
        raise ValueError(f"{label} must be a tuple")
    _validate_immutable_random_state_component(
        state,
        path=label,
    )
    try:
        replay_rng = random.Random()
        replay_rng.setstate(state)
    except (IndexError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} must be a valid "
            "current-runtime random state"
        ) from exc
    if replay_rng.getstate() != state:
        raise ValueError(
            f"{label} must be an exact "
            "current-runtime random state"
        )
    return state


def validate_expected_scaled_checkpoint_early_stop(
    expected_scaled_early_stop: object,
) -> ScaledCheckpointEarlyStop:
    """Validate immutable scaled-sidecar early-stop producer intent."""
    if not isinstance(expected_scaled_early_stop, ScaledCheckpointEarlyStop):
        raise TypeError(
            "expected_scaled_early_stop must be a "
            "ScaledCheckpointEarlyStop, got "
            f"{type(expected_scaled_early_stop).__name__}"
        )
    state = expected_scaled_early_stop.hard_bucket_state
    if state is None:
        return expected_scaled_early_stop
    if not isinstance(state, ScaledHardBucketEarlyStopState):
        raise TypeError(
            "expected_scaled_early_stop.hard_bucket_state must be a "
            "ScaledHardBucketEarlyStopState or None"
        )
    if type(state.best) is not float or not math.isfinite(state.best):
        raise ValueError(
            "expected_scaled_early_stop.hard_bucket_state.best must be a "
            "finite float"
        )
    if (
        isinstance(state.epochs_without_improvement, bool)
        or not isinstance(state.epochs_without_improvement, int)
        or state.epochs_without_improvement < 0
    ):
        raise ValueError(
            "expected_scaled_early_stop.hard_bucket_state."
            "epochs_without_improvement must be a non-boolean integer >= 0"
        )
    if (
        isinstance(state.patience, bool)
        or not isinstance(state.patience, int)
        or state.patience < 1
    ):
        raise ValueError(
            "expected_scaled_early_stop.hard_bucket_state.patience must be "
            "a non-boolean integer >= 1"
        )
    if (
        type(state.min_delta) is not float
        or not math.isfinite(state.min_delta)
    ):
        raise ValueError(
            "expected_scaled_early_stop.hard_bucket_state.min_delta must be "
            "a finite float"
        )
    return expected_scaled_early_stop


_MAX_SCALED_TORCH_RNG_STATE_BYTES = 1024 * 1024


def validate_expected_scaled_checkpoint_torch_rng_state(
    expected_scaled_torch_rng_state: object,
) -> ScaledCheckpointTorchRngState:
    """Validate immutable scaled-sidecar CPU Torch RNG producer intent."""
    if not isinstance(
        expected_scaled_torch_rng_state,
        ScaledCheckpointTorchRngState,
    ):
        raise TypeError(
            "expected_scaled_torch_rng_state must be a "
            "ScaledCheckpointTorchRngState, got "
            f"{type(expected_scaled_torch_rng_state).__name__}"
        )
    state_bytes = expected_scaled_torch_rng_state.state_bytes
    if type(state_bytes) is not bytes:
        raise ValueError(
            "expected_scaled_torch_rng_state.state_bytes must be bytes")
    if not state_bytes:
        raise ValueError(
            "expected_scaled_torch_rng_state.state_bytes must be nonempty")
    if len(state_bytes) > _MAX_SCALED_TORCH_RNG_STATE_BYTES:
        raise ValueError(
            "expected_scaled_torch_rng_state.state_bytes must be bounded to "
            f"{_MAX_SCALED_TORCH_RNG_STATE_BYTES} bytes")
    state = torch.tensor(list(state_bytes), dtype=torch.uint8)
    probe = torch.Generator(device="cpu")
    try:
        probe.set_state(state)
    except RuntimeError as exc:
        raise ValueError(
            "expected_scaled_torch_rng_state.state_bytes must restore in the "
            "current CPU Torch runtime"
        ) from exc
    if bytes(probe.get_state().tolist()) != state_bytes:
        raise ValueError(
            "expected_scaled_torch_rng_state.state_bytes must round-trip "
            "exactly in the current CPU Torch runtime")
    return expected_scaled_torch_rng_state


def validate_checkpoint_sidecar_payload_schema(
    payload: object,
    *,
    expected_schema: object,
) -> str:
    """Require the exact top-level keys and selector for one sidecar schema."""
    schema = validate_expected_checkpoint_sidecar_schema(expected_schema)
    if not isinstance(payload, Mapping):
        raise CheckpointMetadataError("sidecar payload must be a mapping")
    if schema == METADATA_ONLY_SIDECAR_SCHEMA:
        expected_keys = _METADATA_ONLY_SIDECAR_KEYS
        label = "metadata-only sidecar payload"
    else:
        expected_keys = _SCALED_TRAINING_STATE_KEYS
        label = "scaled sidecar payload"
    actual_keys = set(payload)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys, key=repr)
        raise CheckpointMetadataError(
            f"{label} keys mismatch: missing={missing!r}, extra={extra!r}"
        )
    if schema == METADATA_ONLY_SIDECAR_SCHEMA:
        if payload["metadata_only"] is not True:
            raise CheckpointMetadataError(
                "metadata_only must be the boolean true value"
            )
    else:
        training_state_format = payload["training_state_format"]
        if (
            isinstance(training_state_format, bool)
            or not isinstance(training_state_format, int)
            or training_state_format != 2
        ):
            raise CheckpointMetadataError(
                "training_state_format must be the non-boolean integer 2"
            )
    return schema


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def validate_expected_checkpoint_run_config(
    expected_run_config: object,
    *,
    expected_stage: str | None,
) -> dict[str, Any]:
    """Detach one producer-held current-observation-free run config."""
    if not isinstance(expected_run_config, Mapping):
        raise TypeError(
            "expected_run_config must be a mapping, got "
            f"{type(expected_run_config).__name__}"
        )
    if expected_stage not in SEQUENTIAL_CHECKPOINT_STAGES:
        raise ValueError(
            "expected_run_config requires expected_stage to be one of "
            f"{SEQUENTIAL_CHECKPOINT_STAGES!r}, got {expected_stage!r}"
        )
    if expected_run_config.get("stage") != expected_stage:
        raise ValueError(
            "expected_run_config.stage must equal expected_stage "
            f"{expected_stage!r}"
        )
    observation_fields = SEQUENTIAL_CHECKPOINT_OBSERVATION_FIELDS[
        expected_stage
    ]
    present_observation_fields = [
        field for field in observation_fields if field in expected_run_config
    ]
    if present_observation_fields:
        raise ValueError(
            "expected_run_config must omit current-stage observation fields, "
            f"got {present_observation_fields}"
        )
    try:
        _canonical_json_bytes(expected_run_config)
        detached = deepcopy(dict(expected_run_config))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "expected_run_config must be finite canonical JSON"
        ) from exc
    return cast(dict[str, Any], detached)


def validate_expected_continuation_observation(
    expected_continuation_observation: object,
    *,
    expected_stage: str | None,
) -> dict[str, Any]:
    """Detach one checkpoint-independent producer observation before save."""
    if not isinstance(expected_continuation_observation, Mapping):
        raise TypeError(
            "expected_continuation_observation must be a mapping, got "
            f"{type(expected_continuation_observation).__name__}"
        )
    if expected_stage not in CONTINUATION_CHECKPOINT_STAGES:
        raise ValueError(
            "expected_continuation_observation requires expected_stage to be "
            f"one of {CONTINUATION_CHECKPOINT_STAGES!r}, got "
            f"{expected_stage!r}"
        )
    if expected_continuation_observation.get("stage") != expected_stage:
        raise ValueError(
            "expected_continuation_observation.stage must equal "
            f"expected_stage {expected_stage!r}"
        )
    final_fields = {
        field
        for field in ("checkpoint_sha256", "observation_sha256")
        if field in expected_continuation_observation
    }
    if final_fields:
        raise ValueError(
            "expected_continuation_observation must omit checkpoint-dependent "
            f"fields, got {sorted(final_fields)}"
        )
    try:
        json.dumps(
            expected_continuation_observation,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        detached = deepcopy(dict(expected_continuation_observation))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "expected_continuation_observation must be finite canonical JSON"
        ) from exc
    return cast(dict[str, Any], detached)


def validate_expected_milestone1_observation(
    expected_milestone1_observation: object,
    *,
    expected_stage: str | None,
) -> dict[str, Any]:
    """Detach one checkpoint-independent milestone observation before save."""
    if not isinstance(expected_milestone1_observation, Mapping):
        raise TypeError(
            "expected_milestone1_observation must be a mapping, got "
            f"{type(expected_milestone1_observation).__name__}"
        )
    if expected_stage != "milestone1":
        raise ValueError(
            "expected_milestone1_observation requires expected_stage to be "
            f"'milestone1', got {expected_stage!r}"
        )
    if expected_milestone1_observation.get("stage") != expected_stage:
        raise ValueError(
            "expected_milestone1_observation.stage must equal expected_stage "
            f"{expected_stage!r}"
        )
    final_fields = {
        field
        for field in ("checkpoint_sha256", "observation_sha256")
        if field in expected_milestone1_observation
    }
    if final_fields:
        raise ValueError(
            "expected_milestone1_observation must omit checkpoint-dependent "
            f"fields, got {sorted(final_fields)}"
        )
    try:
        json.dumps(
            expected_milestone1_observation,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        detached = deepcopy(dict(expected_milestone1_observation))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "expected_milestone1_observation must be finite canonical JSON"
        ) from exc
    return cast(dict[str, Any], detached)


MODEL_CONFIG_VERSION_FIELD = "model_config_version"
MODEL_CONFIG_VERSION = 1

_FIELD_FLAGS = {
    "d_model": "--d-model",
    "num_heads": "--num-heads",
    "n_layers": "--n-layers",
    "n_kv_heads": "--n-kv-heads",
    "seq_len": "--seq-len",
    "rope_theta": "--rope-theta",
    "d_ff": "--d-ff",
    "use_mla": "--use-mla/--no-use-mla",
    "use_moe": "--use-moe/--no-use-moe",
    "num_experts": "--num-experts",
    "moe_top_k": "--moe-top-k",
    "moe_aux_coef": "--moe-aux-coef",
}


@dataclass(frozen=True)
class CheckpointBundleSnapshot:
    """Anonymous checkpoint plus detached metadata for one consumer call."""

    checkpoint_path: str
    sidecar_path: str | None
    tokenizer_path: str | None
    _checkpoint_fd: int = field(repr=False)
    _checkpoint_identity: tuple[int, ...] = field(repr=False)
    _sidecar_fd: int | None = field(repr=False)
    _sidecar_identity: tuple[int, ...] | None = field(repr=False)
    _tokenizer_fd: int | None = field(repr=False)
    _tokenizer_identity: tuple[int, ...] | None = field(repr=False)
    _absent_sidecar_path: str | None = field(default=None, repr=False)
    _tokenizer_bytes: bytes | None = field(default=None, repr=False)
    _paths_are_bound: bool = field(default=True, repr=False)
    checkpoint_sha256: str | None = None
    sidecar_sha256: str | None = None
    tokenizer_sha256: str | None = None
    sidecar_payload: Mapping[str, Any] | None = field(default=None, repr=False)
    run_config: Mapping[str, Any] | None = field(default=None, repr=False)

    @staticmethod
    def _assert_file_unchanged(
        path: str,
        file_descriptor: int,
        identity: tuple[int, ...],
        label: str,
    ) -> None:
        try:
            descriptor_stat = os.fstat(file_descriptor)
            path_stat = os.lstat(path)
        except OSError as exc:
            raise CheckpointMetadataError(
                f"private {label} snapshot changed before use: {exc}") from exc
        if (identity != _file_identity(descriptor_stat)
                or identity != _file_identity(path_stat)):
            raise CheckpointMetadataError(
                f"private {label} snapshot changed before or during use: {path}")

    def assert_unchanged(self) -> None:
        """Fail if any private snapshot path or held inode has changed."""
        if self._paths_are_bound:
            self._assert_file_unchanged(
                self.checkpoint_path,
                self._checkpoint_fd,
                self._checkpoint_identity,
                "checkpoint",
            )
        elif self._checkpoint_identity != _file_identity(
                os.fstat(self._checkpoint_fd)):
            raise CheckpointMetadataError(
                "anonymous checkpoint snapshot changed before or during use")
        if self.sidecar_path is not None:
            if self._sidecar_fd is None or self._sidecar_identity is None:
                raise CheckpointMetadataError(
                    "private checkpoint sidecar snapshot lost its held identity")
            self._assert_file_unchanged(
                self.sidecar_path,
                self._sidecar_fd,
                self._sidecar_identity,
                "checkpoint sidecar",
            )
        elif (self._absent_sidecar_path is not None
              and os.path.lexists(self._absent_sidecar_path)):
            raise CheckpointMetadataError(
                "private checkpoint sidecar snapshot changed from absent to "
                f"present: {self._absent_sidecar_path}")
        if self.tokenizer_path is not None:
            if self._tokenizer_fd is None or self._tokenizer_identity is None:
                raise CheckpointMetadataError(
                    "private tokenizer snapshot lost its held identity")
            self._assert_file_unchanged(
                self.tokenizer_path,
                self._tokenizer_fd,
                self._tokenizer_identity,
                "tokenizer",
            )

    def read_tokenizer_bytes(self) -> bytes:
        """Return detached immutable tokenizer bytes without reopening a path."""
        self.assert_unchanged()
        if self._tokenizer_bytes is not None:
            return bytes(self._tokenizer_bytes)
        if self._tokenizer_fd is None or self._tokenizer_identity is None:
            raise CheckpointMetadataError(
                "checkpoint bundle has no tokenizer snapshot")
        size = int(self._tokenizer_identity[3])
        chunks: list[bytes] = []
        offset = 0
        while offset < size:
            chunk = os.pread(
                self._tokenizer_fd, min(1024 * 1024, size - offset), offset)
            if not chunk:
                raise CheckpointMetadataError(
                    "private tokenizer snapshot ended before its held size")
            chunks.append(chunk)
            offset += len(chunk)
        self.assert_unchanged()
        return b"".join(chunks)

    @contextmanager
    def open_checkpoint(self) -> Iterator[BinaryIO]:
        """Open the held checkpoint inode and verify it around consumption."""
        self.assert_unchanged()
        os.lseek(self._checkpoint_fd, 0, os.SEEK_SET)
        duplicate_fd = os.dup(self._checkpoint_fd)
        handle = os.fdopen(duplicate_fd, "rb")
        try:
            yield handle
        finally:
            handle.close()
            self.assert_unchanged()


@dataclass(frozen=True)
class CheckpointConsumerBundle:
    """One exact checkpoint/tokenizer/metadata load for a direct consumer."""

    snapshot: CheckpointBundleSnapshot
    state: Mapping[str, Any]
    architecture: Mapping[str, Any]


@dataclass(frozen=True)
class TokenizerSnapshot:
    """Detached immutable tokenizer-only bootstrap snapshot."""

    source_path: str
    sha256: str
    _bytes: bytes = field(repr=False)

    def read_bytes(self) -> bytes:
        return bytes(self._bytes)


@dataclass(frozen=True)
class RegularFileSnapshot:
    """One held direct-regular input with a digest bound to its descriptor."""

    source_path: str
    label: str
    sha256: str
    _file_descriptor: int = field(repr=False)
    _identity: tuple[int, ...] = field(repr=False)

    def _held_source(self) -> "_HeldRegularSource":
        return _HeldRegularSource(
            path=self.source_path,
            label=self.label,
            file_descriptor=self._file_descriptor,
            identity=self._identity,
        )

    def assert_unchanged(self) -> None:
        """Fail if the held inode or its source path changed after capture."""
        _assert_held_source_unchanged(self._held_source())

    @contextmanager
    def open_binary(self) -> Iterator[BinaryIO]:
        """Yield a caller-scoped binary view of the held inode from offset zero."""
        self.assert_unchanged()
        os.lseek(self._file_descriptor, 0, os.SEEK_SET)
        handle = os.fdopen(os.dup(self._file_descriptor), "rb")
        try:
            yield handle
        finally:
            handle.close()
            self.assert_unchanged()

    @contextmanager
    def open_text(self, *, encoding: str = "utf-8") -> Iterator[TextIO]:
        """Yield a caller-scoped text view without reopening the mutable path."""
        self.assert_unchanged()
        os.lseek(self._file_descriptor, 0, os.SEEK_SET)
        handle = os.fdopen(
            os.dup(self._file_descriptor), "r", encoding=encoding)
        try:
            yield handle
        finally:
            handle.close()
            self.assert_unchanged()


def training_state_path(checkpoint_path: str | os.PathLike[str]) -> str:
    root, ext = os.path.splitext(str(checkpoint_path))
    return f"{root}.train_state{ext or '.pt'}"


def _require_checkpoint_sidecar_run_config(
    payload: Mapping[str, Any],
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Return the common object-valued run-config sidecar envelope."""
    run_config = payload.get("run_config")
    if not isinstance(run_config, dict):
        raise CheckpointMetadataError(
            f"{training_state_path(checkpoint_path)} is missing an "
            "object-valued run_config")
    return dict(run_config)


def _require_current_checkpoint_sidecar_run_config(
    payload: Mapping[str, Any],
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Require the current architecture schema for canonical publication."""
    run_config = _require_checkpoint_sidecar_run_config(
        payload, checkpoint_path)
    source = training_state_path(checkpoint_path)
    schema_version = _validate_model_config_schema(run_config, source)
    if schema_version is None:
        raise CheckpointMetadataError(
            f"{source} must declare {MODEL_CONFIG_VERSION_FIELD}="
            f"{MODEL_CONFIG_VERSION} before canonical pair publication")
    return run_config


def require_canonical_checkpoint_pair_namespace(
    checkpoint_path: str | os.PathLike[str],
) -> str:
    """Validate a new canonical pair output without touching the filesystem.

    Canonical publication reserves the names produced for training-state
    sidecars and persistent writer locks. Requiring an explicit suffix also
    makes :func:`training_state_path` injective over admitted checkpoint names.
    Historical consumers intentionally do not call this validator.
    """
    checkpoint_path = os.fspath(checkpoint_path)
    if not isinstance(checkpoint_path, str):
        raise TypeError("checkpoint_path must resolve to text")
    basename = os.path.basename(checkpoint_path)
    if not basename or basename in (".", ".."):
        raise CheckpointMetadataError(
            f"canonical checkpoint output must name a file: "
            f"{checkpoint_path!r}")

    stem, suffix = os.path.splitext(basename)
    if suffix in ("", "."):
        raise CheckpointMetadataError(
            "canonical checkpoint output requires an explicit nonempty file "
            f"suffix: {checkpoint_path!r}")
    if stem.casefold().endswith(".train_state"):
        raise CheckpointMetadataError(
            "canonical checkpoint output uses the reserved training-state "
            f"namespace: {checkpoint_path!r}")
    if (basename.startswith(".")
            and basename.casefold().endswith(".writer.lock")):
        raise CheckpointMetadataError(
            "canonical checkpoint output uses the reserved writer-lock "
            f"namespace: {checkpoint_path!r}")
    return checkpoint_path


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(file_stat: os.stat_result) -> tuple[int, ...]:
    """Fields that expose replacement or in-place mutation during a copy."""
    return (
        int(file_stat.st_dev),
        int(file_stat.st_ino),
        int(file_stat.st_mode),
        int(file_stat.st_size),
        int(file_stat.st_mtime_ns),
        int(file_stat.st_ctime_ns),
        int(file_stat.st_nlink),
    )


@dataclass(frozen=True)
class _HeldRegularSource:
    path: str
    label: str
    file_descriptor: int = field(repr=False)
    identity: tuple[int, ...] = field(repr=False)


def _open_held_regular_source(
    source: str | os.PathLike[str],
    label: str,
    *,
    require_single_link: bool = False,
) -> _HeldRegularSource:
    path = os.fspath(source)
    try:
        path_before = os.lstat(path)
    except OSError as exc:
        raise CheckpointMetadataError(
            f"{label} could not be inspected at {path}: {exc}") from exc
    if not stat.S_ISREG(path_before.st_mode):
        raise CheckpointMetadataError(
            f"{label} must be a regular non-symlink file: {path}")
    if require_single_link and path_before.st_nlink != 1:
        raise CheckpointMetadataError(
            f"{label} must be a single-link regular non-symlink file: "
            f"{path} has link count {path_before.st_nlink}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        file_descriptor = os.open(path, flags)
    except OSError as exc:
        raise CheckpointMetadataError(
            f"{label} could not be opened as a stable regular file at "
            f"{path}: {exc}") from exc
    try:
        descriptor_stat = os.fstat(file_descriptor)
        identity = _file_identity(descriptor_stat)
        if (not stat.S_ISREG(descriptor_stat.st_mode)
                or (require_single_link and descriptor_stat.st_nlink != 1)
                or identity != _file_identity(path_before)):
            raise CheckpointMetadataError(
                f"{label} changed before its stable descriptor opened: {path}")
        return _HeldRegularSource(
            path=path,
            label=label,
            file_descriptor=file_descriptor,
            identity=identity,
        )
    except BaseException:
        os.close(file_descriptor)
        raise


def _assert_held_source_unchanged(source: _HeldRegularSource) -> None:
    try:
        descriptor_stat = os.fstat(source.file_descriptor)
        path_stat = os.lstat(source.path)
    except OSError as exc:
        raise CheckpointMetadataError(
            f"{source.label} changed during immutable bundle capture at "
            f"{source.path}: {exc}") from exc
    if (source.identity != _file_identity(descriptor_stat)
            or source.identity != _file_identity(path_stat)):
        raise CheckpointMetadataError(
            f"{source.label} changed during immutable bundle capture: "
            f"{source.path}")


@contextmanager
def _hold_live_checkpoint_inputs(
    checkpoint_path: str | os.PathLike[str],
    tokenizer_path: str | os.PathLike[str] | None,
) -> Iterator[
    tuple[_HeldRegularSource, _HeldRegularSource | None,
          _HeldRegularSource | None]
]:
    """Hold one coherent live checkpoint/sidecar/tokenizer capture window."""
    held: list[_HeldRegularSource] = []
    checkpoint = _open_held_regular_source(
        checkpoint_path, "checkpoint", require_single_link=True)
    held.append(checkpoint)
    live_sidecar = training_state_path(checkpoint_path)
    sidecar: _HeldRegularSource | None = None
    sidecar_absent = False
    try:
        try:
            os.lstat(live_sidecar)
        except FileNotFoundError:
            sidecar_absent = True
        except OSError as exc:
            raise CheckpointMetadataError(
                f"checkpoint sidecar could not be inspected at "
                f"{live_sidecar}: {exc}") from exc
        else:
            sidecar = _open_held_regular_source(
                live_sidecar,
                "checkpoint sidecar",
                require_single_link=True,
            )
            held.append(sidecar)
        tokenizer = None
        if tokenizer_path is not None:
            tokenizer = _open_held_regular_source(
                tokenizer_path, "tokenizer", require_single_link=True)
            held.append(tokenizer)
        for source in held:
            _assert_held_source_unchanged(source)
        if sidecar_absent and os.path.lexists(live_sidecar):
            raise CheckpointMetadataError(
                "checkpoint sidecar changed from absent to present during "
                f"immutable bundle capture: {live_sidecar}")
        yield checkpoint, sidecar, tokenizer
        for source in held:
            _assert_held_source_unchanged(source)
        if sidecar_absent and os.path.lexists(live_sidecar):
            raise CheckpointMetadataError(
                "checkpoint sidecar changed from absent to present during "
                f"immutable bundle capture: {live_sidecar}")
    finally:
        for source in reversed(held):
            os.close(source.file_descriptor)


def _copy_held_source_to_file(
    source: _HeldRegularSource,
    destination: BinaryIO,
) -> tuple[tuple[int, ...], str]:
    """Copy and hash one held source into an anonymous regular file."""
    _assert_held_source_unchanged(source)
    os.lseek(source.file_descriptor, 0, os.SEEK_SET)
    destination.seek(0)
    digest = hashlib.sha256()
    copied = 0
    while True:
        chunk = os.read(source.file_descriptor, 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
        destination.write(chunk)
        copied += len(chunk)
    destination.flush()
    os.fsync(destination.fileno())
    _assert_held_source_unchanged(source)
    if copied != int(source.identity[3]):
        raise CheckpointMetadataError(
            f"{source.label} changed while its anonymous snapshot was copied: "
            f"{source.path}")
    identity = _file_identity(os.fstat(destination.fileno()))
    if int(identity[3]) != copied:
        raise CheckpointMetadataError(
            f"anonymous {source.label} snapshot has wrong size")
    return identity, digest.hexdigest()


def _read_held_source_bytes(
    source: _HeldRegularSource,
) -> tuple[bytes, str]:
    """Read and hash one small held source into detached immutable bytes."""
    _assert_held_source_unchanged(source)
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    offset = 0
    size = int(source.identity[3])
    while offset < size:
        chunk = os.pread(
            source.file_descriptor, min(1024 * 1024, size - offset), offset)
        if not chunk:
            raise CheckpointMetadataError(
                f"{source.label} ended before its held size: {source.path}")
        chunks.append(chunk)
        digest.update(chunk)
        offset += len(chunk)
    _assert_held_source_unchanged(source)
    return b"".join(chunks), digest.hexdigest()


def _sha256_held_source(source: _HeldRegularSource) -> str:
    """Hash a held file in bounded memory without disturbing its read offset."""
    _assert_held_source_unchanged(source)
    digest = hashlib.sha256()
    offset = 0
    size = int(source.identity[3])
    while offset < size:
        chunk = os.pread(
            source.file_descriptor, min(1024 * 1024, size - offset), offset)
        if not chunk:
            raise CheckpointMetadataError(
                f"{source.label} ended before its held size: {source.path}")
        digest.update(chunk)
        offset += len(chunk)
    _assert_held_source_unchanged(source)
    return digest.hexdigest()


@contextmanager
def snapshot_regular_file(
    source_path: str | os.PathLike[str],
    *,
    label: str = "input file",
    max_bytes: int | None = None,
    require_single_link: bool = False,
) -> Iterator[RegularFileSnapshot]:
    """Hold, hash, and expose one direct regular file without path reopens."""
    if max_bytes is not None and (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes < 0
    ):
        raise ValueError("max_bytes must be a nonnegative integer or None")
    source = _open_held_regular_source(
        source_path,
        label,
        require_single_link=require_single_link,
    )
    try:
        if max_bytes is not None and int(source.identity[3]) > max_bytes:
            raise CheckpointMetadataError(
                f"{label} exceeds {max_bytes} bytes: {source.path}")
        snapshot = RegularFileSnapshot(
            source_path=source.path,
            label=source.label,
            sha256=_sha256_held_source(source),
            _file_descriptor=source.file_descriptor,
            _identity=source.identity,
        )
        snapshot.assert_unchanged()
        try:
            yield snapshot
        finally:
            snapshot.assert_unchanged()
    finally:
        os.close(source.file_descriptor)


@contextmanager
def snapshot_tokenizer_file(
    tokenizer_path: str | os.PathLike[str],
) -> Iterator[TokenizerSnapshot]:
    """Yield detached tokenizer bytes for checkpoint-free bootstrap."""
    source = _open_held_regular_source(
        tokenizer_path, "tokenizer", require_single_link=True)
    try:
        tokenizer_bytes, tokenizer_sha256 = _read_held_source_bytes(source)
        _assert_held_source_unchanged(source)
    finally:
        os.close(source.file_descriptor)
    yield TokenizerSnapshot(
        source_path=os.fspath(tokenizer_path),
        sha256=tokenizer_sha256,
        _bytes=tokenizer_bytes,
    )


@contextmanager
def snapshot_checkpoint_bundle(
    checkpoint_path: str | os.PathLike[str],
    *,
    tokenizer_path: str | os.PathLike[str] | None = None,
    trust_sidecar: bool = False,
    sidecar_map_location: Any = "cpu",
) -> Iterator[CheckpointBundleSnapshot]:
    """Yield one coherent bundle backed by an anonymous checkpoint file.

    All live descriptors are opened before any copy. Sidecar metadata and
    tokenizer JSON are consumed from held descriptors; no private path exists to
    reopen, rebind, or recursively clean up.
    """
    checkpoint_file = tempfile.TemporaryFile(prefix="cmodels-checkpoint-")
    try:
        with _hold_live_checkpoint_inputs(
            checkpoint_path, tokenizer_path
        ) as (checkpoint_source, sidecar_source, tokenizer_source):
            checkpoint_identity, checkpoint_sha256 = (
                _copy_held_source_to_file(checkpoint_source, checkpoint_file))
            if sidecar_source is None:
                sidecar_payload = None
                sidecar_sha256 = None
            else:
                sidecar_sha256 = _sha256_held_source(sidecar_source)
                raw_sidecar = _load_held_source_sidecar(
                    sidecar_source,
                    trust_legacy_pickle=trust_sidecar,
                    map_location=sidecar_map_location,
                )
                try:
                    validate_checkpoint_binding(
                        checkpoint_source.path,
                        raw_sidecar,
                        actual_checkpoint_sha256=checkpoint_sha256,
                    )
                except UnboundCheckpointMetadataError:
                    sidecar_payload = None
                else:
                    sidecar_payload = raw_sidecar
            if tokenizer_source is None:
                tokenizer_bytes = None
                tokenizer_sha256 = None
            else:
                tokenizer_bytes, tokenizer_sha256 = _read_held_source_bytes(
                    tokenizer_source)

        prevalidated_run_config = None
        if sidecar_payload is not None:
            prevalidated_run_config = _require_checkpoint_sidecar_run_config(
                sidecar_payload, checkpoint_path)
        checkpoint_fd = checkpoint_file.fileno()
        snapshot = CheckpointBundleSnapshot(
            checkpoint_path=os.fspath(checkpoint_path),
            sidecar_path=None,
            tokenizer_path=None,
            _checkpoint_fd=checkpoint_fd,
            _checkpoint_identity=checkpoint_identity,
            _sidecar_fd=None,
            _sidecar_identity=None,
            _tokenizer_fd=None,
            _tokenizer_identity=None,
            _tokenizer_bytes=tokenizer_bytes,
            _paths_are_bound=False,
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
            tokenizer_sha256=tokenizer_sha256,
            sidecar_payload=(
                MappingProxyType(dict(sidecar_payload))
                if sidecar_payload is not None else None),
            run_config=(
                MappingProxyType(prevalidated_run_config)
                if prevalidated_run_config is not None else None),
        )
        snapshot.assert_unchanged()
        try:
            yield snapshot
        finally:
            snapshot.assert_unchanged()
    finally:
        checkpoint_file.close()


@contextmanager
def _training_state_safe_globals(
    state_source: str | BinaryIO,
    *,
    label: str | None = None,
) -> Iterator[None]:
    """Allow only the NumPy RNG types in legacy full-resume sidecars."""
    source_label = label or str(state_source)
    inspect_globals = getattr(
        torch.serialization, "get_unsafe_globals_in_checkpoint", None)
    if not callable(inspect_globals):
        yield
        return

    try:
        inspect_checkpoint = cast(
            Callable[[str | BinaryIO], list[str]], inspect_globals)
        if hasattr(state_source, "seek"):
            state_source.seek(0)  # type: ignore[union-attr]
        unsafe_globals = set(inspect_checkpoint(state_source))
    except (OSError, RuntimeError, ValueError) as exc:
        raise CheckpointMetadataError(
            f"Could not inspect checkpoint metadata at {source_label}: {exc}") from exc
    if not unsafe_globals:
        yield
        return

    allowed_names = {
        "numpy.ndarray",
        "numpy.dtype",
        "numpy.core.multiarray._reconstruct",
        "numpy._core.multiarray._reconstruct",
    }
    unexpected = sorted(unsafe_globals - allowed_names)
    if unexpected:
        raise CheckpointMetadataError(
            f"{source_label} requires unsafe pickle globals {unexpected}; refusing "
            "to read checkpoint metadata. Write a weights-only/metadata-only "
            "training-state sidecar instead.")

    try:
        import numpy as np
    except ImportError as exc:
        raise CheckpointMetadataError(
            f"{source_label} contains legacy NumPy RNG metadata, but NumPy is "
            "unavailable; cannot validate the checkpoint architecture safely.") from exc

    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:  # NumPy <2 compatibility
        numpy_core = np.core
    reconstruct = numpy_core.multiarray._reconstruct
    safe_globals: list[Any] = [
        (np.ndarray, "numpy.ndarray"),
        (np.dtype, "numpy.dtype"),
        type(np.dtype(np.uint32)),
    ]
    for name in (
        "numpy.core.multiarray._reconstruct",
        "numpy._core.multiarray._reconstruct",
    ):
        if name in unsafe_globals:
            safe_globals.append((reconstruct, name))
    with torch.serialization.safe_globals(safe_globals):
        yield


def _load_checkpoint_sidecar_unvalidated(
    checkpoint_path: str | os.PathLike[str],
) -> dict[str, Any] | None:
    """Load a sidecar payload without enabling arbitrary pickle globals."""
    state_path = training_state_path(checkpoint_path)
    try:
        os.lstat(state_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CheckpointMetadataError(
            f"checkpoint sidecar could not be inspected at "
            f"{state_path}: {exc}") from exc
    source = _open_held_regular_source(
        state_path,
        "checkpoint sidecar",
        require_single_link=True,
    )
    try:
        return _load_held_source_sidecar(source)
    finally:
        os.close(source.file_descriptor)


def _load_checkpoint_sidecar_handle(
    handle: BinaryIO,
    label: str,
) -> dict[str, Any]:
    """Load metadata from an already-held descriptor without path reopening."""
    try:
        with _training_state_safe_globals(handle, label=label):
            handle.seek(0)
            state = torch.load(handle, map_location="cpu", weights_only=True)
    except CheckpointMetadataError:
        raise
    except (
            EOFError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            TypeError,
            ValueError,
    ) as exc:
        raise CheckpointMetadataError(
            f"Could not safely read checkpoint metadata at {label}: {exc}") from exc
    if not isinstance(state, dict):
        raise CheckpointMetadataError(
            f"{label} must contain an object with run_config")
    return dict(state)


def _load_held_source_sidecar(
    source: _HeldRegularSource,
    *,
    trust_legacy_pickle: bool = False,
    map_location: Any = "cpu",
) -> dict[str, Any]:
    _assert_held_source_unchanged(source)
    os.lseek(source.file_descriptor, 0, os.SEEK_SET)
    with os.fdopen(os.dup(source.file_descriptor), "rb") as handle:
        if trust_legacy_pickle:
            try:
                state = torch.load(
                    handle,
                    map_location=map_location,
                    weights_only=False,
                )
            except (
                    EOFError,
                    OSError,
                    pickle.UnpicklingError,
                    RuntimeError,
                    TypeError,
                    ValueError,
            ) as exc:
                raise CheckpointMetadataError(
                    f"Could not read trusted legacy checkpoint metadata at "
                    f"{source.path}: {exc}") from exc
            if not isinstance(state, dict):
                raise CheckpointMetadataError(
                    f"{source.path} must contain an object with run_config")
            state = dict(state)
        else:
            state = _load_checkpoint_sidecar_handle(handle, source.path)
    _assert_held_source_unchanged(source)
    return state


def validate_checkpoint_binding(
    checkpoint_path: str | os.PathLike[str],
    sidecar_payload: Mapping[str, Any],
    *,
    actual_checkpoint_sha256: str | None = None,
) -> str:
    """Prove a sidecar describes the exact adjacent weight bytes.

    ``actual_checkpoint_sha256`` is only for callers that already computed the
    digest while copying an immutable, descriptor-held snapshot.  Ordinary
    callers omit it and this function hashes the adjacent checkpoint itself.
    """
    state_path = training_state_path(checkpoint_path)
    expected = sidecar_payload.get("checkpoint_sha256")
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)):
        raise UnboundCheckpointMetadataError(
            f"{state_path} is not bound to {checkpoint_path}: missing or invalid "
            "checkpoint_sha256. Supply the complete architecture explicitly for "
            "this legacy checkpoint or regenerate a bound metadata sidecar.")
    if actual_checkpoint_sha256 is None:
        source = _open_held_regular_source(
            checkpoint_path,
            "checkpoint",
            require_single_link=True,
        )
        try:
            actual = _sha256_held_source(source)
        finally:
            os.close(source.file_descriptor)
    else:
        actual = actual_checkpoint_sha256
        if (not isinstance(actual, str)
                or len(actual) != 64
                or any(char not in "0123456789abcdef" for char in actual)):
            raise CheckpointMetadataError(
                "actual_checkpoint_sha256 must be a lowercase SHA-256 digest")
    if actual != expected:
        raise CheckpointMetadataError(
            f"{state_path} checkpoint SHA-256 mismatch: metadata names {expected}, "
            f"but {checkpoint_path} is {actual}; refusing stale or swapped "
            "architecture metadata.")
    return actual


def load_checkpoint_sidecar(
    checkpoint_path: str | os.PathLike[str],
    *,
    allow_unbound_legacy: bool = False,
    actual_checkpoint_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Safely load and exact-byte-validate a checkpoint sidecar payload."""
    state = _load_checkpoint_sidecar_unvalidated(checkpoint_path)
    if state is None:
        return None
    try:
        validate_checkpoint_binding(
            checkpoint_path,
            state,
            actual_checkpoint_sha256=actual_checkpoint_sha256,
        )
    except UnboundCheckpointMetadataError:
        if allow_unbound_legacy:
            return None
        raise
    return state


def load_checkpoint_sidecar_snapshot(
    sidecar_snapshot: RegularFileSnapshot,
    *,
    checkpoint_path: str | os.PathLike[str],
    actual_checkpoint_sha256: str,
) -> dict[str, Any]:
    """Safely load and bind one already-held adjacent sidecar snapshot.

    Pair publishers use this after staging both files privately. The supplied
    checkpoint digest must describe the exact held checkpoint bytes, and the
    sidecar must declare a complete current model-config schema. This helper
    consumes only the held sidecar descriptor and never reopens or rehashes the
    checkpoint path. Ordinary historical consumers do not use this stricter
    publication-only path.
    """
    if not isinstance(sidecar_snapshot, RegularFileSnapshot):
        raise TypeError("sidecar_snapshot must be a RegularFileSnapshot")
    checkpoint_path = os.fspath(checkpoint_path)
    expected_sidecar = training_state_path(checkpoint_path)
    if os.path.abspath(sidecar_snapshot.source_path) != os.path.abspath(
            expected_sidecar):
        raise CheckpointMetadataError(
            "checkpoint sidecar snapshot is not the exact adjacent "
            f"training-state path {expected_sidecar}: got "
            f"{sidecar_snapshot.source_path}")

    sidecar_snapshot.assert_unchanged()
    with sidecar_snapshot.open_binary() as handle:
        state = _load_checkpoint_sidecar_handle(
            handle, sidecar_snapshot.source_path)
    validate_checkpoint_binding(
        checkpoint_path,
        state,
        actual_checkpoint_sha256=actual_checkpoint_sha256,
    )
    _require_current_checkpoint_sidecar_run_config(state, checkpoint_path)
    sidecar_snapshot.assert_unchanged()
    return state


def load_checkpoint_run_config(
    checkpoint_path: str | os.PathLike[str],
    *,
    allow_unbound_legacy: bool = False,
    actual_checkpoint_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Load an exact-byte-bound sidecar run_config safely.

    ``allow_unbound_legacy`` ignores an old unbound sidecar; callers must then
    require all non-inferable architecture values explicitly. Digest mismatches
    are never ignored.
    """
    state = load_checkpoint_sidecar(
        checkpoint_path,
        allow_unbound_legacy=allow_unbound_legacy,
        actual_checkpoint_sha256=actual_checkpoint_sha256,
    )
    if state is None:
        return None
    return _require_checkpoint_sidecar_run_config(state, checkpoint_path)


def validate_checkpoint_tokenizer(
    checkpoint_path: str | os.PathLike[str],
    tokenizer_path: str | os.PathLike[str],
    *,
    run_config: Mapping[str, Any] | None = None,
    actual_tokenizer_sha256: str | None = None,
) -> str:
    """Validate a recorded tokenizer digest and return the current digest.

    Legacy metadata that predates tokenizer fingerprints cannot be verified;
    callers may still upgrade it when the operator supplied the complete legacy
    architecture explicitly. Every newly emitted sidecar records the returned
    digest, making subsequent stages fail closed.
    """
    if run_config is None:
        run_config = load_checkpoint_run_config(
            checkpoint_path, allow_unbound_legacy=True)
    if actual_tokenizer_sha256 is not None and (
        not isinstance(actual_tokenizer_sha256, str)
        or len(actual_tokenizer_sha256) != 64
        or any(
            char not in "0123456789abcdef"
            for char in actual_tokenizer_sha256
        )
    ):
        raise CheckpointMetadataError(
            "actual_tokenizer_sha256 must be a lowercase SHA-256 digest")
    with snapshot_tokenizer_file(tokenizer_path) as snapshot:
        tokenizer_bytes = snapshot.read_bytes()
        actual = (
            snapshot.sha256
            if actual_tokenizer_sha256 is None
            else actual_tokenizer_sha256
        )
    return validate_checkpoint_tokenizer_bytes(
        str(checkpoint_path),
        tokenizer_bytes,
        run_config=run_config,
        actual_tokenizer_sha256=actual,
    )


def _validate_tokenizer_digest(
    run_config: Mapping[str, Any] | None,
    actual: str,
    *,
    checkpoint_label: str,
) -> None:
    """Validate held tokenizer bytes without reopening their source path."""
    if run_config is None or "tokenizer_sha256" not in run_config:
        return
    expected = run_config.get("tokenizer_sha256")
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)):
        raise CheckpointMetadataError(
            f"{training_state_path(checkpoint_label)} has invalid "
            f"run_config.tokenizer_sha256={expected!r}")
    if actual != expected:
        raise CheckpointMetadataError(
            f"tokenizer SHA-256 mismatch for {checkpoint_label}: metadata names "
            f"{expected}, but held tokenizer bytes are {actual}; refusing a same-vocab "
            "token-ID remap.")


def _reject_unbound_native_think_tokenizer(
    run_config: Mapping[str, Any] | None,
    tokenizer: Any,
    *,
    checkpoint_label: str,
) -> None:
    """Prevent a same-shape legacy checkpoint/new-tokenizer ID scramble."""
    if run_config is not None and "tokenizer_sha256" in run_config:
        return
    if bool(getattr(tokenizer, "has_native_think_tokens", False)):
        raise CheckpointMetadataError(
            f"{checkpoint_label} has no bound tokenizer SHA-256 and therefore "
            "predates native <think>/</think> IDs 5/6; refusing a seven-special "
            "tokenizer whose ordinary token IDs are shifted. Use the exact "
            "legacy five-special tokenizer, then migrate through a bound "
            "checkpoint stage.")


def _validate_reasoning_format_contract(
    run_config: Mapping[str, Any] | None,
    tokenizer: Any,
    *,
    checkpoint_label: str,
) -> None:
    """Bind a declared reasoning format to the tokenizer's exact schema."""
    if run_config is None or "reasoning_format" not in run_config:
        return
    declared = validate_checkpoint_reasoning_format(
        run_config,
        checkpoint_path=checkpoint_label,
    )
    if (
        declared == CANONICAL_REASONING_FORMAT
        and not bool(getattr(tokenizer, "has_native_think_tokens", False))
    ):
        raise CheckpointMetadataError(
            f"{checkpoint_label} declares "
            f"reasoning_format={CANONICAL_REASONING_FORMAT!r}, but "
            "its exact tokenizer lacks native <think>/</think> IDs; refusing "
            "a prompt and training-envelope mismatch.")


def validate_checkpoint_reasoning_format(
    run_config: Mapping[str, Any] | None,
    *,
    checkpoint_path: str | os.PathLike[str],
) -> str:
    """Require one explicit supported sequential reasoning-format identity."""
    checkpoint_path = os.fspath(checkpoint_path)
    if (
        not isinstance(run_config, Mapping)
        or "reasoning_format" not in run_config
    ):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: sequential checkpoint must explicitly bind "
            "run_config.reasoning_format")
    declared = run_config["reasoning_format"]
    if not isinstance(declared, str) or declared not in (
        CANONICAL_REASONING_FORMAT,
        LEGACY_REASONING_FORMAT,
    ):
        raise CheckpointMetadataError(
            f"{checkpoint_path} declares unsupported "
            f"reasoning_format={declared!r}")
    return declared


def validate_checkpoint_tokenizer_bytes(
    checkpoint_label: str,
    tokenizer_bytes: bytes,
    *,
    run_config: Mapping[str, Any] | None = None,
    actual_tokenizer_sha256: str | None = None,
) -> str:
    """Validate detached tokenizer bytes and return their exact digest."""
    digest = hashlib.sha256(tokenizer_bytes).hexdigest()
    if (actual_tokenizer_sha256 is not None
            and actual_tokenizer_sha256 != digest):
        raise CheckpointMetadataError(
            "held tokenizer digest differs from its detached bytes: "
            f"{actual_tokenizer_sha256} != {digest}")
    if (
        run_config is None
        or "tokenizer_sha256" not in run_config
        or "reasoning_format" in run_config
    ):
        try:
            tokenizer = _reasoning_tokenizer_type().from_bytes(
                tokenizer_bytes,
                source=f"held tokenizer for {checkpoint_label}",
            )
        except (TypeError, ValueError) as exc:
            raise CheckpointMetadataError(
                f"cannot validate unbound legacy tokenizer for "
                f"{checkpoint_label}: {exc}") from exc
        _reject_unbound_native_think_tokenizer(
            run_config, tokenizer, checkpoint_label=checkpoint_label)
        _validate_reasoning_format_contract(
            run_config, tokenizer, checkpoint_label=checkpoint_label)
    _validate_tokenizer_digest(
        run_config,
        digest,
        checkpoint_label=checkpoint_label,
    )
    return digest


def _validate_field(field: str, value: Any, source: str) -> Any:
    if field in ("use_mla", "use_moe"):
        if not isinstance(value, bool):
            raise CheckpointMetadataError(
                f"{source} {field} must be boolean, got {value!r}")
        return value
    if field in ("rope_theta", "moe_aux_coef"):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))):
            raise CheckpointMetadataError(
                f"{source} {field} must be finite numeric, got {value!r}")
        minimum = 0.0 if field == "moe_aux_coef" else 0.0
        if (field == "rope_theta" and float(value) <= minimum) or (
                field == "moe_aux_coef" and float(value) < minimum):
            relation = ">" if field == "rope_theta" else ">="
            raise CheckpointMetadataError(
                f"{source} {field} must be {relation} {minimum}, got {value!r}")
        return float(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckpointMetadataError(
            f"{source} {field} must be an integer, got {value!r}")
    minimum = 0 if field == "num_experts" else 1
    if value < minimum:
        raise CheckpointMetadataError(
            f"{source} {field} must be >= {minimum}, got {value!r}")
    return int(value)


def infer_checkpoint_shape_config(
    state: Mapping[str, Any],
    *,
    d_model: int | None = None,
    num_heads: int | None = None,
) -> dict[str, Any]:
    """Infer model fields that are encoded by state-dict tensor shapes/keys."""
    inferred: dict[str, Any] = {}
    keys = [key for key in state if isinstance(key, str)]
    embed = state.get("embed.weight")
    if torch.is_tensor(embed) and embed.ndim == 2:
        inferred["vocab_size"] = int(embed.shape[0])
        inferred["d_model"] = int(embed.shape[1])
    effective_d_model = d_model or inferred.get("d_model")

    block_ids: list[int] = []
    for key in keys:
        if not key.startswith("blocks."):
            continue
        try:
            block_ids.append(int(key.split(".", 2)[1]))
        except (IndexError, ValueError):
            continue
    if block_ids:
        inferred["n_layers"] = max(block_ids) + 1

    use_mla = any(".attn.kv_latent_proj.weight" in key for key in keys)
    has_dense_attention = any(".attn.k_proj.weight" in key for key in keys)
    if use_mla or has_dense_attention:
        inferred["use_mla"] = use_mla

    use_moe = any(".ffn.experts." in key for key in keys)
    has_dense_ffn = any(".ffn.gate_proj.weight" in key for key in keys)
    if use_moe or has_dense_ffn:
        inferred["use_moe"] = use_moe

    if use_moe:
        expert_ids: list[int] = []
        for key in keys:
            marker = ".ffn.experts."
            if marker not in key:
                continue
            try:
                expert_ids.append(int(key.split(marker, 1)[1].split(".", 1)[0]))
            except (IndexError, ValueError):
                continue
        if expert_ids:
            inferred["num_experts"] = max(expert_ids) + 1
        gate = state.get("blocks.0.ffn.experts.0.gate_proj.weight")
    else:
        if has_dense_ffn:
            inferred["num_experts"] = 0
        gate = state.get("blocks.0.ffn.gate_proj.weight")
    if torch.is_tensor(gate) and gate.ndim == 2:
        inferred["d_ff"] = int(gate.shape[0])

    if num_heads is not None and effective_d_model is not None:
        if effective_d_model % num_heads == 0:
            if use_mla:
                inferred["n_kv_heads"] = int(num_heads)
            else:
                k_proj = state.get("blocks.0.attn.k_proj.weight")
                if torch.is_tensor(k_proj) and k_proj.ndim == 2:
                    head_dim = effective_d_model // num_heads
                    if head_dim > 0 and int(k_proj.shape[0]) % head_dim == 0:
                        inferred["n_kv_heads"] = int(k_proj.shape[0]) // head_dim
    return inferred


def validate_checkpoint_vocab_size(
    run_config: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> int:
    """Return one positive, non-boolean checkpoint vocabulary size."""
    value = run_config.get("vocab_size")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: run_config.vocab_size must be a positive "
            f"integer, got {value!r}")
    return value


def validate_checkpoint_output_head_shape(
    state: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Bind a present canonical output head to declared model dimensions."""
    field = "lm_head.weight"
    if field not in state:
        return
    output_head = state[field]
    if not torch.is_tensor(output_head):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint state {field!r} must be a tensor "
            "when present")
    if output_head.ndim != 2:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint state {field!r} must be rank 2 "
            f"when present, got rank {output_head.ndim}")
    actual_shape = tuple(int(dimension) for dimension in output_head.shape)
    expected_shape = (run_config["vocab_size"], run_config["d_model"])
    if actual_shape != expected_shape:
        raise CheckpointMetadataError(
            f"{training_state_path(checkpoint_path)} "
            f"run_config.vocab_size={run_config['vocab_size']} and "
            f"run_config.d_model={run_config['d_model']} disagree with "
            f"checkpoint state {field!r} shape={actual_shape}")


def validate_checkpoint_embedding_shape(
    state: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Bind a present canonical embedding to declared model dimensions."""
    field = "embed.weight"
    if field not in state:
        return
    embedding = state[field]
    if not torch.is_tensor(embedding):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint state {field!r} must be a tensor "
            "when present")
    if embedding.ndim != 2:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: checkpoint state {field!r} must be rank 2 "
            f"when present, got rank {embedding.ndim}")
    actual_shape = tuple(int(dimension) for dimension in embedding.shape)
    expected_shape = (run_config["vocab_size"], run_config["d_model"])
    if actual_shape != expected_shape:
        raise CheckpointMetadataError(
            f"{training_state_path(checkpoint_path)} "
            f"run_config.vocab_size={run_config['vocab_size']} and "
            f"run_config.d_model={run_config['d_model']} disagree with "
            f"checkpoint state {field!r} shape={actual_shape}")


def validate_checkpoint_model_state_schema(
    state: Mapping[str, Any],
    expected_state: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Require exact canonical keys and tensor storage metadata."""
    checkpoint_path = os.fspath(checkpoint_path)
    if any(not isinstance(key, str) for key in state):
        raise CheckpointMetadataError(
            f"{checkpoint_path}: model state-dict keys must all be strings")
    actual_keys = set(state)
    expected_keys = set(expected_state)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: model state-dict keys do not match "
            f"{MODEL_STATE_CLASS}; missing={missing[:8]!r}, "
            f"unexpected={unexpected[:8]!r}")

    for name, expected in expected_state.items():
        actual = state[name]
        if not torch.is_tensor(actual):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} must be a tensor")
        if tuple(actual.shape) != tuple(expected.shape):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} shape "
                f"{tuple(actual.shape)!r} does not match declared "
                f"{tuple(expected.shape)!r}")
        if actual.dtype != expected.dtype:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} dtype "
                f"{actual.dtype} does not match declared {expected.dtype}")
        if actual.layout != expected.layout:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} layout "
                f"{actual.layout} does not match declared {expected.layout}")
        if not actual.is_contiguous():
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} must be contiguous")


def validate_checkpoint_model_state_values(
    state: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Require one schema-validated state to be materialized and finite on CPU."""
    checkpoint_path = os.fspath(checkpoint_path)
    for name, actual in state.items():
        if not torch.is_tensor(actual):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} must be a tensor")
        if actual.device.type != "cpu":
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} was not loaded on CPU")
        if not (actual.is_floating_point() or actual.is_complex()):
            continue
        try:
            flattened = actual.detach().view(-1)
            for offset in range(
                0,
                flattened.numel(),
                MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS,
            ):
                chunk = flattened[
                    offset:offset + MODEL_STATE_FINITE_SCAN_CHUNK_ELEMENTS]
                if not bool(torch.isfinite(chunk).all().item()):
                    raise CheckpointMetadataError(
                        f"{checkpoint_path}: model state {name!r} contains "
                        "non-finite values")
        except CheckpointMetadataError:
            raise
        except (RuntimeError, TypeError, ValueError) as exc:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: model state {name!r} values could not "
                f"be inspected safely: {exc}") from exc


def validate_canonical_checkpoint_model_state_schema(
    state: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
) -> None:
    """Bind canonical sequential stages to the declared model state schema."""
    if run_config.get("stage") not in SEQUENTIAL_CHECKPOINT_STAGES:
        return
    checkpoint_path = os.fspath(checkpoint_path)
    TinyLanguageModel = _tiny_language_model_type()
    try:
        with torch.device("meta"):
            model = TinyLanguageModel(
                vocab_size=run_config["vocab_size"],
                **{
                    field: run_config[field]
                    for field in ARCHITECTURE_FIELDS
                },
            )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointMetadataError(
            f"{checkpoint_path}: could not construct declared model on the "
            f"meta device: {exc}") from exc
    validate_checkpoint_model_state_schema(
        state,
        model.state_dict(),
        checkpoint_path=checkpoint_path,
    )


_CHECKPOINT_SHAPE_CONFIG_FIELDS = (
    "vocab_size",
    "d_model",
    "n_layers",
    "n_kv_heads",
    "d_ff",
    "use_mla",
    "use_moe",
    "num_experts",
)


def validate_checkpoint_sidecar_shape_agreement(
    checkpoint_snapshot: RegularFileSnapshot,
    sidecar_payload: Mapping[str, Any],
    *,
    checkpoint_path: str | os.PathLike[str],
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
) -> None:
    """Bind one current staged sidecar to producer intent and held-state shapes."""
    if not isinstance(checkpoint_snapshot, RegularFileSnapshot):
        raise TypeError("checkpoint_snapshot must be a RegularFileSnapshot")
    if not isinstance(sidecar_payload, Mapping):
        raise TypeError("sidecar_payload must be a mapping")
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
    checkpoint_path = os.fspath(checkpoint_path)
    if os.path.abspath(checkpoint_snapshot.source_path) != os.path.abspath(
            checkpoint_path):
        raise CheckpointMetadataError(
            "checkpoint snapshot is not the exact staged checkpoint path "
            f"{checkpoint_path}: got {checkpoint_snapshot.source_path}")
    run_config = _require_current_checkpoint_sidecar_run_config(
        sidecar_payload, checkpoint_path)
    recorded_vocab_size = validate_checkpoint_vocab_size(
        run_config,
        checkpoint_path=checkpoint_path,
    )
    if expected_stage is not None:
        if expected_stage not in SEQUENTIAL_CHECKPOINT_STAGES:
            raise ValueError(
                "expected_stage must be one of "
                f"{SEQUENTIAL_CHECKPOINT_STAGES!r}, got {expected_stage!r}")
        require_checkpoint_stage(
            run_config,
            expected_stage,
            checkpoint_path=checkpoint_path,
        )
    if expected_reasoning_format is not None:
        if (
            not isinstance(expected_reasoning_format, str)
            or expected_reasoning_format not in (
                CANONICAL_REASONING_FORMAT,
                LEGACY_REASONING_FORMAT,
            )
        ):
            raise ValueError(
                "expected_reasoning_format must be "
                f"{CANONICAL_REASONING_FORMAT!r} or "
                f"{LEGACY_REASONING_FORMAT!r}, got "
                f"{expected_reasoning_format!r}")
        recorded_reasoning_format = validate_checkpoint_reasoning_format(
            run_config,
            checkpoint_path=checkpoint_path,
        )
        if recorded_reasoning_format != expected_reasoning_format:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires checkpoint reasoning "
                f"format {expected_reasoning_format!r}; metadata records "
                f"{recorded_reasoning_format!r}")
    elif run_config.get("stage") in SEQUENTIAL_CHECKPOINT_STAGES:
        validate_checkpoint_reasoning_format(
            run_config,
            checkpoint_path=checkpoint_path,
        )
    if expected_tokenizer_sha256 is not None:
        if (
            not isinstance(expected_tokenizer_sha256, str)
            or len(expected_tokenizer_sha256) != 64
            or any(
                char not in "0123456789abcdef"
                for char in expected_tokenizer_sha256
            )
        ):
            raise ValueError(
                "expected_tokenizer_sha256 must be a lowercase SHA-256 "
                f"digest, got {expected_tokenizer_sha256!r}")
        recorded_tokenizer_sha256 = run_config.get("tokenizer_sha256")
        if recorded_tokenizer_sha256 != expected_tokenizer_sha256:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires checkpoint tokenizer "
                f"SHA-256 {expected_tokenizer_sha256}; metadata records "
                f"{recorded_tokenizer_sha256!r}")
    if expected_architecture is not None:
        if not isinstance(expected_architecture, Mapping):
            raise TypeError("expected_architecture must be a mapping")
        missing = [
            field
            for field in ARCHITECTURE_FIELDS
            if field not in expected_architecture
        ]
        if missing:
            raise CheckpointMetadataError(
                f"expected_architecture is missing {missing}")
        validated_expected_architecture = _validate_complete_model_config(
            expected_architecture, "expected_architecture:")
        for field in ARCHITECTURE_FIELDS:
            expected_value = validated_expected_architecture[field]
            recorded_value = run_config[field]
            if recorded_value != expected_value:
                raise CheckpointMetadataError(
                    f"{checkpoint_path}: producer requires checkpoint "
                    f"architecture {field}={expected_value!r}; metadata "
                    f"records {recorded_value!r}")
    if expected_vocab_size is not None:
        if (
            isinstance(expected_vocab_size, bool)
            or not isinstance(expected_vocab_size, int)
            or expected_vocab_size < 1
        ):
            raise ValueError(
                "expected_vocab_size must be a positive integer, got "
                f"{expected_vocab_size!r}")
        if recorded_vocab_size != expected_vocab_size:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires checkpoint "
                f"vocab_size={expected_vocab_size}; metadata records "
                f"{recorded_vocab_size}")
    if validated_expected_parent_lineage is not None:
        recorded_parent_lineage = require_checkpoint_parent_lineage(
            run_config,
            checkpoint_path=checkpoint_path,
        )
        if (
            recorded_parent_lineage.checkpoint_path
            != validated_expected_parent_lineage.checkpoint_path
        ):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires direct-parent "
                "checkpoint path "
                f"{validated_expected_parent_lineage.checkpoint_path!r}; "
                "metadata records "
                f"{recorded_parent_lineage.checkpoint_path!r}"
            )
        if (
            recorded_parent_lineage.checkpoint_sha256
            != validated_expected_parent_lineage.checkpoint_sha256
        ):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires direct-parent "
                "checkpoint digest "
                f"{validated_expected_parent_lineage.checkpoint_sha256}; "
                "metadata records "
                f"{recorded_parent_lineage.checkpoint_sha256}"
            )
        if (
            recorded_parent_lineage.sidecar_sha256
            != validated_expected_parent_lineage.sidecar_sha256
        ):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires direct-parent sidecar "
                f"digest {validated_expected_parent_lineage.sidecar_sha256}; "
                f"metadata records {recorded_parent_lineage.sidecar_sha256}"
            )
    if validated_expected_milestone1_observation is not None:
        assert expected_stage == "milestone1"
        expected_observation = dict(
            validated_expected_milestone1_observation)
        expected_observation["checkpoint_sha256"] = (
            checkpoint_snapshot.sha256)
        expected_observation["observation_sha256"] = _canonical_json_sha256(
            expected_observation)
        if run_config.get(MILESTONE1_OBSERVATION_FIELD) != expected_observation:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires exact prepared "
                "milestone1 observation"
            )
        expected_observation_sha256 = expected_observation[
            "observation_sha256"]
        if run_config.get(
                MILESTONE1_OBSERVATION_SHA256_FIELD
        ) != expected_observation_sha256:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires exact prepared "
                "milestone1 observation outer digest "
                f"{expected_observation_sha256}"
            )
    if validated_expected_continuation_observation is not None:
        assert expected_stage in CONTINUATION_CHECKPOINT_STAGES
        observation_field, digest_field = CONTINUATION_OBSERVATION_FIELDS[
            expected_stage]
        expected_observation = dict(
            validated_expected_continuation_observation)
        expected_observation["checkpoint_sha256"] = (
            checkpoint_snapshot.sha256)
        expected_observation["observation_sha256"] = _canonical_json_sha256(
            expected_observation)
        if run_config.get(observation_field) != expected_observation:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires exact prepared "
                f"continuation observation for stage {expected_stage!r}"
            )
        expected_observation_sha256 = expected_observation[
            "observation_sha256"]
        if run_config.get(digest_field) != expected_observation_sha256:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires exact prepared "
                "continuation observation outer digest "
                f"{expected_observation_sha256}"
            )
    if validated_expected_run_config is not None:
        assert expected_stage in SEQUENTIAL_CHECKPOINT_STAGES
        observation_field, digest_field = (
            SEQUENTIAL_CHECKPOINT_OBSERVATION_FIELDS[expected_stage]
        )
        recorded_observation_free_run_config = dict(run_config)
        recorded_observation_free_run_config.pop(observation_field, None)
        recorded_observation_free_run_config.pop(digest_field, None)
        try:
            recorded_canonical = _canonical_json_bytes(
                recorded_observation_free_run_config
            )
        except (TypeError, ValueError) as exc:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: staged observation-free run_config "
                "must be finite canonical JSON"
            ) from exc
        if recorded_canonical != _canonical_json_bytes(
                validated_expected_run_config):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires exact "
                "observation-free run_config"
            )
    if validated_expected_sidecar_schema is not None:
        validate_checkpoint_sidecar_payload_schema(
            sidecar_payload,
            expected_schema=validated_expected_sidecar_schema,
        )
    if validated_expected_scaled_counters is not None:
        for field_name in (
            "completed_epochs", "step", "total_steps", "warmup",
        ):
            expected_value = getattr(
                validated_expected_scaled_counters, field_name)
            recorded_value = sidecar_payload[field_name]
            if (
                isinstance(recorded_value, bool)
                or not isinstance(recorded_value, int)
                or recorded_value != expected_value
            ):
                raise CheckpointMetadataError(
                    f"{checkpoint_path}: producer requires scaled sidecar "
                    f"{field_name}={expected_value}; payload records "
                    f"{recorded_value!r}"
                )
    if validated_expected_scaled_data_order is not None:
        for field_name in ("order", "row_order"):
            expected_value = getattr(
                validated_expected_scaled_data_order, field_name)
            recorded_value = sidecar_payload[field_name]
            if expected_value is None:
                matches = recorded_value is None
            else:
                matches = (
                    isinstance(recorded_value, list)
                    and all(
                        not isinstance(item, bool) and isinstance(item, int)
                        for item in recorded_value
                    )
                    and tuple(recorded_value) == expected_value
                )
            if not matches:
                raise CheckpointMetadataError(
                    f"{checkpoint_path}: producer requires scaled sidecar "
                    f"{field_name}={expected_value!r}; payload records "
                    f"{recorded_value!r}"
                )
        expected_rng_state = (
            validated_expected_scaled_data_order.batch_rng_state)
        recorded_rng_state = sidecar_payload["batch_rng_state"]
        if (
            not isinstance(recorded_rng_state, tuple)
            or recorded_rng_state != expected_rng_state
        ):
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires scaled sidecar "
                "batch_rng_state to equal the exact held state"
            )
    if validated_expected_scaled_early_stop is not None:
        expected_state = (
            validated_expected_scaled_early_stop.hard_bucket_state)
        recorded_state = sidecar_payload["hard_bucket_early_stop_state"]
        if expected_state is None:
            matches = recorded_state is None
        else:
            matches = (
                type(recorded_state) is dict
                and set(recorded_state) == {
                    "best",
                    "epochs_without_improvement",
                    "patience",
                    "min_delta",
                }
                and type(recorded_state["best"]) is float
                and recorded_state["best"].hex() == expected_state.best.hex()
                and type(recorded_state["epochs_without_improvement"]) is int
                and recorded_state["epochs_without_improvement"]
                    == expected_state.epochs_without_improvement
                and type(recorded_state["patience"]) is int
                and recorded_state["patience"] == expected_state.patience
                and type(recorded_state["min_delta"]) is float
                and recorded_state["min_delta"].hex()
                    == expected_state.min_delta.hex()
            )
        if not matches:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires scaled sidecar "
                "hard_bucket_early_stop_state to equal the exact held state"
            )
    if validated_expected_scaled_torch_rng_state is not None:
        expected_state_bytes = (
            validated_expected_scaled_torch_rng_state.state_bytes)
        recorded_state = sidecar_payload["torch_rng_state"]
        matches = (
            torch.is_tensor(recorded_state)
            and recorded_state.device.type == "cpu"
            and recorded_state.layout == torch.strided
            and recorded_state.dtype == torch.uint8
            and recorded_state.dim() == 1
            and recorded_state.is_contiguous()
            and recorded_state.numel() == len(expected_state_bytes)
            and bytes(recorded_state.tolist()) == expected_state_bytes
        )
        if not matches:
            raise CheckpointMetadataError(
                f"{checkpoint_path}: producer requires scaled sidecar "
                "torch_rng_state to equal the exact held CPU state"
            )

    checkpoint_snapshot.assert_unchanged()
    try:
        with checkpoint_snapshot.open_binary() as handle:
            state = torch.load(
                handle,
                map_location="meta",
                weights_only=True,
            )
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise CheckpointMetadataError(
            f"Could not safely load staged checkpoint at {checkpoint_path}: "
            f"{exc}") from exc
    if not isinstance(state, Mapping):
        raise CheckpointMetadataError(
            f"{checkpoint_path} must contain a model state-dict mapping")
    inferred = infer_checkpoint_shape_config(
        state,
        d_model=run_config["d_model"],
        num_heads=run_config["num_heads"],
    )
    for field in _CHECKPOINT_SHAPE_CONFIG_FIELDS:
        if field in inferred and inferred[field] != run_config[field]:
            raise CheckpointMetadataError(
                f"{training_state_path(checkpoint_path)} run_config.{field}="
                f"{run_config[field]} disagrees with checkpoint state "
                f"{field}={inferred[field]}")
    validate_checkpoint_output_head_shape(
        state,
        run_config,
        checkpoint_path=checkpoint_path,
    )
    validate_checkpoint_embedding_shape(
        state,
        run_config,
        checkpoint_path=checkpoint_path,
    )
    validate_canonical_checkpoint_model_state_schema(
        state,
        run_config,
        checkpoint_path=checkpoint_path,
    )
    if run_config.get("stage") in SEQUENTIAL_CHECKPOINT_STAGES:
        checkpoint_snapshot.assert_unchanged()
        try:
            with checkpoint_snapshot.open_binary() as handle:
                materialized_state = torch.load(
                    handle,
                    map_location="cpu",
                    weights_only=True,
                )
        except (
            EOFError,
            MemoryError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            raise CheckpointMetadataError(
                f"Could not safely materialize staged checkpoint at "
                f"{checkpoint_path} on CPU: {exc}") from exc
        if not isinstance(materialized_state, Mapping):
            raise CheckpointMetadataError(
                f"{checkpoint_path} must contain a model state-dict mapping")
        validate_canonical_checkpoint_model_state_schema(
            materialized_state,
            run_config,
            checkpoint_path=checkpoint_path,
        )
        validate_checkpoint_model_state_values(
            materialized_state,
            checkpoint_path=checkpoint_path,
        )
    checkpoint_snapshot.assert_unchanged()


def _validate_model_config_schema(
    run_config: Mapping[str, Any] | None,
    source: str,
) -> int | None:
    if run_config is None or MODEL_CONFIG_VERSION_FIELD not in run_config:
        return None
    version = run_config.get(MODEL_CONFIG_VERSION_FIELD)
    if isinstance(version, bool) or not isinstance(version, int):
        raise CheckpointMetadataError(
            f"{source} {MODEL_CONFIG_VERSION_FIELD} must be integer, got "
            f"{version!r}")
    if version != MODEL_CONFIG_VERSION:
        raise CheckpointMetadataError(
            f"{source} has unsupported {MODEL_CONFIG_VERSION_FIELD}={version}; "
            f"supported={MODEL_CONFIG_VERSION}")
    missing = [field for field in ARCHITECTURE_FIELDS if field not in run_config]
    if missing:
        raise CheckpointMetadataError(
            f"{source} model-config schema v{version} is missing {missing}")
    _validate_complete_model_config(run_config, f"{source} run_config.")
    return version


def _validate_complete_model_config(
    config: Mapping[str, Any],
    source: str,
) -> dict[str, Any]:
    validated = {
        field: _validate_field(field, config[field], source)
        for field in ARCHITECTURE_FIELDS
    }
    if validated["d_model"] % validated["num_heads"] != 0:
        raise CheckpointMetadataError(
            f"{source} d_model must be divisible by num_heads")
    head_dim = validated["d_model"] // validated["num_heads"]
    if head_dim % 2 != 0:
        raise CheckpointMetadataError(
            f"{source} attention head_dim={head_dim} must be even for RoPE")
    if validated["num_heads"] % validated["n_kv_heads"] != 0:
        raise CheckpointMetadataError(
            f"{source} num_heads must be divisible by n_kv_heads")
    if validated["use_mla"] and (
            validated["n_kv_heads"] != validated["num_heads"]):
        raise CheckpointMetadataError(
            f"{source} MLA requires canonical n_kv_heads == num_heads")
    if validated["use_moe"]:
        if validated["num_experts"] < 2:
            raise CheckpointMetadataError(
                f"{source} use_moe requires num_experts >= 2")
        if not 1 <= validated["moe_top_k"] <= validated["num_experts"]:
            raise CheckpointMetadataError(
                f"{source} use_moe requires 1 <= moe_top_k <= num_experts")
    elif validated["num_experts"] != 0:
        raise CheckpointMetadataError(
            f"{source} dense config requires num_experts == 0")
    return validated


class _UnsetRunConfig:
    """Sentinel distinguishing omitted metadata from a validated legacy None."""


_UNSET_RUN_CONFIG = _UnsetRunConfig()


def resolve_checkpoint_architecture(
    checkpoint_path: str | os.PathLike[str],
    requested: Mapping[str, Any],
    *,
    prevalidated_run_config: (
        Mapping[str, Any] | None | _UnsetRunConfig
    ) = _UNSET_RUN_CONFIG,
    preloaded_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve architecture from metadata, rejecting every explicit conflict.

    For a legacy raw checkpoint, core architecture values must be supplied
    explicitly. Dense checkpoints do not need explicit expert routing values;
    those resolve to the model's inert dense defaults.
    """
    unknown = sorted(set(requested) - set(ARCHITECTURE_FIELDS))
    if unknown:
        raise CheckpointMetadataError(
            f"unknown checkpoint architecture field(s): {unknown}")
    explicit: dict[str, Any] = {}
    for field, value in requested.items():
        if value is not None:
            explicit[field] = _validate_field(
                field, value, f"{_FIELD_FLAGS[field]}:")

    if isinstance(prevalidated_run_config, _UnsetRunConfig):
        run_config = load_checkpoint_run_config(
            checkpoint_path, allow_unbound_legacy=True)
    elif prevalidated_run_config is None:
        run_config = None
    elif isinstance(prevalidated_run_config, Mapping):
        run_config = dict(prevalidated_run_config)
    else:  # Defensive for dynamically typed callers.
        raise CheckpointMetadataError(
            "prevalidated_run_config must be a mapping or None")
    saved: dict[str, Any] = {}
    schema_version = _validate_model_config_schema(
        run_config, str(training_state_path(checkpoint_path)))
    if run_config is not None:
        state_path = training_state_path(checkpoint_path)
        trusted_fields = (
            ARCHITECTURE_FIELDS
            if schema_version is not None
            else (
                "d_model", "num_heads", "n_layers", "seq_len", "use_moe",
                "num_experts", "moe_top_k",
            )
        )
        for field in trusted_fields:
            if field in run_config:
                saved[field] = _validate_field(
                    field, run_config[field], f"{state_path} run_config.")

    resolved: dict[str, Any] = {}
    always_required = ("d_model", "num_heads", "n_layers", "seq_len", "use_moe")
    for field in always_required:
        if field in saved:
            if field in explicit and explicit[field] != saved[field]:
                raise CheckpointMetadataError(
                    f"{_FIELD_FLAGS[field]}={explicit[field]} disagrees with "
                    f"{training_state_path(checkpoint_path)} "
                    f"run_config.{field}={saved[field]}; refusing to reinterpret "
                    "checkpoint architecture.")
            resolved[field] = saved[field]
        elif field in explicit:
            resolved[field] = explicit[field]
        else:
            raise CheckpointMetadataError(
                f"{_FIELD_FLAGS[field]} is required because "
                f"{training_state_path(checkpoint_path)} does not record "
                f"run_config.{field}")

    for field in ("num_experts", "moe_top_k"):
        if field in saved:
            if field in explicit and explicit[field] != saved[field]:
                raise CheckpointMetadataError(
                    f"{_FIELD_FLAGS[field]}={explicit[field]} disagrees with "
                    f"{training_state_path(checkpoint_path)} "
                    f"run_config.{field}={saved[field]}; refusing to reinterpret "
                    "checkpoint architecture.")
            resolved[field] = saved[field]
        elif field in explicit:
            resolved[field] = explicit[field]

    if resolved["d_model"] % resolved["num_heads"] != 0:
        raise CheckpointMetadataError(
            f"d_model={resolved['d_model']} must be divisible by "
            f"num_heads={resolved['num_heads']}")
    if (resolved["d_model"] // resolved["num_heads"]) % 2 != 0:
        raise CheckpointMetadataError(
            f"attention head_dim={resolved['d_model'] // resolved['num_heads']} "
            "must be even for rotary position encoding")
    shape_config = (
        infer_checkpoint_shape_config(
            preloaded_state,
            d_model=resolved["d_model"],
            num_heads=resolved["num_heads"],
        )
        if preloaded_state is not None else {}
    )
    for field in ("d_model", "n_layers", "use_moe", "num_experts"):
        if field in shape_config and field in resolved:
            if shape_config[field] != resolved[field]:
                raise CheckpointMetadataError(
                    f"{training_state_path(checkpoint_path)} run_config.{field}="
                    f"{resolved[field]} disagrees with checkpoint state "
                    f"{field}={shape_config[field]}")

    for field in (
        "n_kv_heads", "d_ff", "use_mla", "rope_theta", "moe_aux_coef",
    ):
        if field in saved:
            if field in explicit and explicit[field] != saved[field]:
                raise CheckpointMetadataError(
                    f"{_FIELD_FLAGS[field]}={explicit[field]} disagrees with "
                    f"{training_state_path(checkpoint_path)} "
                    f"run_config.{field}={saved[field]}; refusing to reinterpret "
                    "checkpoint architecture.")
            resolved[field] = saved[field]
        elif field in explicit:
            resolved[field] = explicit[field]
        elif field in shape_config:
            resolved[field] = shape_config[field]
        else:
            raise CheckpointMetadataError(
                f"{_FIELD_FLAGS[field]} is required because legacy checkpoint "
                f"metadata at {training_state_path(checkpoint_path)} does not bind "
                f"run_config.{field} and it cannot be inferred from the state dict")

    for field in ("n_kv_heads", "d_ff", "use_mla"):
        if field in shape_config and shape_config[field] != resolved[field]:
            raise CheckpointMetadataError(
                f"{training_state_path(checkpoint_path)} run_config.{field}="
                f"{resolved[field]} disagrees with checkpoint state "
                f"{field}={shape_config[field]}")

    if resolved["num_heads"] % resolved["n_kv_heads"] != 0:
        raise CheckpointMetadataError(
            f"num_heads={resolved['num_heads']} must be divisible by "
            f"n_kv_heads={resolved['n_kv_heads']}")
    if (resolved["use_mla"]
            and resolved["n_kv_heads"] != resolved["num_heads"]):
        raise CheckpointMetadataError(
            "MLA requires canonical n_kv_heads == num_heads")
    if resolved["use_moe"]:
        if resolved.get("num_experts", 0) < 2:
            raise CheckpointMetadataError(
                "--num-experts is required and must be >= 2 for a MoE checkpoint")
        if "moe_top_k" not in resolved:
            raise CheckpointMetadataError(
                "--moe-top-k is required for a MoE checkpoint when its sidecar "
                "does not record run_config.moe_top_k")
        if resolved["moe_top_k"] > resolved["num_experts"]:
            raise CheckpointMetadataError(
                f"moe_top_k={resolved['moe_top_k']} exceeds "
                f"num_experts={resolved['num_experts']}")
    else:
        if resolved.get("num_experts", 0) != 0:
            raise CheckpointMetadataError(
                "--num-experts must be 0 when use_moe is false")
        resolved.setdefault("num_experts", 0)
        resolved.setdefault("moe_top_k", 2)
    return resolved


@contextmanager
def load_checkpoint_consumer_bundle(
    checkpoint_path: str | os.PathLike[str],
    tokenizer_path: str | os.PathLike[str],
    requested: Mapping[str, Any],
    *,
    map_location: Any = "cpu",
    expected_stage: str | None = None,
    require_parent_lineage: bool = False,
) -> Iterator[CheckpointConsumerBundle]:
    """Snapshot, validate, and load one exact direct-consumer bundle.

    Direct consumers must not resolve metadata and then reopen live checkpoint
    or tokenizer paths: a coordinated replacement can otherwise pair old
    architecture with new same-shape weights.  This helper keeps all three
    inputs private and descriptor-held until the caller finishes constructing
    its in-memory model.
    """
    if not isinstance(require_parent_lineage, bool):
        raise ValueError("require_parent_lineage must be boolean")
    with snapshot_checkpoint_bundle(
            checkpoint_path, tokenizer_path=tokenizer_path) as snapshot:
        if expected_stage is not None:
            require_checkpoint_stage(
                snapshot.run_config,
                expected_stage,
                checkpoint_path=checkpoint_path,
            )
        if require_parent_lineage:
            require_checkpoint_parent_lineage(
                snapshot.run_config,
                checkpoint_path=checkpoint_path,
            )
        if snapshot.tokenizer_sha256 is None:
            raise CheckpointMetadataError(
                "checkpoint consumer bundle lost its tokenizer snapshot")
        validate_checkpoint_tokenizer_bytes(
            snapshot.checkpoint_path,
            snapshot.read_tokenizer_bytes(),
            run_config=snapshot.run_config,
            actual_tokenizer_sha256=snapshot.tokenizer_sha256,
        )
        with snapshot.open_checkpoint() as checkpoint_handle:
            state = torch.load(
                checkpoint_handle,
                map_location=map_location,
                weights_only=True,
            )
        if not isinstance(state, Mapping):
            raise CheckpointMetadataError(
                f"{checkpoint_path} must contain a model state-dict mapping")
        architecture = resolve_checkpoint_architecture(
            snapshot.checkpoint_path,
            requested,
            prevalidated_run_config=snapshot.run_config,
            preloaded_state=state,
        )
        snapshot.assert_unchanged()
        yield CheckpointConsumerBundle(
            snapshot=snapshot,
            state=state,
            architecture=architecture,
        )


def architecture_run_config(
    architecture: Mapping[str, Any],
    *,
    source_run_config: Mapping[str, Any] | None = None,
    stage: str | None = None,
    vocab_size: int | None = None,
    tokenizer_sha256: str | None = None,
) -> dict[str, Any]:
    """Build propagated metadata while preserving harmless producer context."""
    missing = [field for field in ARCHITECTURE_FIELDS if field not in architecture]
    if missing:
        raise CheckpointMetadataError(
            f"cannot emit complete model config; architecture is missing {missing}")
    validated_architecture = _validate_complete_model_config(
        architecture, "architecture_run_config:")
    output = dict(source_run_config or {})
    output.update(validated_architecture)
    output[MODEL_CONFIG_VERSION_FIELD] = MODEL_CONFIG_VERSION
    if stage is not None:
        output["stage"] = str(stage)
    if vocab_size is not None:
        output["vocab_size"] = int(vocab_size)
    if tokenizer_sha256 is not None:
        if (not isinstance(tokenizer_sha256, str)
                or len(tokenizer_sha256) != 64
                or any(char not in "0123456789abcdef"
                       for char in tokenizer_sha256)):
            raise CheckpointMetadataError(
                f"invalid tokenizer_sha256={tokenizer_sha256!r}")
        output["tokenizer_sha256"] = tokenizer_sha256
    return output


def save_metadata_sidecar(
    checkpoint_path: str | os.PathLike[str],
    run_config: Mapping[str, Any],
    *,
    checkpoint_sha256: str | None = None,
) -> str:
    """Atomically write a metadata-only sidecar for a weight checkpoint.

    ``checkpoint_sha256`` avoids re-reading a descriptor-held immutable
    checkpoint when its digest was computed during the snapshot copy.
    """
    normalized_run_config = dict(run_config)
    if MODEL_CONFIG_VERSION_FIELD not in normalized_run_config:
        missing = [
            field for field in ARCHITECTURE_FIELDS
            if field not in normalized_run_config
        ]
        if missing:
            raise CheckpointMetadataError(
                f"new checkpoint metadata must bind complete model config; "
                f"missing {missing}")
        normalized_run_config[MODEL_CONFIG_VERSION_FIELD] = MODEL_CONFIG_VERSION
    _validate_model_config_schema(
        normalized_run_config,
        f"metadata for {training_state_path(checkpoint_path)}",
    )
    if not os.path.isfile(checkpoint_path):
        raise CheckpointMetadataError(
            f"cannot bind metadata: checkpoint does not exist at {checkpoint_path}")
    state_path = training_state_path(checkpoint_path)
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    tmp_path = state_path + ".tmp"
    digest = checkpoint_sha256
    if digest is None:
        digest = sha256_file(checkpoint_path)
    elif (not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise CheckpointMetadataError(
            "checkpoint_sha256 must be a lowercase SHA-256 digest")
    torch.save(
        {
            "metadata_only": True,
            "checkpoint_sha256": digest,
            "run_config": normalized_run_config,
        },
        tmp_path,
    )
    os.replace(tmp_path, state_path)
    return state_path
