"""Strict semantic validation for sequential stage-local observations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import math
from typing import Any
from urllib.parse import urlsplit

import torch

try:
    from .normalized_metric import (
        validate_normalized_metric as _validate_normalized_metric_shared,
    )
except ImportError:  # Direct script execution from the repository root.
    from normalized_metric import (
        validate_normalized_metric as _validate_normalized_metric_shared,
    )

try:
    from .active_prefix_contract import ACTIVE_PREFIX_TRAINING_MODE
except ImportError:  # Direct script execution from the repository root.
    from active_prefix_contract import ACTIVE_PREFIX_TRAINING_MODE

try:
    from .milestone1_observation import (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
        MILESTONE1_SFT_NUM_GROUPS,
        MILESTONE1_SYNTHETIC_EPOCHS,
        MILESTONE1_SYNTHETIC_LEARNING_RATE,
        canonical_json_sha256,
        milestone1_numpy_seed_words,
        validate_milestone1_stage_observation,
    )
except ImportError:  # Direct script execution from the repository root.
    from milestone1_observation import (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
        MILESTONE1_SFT_NUM_GROUPS,
        MILESTONE1_SYNTHETIC_EPOCHS,
        MILESTONE1_SYNTHETIC_LEARNING_RATE,
        canonical_json_sha256,
        milestone1_numpy_seed_words,
        validate_milestone1_stage_observation,
    )

try:
    from .reasoning_envelope import normalize_reasoning_format
except ImportError:  # Direct script execution from the repository root.
    from reasoning_envelope import normalize_reasoning_format

try:
    from .grpo_prompt_contract import (
        GRPO_POLICY_LOSS_REPLAY_CONTRACT,
        GRPO_SCHEDULE_ALGORITHM,
        GRPO_REWARD_REPLAY_CONTRACT,
        GRPO_STAGE_OBSERVATION_SCHEMA,
        GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT,
        MAX_GRPO_CANDIDATES,
        MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS,
        MAX_GRPO_SCHEDULE_SEED,
        MAX_GRPO_SCHEDULE_SWAPS,
        canonical_grpo_prompt,
        canonical_grpo_single_step_policy_loss,
        normalize_grpo_rollout_token_material,
        normalize_grpo_teacher_oracle_material,
        replay_grpo_teacher_correctness_rewards,
        replay_grpo_topic_schedule,
        require_bounded_grpo_text,
        require_canonical_grpo_teacher_profile,
        validate_grpo_teacher_correctness_update,
        validate_grpo_schedule_slots,
        validate_grpo_prompt_pool_topics,
    )
except ImportError:  # Direct script execution from the repository root.
    from grpo_prompt_contract import (
        GRPO_POLICY_LOSS_REPLAY_CONTRACT,
        GRPO_SCHEDULE_ALGORITHM,
        GRPO_REWARD_REPLAY_CONTRACT,
        GRPO_STAGE_OBSERVATION_SCHEMA,
        GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT,
        MAX_GRPO_CANDIDATES,
        MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS,
        MAX_GRPO_SCHEDULE_SEED,
        MAX_GRPO_SCHEDULE_SWAPS,
        canonical_grpo_prompt,
        canonical_grpo_single_step_policy_loss,
        normalize_grpo_rollout_token_material,
        normalize_grpo_teacher_oracle_material,
        replay_grpo_teacher_correctness_rewards,
        replay_grpo_topic_schedule,
        require_bounded_grpo_text,
        require_canonical_grpo_teacher_profile,
        validate_grpo_teacher_correctness_update,
        validate_grpo_schedule_slots,
        validate_grpo_prompt_pool_topics,
    )


MAX_METRIC_TENSOR_ELEMENTS = 4096
MAX_TORCH_SEED = 2**64 - 1
EVOLVED_RAW_TEXT_UPDATE_KEYS = frozenset({
    "instruction",
    "prompt",
    "response",
    "chosen",
    "rejected",
})
EVOLVED_STRUCTURAL_UPDATE_KEYS = frozenset({"loss", "objective"})
EVOLVED_RESERVED_METRIC_KEYS = (
    EVOLVED_RAW_TEXT_UPDATE_KEYS | EVOLVED_STRUCTURAL_UPDATE_KEYS
)
EVOLVED_REFINEMENT_RUN_CONFIG_FIELDS = (
    "refinement_seq_len",
    "refinement_objective",
    "refinement_beta",
    "refinement_alpha_diff",
    "refinement_shuffle_seed",
)
SCALED_INITIALIZATION_RUN_CONFIG_FIELDS = (
    "init_checkpoint_sha256",
    "init_checkpoint_training_state_sha256",
)
INDEPENDENT_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS = frozenset({
    "worst_group_id",
    "num_active_groups",
})

_STAGE_FIELDS = {
    "milestone1": (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
        "milestone1-stage-observation-v1",
    ),
    "grpo": (
        "grpo_stage_observation",
        "grpo_stage_observation_sha256",
        GRPO_STAGE_OBSERVATION_SCHEMA,
    ),
    "english_continuation": (
        "english_continuation_observation",
        "english_continuation_observation_sha256",
        "english-continuation-observation-v1",
    ),
    "evolved_continuation": (
        "evolved_continuation_observation",
        "evolved_continuation_observation_sha256",
        "evolved-continuation-observation-v1",
    ),
}

_COMMON_FALSE_FIELDS = {
    "independent_receipt",
    "parameter_deltas_attested",
    "training_process_attested",
    "quality_authority",
    "capability_authority",
    "benchmark_authority",
    "promotion_authority",
}

_GRPO_KEYS = {
    "schema", "stage", "parent", "tokenizer_sha256", "prompt_pool",
    "reasoning_format", "execution", "optimizer", "loss", "reward",
    "teacher",
    "update_count", "updates", "updates_sha256",
    "schedule_slot_count", "schedule_slots", "schedule_slots_sha256",
    "raw_teacher_tests_recorded", "raw_candidates_recorded",
    "raw_candidate_completions_recorded",
    "raw_candidate_token_ids_recorded",
    "raw_prompt_token_ids_recorded",
    "policy_loss_recorded", "total_optimization_loss_recorded",
    "moe_auxiliary_loss_recorded", "total_optimization_loss_attested",
    "cross_version_policy_loss_replay_attested",
    "accelerator_policy_loss_replay_attested",
    "raw_prompts_recorded",
    "skipped_topic_observations_recorded", "complete_schedule_attested",
    "skip_reason_truth_attested",
    "external_teacher_determinism_attested", "parameter_deltas_attested",
    "training_process_attested", "causal_process_attested",
    "quality_authority", "capability_authority", "benchmark_authority",
    "promotion_authority", "checkpoint_sha256", "observation_sha256",
}

_ENGLISH_KEYS = {
    "schema", "stage", "parent", "tokenizer_sha256", "inputs",
    "execution", "optimizer", "loss", "update_count", "updates",
    "updates_sha256", "raw_training_rows_recorded", "producer_observation",
    "independent_receipt", "cross_device_determinism_attested",
    "parameter_deltas_attested", "training_process_attested",
    "corpus_causality_attested", "quality_authority",
    "capability_authority", "benchmark_authority", "promotion_authority",
    "checkpoint_sha256", "observation_sha256",
}

_EVOLVED_KEYS = {
    "schema", "stage", "parent", "tokenizer_sha256", "inputs",
    "execution", "sft", "refinement", "raw_training_rows_recorded",
    "raw_preference_rows_recorded", "producer_observation",
    "independent_receipt", "cross_device_determinism_attested",
    "parameter_deltas_attested", "training_process_attested",
    "corpus_causality_attested", "preference_causality_attested",
    "quality_authority", "capability_authority", "benchmark_authority",
    "promotion_authority", "checkpoint_sha256", "observation_sha256",
}


def _exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str,
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}")


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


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


def _supported_reasoning_format(value: object, label: str) -> str:
    explicit = _text(value, label)
    try:
        return normalize_reasoning_format(explicit)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return value


def validate_continuation_execution_seed_binding(
    execution: object,
    *,
    label: str,
    maximum: int = MAX_TORCH_SEED,
) -> int:
    """Validate the exact seed pair emitted by continuation producers."""
    execution_mapping = _mapping(execution, f"{label} execution")
    seed = _integer(
        execution_mapping.get("seed"),
        f"{label} seed",
        maximum=maximum,
    )
    torch_seed = _integer(
        execution_mapping.get("torch_seed"),
        f"{label} torch seed",
        maximum=maximum,
    )
    if torch_seed != seed:
        raise ValueError(f"{label} execution seeds must match")
    return seed


def _synthetic_shuffle_seed(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != 0:
        raise ValueError(
            f"milestone-1 synthetic {field} must be the non-boolean integer 0")
    return value


def canonical_scaled_warmup_steps(total_steps: object) -> int:
    """Return the current scaled producer warmup for its planned horizon."""
    planned_steps = _integer(
        total_steps, "scaled total_steps", minimum=1)
    return min(planned_steps, max(10, planned_steps // 20))


def validate_continuation_update_capacity(
    updates: object,
    update_count: object,
    input_count: object,
    *,
    label: str,
    epochs: object = 1,
    batch_size: object | None = None,
) -> int:
    """Reject update histories that exceed their one-pass input capacity."""
    declared_updates = _integer(update_count, f"{label} update_count")
    if not isinstance(updates, list):
        raise ValueError(f"{label} updates must be a list")
    if len(updates) != declared_updates:
        raise ValueError(f"{label} update_count mismatch")
    inputs = _integer(input_count, f"{label} input count")
    epoch_count = _integer(epochs, f"{label} epochs", minimum=1)
    if epoch_count != 1:
        raise ValueError(f"{label} epochs must equal 1")
    if batch_size is None:
        capacity = inputs
    else:
        size = _integer(batch_size, f"{label} batch size", minimum=1)
        if size != 4:
            raise ValueError(f"{label} batch size must equal 4")
        capacity = (inputs + size - 1) // size
    if declared_updates > capacity:
        raise ValueError(
            f"{label} update_count exceeds input capacity: "
            f"updates={declared_updates}, capacity={capacity}"
        )
    return capacity


def _finite(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _positive_finite(value: object, label: str) -> float:
    normalized = _finite(value, label)
    if normalized <= 0:
        raise ValueError(f"{label} must be positive")
    return normalized


def _nonnegative_finite(value: object, label: str) -> float:
    normalized = _finite(value, label)
    if normalized < 0:
        raise ValueError(f"{label} must be non-negative")
    return normalized


def normalize_continuation_update_loss(
    value: object,
    label: str,
) -> float:
    """Normalize one current English or evolved update loss."""
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.numel() != 1 or tensor.is_complex():
            raise ValueError(f"{label} must be one finite real scalar")
        value = tensor.to(device="cpu").item()
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be one finite real scalar")
    normalized = float(value)
    if normalized < 0:
        raise ValueError(f"{label} must be nonnegative")
    return normalized


def validate_continuation_update_losses(
    updates: object,
    *,
    label: str,
) -> None:
    """Recheck every loss in one complete continuation update list."""
    if not isinstance(updates, list):
        raise ValueError(f"{label} updates must be a list")
    for index, raw in enumerate(updates):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label} update {index} must be a mapping")
        if "loss" not in raw:
            raise ValueError(f"{label} update {index} must record loss")
        normalize_continuation_update_loss(
            raw["loss"], f"{label} update {index} loss")


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be bool")
    return value


def _false_fields(value: Mapping[str, Any], fields: set[str], label: str) -> None:
    for field in fields:
        if value.get(field) is not False:
            raise ValueError(f"{label} must record {field}=false")


def _require_fixed_number(
    value: object, expected: float, label: str,
) -> None:
    if _finite(value, label) != expected:
        raise ValueError(f"{label} must equal {expected}")


def _validate_normalized_metric(value: object, label: str) -> None:
    _validate_normalized_metric_shared(
        value,
        label,
        max_tensor_elements=MAX_METRIC_TENSOR_ELEMENTS,
    )


def _validate_normalized_updates(
    updates: object,
    *,
    count: object,
    digest: object,
    label: str,
    allow_empty: bool,
    objective: str | None = None,
    reserved_metric_keys: frozenset[str] = frozenset(),
) -> list[Mapping[str, Any]]:
    count_value = _integer(count, f"{label} update_count")
    if not isinstance(updates, list) or len(updates) != count_value:
        raise ValueError(f"{label} update_count mismatch")
    if not allow_empty and not updates:
        raise ValueError(f"{label} requires at least one update")
    expected_keys = {"index", "loss", "metrics", "metrics_sha256"}
    if objective is not None:
        expected_keys.add("objective")
    clean: list[Mapping[str, Any]] = []
    for index, raw in enumerate(updates):
        update = _mapping(raw, f"{label} update {index}")
        _exact_keys(update, expected_keys, f"{label} update {index}")
        if _integer(update["index"], f"{label} update index") != index:
            raise ValueError(f"{label} update indices must be contiguous")
        normalize_continuation_update_loss(
            update["loss"], f"{label} update {index} loss")
        if objective is not None and update["objective"] != objective:
            raise ValueError(
                f"{label} update {index} objective must be {objective!r}")
        metrics = _mapping(update["metrics"], f"{label} update {index} metrics")
        present_reserved = reserved_metric_keys.intersection(metrics)
        if present_reserved:
            raise ValueError(
                f"{label} update {index} contains reserved metric keys: "
                f"{sorted(present_reserved)}")
        for key, metric in metrics.items():
            _text(key, f"{label} update {index} metric key")
            _validate_normalized_metric(
                metric, f"{label} update {index} metric {key}")
        if _sha256(
            update["metrics_sha256"], f"{label} update {index} metric digest"
        ) != canonical_json_sha256(metrics):
            raise ValueError(f"{label} update {index} metric digest mismatch")
        clean.append(update)
    if _sha256(digest, f"{label} updates digest") != canonical_json_sha256(
        updates
    ):
        raise ValueError(f"{label} updates digest mismatch")
    return clean


def _validate_parent(value: object, label: str) -> Mapping[str, Any]:
    parent = _mapping(value, f"{label} parent")
    _exact_keys(
        parent, {"checkpoint_sha256", "sidecar_sha256"}, f"{label} parent")
    _sha256(parent["checkpoint_sha256"], f"{label} parent checkpoint")
    _sha256(parent["sidecar_sha256"], f"{label} parent sidecar")
    return parent


def _validate_milestone_runtime(
    value: object, *, label: str, autocast: bool,
) -> Mapping[str, Any]:
    runtime = _mapping(value, label)
    expected = {
        "device", "python_version", "torch_version",
        "requested_deterministic_algorithms", "deterministic_algorithms",
        "cudnn_benchmark", "cudnn_deterministic",
    }
    if autocast:
        expected.add("autocast_enabled")
    _exact_keys(runtime, expected, label)
    for field in ("device", "python_version", "torch_version"):
        _text(runtime[field], f"{label} {field}")
    for field in expected - {"device", "python_version", "torch_version"}:
        _boolean(runtime[field], f"{label} {field}")
    if runtime["cudnn_benchmark"] is not False:
        raise ValueError(f"{label} cudnn_benchmark must be false")
    if runtime["cudnn_deterministic"] is not True:
        raise ValueError(f"{label} cudnn_deterministic must be true")
    if (
        runtime["requested_deterministic_algorithms"] is True
        and runtime["deterministic_algorithms"] is not True
    ):
        raise ValueError(
            f"{label} requested deterministic algorithms require "
            "deterministic_algorithms=true")
    return runtime


def _validate_milestone_loss(value: object, label: str) -> None:
    loss = _mapping(value, label)
    _exact_keys(loss, {
        "name", "alpha", "num_groups", "doxastele_alpha", "alpha_diff",
        "sync_metrics", "gradient_clip_norm", "response_only_labels",
    }, label)
    if loss["name"] != "SFTGOLoss":
        raise ValueError(f"{label} name mismatch")
    _require_fixed_number(loss["alpha"], 0.5, f"{label} alpha")
    num_groups = _integer(
        loss["num_groups"], f"{label} num_groups", minimum=1)
    if num_groups != MILESTONE1_SFT_NUM_GROUPS:
        raise ValueError(
            f"{label} num_groups must equal {MILESTONE1_SFT_NUM_GROUPS}")
    _require_fixed_number(loss["doxastele_alpha"], 0.3, f"{label} doxastele")
    _nonnegative_finite(loss["alpha_diff"], f"{label} alpha_diff")
    if loss["sync_metrics"] is not False:
        raise ValueError(f"{label} sync_metrics must be false")
    _require_fixed_number(
        loss["gradient_clip_norm"], 1.0, f"{label} gradient clip")
    if loss["response_only_labels"] is not True:
        raise ValueError(f"{label} must use response-only labels")


def validate_scaled_batch_geometry_binding(
    execution: Mapping[Any, Any],
    run_config: Mapping[str, Any],
) -> dict[str, bool]:
    """Join scaled observation batch geometry to authenticated run config."""
    scaled_execution = _mapping(execution, "milestone1 scaled execution")
    scaled_run_config = _mapping(
        run_config, "milestone1 authenticated run_config")
    requested_epochs = _integer(
        scaled_execution.get("requested_epochs"),
        "milestone1 requested_epochs",
        minimum=1,
    )
    run_config_epochs = _integer(
        scaled_run_config.get("epochs"),
        "milestone1 run_config epochs",
        minimum=1,
    )
    if requested_epochs != run_config_epochs:
        raise ValueError(
            "milestone1 requested_epochs does not match run_config epochs")
    batch_size = _integer(
        scaled_execution.get("batch_size"),
        "milestone1 batch_size",
        minimum=1,
    )
    run_config_batch_size = _integer(
        scaled_run_config.get("batch_size"),
        "milestone1 run_config batch_size",
        minimum=1,
    )
    if batch_size != run_config_batch_size:
        raise ValueError(
            "milestone1 batch_size does not match run_config batch_size")
    return {
        "batch_geometry_run_config_bound": True,
        "requested_epochs_run_config_bound": True,
        "batch_size_run_config_bound": True,
    }


def _canonical_device_alias(value: object, label: str) -> str:
    raw = _text(value, label)
    try:
        device = torch.device(raw)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid Torch device") from exc
    if device.type == "cuda":
        index = 0 if device.index is None else int(device.index)
        return f"cuda:{index}"
    if device.type in {"cpu", "mps"}:
        return device.type
    return str(device)


def validate_evolved_cuda_seed_device_binding(
    device: object,
    cuda_seed_all: object,
) -> None:
    """Reject evolved CUDA execution without the producer's CUDA seed posture."""
    canonical_device = _canonical_device_alias(
        device, "Evolved execution device")
    seeded = _boolean(
        cuda_seed_all, "Evolved execution cuda_seed_all")
    if canonical_device.startswith("cuda:") and not seeded:
        raise ValueError(
            "Evolved CUDA execution requires cuda_seed_all=true")


def validate_evolved_deterministic_execution_posture(
    execution: object,
) -> None:
    """Reject an evolved deterministic request with contradictory effects."""
    posture = _mapping(execution, "Evolved execution")
    requested_deterministic = _boolean(
        posture.get("requested_deterministic"),
        "Evolved requested deterministic",
    )
    deterministic_algorithms = _boolean(
        posture.get("deterministic_algorithms"),
        "Evolved deterministic algorithms",
    )
    cublas_workspace_config = posture.get("cublas_workspace_config")
    if (
        cublas_workspace_config is not None
        and not isinstance(cublas_workspace_config, str)
    ):
        raise ValueError(
            "Evolved CUBLAS workspace posture must be text or null")
    cudnn_benchmark = _boolean(
        posture.get("cudnn_benchmark"), "Evolved cudnn benchmark")
    if requested_deterministic and (
        not deterministic_algorithms
        or cublas_workspace_config != ":4096:8"
        or cudnn_benchmark
    ):
        raise ValueError(
            "Evolved deterministic execution posture is contradictory")


def _milestone_segment_runtimes(
    observation: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    segments = observation.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("milestone1 segments must be a nonempty list")
    runtimes = []
    for index, segment in enumerate(segments):
        segment_mapping = _mapping(segment, f"milestone1 segment {index}")
        runtimes.append(_mapping(
            segment_mapping.get("runtime"),
            f"milestone1 segment {index} runtime",
        ))
    return runtimes


def _validate_milestone_segment_update_epoch_ownership(
    observation: Mapping[str, Any],
) -> None:
    updates = observation.get("updates")
    if not isinstance(updates, list):
        raise ValueError("milestone1 updates must be a list")
    segments = observation.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("milestone1 segments must be a nonempty list")
    for segment_index, raw_segment in enumerate(segments):
        segment = _mapping(
            raw_segment, f"milestone1 segment {segment_index}")
        start_epoch = _integer(
            segment.get("start_epoch"),
            f"milestone1 segment {segment_index} start_epoch",
        )
        end_epoch = _integer(
            segment.get("end_epoch"),
            f"milestone1 segment {segment_index} end_epoch",
            minimum=1,
        )
        update_start = _integer(
            segment.get("update_start_index"),
            f"milestone1 segment {segment_index} update_start_index",
        )
        update_end = _integer(
            segment.get("update_end_index"),
            f"milestone1 segment {segment_index} update_end_index",
            minimum=1,
        )
        expected_epoch = start_epoch + 1
        previous_epoch: int | None = None
        for update_index, raw_update in enumerate(
            updates[update_start:update_end], start=update_start,
        ):
            update = _mapping(
                raw_update, f"milestone1 update {update_index}")
            epoch = _integer(
                update.get("epoch"),
                f"milestone1 update {update_index} epoch",
                minimum=1,
            )
            if epoch == previous_epoch:
                continue
            if epoch != expected_epoch:
                raise ValueError(
                    f"milestone-1 segment {segment_index} update epochs "
                    f"must cover exactly {start_epoch + 1}..{end_epoch}")
            previous_epoch = epoch
            expected_epoch += 1
        if expected_epoch != end_epoch + 1:
            raise ValueError(
                f"milestone-1 segment {segment_index} update epochs must "
                f"cover exactly {start_epoch + 1}..{end_epoch}")


def _validate_milestone_synthetic_segment_topology(
    observation: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> None:
    epochs = _integer(
        execution.get("epochs"),
        "milestone1 synthetic epochs",
        minimum=1,
    )
    update_count = _integer(
        observation.get("update_count"),
        "milestone1 synthetic update_count",
        minimum=1,
    )
    segments = observation.get("segments")
    if (
        epochs != MILESTONE1_SYNTHETIC_EPOCHS
        or not isinstance(segments, list)
        or len(segments) != 1
    ):
        raise ValueError(
            "milestone-1 synthetic observation requires exactly one fresh "
            "0->1 segment")
    segment = _mapping(segments[0], "milestone1 synthetic segment")
    if (
        segment.get("kind") != "fresh"
        or _integer(segment.get("start_epoch"), "synthetic start_epoch") != 0
        or _integer(
            segment.get("end_epoch"), "synthetic end_epoch", minimum=1,
        ) != MILESTONE1_SYNTHETIC_EPOCHS
        or _integer(segment.get("start_step"), "synthetic start_step") != 0
        or _integer(
            segment.get("end_step"), "synthetic end_step", minimum=1,
        ) != update_count
        or _integer(
            segment.get("update_start_index"),
            "synthetic update_start_index",
        ) != 0
        or _integer(
            segment.get("update_end_index"),
            "synthetic update_end_index",
            minimum=1,
        ) != update_count
    ):
        raise ValueError(
            "milestone-1 synthetic observation requires exactly one fresh "
            "0->1 segment")


def _bind_requested_runtime(
    observation: Mapping[str, Any],
    run_config: Mapping[str, Any],
    *,
    execution_runtime: Mapping[str, Any] | None,
) -> None:
    run_device = _canonical_device_alias(
        run_config.get("device"), "milestone1 run_config device")
    requested_determinism = _boolean(
        run_config.get("deterministic_algorithms"),
        "milestone1 run_config deterministic_algorithms",
    )
    runtimes: list[tuple[str, Mapping[str, Any]]] = []
    if execution_runtime is not None:
        runtimes.append(("execution", execution_runtime))
    for index, raw_runtime in enumerate(_milestone_segment_runtimes(observation)):
        runtimes.append((
            f"segment {index}",
            _mapping(raw_runtime, f"milestone1 segment {index} runtime"),
        ))
    for runtime_label, runtime in runtimes:
        runtime_device = _canonical_device_alias(
            runtime.get("device"),
            f"milestone1 {runtime_label} runtime device",
        )
        if run_device != runtime_device:
            raise ValueError(
                "milestone1 run_config device does not match runtime device")
        runtime_requested = _boolean(
            runtime.get("requested_deterministic_algorithms"),
            f"milestone1 {runtime_label} requested deterministic algorithms",
        )
        if requested_determinism != runtime_requested:
            raise ValueError(
                "milestone1 run_config deterministic_algorithms does not "
                "match requested deterministic algorithms")


def validate_scaled_initialization_run_config_binding(
    initialization: object,
    run_config: Mapping[str, Any],
) -> dict[str, bool | int]:
    """Join scaled initialization identity to its duplicated run-config fields."""
    scaled_initialization = _mapping(
        initialization, "milestone1 scaled initialization")
    _exact_keys(
        scaled_initialization,
        {"mode", "checkpoint_sha256", "sidecar_sha256"},
        "milestone1 scaled initialization",
    )
    milestone_run_config = _mapping(
        run_config, "milestone1 authenticated run_config")
    mode = _text(
        scaled_initialization.get("mode"),
        "milestone1 scaled initialization mode",
    )
    fields_present = tuple(
        field in milestone_run_config
        for field in SCALED_INITIALIZATION_RUN_CONFIG_FIELDS
    )
    binding = {
        "initialization_run_config_field_presence_bound": True,
        "initialization_run_config_field_count": len(
            SCALED_INITIALIZATION_RUN_CONFIG_FIELDS),
        "initialization_run_config_fields_present": all(fields_present),
        "initialization_run_config_digests_bound": False,
    }

    if mode == "scratch":
        if any(fields_present):
            raise ValueError(
                "milestone1 scratch initialization run_config must omit "
                "initialization digest fields")
        if (
            scaled_initialization.get("checkpoint_sha256") is not None
            or scaled_initialization.get("sidecar_sha256") is not None
        ):
            raise ValueError(
                "milestone1 scratch initialization cannot name parent digests")
        return binding

    if mode != "warm_start":
        raise ValueError("milestone1 scaled initialization mode is invalid")
    if not all(fields_present):
        raise ValueError(
            "milestone1 warm-start initialization run_config requires both "
            "initialization digest fields")

    observed_checkpoint = _sha256(
        scaled_initialization.get("checkpoint_sha256"),
        "milestone1 warm-start initialization checkpoint digest",
    )
    observed_sidecar = _sha256(
        scaled_initialization.get("sidecar_sha256"),
        "milestone1 warm-start initialization sidecar digest",
    )
    run_checkpoint = _sha256(
        milestone_run_config.get("init_checkpoint_sha256"),
        "milestone1 run_config initialization checkpoint digest",
    )
    run_sidecar = _sha256(
        milestone_run_config.get("init_checkpoint_training_state_sha256"),
        "milestone1 run_config initialization sidecar digest",
    )
    if run_checkpoint != observed_checkpoint:
        raise ValueError(
            "milestone1 run_config initialization checkpoint digest does not "
            "match observation")
    if run_sidecar != observed_sidecar:
        raise ValueError(
            "milestone1 run_config initialization sidecar digest does not "
            "match observation")
    binding["initialization_run_config_digests_bound"] = True
    return binding


def validate_milestone_run_config_binding(
    observation: Mapping[str, Any],
    run_config: Mapping[str, Any],
) -> dict[str, bool | int]:
    """Join duplicated milestone producer declarations without coercion."""
    milestone_observation = _mapping(
        observation, "milestone1 stage observation")
    milestone_run_config = _mapping(
        run_config, "milestone1 authenticated run_config")
    producer = milestone_observation.get("producer")
    execution = _mapping(
        milestone_observation.get("execution"), "milestone1 execution")
    settings = _mapping(
        milestone_observation.get("settings"), "milestone1 settings")

    if producer == "train_synthetic_weights":
        initialization = _mapping(
            milestone_observation.get("initialization"),
            "milestone1 initialization",
        )
        run_mode = _text(
            milestone_run_config.get("mode"),
            "milestone1 run_config mode",
        )
        initialization_mode = _text(
            initialization.get("mode"), "milestone1 initialization mode")
        if run_mode != initialization_mode:
            raise ValueError(
                "milestone1 run_config mode does not match initialization "
                "mode")

        run_batch_size = _integer(
            milestone_run_config.get("batch_size"),
            "milestone1 run_config batch_size",
            minimum=1,
        )
        execution_batch_size = _integer(
            execution.get("batch_size"),
            "milestone1 execution batch_size",
            minimum=1,
        )
        if run_batch_size != execution_batch_size:
            raise ValueError(
                "milestone1 run_config batch_size does not match execution "
                "batch_size")

        loss = _mapping(settings.get("loss"), "milestone1 synthetic loss")
        run_alpha_diff = _nonnegative_finite(
            milestone_run_config.get("alpha_diff"),
            "milestone1 run_config alpha_diff",
        )
        loss_alpha_diff = _nonnegative_finite(
            loss.get("alpha_diff"), "milestone1 loss alpha_diff")
        if run_alpha_diff != loss_alpha_diff:
            raise ValueError(
                "milestone1 run_config alpha_diff does not match loss "
                "alpha_diff")

        run_allow_truncation = _boolean(
            milestone_run_config.get("allow_truncation"),
            "milestone1 run_config allow_truncation",
        )
        execution_allow_truncation = _boolean(
            execution.get("allow_truncation"),
            "milestone1 execution allow_truncation",
        )
        if run_allow_truncation != execution_allow_truncation:
            raise ValueError(
                "milestone1 run_config allow_truncation does not match "
                "execution allow_truncation")

        _bind_requested_runtime(
            milestone_observation,
            milestone_run_config,
            execution_runtime=execution,
        )
        return {
            "milestone_run_config_semantics_bound": True,
            "milestone_run_config_bound_field_count": 6,
            "initialization_mode_run_config_bound": True,
            "batch_size_run_config_bound": True,
            "loss_alpha_diff_run_config_bound": True,
            "allow_truncation_run_config_bound": True,
            "requested_determinism_run_config_bound": True,
            "device_run_config_bound": True,
        }

    if producer != "train_scaled":
        raise ValueError("milestone1 producer is invalid")
    initialization_binding = validate_scaled_initialization_run_config_binding(
        _mapping(
            milestone_observation.get("initialization"),
            "milestone1 scaled initialization",
        ),
        milestone_run_config,
    )
    binding: dict[str, bool | int] = {
        **validate_scaled_batch_geometry_binding(execution, milestone_run_config),
        **initialization_binding,
        "milestone_run_config_semantics_bound": True,
        "milestone_run_config_bound_field_count": (
            13
            if initialization_binding[
                "initialization_run_config_fields_present"]
            else 11
        ),
    }
    optimizer = _mapping(
        settings.get("optimizer"), "milestone1 scaled optimizer")
    run_learning_rate = _positive_finite(
        milestone_run_config.get("lr"), "milestone1 run_config lr")
    optimizer_learning_rate = _positive_finite(
        optimizer.get("base_learning_rate"),
        "milestone1 optimizer learning rate",
    )
    if run_learning_rate != optimizer_learning_rate:
        raise ValueError(
            "milestone1 run_config lr does not match optimizer learning rate")

    precision = _mapping(
        settings.get("precision"), "milestone1 scaled precision")
    run_bf16 = _boolean(
        milestone_run_config.get("bf16"), "milestone1 run_config bf16")
    precision_bf16 = _boolean(
        precision.get("bf16_requested"), "milestone1 precision request")
    if run_bf16 != precision_bf16:
        raise ValueError(
            "milestone1 run_config bf16 does not match precision request")

    run_pre_shuffle = _boolean(
        milestone_run_config.get("pre_shuffle_rows"),
        "milestone1 run_config pre_shuffle_rows",
    )
    execution_pre_shuffle = _boolean(
        execution.get("pre_shuffle_rows"),
        "milestone1 execution pre_shuffle_rows",
    )
    if run_pre_shuffle != execution_pre_shuffle:
        raise ValueError(
            "milestone1 run_config pre_shuffle_rows does not match execution "
            "pre_shuffle_rows")

    loss = _mapping(settings.get("loss"), "milestone1 scaled loss")
    run_alpha_diff = _nonnegative_finite(
        milestone_run_config.get("alpha_diff"),
        "milestone1 run_config alpha_diff",
    )
    loss_alpha_diff = _nonnegative_finite(
        loss.get("alpha_diff"), "milestone1 loss alpha_diff")
    if run_alpha_diff != loss_alpha_diff:
        raise ValueError(
            "milestone1 run_config alpha_diff does not match loss alpha_diff")

    active_prefix = _mapping(
        settings.get("active_prefix"), "milestone1 active prefix")
    run_active_prefix_training = _boolean(
        milestone_run_config.get("active_prefix_training"),
        "milestone1 run_config active_prefix_training",
    )
    active_prefix_enabled = _boolean(
        active_prefix.get("enabled"), "milestone1 active-prefix enabled")
    if run_active_prefix_training != active_prefix_enabled:
        raise ValueError(
            "milestone1 run_config active_prefix_training does not match "
            "active-prefix enabled")
    run_active_prefix_mode = _text(
        milestone_run_config.get("active_prefix_mode"),
        "milestone1 run_config active_prefix_mode",
    )
    active_prefix_mode = _text(
        active_prefix.get("mode"), "milestone1 active-prefix settings mode")
    if run_active_prefix_mode != active_prefix_mode:
        raise ValueError(
            "milestone1 run_config active_prefix_mode does not match "
            "active-prefix settings mode")
    if active_prefix_mode != ACTIVE_PREFIX_TRAINING_MODE:
        raise ValueError(
            "milestone1 active-prefix mode "
            f"{active_prefix_mode!r} is unsupported; expected "
            f"{ACTIVE_PREFIX_TRAINING_MODE!r}"
        )
    run_active_prefix_quantum = _integer(
        milestone_run_config.get("active_prefix_quantum"),
        "milestone1 run_config active_prefix_quantum",
        minimum=1,
    )
    active_prefix_quantum = _integer(
        active_prefix.get("quantum"),
        "milestone1 active-prefix settings quantum",
        minimum=1,
    )
    if run_active_prefix_quantum != active_prefix_quantum:
        raise ValueError(
            "milestone1 run_config active_prefix_quantum does not match "
            "active-prefix settings quantum")

    _bind_requested_runtime(
        milestone_observation,
        milestone_run_config,
        execution_runtime=None,
    )
    binding.update({
        "optimizer_learning_rate_run_config_bound": True,
        "bf16_request_run_config_bound": True,
        "pre_shuffle_rows_run_config_bound": True,
        "loss_alpha_diff_run_config_bound": True,
        "requested_determinism_run_config_bound": True,
        "device_run_config_bound": True,
        "active_prefix_run_config_bound": True,
    })
    return binding


def _join_integer(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> None:
    declared = _integer(
        run_config.get(field),
        f"{label} run_config {field}",
        minimum=minimum,
        maximum=maximum,
    )
    observed_integer = _integer(
        observed,
        f"{label} observation for {field}",
        minimum=minimum,
        maximum=maximum,
    )
    if declared != observed_integer:
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_number(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
    *,
    positive: bool = False,
) -> None:
    normalize = _positive_finite if positive else _finite
    declared = normalize(run_config.get(field), f"{label} run_config {field}")
    observed_number = normalize(
        observed, f"{label} observation for {field}")
    if declared != observed_number:
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_boolean(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
) -> None:
    declared = _boolean(
        run_config.get(field), f"{label} run_config {field}")
    observed_boolean = _boolean(
        observed, f"{label} observation for {field}")
    if declared is not observed_boolean:
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_text(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
) -> None:
    declared = _text(run_config.get(field), f"{label} run_config {field}")
    observed_text = _text(observed, f"{label} observation for {field}")
    if declared != observed_text:
        if field == "reasoning_format":
            raise ValueError(
                f"{label} observation reasoning format mismatch with "
                "run_config reasoning_format")
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_reasoning_format(
    run_config: Mapping[str, Any],
    observed: object,
    label: str,
) -> None:
    declared = _supported_reasoning_format(
        run_config.get("reasoning_format"),
        f"{label} run_config reasoning_format",
    )
    observed_format = _supported_reasoning_format(
        observed,
        f"{label} observation reasoning_format",
    )
    if declared != observed_format:
        raise ValueError(
            f"{label} run_config reasoning_format does not match observation")


def _join_optional_text(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
) -> None:
    declared = run_config.get(field)
    if declared is not None:
        declared = _text(declared, f"{label} run_config {field}")
    observed_text = observed
    if observed_text is not None:
        observed_text = _text(
            observed_text, f"{label} observation for {field}")
    if declared != observed_text:
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_sha256(
    run_config: Mapping[str, Any],
    field: str,
    observed: object,
    label: str,
) -> None:
    declared = _sha256(
        run_config.get(field), f"{label} run_config {field}")
    observed_digest = _sha256(
        observed, f"{label} observation for {field}")
    if declared != observed_digest:
        raise ValueError(
            f"{label} run_config {field} does not match observation")


def _join_device(
    run_config: Mapping[str, Any],
    observed: object,
    label: str,
) -> None:
    declared = _canonical_device_alias(
        run_config.get("device"), f"{label} run_config device")
    observed_device = _canonical_device_alias(
        observed, f"{label} observation for device")
    if declared != observed_device:
        raise ValueError(
            f"{label} run_config device does not match observation")


def _evolved_observation_source_projections(
    value: object,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(
            "Evolved observation sources must contain exactly two entries")
    source_projection: list[dict[str, Any]] = []
    component_projection: list[dict[str, Any]] = []
    for index, expected_role in enumerate(("strict_c", "english")):
        source = _mapping(value[index], f"Evolved observation source {index}")
        _exact_keys(source, {
            "role", "source_sha256", "converted_jsonl_sha256",
            "converted_row_count",
        }, f"Evolved observation source {index}")
        if source["role"] != expected_role:
            raise ValueError("Evolved observation source roles or order mismatch")
        source_projection.append({
            "role": expected_role,
            "sha256": _sha256(
                source["source_sha256"],
                f"Evolved observation source {index} digest",
            ),
        })
        component_projection.append({
            "role": expected_role,
            "sha256": _sha256(
                source["converted_jsonl_sha256"],
                f"Evolved observation component {index} digest",
            ),
            "rows": _integer(
                source["converted_row_count"],
                f"Evolved observation component {index} rows",
                minimum=1,
            ),
        })
    return source_projection, component_projection


def _evolved_run_source_projection(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(
            "Evolved run_config source_inputs must contain exactly two entries")
    projection: list[dict[str, Any]] = []
    for index, expected_role in enumerate(("strict_c", "english")):
        source = _mapping(value[index], f"Evolved run_config source_inputs {index}")
        _exact_keys(
            source, {"role", "path", "sha256"},
            f"Evolved run_config source_inputs {index}")
        if source["role"] != expected_role:
            raise ValueError(
                "Evolved run_config source_inputs roles or order mismatch")
        _text(source["path"], f"Evolved run_config source_inputs {index} path")
        projection.append({
            "role": expected_role,
            "sha256": _sha256(
                source["sha256"],
                f"Evolved run_config source_inputs {index} digest",
            ),
        })
    return projection


def _evolved_run_component_projection(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(
            "Evolved run_config component_jsonl must contain exactly two entries")
    projection: list[dict[str, Any]] = []
    for index, expected_role in enumerate(("strict_c", "english")):
        component = _mapping(
            value[index], f"Evolved run_config component_jsonl {index}")
        _exact_keys(
            component, {"role", "path", "sha256", "rows"},
            f"Evolved run_config component_jsonl {index}")
        if component["role"] != expected_role:
            raise ValueError(
                "Evolved run_config component_jsonl roles or order mismatch")
        _text(
            component["path"],
            f"Evolved run_config component_jsonl {index} path",
        )
        projection.append({
            "role": expected_role,
            "sha256": _sha256(
                component["sha256"],
                f"Evolved run_config component_jsonl {index} digest",
            ),
            "rows": _integer(
                component["rows"],
                f"Evolved run_config component_jsonl {index} rows",
                minimum=1,
            ),
        })
    return projection


def _evolved_preference_projection(
    value: object,
    *,
    run_config: bool,
) -> list[dict[str, Any]]:
    label = "Evolved run_config preference_inputs" if run_config else (
        "Evolved observation preference_inputs")
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    projection: list[dict[str, Any]] = []
    for index, raw in enumerate(value):
        item = _mapping(raw, f"{label} {index}")
        base_keys = {"role", "sha256", "pairs"}
        manifest_keys = {"manifest_sha256", "manifest_schema_version"}
        path_keys = {"path"} if run_config else set()
        manifest_path_keys = {"manifest_path"} if run_config else set()
        allowed = {
            frozenset(base_keys | path_keys),
            frozenset(base_keys | path_keys | manifest_keys | manifest_path_keys),
        }
        if frozenset(item) not in allowed:
            raise ValueError(f"{label} {index} keys mismatch")
        role = item.get("role")
        if role not in {"default", "extra"}:
            raise ValueError(f"{label} {index} role is invalid")
        if run_config:
            _text(item.get("path"), f"{label} {index} path")
        normalized: dict[str, Any] = {
            "role": role,
            "sha256": _sha256(
                item.get("sha256"), f"{label} {index} digest"),
            "pairs": _integer(
                item.get("pairs"), f"{label} {index} pairs", minimum=1),
        }
        if "manifest_sha256" in item:
            if run_config:
                _text(
                    item.get("manifest_path"),
                    f"{label} {index} manifest path",
                )
            normalized.update({
                "manifest_sha256": _sha256(
                    item["manifest_sha256"],
                    f"{label} {index} manifest digest",
                ),
                "manifest_schema_version": _integer(
                    item["manifest_schema_version"],
                    f"{label} {index} manifest schema",
                    minimum=1,
                ),
            })
        projection.append(normalized)
    return projection


def validate_evolved_preference_posture(
    preferences: object,
    posture: object,
) -> None:
    """Bind evolved preference roles and manifest presence to one posture."""
    label = "Evolved preference posture"
    if not isinstance(preferences, list):
        raise ValueError(f"{label} inputs must be a list")
    if not isinstance(posture, str) or posture not in {
        "omitted_phase5_control",
        "prebuilt_manifest_bound",
        "materialized_from_evolved_source",
    }:
        raise ValueError(f"{label} is invalid")
    if posture == "omitted_phase5_control":
        if preferences:
            raise ValueError(
                f"{label} control must omit all preference inputs")
        return
    if not preferences:
        raise ValueError(f"{label} treatment requires a default input")

    seen_digests: set[str] = set()
    for index, raw in enumerate(preferences):
        preference = _mapping(raw, f"Evolved preference input {index}")
        role = preference.get("role")
        expected_role = "default" if index == 0 else "extra"
        if role != expected_role:
            raise ValueError(
                f"Evolved preference input {index} must have role "
                f"{expected_role!r}")
        digest = _sha256(
            preference.get("sha256"),
            f"Evolved preference input {index} digest",
        )
        if digest in seen_digests:
            raise ValueError(
                "Evolved preference input digests must be distinct")
        seen_digests.add(digest)

        has_manifest_digest = "manifest_sha256" in preference
        has_manifest_schema = "manifest_schema_version" in preference
        if has_manifest_digest != has_manifest_schema:
            raise ValueError(
                f"Evolved preference input {index} manifest fields must "
                "be present together")
        has_manifest = has_manifest_digest and has_manifest_schema
        if has_manifest:
            _sha256(
                preference["manifest_sha256"],
                f"Evolved preference input {index} manifest digest",
            )
            _integer(
                preference["manifest_schema_version"],
                f"Evolved preference input {index} manifest schema",
                minimum=1,
            )
        if index > 0 and has_manifest:
            raise ValueError(
                "Evolved preference extra inputs must omit manifest fields")
        if posture == "prebuilt_manifest_bound" and index == 0:
            if not has_manifest:
                raise ValueError(
                    "Evolved preference prebuilt default must bind manifest "
                    "fields")
        elif has_manifest:
            raise ValueError(
                "Evolved preference materialized inputs must omit manifest "
                "fields")


def validate_continuation_run_config_binding(
    stage: str,
    observation: Mapping[str, Any],
    run_config: Mapping[str, Any],
) -> dict[str, bool | int]:
    """Join stable continuation producer settings to one observation."""
    if stage not in {"grpo", "english_continuation", "evolved_continuation"}:
        raise ValueError(f"unsupported continuation run-config stage {stage!r}")
    continuation_observation = _mapping(
        observation, f"{stage} continuation observation")
    continuation_run_config = _mapping(
        run_config, f"{stage} authenticated run_config")
    execution = _mapping(
        continuation_observation.get("execution"), f"{stage} execution")
    validate_continuation_execution_seed_binding(
        execution,
        label={
            "grpo": "GRPO",
            "english_continuation": "English",
            "evolved_continuation": "Evolved",
        }[stage],
        maximum=(
            MAX_GRPO_SCHEDULE_SEED
            if stage == "grpo"
            else MAX_TORCH_SEED
        ),
    )
    if stage == "evolved_continuation":
        validate_evolved_deterministic_execution_posture(execution)

    if stage == "grpo":
        optimizer = _mapping(
            continuation_observation.get("optimizer"), "GRPO optimizer")
        reward = _mapping(
            continuation_observation.get("reward"), "GRPO reward")
        _join_reasoning_format(
            continuation_run_config,
            continuation_observation.get("reasoning_format"),
            "GRPO",
        )
        _join_text(
            continuation_run_config,
            "schedule_algorithm",
            execution.get("schedule_algorithm"),
            "GRPO",
        )
        for field, minimum in (
            ("epochs", 1),
            ("topics_per_epoch", 1),
            ("group_size", 2),
            ("max_new_tokens", 1),
            ("seq_len", 1),
        ):
            _join_integer(
                continuation_run_config,
                field,
                execution.get(field),
                "GRPO",
                minimum=minimum,
            )
        _join_number(
            continuation_run_config,
            "lr",
            optimizer.get("lr"),
            "GRPO",
            positive=True,
        )
        _join_integer(
            continuation_run_config,
            "seed",
            execution.get("seed"),
            "GRPO",
        )
        _join_boolean(
            continuation_run_config,
            "strict_reward",
            reward.get("strict_only"),
            "GRPO",
        )
        _join_device(
            continuation_run_config, execution.get("device"), "GRPO")
        for field in ("deterministic_algorithms", "cudnn_benchmark"):
            _join_boolean(
                continuation_run_config,
                field,
                execution.get(field),
                "GRPO",
            )
        return {
            "continuation_run_config_semantics_bound": True,
            "continuation_run_config_bound_field_count": 13,
            "stage_local_run_config_bound": True,
            "input_artifacts_run_config_bound": False,
            "execution_run_config_bound": True,
            "optimizer_run_config_bound": True,
            "device_run_config_bound": True,
            "reasoning_format_run_config_bound": True,
            "refinement_run_config_bound": False,
        }

    inputs = _mapping(
        continuation_observation.get("inputs"), f"{stage} inputs")
    if stage == "english_continuation":
        optimizer = _mapping(
            continuation_observation.get("optimizer"), "English optimizer")
        loss = _mapping(
            continuation_observation.get("loss"), "English loss")
        _join_sha256(
            continuation_run_config,
            "dataset_json_sha256",
            inputs.get("verified_source_sha256"),
            "English",
        )
        _join_sha256(
            continuation_run_config,
            "jsonl_sha256",
            inputs.get("converted_jsonl_sha256"),
            "English",
        )
        _join_integer(
            continuation_run_config,
            "jsonl_rows",
            inputs.get("converted_row_count"),
            "English",
            minimum=1,
        )
        _join_text(
            continuation_run_config,
            "reasoning_format",
            inputs.get("reasoning_format"),
            "English",
        )
        _join_boolean(
            continuation_run_config,
            "require_verification",
            inputs.get("require_verification"),
            "English",
        )
        _join_integer(
            continuation_run_config,
            "seed",
            execution.get("seed"),
            "English",
            maximum=MAX_TORCH_SEED,
        )
        for field, minimum in (
            ("epochs", 1), ("batch_size", 1), ("seq_len", 1),
            ("shuffle_seed", 0),
        ):
            _join_integer(
                continuation_run_config,
                field,
                execution.get(field),
                "English",
                minimum=minimum,
            )
        _join_number(
            continuation_run_config,
            "alpha_diff",
            loss.get("alpha_diff"),
            "English",
        )
        _join_number(
            continuation_run_config,
            "lr",
            optimizer.get("learning_rate"),
            "English",
            positive=True,
        )
        _join_boolean(
            continuation_run_config,
            "allow_truncation",
            execution.get("allow_truncation"),
            "English",
        )
        _join_device(
            continuation_run_config, execution.get("device"), "English")
        for field in (
            "deterministic_algorithms", "cudnn_benchmark",
            "cudnn_deterministic",
        ):
            _join_boolean(
                continuation_run_config,
                field,
                execution.get(field),
                "English",
            )
        validate_continuation_update_capacity(
            continuation_observation.get("updates"),
            continuation_observation.get("update_count"),
            inputs.get("converted_row_count"),
            label="English SFT",
            epochs=execution.get("epochs"),
            batch_size=execution.get("batch_size"),
        )
        return {
            "continuation_run_config_semantics_bound": True,
            "continuation_run_config_bound_field_count": 17,
            "stage_local_run_config_bound": True,
            "input_artifacts_run_config_bound": True,
            "execution_run_config_bound": True,
            "optimizer_run_config_bound": True,
            "device_run_config_bound": True,
            "refinement_run_config_bound": False,
        }

    source_projection, component_projection = (
        _evolved_observation_source_projections(inputs.get("sources")))
    if _evolved_run_source_projection(
        continuation_run_config.get("source_inputs")
    ) != source_projection:
        raise ValueError(
            "Evolved run_config source_inputs do not match observation")
    if _evolved_run_component_projection(
        continuation_run_config.get("component_jsonl")
    ) != component_projection:
        raise ValueError(
            "Evolved run_config component_jsonl do not match observation")
    _join_sha256(
        continuation_run_config,
        "jsonl_sha256",
        inputs.get("combined_jsonl_sha256"),
        "Evolved",
    )
    _join_integer(
        continuation_run_config,
        "jsonl_rows",
        inputs.get("combined_row_count"),
        "Evolved",
        minimum=1,
    )
    combined_rows = _integer(
        inputs.get("combined_row_count"),
        "Evolved observation combined row count",
        minimum=1,
    )
    if combined_rows != sum(item["rows"] for item in component_projection):
        raise ValueError(
            "Evolved combined row count does not match components")
    run_preferences = _evolved_preference_projection(
        continuation_run_config.get("preference_inputs"), run_config=True)
    observed_preferences = _evolved_preference_projection(
        inputs.get("preference_inputs"), run_config=False)
    if run_preferences != observed_preferences:
        raise ValueError(
            "Evolved run_config preference_inputs do not match observation")
    _join_integer(
        continuation_run_config,
        "preference_pair_count",
        inputs.get("preference_pair_count"),
        "Evolved",
    )
    preference_pair_count = _integer(
        inputs.get("preference_pair_count"),
        "Evolved observation preference pair count",
    )
    if preference_pair_count != sum(
        item["pairs"] for item in observed_preferences
    ):
        raise ValueError("Evolved preference pair count mismatch")
    refinement = _mapping(
        continuation_observation.get("refinement"), "Evolved refinement")
    _join_integer(
        continuation_run_config,
        "preference_update_count",
        refinement.get("update_count"),
        "Evolved",
    )
    _join_text(
        continuation_run_config,
        "default_preference_posture",
        inputs.get("default_preference_posture"),
        "Evolved",
    )
    preference_posture = inputs.get("default_preference_posture")
    validate_evolved_preference_posture(
        observed_preferences, preference_posture)
    _join_text(
        continuation_run_config,
        "reasoning_format",
        inputs.get("reasoning_format"),
        "Evolved",
    )
    _join_boolean(
        continuation_run_config,
        "require_verification",
        inputs.get("require_verification"),
        "Evolved",
    )
    _join_integer(
        continuation_run_config,
        "training_seed",
        execution.get("seed"),
        "Evolved",
        maximum=MAX_TORCH_SEED,
    )
    sft = _mapping(
        continuation_observation.get("sft"), "Evolved SFT")
    sft_settings = _mapping(sft.get("settings"), "Evolved SFT settings")
    sft_loss = _mapping(sft_settings.get("loss"), "Evolved SFT loss")
    sft_optimizer = _mapping(
        sft_settings.get("optimizer"), "Evolved SFT optimizer")
    for field, minimum in (
        ("epochs", 1), ("batch_size", 1), ("seq_len", 1),
        ("shuffle_seed", 0),
    ):
        _join_integer(
            continuation_run_config,
            field,
            sft_settings.get(field),
            "Evolved",
            minimum=minimum,
        )
    _join_number(
        continuation_run_config,
        "alpha_diff",
        sft_loss.get("alpha_diff"),
        "Evolved",
    )
    _join_number(
        continuation_run_config,
        "lr",
        sft_optimizer.get("learning_rate"),
        "Evolved",
        positive=True,
    )
    _join_boolean(
        continuation_run_config,
        "allow_truncation",
        sft_settings.get("allow_truncation"),
        "Evolved",
    )
    validate_evolved_cuda_seed_device_binding(
        execution.get("device"), execution.get("cuda_seed_all"))
    _join_device(
        continuation_run_config, execution.get("device"), "Evolved")
    _join_boolean(
        continuation_run_config,
        "cuda_seed_all",
        execution.get("cuda_seed_all"),
        "Evolved",
    )
    _join_boolean(
        continuation_run_config,
        "deterministic_algorithms",
        execution.get("requested_deterministic"),
        "Evolved",
    )
    _join_optional_text(
        continuation_run_config,
        "cublas_workspace_config",
        execution.get("cublas_workspace_config"),
        "Evolved",
    )
    for field in ("cudnn_benchmark", "cudnn_deterministic"):
        _join_boolean(
            continuation_run_config,
            field,
            execution.get(field),
            "Evolved",
        )
    validate_continuation_update_capacity(
        sft.get("updates"),
        sft.get("update_count"),
        inputs.get("combined_row_count"),
        label="Evolved SFT",
        epochs=sft_settings.get("epochs"),
        batch_size=sft_settings.get("batch_size"),
    )
    validate_continuation_update_capacity(
        refinement.get("updates"),
        refinement.get("update_count"),
        inputs.get("preference_pair_count"),
        label="Evolved refinement",
    )

    refinement_enabled = _boolean(
        refinement.get("enabled"), "Evolved refinement enabled")
    refinement_fields = set(EVOLVED_REFINEMENT_RUN_CONFIG_FIELDS)
    present_refinement_fields = {
        field for field in refinement_fields
        if field in continuation_run_config
    }
    if refinement_enabled:
        if present_refinement_fields != refinement_fields:
            missing = sorted(refinement_fields - present_refinement_fields)
            raise ValueError(
                "Evolved treatment run_config requires refinement fields: "
                f"missing={missing}"
            )
    elif present_refinement_fields:
        raise ValueError(
            "Evolved control run_config must omit refinement fields: "
            f"present={sorted(present_refinement_fields)}"
        )
    field_count = 24
    if refinement_enabled:
        refinement_settings = _mapping(
            refinement.get("settings"), "Evolved refinement settings")
        refinement_loss = _mapping(
            refinement_settings.get("loss"), "Evolved refinement loss")
        _join_integer(
            continuation_run_config,
            "refinement_seq_len",
            refinement_settings.get("seq_len"),
            "Evolved",
            minimum=1,
        )
        _join_text(
            continuation_run_config,
            "refinement_objective",
            refinement.get("objective"),
            "Evolved",
        )
        _join_number(
            continuation_run_config,
            "refinement_beta",
            refinement_loss.get("beta"),
            "Evolved",
            positive=True,
        )
        _join_number(
            continuation_run_config,
            "refinement_alpha_diff",
            refinement_settings.get("alpha_diff"),
            "Evolved",
        )
        _join_integer(
            continuation_run_config,
            "refinement_shuffle_seed",
            refinement_settings.get("shuffle_seed"),
            "Evolved",
        )
        field_count += 5
    return {
        "continuation_run_config_semantics_bound": True,
        "continuation_run_config_bound_field_count": field_count,
        "stage_local_run_config_bound": True,
        "input_artifacts_run_config_bound": True,
        "execution_run_config_bound": True,
        "optimizer_run_config_bound": True,
        "device_run_config_bound": True,
        "refinement_run_config_bound": True,
        "refinement_run_config_enabled": refinement_enabled,
        "refinement_run_config_field_presence_bound": True,
        "refinement_run_config_field_count": len(
            EVOLVED_REFINEMENT_RUN_CONFIG_FIELDS),
    }


def _validate_milestone_semantics(
    observation: Mapping[str, Any], run_config: Mapping[str, Any],
) -> dict[str, bool | int]:
    producer = observation["producer"]
    execution = _mapping(observation["execution"], "milestone1 execution")
    settings = _mapping(observation["settings"], "milestone1 settings")
    seed = _integer(
        execution.get("seed"), "milestone1 seed", maximum=MAX_TORCH_SEED)
    run_config_seed = _integer(
        run_config.get("seed"),
        "milestone-1 source seed run_config.seed",
        maximum=MAX_TORCH_SEED,
    )
    if run_config_seed != seed:
        raise ValueError(
            "milestone-1 source seed run_config.seed must match execution.seed")
    _validate_milestone_segment_update_epoch_ownership(observation)
    updates = observation.get("updates")
    if not isinstance(updates, list):
        raise ValueError("milestone1 updates must be a list")
    for index, raw_update in enumerate(updates):
        update = _mapping(raw_update, f"milestone1 update {index}")
        loss = _finite(
            update.get("loss"), f"milestone1 update {index} loss")
        if loss < 0:
            raise ValueError(
                f"milestone1 update {index} loss must be nonnegative")
        metrics = _mapping(
            update.get("metrics"), f"milestone1 update {index} metrics")
        for key in sorted(
            INDEPENDENT_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS.intersection(
                metrics)
        ):
            if metrics[key] is not None:
                raise ValueError(
                    f"milestone1 update {index} metric {key} must remain "
                    "null when sync_metrics=false")
        for key, metric in metrics.items():
            metric_key = _text(
                key, f"milestone1 update {index} metric key")
            _validate_normalized_metric(
                metric,
                f"milestone1 update {index} metric {metric_key}",
            )

    if producer == "train_synthetic_weights":
        initialization = _mapping(
            observation.get("initialization"),
            "milestone1 synthetic initialization",
        )
        _exact_keys(
            initialization,
            {"mode", "checkpoint_sha256", "sidecar_sha256"},
            "milestone1 synthetic initialization",
        )
        if (
            initialization.get("mode") != "scratch"
            or initialization.get("checkpoint_sha256") is not None
            or initialization.get("sidecar_sha256") is not None
        ):
            raise ValueError(
                "milestone-1 synthetic initialization must be scratch with "
                "null parent digests")
        if run_config.get("mode") != "scratch":
            raise ValueError(
                "milestone-1 synthetic run_config mode must be 'scratch'")
        _validate_milestone_synthetic_segment_topology(
            observation, execution)
        updates = observation.get("updates")
        if not isinstance(updates, list):
            raise ValueError("milestone1 updates must be a list")
        for index, raw_update in enumerate(updates):
            update = _mapping(
                raw_update, f"milestone1 synthetic update {index}")
            batch = _integer(
                update.get("batch"),
                f"milestone-1 synthetic update {index} batch",
                minimum=1,
            )
            source_batch_index = _integer(
                update.get("source_batch_index"),
                f"milestone-1 synthetic update {index} source_batch_index",
            )
            if batch != index + 1 or source_batch_index != index:
                raise ValueError(
                    f"milestone-1 synthetic update {index} coordinates must "
                    "match list position")
            learning_rate = _finite(
                update.get("learning_rate"),
                f"milestone-1 synthetic update {index} learning rate",
            )
            if learning_rate != MILESTONE1_SYNTHETIC_LEARNING_RATE:
                raise ValueError(
                    f"milestone-1 synthetic update {index} learning rate "
                    f"must equal {MILESTONE1_SYNTHETIC_LEARNING_RATE}")
        runtime_keys = {
            "device", "python_version", "torch_version",
            "requested_deterministic_algorithms", "deterministic_algorithms",
            "cudnn_benchmark", "cudnn_deterministic",
        }
        _exact_keys(execution, runtime_keys | {
            "seed", "python_random_seed", "numpy_random_seed", "torch_seed",
            "cuda_seed_all", "epochs", "batch_size", "seq_len",
            "shuffle_seed", "allow_truncation",
        }, "milestone1 synthetic execution")
        for field in (
            "python_random_seed", "numpy_random_seed", "torch_seed",
            "cuda_seed_all",
        ):
            alias = _integer(
                execution[field],
                f"milestone-1 source seed execution.{field}",
                maximum=MAX_TORCH_SEED,
            )
            if alias != seed:
                raise ValueError(
                    f"milestone-1 source seed execution.{field} "
                    "must match execution.seed"
                )
        if _integer(execution["epochs"], "milestone1 synthetic epochs", minimum=1) != 1:
            raise ValueError("milestone1 synthetic epochs must equal 1")
        _integer(execution["batch_size"], "milestone1 synthetic batch size", minimum=1)
        seq_len = _integer(
            execution["seq_len"], "milestone1 synthetic seq_len", minimum=1)
        if run_config.get("seq_len") != seq_len:
            raise ValueError("milestone1 synthetic seq_len does not match run_config")
        shuffle_seed = _synthetic_shuffle_seed(
            execution["shuffle_seed"], "execution.shuffle_seed")
        _boolean(execution["allow_truncation"], "milestone1 allow_truncation")
        runtime = _validate_milestone_runtime(
            {field: execution[field] for field in runtime_keys},
            label="milestone1 synthetic runtime",
            autocast=False,
        )
        _exact_keys(
            settings,
            {"data_order", "optimizer", "loss", "precision"},
            "milestone1 synthetic settings",
        )
        data_order = _mapping(settings["data_order"], "milestone1 data order")
        _exact_keys(data_order, {"mode", "shuffle_seed"}, "milestone1 data order")
        data_order_shuffle_seed = _synthetic_shuffle_seed(
            data_order["shuffle_seed"], "settings.data_order.shuffle_seed")
        if data_order["mode"] != "deterministic_pre_batch_shuffle":
            raise ValueError("milestone1 synthetic data order mismatch")
        if data_order_shuffle_seed != shuffle_seed:
            raise ValueError(
                "milestone-1 synthetic settings.data_order.shuffle_seed must "
                "match execution.shuffle_seed")
        optimizer = _mapping(settings["optimizer"], "milestone1 synthetic optimizer")
        _exact_keys(optimizer, {
            "name", "learning_rate", "constructor_defaults_bound_by_torch_version",
            "scheduler",
        }, "milestone1 synthetic optimizer")
        if optimizer["name"] != "AdamW":
            raise ValueError("milestone1 synthetic optimizer must be AdamW")
        _require_fixed_number(
            optimizer["learning_rate"], 2e-4, "milestone1 synthetic learning rate")
        if optimizer["constructor_defaults_bound_by_torch_version"] is not True:
            raise ValueError("milestone1 synthetic optimizer defaults must be bound")
        if optimizer["scheduler"] is not None:
            raise ValueError("milestone1 synthetic scheduler must be null")
        _validate_milestone_loss(settings["loss"], "milestone1 synthetic loss")
        precision = _mapping(settings["precision"], "milestone1 synthetic precision")
        _exact_keys(precision, {"autocast"}, "milestone1 synthetic precision")
        if precision["autocast"] is not False:
            raise ValueError("milestone1 synthetic autocast must be false")
        for index, segment in enumerate(observation["segments"]):
            segment_runtime = _validate_milestone_runtime(
                segment["runtime"],
                label=f"milestone1 segment {index} runtime",
                autocast=False,
            )
            if dict(segment_runtime) != dict(runtime):
                raise ValueError("milestone1 synthetic segment runtime drift")
        return validate_milestone_run_config_binding(observation, run_config)

    if producer != "train_scaled":
        raise ValueError("milestone1 producer is invalid")
    _exact_keys(execution, {
        "seed", "python_random_seed", "numpy_random_seed", "torch_seed",
        "cuda_seed_all", "requested_epochs", "batch_size", "seq_len",
        "pre_shuffle_rows", "per_epoch_row_shuffle",
        "per_epoch_batch_shuffle", "allow_truncation",
    }, "milestone1 scaled execution")
    for field in (
        "python_random_seed", "numpy_random_seed", "torch_seed", "cuda_seed_all",
    ):
        alias = _integer(
            execution[field],
            f"milestone-1 source seed execution.{field}",
            maximum=MAX_TORCH_SEED,
        )
        if alias != seed:
            raise ValueError(
                f"milestone-1 source seed execution.{field} "
                "must match execution.seed"
            )
    seq_len = _integer(execution["seq_len"], "milestone1 scaled seq_len", minimum=1)
    if run_config.get("seq_len") != seq_len:
        raise ValueError("milestone1 scaled seq_len does not match run_config")
    for field in (
        "pre_shuffle_rows", "per_epoch_row_shuffle", "per_epoch_batch_shuffle",
        "allow_truncation",
    ):
        _boolean(execution[field], f"milestone1 scaled {field}")
    if execution["per_epoch_batch_shuffle"] is not True:
        raise ValueError("milestone1 scaled batches must shuffle per epoch")

    _exact_keys(settings, {
        "optimizer", "loss", "precision", "checkpoint_selection", "active_prefix",
    }, "milestone1 scaled settings")
    optimizer = _mapping(settings["optimizer"], "milestone1 scaled optimizer")
    _exact_keys(optimizer, {
        "name", "base_learning_rate", "weight_decay", "betas", "eps",
        "amsgrad", "maximize", "foreach", "capturable", "differentiable",
        "fused", "constructor_defaults_bound_by_torch_version", "scheduler",
        "total_steps", "warmup_steps",
    }, "milestone1 scaled optimizer")
    if optimizer["name"] != "AdamW":
        raise ValueError("milestone1 scaled optimizer must be AdamW")
    _positive_finite(optimizer["base_learning_rate"], "milestone1 scaled rate")
    _require_fixed_number(optimizer["weight_decay"], 0.01, "milestone1 weight decay")
    betas = optimizer["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise ValueError("milestone1 scaled betas must contain two values")
    for index, beta in enumerate(betas):
        beta_value = _finite(beta, f"milestone1 scaled beta {index}")
        if not 0 <= beta_value < 1:
            raise ValueError("milestone1 scaled betas must be in [0, 1)")
    _positive_finite(optimizer["eps"], "milestone1 scaled epsilon")
    for field in ("amsgrad", "maximize", "capturable", "differentiable"):
        _boolean(optimizer[field], f"milestone1 scaled optimizer {field}")
    for field in ("foreach", "fused"):
        if optimizer[field] is not None:
            _boolean(optimizer[field], f"milestone1 scaled optimizer {field}")
    if optimizer["constructor_defaults_bound_by_torch_version"] is not True:
        raise ValueError("milestone1 scaled optimizer defaults must be bound")
    if optimizer["scheduler"] != "linear_warmup_cosine_decay":
        raise ValueError("milestone1 scaled scheduler mismatch")
    total_steps = _integer(
        optimizer["total_steps"], "milestone1 total steps", minimum=1)
    warmup_steps = _integer(optimizer["warmup_steps"], "milestone1 warmup steps")
    if warmup_steps > total_steps:
        raise ValueError("milestone1 warmup exceeds total steps")
    if warmup_steps != canonical_scaled_warmup_steps(total_steps):
        raise ValueError(
            "milestone1 scaled warmup does not match canonical derivation")
    _validate_milestone_loss(settings["loss"], "milestone1 scaled loss")
    precision = _mapping(settings["precision"], "milestone1 scaled precision")
    _exact_keys(
        precision, {"bf16_requested", "autocast_enabled"},
        "milestone1 scaled precision")
    _boolean(precision["bf16_requested"], "milestone1 bf16 posture")
    autocast_enabled = _boolean(
        precision["autocast_enabled"], "milestone1 autocast posture")
    selection = _mapping(
        settings["checkpoint_selection"], "milestone1 checkpoint selection")
    _exact_keys(
        selection, {"mode", "early_stop_patience"},
        "milestone1 checkpoint selection")
    if selection["mode"] == "latest_epoch":
        if selection["early_stop_patience"] is not None:
            raise ValueError("latest milestone1 selection cannot have patience")
    elif selection["mode"] == "best_hard_bucket":
        _integer(
            selection["early_stop_patience"],
            "milestone1 early-stop patience",
            minimum=1,
        )
    else:
        raise ValueError("milestone1 checkpoint selection mode is invalid")
    active_prefix = _mapping(settings["active_prefix"], "milestone1 active prefix")
    _exact_keys(active_prefix, {"enabled", "mode", "quantum"}, "milestone1 active prefix")
    _boolean(active_prefix["enabled"], "milestone1 active-prefix posture")
    _text(active_prefix["mode"], "milestone1 active-prefix mode")
    _integer(active_prefix["quantum"], "milestone1 active-prefix quantum", minimum=1)
    for index, segment in enumerate(observation["segments"]):
        runtime = _validate_milestone_runtime(
            segment["runtime"],
            label=f"milestone1 segment {index} runtime",
            autocast=True,
        )
        if runtime["autocast_enabled"] != autocast_enabled:
            raise ValueError("milestone1 segment autocast posture drift")
    return validate_milestone_run_config_binding(observation, run_config)


def _validate_grpo(
    value: Mapping[str, Any],
    *,
    tokenizer: object | None,
    reward_replayer: object,
) -> dict[str, Any]:
    if value["schema"] != _STAGE_FIELDS["grpo"][2] or value["stage"] != "grpo":
        raise ValueError("GRPO stage observation schema or stage mismatch")
    _exact_keys(value, _GRPO_KEYS, "GRPO stage observation")
    if tokenizer is None:
        raise ValueError(
            "GRPO stage observation requires the held tokenizer for token "
            "decode replay")
    _validate_parent(value["parent"], "GRPO")
    _sha256(value["tokenizer_sha256"], "GRPO tokenizer digest")
    reasoning_format = _supported_reasoning_format(
        value["reasoning_format"], "GRPO observation reasoning_format")

    prompt_pool = _mapping(value["prompt_pool"], "GRPO prompt pool")
    _exact_keys(
        prompt_pool, {"count", "sha256", "topics"}, "GRPO prompt pool")
    prompt_topics = validate_grpo_prompt_pool_topics(prompt_pool["topics"])
    prompt_count = _integer(
        prompt_pool["count"], "GRPO prompt count", minimum=1)
    if prompt_count != len(prompt_topics):
        raise ValueError("GRPO prompt-pool count mismatch")
    if _sha256(
        prompt_pool["sha256"], "GRPO prompt-pool digest"
    ) != canonical_json_sha256(prompt_topics):
        raise ValueError("GRPO prompt-pool digest mismatch")

    execution = _mapping(value["execution"], "GRPO execution")
    _exact_keys(execution, {
        "seed", "schedule_algorithm", "torch_seed", "epochs",
        "topics_per_epoch", "group_size", "max_new_tokens", "seq_len",
        "temperature", "top_k", "device", "python_version",
        "torch_version", "deterministic_algorithms", "cudnn_benchmark",
    }, "GRPO execution")
    seed = validate_continuation_execution_seed_binding(
        execution, label="GRPO", maximum=MAX_GRPO_SCHEDULE_SEED)
    schedule_algorithm = _text(
        execution["schedule_algorithm"], "GRPO schedule algorithm")
    if schedule_algorithm != GRPO_SCHEDULE_ALGORITHM:
        raise ValueError("GRPO schedule algorithm mismatch")
    epochs = _integer(execution["epochs"], "GRPO epochs", minimum=1)
    topics_per_epoch = _integer(
        execution["topics_per_epoch"], "GRPO topics_per_epoch", minimum=1)
    group_size = _integer(
        execution["group_size"],
        "GRPO group_size",
        minimum=2,
        maximum=MAX_GRPO_CANDIDATES,
    )
    max_new_tokens = _integer(
        execution["max_new_tokens"], "GRPO max_new_tokens", minimum=1)
    seq_len = _integer(execution["seq_len"], "GRPO seq_len", minimum=1)
    _require_fixed_number(execution["temperature"], 1.0, "GRPO temperature")
    if _integer(execution["top_k"], "GRPO top_k", minimum=1) != 50:
        raise ValueError("GRPO top_k must equal 50")
    for field in ("device", "python_version", "torch_version"):
        _text(execution[field], f"GRPO execution {field}")
    _boolean(execution["deterministic_algorithms"], "GRPO deterministic posture")
    _boolean(execution["cudnn_benchmark"], "GRPO cudnn benchmark posture")

    optimizer = _mapping(value["optimizer"], "GRPO optimizer")
    _exact_keys(optimizer, {"name", "lr"}, "GRPO optimizer")
    if optimizer["name"] != "AdamW":
        raise ValueError("GRPO optimizer must be AdamW")
    _positive_finite(optimizer["lr"], "GRPO learning rate")

    loss = _mapping(value["loss"], "GRPO loss")
    _exact_keys(
        loss,
        {
            "name", "epsilon", "beta", "advantage_eps",
            "masked_mean_eps", "gradient_clip_norm",
            "recorded_component", "policy_loss_replay_contract",
            "policy_loss_replay_device",
        },
        "GRPO loss",
    )
    if loss["name"] != "GRPOLoss":
        raise ValueError("GRPO loss name mismatch")
    _require_fixed_number(loss["epsilon"], 0.2, "GRPO epsilon")
    _require_fixed_number(loss["beta"], 0.0, "GRPO beta")
    _require_fixed_number(
        loss["advantage_eps"], 1e-8, "GRPO advantage epsilon")
    _require_fixed_number(
        loss["masked_mean_eps"], 1e-8, "GRPO masked-mean epsilon")
    _require_fixed_number(loss["gradient_clip_norm"], 1.0, "GRPO clip norm")
    if loss["recorded_component"] != "single_step_on_policy":
        raise ValueError("GRPO recorded loss component mismatch")
    if loss["policy_loss_replay_contract"] != (
        GRPO_POLICY_LOSS_REPLAY_CONTRACT
    ):
        raise ValueError("GRPO policy loss replay contract mismatch")
    if loss["policy_loss_replay_device"] != "cpu":
        raise ValueError("GRPO policy loss replay device must be cpu")

    reward = _mapping(value["reward"], "GRPO reward")
    _exact_keys(
        reward,
        {
            "mode", "strict_only", "container_mode",
            "require_distinct_outputs", "outcome_replay_contract",
            "infrastructure_fail_closed",
        },
        "GRPO reward",
    )
    if reward["mode"] != "teacher_correctness_corroborated":
        raise ValueError("GRPO reward mode mismatch")
    _boolean(reward["strict_only"], "GRPO strict-only posture")
    if reward["container_mode"] is not True:
        raise ValueError("GRPO reward must require container_mode=true")
    if reward["require_distinct_outputs"] is not True:
        raise ValueError("GRPO reward must require distinct outputs")
    if reward["outcome_replay_contract"] != GRPO_REWARD_REPLAY_CONTRACT:
        raise ValueError("GRPO reward outcome replay contract mismatch")
    if reward["infrastructure_fail_closed"] is not True:
        raise ValueError("GRPO reward replay must fail closed on infrastructure")

    teacher = _mapping(value["teacher"], "GRPO teacher")
    _exact_keys(teacher, {
        "telemetry_model_label", "base_url", "max_tokens",
        "reasoning_effort", "samples_per_call", "teacher_profile",
        "api_key_recorded", "service_identity_attested",
    }, "GRPO teacher")
    _text(teacher["telemetry_model_label"], "GRPO teacher model label")
    base_url = _text(teacher["base_url"], "GRPO teacher base_url")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("GRPO teacher base_url is invalid")
    _integer(teacher["max_tokens"], "GRPO teacher max_tokens", minimum=1)
    if teacher["reasoning_effort"] is not None:
        _text(teacher["reasoning_effort"], "GRPO teacher reasoning_effort")
    _integer(
        teacher["samples_per_call"], "GRPO teacher samples_per_call", minimum=1)
    require_canonical_grpo_teacher_profile(teacher["teacher_profile"])
    _false_fields(
        teacher, {"api_key_recorded", "service_identity_attested"}, "GRPO teacher")

    update_count = _integer(value["update_count"], "GRPO update_count", minimum=1)
    updates = value["updates"]
    if not isinstance(updates, list) or len(updates) != update_count:
        raise ValueError("GRPO update_count mismatch")
    if update_count > epochs * min(topics_per_epoch, prompt_count):
        raise ValueError("GRPO update_count exceeds the configured schedule")
    previous_epoch = -1
    successful_topics_by_epoch: list[list[str]] = [
        [] for _epoch in range(epochs)]
    density_reward_count = 0
    tier_reward_count = 0
    teacher_test_count = 0
    teacher_test_utf8_bytes = 0
    grading_test_count = 0
    grading_test_utf8_bytes = 0
    candidate_row_count = 0
    candidate_code_utf8_bytes = 0
    candidate_testbench_utf8_bytes = 0
    candidate_completion_count = 0
    candidate_completion_utf8_bytes = 0
    candidate_reasoning_utf8_bytes = 0
    candidate_reasoning_closed_count = 0
    candidate_token_count = 0
    candidate_eos_terminated_count = 0
    prompt_token_id_count = 0
    rollout_input_row_count = 0
    action_mask_true_count = 0
    reward_replay_candidate_count = 0
    policy_loss_update_count = 0
    positive_reward_contrast_update_count = 0
    prompt_topic_set = set(prompt_topics)
    for index, raw in enumerate(updates):
        update = _mapping(raw, f"GRPO update {index}")
        _exact_keys(update, {
            "index", "epoch", "topic", "teacher_signature", "prompt_sha256",
            "teacher_oracle_tests", "teacher_oracle_sha256",
            "grading_tests_sha256",
            "oracle_test_count", "candidate_rows", "candidate_count",
            "candidate_sha256",
            "candidate_batch_sha256", "candidate_completions",
            "candidate_completion_sha256",
            "candidate_completion_batch_sha256",
            "candidate_reasoning_closed", "candidate_token_ids",
            "candidate_token_sha256", "candidate_token_batch_sha256",
            "candidate_eos_terminated", "prompt_token_ids",
            "prompt_token_count", "prompt_token_sha256",
            "rollout_input_sha256", "rollout_input_batch_sha256",
            "action_mask_sha256", "action_mask_batch_sha256",
            "rollout_width", "action_mask_true_count", "reward_mode",
            "policy_loss", "rewards", "blend_weight", "metrics",
        }, f"GRPO update {index}")
        if _integer(update["index"], "GRPO update index") != index:
            raise ValueError("GRPO update indices must be contiguous")
        epoch = _integer(update["epoch"], f"GRPO update {index} epoch")
        if epoch >= epochs or epoch < previous_epoch:
            raise ValueError("GRPO update epochs are outside ordered schedule")
        previous_epoch = epoch
        topic = require_bounded_grpo_text(
            update["topic"], f"GRPO update {index} topic")
        if topic not in prompt_topic_set:
            raise ValueError(
                f"GRPO update {index} topic is absent from prompt pool")
        teacher_signature = require_bounded_grpo_text(
            update["teacher_signature"],
            f"GRPO update {index} teacher_signature",
        )
        _sha256(update["prompt_sha256"], f"GRPO update {index} prompt_sha256")
        reconstructed_prompt = canonical_grpo_prompt(
            topic, teacher_signature, reasoning_format)
        if update["prompt_sha256"] != hashlib.sha256(
            reconstructed_prompt.encode("utf-8")
        ).hexdigest():
            raise ValueError(
                f"GRPO update {index} prompt_sha256 does not match "
                "reconstructed prompt")
        successful_topics_by_epoch[epoch].append(topic)
        teacher_material = normalize_grpo_teacher_oracle_material(
            teacher_signature=teacher_signature,
            teacher_oracle_tests=update["teacher_oracle_tests"],
            label=f"GRPO update {index}",
        )
        teacher_oracle_sha256 = _sha256(
            update["teacher_oracle_sha256"],
            f"GRPO update {index} teacher_oracle_sha256",
        )
        if teacher_oracle_sha256 != teacher_material[
            "teacher_oracle_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} teacher-oracle digest replay mismatch")
        grading_tests_sha256 = _sha256(
            update["grading_tests_sha256"],
            f"GRPO update {index} grading_tests_sha256",
        )
        if grading_tests_sha256 != teacher_material[
            "grading_tests_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} grading-test digest replay mismatch")
        oracle_test_count = _integer(
            update["oracle_test_count"],
            f"GRPO update {index} oracle_test_count",
            minimum=1,
        )
        if oracle_test_count != teacher_material["oracle_test_count"]:
            raise ValueError(
                f"GRPO update {index} grading-test count replay mismatch")
        teacher_test_count += teacher_material["teacher_test_count"]
        teacher_test_utf8_bytes += teacher_material[
            "teacher_test_utf8_bytes"]
        grading_test_count += teacher_material["oracle_test_count"]
        grading_test_utf8_bytes += teacher_material[
            "grading_test_utf8_bytes"]
        candidate_material = normalize_grpo_rollout_token_material(
            prompt=reconstructed_prompt,
            prompt_token_ids=update["prompt_token_ids"],
            candidate_token_ids=update["candidate_token_ids"],
            candidate_eos_terminated=update["candidate_eos_terminated"],
            candidate_completions=update["candidate_completions"],
            candidate_rows=update["candidate_rows"],
            candidate_reasoning_closed=update[
                "candidate_reasoning_closed"],
            tokenizer=tokenizer,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            label=f"GRPO update {index}",
        )
        candidate_count = _integer(
            update["candidate_count"],
            f"GRPO update {index} candidate_count",
            minimum=2,
            maximum=MAX_GRPO_CANDIDATES,
        )
        if candidate_count != candidate_material["candidate_count"]:
            raise ValueError("GRPO candidate count replay mismatch")
        if candidate_count != group_size:
            raise ValueError("GRPO candidate_count must equal group_size")
        candidate_sha256 = update["candidate_sha256"]
        if not isinstance(candidate_sha256, list):
            raise ValueError("GRPO candidate_sha256 must be a list")
        for candidate_index, digest in enumerate(candidate_sha256):
            _sha256(digest, f"GRPO candidate digest {candidate_index}")
        if candidate_sha256 != candidate_material["candidate_sha256"]:
            raise ValueError("GRPO candidate digest replay mismatch")
        if _sha256(
            update["candidate_batch_sha256"], "GRPO candidate batch digest"
        ) != candidate_material["candidate_batch_sha256"]:
            raise ValueError("GRPO candidate batch digest replay mismatch")
        candidate_completion_sha256 = update[
            "candidate_completion_sha256"]
        if not isinstance(candidate_completion_sha256, list):
            raise ValueError(
                "GRPO candidate_completion_sha256 must be a list")
        for candidate_index, digest in enumerate(
            candidate_completion_sha256
        ):
            _sha256(
                digest, f"GRPO candidate completion digest {candidate_index}")
        if candidate_completion_sha256 != candidate_material[
            "candidate_completion_sha256"
        ]:
            raise ValueError(
                "GRPO candidate completion digest replay mismatch")
        if _sha256(
            update["candidate_completion_batch_sha256"],
            "GRPO candidate completion batch digest",
        ) != candidate_material["candidate_completion_batch_sha256"]:
            raise ValueError(
                "GRPO candidate completion batch replay mismatch")
        candidate_token_sha256 = update["candidate_token_sha256"]
        if not isinstance(candidate_token_sha256, list):
            raise ValueError("GRPO candidate_token_sha256 must be a list")
        for candidate_index, digest in enumerate(candidate_token_sha256):
            _sha256(digest, f"GRPO candidate token digest {candidate_index}")
        if candidate_token_sha256 != candidate_material[
            "candidate_token_sha256"
        ]:
            raise ValueError("GRPO candidate token digest replay mismatch")
        if _sha256(
            update["candidate_token_batch_sha256"],
            "GRPO candidate token batch digest",
        ) != candidate_material["candidate_token_batch_sha256"]:
            raise ValueError("GRPO candidate token batch replay mismatch")
        prompt_token_count = _integer(
            update["prompt_token_count"],
            f"GRPO update {index} prompt_token_count",
            minimum=1,
            maximum=seq_len,
        )
        if prompt_token_count != candidate_material["prompt_token_count"]:
            raise ValueError("GRPO prompt token count replay mismatch")
        if _sha256(
            update["prompt_token_sha256"], "GRPO prompt token digest"
        ) != candidate_material["prompt_token_sha256"]:
            raise ValueError("GRPO prompt token digest replay mismatch")
        for field, field_label in (
            ("rollout_input_sha256", "rollout input"),
            ("action_mask_sha256", "action mask"),
        ):
            digests = update[field]
            if not isinstance(digests, list):
                raise ValueError(f"GRPO {field} must be a list")
            for row_index, digest in enumerate(digests):
                _sha256(digest, f"GRPO {field} row {row_index}")
            if digests != candidate_material[field]:
                raise ValueError(
                    f"GRPO {field_label} row digest replay mismatch")
        for field, field_label in (
            ("rollout_input_batch_sha256", "rollout input batch"),
            ("action_mask_batch_sha256", "action mask batch"),
        ):
            if _sha256(update[field], f"GRPO {field}") != (
                candidate_material[field]
            ):
                raise ValueError(f"GRPO {field_label} replay mismatch")
        rollout_width = _integer(
            update["rollout_width"],
            f"GRPO update {index} rollout_width",
            minimum=1,
        )
        if rollout_width != candidate_material["rollout_width"]:
            raise ValueError("GRPO rollout width replay mismatch")
        update_action_mask_true_count = _integer(
            update["action_mask_true_count"],
            f"GRPO update {index} action_mask_true_count",
            minimum=1,
        )
        if update_action_mask_true_count != candidate_material[
            "action_mask_true_count"
        ]:
            raise ValueError("GRPO action-mask true count replay mismatch")
        candidate_row_count += candidate_material["candidate_count"]
        candidate_code_utf8_bytes += candidate_material[
            "candidate_code_utf8_bytes"]
        candidate_testbench_utf8_bytes += candidate_material[
            "candidate_testbench_utf8_bytes"]
        candidate_completion_count += candidate_material["candidate_count"]
        candidate_completion_utf8_bytes += candidate_material[
            "candidate_completion_utf8_bytes"]
        candidate_reasoning_utf8_bytes += candidate_material[
            "candidate_reasoning_utf8_bytes"]
        candidate_reasoning_closed_count += candidate_material[
            "candidate_reasoning_closed_count"]
        candidate_token_count += candidate_material["candidate_token_count"]
        candidate_eos_terminated_count += candidate_material[
            "candidate_eos_terminated_count"]
        prompt_token_id_count += candidate_material["prompt_token_count"]
        rollout_input_row_count += candidate_material["candidate_count"]
        action_mask_true_count += candidate_material[
            "action_mask_true_count"]
        reward_replay = replay_grpo_teacher_correctness_rewards(
            candidate_rows=candidate_material["candidate_rows"],
            teacher_signature=teacher_signature,
            teacher_oracle_tests=teacher_material["teacher_oracle_tests"],
            rewards=update["rewards"],
            reward_replayer=reward_replayer,
            label=f"GRPO update {index}",
        )
        reward_replay_candidate_count += reward_replay["candidate_count"]
        update_semantics = validate_grpo_teacher_correctness_update(
            reward_mode=update["reward_mode"],
            rewards=reward_replay["replayed_rewards"],
            candidate_count=candidate_count,
            blend_weight=update["blend_weight"],
            metrics=update["metrics"],
            label=f"GRPO update {index}",
        )
        observed_policy_loss = _finite(
            update["policy_loss"], f"GRPO update {index} policy_loss")
        replayed_policy_loss = canonical_grpo_single_step_policy_loss(
            update_semantics["rewards"],
            prompt_token_count=candidate_material["prompt_token_count"],
            candidate_token_ids=candidate_material["candidate_token_ids"],
            rollout_width=candidate_material["rollout_width"],
        )
        if observed_policy_loss != replayed_policy_loss:
            raise ValueError(
                f"GRPO update {index} policy loss replay mismatch: "
                f"expected {replayed_policy_loss!r}, "
                f"got {observed_policy_loss!r}")
        policy_loss_update_count += 1
        positive_reward_contrast_update_count += int(
            update_semantics["reward_contrast_bound"])
        density_reward_count += update_semantics["density_reward_count"]
        tier_reward_count += update_semantics["tier_reward_count"]
    if _sha256(value["updates_sha256"], "GRPO updates digest") != (
        canonical_json_sha256(updates)
    ):
        raise ValueError("GRPO updates digest mismatch")

    replayed_schedule = replay_grpo_topic_schedule(
        prompt_topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=schedule_algorithm,
    )
    for observed, scheduled in zip(
        successful_topics_by_epoch, replayed_schedule, strict=True,
    ):
        scheduled_position = 0
        for topic in observed:
            while (
                scheduled_position < len(scheduled)
                and scheduled[scheduled_position] != topic
            ):
                scheduled_position += 1
            if scheduled_position == len(scheduled):
                raise ValueError(
                    "GRPO successful update topics are not a forward-only "
                    "schedule subsequence")
            scheduled_position += 1

    schedule_slot_count = _integer(
        value["schedule_slot_count"],
        "GRPO schedule_slot_count",
        minimum=0,
    )
    schedule_slots = value["schedule_slots"]
    if not isinstance(schedule_slots, list):
        raise ValueError("GRPO schedule_slots must be a list")
    if schedule_slot_count != len(schedule_slots):
        raise ValueError("GRPO schedule_slot_count mismatch")
    normalized_schedule_slots = validate_grpo_schedule_slots(
        schedule_slots,
        topics=prompt_topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=schedule_algorithm,
        updates=updates,
    )
    if _sha256(
        value["schedule_slots_sha256"], "GRPO schedule slots digest"
    ) != canonical_json_sha256(normalized_schedule_slots):
        raise ValueError("GRPO schedule slots digest mismatch")

    if value["raw_prompts_recorded"] is not False:
        raise ValueError("GRPO raw_prompts_recorded must be false")
    if value["skipped_topic_observations_recorded"] is not True:
        raise ValueError(
            "GRPO skipped_topic_observations_recorded must be true")
    if value["complete_schedule_attested"] is not False:
        raise ValueError("GRPO complete_schedule_attested must be false")
    if value["skip_reason_truth_attested"] is not False:
        raise ValueError("GRPO skip_reason_truth_attested must be false")
    if value["raw_teacher_tests_recorded"] is not True:
        raise ValueError("GRPO raw_teacher_tests_recorded must be true")
    if value["raw_candidates_recorded"] is not True:
        raise ValueError("GRPO raw_candidates_recorded must be true")
    if value["raw_candidate_completions_recorded"] is not True:
        raise ValueError(
            "GRPO raw_candidate_completions_recorded must be true")
    if value["raw_candidate_token_ids_recorded"] is not True:
        raise ValueError(
            "GRPO raw_candidate_token_ids_recorded must be true")
    if value["raw_prompt_token_ids_recorded"] is not True:
        raise ValueError(
            "GRPO raw_prompt_token_ids_recorded must be true")
    if value["policy_loss_recorded"] is not True:
        raise ValueError("GRPO policy_loss_recorded must be true")
    _false_fields(value, {
        "external_teacher_determinism_attested", "parameter_deltas_attested",
        "training_process_attested", "causal_process_attested",
        "total_optimization_loss_recorded", "moe_auxiliary_loss_recorded",
        "total_optimization_loss_attested",
        "cross_version_policy_loss_replay_attested",
        "accelerator_policy_loss_replay_attested",
        "quality_authority", "capability_authority", "benchmark_authority",
        "promotion_authority",
    }, "GRPO stage observation")
    _sha256(value["checkpoint_sha256"], "GRPO output checkpoint digest")
    return {
        "update_count": update_count,
        "prompt_count": prompt_count,
        "teacher_model_label": teacher["telemetry_model_label"],
        "prompt_pool_material_bound": True,
        "prompt_pool_topic_count": prompt_count,
        "topic_schedule_replayed": True,
        "successful_topic_order_bound": True,
        "prompt_bytes_independently_reconstructed": True,
        "reconstructed_prompt_count": update_count,
        "complete_schedule_projection_bound": True,
        "schedule_slot_count": schedule_slot_count,
        "updated_schedule_slot_count": sum(
            slot["outcome"] == "updated"
            for slot in normalized_schedule_slots
        ),
        "skipped_schedule_slot_count": sum(
            slot["outcome"] != "updated"
            for slot in normalized_schedule_slots
        ),
        "successful_updates_exactly_bound_to_schedule": True,
        "skipped_topic_observations_recorded": True,
        "skip_reason_truth_attested": False,
        "raw_prompt_bytes_recorded": False,
        "raw_teacher_tests_recorded": True,
        "teacher_oracle_material_replayed": True,
        "grading_test_material_replayed": True,
        "teacher_oracle_test_row_count": teacher_test_count,
        "teacher_oracle_test_utf8_bytes": teacher_test_utf8_bytes,
        "grading_test_row_count": grading_test_count,
        "grading_test_utf8_bytes": grading_test_utf8_bytes,
        "raw_candidates_recorded": True,
        "candidate_material_replayed": True,
        "candidate_row_count": candidate_row_count,
        "candidate_code_utf8_bytes": candidate_code_utf8_bytes,
        "candidate_testbench_utf8_bytes": candidate_testbench_utf8_bytes,
        "raw_candidate_completion_bytes_recorded": True,
        "candidate_completion_material_replayed": True,
        "candidate_rows_derived_from_completions": True,
        "candidate_completion_count": candidate_completion_count,
        "candidate_completion_utf8_bytes": candidate_completion_utf8_bytes,
        "candidate_reasoning_utf8_bytes": candidate_reasoning_utf8_bytes,
        "candidate_reasoning_closed_count": (
            candidate_reasoning_closed_count),
        "raw_candidate_token_ids_recorded": True,
        "candidate_token_material_replayed": True,
        "candidate_token_ids_recorded": True,
        "candidate_token_count": candidate_token_count,
        "candidate_eos_terminated_count": candidate_eos_terminated_count,
        "candidate_eos_termination_replayed": True,
        "candidate_eos_generation_attested": False,
        "historical_generation_attested": False,
        "tokenizer_decode_replayed": True,
        "tokenizer_decode_attested": True,
        "raw_prompt_token_ids_recorded": True,
        "prompt_token_material_replayed": True,
        "prompt_token_count": prompt_token_id_count,
        "tokenizer_encode_replayed": True,
        "tokenizer_encode_attested": True,
        "rollout_input_geometry_replayed": True,
        "rollout_input_row_count": rollout_input_row_count,
        "action_mask_geometry_replayed": True,
        "action_mask_true_count": action_mask_true_count,
        "historical_prompt_tokenization_attested": False,
        "cross_version_tokenizer_encode_attested": False,
        "cross_version_completion_parser_attested": False,
        "cross_version_tokenizer_decode_attested": False,
        "schedule_algorithm": schedule_algorithm,
        "schedule_algorithm_bound": True,
        "schedule_swap_count": epochs * max(prompt_count - 1, 0),
        "schedule_swap_limit": MAX_GRPO_SCHEDULE_SWAPS,
        "schedule_retry_attempt_limit": MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS,
        "schedule_work_bound": True,
        "schedule_python_rng_dependency": False,
        "update_semantics_contract": (
            GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT),
        "teacher_correctness_update_semantics_bound": True,
        "reward_contrast_bound": True,
        "positive_reward_contrast_update_count": (
            positive_reward_contrast_update_count),
        "zero_reward_contrast_updates_accepted": False,
        "teacher_correctness_reward_count": (
            density_reward_count + tier_reward_count),
        "teacher_correctness_density_reward_count": density_reward_count,
        "teacher_correctness_tier_reward_count": tier_reward_count,
        "teacher_correctness_blend_weight_bound": True,
        "grpo_metric_keys_bound": True,
        "single_step_on_policy_metrics_bound": True,
        "grpo_reward_metrics_replayed": True,
        "grpo_reward_metric_replay_device": "cpu",
        "cross_version_reward_metric_replay_attested": False,
        "policy_loss_replayed": True,
        "policy_loss_update_count": policy_loss_update_count,
        "policy_loss_replay_contract": GRPO_POLICY_LOSS_REPLAY_CONTRACT,
        "policy_loss_replay_device": "cpu",
        "recorded_loss_component": "single_step_on_policy",
        "total_optimization_loss_recorded": False,
        "moe_auxiliary_loss_recorded": False,
        "total_optimization_loss_attested": False,
        "cross_version_policy_loss_replay_attested": False,
        "accelerator_policy_loss_replay_attested": False,
        "reward_replay_contract": GRPO_REWARD_REPLAY_CONTRACT,
        "current_reward_outcomes_replayed": True,
        "reward_replay_candidate_count": reward_replay_candidate_count,
        "reward_replay_container_mode": True,
        "reward_replay_require_distinct_outputs": True,
        "reward_replay_infrastructure_fail_closed": True,
        "reward_outcome_truth_attested": False,
        "causal_process_attested": False,
        "cross_version_schedule_execution_attested": False,
        "cross_version_rng_parity_attested": False,
        "complete_schedule_attested": False,
    }


def _validate_sft_optimizer(value: object, label: str) -> None:
    optimizer = _mapping(value, label)
    _exact_keys(
        optimizer,
        {"name", "learning_rate", "constructor_defaults_bound_by_torch_version"},
        label,
    )
    if optimizer["name"] != "AdamW":
        raise ValueError(f"{label} must name AdamW")
    _require_fixed_number(optimizer["learning_rate"], 2e-4, f"{label} rate")
    if optimizer["constructor_defaults_bound_by_torch_version"] is not True:
        raise ValueError(f"{label} must bind constructor defaults")


def _validate_sft_loss(value: object, label: str) -> None:
    loss = _mapping(value, label)
    _exact_keys(loss, {
        "name", "alpha", "num_groups", "doxastele_alpha", "alpha_diff",
        "sync_metrics", "gradient_clip_norm", "response_only_labels",
    }, label)
    if loss["name"] != "SFTGOLoss":
        raise ValueError(f"{label} name mismatch")
    _require_fixed_number(loss["alpha"], 0.5, f"{label} alpha")
    if _integer(loss["num_groups"], f"{label} num_groups", minimum=1) != 4:
        raise ValueError(f"{label} num_groups must equal 4")
    _require_fixed_number(loss["doxastele_alpha"], 0.3, f"{label} doxastele")
    _require_fixed_number(loss["alpha_diff"], 0.0, f"{label} alpha_diff")
    if loss["sync_metrics"] is not False:
        raise ValueError(f"{label} sync_metrics must be false")
    _require_fixed_number(
        loss["gradient_clip_norm"], 1.0, f"{label} gradient clip")
    if loss["response_only_labels"] is not True:
        raise ValueError(f"{label} must use response-only labels")


def _validate_english(value: Mapping[str, Any]) -> dict[str, Any]:
    _exact_keys(value, _ENGLISH_KEYS, "English stage observation")
    if (
        value["schema"] != _STAGE_FIELDS["english_continuation"][2]
        or value["stage"] != "english_continuation"
    ):
        raise ValueError("English stage observation schema or stage mismatch")
    _validate_parent(value["parent"], "English")
    _sha256(value["tokenizer_sha256"], "English tokenizer digest")
    inputs = _mapping(value["inputs"], "English inputs")
    _exact_keys(inputs, {
        "verified_source_sha256", "converted_jsonl_sha256",
        "converted_row_count", "reasoning_format", "require_verification",
    }, "English inputs")
    _sha256(inputs["verified_source_sha256"], "English verified source digest")
    _sha256(inputs["converted_jsonl_sha256"], "English JSONL digest")
    row_count = _integer(
        inputs["converted_row_count"], "English converted row count", minimum=1)
    _text(inputs["reasoning_format"], "English reasoning format")
    _boolean(inputs["require_verification"], "English verification posture")

    execution = _mapping(value["execution"], "English execution")
    _exact_keys(execution, {
        "seed", "torch_seed", "epochs", "batch_size", "seq_len",
        "shuffle_seed", "allow_truncation", "device", "python_version",
        "torch_version", "deterministic_algorithms", "cudnn_benchmark",
        "cudnn_deterministic",
    }, "English execution")
    validate_continuation_execution_seed_binding(
        execution, label="English")
    if _integer(execution["epochs"], "English epochs", minimum=1) != 1:
        raise ValueError("English epochs must equal 1")
    if _integer(execution["batch_size"], "English batch size", minimum=1) != 4:
        raise ValueError("English batch size must equal 4")
    _integer(execution["seq_len"], "English seq_len", minimum=1)
    if _integer(execution["shuffle_seed"], "English shuffle seed") != 0:
        raise ValueError("English shuffle seed must equal 0")
    if execution["allow_truncation"] is not False:
        raise ValueError("English allow_truncation must be false")
    for field in ("device", "python_version", "torch_version"):
        _text(execution[field], f"English execution {field}")
    for field in (
        "deterministic_algorithms", "cudnn_benchmark", "cudnn_deterministic",
    ):
        _boolean(execution[field], f"English execution {field}")
    _validate_sft_optimizer(value["optimizer"], "English optimizer")
    _validate_sft_loss(value["loss"], "English loss")
    updates = _validate_normalized_updates(
        value["updates"],
        count=value["update_count"],
        digest=value["updates_sha256"],
        label="English",
        allow_empty=False,
    )
    _false_fields(
        value,
        _COMMON_FALSE_FIELDS | {
            "raw_training_rows_recorded", "cross_device_determinism_attested",
            "corpus_causality_attested",
        },
        "English stage observation",
    )
    if value["producer_observation"] is not True:
        raise ValueError("English producer_observation must be true")
    _sha256(value["checkpoint_sha256"], "English output checkpoint digest")
    return {"update_count": len(updates), "converted_row_count": row_count}


def _validate_sft_settings(value: object) -> int:
    settings = _mapping(value, "Evolved SFT settings")
    _exact_keys(settings, {
        "epochs", "batch_size", "seq_len", "shuffle_seed",
        "allow_truncation", "optimizer", "loss",
    }, "Evolved SFT settings")
    if _integer(settings["epochs"], "Evolved SFT epochs", minimum=1) != 1:
        raise ValueError("Evolved SFT epochs must equal 1")
    if _integer(settings["batch_size"], "Evolved SFT batch size", minimum=1) != 4:
        raise ValueError("Evolved SFT batch size must equal 4")
    seq_len = _integer(settings["seq_len"], "Evolved SFT seq_len", minimum=1)
    if _integer(settings["shuffle_seed"], "Evolved SFT shuffle seed") != 0:
        raise ValueError("Evolved SFT shuffle seed must equal 0")
    if settings["allow_truncation"] is not False:
        raise ValueError("Evolved SFT allow_truncation must be false")
    _validate_sft_optimizer(settings["optimizer"], "Evolved SFT optimizer")
    _validate_sft_loss(settings["loss"], "Evolved SFT loss")
    return seq_len


def _validate_refinement_settings(value: object, *, seq_len: int) -> None:
    settings = _mapping(value, "Evolved refinement settings")
    _exact_keys(settings, {
        "seq_len", "shuffle_seed", "alpha_diff", "reference_model_required",
        "reference_sync_after_sft", "loss", "optimizers",
        "gradient_clip_norm",
    }, "Evolved refinement settings")
    if _integer(
        settings["seq_len"], "Evolved refinement seq_len", minimum=1
    ) != seq_len:
        raise ValueError("Evolved refinement seq_len must match SFT")
    if _integer(settings["shuffle_seed"], "Evolved refinement shuffle seed") != 0:
        raise ValueError("Evolved refinement shuffle seed must equal 0")
    _require_fixed_number(
        settings["alpha_diff"], 0.0, "Evolved refinement alpha_diff")
    if settings["reference_model_required"] is not True:
        raise ValueError("Evolved refinement requires a reference model")
    if settings["reference_sync_after_sft"] is not True:
        raise ValueError("Evolved refinement reference must sync after SFT")
    loss = _mapping(settings["loss"], "Evolved refinement loss")
    _exact_keys(loss, {"name", "beta", "label_smoothing"}, "Evolved refinement loss")
    if loss["name"] != "DPOLoss":
        raise ValueError("Evolved refinement loss must be DPOLoss")
    _require_fixed_number(loss["beta"], 0.1, "Evolved DPO beta")
    _require_fixed_number(loss["label_smoothing"], 0.0, "Evolved DPO smoothing")
    optimizers = settings["optimizers"]
    if not isinstance(optimizers, list) or len(optimizers) != 2:
        raise ValueError("Evolved refinement must record two optimizers")
    muon = _mapping(optimizers[0], "Evolved Muon optimizer")
    _exact_keys(muon, {
        "name", "parameter_rule", "learning_rate", "momentum", "nesterov",
        "newton_schulz_steps", "weight_decay",
    }, "Evolved Muon optimizer")
    if (
        muon["name"] != "MuonOptimizer"
        or muon["parameter_rule"] != "trainable rank-2 excluding embed and lm_head"
    ):
        raise ValueError("Evolved Muon optimizer identity mismatch")
    _require_fixed_number(muon["learning_rate"], 0.003, "Evolved Muon rate")
    _require_fixed_number(muon["momentum"], 0.9, "Evolved Muon momentum")
    if muon["nesterov"] is not True:
        raise ValueError("Evolved Muon must use Nesterov")
    if _integer(muon["newton_schulz_steps"], "Evolved Muon steps", minimum=1) != 3:
        raise ValueError("Evolved Muon steps must equal 3")
    _require_fixed_number(muon["weight_decay"], 0.0, "Evolved Muon decay")
    soap = _mapping(optimizers[1], "Evolved SOAP optimizer")
    _exact_keys(soap, {
        "name", "parameter_rule", "learning_rate", "betas", "eps",
        "weight_decay", "precondition_freq", "max_precondition_dim",
    }, "Evolved SOAP optimizer")
    if (
        soap["name"] != "SOAPOptimizer"
        or soap["parameter_rule"] != "all remaining trainable parameters"
    ):
        raise ValueError("Evolved SOAP optimizer identity mismatch")
    _require_fixed_number(soap["learning_rate"], 1e-4, "Evolved SOAP rate")
    if not isinstance(soap["betas"], list) or len(soap["betas"]) != 2:
        raise ValueError("Evolved SOAP betas must contain two values")
    _require_fixed_number(soap["betas"][0], 0.9, "Evolved SOAP beta1")
    _require_fixed_number(soap["betas"][1], 0.95, "Evolved SOAP beta2")
    _require_fixed_number(soap["eps"], 1e-8, "Evolved SOAP eps")
    _require_fixed_number(soap["weight_decay"], 0.0, "Evolved SOAP decay")
    if _integer(soap["precondition_freq"], "Evolved SOAP frequency", minimum=1) != 2:
        raise ValueError("Evolved SOAP frequency must equal 2")
    if _integer(
        soap["max_precondition_dim"], "Evolved SOAP dimension", minimum=1
    ) != 512:
        raise ValueError("Evolved SOAP dimension must equal 512")
    _require_fixed_number(
        settings["gradient_clip_norm"], 1.0, "Evolved refinement clip norm")


def _validate_evolved(value: Mapping[str, Any]) -> dict[str, Any]:
    _exact_keys(value, _EVOLVED_KEYS, "Evolved stage observation")
    if (
        value["schema"] != _STAGE_FIELDS["evolved_continuation"][2]
        or value["stage"] != "evolved_continuation"
    ):
        raise ValueError("Evolved stage observation schema or stage mismatch")
    _validate_parent(value["parent"], "Evolved")
    _sha256(value["tokenizer_sha256"], "Evolved tokenizer digest")
    inputs = _mapping(value["inputs"], "Evolved inputs")
    _exact_keys(inputs, {
        "sources", "combined_jsonl_sha256", "combined_row_count",
        "preference_inputs", "preference_pair_count",
        "default_preference_posture", "reasoning_format",
        "require_verification",
    }, "Evolved inputs")
    sources = inputs["sources"]
    if not isinstance(sources, list) or len(sources) != 2:
        raise ValueError("Evolved inputs must contain exactly two sources")
    component_rows = 0
    for index, expected_role in enumerate(("strict_c", "english")):
        source = _mapping(sources[index], f"Evolved source {index}")
        _exact_keys(source, {
            "role", "source_sha256", "converted_jsonl_sha256",
            "converted_row_count",
        }, f"Evolved source {index}")
        if source["role"] != expected_role:
            raise ValueError("Evolved source roles or order mismatch")
        _sha256(source["source_sha256"], f"Evolved source {index} digest")
        _sha256(
            source["converted_jsonl_sha256"],
            f"Evolved source {index} JSONL digest",
        )
        component_rows += _integer(
            source["converted_row_count"],
            f"Evolved source {index} row count",
            minimum=1,
        )
    _sha256(inputs["combined_jsonl_sha256"], "Evolved combined JSONL digest")
    combined_rows = _integer(
        inputs["combined_row_count"], "Evolved combined row count", minimum=1)
    if combined_rows != component_rows:
        raise ValueError("Evolved combined row count does not match components")
    _text(inputs["reasoning_format"], "Evolved reasoning format")
    _boolean(inputs["require_verification"], "Evolved verification posture")

    preferences = inputs["preference_inputs"]
    if not isinstance(preferences, list):
        raise ValueError("Evolved preference inputs must be a list")
    preference_pairs = 0
    for index, raw in enumerate(preferences):
        preference = _mapping(raw, f"Evolved preference input {index}")
        base_keys = {"role", "sha256", "pairs"}
        manifest_keys = {"manifest_sha256", "manifest_schema_version"}
        actual_keys = frozenset(preference)
        if actual_keys not in {
            frozenset(base_keys), frozenset(base_keys | manifest_keys),
        }:
            _exact_keys(preference, base_keys, f"Evolved preference input {index}")
        if preference["role"] not in {"default", "extra"}:
            raise ValueError("Evolved preference input role is invalid")
        _sha256(preference["sha256"], f"Evolved preference input {index} digest")
        preference_pairs += _integer(
            preference["pairs"],
            f"Evolved preference input {index} pairs",
            minimum=1,
        )
        if "manifest_sha256" in preference:
            _sha256(
                preference["manifest_sha256"],
                f"Evolved preference input {index} manifest digest",
            )
            _integer(
                preference["manifest_schema_version"],
                f"Evolved preference input {index} manifest schema",
                minimum=1,
            )
    declared_pairs = _integer(
        inputs["preference_pair_count"], "Evolved preference pair count")
    if declared_pairs != preference_pairs:
        raise ValueError("Evolved preference pair count mismatch")
    posture = inputs["default_preference_posture"]
    validate_evolved_preference_posture(preferences, posture)

    execution = _mapping(value["execution"], "Evolved execution")
    _exact_keys(execution, {
        "seed", "torch_seed", "cuda_seed_all", "device", "python_version",
        "torch_version", "requested_deterministic",
        "deterministic_algorithms", "cublas_workspace_config",
        "cudnn_benchmark", "cudnn_deterministic",
    }, "Evolved execution")
    validate_continuation_execution_seed_binding(
        execution, label="Evolved")
    validate_evolved_cuda_seed_device_binding(
        execution["device"], execution["cuda_seed_all"])
    validate_evolved_deterministic_execution_posture(execution)
    for field in ("python_version", "torch_version"):
        _text(execution[field], f"Evolved execution {field}")
    _boolean(execution["cudnn_deterministic"], "Evolved cudnn deterministic")

    sft = _mapping(value["sft"], "Evolved SFT")
    _exact_keys(
        sft, {"settings", "update_count", "updates", "updates_sha256"},
        "Evolved SFT",
    )
    seq_len = _validate_sft_settings(sft["settings"])
    sft_updates = _validate_normalized_updates(
        sft["updates"],
        count=sft["update_count"],
        digest=sft["updates_sha256"],
        label="Evolved SFT",
        allow_empty=False,
        reserved_metric_keys=EVOLVED_RESERVED_METRIC_KEYS,
    )
    refinement = _mapping(value["refinement"], "Evolved refinement")
    _exact_keys(refinement, {
        "enabled", "objective", "pair_count", "settings", "update_count",
        "updates", "updates_sha256",
    }, "Evolved refinement")
    enabled = _boolean(refinement["enabled"], "Evolved refinement enabled")
    if _integer(refinement["pair_count"], "Evolved refinement pair count") != (
        declared_pairs
    ):
        raise ValueError("Evolved refinement pair count mismatch")
    if enabled:
        if posture == "omitted_phase5_control":
            raise ValueError("Evolved control cannot enable refinement")
        if refinement["objective"] != "dpo":
            raise ValueError("Evolved refinement objective must be 'dpo'")
        if not preferences or declared_pairs < 1:
            raise ValueError("Evolved treatment requires preference inputs")
        _validate_refinement_settings(refinement["settings"], seq_len=seq_len)
        refinement_updates = _validate_normalized_updates(
            refinement["updates"],
            count=refinement["update_count"],
            digest=refinement["updates_sha256"],
            label="Evolved refinement",
            allow_empty=False,
            objective="dpo",
            reserved_metric_keys=EVOLVED_RESERVED_METRIC_KEYS,
        )
    else:
        if posture != "omitted_phase5_control":
            raise ValueError("Evolved treatment must enable refinement")
        if preferences or declared_pairs:
            raise ValueError("Evolved control cannot contain preference inputs")
        if refinement["objective"] is not None or refinement["settings"] is not None:
            raise ValueError("Evolved control refinement metadata must be null")
        refinement_updates = _validate_normalized_updates(
            refinement["updates"],
            count=refinement["update_count"],
            digest=refinement["updates_sha256"],
            label="Evolved control refinement",
            allow_empty=True,
            reserved_metric_keys=EVOLVED_RESERVED_METRIC_KEYS,
        )
        if refinement_updates:
            raise ValueError("Evolved control cannot contain refinement updates")
    _false_fields(
        value,
        _COMMON_FALSE_FIELDS | {
            "raw_training_rows_recorded", "raw_preference_rows_recorded",
            "cross_device_determinism_attested", "corpus_causality_attested",
            "preference_causality_attested",
        },
        "Evolved stage observation",
    )
    if value["producer_observation"] is not True:
        raise ValueError("Evolved producer_observation must be true")
    _sha256(value["checkpoint_sha256"], "Evolved output checkpoint digest")
    return {
        "sft_update_count": len(sft_updates),
        "refinement_update_count": len(refinement_updates),
        "preference_pair_count": declared_pairs,
        "default_preference_posture": posture,
        "combined_row_count": combined_rows,
    }


def validate_finalized_continuation_stage_observation(
    stage: str,
    value: object,
    *,
    tokenizer: object | None = None,
    grpo_reward_replayer: object = None,
) -> dict[str, Any]:
    """Replay one finalized continuation observation's intrinsic contract."""
    if stage not in {
        "grpo", "english_continuation", "evolved_continuation",
    }:
        raise ValueError(
            f"unsupported finalized continuation observation {stage!r}")
    observation = _mapping(value, f"{stage} stage observation")
    intrinsic_digest = _sha256(
        observation.get("observation_sha256"),
        f"{stage} intrinsic stage observation digest",
    )
    digest_payload = dict(observation)
    digest_payload.pop("observation_sha256")
    if canonical_json_sha256(digest_payload) != intrinsic_digest:
        raise ValueError(f"{stage} intrinsic stage observation digest mismatch")
    if stage == "grpo":
        return _validate_grpo(
            observation,
            tokenizer=tokenizer,
            reward_replayer=grpo_reward_replayer,
        )
    if stage == "english_continuation":
        return _validate_english(observation)
    return _validate_evolved(observation)


def validate_stage_observation(
    stage: str,
    run_config: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    tokenizer_sha256: str,
    reasoning_format: str,
    parent_checkpoint_sha256: str | None = None,
    parent_sidecar_sha256: str | None = None,
    tokenizer: object | None = None,
    grpo_reward_replayer: object = None,
) -> dict[str, Any]:
    """Validate one observation and join it to descriptor-held chain facts."""
    if stage not in _STAGE_FIELDS:
        raise ValueError(f"unsupported stage observation {stage!r}")
    if not isinstance(run_config, Mapping):
        raise ValueError(f"{stage} run_config must be a mapping")
    observation_field, digest_field, expected_schema = _STAGE_FIELDS[stage]
    if observation_field not in run_config or digest_field not in run_config:
        raise ValueError(f"{stage} stage observation and digest are required")
    observation = _mapping(
        run_config[observation_field], f"{stage} stage observation")
    outer_digest = _sha256(
        run_config[digest_field], f"{stage} outer stage observation digest")
    intrinsic_digest = _sha256(
        observation.get("observation_sha256"),
        f"{stage} intrinsic stage observation digest",
    )
    if outer_digest != intrinsic_digest:
        raise ValueError(f"{stage} outer stage observation digest mismatch")
    if stage not in {
        "grpo", "english_continuation", "evolved_continuation",
    }:
        digest_payload = dict(observation)
        digest_payload.pop("observation_sha256")
        if canonical_json_sha256(digest_payload) != intrinsic_digest:
            raise ValueError(
                f"{stage} intrinsic stage observation digest mismatch")

    if stage == "milestone1":
        clean = validate_milestone1_stage_observation(observation)
        clean_run_config = dict(run_config)
        clean_run_config.pop(observation_field, None)
        clean_run_config.pop(digest_field, None)
        if clean["producer_run_config_sha256"] != canonical_json_sha256(
            clean_run_config
        ):
            raise ValueError("milestone1 observation run-config digest mismatch")
        semantic_details = _validate_milestone_semantics(clean, run_config)
        numpy_seed_words = milestone1_numpy_seed_words(
            clean["execution"]["seed"])
        details = {
            "producer": clean["producer"],
            "update_count": clean["update_count"],
            "segment_count": len(clean["segments"]),
            "initialization_mode": clean["initialization"]["mode"],
            "numpy_seed_material_replayed": True,
            "numpy_seed_word_count": len(numpy_seed_words),
            "numpy_seed_words_sha256": canonical_json_sha256(
                numpy_seed_words),
            **semantic_details,
        }
    else:
        clean = observation
        details = validate_finalized_continuation_stage_observation(
            stage,
            observation,
            tokenizer=tokenizer,
            grpo_reward_replayer=grpo_reward_replayer,
        )
    if stage != "milestone1":
        details.update(validate_continuation_run_config_binding(
            stage, observation, run_config))

    if clean["schema"] != expected_schema:
        raise ValueError(f"{stage} stage observation schema mismatch")
    if clean["stage"] != stage:
        raise ValueError(f"{stage} stage observation stage mismatch")
    if clean["checkpoint_sha256"] != _sha256(
        checkpoint_sha256, f"{stage} held output checkpoint digest"
    ):
        raise ValueError(f"{stage} observation output checkpoint digest mismatch")
    if clean["tokenizer_sha256"] != _sha256(
        tokenizer_sha256, f"{stage} held tokenizer digest"
    ):
        raise ValueError(f"{stage} observation tokenizer digest mismatch")

    parent_bound = False
    if stage != "milestone1":
        if parent_checkpoint_sha256 is None or parent_sidecar_sha256 is None:
            raise ValueError(f"{stage} observation parent facts are required")
        parent = _mapping(clean["parent"], f"{stage} observation parent")
        if parent["checkpoint_sha256"] != _sha256(
            parent_checkpoint_sha256, f"{stage} held parent checkpoint digest"
        ):
            raise ValueError(f"{stage} observation parent checkpoint mismatch")
        if parent["sidecar_sha256"] != _sha256(
            parent_sidecar_sha256, f"{stage} held parent sidecar digest"
        ):
            raise ValueError(f"{stage} observation parent sidecar mismatch")
        parent_bound = True

    if stage == "milestone1":
        observed_reasoning = clean["inputs"]["reasoning_format"]
    elif stage == "grpo":
        observed_reasoning = clean["reasoning_format"]
    elif stage in {"english_continuation", "evolved_continuation"}:
        observed_reasoning = clean["inputs"]["reasoning_format"]
    else:
        observed_reasoning = None
    if observed_reasoning is not None and observed_reasoning != reasoning_format:
        raise ValueError(f"{stage} observation reasoning format mismatch")

    return {
        "schema": expected_schema,
        "observation_sha256": intrinsic_digest,
        "outer_digest_match": True,
        "intrinsic_digest_match": True,
        "checkpoint_bound": True,
        "tokenizer_bound": True,
        "parent_bound": parent_bound,
        "reasoning_format_bound": observed_reasoning is not None,
        "producer_observation": True,
        "independent_receipt": False,
        "training_process_attested": False,
        "capability_authority": False,
        "promotion_authority": False,
        **details,
    }
