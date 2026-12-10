"""Exact end-to-end validation for the sequential checkpoint chain."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import sys
import warnings
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from _sparse_checkpoint_fixture import sparse_checkpoint_load_warning

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))

import validate_checkpoint_chain as chain  # noqa: E402
import checkpoint_sidecar_validation as sidecar_validation  # noqa: E402
import checkpoint_metadata as checkpoint_metadata_module  # noqa: E402
import milestone1_observation as milestone1_observation_module  # noqa: E402
import stage_observation_validation as stage_validation  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    architecture_run_config,
    save_metadata_sidecar,
    sha256_file,
    training_state_path,
)
from main import (  # noqa: E402
    ACTIVE_PREFIX_TRAINING_MODE,
    TinyLanguageModel,
    _validate_active_prefix_training_config,
)
from milestone1_observation import (  # noqa: E402
    MILESTONE1_OBSERVATION_FIELD,
    MILESTONE1_OBSERVATION_SHA256_FIELD,
    canonical_json_sha256,
    finalize_milestone1_stage_observation,
    milestone1_numpy_seed_words,
    normalize_milestone1_update,
    prepare_milestone1_stage_observation,
)
from grpo_prompt_contract import (  # noqa: E402
    GRPO_CANONICAL_TEACHER_PROFILES,
    GRPO_POLICY_LOSS_REPLAY_CONTRACT,
    GRPO_REWARD_REPLAY_CONTRACT,
    GRPO_SCHEDULE_ALGORITHM,
    GRPO_STAGE_OBSERVATION_SCHEMA,
    canonical_grpo_single_step_policy_loss,
    canonical_grpo_teacher_correctness_metrics,
    normalize_grpo_teacher_oracle_material,
    replay_grpo_topic_schedule,
)
from tokenizer import ReasoningTokenizer  # noqa: E402


ARCHITECTURE = {
    "d_model": 32,
    "num_heads": 4,
    "n_layers": 2,
    "n_kv_heads": 4,
    "seq_len": 128,
    "rope_theta": 10000.0,
    "d_ff": 128,
    "use_mla": False,
    "use_moe": False,
    "num_experts": 0,
    "moe_top_k": 2,
    "moe_aux_coef": 0.01,
}
STAGES = (
    "milestone1",
    "grpo",
    "english_continuation",
    "evolved_continuation",
)
_DEFAULT_CHECKPOINT_PAYLOAD = object()
_DEFAULT_REWARD_REPLAYER = object()
_MISSING = object()
_UNSUPPORTED_ACTIVE_PREFIX_MODE = "forged-matching-active-prefix-v0"
_UNSUPPORTED_GRPO_TEACHER_PROFILES = (
    "fixture",
    "production",
    "STANDARD",
    " standard ",
)
_EVOLVED_RAW_TEXT_UPDATE_KEYS = frozenset({
    "instruction",
    "prompt",
    "response",
    "chosen",
    "rejected",
})
_EVOLVED_STRUCTURAL_UPDATE_KEYS = frozenset({"loss", "objective"})
_EVOLVED_RESERVED_METRIC_KEYS = (
    _EVOLVED_RAW_TEXT_UPDATE_KEYS | _EVOLVED_STRUCTURAL_UPDATE_KEYS
)
_MILESTONE1_RESERVED_METRIC_KEYS = frozenset({"loss"})
_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS = frozenset({
    "worst_group_id",
    "num_active_groups",
})
_MILESTONE1_UNSYNCED_RAW_BAD_VALUES = (
    pytest.param(0, id="integer"),
    pytest.param(0.0, id="float"),
    pytest.param(False, id="boolean"),
    pytest.param("host-synchronized", id="text"),
    pytest.param(torch.tensor(0.0), id="scalar-tensor"),
)
_MILESTONE1_UNSYNCED_NORMALIZED_BAD_VALUES = (
    pytest.param(0, id="integer"),
    pytest.param(0.0, id="float"),
    pytest.param(False, id="boolean"),
    pytest.param("host-synchronized", id="text"),
    pytest.param({
        "kind": "tensor_scalar",
        "dtype": "float32",
        "value": 0.0,
    }, id="normalized-tensor-scalar"),
)
_NORMALIZED_METRIC_SCALAR_HOSTILES = (
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "not_a_torch_dtype", "value": 0.5},
        id="unknown-dtype",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "complex64", "value": 0.5},
        id="complex-dtype",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "float32", "value": True},
        id="float-dtype-bool-value",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "bool", "value": 0.5},
        id="bool-dtype-float-value",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "int64", "value": 0.5},
        id="integer-dtype-float-value",
    ),
)
_NORMALIZED_METRIC_SUPPORTED_DTYPES = (
    "bool",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
)
_NORMALIZED_METRIC_INTEGER_DOMAINS = (
    ("uint8", 0, 2**8 - 1),
    ("uint16", 0, 2**16 - 1),
    ("uint32", 0, 2**32 - 1),
    ("uint64", 0, 2**64 - 1),
    ("int8", -(2**7), 2**7 - 1),
    ("int16", -(2**15), 2**15 - 1),
    ("int32", -(2**31), 2**31 - 1),
    ("int64", -(2**63), 2**63 - 1),
)
_NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES = tuple(
    pytest.param(
        {
            "kind": "tensor_scalar",
            "dtype": dtype,
            "value": hostile_value,
        },
        {
            "kind": "tensor_scalar",
            "dtype": dtype,
            "value": control_value,
        },
        id=f"{dtype}-{direction}",
    )
    for dtype, minimum, maximum in _NORMALIZED_METRIC_INTEGER_DOMAINS
    for direction, hostile_value, control_value in (
        ("underflow", minimum - 1, minimum),
        ("overflow", maximum + 1, maximum),
    )
) + (
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "float16", "value": 0.1},
        {
            "kind": "tensor_scalar",
            "dtype": "float16",
            "value": 0.0999755859375,
        },
        id="float16-nonrepresentable",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "bfloat16", "value": 0.1},
        {
            "kind": "tensor_scalar",
            "dtype": "bfloat16",
            "value": 0.10009765625,
        },
        id="bfloat16-nonrepresentable",
    ),
    pytest.param(
        {"kind": "tensor_scalar", "dtype": "float32", "value": 0.1},
        {
            "kind": "tensor_scalar",
            "dtype": "float32",
            "value": 0.10000000149011612,
        },
        id="float32-nonrepresentable",
    ),
)
_NORMALIZED_METRIC_FLOAT_REPRESENTABLE_CONTROLS = tuple(
    pytest.param(dtype, value, id=f"{dtype}-{label}")
    for dtype in ("float16", "bfloat16", "float32", "float64")
    for label, value in (
        ("negative-zero", -0.0),
        ("positive-zero", 0.0),
        ("half", 0.5),
    )
) + (
    pytest.param("float64", 0.1, id="float64-binary64-tenth"),
)
_NORMALIZED_METRIC_MAX_TENSOR_RANK = 64
_NORMALIZED_METRIC_RANK_HOSTILE = {
    "kind": "tensor_digest",
    "dtype": "float32",
    "shape": [1] * _NORMALIZED_METRIC_MAX_TENSOR_RANK + [2],
    "numel": 2,
    "values_sha256": "a" * 64,
}
_NORMALIZED_METRIC_RANK_CONTROL = {
    "kind": "tensor_digest",
    "dtype": "float32",
    "shape": [1] * (_NORMALIZED_METRIC_MAX_TENSOR_RANK - 1) + [2],
    "numel": 2,
    "values_sha256": "a" * 64,
}
_NORMALIZED_METRIC_MILESTONE_SURFACES = (
    "prepare",
    "finalize",
    "standalone",
    "restore",
    "independent-semantics",
    "observation",
    "sidecar",
)
_NORMALIZED_METRIC_CONTINUATION_SURFACES = ("observation", "sidecar")
_NORMALIZED_METRIC_UNSUPPORTED_DTYPES = (
    "not_a_torch_dtype",
    "complex64",
    "complex128",
    "float8_e5m2",
    "qint8",
    "quint8",
    "qint32",
    "bits1x8",
    "privateuse1",
)
_MILESTONE_SOURCE_SEED_TARGETS = (
    pytest.param("run_config", "seed", id="run-config-seed"),
    pytest.param(
        "execution", "python_random_seed", id="python-random-seed"),
    pytest.param(
        "execution", "numpy_random_seed", id="numpy-random-seed"),
    pytest.param("execution", "torch_seed", id="torch-seed"),
    pytest.param("execution", "cuda_seed_all", id="cuda-seed-all"),
)
_MILESTONE_SOURCE_SEED_BAD_VALUES = (
    pytest.param(False, id="bool-false"),
    pytest.param(0.0, id="float-zero"),
)
_MILESTONE_DATA_ORDER_SHUFFLE_SEED_COERCIVE_VALUES = (
    pytest.param(False, id="bool-false"),
    pytest.param(0.0, id="float-zero"),
)
_MILESTONE_CUDNN_HOSTILE_POSTURES = (
    pytest.param("cudnn_benchmark", True, id="benchmark-true"),
    pytest.param("cudnn_deterministic", False, id="deterministic-false"),
)
_MILESTONE_DETERMINISTIC_ALLOWED_POSTURES = (
    pytest.param(False, False, id="not-requested-disabled"),
    pytest.param(False, True, id="ambient-enabled"),
    pytest.param(True, True, id="requested-enabled"),
)
_MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES = (
    pytest.param("synthetic-future", id="synthetic-future"),
    pytest.param("scaled-early-cut", id="scaled-early-cut"),
    pytest.param("scaled-late-cut", id="scaled-late-cut"),
)
_MILESTONE_SEGMENT_EPOCH_SEQUENCE_WITNESSES = (
    pytest.param("scaled-omitted-epoch", id="scaled-omitted-epoch"),
    pytest.param("scaled-reordered-epoch", id="scaled-reordered-epoch"),
)
_MILESTONE_SEGMENT_EPOCH_CONTROLS = (
    pytest.param("synthetic", id="synthetic"),
    pytest.param("scaled-cross-epoch", id="scaled-cross-epoch"),
    pytest.param("scaled-resume", id="scaled-resume"),
)
_MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES = (
    pytest.param(0.0, id="zero"),
    pytest.param(-2e-4, id="negative"),
    pytest.param(0.125, id="positive-drift"),
)
_MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES = (
    pytest.param("batch-shift", id="batch-shift"),
    pytest.param("batch-duplicate", id="batch-duplicate"),
    pytest.param("batch-skip", id="batch-skip"),
    pytest.param("source-shift", id="source-shift"),
    pytest.param("source-duplicate", id="source-duplicate"),
    pytest.param("source-skip", id="source-skip"),
    pytest.param("source-reordered", id="source-reordered"),
    pytest.param("batch-bool", id="batch-bool"),
    pytest.param("batch-float", id="batch-float"),
    pytest.param("source-bool", id="source-bool"),
    pytest.param("source-float", id="source-float"),
)
_MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES = (
    pytest.param("single-segment-two-epoch", id="two-epoch"),
    pytest.param("synthetic-resume-segment", id="resume-segment"),
)
_OBSERVATION_FIELDS = {
    "milestone1": (
        MILESTONE1_OBSERVATION_FIELD,
        MILESTONE1_OBSERVATION_SHA256_FIELD,
    ),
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


def _milestone_source_seed_type_match(scope: str, field: str) -> str:
    return re.escape(
        f"milestone-1 source seed {scope}.{field} must be an integer")


def _milestone_data_order_shuffle_seed_match(target: str) -> str:
    field = (
        "execution.shuffle_seed"
        if target == "execution"
        else "settings.data_order.shuffle_seed"
    )
    return re.escape(
        f"milestone-1 synthetic {field} must be the non-boolean integer 0")


def _milestone_cudnn_posture_match(field: str) -> str:
    expected = "false" if field == "cudnn_benchmark" else "true"
    return re.escape(f"{field} must be {expected}")


def _milestone_deterministic_implication_match() -> str:
    return re.escape(
        "requested deterministic algorithms require "
        "deterministic_algorithms=true")


def _milestone_segment_epoch_ownership_match() -> str:
    return r"milestone-1 segment \d+ update epochs must cover exactly"


def _milestone_synthetic_update_learning_rate_match() -> str:
    return (
        r"milestone-1 synthetic update \d+ learning rate must equal "
        r"0\.0002"
    )


def _milestone_synthetic_update_coordinate_match(witness: str) -> str:
    if witness in {"batch-bool", "batch-float"}:
        return r"update(?: \d+)? batch must be an integer"
    if witness in {"source-bool", "source-float"}:
        return r"source[_ ]batch[_ ]index must be an integer"
    return r"milestone-1 synthetic update \d+ coordinates must match list position"


def _milestone_synthetic_segment_topology_match() -> str:
    return r"milestone-1 synthetic observation requires exactly one fresh 0->1 segment"


def _milestone_synthetic_initialization_match() -> str:
    return re.escape(
        "milestone-1 synthetic initialization must be scratch with null "
        "parent digests")


def _milestone_synthetic_run_config_mode_match() -> str:
    return re.escape(
        "milestone-1 synthetic run_config mode must be 'scratch'")


def _numpy_random_state_from_seed(seed: int) -> dict:
    numpy = pytest.importorskip("numpy")
    seed_words = milestone1_numpy_seed_words(seed)
    probe = numpy.random.RandomState(0)
    probe.seed(seed_words[0] if len(seed_words) == 1 else seed_words)
    name, state, pos, has_gauss, cached_gaussian = probe.get_state()
    return {
        "name": str(name),
        "state": state.astype("uint32").tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _finalize_fixture_observation(value: dict) -> dict:
    observation = deepcopy(value)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return observation


def _fixture_grpo_prompt(
    topic: str,
    signature: str,
    reasoning_format: str,
) -> str:
    opener = "<think>" if reasoning_format == "think-v1" else "<thought>"
    return (
        f"Write strict ISO C11 implementing `{signature}` for: {topic}\n"
        f"{opener}\n"
    )


def _fixture_grpo_rollout_projection(
    prompt_token_ids: list[int],
    candidate_token_ids: list[list[int]],
    *,
    pad_id: int,
) -> dict:
    rollout_width = max(
        len(prompt_token_ids) + len(row) for row in candidate_token_ids)
    padded_inputs = []
    action_masks = []
    for row in candidate_token_ids:
        padding = rollout_width - len(prompt_token_ids) - len(row)
        padded_inputs.append([
            *prompt_token_ids, *row, *([pad_id] * padding)])
        action_masks.append([
            *([False] * len(prompt_token_ids)),
            *([True] * len(row)),
            *([False] * padding),
        ])
    input_digests = [
        canonical_json_sha256(row) for row in padded_inputs]
    mask_digests = [
        canonical_json_sha256(row) for row in action_masks]
    return {
        "prompt_token_ids": list(prompt_token_ids),
        "prompt_token_count": len(prompt_token_ids),
        "prompt_token_sha256": canonical_json_sha256(prompt_token_ids),
        "rollout_input_sha256": input_digests,
        "rollout_input_batch_sha256": canonical_json_sha256(input_digests),
        "action_mask_sha256": mask_digests,
        "action_mask_batch_sha256": canonical_json_sha256(mask_digests),
        "rollout_width": rollout_width,
        "action_mask_true_count": sum(map(len, candidate_token_ids)),
    }


_GRPO_PROMPT_ROLLOUT_FIELDS = tuple(
    _fixture_grpo_rollout_projection(
        [20, 21], [[10, 2], [11, 12, 13]], pad_id=0))


class _FixtureGrpoRewardVerifier:
    container_mode = True
    require_distinct_outputs = True


class _FixtureGrpoRewardReplayer:
    verifier = _FixtureGrpoRewardVerifier()

    def __init__(self, rewards=(1.0, 2.0)):
        if not rewards:
            raise ValueError("fixture reward vector must be nonempty")
        self.rewards = list(rewards)
        self.call_count = 0

    def correctness_reward_corroborated_checked(self, _code, _tests):
        reward = self.rewards[self.call_count % len(self.rewards)]
        self.call_count += 1
        return reward


def _validate_chain(*args, **kwargs):
    kwargs.setdefault(
        "grpo_reward_replayer", _FixtureGrpoRewardReplayer())
    return chain.validate_sequential_checkpoint_chain(*args, **kwargs)


def _normalized_update(*, objective: str | None = None) -> dict:
    metrics: dict = {}
    update = {
        "index": 0,
        "loss": 1.0,
        "metrics": metrics,
        "metrics_sha256": canonical_json_sha256(metrics),
    }
    if objective is not None:
        update["objective"] = objective
    return update


def _grpo_observation(
    *, checkpoint_sha256: str, tokenizer_sha256: str,
    parent_checkpoint_sha256: str, parent_sidecar_sha256: str,
    reasoning_format: str = "thought-legacy",
    tokenizer: object | None = None,
) -> dict:
    prompts = ["fixture topic"]
    teacher_signature = "int fixture(void);"
    prompt = _fixture_grpo_prompt(
        "fixture topic", teacher_signature, reasoning_format)
    candidate_rows, candidate_digests, candidate_batch_digest = (
        _fixture_grpo_candidate_material())
    (
        candidate_completions,
        candidate_completion_digests,
        candidate_completion_batch_digest,
        candidate_reasoning_closed,
    ) = _fixture_grpo_completion_material()
    if tokenizer is None:
        candidate_token_ids = [[10, 2], [11, 12, 13]]
        candidate_eos_terminated = [True, False]
        max_new_tokens = 3
        prompt_token_ids = [20, 21]
        pad_id = 0
    else:
        candidate_token_ids = [
            [*tokenizer.encode(completion), tokenizer.eos_id]
            for completion in candidate_completions
        ]
        candidate_eos_terminated = [True] * len(candidate_token_ids)
        max_new_tokens = max(map(len, candidate_token_ids))
        prompt_token_ids = tokenizer.encode(prompt)[:ARCHITECTURE["seq_len"]]
        pad_id = tokenizer.pad_id
    candidate_token_digests = [
        canonical_json_sha256(row) for row in candidate_token_ids
    ]
    rollout_projection = _fixture_grpo_rollout_projection(
        prompt_token_ids, candidate_token_ids, pad_id=pad_id)
    teacher_rows, teacher_digest, grading_digest = (
        _fixture_grpo_teacher_test_material(teacher_signature))
    updates = [{
        "index": 0,
        "epoch": 0,
        "topic": "fixture topic",
        "teacher_signature": teacher_signature,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "teacher_oracle_tests": teacher_rows,
        "teacher_oracle_sha256": teacher_digest,
        "grading_tests_sha256": grading_digest,
        "oracle_test_count": 1,
        "candidate_rows": candidate_rows,
        "candidate_count": 2,
        "candidate_sha256": candidate_digests,
        "candidate_batch_sha256": candidate_batch_digest,
        "candidate_completions": candidate_completions,
        "candidate_completion_sha256": candidate_completion_digests,
        "candidate_completion_batch_sha256": (
            candidate_completion_batch_digest),
        "candidate_reasoning_closed": candidate_reasoning_closed,
        "candidate_token_ids": candidate_token_ids,
        "candidate_token_sha256": candidate_token_digests,
        "candidate_token_batch_sha256": canonical_json_sha256(
            candidate_token_digests),
        "candidate_eos_terminated": candidate_eos_terminated,
        **rollout_projection,
        "reward_mode": "teacher_correctness",
        "policy_loss": canonical_grpo_single_step_policy_loss(
            [1.0, 2.0],
            prompt_token_count=len(prompt_token_ids),
            candidate_token_ids=candidate_token_ids,
            rollout_width=rollout_projection["rollout_width"],
        ),
        "rewards": [1.0, 2.0],
        "blend_weight": 1.0,
        "metrics": {
            "advantage_mean": 0.0,
            "advantage_std": 1.0,
            "clip_fraction": 0.0,
            "approx_kl": 0.0,
            "reward_mean": 1.5,
        },
    }]
    schedule_slots = [{
        "index": 0,
        "epoch": 0,
        "position": 0,
        "topic": "fixture topic",
        "outcome": "updated",
        "update_index": 0,
    }]
    return _finalize_fixture_observation({
        "schema": GRPO_STAGE_OBSERVATION_SCHEMA,
        "stage": "grpo",
        "parent": {
            "checkpoint_sha256": parent_checkpoint_sha256,
            "sidecar_sha256": parent_sidecar_sha256,
        },
        "tokenizer_sha256": tokenizer_sha256,
        "reasoning_format": reasoning_format,
        "prompt_pool": {
            "count": len(prompts),
            "sha256": canonical_json_sha256(prompts),
            "topics": prompts,
        },
        "execution": {
            "seed": 0,
            "schedule_algorithm": GRPO_SCHEDULE_ALGORITHM,
            "torch_seed": 0,
            "epochs": 1,
            "topics_per_epoch": 1,
            "group_size": 2,
            "max_new_tokens": max_new_tokens,
            "seq_len": ARCHITECTURE["seq_len"],
            "temperature": 1.0,
            "top_k": 50,
            "device": "cpu",
            "python_version": "fixture",
            "torch_version": "fixture",
            "deterministic_algorithms": False,
            "cudnn_benchmark": False,
        },
        "optimizer": {"name": "AdamW", "lr": 1e-4},
        "loss": {
            "name": "GRPOLoss",
            "epsilon": 0.2,
            "beta": 0.0,
            "advantage_eps": 1e-8,
            "masked_mean_eps": 1e-8,
            "gradient_clip_norm": 1.0,
            "recorded_component": "single_step_on_policy",
            "policy_loss_replay_contract": (
                GRPO_POLICY_LOSS_REPLAY_CONTRACT),
            "policy_loss_replay_device": "cpu",
        },
        "reward": {
            "mode": "teacher_correctness_corroborated",
            "strict_only": True,
            "container_mode": True,
            "require_distinct_outputs": True,
            "outcome_replay_contract": GRPO_REWARD_REPLAY_CONTRACT,
            "infrastructure_fail_closed": True,
        },
        "teacher": {
            "telemetry_model_label": "fixture-teacher",
            "base_url": "http://127.0.0.1:8000/v1",
            "max_tokens": 256,
            "reasoning_effort": None,
            "samples_per_call": 2,
            "teacher_profile": "auto",
            "api_key_recorded": False,
            "service_identity_attested": False,
        },
        "update_count": len(updates),
        "updates": updates,
        "updates_sha256": canonical_json_sha256(updates),
        "schedule_slot_count": len(schedule_slots),
        "schedule_slots": schedule_slots,
        "schedule_slots_sha256": canonical_json_sha256(schedule_slots),
        "raw_teacher_tests_recorded": True,
        "raw_candidates_recorded": True,
        "raw_candidate_completions_recorded": True,
        "raw_candidate_token_ids_recorded": True,
        "raw_prompt_token_ids_recorded": True,
        "policy_loss_recorded": True,
        "total_optimization_loss_recorded": False,
        "moe_auxiliary_loss_recorded": False,
        "total_optimization_loss_attested": False,
        "cross_version_policy_loss_replay_attested": False,
        "accelerator_policy_loss_replay_attested": False,
        "raw_prompts_recorded": False,
        "skipped_topic_observations_recorded": True,
        "complete_schedule_attested": False,
        "skip_reason_truth_attested": False,
        "external_teacher_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "causal_process_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
        "checkpoint_sha256": checkpoint_sha256,
    })


def _fixture_grpo_teacher_test_material(
    signature: str = "int fixture(void);",
) -> tuple[list[dict], str, str]:
    rows: list = [
        {
            "testbench": (
                "#include <assert.h>\n"
                f"{signature}\n"
                "int main(void){assert(fixture()==1);return 0;}\n"
            ),
            "discriminating": True,
        },
        {
            "testbench": (
                f"{signature}\n"
                "int main(void){return fixture()==1?0:1;}\n"
            ),
            "discriminating": False,
        },
    ]
    grading_rows = [rows[0]]
    return (
        rows,
        canonical_json_sha256({"signature": signature, "tests": rows}),
        canonical_json_sha256(grading_rows),
    )


def _refresh_grpo_teacher_test_material(update: dict) -> None:
    material = normalize_grpo_teacher_oracle_material(
        teacher_signature=update["teacher_signature"],
        teacher_oracle_tests=update["teacher_oracle_tests"],
        label="fixture",
    )
    for key in (
        "teacher_oracle_tests",
        "teacher_oracle_sha256",
        "grading_tests_sha256",
        "oracle_test_count",
    ):
        update[key] = material[key]


def _fixture_grpo_candidate_material() -> tuple[list[dict], list[str], str]:
    rows = [
        {
            "code": "int fixture(void) { return 1; }",
            "testbench": "",
        },
        {
            "code": "",
            "testbench": "",
        },
    ]
    digests = [canonical_json_sha256(row) for row in rows]
    return rows, digests, canonical_json_sha256(digests)


def _fixture_grpo_completion_material(
) -> tuple[list[str], list[str], str, list[bool]]:
    completions = [
        "reasoning</thought> int fixture(void) { return 1; }",
        "truncated reasoning",
    ]
    digests = [
        hashlib.sha256(completion.encode("utf-8")).hexdigest()
        for completion in completions
    ]
    return (
        completions,
        digests,
        canonical_json_sha256(digests),
        [True, False],
    )


class _FixtureGrpoTokenReplayTokenizer:
    vocab_size = 32
    eos_id = 2
    pad_id = 0

    def encode(self, _text):
        return [20, 21]

    def decode(self, token_ids):
        values = tuple(token_ids)
        if values == ():
            return ""
        if values == (10,):
            return "reasoning</thought> int fixture(void) { return 1; }"
        if values == (0, 10):
            return "reasoning</thought> int fixture(void) { return 1; }"
        if values == (11, 12, 13):
            return "truncated reasoning"
        if values == (14,):
            return "unrelated completion"
        raise ValueError(f"unexpected fixture token row {values!r}")


def _refresh_grpo_token_digests(update: dict) -> None:
    digests = [
        canonical_json_sha256(row) for row in update["candidate_token_ids"]
    ]
    update["candidate_token_sha256"] = digests
    update["candidate_token_batch_sha256"] = canonical_json_sha256(digests)


def _refresh_grpo_token_material(update: dict) -> None:
    token_rows = [[10, 2], [11, 12, 13]]
    update.update({
        "candidate_token_ids": token_rows,
        "candidate_eos_terminated": [True, False],
    })
    _refresh_grpo_token_digests(update)


def _refresh_grpo_rollout_material(update: dict) -> None:
    update.update(_fixture_grpo_rollout_projection(
        [20, 21], update["candidate_token_ids"], pad_id=0))
    update["policy_loss"] = canonical_grpo_single_step_policy_loss(
        update["rewards"],
        prompt_token_count=update["prompt_token_count"],
        candidate_token_ids=update["candidate_token_ids"],
        rollout_width=update["rollout_width"],
    )


def _refresh_grpo_candidate_material(update: dict) -> None:
    rows, digests, batch_digest = _fixture_grpo_candidate_material()
    update.update({
        "candidate_rows": rows,
        "candidate_count": len(rows),
        "candidate_sha256": digests,
        "candidate_batch_sha256": batch_digest,
    })


def _refresh_grpo_completion_material(update: dict) -> None:
    completions, digests, batch_digest, closed = (
        _fixture_grpo_completion_material())
    update.update({
        "candidate_completions": completions,
        "candidate_completion_sha256": digests,
        "candidate_completion_batch_sha256": batch_digest,
        "candidate_reasoning_closed": closed,
    })


def _english_observation(
    *, checkpoint_sha256: str, tokenizer_sha256: str,
    parent_checkpoint_sha256: str, parent_sidecar_sha256: str,
    reasoning_format: str,
) -> dict:
    updates = [_normalized_update()]
    return _finalize_fixture_observation({
        "schema": "english-continuation-observation-v1",
        "stage": "english_continuation",
        "parent": {
            "checkpoint_sha256": parent_checkpoint_sha256,
            "sidecar_sha256": parent_sidecar_sha256,
        },
        "tokenizer_sha256": tokenizer_sha256,
        "inputs": {
            "verified_source_sha256": "6" * 64,
            "converted_jsonl_sha256": "7" * 64,
            "converted_row_count": 1,
            "reasoning_format": reasoning_format,
            "require_verification": True,
        },
        "execution": {
            "seed": 0,
            "torch_seed": 0,
            "epochs": 1,
            "batch_size": 4,
            "seq_len": ARCHITECTURE["seq_len"],
            "shuffle_seed": 0,
            "allow_truncation": False,
            "device": "cpu",
            "python_version": "fixture",
            "torch_version": "fixture",
            "deterministic_algorithms": False,
            "cudnn_benchmark": False,
            "cudnn_deterministic": False,
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 2e-4,
            "constructor_defaults_bound_by_torch_version": True,
        },
        "loss": {
            "name": "SFTGOLoss",
            "alpha": 0.5,
            "num_groups": 4,
            "doxastele_alpha": 0.3,
            "alpha_diff": 0.0,
            "sync_metrics": False,
            "gradient_clip_norm": 1.0,
            "response_only_labels": True,
        },
        "update_count": len(updates),
        "updates": updates,
        "updates_sha256": canonical_json_sha256(updates),
        "raw_training_rows_recorded": False,
        "producer_observation": True,
        "independent_receipt": False,
        "cross_device_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "corpus_causality_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
        "checkpoint_sha256": checkpoint_sha256,
    })


def _evolved_refinement_settings() -> dict:
    return {
        "seq_len": ARCHITECTURE["seq_len"],
        "shuffle_seed": 0,
        "alpha_diff": 0.0,
        "reference_model_required": True,
        "reference_sync_after_sft": True,
        "loss": {"name": "DPOLoss", "beta": 0.1, "label_smoothing": 0.0},
        "optimizers": [
            {
                "name": "MuonOptimizer",
                "parameter_rule": "trainable rank-2 excluding embed and lm_head",
                "learning_rate": 0.003,
                "momentum": 0.9,
                "nesterov": True,
                "newton_schulz_steps": 3,
                "weight_decay": 0.0,
            },
            {
                "name": "SOAPOptimizer",
                "parameter_rule": "all remaining trainable parameters",
                "learning_rate": 1e-4,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": 0.0,
                "precondition_freq": 2,
                "max_precondition_dim": 512,
            },
        ],
        "gradient_clip_norm": 1.0,
    }


def _evolved_observation(
    *, checkpoint_sha256: str, tokenizer_sha256: str,
    parent_checkpoint_sha256: str, parent_sidecar_sha256: str,
    reasoning_format: str,
    refinement_enabled: bool = False,
) -> dict:
    sft_updates = [_normalized_update()]
    refinement_updates = (
        [_normalized_update(objective="dpo")]
        if refinement_enabled else []
    )
    preference_inputs = (
        [{
            "role": "default",
            "sha256": "e" * 64,
            "pairs": 1,
            "manifest_sha256": "f" * 64,
            "manifest_schema_version": 3,
        }]
        if refinement_enabled else []
    )
    return _finalize_fixture_observation({
        "schema": "evolved-continuation-observation-v1",
        "stage": "evolved_continuation",
        "parent": {
            "checkpoint_sha256": parent_checkpoint_sha256,
            "sidecar_sha256": parent_sidecar_sha256,
        },
        "tokenizer_sha256": tokenizer_sha256,
        "inputs": {
            "sources": [
                {
                    "role": "strict_c",
                    "source_sha256": "8" * 64,
                    "converted_jsonl_sha256": "9" * 64,
                    "converted_row_count": 1,
                },
                {
                    "role": "english",
                    "source_sha256": "a" * 64,
                    "converted_jsonl_sha256": "b" * 64,
                    "converted_row_count": 1,
                },
            ],
            "combined_jsonl_sha256": "c" * 64,
            "combined_row_count": 2,
            "preference_inputs": preference_inputs,
            "preference_pair_count": len(preference_inputs),
            "default_preference_posture": (
                "prebuilt_manifest_bound"
                if refinement_enabled
                else "omitted_phase5_control"
            ),
            "reasoning_format": reasoning_format,
            "require_verification": True,
        },
        "execution": {
            "seed": 0,
            "torch_seed": 0,
            "cuda_seed_all": False,
            "device": "cpu",
            "python_version": "fixture",
            "torch_version": "fixture",
            "requested_deterministic": False,
            "deterministic_algorithms": False,
            "cublas_workspace_config": None,
            "cudnn_benchmark": False,
            "cudnn_deterministic": False,
        },
        "sft": {
            "settings": {
                "epochs": 1,
                "batch_size": 4,
                "seq_len": ARCHITECTURE["seq_len"],
                "shuffle_seed": 0,
                "allow_truncation": False,
                "optimizer": {
                    "name": "AdamW",
                    "learning_rate": 2e-4,
                    "constructor_defaults_bound_by_torch_version": True,
                },
                "loss": {
                    "name": "SFTGOLoss",
                    "alpha": 0.5,
                    "num_groups": 4,
                    "doxastele_alpha": 0.3,
                    "alpha_diff": 0.0,
                    "sync_metrics": False,
                    "gradient_clip_norm": 1.0,
                    "response_only_labels": True,
                },
            },
            "update_count": len(sft_updates),
            "updates": sft_updates,
            "updates_sha256": canonical_json_sha256(sft_updates),
        },
        "refinement": {
            "enabled": refinement_enabled,
            "objective": "dpo" if refinement_enabled else None,
            "pair_count": len(preference_inputs),
            "settings": (
                _evolved_refinement_settings()
                if refinement_enabled else None
            ),
            "update_count": len(refinement_updates),
            "updates": refinement_updates,
            "updates_sha256": canonical_json_sha256(refinement_updates),
        },
        "raw_training_rows_recorded": False,
        "raw_preference_rows_recorded": False,
        "producer_observation": True,
        "independent_receipt": False,
        "cross_device_determinism_attested": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "corpus_causality_attested": False,
        "preference_causality_attested": False,
        "quality_authority": False,
        "capability_authority": False,
        "benchmark_authority": False,
        "promotion_authority": False,
        "checkpoint_sha256": checkpoint_sha256,
    })


def _bind_fixture_continuation_run_config(
    run_config: dict,
    stage: str,
    observation: dict,
) -> None:
    """Populate the stage-local run-config surface emitted by V18 producers."""
    execution = observation["execution"]
    if stage == "grpo":
        run_config.update({
            "epochs": execution["epochs"],
            "topics_per_epoch": execution["topics_per_epoch"],
            "group_size": execution["group_size"],
            "max_new_tokens": execution["max_new_tokens"],
            "lr": observation["optimizer"]["lr"],
            "seed": execution["seed"],
            "schedule_algorithm": execution["schedule_algorithm"],
            "strict_reward": observation["reward"]["strict_only"],
            "device": execution["device"],
            "deterministic_algorithms": execution[
                "deterministic_algorithms"],
            "cudnn_benchmark": execution["cudnn_benchmark"],
        })
        return
    inputs = observation["inputs"]
    if stage == "english_continuation":
        run_config.update({
            "dataset_json_sha256": inputs["verified_source_sha256"],
            "jsonl_sha256": inputs["converted_jsonl_sha256"],
            "jsonl_rows": inputs["converted_row_count"],
            "reasoning_format": inputs["reasoning_format"],
            "require_verification": inputs["require_verification"],
            "epochs": execution["epochs"],
            "batch_size": execution["batch_size"],
            "alpha_diff": observation["loss"]["alpha_diff"],
            "allow_truncation": execution["allow_truncation"],
            "shuffle_seed": execution["shuffle_seed"],
            "seed": execution["seed"],
            "lr": observation["optimizer"]["learning_rate"],
            "device": execution["device"],
            "deterministic_algorithms": execution[
                "deterministic_algorithms"],
            "cudnn_benchmark": execution["cudnn_benchmark"],
            "cudnn_deterministic": execution["cudnn_deterministic"],
        })
        return
    assert stage == "evolved_continuation"
    sources = inputs["sources"]
    preferences = inputs["preference_inputs"]
    sft_settings = observation["sft"]["settings"]
    stage_run_config = {
        "source_inputs": [
            {
                "role": source["role"],
                "path": f"/fixture/{source['role']}.json",
                "sha256": source["source_sha256"],
            }
            for source in sources
        ],
        "component_jsonl": [
            {
                "role": source["role"],
                "path": f"/fixture/{source['role']}.jsonl",
                "sha256": source["converted_jsonl_sha256"],
                "rows": source["converted_row_count"],
            }
            for source in sources
        ],
        "jsonl_sha256": inputs["combined_jsonl_sha256"],
        "jsonl_rows": inputs["combined_row_count"],
        "preference_inputs": [
            {
                **preference,
                "path": f"/fixture/preference-{index}.jsonl",
                **({
                    "manifest_path": (
                        f"/fixture/preference-{index}.manifest.json"
                    ),
                } if "manifest_sha256" in preference else {}),
            }
            for index, preference in enumerate(preferences)
        ],
        "preference_pair_count": inputs["preference_pair_count"],
        "preference_update_count": observation["refinement"]["update_count"],
        "default_preference_posture": inputs["default_preference_posture"],
        "reasoning_format": inputs["reasoning_format"],
        "require_verification": inputs["require_verification"],
        "training_seed": execution["seed"],
        "epochs": sft_settings["epochs"],
        "batch_size": sft_settings["batch_size"],
        "alpha_diff": sft_settings["loss"]["alpha_diff"],
        "allow_truncation": sft_settings["allow_truncation"],
        "shuffle_seed": sft_settings["shuffle_seed"],
        "lr": sft_settings["optimizer"]["learning_rate"],
        "device": execution["device"],
        "cuda_seed_all": execution["cuda_seed_all"],
        "deterministic_algorithms": execution["requested_deterministic"],
        "cublas_workspace_config": execution["cublas_workspace_config"],
        "cudnn_benchmark": execution["cudnn_benchmark"],
        "cudnn_deterministic": execution["cudnn_deterministic"],
    }
    if observation["refinement"]["enabled"]:
        stage_run_config.update({
            "refinement_seq_len": ARCHITECTURE["seq_len"],
            "refinement_objective": "dpo",
            "refinement_beta": 0.1,
            "refinement_alpha_diff": 0.0,
            "refinement_shuffle_seed": 0,
        })
    run_config.update(stage_run_config)


def _model_state(vocab_size: int) -> dict[str, torch.Tensor]:
    return dict(TinyLanguageModel(
        vocab_size=vocab_size,
        **ARCHITECTURE,
    ).state_dict())


def _checkpoint_payload(
    vocab_size: int,
    payload,
    state_mutator,
):
    if payload is _DEFAULT_CHECKPOINT_PAYLOAD:
        payload = _model_state(vocab_size)
    if state_mutator is not None:
        if not isinstance(payload, dict):
            raise TypeError("state_mutator requires a checkpoint mapping")
        state_mutator(payload)
    return payload


def _changed_grpo_checkpoint_payload(payload):
    """Clone a valid fixture state and change one finite floating parameter."""
    if not isinstance(payload, dict):
        return payload
    changed = {
        name: value.clone() if torch.is_tensor(value) else value
        for name, value in payload.items()
    }
    for name in sorted(key for key in changed if isinstance(key, str)):
        tensor = changed[name]
        if (
            not torch.is_tensor(tensor)
            or tensor.layout != torch.strided
            or tensor.device.type != "cpu"
            or not tensor.is_contiguous()
            or not tensor.is_floating_point()
            or tensor.numel() == 0
            or not torch.isfinite(tensor).all().item()
        ):
            continue
        tensor.view(-1)[0].add_(1.0)
        return changed
    return changed


def _attach_stage_observation(
    run_config: dict,
    *,
    stage: str,
    checkpoint: Path,
    tokenizer_path: Path,
    parent: Path | None,
    reasoning_format: str,
) -> None:
    checkpoint_sha256 = sha256_file(checkpoint)
    tokenizer_sha256 = sha256_file(tokenizer_path)
    if stage == "milestone1":
        update = normalize_milestone1_update(
            {"loss": 1.0},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )
        prepared = prepare_milestone1_stage_observation(
            producer="train_synthetic_weights",
            updates=[update],
            segments=[{
                "kind": "fresh",
                "start_epoch": 0,
                "end_epoch": 1,
                "start_step": 0,
                "end_step": 1,
                "update_start_index": 0,
                "update_end_index": 1,
                "runtime": {
                    "device": "cpu",
                    "python_version": "fixture",
                    "torch_version": "fixture",
                    "requested_deterministic_algorithms": False,
                    "deterministic_algorithms": False,
                    "cudnn_benchmark": False,
                    "cudnn_deterministic": True,
                },
            }],
            tokenizer_sha256=tokenizer_sha256,
            training_jsonl_sha256=run_config["jsonl_sha256"],
            reasoning_format=reasoning_format,
            initialization={
                "mode": "scratch",
                "checkpoint_sha256": None,
                "sidecar_sha256": None,
            },
            execution={
                "seed": 0,
                "python_random_seed": 0,
                "numpy_random_seed": 0,
                "torch_seed": 0,
                "cuda_seed_all": 0,
                "epochs": 1,
                "batch_size": 4,
                "seq_len": ARCHITECTURE["seq_len"],
                "shuffle_seed": 0,
                "allow_truncation": False,
                "device": "cpu",
                "python_version": "fixture",
                "torch_version": "fixture",
                "requested_deterministic_algorithms": False,
                "deterministic_algorithms": False,
                "cudnn_benchmark": False,
                "cudnn_deterministic": True,
            },
            settings={
                "data_order": {
                    "mode": "deterministic_pre_batch_shuffle",
                    "shuffle_seed": 0,
                },
                "optimizer": {
                    "name": "AdamW",
                    "learning_rate": 2e-4,
                    "constructor_defaults_bound_by_torch_version": True,
                    "scheduler": None,
                },
                "loss": {
                    "name": "SFTGOLoss",
                    "alpha": 0.5,
                    "num_groups": 4,
                    "doxastele_alpha": 0.3,
                    "alpha_diff": 0.0,
                    "sync_metrics": False,
                    "gradient_clip_norm": 1.0,
                    "response_only_labels": True,
                },
                "precision": {"autocast": False},
            },
            run_config=run_config,
        )
        observation = finalize_milestone1_stage_observation(
            prepared, checkpoint_sha256)
    else:
        assert parent is not None
        parent_checkpoint_sha256 = sha256_file(parent)
        parent_sidecar_sha256 = sha256_file(training_state_path(parent))
        if stage == "grpo":
            observation = _grpo_observation(
                checkpoint_sha256=checkpoint_sha256,
                tokenizer_sha256=tokenizer_sha256,
                parent_checkpoint_sha256=parent_checkpoint_sha256,
                parent_sidecar_sha256=parent_sidecar_sha256,
                reasoning_format=reasoning_format,
                tokenizer=ReasoningTokenizer.load(tokenizer_path),
            )
        elif stage == "english_continuation":
            observation = _english_observation(
                checkpoint_sha256=checkpoint_sha256,
                tokenizer_sha256=tokenizer_sha256,
                parent_checkpoint_sha256=parent_checkpoint_sha256,
                parent_sidecar_sha256=parent_sidecar_sha256,
                reasoning_format=reasoning_format,
            )
        elif stage == "evolved_continuation":
            observation = _evolved_observation(
                checkpoint_sha256=checkpoint_sha256,
                tokenizer_sha256=tokenizer_sha256,
                parent_checkpoint_sha256=parent_checkpoint_sha256,
                parent_sidecar_sha256=parent_sidecar_sha256,
                reasoning_format=reasoning_format,
            )
        else:  # pragma: no cover - helper is called only for STAGES.
            raise AssertionError(stage)
        _bind_fixture_continuation_run_config(
            run_config, stage, observation)
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    run_config[observation_field] = observation
    run_config[digest_field] = observation["observation_sha256"]


def _publish_stage(
    root: Path,
    stage: str,
    tokenizer_path: Path,
    *,
    vocab_size: int,
    checkpoint_payload,
    parent: Path | None = None,
    architecture: dict | None = None,
    reasoning_format: str = "thought-legacy",
    manifest_path: Path | None = None,
) -> Path:
    checkpoint = root / f"{stage}.pt"
    torch.save(checkpoint_payload, checkpoint)
    source = {"reasoning_format": reasoning_format}
    if stage == "milestone1":
        source.update({
            "mode": "scratch",
            "jsonl_sha256": "d" * 64,
            "batch_size": 4,
            "alpha_diff": 0.0,
            "require_verification": True,
            "allow_truncation": False,
            "seed": 0,
            "device": "cpu",
            "deterministic_algorithms": False,
        })
    if manifest_path is not None:
        source.update({
            "tokenizer_manifest": str(manifest_path.resolve()),
            "tokenizer_manifest_sha256": sha256_file(manifest_path),
        })
    if parent is not None:
        source.update({
            "base_checkpoint": str(parent.resolve()),
            "base_checkpoint_sha256": sha256_file(parent),
            "base_checkpoint_training_state_sha256": sha256_file(
                training_state_path(parent)),
        })
    run_config = architecture_run_config(
        architecture or ARCHITECTURE,
        source_run_config=source,
        stage=stage,
        vocab_size=vocab_size,
        tokenizer_sha256=sha256_file(tokenizer_path),
    )
    _attach_stage_observation(
        run_config,
        stage=stage,
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        parent=parent,
        reasoning_format=reasoning_format,
    )
    save_metadata_sidecar(checkpoint, run_config)
    return checkpoint


def _chain(
    tmp_path: Path,
    *,
    declared_vocab_size: int | None = None,
    checkpoint_payload=_DEFAULT_CHECKPOINT_PAYLOAD,
    state_mutator=None,
    grpo_changes_state: bool = True,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer = ReasoningTokenizer.train(
        ["sequential checkpoint chain tokenizer"] * 40,
        vocab_size=512,
    )
    tokenizer.save(tokenizer_path)
    checkpoint_payload = _checkpoint_payload(
        tokenizer.vocab_size, checkpoint_payload, state_mutator)
    if declared_vocab_size is None:
        declared_vocab_size = tokenizer.vocab_size
    paths = {}
    parent = None
    for stage in STAGES:
        if stage == "grpo" and grpo_changes_state:
            checkpoint_payload = _changed_grpo_checkpoint_payload(
                checkpoint_payload)
        paths[stage] = _publish_stage(
            tmp_path,
            stage,
            tokenizer_path,
            vocab_size=declared_vocab_size,
            checkpoint_payload=checkpoint_payload,
            parent=parent,
        )
        parent = paths[stage]
    return tokenizer_path, paths


def _write_manifest_source(
    path: Path,
    *,
    rows: int,
    label: str,
) -> list[str]:
    items = [
        {
            "instruction": f"{label} instruction {index}",
            "response": f"<think>{label} reason {index}</think>answer {index}",
        }
        for index in range(rows)
    ]
    payload = "".join(
        json.dumps(item, sort_keys=True) + "\n" for item in items)
    path.write_text(payload, encoding="utf-8")
    return [
        f"{item['instruction']}\n{item['response']}" for item in items
    ]


def _manifest_chain(
    tmp_path: Path,
    *,
    manifest_mutator=None,
    tokenizer_corpus: list[str] | None = None,
    compact_tokenizer: bool = False,
    declared_vocab_size: int | None = None,
    checkpoint_payload=_DEFAULT_CHECKPOINT_PAYLOAD,
    state_mutator=None,
    grpo_changes_state: bool = True,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    recorded_source_path = "/verified/source.jsonl"
    source_path = tmp_path / "source.jsonl"
    training_corpus = _write_manifest_source(
        source_path, rows=40, label="training")
    if tokenizer_corpus is None:
        tokenizer_corpus = training_corpus
    tokenizer_path = tmp_path / "tokenizer.think-v1.json"
    tokenizer = ReasoningTokenizer.train(
        tokenizer_corpus,
        vocab_size=512,
    )
    if compact_tokenizer:
        tokenizer_path.write_text(
            tokenizer._tk.to_str(pretty=False), encoding="utf-8")
    else:
        tokenizer.save(tokenizer_path)
    checkpoint_payload = _checkpoint_payload(
        tokenizer.vocab_size, checkpoint_payload, state_mutator)
    if declared_vocab_size is None:
        declared_vocab_size = tokenizer.vocab_size
    source_paths = {recorded_source_path: source_path}
    manifest = {
        "schema_version": 1,
        "reasoning_format": "think-v1",
        "sources": [{
            "path": recorded_source_path,
            "sha256": sha256_file(source_path),
            "row_count": 40,
        }],
        "tokenizer": {
            "sha256": sha256_file(tokenizer_path),
            "vocab_size": tokenizer.vocab_size,
            "special_ids": {
                "<pad>": 0,
                "<bos>": 1,
                "<eos>": 2,
                "<thought>": 3,
                "</thought>": 4,
                "<think>": 5,
                "</think>": 6,
            },
        },
    }
    if manifest_mutator is not None:
        manifest_mutator(manifest, source_paths)
    manifest_path = tmp_path / "tokenizer.think-v1.json.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    paths = {}
    parent = None
    for stage in STAGES:
        if stage == "grpo" and grpo_changes_state:
            checkpoint_payload = _changed_grpo_checkpoint_payload(
                checkpoint_payload)
        paths[stage] = _publish_stage(
            tmp_path,
            stage,
            tokenizer_path,
            vocab_size=declared_vocab_size,
            checkpoint_payload=checkpoint_payload,
            parent=parent,
            reasoning_format="think-v1",
            manifest_path=manifest_path,
        )
        parent = paths[stage]
    return tokenizer_path, manifest_path, paths, source_paths


def _rewrite_run_config(checkpoint: Path, **updates) -> None:
    payload = torch.load(
        training_state_path(checkpoint), map_location="cpu", weights_only=True)
    run_config = dict(payload["run_config"])
    run_config.update(updates)
    save_metadata_sidecar(checkpoint, run_config)


def _rewrite_observation(
    checkpoint: Path,
    stage: str,
    mutate,
    *,
    rehash_observation: bool = True,
    rehash_outer: bool = True,
) -> None:
    payload = torch.load(
        training_state_path(checkpoint), map_location="cpu", weights_only=True)
    run_config = dict(payload["run_config"])
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    observation = deepcopy(run_config[observation_field])
    mutate(observation)
    if rehash_observation:
        observation.pop("observation_sha256", None)
        observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[observation_field] = observation
    if rehash_outer:
        run_config[digest_field] = observation["observation_sha256"]
    save_metadata_sidecar(checkpoint, run_config)


def _remove_observation(checkpoint: Path, stage: str) -> None:
    payload = torch.load(
        training_state_path(checkpoint), map_location="cpu", weights_only=True)
    run_config = dict(payload["run_config"])
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    run_config.pop(observation_field)
    run_config.pop(digest_field)
    save_metadata_sidecar(checkpoint, run_config)


def _rewrite_sidecar_payload(checkpoint: Path, mutate) -> None:
    sidecar = training_state_path(checkpoint)
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    mutate(payload)
    torch.save(payload, sidecar)


def _synthetic_sidecar_case(
    *,
    checkpoint_sha256: str = "a" * 64,
    tokenizer_sha256: str = "b" * 64,
    vocab_size: int = 263,
    run_config_overrides: dict[str, object] | None = None,
    runtime_device: str = "cpu",
):
    source_run_config = {
        "mode": "scratch",
        "jsonl": "/fixture/train.jsonl",
        "jsonl_sha256": "d" * 64,
        "tokenizer": "/fixture/tokenizer.json",
        "reasoning_format": "thought-legacy",
        "batch_size": 4,
        "alpha_diff": 0.0,
        "require_verification": True,
        "allow_truncation": False,
        "seed": 0,
        "device": runtime_device,
        "deterministic_algorithms": False,
    }
    if run_config_overrides is not None:
        source_run_config.update(run_config_overrides)
    run_config = architecture_run_config(
        ARCHITECTURE,
        source_run_config=source_run_config,
        stage="milestone1",
        vocab_size=vocab_size,
        tokenizer_sha256=tokenizer_sha256,
    )
    update = normalize_milestone1_update(
        {"loss": 1.0},
        index=0,
        epoch=1,
        batch=1,
        source_batch_index=0,
        step=1,
        learning_rate=2e-4,
    )
    runtime = {
        "device": runtime_device,
        "python_version": "fixture",
        "torch_version": "fixture",
        "requested_deterministic_algorithms": False,
        "deterministic_algorithms": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }
    prepared = prepare_milestone1_stage_observation(
        producer="train_synthetic_weights",
        updates=[update],
        segments=[{
            "kind": "fresh",
            "start_epoch": 0,
            "end_epoch": 1,
            "start_step": 0,
            "end_step": 1,
            "update_start_index": 0,
            "update_end_index": 1,
            "runtime": runtime,
        }],
        tokenizer_sha256=tokenizer_sha256,
        training_jsonl_sha256=run_config["jsonl_sha256"],
        reasoning_format="thought-legacy",
        initialization={
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        execution={
            "seed": 0,
            "python_random_seed": 0,
            "numpy_random_seed": 0,
            "torch_seed": 0,
            "cuda_seed_all": 0,
            "epochs": 1,
            "batch_size": 4,
            "seq_len": ARCHITECTURE["seq_len"],
            "shuffle_seed": 0,
            "allow_truncation": False,
            **runtime,
        },
        settings={
            "data_order": {
                "mode": "deterministic_pre_batch_shuffle",
                "shuffle_seed": 0,
            },
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 2e-4,
                "constructor_defaults_bound_by_torch_version": True,
                "scheduler": None,
            },
            "loss": {
                "name": "SFTGOLoss",
                "alpha": 0.5,
                "num_groups": 4,
                "doxastele_alpha": 0.3,
                "alpha_diff": 0.0,
                "sync_metrics": False,
                "gradient_clip_norm": 1.0,
                "response_only_labels": True,
            },
            "precision": {"autocast": False},
        },
        run_config=run_config,
    )
    observation = finalize_milestone1_stage_observation(
        prepared, checkpoint_sha256)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload = {
        "metadata_only": True,
        "checkpoint_sha256": checkpoint_sha256,
        "run_config": run_config,
    }
    model = TinyLanguageModel(vocab_size=vocab_size, **ARCHITECTURE)
    return payload, run_config, checkpoint_sha256, model


def _scaled_sidecar_case(
    *,
    checkpoint_sha256: str = "a" * 64,
    tokenizer_sha256: str = "b" * 64,
    vocab_size: int = 263,
    learning_rates: list[float] | None = None,
    row_count: int | None = None,
    pre_shuffle_rows: bool = False,
    completed_epochs: int = 1,
    successful_positions_by_epoch: list[list[int]] | None = None,
    seed: int = 0,
    checkpoint_selection_mode: str = "latest_epoch",
    seq_len_buckets: list[int] | None = None,
    run_config_epochs: object | None = None,
    run_config_batch_size: object | None = None,
    run_config_overrides: dict[str, object] | None = None,
    runtime_device: str = "cpu",
):
    batch_count = 10
    total_steps = batch_count * completed_epochs
    warmup_steps = stage_validation.canonical_scaled_warmup_steps(total_steps)
    order_rng = random.Random(seed)
    row_order = None if row_count is None else list(range(row_count))
    replayed_orders = []
    for _ in range(completed_epochs):
        if row_order is not None:
            order_rng.shuffle(row_order)
        order = list(range(batch_count))
        order_rng.shuffle(order)
        replayed_orders.append(order)
    if successful_positions_by_epoch is None:
        if learning_rates is not None and completed_epochs != 1:
            raise ValueError(
                "multi-epoch fixture learning rates require update positions")
        successful_positions_by_epoch = [
            list(range(len(learning_rates)))
            if learning_rates is not None else [0]
            for _ in range(completed_epochs)
        ]
    if len(successful_positions_by_epoch) != completed_epochs:
        raise ValueError("fixture update positions must cover every epoch")
    successful_sources_by_epoch = [
        [replayed_orders[epoch][position] for position in positions]
        for epoch, positions in enumerate(successful_positions_by_epoch)
    ]
    update_count = sum(map(len, successful_sources_by_epoch))
    if learning_rates is None:
        learning_rates = [
            sidecar_validation._scheduled_learning_rate(
                index,
                total_steps=total_steps,
                base_learning_rate=2e-4,
                warmup_steps=warmup_steps,
            )
            for index in range(update_count)
        ]
    if len(learning_rates) != update_count:
        raise ValueError("fixture learning rates must match successful updates")
    source_run_config = {
        "jsonl": "/fixture/train.jsonl",
        "jsonl_sha256": "d" * 64,
        "tokenizer": "/fixture/tokenizer.json",
        "reasoning_format": "thought-legacy",
        "seed": seed,
        "epochs": (
            completed_epochs
            if run_config_epochs is None
            else run_config_epochs
        ),
        "batch_size": (
            4
            if run_config_batch_size is None
            else run_config_batch_size
        ),
        "lr": 2e-4,
        "bf16": False,
        "alpha_diff": 0.0,
        "device": runtime_device,
        "pre_shuffle_rows": pre_shuffle_rows,
        "seq_len_buckets": seq_len_buckets,
        "deterministic_algorithms": False,
        "active_prefix_training": False,
        "active_prefix_mode": ACTIVE_PREFIX_TRAINING_MODE,
        "active_prefix_quantum": 64,
    }
    if run_config_overrides is not None:
        source_run_config.update(run_config_overrides)
    run_config = architecture_run_config(
        ARCHITECTURE,
        source_run_config=source_run_config,
        stage="milestone1",
        vocab_size=vocab_size,
        tokenizer_sha256=tokenizer_sha256,
    )
    updates = []
    update_index = 0
    for epoch, sources in enumerate(successful_sources_by_epoch, start=1):
        for batch, source_batch_index in enumerate(sources, start=1):
            updates.append(normalize_milestone1_update(
                {"loss": 1.0},
                index=update_index,
                epoch=epoch,
                batch=batch,
                source_batch_index=source_batch_index,
                step=update_index + 1,
                learning_rate=learning_rates[update_index],
            ))
            update_index += 1
    runtime = {
        "device": runtime_device,
        "python_version": "fixture",
        "torch_version": str(torch.__version__),
        "requested_deterministic_algorithms": False,
        "deterministic_algorithms": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "autocast_enabled": False,
    }
    prepared = prepare_milestone1_stage_observation(
        producer="train_scaled",
        updates=updates,
        segments=[{
            "kind": "fresh",
            "start_epoch": 0,
            "end_epoch": completed_epochs,
            "start_step": 0,
            "end_step": len(updates),
            "update_start_index": 0,
            "update_end_index": len(updates),
            "runtime": runtime,
        }],
        tokenizer_sha256=tokenizer_sha256,
        training_jsonl_sha256=run_config["jsonl_sha256"],
        reasoning_format="thought-legacy",
        initialization={
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        execution={
            "seed": seed,
            "python_random_seed": seed,
            "numpy_random_seed": seed,
            "torch_seed": seed,
            "cuda_seed_all": seed,
            "requested_epochs": completed_epochs,
            "batch_size": 4,
            "seq_len": ARCHITECTURE["seq_len"],
            "pre_shuffle_rows": pre_shuffle_rows,
            "per_epoch_row_shuffle": row_count is not None,
            "per_epoch_batch_shuffle": True,
            "allow_truncation": False,
        },
        settings={
            "optimizer": {
                "name": "AdamW",
                "base_learning_rate": 2e-4,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "amsgrad": False,
                "maximize": False,
                "foreach": None,
                "capturable": False,
                "differentiable": False,
                "fused": None,
                "constructor_defaults_bound_by_torch_version": True,
                "scheduler": "linear_warmup_cosine_decay",
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
            },
            "loss": {
                "name": "SFTGOLoss",
                "alpha": 0.5,
                "num_groups": 4,
                "doxastele_alpha": 0.3,
                "alpha_diff": 0.0,
                "sync_metrics": False,
                "gradient_clip_norm": 1.0,
                "response_only_labels": True,
            },
            "precision": {
                "bf16_requested": False,
                "autocast_enabled": False,
            },
            "checkpoint_selection": {
                "mode": checkpoint_selection_mode,
                "early_stop_patience": (
                    None if checkpoint_selection_mode == "latest_epoch" else 3
                ),
            },
            "active_prefix": {
                "enabled": False,
                "mode": ACTIVE_PREFIX_TRAINING_MODE,
                "quantum": 64,
            },
        },
        run_config=run_config,
    )
    observation = finalize_milestone1_stage_observation(
        prepared, checkpoint_sha256)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = (
        observation["observation_sha256"])

    model = TinyLanguageModel(vocab_size=vocab_size, **ARCHITECTURE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-4, weight_decay=0.01)
    for learning_rate in learning_rates:
        optimizer.param_groups[0]["lr"] = learning_rate
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    payload = {
        "training_state_format": 2,
        "checkpoint_sha256": checkpoint_sha256,
        "optimizer_state_dict": optimizer.state_dict(),
        "completed_epochs": completed_epochs,
        "step": len(updates),
        "total_steps": total_steps,
        "warmup": warmup_steps,
        "run_config": run_config,
        "order": replayed_orders[-1],
        "row_order": row_order,
        "hard_bucket_early_stop_state": (
            None
            if checkpoint_selection_mode == "latest_epoch"
            else {
                "best": 0.5,
                "epochs_without_improvement": 0,
                "patience": 3,
                "min_delta": 0.0,
            }
        ),
        "batch_rng_state": order_rng.getstate(),
        "python_random_state": random.Random(seed).getstate(),
        "numpy_random_state": _numpy_random_state_from_seed(seed),
        "torch_rng_state": torch.Generator().manual_seed(0).get_state(),
        "cuda_rng_state_all": None,
    }
    return payload, run_config, checkpoint_sha256, model


def _rewrite_scaled_initialization_lineage(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    mode: str,
    observation_checkpoint_sha256: str | None,
    observation_sidecar_sha256: str | None,
    run_config_checkpoint_sha256: object = _MISSING,
    run_config_sidecar_sha256: object = _MISSING,
) -> None:
    """Rewrite every digest after changing duplicated init lineage fields."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    observation["initialization"] = {
        "mode": mode,
        "checkpoint_sha256": observation_checkpoint_sha256,
        "sidecar_sha256": observation_sidecar_sha256,
    }

    for field, value in (
        ("init_checkpoint_sha256", run_config_checkpoint_sha256),
        (
            "init_checkpoint_training_state_sha256",
            run_config_sidecar_sha256,
        ),
    ):
        if value is _MISSING:
            run_config.pop(field, None)
        else:
            run_config[field] = value

    observation.pop("observation_sha256", None)
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config


def _scaled_warm_start_case(
    *,
    run_config_checkpoint_sha256: object = "c" * 64,
    run_config_sidecar_sha256: object = "d" * 64,
    observation_checkpoint_sha256: str | None = "c" * 64,
    observation_sidecar_sha256: str | None = "d" * 64,
) -> tuple[dict, dict, str, TinyLanguageModel]:
    case = _scaled_sidecar_case()
    _rewrite_scaled_initialization_lineage(
        case,
        mode="warm_start",
        observation_checkpoint_sha256=observation_checkpoint_sha256,
        observation_sidecar_sha256=observation_sidecar_sha256,
        run_config_checkpoint_sha256=run_config_checkpoint_sha256,
        run_config_sidecar_sha256=run_config_sidecar_sha256,
    )
    return case


def _mutate_scaled_observation_updates(
    payload: dict,
    run_config: dict,
    mutate,
) -> None:
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    mutate(observation["updates"])
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config


def _rewrite_scaled_warmup_derivation(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    warmup_steps: int,
) -> None:
    """Rewrite every dependent field after changing scaled warmup."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    optimizer = observation["settings"]["optimizer"]
    total_steps = optimizer["total_steps"]
    base_learning_rate = optimizer["base_learning_rate"]
    optimizer["warmup_steps"] = warmup_steps
    for update in observation["updates"]:
        update["learning_rate"] = sidecar_validation._scheduled_learning_rate(
            update["step"] - 1,
            total_steps=total_steps,
            base_learning_rate=base_learning_rate,
            warmup_steps=warmup_steps,
        )
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config
    payload["warmup"] = warmup_steps
    payload["optimizer_state_dict"]["param_groups"][0]["lr"] = observation[
        "updates"][-1]["learning_rate"]


def _rewrite_scaled_active_prefix_mode(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    enabled: bool,
    mode: str,
) -> None:
    """Rewrite both active-prefix declarations and dependent digests."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    run_config["active_prefix_training"] = enabled
    run_config["active_prefix_mode"] = mode
    active_prefix = observation["settings"]["active_prefix"]
    active_prefix["enabled"] = enabled
    active_prefix["mode"] = mode
    observation.pop("observation_sha256", None)
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config


def _rewrite_milestone_alpha_diff(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    alpha_diff: float,
) -> None:
    """Rewrite both alpha_diff declarations and every dependent digest."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    run_config["alpha_diff"] = alpha_diff
    observation["settings"]["loss"]["alpha_diff"] = alpha_diff
    observation.pop("observation_sha256", None)
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config


def _rewrite_milestone_num_groups(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    num_groups: int,
) -> None:
    """Rewrite only the milestone loss group count and observation digests."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    observation["settings"]["loss"]["num_groups"] = num_groups
    observation.pop("observation_sha256", None)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config


def _mutate_scaled_sidecar(payload: dict, mutation: str) -> None:
    optimizer = payload["optimizer_state_dict"]
    group = optimizer["param_groups"][0]
    first_index = next(iter(optimizer["state"]))
    state = optimizer["state"][first_index]
    if mutation == "extra_key":
        payload["forged_top_level_authority"] = True
    elif mutation == "missing_key":
        payload.pop("batch_rng_state")
    elif mutation == "format_bool":
        payload["training_state_format"] = True
    elif mutation == "checkpoint_mismatch":
        payload["checkpoint_sha256"] = "f" * 64
    elif mutation == "run_config_mismatch":
        payload["run_config"] = {**payload["run_config"], "forged": True}
    elif mutation == "completed_epochs_bool":
        payload["completed_epochs"] = True
    elif mutation == "completed_epochs_mismatch":
        payload["completed_epochs"] = 2
    elif mutation == "step_mismatch":
        payload["step"] = 2
    elif mutation == "total_steps_mismatch":
        payload["total_steps"] = 11
    elif mutation == "warmup_mismatch":
        payload["warmup"] = 9
    elif mutation == "order_duplicate":
        payload["order"][-1] = payload["order"][-2]
    elif mutation == "order_bool":
        payload["order"][0] = False
    elif mutation == "order_alternate_permutation":
        payload["order"][0], payload["order"][1] = (
            payload["order"][1], payload["order"][0])
    elif mutation == "row_order_duplicate":
        payload["row_order"] = [0, 0]
    elif mutation == "row_order_unexpected":
        payload["row_order"] = [1, 0]
    elif mutation == "early_stop_unexpected":
        payload["hard_bucket_early_stop_state"] = {
            "best": 1.0,
            "epochs_without_improvement": 0,
            "patience": 2,
            "min_delta": 0.0,
        }
    elif mutation == "python_rng_short":
        payload["python_random_state"] = (3, (1, 2), None)
    elif mutation == "batch_rng_alternate_valid":
        payload["batch_rng_state"] = random.Random(123).getstate()
    elif mutation == "numpy_rng_short":
        payload["numpy_random_state"]["state"] = [0]
    elif mutation == "numpy_rng_nonfinite":
        payload["numpy_random_state"]["cached_gaussian"] = float("nan")
    elif mutation == "torch_rng_dtype":
        payload["torch_rng_state"] = payload["torch_rng_state"].float()
    elif mutation == "torch_rng_runtime_invalid":
        payload["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    elif mutation == "cuda_rng_oversized":
        payload["cuda_rng_state_all"] = [
            payload["torch_rng_state"].clone() for _ in range(65)
        ]
    elif mutation == "optimizer_extra_key":
        optimizer["forged"] = True
    elif mutation == "optimizer_group_extra_key":
        group["forged"] = True
    elif mutation == "optimizer_lr_mismatch":
        group["lr"] = 1e-3
    elif mutation == "optimizer_bad_index":
        group["params"][0] = len(group["params"]) + 10
    elif mutation == "optimizer_step_mismatch":
        state["step"] = state["step"].new_tensor(2.0)
    elif mutation == "optimizer_state_shape":
        state["exp_avg"] = state["exp_avg"].reshape(-1)
    elif mutation == "optimizer_state_dtype":
        state["exp_avg"] = state["exp_avg"].double()
    elif mutation == "optimizer_state_layout":
        state["exp_avg"] = state["exp_avg"].to_sparse()
    elif mutation == "optimizer_state_noncontiguous":
        tensor = state["exp_avg"]
        state["exp_avg"] = tensor.transpose(0, 1).contiguous().transpose(0, 1)
    elif mutation == "optimizer_state_nonfinite":
        state["exp_avg"] = state["exp_avg"].clone()
        state["exp_avg"].reshape(-1)[0] = float("inf")
    elif mutation == "optimizer_state_negative_second_moment":
        state["exp_avg_sq"] = state["exp_avg_sq"].clone()
        state["exp_avg_sq"].reshape(-1)[0] = -1.0
    elif mutation == "optimizer_state_zero_gradient_step_nonfinite":
        state["exp_avg"] = torch.full_like(
            state["exp_avg"], torch.finfo(state["exp_avg"].dtype).max)
        state["exp_avg_sq"] = torch.zeros_like(state["exp_avg_sq"])
    elif mutation == "optimizer_amsgrad_maximum_below_second_moment":
        group["amsgrad"] = True
        observation = payload["run_config"][MILESTONE1_OBSERVATION_FIELD]
        observation["settings"]["optimizer"]["amsgrad"] = True
        observation.pop("observation_sha256")
        observation["observation_sha256"] = canonical_json_sha256(observation)
        payload["run_config"][MILESTONE1_OBSERVATION_SHA256_FIELD] = (
            observation["observation_sha256"])
        state["max_exp_avg_sq"] = state["exp_avg_sq"].clone()
        state["max_exp_avg_sq"].reshape(-1)[0] *= 0.5
    elif mutation == "optimizer_state_device":
        state["exp_avg"] = torch.empty_like(state["exp_avg"], device="meta")
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)


@pytest.mark.parametrize("length", [2, 3, 4])
def test_exact_chain_prefix_validates(length, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:length]}

    evidence = _validate_chain(
        prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    milestone_observation = evidence["stages"][0]["stage_observation"]
    assert milestone_observation["numpy_seed_material_replayed"] is True
    assert milestone_observation["numpy_seed_word_count"] == 1
    assert len(milestone_observation["numpy_seed_words_sha256"]) == 64
    assert evidence["complete"] is (length == len(STAGES))
    assert evidence["reasoning_format"] == "thought-legacy"
    assert evidence["architecture"] == ARCHITECTURE
    assert evidence["tokenizer_manifest"] is None
    assert [item["stage"] for item in evidence["stages"]] == list(
        STAGES[:length])
    assert all(len(item["checkpoint_sha256"]) == 64 for item in evidence["stages"])
    assert all(len(item["sidecar_sha256"]) == 64 for item in evidence["stages"])
    expected_state = _model_state(ReasoningTokenizer.load(tokenizer_path).vocab_size)
    expected_element_count = sum(
        tensor.numel() for tensor in expected_state.values())
    expected_tensor_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in expected_state.values()
    )
    expected_observation_schemas = {
        "milestone1": "milestone1-stage-observation-v1",
        "grpo": "grpo-stage-observation-v15",
        "english_continuation": "english-continuation-observation-v1",
        "evolved_continuation": "evolved-continuation-observation-v1",
    }
    for item in evidence["stages"]:
        sidecar = item["sidecar_payload"]
        assert sidecar["schema"] == "metadata-only-sidecar-v1"
        assert sidecar["metadata_only"] is True
        assert sidecar["exact_keys"] is True
        assert sidecar["checkpoint_bound"] is True
        assert sidecar["run_config_bound"] is True
        assert sidecar["producer_written_current_state"] is True
        assert sidecar["historical_execution_attested"] is False
        assert sidecar["capability_authority"] is False
        assert sidecar["promotion_authority"] is False
        observation = item["stage_observation"]
        assert observation["schema"] == expected_observation_schemas[
            item["stage"]]
        assert len(observation["observation_sha256"]) == 64
        assert observation["outer_digest_match"] is True
        assert observation["checkpoint_bound"] is True
        assert observation["tokenizer_bound"] is True
        assert observation["producer_observation"] is True
        assert observation["training_process_attested"] is False
        assert observation["capability_authority"] is False
        assert observation["promotion_authority"] is False
        model_state = item["model_state"]
        assert model_state["schema"] == "tiny-language-model-state-v1"
        assert model_state["model_class"] == (
            "gem_pipeline.main.TinyLanguageModel")
        assert model_state["weights_only"] is True
        assert model_state["map_location"] == "cpu"
        assert model_state["strict_load"] is True
        assert model_state["finite"] is True
        assert model_state["tensor_count"] == len(expected_state)
        assert model_state["element_count"] == expected_element_count
        assert model_state["tensor_bytes"] == expected_tensor_bytes
        expected_schema = [
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "layout": str(tensor.layout),
            }
            for name, tensor in expected_state.items()
        ]
        expected_schema_sha256 = hashlib.sha256(json.dumps(
            expected_schema,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        assert model_state["state_schema_sha256"] == expected_schema_sha256


@pytest.mark.parametrize("length", [2, 3, 4])
def test_chain_v7_rejects_extra_metadata_sidecar_key(length, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    final_stage = STAGES[length - 1]
    _rewrite_sidecar_payload(
        paths[final_stage],
        lambda payload: payload.update({"forged_top_level_authority": True}),
    )
    prefix = {stage: paths[stage] for stage in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="sidecar payload.*keys"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("length", [2, 3, 4])
def test_chain_v7_rejects_nonboolean_metadata_marker(length, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    final_stage = STAGES[length - 1]
    _rewrite_sidecar_payload(
        paths[final_stage],
        lambda payload: payload.update({"metadata_only": 1}),
    )
    prefix = {stage: paths[stage] for stage in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="metadata_only"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("length", [2, 3, 4])
def test_chain_v7_rejects_missing_metadata_marker(length, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    final_stage = STAGES[length - 1]
    _rewrite_sidecar_payload(
        paths[final_stage], lambda payload: payload.pop("metadata_only"))
    prefix = {stage: paths[stage] for stage in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="sidecar payload.*keys"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v15_accepts_replayed_scaled_sidecar():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=2**32)

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["schema"] == "scaled-training-state-v2"
    assert evidence["metadata_only"] is False
    assert evidence["exact_keys"] is True
    assert evidence["checkpoint_bound"] is True
    assert evidence["run_config_bound"] is True
    assert evidence["completed_epochs"] == 1
    assert evidence["step"] == 1
    assert evidence["total_steps"] == 10
    assert evidence["batch_order_count"] == 10
    assert evidence["optimizer_parameter_count"] == len(list(model.parameters()))
    assert evidence["optimizer_state_count"] == len(list(model.parameters()))
    assert len(evidence["optimizer_state_sha256"]) == 64
    assert len(evidence["rng_state_sha256"]) == 64
    assert evidence["scheduler_replayed"] is True
    assert evidence["python_rng_runtime_restorable"] is True
    assert evidence["python_rng_seed_state_replayed"] is True
    assert evidence["python_rng_seed_state_sha256"] == (
        sidecar_validation._content_sha256(payload["python_random_state"]))
    assert evidence["numpy_rng_runtime_restorable"] is True
    assert evidence["numpy_rng_seed_state_replayed"] is True
    assert evidence["numpy_rng_seed_state_sha256"] == (
        sidecar_validation._content_sha256(payload["numpy_random_state"]))
    assert evidence["torch_cpu_rng_runtime_restorable"] is True
    assert evidence["cuda_rng_runtime_restorable"] is False
    assert evidence["optimizer_second_moments_nonnegative"] is True
    assert evidence["optimizer_amsgrad_maximum_dominance"] is True
    assert evidence["optimizer_runtime_loadable"] is True
    assert evidence["optimizer_isolated_zero_gradient_steps_finite"] is True
    assert evidence["optimizer_zero_gradient_step_parameter_count"] == len(
        list(model.parameters()))
    assert evidence["data_order_replayed"] is True
    assert evidence["batch_order_replayed"] is True
    assert evidence["batch_rng_state_replayed"] is True
    assert evidence["row_order_posture_bound"] is True
    assert evidence["row_order_replayed"] is True
    assert evidence["row_batch_cardinality_bound"] is False
    assert evidence["row_batch_cardinality_mode"] is None
    assert evidence["row_order_minimum_count"] is None
    assert evidence["row_order_maximum_count"] is None
    assert evidence["pre_shuffle_rows_excluded_from_epoch_rng"] is True
    assert evidence["successful_update_order_replayed"] is True
    assert evidence["successful_update_epoch_count"] == 1
    assert evidence["successful_update_count"] == 1
    assert evidence["skipped_batch_slot_count"] == 9
    assert len(evidence["successful_update_schedule_sha256"]) == 64
    assert evidence["successful_batch_counters_replayed"] is True
    assert evidence["source_batch_indices_bounded"] is True
    assert evidence["successful_updates_are_order_subsequence"] is True
    assert evidence["producer_written_current_state"] is True
    assert evidence["historical_execution_attested"] is False
    assert evidence["successful_resume_attested"] is False
    assert evidence["next_optimizer_step_attested"] is False
    assert evidence["cross_device_replay_attested"] is False
    assert evidence["parameter_deltas_attested"] is False
    assert evidence["capability_authority"] is False
    assert evidence["promotion_authority"] is False


@pytest.mark.parametrize("completed_epochs", [1, 2, 3])
def test_chain_v16_binds_scaled_batch_geometry(completed_epochs):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        completed_epochs=completed_epochs)

    observation_evidence = chain.validate_stage_observation(
        "milestone1",
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        tokenizer_sha256=run_config["tokenizer_sha256"],
        reasoning_format=run_config["reasoning_format"],
    )
    sidecar_evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    for evidence in (observation_evidence, sidecar_evidence):
        assert evidence["batch_geometry_run_config_bound"] is True
        assert evidence["requested_epochs_run_config_bound"] is True
        assert evidence["batch_size_run_config_bound"] is True


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"run_config_epochs": 7}, "requested_epochs.*run_config epochs"),
    ({"run_config_epochs": True}, "run_config epochs.*integer"),
    ({"run_config_batch_size": 8}, "batch_size.*run_config batch_size"),
    ({"run_config_batch_size": True}, "run_config batch_size.*integer"),
])
def test_chain_v16_rejects_scaled_observation_geometry_contradiction(
    kwargs, match,
):
    _payload, run_config, checkpoint_sha256, _model = _scaled_sidecar_case(
        **kwargs)

    with pytest.raises(ValueError, match=match):
        chain.validate_stage_observation(
            "milestone1",
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=run_config["tokenizer_sha256"],
            reasoning_format=run_config["reasoning_format"],
        )


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"run_config_epochs": 7}, "requested_epochs.*run_config epochs"),
    ({"run_config_epochs": True}, "run_config epochs.*integer"),
    ({"run_config_batch_size": 8}, "batch_size.*run_config batch_size"),
    ({"run_config_batch_size": True}, "run_config batch_size.*integer"),
])
def test_chain_v16_rejects_direct_sidecar_geometry_contradiction(
    kwargs, match,
):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        **kwargs)

    with pytest.raises(ValueError, match=match):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def _validate_milestone_fixture_surface(
    surface: str,
    payload: dict,
    run_config: dict,
    checkpoint_sha256: str,
    model: TinyLanguageModel,
) -> dict:
    if surface == "observation":
        return chain.validate_stage_observation(
            "milestone1",
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=run_config["tokenizer_sha256"],
            reasoning_format=run_config["reasoning_format"],
        )
    assert surface == "sidecar"
    return chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )


def _continuation_sidecar_case(
    stage: str,
    *,
    run_config_overrides: dict[str, object] | None = None,
    refinement_enabled: bool = False,
    observation_device: str = "cpu",
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    checkpoint_sha256 = "a" * 64
    tokenizer_sha256 = "b" * 64
    parent_checkpoint_sha256 = "c" * 64
    parent_sidecar_sha256 = "d" * 64
    vocab_size = 263
    run_config = architecture_run_config(
        ARCHITECTURE,
        source_run_config={
            "reasoning_format": "thought-legacy",
            "base_checkpoint": "/fixture/parent.pt",
            "base_checkpoint_sha256": parent_checkpoint_sha256,
            "base_checkpoint_training_state_sha256": parent_sidecar_sha256,
        },
        stage=stage,
        vocab_size=vocab_size,
        tokenizer_sha256=tokenizer_sha256,
    )
    if stage == "grpo":
        observation = _grpo_observation(
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=tokenizer_sha256,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            parent_sidecar_sha256=parent_sidecar_sha256,
        )
    elif stage == "english_continuation":
        observation = _english_observation(
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=tokenizer_sha256,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            parent_sidecar_sha256=parent_sidecar_sha256,
            reasoning_format="thought-legacy",
        )
    elif stage == "evolved_continuation":
        observation = _evolved_observation(
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=tokenizer_sha256,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            parent_sidecar_sha256=parent_sidecar_sha256,
            reasoning_format="thought-legacy",
            refinement_enabled=refinement_enabled,
        )
    else:  # pragma: no cover - parametrization owns the stage vocabulary.
        raise AssertionError(stage)
    if observation_device != "cpu":
        observation = deepcopy(observation)
        observation.pop("observation_sha256")
        observation["execution"]["device"] = observation_device
        if (
            stage == "evolved_continuation"
            and torch.device(observation_device).type == "cuda"
        ):
            observation["execution"]["cuda_seed_all"] = True
        observation["observation_sha256"] = canonical_json_sha256(observation)
    _bind_fixture_continuation_run_config(run_config, stage, observation)
    if run_config_overrides is not None:
        run_config.update(run_config_overrides)
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    run_config[observation_field] = observation
    run_config[digest_field] = observation["observation_sha256"]
    payload = {
        "metadata_only": True,
        "checkpoint_sha256": checkpoint_sha256,
        "run_config": run_config,
    }
    model = TinyLanguageModel(vocab_size=vocab_size, **ARCHITECTURE)
    return (
        payload,
        run_config,
        checkpoint_sha256,
        model,
        parent_checkpoint_sha256,
        parent_sidecar_sha256,
    )


def _validate_continuation_fixture_surface(
    stage: str,
    surface: str,
    case: tuple[dict, dict, str, TinyLanguageModel, str, str],
    *,
    tokenizer: object | None = None,
    reward_replayer: object = _DEFAULT_REWARD_REPLAYER,
) -> dict:
    (
        payload,
        run_config,
        checkpoint_sha256,
        model,
        parent_checkpoint_sha256,
        parent_sidecar_sha256,
    ) = case
    if stage == "grpo" and tokenizer is None:
        tokenizer = _FixtureGrpoTokenReplayTokenizer()
    if stage == "grpo" and reward_replayer is _DEFAULT_REWARD_REPLAYER:
        reward_replayer = _FixtureGrpoRewardReplayer()
    if surface == "observation":
        kwargs = {}
        if tokenizer is not None:
            kwargs["tokenizer"] = tokenizer
        if reward_replayer is not _DEFAULT_REWARD_REPLAYER:
            kwargs["grpo_reward_replayer"] = reward_replayer
        return chain.validate_stage_observation(
            stage,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=run_config["tokenizer_sha256"],
            reasoning_format=run_config["reasoning_format"],
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            parent_sidecar_sha256=parent_sidecar_sha256,
            **kwargs,
        )
    assert surface == "sidecar"
    kwargs = {}
    if tokenizer is not None:
        kwargs["tokenizer"] = tokenizer
    if reward_replayer is not _DEFAULT_REWARD_REPLAYER:
        kwargs["grpo_reward_replayer"] = reward_replayer
    return chain.validate_stage_sidecar_payload(
        stage,
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
        **kwargs,
    )


def _direct_sidecar_case(case_name: str):
    if case_name == "synthetic_milestone":
        return "milestone1", _synthetic_sidecar_case()
    if case_name == "scaled_milestone":
        return "milestone1", _scaled_sidecar_case()
    if case_name == "grpo":
        return "grpo", _continuation_sidecar_case("grpo")
    if case_name == "english":
        return (
            "english_continuation",
            _continuation_sidecar_case("english_continuation"),
        )
    if case_name == "evolved":
        return (
            "evolved_continuation",
            _continuation_sidecar_case("evolved_continuation"),
        )
    if case_name == "evolved_treatment":
        return (
            "evolved_continuation",
            _continuation_sidecar_case(
                "evolved_continuation", refinement_enabled=True),
        )
    raise AssertionError(case_name)


def _validate_direct_sidecar_case(stage: str, case: tuple) -> dict:
    if stage == "milestone1":
        return _validate_milestone_fixture_surface("sidecar", *case)
    return _validate_continuation_fixture_surface(stage, "sidecar", case)


def _direct_sidecar_observation(stage: str, case: tuple):
    payload, run_config, *_ = case
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    observation = deepcopy(run_config[observation_field])
    return payload, run_config, observation, observation_field, digest_field


def _install_rehashed_direct_sidecar_observation(
    stage: str,
    case: tuple,
    mutate,
) -> None:
    (
        payload,
        run_config,
        observation,
        observation_field,
        digest_field,
    ) = _direct_sidecar_observation(stage, case)
    observation.pop("observation_sha256")
    mutate(observation)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[observation_field] = observation
    run_config[digest_field] = observation["observation_sha256"]
    payload["run_config"] = run_config


def _install_mismatched_direct_sidecar_stage(
    stage: str,
    case: tuple,
) -> None:
    (
        payload,
        run_config,
        observation,
        observation_field,
        digest_field,
    ) = _direct_sidecar_observation(stage, case)
    run_config["stage"] = {
        "milestone1": "grpo",
        "grpo": "english_continuation",
        "english_continuation": "evolved_continuation",
        "evolved_continuation": "english_continuation",
    }[stage]
    if stage == "milestone1":
        observation.pop("observation_sha256")
        observation_free_run_config = dict(run_config)
        observation_free_run_config.pop(observation_field)
        observation_free_run_config.pop(digest_field)
        observation["producer_run_config_sha256"] = canonical_json_sha256(
            observation_free_run_config)
        observation["observation_sha256"] = canonical_json_sha256(observation)
        run_config[observation_field] = observation
        run_config[digest_field] = observation["observation_sha256"]
    payload["run_config"] = run_config


@pytest.mark.parametrize(
    ("case_name", "sidecar_schema", "observation_schema"),
    [
        (
            "synthetic_milestone",
            "metadata-only-sidecar-v1",
            None,
        ),
        (
            "scaled_milestone",
            "scaled-training-state-v2",
            None,
        ),
        ("grpo", "metadata-only-sidecar-v1", GRPO_STAGE_OBSERVATION_SCHEMA),
        (
            "english",
            "metadata-only-sidecar-v1",
            None,
        ),
        (
            "evolved",
            "metadata-only-sidecar-v1",
            None,
        ),
        (
            "evolved_treatment",
            "metadata-only-sidecar-v1",
            None,
        ),
    ],
)
def test_direct_sidecar_replays_complete_stage_observation(
    case_name, sidecar_schema, observation_schema,
):
    stage, case = _direct_sidecar_case(case_name)

    evidence = _validate_direct_sidecar_case(stage, case)

    assert evidence["schema"] == sidecar_schema
    if observation_schema is None:
        assert "stage_observation_schema" not in evidence
        assert "intrinsic_digest_match" not in evidence
        assert "producer_observation" not in evidence
    else:
        assert evidence["stage_observation_schema"] == observation_schema
        assert evidence["outer_digest_match"] is True
        assert evidence["intrinsic_digest_match"] is True
        assert evidence["producer_observation"] is True
    assert evidence["capability_authority"] is False


@pytest.mark.parametrize(
    "case_name",
    [
        "synthetic_milestone",
        "scaled_milestone",
        "grpo",
        "english",
        "evolved",
        "evolved_treatment",
    ],
)
def test_direct_sidecar_rejects_rehashed_capability_authority(case_name):
    stage, case = _direct_sidecar_case(case_name)
    _install_rehashed_direct_sidecar_observation(
        stage,
        case,
        lambda observation: observation.__setitem__(
            "capability_authority", True),
    )

    with pytest.raises(ValueError, match="capability_authority"):
        _validate_direct_sidecar_case(stage, case)


@pytest.mark.parametrize(
    "case_name",
    [
        "synthetic_milestone",
        "scaled_milestone",
        "grpo",
        "english",
        "evolved",
        "evolved_treatment",
    ],
)
def test_direct_sidecar_rejects_mismatched_run_config_stage(case_name):
    stage, case = _direct_sidecar_case(case_name)
    _install_mismatched_direct_sidecar_stage(stage, case)

    with pytest.raises(ValueError, match="sidecar run_config stage mismatch"):
        _validate_direct_sidecar_case(stage, case)


def test_direct_scaled_sidecar_rejects_stale_outer_observation_digest():
    stage, case = _direct_sidecar_case("scaled_milestone")
    payload, run_config, *_ = case
    _observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    run_config[digest_field] = "f" * 64
    payload["run_config"] = run_config

    with pytest.raises(ValueError, match="outer stage observation digest mismatch"):
        _validate_direct_sidecar_case(stage, case)


def test_direct_english_sidecar_rejects_missing_intrinsic_observation_digest():
    stage, case = _direct_sidecar_case("english")
    payload, run_config, observation, observation_field, _digest_field = (
        _direct_sidecar_observation(stage, case))
    observation.pop("observation_sha256")
    run_config[observation_field] = observation
    payload["run_config"] = run_config

    with pytest.raises(ValueError, match="intrinsic stage observation digest"):
        _validate_direct_sidecar_case(stage, case)


def test_direct_synthetic_sidecar_rejects_rehashed_producer_marker():
    stage, case = _direct_sidecar_case("synthetic_milestone")
    _install_rehashed_direct_sidecar_observation(
        stage,
        case,
        lambda observation: observation.__setitem__(
            "producer_observation", False),
    )

    with pytest.raises(ValueError, match="producer self-report"):
        _validate_direct_sidecar_case(stage, case)


def test_direct_evolved_sidecar_rejects_rehashed_extra_observation_key():
    stage, case = _direct_sidecar_case("evolved")
    _install_rehashed_direct_sidecar_observation(
        stage,
        case,
        lambda observation: observation.__setitem__(
            "forged_authority", True),
    )

    with pytest.raises(ValueError, match="stage observation keys mismatch"):
        _validate_direct_sidecar_case(stage, case)


def test_direct_english_sidecar_rejects_rehashed_parent_lineage():
    stage, case = _direct_sidecar_case("english")

    def mutate(observation):
        observation["parent"]["checkpoint_sha256"] = "f" * 64

    _install_rehashed_direct_sidecar_observation(stage, case, mutate)

    with pytest.raises(ValueError, match="observation parent checkpoint mismatch"):
        _validate_direct_sidecar_case(stage, case)


def _fixture_normalized_updates(
    count: int, *, objective: str | None = None,
) -> list[dict]:
    updates = []
    for index in range(count):
        update = _normalized_update(objective=objective)
        update["index"] = index
        updates.append(update)
    return updates


def _rehash_continuation_capacity_case(
    case: tuple[dict, dict, str, TinyLanguageModel, str, str],
    stage: str,
    observation: dict,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    payload, run_config, *_ = case
    observation.pop("observation_sha256", None)
    if stage == "english_continuation":
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])
    else:
        assert stage == "evolved_continuation"
        for phase in ("sft", "refinement"):
            observation[phase]["updates_sha256"] = canonical_json_sha256(
                observation[phase]["updates"])
    observation["observation_sha256"] = canonical_json_sha256(observation)
    observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    run_config[observation_field] = observation
    run_config[digest_field] = observation["observation_sha256"]
    payload["run_config"] = run_config
    return case


def _replace_normalized_update_metrics(
    update: dict,
    metrics: dict[str, object],
) -> None:
    update["metrics"] = metrics
    update["metrics_sha256"] = canonical_json_sha256(metrics)


def _rewrite_milestone_update_metrics(
    case: tuple[dict, dict, str, TinyLanguageModel],
    metrics: dict[str, object],
) -> None:
    """Rewrite one milestone update's metrics and every dependent digest."""
    def mutate(observation: dict) -> None:
        _replace_normalized_update_metrics(
            observation["updates"][0], metrics)
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)


def _rewrite_milestone_update_loss(
    case: tuple[dict, dict, str, TinyLanguageModel],
    loss: float,
) -> None:
    """Rewrite one milestone update loss and every dependent digest."""
    def mutate(observation: dict) -> None:
        observation["updates"][0]["loss"] = loss
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)


def _assert_milestone_source_seed_rehash_preconditions(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    payload, run_config, checkpoint_sha256, _model = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]
    observation_payload = dict(observation)
    intrinsic_digest = observation_payload.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)

    assert payload["checkpoint_sha256"] == checkpoint_sha256
    assert payload["run_config"] is run_config
    assert intrinsic_digest == canonical_json_sha256(observation_payload)
    assert run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] == intrinsic_digest
    assert observation["producer_run_config_sha256"] == (
        canonical_json_sha256(observation_free_run_config)
    )
    return observation


def _rewrite_milestone_source_seed(
    case: tuple[dict, dict, str, TinyLanguageModel],
    scope: str,
    field: str,
    value: object,
) -> None:
    """Rewrite one source-seed declaration and every dependent digest."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    if scope == "run_config":
        run_config[field] = value
    else:
        assert scope == "execution"
        observation["execution"][field] = value

    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    installed_value = (
        run_config[field]
        if scope == "run_config"
        else installed["execution"][field]
    )
    assert type(installed_value) is type(value)
    assert installed_value == value


def _assert_milestone_source_seed_integer_zero(
    run_config: dict,
    observation: dict,
) -> None:
    assert type(run_config["seed"]) is int
    assert run_config["seed"] == 0
    for field in (
        "python_random_seed",
        "numpy_random_seed",
        "torch_seed",
        "cuda_seed_all",
    ):
        assert type(observation["execution"][field]) is int
        assert observation["execution"][field] == 0


def _rewrite_milestone_data_order_shuffle_seed(
    case: tuple[dict, dict, str, TinyLanguageModel],
    target: str,
    value: object,
) -> dict:
    """Rewrite one synthetic shuffle declaration and dependent digests."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    if target == "execution":
        observation["execution"]["shuffle_seed"] = value
    else:
        assert target == "settings"
        observation["settings"]["data_order"]["shuffle_seed"] = value

    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    installed_value = (
        installed["execution"]["shuffle_seed"]
        if target == "execution"
        else installed["settings"]["data_order"]["shuffle_seed"]
    )
    assert type(installed_value) is type(value)
    assert installed_value == value
    if target == "execution":
        settings_value = installed["settings"]["data_order"]["shuffle_seed"]
        assert type(settings_value) is int
        assert settings_value == 0
    else:
        execution_value = installed["execution"]["shuffle_seed"]
        assert type(execution_value) is int
        assert execution_value == 0
    return installed


def _rewrite_milestone_cudnn_posture(
    case: tuple[dict, dict, str, TinyLanguageModel],
    field: str,
    value: bool,
) -> dict:
    """Rewrite all duplicated cuDNN leaves and dependent digests."""
    def mutate(observation: dict) -> None:
        if observation["producer"] == "train_synthetic_weights":
            observation["execution"][field] = value
        for segment in observation["segments"]:
            segment["runtime"][field] = value

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)
    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    if installed["producer"] == "train_synthetic_weights":
        assert installed["execution"][field] is value
    assert installed["segments"]
    assert all(
        segment["runtime"][field] is value
        for segment in installed["segments"]
    )
    return installed


def _rewrite_milestone_deterministic_posture(
    case: tuple[dict, dict, str, TinyLanguageModel],
    requested: bool,
    actual: bool,
) -> dict:
    """Rewrite deterministic request/effect leaves and dependent digests."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    run_config["deterministic_algorithms"] = requested
    if observation["producer"] == "train_synthetic_weights":
        observation["execution"][
            "requested_deterministic_algorithms"] = requested
        observation["execution"]["deterministic_algorithms"] = actual
    for segment in observation["segments"]:
        segment["runtime"][
            "requested_deterministic_algorithms"] = requested
        segment["runtime"]["deterministic_algorithms"] = actual

    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    assert run_config["deterministic_algorithms"] is requested
    if installed["producer"] == "train_synthetic_weights":
        assert installed["execution"][
            "requested_deterministic_algorithms"] is requested
        assert installed["execution"]["deterministic_algorithms"] is actual
    assert installed["segments"]
    assert all(
        segment["runtime"][
            "requested_deterministic_algorithms"] is requested
        and segment["runtime"]["deterministic_algorithms"] is actual
        for segment in installed["segments"]
    )
    return installed


def _rewrite_milestone_synthetic_update_learning_rate(
    case: tuple[dict, dict, str, TinyLanguageModel],
    learning_rate: float,
) -> dict:
    """Rewrite one synthetic update rate and every dependent digest."""
    def mutate(observation: dict) -> None:
        assert observation["producer"] == "train_synthetic_weights"
        observation["updates"][0]["learning_rate"] = learning_rate
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)
    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    assert installed["updates"][0]["learning_rate"] == learning_rate
    return installed


def _rewrite_milestone_synthetic_update_coordinates(
    case: tuple[dict, dict, str, TinyLanguageModel],
    witness: str | None,
) -> dict:
    """Install two synthetic updates, one optional witness, and all digests."""
    def mutate(observation: dict) -> None:
        assert observation["producer"] == "train_synthetic_weights"
        second_update = deepcopy(observation["updates"][0])
        second_update.update({
            "index": 1,
            "epoch": 1,
            "batch": 2,
            "source_batch_index": 1,
            "step": 2,
        })
        observation["updates"].append(second_update)
        observation["update_count"] = 2
        observation["segments"][0].update({
            "end_step": 2,
            "update_end_index": 2,
        })
        if witness == "batch-shift":
            observation["updates"][0]["batch"] = 2
        elif witness == "batch-duplicate":
            observation["updates"][1]["batch"] = 1
        elif witness == "batch-skip":
            observation["updates"][1]["batch"] = 3
        elif witness == "source-shift":
            observation["updates"][0]["source_batch_index"] = 1
        elif witness == "source-duplicate":
            observation["updates"][1]["source_batch_index"] = 0
        elif witness == "source-skip":
            observation["updates"][1]["source_batch_index"] = 2
        elif witness == "source-reordered":
            observation["updates"][0]["source_batch_index"] = 1
            observation["updates"][1]["source_batch_index"] = 0
        elif witness == "batch-bool":
            observation["updates"][0]["batch"] = False
        elif witness == "batch-float":
            observation["updates"][0]["batch"] = 1.0
        elif witness == "source-bool":
            observation["updates"][0]["source_batch_index"] = False
        elif witness == "source-float":
            observation["updates"][0]["source_batch_index"] = 0.0
        else:
            assert witness is None
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)
    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    assert installed["update_count"] == 2
    return installed


def _rewrite_milestone_synthetic_segment_topology(
    case: tuple[dict, dict, str, TinyLanguageModel],
    witness: str,
) -> dict:
    """Rewrite synthetic segments and every dependent digest."""
    def mutate(observation: dict) -> None:
        assert observation["producer"] == "train_synthetic_weights"
        second_update = deepcopy(observation["updates"][0])
        second_update.update({
            "index": 1,
            "epoch": 2,
            "batch": 2,
            "source_batch_index": 1,
            "step": 2,
        })
        observation["updates"].append(second_update)
        observation["update_count"] = 2
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])
        if witness == "single-segment-two-epoch":
            observation["segments"][0].update({
                "end_epoch": 2,
                "end_step": 2,
                "update_end_index": 2,
            })
            return
        assert witness == "synthetic-resume-segment"
        observation["segments"].append({
            "kind": "resume",
            "start_epoch": 1,
            "end_epoch": 2,
            "start_step": 1,
            "end_step": 2,
            "update_start_index": 1,
            "update_end_index": 2,
            "runtime": deepcopy(observation["segments"][0]["runtime"]),
        })

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)
    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    assert installed["update_count"] == 2
    assert installed["updates"][1]["epoch"] == 2
    return installed


def _rewrite_milestone_synthetic_initialization(
    case: tuple[dict, dict, str, TinyLanguageModel],
    *,
    warm_start: bool,
) -> dict:
    """Rewrite synthetic initialization and every dependent digest."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    if warm_start:
        run_config["mode"] = "warm_start"
        observation["initialization"] = {
            "mode": "warm_start",
            "checkpoint_sha256": "c" * 64,
            "sidecar_sha256": "d" * 64,
        }
    else:
        assert run_config["mode"] == "scratch"
        assert observation["initialization"] == {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        }

    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    expected_mode = "warm_start" if warm_start else "scratch"
    assert run_config["mode"] == expected_mode
    assert installed["initialization"]["mode"] == expected_mode
    return installed


def _rewrite_milestone_synthetic_run_config_mode(
    case: tuple[dict, dict, str, TinyLanguageModel],
    mode: object,
) -> dict:
    """Rewrite only synthetic run-config mode and dependent digests."""
    payload, run_config, _checkpoint_sha256, _model = case
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    run_config["mode"] = mode
    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    installed = _assert_milestone_source_seed_rehash_preconditions(case)
    assert run_config["mode"] == mode
    assert installed["initialization"]["mode"] == "scratch"
    return installed


def _milestone_segment_epoch_case(
    witness: str,
    *,
    checkpoint_sha256: str = "a" * 64,
    tokenizer_sha256: str = "b" * 64,
    vocab_size: int = 263,
) -> tuple[dict, dict, str, TinyLanguageModel]:
    if witness in {"synthetic", "synthetic-future"}:
        case = _synthetic_sidecar_case(
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=tokenizer_sha256,
            vocab_size=vocab_size,
        )
    else:
        if witness == "scaled-resume":
            completed_epochs = 3
            successful_positions = [[0, 1], [0, 1], [0, 1]]
        elif witness == "scaled-omitted-epoch":
            completed_epochs = 3
            successful_positions = [[0], [0], [0]]
        elif witness == "scaled-reordered-epoch":
            completed_epochs = 3
            successful_positions = [[0], [0], [0, 1]]
        else:
            completed_epochs = 2
            successful_positions = [[0, 1], [0, 1]]
        case = _scaled_sidecar_case(
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=tokenizer_sha256,
            vocab_size=vocab_size,
            completed_epochs=completed_epochs,
            successful_positions_by_epoch=successful_positions,
        )

    def mutate(observation: dict) -> None:
        if witness == "synthetic-future":
            observation["updates"][0]["epoch"] = 2
            observation["updates_sha256"] = canonical_json_sha256(
                observation["updates"])
            return
        if witness == "scaled-omitted-epoch":
            observation["updates"][1]["epoch"] = 3
            observation["updates_sha256"] = canonical_json_sha256(
                observation["updates"])
            return
        if witness == "scaled-reordered-epoch":
            observation["updates"][2]["epoch"] = 1
            observation["updates_sha256"] = canonical_json_sha256(
                observation["updates"])
            return
        if witness == "synthetic" or witness == "scaled-cross-epoch":
            return
        cut = {
            "scaled-early-cut": 1,
            "scaled-late-cut": 3,
            "scaled-resume": 2,
        }[witness]
        base = observation["segments"][0]
        end_epoch = base["end_epoch"]
        update_end = len(observation["updates"])
        first = deepcopy(base)
        first.update({
            "kind": "fresh",
            "start_epoch": 0,
            "end_epoch": 1,
            "start_step": 0,
            "end_step": cut,
            "update_start_index": 0,
            "update_end_index": cut,
        })
        second = deepcopy(base)
        second.update({
            "kind": "resume",
            "start_epoch": 1,
            "end_epoch": end_epoch,
            "start_step": cut,
            "end_step": update_end,
            "update_start_index": cut,
            "update_end_index": update_end,
        })
        observation["segments"] = [first, second]

    _install_rehashed_direct_sidecar_observation(
        "milestone1", case, mutate)
    _assert_milestone_source_seed_rehash_preconditions(case)
    return case


def _validate_milestone_data_order_shuffle_seed_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise consumer semantics without shared observation validation."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_cudnn_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent semantics without shared observation validation."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_deterministic_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent semantics without shared observation validation."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_synthetic_update_learning_rate_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent semantics without shared observation validation."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_synthetic_update_coordinate_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent synthetic update-coordinate semantics directly."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_synthetic_segment_topology_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent synthetic topology semantics directly."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_synthetic_initialization_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise independent synthetic initialization semantics directly."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


def _validate_milestone_segment_epoch_semantics(
    case: tuple[dict, dict, str, TinyLanguageModel],
) -> dict:
    """Exercise segment ownership without shared observation validation."""
    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    return stage_validation._validate_milestone_semantics(
        observation, case[1])


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("scope", "field"), _MILESTONE_SOURCE_SEED_TARGETS)
@pytest.mark.parametrize("bad_value", _MILESTONE_SOURCE_SEED_BAD_VALUES)
def test_milestone_source_seed_type_validation_rejects_coercive_value(
    bad_value,
    scope,
    field,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_source_seed(case, scope, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_source_seed_type_match(scope, field),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_source_seed_type_validation_accepts_integer_zero(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_source_seed(case, "execution", "torch_seed", 0)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    observation = _assert_milestone_source_seed_rehash_preconditions(case)
    _assert_milestone_source_seed_integer_zero(case[1], observation)
    assert evidence["checkpoint_bound"] is True
    assert evidence["milestone_run_config_semantics_bound"] is True
    if surface == "observation":
        assert evidence["numpy_seed_material_replayed"] is True
    else:
        expected_schema = (
            "metadata-only-sidecar-v1"
            if case[0].get("metadata_only") is True
            else "scaled-training-state-v2"
        )
        assert evidence["schema"] == expected_schema
        assert evidence["run_config_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_consumer_rejects_rehashed_hostile_value(
    field,
    bad_value,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_cudnn_posture(case, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_direct_semantics_rejects_hostile_value(
    field,
    bad_value,
    factory,
):
    case = factory()
    _rewrite_milestone_cudnn_posture(case, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        _validate_milestone_cudnn_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_cudnn_posture_consumer_accepts_canonical_value(
    factory,
    surface,
):
    case = factory()

    evidence = _validate_milestone_fixture_surface(surface, *case)
    observation = _assert_milestone_source_seed_rehash_preconditions(case)

    if observation["producer"] == "train_synthetic_weights":
        assert observation["execution"]["cudnn_benchmark"] is False
        assert observation["execution"]["cudnn_deterministic"] is True
    assert all(
        segment["runtime"]["cudnn_benchmark"] is False
        and segment["runtime"]["cudnn_deterministic"] is True
        for segment in observation["segments"]
    )
    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_deterministic_implication_consumer_rejects_true_false(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_deterministic_posture(case, True, False)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_deterministic_implication_direct_semantics_rejects_true_false(
    factory,
):
    case = factory()
    _rewrite_milestone_deterministic_posture(case, True, False)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        _validate_milestone_deterministic_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("requested", "actual"), _MILESTONE_DETERMINISTIC_ALLOWED_POSTURES)
def test_milestone_deterministic_implication_consumer_accepts_reachable_postures(
    requested,
    actual,
    factory,
    surface,
):
    case = factory()
    observation = _rewrite_milestone_deterministic_posture(
        case, requested, actual)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    if observation["producer"] == "train_synthetic_weights":
        assert observation["execution"][
            "requested_deterministic_algorithms"] is requested
        assert observation["execution"][
            "deterministic_algorithms"] is actual
    assert all(
        segment["runtime"][
            "requested_deterministic_algorithms"] is requested
        and segment["runtime"]["deterministic_algorithms"] is actual
        for segment in observation["segments"]
    )
    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_consumer_rejects_hostile_witness(
    witness,
    surface,
):
    case = _milestone_segment_epoch_case(witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_direct_semantics_rejects_hostile_witness(
    witness,
):
    case = _milestone_segment_epoch_case(witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        _validate_milestone_segment_epoch_semantics(case)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_SEQUENCE_WITNESSES)
def test_milestone_segment_epoch_ownership_direct_semantics_rejects_bad_sequence(
    witness,
):
    case = _milestone_segment_epoch_case(witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        _validate_milestone_segment_epoch_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("control", _MILESTONE_SEGMENT_EPOCH_CONTROLS)
def test_milestone_segment_epoch_ownership_consumer_accepts_reachable_control(
    control,
    surface,
):
    case = _milestone_segment_epoch_case(control)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["milestone_run_config_semantics_bound"] is True
    if surface == "sidecar":
        assert evidence["run_config_bound"] is True


@pytest.mark.parametrize("control", _MILESTONE_SEGMENT_EPOCH_CONTROLS)
def test_milestone_segment_epoch_ownership_direct_semantics_accepts_control(
    control,
):
    case = _milestone_segment_epoch_case(control)

    evidence = _validate_milestone_segment_epoch_semantics(case)

    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_consumer_rejects_drift(
    learning_rate,
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_learning_rate(case, learning_rate)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_direct_semantics_rejects_drift(
    learning_rate,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_learning_rate(case, learning_rate)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        _validate_milestone_synthetic_update_learning_rate_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_update_learning_rate_consumer_accepts_canonical(
    surface,
):
    case = _synthetic_sidecar_case()
    observation = _rewrite_milestone_synthetic_update_learning_rate(
        case, 2e-4)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert observation["updates"][0]["learning_rate"] == 2e-4
    assert evidence["milestone_run_config_semantics_bound"] is True


def test_milestone_synthetic_update_learning_rate_direct_semantics_accepts_canonical():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_learning_rate(case, 2e-4)

    evidence = _validate_milestone_synthetic_update_learning_rate_semantics(
        case)

    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_consumer_rejects_hostile_witness(
    witness,
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_coordinates(case, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_direct_semantics_rejects_hostile_witness(
    witness,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_coordinates(case, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        _validate_milestone_synthetic_update_coordinate_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_update_coordinate_consumer_accepts_canonical(
    surface,
):
    case = _synthetic_sidecar_case()
    observation = _rewrite_milestone_synthetic_update_coordinates(case, None)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert [
        (update["batch"], update["source_batch_index"])
        for update in observation["updates"]
    ] == [(1, 0), (2, 1)]
    assert evidence["milestone_run_config_semantics_bound"] is True


def test_milestone_synthetic_update_coordinate_direct_semantics_accepts_canonical():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_update_coordinates(case, None)

    evidence = _validate_milestone_synthetic_update_coordinate_semantics(case)

    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_consumer_rejects_hostile_witness(
    witness,
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_segment_topology(case, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_direct_semantics_rejects_hostile_witness(
    witness,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_segment_topology(case, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        _validate_milestone_synthetic_segment_topology_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_segment_topology_consumer_accepts_canonical(
    surface,
):
    case = _synthetic_sidecar_case()

    evidence = _validate_milestone_fixture_surface(surface, *case)

    observation = case[1][MILESTONE1_OBSERVATION_FIELD]
    assert observation["execution"]["epochs"] == 1
    assert len(observation["segments"]) == 1
    assert evidence["milestone_run_config_semantics_bound"] is True


def test_milestone_synthetic_segment_topology_direct_semantics_accepts_canonical():
    case = _synthetic_sidecar_case()

    evidence = _validate_milestone_synthetic_segment_topology_semantics(case)

    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_initialization_consumer_rejects_warm_start(
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_initialization(case, warm_start=True)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_initialization_match(),
    ):
        _validate_milestone_fixture_surface(surface, *case)


def test_milestone_synthetic_initialization_direct_semantics_rejects_warm_start():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_initialization(case, warm_start=True)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_initialization_match(),
    ):
        _validate_milestone_synthetic_initialization_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_initialization_consumer_accepts_scratch(surface):
    case = _synthetic_sidecar_case()
    observation = _rewrite_milestone_synthetic_initialization(
        case, warm_start=False)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert observation["initialization"] == {
        "mode": "scratch",
        "checkpoint_sha256": None,
        "sidecar_sha256": None,
    }
    assert evidence["milestone_run_config_semantics_bound"] is True


def test_milestone_synthetic_initialization_direct_semantics_accepts_scratch():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_synthetic_initialization(case, warm_start=False)

    evidence = _validate_milestone_synthetic_initialization_semantics(case)

    assert evidence["milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_synthetic_initialization_preserves_scaled_warm_start(
    surface,
):
    evidence = _validate_milestone_fixture_surface(
        surface, *_scaled_warm_start_case())

    assert evidence["initialization_run_config_fields_present"] is True
    assert evidence["initialization_run_config_digests_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_COERCIVE_VALUES)
def test_milestone_data_order_shuffle_seed_consumer_rejects_rehashed_nested_value(
    bad_value,
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_data_order_shuffle_seed(
        case, "settings", bad_value)

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_match("settings"),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_COERCIVE_VALUES)
def test_milestone_data_order_shuffle_seed_direct_semantics_rejects_nested_value(
    bad_value,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_data_order_shuffle_seed(
        case, "settings", bad_value)

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_match("settings"),
    ):
        _validate_milestone_data_order_shuffle_seed_semantics(case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_milestone_data_order_shuffle_seed_consumer_accepts_exact_integer_zero(
    surface,
):
    case = _synthetic_sidecar_case()
    observation = _rewrite_milestone_data_order_shuffle_seed(
        case, "settings", 0)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert type(observation["execution"]["shuffle_seed"]) is int
    assert observation["execution"]["shuffle_seed"] == 0
    assert type(
        observation["settings"]["data_order"]["shuffle_seed"]
    ) is int
    assert observation["settings"]["data_order"]["shuffle_seed"] == 0
    assert evidence["checkpoint_bound"] is True
    assert evidence["milestone_run_config_semantics_bound"] is True
    if surface == "sidecar":
        assert evidence["schema"] == "metadata-only-sidecar-v1"
        assert evidence["run_config_bound"] is True


def test_milestone_data_order_shuffle_seed_direct_semantics_accepts_integer_zero():
    case = _synthetic_sidecar_case()
    observation = _rewrite_milestone_data_order_shuffle_seed(
        case, "settings", 0)

    evidence = _validate_milestone_data_order_shuffle_seed_semantics(case)

    assert type(observation["execution"]["shuffle_seed"]) is int
    assert observation["execution"]["shuffle_seed"] == 0
    assert type(
        observation["settings"]["data_order"]["shuffle_seed"]
    ) is int
    assert observation["settings"]["data_order"]["shuffle_seed"] == 0
    assert evidence["milestone_run_config_semantics_bound"] is True


def test_milestone_data_order_shuffle_seed_consumer_keeps_integer_one_rejection():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_data_order_shuffle_seed(case, "settings", 1)

    with pytest.raises(
        ValueError,
        match=(
            f"(?:{re.escape('milestone1 synthetic data order mismatch')}|"
            f"{_milestone_data_order_shuffle_seed_match('settings')})"
        ),
    ):
        _validate_milestone_fixture_surface("observation", *case)


def test_milestone_data_order_shuffle_seed_direct_semantics_keeps_integer_one_rejection():
    case = _synthetic_sidecar_case()
    _rewrite_milestone_data_order_shuffle_seed(case, "settings", 1)

    with pytest.raises(
        ValueError,
        match=(
            f"(?:{re.escape('milestone1 synthetic data order mismatch')}|"
            f"{_milestone_data_order_shuffle_seed_match('settings')})"
        ),
    ):
        _validate_milestone_data_order_shuffle_seed_semantics(case)


@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_COERCIVE_VALUES)
def test_milestone_data_order_shuffle_seed_consumer_keeps_execution_leaf_strict(
    bad_value,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_data_order_shuffle_seed(
        case, "execution", bad_value)

    with pytest.raises(
        ValueError,
        match=(
            f"(?:{re.escape('milestone1 shuffle seed must be an integer >= 0')}|"
            f"{_milestone_data_order_shuffle_seed_match('execution')})"
        ),
    ):
        _validate_milestone_data_order_shuffle_seed_semantics(case)


def test_milestone_reserved_metric_key_contract_is_exact_and_immutable():
    reserved = getattr(
        milestone1_observation_module,
        "MILESTONE1_RESERVED_METRIC_KEYS",
        None,
    )

    assert reserved == _MILESTONE1_RESERVED_METRIC_KEYS
    assert isinstance(reserved, frozenset)


def test_milestone_unsynced_null_metric_contract_is_exact_and_immutable():
    shared = getattr(
        milestone1_observation_module,
        "MILESTONE1_UNSYNCED_NULL_METRIC_KEYS",
        None,
    )
    independent = getattr(
        stage_validation,
        "INDEPENDENT_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS",
        None,
    )

    assert shared == _MILESTONE1_UNSYNCED_NULL_METRIC_KEYS
    assert independent == _MILESTONE1_UNSYNCED_NULL_METRIC_KEYS
    assert isinstance(shared, frozenset)
    assert isinstance(independent, frozenset)


@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
@pytest.mark.parametrize("bad_value", _MILESTONE1_UNSYNCED_RAW_BAD_VALUES)
def test_milestone_update_normalizer_rejects_nonnull_unsynced_group_metric(
    metric_key,
    bad_value,
):
    with pytest.raises(ValueError, match="metric .* must remain null"):
        normalize_milestone1_update(
            {"loss": 0.25, metric_key: bad_value},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )


def test_milestone_update_normalizer_accepts_null_unsynced_group_metrics():
    raw = {
        "loss": 0.25,
        **{
            key: None for key in _MILESTONE1_UNSYNCED_NULL_METRIC_KEYS
        },
    }

    update = normalize_milestone1_update(
        raw,
        index=0,
        epoch=1,
        batch=1,
        source_batch_index=0,
        step=1,
        learning_rate=2e-4,
    )

    assert update["metrics"] == {
        key: None for key in _MILESTONE1_UNSYNCED_NULL_METRIC_KEYS
    }


def test_milestone_update_normalizer_extracts_loss_and_preserves_nonmatches():
    with pytest.raises(ValueError, match="record loss"):
        normalize_milestone1_update(
            {"custom_metric": 1.0},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )

    update = normalize_milestone1_update(
        {
            "loss": 0.25,
            "custom_metric": 1.0,
            "Loss": 2.0,
            " loss ": 3.0,
            "objective": 4.0,
        },
        index=0,
        epoch=1,
        batch=1,
        source_batch_index=0,
        step=1,
        learning_rate=2e-4,
    )

    assert update["loss"] == 0.25
    assert update["metrics"] == {
        " loss ": 3.0,
        "Loss": 2.0,
        "custom_metric": 1.0,
        "objective": 4.0,
    }
    assert update["metrics_sha256"] == canonical_json_sha256(
        update["metrics"])


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_validation_rejects_fully_rehashed_reserved_loss_metric(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_metrics(case, {"loss": 0.0})

    with pytest.raises(ValueError, match="reserved metric"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key",
    ["custom_metric", "Loss", " loss ", "objective"],
)
def test_milestone_validation_accepts_nonreserved_metric(
    metric_key,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_metrics(case, {metric_key: 0.0})

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["checkpoint_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_milestone_validation_rejects_rehashed_nonnull_unsynced_group_metric(
    metric_key,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_metrics(case, {metric_key: 0})

    with pytest.raises(ValueError, match="metric .* must remain null"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "bad_value", _MILESTONE1_UNSYNCED_NORMALIZED_BAD_VALUES)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_milestone_observation_rejects_every_nonnull_unsynced_metric_form(
    metric_key,
    bad_value,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_update_metrics(case, {metric_key: bad_value})

    with pytest.raises(ValueError, match="metric .* must remain null"):
        _validate_milestone_fixture_surface("observation", *case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_milestone_unsynced_group_metric_direct_semantics_rejects_nonnull(
    metric_key,
    factory,
):
    case = factory()
    _rewrite_milestone_update_metrics(case, {metric_key: 0})
    _payload, run_config, _checkpoint_sha256, _model = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]

    with pytest.raises(ValueError, match="metric .* must remain null"):
        stage_validation._validate_milestone_semantics(
            observation, run_config)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_milestone_validation_accepts_null_unsynced_group_metric(
    metric_key,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_metrics(case, {metric_key: None})

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["checkpoint_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("metric_key", "value"),
    [
        pytest.param("worst_difficulty_group_id", -1, id="difficulty-id"),
        pytest.param("harmless_custom_metric", 1.0, id="custom"),
    ],
)
def test_milestone_unsynced_null_rule_preserves_out_of_scope_metrics(
    metric_key,
    value,
    surface,
):
    case = _synthetic_sidecar_case()
    _rewrite_milestone_update_metrics(case, {metric_key: value})

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["checkpoint_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_validation_rejects_fully_rehashed_negative_update_loss(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_loss(case, -0.25)

    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_update_loss_direct_semantics_rejects_negative(factory):
    case = factory()
    _rewrite_milestone_update_loss(case, -0.25)
    _payload, run_config, _checkpoint_sha256, _model = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]

    with pytest.raises(
        ValueError,
        match=r"update(?: \d+)? loss.*nonnegative",
    ):
        stage_validation._validate_milestone_semantics(
            observation, run_config)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "loss", [0.0, -0.0, 0.25], ids=["zero", "signed-zero", "positive"])
def test_milestone_validation_accepts_nonnegative_update_loss(
    loss,
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_update_loss(case, loss)

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["checkpoint_bound"] is True


def test_evolved_reserved_metric_key_contract_is_exact_and_immutable():
    assert stage_validation.EVOLVED_RAW_TEXT_UPDATE_KEYS == (
        _EVOLVED_RAW_TEXT_UPDATE_KEYS
    )
    assert stage_validation.EVOLVED_STRUCTURAL_UPDATE_KEYS == (
        _EVOLVED_STRUCTURAL_UPDATE_KEYS
    )
    assert stage_validation.EVOLVED_RESERVED_METRIC_KEYS == (
        _EVOLVED_RESERVED_METRIC_KEYS
    )
    assert isinstance(
        stage_validation.EVOLVED_RAW_TEXT_UPDATE_KEYS, frozenset)
    assert isinstance(
        stage_validation.EVOLVED_STRUCTURAL_UPDATE_KEYS, frozenset)
    assert isinstance(
        stage_validation.EVOLVED_RESERVED_METRIC_KEYS, frozenset)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "reserved_key", sorted(_EVOLVED_RESERVED_METRIC_KEYS))
def test_evolved_validation_rejects_every_reserved_sft_metric_key(
    reserved_key,
    surface,
):
    case = _continuation_sidecar_case("evolved_continuation")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    _replace_normalized_update_metrics(
        observation["sft"]["updates"][0], {reserved_key: 0.0})
    _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)

    with pytest.raises(ValueError, match="reserved metric"):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize(
    ("refinement_enabled", "expected_labels"),
    [
        (False, {"Evolved SFT", "Evolved control refinement"}),
        (True, {"Evolved SFT", "Evolved refinement"}),
    ],
    ids=["control", "treatment"],
)
def test_evolved_validation_scopes_reserved_keys_to_every_update_phase(
    monkeypatch,
    refinement_enabled,
    expected_labels,
):
    observed: dict[str, object] = {}
    original = stage_validation._validate_normalized_updates

    def record_reserved_keys(*args, **kwargs):
        observed[kwargs["label"]] = kwargs.pop("reserved_metric_keys", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        stage_validation, "_validate_normalized_updates", record_reserved_keys)
    case = _continuation_sidecar_case(
        "evolved_continuation", refinement_enabled=refinement_enabled)

    _validate_continuation_fixture_surface(
        "evolved_continuation", "observation", case)

    assert set(observed) == expected_labels
    assert all(
        keys == _EVOLVED_RESERVED_METRIC_KEYS
        for keys in observed.values()
    )


@pytest.mark.parametrize(
    "metric_key",
    [*sorted(_EVOLVED_RESERVED_METRIC_KEYS), "harmless_custom_metric"],
)
def test_english_validation_keeps_open_metric_key_namespace(metric_key):
    case = _continuation_sidecar_case("english_continuation")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["english_continuation_observation"])
    _replace_normalized_update_metrics(
        observation["updates"][0], {metric_key: 0.0})
    _rehash_continuation_capacity_case(
        case, "english_continuation", observation)

    evidence = _validate_continuation_fixture_surface(
        "english_continuation", "observation", case)

    assert evidence["update_count"] == 1


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "torch_seed", [False, 0.0], ids=["bool-false", "float-zero"])
def test_chain_v35_english_torch_seed_type_rejects_coercive_value(
    torch_seed,
    surface,
):
    case = _continuation_sidecar_case("english_continuation")
    _install_rehashed_direct_sidecar_observation(
        "english_continuation",
        case,
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", torch_seed),
    )

    with pytest.raises(ValueError, match="English torch seed.*integer"):
        _validate_continuation_fixture_surface(
            "english_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_english_torch_seed_type_accepts_integer_zero(surface):
    case = _continuation_sidecar_case("english_continuation")
    _install_rehashed_direct_sidecar_observation(
        "english_continuation",
        case,
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", 0),
    )

    evidence = _validate_continuation_fixture_surface(
        "english_continuation", surface, case)

    if surface == "observation":
        assert evidence["update_count"] == 1
    else:
        assert evidence["schema"] == "metadata-only-sidecar-v1"
        assert evidence["checkpoint_bound"] is True


@pytest.mark.parametrize(
    "torch_seed", [False, 0.0], ids=["bool-false", "float-zero"])
def test_terminal_chain_v35_english_torch_seed_type_rejects_coercive_value(
    tmp_path,
    torch_seed,
):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths["english_continuation"],
        "english_continuation",
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", torch_seed),
    )
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    with pytest.raises(
        CheckpointMetadataError, match="English torch seed.*integer",
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_english_torch_seed_type_accepts_integer_zero(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths["english_continuation"],
        "english_continuation",
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", 0),
    )
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == list(
        STAGES[:3])


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "torch_seed", [False, 0.0], ids=["bool-false", "float-zero"])
def test_chain_v35_evolved_torch_seed_type_rejects_coercive_value(
    torch_seed,
    surface,
):
    case = _continuation_sidecar_case("evolved_continuation")
    _install_rehashed_direct_sidecar_observation(
        "evolved_continuation",
        case,
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", torch_seed),
    )

    with pytest.raises(ValueError, match="Evolved torch seed.*integer"):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_evolved_torch_seed_type_accepts_integer_zero(surface):
    case = _continuation_sidecar_case("evolved_continuation")
    _install_rehashed_direct_sidecar_observation(
        "evolved_continuation",
        case,
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", 0),
    )

    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)

    if surface == "observation":
        assert evidence["sft_update_count"] == 1
    else:
        assert evidence["schema"] == "metadata-only-sidecar-v1"
        assert evidence["checkpoint_bound"] is True


@pytest.mark.parametrize(
    "torch_seed", [False, 0.0], ids=["bool-false", "float-zero"])
def test_terminal_chain_v35_evolved_torch_seed_type_rejects_coercive_value(
    tmp_path,
    torch_seed,
):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths["evolved_continuation"],
        "evolved_continuation",
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", torch_seed),
    )

    with pytest.raises(
        CheckpointMetadataError, match="Evolved torch seed.*integer",
    ):
        _validate_chain(paths, tokenizer_path)


def test_terminal_chain_v35_evolved_torch_seed_type_accepts_integer_zero(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths["evolved_continuation"],
        "evolved_continuation",
        lambda observation: observation["execution"].__setitem__(
            "torch_seed", 0),
    )

    evidence = _validate_chain(paths, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == list(STAGES)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "metric_key", ["harmless_custom_metric", "Prompt", " prompt "])
def test_evolved_validation_accepts_nonreserved_metric(metric_key, surface):
    case = _continuation_sidecar_case("evolved_continuation")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    _replace_normalized_update_metrics(
        observation["sft"]["updates"][0],
        {metric_key: 0.0},
    )
    _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)

    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)

    if surface == "observation":
        assert evidence["sft_update_count"] == 1
    else:
        assert evidence["schema"] == "metadata-only-sidecar-v1"
        assert evidence["checkpoint_bound"] is True


def _english_update_capacity_case(
    *, row_count: int, update_count: int,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _continuation_sidecar_case("english_continuation")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["english_continuation_observation"])
    observation["inputs"]["converted_row_count"] = row_count
    observation["updates"] = _fixture_normalized_updates(update_count)
    observation["update_count"] = update_count
    run_config["jsonl_rows"] = row_count
    return _rehash_continuation_capacity_case(
        case, "english_continuation", observation)


def _evolved_sft_update_capacity_case(
    *, row_count: int, update_count: int,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _continuation_sidecar_case("evolved_continuation")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    source_rows = (1, row_count - 1)
    for source, count in zip(
        observation["inputs"]["sources"], source_rows, strict=True,
    ):
        source["converted_row_count"] = count
    observation["inputs"]["combined_row_count"] = row_count
    observation["sft"]["updates"] = _fixture_normalized_updates(update_count)
    observation["sft"]["update_count"] = update_count
    run_config["jsonl_rows"] = row_count
    for component, count in zip(
        run_config["component_jsonl"], source_rows, strict=True,
    ):
        component["rows"] = count
    return _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)


def _evolved_refinement_update_capacity_case(
    *, pair_count: int, update_count: int,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _continuation_sidecar_case(
        "evolved_continuation", refinement_enabled=True)
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    observation["inputs"]["preference_inputs"][0]["pairs"] = pair_count
    observation["inputs"]["preference_pair_count"] = pair_count
    observation["refinement"]["pair_count"] = pair_count
    observation["refinement"]["updates"] = _fixture_normalized_updates(
        update_count, objective="dpo")
    observation["refinement"]["update_count"] = update_count
    run_config["preference_inputs"][0]["pairs"] = pair_count
    run_config["preference_pair_count"] = pair_count
    run_config["preference_update_count"] = update_count
    return _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)


def _bind_evolved_preference_posture_fixture(
    run_config: dict,
    observation: dict,
    *,
    posture: object,
    preference_inputs: list[dict],
) -> None:
    """Install and fully rehash one declared evolved preference posture."""
    preferences = deepcopy(preference_inputs)
    pair_count = sum(item["pairs"] for item in preferences)
    treatment = posture != "omitted_phase5_control"
    refinement_updates = (
        [_normalized_update(objective="dpo")] if treatment else []
    )
    observation["inputs"].update({
        "preference_inputs": preferences,
        "preference_pair_count": pair_count,
        "default_preference_posture": posture,
    })
    observation["refinement"] = {
        "enabled": treatment,
        "objective": "dpo" if treatment else None,
        "pair_count": pair_count,
        "settings": _evolved_refinement_settings() if treatment else None,
        "update_count": len(refinement_updates),
        "updates": refinement_updates,
        "updates_sha256": canonical_json_sha256(refinement_updates),
    }
    run_config.update({
        "preference_inputs": [
            {
                **item,
                "path": f"/fixture/preference-{index}.jsonl",
                **({
                    "manifest_path": (
                        f"/fixture/preference-{index}.manifest.json"
                    ),
                } if {
                    "manifest_sha256", "manifest_schema_version"
                } & item.keys() else {}),
            }
            for index, item in enumerate(preferences)
        ],
        "preference_pair_count": pair_count,
        "preference_update_count": len(refinement_updates),
        "default_preference_posture": posture,
    })
    if treatment:
        run_config.update({
            "refinement_seq_len": ARCHITECTURE["seq_len"],
            "refinement_objective": "dpo",
            "refinement_beta": 0.1,
            "refinement_alpha_diff": 0.0,
            "refinement_shuffle_seed": 0,
        })
    else:
        for field in _EVOLVED_REFINEMENT_FIELDS:
            run_config.pop(field, None)


def _evolved_preference_posture_case(
    *, posture: object, preference_inputs: list[dict],
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _continuation_sidecar_case(
        "evolved_continuation",
        refinement_enabled=posture != "omitted_phase5_control",
    )
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    _bind_evolved_preference_posture_fixture(
        run_config,
        observation,
        posture=posture,
        preference_inputs=preference_inputs,
    )
    return _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)


_EVOLVED_DEFAULT_PREFERENCE = {
    "role": "default",
    "sha256": "e" * 64,
    "pairs": 1,
}
_EVOLVED_EXTRA_PREFERENCE = {
    "role": "extra",
    "sha256": "d" * 64,
    "pairs": 1,
}
_EVOLVED_PREBUILT_DEFAULT_PREFERENCE = {
    **_EVOLVED_DEFAULT_PREFERENCE,
    "manifest_sha256": "f" * 64,
    "manifest_schema_version": 3,
}


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("posture", "preference_inputs"),
    [
        ("omitted_phase5_control", []),
        (
            "materialized_from_evolved_source",
            [_EVOLVED_DEFAULT_PREFERENCE, _EVOLVED_EXTRA_PREFERENCE],
        ),
        (
            "prebuilt_manifest_bound",
            [_EVOLVED_PREBUILT_DEFAULT_PREFERENCE, _EVOLVED_EXTRA_PREFERENCE],
        ),
    ],
    ids=["control", "materialized-with-extra", "prebuilt-with-extra"],
)
def test_chain_accepts_canonical_evolved_preference_postures(
    posture, preference_inputs, surface,
):
    case = _evolved_preference_posture_case(
        posture=posture, preference_inputs=preference_inputs)

    _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("posture", "preference_inputs"),
    [
        ("prebuilt_manifest_bound", [_EVOLVED_DEFAULT_PREFERENCE]),
        (
            "prebuilt_manifest_bound",
            [{
                **_EVOLVED_DEFAULT_PREFERENCE,
                "manifest_sha256": "f" * 64,
            }],
        ),
        (
            "materialized_from_evolved_source",
            [_EVOLVED_PREBUILT_DEFAULT_PREFERENCE],
        ),
        (
            "materialized_from_evolved_source",
            [
                _EVOLVED_DEFAULT_PREFERENCE,
                {
                    **_EVOLVED_EXTRA_PREFERENCE,
                    "manifest_sha256": "c" * 64,
                    "manifest_schema_version": 3,
                },
            ],
        ),
        (
            "prebuilt_manifest_bound",
            [
                _EVOLVED_PREBUILT_DEFAULT_PREFERENCE,
                {
                    **_EVOLVED_EXTRA_PREFERENCE,
                    "manifest_sha256": "c" * 64,
                    "manifest_schema_version": 3,
                },
            ],
        ),
        ("materialized_from_evolved_source", [_EVOLVED_EXTRA_PREFERENCE]),
        (
            "materialized_from_evolved_source",
            [_EVOLVED_EXTRA_PREFERENCE, _EVOLVED_DEFAULT_PREFERENCE],
        ),
        (
            "materialized_from_evolved_source",
            [
                _EVOLVED_DEFAULT_PREFERENCE,
                {**_EVOLVED_DEFAULT_PREFERENCE, "sha256": "c" * 64},
            ],
        ),
        (
            "materialized_from_evolved_source",
            [_EVOLVED_DEFAULT_PREFERENCE, {
                **_EVOLVED_EXTRA_PREFERENCE,
                "sha256": _EVOLVED_DEFAULT_PREFERENCE["sha256"],
            }],
        ),
    ],
    ids=[
        "prebuilt-missing-manifest",
        "prebuilt-partial-manifest",
        "materialized-default-with-manifest",
        "materialized-extra-with-manifest",
        "prebuilt-extra-with-manifest",
        "extra-only",
        "default-not-first",
        "multiple-defaults",
        "duplicate-digest",
    ],
)
def test_chain_rejects_producer_impossible_evolved_preference_postures(
    posture, preference_inputs, surface,
):
    case = _evolved_preference_posture_case(
        posture=posture, preference_inputs=preference_inputs)

    with pytest.raises(ValueError, match="Evolved preference"):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("posture", [[], {}], ids=["list", "mapping"])
def test_chain_rejects_unhashable_evolved_preference_posture(
    posture, surface,
):
    case = _evolved_preference_posture_case(
        posture=posture,
        preference_inputs=[_EVOLVED_DEFAULT_PREFERENCE],
    )

    with pytest.raises(ValueError, match="Evolved preference posture"):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize(
    ("posture", "preference_inputs"),
    [
        ("prebuilt_manifest_bound", [_EVOLVED_DEFAULT_PREFERENCE]),
        (
            "materialized_from_evolved_source",
            [_EVOLVED_DEFAULT_PREFERENCE, {
                **_EVOLVED_EXTRA_PREFERENCE,
                "sha256": _EVOLVED_DEFAULT_PREFERENCE["sha256"],
            }],
        ),
    ],
    ids=["prebuilt-missing-manifest", "duplicate-digest"],
)
def test_evolved_run_config_binding_rejects_impossible_preference_posture(
    posture, preference_inputs,
):
    case = _evolved_preference_posture_case(
        posture=posture, preference_inputs=preference_inputs)
    _payload, run_config, *_ = case
    observation = run_config["evolved_continuation_observation"]

    with pytest.raises(ValueError, match="Evolved preference"):
        stage_validation.validate_continuation_run_config_binding(
            "evolved_continuation", observation, run_config)


def test_chain_v35_rejects_rehashed_prebuilt_posture_without_manifest(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    evolved_path = paths["evolved_continuation"]
    payload = torch.load(
        training_state_path(evolved_path),
        map_location="cpu",
        weights_only=True,
    )
    run_config = dict(payload["run_config"])
    observation = deepcopy(
        run_config["evolved_continuation_observation"])
    _bind_evolved_preference_posture_fixture(
        run_config,
        observation,
        posture="prebuilt_manifest_bound",
        preference_inputs=[_EVOLVED_DEFAULT_PREFERENCE],
    )
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config["evolved_continuation_observation"] = observation
    run_config["evolved_continuation_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(evolved_path, run_config)

    with pytest.raises(
        CheckpointMetadataError, match="Evolved preference.*manifest",
    ):
        _validate_chain(paths, tokenizer_path)


def _fixture_grpo_schedule(observation: dict) -> list[list[str]]:
    topics = list(observation["prompt_pool"]["topics"])
    execution = observation["execution"]
    algorithm = execution.get("schedule_algorithm")
    if algorithm == GRPO_SCHEDULE_ALGORITHM:
        return replay_grpo_topic_schedule(
            topics,
            seed=execution["seed"],
            epochs=execution["epochs"],
            topics_per_epoch=execution["topics_per_epoch"],
            algorithm=algorithm,
        )
    rng = random.Random(execution["seed"])
    legacy_schedule = []
    for _epoch in range(execution["epochs"]):
        rng.shuffle(topics)
        legacy_schedule.append(list(topics[:execution["topics_per_epoch"]]))
    return legacy_schedule


def _refresh_grpo_schedule_slots(observation: dict) -> None:
    updates = observation["updates"]
    update_cursor = 0
    slots = []
    for epoch, topics in enumerate(_fixture_grpo_schedule(observation)):
        for position, topic in enumerate(topics):
            update_index = None
            outcome = "skipped_no_teacher_oracle"
            if update_cursor < len(updates):
                update = updates[update_cursor]
                if update["epoch"] == epoch and update["topic"] == topic:
                    update_index = update_cursor
                    outcome = "updated"
                    update_cursor += 1
            slots.append({
                "index": len(slots),
                "epoch": epoch,
                "position": position,
                "topic": topic,
                "outcome": outcome,
                "update_index": update_index,
            })
    observation["schedule_slot_count"] = len(slots)
    observation["schedule_slots"] = slots
    observation["schedule_slots_sha256"] = canonical_json_sha256(slots)


def _rehash_grpo_case(
    case: tuple[dict, dict, str, TinyLanguageModel, str, str],
    observation: dict,
    *,
    refresh_schedule: bool = True,
    refresh_schedule_digest: bool = True,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    payload, run_config, *_ = case
    observation.pop("observation_sha256", None)
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    if "schedule_slots" in observation:
        prompt_topics = observation.get("prompt_pool", {}).get("topics")
        schedule_inputs_valid = (
            isinstance(prompt_topics, list)
            and bool(prompt_topics)
            and len(prompt_topics) <= 4096
            and all(isinstance(topic, str) and topic for topic in prompt_topics)
        )
        if refresh_schedule and schedule_inputs_valid:
            _refresh_grpo_schedule_slots(observation)
        elif refresh_schedule_digest:
            observation["schedule_slots_sha256"] = canonical_json_sha256(
                observation["schedule_slots"])
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config["grpo_stage_observation"] = observation
    run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config
    return case


def _grpo_v26_sidecar_case(
    *,
    run_config_reasoning_format: object = "thought-legacy",
    observation_reasoning_format: object = "thought-legacy",
    include_observation_reasoning_format: bool = True,
    run_config_schedule_algorithm: object = GRPO_SCHEDULE_ALGORITHM,
    observation_schedule_algorithm: object = GRPO_SCHEDULE_ALGORITHM,
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _continuation_sidecar_case("grpo")
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = GRPO_STAGE_OBSERVATION_SCHEMA
    observation["raw_candidates_recorded"] = True
    observation["raw_candidate_completions_recorded"] = True
    observation["raw_candidate_token_ids_recorded"] = True
    observation["raw_prompt_token_ids_recorded"] = True
    observation["execution"]["max_new_tokens"] = 3
    for update in observation["updates"]:
        _refresh_grpo_candidate_material(update)
        _refresh_grpo_completion_material(update)
        _refresh_grpo_token_material(update)
        _refresh_grpo_rollout_material(update)
    observation.pop("reasoning_format", None)
    if include_observation_reasoning_format:
        observation["reasoning_format"] = observation_reasoning_format
    observation["execution"]["schedule_algorithm"] = (
        observation_schedule_algorithm)
    for update in observation["updates"]:
        update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
            update["topic"],
            update["teacher_signature"],
            str(observation_reasoning_format),
        ).encode("utf-8")).hexdigest()
    run_config["reasoning_format"] = run_config_reasoning_format
    run_config["schedule_algorithm"] = run_config_schedule_algorithm
    run_config["max_new_tokens"] = 3
    return _rehash_grpo_case(case, observation)


def _grpo_v27_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v9"
    observation["raw_candidates_recorded"] = True
    observation.pop("raw_candidate_completions_recorded")
    observation.pop("raw_candidate_token_ids_recorded")
    observation.pop("raw_prompt_token_ids_recorded")
    for update in observation["updates"]:
        _refresh_grpo_candidate_material(update)
        for key in (
            "candidate_completions",
            "candidate_completion_sha256",
            "candidate_completion_batch_sha256",
            "candidate_reasoning_closed",
            "candidate_token_ids",
            "candidate_token_sha256",
            "candidate_token_batch_sha256",
            "candidate_eos_terminated",
            *_GRPO_PROMPT_ROLLOUT_FIELDS,
        ):
            update.pop(key)
    return _rehash_grpo_case(case, observation)


def _grpo_v28_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v10"
    observation["raw_candidate_completions_recorded"] = True
    observation.pop("raw_candidate_token_ids_recorded")
    observation.pop("raw_prompt_token_ids_recorded")
    for update in observation["updates"]:
        _refresh_grpo_candidate_material(update)
        _refresh_grpo_completion_material(update)
        for key in (
            "candidate_token_ids",
            "candidate_token_sha256",
            "candidate_token_batch_sha256",
            "candidate_eos_terminated",
            *_GRPO_PROMPT_ROLLOUT_FIELDS,
        ):
            update.pop(key)
    return _rehash_grpo_case(case, observation)


def _grpo_v30_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    return _grpo_v26_sidecar_case()


def _grpo_v29_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v11"
    observation.pop("raw_prompt_token_ids_recorded")
    for update in observation["updates"]:
        for key in _GRPO_PROMPT_ROLLOUT_FIELDS:
            update.pop(key)
    return _rehash_grpo_case(case, observation)


def _grpo_historical_v26_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v27_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v8"
    observation["raw_candidates_recorded"] = False
    for update in observation["updates"]:
        update.pop("candidate_rows")
    return _rehash_grpo_case(case, observation)


def _grpo_v25_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v7"
    observation["raw_teacher_tests_recorded"] = False
    for update in observation["updates"]:
        update.pop("teacher_oracle_tests")
    return _rehash_grpo_case(case, observation)


def _grpo_v24_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v25_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v6"
    return _rehash_grpo_case(case, observation)


def _grpo_v23_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v24_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v5"
    return _rehash_grpo_case(case, observation)


def _grpo_v22_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v23_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v4"
    observation["execution"].pop("schedule_algorithm")
    observation["execution"]["python_random_seed"] = observation[
        "execution"]["seed"]
    run_config.pop("schedule_algorithm")
    return _rehash_grpo_case(case, observation)


def _grpo_v21_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v22_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v3"
    for field in (
        "schedule_slot_count",
        "schedule_slots",
        "schedule_slots_sha256",
        "skip_reason_truth_attested",
    ):
        observation.pop(field)
    observation["skipped_topic_observations_recorded"] = False
    return _rehash_grpo_case(case, observation)


def _grpo_v20_sidecar_case(
) -> tuple[dict, dict, str, TinyLanguageModel, str, str]:
    case = _grpo_v21_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v2"
    observation["prompt_pool"].pop("topics")
    observation["updates"][0].pop("teacher_signature")
    observation.pop("raw_prompts_recorded")
    return _rehash_grpo_case(case, observation)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v17_binds_synthetic_run_config_semantics(surface):
    case = _synthetic_sidecar_case()

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["milestone_run_config_semantics_bound"] is True
    assert evidence["milestone_run_config_bound_field_count"] == 6
    assert evidence["initialization_mode_run_config_bound"] is True
    assert evidence["batch_size_run_config_bound"] is True
    assert evidence["loss_alpha_diff_run_config_bound"] is True
    assert evidence["allow_truncation_run_config_bound"] is True
    assert evidence["requested_determinism_run_config_bound"] is True
    assert evidence["device_run_config_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v17_binds_scaled_run_config_semantics(surface):
    case = _scaled_sidecar_case()

    evidence = _validate_milestone_fixture_surface(surface, *case)

    assert evidence["milestone_run_config_semantics_bound"] is True
    assert evidence["milestone_run_config_bound_field_count"] == 11
    assert evidence["optimizer_learning_rate_run_config_bound"] is True
    assert evidence["bf16_request_run_config_bound"] is True
    assert evidence["pre_shuffle_rows_run_config_bound"] is True
    assert evidence["loss_alpha_diff_run_config_bound"] is True
    assert evidence["requested_determinism_run_config_bound"] is True
    assert evidence["device_run_config_bound"] is True
    assert evidence["active_prefix_run_config_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_binds_scaled_scratch_initialization_lineage(surface):
    evidence = _validate_milestone_fixture_surface(
        surface, *_scaled_sidecar_case())

    assert evidence["milestone_run_config_bound_field_count"] == 11
    assert evidence["initialization_run_config_field_presence_bound"] is True
    assert evidence["initialization_run_config_field_count"] == 2
    assert evidence["initialization_run_config_fields_present"] is False
    assert evidence["initialization_run_config_digests_bound"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_binds_scaled_warm_start_initialization_lineage(surface):
    evidence = _validate_milestone_fixture_surface(
        surface, *_scaled_warm_start_case())

    assert evidence["milestone_run_config_bound_field_count"] == 13
    assert evidence["initialization_run_config_field_presence_bound"] is True
    assert evidence["initialization_run_config_field_count"] == 2
    assert evidence["initialization_run_config_fields_present"] is True
    assert evidence["initialization_run_config_digests_bound"] is True


@pytest.mark.parametrize(("total_steps", "expected"), [
    (1, 1),
    (9, 9),
    (10, 10),
    (11, 10),
    (199, 10),
    (200, 10),
    (219, 10),
    (220, 11),
])
def test_canonical_scaled_warmup_steps_boundaries(total_steps, expected):
    assert stage_validation.canonical_scaled_warmup_steps(
        total_steps) == expected


@pytest.mark.parametrize("total_steps", [True, 0, -1, 1.0, "10"])
def test_canonical_scaled_warmup_steps_rejects_invalid_totals(total_steps):
    with pytest.raises(ValueError, match="total_steps.*integer"):
        stage_validation.canonical_scaled_warmup_steps(total_steps)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_rejects_fully_rehashed_noncanonical_scaled_warmup(
    surface,
):
    case = _scaled_sidecar_case()
    _rewrite_scaled_warmup_derivation(case, warmup_steps=1)

    with pytest.raises(ValueError, match="warmup.*canonical"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_scaled_producer_rejects_unsupported_active_prefix_mode(enabled):
    assert _UNSUPPORTED_ACTIVE_PREFIX_MODE != ACTIVE_PREFIX_TRAINING_MODE

    with pytest.raises(
        ValueError,
        match=(
            "(?:unsupported active-prefix.*mode|"
            "active-prefix.*mode.*unsupported)"
        ),
    ):
        _validate_active_prefix_training_config(
            enabled,
            _UNSUPPORTED_ACTIVE_PREFIX_MODE,
            64,
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_scaled_milestone_rejects_fully_rehashed_unsupported_active_prefix_mode(
    enabled,
    surface,
):
    case = _scaled_sidecar_case()
    _rewrite_scaled_active_prefix_mode(
        case,
        enabled=enabled,
        mode=_UNSUPPORTED_ACTIVE_PREFIX_MODE,
    )

    with pytest.raises(
        ValueError,
        match=(
            "(?:unsupported active-prefix.*mode|"
            "active-prefix.*mode.*unsupported)"
        ),
    ):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_rejects_fully_rehashed_negative_alpha_diff(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_alpha_diff(case, alpha_diff=-0.5)

    with pytest.raises(ValueError, match="alpha_diff.*non-negative"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_accepts_positive_alpha_diff_domain(factory):
    case = factory()
    _rewrite_milestone_alpha_diff(case, alpha_diff=0.5)

    evidence = _validate_milestone_fixture_surface("observation", *case)

    assert evidence["loss_alpha_diff_run_config_bound"] is True


@pytest.mark.parametrize(
    ("field", "match"),
    [
        pytest.param(
            "run_config",
            "run_config alpha_diff.*non-negative",
            id="run-config",
        ),
        pytest.param(
            "loss",
            "loss alpha_diff.*non-negative",
            id="loss",
        ),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_binding_rejects_each_negative_alpha_diff_declaration(
    factory,
    field,
    match,
):
    _payload, run_config, _checkpoint_sha256, _model = factory()
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    if field == "run_config":
        run_config["alpha_diff"] = -0.5
    else:
        observation["settings"]["loss"]["alpha_diff"] = -0.5

    with pytest.raises(ValueError, match=match):
        stage_validation.validate_milestone_run_config_binding(
            observation, run_config)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_milestone_rejects_fully_rehashed_noncanonical_num_groups(
    factory,
    surface,
):
    case = factory()
    _rewrite_milestone_num_groups(case, num_groups=3)

    with pytest.raises(ValueError, match="num_groups must equal 4"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    (
        "run_config_checkpoint_sha256",
        "run_config_sidecar_sha256",
    ),
    [
        pytest.param(_MISSING, _MISSING, id="missing-both"),
        pytest.param("c" * 64, _MISSING, id="partial-checkpoint-only"),
        pytest.param(_MISSING, "d" * 64, id="partial-sidecar-only"),
        pytest.param(None, "d" * 64, id="null-checkpoint"),
        pytest.param("c" * 64, None, id="null-sidecar"),
        pytest.param(
            "not-a-digest", "d" * 64, id="malformed-checkpoint"),
        pytest.param(
            "c" * 64, "not-a-digest", id="malformed-sidecar"),
        pytest.param("e" * 64, "d" * 64, id="mismatched-checkpoint"),
        pytest.param("c" * 64, "f" * 64, id="mismatched-sidecar"),
    ],
)
def test_chain_v35_rejects_invalid_warm_start_run_config_lineage(
    run_config_checkpoint_sha256,
    run_config_sidecar_sha256,
    surface,
):
    case = _scaled_warm_start_case(
        run_config_checkpoint_sha256=run_config_checkpoint_sha256,
        run_config_sidecar_sha256=run_config_sidecar_sha256,
    )

    with pytest.raises(ValueError, match="initialization"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v35_rejects_fully_rehashed_warm_start_contradiction(surface):
    case = _scaled_warm_start_case(
        run_config_checkpoint_sha256="e" * 64,
        run_config_sidecar_sha256="f" * 64,
    )
    _payload, run_config, *_ = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    assert observation["producer_run_config_sha256"] == canonical_json_sha256(
        observation_free_run_config)
    assert observation["observation_sha256"] == canonical_json_sha256({
        key: value
        for key, value in observation.items()
        if key != "observation_sha256"
    })
    assert run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] == observation[
        "observation_sha256"]

    with pytest.raises(ValueError, match="initialization"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    (
        "run_config_checkpoint_sha256",
        "run_config_sidecar_sha256",
    ),
    [
        pytest.param("c" * 64, _MISSING, id="checkpoint-only"),
        pytest.param(_MISSING, "d" * 64, id="sidecar-only"),
        pytest.param("c" * 64, "d" * 64, id="both"),
        pytest.param(None, _MISSING, id="null-checkpoint-only"),
        pytest.param(_MISSING, None, id="null-sidecar-only"),
        pytest.param(None, None, id="both-null"),
    ],
)
def test_chain_v35_rejects_scaled_scratch_lineage_injection(
    run_config_checkpoint_sha256,
    run_config_sidecar_sha256,
    surface,
):
    case = _scaled_sidecar_case()
    _rewrite_scaled_initialization_lineage(
        case,
        mode="scratch",
        observation_checkpoint_sha256=None,
        observation_sidecar_sha256=None,
        run_config_checkpoint_sha256=run_config_checkpoint_sha256,
        run_config_sidecar_sha256=run_config_sidecar_sha256,
    )

    with pytest.raises(ValueError, match="initialization"):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"mode": "warm_start"}, _milestone_synthetic_run_config_mode_match()),
    ({"mode": ""}, _milestone_synthetic_run_config_mode_match()),
    ({"batch_size": 8}, "run_config batch_size.*execution batch_size"),
    ({"batch_size": True}, "run_config batch_size.*integer"),
    ({"alpha_diff": 0.5}, "run_config alpha_diff.*loss alpha_diff"),
    ({"alpha_diff": True}, "run_config alpha_diff.*finite number"),
    ({"allow_truncation": True}, "run_config allow_truncation.*execution"),
    ({"allow_truncation": 1}, "run_config allow_truncation.*bool"),
    ({"deterministic_algorithms": True}, "run_config deterministic_algorithms.*requested"),
    ({"deterministic_algorithms": 1}, "run_config deterministic_algorithms.*bool"),
    ({"device": "mps"}, "run_config device.*runtime device"),
    ({"device": ""}, "run_config device.*nonempty text"),
])
def test_chain_v17_rejects_synthetic_run_config_contradiction(
    updates, match, surface,
):
    if set(updates) == {"mode"}:
        case = _synthetic_sidecar_case()
        _rewrite_milestone_synthetic_run_config_mode(case, updates["mode"])
    else:
        case = _synthetic_sidecar_case(run_config_overrides=updates)

    with pytest.raises(ValueError, match=match):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"lr": 1e-3}, "run_config lr.*optimizer learning rate"),
    ({"lr": True}, "run_config lr.*finite number"),
    ({"bf16": True}, "run_config bf16.*precision request"),
    ({"bf16": 1}, "run_config bf16.*bool"),
    ({"pre_shuffle_rows": True}, "run_config pre_shuffle_rows.*execution"),
    ({"pre_shuffle_rows": 1}, "run_config pre_shuffle_rows.*bool"),
    ({"alpha_diff": 0.5}, "run_config alpha_diff.*loss alpha_diff"),
    ({"alpha_diff": True}, "run_config alpha_diff.*finite number"),
    ({"deterministic_algorithms": True}, "run_config deterministic_algorithms.*requested"),
    ({"deterministic_algorithms": 1}, "run_config deterministic_algorithms.*bool"),
    ({"device": "mps"}, "run_config device.*runtime device"),
    ({"device": ""}, "run_config device.*nonempty text"),
    ({"active_prefix_training": True}, "run_config active_prefix_training.*enabled"),
    ({"active_prefix_training": 1}, "run_config active_prefix_training.*bool"),
    ({"active_prefix_mode": "fabricated"}, "run_config active_prefix_mode.*settings mode"),
    ({"active_prefix_mode": ""}, "run_config active_prefix_mode.*nonempty text"),
    ({"active_prefix_quantum": 128}, "run_config active_prefix_quantum.*settings quantum"),
    ({"active_prefix_quantum": True}, "run_config active_prefix_quantum.*integer"),
])
def test_chain_v17_rejects_scaled_run_config_contradiction(
    updates, match, surface,
):
    case = _scaled_sidecar_case(run_config_overrides=updates)

    with pytest.raises(ValueError, match=match):
        _validate_milestone_fixture_surface(surface, *case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "factory",
    [
        lambda: _synthetic_sidecar_case(
            runtime_device="cuda",
            run_config_overrides={"device": "cuda:0"},
        ),
        lambda: _scaled_sidecar_case(
            runtime_device="cuda",
            run_config_overrides={"device": "cuda:0"},
        ),
    ],
    ids=["synthetic", "scaled"],
)
def test_chain_v17_accepts_equivalent_cuda_aliases(factory, surface):
    evidence = _validate_milestone_fixture_surface(surface, *factory())

    assert evidence["device_run_config_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("stage", "field_count", "refinement_enabled", "refinement_bound"),
    [
        ("grpo", 13, False, False),
        ("english_continuation", 17, False, False),
        ("evolved_continuation", 24, False, True),
        ("evolved_continuation", 29, True, True),
    ],
)
def test_chain_v26_binds_continuation_run_config_semantics(
    stage, field_count, refinement_enabled, refinement_bound, surface,
):
    case = _continuation_sidecar_case(
        stage, refinement_enabled=refinement_enabled)

    evidence = _validate_continuation_fixture_surface(stage, surface, case)

    assert evidence["continuation_run_config_semantics_bound"] is True
    assert evidence["continuation_run_config_bound_field_count"] == field_count
    assert evidence["stage_local_run_config_bound"] is True
    assert evidence["execution_run_config_bound"] is True
    assert evidence["device_run_config_bound"] is True
    assert evidence["refinement_run_config_bound"] is refinement_bound
    if stage == "evolved_continuation":
        assert evidence["refinement_run_config_enabled"] is refinement_enabled
        assert evidence["refinement_run_config_field_presence_bound"] is True
        assert evidence["refinement_run_config_field_count"] == 5


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("reasoning_format", ["think-v1", "thought-legacy"])
def test_chain_v26_binds_repository_owned_grpo_schedule(
    surface, reasoning_format,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = run_config["grpo_stage_observation"]
    observation["reasoning_format"] = reasoning_format
    run_config["reasoning_format"] = reasoning_format
    for update in observation["updates"]:
        update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
            update["topic"],
            update["teacher_signature"],
            reasoning_format,
        ).encode("utf-8")).hexdigest()
    _rehash_grpo_case(case, observation)
    python_state = random.getstate()

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert random.getstate() == python_state
    assert evidence["continuation_run_config_bound_field_count"] == 13
    assert evidence["schedule_algorithm"] == "sha256-fisher-yates-v1"
    assert evidence["schedule_algorithm_bound"] is True
    assert evidence["schedule_swap_count"] == 0
    assert evidence["schedule_swap_limit"] == 65_536
    assert evidence["schedule_retry_attempt_limit"] == 8
    assert evidence["schedule_work_bound"] is True
    assert evidence["schedule_python_rng_dependency"] is False
    assert evidence["update_semantics_contract"] == (
        "teacher-correctness-update-v10")
    assert evidence["teacher_correctness_update_semantics_bound"] is True
    assert evidence["teacher_correctness_reward_count"] == 2
    assert evidence["teacher_correctness_density_reward_count"] == 0
    assert evidence["teacher_correctness_tier_reward_count"] == 2
    assert evidence["teacher_correctness_blend_weight_bound"] is True
    assert evidence["grpo_metric_keys_bound"] is True
    assert evidence["single_step_on_policy_metrics_bound"] is True
    assert evidence["grpo_reward_metrics_replayed"] is True
    assert evidence["grpo_reward_metric_replay_device"] == "cpu"
    assert evidence["cross_version_reward_metric_replay_attested"] is False
    assert evidence["reward_outcome_truth_attested"] is False
    assert evidence["cross_version_schedule_execution_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("mutation", [
    "blend_weight",
    "reward_above_envelope",
    "reward_zero",
    "reward_noncanonical_density",
    "metric_missing",
    "metric_extra",
    "clip_fraction",
    "approx_kl",
    "advantage_std",
    "reward_mean",
])
def test_chain_v26_rejects_producer_impossible_grpo_update_semantics(
    surface, mutation,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if mutation == "blend_weight":
        update["blend_weight"] = -7.0
    elif mutation == "reward_above_envelope":
        update["rewards"] = [99.0, 2.0]
    elif mutation == "reward_zero":
        update["rewards"] = [0.0, 2.0]
    elif mutation == "reward_noncanonical_density":
        update["rewards"] = [-0.25, 2.0]
    elif mutation == "metric_missing":
        update["metrics"].pop("approx_kl")
    elif mutation == "metric_extra":
        update["metrics"]["forged_metric"] = 0.0
    elif mutation == "clip_fraction":
        update["metrics"]["clip_fraction"] = 0.5
    elif mutation == "approx_kl":
        update["metrics"]["approx_kl"] = -0.25
    elif mutation == "advantage_std":
        update["metrics"]["advantage_std"] = -1.0
    elif mutation == "reward_mean":
        update["metrics"]["reward_mean"] = 99.0
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="GRPO update"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("metric", "forged"), [
    ("advantage_mean", 7.0),
    ("advantage_std", 7.0),
    ("reward_mean", -0.75),
])
def test_chain_v26_rejects_grpo_reward_metric_replay_mismatch(
    surface, metric, forged,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["metrics"][metric] = forged
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="reward metric replay"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v27_accepts_replayable_grpo_candidate_material(surface):
    case = _grpo_v30_sidecar_case()

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert evidence["raw_candidates_recorded"] is True
    assert evidence["candidate_material_replayed"] is True
    assert evidence["candidate_row_count"] == 2
    assert evidence["reward_outcome_truth_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("field", [
    "candidate_count",
    "candidate_sha256",
    "candidate_batch_sha256",
    "candidate_content",
    "candidate_order",
])
def test_chain_v27_rejects_unreplayed_grpo_candidate_projection(
    surface, field,
):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if field == "candidate_count":
        update[field] = 3
    elif field == "candidate_sha256":
        update[field][0] = "a" * 64
        update["candidate_batch_sha256"] = canonical_json_sha256(update[field])
    elif field == "candidate_batch_sha256":
        update[field] = "b" * 64
    elif field == "candidate_content":
        update["candidate_rows"][0]["code"] += "/* forged */"
    else:
        update["candidate_rows"].reverse()
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="candidate.*replay"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v27_requires_raw_grpo_candidate_attestation(surface):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["raw_candidates_recorded"] = False
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="raw_candidates_recorded"):
        _validate_continuation_fixture_surface("grpo", surface, case)


def test_chain_v35_schema_constants_advance():
    assert chain.CHAIN_SCHEMA == "sequential-checkpoint-chain-v35"
    assert GRPO_STAGE_OBSERVATION_SCHEMA == "grpo-stage-observation-v15"
    assert GRPO_CANONICAL_TEACHER_PROFILES == frozenset({
        "auto", "compact", "standard",
    })


@pytest.mark.parametrize("profile", ["auto", "compact", "standard"])
def test_grpo_accepts_canonical_teacher_profiles(profile):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["teacher"]["teacher_profile"] = profile
    _rehash_grpo_case(case, observation)

    evidence = _validate_continuation_fixture_surface(
        "grpo", "observation", case
    )

    assert evidence["schema"] == GRPO_STAGE_OBSERVATION_SCHEMA


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("profile", _UNSUPPORTED_GRPO_TEACHER_PROFILES)
def test_grpo_rejects_fully_rehashed_unsupported_teacher_profile(
    profile,
    surface,
):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["teacher"]["teacher_profile"] = profile
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="teacher profile.*supported"):
        _validate_continuation_fixture_surface("grpo", surface, case)


def test_chain_v35_rejects_fully_rehashed_unsupported_teacher_profile(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    grpo = paths["grpo"]
    _rewrite_observation(
        grpo,
        "grpo",
        lambda observation: observation["teacher"].__setitem__(
            "teacher_profile", _UNSUPPORTED_GRPO_TEACHER_PROFILES[0]
        ),
    )

    with pytest.raises(ValueError, match="teacher profile.*supported"):
        _validate_chain(
            {"milestone1": paths["milestone1"], "grpo": grpo},
            tokenizer_path,
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v30_accepts_replayable_grpo_rollout_material(surface):
    case = _grpo_v30_sidecar_case()

    evidence = _validate_continuation_fixture_surface(
        "grpo",
        surface,
        case,
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
    )

    assert evidence["raw_candidate_token_ids_recorded"] is True
    assert evidence["candidate_token_material_replayed"] is True
    assert evidence["candidate_token_count"] == 5
    assert evidence["candidate_eos_terminated_count"] == 1
    assert evidence["tokenizer_decode_replayed"] is True
    assert evidence["raw_prompt_token_ids_recorded"] is True
    assert evidence["prompt_token_material_replayed"] is True
    assert evidence["prompt_token_count"] == 2
    assert evidence["rollout_input_geometry_replayed"] is True
    assert evidence["rollout_input_row_count"] == 2
    assert evidence["action_mask_true_count"] == 5
    assert evidence["tokenizer_encode_replayed"] is True
    assert evidence["candidate_eos_generation_attested"] is False
    assert evidence["reward_outcome_truth_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v30_pad_preserving_token_change_is_distinct_material(surface):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    original_observation_sha256 = observation["observation_sha256"]
    update = observation["updates"][0]
    update["candidate_token_ids"][0] = [0, 10, 2]
    _refresh_grpo_token_digests(update)
    _refresh_grpo_rollout_material(update)
    _rehash_grpo_case(case, observation)

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert evidence["candidate_token_material_replayed"] is True
    assert evidence["candidate_token_count"] == 6
    assert observation["observation_sha256"] != original_observation_sha256


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("mutation", "match"), [
    ("token_rows_container", "candidate_token_ids must be a list"),
    ("token_row_container", "candidate token row 0 must be a list"),
    ("token_row_count", "token row count"),
    ("short_no_eos", "without EOS must contain exactly"),
    ("too_long", "must contain 1 to 3 IDs"),
    ("bool_id", "non-boolean integer"),
    ("negative_id", "outside tokenizer vocabulary"),
    ("large_id", "outside tokenizer vocabulary"),
    ("interior_eos", "EOS must occur at most once and only last"),
    ("repeated_eos", "EOS must occur at most once and only last"),
    ("termination_type", "EOS termination 0 must be bool"),
    ("termination_mismatch", "EOS termination replay mismatch"),
    ("decode_divergence", "decode does not match candidate completion"),
    ("row_order", "decode does not match candidate completion"),
    ("pad_content_without_digest", "token digest replay mismatch"),
    ("token_digest", "token digest replay mismatch"),
    ("token_batch_digest", "token batch replay mismatch"),
])
def test_chain_v30_rejects_hostile_grpo_token_material(
    surface,
    mutation,
    match,
):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if mutation == "token_rows_container":
        update["candidate_token_ids"] = tuple(update["candidate_token_ids"])
    elif mutation == "token_row_container":
        update["candidate_token_ids"][0] = (10, 2)
    elif mutation == "token_row_count":
        update["candidate_token_ids"].pop()
    elif mutation == "short_no_eos":
        update["candidate_token_ids"][1] = [11, 12]
    elif mutation == "too_long":
        update["candidate_token_ids"][1] = [11, 12, 13, 14]
    elif mutation == "bool_id":
        update["candidate_token_ids"][0][0] = True
    elif mutation == "negative_id":
        update["candidate_token_ids"][0][0] = -1
    elif mutation == "large_id":
        update["candidate_token_ids"][0][0] = 32
    elif mutation == "interior_eos":
        update["candidate_token_ids"][0] = [2, 10]
    elif mutation == "repeated_eos":
        update["candidate_token_ids"][0] = [10, 2, 2]
    elif mutation == "termination_type":
        update["candidate_eos_terminated"][0] = 1
    elif mutation == "termination_mismatch":
        update["candidate_eos_terminated"][0] = False
    elif mutation == "decode_divergence":
        update["candidate_token_ids"][0] = [14, 2]
    elif mutation == "row_order":
        update["candidate_token_ids"].reverse()
        update["candidate_eos_terminated"].reverse()
    elif mutation == "pad_content_without_digest":
        update["candidate_token_ids"][0] = [0, 10, 2]
    elif mutation == "token_digest":
        update["candidate_token_sha256"][0] = "a" * 64
    elif mutation == "token_batch_digest":
        update["candidate_token_batch_sha256"] = "b" * 64
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v30_rejects_historical_grpo_v11_observation(surface):
    case = _grpo_v29_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation (?:schema or stage|keys) mismatch",
    ):
        _validate_continuation_fixture_surface(
            "grpo",
            surface,
            case,
            tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v30_inherits_replayable_grpo_completion_material(surface):
    case = _grpo_v30_sidecar_case()

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert evidence["raw_candidate_completion_bytes_recorded"] is True
    assert evidence["candidate_completion_material_replayed"] is True
    assert evidence["candidate_rows_derived_from_completions"] is True
    assert evidence["candidate_completion_count"] == 2
    assert evidence["candidate_reasoning_closed_count"] == 1
    assert evidence["candidate_token_ids_recorded"] is True
    assert evidence["tokenizer_decode_attested"] is True
    assert evidence["reward_outcome_truth_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("field", [
    "candidate_completion_sha256",
    "candidate_completion_batch_sha256",
    "candidate_completion_content",
    "candidate_completion_order",
    "candidate_content",
    "candidate_testbench",
    "candidate_reasoning_closed",
])
def test_chain_v28_rejects_unreplayed_grpo_completion_projection(
    surface, field,
):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if field == "candidate_completion_sha256":
        update[field][0] = "a" * 64
    elif field == "candidate_completion_batch_sha256":
        update[field] = "b" * 64
    elif field == "candidate_completion_content":
        update["candidate_completions"][0] = (
            "reasoning</thought> int fixture(void) { return 99; }")
        update["candidate_completion_sha256"][0] = hashlib.sha256(
            update["candidate_completions"][0].encode("utf-8")).hexdigest()
        update["candidate_completion_batch_sha256"] = canonical_json_sha256(
            update["candidate_completion_sha256"])
    elif field == "candidate_completion_order":
        update["candidate_completions"].reverse()
        update["candidate_completion_sha256"].reverse()
        update["candidate_reasoning_closed"].reverse()
        update["candidate_completion_batch_sha256"] = canonical_json_sha256(
            update["candidate_completion_sha256"])
    elif field == "candidate_content":
        update["candidate_rows"][0]["code"] = (
            "int fixture(void) { return 99; }")
        material = grpo_candidate_material = {
            "candidate_rows": update["candidate_rows"],
            "candidate_count": len(update["candidate_rows"]),
            "candidate_sha256": [
                canonical_json_sha256(row)
                for row in update["candidate_rows"]
            ],
        }
        grpo_candidate_material["candidate_batch_sha256"] = (
            canonical_json_sha256(material["candidate_sha256"]))
        update.update(grpo_candidate_material)
    elif field == "candidate_testbench":
        update["candidate_rows"][0]["testbench"] = (
            "int main(void) { return 0; }")
        update["candidate_sha256"] = [
            canonical_json_sha256(row) for row in update["candidate_rows"]
        ]
        update["candidate_batch_sha256"] = canonical_json_sha256(
            update["candidate_sha256"])
    else:
        update["candidate_reasoning_closed"][0] = False
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="completion|reasoning closure"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v28_requires_raw_grpo_completion_attestation(surface):
    case = _grpo_v30_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["raw_candidate_completions_recorded"] = False
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="raw_candidate_completions_recorded"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v28_rejects_historical_grpo_v9_observation(surface):
    case = _grpo_v27_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation (?:schema or stage|keys) mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v27_rejects_historical_grpo_v8_observation(surface):
    case = _grpo_historical_v26_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation (?:schema or stage|keys) mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("row_count", [1, 2])
def test_chain_v26_accepts_replayable_grpo_teacher_test_material(
    surface, row_count,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    rows, _teacher_digest, _grading_digest = (
        _fixture_grpo_teacher_test_material(update["teacher_signature"]))
    material = normalize_grpo_teacher_oracle_material(
        teacher_signature=update["teacher_signature"],
        teacher_oracle_tests=rows[:row_count],
        label="fixture",
    )
    update.update({
        key: material[key]
        for key in (
            "teacher_oracle_tests",
            "teacher_oracle_sha256",
            "grading_tests_sha256",
            "oracle_test_count",
        )
    })
    _rehash_grpo_case(case, observation)

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert evidence["raw_teacher_tests_recorded"] is True
    assert evidence["teacher_oracle_material_replayed"] is True
    assert evidence["grading_test_material_replayed"] is True
    assert evidence["teacher_oracle_test_row_count"] == row_count
    assert evidence["grading_test_row_count"] == 1
    assert evidence["reward_outcome_truth_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("field", "forged"), [
    ("teacher_oracle_sha256", "a" * 64),
    ("grading_tests_sha256", "b" * 64),
    ("oracle_test_count", 999),
])
def test_chain_v26_rejects_unreplayed_grpo_teacher_test_projection(
    surface, field, forged,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0][field] = forged
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="teacher-oracle|grading-test"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("mutation", [
    "content",
    "order",
    "missing_key",
    "extra_key",
    "non_mapping",
    "non_bool_label",
    "empty_testbench",
    "whitespace_testbench",
    "oversized_testbench",
    "zero_rows",
    "three_rows",
    "all_false",
])
def test_chain_v26_rejects_hostile_grpo_teacher_test_material(
    surface, mutation,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    rows = [
        dict(row)
        for row in observation["updates"][0]["teacher_oracle_tests"]
    ]
    if mutation == "content":
        rows[0]["testbench"] += "/* forged */"
    elif mutation == "order":
        rows.reverse()
    elif mutation == "missing_key":
        rows[0].pop("discriminating")
    elif mutation == "extra_key":
        rows[0]["extra"] = True
    elif mutation == "non_mapping":
        rows[0] = "not-a-row"
    elif mutation == "non_bool_label":
        rows[0]["discriminating"] = "true"
    elif mutation == "empty_testbench":
        rows[0]["testbench"] = ""
    elif mutation == "whitespace_testbench":
        rows[0]["testbench"] = " \n\t"
    elif mutation == "oversized_testbench":
        rows[0]["testbench"] = "x" * 65_537
    elif mutation == "zero_rows":
        rows = []
    elif mutation == "three_rows":
        rows.append(dict(rows[0]))
    elif mutation == "all_false":
        for row in rows:
            row["discriminating"] = False
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)
    observation["updates"][0]["teacher_oracle_tests"] = rows
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match="teacher-oracle|grading-test|discriminating|testbench|UTF-8",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


def test_chain_v26_rejects_non_utf8_teacher_test_before_serialization():
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["teacher_oracle_tests"][0][
        "testbench"] = "\ud800"

    with pytest.raises(ValueError, match="finite canonical JSON"):
        _rehash_grpo_case(case, observation)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_requires_raw_grpo_teacher_test_attestation(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["raw_teacher_tests_recorded"] = False
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="raw_teacher_tests_recorded"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("rewards", [
    [1.0, 2.0],
    *[
        [-1.0 + math.exp(-error_count / 5.0), 3.0]
        for error_count in (1, 2, 5, 50, 180, 181, 4096)
    ],
    [-1.0, 1.0],
])
def test_chain_v26_accepts_canonical_grpo_update_semantics(
    surface, rewards,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["rewards"] = rewards
    observation["updates"][0]["metrics"] = (
        canonical_grpo_teacher_correctness_metrics(rewards))
    update = observation["updates"][0]
    update["policy_loss"] = canonical_grpo_single_step_policy_loss(
        rewards,
        prompt_token_count=update["prompt_token_count"],
        candidate_token_ids=update["candidate_token_ids"],
        rollout_width=update["rollout_width"],
    )
    _rehash_grpo_case(case, observation)

    evidence = _validate_continuation_fixture_surface(
        "grpo",
        surface,
        case,
        reward_replayer=_FixtureGrpoRewardReplayer(rewards),
    )

    assert evidence["update_count"] == 1


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_missing_schedule_algorithm(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["execution"].pop("schedule_algorithm")
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="GRPO execution keys mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_unknown_schedule_algorithm(surface):
    case = _grpo_v26_sidecar_case(
        run_config_schedule_algorithm="python-random-v1",
        observation_schedule_algorithm="python-random-v1",
    )

    with pytest.raises(ValueError, match="GRPO schedule algorithm mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_schedule_algorithm_run_config_contradiction(surface):
    case = _grpo_v26_sidecar_case(
        run_config_schedule_algorithm="python-random-v1",
    )

    with pytest.raises(
        ValueError,
        match="GRPO run_config schedule_algorithm does not match observation",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_obsolete_python_random_seed(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["execution"]["python_random_seed"] = observation[
        "execution"]["seed"]
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="GRPO execution keys mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_schedule_seed_above_unsigned_64_bit(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["execution"]["seed"] = 2**64
    observation["execution"]["torch_seed"] = 2**64
    run_config["seed"] = 2**64
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(ValueError, match="GRPO seed must be <="):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_schedule_swap_work_above_bound(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topics = ["fixture topic"] + [
        f"topic-{index}" for index in range(4095)]
    observation["prompt_pool"] = {
        "count": len(topics),
        "sha256": canonical_json_sha256(topics),
        "topics": topics,
    }
    observation["execution"].update({
        "epochs": 17,
        "topics_per_epoch": 1,
    })
    run_config.update({
        "epochs": 17,
        "topics_per_epoch": 1,
    })
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(
        ValueError,
        match="GRPO schedule exceeds 65536 Fisher-Yates swaps",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_historical_grpo_v7_observation(surface):
    case = _grpo_v25_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation schema or stage mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_historical_grpo_v5_observation(surface):
    case = _grpo_v23_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation schema or stage mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_historical_grpo_v6_observation(surface):
    case = _grpo_v24_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation schema or stage mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_historical_grpo_v4_observation(surface):
    case = _grpo_v22_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation schema or stage mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("reasoning_format", ["think-v1", "thought-legacy"])
def test_chain_v26_binds_grpo_prompt_projection(
    surface, reasoning_format,
):
    case = _grpo_v26_sidecar_case(
        run_config_reasoning_format=reasoning_format,
        observation_reasoning_format=reasoning_format,
    )
    python_state = random.getstate()

    evidence = _validate_continuation_fixture_surface(
        "grpo", surface, case)

    assert random.getstate() == python_state
    assert evidence["continuation_run_config_bound_field_count"] == 13
    assert evidence["reasoning_format_run_config_bound"] is True
    assert evidence["prompt_pool_material_bound"] is True
    assert evidence["prompt_pool_topic_count"] == 1
    assert evidence["topic_schedule_replayed"] is True
    assert evidence["successful_topic_order_bound"] is True
    assert evidence["prompt_bytes_independently_reconstructed"] is True
    assert evidence["reconstructed_prompt_count"] == 1
    assert evidence["complete_schedule_projection_bound"] is True
    assert evidence["schedule_slot_count"] == 1
    assert evidence["updated_schedule_slot_count"] == 1
    assert evidence["skipped_schedule_slot_count"] == 0
    assert evidence["successful_updates_exactly_bound_to_schedule"] is True
    assert evidence["skipped_topic_observations_recorded"] is True
    assert evidence["skip_reason_truth_attested"] is False
    assert evidence["raw_prompt_bytes_recorded"] is False
    assert evidence["schedule_algorithm"] == GRPO_SCHEDULE_ALGORITHM
    assert evidence["schedule_algorithm_bound"] is True
    assert evidence["schedule_python_rng_dependency"] is False
    assert evidence["cross_version_schedule_execution_attested"] is False
    assert evidence["cross_version_rng_parity_attested"] is False
    assert evidence["complete_schedule_attested"] is False
    if surface == "observation":
        assert evidence["reasoning_format_bound"] is True


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_grpo_reasoning_format_contradiction(surface):
    case = _grpo_v26_sidecar_case(
        run_config_reasoning_format="think-v1",
        observation_reasoning_format="thought-legacy",
    )

    with pytest.raises(
        ValueError,
        match="GRPO run_config reasoning_format does not match observation",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_missing_grpo_reasoning_format(surface):
    case = _grpo_v26_sidecar_case(
        include_observation_reasoning_format=False)

    with pytest.raises(ValueError, match="reasoning_format"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_unsupported_grpo_reasoning_format(surface):
    case = _grpo_v26_sidecar_case(
        run_config_reasoning_format="fabricated",
        observation_reasoning_format="fabricated",
    )

    with pytest.raises(ValueError, match="unsupported reasoning_format"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_historical_grpo_v21_observation(surface):
    case = _grpo_v21_sidecar_case()

    with pytest.raises(
        ValueError,
        match="GRPO stage observation (?:schema or stage|keys) mismatch",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_unreconstructable_prompt_digest(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["prompt_sha256"] = "f" * 64
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match=(
            "GRPO update 0 prompt_sha256 does not match reconstructed prompt"
        ),
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_successful_topic_outside_prompt_pool(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    update["topic"] = "forged topic outside the exact prompt pool"
    update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
        update["topic"],
        update["teacher_signature"],
        observation["reasoning_format"],
    ).encode("utf-8")).hexdigest()
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match="GRPO update 0 topic is absent from prompt pool",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_prompt_pool_digest_contradiction(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["prompt_pool"]["sha256"] = "f" * 64
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="GRPO prompt-pool digest mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_duplicate_prompt_pool_topic(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topics = ["fixture topic", "fixture topic"]
    observation["prompt_pool"].update({
        "count": len(topics),
        "sha256": canonical_json_sha256(topics),
        "topics": topics,
    })
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match="GRPO prompt pool topics must be unique",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("topics", "match"),
    [
        (None, "GRPO prompt pool topics must be a list"),
        ([], "GRPO prompt pool topics must be nonempty"),
        ([1], "GRPO prompt pool topic 0 must be nonempty text"),
        (
            ["x" * 4097],
            "GRPO prompt pool topic 0 exceeds 4096 UTF-8 bytes",
        ),
        (
            ["\u00e9" * 2049],
            "GRPO prompt pool topic 0 exceeds 4096 UTF-8 bytes",
        ),
        (
            [f"topic-{index}" for index in range(4097)],
            "GRPO prompt pool contains more than 4096 topics",
        ),
    ],
    ids=[
        "not-list",
        "empty",
        "non-text",
        "ascii-oversized",
        "utf8-oversized",
        "too-many",
    ],
)
def test_chain_v26_rejects_invalid_prompt_pool_material(
    surface, topics, match,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["prompt_pool"]["topics"] = topics
    observation["prompt_pool"]["count"] = (
        len(topics) if isinstance(topics, list) else 1)
    observation["prompt_pool"]["sha256"] = canonical_json_sha256(topics)
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_prompt_pool_count_contradiction(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["prompt_pool"]["count"] = 2
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="GRPO prompt-pool count mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_raw_prompt_attestation(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["raw_prompts_recorded"] = True
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match="GRPO raw_prompts_recorded must be false",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        (
            "skipped_topic_observations_recorded",
            False,
            "GRPO skipped_topic_observations_recorded must be true",
        ),
        (
            "complete_schedule_attested",
            True,
            "GRPO complete_schedule_attested must be false",
        ),
        (
            "skip_reason_truth_attested",
            True,
            "GRPO skip_reason_truth_attested must be false",
        ),
    ],
)
def test_chain_v26_rejects_schedule_authority_posture(
    surface, field, value, match,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation[field] = value
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("signature", "remove", "match"),
    [
        (None, True, "GRPO update 0 keys mismatch.*teacher_signature"),
        (1, False, "GRPO update 0 teacher_signature must be nonempty text"),
        ("", False, "GRPO update 0 teacher_signature must be nonempty text"),
        (
            "x" * 4097,
            False,
            "GRPO update 0 teacher_signature exceeds 4096 UTF-8 bytes",
        ),
    ],
    ids=["missing", "non-text", "empty", "oversized"],
)
def test_chain_v26_rejects_invalid_teacher_signature(
    surface, signature, remove, match,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if remove:
        update.pop("teacher_signature")
    else:
        update["teacher_signature"] = signature
    _rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


def _repeated_topic_grpo_case():
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topic = "topic repeat"
    seed = 37
    epochs = 2
    observation["prompt_pool"].update({
        "count": 1,
        "sha256": canonical_json_sha256([topic]),
        "topics": [topic],
    })
    observation["execution"].update({
        "seed": seed,
        "torch_seed": seed,
        "epochs": epochs,
        "topics_per_epoch": 1,
    })
    run_config["seed"] = seed
    run_config["epochs"] = epochs
    run_config["topics_per_epoch"] = 1
    template = observation["updates"][0]
    updates = []
    for epoch in range(epochs):
        update = deepcopy(template)
        update["index"] = epoch
        update["epoch"] = epoch
        update["topic"] = topic
        _refresh_grpo_teacher_test_material(update)
        update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
            topic,
            update["teacher_signature"],
            observation["reasoning_format"],
        ).encode("utf-8")).hexdigest()
        updates.append(update)
    observation["update_count"] = len(updates)
    observation["updates"] = updates
    return _rehash_grpo_case(case, observation)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_replays_repeated_in_place_topic_schedule(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topics = ["topic alpha", "topic beta", "topic gamma", "topic delta"]
    seed = 37
    epochs = 3
    topics_per_epoch = 3
    observation["prompt_pool"].update({
        "count": len(topics),
        "sha256": canonical_json_sha256(topics),
        "topics": topics,
    })
    observation["execution"].update({
        "seed": seed,
        "torch_seed": seed,
        "epochs": epochs,
        "topics_per_epoch": topics_per_epoch,
    })
    run_config["seed"] = seed
    run_config["epochs"] = epochs
    run_config["topics_per_epoch"] = topics_per_epoch
    template = observation["updates"][0]
    updates = []
    updated_topics = {"topic alpha", "topic gamma"}
    replayed = replay_grpo_topic_schedule(
        topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=GRPO_SCHEDULE_ALGORITHM,
    )
    for epoch, scheduled in enumerate(replayed):
        # Cached teacher-oracle outcomes and material stay stable for every
        # repeated topic: alpha/gamma update; beta/delta always skip.
        for topic in scheduled:
            if topic not in updated_topics:
                continue
            index = len(updates)
            update = deepcopy(template)
            update["index"] = index
            update["epoch"] = epoch
            update["topic"] = topic
            _refresh_grpo_teacher_test_material(update)
            update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
                topic,
                update["teacher_signature"],
                observation["reasoning_format"],
            ).encode("utf-8")).hexdigest()
            updates.append(update)
    observation["update_count"] = len(updates)
    observation["updates"] = updates
    _rehash_grpo_case(case, observation)
    python_state = random.getstate()

    evidence = _validate_continuation_fixture_surface("grpo", surface, case)

    assert random.getstate() == python_state
    assert evidence["topic_schedule_replayed"] is True
    assert evidence["successful_topic_order_bound"] is True
    assert evidence["complete_schedule_projection_bound"] is True
    assert evidence["schedule_slot_count"] == epochs * topics_per_epoch
    assert evidence["updated_schedule_slot_count"] == len(updates)
    assert evidence["skipped_schedule_slot_count"] == (
        epochs * topics_per_epoch - len(updates))
    assert evidence["successful_updates_exactly_bound_to_schedule"] is True
    assert evidence["skipped_topic_observations_recorded"] is True
    assert evidence["skip_reason_truth_attested"] is False
    assert evidence["complete_schedule_attested"] is False
    assert evidence["reconstructed_prompt_count"] == len(updates)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("mutation", ["signature", "testbench"])
def test_chain_v34_rejects_repeated_topic_teacher_oracle_drift(
    surface, mutation,
):
    case = _repeated_topic_grpo_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    repeated = observation["updates"][1]
    if mutation == "signature":
        old_signature = repeated["teacher_signature"]
        new_signature = "int changed(void);"
        for row in repeated["teacher_oracle_tests"]:
            row["testbench"] = row["testbench"].replace(
                old_signature, new_signature).replace(
                    "fixture()", "changed()")
        repeated["teacher_signature"] = new_signature
        repeated["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
            repeated["topic"],
            repeated["teacher_signature"],
            observation["reasoning_format"],
        ).encode("utf-8")).hexdigest()
    else:
        repeated["teacher_oracle_tests"][0]["testbench"] += "/* drift */"
    _refresh_grpo_teacher_test_material(repeated)
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match="GRPO cached topic teacher oracle changed across schedule slots",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("index", 1, "GRPO schedule slot indices must be contiguous"),
        ("epoch", 1, "GRPO schedule slot 0 epoch mismatch"),
        ("position", 1, "GRPO schedule slot 0 position mismatch"),
        ("topic", "forged topic", "GRPO schedule slot 0 topic mismatch"),
        ("outcome", "fabricated", "GRPO schedule slot 0 outcome mismatch"),
        (
            "update_index",
            None,
            "GRPO updated schedule slot 0 requires update_index",
        ),
    ],
)
def test_chain_v26_rejects_schedule_slot_field_mutation(
    surface, field, value, match,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schedule_slots"][0][field] = value
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("remove", [True, False], ids=["missing", "extra"])
def test_chain_v26_rejects_incomplete_schedule_slot_coverage(surface, remove):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    if remove:
        observation["schedule_slots"].clear()
    else:
        extra = deepcopy(observation["schedule_slots"][0])
        extra["index"] = 1
        extra["position"] = 1
        observation["schedule_slots"].append(extra)
    observation["schedule_slot_count"] = len(observation["schedule_slots"])
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(
        ValueError,
        match="GRPO schedule slots do not cover the exact replayed schedule",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("value", "match"),
    [
        (True, "GRPO schedule_slot_count must be an integer"),
        (0, "GRPO schedule_slot_count mismatch"),
        (2, "GRPO schedule_slot_count mismatch"),
    ],
)
def test_chain_v26_rejects_invalid_schedule_slot_count(surface, value, match):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schedule_slot_count"] = value
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("update_index", [1, True], ids=["dangling", "boolean"])
def test_chain_v26_rejects_invalid_updated_slot_reference(
    surface, update_index,
):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schedule_slots"][0]["update_index"] = update_index
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(
        ValueError,
        match="GRPO updated schedule slots must reference updates contiguously",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_skipped_slot_with_update_reference(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    slot = observation["schedule_slots"][0]
    slot["outcome"] = "skipped_no_teacher_oracle"
    slot["update_index"] = 0
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(
        ValueError,
        match="GRPO skipped schedule slot 0 must have null update_index",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_schedule_slot_digest_contradiction(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schedule_slots_sha256"] = "f" * 64
    _rehash_grpo_case(
        case,
        observation,
        refresh_schedule=False,
        refresh_schedule_digest=False,
    )

    with pytest.raises(ValueError, match="GRPO schedule slots digest mismatch"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_inconsistent_cached_topic_outcomes(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["execution"]["epochs"] = 2
    run_config["epochs"] = 2
    slots = [
        {
            "index": 0,
            "epoch": 0,
            "position": 0,
            "topic": "fixture topic",
            "outcome": "updated",
            "update_index": 0,
        },
        {
            "index": 1,
            "epoch": 1,
            "position": 0,
            "topic": "fixture topic",
            "outcome": "skipped_no_discriminating_tests",
            "update_index": None,
        },
    ]
    observation["schedule_slot_count"] = len(slots)
    observation["schedule_slots"] = slots
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(
        ValueError,
        match="GRPO cached topic outcome changed across schedule slots",
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_schedule_larger_than_bound(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["execution"]["epochs"] = 65_537
    run_config["epochs"] = 65_537
    _rehash_grpo_case(case, observation, refresh_schedule=False)

    with pytest.raises(ValueError, match="GRPO schedule exceeds 65536 slots"):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_pool_reset_between_epoch_shuffles(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topics = ["topic alpha", "topic beta", "topic gamma", "topic delta"]
    seed = 37
    epochs = 2
    topics_per_epoch = len(topics)
    observation["prompt_pool"].update({
        "count": len(topics),
        "sha256": canonical_json_sha256(topics),
        "topics": topics,
    })
    observation["execution"].update({
        "seed": seed,
        "torch_seed": seed,
        "epochs": epochs,
        "topics_per_epoch": topics_per_epoch,
    })
    run_config["seed"] = seed
    run_config["epochs"] = epochs
    run_config["topics_per_epoch"] = topics_per_epoch
    expected_schedule = replay_grpo_topic_schedule(
        topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=GRPO_SCHEDULE_ALGORITHM,
    )
    epoch_zero, expected_epoch_one = expected_schedule
    reset_pool = replay_grpo_topic_schedule(
        topics,
        seed=seed,
        epochs=1,
        topics_per_epoch=topics_per_epoch,
        algorithm=GRPO_SCHEDULE_ALGORITHM,
    )[0]
    assert reset_pool == epoch_zero
    assert reset_pool != expected_epoch_one
    template = observation["updates"][0]
    updates = []
    for epoch, scheduled in enumerate((epoch_zero, reset_pool)):
        for topic in scheduled:
            index = len(updates)
            update = deepcopy(template)
            update["index"] = index
            update["epoch"] = epoch
            update["topic"] = topic
            update["teacher_signature"] = f"int fixture_{index}(void);"
            _refresh_grpo_teacher_test_material(update)
            update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
                topic,
                update["teacher_signature"],
                observation["reasoning_format"],
            ).encode("utf-8")).hexdigest()
            updates.append(update)
    observation["update_count"] = len(updates)
    observation["updates"] = updates
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match=(
            "GRPO successful update topics are not a forward-only schedule "
            "subsequence"
        ),
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_v26_rejects_out_of_order_successful_topics(surface):
    case = _grpo_v26_sidecar_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    topics = ["topic alpha", "topic beta", "topic gamma"]
    observation["prompt_pool"].update({
        "count": len(topics),
        "sha256": canonical_json_sha256(topics),
        "topics": topics,
    })
    observation["execution"]["topics_per_epoch"] = len(topics)
    run_config["topics_per_epoch"] = len(topics)
    scheduled = replay_grpo_topic_schedule(
        topics,
        seed=observation["execution"]["seed"],
        epochs=observation["execution"]["epochs"],
        topics_per_epoch=len(topics),
        algorithm=GRPO_SCHEDULE_ALGORITHM,
    )[0]
    template = observation["updates"][0]
    updates = []
    for index, topic in enumerate((scheduled[1], scheduled[0])):
        update = deepcopy(template)
        update["index"] = index
        update["topic"] = topic
        update["teacher_signature"] = f"int fixture_{index}(void);"
        _refresh_grpo_teacher_test_material(update)
        update["prompt_sha256"] = hashlib.sha256(_fixture_grpo_prompt(
            topic,
            update["teacher_signature"],
            observation["reasoning_format"],
        ).encode("utf-8")).hexdigest()
        updates.append(update)
    observation["update_count"] = len(updates)
    observation["updates"] = updates
    _rehash_grpo_case(case, observation)

    with pytest.raises(
        ValueError,
        match=(
            "GRPO successful update topics are not a forward-only schedule "
            "subsequence"
        ),
    ):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"epochs": 2}, "GRPO run_config epochs"),
    ({"epochs": True}, "GRPO run_config epochs"),
    ({"topics_per_epoch": 2}, "GRPO run_config topics_per_epoch"),
    ({"topics_per_epoch": True}, "GRPO run_config topics_per_epoch"),
    ({"group_size": 3}, "GRPO run_config group_size"),
    ({"group_size": True}, "GRPO run_config group_size"),
    ({"max_new_tokens": 32}, "GRPO run_config max_new_tokens"),
    ({"max_new_tokens": True}, "GRPO run_config max_new_tokens"),
    ({"seq_len": 64}, "GRPO run_config seq_len"),
    ({"seq_len": True}, "GRPO run_config seq_len"),
    ({"lr": 2e-4}, "GRPO run_config lr"),
    ({"lr": True}, "GRPO run_config lr"),
    ({"seed": 1}, "GRPO run_config seed"),
    ({"seed": True}, "GRPO run_config seed"),
    ({"strict_reward": False}, "GRPO run_config strict_reward"),
    ({"strict_reward": 1}, "GRPO run_config strict_reward"),
    ({"device": "mps"}, "GRPO run_config device"),
    ({"device": ""}, "GRPO run_config device"),
    ({"deterministic_algorithms": True},
     "GRPO run_config deterministic_algorithms"),
    ({"deterministic_algorithms": 1},
     "GRPO run_config deterministic_algorithms"),
    ({"cudnn_benchmark": True}, "GRPO run_config cudnn_benchmark"),
    ({"cudnn_benchmark": 1}, "GRPO run_config cudnn_benchmark"),
])
def test_chain_v18_rejects_grpo_run_config_contradiction(
    updates, match, surface,
):
    case = _continuation_sidecar_case(
        "grpo", run_config_overrides=updates)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface("grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"dataset_json_sha256": "f" * 64},
     "English run_config dataset_json_sha256"),
    ({"dataset_json_sha256": None},
     "English run_config dataset_json_sha256"),
    ({"jsonl_sha256": "f" * 64}, "English run_config jsonl_sha256"),
    ({"jsonl_sha256": None}, "English run_config jsonl_sha256"),
    ({"jsonl_rows": 2}, "English run_config jsonl_rows"),
    ({"jsonl_rows": True}, "English run_config jsonl_rows"),
    ({"reasoning_format": "think-v1"},
     "English run_config reasoning_format|reasoning format mismatch"),
    ({"reasoning_format": ""},
     "English run_config reasoning_format|reasoning format mismatch"),
    ({"require_verification": False},
     "English run_config require_verification"),
    ({"require_verification": 1},
     "English run_config require_verification"),
    ({"seed": 1}, "English run_config seed"),
    ({"seed": True}, "English run_config seed"),
    ({"epochs": 2}, "English run_config epochs"),
    ({"epochs": True}, "English run_config epochs"),
    ({"batch_size": 8}, "English run_config batch_size"),
    ({"batch_size": True}, "English run_config batch_size"),
    ({"seq_len": 64}, "English run_config seq_len"),
    ({"seq_len": True}, "English run_config seq_len"),
    ({"alpha_diff": 0.5}, "English run_config alpha_diff"),
    ({"alpha_diff": True}, "English run_config alpha_diff"),
    ({"lr": 3e-4}, "English run_config lr"),
    ({"lr": True}, "English run_config lr"),
    ({"allow_truncation": True},
     "English run_config allow_truncation"),
    ({"allow_truncation": 1},
     "English run_config allow_truncation"),
    ({"shuffle_seed": 1}, "English run_config shuffle_seed"),
    ({"shuffle_seed": True}, "English run_config shuffle_seed"),
    ({"device": "mps"}, "English run_config device"),
    ({"device": ""}, "English run_config device"),
    ({"deterministic_algorithms": True},
     "English run_config deterministic_algorithms"),
    ({"deterministic_algorithms": 1},
     "English run_config deterministic_algorithms"),
    ({"cudnn_benchmark": True},
     "English run_config cudnn_benchmark"),
    ({"cudnn_benchmark": 1},
     "English run_config cudnn_benchmark"),
    ({"cudnn_deterministic": True},
     "English run_config cudnn_deterministic"),
    ({"cudnn_deterministic": 1},
     "English run_config cudnn_deterministic"),
])
def test_chain_v18_rejects_english_run_config_contradiction(
    updates, match, surface,
):
    case = _continuation_sidecar_case(
        "english_continuation", run_config_overrides=updates)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface(
            "english_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("row_count", "update_count"),
    [(4, 1), (5, 2), (5, 1)],
    ids=[
        "exact-full-batch-capacity",
        "exact-partial-batch-capacity",
        "below-capacity",
    ],
)
def test_chain_accepts_english_update_history_within_input_capacity(
    row_count, update_count, surface,
):
    case = _english_update_capacity_case(
        row_count=row_count, update_count=update_count)

    evidence = _validate_continuation_fixture_surface(
        "english_continuation", surface, case)

    if surface == "observation":
        assert evidence["update_count"] == update_count


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_rejects_english_update_history_over_input_capacity(surface):
    case = _english_update_capacity_case(row_count=4, update_count=2)

    with pytest.raises(
        ValueError, match="English SFT update_count exceeds input capacity"
    ):
        _validate_continuation_fixture_surface(
            "english_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("row_count", "update_count"),
    [(4, 1), (5, 2), (5, 1)],
    ids=[
        "exact-full-batch-capacity",
        "exact-partial-batch-capacity",
        "below-capacity",
    ],
)
def test_chain_accepts_evolved_sft_history_within_input_capacity(
    row_count, update_count, surface,
):
    case = _evolved_sft_update_capacity_case(
        row_count=row_count, update_count=update_count)

    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)

    if surface == "observation":
        assert evidence["sft_update_count"] == update_count


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_rejects_evolved_sft_history_over_input_capacity(surface):
    case = _evolved_sft_update_capacity_case(row_count=4, update_count=2)

    with pytest.raises(
        ValueError, match="Evolved SFT update_count exceeds input capacity"
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("pair_count", "update_count"),
    [(2, 2), (2, 1)],
    ids=["exact-capacity", "below-capacity"],
)
def test_chain_accepts_evolved_refinement_history_within_input_capacity(
    pair_count, update_count, surface,
):
    case = _evolved_refinement_update_capacity_case(
        pair_count=pair_count, update_count=update_count)

    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)

    if surface == "observation":
        assert evidence["refinement_update_count"] == update_count


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_rejects_evolved_refinement_history_over_input_capacity(surface):
    case = _evolved_refinement_update_capacity_case(
        pair_count=1, update_count=2)

    with pytest.raises(
        ValueError,
        match="Evolved refinement update_count exceeds input capacity",
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("phase", "match"),
    [
        ("english_sft", r"English (SFT )?update_count mismatch"),
        ("evolved_sft", "Evolved SFT update_count mismatch"),
        ("evolved_refinement", "Evolved refinement update_count mismatch"),
    ],
)
def test_chain_rejects_capacity_hidden_by_declared_update_count(
    phase, match, surface,
):
    if phase == "english_sft":
        stage = "english_continuation"
        case = _english_update_capacity_case(row_count=4, update_count=2)
        _payload, run_config, *_ = case
        observation = deepcopy(run_config["english_continuation_observation"])
        observation["update_count"] = 1
    elif phase == "evolved_sft":
        stage = "evolved_continuation"
        case = _evolved_sft_update_capacity_case(row_count=4, update_count=2)
        _payload, run_config, *_ = case
        observation = deepcopy(run_config["evolved_continuation_observation"])
        observation["sft"]["update_count"] = 1
    else:
        assert phase == "evolved_refinement"
        stage = "evolved_continuation"
        case = _evolved_refinement_update_capacity_case(
            pair_count=1, update_count=2)
        _payload, run_config, *_ = case
        observation = deepcopy(run_config["evolved_continuation_observation"])
        observation["refinement"]["update_count"] = 1
        run_config["preference_update_count"] = 1
    _rehash_continuation_capacity_case(case, stage, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_rejects_evolved_sft_capacity_hidden_by_aggregate_rows(surface):
    case = _evolved_sft_update_capacity_case(row_count=2, update_count=1)
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    observation["inputs"]["combined_row_count"] = 5
    observation["sft"]["updates"] = _fixture_normalized_updates(2)
    observation["sft"]["update_count"] = 2
    run_config["jsonl_rows"] = 5
    _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)

    with pytest.raises(
        ValueError, match="Evolved combined row count does not match components"
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_chain_rejects_refinement_capacity_hidden_by_aggregate_pairs(surface):
    case = _evolved_refinement_update_capacity_case(
        pair_count=1, update_count=1)
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["evolved_continuation_observation"])
    observation["inputs"]["preference_pair_count"] = 2
    observation["refinement"]["pair_count"] = 2
    observation["refinement"]["updates"] = _fixture_normalized_updates(
        2, objective="dpo")
    observation["refinement"]["update_count"] = 2
    run_config["preference_pair_count"] = 2
    run_config["preference_update_count"] = 2
    _rehash_continuation_capacity_case(
        case, "evolved_continuation", observation)

    with pytest.raises(ValueError, match="Evolved preference pair count mismatch"):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("stage", "field", "value", "match"),
    [
        ("english_continuation", "epochs", 2,
         r"English (SFT )?epochs must equal 1"),
        ("english_continuation", "batch_size", 1,
         r"English (SFT )?batch size must equal 4"),
        ("evolved_continuation", "epochs", 2,
         "Evolved SFT epochs must equal 1"),
        ("evolved_continuation", "batch_size", 1,
         "Evolved SFT batch size must equal 4"),
    ],
)
def test_chain_rejects_self_consistent_continuation_batch_geometry_drift(
    stage, field, value, match, surface,
):
    case = _continuation_sidecar_case(stage)
    _payload, run_config, *_ = case
    observation_field, _digest_field = _OBSERVATION_FIELDS[stage]
    observation = deepcopy(run_config[observation_field])
    if stage == "english_continuation":
        observation["execution"][field] = value
    else:
        observation["sft"]["settings"][field] = value
    run_config[field] = value
    _rehash_continuation_capacity_case(case, stage, observation)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"source_inputs": [
        {"role": "strict_c", "path": "/fixture/c.json", "sha256": "f" * 64},
        {"role": "english", "path": "/fixture/e.json", "sha256": "a" * 64},
    ]}, "Evolved run_config source_inputs"),
    ({"source_inputs": None}, "Evolved run_config source_inputs"),
    ({"component_jsonl": [
        {"role": "strict_c", "path": "/fixture/c.jsonl",
         "sha256": "f" * 64, "rows": 1},
        {"role": "english", "path": "/fixture/e.jsonl",
         "sha256": "b" * 64, "rows": 1},
    ]}, "Evolved run_config component_jsonl"),
    ({"component_jsonl": None}, "Evolved run_config component_jsonl"),
    ({"jsonl_sha256": "f" * 64}, "Evolved run_config jsonl_sha256"),
    ({"jsonl_sha256": None}, "Evolved run_config jsonl_sha256"),
    ({"jsonl_rows": 3}, "Evolved run_config jsonl_rows"),
    ({"jsonl_rows": True}, "Evolved run_config jsonl_rows"),
    ({"preference_inputs": [{
        "role": "default", "path": "/fixture/p.jsonl",
        "sha256": "e" * 64, "pairs": 1,
    }]}, "Evolved run_config preference_inputs"),
    ({"preference_inputs": None}, "Evolved run_config preference_inputs"),
    ({"preference_pair_count": 1},
     "Evolved run_config preference_pair_count"),
    ({"preference_pair_count": True},
     "Evolved run_config preference_pair_count"),
    ({"preference_update_count": 1},
     "Evolved run_config preference_update_count"),
    ({"preference_update_count": True},
     "Evolved run_config preference_update_count"),
    ({"default_preference_posture": "prebuilt_manifest_bound"},
     "Evolved run_config default_preference_posture"),
    ({"default_preference_posture": ""},
     "Evolved run_config default_preference_posture"),
    ({"reasoning_format": "think-v1"},
     "Evolved run_config reasoning_format|reasoning format mismatch"),
    ({"reasoning_format": ""},
     "Evolved run_config reasoning_format|reasoning format mismatch"),
    ({"require_verification": False},
     "Evolved run_config require_verification"),
    ({"require_verification": 1},
     "Evolved run_config require_verification"),
    ({"training_seed": 1}, "Evolved run_config training_seed"),
    ({"training_seed": True}, "Evolved run_config training_seed"),
    ({"epochs": 2}, "Evolved run_config epochs"),
    ({"epochs": True}, "Evolved run_config epochs"),
    ({"batch_size": 8}, "Evolved run_config batch_size"),
    ({"batch_size": True}, "Evolved run_config batch_size"),
    ({"seq_len": 64}, "Evolved run_config seq_len"),
    ({"seq_len": True}, "Evolved run_config seq_len"),
    ({"alpha_diff": 0.5}, "Evolved run_config alpha_diff"),
    ({"alpha_diff": True}, "Evolved run_config alpha_diff"),
    ({"lr": 3e-4}, "Evolved run_config lr"),
    ({"lr": True}, "Evolved run_config lr"),
    ({"allow_truncation": True},
     "Evolved run_config allow_truncation"),
    ({"allow_truncation": 1},
     "Evolved run_config allow_truncation"),
    ({"shuffle_seed": 1}, "Evolved run_config shuffle_seed"),
    ({"shuffle_seed": True}, "Evolved run_config shuffle_seed"),
    ({"device": "mps"}, "Evolved run_config device"),
    ({"device": ""}, "Evolved run_config device"),
    ({"cuda_seed_all": True}, "Evolved run_config cuda_seed_all"),
    ({"cuda_seed_all": 1}, "Evolved run_config cuda_seed_all"),
    ({"deterministic_algorithms": True},
     "Evolved run_config deterministic_algorithms"),
    ({"deterministic_algorithms": 1},
     "Evolved run_config deterministic_algorithms"),
    ({"cublas_workspace_config": ":16:8"},
     "Evolved run_config cublas_workspace_config"),
    ({"cublas_workspace_config": 1},
     "Evolved run_config cublas_workspace_config"),
    ({"cudnn_benchmark": True}, "Evolved run_config cudnn_benchmark"),
    ({"cudnn_benchmark": 1}, "Evolved run_config cudnn_benchmark"),
    ({"cudnn_deterministic": True},
     "Evolved run_config cudnn_deterministic"),
    ({"cudnn_deterministic": 1},
     "Evolved run_config cudnn_deterministic"),
])
def test_chain_v18_rejects_evolved_run_config_contradiction(
    updates, match, surface,
):
    case = _continuation_sidecar_case(
        "evolved_continuation", run_config_overrides=updates)

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("updates", "match"), [
    ({"refinement_seq_len": 64}, "Evolved run_config refinement_seq_len"),
    ({"refinement_seq_len": True}, "Evolved run_config refinement_seq_len"),
    ({"refinement_objective": "orpo"},
     "Evolved run_config refinement_objective"),
    ({"refinement_objective": ""},
     "Evolved run_config refinement_objective"),
    ({"refinement_beta": 0.2}, "Evolved run_config refinement_beta"),
    ({"refinement_beta": True}, "Evolved run_config refinement_beta"),
    ({"refinement_alpha_diff": 0.5},
     "Evolved run_config refinement_alpha_diff"),
    ({"refinement_alpha_diff": True},
     "Evolved run_config refinement_alpha_diff"),
    ({"refinement_shuffle_seed": 1},
     "Evolved run_config refinement_shuffle_seed"),
    ({"refinement_shuffle_seed": True},
     "Evolved run_config refinement_shuffle_seed"),
])
def test_chain_v18_rejects_evolved_refinement_run_config_contradiction(
    updates, match, surface,
):
    case = _continuation_sidecar_case(
        "evolved_continuation",
        run_config_overrides=updates,
        refinement_enabled=True,
    )

    with pytest.raises(ValueError, match=match):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


_EVOLVED_REFINEMENT_FIELDS = {
    "refinement_seq_len": 1,
    "refinement_objective": "not-dpo",
    "refinement_beta": 999.0,
    "refinement_alpha_diff": -7.0,
    "refinement_shuffle_seed": 999,
}


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field, arbitrary in _EVOLVED_REFINEMENT_FIELDS.items()
        for value in (arbitrary, None)
    ],
)
def test_chain_v19_rejects_control_refinement_field_presence(
    field, value, surface,
):
    case = _continuation_sidecar_case(
        "evolved_continuation",
        run_config_overrides={field: value},
        refinement_enabled=False,
    )

    with pytest.raises(
        ValueError,
        match="Evolved control run_config must omit refinement fields",
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("field", sorted(_EVOLVED_REFINEMENT_FIELDS))
def test_chain_v19_rejects_treatment_refinement_field_omission(
    field, surface,
):
    case = _continuation_sidecar_case(
        "evolved_continuation", refinement_enabled=True)
    case[1].pop(field)

    with pytest.raises(
        ValueError,
        match="Evolved treatment run_config requires refinement fields",
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    "stage",
    ["grpo", "english_continuation", "evolved_continuation"],
)
def test_chain_v18_accepts_continuation_cuda_aliases(stage, surface):
    case = _continuation_sidecar_case(
        stage,
        run_config_overrides={"device": "cuda:0"},
        observation_device="cuda",
    )

    evidence = _validate_continuation_fixture_surface(stage, surface, case)

    assert evidence["device_run_config_bound"] is True


@pytest.mark.parametrize("row_count", [37, 40])
def test_chain_v15_binds_exact_unbucketed_row_batch_cardinality(row_count):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=row_count)

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["row_batch_cardinality_bound"] is True
    assert evidence["row_batch_cardinality_mode"] == "unbucketed_exact"
    assert evidence["row_order_minimum_count"] == 37
    assert evidence["row_order_maximum_count"] == 40


def test_chain_v15_rejects_more_batches_than_rows():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=1)

    with pytest.raises(ValueError, match="populate every observed batch"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v15_rejects_unbucketed_underfilled_batch_plan():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=36)

    with pytest.raises(ValueError, match="unbucketed row_order"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v15_accepts_bucket_fragmentation_with_universal_bounds():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=36,
        seq_len_buckets=[64, 128],
    )

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["row_batch_cardinality_bound"] is True
    assert evidence["row_batch_cardinality_mode"] == "bucketed_bounds"
    assert evidence["row_order_minimum_count"] == 10
    assert evidence["row_order_maximum_count"] == 40


def test_chain_v15_requires_bucket_posture_when_row_order_is_present():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=37)
    run_config.pop("seq_len_buckets")
    observation = deepcopy(run_config[MILESTONE1_OBSERVATION_FIELD])
    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    payload["run_config"] = run_config

    with pytest.raises(ValueError, match="must record seq_len_buckets"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


@pytest.mark.parametrize(
    "seq_len_buckets",
    [[], [64], [128, 64], [64, 64], [1, 128], [64, 129]],
)
def test_chain_v15_rejects_noncanonical_bucket_posture(seq_len_buckets):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=36,
        seq_len_buckets=seq_len_buckets,
    )

    with pytest.raises(ValueError, match="seq_len_buckets"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


@pytest.mark.parametrize("seed", [0, 2**32, 2**64 - 1])
def test_chain_v14_replays_full_range_python_seed_state(seed):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=seed)

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["python_rng_seed_state_replayed"] is True
    assert evidence["python_rng_seed_state_sha256"] == (
        sidecar_validation._content_sha256(random.Random(seed).getstate()))


def test_chain_v14_rejects_latest_python_state_not_derived_from_seed():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=2**32)
    payload["python_random_state"] = random.Random(7).getstate()

    with pytest.raises(ValueError, match="Python RNG state does not replay"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v14_leaves_callback_mutated_python_state_unattested():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=2**32,
        checkpoint_selection_mode="best_hard_bucket",
    )
    payload["python_random_state"] = random.Random(7).getstate()

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["python_rng_seed_state_replayed"] is False
    assert evidence["python_rng_seed_state_sha256"] is None


def test_chain_v13_rejects_latest_numpy_state_not_derived_from_seed():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=2**32)
    payload["numpy_random_state"] = _numpy_random_state_from_seed(7)

    with pytest.raises(ValueError, match="NumPy RNG state does not replay"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v13_leaves_null_numpy_state_explicitly_unattested():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()
    payload["numpy_random_state"] = None

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["numpy_rng_seed_state_replayed"] is False
    assert evidence["numpy_rng_seed_state_sha256"] is None


def test_chain_v13_leaves_callback_mutated_numpy_state_unattested():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        seed=2**32,
        checkpoint_selection_mode="best_hard_bucket",
    )
    payload["numpy_random_state"] = _numpy_random_state_from_seed(7)

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["numpy_rng_seed_state_replayed"] is False
    assert evidence["numpy_rng_seed_state_sha256"] is None


def test_chain_v12_replays_high_milestone_numpy_seed_words():
    _payload, run_config, checkpoint_sha256, _model = _scaled_sidecar_case(
        seed=2**32)

    evidence = chain.validate_stage_observation(
        "milestone1",
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        tokenizer_sha256=run_config["tokenizer_sha256"],
        reasoning_format=run_config["reasoning_format"],
    )

    assert evidence["numpy_seed_material_replayed"] is True
    assert evidence["numpy_seed_word_count"] == 2
    assert evidence["numpy_seed_words_sha256"] == canonical_json_sha256(
        [0, 1])


def test_chain_v7_accepts_scaled_milestone_in_exact_prefix(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    payload, _, _, _ = _scaled_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    torch.save(payload, training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    evidence = _validate_chain(
        {"milestone1": milestone, "grpo": grpo}, tokenizer_path)

    assert evidence["stages"][0]["sidecar_payload"]["schema"] == (
        "scaled-training-state-v2")
    assert evidence["stages"][1]["sidecar_payload"]["schema"] == (
        "metadata-only-sidecar-v1")


def test_chain_v35_rejects_fully_rehashed_scaled_lineage_contradiction(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _scaled_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_scaled_initialization_lineage(
        case,
        mode="warm_start",
        observation_checkpoint_sha256="c" * 64,
        observation_sidecar_sha256="d" * 64,
        run_config_checkpoint_sha256="e" * 64,
        run_config_sidecar_sha256="f" * 64,
    )
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    with pytest.raises(ValueError, match="initialization"):
        _validate_chain(
            {"milestone1": milestone, "grpo": grpo}, tokenizer_path)


def test_chain_v35_rejects_fully_rehashed_noncanonical_scaled_warmup_chain(
    tmp_path,
):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _scaled_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_scaled_warmup_derivation(case, warmup_steps=1)
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    with pytest.raises(ValueError, match="warmup.*canonical"):
        _validate_chain(
            {"milestone1": milestone, "grpo": grpo}, tokenizer_path)


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_chain_v35_rejects_fully_rehashed_unsupported_active_prefix_mode(
    tmp_path,
    enabled,
):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _scaled_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_scaled_active_prefix_mode(
        case,
        enabled=enabled,
        mode=_UNSUPPORTED_ACTIVE_PREFIX_MODE,
    )
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    with pytest.raises(
        ValueError,
        match=(
            "(?:unsupported active-prefix.*mode|"
            "active-prefix.*mode.*unsupported)"
        ),
    ):
        _validate_chain(
            {"milestone1": milestone, "grpo": grpo}, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_chain_v35_rejects_fully_rehashed_negative_milestone_alpha_diff(
    tmp_path,
    factory,
):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_alpha_diff(case, alpha_diff=-0.5)
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    with pytest.raises(ValueError, match="alpha_diff.*non-negative"):
        _validate_chain(
            {"milestone1": milestone, "grpo": grpo}, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_chain_v35_rejects_fully_rehashed_noncanonical_milestone_num_groups(
    tmp_path,
    factory,
):
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_num_groups(case, num_groups=3)
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    with pytest.raises(ValueError, match="num_groups must equal 4"):
        _validate_chain(
            {"milestone1": milestone, "grpo": grpo}, tokenizer_path)


def _two_stage_chain_with_rehashed_milestone_metrics(
    tmp_path: Path,
    factory,
    metrics: dict[str, object],
) -> tuple[Path, dict[str, Path]]:
    """Install a milestone fixture and rebind its GRPO parent sidecar."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_update_metrics(case, metrics)
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_rehashed_milestone_update_loss(
    tmp_path: Path,
    factory,
    loss: float,
) -> tuple[Path, dict[str, Path]]:
    """Install a milestone loss witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_update_loss(case, loss)
    torch.save(case[0], training_state_path(milestone))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_rehashed_milestone_source_seed(
    tmp_path: Path,
    factory,
    scope: str,
    field: str,
    value: object,
) -> tuple[Path, dict[str, Path]]:
    """Install a rehashed seed witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_source_seed(case, scope, field, value)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_milestone_run_config = persisted_milestone_payload["run_config"]
    persisted_observation = (
        _assert_milestone_source_seed_rehash_preconditions((
            persisted_milestone_payload,
            persisted_milestone_run_config,
            sha256_file(milestone),
            case[3],
        ))
    )
    persisted_value = (
        persisted_milestone_run_config[field]
        if scope == "run_config"
        else persisted_observation["execution"][field]
    )
    assert type(persisted_value) is type(value)
    assert persisted_value == value

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    persisted_grpo_observation = persisted_grpo_run_config[
        "grpo_stage_observation"]
    persisted_grpo_digest_payload = dict(persisted_grpo_observation)
    persisted_grpo_digest = persisted_grpo_digest_payload.pop(
        "observation_sha256")
    assert persisted_grpo_payload["checkpoint_sha256"] == sha256_file(grpo)
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_observation["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_digest == canonical_json_sha256(
        persisted_grpo_digest_payload)
    assert persisted_grpo_run_config[
        "grpo_stage_observation_sha256"] == persisted_grpo_digest

    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_rehashed_milestone_data_order_shuffle_seed(
    tmp_path: Path,
    value: object,
) -> tuple[Path, dict[str, Path]]:
    """Install a nested shuffle witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _synthetic_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_data_order_shuffle_seed(case, "settings", value)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_milestone_run_config = persisted_milestone_payload["run_config"]
    persisted_observation = (
        _assert_milestone_source_seed_rehash_preconditions((
            persisted_milestone_payload,
            persisted_milestone_run_config,
            sha256_file(milestone),
            case[3],
        ))
    )
    persisted_value = persisted_observation["settings"]["data_order"][
        "shuffle_seed"]
    assert type(persisted_value) is type(value)
    assert persisted_value == value
    assert type(persisted_observation["execution"]["shuffle_seed"]) is int
    assert persisted_observation["execution"]["shuffle_seed"] == 0

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    persisted_grpo_observation = persisted_grpo_run_config[
        "grpo_stage_observation"]
    persisted_grpo_digest_payload = dict(persisted_grpo_observation)
    persisted_grpo_digest = persisted_grpo_digest_payload.pop(
        "observation_sha256")
    assert persisted_grpo_payload["checkpoint_sha256"] == sha256_file(grpo)
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_observation["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_digest == canonical_json_sha256(
        persisted_grpo_digest_payload)
    assert persisted_grpo_run_config[
        "grpo_stage_observation_sha256"] == persisted_grpo_digest

    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_rehashed_milestone_cudnn_posture(
    tmp_path: Path,
    factory,
    field: str,
    value: bool,
) -> tuple[Path, dict[str, Path]]:
    """Install a rehashed cuDNN witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_cudnn_posture(case, field, value)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    if persisted_observation["producer"] == "train_synthetic_weights":
        assert persisted_observation["execution"][field] is value
    assert all(
        segment["runtime"][field] is value
        for segment in persisted_observation["segments"]
    )

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_rehashed_milestone_deterministic_posture(
    tmp_path: Path,
    factory,
    requested: bool,
    actual: bool,
) -> tuple[Path, dict[str, Path]]:
    """Install a rehashed deterministic witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = factory(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_deterministic_posture(case, requested, actual)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    assert persisted_milestone_payload["run_config"][
        "deterministic_algorithms"] is requested
    if persisted_observation["producer"] == "train_synthetic_weights":
        assert persisted_observation["execution"][
            "requested_deterministic_algorithms"] is requested
        assert persisted_observation["execution"][
            "deterministic_algorithms"] is actual
    assert all(
        segment["runtime"][
            "requested_deterministic_algorithms"] is requested
        and segment["runtime"]["deterministic_algorithms"] is actual
        for segment in persisted_observation["segments"]
    )

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_milestone_segment_epoch_case(
    tmp_path: Path,
    witness: str,
) -> tuple[Path, dict[str, Path]]:
    """Install one segment-epoch case and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _milestone_segment_epoch_case(
        witness,
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_milestone_synthetic_update_learning_rate(
    tmp_path: Path,
    learning_rate: float,
) -> tuple[Path, dict[str, Path]]:
    """Install one synthetic update-rate witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _synthetic_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_synthetic_update_learning_rate(case, learning_rate)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    assert persisted_observation["updates"][0][
        "learning_rate"] == learning_rate

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_milestone_synthetic_update_coordinates(
    tmp_path: Path,
    witness: str | None,
) -> tuple[Path, dict[str, Path]]:
    """Install synthetic update coordinates and rebind the GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _synthetic_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_synthetic_update_coordinates(case, witness)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    assert persisted_observation["update_count"] == 2

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_milestone_synthetic_segment_topology(
    tmp_path: Path,
    witness: str,
) -> tuple[Path, dict[str, Path]]:
    """Install one synthetic topology witness and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _synthetic_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_synthetic_segment_topology(case, witness)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    assert persisted_observation["update_count"] == 2
    assert persisted_observation["updates"][1]["epoch"] == 2

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


def _two_stage_chain_with_milestone_synthetic_initialization(
    tmp_path: Path,
    *,
    warm_start: bool,
) -> tuple[Path, dict[str, Path]]:
    """Install synthetic initialization and rebind its GRPO child."""
    tokenizer_path, paths = _chain(tmp_path)
    milestone = paths["milestone1"]
    grpo = paths["grpo"]
    tokenizer = ReasoningTokenizer.load(tokenizer_path)
    case = _synthetic_sidecar_case(
        checkpoint_sha256=sha256_file(milestone),
        tokenizer_sha256=sha256_file(tokenizer_path),
        vocab_size=tokenizer.vocab_size,
    )
    _rewrite_milestone_synthetic_initialization(
        case, warm_start=warm_start)
    torch.save(case[0], training_state_path(milestone))

    persisted_milestone_payload = torch.load(
        training_state_path(milestone), map_location="cpu", weights_only=True)
    persisted_observation = _assert_milestone_source_seed_rehash_preconditions((
        persisted_milestone_payload,
        persisted_milestone_payload["run_config"],
        sha256_file(milestone),
        case[3],
    ))
    expected_mode = "warm_start" if warm_start else "scratch"
    assert persisted_observation["initialization"]["mode"] == expected_mode
    assert persisted_milestone_payload["run_config"]["mode"] == expected_mode

    grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    grpo_run_config = dict(grpo_payload["run_config"])
    milestone_sidecar_sha256 = sha256_file(training_state_path(milestone))
    grpo_run_config["base_checkpoint_training_state_sha256"] = (
        milestone_sidecar_sha256)
    observation = deepcopy(grpo_run_config["grpo_stage_observation"])
    observation["parent"]["sidecar_sha256"] = milestone_sidecar_sha256
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    grpo_run_config["grpo_stage_observation"] = observation
    grpo_run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo, grpo_run_config)

    persisted_grpo_payload = torch.load(
        training_state_path(grpo), map_location="cpu", weights_only=True)
    persisted_grpo_run_config = persisted_grpo_payload["run_config"]
    assert persisted_grpo_run_config[
        "base_checkpoint_training_state_sha256"] == milestone_sidecar_sha256
    assert persisted_grpo_run_config["grpo_stage_observation"]["parent"][
        "sidecar_sha256"] == milestone_sidecar_sha256
    return tokenizer_path, {"milestone1": milestone, "grpo": grpo}


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("scope", "field"), _MILESTONE_SOURCE_SEED_TARGETS)
@pytest.mark.parametrize("bad_value", _MILESTONE_SOURCE_SEED_BAD_VALUES)
def test_terminal_chain_v35_milestone_source_seed_type_rejects_coercive_value(
    tmp_path,
    bad_value,
    scope,
    field,
    factory,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_source_seed(
            tmp_path, factory, scope, field, bad_value)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_source_seed_type_match(scope, field),
    ):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_terminal_chain_v35_milestone_source_seed_type_accepts_integer_zero(
    tmp_path,
    factory,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_source_seed(
            tmp_path, factory, "execution", "torch_seed", 0)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]
    milestone_evidence = evidence["stages"][0]
    assert milestone_evidence["sidecar_payload"]["run_config_bound"] is True
    assert milestone_evidence["stage_observation"][
        "numpy_seed_material_replayed"] is True


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_terminal_chain_v35_milestone_cudnn_posture_rejects_hostile_value(
    tmp_path,
    field,
    bad_value,
    factory,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_cudnn_posture(
            tmp_path, factory, field, bad_value)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_cudnn_posture_match(field),
    ):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_terminal_chain_v35_milestone_deterministic_implication_rejects_true_false(
    tmp_path,
    factory,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_deterministic_posture(
            tmp_path, factory, True, False)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_deterministic_implication_match(),
    ):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_terminal_chain_v35_milestone_segment_epoch_ownership_rejects_hostile_witness(
    tmp_path,
    witness,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_segment_epoch_case(
            tmp_path, witness)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_segment_epoch_ownership_match(),
    ):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("control", _MILESTONE_SEGMENT_EPOCH_CONTROLS)
def test_terminal_chain_v35_milestone_segment_epoch_ownership_accepts_control(
    tmp_path,
    control,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_segment_epoch_case(
            tmp_path, control)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_terminal_chain_v35_milestone_synthetic_update_learning_rate_rejects_drift(
    tmp_path,
    learning_rate,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_update_learning_rate(
            tmp_path, learning_rate)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_milestone_synthetic_update_learning_rate_accepts_canonical(
    tmp_path,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_update_learning_rate(
            tmp_path, 2e-4)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_terminal_chain_v35_milestone_synthetic_update_coordinate_rejects_hostile_witness(
    tmp_path,
    witness,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_update_coordinates(
            tmp_path, witness)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_milestone_synthetic_update_coordinate_accepts_canonical(
    tmp_path,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_update_coordinates(
            tmp_path, None)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_terminal_chain_v35_milestone_synthetic_segment_topology_rejects_hostile_witness(
    tmp_path,
    witness,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_segment_topology(
            tmp_path, witness)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_milestone_synthetic_segment_topology_accepts_canonical(
    tmp_path,
):
    tokenizer_path, prefix = _chain(tmp_path)

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
        "english_continuation",
        "evolved_continuation",
    ]


def test_terminal_chain_v35_milestone_synthetic_initialization_rejects_warm_start(
    tmp_path,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_initialization(
            tmp_path, warm_start=True)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_synthetic_initialization_match(),
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_milestone_synthetic_initialization_accepts_scratch(
    tmp_path,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_milestone_synthetic_initialization(
            tmp_path, warm_start=False)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_COERCIVE_VALUES)
def test_terminal_chain_v35_milestone_data_order_shuffle_seed_rejects_nested_value(
    tmp_path,
    bad_value,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_data_order_shuffle_seed(
            tmp_path, bad_value)
    )

    with pytest.raises(
        CheckpointMetadataError,
        match=_milestone_data_order_shuffle_seed_match("settings"),
    ):
        _validate_chain(prefix, tokenizer_path)


def test_terminal_chain_v35_milestone_data_order_shuffle_seed_accepts_integer_zero(
    tmp_path,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_data_order_shuffle_seed(
            tmp_path, 0)
    )

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert [stage["stage"] for stage in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]
    milestone_evidence = evidence["stages"][0]
    assert milestone_evidence["sidecar_payload"]["schema"] == (
        "metadata-only-sidecar-v1")
    assert milestone_evidence["sidecar_payload"]["run_config_bound"] is True
    assert milestone_evidence["stage_observation"][
        "milestone_run_config_semantics_bound"] is True


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_chain_v35_rejects_rehashed_milestone_reserved_loss_metric(
    tmp_path,
    factory,
):
    tokenizer_path, prefix = _two_stage_chain_with_rehashed_milestone_metrics(
        tmp_path, factory, {"loss": 0.0})

    with pytest.raises(CheckpointMetadataError, match="reserved metric"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key",
    ["custom_metric", "Loss", " loss ", "objective"],
)
def test_chain_v35_accepts_rehashed_milestone_nonreserved_metric(
    tmp_path,
    factory,
    metric_key,
):
    tokenizer_path, prefix = _two_stage_chain_with_rehashed_milestone_metrics(
        tmp_path, factory, {metric_key: 0.0})

    evidence = _validate_chain(prefix, tokenizer_path)

    assert [item["stage"] for item in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_chain_v35_rejects_rehashed_nonnull_unsynced_milestone_group_metric(
    tmp_path,
    factory,
    metric_key,
):
    tokenizer_path, prefix = _two_stage_chain_with_rehashed_milestone_metrics(
        tmp_path, factory, {metric_key: 0})

    with pytest.raises(
        CheckpointMetadataError,
        match="metric .* must remain null",
    ):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "metric_key", sorted(_MILESTONE1_UNSYNCED_NULL_METRIC_KEYS))
def test_chain_v35_accepts_rehashed_null_unsynced_milestone_group_metric(
    tmp_path,
    factory,
    metric_key,
):
    tokenizer_path, prefix = _two_stage_chain_with_rehashed_milestone_metrics(
        tmp_path, factory, {metric_key: None})

    evidence = _validate_chain(prefix, tokenizer_path)

    assert [item["stage"] for item in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
def test_terminal_chain_v35_rejects_rehashed_negative_milestone_update_loss(
    tmp_path,
    factory,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_update_loss(
            tmp_path, factory, -0.25))

    with pytest.raises(CheckpointMetadataError, match="update loss.*nonnegative"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    "loss", [0.0, -0.0, 0.25], ids=["zero", "signed-zero", "positive"])
def test_terminal_chain_v35_accepts_rehashed_nonnegative_milestone_update_loss(
    tmp_path,
    factory,
    loss,
):
    tokenizer_path, prefix = (
        _two_stage_chain_with_rehashed_milestone_update_loss(
            tmp_path, factory, loss))

    evidence = _validate_chain(prefix, tokenizer_path)

    assert [item["stage"] for item in evidence["stages"]] == [
        "milestone1",
        "grpo",
    ]


@pytest.mark.parametrize(("mutation", "match"), [
    ("extra_key", "payload.*keys"),
    ("missing_key", "payload.*keys"),
    ("format_bool", "training_state_format"),
    ("checkpoint_mismatch", "checkpoint"),
    ("run_config_mismatch", "run_config"),
    ("completed_epochs_bool", "completed_epochs"),
    ("completed_epochs_mismatch", "completed_epochs"),
    ("step_mismatch", "step"),
    ("total_steps_mismatch", "total_steps"),
    ("warmup_mismatch", "warmup"),
    ("order_duplicate", "order"),
    ("order_bool", "order"),
    ("order_alternate_permutation", "batch order.*replay"),
    ("row_order_duplicate", "row_order"),
    ("row_order_unexpected", "row_order.*null"),
    ("early_stop_unexpected", "early-stop"),
    ("python_rng_short", "Python RNG"),
    ("batch_rng_alternate_valid", "batch RNG state.*replay"),
    ("numpy_rng_short", "NumPy RNG"),
    ("numpy_rng_nonfinite", "NumPy RNG"),
    ("torch_rng_dtype", "Torch RNG"),
    ("torch_rng_runtime_invalid", "current CPU Torch runtime"),
    ("cuda_rng_oversized", "CUDA RNG"),
    ("optimizer_extra_key", "optimizer.*keys"),
    ("optimizer_group_extra_key", "parameter group.*keys"),
    ("optimizer_lr_mismatch", "learning rate"),
    ("optimizer_bad_index", "parameter indices"),
    ("optimizer_step_mismatch", "optimizer step"),
    ("optimizer_state_shape", "shape"),
    ("optimizer_state_dtype", "dtype"),
    ("optimizer_state_layout", "layout"),
    ("optimizer_state_noncontiguous", "contiguous"),
    ("optimizer_state_nonfinite", "finite"),
    ("optimizer_state_negative_second_moment", "nonnegative"),
    (
        "optimizer_state_zero_gradient_step_nonfinite",
        "zero-gradient AdamW step.*finite",
    ),
    (
        "optimizer_amsgrad_maximum_below_second_moment",
        "AMSGrad maximum.*second moment",
    ),
    ("optimizer_state_device", "CPU"),
])
def test_chain_v7_rejects_hostile_scaled_resume_sidecar(mutation, match):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()
    _mutate_scaled_sidecar(payload, mutation)

    with pytest.raises(ValueError, match=match):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v9_replays_cumulative_row_order_with_pre_shuffle():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=37,
        pre_shuffle_rows=True,
    )

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["row_order_count"] == 37
    assert evidence["row_order_replayed"] is True
    assert evidence["pre_shuffle_rows_excluded_from_epoch_rng"] is True


def test_chain_v9_requires_row_order_for_row_shuffling_producer():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=37)
    payload["row_order"] = None

    with pytest.raises(ValueError, match="requires row_order"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v9_rejects_alternate_valid_row_permutation():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        row_count=37)
    payload["row_order"][0], payload["row_order"][1] = (
        payload["row_order"][1], payload["row_order"][0])

    with pytest.raises(ValueError, match="row order.*replay"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v10_accepts_skipped_successful_update_subsequence():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        successful_positions_by_epoch=[[1, 4, 8]],
    )

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["successful_update_epoch_count"] == 1
    assert evidence["successful_update_count"] == 3
    assert evidence["skipped_batch_slot_count"] == 7
    assert evidence["successful_updates_are_order_subsequence"] is True


def test_chain_v10_accepts_cumulative_multi_epoch_update_subsequences():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        completed_epochs=2,
        successful_positions_by_epoch=[[1, 4], [0, 6, 9]],
    )

    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["completed_epochs"] == 2
    assert evidence["successful_update_epoch_count"] == 2
    assert evidence["successful_update_count"] == 5
    assert evidence["skipped_batch_slot_count"] == 15
    assert evidence["successful_update_order_replayed"] is True


@pytest.mark.parametrize(("mutation", "match"), [
    ("source_reversal", "strictly increasing"),
    ("source_duplicate", "distinct"),
    ("source_out_of_range", r"source_batch_index.*integer in \[0, 9\]"),
    ("batch_counter_drift", "batch counters.*contiguous"),
    ("missing_epoch", "update epochs.*cover"),
    ("extra_epoch", "update epochs.*cover"),
])
def test_chain_v10_rejects_rehashed_successful_update_schedule(
    mutation, match,
):
    multi_epoch = mutation in {"missing_epoch", "extra_epoch"}
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        completed_epochs=2 if multi_epoch else 1,
        successful_positions_by_epoch=(
            [[1], [4]] if multi_epoch else [[1, 4]]
        ),
    )

    def mutate(updates):
        if mutation == "source_reversal":
            updates[0]["source_batch_index"], updates[1][
                "source_batch_index"] = (
                    updates[1]["source_batch_index"],
                    updates[0]["source_batch_index"],
                )
        elif mutation == "source_duplicate":
            updates[1]["source_batch_index"] = updates[0][
                "source_batch_index"]
        elif mutation == "source_out_of_range":
            updates[1]["source_batch_index"] = 10
        elif mutation == "batch_counter_drift":
            updates[1]["batch"] = 3
        elif mutation == "missing_epoch":
            updates[1]["epoch"] = 1
        elif mutation == "extra_epoch":
            updates[1]["epoch"] = 3
        else:  # pragma: no cover - parametrization owns the vocabulary.
            raise AssertionError(mutation)

    _mutate_scaled_observation_updates(payload, run_config, mutate)

    with pytest.raises(ValueError, match=match):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v8_replays_every_scaled_learning_rate():
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case(
        learning_rates=[0.123, 4e-5],
    )

    with pytest.raises(ValueError, match="learning rate.*schedule"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v8_rejects_state_current_adamw_cannot_load(monkeypatch):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()

    def reject_load(_self, _state):
        raise RuntimeError("synthetic current-runtime refusal")

    monkeypatch.setattr(torch.optim.AdamW, "load_state_dict", reject_load)
    with pytest.raises(ValueError, match="current AdamW runtime"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v11_rejects_state_current_adamw_cannot_step(monkeypatch):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()

    def reject_step(_self, _closure=None):
        raise RuntimeError("synthetic current-runtime refusal")

    monkeypatch.setattr(torch.optim.AdamW, "step", reject_step)
    with pytest.raises(ValueError, match="current AdamW zero-gradient step"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v8_rejects_python_state_current_runtime_cannot_restore(
    monkeypatch,
):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()

    def reject_restore(_self, _state):
        raise ValueError("synthetic Python runtime refusal")

    monkeypatch.setattr(random.Random, "setstate", reject_restore)
    with pytest.raises(ValueError, match="current Python runtime"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v8_rejects_numpy_state_current_runtime_cannot_restore(
    monkeypatch,
):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()
    real_import_module = sidecar_validation.importlib.import_module

    class RejectingRandomState:
        def set_state(self, _state):
            raise ValueError("synthetic NumPy runtime refusal")

    class RejectingRandom:
        @staticmethod
        def RandomState(_seed):
            return RejectingRandomState()

    class RejectingNumpy:
        random = RejectingRandom()
        uint32 = "uint32"

        @staticmethod
        def asarray(value, *, dtype):
            assert dtype == "uint32"
            return value

    def import_module(name):
        if name == "numpy":
            return RejectingNumpy()
        return real_import_module(name)

    monkeypatch.setattr(
        sidecar_validation.importlib, "import_module", import_module)
    with pytest.raises(ValueError, match="current NumPy runtime"):
        chain.validate_stage_sidecar_payload(
            "milestone1",
            payload,
            run_config,
            checkpoint_sha256=checkpoint_sha256,
            model=model,
        )


def test_chain_v8_does_not_restore_structural_cuda_state(monkeypatch):
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()
    payload["cuda_rng_state_all"] = [payload["torch_rng_state"].clone()]

    def reject_cuda_use(*_args, **_kwargs):
        raise AssertionError("v8 must not exercise CUDA")

    monkeypatch.setattr(torch.cuda, "set_rng_state_all", reject_cuda_use)
    evidence = chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert evidence["cuda_rng_state_count"] == 1
    assert evidence["cuda_rng_runtime_restorable"] is False


def test_chain_v8_runtime_probes_do_not_mutate_global_state():
    numpy = pytest.importorskip("numpy")
    payload, run_config, checkpoint_sha256, model = _scaled_sidecar_case()
    python_before = random.getstate()
    numpy_before = numpy.random.get_state()
    torch_before = torch.get_rng_state().clone()
    payload_before = sidecar_validation._content_sha256(payload)
    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    chain.validate_stage_sidecar_payload(
        "milestone1",
        payload,
        run_config,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
    )

    assert random.getstate() == python_before
    numpy_after = numpy.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert numpy.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert sidecar_validation._content_sha256(payload) == payload_before
    assert all(
        torch.equal(parameter, parameters_before[name])
        for name, parameter in model.named_parameters()
    )


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_requires_every_stage_observation(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _remove_observation(paths[stage], stage)
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="stage observation"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_outer_observation_digest_mismatch(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _observation_field, digest_field = _OBSERVATION_FIELDS[stage]
    _rewrite_run_config(paths[stage], **{digest_field: "f" * 64})
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="outer.*digest"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_intrinsic_observation_digest_mismatch(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage],
        stage,
        lambda observation: observation.__setitem__("checkpoint_sha256", "f" * 64),
        rehash_observation=False,
        rehash_outer=False,
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="intrinsic.*digest"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_rehashed_wrong_schema(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation.__setitem__("schema", "fabricated-v1"),
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="schema"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_rehashed_extra_observation_key(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation.__setitem__("fabricated", True),
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="keys"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_observation_checkpoint_contradiction(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation.__setitem__("checkpoint_sha256", "f" * 64),
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="output checkpoint"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_observation_tokenizer_contradiction(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation.__setitem__("tokenizer_sha256", "f" * 64),
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="observation tokenizer"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES[1:])
def test_chain_v6_rejects_observation_parent_contradiction(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation["parent"].__setitem__(
            "checkpoint_sha256", "f" * 64),
    )
    length = STAGES.index(stage) + 1
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="observation parent"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    "stage", ["milestone1", "english_continuation", "evolved_continuation"])
def test_chain_v6_rejects_observation_reasoning_contradiction(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        observation["inputs"]["reasoning_format"] = "think-v1"

    _rewrite_observation(paths[stage], stage, mutate)
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="observation reasoning"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_replays_milestone_observation_free_run_config(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(paths["milestone1"], seed=1)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="run-config digest"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_rejects_rehashed_milestone_nested_key(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        observation["settings"]["raw_training_rows"] = ["secret row"]

    _rewrite_observation(paths["milestone1"], "milestone1", mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="settings.*keys"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize("stage", STAGES)
def test_chain_v6_rejects_rehashed_authority_upgrade(stage, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths[stage], stage,
        lambda observation: observation.__setitem__("capability_authority", True),
    )
    length = max(2, STAGES.index(stage) + 1)
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match="capability_authority"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_rejects_rehashed_grpo_candidate_batch_digest(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        observation["updates"][0]["candidate_batch_sha256"] = "f" * 64
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _rewrite_observation(paths["grpo"], "grpo", mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="candidate batch digest"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_rejects_rehashed_english_metric_digest(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        observation["updates"][0]["metrics_sha256"] = "f" * 64
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _rewrite_observation(
        paths["english_continuation"], "english_continuation", mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    with pytest.raises(CheckpointMetadataError, match="metric digest"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_rejects_rehashed_oversized_metric_shape(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        metric = {
            "kind": "tensor_digest",
            "dtype": "float32",
            "shape": [4097],
            "numel": 4097,
            "values_sha256": "f" * 64,
        }
        observation["updates"][0]["metrics"] = {"oversized": metric}
        observation["updates"][0]["metrics_sha256"] = canonical_json_sha256(
            observation["updates"][0]["metrics"])
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])

    _rewrite_observation(
        paths["english_continuation"], "english_continuation", mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    with pytest.raises(CheckpointMetadataError, match="metric.*bound"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v6_rejects_rehashed_evolved_control_contradiction(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_observation(
        paths["evolved_continuation"],
        "evolved_continuation",
        lambda observation: observation["refinement"].__setitem__(
            "enabled", True),
    )

    with pytest.raises(CheckpointMetadataError, match="control.*refinement"):
        _validate_chain(paths, tokenizer_path)


def test_chain_v6_rejects_rehashed_evolved_raw_text(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        observation["sft"]["updates"][0]["prompt"] = "raw prompt"
        observation["sft"]["updates_sha256"] = canonical_json_sha256(
            observation["sft"]["updates"])

    _rewrite_observation(
        paths["evolved_continuation"], "evolved_continuation", mutate)

    with pytest.raises(CheckpointMetadataError, match="update.*keys"):
        _validate_chain(paths, tokenizer_path)


def test_chain_v35_rejects_rehashed_evolved_reserved_metric_key(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        update = observation["sft"]["updates"][0]
        _replace_normalized_update_metrics(update, {"prompt": 0.0})
        observation["sft"]["updates_sha256"] = canonical_json_sha256(
            observation["sft"]["updates"])

    _rewrite_observation(
        paths["evolved_continuation"], "evolved_continuation", mutate)

    with pytest.raises(
        CheckpointMetadataError, match="reserved metric",
    ):
        _validate_chain(paths, tokenizer_path)


def test_chain_v6_rejects_rehashed_evolved_wrong_objective(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)

    def mutate(observation):
        preference = {
            "role": "default",
            "sha256": "e" * 64,
            "pairs": 1,
            "manifest_sha256": "f" * 64,
            "manifest_schema_version": 3,
        }
        update = _normalized_update(objective="dpo")
        observation["inputs"].update({
            "preference_inputs": [preference],
            "preference_pair_count": 1,
            "default_preference_posture": "prebuilt_manifest_bound",
        })
        observation["refinement"] = {
            "enabled": True,
            "objective": "not-dpo",
            "pair_count": 1,
            "settings": _evolved_refinement_settings(),
            "update_count": 1,
            "updates": [update],
            "updates_sha256": canonical_json_sha256([update]),
        }

    _rewrite_observation(
        paths["evolved_continuation"], "evolved_continuation", mutate)

    with pytest.raises(CheckpointMetadataError, match="objective"):
        _validate_chain(paths, tokenizer_path)


def test_chain_rejects_non_mapping_checkpoint(tmp_path):
    tokenizer_path, paths = _chain(
        tmp_path, checkpoint_payload=["not", "a", "state dict"])
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="state-dict mapping"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_incomplete_model_state(tmp_path):
    tokenizer_path, paths = _chain(
        tmp_path,
        checkpoint_payload={"weight": torch.ones(1)},
    )
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="state-dict keys"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_non_string_model_state_key(tmp_path):
    def mutate(state):
        state[7] = torch.ones(1)

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="keys.*strings"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_non_tensor_model_state_value(tmp_path):
    def mutate(state):
        state["norm.weight"] = [1.0] * ARCHITECTURE["d_model"]

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="norm.weight.*tensor"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_wrong_model_tensor_shape(tmp_path):
    def mutate(state):
        state["embed.weight"] = state["embed.weight"][:-1].clone()

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="embed.weight.*shape"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_wrong_model_tensor_dtype(tmp_path):
    def mutate(state):
        state["norm.weight"] = state["norm.weight"].to(torch.float64)

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="norm.weight.*dtype"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_wrong_model_tensor_layout(tmp_path):
    def mutate(state):
        state["norm.weight"] = state["norm.weight"].to_sparse()

    prior_sparse_checks = torch.sparse.check_sparse_tensor_invariants.is_enabled()
    # Keep the sparse fixture valid while testing the model's dense-layout
    # contract, including the real weights-only checkpoint load.
    with torch.sparse.check_sparse_tensor_invariants():
        tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
        prefix = {stage: paths[stage] for stage in STAGES[:2]}

        with sparse_checkpoint_load_warning():
            with pytest.raises(CheckpointMetadataError, match="norm.weight.*layout"):
                _validate_chain(prefix, tokenizer_path)

    assert torch.sparse.check_sparse_tensor_invariants.is_enabled() == prior_sparse_checks


def test_chain_rejects_non_cpu_model_tensor(tmp_path):
    def mutate(state):
        state["norm.weight"] = torch.empty(
            ARCHITECTURE["d_model"], device="meta")

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="norm.weight.*not loaded on CPU",
    ):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_noncontiguous_model_tensor(tmp_path):
    def mutate(state):
        tensor = state["embed.weight"]
        state["embed.weight"] = tensor.t().contiguous().t()
        assert not state["embed.weight"].is_contiguous()

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="embed.weight.*contiguous",
    ):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_nonfinite_model_tensor(tmp_path):
    def mutate(state):
        poisoned = state["norm.weight"].clone()
        poisoned[0] = float("nan")
        state["norm.weight"] = poisoned

    tokenizer_path, paths = _chain(tmp_path, state_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="norm.weight.*non-finite"):
        _validate_chain(prefix, tokenizer_path)


@pytest.mark.parametrize(
    ("stage", "field", "message"),
    [
        ("grpo", "base_checkpoint_sha256", "checkpoint digest"),
        (
            "english_continuation",
            "base_checkpoint_training_state_sha256",
            "sidecar digest",
        ),
    ],
)
def test_chain_rejects_wrong_direct_parent_digest(
        stage, field, message, tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(paths[stage], **{field: "f" * 64})
    length = STAGES.index(stage) + 1
    prefix = {name: paths[name] for name in STAGES[:length]}

    with pytest.raises(CheckpointMetadataError, match=message):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_architecture_drift(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(
        paths["english_continuation"], num_heads=8, n_kv_heads=8)
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    with pytest.raises(CheckpointMetadataError, match="architecture differs"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_reasoning_format_drift(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(
        paths["english_continuation"], reasoning_format="think-v1")
    prefix = {stage: paths[stage] for stage in STAGES[:3]}

    with pytest.raises(CheckpointMetadataError, match="reasoning format differs"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_tokenizer_drift(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    other = tmp_path / "other-tokenizer.json"
    ReasoningTokenizer.train(
        ["different tokenizer corpus"] * 40,
        vocab_size=512,
    ).save(other)
    _rewrite_run_config(paths["grpo"], tokenizer_sha256=sha256_file(other))
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="tokenizer SHA-256 mismatch"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_malformed_tokenizer_manifest_digest(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(
        paths["milestone1"], tokenizer_manifest_sha256="not-a-digest")
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
            CheckpointMetadataError, match="tokenizer_manifest_sha256"):
        _validate_chain(prefix, tokenizer_path)


def test_chain_rejects_tokenizer_manifest_drift(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    _rewrite_run_config(
        paths["grpo"], tokenizer_manifest_sha256="c" * 64)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
            CheckpointMetadataError, match="tokenizer manifest digest differs"):
        _validate_chain(prefix, tokenizer_path)


def test_manifest_bound_chain_requires_exact_manifest_input(tmp_path):
    tokenizer_path, _manifest_path, paths, _source_paths = _manifest_chain(
        tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="manifest.*required"):
        _validate_chain(prefix, tokenizer_path)


def test_manifest_bound_chain_authenticates_exact_manifest(tmp_path):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    evidence = _validate_chain(
        prefix,
        tokenizer_path,
        tokenizer_manifest_path=manifest_path,
        tokenizer_source_paths=source_paths,
    )

    assert evidence["tokenizer_manifest"] == {
        "path": str(manifest_path.resolve()),
        "sha256": sha256_file(manifest_path),
        "schema_version": 1,
        "reasoning_format": "think-v1",
        "training_source_count": 1,
        "compatible_source_count": 0,
        "source_artifacts": [{
            "manifest_group": "sources",
            "manifest_index": 0,
            "recorded_path": "/verified/source.jsonl",
            "path": str(source_paths["/verified/source.jsonl"].resolve()),
            "sha256": sha256_file(source_paths["/verified/source.jsonl"]),
            "row_count": 40,
        }],
        "tokenizer_derivation": {
            "algorithm": "canonical-think-v1-byte-bpe-v1",
            "source_group": "sources",
            "source_count": 1,
            "compatible_sources_consumed": False,
            "vocab_size": ReasoningTokenizer.load(tokenizer_path).vocab_size,
            "sha256": sha256_file(tokenizer_path),
            "exact_bytes_match": True,
            "historical_process_attested": False,
        },
    }


def test_manifest_bound_chain_authenticates_schema2_sources(tmp_path):
    def mutate(manifest, source_paths):
        compatible_path = tmp_path / "later-source.jsonl"
        _write_manifest_source(compatible_path, rows=12, label="compatible")
        recorded_path = "/verified/later-source.jsonl"
        manifest["schema_version"] = 2
        manifest["compatible_sources"] = [{
            "path": recorded_path,
            "sha256": sha256_file(compatible_path),
            "row_count": 12,
        }]
        source_paths[recorded_path] = compatible_path

    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, manifest_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    evidence = _validate_chain(
        prefix,
        tokenizer_path,
        tokenizer_manifest_path=manifest_path,
        tokenizer_source_paths=source_paths,
    )

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert evidence["tokenizer_manifest"]["schema_version"] == 2
    assert evidence["tokenizer_manifest"]["training_source_count"] == 1
    assert evidence["tokenizer_manifest"]["compatible_source_count"] == 1
    assert [
        item["manifest_group"]
        for item in evidence["tokenizer_manifest"]["source_artifacts"]
    ] == ["sources", "compatible_sources"]
    assert evidence["tokenizer_manifest"]["tokenizer_derivation"][
        "compatible_sources_consumed"
    ] is False


def test_manifest_bound_chain_rejects_unrelated_tokenizer_corpus(tmp_path):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path,
        tokenizer_corpus=["unrelated tokenizer corpus"] * 40,
    )
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="exact deterministic derivation",
    ):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_noncanonical_training_object(tmp_path):
    def mutate(manifest, source_paths):
        source_path = source_paths["/verified/source.jsonl"]
        source_path.write_text('{"value": "not a training row"}\n', encoding="utf-8")
        manifest["sources"][0].update({
            "sha256": sha256_file(source_path),
            "row_count": 1,
        })

    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, manifest_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="expected string instruction/response",
    ):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_noncanonical_serialization(tmp_path):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, compact_tokenizer=True)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="exact deterministic derivation",
    ):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_chain_rejects_declared_vocab_size_different_from_tokenizer(tmp_path):
    tokenizer_path, paths = _chain(tmp_path, declared_vocab_size=512)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="run_config.vocab_size.*held tokenizer",
    ):
        _validate_chain(prefix, tokenizer_path)


def test_manifest_bound_chain_requires_all_source_inputs(tmp_path):
    tokenizer_path, manifest_path, paths, _source_paths = _manifest_chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="source inputs.*required"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
        )


@pytest.mark.parametrize("extra", [False, True])
def test_manifest_bound_chain_requires_exact_source_labels(tmp_path, extra):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}
    supplied = dict(source_paths)
    if extra:
        extra_path = tmp_path / "extra.jsonl"
        _write_manifest_source(extra_path, rows=1, label="extra")
        supplied["/verified/extra.jsonl"] = extra_path
    else:
        supplied.clear()

    with pytest.raises(CheckpointMetadataError, match="exactly match manifest"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=supplied,
        )


def test_manifest_bound_chain_rejects_changed_source_bytes(tmp_path):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    source_path = source_paths["/verified/source.jsonl"]
    source_path.write_bytes(source_path.read_bytes() + b"\n")
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="source SHA-256 mismatch"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_wrong_source_row_count(tmp_path):
    def mutate(manifest, _source_paths):
        manifest["sources"][0]["row_count"] = 39

    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, manifest_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="row_count mismatch"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_non_object_source_row(tmp_path):
    def mutate(manifest, source_paths):
        source_path = source_paths["/verified/source.jsonl"]
        source_path.write_text("[]\n", encoding="utf-8")
        manifest["sources"][0].update({
            "sha256": sha256_file(source_path),
            "row_count": 1,
        })

    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, manifest_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="row must be an object"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_source_oversize_rejects_before_hash(tmp_path, monkeypatch):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}
    original_hash = checkpoint_metadata_module._sha256_held_source

    def guarded_hash(source):
        if source.label.startswith("tokenizer manifest sources["):
            pytest.fail("oversized tokenizer source reached hashing")
        return original_hash(source)

    monkeypatch.setattr(chain, "MAX_CANONICAL_SOURCE_BYTES", 64)
    monkeypatch.setattr(
        checkpoint_metadata_module, "_sha256_held_source", guarded_hash)

    with pytest.raises(CheckpointMetadataError, match="exceeds 64 bytes"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_source_is_held_through_complete_comparison(
    tmp_path, monkeypatch,
):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}
    source_path = source_paths["/verified/source.jsonl"]
    original_lineage = chain.require_checkpoint_parent_lineage
    replaced = False

    def replace_source_then_validate(*args, **kwargs):
        nonlocal replaced
        if not replaced:
            payload = source_path.read_bytes()
            source_path.rename(tmp_path / "source.original.jsonl")
            source_path.write_bytes(payload)
            replaced = True
        return original_lineage(*args, **kwargs)

    monkeypatch.setattr(
        chain, "require_checkpoint_parent_lineage", replace_source_then_validate)

    with pytest.raises(
        CheckpointMetadataError, match="changed during immutable bundle capture",
    ):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_changed_manifest_bytes(tmp_path):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="manifest SHA-256"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_bound_chain_rejects_wrong_tokenizer_binding(tmp_path):
    def mutate(manifest, _source_paths):
        manifest["tokenizer"]["sha256"] = "f" * 64

    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(
        tmp_path, manifest_mutator=mutate)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
            CheckpointMetadataError, match="tokenizer SHA-256.*held bytes"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
            tokenizer_source_paths=source_paths,
        )


def test_manifest_unbound_chain_rejects_supplied_manifest(tmp_path):
    tokenizer_path, paths = _chain(tmp_path / "legacy")
    (_canonical_tokenizer, manifest_path, _canonical_paths,
     _canonical_sources) = _manifest_chain(tmp_path / "canonical")
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="does not bind a manifest"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_manifest_path=manifest_path,
        )


def test_manifest_unbound_chain_rejects_supplied_source_inputs(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    source_path = tmp_path / "source.jsonl"
    _write_manifest_source(source_path, rows=1, label="unbound")
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(CheckpointMetadataError, match="does not bind a manifest"):
        _validate_chain(
            prefix,
            tokenizer_path,
            tokenizer_source_paths={"/unbound/source.jsonl": source_path},
        )


def test_chain_accepts_relocated_artifacts_by_digest(tmp_path):
    tokenizer_path, paths = _chain(tmp_path)
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    relocated_paths = {}
    for stage, checkpoint in paths.items():
        target = relocated / checkpoint.name
        shutil.copyfile(checkpoint, target)
        shutil.copyfile(training_state_path(checkpoint), training_state_path(target))
        relocated_paths[stage] = target

    evidence = _validate_chain(
        relocated_paths, tokenizer_path)

    assert evidence["complete"] is True
    assert evidence["stages"][1]["recorded_parent_path"] == str(
        paths["milestone1"].resolve())
    assert evidence["stages"][1]["checkpoint_path"] == str(
        relocated_paths["grpo"].resolve())


@pytest.mark.parametrize(
    "paths",
    [
        {"milestone1": "a.pt"},
        {"milestone1": "a.pt", "english_continuation": "b.pt"},
        {"milestone1": "a.pt", "grpo": "b.pt", "unknown": "c.pt"},
        {"milestone1": "a.pt", "grpo": "b.pt", 1: "c.pt"},
    ],
)
def test_chain_rejects_non_prefix_stage_sets(paths, tmp_path):
    with pytest.raises(CheckpointMetadataError, match="prefix"):
        _validate_chain(
            paths, tmp_path / "tokenizer.json")


def test_cli_emits_complete_json_evidence(tmp_path, monkeypatch, capsys):
    tokenizer_path, paths = _chain(tmp_path)
    monkeypatch.setattr(
        chain,
        "_build_checked_grpo_reward_replayer",
        _FixtureGrpoRewardReplayer,
    )
    monkeypatch.setattr(sys, "argv", [
        "validate_checkpoint_chain.py",
        "--milestone1", str(paths["milestone1"]),
        "--grpo", str(paths["grpo"]),
        "--english", str(paths["english_continuation"]),
        "--evolved", str(paths["evolved_continuation"]),
        "--tokenizer", str(tokenizer_path),
    ])

    chain.main()

    evidence = json.loads(capsys.readouterr().out)
    assert evidence["complete"] is True
    assert [item["stage"] for item in evidence["stages"]] == list(STAGES)


def test_cli_authenticates_manifest_bytes(tmp_path, monkeypatch, capsys):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    source_path = source_paths["/verified/source.jsonl"]
    monkeypatch.setattr(
        chain,
        "_build_checked_grpo_reward_replayer",
        _FixtureGrpoRewardReplayer,
    )
    monkeypatch.setattr(sys, "argv", [
        "validate_checkpoint_chain.py",
        "--milestone1", str(paths["milestone1"]),
        "--grpo", str(paths["grpo"]),
        "--tokenizer", str(tokenizer_path),
        "--tokenizer-manifest", str(manifest_path),
        "--tokenizer-source", "/verified/source.jsonl", str(source_path),
    ])

    chain.main()

    evidence = json.loads(capsys.readouterr().out)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    assert evidence["tokenizer_manifest"]["sha256"] == sha256_file(
        manifest_path)


def test_cli_rejects_duplicate_source_labels(tmp_path, monkeypatch, capsys):
    tokenizer_path, manifest_path, paths, source_paths = _manifest_chain(tmp_path)
    source_path = source_paths["/verified/source.jsonl"]
    monkeypatch.setattr(sys, "argv", [
        "validate_checkpoint_chain.py",
        "--milestone1", str(paths["milestone1"]),
        "--grpo", str(paths["grpo"]),
        "--tokenizer", str(tokenizer_path),
        "--tokenizer-manifest", str(manifest_path),
        "--tokenizer-source", "/verified/source.jsonl", str(source_path),
        "--tokenizer-source", "/verified/source.jsonl", str(source_path),
    ])

    with pytest.raises(SystemExit) as raised:
        chain.main()

    assert raised.value.code == 2
    assert "duplicate tokenizer source label" in capsys.readouterr().err


def _milestone_metric_lifecycle_case(factory, metric):
    case = factory()
    _rewrite_milestone_update_metrics(
        case, {"contract_probe": deepcopy(metric)})
    return case


def _milestone_metric_prepare_kwargs(case):
    _payload, run_config, _checkpoint_sha256, _model = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]
    clean_run_config = deepcopy(run_config)
    clean_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    clean_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    return {
        "producer": observation["producer"],
        "updates": deepcopy(observation["updates"]),
        "segments": deepcopy(observation["segments"]),
        "tokenizer_sha256": observation["tokenizer_sha256"],
        "training_jsonl_sha256": observation["inputs"][
            "training_jsonl_sha256"],
        "reasoning_format": observation["inputs"]["reasoning_format"],
        "initialization": deepcopy(observation["initialization"]),
        "execution": deepcopy(observation["execution"]),
        "settings": deepcopy(observation["settings"]),
        "run_config": clean_run_config,
    }


def _exercise_milestone_metric_lifecycle_surface(surface, case):
    payload, run_config, checkpoint_sha256, model = case
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]
    if surface == "prepare":
        return prepare_milestone1_stage_observation(
            **_milestone_metric_prepare_kwargs(case))
    if surface == "finalize":
        prepared = deepcopy(observation)
        prepared.pop("checkpoint_sha256")
        prepared.pop("observation_sha256")
        return finalize_milestone1_stage_observation(
            prepared, checkpoint_sha256)
    if surface == "standalone":
        return milestone1_observation_module.validate_milestone1_stage_observation(
            observation)
    if surface == "restore":
        return milestone1_observation_module.restore_milestone1_stage_observation(
            run_config,
            producer=observation["producer"],
            checkpoint_sha256=checkpoint_sha256,
            tokenizer_sha256=observation["tokenizer_sha256"],
            training_jsonl_sha256=observation["inputs"][
                "training_jsonl_sha256"],
        )
    if surface == "independent-semantics":
        return stage_validation._validate_milestone_semantics(
            observation, run_config)
    if surface in {"observation", "sidecar"}:
        return _validate_milestone_fixture_surface(
            surface, payload, run_config, checkpoint_sha256, model)
    raise AssertionError(surface)


def _continuation_metric_case(target, metric):
    if target == "english-sft":
        stage = "english_continuation"
        case = _continuation_sidecar_case(stage)
        _payload, run_config, *_ = case
        observation = deepcopy(run_config["english_continuation_observation"])
        update = observation["updates"][0]
    else:
        stage = "evolved_continuation"
        case = _continuation_sidecar_case(
            stage, refinement_enabled=target == "evolved-refinement")
        _payload, run_config, *_ = case
        observation = deepcopy(run_config["evolved_continuation_observation"])
        phase = "refinement" if target == "evolved-refinement" else "sft"
        update = observation[phase]["updates"][0]
    _replace_normalized_update_metrics(
        update, {"contract_probe": deepcopy(metric)})
    _rehash_continuation_capacity_case(case, stage, observation)
    return stage, case


def _terminal_chain_with_normalized_metric(
    tmp_path,
    target,
    metric,
):
    if target.startswith("milestone-"):
        factory = (
            _synthetic_sidecar_case
            if target == "milestone-synthetic"
            else _scaled_sidecar_case
        )
        tokenizer_path, paths = _two_stage_chain_with_rehashed_milestone_metrics(
            tmp_path, factory, {"contract_probe": deepcopy(metric)})
        return tokenizer_path, paths

    tokenizer_path, all_paths = _chain(tmp_path)
    stage = (
        "english_continuation"
        if target == "english-sft"
        else "evolved_continuation"
    )
    if target == "evolved-refinement":
        checkpoint = all_paths[stage]
        payload = torch.load(
            training_state_path(checkpoint),
            map_location="cpu",
            weights_only=True,
        )
        run_config = dict(payload["run_config"])
        observation = deepcopy(
            run_config["evolved_continuation_observation"])
        _bind_evolved_preference_posture_fixture(
            run_config,
            observation,
            posture="prebuilt_manifest_bound",
            preference_inputs=[_EVOLVED_PREBUILT_DEFAULT_PREFERENCE],
        )
        _replace_normalized_update_metrics(
            observation["refinement"]["updates"][0],
            {"contract_probe": deepcopy(metric)},
        )
        for phase in ("sft", "refinement"):
            observation[phase]["updates_sha256"] = canonical_json_sha256(
                observation[phase]["updates"])
        observation.pop("observation_sha256", None)
        observation["observation_sha256"] = canonical_json_sha256(observation)
        run_config["evolved_continuation_observation"] = observation
        run_config["evolved_continuation_observation_sha256"] = observation[
            "observation_sha256"]
        save_metadata_sidecar(checkpoint, run_config)
    else:
        def mutate(observation):
            if stage == "english_continuation":
                update = observation["updates"][0]
                updates = observation["updates"]
            else:
                update = observation["sft"]["updates"][0]
                updates = observation["sft"]["updates"]
            _replace_normalized_update_metrics(
                update, {"contract_probe": deepcopy(metric)})
            if stage == "english_continuation":
                observation["updates_sha256"] = canonical_json_sha256(updates)
            else:
                observation["sft"]["updates_sha256"] = canonical_json_sha256(
                    updates)

        _rewrite_observation(all_paths[stage], stage, mutate)
    length = 3 if stage == "english_continuation" else 4
    paths = {name: all_paths[name] for name in STAGES[:length]}
    return tokenizer_path, paths


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize("metric", _NORMALIZED_METRIC_SCALAR_HOSTILES)
def test_normalized_metric_scalar_contract_rejects_every_milestone_surface(
    factory,
    metric,
):
    for surface in (
        "prepare",
        "finalize",
        "standalone",
        "restore",
        "independent-semantics",
        "observation",
        "sidecar",
    ):
        case = _milestone_metric_lifecycle_case(factory, metric)
        with pytest.raises(ValueError, match=r"dtype|value"):
            _exercise_milestone_metric_lifecycle_surface(surface, case)


@pytest.mark.parametrize(
    "target",
    ["english-sft", "evolved-sft", "evolved-refinement"],
)
@pytest.mark.parametrize("metric", _NORMALIZED_METRIC_SCALAR_HOSTILES)
def test_normalized_metric_scalar_contract_rejects_continuation_surfaces(
    target,
    metric,
):
    for surface in ("observation", "sidecar"):
        stage, case = _continuation_metric_case(target, metric)
        with pytest.raises(ValueError, match=r"dtype|value"):
            _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize(
    "target",
    ["milestone-synthetic", "milestone-scaled", "english-sft", "evolved-sft"],
)
@pytest.mark.parametrize("metric", _NORMALIZED_METRIC_SCALAR_HOSTILES)
def test_normalized_metric_scalar_contract_rejects_terminal_chain(
    target,
    metric,
    tmp_path,
):
    tokenizer_path, paths = _terminal_chain_with_normalized_metric(
        tmp_path, target, metric)

    with pytest.raises(CheckpointMetadataError, match=r"dtype|value"):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(
            stage_validation._validate_normalized_metric,
            id="continuation",
        ),
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_contract_rejects_hostile(
    validator,
    hostile,
    control,
):
    del control
    with pytest.raises(ValueError, match=r"range|representable"):
        validator(hostile, "contract probe hostile")


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(
            stage_validation._validate_normalized_metric,
            id="continuation",
        ),
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_contract_accepts_boundary_control(
    validator,
    hostile,
    control,
):
    del hostile
    validator(control, "contract probe control")
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_rejects_every_milestone_surface(
    factory,
    hostile,
    control,
):
    del control
    for surface in (
        "prepare",
        "finalize",
        "standalone",
        "restore",
        "independent-semantics",
        "observation",
        "sidecar",
    ):
        hostile_case = _milestone_metric_lifecycle_case(factory, hostile)
        with pytest.raises(ValueError, match=r"range|representable"):
            _exercise_milestone_metric_lifecycle_surface(
                surface, hostile_case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_accepts_every_milestone_control(
    factory,
    hostile,
    control,
):
    del hostile
    for surface in (
        "prepare",
        "finalize",
        "standalone",
        "restore",
        "independent-semantics",
        "observation",
        "sidecar",
    ):
        control_case = _milestone_metric_lifecycle_case(factory, control)
        _exercise_milestone_metric_lifecycle_surface(surface, control_case)


@pytest.mark.parametrize(
    "target",
    ["english-sft", "evolved-sft", "evolved-refinement"],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_rejects_continuation_surfaces(
    target,
    hostile,
    control,
):
    del control
    for surface in ("observation", "sidecar"):
        hostile_stage, hostile_case = _continuation_metric_case(
            target, hostile)
        with pytest.raises(ValueError, match=r"range|representable"):
            _validate_continuation_fixture_surface(
                hostile_stage, surface, hostile_case)


@pytest.mark.parametrize(
    "target",
    ["english-sft", "evolved-sft", "evolved-refinement"],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_accepts_continuation_controls(
    target,
    hostile,
    control,
):
    del hostile
    for surface in ("observation", "sidecar"):
        control_stage, control_case = _continuation_metric_case(
            target, control)
        _validate_continuation_fixture_surface(
            control_stage, surface, control_case)


@pytest.mark.parametrize(
    "target",
    [
        "milestone-synthetic",
        "milestone-scaled",
        "english-sft",
        "evolved-sft",
        "evolved-refinement",
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_rejects_terminal_chain(
    target,
    hostile,
    control,
    tmp_path,
):
    del control
    hostile_tokenizer, hostile_paths = _terminal_chain_with_normalized_metric(
        tmp_path, target, hostile)
    with pytest.raises(
        CheckpointMetadataError, match=r"range|representable",
    ):
        _validate_chain(hostile_paths, hostile_tokenizer)



@pytest.mark.parametrize(
    "target",
    [
        "milestone-synthetic",
        "milestone-scaled",
        "english-sft",
        "evolved-sft",
        "evolved-refinement",
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_scalar_value_domain_accepts_terminal_chain_control(
    target,
    hostile,
    control,
    tmp_path,
):
    del hostile
    control_tokenizer, control_paths = _terminal_chain_with_normalized_metric(
        tmp_path, target, control)
    evidence = _validate_chain(control_paths, control_tokenizer)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_producers_cannot_emit_scalar_value_domain_hostile(
    producer,
    hostile,
    control,
):
    dtype = getattr(torch, hostile["dtype"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tensor = torch.tensor(hostile["value"], dtype=dtype)
            normalized = _normalize_metric_for_producer(producer, tensor)
    except (OverflowError, RuntimeError, TypeError, ValueError):
        return

    assert normalized != hostile
    if hostile["dtype"].startswith("float") or hostile["dtype"] == "bfloat16":
        assert normalized == control


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
@pytest.mark.parametrize(
    ("hostile", "control"),
    _NORMALIZED_METRIC_SCALAR_VALUE_DOMAIN_CASES,
)
def test_normalized_metric_producers_preserve_scalar_value_domain_boundaries(
    producer,
    hostile,
    control,
):
    del hostile
    tensor = torch.tensor(
        control["value"], dtype=getattr(torch, control["dtype"]))
    assert _normalize_metric_for_producer(producer, tensor) == control


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(
            stage_validation._validate_normalized_metric,
            id="continuation",
        ),
    ],
)
@pytest.mark.parametrize(
    ("dtype", "value"),
    _NORMALIZED_METRIC_FLOAT_REPRESENTABLE_CONTROLS,
)
def test_normalized_metric_scalar_value_domain_accepts_representable_float(
    validator,
    dtype,
    value,
):
    validator(
        {"kind": "tensor_scalar", "dtype": dtype, "value": value},
        "contract probe representable float",
    )


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
@pytest.mark.parametrize(
    ("dtype", "value"),
    _NORMALIZED_METRIC_FLOAT_REPRESENTABLE_CONTROLS,
)
def test_normalized_metric_producers_preserve_representable_float_and_zero_sign(
    producer,
    dtype,
    value,
):
    tensor = torch.tensor(value, dtype=getattr(torch, dtype))
    normalized = _normalize_metric_for_producer(producer, tensor)
    assert normalized == {
        "kind": "tensor_scalar",
        "dtype": dtype,
        "value": value,
    }
    if value == 0.0:
        assert math.copysign(1.0, normalized["value"]) == math.copysign(
            1.0, value)


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(
            stage_validation._validate_normalized_metric,
            id="continuation",
        ),
    ],
)
def test_normalized_metric_tensor_rank_contract_rejects_rank_65(validator):
    with pytest.raises(ValueError, match=r"rank|64"):
        validator(
            deepcopy(_NORMALIZED_METRIC_RANK_HOSTILE),
            "contract probe rank hostile",
        )


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(
            stage_validation._validate_normalized_metric,
            id="continuation",
        ),
    ],
)
def test_normalized_metric_tensor_rank_contract_accepts_rank_64(validator):
    validator(
        deepcopy(_NORMALIZED_METRIC_RANK_CONTROL),
        "contract probe rank control",
    )


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize("surface", _NORMALIZED_METRIC_MILESTONE_SURFACES)
def test_normalized_metric_tensor_rank_rejects_every_milestone_surface(
    factory,
    surface,
):
    case = _milestone_metric_lifecycle_case(
        factory, _NORMALIZED_METRIC_RANK_HOSTILE)
    with pytest.raises(ValueError, match=r"rank|64"):
        _exercise_milestone_metric_lifecycle_surface(surface, case)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_synthetic_sidecar_case, id="synthetic"),
        pytest.param(_scaled_sidecar_case, id="scaled"),
    ],
)
@pytest.mark.parametrize("surface", _NORMALIZED_METRIC_MILESTONE_SURFACES)
def test_normalized_metric_tensor_rank_accepts_every_milestone_control(
    factory,
    surface,
):
    case = _milestone_metric_lifecycle_case(
        factory, _NORMALIZED_METRIC_RANK_CONTROL)
    _exercise_milestone_metric_lifecycle_surface(surface, case)


@pytest.mark.parametrize(
    "target",
    ["english-sft", "evolved-sft", "evolved-refinement"],
)
@pytest.mark.parametrize("surface", _NORMALIZED_METRIC_CONTINUATION_SURFACES)
def test_normalized_metric_tensor_rank_rejects_continuation_surfaces(
    target,
    surface,
):
    stage, case = _continuation_metric_case(
        target, _NORMALIZED_METRIC_RANK_HOSTILE)
    with pytest.raises(ValueError, match=r"rank|64"):
        _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize(
    "target",
    ["english-sft", "evolved-sft", "evolved-refinement"],
)
@pytest.mark.parametrize("surface", _NORMALIZED_METRIC_CONTINUATION_SURFACES)
def test_normalized_metric_tensor_rank_accepts_continuation_controls(
    target,
    surface,
):
    stage, case = _continuation_metric_case(
        target, _NORMALIZED_METRIC_RANK_CONTROL)
    _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize(
    "target",
    [
        "milestone-synthetic",
        "milestone-scaled",
        "english-sft",
        "evolved-sft",
        "evolved-refinement",
    ],
)
def test_normalized_metric_tensor_rank_rejects_terminal_chain(target, tmp_path):
    tokenizer_path, paths = _terminal_chain_with_normalized_metric(
        tmp_path, target, _NORMALIZED_METRIC_RANK_HOSTILE)
    with pytest.raises(CheckpointMetadataError, match=r"rank|64"):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize(
    "target",
    [
        "milestone-synthetic",
        "milestone-scaled",
        "english-sft",
        "evolved-sft",
        "evolved-refinement",
    ],
)
def test_normalized_metric_tensor_rank_accepts_terminal_chain_control(
    target,
    tmp_path,
):
    tokenizer_path, paths = _terminal_chain_with_normalized_metric(
        tmp_path, target, _NORMALIZED_METRIC_RANK_CONTROL)
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
def test_normalized_metric_producers_reject_rank_65(producer):
    tensor = torch.zeros(
        tuple([1] * _NORMALIZED_METRIC_MAX_TENSOR_RANK + [2]),
        dtype=torch.float32,
    )
    assert tensor.dim() == _NORMALIZED_METRIC_MAX_TENSOR_RANK + 1
    with pytest.raises((RuntimeError, ValueError), match=r"rank|64 dims"):
        _normalize_metric_for_producer(producer, tensor)


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
def test_normalized_metric_producers_preserve_rank_64_control(producer):
    tensor = torch.zeros(
        tuple([1] * (_NORMALIZED_METRIC_MAX_TENSOR_RANK - 1) + [2]),
        dtype=torch.float32,
    )
    normalized = _normalize_metric_for_producer(producer, tensor)
    assert normalized["kind"] == "tensor_digest"
    assert normalized["dtype"] == "float32"
    assert normalized["shape"] == _NORMALIZED_METRIC_RANK_CONTROL["shape"]
    assert normalized["numel"] == 2


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(stage_validation._validate_normalized_metric, id="continuation"),
    ],
)
@pytest.mark.parametrize("kind", ["tensor_scalar", "tensor_digest"])
@pytest.mark.parametrize("dtype", _NORMALIZED_METRIC_UNSUPPORTED_DTYPES)
def test_normalized_metric_contract_rejects_unsupported_dtype(
    validator,
    kind,
    dtype,
):
    metric = {"kind": kind, "dtype": dtype}
    if kind == "tensor_scalar":
        metric["value"] = 0.5
    else:
        metric.update({
            "shape": [2],
            "numel": 2,
            "values_sha256": "a" * 64,
        })

    with pytest.raises(ValueError, match="supported real dtype"):
        validator(metric, "contract probe")


def _normalized_metric_value_for_dtype(dtype):
    if dtype == "bool":
        return True
    if dtype.startswith("int") or dtype.startswith("uint"):
        return 1
    return 0.5


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(stage_validation._validate_normalized_metric, id="continuation"),
    ],
)
def test_normalized_metric_contract_accepts_exact_supported_dtype_vocabulary(
    validator,
):
    for dtype in _NORMALIZED_METRIC_SUPPORTED_DTYPES:
        validator(
            {
                "kind": "tensor_scalar",
                "dtype": dtype,
                "value": _normalized_metric_value_for_dtype(dtype),
            },
            "contract probe scalar",
        )
        validator(
            {
                "kind": "tensor_digest",
                "dtype": dtype,
                "shape": [2],
                "numel": 2,
                "values_sha256": "a" * 64,
            },
            "contract probe digest",
        )


@pytest.mark.parametrize(
    "validator",
    [
        pytest.param(
            milestone1_observation_module._validate_normalized_metric,
            id="milestone",
        ),
        pytest.param(stage_validation._validate_normalized_metric, id="continuation"),
    ],
)
def test_normalized_metric_contract_preserves_primitive_metrics(validator):
    for value in (None, False, 7, 0.25):
        validator(value, "contract probe primitive")


def _normalize_metric_for_producer(producer, tensor):
    if producer in {"train_synthetic_weights", "train_scaled"}:
        update = normalize_milestone1_update(
            {"loss": 0.25, "contract_probe": tensor},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )
        return update["metrics"]["contract_probe"]
    if producer == "train_english_meaning":
        import train_english_meaning as english

        return english._normalize_metric_value(tensor, "contract probe")
    if producer == "train_evolved_weights":
        import train_evolved_weights as evolved

        return evolved._normalize_metric_value(tensor, "contract probe")
    raise AssertionError(producer)


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
def test_normalized_metric_producers_preserve_supported_class_controls(producer):
    for dtype in ("bool", "int64", "float32"):
        value = _normalized_metric_value_for_dtype(dtype)
        torch_dtype = getattr(torch, dtype)
        for count in (1, 2):
            tensor = torch.tensor([value] * count, dtype=torch_dtype)
            normalized = _normalize_metric_for_producer(producer, tensor)
            if count == 1:
                assert normalized == {
                    "kind": "tensor_scalar",
                    "dtype": dtype,
                    "value": value,
                }
            else:
                values = [value, value]
                assert normalized == {
                    "kind": "tensor_digest",
                    "dtype": dtype,
                    "shape": [2],
                    "numel": 2,
                    "values_sha256": canonical_json_sha256({
                        "dtype": dtype,
                        "shape": [2],
                        "values": values,
                    }),
                }


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
@pytest.mark.parametrize("unsupported", ["float8", "quantized"])
def test_normalized_metric_producers_reject_unsupported_real_tensor_dtype(
    producer,
    unsupported,
):
    if unsupported == "float8":
        dtype = getattr(torch, "float8_e5m2", None)
        if dtype is None:
            pytest.skip("torch build has no float8_e5m2 dtype")
        tensor = torch.tensor(1.0, dtype=dtype)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            tensor = torch.quantize_per_tensor(
                torch.tensor([1.0]), 0.1, 0, torch.qint8)

    with pytest.raises(ValueError, match="supported real dtype"):
        _normalize_metric_for_producer(producer, tensor)


@pytest.mark.parametrize(
    "producer",
    [
        "train_synthetic_weights",
        "train_scaled",
        "train_english_meaning",
        "train_evolved_weights",
    ],
)
def test_normalized_metric_producers_reject_complex_tensor_dtype(producer):
    tensor = torch.tensor(1.0 + 0.0j, dtype=torch.complex64)

    with pytest.raises(ValueError):
        _normalize_metric_for_producer(producer, tensor)


_CONTINUATION_LOSS_TARGETS = (
    "english-sft",
    "evolved-sft",
    "evolved-refinement",
)


def _continuation_update_loss_case(target, loss):
    if target == "english-sft":
        stage = "english_continuation"
        case = _continuation_sidecar_case(stage)
        _payload, run_config, *_ = case
        observation = deepcopy(
            run_config["english_continuation_observation"])
        observation["updates"][0]["loss"] = float(loss)
    else:
        stage = "evolved_continuation"
        case = _continuation_sidecar_case(
            stage, refinement_enabled=target == "evolved-refinement")
        _payload, run_config, *_ = case
        observation = deepcopy(
            run_config["evolved_continuation_observation"])
        phase = "refinement" if target == "evolved-refinement" else "sft"
        observation[phase]["updates"][0]["loss"] = float(loss)
    _rehash_continuation_capacity_case(case, stage, observation)
    return stage, case, observation


def _normalize_continuation_update_loss(target, loss):
    if target == "english-sft":
        import train_english_meaning as english

        return english._normalize_english_sft_updates([
            {"loss": loss},
        ])[0]["loss"]

    import train_evolved_weights as evolved

    phase = "refinement" if target == "evolved-refinement" else "sft"
    raw = {"loss": loss}
    if phase == "refinement":
        raw["objective"] = "dpo"
    return evolved._normalize_evolved_updates(
        [raw],
        phase=phase,
        expected_objective="dpo" if phase == "refinement" else None,
    )[0]["loss"]


def _prepare_english_update_loss(observation):
    import train_english_meaning as english

    inputs = observation["inputs"]
    execution = observation["execution"]
    parent = observation["parent"]
    return english._prepare_english_stage_observation(
        updates=deepcopy(observation["updates"]),
        seed=execution["seed"],
        seq_len=execution["seq_len"],
        device=execution["device"],
        reasoning_format=inputs["reasoning_format"],
        require_verification=inputs["require_verification"],
        converted_row_count=inputs["converted_row_count"],
        parent_checkpoint_sha256=parent["checkpoint_sha256"],
        parent_sidecar_sha256=parent["sidecar_sha256"],
        tokenizer_sha256=observation["tokenizer_sha256"],
        verified_source_sha256=inputs["verified_source_sha256"],
        converted_jsonl_sha256=inputs["converted_jsonl_sha256"],
    )


def _prepare_evolved_update_loss(observation):
    import train_evolved_weights as evolved

    inputs = observation["inputs"]
    execution = observation["execution"]
    parent = observation["parent"]
    sources = inputs["sources"]
    return evolved._prepare_evolved_stage_observation(
        sft_updates=deepcopy(observation["sft"]["updates"]),
        refinement_updates=deepcopy(observation["refinement"]["updates"]),
        seed=execution["seed"],
        seq_len=observation["sft"]["settings"]["seq_len"],
        device=execution["device"],
        cuda_seed_all=execution["cuda_seed_all"],
        requested_deterministic=execution["requested_deterministic"],
        cublas_workspace_config=execution["cublas_workspace_config"],
        reasoning_format=inputs["reasoning_format"],
        require_verification=inputs["require_verification"],
        parent_checkpoint_sha256=parent["checkpoint_sha256"],
        parent_sidecar_sha256=parent["sidecar_sha256"],
        tokenizer_sha256=observation["tokenizer_sha256"],
        strict_c_source_sha256=sources[0]["source_sha256"],
        strict_c_jsonl_sha256=sources[0]["converted_jsonl_sha256"],
        strict_c_rows=sources[0]["converted_row_count"],
        english_source_sha256=sources[1]["source_sha256"],
        english_jsonl_sha256=sources[1]["converted_jsonl_sha256"],
        english_rows=sources[1]["converted_row_count"],
        combined_jsonl_sha256=inputs["combined_jsonl_sha256"],
        combined_rows=inputs["combined_row_count"],
        preference_inputs=deepcopy(inputs["preference_inputs"]),
        preference_pair_count=inputs["preference_pair_count"],
        default_preference_posture=inputs["default_preference_posture"],
    )


def _exercise_continuation_loss_lifecycle(target, surface, loss):
    import train_english_meaning as english
    import train_evolved_weights as evolved

    _stage, case, observation = _continuation_update_loss_case(target, loss)
    checkpoint_sha256 = case[2]
    prepare = (
        _prepare_english_update_loss
        if target == "english-sft"
        else _prepare_evolved_update_loss
    )
    if surface == "prepare":
        return prepare(observation)
    assert surface == "finalize"
    _stage, _case, control = _continuation_update_loss_case(target, 0.25)
    prepared = prepare(control)
    if target == "english-sft":
        prepared["updates"][0]["loss"] = float(loss)
        prepared["updates_sha256"] = canonical_json_sha256(
            prepared["updates"])
        return english._finalize_english_stage_observation(
            prepared, checkpoint_sha256)
    phase = "refinement" if target == "evolved-refinement" else "sft"
    prepared[phase]["updates"][0]["loss"] = float(loss)
    prepared[phase]["updates_sha256"] = canonical_json_sha256(
        prepared[phase]["updates"])
    return evolved._finalize_evolved_stage_observation(
        prepared, checkpoint_sha256)


def _terminal_chain_with_continuation_update_loss(tmp_path, target, loss):
    tokenizer_path, all_paths = _chain(tmp_path)
    stage = (
        "english_continuation"
        if target == "english-sft"
        else "evolved_continuation"
    )
    if target == "evolved-refinement":
        checkpoint = all_paths[stage]
        payload = torch.load(
            training_state_path(checkpoint),
            map_location="cpu",
            weights_only=True,
        )
        run_config = dict(payload["run_config"])
        observation = deepcopy(
            run_config["evolved_continuation_observation"])
        _bind_evolved_preference_posture_fixture(
            run_config,
            observation,
            posture="prebuilt_manifest_bound",
            preference_inputs=[_EVOLVED_PREBUILT_DEFAULT_PREFERENCE],
        )
        observation["refinement"]["updates"][0]["loss"] = float(loss)
        for phase in ("sft", "refinement"):
            observation[phase]["updates_sha256"] = canonical_json_sha256(
                observation[phase]["updates"])
        observation.pop("observation_sha256", None)
        observation["observation_sha256"] = canonical_json_sha256(
            observation)
        run_config["evolved_continuation_observation"] = observation
        run_config["evolved_continuation_observation_sha256"] = observation[
            "observation_sha256"]
        save_metadata_sidecar(checkpoint, run_config)
    else:
        def mutate(observation):
            if stage == "english_continuation":
                phase = observation
            else:
                phase = observation["sft"]
            phase["updates"][0]["loss"] = float(loss)
            phase["updates_sha256"] = canonical_json_sha256(
                phase["updates"])

        _rewrite_observation(all_paths[stage], stage, mutate)
    length = 3 if stage == "english_continuation" else 4
    return tokenizer_path, {
        name: all_paths[name] for name in STAGES[:length]
    }


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize(
    "loss",
    [
        pytest.param(-1, id="negative-int"),
        pytest.param(-0.25, id="negative-float"),
        pytest.param(torch.tensor(-0.25), id="negative-scalar-tensor"),
    ],
)
def test_continuation_update_loss_normalizer_rejects_negative(target, loss):
    with pytest.raises(ValueError, match=r"loss.*non.?negative"):
        _normalize_continuation_update_loss(target, loss)


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize(
    "loss",
    [
        pytest.param(0, id="zero-int"),
        pytest.param(0.0, id="zero-float"),
        pytest.param(-0.0, id="signed-negative-zero"),
        pytest.param(torch.tensor(0.25), id="positive-scalar-tensor"),
    ],
)
def test_continuation_update_loss_normalizer_accepts_nonnegative(target, loss):
    normalized = _normalize_continuation_update_loss(target, loss)
    expected = float(loss.item()) if torch.is_tensor(loss) else float(loss)
    assert normalized == expected
    if expected == 0.0:
        assert math.copysign(1.0, normalized) == math.copysign(1.0, expected)


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize("surface", ["prepare", "finalize"])
def test_continuation_update_loss_lifecycle_rejects_negative(target, surface):
    with pytest.raises(ValueError, match=r"loss.*non.?negative"):
        _exercise_continuation_loss_lifecycle(target, surface, -0.25)


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize("surface", ["prepare", "finalize"])
@pytest.mark.parametrize("loss", [0.0, -0.0, 0.25])
def test_continuation_update_loss_lifecycle_accepts_nonnegative(
    target, surface, loss,
):
    result = _exercise_continuation_loss_lifecycle(target, surface, loss)
    assert result["stage"] in {
        "english_continuation", "evolved_continuation"}


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_continuation_update_loss_rejects_rehashed_consumer_surface(
    target, surface,
):
    stage, case, _observation = _continuation_update_loss_case(target, -0.25)
    with pytest.raises(ValueError, match=r"loss.*non.?negative"):
        _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("loss", [0.0, -0.0, 0.25])
def test_continuation_update_loss_accepts_rehashed_consumer_control(
    target, surface, loss,
):
    stage, case, _observation = _continuation_update_loss_case(target, loss)
    evidence = _validate_continuation_fixture_surface(stage, surface, case)
    expected_schema = (
        "metadata-only-sidecar-v1"
        if surface == "sidecar"
        else (
            "english-continuation-observation-v1"
            if target == "english-sft"
            else "evolved-continuation-observation-v1"
        )
    )
    assert evidence["schema"] == expected_schema


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
def test_continuation_update_loss_rejects_terminal_chain(target, tmp_path):
    tokenizer_path, paths = _terminal_chain_with_continuation_update_loss(
        tmp_path, target, -0.25)
    with pytest.raises(
        CheckpointMetadataError, match=r"loss.*non.?negative",
    ):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize("target", _CONTINUATION_LOSS_TARGETS)
@pytest.mark.parametrize("loss", [0.0, -0.0, 0.25])
def test_continuation_update_loss_accepts_terminal_chain_control(
    target, loss, tmp_path,
):
    tokenizer_path, paths = _terminal_chain_with_continuation_update_loss(
        tmp_path, target, loss)
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


_EVOLVED_CUDA_SEED_DEVICE_CONTROLS = (
    pytest.param("cpu", False, id="cpu-seed-false"),
    pytest.param("cpu", True, id="cpu-seed-true"),
    pytest.param("mps", False, id="mps-seed-false"),
    pytest.param("mps", True, id="mps-seed-true"),
    pytest.param("cuda", True, id="cuda-seed-true"),
    pytest.param("cuda:0", True, id="cuda-zero-seed-true"),
)


def _evolved_cuda_seed_device_observation(
    *, refinement_enabled, device, cuda_seed_all,
):
    observation = _evolved_observation(
        checkpoint_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        parent_checkpoint_sha256="c" * 64,
        parent_sidecar_sha256="d" * 64,
        reasoning_format="thought-legacy",
        refinement_enabled=refinement_enabled,
    )
    observation["execution"]["device"] = device
    observation["execution"]["cuda_seed_all"] = cuda_seed_all
    return observation


def _exercise_evolved_cuda_seed_device_lifecycle(
    *, refinement_enabled, surface, device, cuda_seed_all,
):
    import train_evolved_weights as evolved

    observation = _evolved_cuda_seed_device_observation(
        refinement_enabled=refinement_enabled,
        device=device,
        cuda_seed_all=(
            True
            if surface == "finalize" and torch.device(device).type == "cuda"
            else cuda_seed_all
        ),
    )
    prepared = _prepare_evolved_update_loss(observation)
    if surface == "prepare":
        return prepared
    assert surface == "finalize"
    prepared["execution"]["device"] = device
    prepared["execution"]["cuda_seed_all"] = cuda_seed_all
    return evolved._finalize_evolved_stage_observation(
        prepared, "a" * 64)


def _evolved_cuda_seed_device_case(
    *, refinement_enabled, device, cuda_seed_all,
):
    case = _continuation_sidecar_case(
        "evolved_continuation",
        refinement_enabled=refinement_enabled,
    )
    payload, run_config, *_ = case
    observation = deepcopy(
        run_config["evolved_continuation_observation"])
    observation.pop("observation_sha256")
    observation["execution"]["device"] = device
    observation["execution"]["cuda_seed_all"] = cuda_seed_all
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config.update({
        "device": device,
        "cuda_seed_all": cuda_seed_all,
        "evolved_continuation_observation": observation,
        "evolved_continuation_observation_sha256": observation[
            "observation_sha256"],
    })
    payload["run_config"] = run_config
    return case


def _terminal_chain_with_evolved_cuda_seed_device(
    tmp_path, *, refinement_enabled, device, cuda_seed_all,
):
    tokenizer_path, paths = _chain(tmp_path)
    checkpoint = paths["evolved_continuation"]
    payload = torch.load(
        training_state_path(checkpoint),
        map_location="cpu",
        weights_only=True,
    )
    run_config = dict(payload["run_config"])
    observation = deepcopy(
        run_config["evolved_continuation_observation"])
    if refinement_enabled:
        _bind_evolved_preference_posture_fixture(
            run_config,
            observation,
            posture="prebuilt_manifest_bound",
            preference_inputs=[_EVOLVED_PREBUILT_DEFAULT_PREFERENCE],
        )
    observation["execution"]["device"] = device
    observation["execution"]["cuda_seed_all"] = cuda_seed_all
    observation.pop("observation_sha256", None)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config.update({
        "device": device,
        "cuda_seed_all": cuda_seed_all,
        "evolved_continuation_observation": observation,
        "evolved_continuation_observation_sha256": observation[
            "observation_sha256"],
    })
    save_metadata_sidecar(checkpoint, run_config)
    return tokenizer_path, paths


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["prepare", "finalize"])
@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_evolved_cuda_seed_device_lifecycle_rejects_cuda_without_seed(
    refinement_enabled, surface, device,
):
    with pytest.raises(
        ValueError, match=r"Evolved CUDA.*cuda_seed_all.*true",
    ):
        _exercise_evolved_cuda_seed_device_lifecycle(
            refinement_enabled=refinement_enabled,
            surface=surface,
            device=device,
            cuda_seed_all=False,
        )


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["prepare", "finalize"])
@pytest.mark.parametrize(
    ("device", "cuda_seed_all"), _EVOLVED_CUDA_SEED_DEVICE_CONTROLS)
def test_evolved_cuda_seed_device_lifecycle_accepts_reachable_controls(
    refinement_enabled, surface, device, cuda_seed_all,
):
    observation = _exercise_evolved_cuda_seed_device_lifecycle(
        refinement_enabled=refinement_enabled,
        surface=surface,
        device=device,
        cuda_seed_all=cuda_seed_all,
    )
    assert observation["execution"]["device"] == device
    assert observation["execution"]["cuda_seed_all"] is cuda_seed_all


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_evolved_cuda_seed_device_rejects_rehashed_consumer_surface(
    refinement_enabled, surface, device,
):
    case = _evolved_cuda_seed_device_case(
        refinement_enabled=refinement_enabled,
        device=device,
        cuda_seed_all=False,
    )
    with pytest.raises(
        ValueError, match=r"Evolved CUDA.*cuda_seed_all.*true",
    ):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("device", "cuda_seed_all"), _EVOLVED_CUDA_SEED_DEVICE_CONTROLS)
def test_evolved_cuda_seed_device_accepts_rehashed_consumer_control(
    refinement_enabled, surface, device, cuda_seed_all,
):
    case = _evolved_cuda_seed_device_case(
        refinement_enabled=refinement_enabled,
        device=device,
        cuda_seed_all=cuda_seed_all,
    )
    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)
    assert evidence["schema"] == (
        "metadata-only-sidecar-v1"
        if surface == "sidecar"
        else "evolved-continuation-observation-v1"
    )


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_evolved_cuda_seed_device_rejects_terminal_chain(
    refinement_enabled, device, tmp_path,
):
    tokenizer_path, paths = _terminal_chain_with_evolved_cuda_seed_device(
        tmp_path,
        refinement_enabled=refinement_enabled,
        device=device,
        cuda_seed_all=False,
    )
    with pytest.raises(
        CheckpointMetadataError,
        match=r"Evolved CUDA.*cuda_seed_all.*true",
    ):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    ("device", "cuda_seed_all"), _EVOLVED_CUDA_SEED_DEVICE_CONTROLS)
def test_evolved_cuda_seed_device_accepts_terminal_chain_control(
    refinement_enabled, device, cuda_seed_all, tmp_path,
):
    tokenizer_path, paths = _terminal_chain_with_evolved_cuda_seed_device(
        tmp_path,
        refinement_enabled=refinement_enabled,
        device=device,
        cuda_seed_all=cuda_seed_all,
    )
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


_CONTINUATION_SEED_BINDING_STAGES = (
    "grpo",
    "english_continuation",
    "evolved_continuation",
)
_CONTINUATION_SEED_MISMATCH_MATCH = (
    r"(GRPO|English|Evolved) execution .*must match"
)


def _prepare_continuation_seed_binding(stage):
    case = _continuation_sidecar_case(stage)
    _payload, run_config, *_ = case
    field, _digest_field = _OBSERVATION_FIELDS[stage]
    observation = deepcopy(run_config[field])
    if stage == "grpo":
        import run_grpo_reinforcement as grpo

        execution = observation["execution"]
        parent = observation["parent"]
        prepared = grpo._prepare_grpo_stage_observation(
            updates=deepcopy(observation["updates"]),
            schedule_slots=deepcopy(observation["schedule_slots"]),
            prompt_pool=deepcopy(observation["prompt_pool"]),
            teacher=deepcopy(observation["teacher"]),
            seed=execution["seed"],
            epochs=execution["epochs"],
            topics_per_epoch=execution["topics_per_epoch"],
            group_size=execution["group_size"],
            max_new_tokens=execution["max_new_tokens"],
            seq_len=execution["seq_len"],
            lr=observation["optimizer"]["lr"],
            strict_only=observation["reward"]["strict_only"],
            reasoning_format=observation["reasoning_format"],
            device=torch.device(execution["device"]),
            parent_checkpoint_sha256=parent["checkpoint_sha256"],
            parent_sidecar_sha256=parent["sidecar_sha256"],
            tokenizer_sha256=observation["tokenizer_sha256"],
        )
        finalizer = grpo._finalize_grpo_stage_observation
    elif stage == "english_continuation":
        import train_english_meaning as english

        prepared = _prepare_english_update_loss(observation)
        finalizer = english._finalize_english_stage_observation
    else:
        import train_evolved_weights as evolved

        prepared = _prepare_evolved_update_loss(observation)
        finalizer = evolved._finalize_evolved_stage_observation
    assert prepared["execution"]["seed"] == prepared["execution"]["torch_seed"]
    return case, prepared, finalizer


def _install_continuation_seed_mismatch(observation):
    execution = observation["execution"]
    execution["torch_seed"] = execution["seed"] + 1


def _finalize_prepared_continuation(stage, prepared, finalizer, checkpoint):
    kwargs = {}
    if stage == "grpo":
        kwargs = {
            "tokenizer": _FixtureGrpoTokenReplayTokenizer(),
            "reward_replayer": _FixtureGrpoRewardReplayer(),
        }
    return finalizer(prepared, checkpoint, **kwargs)


def _exercise_continuation_seed_finalizer(stage, *, mismatch):
    case, prepared, finalizer = _prepare_continuation_seed_binding(stage)
    if mismatch:
        _install_continuation_seed_mismatch(prepared)
    return _finalize_prepared_continuation(
        stage, prepared, finalizer, case[2])


def _continuation_seed_binding_case(stage, *, mismatch):
    case = _continuation_sidecar_case(stage)
    if mismatch:
        _install_rehashed_direct_sidecar_observation(
            stage, case, _install_continuation_seed_mismatch)
    return case


def _continuation_seed_terminal_case(stage, tmp_path, *, mismatch):
    tokenizer_path, paths = _chain(tmp_path)
    if mismatch:
        _rewrite_observation(
            paths[stage], stage, _install_continuation_seed_mismatch)
    length = _CONTINUATION_SEED_BINDING_STAGES.index(stage) + 2
    return tokenizer_path, {
        name: paths[name] for name in STAGES[:length]
    }


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_finalizer_rejects_mismatch(stage):
    with pytest.raises(ValueError, match=_CONTINUATION_SEED_MISMATCH_MATCH):
        _exercise_continuation_seed_finalizer(stage, mismatch=True)


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_run_config_rejects_mismatch(stage):
    case = _continuation_seed_binding_case(stage, mismatch=True)
    _payload, run_config, *_ = case
    field, _digest_field = _OBSERVATION_FIELDS[stage]
    with pytest.raises(ValueError, match=_CONTINUATION_SEED_MISMATCH_MATCH):
        stage_validation.validate_continuation_run_config_binding(
            stage, run_config[field], run_config)


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_finalizer_accepts_equal_control(stage):
    observation = _exercise_continuation_seed_finalizer(
        stage, mismatch=False)
    assert observation["execution"]["seed"] == observation["execution"][
        "torch_seed"]


def _mutate_grpo_finalizer_intrinsic_observation(observation, case):
    update = observation["updates"][0]
    if case == "capability-authority":
        observation["capability_authority"] = True
    elif case == "extra-observation-key":
        observation["unexpected"] = False
    elif case == "reward-mode":
        observation["reward"]["mode"] = "unverified"
    elif case == "stale-updates-digest":
        observation["updates_sha256"] = "f" * 64
    elif case == "noncontiguous-update-index":
        update["index"] = 1
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])
    elif case == "policy-loss-replay":
        update["policy_loss"] += 0.25
        observation["updates_sha256"] = canonical_json_sha256(
            observation["updates"])
    else:  # pragma: no cover - parametrization owns the case vocabulary.
        raise AssertionError(case)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("capability-authority", "capability_authority=false"),
        ("extra-observation-key", "GRPO stage observation keys mismatch"),
        ("reward-mode", "GRPO reward mode mismatch"),
        ("stale-updates-digest", "GRPO updates digest mismatch"),
        (
            "noncontiguous-update-index",
            "GRPO update indices must be contiguous",
        ),
        ("policy-loss-replay", "GRPO update 0 policy loss replay mismatch"),
    ],
)
def test_grpo_finalizer_rejects_postprepare_intrinsic_drift(case, message):
    fixture, prepared, finalizer = _prepare_continuation_seed_binding("grpo")
    _mutate_grpo_finalizer_intrinsic_observation(prepared, case)

    with pytest.raises(ValueError, match=message):
        _finalize_prepared_continuation(
            "grpo", prepared, finalizer, fixture[2])


def test_grpo_finalizer_accepts_intrinsic_control_unchanged():
    fixture, prepared, finalizer = _prepare_continuation_seed_binding("grpo")
    _payload, _run_config, checkpoint_sha256, *_rest = fixture
    expected = deepcopy(prepared)
    expected["checkpoint_sha256"] = checkpoint_sha256
    expected["observation_sha256"] = canonical_json_sha256(expected)

    observation = _finalize_prepared_continuation(
        "grpo", prepared, finalizer, checkpoint_sha256)

    assert observation == expected


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_run_config_accepts_equal_control(stage):
    case = _continuation_seed_binding_case(stage, mismatch=False)
    _payload, run_config, *_ = case
    field, _digest_field = _OBSERVATION_FIELDS[stage]
    evidence = stage_validation.validate_continuation_run_config_binding(
        stage, run_config[field], run_config)
    assert evidence["execution_run_config_bound"] is True


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_continuation_seed_binding_consumer_rejects_mismatch(stage, surface):
    case = _continuation_seed_binding_case(stage, mismatch=True)
    with pytest.raises(ValueError, match=_CONTINUATION_SEED_MISMATCH_MATCH):
        _validate_continuation_fixture_surface(stage, surface, case)


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_continuation_seed_binding_consumer_accepts_equal_control(
    stage, surface,
):
    case = _continuation_seed_binding_case(stage, mismatch=False)
    evidence = _validate_continuation_fixture_surface(stage, surface, case)
    assert evidence["schema"] in {
        "grpo-stage-observation-v15",
        "english-continuation-observation-v1",
        "evolved-continuation-observation-v1",
        "metadata-only-sidecar-v1",
    }


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_terminal_rejects_mismatch(stage, tmp_path):
    tokenizer_path, paths = _continuation_seed_terminal_case(
        stage, tmp_path, mismatch=True)
    with pytest.raises(
        CheckpointMetadataError, match=_CONTINUATION_SEED_MISMATCH_MATCH,
    ):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize("stage", _CONTINUATION_SEED_BINDING_STAGES)
def test_continuation_seed_binding_terminal_accepts_equal_control(
    stage, tmp_path,
):
    tokenizer_path, paths = _continuation_seed_terminal_case(
        stage, tmp_path, mismatch=False)
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


_EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS = (
    pytest.param(
        "deterministic_algorithms", False, id="algorithms-disabled"),
    pytest.param(
        "cublas_workspace_config", None, id="cublas-missing"),
    pytest.param("cudnn_benchmark", True, id="benchmark-enabled"),
)
_EVOLVED_FALSE_REQUEST_AMBIENT_POSTURES = (
    pytest.param(False, None, False, id="ambient-disabled"),
    pytest.param(True, ":16:8", False, id="ambient-deterministic"),
    pytest.param(False, None, True, id="ambient-benchmark"),
)
_EVOLVED_DETERMINISTIC_POSTURE_ERROR = (
    "Evolved deterministic execution posture is contradictory"
)


def _set_evolved_deterministic_posture(
    execution: dict,
    *,
    requested: bool,
    deterministic_algorithms: bool,
    cublas_workspace_config: str | None,
    cudnn_benchmark: bool,
) -> None:
    execution.update({
        "requested_deterministic": requested,
        "deterministic_algorithms": deterministic_algorithms,
        "cublas_workspace_config": cublas_workspace_config,
        "cudnn_benchmark": cudnn_benchmark,
    })


def _evolved_deterministic_posture_values(
    contradiction: tuple[str, object] | None,
) -> tuple[bool, str | None, bool]:
    deterministic_algorithms = True
    cublas_workspace_config: str | None = ":4096:8"
    cudnn_benchmark = False
    if contradiction == ("deterministic_algorithms", False):
        deterministic_algorithms = False
    elif contradiction == ("cublas_workspace_config", None):
        cublas_workspace_config = None
    elif contradiction == ("cudnn_benchmark", True):
        cudnn_benchmark = True
    elif contradiction is not None:  # pragma: no cover - constant owns cases.
        raise AssertionError(contradiction)
    return (
        deterministic_algorithms,
        cublas_workspace_config,
        cudnn_benchmark,
    )


def _prepare_evolved_deterministic_posture(
    monkeypatch,
    *,
    refinement_enabled: bool,
    requested: bool,
    deterministic_algorithms: bool,
    cublas_workspace_config: str | None,
    cudnn_benchmark: bool,
) -> dict:
    observation = _evolved_observation(
        checkpoint_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        parent_checkpoint_sha256="c" * 64,
        parent_sidecar_sha256="d" * 64,
        reasoning_format="thought-legacy",
        refinement_enabled=refinement_enabled,
    )
    _set_evolved_deterministic_posture(
        observation["execution"],
        requested=requested,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    monkeypatch.setattr(
        torch,
        "are_deterministic_algorithms_enabled",
        lambda: deterministic_algorithms,
    )
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", cudnn_benchmark)
    return _prepare_evolved_update_loss(observation)


def _finalize_evolved_deterministic_posture(
    *,
    refinement_enabled: bool,
    requested: bool,
    deterministic_algorithms: bool,
    cublas_workspace_config: str | None,
    cudnn_benchmark: bool,
) -> dict:
    import train_evolved_weights as evolved

    observation = _evolved_observation(
        checkpoint_sha256="a" * 64,
        tokenizer_sha256="b" * 64,
        parent_checkpoint_sha256="c" * 64,
        parent_sidecar_sha256="d" * 64,
        reasoning_format="thought-legacy",
        refinement_enabled=refinement_enabled,
    )
    prepared = _prepare_evolved_update_loss(observation)
    _set_evolved_deterministic_posture(
        prepared["execution"],
        requested=requested,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    return evolved._finalize_evolved_stage_observation(
        prepared, "a" * 64)


def _evolved_deterministic_posture_case(
    *,
    refinement_enabled: bool,
    requested: bool,
    deterministic_algorithms: bool,
    cublas_workspace_config: str | None,
    cudnn_benchmark: bool,
):
    case = _continuation_sidecar_case(
        "evolved_continuation",
        refinement_enabled=refinement_enabled,
    )
    payload, run_config, *_ = case
    observation = deepcopy(
        run_config["evolved_continuation_observation"])
    observation.pop("observation_sha256")
    _set_evolved_deterministic_posture(
        observation["execution"],
        requested=requested,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    _bind_fixture_continuation_run_config(
        run_config, "evolved_continuation", observation)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config.update({
        "evolved_continuation_observation": observation,
        "evolved_continuation_observation_sha256": observation[
            "observation_sha256"],
    })
    payload["run_config"] = run_config
    return case


def _terminal_chain_with_evolved_deterministic_posture(
    tmp_path,
    *,
    refinement_enabled: bool,
    requested: bool,
    deterministic_algorithms: bool,
    cublas_workspace_config: str | None,
    cudnn_benchmark: bool,
):
    tokenizer_path, paths = _chain(tmp_path)
    checkpoint = paths["evolved_continuation"]
    payload = torch.load(
        training_state_path(checkpoint),
        map_location="cpu",
        weights_only=True,
    )
    run_config = dict(payload["run_config"])
    observation = deepcopy(
        run_config["evolved_continuation_observation"])
    if refinement_enabled:
        _bind_evolved_preference_posture_fixture(
            run_config,
            observation,
            posture="prebuilt_manifest_bound",
            preference_inputs=[_EVOLVED_PREBUILT_DEFAULT_PREFERENCE],
        )
    _set_evolved_deterministic_posture(
        observation["execution"],
        requested=requested,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    _bind_fixture_continuation_run_config(
        run_config, "evolved_continuation", observation)
    observation.pop("observation_sha256", None)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config.update({
        "evolved_continuation_observation": observation,
        "evolved_continuation_observation_sha256": observation[
            "observation_sha256"],
    })
    save_metadata_sidecar(checkpoint, run_config)
    return tokenizer_path, paths


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    ("field", "value"), _EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS)
def test_evolved_deterministic_posture_preparation_rejects_contradiction(
    monkeypatch, refinement_enabled, field, value,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values((field, value)))
    with pytest.raises(ValueError, match="Evolved deterministic"):
        _prepare_evolved_deterministic_posture(
            monkeypatch,
            refinement_enabled=refinement_enabled,
            requested=True,
            deterministic_algorithms=deterministic_algorithms,
            cublas_workspace_config=cublas_workspace_config,
            cudnn_benchmark=cudnn_benchmark,
        )


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    ("field", "value"), _EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS)
def test_evolved_deterministic_posture_finalizer_rejects_contradiction(
    refinement_enabled, field, value,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values((field, value)))
    with pytest.raises(ValueError, match=_EVOLVED_DETERMINISTIC_POSTURE_ERROR):
        _finalize_evolved_deterministic_posture(
            refinement_enabled=refinement_enabled,
            requested=True,
            deterministic_algorithms=deterministic_algorithms,
            cublas_workspace_config=cublas_workspace_config,
            cudnn_benchmark=cudnn_benchmark,
        )


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    ("field", "value"), _EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS)
def test_evolved_deterministic_posture_run_config_rejects_contradiction(
    refinement_enabled, field, value,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values((field, value)))
    case = _evolved_deterministic_posture_case(
        refinement_enabled=refinement_enabled,
        requested=True,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    _payload, run_config, *_ = case
    with pytest.raises(ValueError, match=_EVOLVED_DETERMINISTIC_POSTURE_ERROR):
        stage_validation.validate_continuation_run_config_binding(
            "evolved_continuation",
            run_config["evolved_continuation_observation"],
            run_config,
        )


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(
    ("field", "value"), _EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS)
def test_evolved_deterministic_posture_consumer_rejects_contradiction(
    refinement_enabled, surface, field, value,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values((field, value)))
    case = _evolved_deterministic_posture_case(
        refinement_enabled=refinement_enabled,
        requested=True,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    with pytest.raises(ValueError, match=_EVOLVED_DETERMINISTIC_POSTURE_ERROR):
        _validate_continuation_fixture_surface(
            "evolved_continuation", surface, case)


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    ("field", "value"), _EVOLVED_DETERMINISTIC_POSTURE_CONTRADICTIONS)
def test_evolved_deterministic_posture_terminal_rejects_contradiction(
    tmp_path, refinement_enabled, field, value,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values((field, value)))
    tokenizer_path, paths = (
        _terminal_chain_with_evolved_deterministic_posture(
            tmp_path,
            refinement_enabled=refinement_enabled,
            requested=True,
            deterministic_algorithms=deterministic_algorithms,
            cublas_workspace_config=cublas_workspace_config,
            cudnn_benchmark=cudnn_benchmark,
        )
    )
    with pytest.raises(
        CheckpointMetadataError,
        match=_EVOLVED_DETERMINISTIC_POSTURE_ERROR,
    ):
        _validate_chain(paths, tokenizer_path)


@pytest.mark.parametrize("refinement_enabled", [False, True])
def test_evolved_deterministic_posture_lifecycle_accepts_canonical_true(
    monkeypatch, refinement_enabled,
):
    import train_evolved_weights as evolved

    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values(None))
    prepared = _prepare_evolved_deterministic_posture(
        monkeypatch,
        refinement_enabled=refinement_enabled,
        requested=True,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    finalized = evolved._finalize_evolved_stage_observation(
        prepared, "a" * 64)
    assert finalized["execution"]["requested_deterministic"] is True
    assert finalized["execution"]["deterministic_algorithms"] is True
    assert finalized["execution"]["cublas_workspace_config"] == ":4096:8"
    assert finalized["execution"]["cudnn_benchmark"] is False


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["run-config", "observation", "sidecar"])
def test_evolved_deterministic_posture_consumers_accept_canonical_true(
    refinement_enabled, surface,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values(None))
    case = _evolved_deterministic_posture_case(
        refinement_enabled=refinement_enabled,
        requested=True,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    if surface == "run-config":
        _payload, run_config, *_ = case
        evidence = stage_validation.validate_continuation_run_config_binding(
            "evolved_continuation",
            run_config["evolved_continuation_observation"],
            run_config,
        )
        assert evidence["execution_run_config_bound"] is True
        return
    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)
    assert evidence["schema"] in {
        "evolved-continuation-observation-v1",
        "metadata-only-sidecar-v1",
    }


@pytest.mark.parametrize("refinement_enabled", [False, True])
def test_evolved_deterministic_posture_terminal_accepts_canonical_true(
    tmp_path, refinement_enabled,
):
    deterministic_algorithms, cublas_workspace_config, cudnn_benchmark = (
        _evolved_deterministic_posture_values(None))
    tokenizer_path, paths = (
        _terminal_chain_with_evolved_deterministic_posture(
            tmp_path,
            refinement_enabled=refinement_enabled,
            requested=True,
            deterministic_algorithms=deterministic_algorithms,
            cublas_workspace_config=cublas_workspace_config,
            cudnn_benchmark=cudnn_benchmark,
        )
    )
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize(
    (
        "deterministic_algorithms",
        "cublas_workspace_config",
        "cudnn_benchmark",
    ),
    _EVOLVED_FALSE_REQUEST_AMBIENT_POSTURES,
)
def test_evolved_deterministic_posture_lifecycle_preserves_false_request(
    monkeypatch,
    refinement_enabled,
    deterministic_algorithms,
    cublas_workspace_config,
    cudnn_benchmark,
):
    import train_evolved_weights as evolved

    prepared = _prepare_evolved_deterministic_posture(
        monkeypatch,
        refinement_enabled=refinement_enabled,
        requested=False,
        deterministic_algorithms=deterministic_algorithms,
        cublas_workspace_config=cublas_workspace_config,
        cudnn_benchmark=cudnn_benchmark,
    )
    finalized = evolved._finalize_evolved_stage_observation(
        prepared, "a" * 64)
    execution = finalized["execution"]
    assert execution["requested_deterministic"] is False
    assert execution["deterministic_algorithms"] is deterministic_algorithms
    assert execution["cublas_workspace_config"] == cublas_workspace_config
    assert execution["cudnn_benchmark"] is cudnn_benchmark


@pytest.mark.parametrize("refinement_enabled", [False, True])
@pytest.mark.parametrize("surface", ["run-config", "observation", "sidecar"])
def test_evolved_deterministic_posture_consumers_preserve_false_request(
    refinement_enabled, surface,
):
    case = _evolved_deterministic_posture_case(
        refinement_enabled=refinement_enabled,
        requested=False,
        deterministic_algorithms=True,
        cublas_workspace_config=":16:8",
        cudnn_benchmark=True,
    )
    if surface == "run-config":
        _payload, run_config, *_ = case
        evidence = stage_validation.validate_continuation_run_config_binding(
            "evolved_continuation",
            run_config["evolved_continuation_observation"],
            run_config,
        )
        assert evidence["execution_run_config_bound"] is True
        return
    evidence = _validate_continuation_fixture_surface(
        "evolved_continuation", surface, case)
    assert evidence["schema"] in {
        "evolved-continuation-observation-v1",
        "metadata-only-sidecar-v1",
    }


@pytest.mark.parametrize("refinement_enabled", [False, True])
def test_evolved_deterministic_posture_terminal_preserves_false_request(
    tmp_path, refinement_enabled,
):
    tokenizer_path, paths = (
        _terminal_chain_with_evolved_deterministic_posture(
            tmp_path,
            refinement_enabled=refinement_enabled,
            requested=False,
            deterministic_algorithms=True,
            cublas_workspace_config=":16:8",
            cudnn_benchmark=True,
        )
    )
    evidence = _validate_chain(paths, tokenizer_path)
    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
