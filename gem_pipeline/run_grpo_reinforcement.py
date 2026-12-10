"""Real GRPO reinforcement phase for the strict-C policy.

Replaces the former mock (hardcoded candidates + commented-out optimisation) with a
genuine loop:

    real autoregressive rollouts  (model.generate, sampled for diversity)
      -> decode + parse the C completion
      -> VerificationReward         (the real 4-layer GCC gate -> scalar)
      -> per-action sequence logprobs under the current policy
      -> GRPOLoss (group-relative advantages) -> backward -> optimizer.step()

The reward function is injected (`reward_fn`) so the gradient machinery can be unit
tested without invoking GCC, while `main()` wires the real `VerificationReward`.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import pickle
import sys
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
# Order matters: BOTH gem_pipeline and strict_c_pipeline ship a top-level main.py.
# gem_pipeline must win for `main`/`tokenizer`, so insert it LAST (highest priority).
# strict_c_pipeline only provides `src.*` (gem has no `src`), so it resolves from the
# lower-priority entry regardless of import order.
sys.path.insert(0, os.path.join(_REPO, "strict_c_pipeline"))  # strict_c_pipeline: src.*
sys.path.insert(0, _HERE)                                     # gem_pipeline: main, tokenizer

from main import (                                            # noqa: E402
    create_train_from_scratch_trainer, TrainingRunConfig, GRPOLoss,
    gather_token_logprobs, masked_sum,
)
from tokenizer import ReasoningTokenizer                      # noqa: E402
from reasoning_envelope import (                              # noqa: E402
    normalize_reasoning_format,
    prompt_with_reasoning_seed,
    reasoning_format_from_run_config,
    split_seeded_reasoning_completion,
)
from grpo_prompt_contract import (                            # noqa: E402
    GRPO_POLICY_LOSS_REPLAY_CONTRACT,
    GRPO_SCHEDULE_ALGORITHM,
    GRPO_REWARD_REPLAY_CONTRACT,
    GRPO_STAGE_OBSERVATION_SCHEMA,
    MAX_GRPO_CANDIDATES,
    MAX_GRPO_SCHEDULE_SEED,
    canonical_grpo_single_step_policy_loss,
    canonical_grpo_teacher_correctness_metrics,
    canonical_grpo_instruction,
    canonical_grpo_prompt,
    grpo_schedule_slot_count,
    normalize_grpo_candidate_material,
    normalize_grpo_candidate_completion_material,
    normalize_grpo_candidate_token_material,
    normalize_grpo_rollout_token_material,
    normalize_grpo_teacher_oracle_material,
    replay_grpo_teacher_correctness_rewards,
    replay_grpo_topic_schedule,
    require_bounded_grpo_text,
    require_bounded_grpo_teacher_testbench,
    require_canonical_grpo_teacher_profile,
    require_grpo_schedule_seed,
    validate_grpo_teacher_correctness_update,
    validate_grpo_schedule_slots,
    validate_grpo_prompt_pool_topics,
)
from train_scaled import (                                   # noqa: E402
    _assert_final_published_checkpoint_pair_matches,
    _atomic_torch_save_pair_with_sha256,
    _checkpoint_pair_finalization_rollback,
)
from checkpoint_metadata import (                            # noqa: E402
    CheckpointMetadataError,
    CheckpointParentLineage,
    METADATA_ONLY_SIDECAR_SCHEMA,
    architecture_run_config,
    load_checkpoint_consumer_bundle,
    require_canonical_checkpoint_pair_namespace,
    save_metadata_sidecar,
)
from grpo_parameter_transition import (                      # noqa: E402
    canonical_grpo_parameter_state_transition,
)
from stage_observation_validation import (                   # noqa: E402
    validate_continuation_execution_seed_binding,
    validate_finalized_continuation_stage_observation,
)

# A reward function maps a batch of candidate {"code","testbench"} dicts to scalar rewards.
RewardFn = Callable[[List[Dict[str, str]]], List[float]]
TeacherOracle = Tuple[str, List[Tuple[str, bool]]]


def _require_grpo_parameter_nonidentity(
    parent_state: Mapping[str, object],
    output_state: Mapping[str, object],
) -> dict[str, Any]:
    """Fail closed unless a recorded GRPO run changed its model endpoint."""
    return canonical_grpo_parameter_state_transition(
        parent_state,
        output_state,
        label="GRPO producer parameter transition",
    )


def _require_staged_grpo_parameter_nonidentity(
    parent_state: Mapping[str, object],
    staged_checkpoint: BinaryIO,
) -> dict[str, Any]:
    """Validate the exact serialized GRPO endpoint before publication."""
    try:
        staged_checkpoint.seek(0)
        output_state = torch.load(
            staged_checkpoint,
            map_location="cpu",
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
        raise ValueError(
            f"GRPO producer staged checkpoint could not be loaded safely: {exc}"
        ) from exc
    if not isinstance(output_state, Mapping):
        raise ValueError(
            "GRPO producer staged checkpoint must contain a model state-dict "
            "mapping"
        )
    return canonical_grpo_parameter_state_transition(
        parent_state,
        output_state,
        label="GRPO producer staged checkpoint parameter transition",
    )


PROMPT_TEMPLATE = "Write strict ISO C11 for: {topic}\n<think>\n"
# H-1: with a teacher oracle, PIN the canonical signature in the prompt so every candidate in the
# group implements the SAME interface the one teacher test calls (fixed-signature-per-prompt -> a
# constant group yardstick, which is what makes GRPO's group-relative advantage a valid variance
# reduction; per-candidate signatures would leak test-difficulty into the advantage).
SIGNATURE_PROMPT_TEMPLATE = "Write strict ISO C11 implementing `{signature}` for: {topic}\n<think>\n"


def _canonical_json_sha256(value: object) -> str:
    """Hash one finite canonical-JSON value without writing scratch bytes."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("GRPO observation must be finite canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _finite_float(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _candidate_observation(
    candidates: List[Dict[str, Any]],
    *,
    prompt: object,
    tokenizer: object,
    seq_len: object,
    max_new_tokens: object,
) -> dict[str, Any]:
    candidate_rows: list[dict[str, object]] = []
    candidate_completions: list[object] = []
    candidate_reasoning_closed: list[object] = []
    candidate_token_ids: list[object] = []
    candidate_prompt_token_ids: list[object] = []
    candidate_eos_terminated: list[bool] = []
    eos_id = getattr(tokenizer, "eos_id", None)
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise ValueError(f"GRPO candidate {index} must be a mapping")
        candidate_rows.append({
            "code": candidate.get("code"),
            "testbench": candidate.get("testbench"),
        })
        candidate_completions.append(candidate.get("decoded_completion"))
        candidate_reasoning_closed.append(candidate.get("reasoning_closed"))
        token_ids = candidate.get("candidate_token_ids")
        candidate_token_ids.append(token_ids)
        candidate_prompt_token_ids.append(candidate.get("prompt_token_ids"))
        candidate_eos_terminated.append(
            isinstance(token_ids, list)
            and bool(token_ids)
            and token_ids[-1] == eos_id
        )
    if not candidate_prompt_token_ids:
        raise ValueError("GRPO rollout requires prompt-token witnesses")
    prompt_token_ids = candidate_prompt_token_ids[0]
    if not isinstance(prompt_token_ids, list):
        raise ValueError("GRPO candidate 0 prompt_token_ids must be a list")
    for index, candidate_prompt_ids in enumerate(
        candidate_prompt_token_ids[1:], start=1,
    ):
        if candidate_prompt_ids != prompt_token_ids:
            raise ValueError(
                f"GRPO candidate {index} prompt_token_ids do not match the "
                "shared rollout prompt")
    material = normalize_grpo_rollout_token_material(
        prompt=prompt,
        prompt_token_ids=prompt_token_ids,
        candidate_token_ids=candidate_token_ids,
        candidate_eos_terminated=candidate_eos_terminated,
        candidate_completions=candidate_completions,
        candidate_rows=candidate_rows,
        candidate_reasoning_closed=candidate_reasoning_closed,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        label="GRPO rollout",
    )
    return {
        key: material[key]
        for key in (
            "candidate_rows",
            "candidate_count",
            "candidate_sha256",
            "candidate_batch_sha256",
            "candidate_completions",
            "candidate_completion_sha256",
            "candidate_completion_batch_sha256",
            "candidate_reasoning_closed",
            "candidate_token_ids",
            "candidate_token_sha256",
            "candidate_token_batch_sha256",
            "candidate_eos_terminated",
            "prompt_token_ids",
            "prompt_token_count",
            "prompt_token_sha256",
            "rollout_input_sha256",
            "rollout_input_batch_sha256",
            "action_mask_sha256",
            "action_mask_batch_sha256",
            "rollout_width",
            "action_mask_true_count",
        )
    }


def _grading_tests_sha256(
    tests: List[Tuple[str, bool]] | None,
) -> str | None:
    if tests is None:
        return None
    rows = [
        {"testbench": testbench, "discriminating": discriminating}
        for testbench, discriminating in tests
    ]
    return _canonical_json_sha256(rows)


def _teacher_observation(teacher: object) -> dict[str, Any]:
    """Detach non-secret teacher labels without claiming service identity."""
    model_name = getattr(teacher, "model_name", None)
    base_url = getattr(teacher, "base_url", None)
    max_tokens = getattr(teacher, "max_tokens", None)
    reasoning_effort = getattr(teacher, "reasoning_effort", None)
    samples_per_call = getattr(teacher, "samples_per_call", None)
    teacher_profile = getattr(teacher, "teacher_profile", None)
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("GRPO teacher telemetry model label must be nonempty")
    if not isinstance(base_url, str) or not base_url:
        raise ValueError("GRPO teacher base_url must be nonempty")
    parsed_url = urlsplit(base_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(
            "GRPO teacher base_url must be HTTP(S) without credentials, "
            "query, or fragment")
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        raise ValueError("GRPO teacher max_tokens must be a positive integer")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort
    ):
        raise ValueError(
            "GRPO teacher reasoning_effort must be null or nonempty text")
    if (
        isinstance(samples_per_call, bool)
        or not isinstance(samples_per_call, int)
        or samples_per_call < 1
    ):
        raise ValueError(
            "GRPO teacher samples_per_call must be a positive integer")
    teacher_profile = require_canonical_grpo_teacher_profile(teacher_profile)
    return {
        "telemetry_model_label": model_name,
        "base_url": base_url,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "samples_per_call": samples_per_call,
        "teacher_profile": teacher_profile,
        "api_key_recorded": False,
        "service_identity_attested": False,
    }


def _prompt_pool_observation(prompts: List[str]) -> dict[str, Any]:
    topics = validate_grpo_prompt_pool_topics(prompts)
    return {
        "count": len(topics),
        "sha256": _canonical_json_sha256(topics),
        "topics": topics,
    }


def _normalize_grpo_update_observations(
    history: List[Dict[str, object]],
    *,
    reasoning_format: object,
    tokenizer: object | None = None,
    max_new_tokens: object = None,
    seq_len: object = None,
    reward_replayer: object = None,
) -> list[dict[str, Any]]:
    """Normalize successful updates before any checkpoint is published."""
    if not isinstance(history, list) or not history:
        raise ValueError("GRPO observation requires a nonempty update history")
    normalized: list[dict[str, Any]] = []
    reserved = {
        "epoch",
        "topic",
        "teacher_signature",
        "teacher_oracle_tests",
        "prompt",
        "prompt_sha256",
        "teacher_oracle_sha256",
        "grading_tests_sha256",
        "oracle_test_count",
        "candidate_rows",
        "candidate_count",
        "candidate_sha256",
        "candidate_batch_sha256",
        "candidate_completions",
        "candidate_completion_sha256",
        "candidate_completion_batch_sha256",
        "candidate_reasoning_closed",
        "candidate_token_ids",
        "candidate_token_sha256",
        "candidate_token_batch_sha256",
        "candidate_eos_terminated",
        "prompt_token_ids",
        "prompt_token_count",
        "prompt_token_sha256",
        "rollout_input_sha256",
        "rollout_input_batch_sha256",
        "action_mask_sha256",
        "action_mask_batch_sha256",
        "rollout_width",
        "action_mask_true_count",
        "reward_mode",
        "loss",
        "policy_loss",
        "rewards",
        "blend_weight",
    }
    token_replay_enabled = any(
        value is not None for value in (tokenizer, max_new_tokens, seq_len))
    if token_replay_enabled and any(
        value is None for value in (tokenizer, max_new_tokens, seq_len)
    ):
        raise ValueError(
            "GRPO rollout token replay requires tokenizer, max_new_tokens, "
            "and seq_len")
    for index, raw in enumerate(history):
        if not isinstance(raw, Mapping):
            raise ValueError(f"GRPO update {index} must be a mapping")
        epoch = raw.get("epoch")
        topic = raw.get("topic")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"GRPO update {index} epoch must be nonnegative")
        topic = require_bounded_grpo_text(
            topic, f"GRPO update {index} topic")
        teacher_signature = require_bounded_grpo_text(
            raw.get("teacher_signature"),
            f"GRPO update {index} teacher_signature",
        )
        prompt = raw.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"GRPO update {index} prompt must be text")
        prompt_sha256 = _require_sha256(
            raw.get("prompt_sha256"),
            f"GRPO update {index} prompt_sha256",
        )
        if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != prompt_sha256:
            raise ValueError(
                f"GRPO update {index} prompt_sha256 does not match prompt bytes")
        if prompt != canonical_grpo_prompt(
            topic, teacher_signature, reasoning_format,
        ):
            raise ValueError(
                f"GRPO update {index} prompt does not match canonical projection")
        teacher_material = normalize_grpo_teacher_oracle_material(
            teacher_signature=teacher_signature,
            teacher_oracle_tests=raw.get("teacher_oracle_tests"),
            label=f"GRPO update {index}",
        )
        teacher_oracle_sha256 = _require_sha256(
            raw.get("teacher_oracle_sha256"),
            f"GRPO update {index} teacher_oracle_sha256",
        )
        if teacher_oracle_sha256 != teacher_material[
            "teacher_oracle_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} teacher-oracle digest replay mismatch")
        grading_tests_sha256 = _require_sha256(
            raw.get("grading_tests_sha256"),
            f"GRPO update {index} grading_tests_sha256",
        )
        if grading_tests_sha256 != teacher_material[
            "grading_tests_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} grading-test digest replay mismatch")
        oracle_test_count = raw.get("oracle_test_count")
        if (
            isinstance(oracle_test_count, bool)
            or not isinstance(oracle_test_count, int)
            or oracle_test_count < 1
        ):
            raise ValueError(
                f"GRPO update {index} oracle_test_count must be positive")
        if oracle_test_count != teacher_material["oracle_test_count"]:
            raise ValueError(
                f"GRPO update {index} grading-test count replay mismatch")
        if token_replay_enabled:
            assert tokenizer is not None
            candidate_material = normalize_grpo_rollout_token_material(
                prompt=prompt,
                prompt_token_ids=raw.get("prompt_token_ids"),
                candidate_token_ids=raw.get("candidate_token_ids"),
                candidate_eos_terminated=raw.get(
                    "candidate_eos_terminated"),
                candidate_completions=raw.get("candidate_completions"),
                candidate_rows=raw.get("candidate_rows"),
                candidate_reasoning_closed=raw.get(
                    "candidate_reasoning_closed"),
                tokenizer=tokenizer,
                seq_len=seq_len,
                max_new_tokens=max_new_tokens,
                label=f"GRPO update {index}",
            )
        else:
            candidate_material = normalize_grpo_candidate_completion_material(
                candidate_completions=raw.get("candidate_completions"),
                candidate_rows=raw.get("candidate_rows"),
                candidate_reasoning_closed=raw.get(
                    "candidate_reasoning_closed"),
                label=f"GRPO update {index}",
            )
        candidate_count = raw.get("candidate_count")
        if (
            isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or not 2 <= candidate_count <= MAX_GRPO_CANDIDATES
        ):
            raise ValueError(
                f"GRPO update {index} candidate_count must be from 2 to "
                f"{MAX_GRPO_CANDIDATES}")
        if candidate_count != candidate_material["candidate_count"]:
            raise ValueError(
                f"GRPO update {index} candidate count replay mismatch")
        candidate_sha256 = raw.get("candidate_sha256")
        if not isinstance(candidate_sha256, list):
            raise ValueError(
                f"GRPO update {index} candidate_sha256 must be a list")
        normalized_candidate_digests = [
            _require_sha256(
                digest,
                f"GRPO update {index} candidate_sha256[{candidate_index}]",
            )
            for candidate_index, digest in enumerate(candidate_sha256)
        ]
        if normalized_candidate_digests != candidate_material[
            "candidate_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} candidate digest replay mismatch")
        candidate_batch_sha256 = _require_sha256(
            raw.get("candidate_batch_sha256"),
            f"GRPO update {index} candidate_batch_sha256",
        )
        if candidate_batch_sha256 != candidate_material[
            "candidate_batch_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} candidate batch replay mismatch")
        candidate_completion_sha256 = raw.get(
            "candidate_completion_sha256")
        if not isinstance(candidate_completion_sha256, list):
            raise ValueError(
                f"GRPO update {index} candidate_completion_sha256 must be "
                "a list")
        normalized_completion_digests = [
            _require_sha256(
                digest,
                f"GRPO update {index} candidate_completion_sha256["
                f"{candidate_index}]",
            )
            for candidate_index, digest in enumerate(
                candidate_completion_sha256)
        ]
        if normalized_completion_digests != candidate_material[
            "candidate_completion_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} candidate completion digest replay "
                "mismatch")
        candidate_completion_batch_sha256 = _require_sha256(
            raw.get("candidate_completion_batch_sha256"),
            f"GRPO update {index} candidate_completion_batch_sha256",
        )
        if candidate_completion_batch_sha256 != candidate_material[
            "candidate_completion_batch_sha256"
        ]:
            raise ValueError(
                f"GRPO update {index} candidate completion batch replay "
                "mismatch")
        if token_replay_enabled:
            candidate_token_sha256 = raw.get("candidate_token_sha256")
            if not isinstance(candidate_token_sha256, list):
                raise ValueError(
                    f"GRPO update {index} candidate_token_sha256 must be "
                    "a list")
            normalized_token_digests = [
                _require_sha256(
                    digest,
                    f"GRPO update {index} candidate_token_sha256["
                    f"{candidate_index}]",
                )
                for candidate_index, digest in enumerate(
                    candidate_token_sha256)
            ]
            if normalized_token_digests != candidate_material[
                "candidate_token_sha256"
            ]:
                raise ValueError(
                    f"GRPO update {index} candidate token digest replay "
                    "mismatch")
            candidate_token_batch_sha256 = _require_sha256(
                raw.get("candidate_token_batch_sha256"),
                f"GRPO update {index} candidate_token_batch_sha256",
            )
            if candidate_token_batch_sha256 != candidate_material[
                "candidate_token_batch_sha256"
            ]:
                raise ValueError(
                    f"GRPO update {index} candidate token batch replay "
                    "mismatch")
            prompt_token_count = raw.get("prompt_token_count")
            if (
                isinstance(prompt_token_count, bool)
                or not isinstance(prompt_token_count, int)
                or prompt_token_count < 1
            ):
                raise ValueError(
                    f"GRPO update {index} prompt_token_count must be a "
                    "positive integer")
            if prompt_token_count != candidate_material["prompt_token_count"]:
                raise ValueError(
                    f"GRPO update {index} prompt token count replay mismatch")
            prompt_token_sha256 = _require_sha256(
                raw.get("prompt_token_sha256"),
                f"GRPO update {index} prompt_token_sha256",
            )
            if prompt_token_sha256 != candidate_material[
                "prompt_token_sha256"
            ]:
                raise ValueError(
                    f"GRPO update {index} prompt token digest replay mismatch")
            for field, field_label in (
                ("rollout_input_sha256", "rollout input"),
                ("action_mask_sha256", "action mask"),
            ):
                digests = raw.get(field)
                if not isinstance(digests, list):
                    raise ValueError(
                        f"GRPO update {index} {field} must be a list")
                normalized_digests = [
                    _require_sha256(
                        digest,
                        f"GRPO update {index} {field}[{row_index}]",
                    )
                    for row_index, digest in enumerate(digests)
                ]
                if normalized_digests != candidate_material[field]:
                    raise ValueError(
                        f"GRPO update {index} {field_label} row digest "
                        "replay mismatch")
            for field, field_label in (
                ("rollout_input_batch_sha256", "rollout input batch"),
                ("action_mask_batch_sha256", "action mask batch"),
            ):
                digest = _require_sha256(
                    raw.get(field), f"GRPO update {index} {field}")
                if digest != candidate_material[field]:
                    raise ValueError(
                        f"GRPO update {index} {field_label} replay mismatch")
            for field, field_label in (
                ("rollout_width", "rollout width"),
                ("action_mask_true_count", "action-mask true count"),
            ):
                value = raw.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 1
                ):
                    raise ValueError(
                        f"GRPO update {index} {field} must be a positive "
                        "integer")
                if value != candidate_material[field]:
                    raise ValueError(
                        f"GRPO update {index} {field_label} replay mismatch")
        metrics: dict[object, object] = {}
        for key, value in raw.items():
            if key in reserved:
                continue
            metrics[key] = value
        reward_replay = replay_grpo_teacher_correctness_rewards(
            candidate_rows=candidate_material["candidate_rows"],
            teacher_signature=teacher_signature,
            teacher_oracle_tests=teacher_material["teacher_oracle_tests"],
            rewards=raw.get("rewards"),
            reward_replayer=reward_replayer,
            label=f"GRPO update {index}",
        )
        update_semantics = validate_grpo_teacher_correctness_update(
            reward_mode=raw.get("reward_mode"),
            rewards=reward_replay["replayed_rewards"],
            candidate_count=candidate_count,
            blend_weight=raw.get("blend_weight"),
            metrics=metrics,
            label=f"GRPO update {index}",
        )
        normalized_update = {
            "index": index,
            "epoch": epoch,
            "topic": topic,
            "teacher_signature": teacher_signature,
            "teacher_oracle_tests": teacher_material[
                "teacher_oracle_tests"],
            "prompt_sha256": prompt_sha256,
            "teacher_oracle_sha256": teacher_oracle_sha256,
            "grading_tests_sha256": grading_tests_sha256,
            "oracle_test_count": oracle_test_count,
            "candidate_rows": candidate_material["candidate_rows"],
            "candidate_count": candidate_material["candidate_count"],
            "candidate_sha256": candidate_material["candidate_sha256"],
            "candidate_batch_sha256": candidate_material[
                "candidate_batch_sha256"],
            "candidate_completions": candidate_material[
                "candidate_completions"],
            "candidate_completion_sha256": candidate_material[
                "candidate_completion_sha256"],
            "candidate_completion_batch_sha256": candidate_material[
                "candidate_completion_batch_sha256"],
            "candidate_reasoning_closed": candidate_material[
                "candidate_reasoning_closed"],
            "reward_mode": "teacher_correctness",
            "rewards": update_semantics["rewards"],
            "blend_weight": update_semantics["blend_weight"],
            "metrics": update_semantics["metrics"],
        }
        if token_replay_enabled:
            normalized_update["policy_loss"] = (
                canonical_grpo_single_step_policy_loss(
                    update_semantics["rewards"],
                    prompt_token_count=candidate_material[
                        "prompt_token_count"],
                    candidate_token_ids=candidate_material[
                        "candidate_token_ids"],
                    rollout_width=candidate_material["rollout_width"],
                )
            )
            normalized_update.update({
                "candidate_token_ids": candidate_material[
                    "candidate_token_ids"],
                "candidate_token_sha256": candidate_material[
                    "candidate_token_sha256"],
                "candidate_token_batch_sha256": candidate_material[
                    "candidate_token_batch_sha256"],
                "candidate_eos_terminated": candidate_material[
                    "candidate_eos_terminated"],
                "prompt_token_ids": candidate_material[
                    "prompt_token_ids"],
                "prompt_token_count": candidate_material[
                    "prompt_token_count"],
                "prompt_token_sha256": candidate_material[
                    "prompt_token_sha256"],
                "rollout_input_sha256": candidate_material[
                    "rollout_input_sha256"],
                "rollout_input_batch_sha256": candidate_material[
                    "rollout_input_batch_sha256"],
                "action_mask_sha256": candidate_material[
                    "action_mask_sha256"],
                "action_mask_batch_sha256": candidate_material[
                    "action_mask_batch_sha256"],
                "rollout_width": candidate_material["rollout_width"],
                "action_mask_true_count": candidate_material[
                    "action_mask_true_count"],
            })
        else:
            # Historical material-normalizer tests may exercise pre-token
            # projections in isolation. Such output is not admissible as a
            # V32 stage observation; retain its legacy diagnostic scalar only
            # on this noncanonical path.
            normalized_update["loss"] = _finite_float(
                raw.get("loss"), f"GRPO update {index} loss")
        normalized.append(normalized_update)
    return normalized


def _prepare_grpo_stage_observation(
    *,
    updates: list[dict[str, Any]],
    schedule_slots: list[dict[str, object]],
    prompt_pool: dict[str, Any],
    teacher: dict[str, Any],
    seed: int,
    epochs: int,
    topics_per_epoch: int,
    group_size: int,
    max_new_tokens: int,
    seq_len: int,
    lr: float,
    strict_only: bool,
    reasoning_format: object,
    device: torch.device,
    parent_checkpoint_sha256: str,
    parent_sidecar_sha256: str,
    tokenizer_sha256: str,
) -> dict[str, Any]:
    seed = require_grpo_schedule_seed(seed)
    prompt_topics = validate_grpo_prompt_pool_topics(
        prompt_pool.get("topics"))
    normalized_schedule_slots = validate_grpo_schedule_slots(
        schedule_slots,
        topics=prompt_topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=GRPO_SCHEDULE_ALGORITHM,
        updates=updates,
    )
    observation = {
        "schema": GRPO_STAGE_OBSERVATION_SCHEMA,
        "stage": "grpo",
        "parent": {
            "checkpoint_sha256": _require_sha256(
                parent_checkpoint_sha256, "GRPO parent checkpoint digest"),
            "sidecar_sha256": _require_sha256(
                parent_sidecar_sha256, "GRPO parent sidecar digest"),
        },
        "tokenizer_sha256": _require_sha256(
            tokenizer_sha256, "GRPO tokenizer digest"),
        "reasoning_format": normalize_reasoning_format(reasoning_format),
        "prompt_pool": prompt_pool,
        "execution": {
            "seed": seed,
            "schedule_algorithm": GRPO_SCHEDULE_ALGORITHM,
            "torch_seed": seed,
            "epochs": epochs,
            "topics_per_epoch": topics_per_epoch,
            "group_size": group_size,
            "max_new_tokens": max_new_tokens,
            "seq_len": seq_len,
            "temperature": 1.0,
            "top_k": 50,
            "device": str(device),
            "python_version": sys.version.split()[0],
            "torch_version": str(torch.__version__),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        },
        "optimizer": {
            "name": "AdamW",
            "lr": _finite_float(lr, "GRPO learning rate"),
        },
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
            "strict_only": bool(strict_only),
            "container_mode": True,
            "require_distinct_outputs": True,
            "outcome_replay_contract": GRPO_REWARD_REPLAY_CONTRACT,
            "infrastructure_fail_closed": True,
        },
        "teacher": teacher,
        "update_count": len(updates),
        "updates": updates,
        "updates_sha256": _canonical_json_sha256(updates),
        "schedule_slot_count": len(normalized_schedule_slots),
        "schedule_slots": normalized_schedule_slots,
        "schedule_slots_sha256": _canonical_json_sha256(
            normalized_schedule_slots),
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
    }
    _canonical_json_sha256(observation)
    return observation


def _finalize_grpo_stage_observation(
    prepared: Mapping[str, Any],
    checkpoint_sha256: str,
    *,
    tokenizer: ReasoningTokenizer,
    reward_replayer: object,
) -> dict[str, Any]:
    observation = dict(prepared)
    validate_continuation_execution_seed_binding(
        observation.get("execution"),
        label="GRPO",
        maximum=MAX_GRPO_SCHEDULE_SEED,
    )
    observation["checkpoint_sha256"] = _require_sha256(
        checkpoint_sha256, "GRPO output checkpoint digest")
    observation["observation_sha256"] = _canonical_json_sha256(observation)
    validate_finalized_continuation_stage_observation(
        "grpo",
        observation,
        tokenizer=tokenizer,
        grpo_reward_replayer=reward_replayer,
    )
    return observation


def format_reasoning_prompt(
    topic: str,
    tokenizer: ReasoningTokenizer,
    *,
    signature: str | None = None,
    reasoning_format: object = None,
) -> str:
    """Build the canonical prompt, retaining legacy checkpoint compatibility."""
    if signature is None:
        return prompt_with_reasoning_seed(
            f"Write strict ISO C11 for: {topic}",
            tokenizer,
            reasoning_format,
        )
    bounded_topic = require_bounded_grpo_text(topic, "GRPO prompt topic")
    bounded_signature = require_bounded_grpo_text(
        signature, "GRPO prompt teacher_signature")
    prompt = prompt_with_reasoning_seed(
        canonical_grpo_instruction(bounded_topic, bounded_signature),
        tokenizer,
        reasoning_format,
    )
    if prompt != canonical_grpo_prompt(
        bounded_topic, bounded_signature, reasoning_format,
    ):
        raise RuntimeError("GRPO canonical prompt helpers disagree")
    return prompt


def _refuse_checkpoint_overwrite(path, overwrite=False):
    """Guard named GEM artifacts from accidental clobber."""
    if os.path.exists(path) and not overwrite:
        raise SystemExit(
            f"ERROR: output checkpoint already exists at {path}. Refusing to "
            f"overwrite another GEM artifact; pass --overwrite to replace it "
            f"intentionally, or choose a different --out path.")


def build_teacher_oracle(teacher, verifier, topic: str) -> Optional[TeacherOracle]:
    """H-1 per-prompt oracle: a canonical function signature + DECORRELATED, discrimination-gated
    teacher tests, so the GRPO reward measures CORRECTNESS (does the code satisfy an independent spec
    test) instead of mere compile-cleanliness. Returns ``(signature, [(testbench, discriminating),
    ...])`` or ``None`` if no signature could be established (skip the topic). The teacher writes the
    tests body-blind from the spec; two DIFFERENT derivations (variant 0/1) catch a SYSTEMATIC teacher
    misread, not just nondeterminism. Async teacher calls run via ``asyncio.run`` (one set per prompt)."""
    import asyncio
    from src.verification.engine import extract_signatures
    try:
        truth = asyncio.run(teacher.generate_quadruplet(topic))
    except Exception:
        return None
    sigs = extract_signatures(truth.get("code", ""))
    if not sigs:
        return None
    signature = sigs[-1]
    instruction = truth.get("instruction") or f"Implement {signature} for: {topic}"
    raw = [truth.get("testbench", "")]                       # variant-0 derivation (teacher's own test)
    try:
        raw.append(asyncio.run(teacher.generate_testbench(topic, instruction, signature, variant=1)))
    except Exception:
        pass                                                 # decorrelated test optional; min() handles it
    tests = []
    for tb in raw:
        if isinstance(tb, str) and tb.strip():
            try:
                tb = require_bounded_grpo_teacher_testbench(
                    tb, "GRPO teacher-oracle testbench")
            except ValueError:
                continue
            disc = verifier.verify_testbench_discriminates(truth.get("code", ""), tb)
            tests.append((tb, bool(disc.get("conclusive") and disc.get("discriminates"))))
    return signature, tests



def build_rollout_batch(model, tokenizer, prompt: str, *, group_size: int,
                        max_new_tokens: int, seq_len: int, temperature: float,
                        top_k: int, device) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Sample `group_size` real completions for `prompt` (no grad during sampling).

    Returns padded full sequences [G, T], an action mask [G, T] (True only on the
    *generated* tokens), and the parsed candidates for reward scoring."""
    # codex LOW-MED: build_rollout_batch is a PUBLIC helper (called directly, incl. by tests), so enforce the
    # full rollout-config contract here too -- a direct caller otherwise gets a raw max()/Torch error
    # (group_size=0), a degenerate one-sample rollout (group_size=1, invalid for group-relative advantage), or a
    # zero-action batch (max_new_tokens<1). The isinstance guards also catch float/bool that grpo_step`s looser
    # `< 2` / `< 1` checks pass; grpo_step keeps its own checks for earlier diagnostics on its path.
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError(f"build_rollout_batch needs group_size >= 2 (int), got {group_size!r}")
    if group_size > MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"build_rollout_batch needs group_size <= {MAX_GRPO_CANDIDATES}, "
            f"got {group_size!r}")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"build_rollout_batch needs max_new_tokens >= 1 (int), got {max_new_tokens!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        # codex MED: seq_len slices the prompt (`encode(prompt)[:seq_len]`). None -> whole prompt (no
        # truncation); True -> 1 (one-token prompt); -1 -> drops the last token; 0 -> raw reshape crash. Each
        # SILENTLY changes the rollout context the policy samples from while preserving a normal-looking update
        # -> reported GRPO metrics become incomparable to the configured experiment. Enforce a positive int.
        raise ValueError(f"build_rollout_batch needs seq_len to be a positive int, got {seq_len!r}")
    # codex/c-strict: the sampling controls too. temperature divides logits in generate (`logits / max(temp,
    # 1e-6)` clamps the LOWER bound, so <=0 is intentional near-greedy -- but NaN -> NaN logits, inf -> uniform);
    # top_k feeds torch.topk (top_k<1 or >vocab -> RuntimeError). Require finite temperature + positive-int top_k.
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
        raise ValueError(f"build_rollout_batch needs a finite numeric temperature, got {temperature!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= tokenizer.vocab_size):
        # codex: top_k feeds torch.topk(logits[:vocab], top_k) -> top_k>vocab is a RuntimeError (k out of range),
        # not just <1. Bound the full [1, vocab] domain at the helper.
        raise ValueError(f"build_rollout_batch needs top_k in [1, vocab={tokenizer.vocab_size}] (int), "
                         f"got {top_k!r}")
    encoded_prompt = tokenizer.encode(prompt)
    if not isinstance(encoded_prompt, list):
        raise ValueError(
            "build_rollout_batch: tokenizer.encode must return a list")
    prompt_ids = encoded_prompt[:seq_len]
    if not prompt_ids:
        # codex LOW-MED: an empty prompt (or one encoding to 0 tokens) -> empty base tensor -> reshape crash,
        # the same empty-input class as seq_len=0. Fail with a clean boundary error instead.
        raise ValueError("build_rollout_batch: prompt encoded to 0 tokens; need a non-empty prompt.")
    for token_index, token_id in enumerate(prompt_ids):
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(
                "build_rollout_batch: prompt token "
                f"{token_index} must be a non-boolean integer")
        if not 0 <= token_id < tokenizer.vocab_size:
            raise ValueError(
                "build_rollout_batch: prompt token "
                f"{token_index}={token_id} is outside tokenizer vocabulary")
    p_len = len(prompt_ids)
    base = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(group_size, 1)

    seqs: List[List[int]] = []
    comp_lens: List[int] = []
    candidates: List[Dict[str, Any]] = []
    with torch.no_grad():
        gen = model.generate(base, max_new_tokens=max_new_tokens, eos_id=tokenizer.eos_id,
                             temperature=temperature, top_k=top_k, greedy=False)
        for row in range(group_size):
            full = gen[row].tolist()
            if len(full) < p_len or full[:p_len] != prompt_ids:
                raise ValueError(
                    f"build_rollout_batch: generated prompt prefix mismatch "
                    f"at row {row}")
            completion = full[p_len:]
            effective_len = len(completion)
            # Truncate at EOS before decoding so the special token is not rendered as a
            # literal "<eos>" into the code (which would be a syntax error).
            if tokenizer.eos_id in completion:
                eos_pos = completion.index(tokenizer.eos_id)
                effective_len = eos_pos + 1
                completion = completion[:eos_pos]
            seqs.append(full[:p_len + effective_len])
            comp_lens.append(effective_len)
            text = tokenizer.decode(completion)
            # The prompt already contains the opening reasoning delimiter. A
            # completion without either supported close is truncated reasoning,
            # not code, and must never earn verifier reward.
            _reasoning, code, closed = (
                split_seeded_reasoning_completion(text))
            candidates.append({
                "code": code.strip(),
                "testbench": "",
                "reasoning_closed": bool(closed),
                "decoded_completion": text,
                "prompt_token_ids": list(prompt_ids),
                "candidate_token_ids": full[
                    p_len:p_len + effective_len],
            })

    width = max(len(s) for s in seqs)
    pad = tokenizer.pad_id
    input_ids = torch.full((group_size, width), pad, dtype=torch.long)
    action_mask = torch.zeros((group_size, width), dtype=torch.bool)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        action_mask[i, p_len : p_len + comp_lens[i]] = True
    return input_ids.to(device), action_mask.to(device), candidates


def action_logprobs(model, input_ids: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """Per-token logprob of the action (generated) tokens under the current policy.

    Causal alignment: logits at position t predict token t+1, so we shift before
    gathering. Returns [G, T-1]."""
    logits = model(input_ids)                                # [G, T, V]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    token_logps = gather_token_logprobs(shift_logits, shift_labels)   # [G, T-1]
    return token_logps


def sigmoid(x: float) -> float:
    # overflow-safe (codex LOW-MED): math.exp(-x) raises OverflowError for x < -709 (reachable via a large
    # finite RewardScheduler k * (rate - threshold)); the sigmoid saturates to 0 there anyway. Large positive x
    # underflows exp(-x) to 0.0 cleanly -> 1.0, so only the negative tail needs the guard.
    if x < -709.0:
        return 0.0
    return 1 / (1 + math.exp(-x))

class RewardScheduler:
    """Sigmoid-based scheduler for transitioning from shaped to binary rewards."""
    def __init__(self, threshold: float = 0.5, k: float = 10.0):
        # codex MED: threshold is a success RATE -> finite [0,1] (out-of-range inverts/pins the shaped<->strict
        # blend; NaN propagates into blend_weight). k is sigmoid STEEPNESS -> finite positive (k<=0 flattens or
        # reverses the schedule; NaN propagates). Both consumed directly in sigmoid(k*(rate - threshold)).
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0)):
            raise ValueError(f"RewardScheduler threshold must be a finite success rate in [0,1], got {threshold!r}")
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k <= 0.0:
            raise ValueError(f"RewardScheduler k must be a finite positive steepness, got {k!r}")
        self.threshold = threshold # Target success rate to reach 50/50 blend
        self.k = k # Steepness of transition
        self.success_history: List[bool] = []

    def get_blend_weight(self) -> float:
        if not self.success_history:
            return 0.0
        success_rate = sum(self.success_history) / len(self.success_history)
        # Shift sigmoid so that at success_rate == threshold, weight is 0.5
        return sigmoid(self.k * (success_rate - self.threshold))

    def update(self, rewards: List[float]):
        # T2 is an honest execution with the wrong output. Only the T3
        # correctness tier is a success for the curriculum schedule.
        for r in rewards:
            self.success_history.append(r > 2.0)
        # Keep window of last 100 samples
        if len(self.success_history) > 100:
            self.success_history = self.success_history[-100:]

def grpo_step(model, optimizer, grpo_loss, tokenizer, prompt: str,
              reward_engine, scheduler: RewardScheduler, *,
              group_size: int = 4, max_new_tokens: int = 64, seq_len: int = 1152,
              temperature: float = 1.0, top_k: int = 50, strict_only: bool = False,
              tests=None, oracle_free_ok: bool = False, device=None) -> Dict[str, Any]:
    """One real GRPO update.

    H-1: when ``tests`` (the per-prompt teacher oracle, ``[(testbench, discriminating), ...]``) is
    provided, the reward measures CORRECTNESS -- each candidate is graded against those independent,
    signature-calling teacher tests (correctness_reward_corroborated: MIN over decorrelated tests,
    with the empty-test guard). This is the H-1 fix: the prior path graded testbench-less candidates
    on compile-cleanliness only, so correct/wrong were reward-identical and trivial-main farmed max.

    Without ``tests`` (the gradient-machinery unit tests) it falls back to the legacy scheduled
    shaped/strict blend (no correctness oracle -- not for production use; ``main`` always passes tests).
    """
    device = device or next(model.parameters()).device
    if tests is not None:
        # codex direct-API guard: grade ONLY on DISCRIMINATING teacher tests (non-empty testbench + disc) -- a
        # non-discriminating test (caps T2) in the corroboration MIN would suppress a correct candidate's T3.
        # Then REFUSE if none survive unless oracle_free_ok -- the SAME fail-closed H-1 treatment as the
        # tests=None branch below, so a direct caller cannot bypass discrimination-grading by passing []/all-false
        # instead of None. (run_grpo skips no-disc topics before reaching here; this guards direct callers.)
        tests = [(tb, disc) for (tb, disc) in tests if tb and tb.strip() and disc is True]
        if not tests:
            if not oracle_free_ok:
                raise RuntimeError(
                    "grpo_step received no discriminating teacher test (empty or all-non-discriminating): the "
                    "reward would not be discrimination-graded. Supply >=1 (testbench, True) pair, or pass "
                    "oracle_free_ok=True to use the compile-only path deliberately.")
            tests = None  # codex LOW: oracle_free_ok + no surviving discriminating test -> route to the LEGACY
            #               oracle-free path (consistent with tests=None), not correctness_reward_corroborated([]).
    # codex MED: GRPO normalizes advantages WITHIN-group ((r - group_mean)/group_std). group_size<2 -> zero/NaN
    # advantage = NO policy-gradient signal; max_new_tokens<1 -> no rollout tokens = nothing to learn from. Yet
    # default AdamW weight-decay still MOVES params + saves a checkpoint that didn't learn from reward (same
    # masquerade class as the 0-batch guard). Refuse the degenerate config, fail-closed.
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError(f"grpo_step needs group_size >= 2 for within-group advantage, got {group_size}")
    if group_size > MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"grpo_step needs group_size <= {MAX_GRPO_CANDIDATES}, "
            f"got {group_size}")
    if max_new_tokens < 1:
        raise ValueError(f"grpo_step needs max_new_tokens >= 1 (no rollout tokens -> no learning signal), "
                         f"got {max_new_tokens}")
    input_ids, action_mask, candidates = build_rollout_batch(
        model, tokenizer, prompt, group_size=group_size, max_new_tokens=max_new_tokens,
        seq_len=seq_len, temperature=temperature, top_k=top_k, device=device)
    candidate_observation = _candidate_observation(
        candidates,
        prompt=prompt,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
    )
    grading_tests_sha256 = _grading_tests_sha256(tests)
    oracle_test_count = len(tests) if tests is not None else 0
    reward_mode = (
        "teacher_correctness"
        if tests is not None
        else "oracle_free_test_only"
    )

    if tests is not None:
        # H-1 correctness reward: grade against the per-prompt teacher test(s). The tiers already
        # carry an exploration gradient (T0 compile-density), so no shaped/strict blend is needed.
        verifier = getattr(reward_engine, "verifier", None)
        if getattr(verifier, "container_mode", None) is not True:
            raise RuntimeError(
                "grpo_step teacher correctness requires container_mode=true")
        if getattr(verifier, "require_distinct_outputs", None) is not True:
            raise RuntimeError(
                "grpo_step teacher correctness requires "
                "require_distinct_outputs=true")
        checked_reward = getattr(
            reward_engine, "correctness_reward_corroborated_checked", None)
        if not callable(checked_reward):
            raise RuntimeError(
                "grpo_step teacher correctness requires the checked "
                "corroborated-correctness reward method")
        blended_rewards = [
            checked_reward(candidate["code"], tests)
            for candidate in candidates
        ]
        weight = 1.0
        reward_semantics = validate_grpo_teacher_correctness_update(
            reward_mode="teacher_correctness",
            rewards=blended_rewards,
            candidate_count=len(candidates),
            blend_weight=weight,
            metrics=canonical_grpo_teacher_correctness_metrics(
                blended_rewards),
            label="grpo_step",
        )
        blended_rewards = reward_semantics["rewards"]
        scheduler.update(blended_rewards)
    else:
        # Oracle-free path: NO teacher test -> the reward grades compile-cleanliness only, which is
        # exactly the H-1 hole (correct==wrong, trivial-main farms max). It is TEST-ONLY (the gradient
        # machinery exercises the math with an injected fake reward) and must NOT be reachable in
        # production by convention -- that convention IS the fork H-1 closed. Enforce it: refuse unless
        # the caller explicitly opts in. main()/run_grpo(teacher=...) always pass `tests`, never this.
        if not oracle_free_ok:
            raise RuntimeError(
                "grpo_step received no teacher test (tests=None): the reward would grade compile-"
                "cleanliness only -- the H-1 reward-hacking hole. This oracle-free path is TEST-ONLY; "
                "pass oracle_free_ok=True to use it deliberately, or supply `tests` "
                "(production: run_grpo(teacher=...)).")
        # Legacy compile-only path (gradient-machinery tests). No correctness oracle.
        strict_rewards = reward_engine.batch_rewards(candidates)
        shaped_rewards = reward_engine.batch_shaped_rewards(candidates)
        if strict_only:
            weight = 1.0
            blended_rewards = list(strict_rewards)
        else:
            weight = scheduler.get_blend_weight()
            blended_rewards = [
                (1.0 - weight) * shaped + weight * strict
                for shaped, strict in zip(shaped_rewards, strict_rewards)
            ]
        if not all(math.isfinite(r) for r in strict_rewards):   # codex: same -- no partial record before abort
            raise ValueError(f"grpo_step: non-finite reward before scheduler update: {list(strict_rewards)}")
        # codex#20: also validate the BLENDED rewards before the scheduler mutates -- a NaN in the
        # SHAPED term (finite strict, non-finite shaped -> non-finite blend) would pass the strict-only
        # check above, let scheduler.update record, then GRPOLoss aborts on the NaN blend => a partial
        # scheduler record a retry double-counts. Reject before any mutation.
        if not all(math.isfinite(r) for r in blended_rewards):
            raise ValueError(f"grpo_step: non-finite blended reward before scheduler update: {list(blended_rewards)}")
        scheduler.update(strict_rewards)

    rewards_tensor = torch.tensor([blended_rewards], dtype=torch.float32, device=device)

    model.train()
    # Clear any abandoned aux term from a prior failed/aborted update before
    # building this step's policy graph. The second consume below adds exactly
    # this forward's MoE load-balance objective and resets it before backward.
    model.consume_moe_aux()
    logps = action_logprobs(model, input_ids, action_mask).unsqueeze(0)
    # Single-step ON-POLICY update: old_logps is this same forward pass, so the GRPO importance
    # ratio exp(logps - old_logps) is 1.0 by construction and the PPO-style clip (epsilon) is
    # INACTIVE here BY DESIGN -- this step is REINFORCE with a group-relative-advantage baseline
    # (clip_fraction will read 0). GRPOLoss's clipping is real and is exercised by the off-policy /
    # multi-inner-epoch path and the unit tests (where old_logps != logps). Decoupling old_logps
    # into a separate frozen forward would only matter if we took >1 gradient step per rollout
    # buffer; that multi-step loop is a deliberate future feature, not a bug to "fix" here. (audit M4)
    old_logps = logps.detach()
    optimizer.zero_grad()
    action_mask_shifted = action_mask[:, 1:].unsqueeze(0)
    loss, metrics = grpo_loss(logps, old_logps, rewards_tensor, action_mask=action_mask_shifted)
    loss = loss + model.consume_moe_aux()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    recorded_metrics = {key: float(value) for key, value in metrics.items()}
    if reward_mode == "teacher_correctness":
        recorded_metrics = canonical_grpo_teacher_correctness_metrics(
            blended_rewards)
    
    return {
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(
            prompt.encode("utf-8")).hexdigest(),
        **candidate_observation,
        "reward_mode": reward_mode,
        "grading_tests_sha256": grading_tests_sha256,
        "oracle_test_count": oracle_test_count,
        "loss": float(loss.detach()),
        "rewards": blended_rewards,
        "blend_weight": weight,
        **recorded_metrics,
    }


def run_grpo(model, tokenizer, reward_engine, prompts: List[str], *,
             teacher=None, epochs: int = 3, topics_per_epoch: int = 5, group_size: int = 4,
             max_new_tokens: int = 64, seq_len: int = 1152, lr: float = 1e-5,
             strict_only: bool = False, oracle_free_ok: bool = False,
             seed: int = 1337,
             reasoning_format: object = None,
             schedule_observations: list[dict[str, object]] | None = None,
             device=None) -> List[Dict[str, object]]:
    """Real GRPO. With ``teacher`` (the production path, H-1), each prompt gets a per-topic teacher
    oracle (canonical signature pinned into the prompt + decorrelated, discrimination-gated tests),
    and the reward measures CORRECTNESS against those tests. Without ``teacher`` (gradient-machinery
    tests) it runs the legacy compile-only blend -- NOT a correctness signal."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        # codex MED: validate lr at the LIBRARY entry, BEFORE AdamW + the destructive update -- not just at the
        # CLI main() save guard. PyTorch AdamW rejects nan/negative but ACCEPTS lr=inf, so a programmatic
        # run_grpo(lr=inf) caller (tests call run_grpo directly) would corrupt every param and return a normal
        # non-empty history, leaving the caller holding a poisoned model. Fail fast before any param moves.
        raise ValueError(f"run_grpo needs a finite positive lr, got {lr!r}")
    # codex LOW: epochs / topics_per_epoch drive range(epochs) + pool[:topics_per_epoch]. <=0 -> empty/degraded
    # history at the library boundary (the CLI`s zero-history save guard only protects the CLI path); bool -> 1;
    # negative topics_per_epoch -> silently skips the last topic. Reject malformed loop controls at entry.
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"run_grpo needs epochs >= 1 (int), got {epochs!r}")
    if isinstance(topics_per_epoch, bool) or not isinstance(topics_per_epoch, int) or topics_per_epoch < 1:
        raise ValueError(f"run_grpo needs topics_per_epoch >= 1 (int), got {topics_per_epoch!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError(
            f"run_grpo needs group_size >= 2 (int), got {group_size!r}")
    if group_size > MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"run_grpo needs group_size <= {MAX_GRPO_CANDIDATES}, "
            f"got {group_size!r}")
    seed = require_grpo_schedule_seed(seed)
    if schedule_observations is not None:
        if not isinstance(schedule_observations, list):
            raise ValueError("GRPO schedule_observations must be a list")
        if schedule_observations:
            raise ValueError(
                "GRPO schedule_observations must be empty at run start")
    device = device or next(model.parameters()).device
    grpo_loss = GRPOLoss(epsilon=0.2, beta=0.0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scheduler = RewardScheduler()
    history: List[Dict[str, object]] = []
    if not isinstance(prompts, (list, tuple)):
        # codex/c-strict container-type cell: a bare string is iterable -> list("AB")=["A","B"] trains on
        # char-topics; None -> raw TypeError. Require an explicit list/tuple BEFORE materializing.
        raise ValueError(f"run_grpo needs prompts to be a list/tuple of strings, got {type(prompts).__name__}")
    pool = list(prompts)
    if not pool or not all(isinstance(p, str) and p for p in pool):
        # codex LOW-MED: empty pool -> empty history; non-string / empty-string topics -> degraded rollouts or
        # downstream encode errors. Require a non-empty pool of non-empty strings (same boundary as lr/epochs).
        raise ValueError("run_grpo needs a non-empty list of non-empty string prompts")
    pool = validate_grpo_prompt_pool_topics(pool)
    grpo_schedule_slot_count(
        pool,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
    )
    if teacher is not None and not inspect.iscoroutinefunction(getattr(teacher, "generate_quadruplet", None)):
        # sp 44th #8 (+ codex async-protocol residual): a non-None teacher of the wrong type fails LATE inside
        # build_teacher_oracle. Duck-type the ENTRY method generate_quadruplet -- which build_teacher_oracle
        # awaits via asyncio.run(), so it must be a COROUTINE function, not merely callable (a SYNC method passes
        # `callable` but asyncio.run rejects its result -> swallowed as "no oracle" -> every topic skips silently).
        # Only the entry point is required (the teacher may raise there and skip); None = the oracle-free path.
        raise ValueError("run_grpo: teacher must be None or expose an async (coroutine) generate_quadruplet "
                         "method -- it is awaited via asyncio.run (the TeacherModel oracle interface entry point)")
    epoch_topics = replay_grpo_topic_schedule(
        pool,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=GRPO_SCHEDULE_ALGORITHM,
    )
    torch.manual_seed(seed)

    oracle_by_topic: Dict[str, Optional[TeacherOracle]] = {}
    if teacher is not None:
        # Teacher calls are network/verifier-heavy. Build each scheduled topic's oracle once
        # before the rollout/update loop so repeated epochs reuse the same correctness yardstick.
        for topic in dict.fromkeys(topic for topics in epoch_topics for topic in topics):
            oracle_by_topic[topic] = build_teacher_oracle(teacher, reward_engine.verifier, topic)

    for epoch, topics in enumerate(epoch_topics):
        for position, topic in enumerate(topics):
            tests = None
            teacher_material: dict[str, Any] | None = None
            teacher_signature: str | None = None
            if teacher is not None:
                oracle = oracle_by_topic[topic]
                if oracle is None:
                    if schedule_observations is not None:
                        schedule_observations.append({
                            "index": len(schedule_observations),
                            "epoch": epoch,
                            "position": position,
                            "topic": topic,
                            "outcome": "skipped_no_teacher_oracle",
                            "update_index": None,
                        })
                    print(f"  [epoch {epoch}] {topic[:30]:30s} skipped (no teacher signature/oracle)")
                    continue
                signature, tests = oracle
                # codex H-1: skip the topic when NO teacher test DISCRIMINATES (empty oracle OR all-non-
                # discriminating) -- avoid a wasted rollout + a compile-floor update on a topic with no
                # correctness signal. grpo_step filters the GRADING itself to discriminating-only, so run_grpo
                # only decides whether to run the topic at all.
                if not any(disc is True for _tb, disc in tests):  # codex: STRICT bool -- a truthy non-bool disc
                    #   (direct caller) must not count as a verified discriminating test (build_teacher_oracle
                    #   emits a real bool; the contract is (testbench, discriminating: bool)).
                    if schedule_observations is not None:
                        schedule_observations.append({
                            "index": len(schedule_observations),
                            "epoch": epoch,
                            "position": position,
                            "topic": topic,
                            "outcome": "skipped_no_discriminating_tests",
                            "update_index": None,
                        })
                    print(f"  [epoch {epoch}] {topic[:30]:30s} skipped (teacher produced no discriminating tests)")
                    continue
                teacher_signature = require_bounded_grpo_text(
                    signature, "GRPO prompt teacher_signature")
                teacher_material = normalize_grpo_teacher_oracle_material(
                    teacher_signature=teacher_signature,
                    teacher_oracle_tests=[
                        {
                            "testbench": testbench,
                            "discriminating": discriminating,
                        }
                        for testbench, discriminating in tests
                    ],
                    label=f"GRPO topic {topic!r}",
                )
                tests = [
                    (row["testbench"], row["discriminating"])
                    for row in teacher_material["teacher_oracle_tests"]
                ]
                prompt = format_reasoning_prompt(
                    topic, tokenizer, signature=teacher_signature,
                    reasoning_format=reasoning_format)
            else:
                prompt = format_reasoning_prompt(
                    topic, tokenizer, reasoning_format=reasoning_format)
            m = grpo_step(model, optimizer, grpo_loss, tokenizer, prompt,
                          reward_engine, scheduler,
                          group_size=group_size, max_new_tokens=max_new_tokens,
                          seq_len=seq_len, strict_only=strict_only, tests=tests,
                          oracle_free_ok=oracle_free_ok, device=device)

            rewards: List[float] = m["rewards"]
            avg_reward = sum(rewards) / len(rewards)
            print(f"  [epoch {epoch}] {topic[:30]:30s} loss={m['loss']:+.4f} "
                  f"blend={m['blend_weight']:.2f} avg_r={avg_reward:.2f}")
            m["epoch"] = epoch
            m["topic"] = topic
            if teacher_material is not None:
                assert teacher_signature is not None
                m["teacher_signature"] = teacher_signature
                m["teacher_oracle_tests"] = teacher_material[
                    "teacher_oracle_tests"]
                m["teacher_oracle_sha256"] = teacher_material[
                    "teacher_oracle_sha256"]
                m["grading_tests_sha256"] = teacher_material[
                    "grading_tests_sha256"]
                m["oracle_test_count"] = teacher_material[
                    "oracle_test_count"]
                m["reward_mode"] = "teacher_correctness"
            history.append(m)
            if schedule_observations is not None:
                schedule_observations.append({
                    "index": len(schedule_observations),
                    "epoch": epoch,
                    "position": position,
                    "topic": topic,
                    "outcome": "updated",
                    "update_index": len(history) - 1,
                })
    return history


def main():
    ap = argparse.ArgumentParser(description="Real GRPO reinforcement for the strict-C policy.")
    ap.add_argument("--checkpoint", default="gem_pipeline/checkpoints/think_v1/milestone1_weights.pt")
    ap.add_argument("--tokenizer", default="gem_pipeline/artifacts/tokenizer.think-v1.json")
    ap.add_argument("--out", default="gem_pipeline/checkpoints/think_v1/grpo_weights.pt")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow replacing an existing --out checkpoint intentionally.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--topics-per-epoch", type=int, default=5)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--num-heads", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None,
                    help="transformer blocks; must match the baseline checkpoint "
                         "(train_synthetic_weights / train_scaled).")
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    mla_group = ap.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    ap.set_defaults(use_mla=None)
    moe_group = ap.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true",
                           help="Require a Mixture-of-Experts baseline checkpoint.")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false",
                           help="Require a dense baseline checkpoint.")
    ap.set_defaults(use_moe=None)
    ap.add_argument("--num-experts", type=int, default=None,
                    help="routed experts when --use-moe (>=2).")
    ap.add_argument("--moe-top-k", type=int, default=None,
                    help="experts activated per token when --use-moe.")
    ap.add_argument("--moe-aux-coef", type=float, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument(
        "--seed",
        type=int,
        default=1337,
        help=(
            "unsigned 64-bit hash-schedule and Torch rollout seed "
            "(default: 1337)"),
    )
    ap.add_argument("--strict-reward", action="store_true",
                    help="use the binary verified reward instead of the shaped exploration reward")
    args = ap.parse_args()
    args.out = require_canonical_checkpoint_pair_namespace(args.out)
    _refuse_checkpoint_overwrite(args.out, args.overwrite)

    print("Starting GRPO Reinforcement Learning Phase (real rollouts + verifier reward)...")
    from src.generation.topic_tree import get_all_topics
    from src.verification.engine import VerificationEngine
    from src.verification.reward import VerificationReward

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"{args.checkpoint} not found -- GRPO requires the milestone1 SFT checkpoint as its "
            f"baseline policy. Run train_synthetic_weights.py first (or pass --checkpoint).")
    try:
        with load_checkpoint_consumer_bundle(
            args.checkpoint,
            args.tokenizer,
            {
                "d_model": args.d_model,
                "num_heads": args.num_heads,
                "n_layers": args.n_layers,
                "n_kv_heads": args.n_kv_heads,
                "seq_len": args.seq_len,
                "rope_theta": args.rope_theta,
                "d_ff": args.d_ff,
                "use_mla": args.use_mla,
                "use_moe": args.use_moe,
                "num_experts": args.num_experts,
                "moe_top_k": args.moe_top_k,
                "moe_aux_coef": args.moe_aux_coef,
            },
            expected_stage="milestone1",
        ) as bundle:
            architecture = dict(bundle.architecture)
            snapshot = bundle.snapshot
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "GRPO checkpoint bundle lost its tokenizer snapshot")
            if snapshot.checkpoint_sha256 is None:
                raise CheckpointMetadataError(
                    "GRPO checkpoint bundle lost its checkpoint digest")
            if snapshot.sidecar_sha256 is None:
                raise CheckpointMetadataError(
                    "GRPO checkpoint bundle lost its sidecar digest")
            source_run_config = (
                dict(snapshot.run_config)
                if snapshot.run_config is not None
                else None
            )
            base_model_state = bundle.state
            reasoning_format = reasoning_format_from_run_config(
                snapshot.run_config)
            base_checkpoint_sha256 = snapshot.checkpoint_sha256
            base_checkpoint_training_state_sha256 = snapshot.sidecar_sha256
            expected_parent_lineage = CheckpointParentLineage(
                checkpoint_path=os.path.abspath(args.checkpoint),
                checkpoint_sha256=base_checkpoint_sha256,
                sidecar_sha256=base_checkpoint_training_state_sha256,
            )
            tokenizer_sha256 = snapshot.tokenizer_sha256
            tokenizer = ReasoningTokenizer.from_bytes(
                snapshot.read_tokenizer_bytes(),
                source=f"snapshot of {args.tokenizer}",
            )
            config = TrainingRunConfig(
                mode="scratch",
                vocab_size=tokenizer.vocab_size,
                d_model=architecture["d_model"],
                num_heads=architecture["num_heads"],
                n_layers=architecture["n_layers"],
                n_kv_heads=architecture["n_kv_heads"],
                seq_len=architecture["seq_len"],
                rope_theta=architecture["rope_theta"],
                d_ff=architecture["d_ff"],
                use_mla=architecture["use_mla"],
            )
            # Sidecar metadata selects dense vs. MoE routing before construction;
            # an explicit CLI value is a conflict check, never reinterpretation.
            config.use_moe = architecture["use_moe"]
            config.num_experts = architecture["num_experts"]
            config.moe_top_k = architecture["moe_top_k"]
            config.moe_aux_coef = architecture["moe_aux_coef"]
            trainer = create_train_from_scratch_trainer(
                config, with_reference=False, tokenizer=tokenizer)
            model = trainer.model
            try:
                model.load_state_dict(bundle.state)
            except RuntimeError as exc:
                raise SystemExit(
                    f"Checkpoint {args.checkpoint} does not match config "
                    f"(d_model={config.d_model}, num_heads={config.num_heads}, "
                    f"n_layers={config.n_layers}, seq_len={config.seq_len}, "
                    f"use_moe={config.use_moe}). The checkpoint architecture "
                    f"(d_model/num_heads/seq_len/n_layers/MoE) must match; "
                    f"regenerate it via train_synthetic_weights.py or pass matching "
                    f"--d-model/--num-heads/--seq-len/--n-layers/--use-moe/"
                    f"--num-experts. Underlying error: {exc}") from exc
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Loaded baseline weights from {args.checkpoint}")

    # GRPO compiles AND runs untrusted model-generated C, so force the sandbox (RCE-safe). RL is the
    # immediate adversary, so the test-adequacy gate uses the full >=2-distinct bar (require_distinct_
    # outputs=True): a per-prompt teacher test must DISCRIMINATE before it can grant the top reward tier.
    reward_engine = VerificationReward(
        VerificationEngine(container_mode=True, require_distinct_outputs=True))

    # H-1: the reward needs a correctness oracle, which is the teacher. Without it the reward grades
    # compile-cleanliness only (correct==wrong, trivial-main farms max). Required for a real GRPO run.
    from src.generation.teacher import TeacherModel
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("WARNING: OPENAI_API_KEY unset -- the teacher oracle is unavailable, so every prompt "
              "will be SKIPPED (no correctness signal). Set the key for a real GRPO run.")
    teacher = TeacherModel(api_key=api_key or "")
    topics = list(get_all_topics())
    prompt_pool_observation = _prompt_pool_observation(topics)
    teacher_observation = _teacher_observation(teacher)

    print("Starting GRPO -- correctness reward via per-prompt teacher oracle (H-1).")
    schedule_observations: list[dict[str, object]] = []
    history = run_grpo(model, tokenizer, reward_engine, topics,
                       teacher=teacher,
                       epochs=args.epochs, topics_per_epoch=args.topics_per_epoch,
                       group_size=args.group_size, max_new_tokens=args.max_new_tokens,
                       seq_len=config.seq_len, lr=args.lr, strict_only=args.strict_reward,
                       seed=args.seed,
                       reasoning_format=reasoning_format,
                       schedule_observations=schedule_observations,
                       device=trainer.device)

    if not history:
        # F3 (codex audit): fail CLOSED on zero reinforcement updates (every topic skipped -- the common
        # mode when the teacher oracle is unavailable, e.g. OPENAI_API_KEY unset). Saving here would
        # overwrite a meaningful prior checkpoint with an UNMODIFIED baseline that no reward ever touched.
        sys.exit(f"ERROR: GRPO produced 0 updates (every topic skipped -- teacher oracle unavailable?). "
                 f"Refusing to save {args.out}: a zero-update run must not overwrite a checkpoint with an "
                 f"unmodified baseline. Set OPENAI_API_KEY / check the teacher endpoint and re-run.")

    # codex MED-HIGH: a non-empty history doesn't mean the weights are USABLE. lr=inf (PyTorch's AdamW accepts
    # inf -- it only rejects nan/negative), a NaN gradient, or an overflow can leave EVERY parameter non-finite
    # after a recorded update. Saving here would write a state-dict that LOADS but is numerically poisoned --
    # worse than an unchanged baseline. Fail CLOSED on a corrupted checkpoint (same artifact-safety class as the
    # zero-update guard above) -- this closes the whole "saved-but-unusable" class, not just lr=inf.
    nonfinite = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if nonfinite:
        sys.exit(f"ERROR: GRPO produced a NON-FINITE checkpoint ({len(nonfinite)} param tensor(s) have NaN/inf, "
                 f"e.g. {nonfinite[0]}). Refusing to save {args.out}: a numerically-poisoned checkpoint must not "
                 f"overwrite a usable one. Check --lr (inf/overflow?) and the reward/gradient path.")

    update_observations = _normalize_grpo_update_observations(
        history,
        reasoning_format=reasoning_format,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
        seq_len=config.seq_len,
        reward_replayer=reward_engine,
    )
    prepared_observation = _prepare_grpo_stage_observation(
        updates=update_observations,
        schedule_slots=schedule_observations,
        prompt_pool=prompt_pool_observation,
        teacher=teacher_observation,
        seed=args.seed,
        epochs=args.epochs,
        topics_per_epoch=args.topics_per_epoch,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        seq_len=config.seq_len,
        lr=args.lr,
        strict_only=args.strict_reward,
        reasoning_format=reasoning_format,
        device=trainer.device,
        parent_checkpoint_sha256=base_checkpoint_sha256,
        parent_sidecar_sha256=base_checkpoint_training_state_sha256,
        tokenizer_sha256=tokenizer_sha256,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    parameter_transition: dict[str, Any] | None = None

    def validate_staged_checkpoint(staged_checkpoint: BinaryIO) -> None:
        nonlocal parameter_transition
        parameter_transition = _require_staged_grpo_parameter_nonidentity(
            base_model_state,
            staged_checkpoint,
        )

    current_run_config = dict(source_run_config or {})
    current_run_config.pop("grpo_stage_observation", None)
    current_run_config.pop("grpo_stage_observation_sha256", None)
    current_run_config.update({
        "reasoning_format": reasoning_format,
        "base_checkpoint": os.path.abspath(args.checkpoint),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_checkpoint_training_state_sha256": (
            base_checkpoint_training_state_sha256),
        "epochs": args.epochs,
        "topics_per_epoch": args.topics_per_epoch,
        "group_size": args.group_size,
        "max_new_tokens": args.max_new_tokens,
        "lr": args.lr,
        "seed": args.seed,
        "schedule_algorithm": GRPO_SCHEDULE_ALGORITHM,
        "strict_reward": args.strict_reward,
        "device": str(trainer.device),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    })
    expected_run_config = architecture_run_config(
        architecture,
        source_run_config=current_run_config,
        stage="grpo",
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=tokenizer_sha256,
    )

    def write_staged_sidecar(
            staged_checkpoint: str, checkpoint_sha256: str) -> str:
        grpo_stage_observation = _finalize_grpo_stage_observation(
            prepared_observation,
            checkpoint_sha256,
            tokenizer=tokenizer,
            reward_replayer=reward_engine,
        )
        staged_run_config = dict(current_run_config)
        staged_run_config.update({
            "grpo_stage_observation": grpo_stage_observation,
            "grpo_stage_observation_sha256": (
                grpo_stage_observation["observation_sha256"]),
        })
        return save_metadata_sidecar(
            staged_checkpoint,
            architecture_run_config(
                architecture,
                source_run_config=staged_run_config,
                stage="grpo",
                vocab_size=tokenizer.vocab_size,
                tokenizer_sha256=tokenizer_sha256,
            ),
            checkpoint_sha256=checkpoint_sha256,
        )

    with _checkpoint_pair_finalization_rollback(args.out):
        try:
            _, checkpoint_sha256, sidecar, sidecar_sha256 = (
                _atomic_torch_save_pair_with_sha256(
                    model.state_dict(),
                    args.out,
                    sidecar_writer=write_staged_sidecar,
                    expected_sidecar_schema=METADATA_ONLY_SIDECAR_SCHEMA,
                    staged_validator=validate_staged_checkpoint,
                    expected_stage="grpo",
                    expected_reasoning_format=reasoning_format,
                    expected_tokenizer_sha256=tokenizer_sha256,
                    expected_architecture=architecture,
                    expected_vocab_size=tokenizer.vocab_size,
                    expected_parent_lineage=expected_parent_lineage,
                    expected_continuation_observation=prepared_observation,
                    expected_run_config=expected_run_config,
                )
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            sys.exit(
                "ERROR: GRPO staged checkpoint validation or publication "
                f"failed: {exc}")
        if parameter_transition is None:  # pragma: no cover - callback contract.
            sys.exit(
                "ERROR: GRPO staged checkpoint validator did not return "
                "parameter transition evidence")
        print(
            "GRPO staged checkpoint parameter-state transition: "
            f"{parameter_transition['changed_element_count']} changed elements "
            f"across {parameter_transition['changed_tensor_count']} tensors.")
        _assert_final_published_checkpoint_pair_matches(
            args.out,
            sidecar,
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
        )
    print(f"GRPO weights saved to {args.out} ({len(history)} updates).")
    print(f"GRPO architecture metadata saved to {sidecar}.")


if __name__ == "__main__":
    main()
