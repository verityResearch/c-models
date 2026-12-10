"""Bounded, replayable GRPO prompt-projection primitives."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

try:
    from .reasoning_envelope import (
        normalize_reasoning_format,
        reasoning_tags_for_format,
        split_seeded_reasoning_completion,
    )
except ImportError:  # Direct script execution from the repository root.
    from reasoning_envelope import (
        normalize_reasoning_format,
        reasoning_tags_for_format,
        split_seeded_reasoning_completion,
    )


GRPO_STAGE_OBSERVATION_SCHEMA = "grpo-stage-observation-v15"
GRPO_SCHEDULE_ALGORITHM = "sha256-fisher-yates-v1"
GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT = "teacher-correctness-update-v10"
GRPO_REWARD_REPLAY_CONTRACT = "strict-c-corroborated-reward-replay-v1"
GRPO_POLICY_LOSS_REPLAY_CONTRACT = "single-step-on-policy-loss-replay-v1"
GRPO_CANONICAL_TEACHER_PROFILES = frozenset({
    "auto",
    "compact",
    "standard",
})
GRPO_TEACHER_CORRECTNESS_METRIC_KEYS = (
    "advantage_mean",
    "advantage_std",
    "clip_fraction",
    "approx_kl",
    "reward_mean",
)
GRPO_CORRECTNESS_REWARD_TIERS = frozenset({1.0, 2.0, 3.0})
GRPO_CORRECTNESS_REWARD_MIN = -1.0
GRPO_CORRECTNESS_REWARD_MAX = 3.0
_GRPO_DENSITY_REWARD_TAU = 5.0
_GRPO_ADVANTAGE_EPS = 1e-8
_GRPO_MASKED_MEAN_EPS = 1e-8
MAX_GRPO_SCHEDULE_SEED = 2**64 - 1
MAX_GRPO_PROMPT_POOL_TOPICS = 4096
MAX_GRPO_TEXT_UTF8_BYTES = 4096
MAX_GRPO_TEACHER_ORACLE_TESTS = 2
MAX_GRPO_TEACHER_TEST_UTF8_BYTES = 65_536
MAX_GRPO_CANDIDATES = 64
MAX_GRPO_CANDIDATE_TEXT_UTF8_BYTES = 65_536
MAX_GRPO_CANDIDATE_COMPLETION_UTF8_BYTES = 131_072
MAX_GRPO_SCHEDULE_SLOTS = 65_536
MAX_GRPO_SCHEDULE_SWAPS = 65_536
MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS = 8
_GRPO_SCHEDULE_DOMAIN = b"c-models/grpo/sha256-fisher-yates-v1\0"
_UINT256_RANGE = 1 << 256
GRPO_SCHEDULE_OUTCOMES = frozenset({
    "updated",
    "skipped_no_teacher_oracle",
    "skipped_no_discriminating_tests",
})


def require_canonical_grpo_teacher_profile(
    value: object,
    label: str = "GRPO teacher profile",
) -> str:
    """Return one exact profile value the canonical teacher can persist."""
    if (
        not isinstance(value, str)
        or value not in GRPO_CANONICAL_TEACHER_PROFILES
    ):
        raise ValueError(
            f"{label} must be a supported canonical profile: "
            "auto, compact, standard"
        )
    return value


def _canonical_grpo_json_sha256(value: object) -> str:
    """Hash one finite canonical-JSON value without materializing a file."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError(
            "GRPO teacher-oracle material must be finite canonical JSON"
        ) from exc
    return hashlib.sha256(payload).hexdigest()


def require_bounded_grpo_teacher_testbench(
    value: object,
    label: str,
) -> str:
    """Return non-whitespace UTF-8 teacher-test text within the v8 bound."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty, non-whitespace text")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8 text") from exc
    if len(encoded) > MAX_GRPO_TEACHER_TEST_UTF8_BYTES:
        raise ValueError(
            f"{label} exceeds {MAX_GRPO_TEACHER_TEST_UTF8_BYTES} UTF-8 bytes"
        )
    return value


def normalize_grpo_teacher_oracle_material(
    *,
    teacher_signature: object,
    teacher_oracle_tests: object,
    label: str,
) -> dict[str, Any]:
    """Normalize bounded test rows and derive every v8 oracle projection."""
    signature = require_bounded_grpo_text(
        teacher_signature, f"{label} teacher signature")
    if not isinstance(teacher_oracle_tests, list):
        raise ValueError(f"{label} teacher-oracle tests must be a list")
    if not 1 <= len(teacher_oracle_tests) <= MAX_GRPO_TEACHER_ORACLE_TESTS:
        raise ValueError(
            f"{label} teacher-oracle tests must contain 1 to "
            f"{MAX_GRPO_TEACHER_ORACLE_TESTS} rows"
        )

    expected_keys = {"testbench", "discriminating"}
    normalized_rows: list[dict[str, Any]] = []
    for index, raw in enumerate(teacher_oracle_tests):
        row_label = f"{label} teacher-oracle test {index}"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{row_label} must be a mapping")
        actual_keys = set(raw)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(repr(key) for key in actual_keys - expected_keys)
            raise ValueError(
                f"{row_label} keys mismatch: missing={missing}, extra={extra}"
            )
        testbench = require_bounded_grpo_teacher_testbench(
            raw["testbench"], f"{row_label} testbench")
        discriminating = raw["discriminating"]
        if not isinstance(discriminating, bool):
            raise ValueError(
                f"{row_label} discriminating label must be bool")
        normalized_rows.append({
            "testbench": testbench,
            "discriminating": discriminating,
        })

    grading_rows = [
        row for row in normalized_rows if row["discriminating"] is True
    ]
    if not grading_rows:
        raise ValueError(
            f"{label} teacher-oracle tests need a discriminating row")
    return {
        "teacher_oracle_tests": normalized_rows,
        "teacher_oracle_sha256": _canonical_grpo_json_sha256({
            "signature": signature,
            "tests": normalized_rows,
        }),
        "grading_tests_sha256": _canonical_grpo_json_sha256(grading_rows),
        "oracle_test_count": len(grading_rows),
        "teacher_test_count": len(normalized_rows),
        "teacher_test_utf8_bytes": sum(
            len(row["testbench"].encode("utf-8"))
            for row in normalized_rows
        ),
        "grading_test_utf8_bytes": sum(
            len(row["testbench"].encode("utf-8"))
            for row in grading_rows
        ),
    }


def normalize_grpo_candidate_material(
    *,
    candidate_rows: object,
    label: str,
) -> dict[str, Any]:
    """Retain bounded reward inputs and derive every v9 candidate projection."""
    if not isinstance(candidate_rows, list):
        raise ValueError(f"{label} candidate_rows must be a list")
    if not 2 <= len(candidate_rows) <= MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"{label} candidate_rows must contain 2 to "
            f"{MAX_GRPO_CANDIDATES} rows"
        )

    expected_keys = {"code", "testbench"}
    normalized_rows: list[dict[str, str]] = []
    code_utf8_bytes = 0
    testbench_utf8_bytes = 0
    for index, raw in enumerate(candidate_rows):
        row_label = f"{label} candidate row {index}"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{row_label} must be a mapping")
        actual_keys = set(raw)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(repr(key) for key in actual_keys - expected_keys)
            raise ValueError(
                f"{row_label} keys mismatch: missing={missing}, extra={extra}"
            )

        normalized_row: dict[str, str] = {}
        for field in ("code", "testbench"):
            value = raw[field]
            if not isinstance(value, str):
                raise ValueError(f"{row_label} {field} must be text")
            try:
                encoded = value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    f"{row_label} {field} must be valid UTF-8 text"
                ) from exc
            if len(encoded) > MAX_GRPO_CANDIDATE_TEXT_UTF8_BYTES:
                raise ValueError(
                    f"{row_label} {field} exceeds "
                    f"{MAX_GRPO_CANDIDATE_TEXT_UTF8_BYTES} UTF-8 bytes"
                )
            normalized_row[field] = value
            if field == "code":
                code_utf8_bytes += len(encoded)
            else:
                testbench_utf8_bytes += len(encoded)
        normalized_rows.append(normalized_row)

    candidate_sha256 = [
        _canonical_grpo_json_sha256(row) for row in normalized_rows
    ]
    return {
        "candidate_rows": normalized_rows,
        "candidate_count": len(normalized_rows),
        "candidate_sha256": candidate_sha256,
        "candidate_batch_sha256": _canonical_grpo_json_sha256(
            candidate_sha256),
        "candidate_code_utf8_bytes": code_utf8_bytes,
        "candidate_testbench_utf8_bytes": testbench_utf8_bytes,
    }


def normalize_grpo_candidate_completion_material(
    *,
    candidate_completions: object,
    candidate_rows: object,
    candidate_reasoning_closed: object,
    label: str,
) -> dict[str, Any]:
    """Replay decoded completion text into the exact v10 candidate rows."""
    if not isinstance(candidate_completions, list):
        raise ValueError(f"{label} candidate_completions must be a list")
    if not 2 <= len(candidate_completions) <= MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"{label} candidate_completions must contain 2 to "
            f"{MAX_GRPO_CANDIDATES} rows")
    if not isinstance(candidate_reasoning_closed, list):
        raise ValueError(
            f"{label} candidate_reasoning_closed must be a list")
    if len(candidate_reasoning_closed) != len(candidate_completions):
        raise ValueError(
            f"{label} reasoning closure count must match completion count")

    normalized_completions: list[str] = []
    completion_sha256: list[str] = []
    replayed_closed: list[bool] = []
    derived_rows: list[dict[str, str]] = []
    completion_utf8_bytes = 0
    reasoning_utf8_bytes = 0
    for index, raw_completion in enumerate(candidate_completions):
        completion_label = f"{label} candidate completion {index}"
        if not isinstance(raw_completion, str):
            raise ValueError(f"{completion_label} must be text")
        try:
            encoded = raw_completion.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                f"{completion_label} must be valid UTF-8 text") from exc
        if len(encoded) > MAX_GRPO_CANDIDATE_COMPLETION_UTF8_BYTES:
            raise ValueError(
                f"{completion_label} exceeds "
                f"{MAX_GRPO_CANDIDATE_COMPLETION_UTF8_BYTES} UTF-8 bytes")
        declared_closed = candidate_reasoning_closed[index]
        if not isinstance(declared_closed, bool):
            raise ValueError(
                f"{label} candidate reasoning closure {index} must be bool")
        reasoning, code, closed = split_seeded_reasoning_completion(
            raw_completion)
        if declared_closed is not closed:
            raise ValueError(
                f"{label} candidate reasoning closure replay mismatch at "
                f"index {index}")
        normalized_completions.append(raw_completion)
        completion_sha256.append(hashlib.sha256(encoded).hexdigest())
        replayed_closed.append(closed)
        derived_rows.append({"code": code.strip(), "testbench": ""})
        completion_utf8_bytes += len(encoded)
        reasoning_utf8_bytes += len(reasoning.encode("utf-8"))

    candidate_material = normalize_grpo_candidate_material(
        candidate_rows=candidate_rows,
        label=label,
    )
    if candidate_material["candidate_count"] != len(normalized_completions):
        raise ValueError(
            f"{label} candidate completion count replay mismatch")
    if candidate_material["candidate_rows"] != derived_rows:
        raise ValueError(
            f"{label} candidate completion replay does not derive "
            "candidate_rows")

    return {
        **candidate_material,
        "candidate_completions": normalized_completions,
        "candidate_completion_sha256": completion_sha256,
        "candidate_completion_batch_sha256": _canonical_grpo_json_sha256(
            completion_sha256),
        "candidate_reasoning_closed": replayed_closed,
        "candidate_completion_utf8_bytes": completion_utf8_bytes,
        "candidate_reasoning_utf8_bytes": reasoning_utf8_bytes,
        "candidate_reasoning_closed_count": sum(replayed_closed),
    }


def normalize_grpo_candidate_token_material(
    *,
    candidate_token_ids: object,
    candidate_eos_terminated: object,
    candidate_completions: object,
    candidate_rows: object,
    candidate_reasoning_closed: object,
    tokenizer: object,
    max_new_tokens: object,
    label: str,
) -> dict[str, Any]:
    """Replay exact v11 action-token rows through the held tokenizer."""
    completion_material = normalize_grpo_candidate_completion_material(
        candidate_completions=candidate_completions,
        candidate_rows=candidate_rows,
        candidate_reasoning_closed=candidate_reasoning_closed,
        label=label,
    )
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 1
    ):
        raise ValueError(f"{label} max_new_tokens must be a positive integer")
    if not isinstance(candidate_token_ids, list):
        raise ValueError(f"{label} candidate_token_ids must be a list")
    if len(candidate_token_ids) != completion_material["candidate_count"]:
        raise ValueError(
            f"{label} candidate token row count must match candidate count")
    if not isinstance(candidate_eos_terminated, list):
        raise ValueError(
            f"{label} candidate_eos_terminated must be a list")
    if len(candidate_eos_terminated) != len(candidate_token_ids):
        raise ValueError(
            f"{label} EOS-termination count must match candidate count")

    vocab_size = getattr(tokenizer, "vocab_size", None)
    eos_id = getattr(tokenizer, "eos_id", None)
    decode = getattr(tokenizer, "decode", None)
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size < 1
    ):
        raise ValueError(f"{label} tokenizer vocab_size must be positive")
    if (
        isinstance(eos_id, bool)
        or not isinstance(eos_id, int)
        or not 0 <= eos_id < vocab_size
    ):
        raise ValueError(f"{label} tokenizer eos_id is invalid")
    if not callable(decode):
        raise ValueError(f"{label} tokenizer decode must be callable")

    normalized_rows: list[list[int]] = []
    replayed_termination: list[bool] = []
    token_count = 0
    for index, raw_row in enumerate(candidate_token_ids):
        row_label = f"{label} candidate token row {index}"
        if not isinstance(raw_row, list):
            raise ValueError(f"{row_label} must be a list")
        if not 1 <= len(raw_row) <= max_new_tokens:
            raise ValueError(
                f"{row_label} must contain 1 to {max_new_tokens} IDs")
        normalized_row: list[int] = []
        for token_index, token_id in enumerate(raw_row):
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(
                    f"{row_label} ID {token_index} must be a non-boolean "
                    "integer")
            if not 0 <= token_id < vocab_size:
                raise ValueError(
                    f"{row_label} ID {token_index}={token_id} is outside "
                    f"tokenizer vocabulary [0, {vocab_size})")
            normalized_row.append(token_id)

        eos_positions = [
            position
            for position, token_id in enumerate(normalized_row)
            if token_id == eos_id
        ]
        terminated = bool(eos_positions)
        if terminated and eos_positions != [len(normalized_row) - 1]:
            raise ValueError(
                f"{row_label} EOS must occur at most once and only last")
        if not terminated and len(normalized_row) != max_new_tokens:
            raise ValueError(
                f"{row_label} without EOS must contain exactly "
                f"max_new_tokens={max_new_tokens} IDs")
        declared_terminated = candidate_eos_terminated[index]
        if not isinstance(declared_terminated, bool):
            raise ValueError(
                f"{label} candidate EOS termination {index} must be bool")
        if declared_terminated is not terminated:
            raise ValueError(
                f"{label} candidate EOS termination replay mismatch at "
                f"index {index}")

        decode_ids = normalized_row[:-1] if terminated else normalized_row
        try:
            decoded = decode(decode_ids)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"{row_label} failed held-tokenizer decode") from exc
        if not isinstance(decoded, str):
            raise ValueError(f"{row_label} tokenizer decode must return text")
        if decoded != completion_material["candidate_completions"][index]:
            raise ValueError(
                f"{row_label} held-tokenizer decode does not match "
                "candidate completion")

        normalized_rows.append(normalized_row)
        replayed_termination.append(terminated)
        token_count += len(normalized_row)

    token_sha256 = [
        _canonical_grpo_json_sha256(row) for row in normalized_rows
    ]
    return {
        **completion_material,
        "candidate_token_ids": normalized_rows,
        "candidate_token_sha256": token_sha256,
        "candidate_token_batch_sha256": _canonical_grpo_json_sha256(
            token_sha256),
        "candidate_eos_terminated": replayed_termination,
        "candidate_token_count": token_count,
        "candidate_eos_terminated_count": sum(replayed_termination),
    }


def normalize_grpo_rollout_token_material(
    *,
    prompt: object,
    prompt_token_ids: object,
    candidate_token_ids: object,
    candidate_eos_terminated: object,
    candidate_completions: object,
    candidate_rows: object,
    candidate_reasoning_closed: object,
    tokenizer: object,
    seq_len: object,
    max_new_tokens: object,
    label: str,
) -> dict[str, Any]:
    """Replay the exact prompt, padded rollout inputs, and action masks."""
    candidate_material = normalize_grpo_candidate_token_material(
        candidate_token_ids=candidate_token_ids,
        candidate_eos_terminated=candidate_eos_terminated,
        candidate_completions=candidate_completions,
        candidate_rows=candidate_rows,
        candidate_reasoning_closed=candidate_reasoning_closed,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        label=label,
    )
    if not isinstance(prompt, str):
        raise ValueError(f"{label} prompt must be text")
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} prompt must be valid UTF-8 text") from exc
    if (
        isinstance(seq_len, bool)
        or not isinstance(seq_len, int)
        or seq_len < 1
    ):
        raise ValueError(f"{label} seq_len must be a positive integer")

    vocab_size = getattr(tokenizer, "vocab_size", None)
    pad_id = getattr(tokenizer, "pad_id", None)
    encode = getattr(tokenizer, "encode", None)
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size < 1
    ):
        raise ValueError(f"{label} tokenizer vocab_size must be positive")
    if (
        isinstance(pad_id, bool)
        or not isinstance(pad_id, int)
        or not 0 <= pad_id < vocab_size
    ):
        raise ValueError(f"{label} tokenizer pad_id is invalid")
    if not callable(encode):
        raise ValueError(f"{label} tokenizer encode must be callable")

    def normalize_prompt_row(value: object, row_label: str) -> list[int]:
        if not isinstance(value, list):
            raise ValueError(f"{row_label} must be a list")
        if not 1 <= len(value) <= seq_len:
            raise ValueError(
                f"{row_label} must contain 1 to {seq_len} IDs")
        normalized: list[int] = []
        for token_index, token_id in enumerate(value):
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(
                    f"{row_label} ID {token_index} must be a non-boolean "
                    "integer")
            if not 0 <= token_id < vocab_size:
                raise ValueError(
                    f"{row_label} ID {token_index}={token_id} is outside "
                    f"tokenizer vocabulary [0, {vocab_size})")
            normalized.append(token_id)
        return normalized

    normalized_prompt_ids = normalize_prompt_row(
        prompt_token_ids, f"{label} prompt token row")
    try:
        encoded_prompt = encode(prompt)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{label} failed held-tokenizer encode") from exc
    if not isinstance(encoded_prompt, list):
        raise ValueError(f"{label} tokenizer encode must return a list")
    replayed_prompt_ids = normalize_prompt_row(
        encoded_prompt[:seq_len], f"{label} encoded prompt token row")
    if normalized_prompt_ids != replayed_prompt_ids:
        raise ValueError(
            f"{label} held-tokenizer encode does not match prompt token row")

    action_rows = candidate_material["candidate_token_ids"]
    rollout_width = max(
        len(normalized_prompt_ids) + len(row) for row in action_rows)
    padded_inputs: list[list[int]] = []
    action_masks: list[list[bool]] = []
    for row in action_rows:
        padding = rollout_width - len(normalized_prompt_ids) - len(row)
        padded_inputs.append([
            *normalized_prompt_ids,
            *row,
            *([pad_id] * padding),
        ])
        action_masks.append([
            *([False] * len(normalized_prompt_ids)),
            *([True] * len(row)),
            *([False] * padding),
        ])
    rollout_input_sha256 = [
        _canonical_grpo_json_sha256(row) for row in padded_inputs
    ]
    action_mask_sha256 = [
        _canonical_grpo_json_sha256(row) for row in action_masks
    ]
    return {
        **candidate_material,
        "prompt_token_ids": normalized_prompt_ids,
        "prompt_token_count": len(normalized_prompt_ids),
        "prompt_token_sha256": _canonical_grpo_json_sha256(
            normalized_prompt_ids),
        "rollout_input_sha256": rollout_input_sha256,
        "rollout_input_batch_sha256": _canonical_grpo_json_sha256(
            rollout_input_sha256),
        "action_mask_sha256": action_mask_sha256,
        "action_mask_batch_sha256": _canonical_grpo_json_sha256(
            action_mask_sha256),
        "rollout_width": rollout_width,
        "action_mask_true_count": candidate_material[
            "candidate_token_count"],
    }


def _finite_grpo_update_number(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _canonical_grpo_correctness_reward(value: object, label: str) -> float:
    score = _finite_grpo_update_number(value, label)
    if score in GRPO_CORRECTNESS_REWARD_TIERS or score == -1.0:
        return score
    if not -1.0 < score < 0.0:
        raise ValueError(
            f"{label} is outside the canonical correctness reward domain")
    inferred_error_count = round(
        -_GRPO_DENSITY_REWARD_TAU * math.log1p(score))
    if inferred_error_count < 1:
        raise ValueError(
            f"{label} is not a canonical compiler-error density reward")
    replayed = max(
        -1.0,
        -1.0 + math.exp(
            -inferred_error_count / _GRPO_DENSITY_REWARD_TAU),
    )
    if score != replayed:
        raise ValueError(
            f"{label} is not a canonical compiler-error density reward")
    return score


def canonical_grpo_teacher_correctness_metrics(
    rewards: Sequence[object],
) -> dict[str, float]:
    """Replay the canonical current-runtime CPU float32 GRPO metrics."""
    if isinstance(rewards, (str, bytes)) or len(rewards) < 2:
        raise ValueError("GRPO reward metric replay needs at least two rewards")
    normalized_rewards = [
        _finite_grpo_update_number(
            reward, f"GRPO reward metric replay reward {index}")
        for index, reward in enumerate(rewards)
    ]
    with torch.no_grad():
        rewards_work = torch.tensor(
            [normalized_rewards], dtype=torch.float32, device="cpu")
        group_mean = rewards_work.mean(dim=1, keepdim=True)
        group_std = rewards_work.std(
            dim=1, keepdim=True, unbiased=False).clamp_min(
                _GRPO_ADVANTAGE_EPS)
        advantages = (rewards_work - group_mean) / group_std
        return {
            "advantage_mean": float(advantages.mean()),
            "advantage_std": float(advantages.std(unbiased=False)),
            "clip_fraction": 0.0,
            "approx_kl": 0.0,
            "reward_mean": float(rewards_work.mean()),
        }


def canonical_grpo_single_step_policy_loss(
    rewards: Sequence[object],
    *,
    prompt_token_count: object,
    candidate_token_ids: object,
    rollout_width: object,
) -> float:
    """Replay the canonical CPU float32 single-step policy component.

    The live producer sets ``old_logprobs = logprobs.detach()`` and beta to
    zero, so its importance ratio is exactly one and its policy objective is
    determined by the reward-relative advantages and shifted action mask.
    The separately accumulated MoE auxiliary term is deliberately excluded.
    """
    if (
        isinstance(rewards, (str, bytes))
        or not isinstance(rewards, Sequence)
        or len(rewards) < 2
    ):
        raise ValueError(
            "GRPO policy loss replay needs a sequence with at least two "
            "rewards")
    normalized_rewards = [
        _finite_grpo_update_number(
            reward, f"GRPO policy loss replay reward {index}")
        for index, reward in enumerate(rewards)
    ]
    if len(normalized_rewards) > MAX_GRPO_CANDIDATES:
        raise ValueError(
            f"GRPO policy loss replay accepts at most "
            f"{MAX_GRPO_CANDIDATES} rewards")
    if (
        isinstance(prompt_token_count, bool)
        or not isinstance(prompt_token_count, int)
        or prompt_token_count < 1
    ):
        raise ValueError(
            "GRPO policy loss replay prompt_token_count must be positive")
    if not isinstance(candidate_token_ids, list):
        raise ValueError(
            "GRPO policy loss replay candidate_token_ids must be a list")
    if len(candidate_token_ids) != len(normalized_rewards):
        raise ValueError(
            "GRPO policy loss replay candidate count must match rewards")
    action_lengths: list[int] = []
    for index, row in enumerate(candidate_token_ids):
        if not isinstance(row, list) or not row:
            raise ValueError(
                f"GRPO policy loss replay candidate token row {index} must "
                "be a nonempty list")
        action_lengths.append(len(row))
    if (
        isinstance(rollout_width, bool)
        or not isinstance(rollout_width, int)
        or rollout_width < 1
    ):
        raise ValueError(
            "GRPO policy loss replay rollout_width must be positive")
    expected_width = prompt_token_count + max(action_lengths)
    if rollout_width != expected_width:
        raise ValueError(
            "GRPO policy loss replay rollout_width does not match prompt "
            "and action geometry")

    shifted_width = rollout_width - 1
    masks: list[list[bool]] = []
    for action_length in action_lengths:
        padding = rollout_width - prompt_token_count - action_length
        masks.append([
            *([False] * (prompt_token_count - 1)),
            *([True] * action_length),
            *([False] * padding),
        ])

    with torch.no_grad():
        rewards_work = torch.tensor(
            [normalized_rewards], dtype=torch.float32, device="cpu")
        group_mean = rewards_work.mean(dim=1, keepdim=True)
        group_std = rewards_work.std(
            dim=1, keepdim=True, unbiased=False).clamp_min(
                _GRPO_ADVANTAGE_EPS)
        advantages = ((rewards_work - group_mean) / group_std).unsqueeze(-1)
        logprobs = torch.zeros(
            (1, len(normalized_rewards), shifted_width),
            dtype=torch.float32,
            device="cpu",
        )
        ratio = torch.exp((logprobs - logprobs.detach()).clamp(-20.0, 20.0))
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 0.8, 1.2) * advantages
        objective = torch.minimum(unclipped, clipped)
        mask = torch.tensor([masks], dtype=torch.bool, device="cpu").to(
            dtype=objective.dtype)
        numerator = (objective * mask).sum()
        denominator = mask.sum().clamp_min(_GRPO_MASKED_MEAN_EPS)
        return float(-(numerator / denominator))


def validate_grpo_teacher_correctness_update(
    *,
    reward_mode: object,
    rewards: object,
    candidate_count: int,
    blend_weight: object,
    metrics: object,
    label: str,
) -> dict[str, Any]:
    """Normalize the exact producer/consumer v10 update-semantics contract."""
    if reward_mode != "teacher_correctness":
        raise ValueError(f"{label} must use teacher_correctness reward")
    if not isinstance(rewards, list) or len(rewards) != candidate_count:
        raise ValueError(f"{label} rewards must match candidate_count")
    normalized_rewards = [
        _canonical_grpo_correctness_reward(
            reward, f"{label} reward {reward_index}")
        for reward_index, reward in enumerate(rewards)
    ]
    normalized_blend_weight = _finite_grpo_update_number(
        blend_weight, f"{label} blend_weight")
    if normalized_blend_weight != 1.0:
        raise ValueError(
            f"{label} teacher_correctness blend_weight must equal 1.0")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{label} metrics must be a mapping")
    expected_metric_keys = set(GRPO_TEACHER_CORRECTNESS_METRIC_KEYS)
    actual_metric_keys = set(metrics)
    if actual_metric_keys != expected_metric_keys:
        missing = sorted(expected_metric_keys - actual_metric_keys)
        extra = sorted(
            repr(key) for key in actual_metric_keys - expected_metric_keys)
        raise ValueError(
            f"{label} metric keys mismatch: "
            f"missing={missing}, extra={extra}")
    normalized_metrics = {
        key: _finite_grpo_update_number(
            metrics[key], f"{label} metric {key}")
        for key in GRPO_TEACHER_CORRECTNESS_METRIC_KEYS
    }
    if normalized_metrics["advantage_std"] < 0.0:
        raise ValueError(f"{label} metric advantage_std must be nonnegative")
    if normalized_metrics["clip_fraction"] != 0.0:
        raise ValueError(
            f"{label} metric clip_fraction must equal 0.0 for the "
            "single-step on-policy producer")
    if normalized_metrics["approx_kl"] != 0.0:
        raise ValueError(
            f"{label} metric approx_kl must equal 0.0 for the "
            "single-step on-policy producer")
    if not (
        GRPO_CORRECTNESS_REWARD_MIN
        <= normalized_metrics["reward_mean"]
        <= GRPO_CORRECTNESS_REWARD_MAX
    ):
        raise ValueError(
            f"{label} metric reward_mean is outside the correctness "
            "reward envelope")
    replayed_metrics = canonical_grpo_teacher_correctness_metrics(
        normalized_rewards)
    for key in GRPO_TEACHER_CORRECTNESS_METRIC_KEYS:
        if normalized_metrics[key] != replayed_metrics[key]:
            raise ValueError(
                f"{label} reward metric replay mismatch for {key}: "
                f"expected {replayed_metrics[key]!r}, "
                f"got {normalized_metrics[key]!r}")
    if replayed_metrics["advantage_std"] <= 0.0:
        raise ValueError(
            f"{label} must have positive reward contrast under the canonical "
            "CPU float32 advantage replay")
    density_reward_count = sum(
        reward <= 0.0 for reward in normalized_rewards)
    return {
        "contract": GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT,
        "rewards": normalized_rewards,
        "blend_weight": normalized_blend_weight,
        "metrics": normalized_metrics,
        "reward_contrast_bound": True,
        "density_reward_count": density_reward_count,
        "tier_reward_count": len(normalized_rewards) - density_reward_count,
    }


def replay_grpo_teacher_correctness_rewards(
    *,
    candidate_rows: object,
    teacher_signature: object,
    teacher_oracle_tests: object,
    rewards: object,
    reward_replayer: object,
    label: str,
) -> dict[str, Any]:
    """Replay one update's exact reward inputs through a checked sandbox."""
    if reward_replayer is None:
        raise ValueError(f"{label} reward replayer is required")
    verifier = getattr(reward_replayer, "verifier", None)
    if getattr(verifier, "container_mode", None) is not True:
        raise ValueError(
            f"{label} reward replayer must use container_mode=true")
    if getattr(verifier, "require_distinct_outputs", None) is not True:
        raise ValueError(
            f"{label} reward replayer must use "
            "require_distinct_outputs=true")
    checked_reward = getattr(
        reward_replayer, "correctness_reward_corroborated_checked", None)
    if not callable(checked_reward):
        raise ValueError(
            f"{label} reward replayer must expose the checked "
            "corroborated-correctness method")

    candidate_material = normalize_grpo_candidate_material(
        candidate_rows=candidate_rows,
        label=label,
    )
    teacher_material = normalize_grpo_teacher_oracle_material(
        teacher_signature=teacher_signature,
        teacher_oracle_tests=teacher_oracle_tests,
        label=label,
    )
    candidate_count = candidate_material["candidate_count"]
    if not isinstance(rewards, list) or len(rewards) != candidate_count:
        raise ValueError(f"{label} rewards must match candidate_count")
    normalized_recorded = [
        _canonical_grpo_correctness_reward(
            reward, f"{label} recorded reward {index}")
        for index, reward in enumerate(rewards)
    ]
    grading_tests = [
        (row["testbench"], row["discriminating"])
        for row in teacher_material["teacher_oracle_tests"]
        if row["discriminating"] is True
    ]
    replayed: list[float] = []
    for index, candidate in enumerate(candidate_material["candidate_rows"]):
        try:
            reward = checked_reward(candidate["code"], grading_tests)
        except Exception as exc:
            raise ValueError(
                f"{label} checked reward replay failed closed for candidate "
                f"{index}: {exc}") from exc
        replayed.append(_canonical_grpo_correctness_reward(
            reward, f"{label} replayed reward {index}"))
    if replayed != normalized_recorded:
        raise ValueError(
            f"{label} reward replay mismatch: expected {replayed!r}, "
            f"got {normalized_recorded!r}")
    return {
        "contract": GRPO_REWARD_REPLAY_CONTRACT,
        "candidate_count": candidate_count,
        "grading_test_count": len(grading_tests),
        "replayed_rewards": replayed,
        "container_mode": True,
        "require_distinct_outputs": True,
        "infrastructure_fail_closed": True,
    }


def require_bounded_grpo_text(value: object, label: str) -> str:
    """Return nonempty text whose UTF-8 representation fits the v3 bound."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be nonempty text")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8 text") from exc
    if len(encoded) > MAX_GRPO_TEXT_UTF8_BYTES:
        raise ValueError(
            f"{label} exceeds {MAX_GRPO_TEXT_UTF8_BYTES} UTF-8 bytes")
    return value


def validate_grpo_prompt_pool_topics(value: object) -> list[str]:
    """Validate and copy the exact ordered v3 prompt-pool material."""
    if not isinstance(value, list):
        raise ValueError("GRPO prompt pool topics must be a list")
    if not value:
        raise ValueError("GRPO prompt pool topics must be nonempty")
    if len(value) > MAX_GRPO_PROMPT_POOL_TOPICS:
        raise ValueError(
            "GRPO prompt pool contains more than "
            f"{MAX_GRPO_PROMPT_POOL_TOPICS} topics")
    topics = [
        require_bounded_grpo_text(topic, f"GRPO prompt pool topic {index}")
        for index, topic in enumerate(value)
    ]
    if len(set(topics)) != len(topics):
        raise ValueError("GRPO prompt pool topics must be unique")
    return topics


def canonical_grpo_instruction(topic: str, teacher_signature: str) -> str:
    """Return the exact strict-C instruction bound by observation v3."""
    return (
        f"Write strict ISO C11 implementing `{teacher_signature}` for: {topic}"
    )


def canonical_grpo_prompt(
    topic: str,
    teacher_signature: str,
    reasoning_format: object,
) -> str:
    """Reconstruct exact prompt bytes without a tokenizer or stored prompt."""
    normalized = normalize_reasoning_format(reasoning_format)
    opener, _ = reasoning_tags_for_format(normalized)
    return (
        f"{canonical_grpo_instruction(topic, teacher_signature)}\n"
        f"{opener}\n"
    )


def replay_grpo_topic_schedule(
    topics: Sequence[str],
    *,
    seed: int,
    epochs: int,
    topics_per_epoch: int,
    algorithm: object,
) -> list[list[str]]:
    """Replay the versioned, runtime-independent repeated hash shuffle."""
    if algorithm != GRPO_SCHEDULE_ALGORITHM:
        raise ValueError(
            "GRPO schedule algorithm must equal "
            f"{GRPO_SCHEDULE_ALGORITHM!r}")
    seed = require_grpo_schedule_seed(seed)
    grpo_schedule_slot_count(
        topics,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
    )
    pool = list(topics)
    schedule: list[list[str]] = []
    for epoch in range(epochs):
        for index in range(len(pool) - 1, 0, -1):
            selected = _grpo_schedule_swap_index(
                seed=seed,
                epoch=epoch,
                index=index,
            )
            pool[index], pool[selected] = pool[selected], pool[index]
        schedule.append(list(pool[:topics_per_epoch]))
    return schedule


def require_grpo_schedule_seed(value: object) -> int:
    """Return one seed in the exact unsigned 64-bit schedule/Torch domain."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > MAX_GRPO_SCHEDULE_SEED
    ):
        raise ValueError(
            "GRPO schedule seed must be an integer in "
            f"[0, {MAX_GRPO_SCHEDULE_SEED}]")
    return value


def _grpo_schedule_swap_index(*, seed: int, epoch: int, index: int) -> int:
    """Select one unbiased Fisher-Yates swap from the ledger-bound transcript."""
    upper = index + 1
    limit = _UINT256_RANGE - (_UINT256_RANGE % upper)
    for attempt in range(MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS):
        transcript = (
            _GRPO_SCHEDULE_DOMAIN
            + seed.to_bytes(8, "big")
            + epoch.to_bytes(8, "big")
            + index.to_bytes(8, "big")
            + attempt.to_bytes(8, "big")
        )
        value = int.from_bytes(hashlib.sha256(transcript).digest(), "big")
        if value < limit:
            return value % upper
    raise ValueError("GRPO schedule hash retry budget exhausted")


def grpo_schedule_slot_count(
    topics: Sequence[str],
    *,
    epochs: int,
    topics_per_epoch: int,
) -> int:
    """Return the bounded number of scheduled GRPO topic positions."""
    if not topics:
        raise ValueError("GRPO schedule topic pool must be nonempty")
    if len(topics) > MAX_GRPO_PROMPT_POOL_TOPICS:
        raise ValueError(
            "GRPO schedule topic pool exceeds "
            f"{MAX_GRPO_PROMPT_POOL_TOPICS} topics")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("GRPO schedule epochs must be a positive integer")
    if (
        isinstance(topics_per_epoch, bool)
        or not isinstance(topics_per_epoch, int)
        or topics_per_epoch < 1
    ):
        raise ValueError(
            "GRPO schedule topics_per_epoch must be a positive integer")
    slot_count = epochs * min(topics_per_epoch, len(topics))
    if slot_count > MAX_GRPO_SCHEDULE_SLOTS:
        raise ValueError(
            f"GRPO schedule exceeds {MAX_GRPO_SCHEDULE_SLOTS} slots")
    swap_count = epochs * max(len(topics) - 1, 0)
    if swap_count > MAX_GRPO_SCHEDULE_SWAPS:
        raise ValueError(
            "GRPO schedule exceeds "
            f"{MAX_GRPO_SCHEDULE_SWAPS} Fisher-Yates swaps")
    return slot_count


def validate_grpo_schedule_slots(
    raw_slots: object,
    *,
    topics: Sequence[str],
    seed: int,
    epochs: int,
    topics_per_epoch: int,
    algorithm: object,
    updates: Sequence[Mapping[str, object]],
) -> list[dict[str, Any]]:
    """Bind every declared v6 schedule slot to exact hash-shuffle replay."""
    replayed = replay_grpo_topic_schedule(
        topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=algorithm,
    )
    expected = [
        (epoch, position, topic)
        for epoch, scheduled_topics in enumerate(replayed)
        for position, topic in enumerate(scheduled_topics)
    ]
    if not isinstance(raw_slots, list) or len(raw_slots) != len(expected):
        raise ValueError(
            "GRPO schedule slots do not cover the exact replayed schedule")

    normalized: list[dict[str, Any]] = []
    update_cursor = 0
    topic_outcomes: dict[str, str] = {}
    topic_teacher_oracles: dict[str, tuple[object, object]] = {}
    expected_keys = {
        "index", "epoch", "position", "topic", "outcome", "update_index",
    }
    for index, (raw, replayed_slot) in enumerate(
        zip(raw_slots, expected, strict=True)
    ):
        if not isinstance(raw, Mapping):
            raise ValueError(f"GRPO schedule slot {index} must be an object")
        if set(raw) != expected_keys:
            raise ValueError(
                f"GRPO schedule slot {index} keys mismatch: "
                f"missing={sorted(expected_keys - set(raw))}, "
                f"extra={sorted(set(raw) - expected_keys)}")
        raw_index = raw["index"]
        if (
            isinstance(raw_index, bool)
            or not isinstance(raw_index, int)
            or raw_index != index
        ):
            raise ValueError("GRPO schedule slot indices must be contiguous")
        expected_epoch, expected_position, expected_topic = replayed_slot
        raw_epoch = raw["epoch"]
        if (
            isinstance(raw_epoch, bool)
            or not isinstance(raw_epoch, int)
            or raw_epoch != expected_epoch
        ):
            raise ValueError(f"GRPO schedule slot {index} epoch mismatch")
        raw_position = raw["position"]
        if (
            isinstance(raw_position, bool)
            or not isinstance(raw_position, int)
            or raw_position != expected_position
        ):
            raise ValueError(f"GRPO schedule slot {index} position mismatch")
        topic = require_bounded_grpo_text(
            raw["topic"], f"GRPO schedule slot {index} topic")
        if topic != expected_topic:
            raise ValueError(f"GRPO schedule slot {index} topic mismatch")
        outcome = raw["outcome"]
        if not isinstance(outcome, str) or outcome not in GRPO_SCHEDULE_OUTCOMES:
            raise ValueError(f"GRPO schedule slot {index} outcome mismatch")
        prior_outcome = topic_outcomes.setdefault(topic, outcome)
        if prior_outcome != outcome:
            raise ValueError(
                "GRPO cached topic outcome changed across schedule slots")

        update_index = raw["update_index"]
        if outcome == "updated":
            if update_index is None:
                raise ValueError(
                    f"GRPO updated schedule slot {index} requires update_index")
            if (
                isinstance(update_index, bool)
                or not isinstance(update_index, int)
                or update_index != update_cursor
                or update_cursor >= len(updates)
            ):
                raise ValueError(
                    "GRPO updated schedule slots must reference updates "
                    "contiguously")
            update = updates[update_cursor]
            if update.get("epoch") != expected_epoch:
                raise ValueError(
                    f"GRPO schedule slot {index} epoch does not match update")
            if update.get("topic") != expected_topic:
                raise ValueError(
                    f"GRPO schedule slot {index} topic does not match update")
            teacher_oracle = (
                update.get("teacher_signature"),
                update.get("teacher_oracle_sha256"),
            )
            prior_teacher_oracle = topic_teacher_oracles.setdefault(
                topic, teacher_oracle)
            if prior_teacher_oracle != teacher_oracle:
                raise ValueError(
                    "GRPO cached topic teacher oracle changed across "
                    "schedule slots")
            update_cursor += 1
        elif update_index is not None:
            raise ValueError(
                f"GRPO skipped schedule slot {index} must have null "
                "update_index")

        normalized.append({
            "index": index,
            "epoch": expected_epoch,
            "position": expected_position,
            "topic": expected_topic,
            "outcome": outcome,
            "update_index": update_index,
        })

    if update_cursor != len(updates):
        raise ValueError(
            "GRPO schedule slots do not reference every successful update")
    return normalized
