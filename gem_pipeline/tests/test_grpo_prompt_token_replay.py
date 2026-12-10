"""Expected V30 coverage for prompt-token and rollout-geometry replay."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))
sys.path.insert(0, str(HERE))

import grpo_prompt_contract as contract  # noqa: E402
import run_grpo_reinforcement as grpo  # noqa: E402
import test_validate_checkpoint_chain as fixtures  # noqa: E402
import validate_checkpoint_chain as chain  # noqa: E402


PROMPT_IDS = [20, 21]
ACTION_ROWS = [[10, 2], [11, 12, 13]]


class _PromptReplayTokenizer(fixtures._FixtureGrpoTokenReplayTokenizer):
    pad_id = 0

    def __init__(self, encoded_prompt: list[int] | None = None):
        self.encoded_prompt = list(encoded_prompt or PROMPT_IDS)
        self.encode_calls = 0

    def encode(self, _prompt: str) -> list[int]:
        self.encode_calls += 1
        return list(self.encoded_prompt)


class _GeneratedRows:
    def __init__(self, rows: list[list[int]]):
        self.rows = rows

    def generate(self, base, **_kwargs):
        return torch.tensor(self.rows, dtype=torch.long, device=base.device)


def _prompt() -> str:
    return fixtures._fixture_grpo_prompt(
        "fixture topic", "int fixture(void);", "thought-legacy")


def _rollout_projection(
    prompt_ids: list[int] = PROMPT_IDS,
    action_rows: list[list[int]] = ACTION_ROWS,
) -> dict[str, object]:
    width = max(len(prompt_ids) + len(row) for row in action_rows)
    padded_inputs = []
    action_masks = []
    for row in action_rows:
        padding = width - len(prompt_ids) - len(row)
        padded_inputs.append([*prompt_ids, *row, *([0] * padding)])
        action_masks.append(
            [False] * len(prompt_ids)
            + [True] * len(row)
            + [False] * padding
        )
    input_digests = [
        fixtures.canonical_json_sha256(row) for row in padded_inputs
    ]
    mask_digests = [
        fixtures.canonical_json_sha256(row) for row in action_masks
    ]
    return {
        "prompt_token_ids": list(prompt_ids),
        "prompt_token_count": len(prompt_ids),
        "prompt_token_sha256": fixtures.canonical_json_sha256(prompt_ids),
        "rollout_input_sha256": input_digests,
        "rollout_input_batch_sha256": fixtures.canonical_json_sha256(
            input_digests),
        "action_mask_sha256": mask_digests,
        "action_mask_batch_sha256": fixtures.canonical_json_sha256(
            mask_digests),
        "rollout_width": width,
        "action_mask_true_count": sum(map(len, action_rows)),
    }


def _v30_case():
    return fixtures._grpo_v30_sidecar_case()


def _raw_v30_update() -> dict:
    _payload, run_config, *_ = _v30_case()
    update = deepcopy(run_config["grpo_stage_observation"]["updates"][0])
    update.pop("index")
    update["prompt"] = _prompt()
    update.update(update.pop("metrics"))
    return update


def _normalize_rollout(
    *,
    tokenizer: object,
    prompt: object | None = None,
    prompt_ids: object = PROMPT_IDS,
    seq_len: object = 128,
) -> dict[str, object]:
    rows, *_ = fixtures._fixture_grpo_candidate_material()
    completions, *_rest, closed = (
        fixtures._fixture_grpo_completion_material())
    return contract.normalize_grpo_rollout_token_material(
        prompt=_prompt() if prompt is None else prompt,
        prompt_token_ids=prompt_ids,
        candidate_token_ids=ACTION_ROWS,
        candidate_eos_terminated=[True, False],
        candidate_completions=completions,
        candidate_rows=rows,
        candidate_reasoning_closed=closed,
        tokenizer=tokenizer,
        seq_len=seq_len,
        max_new_tokens=3,
        label="fixture",
    )


def _candidates(*, prompt_ids: list[int] = PROMPT_IDS) -> list[dict]:
    rows, *_ = fixtures._fixture_grpo_candidate_material()
    completions, *_rest, closed = (
        fixtures._fixture_grpo_completion_material())
    return [
        {
            **row,
            "decoded_completion": completion,
            "reasoning_closed": is_closed,
            "candidate_token_ids": token_ids,
            "prompt_token_ids": list(prompt_ids),
        }
        for row, completion, is_closed, token_ids in zip(
            rows, completions, closed, ACTION_ROWS, strict=True)
    ]


def test_v33_schema_constants_advance():
    assert chain.CHAIN_SCHEMA == "sequential-checkpoint-chain-v35"
    assert contract.GRPO_STAGE_OBSERVATION_SCHEMA == (
        "grpo-stage-observation-v15")
    assert contract.GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT == (
        "teacher-correctness-update-v10")


def test_v30_shared_rollout_normalizer_replays_prompt_and_geometry():
    tokenizer = _PromptReplayTokenizer([20, 21, 29])
    rows, *_ = fixtures._fixture_grpo_candidate_material()
    completions, *_rest, closed = (
        fixtures._fixture_grpo_completion_material())

    material = contract.normalize_grpo_rollout_token_material(
        prompt=_prompt(),
        prompt_token_ids=PROMPT_IDS,
        candidate_token_ids=ACTION_ROWS,
        candidate_eos_terminated=[True, False],
        candidate_completions=completions,
        candidate_rows=rows,
        candidate_reasoning_closed=closed,
        tokenizer=tokenizer,
        seq_len=2,
        max_new_tokens=3,
        label="fixture",
    )

    for key, value in _rollout_projection().items():
        assert material[key] == value
    assert tokenizer.encode_calls == 1


def test_v30_producer_normalization_replays_prompt_tokens():
    tokenizer = _PromptReplayTokenizer()

    normalized = grpo._normalize_grpo_update_observations(
        [_raw_v30_update()],
        reasoning_format="thought-legacy",
        tokenizer=tokenizer,
        max_new_tokens=3,
        seq_len=128,
        reward_replayer=fixtures._FixtureGrpoRewardReplayer(),
    )

    for key, value in _rollout_projection().items():
        assert normalized[0][key] == value
    assert tokenizer.encode_calls == 1


def test_v30_candidate_observation_captures_shared_prompt_tokens():
    tokenizer = _PromptReplayTokenizer()

    material = grpo._candidate_observation(
        _candidates(),
        prompt=_prompt(),
        tokenizer=tokenizer,
        seq_len=128,
        max_new_tokens=3,
    )

    for key, value in _rollout_projection().items():
        assert material[key] == value


def test_v30_rollout_rejects_generated_prompt_prefix_drift():
    tokenizer = _PromptReplayTokenizer()
    model = _GeneratedRows([
        [19, 21, 10, 2],
        [19, 21, 10, 2],
    ])

    with pytest.raises(ValueError, match="generated prompt prefix"):
        grpo.build_rollout_batch(
            model,
            tokenizer,
            _prompt(),
            group_size=2,
            max_new_tokens=3,
            seq_len=128,
            temperature=1.0,
            top_k=2,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v30_consumers_replay_prompt_tokens_and_geometry(surface):
    tokenizer = _PromptReplayTokenizer()

    evidence = fixtures._validate_continuation_fixture_surface(
        "grpo", surface, _v30_case(), tokenizer=tokenizer)

    assert evidence["raw_prompt_token_ids_recorded"] is True
    assert evidence["prompt_token_material_replayed"] is True
    assert evidence["prompt_token_count"] == 2
    assert evidence["rollout_input_geometry_replayed"] is True
    assert evidence["rollout_input_row_count"] == 2
    assert evidence["action_mask_true_count"] == 5
    assert evidence["tokenizer_encode_replayed"] is True
    assert tokenizer.encode_calls == 1


def test_v30_control_v29_action_token_helper_still_accepts():
    rows, *_ = fixtures._fixture_grpo_candidate_material()
    completions, *_rest, closed = (
        fixtures._fixture_grpo_completion_material())

    material = contract.normalize_grpo_candidate_token_material(
        candidate_token_ids=ACTION_ROWS,
        candidate_eos_terminated=[True, False],
        candidate_completions=completions,
        candidate_rows=rows,
        candidate_reasoning_closed=closed,
        tokenizer=_PromptReplayTokenizer(),
        max_new_tokens=3,
        label="fixture",
    )

    assert material["candidate_token_count"] == 5


def test_v30_control_rollout_accepts_exact_generated_prompt_prefix():
    tokenizer = _PromptReplayTokenizer()
    model = _GeneratedRows([
        [20, 21, 10, 2],
        [20, 21, 10, 2],
    ])

    input_ids, action_mask, candidates = grpo.build_rollout_batch(
        model,
        tokenizer,
        _prompt(),
        group_size=2,
        max_new_tokens=3,
        seq_len=128,
        temperature=1.0,
        top_k=2,
        device=torch.device("cpu"),
    )

    assert input_ids.tolist() == [[20, 21, 10, 2], [20, 21, 10, 2]]
    assert action_mask.tolist() == [
        [False, False, True, True],
        [False, False, True, True],
    ]
    assert [row["candidate_token_ids"] for row in candidates] == [
        [10, 2], [10, 2]]


def test_v30_control_canonical_projection_is_stable():
    assert _rollout_projection() == _rollout_projection(
        list(PROMPT_IDS), [list(row) for row in ACTION_ROWS])


@pytest.mark.parametrize(("mutation", "match"), [
    ("prompt_container", "prompt token row must be a list"),
    ("prompt_empty", "prompt token row must contain 1 to 128 IDs"),
    ("prompt_too_long", "prompt token row must contain 1 to 2 IDs"),
    ("prompt_bool", "must be a non-boolean integer"),
    ("prompt_negative", "outside tokenizer vocabulary"),
    ("prompt_large", "outside tokenizer vocabulary"),
    ("encode_container", "tokenizer encode must return a list"),
    ("encode_empty", "encoded prompt token row must contain"),
    ("encode_mismatch", "held-tokenizer encode does not match"),
    ("encode_failure", "failed held-tokenizer encode"),
    ("pad_bool", "tokenizer pad_id is invalid"),
    ("pad_large", "tokenizer pad_id is invalid"),
    ("seq_len_bool", "seq_len must be a positive integer"),
    ("invalid_utf8", "prompt must be valid UTF-8 text"),
])
def test_v30_shared_rollout_normalizer_rejects_hostile_prompt_material(
    mutation,
    match,
):
    tokenizer = _PromptReplayTokenizer()
    prompt: object | None = None
    prompt_ids: object = list(PROMPT_IDS)
    seq_len: object = 128
    if mutation == "prompt_container":
        prompt_ids = tuple(PROMPT_IDS)
    elif mutation == "prompt_empty":
        prompt_ids = []
    elif mutation == "prompt_too_long":
        prompt_ids = [20, 21, 22]
        seq_len = 2
    elif mutation == "prompt_bool":
        prompt_ids = [True, 21]
    elif mutation == "prompt_negative":
        prompt_ids = [-1, 21]
    elif mutation == "prompt_large":
        prompt_ids = [20, tokenizer.vocab_size]
    elif mutation == "encode_container":
        tokenizer.encode = lambda _value: tuple(PROMPT_IDS)
    elif mutation == "encode_empty":
        tokenizer.encoded_prompt = []
    elif mutation == "encode_mismatch":
        tokenizer.encoded_prompt = [22, 23]
    elif mutation == "encode_failure":
        def fail_encode(_value):
            raise ValueError("fixture encode failure")

        tokenizer.encode = fail_encode
    elif mutation == "pad_bool":
        tokenizer.pad_id = True
    elif mutation == "pad_large":
        tokenizer.pad_id = tokenizer.vocab_size
    elif mutation == "seq_len_bool":
        seq_len = True
    elif mutation == "invalid_utf8":
        prompt = "\ud800"
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match=match):
        _normalize_rollout(
            tokenizer=tokenizer,
            prompt=prompt,
            prompt_ids=prompt_ids,
            seq_len=seq_len,
        )


@pytest.mark.parametrize(("field", "match"), [
    ("prompt_token_ids", "held-tokenizer encode does not match"),
    ("prompt_token_count", "prompt token count replay mismatch"),
    ("prompt_token_sha256", "prompt token digest replay mismatch"),
    ("rollout_input_sha256", "rollout input row digest replay mismatch"),
    ("rollout_input_batch_sha256", "rollout input batch replay mismatch"),
    ("action_mask_sha256", "action mask row digest replay mismatch"),
    ("action_mask_batch_sha256", "action mask batch replay mismatch"),
    ("rollout_width", "rollout width replay mismatch"),
    ("action_mask_true_count", "action-mask true count replay mismatch"),
])
def test_v30_producer_rejects_unreplayed_rollout_projection(field, match):
    update = _raw_v30_update()
    if field == "prompt_token_ids":
        update[field] = [20, 22]
    elif field in {"rollout_input_sha256", "action_mask_sha256"}:
        update[field][0] = "a" * 64
    elif field.endswith("sha256"):
        update[field] = "a" * 64
    else:
        update[field] += 1

    with pytest.raises(ValueError, match=match):
        grpo._normalize_grpo_update_observations(
            [update],
            reasoning_format="thought-legacy",
            tokenizer=_PromptReplayTokenizer(),
            max_new_tokens=3,
            seq_len=128,
            reward_replayer=fixtures._FixtureGrpoRewardReplayer(),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("field", "match"), [
    ("prompt_token_ids", "held-tokenizer encode does not match"),
    ("prompt_token_count", "prompt token count replay mismatch"),
    ("prompt_token_sha256", "prompt token digest replay mismatch"),
    ("rollout_input_sha256", "rollout input row digest replay mismatch"),
    ("rollout_input_batch_sha256", "rollout input batch replay mismatch"),
    ("action_mask_sha256", "action mask row digest replay mismatch"),
    ("action_mask_batch_sha256", "action mask batch replay mismatch"),
    ("rollout_width", "rollout width replay mismatch"),
    ("action_mask_true_count", "action-mask true count replay mismatch"),
])
def test_v30_consumers_reject_unreplayed_rollout_projection(
    surface,
    field,
    match,
):
    case = _v30_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    if field == "prompt_token_ids":
        update[field] = [20, 22]
    elif field in {"rollout_input_sha256", "action_mask_sha256"}:
        update[field][0] = "a" * 64
    elif field.endswith("sha256"):
        update[field] = "a" * 64
    else:
        update[field] += 1
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v30_consumers_require_raw_prompt_token_attestation(surface):
    case = _v30_case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["raw_prompt_token_ids_recorded"] = False
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="raw_prompt_token_ids_recorded"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case)


def test_v30_candidate_observation_rejects_prompt_disagreement():
    candidates = _candidates()
    candidates[1]["prompt_token_ids"] = [20, 22]

    with pytest.raises(ValueError, match="shared rollout prompt"):
        grpo._candidate_observation(
            candidates,
            prompt=_prompt(),
            tokenizer=_PromptReplayTokenizer(),
            seq_len=128,
            max_new_tokens=3,
        )


def test_v30_producer_rejects_stale_padding_geometry():
    tokenizer = _PromptReplayTokenizer()
    tokenizer.pad_id = 1

    with pytest.raises(ValueError, match="rollout input row digest replay"):
        grpo._normalize_grpo_update_observations(
            [_raw_v30_update()],
            reasoning_format="thought-legacy",
            tokenizer=tokenizer,
            max_new_tokens=3,
            seq_len=128,
            reward_replayer=fixtures._FixtureGrpoRewardReplayer(),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v30_consumers_reject_stale_padding_geometry(surface):
    tokenizer = _PromptReplayTokenizer()
    tokenizer.pad_id = 1

    with pytest.raises(ValueError, match="rollout input row digest replay"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, _v30_case(), tokenizer=tokenizer)


def test_v30_rollout_and_replay_share_unequal_length_padding_geometry():
    tokenizer = _PromptReplayTokenizer()
    tokenizer.pad_id = 1
    model = _GeneratedRows([
        [20, 21, 10, 2, 31],
        [20, 21, 11, 12, 13],
    ])

    input_ids, action_mask, candidates = grpo.build_rollout_batch(
        model,
        tokenizer,
        _prompt(),
        group_size=2,
        max_new_tokens=3,
        seq_len=128,
        temperature=1.0,
        top_k=2,
        device=torch.device("cpu"),
    )
    material = grpo._candidate_observation(
        candidates,
        prompt=_prompt(),
        tokenizer=tokenizer,
        seq_len=128,
        max_new_tokens=3,
    )

    assert input_ids.tolist() == [
        [20, 21, 10, 2, 1],
        [20, 21, 11, 12, 13],
    ]
    assert action_mask.tolist() == [
        [False, False, True, True, False],
        [False, False, True, True, True],
    ]
    for key, value in _rollout_projection(
        PROMPT_IDS, ACTION_ROWS,
    ).items():
        if key not in {"rollout_input_sha256", "rollout_input_batch_sha256"}:
            assert material[key] == value
    pad_one_projection = fixtures._fixture_grpo_rollout_projection(
        PROMPT_IDS, ACTION_ROWS, pad_id=1)
    assert material["rollout_input_sha256"] == pad_one_projection[
        "rollout_input_sha256"]
    assert material["rollout_input_batch_sha256"] == pad_one_projection[
        "rollout_input_batch_sha256"]
