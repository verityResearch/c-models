"""Expected V32 coverage for replayable GRPO policy loss."""

from __future__ import annotations

from copy import deepcopy
import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))
sys.path.insert(0, str(HERE))

import grpo_prompt_contract as contract  # noqa: E402
import run_grpo_reinforcement as grpo  # noqa: E402
import test_grpo_reward_outcome_replay as v31  # noqa: E402
import test_validate_checkpoint_chain as fixtures  # noqa: E402
import validate_checkpoint_chain as chain  # noqa: E402
from main import GRPOLoss  # noqa: E402


def _case():
    return fixtures._grpo_v30_sidecar_case()


def _raw_update() -> dict:
    _payload, run_config, *_ = _case()
    update = deepcopy(run_config["grpo_stage_observation"]["updates"][0])
    update.pop("index")
    update["prompt"] = fixtures._fixture_grpo_prompt(
        update["topic"], update["teacher_signature"], "thought-legacy")
    update.update(update.pop("metrics"))
    return update


def _reference_policy_loss(
    rewards: list[float],
    *,
    prompt_token_count: int,
    candidate_token_ids: list[list[int]],
    rollout_width: int,
) -> float:
    shifted_width = rollout_width - 1
    masks = []
    for row in candidate_token_ids:
        padding = rollout_width - prompt_token_count - len(row)
        masks.append([
            *([False] * (prompt_token_count - 1)),
            *([True] * len(row)),
            *([False] * padding),
        ])
    logprobs = torch.zeros(
        (1, len(rewards), shifted_width), dtype=torch.float32)
    loss, _metrics = GRPOLoss(epsilon=0.2, beta=0.0)(
        logprobs,
        logprobs.detach(),
        torch.tensor([rewards], dtype=torch.float32),
        action_mask=torch.tensor([masks], dtype=torch.bool),
    )
    return float(loss)


def _canonical_policy_loss(
    rewards: list[float],
    *,
    prompt_token_count: int,
    candidate_token_ids: list[list[int]],
    rollout_width: int,
) -> float:
    helper = getattr(contract, "canonical_grpo_single_step_policy_loss")
    return helper(
        rewards,
        prompt_token_count=prompt_token_count,
        candidate_token_ids=candidate_token_ids,
        rollout_width=rollout_width,
    )


def test_v33_schema_constants_advance():
    assert chain.CHAIN_SCHEMA == "sequential-checkpoint-chain-v35"
    assert contract.GRPO_STAGE_OBSERVATION_SCHEMA == (
        "grpo-stage-observation-v15")
    assert contract.GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT == (
        "teacher-correctness-update-v10")
    assert contract.GRPO_POLICY_LOSS_REPLAY_CONTRACT == (
        "single-step-on-policy-loss-replay-v1")


@pytest.mark.parametrize(("rewards", "prompt_count", "rows"), [
    ([1.0, 2.0], 2, [[10], [11, 12, 13]]),
    ([2.0, 2.0], 1, [[10, 2], [11, 12]]),
    ([-1.0 + math.exp(-1.0 / 5.0), 1.0, 3.0], 3,
     [[10], [11, 12], [13, 14, 15]]),
    ([1.0, math.nextafter(1.0, 2.0)], 2, [[10], [11, 12]]),
])
def test_v32_policy_loss_replay_matches_live_grpo_loss(
    rewards,
    prompt_count,
    rows,
):
    width = prompt_count + max(map(len, rows))

    actual = _canonical_policy_loss(
        rewards,
        prompt_token_count=prompt_count,
        candidate_token_ids=rows,
        rollout_width=width,
    )

    assert actual == _reference_policy_loss(
        rewards,
        prompt_token_count=prompt_count,
        candidate_token_ids=rows,
        rollout_width=width,
    )


@pytest.mark.parametrize(("kwargs", "match"), [
    ({
        "rewards": None,
        "prompt_token_count": 2,
        "candidate_token_ids": [[10], [11]],
        "rollout_width": 3,
    }, "at least two"),
    ({
        "rewards": [1.0],
        "prompt_token_count": 2,
        "candidate_token_ids": [[10]],
        "rollout_width": 3,
    }, "at least two"),
    ({
        "rewards": [1.0, 2.0],
        "prompt_token_count": 0,
        "candidate_token_ids": [[10], [11]],
        "rollout_width": 1,
    }, "prompt_token_count"),
    ({
        "rewards": [1.0, 2.0],
        "prompt_token_count": 2,
        "candidate_token_ids": [[10], [11, 12]],
        "rollout_width": 99,
    }, "rollout_width"),
    ({
        "rewards": [1.0, 2.0],
        "prompt_token_count": 2,
        "candidate_token_ids": [[10]],
        "rollout_width": 3,
    }, "candidate count"),
])
def test_v32_policy_loss_replay_rejects_malformed_geometry(kwargs, match):
    helper = getattr(contract, "canonical_grpo_single_step_policy_loss")
    with pytest.raises(ValueError, match=match):
        helper(**kwargs)


def test_v32_producer_replaces_opaque_total_with_canonical_policy_loss():
    raw = _raw_update()
    raw["loss"] = 9876.5
    raw["policy_loss"] = -9876.5

    normalized = grpo._normalize_grpo_update_observations(
        [raw],
        reasoning_format="thought-legacy",
        tokenizer=fixtures._FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        seq_len=128,
        reward_replayer=v31._RewardReplayer(),
    )

    update = normalized[0]
    assert "loss" not in update
    assert update["policy_loss"] == _reference_policy_loss(
        update["rewards"],
        prompt_token_count=update["prompt_token_count"],
        candidate_token_ids=update["candidate_token_ids"],
        rollout_width=update["rollout_width"],
    )


def test_v32_policy_loss_is_token_weighted_not_candidate_weighted():
    loss = _canonical_policy_loss(
        [1.0, 2.0],
        prompt_token_count=2,
        candidate_token_ids=[[10, 2], [11, 12, 13]],
        rollout_width=5,
    )

    assert loss == _reference_policy_loss(
        [1.0, 2.0],
        prompt_token_count=2,
        candidate_token_ids=[[10, 2], [11, 12, 13]],
        rollout_width=5,
    )
    assert loss != 0.0


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v32_consumers_accept_replayed_policy_loss(surface):
    evidence = fixtures._validate_continuation_fixture_surface(
        "grpo", surface, _case(), reward_replayer=v31._RewardReplayer())

    assert evidence["policy_loss_replayed"] is True
    assert evidence["policy_loss_update_count"] == 1
    assert evidence["policy_loss_replay_device"] == "cpu"
    assert evidence["recorded_loss_component"] == "single_step_on_policy"
    assert evidence["total_optimization_loss_recorded"] is False
    assert evidence["moe_auxiliary_loss_recorded"] is False
    assert evidence["total_optimization_loss_attested"] is False
    assert evidence["cross_version_policy_loss_replay_attested"] is False
    assert evidence["accelerator_policy_loss_replay_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v32_consumers_reject_forged_policy_loss(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    update.pop("loss", None)
    update["policy_loss"] = 9876.5
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="policy loss replay mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("value", "match"), [
    (True, "finite number"),
    ("opaque", "finite number"),
    (0.0, "policy loss replay mismatch"),
])
def test_v32_consumers_reject_malformed_policy_loss(surface, value, match):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["policy_loss"] = value
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_v32_observation_hash_rejects_nonfinite_policy_loss(value):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["updates"][0]["policy_loss"] = value

    with pytest.raises(ValueError, match="finite canonical JSON"):
        fixtures._rehash_grpo_case(case, observation)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("field", "value", "match"), [
    ("advantage_eps", 1e-7, "advantage epsilon"),
    ("masked_mean_eps", 1e-7, "masked-mean epsilon"),
    ("recorded_component", "runtime_total", "component mismatch"),
    ("policy_loss_replay_contract", "forged-v0", "contract mismatch"),
    ("policy_loss_replay_device", "cuda", "device must be cpu"),
])
def test_v32_consumers_reject_loss_contract_mutations(
    surface,
    field,
    value,
    match,
):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["loss"][field] = value
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
@pytest.mark.parametrize(("field", "match"), [
    ("policy_loss_recorded", "must be true"),
    ("total_optimization_loss_recorded", "false"),
    ("moe_auxiliary_loss_recorded", "false"),
    ("total_optimization_loss_attested", "false"),
    ("cross_version_policy_loss_replay_attested", "false"),
    ("accelerator_policy_loss_replay_attested", "false"),
])
def test_v32_consumers_reject_loss_posture_mutations(surface, field, match):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation[field] = not observation[field]
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match=match):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v32_consumers_reject_legacy_opaque_loss_field(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    update["loss"] = 0.25
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="keys mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v32_consumers_reject_historical_v13_schema(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v13"
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="schema or stage mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


def test_v32_loss_settings_disclose_component_boundary():
    _payload, run_config, *_ = _case()
    observation = run_config["grpo_stage_observation"]

    assert observation["loss"] == {
        "name": "GRPOLoss",
        "epsilon": 0.2,
        "beta": 0.0,
        "advantage_eps": 1e-8,
        "masked_mean_eps": 1e-8,
        "gradient_clip_norm": 1.0,
        "recorded_component": "single_step_on_policy",
        "policy_loss_replay_contract": (
            "single-step-on-policy-loss-replay-v1"),
        "policy_loss_replay_device": "cpu",
    }
    assert observation["policy_loss_recorded"] is True
    assert observation["total_optimization_loss_recorded"] is False
    assert observation["moe_auxiliary_loss_recorded"] is False
    assert observation["total_optimization_loss_attested"] is False
    assert observation["cross_version_policy_loss_replay_attested"] is False
    assert observation["accelerator_policy_loss_replay_attested"] is False
