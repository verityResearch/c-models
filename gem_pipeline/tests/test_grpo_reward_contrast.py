"""Expected V34 coverage for nonzero GRPO reward contrast."""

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
import test_grpo_real as real  # noqa: E402
import test_grpo_reward_outcome_replay as v31  # noqa: E402
import test_validate_checkpoint_chain as fixtures  # noqa: E402
import validate_checkpoint_chain as chain  # noqa: E402
from checkpoint_metadata import training_state_path  # noqa: E402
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


def _set_equal_rewards(update: dict) -> None:
    update["rewards"] = [3.0] * update["candidate_count"]
    metrics = contract.canonical_grpo_teacher_correctness_metrics(
        update["rewards"])
    if "metrics" in update:
        update["metrics"] = metrics
    else:
        update.update(metrics)
    update["policy_loss"] = contract.canonical_grpo_single_step_policy_loss(
        update["rewards"],
        prompt_token_count=update["prompt_token_count"],
        candidate_token_ids=update["candidate_token_ids"],
        rollout_width=update["rollout_width"],
    )


def _equal_reward_case():
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    _set_equal_rewards(observation["updates"][0])
    return fixtures._rehash_grpo_case(case, observation)


def test_v34_schema_constants_advance():
    assert chain.CHAIN_SCHEMA == "sequential-checkpoint-chain-v35"
    assert contract.GRPO_STAGE_OBSERVATION_SCHEMA == (
        "grpo-stage-observation-v15")
    assert contract.GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT == (
        "teacher-correctness-update-v10")


def test_v34_shared_update_validator_rejects_zero_reward_contrast():
    rewards = [3.0, 3.0]

    with pytest.raises(ValueError, match="positive reward contrast"):
        contract.validate_grpo_teacher_correctness_update(
            reward_mode="teacher_correctness",
            rewards=rewards,
            candidate_count=2,
            blend_weight=1.0,
            metrics=contract.canonical_grpo_teacher_correctness_metrics(
                rewards),
            label="equal-reward fixture",
        )


def test_v34_shared_update_validator_rejects_float32_collapsed_contrast():
    rewards = [
        -1.0 + math.exp(-error_count / 5.0)
        for error_count in (100, 101)
    ]
    assert rewards[0] != rewards[1]
    assert torch.tensor(rewards, dtype=torch.float32).unique().numel() == 1

    with pytest.raises(ValueError, match="positive reward contrast"):
        contract.validate_grpo_teacher_correctness_update(
            reward_mode="teacher_correctness",
            rewards=rewards,
            candidate_count=2,
            blend_weight=1.0,
            metrics=contract.canonical_grpo_teacher_correctness_metrics(
                rewards),
            label="float32-collapsed fixture",
        )


def test_v34_live_step_rejects_before_scheduler_or_parameter_mutation():
    trainer, tokenizer = real._tiny()
    model = trainer.model
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters()
         if parameter.requires_grad],
        lr=1e-2,
    )
    scheduler = grpo.RewardScheduler()
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    with pytest.raises(ValueError, match="positive reward contrast"):
        grpo.grpo_step(
            model,
            optimizer,
            GRPOLoss(epsilon=0.2),
            tokenizer,
            grpo.PROMPT_TEMPLATE.format(topic="Recursion"),
            real._FakeRewardEngine([3.0]),
            scheduler,
            group_size=2,
            max_new_tokens=4,
            seq_len=24,
            tests=[("disc_tb", True)],
        )

    assert scheduler.success_history == []
    assert optimizer.state == {}
    assert all(
        torch.equal(parameter.detach(), before[name])
        for name, parameter in model.named_parameters()
    )


def test_v34_producer_normalization_rejects_zero_reward_contrast():
    update = _raw_update()
    _set_equal_rewards(update)

    with pytest.raises(ValueError, match="positive reward contrast"):
        grpo._normalize_grpo_update_observations(
            [update],
            reasoning_format="thought-legacy",
            tokenizer=fixtures._FixtureGrpoTokenReplayTokenizer(),
            max_new_tokens=3,
            seq_len=128,
            reward_replayer=v31._RewardReplayer([3.0, 3.0]),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v34_consumers_reject_zero_reward_contrast(surface):
    with pytest.raises(ValueError, match="positive reward contrast"):
        fixtures._validate_continuation_fixture_surface(
            "grpo",
            surface,
            _equal_reward_case(),
            reward_replayer=v31._RewardReplayer([3.0, 3.0]),
        )


def test_v34_full_chain_rejects_zero_reward_contrast(tmp_path):
    tokenizer_path, paths = fixtures._chain(tmp_path)
    grpo_path = paths["grpo"]
    payload = torch.load(
        training_state_path(grpo_path), map_location="cpu", weights_only=True)
    run_config = dict(payload["run_config"])
    observation = deepcopy(run_config["grpo_stage_observation"])
    _set_equal_rewards(observation["updates"][0])
    fixtures._rehash_grpo_case(
        (
            payload,
            run_config,
            payload["checkpoint_sha256"],
            fixtures.TinyLanguageModel(
                vocab_size=run_config["vocab_size"], **fixtures.ARCHITECTURE),
            observation["parent"]["checkpoint_sha256"],
            observation["parent"]["sidecar_sha256"],
        ),
        observation,
    )
    torch.save(payload, training_state_path(grpo_path))

    with pytest.raises(ValueError, match="positive reward contrast"):
        fixtures._validate_chain(
            {"milestone1": paths["milestone1"], "grpo": grpo_path},
            tokenizer_path,
            grpo_reward_replayer=fixtures._FixtureGrpoRewardReplayer(
                [3.0, 3.0]),
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v34_consumers_reject_historical_v14(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v14"
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="schema or stage mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=v31._RewardReplayer())


def test_v34_consumers_report_reward_contrast_boundary():
    evidence = fixtures._validate_continuation_fixture_surface(
        "grpo", "observation", _case(),
        reward_replayer=v31._RewardReplayer())

    assert evidence["reward_contrast_bound"] is True
    assert evidence["positive_reward_contrast_update_count"] == 1
    assert evidence["zero_reward_contrast_updates_accepted"] is False
    assert evidence["training_process_attested"] is False
    assert evidence["causal_process_attested"] is False
