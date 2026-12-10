"""Expected V31 coverage for strict-C GRPO reward replay."""

from __future__ import annotations

from copy import deepcopy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))
sys.path.insert(0, str(HERE))

import grpo_prompt_contract as contract  # noqa: E402
import run_grpo_reinforcement as grpo  # noqa: E402
import test_validate_checkpoint_chain as fixtures  # noqa: E402
import validate_checkpoint_chain as chain  # noqa: E402


class _VerifierPosture:
    def __init__(
        self,
        *,
        container_mode: object = True,
        require_distinct_outputs: object = True,
    ) -> None:
        self.container_mode = container_mode
        self.require_distinct_outputs = require_distinct_outputs


class _RewardReplayer:
    def __init__(
        self,
        rewards: list[object] | None = None,
        *,
        container_mode: object = True,
        require_distinct_outputs: object = True,
        failure: Exception | None = None,
    ) -> None:
        self.verifier = _VerifierPosture(
            container_mode=container_mode,
            require_distinct_outputs=require_distinct_outputs,
        )
        self.rewards = list(rewards or [1.0, 2.0])
        self.failure = failure
        self.calls: list[tuple[str, list[tuple[str, bool]]]] = []

    def correctness_reward_corroborated_checked(
        self,
        code: str,
        tests: list[tuple[str, bool]],
    ) -> object:
        self.calls.append((code, list(tests)))
        if self.failure is not None:
            raise self.failure
        return self.rewards[len(self.calls) - 1]


class _UncheckedRewardReplayer:
    verifier = _VerifierPosture()

    def correctness_reward_corroborated(self, _code, _tests):
        return 1.0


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


def _material():
    rows, *_ = fixtures._fixture_grpo_candidate_material()
    tests, *_ = fixtures._fixture_grpo_teacher_test_material()
    return rows, tests


def _replay(replayer: object, rewards: object = None):
    rows, tests = _material()
    return contract.replay_grpo_teacher_correctness_rewards(
        candidate_rows=rows,
        teacher_signature="int fixture(void);",
        teacher_oracle_tests=tests,
        rewards=[1.0, 2.0] if rewards is None else rewards,
        reward_replayer=replayer,
        label="fixture",
    )


def test_v33_schema_constants_advance():
    assert chain.CHAIN_SCHEMA == "sequential-checkpoint-chain-v35"
    assert contract.GRPO_STAGE_OBSERVATION_SCHEMA == (
        "grpo-stage-observation-v15")
    assert contract.GRPO_TEACHER_CORRECTNESS_UPDATE_CONTRACT == (
        "teacher-correctness-update-v10")
    assert contract.GRPO_REWARD_REPLAY_CONTRACT == (
        "strict-c-corroborated-reward-replay-v1")


def test_v31_shared_replayer_uses_exact_candidate_and_grading_order():
    replayer = _RewardReplayer()

    evidence = _replay(replayer)

    rows, tests = _material()
    grading = [
        (row["testbench"], row["discriminating"])
        for row in tests
        if row["discriminating"] is True
    ]
    assert replayer.calls == [
        (rows[0]["code"], grading),
        (rows[1]["code"], grading),
    ]
    assert evidence == {
        "contract": "strict-c-corroborated-reward-replay-v1",
        "candidate_count": 2,
        "grading_test_count": 1,
        "replayed_rewards": [1.0, 2.0],
        "container_mode": True,
        "require_distinct_outputs": True,
        "infrastructure_fail_closed": True,
    }


@pytest.mark.parametrize(("replayer", "match"), [
    (None, "reward replayer is required"),
    (_UncheckedRewardReplayer(), "checked corroborated-correctness"),
    (_RewardReplayer(container_mode=False), "container_mode=true"),
    (_RewardReplayer(container_mode=1), "container_mode=true"),
    (_RewardReplayer(require_distinct_outputs=False),
     "require_distinct_outputs=true"),
    (_RewardReplayer(require_distinct_outputs=1),
     "require_distinct_outputs=true"),
])
def test_v31_shared_replayer_rejects_unsafe_dependency(replayer, match):
    with pytest.raises(ValueError, match=match):
        _replay(replayer)


def test_v31_shared_replayer_fails_closed_on_verifier_exception():
    with pytest.raises(ValueError, match="failed closed for candidate 0"):
        _replay(_RewardReplayer(failure=RuntimeError("sandbox unavailable")))


@pytest.mark.parametrize(("returned", "recorded", "match"), [
    ([3.0, -1.0], [1.0, 2.0], "reward replay mismatch"),
    ([4.0, 2.0], [4.0, 2.0], "canonical correctness reward domain"),
    ([True, 2.0], [1.0, 2.0], "finite number"),
])
def test_v31_shared_replayer_rejects_invalid_or_mismatched_rewards(
    returned,
    recorded,
    match,
):
    with pytest.raises(ValueError, match=match):
        _replay(_RewardReplayer(returned), rewards=recorded)


def test_v31_producer_accepts_matching_reward_replay():
    normalized = grpo._normalize_grpo_update_observations(
        [_raw_update()],
        reasoning_format="thought-legacy",
        tokenizer=fixtures._FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        seq_len=128,
        reward_replayer=_RewardReplayer(),
    )

    assert normalized[0]["rewards"] == [1.0, 2.0]


def test_v31_producer_rejects_forged_reward_vector():
    update = _raw_update()
    update["rewards"] = [3.0, -1.0]
    update.update(contract.canonical_grpo_teacher_correctness_metrics(
        update["rewards"]))

    with pytest.raises(ValueError, match="reward replay mismatch"):
        grpo._normalize_grpo_update_observations(
            [update],
            reasoning_format="thought-legacy",
            tokenizer=fixtures._FixtureGrpoTokenReplayTokenizer(),
            max_new_tokens=3,
            seq_len=128,
            reward_replayer=_RewardReplayer(),
        )


def test_v31_producer_requires_reward_replayer():
    with pytest.raises(ValueError, match="reward replayer is required"):
        grpo._normalize_grpo_update_observations(
            [_raw_update()],
            reasoning_format="thought-legacy",
            tokenizer=fixtures._FixtureGrpoTokenReplayTokenizer(),
            max_new_tokens=3,
            seq_len=128,
        )


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v31_consumers_accept_matching_reward_replay(surface):
    evidence = fixtures._validate_continuation_fixture_surface(
        "grpo", surface, _case(), reward_replayer=_RewardReplayer())

    assert evidence["current_reward_outcomes_replayed"] is True
    assert evidence["reward_replay_candidate_count"] == 2
    assert evidence["reward_outcome_truth_attested"] is False


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v31_consumers_reject_forged_reward_vector(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    update = observation["updates"][0]
    update["rewards"] = [3.0, -1.0]
    update["metrics"] = contract.canonical_grpo_teacher_correctness_metrics(
        update["rewards"])
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="reward replay mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=_RewardReplayer())


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v31_consumers_require_reward_replayer(surface):
    with pytest.raises(ValueError, match="reward replayer is required"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, _case(), reward_replayer=None)


@pytest.mark.parametrize("surface", ["observation", "sidecar"])
def test_v31_consumers_reject_historical_v12_schema(surface):
    case = _case()
    _payload, run_config, *_ = case
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation["schema"] = "grpo-stage-observation-v12"
    fixtures._rehash_grpo_case(case, observation)

    with pytest.raises(ValueError, match="schema or stage mismatch"):
        fixtures._validate_continuation_fixture_surface(
            "grpo", surface, case, reward_replayer=_RewardReplayer())


def test_v31_full_chain_requires_reward_replayer(tmp_path):
    tokenizer_path, paths = fixtures._chain(tmp_path)
    prefix = {
        stage: paths[stage]
        for stage in fixtures.STAGES[:2]
    }

    with pytest.raises(
        chain.CheckpointMetadataError,
        match="reward replayer is required",
    ):
        chain.validate_sequential_checkpoint_chain(
            prefix,
            tokenizer_path,
            grpo_reward_replayer=None,
        )


def test_v31_chain_cli_factory_builds_checked_sandbox():
    reward = chain._build_checked_grpo_reward_replayer()

    assert reward.verifier.container_mode is True
    assert reward.verifier.require_distinct_outputs is True
    assert callable(reward.correctness_reward_corroborated_checked)
