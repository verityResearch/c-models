"""Exact vectors and bounds for the repository-owned GRPO schedule."""

from __future__ import annotations

import random

import pytest

import grpo_prompt_contract as contract


SCHEDULE_ALGORITHM = "sha256-fisher-yates-v1"


@pytest.mark.parametrize(
    ("topics", "seed", "epochs", "topics_per_epoch", "expected"),
    [
        (["a"], 0, 3, 1, [["a"], ["a"], ["a"]]),
        (
            ["alpha", "beta", "gamma", "delta"],
            37,
            3,
            3,
            [
                ["alpha", "gamma", "beta"],
                ["alpha", "delta", "beta"],
                ["gamma", "delta", "beta"],
            ],
        ),
        (
            ["a", "b", "c", "d", "e"],
            11,
            4,
            2,
            [["a", "d"], ["b", "e"], ["e", "d"], ["c", "a"]],
        ),
        (
            ["a", "b", "c", "d", "e", "f"],
            2**64 - 1,
            2,
            4,
            [["a", "e", "b", "d"], ["a", "b", "e", "f"]],
        ),
    ],
)
def test_grpo_schedule_matches_externalized_sha256_vectors(
    topics, seed, epochs, topics_per_epoch, expected,
):
    assert contract.GRPO_SCHEDULE_ALGORITHM == SCHEDULE_ALGORITHM
    assert contract.replay_grpo_topic_schedule(
        topics,
        seed=seed,
        epochs=epochs,
        topics_per_epoch=topics_per_epoch,
        algorithm=SCHEDULE_ALGORITHM,
    ) == expected


def test_grpo_schedule_preserves_process_global_python_rng():
    random.seed(918_273)
    before = random.getstate()

    contract.replay_grpo_topic_schedule(
        ["a", "b", "c", "d"],
        seed=37,
        epochs=3,
        topics_per_epoch=3,
        algorithm=SCHEDULE_ALGORITHM,
    )

    assert random.getstate() == before


@pytest.mark.parametrize("topics", [[], ()])
def test_grpo_schedule_rejects_empty_topic_pool(topics):
    with pytest.raises(ValueError, match="topic pool must be nonempty"):
        contract.replay_grpo_topic_schedule(
            topics,
            seed=0,
            epochs=1,
            topics_per_epoch=1,
            algorithm=SCHEDULE_ALGORITHM,
        )


@pytest.mark.parametrize("seed", [-1, 2**64, True, 1.5, "7", None])
def test_grpo_schedule_rejects_seed_outside_unsigned_64_bit_domain(seed):
    with pytest.raises(ValueError, match="schedule seed"):
        contract.replay_grpo_topic_schedule(
            ["a", "b"],
            seed=seed,
            epochs=1,
            topics_per_epoch=1,
            algorithm=SCHEDULE_ALGORITHM,
        )


@pytest.mark.parametrize("algorithm", [None, True, "", "python-random-v1"])
def test_grpo_schedule_rejects_unknown_algorithm(algorithm):
    with pytest.raises(ValueError, match="schedule algorithm"):
        contract.replay_grpo_topic_schedule(
            ["a", "b"],
            seed=0,
            epochs=1,
            topics_per_epoch=1,
            algorithm=algorithm,
        )


def test_grpo_schedule_rejects_swap_work_above_bound_before_hashing(
    monkeypatch,
):
    assert contract.MAX_GRPO_SCHEDULE_SWAPS == 65_536
    calls = 0

    def reject_hash(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("over-budget geometry reached SHA-256")

    monkeypatch.setattr(contract.hashlib, "sha256", reject_hash)
    topics = [f"topic-{index}" for index in range(4096)]

    with pytest.raises(
        ValueError,
        match="GRPO schedule exceeds 65536 Fisher-Yates swaps",
    ):
        contract.replay_grpo_topic_schedule(
            topics,
            seed=37,
            epochs=17,
            topics_per_epoch=1,
            algorithm=SCHEDULE_ALGORITHM,
        )

    assert calls == 0


def test_grpo_schedule_rejects_exhausted_hash_retry_budget(monkeypatch):
    assert contract.MAX_GRPO_SCHEDULE_RETRY_ATTEMPTS == 8
    calls = 0

    class RejectedDigest:
        @staticmethod
        def digest() -> bytes:
            return b"\xff" * 32

    def always_rejected(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls > 8:
            raise AssertionError("schedule exceeded the eight-attempt budget")
        return RejectedDigest()

    monkeypatch.setattr(contract.hashlib, "sha256", always_rejected)

    with pytest.raises(ValueError, match="retry budget exhausted"):
        contract.replay_grpo_topic_schedule(
            ["a", "b", "c"],
            seed=37,
            epochs=1,
            topics_per_epoch=1,
            algorithm=SCHEDULE_ALGORITHM,
        )

    assert calls == 8
