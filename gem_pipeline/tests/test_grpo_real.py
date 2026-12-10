import os, random, sys, tempfile
from types import SimpleNamespace
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # gem_pipeline/
from main import create_train_from_scratch_trainer, TrainingRunConfig, GRPOLoss
from tokenizer import ReasoningTokenizer
import run_grpo_reinforcement as grpo


class _FakeRewardEngine:
    """Matches VerificationReward's batch interface (batch_rewards / batch_shaped_rewards)
    so the gradient path is testable without invoking GCC."""
    def __init__(self, tiers=(3.0, 1.0, 0.0, -1.0)):
        self.tiers = list(tiers)
        self.seen = []
        self.verifier = type("VerifierPosture", (), {
            "container_mode": True,
            "require_distinct_outputs": True,
        })()

    def batch_rewards(self, cands):
        assert all("code" in c and "testbench" in c for c in cands)   # real parsed candidates
        r = self.tiers[: len(cands)]
        self.seen.append(r)
        return r

    def batch_shaped_rewards(self, cands):
        return self.batch_rewards(cands)

    def correctness_reward_corroborated_checked(self, _code, _tests):
        return self.tiers[0]


def _tiny():
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30),
                                   vocab_size=512)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4, seq_len=24)
    trainer = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    return trainer, tok


def _teacher_telemetry(profile):
    return SimpleNamespace(
        model_name="fixture-teacher",
        base_url="http://127.0.0.1:8000/v1",
        max_tokens=256,
        reasoning_effort=None,
        samples_per_call=2,
        teacher_profile=profile,
    )


@pytest.mark.parametrize("profile", ["auto", "compact", "standard"])
def test_teacher_observation_accepts_canonical_profile(profile):
    assert grpo._teacher_observation(_teacher_telemetry(profile))[
        "teacher_profile"
    ] == profile


@pytest.mark.parametrize(
    "profile", ["fixture", "production", "STANDARD", " standard "]
)
def test_teacher_observation_rejects_unsupported_profile(profile):
    with pytest.raises(ValueError, match="teacher profile.*supported"):
        grpo._teacher_observation(_teacher_telemetry(profile))


def test_grpo_step_is_real_and_updates_weights():
    trainer, tok = _tiny()
    model = trainer.model
    # Injected reward with genuine variance -> non-degenerate group advantages.
    engine = _FakeRewardEngine()

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    m = grpo.grpo_step(model, optimizer, GRPOLoss(epsilon=0.2), tok,
                       grpo.PROMPT_TEMPLATE.format(topic="Recursion"), engine, grpo.RewardScheduler(),
                       group_size=4, max_new_tokens=6, seq_len=24, oracle_free_ok=True)  # gradient-math test

    assert engine.seen, "reward fn must have been called on real rollout candidates"
    assert torch.isfinite(torch.tensor(m["loss"]))
    assert len(m["rewards"]) == 4
    assert len(m["prompt_sha256"]) == 64
    assert len(m["candidate_rows"]) == 4
    assert all(set(row) == {"code", "testbench"}
               for row in m["candidate_rows"])
    assert len(m["candidate_completions"]) == 4
    assert len(m["candidate_completion_sha256"]) == 4
    assert len(m["candidate_completion_batch_sha256"]) == 64
    assert len(m["candidate_reasoning_closed"]) == 4
    assert len(m["candidate_token_ids"]) == 4
    assert all(1 <= len(row) <= 6 for row in m["candidate_token_ids"])
    assert len(m["candidate_token_sha256"]) == 4
    assert all(len(digest) == 64 for digest in m["candidate_token_sha256"])
    assert len(m["candidate_token_batch_sha256"]) == 64
    assert len(m["candidate_eos_terminated"]) == 4
    assert "candidate_code_utf8_bytes" not in m
    assert "candidate_testbench_utf8_bytes" not in m
    assert m["candidate_count"] == 4
    assert len(m["candidate_sha256"]) == 4
    assert all(len(digest) == 64 for digest in m["candidate_sha256"])
    assert len(m["candidate_batch_sha256"]) == 64
    assert m["reward_mode"] == "oracle_free_test_only"
    assert m["grading_tests_sha256"] is None
    assert m["oracle_test_count"] == 0
    # The hallmark of a REAL optimisation step: at least one weight moved.
    moved = [n for n, p in model.named_parameters() if not torch.allclose(p.detach(), before[n])]
    assert moved, "GRPO step did not update any weights -- gradient path is not wired"


def test_grpo_step_clips_gradients_before_optimizer_step(monkeypatch):
    trainer, tok = _tiny()
    optimizer = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    seen = []
    real_step = optimizer.step

    def fake_clip(params, max_norm):
        params = list(params)
        assert params
        assert max_norm == 1.0
        seen.append("clip")
        return torch.tensor(0.0)

    def wrapped_step(*args, **kwargs):
        seen.append("step")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", fake_clip)
    monkeypatch.setattr(optimizer, "step", wrapped_step)

    grpo.grpo_step(trainer.model, optimizer, GRPOLoss(epsilon=0.2), tok,
                   grpo.PROMPT_TEMPLATE.format(topic="Recursion"), _FakeRewardEngine(),
                   grpo.RewardScheduler(), group_size=4, max_new_tokens=6,
                   seq_len=24, oracle_free_ok=True)

    assert seen[:2] == ["clip", "step"]


def test_grpo_step_non_finite_reward_does_not_mutate_scheduler():
    # codex LOW-MED: a non-finite reward must raise BEFORE scheduler.update -- else success_history is partially
    # mutated, then the GRPOLoss aborts -> a partial record a retry double-counts.
    import pytest
    trainer, tok = _tiny()
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    engine = _FakeRewardEngine(tiers=(float("inf"), 0.0, 0.0, 0.0))   # injected non-finite reward
    sched = grpo.RewardScheduler()
    with pytest.raises(ValueError, match="non-finite reward before scheduler update"):
        grpo.grpo_step(trainer.model, opt, GRPOLoss(epsilon=0.2), tok,
                       grpo.PROMPT_TEMPLATE.format(topic="Recursion"), engine, sched,
                       group_size=4, max_new_tokens=6, seq_len=24, oracle_free_ok=True)
    assert sched.success_history == []        # the failed step did NOT mutate the scheduler


def test_grpo_step_rejects_degenerate_configs():
    # codex MED: group_size<2 (no within-group advantage) + max_new_tokens<1 (no rollout) give NO learning
    # signal, but weight-decay would still move + SAVE a non-learning checkpoint. Refuse the degenerate config
    # (the validation fires BEFORE the rollout, so this is fast).
    import pytest
    trainer, tok = _tiny()
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    args = (trainer.model, opt, GRPOLoss(epsilon=0.2), tok,
            grpo.PROMPT_TEMPLATE.format(topic="Recursion"), _FakeRewardEngine(), grpo.RewardScheduler())
    with pytest.raises(ValueError, match="group_size >= 2"):
        grpo.grpo_step(*args, group_size=1, max_new_tokens=6, seq_len=24, oracle_free_ok=True)
    with pytest.raises(ValueError, match="max_new_tokens >= 1"):
        grpo.grpo_step(*args, group_size=4, max_new_tokens=0, seq_len=24, oracle_free_ok=True)


def test_run_grpo_loops_over_prompts():
    trainer, tok = _tiny()
    hist = grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([2.0, -1.0, 0.5, 1.0]),
                         ["Recursion", "Pointers", "Arrays"], epochs=2, topics_per_epoch=2,
                         group_size=4, max_new_tokens=4, seq_len=24, lr=1e-2,
                         oracle_free_ok=True)  # gradient-loop test: no teacher oracle, test-only path
    assert len(hist) == 4                                          # 2 epochs * 2 topics
    assert all("loss" in h and "advantage_mean" in h for h in hist)


def test_run_grpo_rejects_nonfinite_lr():
    # codex MED: run_grpo (the library entry -- tests call it directly) must reject lr=inf BEFORE AdamW + the
    # destructive update. PyTorch AdamW accepts inf and would corrupt every param while returning a normal
    # non-empty history (the CLI main() save guard never runs for a library caller). Fail fast at entry.
    import pytest
    trainer, tok = _tiny()
    # codex residual: bool (True is numeric, math.isfinite(True) passes -> ran as 1.0) + non-numeric rejected.
    for bad in [float("inf"), float("nan"), 0.0, -1e-3, True, "x", None]:
        with pytest.raises(ValueError, match="finite positive lr"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), ["Recursion"],
                          group_size=4, max_new_tokens=4, seq_len=24, lr=bad, oracle_free_ok=True)


def test_grpo_step_rejects_malformed_seq_len():
    # codex MED: seq_len slices the prompt; None -> whole prompt, True -> 1, -1 -> drops last token, 0 -> crash.
    # Each silently changes the rollout context -> metrics incomparable to the configured experiment.
    import pytest
    trainer, tok = _tiny()
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    args = (trainer.model, opt, GRPOLoss(epsilon=0.2), tok,
            grpo.PROMPT_TEMPLATE.format(topic="Recursion"), _FakeRewardEngine(), grpo.RewardScheduler())
    for bad in [0, -1, True, None, 1.5]:
        with pytest.raises(ValueError, match="seq_len to be a positive int"):
            grpo.grpo_step(*args, group_size=4, max_new_tokens=4, seq_len=bad, oracle_free_ok=True)


def test_reward_scheduler_rejects_invalid_params():
    # codex MED: threshold (success rate [0,1]) + k (positive sigmoid steepness) silently corrupt the
    # shaped<->strict reward blend schedule if out-of-domain (invert/pin/flatten/NaN-propagate).
    import pytest
    for bad in [-0.1, 1.1, float("nan"), float("inf"), True, "x", None]:
        with pytest.raises(ValueError, match="threshold must be a finite success rate"):
            grpo.RewardScheduler(threshold=bad)
    for bad in [0.0, -1.0, float("nan"), float("inf"), True, "x", None]:
        with pytest.raises(ValueError, match="k must be a finite positive"):
            grpo.RewardScheduler(k=bad)


def test_sigmoid_overflow_safe_with_large_k():
    # codex LOW-MED: a large finite k -> x = k*(rate-threshold) < -709 -> math.exp(-x) OverflowError.
    # Overflow-safe sigmoid saturates to 0 instead; get_blend_weight() must not crash.
    assert grpo.sigmoid(-1000.0) == 0.0 and grpo.sigmoid(1000.0) == 1.0
    sched = grpo.RewardScheduler(threshold=0.5, k=1e6)        # huge but finite + positive -> valid config
    sched.success_history = [False] * 10                      # rate 0 << threshold -> x ~ -5e5
    w = sched.get_blend_weight()
    assert 0.0 <= w <= 1.0                                    # no OverflowError


def test_reward_scheduler_does_not_count_wrong_output_tier_as_success():
    sched = grpo.RewardScheduler()

    sched.update([2.0, 3.0])

    assert sched.success_history == [False, True]


def test_grpo_step_consumes_moe_aux_in_policy_loss(monkeypatch):
    _, tok = _tiny()
    cfg = TrainingRunConfig(
        mode="scratch", vocab_size=tok.vocab_size, d_model=32,
        num_heads=4, seq_len=24, use_moe=True, num_experts=2,
        moe_top_k=1, moe_aux_coef=0.2)
    trainer = create_train_from_scratch_trainer(
        cfg, with_reference=False, tokenizer=tok)
    model = trainer.model
    calls = []
    original_consume = model.consume_moe_aux

    def tracked_consume():
        calls.append(model._moe_aux_accum is not None)
        return original_consume()

    monkeypatch.setattr(model, "consume_moe_aux", tracked_consume)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2)

    grpo.grpo_step(
        model, opt, GRPOLoss(epsilon=0.2), tok,
        grpo.PROMPT_TEMPLATE.format(topic="Recursion"),
        _FakeRewardEngine(), grpo.RewardScheduler(), group_size=4,
        max_new_tokens=4, seq_len=24, oracle_free_ok=True)

    assert calls == [False, True]  # clear first, then consume this policy forward
    assert model._moe_aux_accum is None


def test_build_rollout_batch_rejects_empty_prompt():
    # codex LOW-MED: empty prompt -> 0 tokens -> empty base tensor -> reshape crash. Clean boundary error.
    import pytest
    trainer, tok = _tiny()
    dev = next(trainer.model.parameters()).device
    with pytest.raises(ValueError, match="prompt encoded to 0 tokens"):
        grpo.build_rollout_batch(trainer.model, tok, "", group_size=2, max_new_tokens=4, seq_len=24,
                                 temperature=1.0, top_k=50, device=dev)


def test_format_reasoning_prompt_follows_explicit_checkpoint_format():
    native = type("Native", (), {"has_native_think_tokens": True})()
    legacy = type("Legacy", (), {"has_native_think_tokens": False})()

    assert grpo.format_reasoning_prompt(
        "topic", native, reasoning_format="think-v1").endswith(
        "\n<think>\n")
    assert grpo.format_reasoning_prompt(
        "topic", legacy, signature="int f(void)",
        reasoning_format="thought-legacy").endswith(
        "\n<thought>\n")
    assert grpo.format_reasoning_prompt("topic", native).endswith(
        "\n<thought>\n")


def test_build_rollout_batch_rejects_malformed_rollout_config():
    # codex LOW-MED: the public helper must enforce the same group_size/max_new_tokens contract as grpo_step
    # for direct callers (group_size=0 -> raw max() error; =1 -> degenerate one-sample rollout; float/bool slip
    # grpo_step's looser `< 2`). isinstance guards catch all of those here.
    import pytest
    trainer, tok = _tiny()
    common = dict(seq_len=24, temperature=1.0, top_k=50, device=next(trainer.model.parameters()).device)
    for gs in [0, 1, True, 2.0]:
        with pytest.raises(ValueError, match="group_size >= 2"):
            grpo.build_rollout_batch(trainer.model, tok, "add", group_size=gs, max_new_tokens=4, **common)
    for mnt in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="max_new_tokens >= 1"):
            grpo.build_rollout_batch(trainer.model, tok, "add", group_size=2, max_new_tokens=mnt, **common)


def test_grpo_v27_public_boundaries_reject_oversized_group_before_sampling(
    monkeypatch,
):
    class GuardTokenizer:
        vocab_size = 16

        def encode(self, _prompt):
            raise AssertionError("oversized group reached tokenization")

    class GuardModel:
        def generate(self, *_args, **_kwargs):
            raise AssertionError("oversized group reached model sampling")

    with pytest.raises(ValueError, match="group_size <= 64"):
        grpo.build_rollout_batch(
            GuardModel(),
            GuardTokenizer(),
            "add",
            group_size=65,
            max_new_tokens=4,
            seq_len=24,
            temperature=1.0,
            top_k=1,
            device=torch.device("cpu"),
        )

    def forbidden_rollout(*_args, **_kwargs):
        raise AssertionError("oversized group reached rollout helper")

    monkeypatch.setattr(grpo, "build_rollout_batch", forbidden_rollout)
    with pytest.raises(ValueError, match="group_size <= 64"):
        grpo.grpo_step(
            object(),
            object(),
            object(),
            GuardTokenizer(),
            "add",
            object(),
            grpo.RewardScheduler(),
            group_size=65,
            device=torch.device("cpu"),
        )

    with pytest.raises(ValueError, match="group_size <= 64"):
        grpo.run_grpo(
            object(),
            GuardTokenizer(),
            object(),
            ["add"],
            group_size=65,
        )


def test_build_rollout_batch_generates_group_in_one_batched_call():
    class FakeTokenizer:
        pad_id = 0
        eos_id = 2
        vocab_size = 16

        def encode(self, prompt):
            return [1, 3]

        def decode(self, ids):
            return "reasoning</think> " + " ".join(
                f"tok{i}" for i in ids)

    class FakeModel:
        seq_len = 16

        def __init__(self):
            self.calls = []

        def generate(self, base, **kwargs):
            self.calls.append(tuple(base.shape))
            rows = []
            for i in range(base.shape[0]):
                rows.append(base[i].tolist() + [5 + i, 2])
            return torch.tensor(rows, dtype=torch.long)

    model = FakeModel()
    input_ids, action_mask, candidates = grpo.build_rollout_batch(
        model, FakeTokenizer(), "add", group_size=3, max_new_tokens=4,
        seq_len=24, temperature=1.0, top_k=8, device=torch.device("cpu"))

    assert model.calls == [(3, 2)]
    assert input_ids.shape[0] == 3
    assert action_mask[:, 2:].sum(dim=1).tolist() == [2, 2, 2]
    assert [c["code"] for c in candidates] == ["tok5", "tok6", "tok7"]
    assert [c["reasoning_closed"] for c in candidates] == [True, True, True]
    assert [c["decoded_completion"] for c in candidates] == [
        "reasoning</think> tok5",
        "reasoning</think> tok6",
        "reasoning</think> tok7",
    ]
    assert [c["candidate_token_ids"] for c in candidates] == [
        [5, 2],
        [6, 2],
        [7, 2],
    ]


def test_build_rollout_batch_does_not_reward_unclosed_reasoning_as_code():
    class FakeTokenizer:
        pad_id = 0
        eos_id = 2
        vocab_size = 16

        def encode(self, prompt):
            return [1, 3]

        def decode(self, ids):
            return "int f(void){return 1;}"

    class FakeModel:
        def generate(self, base, **kwargs):
            return torch.tensor(
                [row.tolist() + [5, 2] for row in base], dtype=torch.long)

    _ids, _mask, candidates = grpo.build_rollout_batch(
        FakeModel(), FakeTokenizer(), "add", group_size=2,
        max_new_tokens=4, seq_len=24, temperature=1.0, top_k=8,
        device=torch.device("cpu"))

    assert [candidate["code"] for candidate in candidates] == ["", ""]
    assert [candidate["reasoning_closed"] for candidate in candidates] == [False, False]
    assert [candidate["decoded_completion"] for candidate in candidates] == [
        "int f(void){return 1;}",
        "int f(void){return 1;}",
    ]


def test_build_rollout_batch_rejects_malformed_sampling_controls():
    # codex/c-strict: temperature NaN/inf -> corrupt/uniform sampling via generate; top_k<1/non-int -> torch.topk
    # RuntimeError. Complete the build_rollout_batch param contract (sampling controls too).
    import pytest
    trainer, tok = _tiny()
    common = dict(group_size=2, max_new_tokens=4, seq_len=24, device=next(trainer.model.parameters()).device)
    for temp in [float("nan"), float("inf"), True, "x"]:
        with pytest.raises(ValueError, match="finite numeric temperature"):
            grpo.build_rollout_batch(trainer.model, tok, "add", temperature=temp, top_k=50, **common)
    for tk in [0, -1, True, 1.5, tok.vocab_size + 1]:      # <1, non-int, AND >vocab (torch.topk crash) rejected
        with pytest.raises(ValueError, match=r"top_k in \[1, vocab"):
            grpo.build_rollout_batch(trainer.model, tok, "add", temperature=1.0, top_k=tk, **common)


def test_run_grpo_rejects_malformed_loop_controls():
    # codex LOW: epochs / topics_per_epoch <=0 -> empty/degraded history at the library boundary; bool -> 1;
    # negative topics_per_epoch silently skips the last topic. Reject at entry.
    import pytest
    trainer, tok = _tiny()
    base = dict(group_size=4, max_new_tokens=4, seq_len=24, lr=1e-2, oracle_free_ok=True)
    for bad in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="epochs >= 1"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), ["Recursion"],
                          epochs=bad, topics_per_epoch=2, **base)
    for bad in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="topics_per_epoch >= 1"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), ["Recursion"],
                          epochs=1, topics_per_epoch=bad, **base)
    for bad in [-1, 2**64, True, 1.5, "x", None]:
        with pytest.raises(ValueError, match="schedule seed"):
            grpo.run_grpo(
                trainer.model,
                tok,
                _FakeRewardEngine([1.0]),
                ["Recursion"],
                epochs=1,
                topics_per_epoch=1,
                seed=bad,
                **base,
            )


def test_run_grpo_seed_replays_topic_schedule(monkeypatch):
    prompts = ["arrays", "pointers", "loops", "files", "sockets", "threads"]

    def fake_step(*_args, **_kwargs):
        return {
            "loss": 0.25,
            "blend_weight": 1.0,
            "rewards": [3.0, 2.0],
        }

    monkeypatch.setattr(grpo, "grpo_step", fake_step)

    def schedule(seed):
        trainer, tok = _tiny()
        history = grpo.run_grpo(
            trainer.model,
            tok,
            _FakeRewardEngine([3.0, 2.0]),
            prompts,
            epochs=2,
            topics_per_epoch=4,
            group_size=2,
            max_new_tokens=4,
            seq_len=24,
            lr=1e-2,
            oracle_free_ok=True,
            seed=seed,
        )
        return [(item["epoch"], item["topic"]) for item in history]

    expected = [
        (epoch, topic)
        for epoch, scheduled in enumerate(grpo.replay_grpo_topic_schedule(
            prompts,
            seed=23,
            epochs=2,
            topics_per_epoch=4,
            algorithm=grpo.GRPO_SCHEDULE_ALGORITHM,
        ))
        for topic in scheduled
    ]

    assert schedule(23) == expected
    assert schedule(23) == expected


def test_run_grpo_schedule_preserves_process_global_python_rng(monkeypatch):
    trainer, tok = _tiny()

    class T:
        async def generate_quadruplet(self, topic):
            return None

    class Engine(_FakeRewardEngine):
        verifier = object()

    monkeypatch.setattr(grpo, "build_teacher_oracle", lambda *_args: None)
    schedule_observations = []
    random.seed(918_273)
    before = random.getstate()

    history = grpo.run_grpo(
        trainer.model,
        tok,
        Engine([1.0]),
        ["arrays", "pointers", "loops", "files"],
        teacher=T(),
        epochs=2,
        topics_per_epoch=3,
        group_size=2,
        max_new_tokens=4,
        seq_len=24,
        lr=1e-2,
        seed=37,
        schedule_observations=schedule_observations,
    )

    assert history == []
    assert len(schedule_observations) == 6
    assert random.getstate() == before


def test_run_grpo_rejects_malformed_prompts():
    # codex LOW-MED: prompts is the last unvalidated public-boundary input -- empty pool -> empty history;
    # non-string / empty-string topics -> degraded rollouts or downstream encode errors.
    import pytest
    trainer, tok = _tiny()
    base = dict(group_size=4, max_new_tokens=4, seq_len=24, lr=1e-2, oracle_free_ok=True,
                epochs=1, topics_per_epoch=2)
    for bad in [None, "AB", 123]:                          # wrong container type (bare string iterates chars)
        with pytest.raises(ValueError, match="list/tuple of strings"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), bad, **base)
    for bad in [[], ["", "x"], ["ok", None], [123]]:       # right container, bad contents
        with pytest.raises(ValueError, match="non-empty list of non-empty string prompts"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), bad, **base)


def test_run_grpo_rejects_malformed_teacher():
    # sp 44th #8 + codex async-protocol residual: a non-None teacher fails LATE inside build_teacher_oracle.
    # The entry method generate_quadruplet is AWAITED via asyncio.run, so it must be a coroutine function:
    # object() (no method) AND a sync-method teacher (right name, wrong protocol -> silent skip) both rejected.
    import pytest
    trainer, tok = _tiny()
    base = dict(group_size=4, max_new_tokens=4, seq_len=24, lr=1e-2, oracle_free_ok=True,
                epochs=1, topics_per_epoch=2)

    class SyncTeacher:                                  # right method name, wrong (sync) protocol
        def generate_quadruplet(self, topic):
            return None

    for bad in [object(), SyncTeacher()]:
        with pytest.raises(ValueError, match="async .coroutine. generate_quadruplet"):
            grpo.run_grpo(trainer.model, tok, _FakeRewardEngine([1.0]), ["Recursion"], teacher=bad, **base)


def test_run_grpo_skips_non_discriminating_oracle(monkeypatch):
    # codex H-1 correction + follow-up: skip a topic whose teacher oracle has NO DISCRIMINATING test -- the empty
    # list AND a non-empty list of all-non-discriminating (testbench, False) tuples. Otherwise the candidate
    # grades against tests that don't separate correct from wrong (compile-only-ish), weakening the H-1 thesis.
    trainer, tok = _tiny()

    class T:
        async def generate_quadruplet(self, topic):
            return None

    engine = _FakeRewardEngine([1.0])
    engine.verifier = object()                                       # teacher path reads reward_engine.verifier
    for oracle in [("int f(void);", []),                             # empty test list
                   ("int f(void);", [("tb1", False), ("tb2", False)])]:  # non-empty, ALL non-discriminating
        monkeypatch.setattr(grpo, "build_teacher_oracle", lambda *a, _o=oracle, **k: _o)
        hist = grpo.run_grpo(trainer.model, tok, engine, ["Recursion", "Pointers"],
                             teacher=T(), epochs=1, topics_per_epoch=2,
                             group_size=4, max_new_tokens=4, seq_len=24, lr=1e-2)
        assert hist == []   # every topic skipped (no discriminating test) -> zero updates


@pytest.mark.parametrize(
    "bad_testbench",
    [object(), "x" * 65_537, "\ud800"],
    ids=["non-text", "oversized", "non-utf8"],
)
def test_build_teacher_oracle_drops_unbounded_tests_before_verification(
    bad_testbench,
):
    valid_testbench = (
        "int bounded(void);\n"
        "int main(void){return bounded()==1?0:1;}\n"
    )

    class Teacher:
        async def generate_quadruplet(self, _topic):
            return {
                "code": "int bounded(void){return 1;}",
                "instruction": "Implement bounded.",
                "testbench": bad_testbench,
            }

        async def generate_testbench(self, *_args, **_kwargs):
            return valid_testbench

    class Verifier:
        def __init__(self):
            self.seen = []

        def verify_testbench_discriminates(self, _code, testbench):
            self.seen.append(testbench)
            return {"conclusive": True, "discriminates": True}

    verifier = Verifier()

    oracle = grpo.build_teacher_oracle(Teacher(), verifier, "bounded")

    assert oracle == ("int bounded(void)", [(valid_testbench, True)])
    assert verifier.seen == [valid_testbench]


def test_run_grpo_records_every_schedule_outcome(monkeypatch):
    trainer, tok = _tiny()

    class T:
        async def generate_quadruplet(self, topic):
            return None

    class Engine(_FakeRewardEngine):
        verifier = object()

    topics = ["Missing", "Nondiscriminating", "Updated"]
    oracles = {
        "Missing": None,
        "Nondiscriminating": (
            "int nondiscriminating(void);", [("tb", False)]),
        "Updated": ("int updated(void);", [("tb", True)]),
    }
    monkeypatch.setattr(
        grpo,
        "build_teacher_oracle",
        lambda _teacher, _verifier, topic: oracles[topic],
    )
    monkeypatch.setattr(grpo, "grpo_step", lambda *args, **kwargs: {
        "loss": 0.0,
        "blend_weight": 1.0,
        "rewards": [3.0, 0.0],
    })
    schedule_observations = []

    history = grpo.run_grpo(
        trainer.model,
        tok,
        Engine([3.0, 0.0]),
        topics,
        teacher=T(),
        epochs=1,
        topics_per_epoch=3,
        group_size=2,
        max_new_tokens=4,
        seq_len=24,
        lr=1e-2,
        seed=5,
        schedule_observations=schedule_observations,
    )

    expected_topics = grpo.replay_grpo_topic_schedule(
        topics,
        seed=5,
        epochs=1,
        topics_per_epoch=len(topics),
        algorithm=grpo.GRPO_SCHEDULE_ALGORITHM,
    )[0]
    assert [slot["topic"] for slot in schedule_observations] == expected_topics
    assert [slot["index"] for slot in schedule_observations] == [0, 1, 2]
    assert [slot["position"] for slot in schedule_observations] == [0, 1, 2]
    assert {slot["topic"]: slot["outcome"] for slot in schedule_observations} == {
        "Missing": "skipped_no_teacher_oracle",
        "Nondiscriminating": "skipped_no_discriminating_tests",
        "Updated": "updated",
    }
    assert [
        slot["update_index"]
        for slot in schedule_observations
        if slot["outcome"] == "updated"
    ] == [0]
    assert all(
        slot["update_index"] is None
        for slot in schedule_observations
        if slot["outcome"] != "updated"
    )
    assert len(history) == 1
    assert history[0]["topic"] == "Updated"


def test_run_grpo_rejects_schedule_larger_than_observation_bound():
    import pytest

    trainer, tok = _tiny()
    with pytest.raises(ValueError, match="GRPO schedule exceeds 65536 slots"):
        grpo.run_grpo(
            trainer.model,
            tok,
            _FakeRewardEngine([1.0, 0.0]),
            ["Only topic"],
            epochs=65_537,
            topics_per_epoch=1,
            group_size=2,
            max_new_tokens=4,
            seq_len=24,
            lr=1e-2,
            oracle_free_ok=True,
            seed=0,
        )


def test_run_grpo_rejects_malformed_schedule_collector():
    import pytest

    trainer, tok = _tiny()
    base = dict(
        epochs=1,
        topics_per_epoch=1,
        group_size=2,
        max_new_tokens=4,
        seq_len=24,
        lr=1e-2,
        oracle_free_ok=True,
        seed=0,
    )
    with pytest.raises(ValueError, match="schedule_observations must be a list"):
        grpo.run_grpo(
            trainer.model,
            tok,
            _FakeRewardEngine([1.0, 0.0]),
            ["Only topic"],
            schedule_observations=(),
            **base,
        )
    with pytest.raises(
        ValueError,
        match="schedule_observations must be empty at run start",
    ):
        grpo.run_grpo(
            trainer.model,
            tok,
            _FakeRewardEngine([1.0, 0.0]),
            ["Only topic"],
            schedule_observations=[{"stale": True}],
            **base,
        )


def test_run_grpo_reuses_teacher_oracle_across_epochs(monkeypatch):
    trainer, tok = _tiny()
    calls = []

    class T:
        async def generate_quadruplet(self, topic):
            return None

    class Engine(_FakeRewardEngine):
        verifier = object()

    oracle = ("int repeat(void);", [("tb", True)])

    def fake_build(_teacher, _verifier, topic):
        calls.append(topic)
        return oracle

    updates = []

    def fake_step(_model, _optimizer, _loss, _tokenizer, prompt, _engine, _scheduler, **kwargs):
        updates.append((prompt, kwargs["tests"]))
        return {"loss": 0.0, "blend_weight": 1.0, "rewards": [3.0]}

    monkeypatch.setattr(grpo, "build_teacher_oracle", fake_build)
    monkeypatch.setattr(grpo, "grpo_step", fake_step)

    history = grpo.run_grpo(
        trainer.model,
        tok,
        Engine([3.0]),
        ["Repeat"],
        teacher=T(),
        epochs=3,
        topics_per_epoch=1,
        group_size=4,
        max_new_tokens=4,
        seq_len=24,
        lr=1e-2,
    )

    assert calls == ["Repeat"]
    assert len(history) == 3
    assert [tests for _prompt, tests in updates] == [oracle[1], oracle[1], oracle[1]]
    assert [item["epoch"] for item in history] == [0, 1, 2]
    assert [item["topic"] for item in history] == ["Repeat"] * 3
    assert [item["teacher_signature"] for item in history] == [
        oracle[0], oracle[0], oracle[0]]
    assert all(item["teacher_oracle_tests"] == [{
        "testbench": "tb",
        "discriminating": True,
    }] for item in history)
    assert len({item["teacher_oracle_sha256"] for item in history}) == 1
    assert all(item["oracle_test_count"] == 1 for item in history)


def test_grpo_step_grades_only_discriminating_tests():
    # codex direct-API: grpo_step (the GRADING level) filters teacher tests to DISCRIMINATING-only, so a direct
    # caller / mixed oracle doesn't grade a correct candidate against a non-disc test (caps T2 -> suppresses T3).
    # Verify the tests reaching the checked corroborated reward are disc-only.
    trainer, tok = _tiny()
    engine = _FakeRewardEngine([3.0])
    seen = {}
    rewards = iter([3.0, 2.0])

    def _cap(code, tests):
        seen.setdefault("tests", tests)
        return next(rewards)

    engine.correctness_reward_corroborated_checked = _cap
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    metrics = grpo.grpo_step(
        trainer.model, opt, GRPOLoss(epsilon=0.2), tok, "Recursion",
        engine, grpo.RewardScheduler(), group_size=2, max_new_tokens=4,
        seq_len=24,
        tests=[("disc_tb", True), ("nondisc_tb", False)],
    )
    assert seen["tests"] == [("disc_tb", True)]       # grpo_step filtered to discriminating-only before grading
    assert metrics["reward_mode"] == "teacher_correctness"
    assert metrics["rewards"] == [3.0, 2.0]
    assert metrics["blend_weight"] == 1.0
    metric_keys = {
        "advantage_mean", "advantage_std", "clip_fraction", "approx_kl",
        "reward_mean",
    }
    assert metric_keys <= set(metrics)
    assert {key: metrics[key] for key in metric_keys} == (
        grpo.canonical_grpo_teacher_correctness_metrics(
            metrics["rewards"]))


def test_grpo_step_rejects_noncanonical_checked_reward_before_update():
    trainer, tok = _tiny()
    engine = _FakeRewardEngine([4.0])
    scheduler = grpo.RewardScheduler()
    optimizer = torch.optim.AdamW(
        [p for p in trainer.model.parameters() if p.requires_grad],
        lr=1e-2,
    )
    before = {
        name: parameter.detach().clone()
        for name, parameter in trainer.model.named_parameters()
    }

    with pytest.raises(ValueError, match="canonical correctness reward domain"):
        grpo.grpo_step(
            trainer.model,
            optimizer,
            GRPOLoss(epsilon=0.2),
            tok,
            "Recursion",
            engine,
            scheduler,
            group_size=2,
            max_new_tokens=4,
            seq_len=24,
            tests=[("disc_tb", True)],
        )

    assert scheduler.success_history == []
    assert all(
        torch.equal(parameter.detach(), before[name])
        for name, parameter in trainer.model.named_parameters()
    )


def test_grpo_step_refuses_no_discriminating_tests():
    # codex direct-API: grpo_step must FAIL-CLOSED on no-discriminating teacher tests (empty / all-non-disc /
    # empty-testbench) unless oracle_free_ok -- the SAME default refusal as tests=None, so a direct caller can't
    # bypass H-1 by passing []/all-false instead of None.
    import pytest
    trainer, tok = _tiny()
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    args = (trainer.model, opt, GRPOLoss(epsilon=0.2), tok, "Recursion", _FakeRewardEngine([1.0]),
            grpo.RewardScheduler())
    # empty / all-non-discriminating / empty-testbench / truthy-NON-bool disc (codex: strict `is True`, a non-bool
    # 1 or "yes" must NOT count as discriminating -- build_teacher_oracle emits a real bool).
    for bad_tests in [[], [("tb", False)], [("", True)], [("tb", 1)], [("tb", "yes")]]:
        with pytest.raises(RuntimeError, match="no discriminating teacher test"):
            grpo.grpo_step(*args, group_size=2, max_new_tokens=4, seq_len=24, tests=bad_tests)


def test_grpo_step_oracle_free_ok_empty_tests_uses_legacy_path():
    # codex LOW: oracle_free_ok=True + tests=[] routes to the LEGACY oracle-free path (consistent with
    # tests=None), NOT correctness_reward_corroborated([]). No raise; the correctness oracle is not invoked.
    trainer, tok = _tiny()
    engine = _FakeRewardEngine()                # default tiers (matches the working oracle-free legacy-path test)
    called = {"corroborated": False}

    def _flag(*a, **k):
        called["corroborated"] = True
        return 1.0

    engine.correctness_reward_corroborated = _flag
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    # all no-disc shapes that filter to [] take the same branch -- empty / all-non-disc / empty-testbench
    for no_disc in [[], [("tb", False)], [("", True)]]:
        called["corroborated"] = False
        m = grpo.grpo_step(trainer.model, opt, GRPOLoss(epsilon=0.2), tok, "Recursion", engine,
                           grpo.RewardScheduler(), group_size=4, max_new_tokens=6, seq_len=24,
                           tests=no_disc, oracle_free_ok=True)
        assert "loss" in m                      # produced an update (no raise)
        assert called["corroborated"] is False  # legacy oracle-free path, NOT the correctness oracle


def test_oracle_free_path_is_refused_by_default():
    # H-1 fork closure: with no teacher test, grpo_step grades compile-cleanliness only (the H-1
    # hole). That path must be REFUSED unless explicitly opted into, so a future entry point can't
    # silently re-open the soft reward in production (production always supplies a teacher oracle).
    import pytest
    trainer, tok = _tiny()
    optimizer = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)
    with pytest.raises(RuntimeError):
        grpo.grpo_step(trainer.model, optimizer, GRPOLoss(epsilon=0.2), tok,
                       grpo.PROMPT_TEMPLATE.format(topic="Recursion"), _FakeRewardEngine(),
                       grpo.RewardScheduler(), group_size=2, max_new_tokens=4, seq_len=24)  # no tests, no opt-in
