"""End-to-end: a real GRPO step driven by the real GCC verifier reward.

Unlike test_grpo_real (which injects a lightweight reward to exercise the gradient
math), this proves the *production* loop composes: model.generate -> decode -> the
real VerificationEngine/gcc -> VerificationReward -> GRPOLoss -> backward -> step.
Requires gcc on PATH.
"""
import math
import os, sys, shutil
import subprocess
import torch
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
# Adversarial import order: put strict_c ahead of gem to confirm run_grpo's own path
# handling makes gem's `main`/`tokenizer` win regardless.
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))
sys.path.insert(0, GEM)

import run_grpo_reinforcement as grpo
from grpo_prompt_contract import replay_grpo_teacher_correctness_rewards
from main import create_train_from_scratch_trainer, TrainingRunConfig, GRPOLoss
from tokenizer import ReasoningTokenizer
from src.verification.engine import VerificationEngine
from src.verification.reward import VerificationReward


def _docker_available():
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def make_integration_reward():
    return VerificationReward(VerificationEngine(
        container_mode=True,
        require_distinct_outputs=True,
    ))


def test_grpo_integration_reward_uses_container_verifier():
    reward = make_integration_reward()

    assert reward.verifier.container_mode is True
    assert reward.verifier.require_distinct_outputs is True


@pytest.mark.skipif(not _docker_available(), reason="docker daemon not available")
def test_checked_reward_replay_uses_real_docker_oracle():
    reward = make_integration_reward()
    signature = "int fixture(void);"
    teacher_tests = [{
        "testbench": (
            "#include <assert.h>\n"
            "int fixture(void);\n"
            "int main(void){assert(fixture()==1);return 0;}\n"
        ),
        "discriminating": True,
    }]
    candidate_rows = [
        {"code": "int fixture(void){return 1;}", "testbench": ""},
        {"code": "", "testbench": ""},
    ]

    evidence = replay_grpo_teacher_correctness_rewards(
        candidate_rows=candidate_rows,
        teacher_signature=signature,
        teacher_oracle_tests=teacher_tests,
        rewards=[3.0, -1.0 + math.exp(-1.0 / 5.0)],
        reward_replayer=reward,
        label="real Docker/GCC-13 control",
    )

    assert evidence["replayed_rewards"] == [
        3.0,
        -1.0 + math.exp(-1.0 / 5.0),
    ]
    assert evidence["container_mode"] is True
    assert evidence["require_distinct_outputs"] is True


@pytest.mark.skipif(not _docker_available(), reason="docker daemon not available")
def test_grpo_step_with_real_verifier_reward_composes():
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30),
                                   vocab_size=512)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4, seq_len=24)
    trainer = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    reward = make_integration_reward()   # real sandboxed gcc oracle
    opt = torch.optim.AdamW([p for p in trainer.model.parameters() if p.requires_grad], lr=1e-2)

    # Direct proof the REAL gcc oracle (not a stub) scores a non-compiling unit as the
    # strict compile-fail tier -- independent of the GRPO blend below.
    assert reward.batch_rewards([{"code": "this is not valid c", "testbench": ""}]) == [-1.0]

    # The GRPO step composes end-to-end with the real reward ENGINE + scheduler over the LEGACY
    # oracle-free path (grpo_step calls reward_engine.batch_rewards / batch_shaped_rewards). This path
    # is test-only (H-1: no teacher test = compile-cleanliness reward), so opt in explicitly; production
    # always supplies a teacher oracle via run_grpo(teacher=...).
    m = grpo.grpo_step(trainer.model, opt, GRPOLoss(epsilon=0.2), tok,
                       grpo.PROMPT_TEMPLATE.format(topic="Recursion"), reward, grpo.RewardScheduler(),
                       group_size=3, max_new_tokens=6, seq_len=24, oracle_free_ok=True)

    assert len(m["rewards"]) == 3
    assert all(isinstance(r, float) for r in m["rewards"])
    # Untrained policy emits non-compiling C; with a fresh scheduler the blend weight is 0,
    # so rewards are the shaped compile-distance signal: strictly negative, never a pass.
    assert all(-1.0 <= r < 0.0 for r in m["rewards"])
    assert torch.isfinite(torch.tensor(m["loss"]))
