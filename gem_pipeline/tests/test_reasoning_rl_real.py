import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
from main import create_train_from_scratch_trainer, TrainingRunConfig, ReasoningModelTrainer, TinyLanguageModel
from tokenizer import ReasoningTokenizer

HEURISTIC = {"The answer is 0.", "I cannot determine a numeric answer."}


def _trainer_with_tok(seq_len=64):
    tok = ReasoningTokenizer.train(iter(["the answer is 4", "solve 2 + 2 expected 4"] * 30), vocab_size=512)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4, seq_len=seq_len)
    return create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok), tok


def test_generate_rollouts_real_with_tokenizer():
    trainer, _ = _trainer_with_tok()
    outs = trainer.generate_rollouts("Solve 2 + 2. Expected: 4", group_size=4, max_new_tokens=6)
    assert len(outs) == 4
    # Real generation -> NOT the hardcoded heuristic strings.
    assert not (set(outs) & HEURISTIC)


def test_generate_rollouts_fallback_without_tokenizer():
    m = TinyLanguageModel(vocab_size=64, d_model=16, num_heads=4, seq_len=16)
    trainer = ReasoningModelTrainer(m)                         # tokenizer=None -> legacy heuristic
    outs = trainer.generate_rollouts("Solve 2 + 2. Expected: 4", group_size=4)
    assert outs[0] == "The answer is 4."


def test_reasoning_rl_real_step_runs_end_to_end():
    trainer, _ = _trainer_with_tok()
    hist = trainer.reasoning_rl_exploration_phase(["Solve 2 + 2. Expected: 4"], group_size=4)
    assert len(hist) == 1
    assert torch.isfinite(torch.tensor(float(hist[0]["loss"])))
