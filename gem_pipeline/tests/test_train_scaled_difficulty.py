"""axis-C F5 (codex F2): the SCALED trainer reads the difficulty sidecar + feeds SFTBatch.difficulty when
alpha_diff>0; default 0.0 -> no difficulty loaded/passed (byte-identical to the pre-axis-C path).
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import create_train_from_scratch_trainer, TrainingRunConfig
from tokenizer import ReasoningTokenizer
from train_tokenizer import train_to_file
from train_scaled import build_batches


def _trainer_and_jsonl():
    d = tempfile.mkdtemp()
    jsonl = os.path.join(d, "sft.jsonl")
    with open(jsonl, "w") as f:
        for i, diff in enumerate([0.1, 0.4, 0.7, 0.95]):
            f.write(json.dumps({"instruction": f"q{i}",
                                "response": f"<thought>r{i}</thought> int f(){{return {i};}}",
                                "difficulty": diff}) + "\n")
    tok_path = os.path.join(d, "tok.json")
    train_to_file([jsonl], tok_path, vocab_size=512)
    tok = ReasoningTokenizer.load(tok_path)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                            n_layers=1, seq_len=32)
    return create_train_from_scratch_trainer(cfg, tokenizer=tok), jsonl


def test_build_batches_feeds_difficulty_when_alpha_diff_positive():
    tr, jsonl = _trainer_and_jsonl()
    batches, n = build_batches(tr, jsonl, seq_len=32, batch_size=2, alpha_diff=0.5)
    assert n == 4
    assert all(b.difficulty is not None for b in batches)             # difficulty fed end-to-end
    # build_batches SHUFFLES rows when alpha_diff>0 (de328f9: stops homogeneous-difficulty batches collapsing
    # per-step DRO). Assert value-set CONSERVATION across batches, not pre-shuffle row order.
    seen = sorted(float(d) for b in batches for d in b.difficulty.tolist())
    assert torch.allclose(torch.tensor(seen), torch.tensor([0.1, 0.4, 0.7, 0.95]))


def test_build_batches_default_no_difficulty_byte_unchanged():
    tr, jsonl = _trainer_and_jsonl()
    batches, n = build_batches(tr, jsonl, seq_len=32, batch_size=2)   # alpha_diff=0 default
    assert all(b.difficulty is None for b in batches)                # sidecar ignored -> byte-unchanged
