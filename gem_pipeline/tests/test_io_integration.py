import os, sys, json, tempfile, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_tokenizer import train_to_file
from tokenizer import ReasoningTokenizer
from main import create_train_from_scratch_trainer, TrainingRunConfig


def test_corpus_to_train_step():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "d.jsonl")
        with open(src, "w") as f:
            for i in range(40):
                f.write(json.dumps({"instruction": f"int f{i}(void)",
                                    "response": "<thought>x</thought>return 0;"}) + "\n")
        tpath = os.path.join(tmp, "tok.json")
        train_to_file([src], tpath, vocab_size=512)
        tok = ReasoningTokenizer.load(tpath)
        cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size,
                                d_model=32, num_heads=4, n_layers=2, seq_len=32)
        tr = create_train_from_scratch_trainer(cfg, tokenizer=tok)
        batch = tr.make_sft_batch(["int f0(void)\n<thought>x</thought>return 0;"], seq_len=32)
        hist = tr.cold_start_sft_phase([batch])
        assert torch.isfinite(hist[-1]["loss"])
