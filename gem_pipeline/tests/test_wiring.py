import os, sys, tempfile, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer import ReasoningTokenizer
from main import create_train_from_scratch_trainer, TrainingRunConfig

def _tok(tmp):
    t = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 40), vocab_size=512)
    p = os.path.join(tmp, "tok.json"); t.save(p); return ReasoningTokenizer.load(p)

def test_encode_text_uses_tokenizer_and_pads():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _tok(tmp)
        cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32, num_heads=4)
        tr = create_train_from_scratch_trainer(cfg, tokenizer=tok)
        ids, mask = tr.encode_text("int main(void){return 0;}", seq_len=24)
        assert ids.shape == (24,) and mask.shape == (24,)
        assert int(ids.max()) < tok.vocab_size
        assert mask.sum() > 0 and bool((ids[~mask] == tok.pad_id).all())


def test_dry_run_config_matches_sft_seq_len(monkeypatch):
    import dry_run_training

    seen = {}

    class FakeTrainer:
        def run_synthetic_sft(self, dataset_path, seq_len):
            seen["dataset_path"] = dataset_path
            seen["sft_seq_len"] = seq_len
            return [{"loss": 0.0}]

    def fake_create_trainer(config):
        seen["config_seq_len"] = config.seq_len
        return FakeTrainer()

    monkeypatch.setattr(dry_run_training, "create_train_from_scratch_trainer",
                        fake_create_trainer)
    monkeypatch.setattr(dry_run_training.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(dry_run_training, "print_metrics", lambda *_args: None)

    dry_run_training.main()

    assert seen["config_seq_len"] == 64
    assert seen["sft_seq_len"] == 64
