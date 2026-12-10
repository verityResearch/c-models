import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
from main import ReasoningModelTrainer, TinyLanguageModel
from tokenizer import ReasoningTokenizer


class _FixedTokenizer:
    pad_id = 0
    eos_id = 2
    vocab_size = 32

    def __init__(self, encoded):
        self.encoded = list(encoded)

    def encode(self, _text):
        return list(self.encoded)


def test_encode_text_appends_eos_so_model_learns_to_stop():
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30), vocab_size=512)
    model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=16, num_heads=4, seq_len=64)
    trainer = ReasoningModelTrainer(model, tokenizer=tok)

    ids, mask = trainer.encode_text("int add(int a,int b){return a+b;}", seq_len=64)
    real = ids[mask].tolist()                 # non-pad tokens
    assert real[-1] == tok.eos_id, "the last real token must be EOS so generation halts"
    assert real.count(tok.eos_id) == 1


def test_encode_text_bulk_padding_preserves_empty_fit_and_truncated_edges():
    cases = (
        ([], 4, [2, 0, 0, 0], [True, False, False, False], 0),
        ([4, 5, 6], 4, [4, 5, 6, 2], [True, True, True, True], 0),
        ([4, 5, 6, 7], 4, [4, 5, 6, 2], [True, True, True, True], 1),
    )
    for encoded, seq_len, expected_ids, expected_mask, truncations in cases:
        tok = _FixedTokenizer(encoded)
        model = TinyLanguageModel(
            vocab_size=tok.vocab_size,
            d_model=16,
            num_heads=4,
            seq_len=seq_len,
        )
        trainer = ReasoningModelTrainer(model, tokenizer=tok)

        ids, mask = trainer.encode_text("ignored", seq_len=seq_len)

        assert ids.tolist() == expected_ids
        assert mask.tolist() == expected_mask
        assert getattr(trainer, "sft_truncation_count", 0) == truncations
