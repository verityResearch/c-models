"""c-strict gen-PR iter-0 MATERIAL: the SFT/rollout token-truncation must NEVER be silent. A sample whose
tokenized <thought>+target exceeds seq_len has its TAIL sliced (incomplete reasoning baked into weights);
the guard must surface it loudly with a running count (CONVDEFAULT discipline)."""
import unittest

from tokenizer import ReasoningTokenizer
from main import create_train_from_scratch_trainer, TrainingRunConfig


def _trainer(seq_len):
    tok = ReasoningTokenizer.train(iter(["int main(void){ return 0; }"] * 60), vocab_size=512)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32,
                            num_heads=4, n_layers=2, seq_len=seq_len)
    return create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)


class TestSeqLenTruncationGuard(unittest.TestCase):
    def test_over_budget_sft_text_warns_loudly_and_counts(self):
        tr = _trainer(seq_len=64)
        long_text = " ".join(["alpha beta gamma delta epsilon zeta"] * 80)  # >> 64 tokens
        with self.assertLogs(level="WARNING") as cm:
            ids, _ = tr.encode_text(long_text, seq_len=8)
        self.assertEqual(getattr(tr, "sft_truncation_count", 0), 1)
        self.assertTrue(any("SFT TRUNCATION" in m for m in cm.output), cm.output)
        self.assertEqual(len(ids), 8)  # still produced (non-breaking), just no longer SILENT

    def test_under_budget_sft_text_no_truncation_no_count(self):
        tr = _trainer(seq_len=128)
        ids, _ = tr.encode_text("short text", seq_len=128)
        self.assertEqual(getattr(tr, "sft_truncation_count", 0), 0)
        self.assertEqual(len(ids), 128)


if __name__ == "__main__":
    unittest.main()
