"""F2/F3 (codex audit): training entrypoints must NOT save a checkpoint after zero updates. A no-data /
no-update run must produce NO artifact (else automation keying off file presence promotes an untrained
state_dict indistinguishable from a trained milestone)."""
import os
import tempfile
import unittest

import torch

import train_scaled
from run_grpo_reinforcement import run_grpo

_TOKENIZER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "artifacts", "tokenizer.json")


class TestZeroDataCheckpointGuard(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(_TOKENIZER), "tokenizer artifact required")
    def test_f2_empty_jsonl_refuses_to_save(self):
        with tempfile.TemporaryDirectory() as d:
            jsonl = os.path.join(d, "empty.jsonl")
            open(jsonl, "w").close()
            out = os.path.join(d, "empty.pt")
            with self.assertRaises(SystemExit):
                train_scaled.run("unused.json", jsonl, _TOKENIZER, out,
                                 epochs=1, batch_size=4, seq_len=16, d_model=16, num_heads=4,
                                 n_layers=1, prebuilt_jsonl=True)
            self.assertFalse(os.path.exists(out))

    def test_f3_grpo_returns_empty_history_when_every_topic_skips(self):
        class BadTeacher:
            async def generate_quadruplet(self, topic):
                raise RuntimeError("teacher down")

        class Reward:
            verifier = object()

        model = torch.nn.Linear(1, 1)
        history = run_grpo(model, tokenizer=None, reward_engine=Reward(), prompts=["a", "b"],
                           teacher=BadTeacher(), epochs=1, topics_per_epoch=2)
        self.assertEqual(len(history), 0)


if __name__ == "__main__":
    unittest.main()
