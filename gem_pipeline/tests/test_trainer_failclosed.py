"""F2X (agent Pass-13): train_english_meaning.py and train_evolved_weights.py must fail CLOSED on an
empty training history. The prior "if history: save else: print" skipped the save (no untrained artifact)
but still EXITED 0, so downstream automation keying off exit code saw a no-data run as success. These
entrypoints must now raise SystemExit and call torch.save zero times when run_synthetic_sft yields []."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import train_english_meaning
import train_evolved_weights


def _mock_tokenizer():
    tok = mock.MagicMock()
    tok.vocab_size = 4096
    return tok


def _mock_trainer():
    """A trainer whose SFT produces an EMPTY history (zero batches/metrics)."""
    trainer = mock.MagicMock()
    trainer.run_synthetic_sft.return_value = []
    return trainer


@contextmanager
def _fake_checkpoint_bundle(_checkpoint, tokenizer_path, requested, **_kwargs):
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 1152,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    architecture.update({
        key: value for key, value in requested.items() if value is not None})
    yield SimpleNamespace(
        architecture=architecture,
        state={},
        snapshot=SimpleNamespace(
            checkpoint_sha256="f" * 64,
            sidecar_sha256="e" * 64,
            tokenizer_sha256="0" * 64,
            run_config=dict(architecture),
            read_tokenizer_bytes=lambda: b"detached tokenizer",
        ),
    )


class TestTrainerFailClosedOnEmptyHistory(unittest.TestCase):
    def test_train_english_meaning_exits_and_does_not_save(self):
        def _exists(path):
            return (str(path).endswith("grpo_weights.pt")
                    or str(path).endswith("dataset.json"))

        converted = mock.MagicMock()
        converted_context = mock.MagicMock()
        converted_context.__enter__.return_value = SimpleNamespace(
            converted=converted)

        with mock.patch.object(train_english_meaning.ReasoningTokenizer, "from_bytes",
                               return_value=_mock_tokenizer()), \
             mock.patch.object(train_english_meaning, "create_train_from_scratch_trainer",
                               return_value=_mock_trainer()), \
             mock.patch.object(train_english_meaning, "_load_english_converter",
                               return_value=mock.MagicMock()), \
             mock.patch.object(train_english_meaning.os.path, "exists",
                               side_effect=_exists), \
             mock.patch.object(train_english_meaning,
                               "load_checkpoint_consumer_bundle",
                               new=_fake_checkpoint_bundle), \
             mock.patch.object(train_english_meaning,
                               "snapshot_converted_jsonl",
                               return_value=converted_context), \
             mock.patch.object(train_english_meaning,
                               "_atomic_torch_save_pair_with_sha256") as save, \
             mock.patch("sys.argv", ["train_english_meaning.py"]):
            with self.assertRaises(SystemExit):
                train_english_meaning.main()
        save.assert_not_called()

    def test_train_evolved_weights_exits_and_does_not_save(self):
        # base_weights exists (load the Phase-2 checkpoint); evolved datasets absent so no
        # converter runs and the combined JSONL stays empty -> empty history.
        def _exists(path):
            return path.endswith("combined_english_c_weights.pt")

        with mock.patch.object(train_evolved_weights.ReasoningTokenizer, "from_bytes",
                               return_value=_mock_tokenizer()), \
             mock.patch.object(train_evolved_weights, "create_train_from_scratch_trainer",
                               return_value=_mock_trainer()), \
             mock.patch.object(train_evolved_weights, "load_preference_pairs",
                               return_value=[]), \
             mock.patch.object(train_evolved_weights.os.path, "exists", side_effect=_exists), \
             mock.patch.object(train_evolved_weights.os, "makedirs"), \
             mock.patch("builtins.open", mock.mock_open()), \
             mock.patch.object(train_evolved_weights,
                               "load_checkpoint_consumer_bundle",
                               new=_fake_checkpoint_bundle), \
             mock.patch.object(train_evolved_weights,
                               "_atomic_torch_save_pair_with_sha256") as save, \
             mock.patch("sys.argv", [
                 "train_evolved_weights.py", "--d-model", "256",
                 "--num-heads", "8", "--n-layers", "2",
                 "--seq-len", "1152", "--no-use-moe",
             ]):
            with self.assertRaises(SystemExit):
                train_evolved_weights.main()
        save.assert_not_called()

    def test_train_evolved_weights_requires_both_evolved_sources(self):
        trainer = mock.MagicMock()
        trainer.run_synthetic_sft.return_value = [{"loss": 0.1}]

        def _exists(path):
            if path.endswith("combined_english_c_weights.pt"):
                return True
            if path == train_evolved_weights.DEFAULT_STRICT_C_EVOLVED:
                return False
            if path == train_evolved_weights.DEFAULT_ENGLISH_EVOLVED:
                return True
            return False

        with mock.patch.object(train_evolved_weights.ReasoningTokenizer, "from_bytes",
                               return_value=_mock_tokenizer()), \
             mock.patch.object(train_evolved_weights, "create_train_from_scratch_trainer",
                               return_value=trainer), \
             mock.patch.object(train_evolved_weights, "_load_english_converter",
                               return_value=mock.MagicMock()), \
             mock.patch.object(train_evolved_weights, "load_preference_pairs",
                               return_value=[]), \
             mock.patch.object(train_evolved_weights.os.path, "exists", side_effect=_exists), \
             mock.patch.object(train_evolved_weights.os, "makedirs"), \
             mock.patch("builtins.open", mock.mock_open()), \
             mock.patch.object(train_evolved_weights,
                               "load_checkpoint_consumer_bundle",
                               new=_fake_checkpoint_bundle), \
             mock.patch.object(train_evolved_weights,
                               "_atomic_torch_save_pair_with_sha256") as save, \
             mock.patch("sys.argv", [
                 "train_evolved_weights.py", "--d-model", "256",
                 "--num-heads", "8", "--n-layers", "2",
                 "--seq-len", "1152", "--no-use-moe",
             ]):
            with self.assertRaises(SystemExit):
                train_evolved_weights.main()
        trainer.run_synthetic_sft.assert_not_called()
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
