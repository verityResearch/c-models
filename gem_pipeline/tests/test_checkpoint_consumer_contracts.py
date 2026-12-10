"""Direct checkpoint consumers must honor bound architecture/tokenizer metadata."""

import argparse
from contextlib import contextmanager
import inspect
import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

from checkpoint_metadata import (  # noqa: E402
    load_checkpoint_consumer_bundle,
    save_metadata_sidecar,
    sha256_file,
)
from main import TinyLanguageModel  # noqa: E402
import harvest_checkpoint_errors as harvest  # noqa: E402
import run_phase4_disc_strength_ab as phase4  # noqa: E402
import run_grpo_reinforcement as grpo  # noqa: E402
import train_english_meaning as english  # noqa: E402
import train_evolved_weights as evolved  # noqa: E402


@pytest.mark.parametrize(
    ("module", "expected_stage", "requires_parent_lineage"),
    [
        (grpo, "milestone1", False),
        (english, "grpo", True),
        (evolved, "english_continuation", True),
    ],
)
def test_sequential_consumers_request_exact_parent_stage(
        module, expected_stage, requires_parent_lineage):
    source = inspect.getsource(module.main)

    assert f'expected_stage="{expected_stage}"' in source
    assert ("require_parent_lineage=True" in source) is requires_parent_lineage


@pytest.mark.parametrize("consumer", ["grpo", "english", "evolved"])
def test_sequential_consumers_reject_lost_parent_sidecar_digest_before_model(
        tmp_path, consumer):
    checkpoint = tmp_path / "parent.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    out = tmp_path / "out.pt"
    english_dataset = tmp_path / "english.json"
    english_jsonl = tmp_path / "english.jsonl"
    evolved_c = tmp_path / "evolved-c.json"
    evolved_english = tmp_path / "evolved-english.json"
    checkpoint.write_bytes(b"held checkpoint")
    tokenizer_path.write_bytes(b'{"tokenizer":"held"}')
    english_dataset.write_text("[]", encoding="utf-8")
    evolved_c.write_text("[]", encoding="utf-8")
    evolved_english.write_text("[]", encoding="utf-8")
    expected_stage = {
        "grpo": "milestone1",
        "english": "grpo",
        "evolved": "english_continuation",
    }[consumer]

    @contextmanager
    def _load(*_args, **_kwargs):
        yield mock.MagicMock(
            architecture={
                "d_model": 32,
                "num_heads": 4,
                "n_layers": 2,
                "n_kv_heads": 4,
                "seq_len": 128,
                "rope_theta": 10000.0,
                "d_ff": 128,
                "use_mla": False,
                "use_moe": False,
                "num_experts": 0,
                "moe_top_k": 2,
                "moe_aux_coef": 0.01,
            },
            state={},
            snapshot=mock.MagicMock(
                checkpoint_sha256="1" * 64,
                sidecar_sha256=None,
                tokenizer_sha256="2" * 64,
                run_config={"stage": expected_stage},
            ),
        )

    module = {"grpo": grpo, "english": english, "evolved": evolved}[consumer]
    argv = {
        "grpo": [
            "run_grpo_reinforcement.py", "--checkpoint", str(checkpoint),
            "--tokenizer", str(tokenizer_path), "--out", str(out),
        ],
        "english": [
            "train_english_meaning.py", "--base-weights", str(checkpoint),
            "--tokenizer", str(tokenizer_path),
            "--dataset-json", str(english_dataset),
            "--dataset-jsonl", str(english_jsonl), "--out", str(out),
        ],
        "evolved": [
            "train_evolved_weights.py", "--base-weights", str(checkpoint),
            "--tokenizer", str(tokenizer_path),
            "--c-evolved", str(evolved_c),
            "--eng-evolved", str(evolved_english), "--out", str(out),
        ],
    }[consumer]

    with mock.patch.object(
            module, "load_checkpoint_consumer_bundle", new=_load), \
         mock.patch.object(
             module.ReasoningTokenizer, "from_bytes",
             side_effect=AssertionError("tokenizer construction reached"),
         ) as tokenizer_load, \
         mock.patch.object(sys, "argv", argv), \
         pytest.raises(SystemExit, match="sidecar digest"):
        module.main()

    tokenizer_load.assert_not_called()


def _bound_checkpoint(tmp_path, *, stage=None):
    checkpoint = tmp_path / "model.pt"
    tokenizer = tmp_path / "tokenizer.json"
    four_head = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=128)
    eight_head = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=8, n_layers=2, seq_len=128)
    assert {
        key: tuple(value.shape) for key, value in four_head.state_dict().items()
    } == {
        key: tuple(value.shape) for key, value in eight_head.state_dict().items()
    }
    torch.save(four_head.state_dict(), checkpoint)
    tokenizer.write_text('{"mapping":{"a":1,"b":2}}', encoding="utf-8")
    run_config = {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 128,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "vocab_size": 64,
        "tokenizer_sha256": sha256_file(tokenizer),
    }
    if stage is not None:
        run_config["stage"] = stage
    if stage in ("grpo", "english_continuation"):
        run_config.update({
            "base_checkpoint": str((tmp_path / "parent.pt").resolve()),
            "base_checkpoint_sha256": "a" * 64,
            "base_checkpoint_training_state_sha256": "b" * 64,
        })
    save_metadata_sidecar(checkpoint, run_config)
    return checkpoint, tokenizer


def _args(checkpoint, tokenizer, **overrides):
    values = {
        "checkpoint": str(checkpoint),
        "resume_from": str(checkpoint),
        "tokenizer": str(tokenizer),
        "tokenizer_path": str(tokenizer),
        "d_model": None,
        "num_heads": None,
        "n_layers": None,
        "n_kv_heads": None,
        "seq_len": None,
        "rope_theta": None,
        "d_ff": None,
        "use_mla": None,
        "use_moe": None,
        "num_experts": None,
        "moe_top_k": None,
        "moe_aux_coef": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize("consumer", ["harvest", "phase4"])
def test_direct_consumer_rejects_same_shape_attention_head_override(
        tmp_path, consumer):
    checkpoint, tokenizer = _bound_checkpoint(tmp_path)
    args = _args(checkpoint, tokenizer, num_heads=8)

    with pytest.raises(SystemExit, match="num-heads.*disagrees"):
        if consumer == "harvest":
            harvest._load_student_model(args)
        else:
            phase4._resolve_model_architecture(args, (64, 2, 128))


@pytest.mark.parametrize("consumer", ["harvest", "phase4"])
def test_direct_consumer_rejects_same_vocab_token_id_remap(tmp_path, consumer):
    checkpoint, tokenizer = _bound_checkpoint(tmp_path)
    remapped = tmp_path / "remapped-tokenizer.json"
    remapped.write_text('{"mapping":{"a":2,"b":1}}', encoding="utf-8")
    args = _args(checkpoint, remapped)

    with pytest.raises(SystemExit, match="tokenizer SHA-256 mismatch"):
        if consumer == "harvest":
            harvest._load_student_model(args)
        else:
            phase4._resolve_model_architecture(args, (64, 2, 128))


def test_phase4_resume_metadata_overrides_fresh_smoke_defaults(tmp_path):
    checkpoint, tokenizer = _bound_checkpoint(tmp_path)

    resolved = phase4._resolve_model_architecture(
        _args(checkpoint, tokenizer), (64, 2, 128))

    assert resolved["d_model"] == 32
    assert resolved["num_heads"] == 4


class _LoadedCheckpoint(Exception):
    """Stop an entrypoint immediately after its model consumes the bundle."""


def _swapping_bundle(tmp_path, *, stage=None):
    checkpoint, tokenizer = _bound_checkpoint(tmp_path, stage=stage)
    old_state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    replacement = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=128)
    for parameter in replacement.parameters():
        parameter.data.fill_(7.0)
    replacement_state = replacement.state_dict()

    @contextmanager
    def _load(checkpoint_path, tokenizer_path, requested, **kwargs):
        with load_checkpoint_consumer_bundle(
                checkpoint_path, tokenizer_path, requested, **kwargs) as bundle:
            # Replace all coordinated live inputs after the real helper has
            # loaded its descriptor-held private bundle.
            torch.save(replacement_state, checkpoint_path)
            Path(tokenizer_path).write_text(
                '{"mapping":{"replacement":9}}', encoding="utf-8")
            replacement_run_config = {
                "d_model": 32,
                "num_heads": 4,
                "n_layers": 2,
                "n_kv_heads": 4,
                "seq_len": 128,
                "rope_theta": 10000.0,
                "d_ff": 128,
                "use_mla": False,
                "use_moe": False,
                "num_experts": 0,
                "moe_top_k": 2,
                "moe_aux_coef": 0.01,
                "vocab_size": 64,
                "tokenizer_sha256": sha256_file(tokenizer_path),
            }
            if stage is not None:
                replacement_run_config["stage"] = stage
            save_metadata_sidecar(checkpoint_path, replacement_run_config)
            yield bundle

    return checkpoint, tokenizer, old_state, replacement_state, _load


@pytest.mark.parametrize("consumer", ["grpo", "english", "evolved"])
def test_continuation_consumers_ignore_coordinated_live_swap(
        tmp_path, consumer):
    expected_stage = {
        "grpo": "milestone1",
        "english": "grpo",
        "evolved": "english_continuation",
    }[consumer]
    checkpoint, tokenizer_path, old_state, replacement_state, loader = (
        _swapping_bundle(tmp_path, stage=expected_stage))
    out = tmp_path / f"{consumer}.pt"
    english_dataset = tmp_path / "english.json"
    english_jsonl = tmp_path / "english.jsonl"
    evolved_c = tmp_path / "evolved-c.json"
    evolved_english = tmp_path / "evolved-english.json"
    english_dataset.write_text("[]", encoding="utf-8")
    evolved_c.write_text("[]", encoding="utf-8")
    evolved_english.write_text("[]", encoding="utf-8")
    loaded = {}
    tokenizer_loads = []

    tokenizer = mock.MagicMock(vocab_size=64)
    trainer = mock.MagicMock(device=torch.device("cpu"))

    def _capture_state(state):
        loaded["state"] = state
        raise _LoadedCheckpoint

    trainer.model.load_state_dict.side_effect = _capture_state
    module = {
        "grpo": grpo,
        "english": english,
        "evolved": evolved,
    }[consumer]
    argv = {
        "grpo": [
            "run_grpo_reinforcement.py", "--checkpoint", str(checkpoint),
            "--tokenizer", str(tokenizer_path), "--out", str(out),
        ],
        "english": [
            "train_english_meaning.py", "--base-weights", str(checkpoint),
            "--tokenizer", str(tokenizer_path),
            "--dataset-json", str(english_dataset),
            "--dataset-jsonl", str(english_jsonl), "--out", str(out),
        ],
        "evolved": [
            "train_evolved_weights.py", "--base-weights", str(checkpoint),
            "--tokenizer", str(tokenizer_path),
            "--c-evolved", str(evolved_c),
            "--eng-evolved", str(evolved_english),
            "--out", str(out),
        ],
    }[consumer]

    def _load_tokenizer(payload, **_kwargs):
        tokenizer_loads.append(bytes(payload))
        return tokenizer

    with mock.patch.object(module, "load_checkpoint_consumer_bundle", new=loader), \
         mock.patch.object(module.ReasoningTokenizer, "from_bytes",
                           side_effect=_load_tokenizer), \
         mock.patch.object(module, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(sys, "argv", argv), \
         pytest.raises(_LoadedCheckpoint):
        module.main()

    assert tokenizer_loads == [b'{"mapping":{"a":1,"b":2}}']
    for key, expected in old_state.items():
        assert torch.equal(loaded["state"][key], expected)
        assert not torch.equal(loaded["state"][key], replacement_state[key])


def test_phase4_both_arms_share_old_in_memory_base_after_live_swap(tmp_path):
    checkpoint, tokenizer_path, old_state, replacement_state, loader = (
        _swapping_bundle(tmp_path))
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([
        {
            "instruction": f"question {index}",
            "code": f"answer {index}",
            "verification": {"success": True},
            "difficulty": {"scalar": index / 10},
        }
        for index in range(1, 6)
    ]), encoding="utf-8")

    tokenizer = mock.MagicMock(vocab_size=64)
    loaded_states = []
    trainers = []
    for _ in range(2):
        trainer = mock.MagicMock(device=torch.device("cpu"))
        trainer.model.load_state_dict.side_effect = loaded_states.append
        trainer.trainable_parameters.return_value = [
            torch.nn.Parameter(torch.ones(1))]
        trainers.append(trainer)

    def _run_both(train_fn, _eval_fn, *, alpha_diff, seed, **_kwargs):
        train_fn(0.0, seed)
        train_fn(alpha_diff, seed)
        raise _LoadedCheckpoint

    argv = [
        "run_phase4_disc_strength_ab.py",
        "--resume-from", str(checkpoint),
        "--tokenizer-path", str(tokenizer_path),
        "--corpus", str(corpus),
        "--epochs", "0",
    ]
    with mock.patch.object(phase4, "load_checkpoint_consumer_bundle", new=loader), \
         mock.patch.object(phase4.ReasoningTokenizer, "from_bytes",
                           return_value=tokenizer) as load_tokenizer, \
         mock.patch.object(phase4, "create_train_from_scratch_trainer",
                           side_effect=trainers), \
         mock.patch.object(phase4, "run_ab", side_effect=_run_both), \
         mock.patch.object(sys, "argv", argv), \
         pytest.raises(_LoadedCheckpoint):
        phase4.main()

    assert bytes(load_tokenizer.call_args.args[0]) == (
        b'{"mapping":{"a":1,"b":2}}')
    assert len(loaded_states) == 2
    assert loaded_states[0] is loaded_states[1]
    for key, expected in old_state.items():
        assert torch.equal(loaded_states[0][key], expected)
        assert not torch.equal(loaded_states[0][key], replacement_state[key])
