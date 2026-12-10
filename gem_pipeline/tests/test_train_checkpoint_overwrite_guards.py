from contextlib import contextmanager
import errno
import hashlib
import json
import math
import multiprocessing as mp
import os
import inspect
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))
sys.path.insert(0, GEM)

from src_root_loader import activate_src_root
import train_english_meaning as tem
import train_evolved_weights as tew
import run_grpo_reinforcement as grpo
import train_scaled as ts
import train_synthetic_weights as tsw
from checkpoint_metadata import (
    ARCHITECTURE_FIELDS,
    CheckpointMetadataError,
    require_canonical_checkpoint_pair_namespace,
    save_metadata_sidecar,
    sha256_file,
    snapshot_checkpoint_bundle,
    training_state_path,
    validate_checkpoint_sidecar_payload_schema,
)
from main import TinyLanguageModel
from milestone1_observation import MILESTONE1_SFT_NUM_GROUPS
from train_tokenizer import train_canonical_bundle


@pytest.fixture(autouse=True)
def _activate_strict_c_src_root():
    """Keep direct src.generation.converter patches bound to strict-C."""
    activate_src_root("strict_c_pipeline")


def _tokenizer():
    tok = mock.MagicMock()
    tok.vocab_size = 4096
    tok.has_native_think_tokens = False
    return tok


def _trainer(history):
    trainer = mock.MagicMock()
    trainer.run_synthetic_sft.return_value = history
    return trainer


def _canonical_milestone_state(*, marker=1.0):
    model = TinyLanguageModel(
        vocab_size=4096,
        d_model=32,
        num_heads=4,
        n_layers=1,
        n_kv_heads=4,
        seq_len=32,
        d_ff=128,
    )
    state = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    state["norm.weight"][0] = marker
    return state


@contextmanager
def _training_inputs(tokenizer=None, *, jsonl_sha="1" * 64,
                     tokenizer_sha="2" * 64):
    jsonl_snapshot = mock.MagicMock()
    jsonl_snapshot.sha256 = jsonl_sha
    jsonl_snapshot.assert_unchanged = mock.MagicMock()
    tokenizer_snapshot = mock.MagicMock()
    tokenizer_snapshot.sha256 = tokenizer_sha
    tokenizer_snapshot.assert_unchanged = mock.MagicMock()
    yield (
        jsonl_snapshot,
        tokenizer_snapshot,
        tokenizer or _tokenizer(),
        None,
        "thought-legacy",
    )


def _write_tokenizer(path, corpus, source_path=None):
    tokenizer = tsw.ReasoningTokenizer.train(
        [corpus] * 40, vocab_size=280)
    tokenizer.save(path)
    if source_path is not None:
        manifest = {
            "schema_version": 1,
            "reasoning_format": "think-v1",
            "sources": [{
                "path": str(source_path),
                "sha256": sha256_file(source_path),
                "row_count": sum(
                    1 for line in Path(source_path).read_text().splitlines()
                    if line.strip()),
            }],
            "tokenizer": {
                "sha256": sha256_file(path),
                "vocab_size": tokenizer.vocab_size,
                "special_ids": {
                    "<pad>": 0,
                    "<bos>": 1,
                    "<eos>": 2,
                    "<thought>": 3,
                    "</thought>": 4,
                    "<think>": 5,
                    "</think>": 6,
                },
            },
        }
        Path(str(path) + ".manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8")
    return tokenizer


def _write_stub_checkpoint(_state, path):
    Path(path).write_bytes(b"bound-test-checkpoint")


def _write_stub_checkpoint_with_sha256(
        state, path, *, staged_validator=None):
    if staged_validator is not None:
        with tempfile.TemporaryFile() as staged_checkpoint:
            torch.save(state, staged_checkpoint)
            staged_checkpoint.seek(0)
            staged_validator(staged_checkpoint)
    _write_stub_checkpoint(state, path)
    return str(path), sha256_file(path)


def _write_stub_checkpoint_pair_with_sha256(
        state, path, *, sidecar_writer, staged_validator=None,
        expected_stage=None, expected_reasoning_format=None,
        expected_tokenizer_sha256=None, expected_architecture=None,
        expected_vocab_size=None, expected_parent_lineage=None,
        expected_milestone1_observation=None,
        expected_continuation_observation=None,
        expected_run_config=None, expected_sidecar_schema=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix=f".{path.name}.tmp.", dir=path.parent) as stage:
        staged_checkpoint = Path(stage) / "checkpoint.pt"
        if staged_validator is None:
            _write_stub_checkpoint(state, staged_checkpoint)
        else:
            torch.save(state, staged_checkpoint)
            with staged_checkpoint.open("rb") as handle:
                staged_validator(handle)
        digest = sha256_file(staged_checkpoint)
        staged_sidecar = Path(sidecar_writer(
            str(staged_checkpoint), digest))
        if expected_stage is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert payload["run_config"]["stage"] == expected_stage
        if expected_reasoning_format is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert payload["run_config"][
                "reasoning_format"] == expected_reasoning_format
        if expected_tokenizer_sha256 is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert payload["run_config"][
                "tokenizer_sha256"] == expected_tokenizer_sha256
        if expected_architecture is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert {
                field: payload["run_config"][field]
                for field in ARCHITECTURE_FIELDS
            } == {
                field: expected_architecture[field]
                for field in ARCHITECTURE_FIELDS
            }
        if expected_vocab_size is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert payload["run_config"]["vocab_size"] == expected_vocab_size
        if expected_parent_lineage is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert payload["run_config"]["base_checkpoint"] == (
                expected_parent_lineage.checkpoint_path)
            assert payload["run_config"]["base_checkpoint_sha256"] == (
                expected_parent_lineage.checkpoint_sha256)
            assert payload["run_config"][
                "base_checkpoint_training_state_sha256"
            ] == expected_parent_lineage.sidecar_sha256
        if expected_milestone1_observation is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            recorded = dict(payload["run_config"][
                "milestone1_stage_observation"])
            recorded.pop("checkpoint_sha256")
            recorded.pop("observation_sha256")
            assert recorded == expected_milestone1_observation
        if expected_continuation_observation is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            observation_field = {
                "grpo": "grpo_stage_observation",
                "english_continuation": (
                    "english_continuation_observation"),
                "evolved_continuation": (
                    "evolved_continuation_observation"),
            }[expected_stage]
            recorded = dict(payload["run_config"][observation_field])
            recorded.pop("checkpoint_sha256")
            recorded.pop("observation_sha256")
            assert recorded == expected_continuation_observation
        if expected_run_config is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            observation_fields = {
                "milestone1": (
                    "milestone1_stage_observation",
                    "milestone1_stage_observation_sha256",
                ),
                "grpo": (
                    "grpo_stage_observation",
                    "grpo_stage_observation_sha256",
                ),
                "english_continuation": (
                    "english_continuation_observation",
                    "english_continuation_observation_sha256",
                ),
                "evolved_continuation": (
                    "evolved_continuation_observation",
                    "evolved_continuation_observation_sha256",
                ),
            }[expected_stage]
            recorded_run_config = dict(payload["run_config"])
            for field in observation_fields:
                recorded_run_config.pop(field, None)
            assert json.dumps(
                recorded_run_config,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ) == json.dumps(
                expected_run_config,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        if expected_sidecar_schema is not None:
            payload = torch.load(
                staged_sidecar, map_location="cpu", weights_only=True)
            assert validate_checkpoint_sidecar_payload_schema(
                payload,
                expected_schema=expected_sidecar_schema,
            ) == expected_sidecar_schema
        os.replace(staged_checkpoint, path)
        live_sidecar = Path(training_state_path(path))
        os.replace(staged_sidecar, live_sidecar)
    return str(path), digest, str(live_sidecar), sha256_file(live_sidecar)


def _publish_test_checkpoint_pair(checkpoint, *, weight=1.0):
    return ts._atomic_torch_save_pair_with_sha256(
        {"weight": torch.tensor([weight])},
        checkpoint,
        sidecar_writer=lambda staged, digest: save_metadata_sidecar(
            staged,
            {
                "vocab_size": 64,
                "d_model": 32,
                "num_heads": 4,
                "n_layers": 1,
                "n_kv_heads": 4,
                "seq_len": 32,
                "rope_theta": 10000.0,
                "d_ff": 128,
                "use_mla": False,
                "use_moe": False,
                "num_experts": 0,
                "moe_top_k": 2,
                "moe_aux_coef": 0.01,
                "jsonl": "/verified/original.jsonl",
            },
            checkpoint_sha256=digest,
        ),
    )


def _hold_older_finalization_then_fail(
        checkpoint, entered, release, messages):
    try:
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            entered.set()
            if not release.wait(30):
                raise TimeoutError("older finalizer release timed out")
            raise RuntimeError("injected older finalization failure")
    except RuntimeError as exc:
        messages.put(("older_rollback", str(exc)))
    except BaseException as exc:
        messages.put(("older_error", repr(exc)))


def _publish_newer_pair_during_finalization(
        checkpoint, attempting, entered, completed, messages):
    try:
        attempting.set()
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            entered.set()
            published = _publish_test_checkpoint_pair(
                checkpoint, weight=2.0)
            ts._assert_final_published_checkpoint_pair_matches(
                published[0],
                published[2],
                checkpoint_sha256=published[1],
                sidecar_sha256=published[3],
            )
        messages.put(("newer_success", published[1], published[3]))
    except BaseException as exc:
        messages.put(("newer_error", repr(exc)))
    finally:
        completed.set()


def test_train_synthetic_refuses_existing_checkpoint_without_overwrite(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    checkpoint.write_bytes(b"existing")

    trainer = _trainer([{"loss": 1.0}])
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_atomic_torch_save_pair_with_sha256") as save:
        with pytest.raises(SystemExit) as exc:
            tsw.run(dataset_json=str(dataset),
                    dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                    tokenizer_path=str(tmp_path / "tokenizer.json"),
                    checkpoint_path=str(checkpoint),
                    seq_len=32, d_model=32, num_heads=4, vocab_size=512)

    assert "--overwrite" in str(exc.value)
    save.assert_not_called()
    # guard must fire BEFORE the expensive SFT pass, not after (F1 fix): no training happened.
    trainer.run_synthetic_sft.assert_not_called()


def test_train_synthetic_exits_on_empty_history_without_saving(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"

    trainer = _trainer([])
    with mock.patch("src.generation.converter.convert_to_jsonl"), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_atomic_torch_save_pair_with_sha256") as save:
        with pytest.raises(SystemExit) as exc:
            tsw.run(dataset_json=str(dataset),
                    dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                    tokenizer_path=str(tmp_path / "tokenizer.json"),
                    checkpoint_path=str(checkpoint),
                    seq_len=32, d_model=32, num_heads=4, vocab_size=512)

    assert "No metrics returned" in str(exc.value)
    save.assert_not_called()


def test_train_synthetic_exits_when_verified_dataset_missing(tmp_path):
    checkpoint = tmp_path / "milestone1_weights.pt"

    with pytest.raises(SystemExit) as exc:
        tsw.run(dataset_json=str(tmp_path / "missing_dataset.json"),
                dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                checkpoint_path=str(checkpoint),
                seq_len=32, d_model=32, num_heads=4, vocab_size=512)

    assert "Verified dataset not found" in str(exc.value)
    assert not checkpoint.exists()


def test_train_synthetic_uses_finite_atomic_checkpoint_save(tmp_path):
    assert tsw.SYNTHETIC_SFT_NUM_GROUPS == MILESTONE1_SFT_NUM_GROUPS == 4
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_bytes(b"tokenizer")

    trainer = _trainer([{"loss": 1.0}])
    state = trainer.model.state_dict.return_value
    with mock.patch("src.generation.converter.convert_to_jsonl"), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint", create=True) as finite, \
         mock.patch.object(
             tsw,
             "_atomic_torch_save_pair_with_sha256",
             create=True,
             side_effect=_write_stub_checkpoint_pair_with_sha256,
         ) as atomic_save, \
         mock.patch.object(tsw, "torch", create=True) as direct_torch:
        direct_torch.__version__ = "test"
        history = tsw.run(dataset_json=str(dataset),
                          dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                          tokenizer_path=str(tokenizer_path),
                          checkpoint_path=str(checkpoint),
                          seq_len=32, d_model=32, num_heads=4, vocab_size=512)

    assert history == [{"loss": 1.0}]
    trainer.run_synthetic_sft.assert_called_once()
    assert trainer.run_synthetic_sft.call_args.kwargs["num_groups"] == 4
    finite.assert_called_once_with(trainer.model, str(checkpoint))
    atomic_save.assert_called_once()
    call_args, call_kwargs = atomic_save.call_args
    assert call_args == (state, str(checkpoint))
    assert callable(call_kwargs["sidecar_writer"])
    assert call_kwargs["expected_stage"] == "milestone1"
    assert call_kwargs["expected_reasoning_format"] == "thought-legacy"
    assert call_kwargs["expected_tokenizer_sha256"] == "2" * 64
    assert call_kwargs["expected_vocab_size"] == 4096
    expected_observation = call_kwargs["expected_milestone1_observation"]
    assert expected_observation["stage"] == "milestone1"
    assert expected_observation["producer"] == "train_synthetic_weights"
    assert expected_observation["settings"]["loss"]["num_groups"] == 4
    assert "checkpoint_sha256" not in expected_observation
    assert "observation_sha256" not in expected_observation
    expected_run_config = call_kwargs["expected_run_config"]
    assert expected_run_config["stage"] == "milestone1"
    assert expected_run_config["tokenizer_sha256"] == "2" * 64
    assert "milestone1_stage_observation" not in expected_run_config
    assert "milestone1_stage_observation_sha256" not in expected_run_config
    assert call_kwargs["expected_sidecar_schema"] == (
        "metadata-only-sidecar-v1")
    assert set(call_kwargs) == {
        "sidecar_writer",
        "expected_sidecar_schema",
        "expected_stage",
        "expected_reasoning_format",
        "expected_tokenizer_sha256",
        "expected_architecture",
        "expected_vocab_size",
        "expected_milestone1_observation",
        "expected_run_config",
    }
    direct_torch.save.assert_not_called()


def test_train_synthetic_writes_metadata_only_training_sidecar(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    jsonl_path = tmp_path / "dataset.jsonl"
    jsonl_path.write_text(
        '{"instruction":"alpha","response":"<think>proof</think>beta"}\n',
        encoding="utf-8",
    )
    _write_tokenizer(tokenizer_path, "alpha alpha alpha", jsonl_path)

    trainer = _trainer([{"loss": 1.0}])
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint", create=True), \
         mock.patch.object(
             tsw,
             "_atomic_torch_save_pair_with_sha256",
             create=True,
             side_effect=_write_stub_checkpoint_pair_with_sha256,
         ):
        tsw.run(dataset_json=str(dataset),
                dataset_jsonl=str(jsonl_path),
                tokenizer_path=str(tokenizer_path),
                checkpoint_path=str(checkpoint),
                seq_len=32, d_model=32, num_heads=4, vocab_size=512)

    sidecar = tsw._training_state_path(str(checkpoint))
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert payload["metadata_only"] is True
    assert len(payload["checkpoint_sha256"]) == 64
    assert payload["run_config"]["stage"] == "milestone1"
    assert payload["run_config"]["num_heads"] == 4
    assert payload["run_config"]["d_model"] == 32
    assert payload["run_config"]["tokenizer"] == str(tokenizer_path.resolve())
    assert payload["run_config"]["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert payload["run_config"]["jsonl"] == str(jsonl_path.resolve())
    assert payload["run_config"]["jsonl_sha256"] == sha256_file(jsonl_path)
    assert payload["run_config"]["reasoning_format"] == "think-v1"
    assert payload["run_config"]["tokenizer_manifest_sha256"] == sha256_file(
        str(tokenizer_path) + ".manifest.json")


def test_train_synthetic_rejects_same_vocab_tokenizer_swap(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    jsonl_path = tmp_path / "dataset.jsonl"
    jsonl_path.write_text(
        '{"instruction":"aaaaaaaa","response":"<think>proof</think>answer"}\n',
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    replacement_path = tmp_path / "replacement-tokenizer.json"
    original = _write_tokenizer(
        tokenizer_path, "aaaaaaaaaaaaaaaa", jsonl_path)
    replacement = _write_tokenizer(replacement_path, "bbbbbbbbbbbbbbbb")
    assert original.vocab_size == replacement.vocab_size
    assert original.encode("aaaaaaaa") != replacement.encode("aaaaaaaa")

    checkpoint = tmp_path / "milestone1_weights.pt"
    trainer = _trainer([{"loss": 1.0}])
    captured = {}

    def _trainer_factory(config, *, tokenizer, with_reference):
        captured["ids"] = tokenizer.encode("aaaaaaaa")
        return trainer

    def _swap_tokenizer(*args, **kwargs):
        os.replace(replacement_path, tokenizer_path)
        return [{"loss": 1.0}]

    trainer.run_synthetic_sft.side_effect = _swap_tokenizer
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           side_effect=_trainer_factory), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(tsw, "_atomic_torch_save_pair_with_sha256") as save:
        with pytest.raises(
                CheckpointMetadataError, match="training tokenizer changed"):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(jsonl_path),
                tokenizer_path=str(tokenizer_path),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
            )

    assert captured["ids"] == original.encode("aaaaaaaa")
    save.assert_not_called()
    assert not checkpoint.exists()
    assert not Path(training_state_path(checkpoint)).exists()


def test_train_synthetic_rejects_converted_jsonl_swap(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    jsonl_path = tmp_path / "dataset.jsonl"
    original_jsonl = (
        '{"instruction":"original",'
        '"response":"<think>proof</think>answer"}\n')
    jsonl_path.write_text(original_jsonl, encoding="utf-8")
    replacement_path = tmp_path / "replacement.jsonl"
    replacement_path.write_text(
        '{"instruction":"replacement",'
        '"response":"<think>proof</think>poison"}\n',
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    _write_tokenizer(tokenizer_path, "original answer", jsonl_path)

    checkpoint = tmp_path / "milestone1_weights.pt"
    trainer = _trainer([{"loss": 1.0}])
    captured = {}

    def _swap_jsonl(jsonl_handle, **kwargs):
        captured["held_text"] = jsonl_handle.read()
        os.replace(replacement_path, jsonl_path)
        return [{"loss": 1.0}]

    trainer.run_synthetic_sft.side_effect = _swap_jsonl
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(tsw, "_atomic_torch_save_pair_with_sha256") as save:
        with pytest.raises(
                CheckpointMetadataError,
                match="converted training JSONL changed"):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(jsonl_path),
                tokenizer_path=str(tokenizer_path),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
            )

    assert captured["held_text"] == original_jsonl
    save.assert_not_called()
    assert not checkpoint.exists()
    assert not Path(training_state_path(checkpoint)).exists()


def test_fresh_native_training_requires_tokenizer_manifest_commit_marker(
        tmp_path):
    jsonl_path = tmp_path / "dataset.jsonl"
    jsonl_path.write_text(
        '{"instruction":"q",'
        '"response":"<think>proof</think>answer"}\n',
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.think-v1.json"
    train_canonical_bundle(
        [str(jsonl_path)], str(tokenizer_path), vocab_size=300)
    Path(str(tokenizer_path) + ".manifest.json").unlink()

    with pytest.raises(
            CheckpointMetadataError,
            match="canonical tokenizer manifest"):
        with tsw._snapshot_training_inputs(
                str(jsonl_path), str(tokenizer_path), 300):
            pass


def test_custom_missing_canonical_tokenizer_builds_complete_bundle(tmp_path):
    jsonl_path = tmp_path / "dataset.jsonl"
    jsonl_path.write_text(
        '{"instruction":"q",'
        '"response":"<think>proof</think>answer"}\n',
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "custom.json"

    with tsw._snapshot_training_inputs(
            str(jsonl_path), str(tokenizer_path), 300) as bundle:
        assert bundle[4] == "think-v1"

    assert tokenizer_path.exists()
    assert Path(str(tokenizer_path) + ".manifest.json").exists()


def test_fresh_native_training_rejects_manifest_from_different_corpus(
        tmp_path):
    tokenizer_source = tmp_path / "tokenizer-source.jsonl"
    tokenizer_source.write_text(
        '{"instruction":"source",'
        '"response":"<think>proof</think>answer"}\n',
        encoding="utf-8",
    )
    training_jsonl = tmp_path / "training.jsonl"
    training_jsonl.write_text(
        '{"instruction":"different",'
        '"response":"<think>proof</think>answer"}\n',
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.think-v1.json"
    train_canonical_bundle(
        [str(tokenizer_source)], str(tokenizer_path), vocab_size=300)

    with pytest.raises(ValueError, match="SHA-256 is absent"):
        with tsw._snapshot_training_inputs(
                str(training_jsonl), str(tokenizer_path), 300):
            pass


def test_train_synthetic_cannot_certify_checkpoint_replacement(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    replacement = tmp_path / "replacement.pt"
    torch.save({"replacement": torch.tensor([9])}, replacement)
    replacement_digest = sha256_file(replacement)

    trainer = _trainer([{"loss": 1.0}])
    trainer.model.state_dict.return_value = _canonical_milestone_state()
    real_publish = tsw._atomic_torch_save_pair_with_sha256
    published = {}

    def _publish_then_replace(state, path, **kwargs):
        result = real_publish(state, path, **kwargs)
        published_path, digest, sidecar_path = result[:3]
        published["digest"] = digest
        os.replace(replacement, path)
        return result

    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tsw,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_publish_then_replace,
        ):
        with pytest.raises(
                CheckpointMetadataError,
                match="prior live paths restored"):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
            )

    sidecar = Path(training_state_path(checkpoint))
    assert not os.path.lexists(checkpoint)
    assert not os.path.lexists(sidecar)
    assert published["digest"] != replacement_digest


@pytest.mark.parametrize(
    "fault",
    ["checkpoint-hardlink", "sidecar-hardlink", "sidecar-rewrite"],
)
def test_train_synthetic_final_pair_guard_rejects_postpublication_drift(
        tmp_path, fault):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    trainer = _trainer([{"loss": 1.0}])
    trainer.model.state_dict.return_value = _canonical_milestone_state()
    real_publish = tsw._atomic_torch_save_pair_with_sha256

    def _publish_then_mutate(state, path, **kwargs):
        result = real_publish(state, path, **kwargs)
        published_path, checkpoint_sha256, sidecar_path = result[:3]
        if fault == "checkpoint-hardlink":
            os.link(published_path, tmp_path / "checkpoint-alias.pt")
        elif fault == "sidecar-hardlink":
            os.link(sidecar_path, tmp_path / "sidecar-alias.pt")
        else:
            payload = torch.load(
                sidecar_path, map_location="cpu", weights_only=True)
            forged_run_config = dict(payload["run_config"])
            forged_run_config["jsonl"] = "/forged/verified-corpus.jsonl"
            save_metadata_sidecar(
                published_path,
                forged_run_config,
                checkpoint_sha256=checkpoint_sha256,
            )
            with ts.snapshot_checkpoint_bundle(published_path) as snapshot:
                assert snapshot.run_config is not None
                assert snapshot.run_config["jsonl"] == (
                    "/forged/verified-corpus.jsonl")
        return result

    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tsw,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_publish_then_mutate,
        ):
        with pytest.raises(
                CheckpointMetadataError, match="prior live paths restored"):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
            )

    sidecar = Path(training_state_path(checkpoint))
    assert not os.path.lexists(checkpoint)
    assert not os.path.lexists(sidecar)


@pytest.mark.parametrize(
    "failure",
    ["late-sidecar-rewrite", "producer-finalization-exception"],
)
@pytest.mark.parametrize("prior_pair", [False, True], ids=["fresh", "overwrite"])
def test_train_synthetic_finalization_failure_restores_prior_state(
        tmp_path, failure, prior_pair):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    checkpoint = tmp_path / "milestone1_weights.pt"
    sidecar = Path(training_state_path(checkpoint))
    prior_checkpoint_bytes = None
    prior_sidecar_bytes = None
    prior_checkpoint_stat = None
    prior_sidecar_stat = None
    if prior_pair:
        _publish_test_checkpoint_pair(checkpoint)
        prior_checkpoint_bytes = checkpoint.read_bytes()
        prior_sidecar_bytes = sidecar.read_bytes()
        prior_checkpoint_stat = os.stat(checkpoint, follow_symlinks=False)
        prior_sidecar_stat = os.stat(sidecar, follow_symlinks=False)

    trainer = _trainer([{"loss": 1.0}])
    trainer.model.state_dict.return_value = _canonical_milestone_state(
        marker=2.0)
    real_publish = tsw._atomic_torch_save_pair_with_sha256

    def _publish_then_fail(state, path, **kwargs):
        result = real_publish(state, path, **kwargs)
        if failure == "producer-finalization-exception":
            raise RuntimeError("injected producer finalization failure")
        published_path, checkpoint_sha256, _, _ = result
        forged_run_config = {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 1,
            "n_kv_heads": 4,
            "seq_len": 32,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "jsonl": "/forged/postpublication.jsonl",
        }
        save_metadata_sidecar(
            published_path,
            forged_run_config,
            checkpoint_sha256=checkpoint_sha256,
        )
        return result

    expected_error = (
        RuntimeError
        if failure == "producer-finalization-exception"
        else CheckpointMetadataError
    )
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tsw,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_publish_then_fail,
         ):
        with pytest.raises(expected_error):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
                overwrite=prior_pair,
            )

    if prior_pair:
        assert checkpoint.read_bytes() == prior_checkpoint_bytes
        assert sidecar.read_bytes() == prior_sidecar_bytes
        restored_checkpoint = os.stat(checkpoint, follow_symlinks=False)
        restored_sidecar = os.stat(sidecar, follow_symlinks=False)
        assert (restored_checkpoint.st_dev, restored_checkpoint.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert (restored_sidecar.st_dev, restored_sidecar.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert restored_checkpoint.st_nlink == 1
        assert restored_sidecar.st_nlink == 1
        with ts.snapshot_checkpoint_bundle(checkpoint) as snapshot:
            assert snapshot.run_config is not None
            assert snapshot.run_config["jsonl"] == "/verified/original.jsonl"
    else:
        assert not os.path.lexists(checkpoint)
        assert not os.path.lexists(sidecar)


def test_final_pair_guard_invalidation_failure_reports_both_errors(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    published, checkpoint_sha256, sidecar, sidecar_sha256 = (
        _publish_test_checkpoint_pair(checkpoint))
    Path(sidecar).write_bytes(b"rewritten sidecar")
    real_unlink = os.unlink

    def _refuse_invalidation(path, *args, **kwargs):
        if os.fspath(path) == sidecar:
            raise PermissionError("injected invalidation refusal")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(ts.os, "unlink", _refuse_invalidation)
    with pytest.raises(
            CheckpointMetadataError,
            match=("final published checkpoint pair validation failed and "
                   "public sidecar invalidation failed.*"
                   "injected invalidation refusal")):
        ts._assert_published_checkpoint_pair_matches_or_invalidate(
            published,
            sidecar,
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
        )

    assert os.path.lexists(sidecar)


def test_final_pair_guard_never_unlinks_caller_supplied_alternate_path(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    published, checkpoint_sha256, sidecar, sidecar_sha256 = (
        _publish_test_checkpoint_pair(checkpoint))
    alternate = tmp_path / "alternate-sidecar.pt"
    alternate.write_bytes(b"must survive")

    with pytest.raises(
            CheckpointMetadataError, match="public sidecar invalidated"):
        ts._assert_published_checkpoint_pair_matches_or_invalidate(
            published,
            str(alternate),
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
        )

    assert alternate.read_bytes() == b"must survive"
    assert not os.path.lexists(sidecar)


def test_final_pair_guard_success_preserves_published_sidecar(tmp_path):
    checkpoint = tmp_path / "model.pt"
    published, checkpoint_sha256, sidecar, sidecar_sha256 = (
        _publish_test_checkpoint_pair(checkpoint))

    ts._assert_published_checkpoint_pair_matches_or_invalidate(
        published,
        sidecar,
        checkpoint_sha256=checkpoint_sha256,
        sidecar_sha256=sidecar_sha256,
    )

    assert sha256_file(sidecar) == sidecar_sha256


def test_non_destructive_final_pair_guard_rejects_alternate_path(tmp_path):
    checkpoint = tmp_path / "model.pt"
    published, checkpoint_sha256, sidecar, sidecar_sha256 = (
        _publish_test_checkpoint_pair(checkpoint))
    alternate = tmp_path / "alternate-sidecar.pt"
    alternate.write_bytes(b"must survive")

    with pytest.raises(CheckpointMetadataError, match="not the canonical"):
        ts._assert_final_published_checkpoint_pair_matches(
            published,
            str(alternate),
            checkpoint_sha256=checkpoint_sha256,
            sidecar_sha256=sidecar_sha256,
        )

    assert alternate.read_bytes() == b"must survive"
    assert sha256_file(sidecar) == sidecar_sha256


@pytest.mark.parametrize(
    ("checkpoint_existed", "sidecar_existed"),
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
    ids=["fresh", "checkpoint-only", "sidecar-only", "prior-pair"],
)
def test_finalization_rollback_restores_each_prior_path_state(
        tmp_path, checkpoint_existed, sidecar_existed):
    checkpoint = tmp_path / "model.pt"
    sidecar = Path(training_state_path(checkpoint))
    if checkpoint_existed:
        checkpoint.write_bytes(b"prior-checkpoint")
    if sidecar_existed:
        sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint_stat = (
        os.stat(checkpoint, follow_symlinks=False)
        if checkpoint_existed else None)
    prior_sidecar_stat = (
        os.stat(sidecar, follow_symlinks=False)
        if sidecar_existed else None)

    with pytest.raises(
            RuntimeError, match="injected producer finalization failure"):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            _publish_test_checkpoint_pair(checkpoint)
            raise RuntimeError("injected producer finalization failure")

    if checkpoint_existed:
        assert checkpoint.read_bytes() == b"prior-checkpoint"
        restored = os.stat(checkpoint, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_checkpoint_stat.st_dev, prior_checkpoint_stat.st_ino)
        assert restored.st_nlink == prior_checkpoint_stat.st_nlink
    else:
        assert not os.path.lexists(checkpoint)
    if sidecar_existed:
        assert sidecar.read_bytes() == b"prior-sidecar"
        restored = os.stat(sidecar, follow_symlinks=False)
        assert (restored.st_dev, restored.st_ino) == (
            prior_sidecar_stat.st_dev, prior_sidecar_stat.st_ino)
        assert restored.st_nlink == prior_sidecar_stat.st_nlink
    else:
        assert not os.path.lexists(sidecar)
    assert list(tmp_path.glob(".model.pt.finalize.*")) == []


def test_finalization_serializes_cooperating_processes_before_snapshot(
        tmp_path):
    checkpoint = tmp_path / "model.pt"
    initial = _publish_test_checkpoint_pair(checkpoint)
    context = mp.get_context("spawn")
    older_entered = context.Event()
    release_older = context.Event()
    newer_attempting = context.Event()
    newer_entered = context.Event()
    newer_completed = context.Event()
    messages = context.Queue()
    older = context.Process(
        target=_hold_older_finalization_then_fail,
        args=(str(checkpoint), older_entered, release_older, messages),
    )
    newer = context.Process(
        target=_publish_newer_pair_during_finalization,
        args=(
            str(checkpoint),
            newer_attempting,
            newer_entered,
            newer_completed,
            messages,
        ),
    )

    older.start()
    try:
        assert older_entered.wait(30)
        newer.start()
        assert newer_attempting.wait(30)
        if newer_entered.wait(2):
            # On unlocked V42, ensure the newer success is complete before the
            # older failing scope restores its stale predecessor over it.
            assert newer_completed.wait(30)
        release_older.set()
        older.join(30)
        newer.join(30)
        assert older.exitcode == 0
        assert newer.exitcode == 0
        outcomes = [messages.get(timeout=10), messages.get(timeout=10)]
    finally:
        release_older.set()
        for process in (older, newer):
            if process.pid is not None and process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(10)

    assert not [item for item in outcomes if item[0].endswith("_error")]
    newer_success = next(
        item for item in outcomes if item[0] == "newer_success")
    assert sha256_file(checkpoint) == newer_success[1]
    assert sha256_file(checkpoint) != initial[1]
    ts._assert_final_published_checkpoint_pair_matches(
        checkpoint,
        training_state_path(checkpoint),
        checkpoint_sha256=newer_success[1],
        sidecar_sha256=newer_success[2],
    )


def test_writer_lock_path_resolves_parent_directory_alias(tmp_path):
    real_directory = tmp_path / "real"
    real_directory.mkdir()
    alias_directory = tmp_path / "alias"
    alias_directory.symlink_to(real_directory, target_is_directory=True)

    assert ts._checkpoint_pair_writer_lock_path(
        alias_directory / "model.pt"
    ) == ts._checkpoint_pair_writer_lock_path(
        real_directory / "model.pt"
    )


def test_writer_lock_path_persists_with_one_inode_across_reuse(tmp_path):
    checkpoint = tmp_path / "model.pt"
    lock_path = Path(ts._checkpoint_pair_writer_lock_path(checkpoint))

    with ts._checkpoint_pair_writer_lock(checkpoint) as held_path:
        assert held_path == str(lock_path)
        first_stat = os.stat(lock_path, follow_symlinks=False)
        assert first_stat.st_nlink == 1
    assert lock_path.is_file()

    with ts._checkpoint_pair_writer_lock(checkpoint) as held_path:
        assert held_path == str(lock_path)
        second_stat = os.stat(lock_path, follow_symlinks=False)
    assert (second_stat.st_dev, second_stat.st_ino) == (
        first_stat.st_dev, first_stat.st_ino)


def test_finalization_rejects_symlink_writer_lock_before_capture(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    lock_path = Path(ts._checkpoint_pair_writer_lock_path(checkpoint))
    target = tmp_path / "lock-target"
    target.write_bytes(b"untrusted")
    lock_path.symlink_to(target)

    with pytest.raises(
            CheckpointMetadataError,
            match="failed to open canonical checkpoint writer lock"):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            pytest.fail("symlink lock must reject before finalization")

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert not os.path.lexists(training_state_path(checkpoint))


def test_finalization_rejects_hardlinked_writer_lock_before_capture(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    lock_path = Path(ts._checkpoint_pair_writer_lock_path(checkpoint))
    lock_path.write_bytes(b"")
    os.link(lock_path, tmp_path / "lock-alias")

    with pytest.raises(CheckpointMetadataError, match="must be single-link"):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            pytest.fail("hardlinked lock must reject before finalization")

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert not os.path.lexists(training_state_path(checkpoint))


def test_finalization_rejects_nonregular_writer_lock_before_capture(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"prior-checkpoint")
    lock_path = Path(ts._checkpoint_pair_writer_lock_path(checkpoint))
    lock_path.mkdir()

    with pytest.raises(
            CheckpointMetadataError,
            match="failed to open canonical checkpoint writer lock"):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            pytest.fail("nonregular lock must reject before finalization")

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert not os.path.lexists(training_state_path(checkpoint))


def test_writer_lock_contention_timeout_precedes_public_path_capture(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"prior-checkpoint")

    def _always_contended(_lock_fd, _operation):
        raise BlockingIOError(errno.EWOULDBLOCK, "injected contention")

    monkeypatch.setattr(ts.fcntl, "flock", _always_contended)
    with pytest.raises(
            CheckpointMetadataError,
            match="timed out waiting for checkpoint writer lock"):
        with ts._checkpoint_pair_writer_lock(
                checkpoint, timeout_seconds=0.0, poll_seconds=0.001):
            pytest.fail("contended writer lock must not enter")

    assert checkpoint.read_bytes() == b"prior-checkpoint"
    assert not os.path.lexists(training_state_path(checkpoint))


def test_finalization_holds_writer_lock_around_prior_path_capture(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    events = []

    @contextmanager
    def _record_writer_lock(_checkpoint):
        events.append("lock-enter")
        try:
            yield str(tmp_path / ".model.pt.writer.lock")
        finally:
            events.append("lock-exit")

    def _record_prior_capture(live_path, _backup_path):
        events.append(f"capture:{Path(live_path).name}")
        return None

    monkeypatch.setattr(
        ts, "_checkpoint_pair_writer_lock", _record_writer_lock)
    monkeypatch.setattr(
        ts, "_link_live_path_for_pair_rollback", _record_prior_capture)

    with ts._checkpoint_pair_finalization_rollback(checkpoint):
        events.append("body")

    assert events == [
        "lock-enter",
        "capture:model.pt",
        "capture:model.train_state.pt",
        "body",
        "lock-exit",
    ]


def test_finalization_rollback_failure_invalidates_canonical_sidecar(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    _publish_test_checkpoint_pair(checkpoint)
    sidecar = Path(training_state_path(checkpoint))
    real_replace = os.replace

    with pytest.raises(
            CheckpointMetadataError,
            match=("checkpoint pair finalization failed and rollback failed; "
                   "public sidecar invalidated.*"
                   "injected checkpoint rollback failure")):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            _publish_test_checkpoint_pair(checkpoint)

            def _refuse_checkpoint_rollback(source, destination):
                if os.path.abspath(destination) == os.path.abspath(checkpoint):
                    raise PermissionError(
                        "injected checkpoint rollback failure")
                return real_replace(source, destination)

            monkeypatch.setattr(ts.os, "replace", _refuse_checkpoint_rollback)
            raise RuntimeError("injected producer finalization failure")

    assert os.path.lexists(checkpoint)
    assert not os.path.lexists(sidecar)


def test_finalization_rollback_and_invalidation_failure_reports_all_errors(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    _publish_test_checkpoint_pair(checkpoint)
    sidecar = Path(training_state_path(checkpoint))
    real_replace = os.replace
    real_unlink = os.unlink

    with pytest.raises(
            CheckpointMetadataError,
            match=("finalization failed, rollback failed, and public sidecar "
                   "invalidation failed.*"
                   "injected producer finalization failure.*"
                   "injected checkpoint rollback failure.*"
                   "injected sidecar invalidation failure")):
        with ts._checkpoint_pair_finalization_rollback(checkpoint):
            _publish_test_checkpoint_pair(checkpoint)

            def _refuse_checkpoint_rollback(source, destination):
                if os.path.abspath(destination) == os.path.abspath(checkpoint):
                    raise PermissionError(
                        "injected checkpoint rollback failure")
                return real_replace(source, destination)

            def _refuse_sidecar_invalidation(path, *args, **kwargs):
                if os.path.abspath(path) == os.path.abspath(sidecar):
                    raise PermissionError(
                        "injected sidecar invalidation failure")
                return real_unlink(path, *args, **kwargs)

            monkeypatch.setattr(ts.os, "replace", _refuse_checkpoint_rollback)
            monkeypatch.setattr(ts.os, "unlink", _refuse_sidecar_invalidation)
            raise RuntimeError("injected producer finalization failure")

    assert os.path.lexists(checkpoint)
    assert os.path.lexists(sidecar)


def test_atomic_pair_publisher_returns_exact_sidecar_digest(tmp_path):
    checkpoint = tmp_path / "model.pt"
    result = _publish_test_checkpoint_pair(checkpoint)

    assert len(result) == 4
    _, _, sidecar_path, sidecar_sha256 = result
    assert sidecar_sha256 == sha256_file(sidecar_path)


def _run_synthetic_with_injected_sidecar_failure(
        tmp_path, checkpoint, *, overwrite=False):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    trainer = _trainer([{"loss": 1.0}])
    trainer.model.state_dict.return_value = _canonical_milestone_state()
    with mock.patch.object(tsw, "_load_c_converter",
                           return_value=lambda *args, **kwargs: None), \
         mock.patch.object(tsw, "_snapshot_training_inputs",
                           return_value=_training_inputs()), \
         mock.patch.object(tsw, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tsw, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tsw,
             "_save_metadata_sidecar",
             side_effect=RuntimeError("injected sidecar serialization failure"),
         ):
        with pytest.raises(
                RuntimeError, match="injected sidecar serialization failure"):
            tsw.run(
                dataset_json=str(dataset),
                dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                checkpoint_path=str(checkpoint),
                seq_len=32,
                d_model=32,
                num_heads=4,
                n_layers=1,
                vocab_size=280,
                batch_size=1,
                overwrite=overwrite,
            )


def test_fresh_sidecar_serialization_failure_exposes_neither_artifact(
        tmp_path):
    checkpoint = tmp_path / "milestone1_weights.pt"

    _run_synthetic_with_injected_sidecar_failure(tmp_path, checkpoint)

    assert not checkpoint.exists()
    assert not Path(training_state_path(checkpoint)).exists()
    assert list(tmp_path.glob(".milestone1_weights.pt.tmp.*")) == []


def test_overwrite_sidecar_serialization_failure_preserves_prior_pair(
        tmp_path):
    checkpoint = tmp_path / "milestone1_weights.pt"
    sidecar = Path(training_state_path(checkpoint))
    checkpoint.write_bytes(b"prior-checkpoint")
    sidecar.write_bytes(b"prior-sidecar")
    prior_checkpoint = checkpoint.read_bytes()
    prior_sidecar = sidecar.read_bytes()

    _run_synthetic_with_injected_sidecar_failure(
        tmp_path, checkpoint, overwrite=True)

    assert checkpoint.read_bytes() == prior_checkpoint
    assert sidecar.read_bytes() == prior_sidecar
    assert list(tmp_path.glob(".milestone1_weights.pt.tmp.*")) == []


def test_train_synthetic_rejects_non_positive_batch_size_before_convert(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")

    with mock.patch.object(tsw, "_load_c_converter") as load_converter:
        with pytest.raises(SystemExit, match="batch_size"):
            tsw.run(dataset_json=str(dataset),
                    dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                    checkpoint_path=str(tmp_path / "milestone1_weights.pt"),
                    batch_size=0)

    load_converter.assert_not_called()


def test_train_synthetic_rejects_use_moe_without_enough_experts(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")

    with mock.patch.object(tsw, "_load_c_converter") as load_converter:
        with pytest.raises(SystemExit, match="--use-moe requires --num-experts >= 2"):
            tsw.run(dataset_json=str(dataset),
                    dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                    checkpoint_path=str(tmp_path / "milestone1_weights.pt"),
                    use_moe=True,
                    num_experts=0)

    load_converter.assert_not_called()


def test_train_synthetic_alpha_diff_gate_fails_fast_before_convert(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]")
    monkeypatch.delenv("ALPHA_DIFF_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("PHASE4_DIFFICULTY_HARDENED", raising=False)

    with mock.patch.object(tsw, "_load_c_converter") as load_converter:
        with pytest.raises(RuntimeError, match="axis-C curriculum"):
            tsw.run(dataset_json=str(dataset),
                    dataset_jsonl=str(tmp_path / "dataset.jsonl"),
                    checkpoint_path=str(tmp_path / "milestone1_weights.pt"),
                    alpha_diff=0.25)

    load_converter.assert_not_called()


def test_train_english_refuses_existing_checkpoint_without_overwrite(tmp_path):
    out = tmp_path / "combined_english_c_weights.pt"
    out.write_bytes(b"existing")

    def _exists(path):
        path = str(path)
        return (
            path.endswith("grpo_weights.pt")
            or path.endswith("dataset.json")
            or path == str(out)
        )

    trainer = _trainer([{"loss": 1.0}])
    with mock.patch.object(tem.ReasoningTokenizer, "from_bytes", return_value=_tokenizer()), \
         mock.patch.object(tem, "create_train_from_scratch_trainer",
                           return_value=trainer), \
         mock.patch.object(tem, "_load_english_converter",
                           return_value=mock.MagicMock()), \
         mock.patch.object(tem.os.path, "exists", side_effect=_exists), \
         mock.patch.object(tem, "_atomic_torch_save_pair_with_sha256") as save, \
         mock.patch.object(sys, "argv", ["train_english_meaning.py", "--out", str(out)]):
        with pytest.raises(SystemExit) as exc:
            tem.main()

    assert "--overwrite" in str(exc.value)
    save.assert_not_called()
    # guard must fire BEFORE the continuation SFT (F2 fix): no training happened.
    trainer.run_synthetic_sft.assert_not_called()


def test_train_scaled_refuses_existing_fresh_checkpoint_without_overwrite(tmp_path):
    checkpoint = tmp_path / "scaled.pt"
    checkpoint.write_bytes(b"existing")

    with mock.patch.object(ts, "_validate_alpha_diff"), \
         mock.patch("src.generation.converter.convert_to_jsonl"), \
         mock.patch.object(ts, "train_to_file"), \
         mock.patch.object(ts.ReasoningTokenizer, "load", return_value=_tokenizer()), \
         mock.patch.object(ts, "create_train_from_scratch_trainer",
                           return_value=_trainer([{"loss": 1.0}])), \
         mock.patch.object(ts.torch, "save") as save:
        with pytest.raises(SystemExit) as exc:
            ts.run(str(tmp_path / "dataset.json"),
                   str(tmp_path / "dataset.jsonl"),
                   str(tmp_path / "tokenizer.json"),
                   str(checkpoint),
                   epochs=1, batch_size=1, seq_len=32, d_model=32,
                   num_heads=4, resume=False)

    assert "--overwrite" in str(exc.value)
    save.assert_not_called()


def test_train_scaled_refuses_resume_when_checkpoint_missing(tmp_path):
    checkpoint = tmp_path / "missing.pt"

    with mock.patch.object(ts, "_validate_alpha_diff"), \
         mock.patch("src.generation.converter.convert_to_jsonl") as convert, \
         mock.patch.object(ts, "train_to_file"), \
         mock.patch.object(ts.ReasoningTokenizer, "load", return_value=_tokenizer()), \
         mock.patch.object(ts, "create_train_from_scratch_trainer",
                           return_value=_trainer([{"loss": 1.0}])), \
         mock.patch.object(ts, "build_batches", return_value=([], 0)), \
         mock.patch.object(ts.torch, "save") as save:
        with pytest.raises(SystemExit) as exc:
            ts.run(str(tmp_path / "dataset.json"),
                   str(tmp_path / "dataset.jsonl"),
                   str(tmp_path / "tokenizer.json"),
                   str(checkpoint),
                   epochs=1, batch_size=1, seq_len=32, d_model=32,
                   num_heads=4, resume=True)

    assert "resume requested" in str(exc.value)
    convert.assert_not_called()
    save.assert_not_called()


def test_run_grpo_refuses_existing_checkpoint_without_overwrite(tmp_path):
    out = tmp_path / "grpo_weights.pt"
    out.write_bytes(b"existing")

    with mock.patch.object(sys, "argv", ["run_grpo_reinforcement.py", "--out", str(out)]):
        with pytest.raises(SystemExit) as exc:
            grpo.main()

    assert "--overwrite" in str(exc.value)


def test_run_grpo_propagates_checkpoint_architecture_sidecar(tmp_path, monkeypatch):
    base = tmp_path / "milestone.pt"
    out = tmp_path / "grpo.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    torch.save({"weight": torch.ones(1)}, base)
    tokenizer_path.write_text("stub")
    save_metadata_sidecar(base, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 768,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "stage": "milestone1",
        "source_marker": "milestone",
        "reasoning_format": "think-v1",
        "epochs": 99,
        "batch_size": 77,
        "grpo_stage_observation": {"schema": "stale"},
        "grpo_stage_observation_sha256": "f" * 64,
        "base_checkpoint": "/stale/base.pt",
        "base_checkpoint_sha256": "1" * 64,
        "base_checkpoint_training_state_sha256": "2" * 64,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    })

    tokenizer = mock.MagicMock(vocab_size=512, eos_id=2, pad_id=0)
    tokenizer.encode.return_value = [20, 21]
    model = mock.MagicMock()
    model.named_parameters.return_value = [
        ("weight", torch.nn.Parameter(torch.ones(1))),
    ]
    model.state_dict.return_value = {"weight": torch.full((1,), 2.0)}
    trainer = mock.MagicMock(model=model, device=torch.device("cpu"))

    import src.generation.topic_tree as topic_tree
    import src.generation.teacher as teacher_module
    import src.verification.engine as engine_module
    import src.verification.reward as reward_module

    teacher = mock.MagicMock(
        api_key="must-not-be-recorded",
        model_name="teacher-telemetry-label",
        base_url="http://127.0.0.1:8000/v1",
        max_tokens=8192,
        reasoning_effort="low",
        samples_per_call=1,
        teacher_profile="standard",
    )
    candidate_rows = [
        {
            "code": f"int arrays(void) {{ return {index}; }}",
            "testbench": "",
        }
        for index in range(4)
    ]
    candidate_sha256 = [
        hashlib.sha256(json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest()
        for row in candidate_rows
    ]
    candidate_batch_sha256 = hashlib.sha256(json.dumps(
        candidate_sha256,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    candidate_completions = [
        f"reasoning</think> int arrays(void) {{ return {index}; }}"
        for index in range(4)
    ]
    candidate_completion_sha256 = [
        hashlib.sha256(completion.encode("utf-8")).hexdigest()
        for completion in candidate_completions
    ]
    candidate_completion_batch_sha256 = hashlib.sha256(json.dumps(
        candidate_completion_sha256,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    candidate_token_ids = [
        [10, 2],
        [11, 2],
        [12, 2],
        [13, 2],
    ]
    tokenizer.decode.side_effect = lambda token_ids: candidate_completions[
        {10: 0, 11: 1, 12: 2, 13: 3}[tuple(token_ids)[0]]
    ]
    candidate_token_sha256 = [
        hashlib.sha256(json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest()
        for row in candidate_token_ids
    ]
    candidate_token_batch_sha256 = hashlib.sha256(json.dumps(
        candidate_token_sha256,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    rollout_projection = _grpo_rollout_projection(
        [20, 21], candidate_token_ids, pad_id=0)
    teacher_signature = "int arrays(void);"
    prompt = (
        "Write strict ISO C11 implementing `int arrays(void);` for: arrays\n"
        "<think>\n"
    )
    history_rewards = [3.0, 2.0, 1.0, -1.0]
    history_metrics = grpo.canonical_grpo_teacher_correctness_metrics(
        history_rewards)
    teacher_rows, teacher_digest, grading_digest = (
        _fixture_grpo_teacher_test_material())
    history = [{
        "epoch": 0,
        "topic": "arrays",
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "teacher_signature": teacher_signature,
        "teacher_oracle_tests": teacher_rows,
        "teacher_oracle_sha256": teacher_digest,
        "grading_tests_sha256": grading_digest,
        "oracle_test_count": 1,
        "candidate_rows": candidate_rows,
        "candidate_count": 4,
        "candidate_sha256": candidate_sha256,
        "candidate_batch_sha256": candidate_batch_sha256,
        "candidate_completions": candidate_completions,
        "candidate_completion_sha256": candidate_completion_sha256,
        "candidate_completion_batch_sha256": (
            candidate_completion_batch_sha256),
        "candidate_reasoning_closed": [True] * 4,
        "candidate_token_ids": candidate_token_ids,
        "candidate_token_sha256": candidate_token_sha256,
        "candidate_token_batch_sha256": candidate_token_batch_sha256,
        "candidate_eos_terminated": [True] * 4,
        **rollout_projection,
        "reward_mode": "teacher_correctness",
        "loss": 0.1,
        "rewards": history_rewards,
        "blend_weight": 1.0,
        **history_metrics,
    }]
    history.append({**history[0], "epoch": 1})

    def run_grpo_with_schedule(*args, **kwargs):
        kwargs["schedule_observations"].extend([
            {
                "index": 0,
                "epoch": 0,
                "position": 0,
                "topic": "arrays",
                "outcome": "updated",
                "update_index": 0,
            },
            {
                "index": 1,
                "epoch": 1,
                "position": 0,
                "topic": "arrays",
                "outcome": "updated",
                "update_index": 1,
            },
        ])
        return history

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    with mock.patch.object(grpo.ReasoningTokenizer, "from_bytes", return_value=tokenizer), \
         mock.patch.object(grpo, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(
             grpo, "run_grpo", side_effect=run_grpo_with_schedule,
         ) as run_grpo_mock, \
         mock.patch.object(
             grpo,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_write_stub_checkpoint_pair_with_sha256,
         ), \
         mock.patch.object(topic_tree, "get_all_topics", return_value=["arrays"]), \
         mock.patch.object(engine_module, "VerificationEngine", return_value=object()), \
         mock.patch.object(
             reward_module,
             "VerificationReward",
             return_value=_FixtureGrpoRewardReplayer(history_rewards),
         ), \
         mock.patch.object(teacher_module, "TeacherModel", return_value=teacher), \
         mock.patch.object(sys, "argv", [
             "run_grpo_reinforcement.py",
             "--checkpoint", str(base),
             "--tokenizer", str(tokenizer_path),
             "--out", str(out),
             "--epochs", "2",
             "--topics-per-epoch", "3",
             "--group-size", "4",
             "--max-new-tokens", "64",
             "--lr", "0.00002",
             "--strict-reward",
             "--seed", "17",
         ]):
        grpo.main()

    payload = torch.load(
        training_state_path(out), map_location="cpu", weights_only=True)
    assert payload["metadata_only"] is True
    assert payload["run_config"]["stage"] == "grpo"
    assert payload["run_config"]["source_marker"] == "milestone"
    assert payload["run_config"]["num_heads"] == 4
    assert payload["run_config"]["seq_len"] == 768
    assert payload["run_config"]["base_checkpoint"] == str(base.resolve())
    assert payload["run_config"]["base_checkpoint_sha256"] == sha256_file(base)
    assert payload["run_config"][
        "base_checkpoint_training_state_sha256"
    ] == sha256_file(training_state_path(base))
    assert payload["run_config"]["epochs"] == 2
    assert payload["run_config"]["batch_size"] == 77
    assert payload["run_config"]["topics_per_epoch"] == 3
    assert payload["run_config"]["group_size"] == 4
    assert payload["run_config"]["max_new_tokens"] == 64
    assert payload["run_config"]["lr"] == 0.00002
    assert payload["run_config"]["seed"] == 17
    assert payload["run_config"]["strict_reward"] is True
    assert payload["run_config"]["device"] == "cpu"
    assert payload["run_config"]["deterministic_algorithms"] is payload[
        "run_config"]["grpo_stage_observation"]["execution"][
            "deterministic_algorithms"]
    assert payload["run_config"]["cudnn_benchmark"] is payload[
        "run_config"]["grpo_stage_observation"]["execution"][
            "cudnn_benchmark"]
    assert run_grpo_mock.call_args.kwargs["reasoning_format"] == "think-v1"
    assert run_grpo_mock.call_args.kwargs["schedule_observations"] == (
        observation_schedule := [
            {
                "index": 0,
                "epoch": 0,
                "position": 0,
                "topic": "arrays",
                "outcome": "updated",
                "update_index": 0,
            },
            {
                "index": 1,
                "epoch": 1,
                "position": 0,
                "topic": "arrays",
                "outcome": "updated",
                "update_index": 1,
            },
        ]
    )

    observation = payload["run_config"]["grpo_stage_observation"]
    assert observation["schema"] == "grpo-stage-observation-v15"
    assert observation["raw_candidate_completions_recorded"] is True
    assert observation["raw_candidate_token_ids_recorded"] is True
    assert observation["raw_prompt_token_ids_recorded"] is True
    assert observation["reasoning_format"] == "think-v1"
    assert observation["reasoning_format"] == payload["run_config"][
        "reasoning_format"]
    assert observation["stage"] == "grpo"
    assert observation["parent"] == {
        "checkpoint_sha256": sha256_file(base),
        "sidecar_sha256": sha256_file(training_state_path(base)),
    }
    assert observation["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert observation["checkpoint_sha256"] == sha256_file(out)
    expected_pool_sha256 = hashlib.sha256(json.dumps(
        ["arrays"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    assert observation["prompt_pool"] == {
        "count": 1,
        "sha256": expected_pool_sha256,
        "topics": ["arrays"],
    }
    assert observation["execution"]["seed"] == 17
    assert observation["execution"]["schedule_algorithm"] == (
        grpo.GRPO_SCHEDULE_ALGORITHM)
    assert payload["run_config"]["schedule_algorithm"] == (
        grpo.GRPO_SCHEDULE_ALGORITHM)
    assert observation["execution"]["epochs"] == 2
    assert observation["execution"]["topics_per_epoch"] == 3
    assert observation["execution"]["group_size"] == 4
    assert observation["execution"]["max_new_tokens"] == 64
    assert observation["execution"]["device"] == "cpu"
    assert observation["optimizer"] == {
        "name": "AdamW",
        "lr": 0.00002,
    }
    assert observation["loss"] == {
        "name": "GRPOLoss",
        "epsilon": 0.2,
        "beta": 0.0,
        "advantage_eps": 1e-8,
        "masked_mean_eps": 1e-8,
        "gradient_clip_norm": 1.0,
        "recorded_component": "single_step_on_policy",
        "policy_loss_replay_contract": (
            "single-step-on-policy-loss-replay-v1"),
        "policy_loss_replay_device": "cpu",
    }
    assert observation["reward"] == {
        "mode": "teacher_correctness_corroborated",
        "strict_only": True,
        "container_mode": True,
        "require_distinct_outputs": True,
        "outcome_replay_contract": (
            "strict-c-corroborated-reward-replay-v1"),
        "infrastructure_fail_closed": True,
    }
    assert observation["teacher"] == {
        "telemetry_model_label": "teacher-telemetry-label",
        "base_url": "http://127.0.0.1:8000/v1",
        "max_tokens": 8192,
        "reasoning_effort": "low",
        "samples_per_call": 1,
        "teacher_profile": "standard",
        "api_key_recorded": False,
        "service_identity_attested": False,
    }
    assert observation["update_count"] == 2
    assert observation["updates"][0]["topic"] == "arrays"
    assert observation["updates"][0]["teacher_signature"] == (
        teacher_signature)
    assert observation["updates"][0]["teacher_oracle_tests"] == teacher_rows
    assert observation["updates"][0]["prompt_sha256"] == hashlib.sha256(
        prompt.encode("utf-8")).hexdigest()
    assert "prompt" not in observation["updates"][0]
    assert observation["updates"][0]["candidate_rows"] == candidate_rows
    assert observation["updates"][0]["candidate_count"] == 4
    assert observation["updates"][0]["candidate_token_ids"] == (
        candidate_token_ids)
    assert observation["updates"][0]["candidate_eos_terminated"] == (
        [True] * 4)
    assert observation["updates"][0]["prompt_token_ids"] == [20, 21]
    assert observation["updates"][0]["rollout_width"] == 4
    assert observation["updates"][0]["action_mask_true_count"] == 8
    assert observation["updates"][0]["metrics"] == history_metrics
    assert "loss" not in observation["updates"][0]
    assert observation["updates"][0]["policy_loss"] == (
        grpo.canonical_grpo_single_step_policy_loss(
            history_rewards,
            prompt_token_count=2,
            candidate_token_ids=candidate_token_ids,
            rollout_width=4,
        )
    )
    assert observation["schedule_slot_count"] == 2
    assert observation["schedule_slots"] == observation_schedule
    expected_schedule_sha256 = hashlib.sha256(json.dumps(
        observation["schedule_slots"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    assert observation["schedule_slots_sha256"] == expected_schedule_sha256
    expected_updates_sha256 = hashlib.sha256(json.dumps(
        observation["updates"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    assert observation["updates_sha256"] == expected_updates_sha256
    assert observation["raw_teacher_tests_recorded"] is True
    assert observation["raw_candidates_recorded"] is True
    assert observation["policy_loss_recorded"] is True
    assert observation["total_optimization_loss_recorded"] is False
    assert observation["moe_auxiliary_loss_recorded"] is False
    assert observation["total_optimization_loss_attested"] is False
    assert observation["cross_version_policy_loss_replay_attested"] is False
    assert observation["accelerator_policy_loss_replay_attested"] is False
    assert observation["raw_prompts_recorded"] is False
    assert observation["skipped_topic_observations_recorded"] is True
    assert observation["complete_schedule_attested"] is False
    assert observation["skip_reason_truth_attested"] is False
    assert observation["parameter_deltas_attested"] is False
    assert observation["causal_process_attested"] is False
    assert observation["capability_authority"] is False
    assert observation["promotion_authority"] is False

    digest_payload = dict(observation)
    receipt_sha256 = digest_payload.pop("observation_sha256")
    expected_observation_sha256 = hashlib.sha256(json.dumps(
        digest_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    assert receipt_sha256 == expected_observation_sha256
    assert payload["run_config"][
        "grpo_stage_observation_sha256"
    ] == expected_observation_sha256
    serialized = json.dumps(observation, sort_keys=True)
    assert "must-not-be-recorded" not in serialized
    assert "api_key" not in serialized.replace("api_key_recorded", "")


def _valid_grpo_raw_update() -> dict:
    teacher_signature = "int arrays(void);"
    prompt = (
        "Write strict ISO C11 implementing `int arrays(void);` for: arrays\n"
        "<think>\n"
    )
    candidate_rows, candidate_sha256, candidate_batch_sha256 = (
        _fixture_grpo_candidate_material())
    teacher_rows, teacher_digest, grading_digest = (
        _fixture_grpo_teacher_test_material())
    update = {
        "epoch": 0,
        "topic": "arrays",
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "teacher_signature": teacher_signature,
        "teacher_oracle_tests": teacher_rows,
        "teacher_oracle_sha256": teacher_digest,
        "grading_tests_sha256": grading_digest,
        "oracle_test_count": 1,
        "candidate_rows": candidate_rows,
        "candidate_count": 2,
        "candidate_sha256": candidate_sha256,
        "candidate_batch_sha256": candidate_batch_sha256,
        "reward_mode": "teacher_correctness",
        "loss": 0.1,
        "rewards": [1.0, 2.0],
        "blend_weight": 1.0,
        "advantage_mean": 0.0,
        "advantage_std": 1.0,
        "clip_fraction": 0.0,
        "approx_kl": 0.0,
        "reward_mean": 1.5,
    }
    _attach_grpo_completion_material(update)
    return update


def _fixture_grpo_teacher_test_material() -> tuple[list[dict], str, str]:
    rows = [
        {
            "testbench": (
                "#include <assert.h>\n"
                "int arrays(void);\n"
                "int main(void){assert(arrays()==1);return 0;}\n"
            ),
            "discriminating": True,
        },
        {
            "testbench": (
                "int arrays(void);\n"
                "int main(void){return arrays()==1?0:1;}\n"
            ),
            "discriminating": False,
        },
    ]
    grading_rows = [rows[0]]
    canonical = lambda value: hashlib.sha256(json.dumps(  # noqa: E731
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return (
        rows,
        canonical({
            "signature": "int arrays(void);",
            "tests": rows,
        }),
        canonical(grading_rows),
    )


def _fixture_grpo_candidate_material() -> tuple[list[dict], list[str], str]:
    rows = [
        {
            "code": "int arrays(void) { return 1; }",
            "testbench": "",
        },
        {
            "code": "",
            "testbench": "",
        },
    ]
    canonical = lambda value: hashlib.sha256(json.dumps(  # noqa: E731
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    digests = [canonical(row) for row in rows]
    return rows, digests, canonical(digests)


def _fixture_grpo_completion_material(
) -> tuple[list[str], list[str], str, list[bool]]:
    completions = [
        "reasoning</think> int arrays(void) { return 1; }",
        "truncated reasoning",
    ]
    digests = [
        hashlib.sha256(completion.encode("utf-8")).hexdigest()
        for completion in completions
    ]
    canonical = lambda value: hashlib.sha256(json.dumps(  # noqa: E731
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return completions, digests, canonical(digests), [True, False]


def _attach_grpo_candidate_material(update: dict) -> None:
    rows, digests, batch_digest = _fixture_grpo_candidate_material()
    update.update({
        "candidate_rows": rows,
        "candidate_count": len(rows),
        "candidate_sha256": digests,
        "candidate_batch_sha256": batch_digest,
    })


def _attach_grpo_completion_material(update: dict) -> None:
    completions, digests, batch_digest, closed = (
        _fixture_grpo_completion_material())
    update.update({
        "candidate_completions": completions,
        "candidate_completion_sha256": digests,
        "candidate_completion_batch_sha256": batch_digest,
        "candidate_reasoning_closed": closed,
    })


def _valid_grpo_v28_raw_update() -> dict:
    update = _valid_grpo_raw_update()
    _attach_grpo_completion_material(update)
    return update


class _FixtureGrpoTokenReplayTokenizer:
    vocab_size = 32
    eos_id = 2
    pad_id = 0

    def encode(self, _text):
        return [20, 21]

    def decode(self, token_ids):
        values = tuple(token_ids)
        if values == ():
            return ""
        if values == (10,):
            return "reasoning</think> int arrays(void) { return 1; }"
        if values == (0, 10):
            return "reasoning</think> int arrays(void) { return 1; }"
        if values == (11, 12, 13):
            return "truncated reasoning"
        if values == (14,):
            return "unrelated completion"
        raise ValueError(f"unexpected fixture token row {values!r}")


class _FixtureGrpoRewardVerifier:
    container_mode = True
    require_distinct_outputs = True


class _FixtureGrpoRewardReplayer:
    verifier = _FixtureGrpoRewardVerifier()

    def __init__(self, rewards=(1.0, 2.0)):
        if not rewards:
            raise ValueError("fixture reward vector must be nonempty")
        self.rewards = list(rewards)
        self.call_count = 0

    def correctness_reward_corroborated_checked(self, _code, _tests):
        reward = self.rewards[self.call_count % len(self.rewards)]
        self.call_count += 1
        return reward


def _normalize_grpo_updates(*args, **kwargs):
    kwargs.setdefault("reward_replayer", _FixtureGrpoRewardReplayer())
    return grpo._normalize_grpo_update_observations(*args, **kwargs)


def _attach_grpo_token_material(update: dict) -> None:
    token_rows = [[10, 2], [11, 12, 13]]
    digests = [
        hashlib.sha256(json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest()
        for row in token_rows
    ]
    update.update({
        "candidate_token_ids": token_rows,
        "candidate_token_sha256": digests,
        "candidate_token_batch_sha256": hashlib.sha256(json.dumps(
            digests,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest(),
        "candidate_eos_terminated": [True, False],
    })


def _grpo_rollout_projection(
    prompt_token_ids: list[int],
    candidate_token_ids: list[list[int]],
    *,
    pad_id: int,
) -> dict:
    canonical = lambda value: hashlib.sha256(json.dumps(  # noqa: E731
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    width = max(
        len(prompt_token_ids) + len(row) for row in candidate_token_ids)
    padded_inputs = []
    action_masks = []
    for row in candidate_token_ids:
        padding = width - len(prompt_token_ids) - len(row)
        padded_inputs.append([
            *prompt_token_ids, *row, *([pad_id] * padding)])
        action_masks.append([
            *([False] * len(prompt_token_ids)),
            *([True] * len(row)),
            *([False] * padding),
        ])
    input_digests = [canonical(row) for row in padded_inputs]
    mask_digests = [canonical(row) for row in action_masks]
    return {
        "prompt_token_ids": list(prompt_token_ids),
        "prompt_token_count": len(prompt_token_ids),
        "prompt_token_sha256": canonical(prompt_token_ids),
        "rollout_input_sha256": input_digests,
        "rollout_input_batch_sha256": canonical(input_digests),
        "action_mask_sha256": mask_digests,
        "action_mask_batch_sha256": canonical(mask_digests),
        "rollout_width": width,
        "action_mask_true_count": sum(map(len, candidate_token_ids)),
    }


def _attach_grpo_rollout_material(update: dict) -> None:
    update.update(_grpo_rollout_projection(
        [20, 21], update["candidate_token_ids"], pad_id=0))


def _valid_grpo_v29_raw_update() -> dict:
    update = _valid_grpo_v28_raw_update()
    _attach_grpo_token_material(update)
    return update


def _valid_grpo_v30_raw_update() -> dict:
    update = _valid_grpo_v29_raw_update()
    _attach_grpo_rollout_material(update)
    return update


def test_grpo_v27_stage_observation_accepts_replayable_candidate_material():
    update = _valid_grpo_raw_update()
    _attach_grpo_candidate_material(update)

    normalized = _normalize_grpo_updates(
        [update], reasoning_format="think-v1")

    rows, digests, batch_digest = _fixture_grpo_candidate_material()
    assert normalized[0]["candidate_rows"] == rows
    assert normalized[0]["candidate_count"] == len(rows)
    assert normalized[0]["candidate_sha256"] == digests
    assert normalized[0]["candidate_batch_sha256"] == batch_digest


def test_grpo_v28_stage_observation_accepts_replayable_completion_material():
    update = _valid_grpo_v28_raw_update()

    normalized = _normalize_grpo_updates(
        [update], reasoning_format="think-v1")

    completions, digests, batch_digest, closed = (
        _fixture_grpo_completion_material())
    assert normalized[0]["candidate_completions"] == completions
    assert normalized[0]["candidate_completion_sha256"] == digests
    assert normalized[0]["candidate_completion_batch_sha256"] == batch_digest
    assert normalized[0]["candidate_reasoning_closed"] == closed
    assert normalized[0]["candidate_rows"] == _fixture_grpo_candidate_material()[0]


def test_grpo_v30_stage_observation_accepts_replayable_rollout_material():
    update = _valid_grpo_v30_raw_update()

    normalized = _normalize_grpo_updates(
        [update],
        reasoning_format="think-v1",
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        seq_len=128,
    )

    assert normalized[0]["candidate_token_ids"] == [[10, 2], [11, 12, 13]]
    assert normalized[0]["candidate_eos_terminated"] == [True, False]
    assert len(normalized[0]["candidate_token_sha256"]) == 2
    assert len(normalized[0]["candidate_token_batch_sha256"]) == 64
    assert normalized[0]["prompt_token_ids"] == [20, 21]
    assert normalized[0]["rollout_width"] == 5
    assert normalized[0]["action_mask_true_count"] == 5


def test_grpo_v30_candidate_observation_replays_rollout_geometry():
    completions, *_ = _fixture_grpo_completion_material()
    rows, *_ = _fixture_grpo_candidate_material()
    candidates = [
        {
            **row,
            "decoded_completion": completion,
            "reasoning_closed": closed,
            "candidate_token_ids": token_ids,
            "prompt_token_ids": [20, 21],
        }
        for row, completion, closed, token_ids in zip(
            rows,
            completions,
            [True, False],
            [[10, 2], [11, 12, 13]],
            strict=True,
        )
    ]

    material = grpo._candidate_observation(
        candidates,
        prompt=_valid_grpo_raw_update()["prompt"],
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        seq_len=128,
        max_new_tokens=3,
    )

    assert material["candidate_token_ids"] == [[10, 2], [11, 12, 13]]
    assert material["candidate_eos_terminated"] == [True, False]
    assert material["prompt_token_ids"] == [20, 21]
    assert material["rollout_width"] == 5


def test_grpo_v29_token_material_accepts_eos_first_terminal_and_full_controls():
    completions = [
        "",
        "reasoning</think> int arrays(void) { return 1; }",
        "truncated reasoning",
    ]
    rows = [
        {"code": "", "testbench": ""},
        {"code": "int arrays(void) { return 1; }", "testbench": ""},
        {"code": "", "testbench": ""},
    ]

    material = grpo.normalize_grpo_candidate_token_material(
        candidate_token_ids=[[2], [10, 2], [11, 12, 13]],
        candidate_eos_terminated=[True, True, False],
        candidate_completions=completions,
        candidate_rows=rows,
        candidate_reasoning_closed=[False, True, False],
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        label="fixture",
    )

    assert material["candidate_token_count"] == 6
    assert material["candidate_eos_terminated_count"] == 2


def test_grpo_v30_pad_preserving_tokens_remain_distinct_rollout_material():
    update = _valid_grpo_v30_raw_update()
    original_digest = update["candidate_token_sha256"][0]
    update["candidate_token_ids"][0] = [0, 10, 2]
    update["candidate_token_sha256"][0] = hashlib.sha256(json.dumps(
        update["candidate_token_ids"][0],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    update["candidate_token_batch_sha256"] = hashlib.sha256(json.dumps(
        update["candidate_token_sha256"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()
    _attach_grpo_rollout_material(update)

    normalized = _normalize_grpo_updates(
        [update],
        reasoning_format="think-v1",
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        seq_len=128,
    )

    assert normalized[0]["candidate_token_ids"][0] == [0, 10, 2]
    assert normalized[0]["candidate_token_sha256"][0] != original_digest


@pytest.mark.parametrize(("mutation", "match"), [
    ("token_rows_container", "candidate_token_ids must be a list"),
    ("token_row_container", "candidate token row 0 must be a list"),
    ("token_row_count", "token row count"),
    ("short_no_eos", "without EOS must contain exactly"),
    ("too_long", "must contain 1 to 3 IDs"),
    ("bool_id", "non-boolean integer"),
    ("negative_id", "outside tokenizer vocabulary"),
    ("large_id", "outside tokenizer vocabulary"),
    ("interior_eos", "EOS must occur at most once and only last"),
    ("repeated_eos", "EOS must occur at most once and only last"),
    ("termination_type", "EOS termination 0 must be bool"),
    ("termination_mismatch", "EOS termination replay mismatch"),
    ("decode_divergence", "decode does not match candidate completion"),
    ("row_order", "decode does not match candidate completion"),
    ("pad_content_without_digest", "token digest replay mismatch"),
    ("token_digest", "token digest replay mismatch"),
    ("token_batch_digest", "token batch replay mismatch"),
])
def test_grpo_v30_update_normalization_rejects_hostile_token_material(
    mutation,
    match,
):
    update = _valid_grpo_v30_raw_update()
    if mutation == "token_rows_container":
        update["candidate_token_ids"] = tuple(update["candidate_token_ids"])
    elif mutation == "token_row_container":
        update["candidate_token_ids"][0] = (10, 2)
    elif mutation == "token_row_count":
        update["candidate_token_ids"].pop()
    elif mutation == "short_no_eos":
        update["candidate_token_ids"][1] = [11, 12]
    elif mutation == "too_long":
        update["candidate_token_ids"][1] = [11, 12, 13, 14]
    elif mutation == "bool_id":
        update["candidate_token_ids"][0][0] = True
    elif mutation == "negative_id":
        update["candidate_token_ids"][0][0] = -1
    elif mutation == "large_id":
        update["candidate_token_ids"][0][0] = 32
    elif mutation == "interior_eos":
        update["candidate_token_ids"][0] = [2, 10]
    elif mutation == "repeated_eos":
        update["candidate_token_ids"][0] = [10, 2, 2]
    elif mutation == "termination_type":
        update["candidate_eos_terminated"][0] = 1
    elif mutation == "termination_mismatch":
        update["candidate_eos_terminated"][0] = False
    elif mutation == "decode_divergence":
        update["candidate_token_ids"][0] = [14, 2]
    elif mutation == "row_order":
        update["candidate_token_ids"].reverse()
        update["candidate_eos_terminated"].reverse()
    elif mutation == "pad_content_without_digest":
        update["candidate_token_ids"][0] = [0, 10, 2]
    elif mutation == "token_digest":
        update["candidate_token_sha256"][0] = "a" * 64
    elif mutation == "token_batch_digest":
        update["candidate_token_batch_sha256"] = "b" * 64
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match=match):
        _normalize_grpo_updates(
            [update],
            reasoning_format="think-v1",
            tokenizer=_FixtureGrpoTokenReplayTokenizer(),
            max_new_tokens=3,
            seq_len=128,
        )


@pytest.mark.parametrize("field", [
    "candidate_completion_sha256",
    "candidate_completion_batch_sha256",
    "candidate_completion_content",
    "candidate_completion_order",
    "candidate_content",
    "candidate_testbench",
    "candidate_reasoning_closed",
])
def test_grpo_v28_stage_observation_rejects_unreplayed_completion_projection(
    field,
):
    update = _valid_grpo_v28_raw_update()
    if field == "candidate_completion_sha256":
        update[field][0] = "a" * 64
    elif field == "candidate_completion_batch_sha256":
        update[field] = "b" * 64
    elif field == "candidate_completion_content":
        update["candidate_completions"][0] = (
            "reasoning</think> int arrays(void) { return 99; }")
        _attach_grpo_completion_material(update)
        update["candidate_completions"][0] = (
            "reasoning</think> int arrays(void) { return 99; }")
        update["candidate_completion_sha256"][0] = hashlib.sha256(
            update["candidate_completions"][0].encode("utf-8")).hexdigest()
        update["candidate_completion_batch_sha256"] = hashlib.sha256(
            json.dumps(
                update["candidate_completion_sha256"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
    elif field == "candidate_completion_order":
        update["candidate_completions"].reverse()
        update["candidate_completion_sha256"].reverse()
        update["candidate_reasoning_closed"].reverse()
        update["candidate_completion_batch_sha256"] = hashlib.sha256(
            json.dumps(
                update["candidate_completion_sha256"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
    elif field == "candidate_content":
        update["candidate_rows"][0]["code"] = (
            "int arrays(void) { return 99; }")
        material = grpo.normalize_grpo_candidate_material(
            candidate_rows=update["candidate_rows"], label="fixture")
        for key in (
            "candidate_rows", "candidate_count", "candidate_sha256",
            "candidate_batch_sha256",
        ):
            update[key] = material[key]
    elif field == "candidate_testbench":
        update["candidate_rows"][0]["testbench"] = (
            "int main(void) { return 0; }")
        material = grpo.normalize_grpo_candidate_material(
            candidate_rows=update["candidate_rows"], label="fixture")
        for key in (
            "candidate_rows", "candidate_count", "candidate_sha256",
            "candidate_batch_sha256",
        ):
            update[key] = material[key]
    else:
        update["candidate_reasoning_closed"][0] = False

    with pytest.raises(ValueError, match="completion|reasoning closure"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


def test_grpo_v28_completion_material_utf8_byte_bound_is_exact():
    completions = ["x" * 131_072, ""]
    rows = [
        {"code": "", "testbench": ""},
        {"code": "", "testbench": ""},
    ]

    material = grpo.normalize_grpo_candidate_completion_material(
        candidate_completions=completions,
        candidate_rows=rows,
        candidate_reasoning_closed=[False, False],
        label="fixture",
    )

    assert material["candidate_completion_utf8_bytes"] == 131_072
    completions[0] += "x"
    with pytest.raises(ValueError, match="131072 UTF-8 bytes"):
        grpo.normalize_grpo_candidate_completion_material(
            candidate_completions=completions,
            candidate_rows=rows,
            candidate_reasoning_closed=[False, False],
            label="fixture",
        )


@pytest.mark.parametrize("row_count", [0, 1, 65])
def test_grpo_v28_completion_material_rejects_unbounded_cardinality(row_count):
    completions = ["" for _index in range(row_count)]
    rows = [{"code": "", "testbench": ""} for _index in range(row_count)]

    with pytest.raises(ValueError, match="candidate_completions must contain 2 to 64"):
        grpo.normalize_grpo_candidate_completion_material(
            candidate_completions=completions,
            candidate_rows=rows,
            candidate_reasoning_closed=[False for _index in range(row_count)],
            label="fixture",
        )


def test_grpo_v28_completion_material_rejects_invalid_utf8_text():
    with pytest.raises(ValueError, match="valid UTF-8"):
        grpo.normalize_grpo_candidate_completion_material(
            candidate_completions=["\ud800", ""],
            candidate_rows=[
                {"code": "", "testbench": ""},
                {"code": "", "testbench": ""},
            ],
            candidate_reasoning_closed=[False, False],
            label="fixture",
        )


@pytest.mark.parametrize("field", [
    "candidate_count",
    "candidate_sha256",
    "candidate_batch_sha256",
    "candidate_content",
    "candidate_order",
])
def test_grpo_v27_stage_observation_rejects_unreplayed_candidate_projection(
    field,
):
    update = _valid_grpo_raw_update()
    _attach_grpo_candidate_material(update)
    if field == "candidate_count":
        update[field] = 3
    elif field == "candidate_sha256":
        update[field][0] = "a" * 64
        update["candidate_batch_sha256"] = hashlib.sha256(json.dumps(
            update[field],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")).hexdigest()
    elif field == "candidate_batch_sha256":
        update[field] = "b" * 64
    elif field == "candidate_content":
        update["candidate_rows"][0]["code"] += "/* forged */"
    else:
        update["candidate_rows"].reverse()

    with pytest.raises(ValueError, match="candidate.*replay"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


def test_grpo_v27_candidate_material_utf8_byte_bound_is_exact():
    rows = [
        {"code": "x" * 65_536, "testbench": ""},
        {"code": "", "testbench": ""},
    ]

    material = grpo.normalize_grpo_candidate_material(
        candidate_rows=rows,
        label="fixture",
    )

    assert material["candidate_code_utf8_bytes"] == 65_536
    rows[0]["code"] += "x"
    with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
        grpo.normalize_grpo_candidate_material(
            candidate_rows=rows,
            label="fixture",
        )


@pytest.mark.parametrize("row_count", [2, 64])
def test_grpo_v27_candidate_material_accepts_bounded_cardinality(row_count):
    rows = [
        {"code": f"int f_{index}(void);", "testbench": ""}
        for index in range(row_count)
    ]

    material = grpo.normalize_grpo_candidate_material(
        candidate_rows=rows,
        label="fixture",
    )

    assert material["candidate_rows"] == rows
    assert material["candidate_count"] == row_count
    assert len(material["candidate_sha256"]) == row_count


@pytest.mark.parametrize("row_count", [0, 1, 65])
def test_grpo_v27_candidate_material_rejects_unbounded_cardinality(row_count):
    rows = [
        {"code": f"int f_{index}(void);", "testbench": ""}
        for index in range(row_count)
    ]

    with pytest.raises(ValueError, match="candidate_rows must contain 2 to 64"):
        grpo.normalize_grpo_candidate_material(
            candidate_rows=rows,
            label="fixture",
        )


@pytest.mark.parametrize("mutation", [
    "missing_key",
    "extra_key",
    "non_mapping",
    "non_string_code",
    "non_string_testbench",
    "oversized_code",
    "oversized_testbench",
    "non_utf8_code",
    "non_utf8_testbench",
])
def test_grpo_v27_candidate_material_rejects_hostile_rows(mutation):
    rows = [
        {"code": "int f(void);", "testbench": ""},
        {"code": "", "testbench": ""},
    ]
    if mutation == "missing_key":
        rows[0].pop("testbench")
    elif mutation == "extra_key":
        rows[0]["reasoning"] = "hidden"
    elif mutation == "non_mapping":
        rows[0] = "not-a-row"
    elif mutation == "non_string_code":
        rows[0]["code"] = 7
    elif mutation == "non_string_testbench":
        rows[0]["testbench"] = None
    elif mutation == "oversized_code":
        rows[0]["code"] = "x" * 65_537
    elif mutation == "oversized_testbench":
        rows[0]["testbench"] = "x" * 65_537
    elif mutation == "non_utf8_code":
        rows[0]["code"] = "\ud800"
    elif mutation == "non_utf8_testbench":
        rows[0]["testbench"] = "\ud800"
    else:  # pragma: no cover - parametrization owns the vocabulary.
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match="candidate row|UTF-8 bytes"):
        grpo.normalize_grpo_candidate_material(
            candidate_rows=rows,
            label="fixture",
        )


def test_grpo_stage_observation_accepts_replayable_teacher_test_material():
    update = _valid_grpo_raw_update()
    rows, teacher_digest, grading_digest = (
        _fixture_grpo_teacher_test_material())
    update.update({
        "teacher_oracle_tests": rows,
        "teacher_oracle_sha256": teacher_digest,
        "grading_tests_sha256": grading_digest,
        "oracle_test_count": 1,
    })

    normalized = _normalize_grpo_updates(
        [update], reasoning_format="think-v1")

    assert normalized[0]["teacher_oracle_tests"] == rows
    assert normalized[0]["teacher_oracle_sha256"] == teacher_digest
    assert normalized[0]["grading_tests_sha256"] == grading_digest
    assert normalized[0]["oracle_test_count"] == 1


def test_prepare_grpo_observation_rejects_repeated_topic_oracle_drift():
    topic = "arrays"
    raw_updates = [_valid_grpo_v30_raw_update() for _ in range(2)]
    raw_updates[1]["epoch"] = 1
    raw_updates[1]["teacher_oracle_tests"][0][
        "testbench"] += "/* second cached oracle */"
    changed_material = grpo.normalize_grpo_teacher_oracle_material(
        teacher_signature=raw_updates[1]["teacher_signature"],
        teacher_oracle_tests=raw_updates[1]["teacher_oracle_tests"],
        label="second repeated-topic update",
    )
    for field in (
        "teacher_oracle_tests",
        "teacher_oracle_sha256",
        "grading_tests_sha256",
        "oracle_test_count",
    ):
        raw_updates[1][field] = changed_material[field]
    updates = _normalize_grpo_updates(
        raw_updates,
        reasoning_format="think-v1",
        tokenizer=_FixtureGrpoTokenReplayTokenizer(),
        max_new_tokens=3,
        seq_len=128,
    )
    assert len(updates) == 2
    assert updates[0]["teacher_oracle_sha256"] != (
        updates[1]["teacher_oracle_sha256"])
    slots = [
        {
            "index": epoch,
            "epoch": epoch,
            "position": 0,
            "topic": topic,
            "outcome": "updated",
            "update_index": epoch,
        }
        for epoch in range(2)
    ]

    with pytest.raises(
        ValueError,
        match="GRPO cached topic teacher oracle changed across schedule slots",
    ):
        grpo._prepare_grpo_stage_observation(
            updates=updates,
            schedule_slots=slots,
            prompt_pool=grpo._prompt_pool_observation([topic]),
            teacher={},
            seed=17,
            epochs=2,
            topics_per_epoch=1,
            group_size=2,
            max_new_tokens=3,
            seq_len=128,
            lr=2e-5,
            strict_only=True,
            reasoning_format="think-v1",
            device=torch.device("cpu"),
            parent_checkpoint_sha256="a" * 64,
            parent_sidecar_sha256="b" * 64,
            tokenizer_sha256="c" * 64,
        )


@pytest.mark.parametrize("row_count", [1, 2])
def test_grpo_stage_observation_accepts_bounded_teacher_test_row_counts(
    row_count,
):
    update = _valid_grpo_raw_update()
    rows, _teacher_digest, _grading_digest = (
        _fixture_grpo_teacher_test_material())
    material = grpo.normalize_grpo_teacher_oracle_material(
        teacher_signature=update["teacher_signature"],
        teacher_oracle_tests=rows[:row_count],
        label="fixture",
    )
    update.update({
        key: material[key]
        for key in (
            "teacher_oracle_tests",
            "teacher_oracle_sha256",
            "grading_tests_sha256",
            "oracle_test_count",
        )
    })

    normalized = _normalize_grpo_updates(
        [update], reasoning_format="think-v1")

    assert len(normalized[0]["teacher_oracle_tests"]) == row_count


@pytest.mark.parametrize("mutation", [
    "content",
    "order",
    "missing_key",
    "extra_key",
    "non_mapping",
    "non_bool_label",
    "empty_testbench",
    "whitespace_testbench",
    "oversized_testbench",
    "invalid_unicode",
    "zero_rows",
    "three_rows",
    "all_false",
])
def test_grpo_stage_observation_rejects_hostile_teacher_test_material(
    mutation,
):
    update = _valid_grpo_raw_update()
    rows: list = [dict(row) for row in update["teacher_oracle_tests"]]
    if mutation == "content":
        rows[0]["testbench"] += "/* forged */"
    elif mutation == "order":
        rows.reverse()
    elif mutation == "missing_key":
        rows[0].pop("discriminating")
    elif mutation == "extra_key":
        rows[0]["extra"] = True
    elif mutation == "non_mapping":
        rows[0] = "not-a-row"
    elif mutation == "non_bool_label":
        rows[0]["discriminating"] = 1
    elif mutation == "empty_testbench":
        rows[0]["testbench"] = ""
    elif mutation == "whitespace_testbench":
        rows[0]["testbench"] = " \n\t"
    elif mutation == "oversized_testbench":
        rows[0]["testbench"] = "x" * 65_537
    elif mutation == "invalid_unicode":
        rows[0]["testbench"] = "\ud800"
    elif mutation == "zero_rows":
        rows = []
    elif mutation == "three_rows":
        rows.append(dict(rows[0]))
    elif mutation == "all_false":
        for row in rows:
            row["discriminating"] = False
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)
    update["teacher_oracle_tests"] = rows

    with pytest.raises(
        ValueError,
        match="teacher-oracle|grading-test|discriminating|testbench|UTF-8",
    ):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


def test_grpo_teacher_testbench_utf8_byte_bound_is_exact():
    one_row = [{"testbench": "x" * 65_536, "discriminating": True}]

    material = grpo.normalize_grpo_teacher_oracle_material(
        teacher_signature="int arrays(void);",
        teacher_oracle_tests=one_row,
        label="fixture",
    )

    assert material["teacher_test_utf8_bytes"] == 65_536
    one_row[0]["testbench"] += "x"
    with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
        grpo.normalize_grpo_teacher_oracle_material(
            teacher_signature="int arrays(void);",
            teacher_oracle_tests=one_row,
            label="fixture",
        )


@pytest.mark.parametrize(("field", "forged"), [
    ("teacher_oracle_sha256", "a" * 64),
    ("grading_tests_sha256", "b" * 64),
    ("oracle_test_count", 999),
])
def test_grpo_stage_observation_rejects_unreplayed_teacher_test_projection(
    field, forged,
):
    update = _valid_grpo_raw_update()
    update[field] = forged

    with pytest.raises(ValueError, match="teacher-oracle|grading-test"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


@pytest.mark.parametrize("mutation", [
    "blend_weight",
    "reward_above_envelope",
    "reward_noncanonical_density",
    "metric_missing",
    "metric_extra",
    "metric_non_text",
    "clip_fraction",
    "approx_kl",
    "advantage_std",
    "reward_mean",
])
def test_grpo_stage_observation_rejects_impossible_update_semantics(
    mutation,
):
    update = _valid_grpo_raw_update()
    if mutation == "blend_weight":
        update["blend_weight"] = -7.0
    elif mutation == "reward_above_envelope":
        update["rewards"] = [99.0, 2.0]
    elif mutation == "reward_noncanonical_density":
        update["rewards"] = [-0.25, 2.0]
    elif mutation == "metric_missing":
        update.pop("approx_kl")
    elif mutation == "metric_extra":
        update["forged_metric"] = 0.0
    elif mutation == "metric_non_text":
        update[7] = 0.0
    elif mutation == "clip_fraction":
        update["clip_fraction"] = 0.5
    elif mutation == "approx_kl":
        update["approx_kl"] = -0.25
    elif mutation == "advantage_std":
        update["advantage_std"] = -1.0
    elif mutation == "reward_mean":
        update["reward_mean"] = 99.0
    else:  # pragma: no cover - parametrization owns the mutation vocabulary.
        raise AssertionError(mutation)

    with pytest.raises(ValueError, match="GRPO update 0"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


@pytest.mark.parametrize(("metric", "forged"), [
    ("advantage_mean", 7.0),
    ("advantage_std", 7.0),
    ("reward_mean", -0.75),
])
def test_grpo_stage_observation_rejects_reward_metric_replay_mismatch(
    metric, forged,
):
    update = _valid_grpo_raw_update()
    update[metric] = forged

    with pytest.raises(ValueError, match="reward metric replay"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


@pytest.mark.parametrize("rewards", [
    [1.0, 2.0],
    *[
        [-1.0 + math.exp(-error_count / 5.0), 3.0]
        for error_count in (1, 2, 5, 50, 180, 181, 4096)
    ],
    [-1.0, 1.0],
])
def test_grpo_stage_observation_accepts_canonical_update_semantics(rewards):
    update = _valid_grpo_raw_update()
    update["rewards"] = rewards
    update.update(grpo.canonical_grpo_teacher_correctness_metrics(rewards))

    normalized = _normalize_grpo_updates(
        [update],
        reasoning_format="think-v1",
        reward_replayer=_FixtureGrpoRewardReplayer(rewards),
    )

    assert normalized[0]["rewards"] == rewards
    assert normalized[0]["metrics"] == (
        grpo.canonical_grpo_teacher_correctness_metrics(rewards))


def test_grpo_stage_observation_rejects_incomplete_update():
    update = _valid_grpo_raw_update()
    update.pop("candidate_batch_sha256")
    with pytest.raises(ValueError, match="candidate_batch_sha256"):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


def test_grpo_stage_observation_rejects_prompt_projection_mismatch():
    update = _valid_grpo_raw_update()
    update["prompt"] = "forged prompt\n<think>\n"
    update["prompt_sha256"] = hashlib.sha256(
        update["prompt"].encode("utf-8")).hexdigest()
    with pytest.raises(
        ValueError,
        match="GRPO update 0 prompt does not match canonical projection",
    ):
        _normalize_grpo_updates(
            [update], reasoning_format="think-v1")


def test_train_evolved_rejects_shape_compatible_head_conflict(tmp_path):
    base = tmp_path / "combined.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    c_evolved = tmp_path / "c-evolved.json"
    english_evolved = tmp_path / "english-evolved.json"
    out = tmp_path / "evolved.pt"
    torch.save({}, base)
    tokenizer_path.write_text("tokenizer")
    c_evolved.write_text("[]")
    english_evolved.write_text("[]")
    save_metadata_sidecar(base, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 768,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "stage": "english_continuation",
        "base_checkpoint": str((tmp_path / "grpo.pt").resolve()),
        "base_checkpoint_sha256": "a" * 64,
        "base_checkpoint_training_state_sha256": "b" * 64,
        "vocab_size": 512,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    })

    with mock.patch.object(sys, "argv", [
        "train_evolved_weights.py",
        "--base-weights", str(base),
        "--tokenizer", str(tokenizer_path),
        "--c-evolved", str(c_evolved),
        "--eng-evolved", str(english_evolved),
        "--out", str(out),
        "--num-heads", "8",
    ]):
        with pytest.raises(SystemExit, match="num-heads.*disagrees"):
            tew.main()


def test_train_evolved_propagates_bound_architecture_sidecar(
        tmp_path, monkeypatch):
    base = tmp_path / "combined.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    c_evolved = tmp_path / "c-evolved.json"
    english_evolved = tmp_path / "english-evolved.json"
    out = tmp_path / "evolved.pt"
    torch.save({}, base)
    tokenizer_path.write_text("tokenizer")
    c_evolved.write_text("[]")
    english_evolved.write_text("[]")
    save_metadata_sidecar(base, {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 2,
        "n_kv_heads": 4,
        "seq_len": 768,
        "rope_theta": 10000.0,
        "d_ff": 128,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
        "stage": "english_continuation",
        "base_checkpoint": str((tmp_path / "grpo.pt").resolve()),
        "base_checkpoint_sha256": "a" * 64,
        "base_checkpoint_training_state_sha256": "b" * 64,
        "vocab_size": 512,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    })
    monkeypatch.chdir(tmp_path)

    tokenizer = mock.MagicMock(vocab_size=512)
    trainer = _trainer([{"loss": 0.1}])
    trainer.device = torch.device("cpu")

    def _convert(label):
        def _write(_source, output, **_kwargs):
                Path(output).write_text(json.dumps({
                    "instruction": label,
                    "response": "<thought>proof</thought>expected",
                }) + "\n", encoding="utf-8")
        return _write

    def _empty_preferences(_source, output, **_kwargs):
        Path(output).write_text("", encoding="utf-8")
        return False

    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=tokenizer), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tew, "_load_c_converter", return_value=_convert("c")), \
         mock.patch.object(tew, "_load_english_converter",
                           return_value=_convert("english")), \
         mock.patch.object(tew, "materialize_strict_c_valid_over_invalid_pairs",
                           side_effect=_empty_preferences), \
         mock.patch.object(tew, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tew,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_write_stub_checkpoint_pair_with_sha256,
         ), \
         mock.patch.object(sys, "argv", [
             "train_evolved_weights.py",
             "--base-weights", str(base),
             "--tokenizer", str(tokenizer_path),
             "--c-evolved", str(c_evolved),
             "--eng-evolved", str(english_evolved),
             "--out", str(out),
             "--skip-default-preference-refinement",
         ]):
        tew.main()

    payload = torch.load(
        training_state_path(out), map_location="cpu", weights_only=True)
    assert len(payload["checkpoint_sha256"]) == 64
    assert payload["run_config"]["stage"] == "evolved_continuation"
    assert payload["run_config"]["num_heads"] == 4
    assert payload["run_config"]["seq_len"] == 768
    assert payload["run_config"]["tokenizer_sha256"] == sha256_file(
        tokenizer_path)
    assert payload["run_config"]["base_checkpoint"] == str(base)
    assert payload["run_config"]["base_checkpoint_sha256"] == sha256_file(base)
    assert payload["run_config"][
        "base_checkpoint_training_state_sha256"
    ] == sha256_file(training_state_path(base))
    assert payload["run_config"]["jsonl_rows"] == 2
    assert [item["rows"] for item in payload["run_config"]["component_jsonl"]] == [1, 1]
    assert payload["run_config"]["preference_pair_count"] == 0


@pytest.mark.parametrize(
    (
        "module",
        "entrypoint",
        "expected_calls",
        "expected_stage",
        "expected_reasoning_format",
        "expected_tokenizer_sha256",
        "expected_architecture",
        "expected_vocab_size",
        "expected_parent_lineage",
        "expected_milestone1_observation",
        "expected_continuation_observation",
        "expected_run_config",
    ),
    [
        (
            tsw, "run", 1, "milestone1", "reasoning_format",
            "tokenizer_snapshot.sha256",
            "run_config",
            "tokenizer.vocab_size",
            None,
            "prepared_observation",
            None,
            "expected_run_config",
        ),
        (
            ts, "run", 2, "milestone1", "active_reasoning_format",
            "active_tokenizer_sha256",
            "run_config",
            "tokenizer.vocab_size",
            None,
            "prepared_observation",
            None,
            "expected_run_config",
        ),
        (
            grpo, "main", 1, "grpo", "reasoning_format",
            "tokenizer_sha256",
            "architecture",
            "tokenizer.vocab_size",
            "expected_parent_lineage",
            None,
            "prepared_observation",
            "expected_run_config",
        ),
        (
            tem, "main", 1, "english_continuation", "reasoning_format",
            "tokenizer_sha256",
            "architecture",
            "tokenizer.vocab_size",
            "expected_parent_lineage",
            None,
            "prepared_observation",
            "expected_run_config",
        ),
        (
            tew, "main", 1, "evolved_continuation", "reasoning_format",
            "tokenizer_sha256",
            "architecture",
            "tokenizer.vocab_size",
            "expected_parent_lineage",
            None,
            "prepared_observation",
            "expected_run_config",
        ),
    ],
)
def test_canonical_checkpoint_producers_stage_complete_pairs_before_exposure(
        module, entrypoint, expected_calls, expected_stage,
        expected_reasoning_format, expected_tokenizer_sha256,
        expected_architecture, expected_vocab_size, expected_parent_lineage,
        expected_milestone1_observation, expected_continuation_observation,
        expected_run_config):
    source = inspect.getsource(getattr(module, entrypoint))

    assert source.count("_atomic_torch_save_pair_with_sha256(") == expected_calls
    assert source.count(
        f'expected_stage="{expected_stage}"'
    ) == expected_calls
    assert source.count(
        f"expected_reasoning_format={expected_reasoning_format}"
    ) == expected_calls
    assert source.count(
        f"expected_tokenizer_sha256={expected_tokenizer_sha256}"
    ) == expected_calls
    assert source.count(
        f"expected_architecture={expected_architecture}"
    ) == expected_calls
    assert source.count(
        f"expected_vocab_size={expected_vocab_size}"
    ) == expected_calls
    expected_parent_calls = 0 if expected_parent_lineage is None else expected_calls
    assert source.count("expected_parent_lineage=expected_parent_lineage") == (
        expected_parent_calls
    )
    expected_milestone_calls = (
        0 if expected_milestone1_observation is None else expected_calls)
    assert source.count(
        "expected_milestone1_observation=prepared_observation"
    ) == expected_milestone_calls
    expected_observation_calls = (
        0 if expected_continuation_observation is None else expected_calls)
    assert source.count(
        "expected_continuation_observation=prepared_observation"
    ) == expected_observation_calls
    assert source.count(
        f"expected_run_config={expected_run_config}"
    ) == expected_calls
    assert "_atomic_torch_save_with_sha256(" not in source


@pytest.mark.parametrize(
    ("module", "entrypoint", "expected_calls", "expected_schema"),
    [
        (tsw, "run", 1, "METADATA_ONLY_SIDECAR_SCHEMA"),
        (ts, "run", 2, "SCALED_TRAINING_STATE_SCHEMA"),
        (grpo, "main", 1, "METADATA_ONLY_SIDECAR_SCHEMA"),
        (tem, "main", 1, "METADATA_ONLY_SIDECAR_SCHEMA"),
        (tew, "main", 1, "METADATA_ONLY_SIDECAR_SCHEMA"),
    ],
)
def test_canonical_checkpoint_producers_pass_expected_sidecar_payload_schema(
        module, entrypoint, expected_calls, expected_schema):
    source = inspect.getsource(getattr(module, entrypoint))

    assert source.count(
        f"expected_sidecar_schema={expected_schema}"
    ) == expected_calls


def test_scaled_checkpoint_producer_passes_expected_progress_counters():
    source = inspect.getsource(ts.run)

    assert source.count("ScaledCheckpointCounters(") == 2
    assert source.count(
        "expected_scaled_counters=expected_scaled_counters"
    ) == 2


def test_scaled_checkpoint_producer_passes_expected_data_order_state():
    source = inspect.getsource(ts.run)

    assert source.count("ScaledCheckpointDataOrder(") == 2
    assert source.count(
        "expected_scaled_data_order=expected_scaled_data_order"
    ) == 2


def test_scaled_checkpoint_producer_passes_expected_early_stop_state():
    source = inspect.getsource(ts.run)

    assert source.count("ScaledCheckpointEarlyStop(") == 2
    assert source.count("ScaledHardBucketEarlyStopState(") == 1
    assert source.count(
        "expected_scaled_early_stop=expected_scaled_early_stop"
    ) == 2
    assert source.count("_hard_bucket_early_stop_state(early_stopper)") == 1


def test_scaled_checkpoint_producer_passes_expected_torch_rng_state():
    source = inspect.getsource(ts.run)

    assert source.count("ScaledCheckpointTorchRngState(") == 2
    assert source.count(
        "state_bytes=bytes(torch.get_rng_state().tolist())"
    ) == 2
    assert source.count(
        "expected_scaled_torch_rng_state=("
    ) == 2
    assert source.count("expected_scaled_torch_rng_state),") == 2


@pytest.mark.parametrize(
    ("module", "entrypoint", "expected_calls"),
    [
        (tsw, "run", 1),
        (ts, "run", 2),
        (grpo, "main", 1),
        (tem, "main", 1),
        (tew, "main", 1),
    ],
)
def test_canonical_checkpoint_producers_finish_with_exact_pair_guard(
        module, entrypoint, expected_calls):
    source = inspect.getsource(getattr(module, entrypoint))

    assert source.count(
        "_checkpoint_pair_finalization_rollback("
    ) == expected_calls
    assert source.count(
        "_assert_final_published_checkpoint_pair_matches("
    ) == expected_calls
    assert "_assert_published_checkpoint_pair_matches_or_invalidate(" not in source
    assert source.count("sidecar_sha256=sidecar_sha256") == expected_calls
    assert "_assert_published_checkpoint_sha256(" not in source


_NONCANONICAL_CHECKPOINT_PAIR_NAMESPACES = (
    ("model", "explicit nonempty file suffix"),
    ("model.", "explicit nonempty file suffix"),
    ("model.train_state.pt", "reserved training-state namespace"),
    (".model.pt.writer.lock", "reserved writer-lock namespace"),
)


@pytest.mark.parametrize(
    "basename",
    ("model.pt", "model.pth", "model.tar.pt", ".model.pt"),
)
def test_canonical_checkpoint_pair_namespace_accepts_explicit_suffix(
        tmp_path, basename):
    checkpoint = tmp_path / basename

    assert require_canonical_checkpoint_pair_namespace(
        checkpoint) == str(checkpoint)


@pytest.mark.parametrize(
    ("basename", "message"),
    (
        ("MODEL.TRAIN_STATE.PT", "reserved training-state namespace"),
        (".MODEL.PT.WRITER.LOCK", "reserved writer-lock namespace"),
    ),
)
def test_canonical_checkpoint_pair_namespace_reservations_are_case_insensitive(
        tmp_path, basename, message):
    with pytest.raises(CheckpointMetadataError, match=message):
        require_canonical_checkpoint_pair_namespace(tmp_path / basename)


@pytest.mark.parametrize("checkpoint", ("", ".", "..", "/tmp/checkpoints/"))
def test_canonical_checkpoint_pair_namespace_requires_real_basename(checkpoint):
    with pytest.raises(CheckpointMetadataError, match="must name a file"):
        require_canonical_checkpoint_pair_namespace(checkpoint)


def test_canonical_checkpoint_pair_namespace_requires_text_path():
    with pytest.raises(TypeError, match="must resolve to text"):
        require_canonical_checkpoint_pair_namespace(b"model.pt")


@pytest.mark.parametrize(
    ("basename", "message"),
    _NONCANONICAL_CHECKPOINT_PAIR_NAMESPACES,
)
def test_finalization_rejects_noncanonical_checkpoint_pair_namespace_before_capture(
        tmp_path, basename, message):
    checkpoint = tmp_path / basename

    with mock.patch.object(ts.os, "makedirs") as makedirs, \
         mock.patch.object(
             ts, "_link_live_path_for_pair_rollback") as capture:
        with pytest.raises(CheckpointMetadataError, match=message):
            with ts._checkpoint_pair_finalization_rollback(checkpoint):
                pass

    makedirs.assert_not_called()
    capture.assert_not_called()


@pytest.mark.parametrize(
    ("basename", "message"),
    _NONCANONICAL_CHECKPOINT_PAIR_NAMESPACES,
)
def test_writer_lock_path_rejects_noncanonical_checkpoint_pair_namespace_before_io(
        tmp_path, basename, message):
    checkpoint = tmp_path / basename

    with mock.patch.object(ts.os, "makedirs") as makedirs:
        with pytest.raises(CheckpointMetadataError, match=message):
            ts._checkpoint_pair_writer_lock_path(checkpoint)

    makedirs.assert_not_called()


@pytest.mark.parametrize(
    ("basename", "message"),
    _NONCANONICAL_CHECKPOINT_PAIR_NAMESPACES,
)
def test_pair_publisher_rejects_noncanonical_checkpoint_pair_namespace_before_serialization(
        tmp_path, basename, message):
    checkpoint = tmp_path / basename

    with mock.patch.object(ts.os, "makedirs") as makedirs, \
         mock.patch.object(
             ts.torch,
             "save",
             side_effect=AssertionError("checkpoint serialization started"),
         ) as torch_save:
        with pytest.raises(CheckpointMetadataError, match=message):
            ts._atomic_torch_save_pair_with_sha256(
                {"weight": torch.tensor([1.0])},
                checkpoint,
                sidecar_writer=mock.Mock(),
            )

    makedirs.assert_not_called()
    torch_save.assert_not_called()


@pytest.mark.parametrize(
    ("module", "entrypoint"),
    [
        (tsw, "run"),
        (ts, "run"),
        (grpo, "main"),
        (tem, "main"),
        (tew, "main"),
    ],
)
def test_canonical_checkpoint_producers_validate_namespace_before_overwrite_guard(
        module, entrypoint):
    source = inspect.getsource(getattr(module, entrypoint))

    namespace_guard = source.index(
        "require_canonical_checkpoint_pair_namespace(")
    overwrite_guard = source.index("_refuse_checkpoint_overwrite(")

    assert namespace_guard < overwrite_guard
    assert source.count(
        "require_canonical_checkpoint_pair_namespace(") == 1


def test_legacy_extensionless_checkpoint_bundle_remains_readable(tmp_path):
    checkpoint = tmp_path / "legacy_model"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint)
    save_metadata_sidecar(
        checkpoint,
        {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 1,
            "n_kv_heads": 4,
            "seq_len": 32,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "jsonl": "/verified/legacy.jsonl",
        },
        checkpoint_sha256=checkpoint_sha256,
    )

    with snapshot_checkpoint_bundle(checkpoint) as snapshot:
        assert snapshot.checkpoint_sha256 == checkpoint_sha256
        assert snapshot.sidecar_payload is not None
        assert snapshot.sidecar_payload[
            "checkpoint_sha256"] == checkpoint_sha256


@pytest.mark.parametrize("module", [tem, tew, grpo])
def test_later_training_stages_bind_sidecars_to_prepublish_digest(module):
    source = inspect.getsource(module.main)

    sidecar = source.index("save_metadata_sidecar(")
    publish = source.index("_atomic_torch_save_pair_with_sha256(", sidecar)
    final_check = source.index(
        "_assert_final_published_checkpoint_pair_matches(", publish)

    assert sidecar < publish < final_check
    assert "checkpoint_sha256=checkpoint_sha256" in source[sidecar:publish]
    assert "sidecar_writer=" in source[publish:final_check]
    assert "sidecar_sha256=sidecar_sha256" in source[final_check:]
    assert "torch.save(" not in source[sidecar:publish]


def test_bound_sidecar_cannot_certify_replacement_after_publication(tmp_path):
    checkpoint = tmp_path / "model.pt"
    replacement = tmp_path / "replacement.pt"
    _, published_digest = ts._atomic_torch_save_with_sha256(
        {"weight": torch.tensor([1.0])}, checkpoint)
    torch.save({"weight": torch.tensor([2.0])}, replacement)

    # Simulate another publisher winning after the original bytes are exposed
    # but before their metadata sidecar is committed.
    os.replace(replacement, checkpoint)
    save_metadata_sidecar(
        checkpoint,
        {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 2,
            "n_kv_heads": 4,
            "seq_len": 32,
            "rope_theta": 10000.0,
            "d_ff": 128,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
        },
        checkpoint_sha256=published_digest,
    )

    with pytest.raises(
            CheckpointMetadataError,
            match="published checkpoint changed before metadata commit"):
        ts._assert_published_checkpoint_sha256(
            checkpoint, published_digest)
    with pytest.raises(
            CheckpointMetadataError,
            match="checkpoint SHA-256 mismatch"):
        with ts.snapshot_checkpoint_bundle(checkpoint):
            pass

    payload = torch.load(
        training_state_path(checkpoint), map_location="cpu", weights_only=True)
    assert payload["checkpoint_sha256"] == published_digest
    assert payload["checkpoint_sha256"] != sha256_file(checkpoint)


def test_published_checkpoint_swap_during_final_hash_is_rejected(
        tmp_path, monkeypatch):
    import checkpoint_metadata as metadata

    checkpoint = tmp_path / "model.pt"
    replacement = tmp_path / "replacement.pt"
    _, published_digest = ts._atomic_torch_save_with_sha256(
        {"weight": torch.arange(1_000_000)}, checkpoint)
    torch.save({"replacement": torch.ones(1)}, replacement)

    real_pread = metadata.os.pread
    real_replace = os.replace
    swapped = False

    def _swap_after_first_read(fd, count, offset):
        nonlocal swapped
        chunk = real_pread(fd, count, offset)
        if not swapped:
            swapped = True
            real_replace(replacement, checkpoint)
        return chunk

    monkeypatch.setattr(metadata.os, "pread", _swap_after_first_read)

    with pytest.raises(
            CheckpointMetadataError,
            match="published checkpoint changed before metadata commit"):
        ts._assert_published_checkpoint_sha256(
            checkpoint, published_digest)

    assert swapped is True
    assert sha256_file(checkpoint) != published_digest
