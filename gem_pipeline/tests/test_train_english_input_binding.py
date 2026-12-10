"""Exact mutable-input binding for the English continuation stage."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))

import train_english_meaning as english  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    save_metadata_sidecar,
    sha256_file,
    training_state_path,
)


ARCHITECTURE = {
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
}
CONVERTED_BYTES = (
    b'{"instruction":"ORIGINAL","response":"<thought>proof</thought> answer"}\n'
)


def _bound_base(tmp_path: Path, *, inherited: dict | None = None):
    base = tmp_path / "base.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    torch.save({}, base)
    tokenizer_path.write_bytes(b'{"tokenizer":"exact"}')
    run_config = dict(ARCHITECTURE)
    run_config.update(inherited or {})
    run_config["stage"] = "grpo"
    run_config.setdefault(
        "base_checkpoint", str((tmp_path / "milestone.pt").resolve()))
    run_config.setdefault("base_checkpoint_sha256", "a" * 64)
    run_config.setdefault(
        "base_checkpoint_training_state_sha256", "b" * 64)
    run_config["tokenizer_sha256"] = sha256_file(tokenizer_path)
    save_metadata_sidecar(base, run_config)
    return base, tokenizer_path


def _trainer(train_side_effect=None):
    trainer = mock.MagicMock()
    trainer.device = torch.device("cpu")
    trainer.model.state_dict.return_value = {}
    if train_side_effect is None:
        trainer.run_synthetic_sft.return_value = [{"loss": 0.25}]
    else:
        trainer.run_synthetic_sft.side_effect = train_side_effect
    return trainer


def _converter(captured: dict):
    def convert(source_path, output_path, *, require_verification):
        captured["source_bytes"] = Path(source_path).read_bytes()
        captured["require_verification"] = require_verification
        Path(output_path).write_bytes(CONVERTED_BYTES)

    return convert


def _write_checkpoint(
        _state, path, *, sidecar_writer, staged_validator=None,
        expected_stage=None, expected_reasoning_format=None,
        expected_tokenizer_sha256=None, expected_architecture=None,
        expected_vocab_size=None, expected_parent_lineage=None,
        expected_continuation_observation=None,
        expected_run_config=None, expected_sidecar_schema=None):
    assert expected_stage == "english_continuation"
    assert expected_sidecar_schema == "metadata-only-sidecar-v1"
    Path(path).write_bytes(b"english-continuation")
    if staged_validator is not None:
        with Path(path).open("rb") as handle:
            staged_validator(handle)
    digest = sha256_file(path)
    sidecar = sidecar_writer(str(path), digest)
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert expected_reasoning_format == payload["run_config"].get(
        "reasoning_format", "thought-legacy")
    assert expected_tokenizer_sha256 == payload["run_config"][
        "tokenizer_sha256"]
    assert expected_architecture == ARCHITECTURE
    assert expected_vocab_size == payload["run_config"]["vocab_size"]
    assert expected_parent_lineage.checkpoint_path == payload["run_config"][
        "base_checkpoint"]
    assert expected_parent_lineage.checkpoint_sha256 == payload["run_config"][
        "base_checkpoint_sha256"]
    assert expected_parent_lineage.sidecar_sha256 == payload["run_config"][
        "base_checkpoint_training_state_sha256"]
    recorded_observation = dict(payload["run_config"][
        "english_continuation_observation"])
    recorded_observation.pop("checkpoint_sha256")
    recorded_observation.pop("observation_sha256")
    assert expected_continuation_observation == recorded_observation
    recorded_run_config = dict(payload["run_config"])
    recorded_run_config.pop("english_continuation_observation")
    recorded_run_config.pop("english_continuation_observation_sha256")
    assert expected_run_config == recorded_run_config
    return str(path), digest, str(sidecar), sha256_file(sidecar)


def _run_main(
    *,
    base: Path,
    tokenizer_path: Path,
    dataset: Path,
    jsonl: Path,
    output: Path,
    trainer,
    converter,
    extra_argv: list[str] | None = None,
    probes: dict | None = None,
):
    tokenizer = mock.MagicMock(vocab_size=512)
    argv = [
        "train_english_meaning.py",
        "--base-weights", str(base),
        "--tokenizer", str(tokenizer_path),
        "--dataset-json", str(dataset),
        "--dataset-jsonl", str(jsonl),
        "--out", str(output),
        *(extra_argv or []),
    ]
    events: list[tuple[str, int | None]] = []

    def create_trainer(*_args, **_kwargs):
        events.append(("trainer", None))
        return trainer

    def seed_torch(seed):
        events.append(("seed", seed))

    with mock.patch.object(
        english.ReasoningTokenizer, "from_bytes", return_value=tokenizer
    ), mock.patch.object(
        english, "create_train_from_scratch_trainer", side_effect=create_trainer
    ), mock.patch.object(
        english, "_load_english_converter", return_value=converter
    ), mock.patch.object(
        english, "_assert_finite_checkpoint"
    ), mock.patch.object(
        english,
        "_atomic_torch_save_pair_with_sha256",
        side_effect=_write_checkpoint,
    ) as save, mock.patch.object(
        english.torch, "manual_seed", side_effect=seed_torch
    ), mock.patch.object(sys, "argv", argv):
        if probes is not None:
            probes["save"] = save
            probes["events"] = events
        english.main()
    return save, events


@pytest.mark.parametrize("failure", ["conversion", "empty", "malformed"])
def test_english_rejects_input_before_trainer_construction(tmp_path, failure):
    base, tokenizer_path = _bound_base(tmp_path)
    dataset = tmp_path / "source.json"
    dataset.write_text("[]", encoding="utf-8")
    trainer = _trainer()
    probes = {}

    def convert(_source, output, *, require_verification):
        assert require_verification is True
        if failure == "conversion":
            raise ValueError("missing admission authority")
        Path(output).write_text(
            "" if failure == "empty" else "not-json\n", encoding="utf-8")

    with pytest.raises((ValueError, SystemExit)):
        _run_main(
            base=base, tokenizer_path=tokenizer_path, dataset=dataset,
            jsonl=tmp_path / "converted.jsonl", output=tmp_path / "out.pt",
            trainer=trainer, converter=convert, probes=probes,
        )
    assert probes["events"] == []
    trainer.model.load_state_dict.assert_not_called()
    trainer.run_synthetic_sft.assert_not_called()
    probes["save"].assert_not_called()


@pytest.mark.parametrize("claimed_layer", [None, "oracle", "semantic_judge"])
@pytest.mark.parametrize("prebuilt", [False, True])
def test_real_english_converter_blocks_unproven_input_before_model(
    tmp_path, claimed_layer, prebuilt,
):
    base, tokenizer_path = _bound_base(tmp_path)
    sample = {
        "instruction": "Given P and P implies Q, does Q follow?",
        "thought": "The premise P and the implication establish Q by modus ponens.",
        "response": "Yes.",
    }
    item = {"sample": sample}
    if claimed_layer is not None:
        item["verification"] = {
            "success": True, "layers": {claimed_layer: True},
        }
    dataset = tmp_path / "source.json"
    dataset.write_text(json.dumps([item]), encoding="utf-8")
    converter = english._load_english_converter()
    reports = []

    def convert(source, output, *, require_verification):
        assert require_verification is True
        reports.append(converter(
            source, output, require_verification=True, report_row_decisions=True,
        ))

    trainer = _trainer()
    probes = {}
    jsonl = tmp_path / "converted.jsonl"
    if prebuilt:
        jsonl.write_bytes(CONVERTED_BYTES)
    error_type = CheckpointMetadataError if prebuilt else SystemExit
    message = "differs" if prebuilt else "no training rows"
    with pytest.raises(error_type, match=message):
        _run_main(
            base=base, tokenizer_path=tokenizer_path, dataset=dataset,
            jsonl=jsonl, output=tmp_path / "out.pt",
            trainer=trainer, converter=convert, probes=probes,
            extra_argv=["--prebuilt-jsonl"] if prebuilt else [],
        )
    if prebuilt:
        assert jsonl.read_bytes() == CONVERTED_BYTES
    reason = {
        None: "missing_authoritative_verification",
        "oracle": "invalid_oracle_sidecar",
        "semantic_judge": "invalid_semantic_authority",
    }[claimed_layer]
    assert reports[0]["rejected_indices"][reason] == [0]
    assert probes["events"] == []
    trainer.model.load_state_dict.assert_not_called()
    trainer.run_synthetic_sft.assert_not_called()
    probes["save"].assert_not_called()


@pytest.mark.parametrize("changed", [False, True])
def test_english_prebuilt_replay_before_construction(tmp_path, changed):
    base, tokenizer_path = _bound_base(tmp_path)
    source, prebuilt = tmp_path / "source.json", tmp_path / "input.jsonl"
    source.write_text("[]")
    original = CONVERTED_BYTES + (b"\n" if changed else b"")
    prebuilt.write_bytes(original)
    trainer, probes = _trainer(), {}
    kwargs = dict(
        base=base, tokenizer_path=tokenizer_path, dataset=source,
        jsonl=prebuilt, output=tmp_path / "out.pt", trainer=trainer,
        converter=_converter({}), probes=probes, extra_argv=["--prebuilt-jsonl"],
    )
    if changed:
        with pytest.raises(CheckpointMetadataError, match="differs"):
            _run_main(**kwargs)
        assert probes["events"] == []
        trainer.model.load_state_dict.assert_not_called()
        trainer.run_synthetic_sft.assert_not_called()
        probes["save"].assert_not_called()
    else:
        _run_main(**kwargs)
        trainer.run_synthetic_sft.assert_called_once()
        probes["save"].assert_called_once()
    assert prebuilt.read_bytes() == original


def test_english_prebuilt_cannot_disable_verification(tmp_path):
    base, tokenizer_path = _bound_base(tmp_path)
    trainer, probes = _trainer(), {}
    with pytest.raises(SystemExit) as error:
        _run_main(
            base=base, tokenizer_path=tokenizer_path, dataset=tmp_path / "source.json",
            jsonl=tmp_path / "input.jsonl", output=tmp_path / "out.pt",
            trainer=trainer, converter=_converter({}), probes=probes,
            extra_argv=["--prebuilt-jsonl", "--allow-unverified"],
        )
    assert error.value.code == 2
    assert probes["events"] == []
    trainer.run_synthetic_sft.assert_not_called()


def _canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    ("extra_argv", "expected_verification"),
    [([], True), (["--allow-unverified"], False)],
)
def test_english_sidecar_binds_exact_current_inputs_and_semantics(
    tmp_path, extra_argv, expected_verification
):
    stale = {
        "mode": "stale-mode",
        "dataset_json": "/stale/source.json",
        "dataset_json_sha256": "1" * 64,
        "jsonl": "/stale/corpus.jsonl",
        "jsonl_sha256": "2" * 64,
        "tokenizer": "/stale/tokenizer.json",
        "base_checkpoint": "/stale/base.pt",
        "base_checkpoint_sha256": "3" * 64,
        "base_checkpoint_training_state_sha256": "4" * 64,
        "require_verification": not expected_verification,
        "epochs": 99,
        "batch_size": 99,
        "alpha_diff": 0.75,
        "allow_truncation": True,
        "shuffle_seed": 77,
        "seed": 99,
        "english_continuation_observation": {"schema": "stale"},
        "english_continuation_observation_sha256": "5" * 64,
        "harmless_upstream_marker": "preserved",
    }
    base, tokenizer_path = _bound_base(tmp_path, inherited=stale)
    dataset = tmp_path / "verified.json"
    jsonl = tmp_path / "converted.jsonl"
    output = tmp_path / "combined.pt"
    dataset_bytes = b'{"schema_version":2,"samples":[]}'
    dataset.write_bytes(dataset_bytes)
    captured: dict = {}

    def train(jsonl_handle, **kwargs):
        captured["jsonl_bytes"] = jsonl_handle.read().encode("utf-8")
        captured["train_kwargs"] = kwargs
        captured["stream_is_path"] = isinstance(
            jsonl_handle, (str, bytes, os.PathLike)
        )
        return [{
            "standard_ce": torch.tensor(0.5),
            "worst_group_loss": torch.tensor(0.75),
            "worst_group_id": None,
            "num_active_groups": None,
            "group_counts": torch.tensor([4.0, 0.0, 0.0, 0.0]),
            "group_loss_sums": torch.tensor([2.0, 0.0, 0.0, 0.0]),
            "worst_group_selector": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "worst_difficulty_group_loss": None,
            "worst_difficulty_group_id": None,
            "loss": torch.tensor(0.625),
        }]

    _save, events = _run_main(
        base=base,
        tokenizer_path=tokenizer_path,
        dataset=dataset,
        jsonl=jsonl,
        output=output,
        trainer=_trainer(train),
        converter=_converter(captured),
        extra_argv=[*extra_argv, "--seed", "17"],
    )

    payload = torch.load(
        training_state_path(output), map_location="cpu", weights_only=True
    )
    run_config = payload["run_config"]
    assert captured["source_bytes"] == dataset_bytes
    assert captured["jsonl_bytes"] == CONVERTED_BYTES
    assert captured["stream_is_path"] is False
    assert captured["require_verification"] is expected_verification
    assert captured["train_kwargs"] == {
        "seq_len": 128,
        "alpha_diff": 0.0,
        "batch_size": 4,
        "allow_truncation": False,
        "shuffle_seed": 0,
        "learning_rate": 0.0002,
        "group_alpha": 0.5,
        "num_groups": 4,
        "doxastele_alpha": 0.3,
        "sync_metrics": False,
        "gradient_clip_norm": 1.0,
    }
    assert events[:2] == [("seed", 17), ("trainer", None)]
    assert run_config["stage"] == "english_continuation"
    assert run_config["mode"] == "scratch"
    assert run_config["dataset_json"] == str(dataset.resolve())
    assert run_config["dataset_json_sha256"] == hashlib.sha256(
        dataset_bytes
    ).hexdigest()
    assert run_config["jsonl"] == str(jsonl.resolve())
    assert run_config["jsonl_sha256"] == hashlib.sha256(
        CONVERTED_BYTES
    ).hexdigest()
    assert run_config["jsonl_rows"] == 1
    assert run_config["tokenizer"] == str(tokenizer_path.resolve())
    assert run_config["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert run_config["base_checkpoint"] == str(base.resolve())
    assert run_config["base_checkpoint_sha256"] == sha256_file(base)
    assert run_config[
        "base_checkpoint_training_state_sha256"
    ] == sha256_file(training_state_path(base))
    assert run_config["require_verification"] is expected_verification
    assert run_config["epochs"] == 1
    assert run_config["batch_size"] == 4
    assert run_config["alpha_diff"] == 0.0
    assert run_config["allow_truncation"] is False
    assert run_config["shuffle_seed"] == 0
    assert run_config["seed"] == 17
    assert run_config["lr"] == 0.0002
    assert run_config["device"] == "cpu"
    assert run_config["deterministic_algorithms"] is run_config[
        "english_continuation_observation"]["execution"][
            "deterministic_algorithms"]
    assert run_config["cudnn_benchmark"] is run_config[
        "english_continuation_observation"]["execution"][
            "cudnn_benchmark"]
    assert run_config["cudnn_deterministic"] is run_config[
        "english_continuation_observation"]["execution"][
            "cudnn_deterministic"]
    assert run_config["harmless_upstream_marker"] == "preserved"

    observation = run_config["english_continuation_observation"]
    assert observation["schema"] == "english-continuation-observation-v1"
    assert observation["stage"] == "english_continuation"
    assert observation["parent"] == {
        "checkpoint_sha256": sha256_file(base),
        "sidecar_sha256": sha256_file(training_state_path(base)),
    }
    assert observation["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert observation["inputs"] == {
        "verified_source_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "converted_jsonl_sha256": hashlib.sha256(CONVERTED_BYTES).hexdigest(),
        "converted_row_count": 1,
        "reasoning_format": "thought-legacy",
        "require_verification": expected_verification,
    }
    assert observation["checkpoint_sha256"] == sha256_file(output)
    assert observation["execution"]["seed"] == 17
    assert observation["execution"]["torch_seed"] == 17
    assert observation["execution"]["device"] == "cpu"
    assert observation["execution"]["epochs"] == 1
    assert observation["execution"]["batch_size"] == 4
    assert observation["execution"]["shuffle_seed"] == 0
    assert observation["optimizer"] == {
        "name": "AdamW",
        "learning_rate": 0.0002,
        "constructor_defaults_bound_by_torch_version": True,
    }
    assert observation["loss"] == {
        "name": "SFTGOLoss",
        "alpha": 0.5,
        "num_groups": 4,
        "doxastele_alpha": 0.3,
        "alpha_diff": 0.0,
        "sync_metrics": False,
        "gradient_clip_norm": 1.0,
        "response_only_labels": True,
    }
    assert observation["update_count"] == 1
    update = observation["updates"][0]
    assert update["index"] == 0
    assert update["loss"] == 0.625
    assert update["metrics"]["standard_ce"] == {
        "kind": "tensor_scalar",
        "dtype": "float32",
        "value": 0.5,
    }
    counts = update["metrics"]["group_counts"]
    assert counts["kind"] == "tensor_digest"
    assert counts["dtype"] == "float32"
    assert counts["shape"] == [4]
    assert counts["numel"] == 4
    assert counts["values_sha256"] == _canonical_sha256({
        "dtype": "float32",
        "shape": [4],
        "values": [4.0, 0.0, 0.0, 0.0],
    })
    assert update["metrics_sha256"] == _canonical_sha256(update["metrics"])
    assert observation["updates_sha256"] == _canonical_sha256(
        observation["updates"])
    assert observation["raw_training_rows_recorded"] is False
    assert observation["independent_receipt"] is False
    assert observation["training_process_attested"] is False
    assert observation["corpus_causality_attested"] is False
    assert observation["capability_authority"] is False
    assert observation["promotion_authority"] is False
    digest_payload = dict(observation)
    observation_sha256 = digest_payload.pop("observation_sha256")
    assert observation_sha256 == _canonical_sha256(digest_payload)
    assert run_config[
        "english_continuation_observation_sha256"
    ] == observation_sha256
    assert "ORIGINAL" not in json.dumps(observation, sort_keys=True)


@pytest.mark.parametrize("bad_seed", [-1, 2**64, True, 1.5, "7", None])
def test_english_rejects_invalid_torch_seed(bad_seed):
    with pytest.raises(ValueError, match="Torch seed"):
        english._require_torch_seed(bad_seed)


@pytest.mark.parametrize(
    "history",
    [
        [{"loss": float("nan")}],
        [{"loss": torch.tensor(float("inf"))}],
        [{"loss": torch.tensor([0.1, 0.2])}],
        [{"loss": 0.1, "vector": torch.ones(4097)}],
        [object()],
    ],
)
def test_english_rejects_malformed_update_observation(history):
    with pytest.raises(ValueError, match="English SFT"):
        english._normalize_english_sft_updates(history)


def _prepare_english_capacity_observation(
    *, row_count: int, update_count: int,
):
    updates = english._normalize_english_sft_updates([
        {"loss": float(index + 1)} for index in range(update_count)
    ])
    return english._prepare_english_stage_observation(
        updates=updates,
        seed=0,
        seq_len=128,
        device="cpu",
        reasoning_format="thought-legacy",
        require_verification=True,
        converted_row_count=row_count,
        parent_checkpoint_sha256="a" * 64,
        parent_sidecar_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        verified_source_sha256="d" * 64,
        converted_jsonl_sha256="e" * 64,
    )


def _replace_english_capacity_updates(observation, update_count: int):
    updates = english._normalize_english_sft_updates([
        {"loss": float(index + 1)} for index in range(update_count)
    ])
    observation["updates"] = updates
    observation["update_count"] = update_count
    observation["updates_sha256"] = _canonical_sha256(updates)


@pytest.mark.parametrize(
    ("row_count", "update_count"),
    [(4, 1), (5, 2), (5, 1)],
    ids=[
        "exact-full-batch-capacity",
        "exact-partial-batch-capacity",
        "below-capacity",
    ],
)
def test_english_producer_accepts_update_history_within_capacity(
    row_count, update_count,
):
    observation = _prepare_english_capacity_observation(
        row_count=row_count, update_count=update_count)

    assert observation["update_count"] == update_count
    assert observation["updates_sha256"] == _canonical_sha256(
        observation["updates"])


def test_english_producer_rejects_update_history_over_capacity():
    with pytest.raises(
        ValueError, match="English SFT update_count exceeds input capacity"
    ):
        _prepare_english_capacity_observation(row_count=4, update_count=2)


def test_english_finalizer_rejects_update_history_over_capacity():
    observation = _prepare_english_capacity_observation(
        row_count=4, update_count=1)
    _replace_english_capacity_updates(observation, 2)

    with pytest.raises(
        ValueError, match="English SFT update_count exceeds input capacity"
    ):
        english._finalize_english_stage_observation(observation, "f" * 64)


@pytest.mark.parametrize(
    ("target", "value", "message"),
    [
        ("update_count", 0, "English SFT update_count mismatch"),
        ("converted_row_count", 0, "English SFT update_count exceeds input capacity"),
        ("epochs", 2, "English SFT epochs must equal 1"),
        ("batch_size", 8, "English SFT batch size must equal 4"),
    ],
)
def test_english_finalizer_rechecks_mutated_capacity_geometry(
    target, value, message,
):
    observation = _prepare_english_capacity_observation(
        row_count=4, update_count=1)
    if target == "converted_row_count":
        observation["inputs"][target] = value
    elif target in {"epochs", "batch_size"}:
        observation["execution"][target] = value
    else:
        observation[target] = value

    with pytest.raises(ValueError, match=message):
        english._finalize_english_stage_observation(observation, "f" * 64)


def test_english_finalizer_accepts_exact_update_capacity():
    prepared = _prepare_english_capacity_observation(
        row_count=5, update_count=2)

    observation = english._finalize_english_stage_observation(
        prepared, "f" * 64)

    assert observation["update_count"] == 2
    assert observation["checkpoint_sha256"] == "f" * 64


def _mutate_english_finalizer_intrinsic_observation(observation, case: str):
    update = observation["updates"][0]
    if case == "stale-updates-digest":
        update["loss"] = 0.5
    elif case == "noncontiguous-index":
        update["index"] = 1
        observation["updates_sha256"] = _canonical_sha256(
            observation["updates"])
    elif case == "stale-metrics-digest":
        update["metrics"]["probe"] = 1.0
        observation["updates_sha256"] = _canonical_sha256(
            observation["updates"])
    elif case == "extra-update-key":
        update["unexpected"] = False
        observation["updates_sha256"] = _canonical_sha256(
            observation["updates"])
    elif case == "capability-authority":
        observation["capability_authority"] = True
    elif case == "extra-observation-key":
        observation["unexpected"] = False
    else:  # pragma: no cover - parametrization owns the case vocabulary.
        raise AssertionError(case)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("stale-updates-digest", "English updates digest mismatch"),
        ("noncontiguous-index", "English update indices must be contiguous"),
        ("stale-metrics-digest", "English update 0 metric digest mismatch"),
        ("extra-update-key", "English update 0 keys mismatch"),
        ("capability-authority", "capability_authority=false"),
        ("extra-observation-key", "English stage observation keys mismatch"),
    ],
)
def test_english_finalizer_rejects_postprepare_intrinsic_drift(case, message):
    observation = _prepare_english_capacity_observation(
        row_count=4, update_count=1)
    _mutate_english_finalizer_intrinsic_observation(observation, case)

    with pytest.raises(ValueError, match=message):
        english._finalize_english_stage_observation(observation, "f" * 64)


def test_english_nonfinite_history_refuses_before_checkpoint_publication(tmp_path):
    base, tokenizer_path = _bound_base(tmp_path)
    dataset = tmp_path / "verified.json"
    jsonl = tmp_path / "converted.jsonl"
    output = tmp_path / "combined.pt"
    dataset.write_bytes(b'{"schema_version":2,"samples":[]}')
    captured: dict = {}
    probes: dict = {}

    with pytest.raises(ValueError, match="English SFT"):
        _run_main(
            base=base,
            tokenizer_path=tokenizer_path,
            dataset=dataset,
            jsonl=jsonl,
            output=output,
            trainer=_trainer(lambda *_args, **_kwargs: [{"loss": float("nan")}]),
            converter=_converter(captured),
            probes=probes,
        )

    probes["save"].assert_not_called()
    assert not output.exists()
    assert not Path(training_state_path(output)).exists()


def test_english_rejects_verified_source_swap_before_checkpoint(tmp_path):
    base, tokenizer_path = _bound_base(tmp_path)
    dataset = tmp_path / "verified.json"
    replacement = tmp_path / "replacement-source.json"
    jsonl = tmp_path / "converted.jsonl"
    output = tmp_path / "combined.pt"
    dataset.write_bytes(b"ORIGINAL VERIFIED SOURCE")
    replacement.write_bytes(b"SWAPPED VERIFIED SOURCE")
    captured: dict = {}

    def train(jsonl_handle, **_kwargs):
        captured["jsonl_bytes"] = jsonl_handle.read().encode("utf-8")
        os.replace(replacement, dataset)
        return [{"loss": 0.25}]

    with pytest.raises(
        CheckpointMetadataError, match="verified English dataset changed"
    ):
        _run_main(
            base=base,
            tokenizer_path=tokenizer_path,
            dataset=dataset,
            jsonl=jsonl,
            output=output,
            trainer=_trainer(train),
            converter=_converter(captured),
        )

    assert captured["source_bytes"] == b"ORIGINAL VERIFIED SOURCE"
    assert captured["jsonl_bytes"] == CONVERTED_BYTES
    assert not output.exists()
    assert not Path(training_state_path(output)).exists()


def test_english_rejects_converted_jsonl_swap_before_checkpoint(tmp_path):
    base, tokenizer_path = _bound_base(tmp_path)
    dataset = tmp_path / "verified.json"
    jsonl = tmp_path / "converted.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    output = tmp_path / "combined.pt"
    dataset.write_bytes(b"ORIGINAL VERIFIED SOURCE")
    replacement.write_bytes(
        b'{"instruction":"SWAPPED","response":"poison"}\n'
    )
    captured: dict = {}

    def train(jsonl_handle, **_kwargs):
        captured["jsonl_bytes"] = jsonl_handle.read().encode("utf-8")
        os.replace(replacement, jsonl)
        return [{"loss": 0.25}]

    with pytest.raises(
        CheckpointMetadataError,
        match="converted English training JSONL changed",
    ):
        _run_main(
            base=base,
            tokenizer_path=tokenizer_path,
            dataset=dataset,
            jsonl=jsonl,
            output=output,
            trainer=_trainer(train),
            converter=_converter(captured),
        )

    assert captured["source_bytes"] == b"ORIGINAL VERIFIED SOURCE"
    assert captured["jsonl_bytes"] == CONVERTED_BYTES
    assert not output.exists()
    assert not Path(training_state_path(output)).exists()


def test_english_rejects_cross_role_alias_before_checkpoint_load(tmp_path):
    shared = tmp_path / "shared.json"
    with mock.patch.object(
        english, "load_checkpoint_consumer_bundle"
    ) as load_bundle, mock.patch.object(sys, "argv", [
        "train_english_meaning.py",
        "--base-weights", str(tmp_path / "base.pt"),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--dataset-json", str(shared),
        "--dataset-jsonl", str(shared),
        "--out", str(tmp_path / "out.pt"),
    ]):
        with pytest.raises(CheckpointMetadataError, match="must name distinct"):
            english.main()

    load_bundle.assert_not_called()


def test_english_missing_verified_source_fails_before_checkpoint_load(tmp_path):
    missing = tmp_path / "missing-verified.json"
    with mock.patch.object(
        english, "load_checkpoint_consumer_bundle"
    ) as load_bundle, mock.patch.object(sys, "argv", [
        "train_english_meaning.py",
        "--base-weights", str(tmp_path / "base.pt"),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--dataset-json", str(missing),
        "--dataset-jsonl", str(tmp_path / "converted.jsonl"),
        "--out", str(tmp_path / "out.pt"),
    ]):
        with pytest.raises(SystemExit):
            english.main()

    load_bundle.assert_not_called()
