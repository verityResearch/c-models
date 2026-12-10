import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))

import train_evolved_weights as tew
from checkpoint_metadata import (
    CheckpointMetadataError,
    sha256_file,
    training_state_path,
)


ARCHITECTURE = {
    "d_model": 32,
    "num_heads": 4,
    "n_layers": 1,
    "n_kv_heads": 4,
    "seq_len": 64,
    "rope_theta": 10000.0,
    "d_ff": 128,
    "use_mla": False,
    "use_moe": False,
    "num_experts": 0,
    "moe_top_k": 2,
    "moe_aux_coef": 0.01,
}
PARENT_SIDECAR_SHA256 = "4" * 64
EVOLVED_RAW_TEXT_UPDATE_KEYS = frozenset({
    "instruction",
    "prompt",
    "response",
    "chosen",
    "rejected",
})


def _pair(prefix):
    return {
        "prompt": f"{prefix} prompt",
        "chosen": f"<thought>proof</thought>{prefix} chosen",
        "rejected": f"<thought>proof</thought>{prefix} rejected",
    }


def _write_sft_converter(label):
    def _convert(_source, output, **_kwargs):
        Path(output).write_text(json.dumps({
            "instruction": f"{label} instruction",
            "response": f"<thought>proof</thought>{label} response",
        }) + "\n", encoding="utf-8")
    return _convert


def _write_default_preferences(_source, output, **_kwargs):
    Path(output).write_text(
        json.dumps(_pair("default")) + "\n", encoding="utf-8")
    return True


def _trainer():
    trainer = mock.MagicMock()
    trainer.device = torch.device("cpu")
    trainer.run_synthetic_sft.return_value = [{"loss": 0.1}]
    trainer.synthetic_sft_refinement_phase.return_value = [
        {"loss": 0.2, "objective": "dpo"}]
    trainer.model.state_dict.return_value = {}
    return trainer


def _prepare_paths(tmp_path):
    paths = SimpleNamespace(
        base=tmp_path / "base.pt",
        tokenizer=tmp_path / "tokenizer.json",
        c_source=tmp_path / "c-evolved.json",
        english_source=tmp_path / "english-evolved.json",
        preference=tmp_path / "default-preferences.jsonl",
        out=tmp_path / "evolved.pt",
    )
    paths.base.write_bytes(b"base checkpoint bytes")
    paths.tokenizer.write_text('{"tokenizer":true}', encoding="utf-8")
    paths.c_source.write_text('{"schema_version":2,"samples":[]}', encoding="utf-8")
    paths.english_source.write_text('{"schema_version":2,"samples":[]}', encoding="utf-8")
    return paths


def _bundle_loader(paths):
    @contextmanager
    def _load(_checkpoint, _tokenizer, requested, **_kwargs):
        architecture = dict(ARCHITECTURE)
        architecture.update({
            key: value for key, value in requested.items()
            if value is not None
        })
        stale = {
            **architecture,
            "dataset_json": "/stale/english.json",
            "dataset_json_sha256": "1" * 64,
            "jsonl": "/stale/milestone.jsonl",
            "jsonl_sha256": "2" * 64,
            "base_checkpoint_training_state_sha256": "3" * 64,
            "batch_size": 99,
            "alpha_diff": 0.9,
            "allow_truncation": True,
            "shuffle_seed": 99,
            "refinement_seq_len": 7,
            "refinement_objective": "stale-objective",
            "refinement_beta": 0.9,
            "refinement_alpha_diff": 0.9,
            "refinement_shuffle_seed": 99,
            "evolved_continuation_observation": {"schema": "stale"},
            "evolved_continuation_observation_sha256": "5" * 64,
            "harmless_upstream_marker": "preserved",
        }
        yield SimpleNamespace(
            architecture=architecture,
            state={},
            snapshot=SimpleNamespace(
                checkpoint_sha256=sha256_file(paths.base),
                sidecar_sha256=PARENT_SIDECAR_SHA256,
                tokenizer_sha256=sha256_file(paths.tokenizer),
                run_config=stale,
                read_tokenizer_bytes=paths.tokenizer.read_bytes,
            ),
        )
    return _load


def _atomic_checkpoint(
        _state, path, *, sidecar_writer, staged_validator=None,
        expected_stage=None, expected_reasoning_format=None,
        expected_tokenizer_sha256=None, expected_architecture=None,
        expected_vocab_size=None, expected_parent_lineage=None,
        expected_continuation_observation=None,
        expected_run_config=None, expected_sidecar_schema=None):
    assert expected_stage == "evolved_continuation"
    assert expected_reasoning_format == "thought-legacy"
    assert expected_sidecar_schema == "metadata-only-sidecar-v1"
    Path(path).write_bytes(b"evolved checkpoint bytes")
    if staged_validator is not None:
        with Path(path).open("rb") as handle:
            staged_validator(handle)
    digest = sha256_file(path)
    sidecar = sidecar_writer(str(path), digest)
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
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
        "evolved_continuation_observation"])
    recorded_observation.pop("checkpoint_sha256")
    recorded_observation.pop("observation_sha256")
    assert expected_continuation_observation == recorded_observation
    recorded_run_config = dict(payload["run_config"])
    recorded_run_config.pop("evolved_continuation_observation")
    recorded_run_config.pop("evolved_continuation_observation_sha256")
    assert expected_run_config == recorded_run_config
    return str(path), digest, str(sidecar), sha256_file(sidecar)


def _canonical_sha256(value):
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


@contextmanager
def _patched_evolved(
    paths,
    trainer,
    *,
    extra_paths=(),
    extra_args=(),
    materializer=_write_default_preferences,
):
    tokenizer = mock.MagicMock(vocab_size=128)
    atomic = mock.MagicMock(side_effect=_atomic_checkpoint)
    c_loader = mock.MagicMock(return_value=_write_sft_converter("c"))
    english_loader = mock.MagicMock(
        return_value=_write_sft_converter("english"))
    argv = [
        "train_evolved_weights.py",
        "--base-weights", str(paths.base),
        "--tokenizer", str(paths.tokenizer),
        "--c-evolved", str(paths.c_source),
        "--eng-evolved", str(paths.english_source),
        "--strict-c-valid-over-invalid-pairs", str(paths.preference),
        "--out", str(paths.out),
    ]
    for path in extra_paths:
        argv.extend(("--extra-preference-pairs", str(path)))
    argv.extend(extra_args)
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(
            tew, "load_checkpoint_consumer_bundle",
            new=_bundle_loader(paths)))
        stack.enter_context(mock.patch.object(
            tew.ReasoningTokenizer, "from_bytes", return_value=tokenizer))
        stack.enter_context(mock.patch.object(
            tew, "create_train_from_scratch_trainer", return_value=trainer))
        stack.enter_context(mock.patch.object(
            tew, "_load_c_converter", c_loader))
        stack.enter_context(mock.patch.object(
            tew, "_load_english_converter", english_loader))
        stack.enter_context(mock.patch.object(
            tew, "materialize_strict_c_valid_over_invalid_pairs",
            side_effect=materializer))
        stack.enter_context(mock.patch.object(
            tew, "_assert_finite_checkpoint"))
        stack.enter_context(mock.patch.object(
            tew, "_atomic_torch_save_pair_with_sha256", atomic))
        stack.enter_context(mock.patch.object(tew, "print_metrics"))
        stack.enter_context(mock.patch.object(sys, "argv", argv))
        yield SimpleNamespace(
            atomic=atomic,
            c_loader=c_loader,
            english_loader=english_loader,
        )


def test_evolved_records_exact_held_inputs_and_current_semantics(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    expected_cuda_seed_all = torch.cuda.is_available()
    paths = _prepare_paths(tmp_path)
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(_pair("extra")) + "\n", encoding="utf-8")
    trainer = _trainer()
    consumed = {}

    def _consume(stream, **kwargs):
        consumed["combined"] = stream.read().encode("utf-8")
        consumed["sft_kwargs"] = kwargs
        return [{"loss": 0.1}]

    def _refine(pairs, **kwargs):
        consumed["preference_pairs"] = list(pairs)
        consumed["refinement_kwargs"] = kwargs
        return [{"loss": torch.tensor(0.2), "objective": "dpo"}]

    trainer.run_synthetic_sft.side_effect = _consume
    trainer.synthetic_sft_refinement_phase.side_effect = _refine
    with _patched_evolved(paths, trainer, extra_paths=(extra,)):
        tew.main()

    payload = torch.load(
        training_state_path(paths.out), map_location="cpu", weights_only=True)
    run = payload["run_config"]
    assert run["stage"] == "evolved_continuation"
    assert run["base_checkpoint"] == str(paths.base)
    assert run["base_checkpoint_sha256"] == sha256_file(paths.base)
    assert run[
        "base_checkpoint_training_state_sha256"
    ] == PARENT_SIDECAR_SHA256
    assert run["jsonl_sha256"] == hashlib.sha256(
        consumed["combined"]).hexdigest()
    assert run["jsonl_rows"] == 2
    assert [item["rows"] for item in run["component_jsonl"]] == [1, 1]
    assert [item["sha256"] for item in run["source_inputs"]] == [
        sha256_file(paths.c_source), sha256_file(paths.english_source)]
    assert [item["pairs"] for item in run["preference_inputs"]] == [1, 1]
    assert [item["path"] for item in run["preference_inputs"]] == [
        str(paths.preference), str(extra)]
    assert run["preference_pair_count"] == 2
    assert run["preference_update_count"] == 1
    assert run["default_preference_posture"] == "materialized_from_evolved_source"
    assert run["training_seed"] == 0
    assert run["deterministic_algorithms"] is False
    assert run["cublas_workspace_config"] == run[
        "evolved_continuation_observation"]["execution"][
            "cublas_workspace_config"]
    assert run["batch_size"] == 4
    assert run["alpha_diff"] == 0.0
    assert run["lr"] == 0.0002
    assert run["allow_truncation"] is False
    assert run["shuffle_seed"] == 0
    assert run["require_verification"] is True
    assert run["device"] == "cpu"
    assert run["cuda_seed_all"] is expected_cuda_seed_all
    assert run["cudnn_deterministic"] is run[
        "evolved_continuation_observation"]["execution"][
            "cudnn_deterministic"]
    assert run["refinement_seq_len"] == 64
    assert run["refinement_objective"] == "dpo"
    assert run["refinement_beta"] == 0.1
    assert run["refinement_alpha_diff"] == 0.0
    assert run["refinement_shuffle_seed"] == 0
    assert run["harmless_upstream_marker"] == "preserved"
    assert "dataset_json" not in run
    assert "dataset_json_sha256" not in run
    assert consumed["sft_kwargs"] == {
        "seq_len": 64,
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
    assert consumed["refinement_kwargs"] == {
        "seq_len": 64,
        "alpha_diff": 0.0,
        "shuffle_seed": 0,
        "dpo_beta": 0.1,
        "dpo_label_smoothing": 0.0,
        "muon_learning_rate": 0.003,
        "muon_momentum": 0.9,
        "muon_nesterov": True,
        "muon_ns_steps": 3,
        "muon_weight_decay": 0.0,
        "soap_learning_rate": 0.0001,
        "soap_betas": (0.9, 0.95),
        "soap_eps": 1e-08,
        "soap_weight_decay": 0.0,
        "soap_precondition_freq": 2,
        "soap_max_precondition_dim": 512,
        "gradient_clip_norm": 1.0,
    }

    observation = run["evolved_continuation_observation"]
    assert observation["schema"] == "evolved-continuation-observation-v1"
    assert observation["stage"] == "evolved_continuation"
    assert observation["parent"] == {
        "checkpoint_sha256": sha256_file(paths.base),
        "sidecar_sha256": PARENT_SIDECAR_SHA256,
    }
    assert observation["tokenizer_sha256"] == sha256_file(paths.tokenizer)
    assert observation["inputs"]["sources"] == [
        {
            "role": "strict_c",
            "source_sha256": sha256_file(paths.c_source),
            "converted_jsonl_sha256": run["component_jsonl"][0]["sha256"],
            "converted_row_count": 1,
        },
        {
            "role": "english",
            "source_sha256": sha256_file(paths.english_source),
            "converted_jsonl_sha256": run["component_jsonl"][1]["sha256"],
            "converted_row_count": 1,
        },
    ]
    assert observation["inputs"]["combined_jsonl_sha256"] == run["jsonl_sha256"]
    assert observation["inputs"]["combined_row_count"] == 2
    assert observation["inputs"]["preference_pair_count"] == 2
    assert observation["inputs"]["default_preference_posture"] == (
        "materialized_from_evolved_source")
    assert observation["inputs"]["preference_inputs"] == [
        {
            "role": "default",
            "sha256": sha256_file(paths.preference),
            "pairs": 1,
        },
        {
            "role": "extra",
            "sha256": sha256_file(extra),
            "pairs": 1,
        },
    ]
    assert observation["execution"]["seed"] == 0
    assert observation["execution"]["device"] == "cpu"
    assert observation["execution"]["requested_deterministic"] is False
    assert observation["checkpoint_sha256"] == sha256_file(paths.out)
    assert observation["sft"]["update_count"] == 1
    assert observation["sft"]["updates"][0]["loss"] == 0.1
    assert observation["sft"]["settings"]["optimizer"]["learning_rate"] == 0.0002
    assert observation["sft"]["settings"]["loss"]["gradient_clip_norm"] == 1.0
    assert observation["refinement"]["enabled"] is True
    assert observation["refinement"]["objective"] == "dpo"
    assert observation["refinement"]["pair_count"] == 2
    assert observation["refinement"]["update_count"] == 1
    assert observation["refinement"]["updates"][0]["objective"] == "dpo"
    assert observation["refinement"]["settings"]["loss"] == {
        "name": "DPOLoss",
        "beta": 0.1,
        "label_smoothing": 0.0,
    }
    assert observation["raw_training_rows_recorded"] is False
    assert observation["raw_preference_rows_recorded"] is False
    assert observation["independent_receipt"] is False
    assert observation["training_process_attested"] is False
    assert observation["corpus_causality_attested"] is False
    assert observation["preference_causality_attested"] is False
    assert observation["capability_authority"] is False
    assert observation["promotion_authority"] is False
    digest_payload = dict(observation)
    observation_sha256 = digest_payload.pop("observation_sha256")
    assert observation_sha256 == _canonical_sha256(digest_payload)
    assert run["evolved_continuation_observation_sha256"] == observation_sha256
    observation_text = json.dumps(observation, sort_keys=True)
    assert "c instruction" not in observation_text
    assert "default chosen" not in observation_text
    assert "extra chosen" not in observation_text


def test_phase5_control_metadata_binds_omission_and_seed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_benchmark = torch.backends.cudnn.benchmark

    try:
        with _patched_evolved(
                paths, trainer,
                extra_args=("--skip-default-preference-refinement", "--seed", "17",
                            "--deterministic"),
        ):
            tew.main()
    finally:
        torch.use_deterministic_algorithms(old_deterministic)
        torch.backends.cudnn.benchmark = old_benchmark

    payload = torch.load(
        training_state_path(paths.out), map_location="cpu", weights_only=True)
    run = payload["run_config"]
    assert run["preference_inputs"] == []
    assert run["preference_pair_count"] == 0
    assert run["preference_update_count"] == 0
    assert run["default_preference_posture"] == "omitted_phase5_control"
    assert run["training_seed"] == 17
    assert run["deterministic_algorithms"] is True
    assert run["cublas_workspace_config"] == ":4096:8"
    assert run["cudnn_benchmark"] is False
    for field in (
        "refinement_seq_len",
        "refinement_objective",
        "refinement_beta",
        "refinement_alpha_diff",
        "refinement_shuffle_seed",
    ):
        assert field not in run
    trainer.synthetic_sft_refinement_phase.assert_not_called()
    observation = run["evolved_continuation_observation"]
    assert observation["inputs"]["preference_inputs"] == []
    assert observation["inputs"]["preference_pair_count"] == 0
    assert observation["refinement"] == {
        "enabled": False,
        "objective": None,
        "pair_count": 0,
        "settings": None,
        "update_count": 0,
        "updates": [],
        "updates_sha256": _canonical_sha256([]),
    }


def test_evolved_observation_records_inherited_cublas_posture(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    with _patched_evolved(paths, trainer):
        tew.main()

    payload = torch.load(
        training_state_path(paths.out), map_location="cpu", weights_only=True)
    execution = payload["run_config"][
        "evolved_continuation_observation"]["execution"]
    assert execution["requested_deterministic"] is False
    assert execution["cublas_workspace_config"] == ":16:8"


@pytest.mark.parametrize("bad_seed", [-1, 2**64, True, 1.5, "7", None])
def test_evolved_rejects_invalid_torch_seed(bad_seed):
    with pytest.raises(ValueError, match="Torch seed"):
        tew._require_torch_seed(bad_seed)


@pytest.mark.parametrize(
    ("history", "phase", "expected_objective"),
    [
        ([{"loss": float("nan")}], "sft", None),
        ([{"loss": torch.tensor(float("inf"))}], "sft", None),
        ([{"loss": torch.tensor([0.1, 0.2])}], "sft", None),
        ([{"loss": 0.1, "vector": torch.ones(4097)}], "sft", None),
        ([{"loss": 0.1}], "refinement", "dpo"),
        ([{"loss": 0.1, "objective": "orpo"}], "refinement", "dpo"),
        ([object()], "sft", None),
    ],
)
def test_evolved_rejects_malformed_update_observation(
        history, phase, expected_objective):
    with pytest.raises(ValueError, match="Evolved"):
        tew._normalize_evolved_updates(
            history,
            phase=phase,
            expected_objective=expected_objective,
        )


@pytest.mark.parametrize("raw_text_key", sorted(EVOLVED_RAW_TEXT_UPDATE_KEYS))
def test_evolved_update_normalizer_rejects_every_raw_text_key(raw_text_key):
    with pytest.raises(ValueError, match="forbidden raw-text keys"):
        tew._normalize_evolved_updates(
            [{"loss": 0.25, raw_text_key: 0.0}],
            phase="sft",
        )


def test_evolved_update_normalizer_extracts_structure_and_keeps_custom_metric():
    sft_update = tew._normalize_evolved_updates(
        [{"loss": 0.25, "harmless_custom_metric": 0.5}],
        phase="sft",
    )[0]
    refinement_update = tew._normalize_evolved_updates(
        [{
            "loss": 0.75,
            "objective": "dpo",
            "harmless_custom_metric": 1.0,
        }],
        phase="refinement",
        expected_objective="dpo",
    )[0]

    assert sft_update["loss"] == 0.25
    assert "objective" not in sft_update
    assert sft_update["metrics"] == {"harmless_custom_metric": 0.5}
    assert refinement_update["loss"] == 0.75
    assert refinement_update["objective"] == "dpo"
    assert refinement_update["metrics"] == {"harmless_custom_metric": 1.0}


def _normalized_evolved_updates(count: int, *, refinement: bool = False):
    return tew._normalize_evolved_updates(
        [
            {
                "loss": float(index + 1),
                **({"objective": "dpo"} if refinement else {}),
            }
            for index in range(count)
        ],
        phase="refinement" if refinement else "sft",
        expected_objective="dpo" if refinement else None,
    )


def _prepare_evolved_capacity_observation(
    *,
    combined_rows: int,
    sft_update_count: int,
    preference_pair_count: int,
    refinement_update_count: int,
    preference_inputs: list[dict] | None = None,
    default_preference_posture: str | None = None,
):
    strict_c_rows = 1
    english_rows = combined_rows - strict_c_rows
    refinement_enabled = preference_pair_count > 0
    if preference_inputs is None:
        preference_inputs = (
            [{
                "role": "default",
                "sha256": "8" * 64,
                "pairs": preference_pair_count,
                "manifest_sha256": "a" * 64,
                "manifest_schema_version": 3,
            }]
            if refinement_enabled else []
        )
    if default_preference_posture is None:
        default_preference_posture = (
            "prebuilt_manifest_bound"
            if refinement_enabled else "omitted_phase5_control"
        )
    return tew._prepare_evolved_stage_observation(
        sft_updates=_normalized_evolved_updates(sft_update_count),
        refinement_updates=_normalized_evolved_updates(
            refinement_update_count, refinement=True
        ) if refinement_update_count else [],
        seed=0,
        seq_len=64,
        device="cpu",
        cuda_seed_all=False,
        requested_deterministic=False,
        cublas_workspace_config=None,
        reasoning_format="thought-legacy",
        require_verification=True,
        parent_checkpoint_sha256="1" * 64,
        parent_sidecar_sha256="2" * 64,
        tokenizer_sha256="3" * 64,
        strict_c_source_sha256="4" * 64,
        strict_c_jsonl_sha256="5" * 64,
        strict_c_rows=strict_c_rows,
        english_source_sha256="6" * 64,
        english_jsonl_sha256="7" * 64,
        english_rows=english_rows,
        combined_jsonl_sha256="9" * 64,
        combined_rows=combined_rows,
        preference_inputs=preference_inputs,
        preference_pair_count=preference_pair_count,
        default_preference_posture=default_preference_posture,
    )


def _replace_evolved_capacity_updates(
    observation, *, phase: str, update_count: int,
):
    updates = _normalized_evolved_updates(
        update_count, refinement=phase == "refinement")
    observation[phase]["updates"] = updates
    observation[phase]["update_count"] = update_count
    observation[phase]["updates_sha256"] = _canonical_sha256(updates)


@pytest.mark.parametrize(
    ("posture", "preference_inputs"),
    [
        (
            "prebuilt_manifest_bound",
            [{"role": "default", "sha256": "8" * 64, "pairs": 1}],
        ),
        (
            "materialized_from_evolved_source",
            [{
                "role": "default",
                "sha256": "8" * 64,
                "pairs": 1,
                "manifest_sha256": "a" * 64,
                "manifest_schema_version": 3,
            }],
        ),
        (
            "materialized_from_evolved_source",
            [{"role": "extra", "sha256": "8" * 64, "pairs": 1}],
        ),
        (
            "materialized_from_evolved_source",
            [
                {"role": "default", "sha256": "8" * 64, "pairs": 1},
                {"role": "extra", "sha256": "8" * 64, "pairs": 1},
            ],
        ),
    ],
    ids=[
        "prebuilt-missing-manifest",
        "materialized-with-manifest",
        "extra-only",
        "duplicate-digest",
    ],
)
def test_evolved_producer_rejects_impossible_preference_posture(
    posture, preference_inputs,
):
    with pytest.raises(ValueError, match="Evolved preference"):
        _prepare_evolved_capacity_observation(
            combined_rows=2,
            sft_update_count=1,
            preference_pair_count=len(preference_inputs),
            refinement_update_count=1,
            preference_inputs=preference_inputs,
            default_preference_posture=posture,
        )


@pytest.mark.parametrize(
    ("combined_rows", "sft_update_count"),
    [(4, 1), (5, 2), (5, 1)],
    ids=[
        "exact-full-batch-capacity",
        "exact-partial-batch-capacity",
        "below-capacity",
    ],
)
def test_evolved_producer_accepts_sft_history_within_capacity(
    combined_rows, sft_update_count,
):
    observation = _prepare_evolved_capacity_observation(
        combined_rows=combined_rows,
        sft_update_count=sft_update_count,
        preference_pair_count=0,
        refinement_update_count=0,
    )

    assert observation["sft"]["update_count"] == sft_update_count
    assert observation["sft"]["updates_sha256"] == _canonical_sha256(
        observation["sft"]["updates"])


def test_evolved_producer_rejects_sft_history_over_capacity():
    with pytest.raises(
        ValueError, match="Evolved SFT update_count exceeds input capacity"
    ):
        _prepare_evolved_capacity_observation(
            combined_rows=4,
            sft_update_count=2,
            preference_pair_count=0,
            refinement_update_count=0,
        )


@pytest.mark.parametrize(
    ("preference_pair_count", "refinement_update_count"),
    [(2, 2), (2, 1)],
    ids=["exact-capacity", "below-capacity"],
)
def test_evolved_producer_accepts_refinement_history_within_capacity(
    preference_pair_count, refinement_update_count,
):
    observation = _prepare_evolved_capacity_observation(
        combined_rows=2,
        sft_update_count=1,
        preference_pair_count=preference_pair_count,
        refinement_update_count=refinement_update_count,
    )

    assert observation["refinement"]["update_count"] == (
        refinement_update_count)
    assert observation["refinement"]["updates_sha256"] == _canonical_sha256(
        observation["refinement"]["updates"])


def test_evolved_producer_rejects_refinement_history_over_capacity():
    with pytest.raises(
        ValueError,
        match="Evolved refinement update_count exceeds input capacity",
    ):
        _prepare_evolved_capacity_observation(
            combined_rows=2,
            sft_update_count=1,
            preference_pair_count=1,
            refinement_update_count=2,
        )


@pytest.mark.parametrize("phase", ["sft", "refinement"])
def test_evolved_finalizer_rejects_update_history_over_capacity(phase):
    preference_pair_count = 1 if phase == "refinement" else 0
    observation = _prepare_evolved_capacity_observation(
        combined_rows=4,
        sft_update_count=1,
        preference_pair_count=preference_pair_count,
        refinement_update_count=preference_pair_count,
    )
    _replace_evolved_capacity_updates(
        observation, phase=phase, update_count=2)
    label = "Evolved SFT" if phase == "sft" else "Evolved refinement"

    with pytest.raises(
        ValueError, match=f"{label} update_count exceeds input capacity"
    ):
        tew._finalize_evolved_stage_observation(observation, "f" * 64)


@pytest.mark.parametrize(
    ("target", "value", "message"),
    [
        ("sft_update_count", 0, "Evolved SFT update_count mismatch"),
        ("combined_row_count", 0, "Evolved SFT update_count exceeds input capacity"),
        ("sft_epochs", 2, "Evolved SFT epochs must equal 1"),
        ("sft_batch_size", 8, "Evolved SFT batch size must equal 4"),
        (
            "preference_pair_count",
            0,
            "Evolved refinement update_count exceeds input capacity",
        ),
    ],
)
def test_evolved_finalizer_rechecks_mutated_capacity_geometry(
    target, value, message,
):
    observation = _prepare_evolved_capacity_observation(
        combined_rows=4,
        sft_update_count=1,
        preference_pair_count=1,
        refinement_update_count=1,
    )
    if target == "sft_update_count":
        observation["sft"]["update_count"] = value
    elif target == "combined_row_count":
        observation["inputs"][target] = value
    elif target == "preference_pair_count":
        observation["inputs"][target] = value
    elif target == "sft_epochs":
        observation["sft"]["settings"]["epochs"] = value
    else:
        observation["sft"]["settings"]["batch_size"] = value

    with pytest.raises(ValueError, match=message):
        tew._finalize_evolved_stage_observation(observation, "f" * 64)


@pytest.mark.parametrize("phase", ["sft", "refinement"])
def test_evolved_finalizer_accepts_exact_update_capacity(phase):
    preference_pair_count = 1 if phase == "refinement" else 0
    prepared = _prepare_evolved_capacity_observation(
        combined_rows=4,
        sft_update_count=1,
        preference_pair_count=preference_pair_count,
        refinement_update_count=preference_pair_count,
    )

    observation = tew._finalize_evolved_stage_observation(
        prepared, "f" * 64)

    assert observation[phase]["update_count"] == 1
    assert observation["checkpoint_sha256"] == "f" * 64


def _mutate_evolved_finalizer_intrinsic_observation(observation, case: str):
    sft = observation["sft"]
    refinement = observation["refinement"]
    if case == "stale-sft-updates-digest":
        sft["updates"][0]["loss"] = 0.5
    elif case == "stale-refinement-updates-digest":
        refinement["updates"][0]["loss"] = 0.5
    elif case == "noncontiguous-sft-index":
        sft["updates"][0]["index"] = 1
        sft["updates_sha256"] = _canonical_sha256(sft["updates"])
    elif case == "reserved-sft-metric":
        update = sft["updates"][0]
        update["metrics"]["loss"] = 0.0
        update["metrics_sha256"] = _canonical_sha256(update["metrics"])
        sft["updates_sha256"] = _canonical_sha256(sft["updates"])
    elif case == "wrong-refinement-objective":
        refinement["updates"][0]["objective"] = "orpo"
        refinement["updates_sha256"] = _canonical_sha256(
            refinement["updates"])
    elif case == "disabled-treatment":
        refinement["enabled"] = False
    elif case == "capability-authority":
        observation["capability_authority"] = True
    elif case == "extra-observation-key":
        observation["unexpected"] = False
    else:  # pragma: no cover - parametrization owns the case vocabulary.
        raise AssertionError(case)


@pytest.mark.parametrize(
    ("case", "refinement_enabled", "message"),
    [
        (
            "stale-sft-updates-digest",
            False,
            "Evolved SFT updates digest mismatch",
        ),
        (
            "stale-refinement-updates-digest",
            True,
            "Evolved refinement updates digest mismatch",
        ),
        (
            "noncontiguous-sft-index",
            False,
            "Evolved SFT update indices must be contiguous",
        ),
        ("reserved-sft-metric", False, "reserved metric"),
        (
            "wrong-refinement-objective",
            True,
            "Evolved refinement update 0 objective must be 'dpo'",
        ),
        ("disabled-treatment", True, "Evolved treatment must enable refinement"),
        ("capability-authority", False, "capability_authority=false"),
        (
            "extra-observation-key",
            False,
            "Evolved stage observation keys mismatch",
        ),
    ],
)
def test_evolved_finalizer_rejects_postprepare_intrinsic_drift(
    case, refinement_enabled, message,
):
    preference_pair_count = 1 if refinement_enabled else 0
    observation = _prepare_evolved_capacity_observation(
        combined_rows=4,
        sft_update_count=1,
        preference_pair_count=preference_pair_count,
        refinement_update_count=preference_pair_count,
    )
    _mutate_evolved_finalizer_intrinsic_observation(observation, case)

    with pytest.raises(ValueError, match=message):
        tew._finalize_evolved_stage_observation(observation, "f" * 64)


def test_evolved_nonfinite_sft_history_refuses_before_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()
    trainer.run_synthetic_sft.return_value = [{"loss": float("nan")}]

    with _patched_evolved(paths, trainer) as patched:
        with pytest.raises(ValueError, match="Evolved SFT"):
            tew.main()

    patched.atomic.assert_not_called()
    assert not paths.out.exists()


def test_evolved_nonfinite_refinement_history_refuses_before_checkpoint(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()
    trainer.synthetic_sft_refinement_phase.return_value = [
        {"loss": float("nan"), "objective": "dpo"}]

    with _patched_evolved(paths, trainer) as patched:
        with pytest.raises(ValueError, match="Evolved refinement"):
            tew.main()

    patched.atomic.assert_not_called()
    assert not paths.out.exists()


def test_evolved_default_treatment_refuses_empty_preference_input(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    def _empty_preferences(_source, output, **_kwargs):
        Path(output).write_text("", encoding="utf-8")
        return True

    with _patched_evolved(
            paths, trainer, materializer=_empty_preferences) as patched:
        with pytest.raises(SystemExit, match="requires at least one accepted pair"):
            tew.main()

    trainer.run_synthetic_sft.assert_not_called()
    trainer.synthetic_sft_refinement_phase.assert_not_called()
    patched.atomic.assert_not_called()


def test_evolved_rejects_empty_default_before_training_when_extra_has_pairs(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(_pair("extra")) + "\n", encoding="utf-8")
    trainer = _trainer()

    def _empty_preferences(_source, output, **_kwargs):
        Path(output).write_text("", encoding="utf-8")
        return True

    with _patched_evolved(
        paths,
        trainer,
        extra_paths=(extra,),
        materializer=_empty_preferences,
    ) as patched:
        with pytest.raises(
            ValueError, match="preference input 0 pair count must be positive",
        ):
            tew.main()

    trainer.run_synthetic_sft.assert_not_called()
    trainer.synthetic_sft_refinement_phase.assert_not_called()
    patched.atomic.assert_not_called()
    assert not paths.out.exists()


def test_evolved_validates_preference_posture_before_training(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    with _patched_evolved(paths, trainer) as patched, mock.patch.object(
        tew,
        "validate_evolved_preference_posture",
        side_effect=ValueError("Evolved preference posture contradiction"),
        create=True,
    ) as validate_posture:
        with pytest.raises(
            ValueError, match="Evolved preference posture contradiction",
        ):
            tew.main()

    validate_posture.assert_called_once()
    trainer.run_synthetic_sft.assert_not_called()
    trainer.synthetic_sft_refinement_phase.assert_not_called()
    patched.atomic.assert_not_called()
    assert not paths.out.exists()


def test_combined_path_swap_is_rejected_before_checkpoint_save(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    def _swap_combined(stream, **_kwargs):
        replacement = tmp_path / "combined-replacement.jsonl"
        replacement.write_text(
            json.dumps({"instruction": "poison", "response": "poison"}) + "\n",
            encoding="utf-8")
        os.replace(replacement, tew.DEFAULT_COMBINED_EVOLVED_JSONL)
        assert "c instruction" in stream.read()
        return [{"loss": 0.1}]

    trainer.run_synthetic_sft.side_effect = _swap_combined
    with _patched_evolved(paths, trainer) as patched:
        with pytest.raises(CheckpointMetadataError, match="combined evolved JSONL changed"):
            tew.main()
    patched.atomic.assert_not_called()


def test_preference_path_swap_is_rejected_before_checkpoint_save(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    def _swap_preference(stream, **_kwargs):
        stream.read()
        replacement = tmp_path / "preference-replacement.jsonl"
        replacement.write_text(json.dumps(_pair("poison")) + "\n", encoding="utf-8")
        os.replace(replacement, paths.preference)
        return [{"loss": 0.1}]

    trainer.run_synthetic_sft.side_effect = _swap_preference
    with _patched_evolved(paths, trainer) as patched:
        with pytest.raises(CheckpointMetadataError, match="default preference JSONL changed"):
            tew.main()
    patched.atomic.assert_not_called()


@pytest.mark.parametrize("kind", ["missing", "empty", "mixed_invalid"])
def test_explicit_extra_preference_must_exist_and_emit_pairs(
        kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    extra = tmp_path / "extra.jsonl"
    if kind == "empty":
        extra.write_text("", encoding="utf-8")
    elif kind == "mixed_invalid":
        extra.write_text(
            json.dumps(_pair("valid")) + "\n{malformed\n",
            encoding="utf-8",
        )
    trainer = _trainer()

    with _patched_evolved(paths, trainer, extra_paths=(extra,)) as patched:
        with pytest.raises(SystemExit, match=(
                "missing" if kind == "missing"
                else "invalid" if kind == "mixed_invalid"
                else "emitted 0 accepted")):
            tew.main()
    patched.atomic.assert_not_called()
    if kind == "missing":
        patched.c_loader.assert_not_called()
    else:
        trainer.run_synthetic_sft.assert_not_called()


def test_duplicate_preference_alias_is_rejected_before_loading(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    trainer = _trainer()

    with _patched_evolved(
            paths, trainer, extra_paths=(paths.preference,)) as patched:
        with pytest.raises(CheckpointMetadataError, match="must name distinct files"):
            tew.main()
    patched.c_loader.assert_not_called()
    patched.atomic.assert_not_called()


def test_distinct_preference_paths_with_identical_bytes_are_rejected(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _prepare_paths(tmp_path)
    extra = tmp_path / "copied-preferences.jsonl"
    extra.write_text(
        json.dumps(_pair("default")) + "\n", encoding="utf-8")
    trainer = _trainer()

    with _patched_evolved(paths, trainer, extra_paths=(extra,)) as patched:
        with pytest.raises(
                CheckpointMetadataError, match="must contain distinct bytes"):
            tew.main()
    patched.atomic.assert_not_called()
