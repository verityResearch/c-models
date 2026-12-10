"""Contract tests for the shared milestone-1 producer observation."""

import copy
import re

import pytest
import torch

import milestone1_observation as milestone1_observation_module
from milestone1_observation import (
    MILESTONE1_OBSERVATION_FIELD,
    MILESTONE1_OBSERVATION_SHA256_FIELD,
    MILESTONE1_STAGE_OBSERVATION_SCHEMA,
    MAX_MILESTONE1_METRIC_TENSOR_ELEMENTS,
    MAX_MILESTONE1_SEED,
    canonical_json_sha256,
    finalize_milestone1_stage_observation,
    normalize_milestone1_update,
    prepare_milestone1_stage_observation,
    require_milestone1_seed,
    restore_milestone1_stage_observation,
    validate_milestone1_stage_observation,
)


def _run_config():
    return {
        "stage": "milestone1",
        "mode": "scratch",
        "jsonl_sha256": "1" * 64,
        "tokenizer_sha256": "2" * 64,
        "reasoning_format": "think-v1",
        "seed": 7,
        "epochs": 2,
    }


def _update(
    index=0,
    step=1,
    *,
    epoch=1,
    batch=None,
    learning_rate=2e-4,
    loss=None,
):
    if loss is None:
        loss = torch.tensor(0.25)
    return normalize_milestone1_update(
        {
            "loss": loss,
            "group_counts": torch.tensor([2, 1]),
            "active": True,
        },
        index=index,
        epoch=epoch,
        batch=index + 1 if batch is None else batch,
        source_batch_index=index,
        step=step,
        learning_rate=learning_rate,
    )


def _segment():
    return {
        "kind": "fresh",
        "start_epoch": 0,
        "end_epoch": 1,
        "start_step": 0,
        "end_step": 1,
        "update_start_index": 0,
        "update_end_index": 1,
        "runtime": {
            "device": "cpu",
            "python_version": "3.12.0",
            "torch_version": "test",
            "deterministic_algorithms": False,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
        },
    }


def _prepared():
    return prepare_milestone1_stage_observation(
        producer="train_scaled",
        updates=[_update()],
        segments=[_segment()],
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
        reasoning_format="think-v1",
        initialization={
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        execution={
            "seed": 7,
            "python_random_seed": 7,
            "numpy_random_seed": 7,
            "torch_seed": 7,
            "cuda_seed_all": 7,
            "epochs": 2,
            "batch_size": 2,
        },
        settings={
            "optimizer": {"name": "AdamW", "learning_rate": 2e-4},
            "loss": {"name": "SFTGOLoss"},
        },
        run_config=_run_config(),
    )


_MILESTONE_SOURCE_SEED_TARGETS = (
    pytest.param("run_config", "seed", id="run-config-seed"),
    pytest.param(
        "execution", "python_random_seed", id="python-random-seed"),
    pytest.param(
        "execution", "numpy_random_seed", id="numpy-random-seed"),
    pytest.param("execution", "torch_seed", id="torch-seed"),
    pytest.param("execution", "cuda_seed_all", id="cuda-seed-all"),
)
_MILESTONE_SOURCE_SEED_BAD_VALUES = (
    pytest.param(False, id="bool-false"),
    pytest.param(0.0, id="float-zero"),
)
_MILESTONE_SOURCE_SEED_PRODUCERS = (
    pytest.param("train_synthetic_weights", id="synthetic"),
    pytest.param("train_scaled", id="scaled"),
)
_MILESTONE_DATA_ORDER_SHUFFLE_SEED_TARGETS = (
    pytest.param("execution", id="execution"),
    pytest.param("settings", id="settings-data-order"),
)
_MILESTONE_DATA_ORDER_SHUFFLE_SEED_BAD_VALUES = (
    pytest.param(False, id="bool-false"),
    pytest.param(0.0, id="float-zero"),
    pytest.param(1, id="integer-one"),
)
_MILESTONE_CUDNN_HOSTILE_POSTURES = (
    pytest.param("cudnn_benchmark", True, id="benchmark-true"),
    pytest.param("cudnn_deterministic", False, id="deterministic-false"),
)
_MILESTONE_DETERMINISTIC_ALLOWED_POSTURES = (
    pytest.param(False, False, id="not-requested-disabled"),
    pytest.param(False, True, id="ambient-enabled"),
    pytest.param(True, True, id="requested-enabled"),
)
_MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES = (
    pytest.param("synthetic-future", id="synthetic-future"),
    pytest.param("scaled-early-cut", id="scaled-early-cut"),
    pytest.param("scaled-late-cut", id="scaled-late-cut"),
)
_MILESTONE_SEGMENT_EPOCH_SEQUENCE_WITNESSES = (
    pytest.param("scaled-omitted-epoch", id="scaled-omitted-epoch"),
    pytest.param("scaled-reordered-epoch", id="scaled-reordered-epoch"),
)
_MILESTONE_SEGMENT_EPOCH_CONTROLS = (
    pytest.param("synthetic", id="synthetic"),
    pytest.param("scaled-cross-epoch", id="scaled-cross-epoch"),
    pytest.param("scaled-resume", id="scaled-resume"),
)
_MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES = (
    pytest.param(0.0, id="zero"),
    pytest.param(-2e-4, id="negative"),
    pytest.param(0.125, id="positive-drift"),
)
_MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES = (
    pytest.param("batch-shift", id="batch-shift"),
    pytest.param("batch-duplicate", id="batch-duplicate"),
    pytest.param("batch-skip", id="batch-skip"),
    pytest.param("source-shift", id="source-shift"),
    pytest.param("source-duplicate", id="source-duplicate"),
    pytest.param("source-skip", id="source-skip"),
    pytest.param("source-reordered", id="source-reordered"),
    pytest.param("batch-bool", id="batch-bool"),
    pytest.param("batch-float", id="batch-float"),
    pytest.param("source-bool", id="source-bool"),
    pytest.param("source-float", id="source-float"),
)
_MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES = (
    pytest.param("single-segment-two-epoch", id="two-epoch"),
    pytest.param("synthetic-resume-segment", id="resume-segment"),
)


def _milestone_source_seed_type_match(scope, field):
    return re.escape(
        f"milestone-1 source seed {scope}.{field} must be an integer")


def _milestone_data_order_shuffle_seed_match(target):
    field = (
        "execution.shuffle_seed"
        if target == "execution"
        else "settings.data_order.shuffle_seed"
    )
    return re.escape(
        f"milestone-1 synthetic {field} must be the non-boolean integer 0")


def _milestone_data_order_shuffle_seed_missing_match(target):
    field = (
        "execution.shuffle_seed"
        if target == "execution"
        else "settings.data_order.shuffle_seed"
    )
    return re.escape(f"milestone-1 synthetic {field} is required")


def _milestone_cudnn_posture_match(field):
    expected = "false" if field == "cudnn_benchmark" else "true"
    return re.escape(f"{field} must be {expected}")


def _milestone_deterministic_implication_match():
    return re.escape(
        "requested deterministic algorithms require "
        "deterministic_algorithms=true")


def _milestone_segment_epoch_ownership_match():
    return r"milestone-1 segment \d+ update epochs must cover exactly"


def _milestone_synthetic_update_learning_rate_match():
    return (
        r"milestone-1 synthetic update \d+ learning rate must equal "
        r"0\.0002"
    )


def _milestone_synthetic_update_coordinate_match(witness):
    if witness in {"batch-bool", "batch-float"}:
        return r"update(?: \d+)? batch must be an integer"
    if witness in {"source-bool", "source-float"}:
        return r"source[_ ]batch[_ ]index must be an integer"
    return r"milestone-1 synthetic update \d+ coordinates must match list position"


def _milestone_synthetic_segment_topology_match():
    return r"milestone-1 synthetic observation requires exactly one fresh 0->1 segment"


def _milestone_synthetic_initialization_match():
    return re.escape(
        "milestone-1 synthetic initialization must be scratch with null "
        "parent digests")


def _milestone_synthetic_run_config_mode_match():
    return re.escape(
        "milestone-1 synthetic run_config mode must be 'scratch'")


def _milestone_data_order_shuffle_seed_prepare_kwargs(source_seed=0):
    run_config = _run_config()
    run_config["seed"] = source_seed
    runtime = {
        "device": "cpu",
        "python_version": "3.12.0",
        "torch_version": "test",
        "requested_deterministic_algorithms": False,
        "deterministic_algorithms": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }
    segment = _segment()
    segment["runtime"] = runtime
    return {
        "producer": "train_synthetic_weights",
        "updates": [_update()],
        "segments": [segment],
        "tokenizer_sha256": "2" * 64,
        "training_jsonl_sha256": "1" * 64,
        "reasoning_format": "think-v1",
        "initialization": {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        "execution": {
            "seed": source_seed,
            "python_random_seed": source_seed,
            "numpy_random_seed": source_seed,
            "torch_seed": source_seed,
            "cuda_seed_all": source_seed,
            "epochs": 1,
            "batch_size": 2,
            "seq_len": 128,
            "shuffle_seed": 0,
            "allow_truncation": False,
            **runtime,
        },
        "settings": {
            "data_order": {
                "mode": "deterministic_pre_batch_shuffle",
                "shuffle_seed": 0,
            },
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 2e-4,
                "constructor_defaults_bound_by_torch_version": True,
                "scheduler": None,
            },
            "loss": {
                "name": "SFTGOLoss",
                "alpha": 0.5,
                "num_groups": 4,
                "doxastele_alpha": 0.3,
                "alpha_diff": 0.0,
                "sync_metrics": False,
                "gradient_clip_norm": 1.0,
                "response_only_labels": True,
            },
            "precision": {"autocast": False},
        },
        "run_config": run_config,
    }


def _set_milestone_data_order_shuffle_seed(container, target, value):
    if target == "execution":
        container["execution"]["shuffle_seed"] = value
        return
    assert target == "settings"
    container["settings"]["data_order"]["shuffle_seed"] = value


def _remove_milestone_data_order_shuffle_seed(container, target):
    if target == "execution":
        del container["execution"]["shuffle_seed"]
        return
    assert target == "settings"
    del container["settings"]["data_order"]["shuffle_seed"]


def _assert_milestone_data_order_shuffle_seed_types(container):
    execution_value = container["execution"]["shuffle_seed"]
    settings_value = container["settings"]["data_order"]["shuffle_seed"]
    assert type(execution_value) is int
    assert execution_value == 0
    assert type(settings_value) is int
    assert settings_value == 0


def _milestone_data_order_shuffle_seed_complete_observation(
    target, value, *, source_seed=0,
):
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs(source_seed)
    prepared = prepare_milestone1_stage_observation(**kwargs)
    observation = finalize_milestone1_stage_observation(
        prepared, "3" * 64)
    observation = copy.deepcopy(observation)
    _set_milestone_data_order_shuffle_seed(observation, target, value)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)

    installed_value = (
        observation["execution"]["shuffle_seed"]
        if target == "execution"
        else observation["settings"]["data_order"]["shuffle_seed"]
    )
    digest_payload = dict(observation)
    intrinsic_digest = digest_payload.pop("observation_sha256")
    assert type(installed_value) is type(value)
    assert installed_value == value
    assert intrinsic_digest == canonical_json_sha256(digest_payload)
    return observation


def _milestone_source_seed_prepare_kwargs(producer):
    run_config = _run_config()
    run_config["seed"] = 0
    execution = {
        "seed": 0,
        "python_random_seed": 0,
        "numpy_random_seed": 0,
        "torch_seed": 0,
        "cuda_seed_all": 0,
        "epochs": 1,
        "batch_size": 2,
    }
    settings = {"optimizer": {"name": "AdamW"}}
    if producer == "train_synthetic_weights":
        execution["shuffle_seed"] = 0
        execution["cudnn_benchmark"] = False
        execution["cudnn_deterministic"] = True
        settings["data_order"] = {
            "mode": "deterministic_pre_batch_shuffle",
            "shuffle_seed": 0,
        }
    return {
        "producer": producer,
        "updates": [_update()],
        "segments": [_segment()],
        "tokenizer_sha256": "2" * 64,
        "training_jsonl_sha256": "1" * 64,
        "reasoning_format": "think-v1",
        "initialization": {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        },
        "execution": execution,
        "settings": settings,
        "run_config": run_config,
    }


def _milestone_cudnn_prepare_kwargs(producer):
    kwargs = _milestone_source_seed_prepare_kwargs(producer)
    if producer == "train_synthetic_weights":
        return kwargs
    first = _segment()
    second = copy.deepcopy(first)
    second.update({
        "kind": "resume",
        "start_epoch": 1,
        "end_epoch": 2,
        "start_step": 1,
        "end_step": 2,
        "update_start_index": 1,
        "update_end_index": 2,
    })
    kwargs["updates"] = [
        _update(),
        _update(index=1, step=2, epoch=2, batch=1),
    ]
    kwargs["segments"] = [first, second]
    return kwargs


def _milestone_segment_epoch_prepare_kwargs(producer):
    kwargs = _milestone_cudnn_prepare_kwargs(producer)
    if producer == "train_synthetic_weights":
        return kwargs
    runtime = copy.deepcopy(kwargs["segments"][0]["runtime"])
    kwargs["updates"] = [
        _update(index=0, step=1, epoch=1, batch=1),
        _update(index=1, step=2, epoch=1, batch=2),
        _update(index=2, step=3, epoch=2, batch=1),
        _update(index=3, step=4, epoch=2, batch=2),
    ]
    kwargs["segments"] = [
        {
            "kind": "fresh",
            "start_epoch": 0,
            "end_epoch": 1,
            "start_step": 0,
            "end_step": 2,
            "update_start_index": 0,
            "update_end_index": 2,
            "runtime": copy.deepcopy(runtime),
        },
        {
            "kind": "resume",
            "start_epoch": 1,
            "end_epoch": 2,
            "start_step": 2,
            "end_step": 4,
            "update_start_index": 2,
            "update_end_index": 4,
            "runtime": copy.deepcopy(runtime),
        },
    ]
    return kwargs


def _milestone_segment_epoch_sequence_prepare_kwargs(witness):
    kwargs = _milestone_segment_epoch_prepare_kwargs("train_scaled")
    epochs = {
        "scaled-omitted-epoch": [1, 3],
        "scaled-reordered-epoch": [1, 2, 1, 3],
    }[witness]
    batch_counts = {}
    kwargs["updates"] = []
    for index, epoch in enumerate(epochs):
        batch_counts[epoch] = batch_counts.get(epoch, 0) + 1
        kwargs["updates"].append(_update(
            index=index,
            step=index + 1,
            epoch=epoch,
            batch=batch_counts[epoch],
        ))
    segment = copy.deepcopy(kwargs["segments"][0])
    segment.update({
        "end_epoch": 3,
        "end_step": len(epochs),
        "update_end_index": len(epochs),
    })
    kwargs["segments"] = [segment]
    kwargs["run_config"]["epochs"] = 3
    kwargs["execution"]["epochs"] = 3
    return kwargs


def _set_milestone_segment_epoch_witness(container, witness):
    if witness == "synthetic-future":
        assert container["producer"] == "train_synthetic_weights"
        container["updates"][0]["epoch"] = 2
        return
    assert container["producer"] == "train_scaled"
    cut = 1 if witness == "scaled-early-cut" else 3
    assert witness in {"scaled-early-cut", "scaled-late-cut"}
    container["segments"][0]["end_step"] = cut
    container["segments"][0]["update_end_index"] = cut
    container["segments"][1]["start_step"] = cut
    container["segments"][1]["update_start_index"] = cut


def _milestone_segment_epoch_complete_observation(witness):
    producer = (
        "train_synthetic_weights"
        if witness == "synthetic-future"
        else "train_scaled"
    )
    kwargs = _milestone_segment_epoch_prepare_kwargs(producer)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _set_milestone_segment_epoch_witness(observation, witness)
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_segment_epoch_restore_run_config(witness):
    kwargs, observation = _milestone_segment_epoch_complete_observation(
        witness)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return kwargs["producer"], run_config


def _milestone_segment_epoch_control_kwargs(control):
    if control == "synthetic":
        return _milestone_segment_epoch_prepare_kwargs(
            "train_synthetic_weights")
    kwargs = _milestone_segment_epoch_prepare_kwargs("train_scaled")
    if control == "scaled-cross-epoch":
        merged = copy.deepcopy(kwargs["segments"][0])
        merged.update({
            "end_epoch": 2,
            "end_step": 4,
            "update_end_index": 4,
        })
        kwargs["segments"] = [merged]
    else:
        assert control == "scaled-resume"
        kwargs["updates"].extend([
            _update(index=4, step=5, epoch=3, batch=1),
            _update(index=5, step=6, epoch=3, batch=2),
        ])
        kwargs["segments"][1]["end_epoch"] = 3
        kwargs["segments"][1]["end_step"] = 6
        kwargs["segments"][1]["update_end_index"] = 6
        kwargs["run_config"]["epochs"] = 3
        kwargs["execution"]["epochs"] = 3
    return kwargs


def _milestone_synthetic_update_learning_rate_prepare_kwargs(learning_rate):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    kwargs["updates"] = [_update(learning_rate=learning_rate)]
    return kwargs


def _milestone_synthetic_update_learning_rate_complete_observation(
    learning_rate,
):
    kwargs = _milestone_synthetic_update_learning_rate_prepare_kwargs(2e-4)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    observation["updates"][0]["learning_rate"] = learning_rate
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_synthetic_update_learning_rate_restore_run_config(
    learning_rate,
):
    kwargs, observation = (
        _milestone_synthetic_update_learning_rate_complete_observation(
            learning_rate))
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _extend_milestone_synthetic_update_coordinates(container):
    assert container["producer"] == "train_synthetic_weights"
    container["updates"].append(
        _update(index=1, step=2, epoch=1, batch=2))
    container["segments"][0].update({
        "end_step": 2,
        "update_end_index": 2,
    })
    if "update_count" in container:
        container["update_count"] = len(container["updates"])
        container["updates_sha256"] = canonical_json_sha256(
            container["updates"])


def _set_milestone_synthetic_update_coordinate_witness(container, witness):
    first, second = container["updates"]
    if witness == "batch-shift":
        first["batch"] = 2
    elif witness == "batch-duplicate":
        second["batch"] = 1
    elif witness == "batch-skip":
        second["batch"] = 3
    elif witness == "source-shift":
        first["source_batch_index"] = 1
    elif witness == "source-duplicate":
        second["source_batch_index"] = 0
    elif witness == "source-skip":
        second["source_batch_index"] = 2
    elif witness == "batch-bool":
        first["batch"] = False
    elif witness == "batch-float":
        first["batch"] = 1.0
    elif witness == "source-bool":
        first["source_batch_index"] = False
    elif witness == "source-float":
        first["source_batch_index"] = 0.0
    else:
        assert witness == "source-reordered"
        first["source_batch_index"] = 1
        second["source_batch_index"] = 0
    if "updates_sha256" in container:
        container["updates_sha256"] = canonical_json_sha256(
            container["updates"])


def _milestone_synthetic_update_coordinate_prepare_kwargs(witness=None):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    _extend_milestone_synthetic_update_coordinates(kwargs)
    if witness is not None:
        _set_milestone_synthetic_update_coordinate_witness(kwargs, witness)
    return kwargs


def _milestone_synthetic_update_coordinate_complete_observation(witness):
    kwargs = _milestone_synthetic_update_coordinate_prepare_kwargs()
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _set_milestone_synthetic_update_coordinate_witness(observation, witness)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_synthetic_update_coordinate_restore_run_config(witness):
    kwargs, observation = (
        _milestone_synthetic_update_coordinate_complete_observation(witness))
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _extend_milestone_synthetic_segment_topology(container, witness):
    assert container["producer"] == "train_synthetic_weights"
    container["updates"].append(
        _update(index=1, step=2, epoch=2, batch=2))
    if "update_count" in container:
        container["update_count"] = len(container["updates"])
        container["updates_sha256"] = canonical_json_sha256(
            container["updates"])
    if witness == "single-segment-two-epoch":
        container["segments"][0].update({
            "end_epoch": 2,
            "end_step": 2,
            "update_end_index": 2,
        })
        return
    assert witness == "synthetic-resume-segment"
    container["segments"].append({
        "kind": "resume",
        "start_epoch": 1,
        "end_epoch": 2,
        "start_step": 1,
        "end_step": 2,
        "update_start_index": 1,
        "update_end_index": 2,
        "runtime": copy.deepcopy(container["segments"][0]["runtime"]),
    })


def _milestone_synthetic_segment_topology_prepare_kwargs(witness):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    _extend_milestone_synthetic_segment_topology(kwargs, witness)
    return kwargs


def _milestone_synthetic_segment_topology_complete_observation(witness):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _extend_milestone_synthetic_segment_topology(observation, witness)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_synthetic_segment_topology_restore_run_config(witness):
    kwargs, observation = (
        _milestone_synthetic_segment_topology_complete_observation(witness))
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _synthetic_warm_start_initialization():
    return {
        "mode": "warm_start",
        "checkpoint_sha256": "4" * 64,
        "sidecar_sha256": "5" * 64,
    }


def _milestone_synthetic_initialization_prepare_kwargs(witness):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    kwargs["run_config"]["mode"] = "warm_start"
    if witness == "coherent-warm-start":
        kwargs["initialization"] = _synthetic_warm_start_initialization()
    else:
        assert witness == "run-config-warm-only"
    return kwargs


def _milestone_synthetic_initialization_complete_observation(witness):
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    kwargs["run_config"]["mode"] = "warm_start"
    if witness == "coherent-warm-start":
        observation["initialization"] = (
            _synthetic_warm_start_initialization())
    else:
        assert witness == "run-config-warm-only"
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        kwargs["run_config"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_synthetic_initialization_restore_run_config(witness):
    kwargs, observation = (
        _milestone_synthetic_initialization_complete_observation(witness))
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _milestone_update_loss_prepare_kwargs(producer, loss):
    kwargs = _milestone_source_seed_prepare_kwargs(producer)
    kwargs["updates"][0]["loss"] = loss
    return kwargs


def _milestone_update_loss_complete_observation(producer, loss):
    kwargs = _milestone_source_seed_prepare_kwargs(producer)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    observation["updates"][0]["loss"] = loss
    observation["updates_sha256"] = canonical_json_sha256(
        observation["updates"])
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_update_loss_restore_run_config(producer, loss):
    kwargs, observation = _milestone_update_loss_complete_observation(
        producer, loss)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _set_milestone_cudnn_posture(container, field, value):
    producer = container["producer"]
    if producer == "train_synthetic_weights":
        container["execution"][field] = value
    for segment in container["segments"]:
        segment["runtime"][field] = value


def _milestone_cudnn_complete_observation(producer, field, value):
    kwargs = _milestone_cudnn_prepare_kwargs(producer)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _set_milestone_cudnn_posture(observation, field, value)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_cudnn_restore_run_config(producer, field, value):
    kwargs, observation = _milestone_cudnn_complete_observation(
        producer, field, value)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _milestone_synthetic_execution_cudnn_complete_observation(
    field, value,
):
    kwargs = _milestone_cudnn_prepare_kwargs("train_synthetic_weights")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    observation["execution"][field] = value
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _set_milestone_deterministic_posture(
    container, requested, actual,
):
    run_config = container.get("run_config")
    if run_config is not None:
        run_config["deterministic_algorithms"] = requested
    if container["producer"] == "train_synthetic_weights":
        container["execution"][
            "requested_deterministic_algorithms"] = requested
        container["execution"]["deterministic_algorithms"] = actual
    for segment in container["segments"]:
        segment["runtime"][
            "requested_deterministic_algorithms"] = requested
        segment["runtime"]["deterministic_algorithms"] = actual


def _milestone_deterministic_prepare_kwargs(
    producer, requested, actual,
):
    kwargs = _milestone_cudnn_prepare_kwargs(producer)
    _set_milestone_deterministic_posture(kwargs, requested, actual)
    return kwargs


def _milestone_deterministic_complete_observation(producer):
    kwargs = _milestone_deterministic_prepare_kwargs(producer, True, True)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _set_milestone_deterministic_posture(observation, True, False)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _milestone_deterministic_restore_run_config(producer):
    kwargs, observation = _milestone_deterministic_complete_observation(
        producer)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    return run_config


def _milestone_synthetic_execution_deterministic_complete_observation():
    kwargs = _milestone_deterministic_prepare_kwargs(
        "train_synthetic_weights", True, True)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    observation["execution"]["deterministic_algorithms"] = False
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    return kwargs, observation


def _set_milestone_source_seed_value(
    run_config, observation_or_execution, scope, field, value,
):
    if scope == "run_config":
        run_config[field] = value
        return
    assert scope == "execution"
    execution = observation_or_execution.get(
        "execution", observation_or_execution)
    execution[field] = value


def _assert_milestone_source_seed_types(run_config, observation):
    assert type(run_config["seed"]) is int
    assert run_config["seed"] == 0
    for field in (
        "python_random_seed",
        "numpy_random_seed",
        "torch_seed",
        "cuda_seed_all",
    ):
        assert type(observation["execution"][field]) is int
        assert observation["execution"][field] == 0


def _assert_milestone_source_seed_digest_preconditions(run_config):
    observation = run_config[MILESTONE1_OBSERVATION_FIELD]
    observation_payload = dict(observation)
    intrinsic_digest = observation_payload.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)

    assert intrinsic_digest == canonical_json_sha256(observation_payload)
    assert run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] == intrinsic_digest
    assert observation["producer_run_config_sha256"] == (
        canonical_json_sha256(observation_free_run_config)
    )


def _milestone_source_seed_restore_run_config(scope, field, value):
    kwargs = _milestone_source_seed_prepare_kwargs("train_scaled")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    observation = copy.deepcopy(observation)
    _set_milestone_source_seed_value(
        run_config, observation, scope, field, value)
    observation.pop("observation_sha256")
    observation_free_run_config = dict(run_config)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    observation_free_run_config.pop(MILESTONE1_OBSERVATION_SHA256_FIELD)
    observation["producer_run_config_sha256"] = canonical_json_sha256(
        observation_free_run_config)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    _assert_milestone_source_seed_digest_preconditions(run_config)
    return run_config


def test_milestone1_numpy_seed_words_preserve_full_source_domain():
    derive = getattr(
        milestone1_observation_module, "milestone1_numpy_seed_words", None)

    assert callable(derive)
    assert require_milestone1_seed(MAX_MILESTONE1_SEED) == (
        MAX_MILESTONE1_SEED)
    assert derive(0) == [0]
    assert derive(2**32 - 1) == [2**32 - 1]
    assert derive(2**32) == [0, 1]
    assert derive(MAX_MILESTONE1_SEED) == [2**32 - 1, 2**32 - 1]


def test_milestone1_observation_is_exact_hash_replayable():
    prepared = _prepared()
    observation = finalize_milestone1_stage_observation(
        prepared, "3" * 64)

    assert observation["schema"] == MILESTONE1_STAGE_OBSERVATION_SCHEMA
    assert observation["stage"] == "milestone1"
    assert observation["producer"] == "train_scaled"
    assert observation["checkpoint_sha256"] == "3" * 64
    assert observation["update_count"] == 1
    assert observation["updates_sha256"] == canonical_json_sha256(
        observation["updates"])
    payload = dict(observation)
    digest = payload.pop("observation_sha256")
    assert digest == canonical_json_sha256(payload)
    assert observation["raw_training_rows_recorded"] is False
    assert observation["independent_receipt"] is False
    assert observation["training_process_attested"] is False
    assert observation["corpus_causality_attested"] is False
    assert observation["capability_authority"] is False
    assert observation["promotion_authority"] is False


def test_restore_requires_bound_observation_and_returns_detached_value():
    observation = finalize_milestone1_stage_observation(
        _prepared(), "3" * 64)
    run_config = _run_config()
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_scaled",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    assert restored == observation
    assert restored is not observation
    restored["updates"][0]["loss"] = 99.0
    assert observation["updates"][0]["loss"] != 99.0


@pytest.mark.parametrize("mutation", ["missing", "outer_digest", "checkpoint", "update_index"])
def test_restore_rejects_missing_or_tampered_observation(mutation):
    observation = finalize_milestone1_stage_observation(
        _prepared(), "3" * 64)
    run_config = _run_config()
    run_config[MILESTONE1_OBSERVATION_FIELD] = copy.deepcopy(observation)
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]
    if mutation == "missing":
        run_config.pop(MILESTONE1_OBSERVATION_FIELD)
    elif mutation == "outer_digest":
        run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = "4" * 64
    elif mutation == "checkpoint":
        run_config[MILESTONE1_OBSERVATION_FIELD]["checkpoint_sha256"] = "4" * 64
    else:
        run_config[MILESTONE1_OBSERVATION_FIELD]["updates"][0]["index"] = 9

    with pytest.raises(ValueError):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_scaled",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_prepare_rejects_hostile_value(
    producer,
    field,
    bad_value,
):
    kwargs = _milestone_cudnn_prepare_kwargs(producer)
    _set_milestone_cudnn_posture(kwargs, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_finalize_rejects_hostile_value(
    producer,
    field,
    bad_value,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_cudnn_prepare_kwargs(producer))
    _set_milestone_cudnn_posture(prepared, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_standalone_rejects_rehashed_hostile_value(
    producer,
    field,
    bad_value,
):
    _kwargs, observation = _milestone_cudnn_complete_observation(
        producer, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_restore_rejects_rehashed_hostile_value(
    producer,
    field,
    bad_value,
):
    run_config = _milestone_cudnn_restore_run_config(
        producer, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer=producer,
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_prepare_rejects_synthetic_execution_only(
    field,
    bad_value,
):
    kwargs = _milestone_cudnn_prepare_kwargs("train_synthetic_weights")
    kwargs["execution"][field] = bad_value

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_finalize_rejects_synthetic_execution_only(
    field,
    bad_value,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_cudnn_prepare_kwargs("train_synthetic_weights"))
    prepared["execution"][field] = bad_value

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_standalone_rejects_synthetic_execution_only(
    field,
    bad_value,
):
    _kwargs, observation = (
        _milestone_synthetic_execution_cudnn_complete_observation(
            field, bad_value)
    )

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_restore_rejects_synthetic_execution_only(
    field,
    bad_value,
):
    kwargs, observation = (
        _milestone_synthetic_execution_cudnn_complete_observation(
            field, bad_value)
    )
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


@pytest.mark.parametrize(
    ("field", "bad_value"), _MILESTONE_CUDNN_HOSTILE_POSTURES)
def test_milestone_cudnn_posture_checks_every_scaled_resume_segment(
    field,
    bad_value,
):
    kwargs = _milestone_cudnn_prepare_kwargs("train_scaled")
    kwargs["segments"][-1]["runtime"][field] = bad_value
    assert kwargs["segments"][0]["runtime"][field] is not bad_value

    with pytest.raises(
        ValueError, match=_milestone_cudnn_posture_match(field),
    ):
        prepare_milestone1_stage_observation(**kwargs)


def test_milestone_cudnn_posture_accepts_canonical_scaled_multisegment_evidence():
    producer = "train_scaled"
    kwargs = _milestone_cudnn_prepare_kwargs(producer)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer=producer,
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        assert len(candidate["segments"]) == 2
        assert all(
            segment["runtime"]["cudnn_benchmark"] is False
            and segment["runtime"]["cudnn_deterministic"] is True
            for segment in candidate["segments"]
        )


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
def test_milestone_deterministic_implication_prepare_rejects_true_false(
    producer,
):
    kwargs = _milestone_deterministic_prepare_kwargs(
        producer, True, False)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
def test_milestone_deterministic_implication_finalize_rejects_true_false(
    producer,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_deterministic_prepare_kwargs(producer, True, True))
    _set_milestone_deterministic_posture(prepared, True, False)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
def test_milestone_deterministic_implication_standalone_rejects_true_false(
    producer,
):
    _kwargs, observation = _milestone_deterministic_complete_observation(
        producer)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
def test_milestone_deterministic_implication_restore_rejects_true_false(
    producer,
):
    run_config = _milestone_deterministic_restore_run_config(producer)

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer=producer,
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_deterministic_implication_prepare_rejects_synthetic_execution_only():
    kwargs = _milestone_deterministic_prepare_kwargs(
        "train_synthetic_weights", True, True)
    kwargs["execution"]["deterministic_algorithms"] = False

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


def test_milestone_deterministic_implication_finalize_rejects_synthetic_execution_only():
    prepared = prepare_milestone1_stage_observation(
        **_milestone_deterministic_prepare_kwargs(
            "train_synthetic_weights", True, True))
    prepared["execution"]["deterministic_algorithms"] = False

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


def test_milestone_deterministic_implication_standalone_rejects_synthetic_execution_only():
    _kwargs, observation = (
        _milestone_synthetic_execution_deterministic_complete_observation())

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        validate_milestone1_stage_observation(observation)


def test_milestone_deterministic_implication_restore_rejects_synthetic_execution_only():
    kwargs, observation = (
        _milestone_synthetic_execution_deterministic_complete_observation())
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_deterministic_implication_checks_every_scaled_resume_segment():
    kwargs = _milestone_deterministic_prepare_kwargs(
        "train_scaled", True, True)
    kwargs["segments"][-1]["runtime"]["deterministic_algorithms"] = False
    assert kwargs["segments"][0]["runtime"][
        "deterministic_algorithms"] is True

    with pytest.raises(
        ValueError, match=_milestone_deterministic_implication_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("requested", "actual"), _MILESTONE_DETERMINISTIC_ALLOWED_POSTURES)
def test_milestone_deterministic_implication_accepts_reachable_postures(
    requested,
    actual,
    producer,
):
    kwargs = _milestone_deterministic_prepare_kwargs(
        producer, requested, actual)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer=producer,
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        if producer == "train_synthetic_weights":
            assert candidate["execution"][
                "requested_deterministic_algorithms"] is requested
            assert candidate["execution"][
                "deterministic_algorithms"] is actual
        assert all(
            segment["runtime"][
                "requested_deterministic_algorithms"] is requested
            and segment["runtime"]["deterministic_algorithms"] is actual
            for segment in candidate["segments"]
        )


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_prepare_rejects_hostile_witness(
    witness,
):
    producer = (
        "train_synthetic_weights"
        if witness == "synthetic-future"
        else "train_scaled"
    )
    kwargs = _milestone_segment_epoch_prepare_kwargs(producer)
    _set_milestone_segment_epoch_witness(kwargs, witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_SEQUENCE_WITNESSES)
def test_milestone_segment_epoch_ownership_prepare_rejects_bad_epoch_sequence(
    witness,
):
    kwargs = _milestone_segment_epoch_sequence_prepare_kwargs(witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_finalize_rejects_hostile_witness(
    witness,
):
    producer = (
        "train_synthetic_weights"
        if witness == "synthetic-future"
        else "train_scaled"
    )
    prepared = prepare_milestone1_stage_observation(
        **_milestone_segment_epoch_prepare_kwargs(producer))
    _set_milestone_segment_epoch_witness(prepared, witness)
    prepared["updates_sha256"] = canonical_json_sha256(
        prepared["updates"])

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_standalone_rejects_hostile_witness(
    witness,
):
    _kwargs, observation = _milestone_segment_epoch_complete_observation(
        witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SEGMENT_EPOCH_HOSTILE_WITNESSES)
def test_milestone_segment_epoch_ownership_restore_rejects_hostile_witness(
    witness,
):
    producer, run_config = _milestone_segment_epoch_restore_run_config(
        witness)

    with pytest.raises(
        ValueError, match=_milestone_segment_epoch_ownership_match(),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer=producer,
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


@pytest.mark.parametrize("control", _MILESTONE_SEGMENT_EPOCH_CONTROLS)
def test_milestone_segment_epoch_ownership_accepts_reachable_controls(
    control,
):
    kwargs = _milestone_segment_epoch_control_kwargs(control)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer=kwargs["producer"],
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        for segment in candidate["segments"]:
            observed_epochs = []
            for update in candidate["updates"][
                segment["update_start_index"]:segment["update_end_index"]
            ]:
                if not observed_epochs or update["epoch"] != observed_epochs[-1]:
                    observed_epochs.append(update["epoch"])
            assert observed_epochs == list(range(
                segment["start_epoch"] + 1, segment["end_epoch"] + 1))


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_prepare_rejects_drift(
    learning_rate,
):
    kwargs = _milestone_synthetic_update_learning_rate_prepare_kwargs(
        learning_rate)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_finalize_rejects_drift(
    learning_rate,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_synthetic_update_learning_rate_prepare_kwargs(2e-4))
    prepared["updates"][0]["learning_rate"] = learning_rate
    prepared["updates_sha256"] = canonical_json_sha256(
        prepared["updates"])

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_standalone_rejects_drift(
    learning_rate,
):
    _kwargs, observation = (
        _milestone_synthetic_update_learning_rate_complete_observation(
            learning_rate))

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "learning_rate", _MILESTONE_SYNTHETIC_UPDATE_LEARNING_RATE_BAD_VALUES)
def test_milestone_synthetic_update_learning_rate_restore_rejects_drift(
    learning_rate,
):
    run_config = (
        _milestone_synthetic_update_learning_rate_restore_run_config(
            learning_rate))

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_learning_rate_match(),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_synthetic_update_learning_rate_accepts_canonical_value():
    kwargs = _milestone_synthetic_update_learning_rate_prepare_kwargs(2e-4)
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_synthetic_weights",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    assert clean["updates"][0]["learning_rate"] == 2e-4
    assert restored["updates"][0]["learning_rate"] == 2e-4


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_prepare_rejects_hostile_witness(
    witness,
):
    kwargs = _milestone_synthetic_update_coordinate_prepare_kwargs(witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_finalize_rejects_hostile_witness(
    witness,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_synthetic_update_coordinate_prepare_kwargs())
    _set_milestone_synthetic_update_coordinate_witness(prepared, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_standalone_rejects_hostile_witness(
    witness,
):
    _kwargs, observation = (
        _milestone_synthetic_update_coordinate_complete_observation(witness))

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_UPDATE_COORDINATE_HOSTILE_WITNESSES)
def test_milestone_synthetic_update_coordinate_restore_rejects_hostile_witness(
    witness,
):
    run_config = _milestone_synthetic_update_coordinate_restore_run_config(
        witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_update_coordinate_match(witness),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_synthetic_update_coordinate_accepts_canonical_multi_update():
    kwargs = _milestone_synthetic_update_coordinate_prepare_kwargs()
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_synthetic_weights",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        assert [
            (update["batch"], update["source_batch_index"])
            for update in candidate["updates"]
        ] == [(1, 0), (2, 1)]


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_prepare_rejects_hostile_witness(
    witness,
):
    kwargs = _milestone_synthetic_segment_topology_prepare_kwargs(witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_finalize_rejects_hostile_witness(
    witness,
):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_source_seed_prepare_kwargs("train_synthetic_weights"))
    _extend_milestone_synthetic_segment_topology(prepared, witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_standalone_rejects_hostile_witness(
    witness,
):
    _kwargs, observation = (
        _milestone_synthetic_segment_topology_complete_observation(witness))

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "witness", _MILESTONE_SYNTHETIC_SEGMENT_TOPOLOGY_HOSTILE_WITNESSES)
def test_milestone_synthetic_segment_topology_restore_rejects_hostile_witness(
    witness,
):
    run_config = _milestone_synthetic_segment_topology_restore_run_config(
        witness)

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_segment_topology_match(),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_synthetic_segment_topology_accepts_canonical():
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_synthetic_weights",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        assert candidate["execution"]["epochs"] == 1
        assert len(candidate["segments"]) == 1
        segment = candidate["segments"][0]
        assert segment["kind"] == "fresh"
        assert (segment["start_epoch"], segment["end_epoch"]) == (0, 1)
        assert segment["update_end_index"] == candidate["update_count"]


@pytest.mark.parametrize(
    "witness", ["coherent-warm-start", "run-config-warm-only"])
def test_milestone_synthetic_initialization_prepare_rejects_warm_mode(
    witness,
):
    kwargs = _milestone_synthetic_initialization_prepare_kwargs(witness)
    match = (
        _milestone_synthetic_initialization_match()
        if witness == "coherent-warm-start"
        else _milestone_synthetic_run_config_mode_match()
    )

    with pytest.raises(ValueError, match=match):
        prepare_milestone1_stage_observation(**kwargs)


def test_milestone_synthetic_initialization_finalize_rejects_warm_start():
    prepared = prepare_milestone1_stage_observation(
        **_milestone_source_seed_prepare_kwargs(
            "train_synthetic_weights"))
    prepared["initialization"] = _synthetic_warm_start_initialization()

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_initialization_match(),
    ):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


def test_milestone_synthetic_initialization_standalone_rejects_warm_start():
    _kwargs, observation = (
        _milestone_synthetic_initialization_complete_observation(
            "coherent-warm-start"))

    with pytest.raises(
        ValueError,
        match=_milestone_synthetic_initialization_match(),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "witness", ["coherent-warm-start", "run-config-warm-only"])
def test_milestone_synthetic_initialization_restore_rejects_warm_mode(
    witness,
):
    run_config = _milestone_synthetic_initialization_restore_run_config(
        witness)
    match = (
        _milestone_synthetic_initialization_match()
        if witness == "coherent-warm-start"
        else _milestone_synthetic_run_config_mode_match()
    )

    with pytest.raises(ValueError, match=match):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_synthetic_weights",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_synthetic_initialization_accepts_canonical_scratch():
    kwargs = _milestone_source_seed_prepare_kwargs(
        "train_synthetic_weights")
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    run_config = kwargs["run_config"]
    run_config[MILESTONE1_OBSERVATION_FIELD] = observation
    run_config[MILESTONE1_OBSERVATION_SHA256_FIELD] = observation[
        "observation_sha256"]

    clean = validate_milestone1_stage_observation(observation)
    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_synthetic_weights",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    for candidate in (clean, restored):
        assert candidate["initialization"] == {
            "mode": "scratch",
            "checkpoint_sha256": None,
            "sidecar_sha256": None,
        }
    assert run_config["mode"] == "scratch"


@pytest.mark.parametrize(
    "loss",
    [-1, -0.25, torch.tensor(-0.25)],
    ids=["integer", "float", "tensor-scalar"],
)
def test_milestone_update_normalization_rejects_negative_loss(loss):
    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        _update(loss=loss)


@pytest.mark.parametrize(
    "loss",
    [0.0, -0.0, 0.25, torch.tensor(0.0)],
    ids=["zero", "signed-zero", "positive", "tensor-zero"],
)
def test_milestone_update_normalization_accepts_nonnegative_loss(loss):
    update = _update(loss=loss)

    assert update["loss"] >= 0.0


@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_milestone_update_loss_prepare_rejects_negative(producer):
    kwargs = _milestone_update_loss_prepare_kwargs(producer, -0.25)

    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_milestone_update_loss_finalize_rejects_negative(producer):
    prepared = prepare_milestone1_stage_observation(
        **_milestone_source_seed_prepare_kwargs(producer))
    prepared["updates"][0]["loss"] = -0.25
    prepared["updates_sha256"] = canonical_json_sha256(prepared["updates"])

    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        finalize_milestone1_stage_observation(prepared, "3" * 64)


@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_milestone_update_loss_standalone_rejects_negative(producer):
    _kwargs, observation = _milestone_update_loss_complete_observation(
        producer, -0.25)

    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "producer", ["train_synthetic_weights", "train_scaled"])
def test_milestone_update_loss_restore_rejects_negative(producer):
    run_config = _milestone_update_loss_restore_run_config(producer, -0.25)

    with pytest.raises(ValueError, match="update loss.*nonnegative"):
        restore_milestone1_stage_observation(
            run_config,
            producer=producer,
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
@pytest.mark.parametrize(
    ("scope", "field"), _MILESTONE_SOURCE_SEED_TARGETS)
@pytest.mark.parametrize("bad_value", _MILESTONE_SOURCE_SEED_BAD_VALUES)
def test_milestone_source_seed_type_prepare_rejects_coercive_value(
    producer,
    scope,
    field,
    bad_value,
):
    kwargs = _milestone_source_seed_prepare_kwargs(producer)
    _set_milestone_source_seed_value(
        kwargs["run_config"], kwargs["execution"], scope, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_source_seed_type_match(scope, field),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize("producer", _MILESTONE_SOURCE_SEED_PRODUCERS)
def test_milestone_source_seed_type_prepare_accepts_integer_zero(producer):
    kwargs = _milestone_source_seed_prepare_kwargs(producer)

    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)

    _assert_milestone_source_seed_types(kwargs["run_config"], observation)
    observation_payload = dict(observation)
    intrinsic_digest = observation_payload.pop("observation_sha256")
    assert intrinsic_digest == canonical_json_sha256(observation_payload)
    assert observation["producer_run_config_sha256"] == canonical_json_sha256(
        kwargs["run_config"])


@pytest.mark.parametrize(
    ("scope", "field"), _MILESTONE_SOURCE_SEED_TARGETS)
@pytest.mark.parametrize("bad_value", _MILESTONE_SOURCE_SEED_BAD_VALUES)
def test_milestone_source_seed_type_restore_rejects_coercive_value(
    scope,
    field,
    bad_value,
):
    run_config = _milestone_source_seed_restore_run_config(
        scope, field, bad_value)

    with pytest.raises(
        ValueError, match=_milestone_source_seed_type_match(scope, field),
    ):
        restore_milestone1_stage_observation(
            run_config,
            producer="train_scaled",
            checkpoint_sha256="3" * 64,
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
        )


def test_milestone_source_seed_type_restore_accepts_integer_zero():
    run_config = _milestone_source_seed_restore_run_config(
        "execution", "torch_seed", 0)

    restored = restore_milestone1_stage_observation(
        run_config,
        producer="train_scaled",
        checkpoint_sha256="3" * 64,
        tokenizer_sha256="2" * 64,
        training_jsonl_sha256="1" * 64,
    )

    _assert_milestone_source_seed_types(run_config, restored)
    _assert_milestone_source_seed_digest_preconditions(run_config)


@pytest.mark.parametrize(
    "target", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_TARGETS)
@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_BAD_VALUES)
def test_milestone_data_order_shuffle_seed_prepare_rejects_invalid_value(
    target,
    bad_value,
):
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs()
    _set_milestone_data_order_shuffle_seed(kwargs, target, bad_value)
    installed_value = (
        kwargs["execution"]["shuffle_seed"]
        if target == "execution"
        else kwargs["settings"]["data_order"]["shuffle_seed"]
    )
    assert type(installed_value) is type(bad_value)
    assert installed_value == bad_value

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_match(target),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "target", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_TARGETS)
def test_milestone_data_order_shuffle_seed_prepare_rejects_missing_declaration(
    target,
):
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs()
    _remove_milestone_data_order_shuffle_seed(kwargs, target)
    if target == "execution":
        assert "shuffle_seed" not in kwargs["execution"]
    else:
        assert "shuffle_seed" not in kwargs["settings"]["data_order"]

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_missing_match(target),
    ):
        prepare_milestone1_stage_observation(**kwargs)


@pytest.mark.parametrize(
    "target", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_TARGETS)
@pytest.mark.parametrize(
    "bad_value", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_BAD_VALUES)
def test_milestone_data_order_shuffle_seed_complete_rejects_invalid_value(
    target,
    bad_value,
):
    observation = _milestone_data_order_shuffle_seed_complete_observation(
        target, bad_value)

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_match(target),
    ):
        validate_milestone1_stage_observation(observation)


@pytest.mark.parametrize(
    "target", _MILESTONE_DATA_ORDER_SHUFFLE_SEED_TARGETS)
def test_milestone_data_order_shuffle_seed_complete_rejects_missing_declaration(
    target,
):
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs()
    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)
    observation = copy.deepcopy(observation)
    _remove_milestone_data_order_shuffle_seed(observation, target)
    observation.pop("observation_sha256")
    observation["observation_sha256"] = canonical_json_sha256(observation)
    digest_payload = dict(observation)
    intrinsic_digest = digest_payload.pop("observation_sha256")
    assert intrinsic_digest == canonical_json_sha256(digest_payload)
    if target == "execution":
        assert "shuffle_seed" not in observation["execution"]
    else:
        assert "shuffle_seed" not in observation[
            "settings"]["data_order"]

    with pytest.raises(
        ValueError,
        match=_milestone_data_order_shuffle_seed_missing_match(target),
    ):
        validate_milestone1_stage_observation(observation)


def test_milestone_data_order_shuffle_seed_prepare_accepts_exact_integer_zero():
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs()

    prepared = prepare_milestone1_stage_observation(**kwargs)

    _assert_milestone_data_order_shuffle_seed_types(prepared)


def test_milestone_data_order_shuffle_seed_complete_accepts_exact_integer_zero():
    observation = _milestone_data_order_shuffle_seed_complete_observation(
        "settings", 0)

    clean = validate_milestone1_stage_observation(observation)

    _assert_milestone_data_order_shuffle_seed_types(clean)
    assert clean["observation_sha256"] == observation["observation_sha256"]


def test_milestone_data_order_shuffle_seed_stays_zero_with_nonzero_source_seed():
    kwargs = _milestone_data_order_shuffle_seed_prepare_kwargs(source_seed=7)

    observation = finalize_milestone1_stage_observation(
        prepare_milestone1_stage_observation(**kwargs), "3" * 64)

    assert kwargs["run_config"]["seed"] == 7
    for field in (
        "seed",
        "python_random_seed",
        "numpy_random_seed",
        "torch_seed",
        "cuda_seed_all",
    ):
        assert type(observation["execution"][field]) is int
        assert observation["execution"][field] == 7
    _assert_milestone_data_order_shuffle_seed_types(observation)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), torch.full(
        (MAX_MILESTONE1_METRIC_TENSOR_ELEMENTS + 1,), 1.0)],
)
def test_update_normalization_rejects_nonfinite_or_oversized_metrics(value):
    with pytest.raises(ValueError):
        normalize_milestone1_update(
            {"loss": 0.25, "bad": value},
            index=0,
            epoch=1,
            batch=1,
            source_batch_index=0,
            step=1,
            learning_rate=2e-4,
        )


def test_prepare_rejects_noncontiguous_resume_segments():
    segment = _segment()
    segment["update_start_index"] = 1
    with pytest.raises(ValueError, match="contiguous"):
        prepare_milestone1_stage_observation(
            producer="train_scaled",
            updates=[_update()],
            segments=[segment],
            tokenizer_sha256="2" * 64,
            training_jsonl_sha256="1" * 64,
            reasoning_format="think-v1",
            initialization={"mode": "scratch"},
            execution={"seed": 7},
            settings={"optimizer": {"name": "AdamW"}},
            run_config=_run_config(),
        )
