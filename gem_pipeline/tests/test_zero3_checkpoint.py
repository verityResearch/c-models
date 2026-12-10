"""Exact shard custody and safe deserialization; native qualification is separate."""
import copy
from enum import IntEnum
import hashlib
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import zero3_checkpoint as checkpoints
from private_5b_profile import DEEPSPEED_VERSION
from test_zero3_backend import FakeEngine, config, model
from zero3_backend import Zero3SFTBackend


class StaticScaler:
    def __init__(self):
        self.cur_scale = 1.0
        self.dynamic = False


class Stage(IntEnum):
    weights = 3


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "_native_types", lambda: (StaticScaler, Stage))
    network = model()
    engine = FakeEngine(network)
    engine.config = config()
    engine.micro_steps = 0
    shapes = [{name: param.shape for name, param in network.named_parameters()}]
    engine._get_zero_param_shapes = lambda: shapes
    engine.optimizer.fp32_partitioned_groups_flat = [torch.zeros(sum(p.numel() for p in network.parameters()))]
    engine.optimizer.optimizer._validated_native_state = lambda state: state
    original_reader = SimpleNamespace(load=lambda *a, **k: pytest.fail("unrestricted reader called"))
    engine.checkpoint_engine = original_reader
    native = {"zero_stage": Stage.weights, "loss_scaler": StaticScaler(),
        "dynamic_loss_scale": False, "overflow": False, "partition_count": 1,
        "fp32_flat_groups": [torch.ones_like(engine.optimizer.fp32_partitioned_groups_flat[0])],
        "optimizer_state_dict": {"state": {0: {"step": 2,
            "exp_avg": torch.zeros_like(engine.optimizer.fp32_partitioned_groups_flat[0]),
            "exp_avg_sq": torch.ones_like(engine.optimizer.fp32_partitioned_groups_flat[0])}},
            "param_groups": [{**{k: config()["optimizer"]["params"][k]
                                 for k in ("lr", "betas", "eps", "weight_decay")}, "params": [0],
                              "bias_correction": True, "amsgrad": False}],
            "cpu_adam_native_state": {"step": 2, "betas": [float(torch.tensor(b)) for b in (0.9, 0.999)]}}}
    model_state = {"ds_config": config(), "ds_version": DEEPSPEED_VERSION,
        "dp_world_size": 1, "mp_world_size": 1, "param_shapes": shapes,
        "module": copy.deepcopy(network.state_dict()), "global_steps": 3, "skipped_steps": 1, "global_samples": 65,
        "optimizer": None, "lr_scheduler": None, "data_sampler": None, "random_ltd": None,
        "cursor": {"diagnostic_next_row": 65}}
    optimizer_state = {"ds_config": config(), "ds_version": DEEPSPEED_VERSION,
                       "optimizer_state_dict": native}
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    paths = [directory / checkpoints.MODEL_SHARD, directory / checkpoints.OPTIMIZER_SHARD]
    for path, state in zip(paths, (model_state, optimizer_state)):
        torch.save(state, path)
    calls = []
    def load_checkpoint(parent, *, tag, **kwargs):
        calls.append(kwargs)
        assert Path(parent) / tag == directory
        engine.checkpoint_engine.load(paths[0], map_location=lambda *a: pytest.fail("callback executed"))
        loaded = engine.checkpoint_engine.load(paths[0], map_location="cpu")
        again = engine.checkpoint_engine.load(paths[0], map_location=torch.device("cpu"))
        assert again is not loaded and again.keys() == loaded.keys()
        engine.checkpoint_engine.load(paths[1], map_location="cpu")
        engine.global_steps = loaded["global_steps"]
        engine.skipped_steps = loaded["skipped_steps"]
        engine.global_samples = loaded["global_samples"]
        return str(paths[0]), loaded["cursor"]
    engine.load_checkpoint = load_checkpoint
    backend = Zero3SFTBackend(engine, config())
    return SimpleNamespace(backend=backend, engine=engine, directory=directory, paths=paths,
        model=model_state, optimizer=optimizer_state, calls=calls, original_reader=original_reader)


def restore(saved, **kwargs):
    arguments = {"model_sha256": digest(saved.paths[0]), "optimizer_sha256": digest(saved.paths[1]),
                 "max_shard_bytes": 16 * 1024 * 1024}
    arguments.update(kwargs)
    return saved.backend.restore_engine_shards(saved.directory, **arguments)


def test_restore_exact_shards_updates_owned_boundary(saved):
    assert restore(saved) == {"diagnostic_next_row": 65}
    assert saved.backend._counts == (3, 1, 65)
    saved.backend._assert_boundary()
    assert saved.engine.checkpoint_engine is saved.original_reader
    assert saved.calls == [{"load_module_strict": True, "load_optimizer_states": True,
                            "load_lr_scheduler_states": False, "load_module_only": False}]


@pytest.mark.parametrize("field,value", [("ds_version", "0.19.6"), ("dp_world_size", 2),
    ("mp_world_size", True), ("global_steps", True), ("skipped_steps", 4),
    ("global_samples", -1), ("param_shapes", []), ("lr_scheduler", {})])
def test_model_preflight_refuses_before_native_mutation(saved, field, value):
    saved.model[field] = value
    torch.save(saved.model, saved.paths[0])
    with pytest.raises((ValueError, RuntimeError)):
        restore(saved)
    assert not saved.calls and saved.engine.global_steps == 0
    with pytest.raises(RuntimeError, match="failed"):
        saved.backend._assert_boundary()


@pytest.mark.parametrize("fault", ["config", "version", "stage", "partitions", "dynamic", "scale", "master", "nonfinite", "native"])
def test_optimizer_preflight_refuses_before_native_mutation(saved, fault):
    raw = saved.optimizer
    state = raw["optimizer_state_dict"]
    if fault == "config":
        raw["ds_config"]["gradient_clipping"] = 0.5
    elif fault == "version":
        raw["ds_version"] = "other"
    elif fault == "stage":
        state["zero_stage"] = 2
    elif fault == "partitions":
        state["partition_count"] = 2
    elif fault == "dynamic":
        state["dynamic_loss_scale"] = True
    elif fault == "scale":
        state["loss_scaler"].cur_scale = 2.0
    elif fault == "master":
        state["fp32_flat_groups"][0] = torch.ones(1)
    elif fault == "nonfinite":
        state["fp32_flat_groups"][0][0] = float("nan")
    else:
        def reject(_):
            raise ValueError("missing native cache")
        saved.engine.optimizer.optimizer._validated_native_state = reject
    torch.save(raw, saved.paths[1])
    with pytest.raises((ValueError, RuntimeError)):
        restore(saved)
    assert not saved.calls


def test_hash_mismatch_is_before_deserialization(saved, monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserialized before digest check"))
    with pytest.raises(ValueError, match="hash"):
        saved.backend.restore_engine_shards(saved.directory, model_sha256="0" * 64,
            optimizer_sha256=digest(saved.paths[1]), max_shard_bytes=16 * 1024 * 1024)
    assert not saved.calls


class UnexpectedReduce:
    def __reduce__(self):
        return eval, ("40 + 2",)

def test_unexpected_global_refused_even_when_ambient_allowlisted(saved, monkeypatch):
    saved.model["untrusted"] = UnexpectedReduce()
    torch.save(saved.model, saved.paths[0])
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected pickle reached torch.load"))
    with torch.serialization.safe_globals([eval]), pytest.raises(ValueError, match="global"):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("fault", ["raise", "missing", "counts", "path", "skip_optimizer"])
def test_native_restore_failure_restores_reader_and_invalidates_backend(saved, fault):
    original = saved.engine.load_checkpoint
    def broken(*args, **kwargs):
        if fault == "raise":
            saved.engine.global_steps = 1
            raise RuntimeError("partial native load")
        if fault == "skip_optimizer":
            return str(saved.paths[0]), {}
        path, client = original(*args, **kwargs)
        if fault == "counts":
            saved.engine.global_steps += 1
        if fault == "path":
            path = str(saved.paths[0].with_name("other.pt"))
        return (None, None) if fault == "missing" else (path, client)
    saved.engine.load_checkpoint = broken
    with pytest.raises(RuntimeError):
        restore(saved)
    assert saved.engine.checkpoint_engine is saved.original_reader
    with pytest.raises(RuntimeError, match="failed"):
        saved.backend._assert_boundary()


def test_used_backend_cannot_restore_over_live_state(saved):
    saved.engine.global_steps = 1
    saved.backend._counts = (1, 0, 0)
    with pytest.raises(RuntimeError, match="fresh"):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("fault", ["fields", "groups", "params", "params_bool", "betas", "lr",
    "lr_bool", "bias", "amsgrad", "step", "inventory", "moment_step", "moment_step_bool",
    "moment_shape", "moment_dtype", "variance", "nonfinite", "noncontiguous"])
def test_cpu_adam_state_refused_before_mutation(saved, fault):
    state = saved.optimizer["optimizer_state_dict"]["optimizer_state_dict"]
    group, moment = state["param_groups"][0], state["state"][0]
    if fault == "fields":
        state["extra"] = None
    elif fault == "groups":
        state["param_groups"] = []
    elif fault == "params":
        group["params"] = [1]
    elif fault == "params_bool":
        group["params"] = [False]
    elif fault == "betas":
        group["betas"] = [0.8, 0.99]
    elif fault == "lr":
        group["lr"] = -0.1
    elif fault == "lr_bool":
        group["lr"] = False
    elif fault == "bias":
        group["bias_correction"] = 1
    elif fault == "amsgrad":
        group["amsgrad"] = True
    elif fault == "step":
        state["cpu_adam_native_state"]["step"] = 3
    elif fault == "inventory":
        state["state"] = {}
    elif fault == "moment_step":
        moment["step"] = 1
    elif fault == "moment_step_bool":
        moment["step"] = True
    elif fault == "moment_shape":
        moment["exp_avg"] = torch.zeros(1)
    elif fault == "moment_dtype":
        moment["exp_avg"] = moment["exp_avg"].double()
    elif fault == "variance":
        moment["exp_avg_sq"][0] = -1.0
    elif fault == "nonfinite":
        moment["exp_avg"][0] = float("inf")
    else:
        moment["exp_avg"] = torch.zeros(moment["exp_avg"].numel() * 2)[::2]
    torch.save(saved.optimizer, saved.paths[1])
    with pytest.raises(ValueError):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("field,value", [("cur_scale", True), ("dynamic", 0)])
def test_scaler_scalar_types_are_strict(saved, field, value):
    setattr(saved.optimizer["optimizer_state_dict"]["loss_scaler"], field, value)
    torch.save(saved.optimizer, saved.paths[1])
    with pytest.raises(ValueError, match="scale"):
        restore(saved)
    assert not saved.calls


def test_parameter_order_is_not_dictionary_equality(saved):
    shapes = saved.model["param_shapes"][0]
    saved.model["param_shapes"] = [dict(reversed(list(shapes.items())))]
    torch.save(saved.model, saved.paths[0])
    with pytest.raises(ValueError, match="shape/order"):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("field,value", [("max_shard_bytes", 0), ("max_shard_bytes", True),
    ("max_shard_bytes", 1), ("model_sha256", "short"), ("optimizer_sha256", "A" * 64)])
def test_invalid_receipt_or_resource_limit_is_before_load(saved, monkeypatch, field, value):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("loaded before bound"))
    with pytest.raises(ValueError):
        restore(saved, **{field: value})
    assert not saved.calls


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "directory_symlink", "missing"])
def test_shard_custody_refuses_non_direct_inputs(saved, monkeypatch, fault):
    hashes = {"model_sha256": digest(saved.paths[0]), "optimizer_sha256": digest(saved.paths[1])}
    if fault == "symlink":
        other = saved.paths[0].with_name("retained.pt")
        saved.paths[0].rename(other)
        saved.paths[0].symlink_to(other)
    elif fault == "hardlink":
        os.link(saved.paths[0], saved.paths[0].with_name("alias.pt"))
    elif fault == "directory_symlink":
        other = saved.directory.with_name("alias")
        other.symlink_to(saved.directory, target_is_directory=True)
        saved.directory = other
    else:
        saved.paths[1].unlink()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("loaded invalid file"))
    with pytest.raises((ValueError, OSError)):
        saved.backend.restore_engine_shards(saved.directory, max_shard_bytes=16 * 1024 * 1024, **hashes)
    assert not saved.calls


def test_reader_never_reopens_shards_or_uses_unrestricted_pickle(saved, monkeypatch):
    original = torch.load
    calls = []
    def checked(source, **kwargs):
        assert hasattr(source, "fileno") and kwargs == {"map_location": "cpu", "weights_only": True}
        calls.append(source.fileno())
        return original(source, **kwargs)
    monkeypatch.setattr(torch, "load", checked)
    with torch.serialization.safe_globals([StaticScaler, Stage]):
        before = set(torch.serialization.get_safe_globals())
        restore(saved)
        assert set(torch.serialization.get_safe_globals()) == before
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["unbound", "repeat", "device", "write", "replace"])
def test_native_reader_failure_restores_original_and_poisons(saved, fault):
    original = saved.engine.load_checkpoint
    def broken(*args, **kwargs):
        result = original(*args, **kwargs)
        reader = saved.engine.checkpoint_engine
        if fault == "unbound":
            reader.load(saved.paths[0].with_name("unbound.pt"))
        elif fault == "repeat":
            reader.load(saved.paths[1])
        elif fault == "device":
            reader.load(saved.paths[0], map_location="cuda")
        elif fault == "write":
            reader.save({}, saved.paths[0])
        else:
            temp = saved.paths[0].with_name("replacement.pt")
            temp.write_bytes(saved.paths[0].read_bytes())
            temp.replace(saved.paths[0])
        return result
    saved.engine.load_checkpoint = broken
    with pytest.raises((ValueError, RuntimeError)):
        restore(saved)
    assert saved.engine.checkpoint_engine is saved.original_reader
    with pytest.raises(RuntimeError, match="failed"):
        saved.backend._assert_boundary()


def test_initial_state_restores_without_fabricating_moments(saved):
    saved.model.update(global_steps=0, skipped_steps=0, global_samples=0)
    cpu = saved.optimizer["optimizer_state_dict"]["optimizer_state_dict"]
    cpu["state"] = {}
    cpu["cpu_adam_native_state"]["step"] = 0
    torch.save(saved.model, saved.paths[0])
    torch.save(saved.optimizer, saved.paths[1])
    restore(saved)
    assert saved.backend._counts == (0, 0, 0)


def test_bf16_configuration_selects_only_bf16_optimizer_filename(saved):
    saved.paths[1] = saved.paths[1].rename(saved.directory / checkpoints.BF16_OPTIMIZER_SHARD)
    for cfg in (saved.model["ds_config"], saved.optimizer["ds_config"], saved.backend._config):
        cfg["bf16"]["enabled"] = True
    torch.save(saved.model, saved.paths[0])
    torch.save(saved.optimizer, saved.paths[1])
    restore(saved)
    assert saved.backend._counts == (3, 1, 65)


def test_mismatched_native_betas_are_not_recomputed_on_resume(saved):
    saved.optimizer["optimizer_state_dict"]["optimizer_state_dict"]["cpu_adam_native_state"]["betas"][0] = 0.5
    torch.save(saved.optimizer, saved.paths[1])
    with pytest.raises(ValueError, match="CPUAdam"):
        restore(saved)
    assert not saved.calls


def test_ambient_native_name_alias_is_rejected(saved, monkeypatch):
    alias = (eval, f"{StaticScaler.__module__}.{StaticScaler.__qualname__}")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("conflicting global reached torch.load"))
    with torch.serialization.safe_globals([alias]), pytest.raises(ValueError, match="conflicts"):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("fault", ["oversize", "missing", "duplicate", "non_dictionary"])
def test_malformed_pickle_envelope_is_refused(saved, monkeypatch, fault):
    if fault == "oversize":
        monkeypatch.setattr(checkpoints, "_MAX_PICKLE_BYTES", 1)
    elif fault == "non_dictionary":
        torch.save([1, 2], saved.paths[0])
    elif fault == "missing":
        with zipfile.ZipFile(saved.paths[0], "w") as archive:
            archive.writestr("x/not_data.pkl", b"N.")
    else:
        with zipfile.ZipFile(saved.paths[0], "w") as archive:
            archive.writestr("x/data.pkl", b"N.")
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr("x/data.pkl", b"N.")
    with pytest.raises(ValueError):
        restore(saved)
    assert not saved.calls


@pytest.mark.parametrize("field", ["module", "optimizer_state_dict"])
def test_missing_payload_dictionary_refuses(saved, field):
    payload, path = (saved.model, saved.paths[0]) if field == "module" else (saved.optimizer, saved.paths[1])
    payload[field] = None
    torch.save(payload, path)
    with pytest.raises(ValueError, match="missing"):
        restore(saved)
    assert not saved.calls


def test_reader_delegates_only_non_loading_engine_interface(saved):
    reader = checkpoints._PreparedReader(SimpleNamespace(marker=7), *saved.paths, saved.model, saved.optimizer)
    assert reader.marker == 7


@pytest.mark.parametrize("saved_partitioned", [True, False])
def test_parameter_schema_uses_partitioned_not_live_persistent_shape(saved, saved_partitioned):
    for name, parameter in saved.engine.module.named_parameters():
        parameter.ds_tensor = parameter.detach().clone()
        if saved_partitioned:
            saved.model["module"][name] = torch.empty(0, dtype=parameter.dtype)
    torch.save(saved.model, saved.paths[0])
    if saved_partitioned:
        restore(saved)
        assert saved.calls
    else:
        with pytest.raises(ValueError, match="shape"):
            restore(saved)
        assert not saved.calls
