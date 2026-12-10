"""Application state/custody contracts; native numerical controls run separately."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from main import SFTGOLoss
from reasoning_envelope import CANONICAL_REASONING_FORMAT
from test_zero3_backend import batch
from test_zero3_checkpoint import saved as native_saved, StaticScaler, Stage
from zero3_backend import Zero3SFTBackend
import zero3_training_state as state
import zero3_training_checkpoint as checkpoint

CPU = torch.device("cpu")
LIMIT = 16 * 1024 * 1024


@pytest.fixture(autouse=True)
def preserve_rng():
    owned = random.Random(91)
    before = state.capture_rng(owned, CPU)
    yield
    state.restore_rng(before, owned, CPU)


def provenance():
    return {"source_commit": "a" * 40, "tokenizer_sha256": "b" * 64,
        "corpus_sha256": "c" * 64, "admission_sha256": "d" * 64,
        "lineage_sha256": "e" * 64, "prepared_batches_sha256": "f" * 64,
        "reasoning_format": CANONICAL_REASONING_FORMAT}


@pytest.fixture
def transaction(native_saved, tmp_path, monkeypatch):
    base = native_saved
    monkeypatch.setattr(checkpoint, "_native_types", lambda: (StaticScaler, Stage))
    criterion = SFTGOLoss(alpha_diff=0.4)
    binding = state.bind_run(base.backend, criterion, provenance=provenance(),
                            epochs=2, windows_per_epoch=4, rows=6, warmup_steps=2)
    rng = random.Random(901)
    progress = {"epoch": 0, "next_window": 0, "order": [3, 0, 2, 1], "row_order": [5, 2, 0, 3, 1, 4]}
    calls = []
    def save(parent, *, tag, client_state, save_latest, exclude_frozen_parameters):
        calls.append("save")
        assert save_latest is False and exclude_frozen_parameters is False
        path = Path(parent) / tag
        path.mkdir()
        model = copy.deepcopy(base.model)
        model.update(module=copy.deepcopy(base.engine.module.state_dict()), **client_state)
        for name, value in zip(("global_steps", "skipped_steps", "global_samples"), base.backend._counts):
            model[name] = value
        optim = copy.deepcopy(base.optimizer)
        inner = optim["optimizer_state_dict"]["optimizer_state_dict"]
        applied = base.backend._counts[0] - base.backend._counts[1]
        inner["cpu_adam_native_state"]["step"] = applied
        inner["param_groups"][0]["lr"] = base.engine.optimizer.optimizer.param_groups[0]["lr"]
        if applied == 0:
            inner["state"] = {}
        else:
            inner["state"][0]["step"] = applied
        torch.save(model, path / checkpoint.MODEL_SHARD)
        torch.save(optim, path / checkpoint.OPTIMIZER_SHARD)
        random.random()
        np.random.random()
        torch.rand(3)
        rng.random()
        return True
    def load(parent, *, tag, **kwargs):
        calls.append("load")
        path = Path(parent) / tag
        model = base.engine.checkpoint_engine.load(path / checkpoint.MODEL_SHARD, map_location="cpu")
        optim = base.engine.checkpoint_engine.load(path / checkpoint.OPTIMIZER_SHARD, map_location="cpu")
        base.engine.module.load_state_dict(model["module"])
        base.engine.global_steps = model["global_steps"]
        base.engine.skipped_steps = model["skipped_steps"]
        base.engine.global_samples = model["global_samples"]
        base.engine.optimizer.optimizer.param_groups[0]["lr"] = optim["optimizer_state_dict"]["optimizer_state_dict"]["param_groups"][0]["lr"]
        return str(path / checkpoint.MODEL_SHARD), {checkpoint.CLIENT_KEY: model[checkpoint.CLIENT_KEY]}
    base.engine.save_checkpoint = save
    base.engine.load_checkpoint = load
    state.set_next_learning_rate(base.backend, binding)
    return SimpleNamespace(base=base, backend=base.backend, engine=base.engine, criterion=criterion,
        binding=binding, rng=rng, progress=progress, directory=tmp_path / "private-checkpoint", calls=calls)


def save(tx, **kwargs):
    options = {"max_shard_bytes": LIMIT, "max_state_bytes": LIMIT}
    options.update(kwargs)
    return checkpoint.save_training_checkpoint(tx.backend, tx.criterion, tx.binding, tx.progress,
                                               tx.rng, tx.directory, **options)


def restore(tx, receipt, **kwargs):
    options = {"max_shard_bytes": LIMIT, "max_state_bytes": LIMIT}
    options.update(kwargs)
    return checkpoint.restore_training_checkpoint(tx.backend, tx.criterion, tx.binding, tx.rng,
        tx.directory, expected_sha256=receipt, **options)


def samples(rng):
    return [random.random(), np.random.random(), torch.rand(4).tolist(), rng.random()]


def rewrite_seal(tx, change):
    path = tx.directory / checkpoint.SEAL
    payload = json.loads(path.read_bytes())
    change(payload)
    data = state.canonical(payload)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_rng_round_trip_all_owned_generators():
    rng = random.Random(931)
    snapshot = state.capture_rng(rng, CPU)
    expected = samples(rng)
    random.seed(3)
    np.random.seed(4)
    torch.manual_seed(5)
    rng.seed(6)
    state.restore_rng(snapshot, rng, CPU)
    assert samples(rng) == expected


@pytest.mark.parametrize("fault", ["python", "batch", "numpy_word", "numpy_pos", "numpy_gauss",
    "numpy_flag", "numpy_fields", "cpu", "cuda", "runtime", "extra"])
def test_rng_rejects_before_global_mutation(fault):
    rng = random.Random(1)
    before = state.capture_rng(rng, CPU)
    value = copy.deepcopy(before)
    if fault in ("python", "batch"):
        value[fault] = [3, [1], None]
    elif fault == "numpy_word":
        value["numpy"]["words"][0] = -1
    elif fault == "numpy_pos":
        value["numpy"]["pos"] = True
    elif fault == "numpy_gauss":
        value["numpy"]["gaussian"] = float("nan")
    elif fault == "numpy_flag":
        value["numpy"]["has_gauss"] = 2
    elif fault == "numpy_fields":
        value["numpy"]["extra"] = 0
    elif fault == "cpu":
        value["torch_cpu"] = "AAAA"
    elif fault == "cuda":
        value["torch_cuda"] = "AAAA"
    elif fault == "runtime":
        value["runtime"]["torch"] = "different"
    else:
        value["extra"] = 0
    with pytest.raises((ValueError, RuntimeError)):
        state.restore_rng(value, rng, CPU)
    assert state.capture_rng(rng, CPU) == before


def test_partial_rng_setter_failure_rolls_back(monkeypatch):
    rng = random.Random(1)
    desired = state.capture_rng(rng, CPU)
    samples(rng)
    before = state.capture_rng(rng, CPU)
    original = torch.set_rng_state
    calls = []
    def setter(value):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("injected RNG setter failure")
        return original(value)
    monkeypatch.setattr(torch, "set_rng_state", setter)
    with pytest.raises(RuntimeError, match="injected"):
        state.restore_rng(desired, rng, CPU)
    assert state.capture_rng(rng, CPU) == before


def test_cpu_capture_does_not_initialize_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: pytest.fail("CUDA state read"))
    assert state.capture_rng(random.Random(), CPU)["torch_cuda"] is None
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with pytest.raises(ValueError, match="already initialized"):
        state.runtime_identity(torch.device("cuda:0"))


@pytest.mark.parametrize("fault", ["provenance", "hash", "source", "format", "epochs", "rows", "warmup"])
def test_run_binding_refuses_incomplete_or_invalid_inputs(transaction, fault):
    tx = transaction
    args = dict(provenance=provenance(), epochs=2, windows_per_epoch=4, rows=6, warmup_steps=2)
    if fault == "provenance":
        del args["provenance"]["admission_sha256"]
    elif fault == "hash":
        args["provenance"]["corpus_sha256"] = "bad"
    elif fault == "source":
        args["provenance"]["source_commit"] = "a" * 64
    elif fault == "format":
        args["provenance"]["reasoning_format"] = "unknown"
    elif fault == "epochs":
        args["epochs"] = True
    elif fault == "rows":
        args["rows"] = 0
    else:
        args["warmup_steps"] = 9
    with pytest.raises(ValueError):
        state.bind_run(tx.backend, tx.criterion, **args)


def test_binding_is_immutable_and_detects_live_objective_drift(transaction):
    tx = transaction
    value = tx.binding.value
    value["provenance"]["corpus_sha256"] = "0" * 64
    assert tx.binding.value["provenance"]["corpus_sha256"] == "c" * 64
    tx.criterion.alpha_diff += 0.1
    with pytest.raises(ValueError, match="differs"):
        state.check_binding(tx.backend, tx.criterion, tx.binding)


def test_default_device_policy_change_refuses_before_loading(transaction, monkeypatch):
    tx = transaction
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("meta"))
    with pytest.raises(ValueError, match="differs"):
        state.check_binding(tx.backend, tx.criterion, tx.binding)
    assert not tx.calls


def test_applied_schedule_does_not_advance_for_empty_or_overflow(transaction):
    tx = transaction
    first = checkpoint.run_scheduled_window(tx.backend, tx.criterion, tx.binding, batch(1))
    assert first.outcome == "applied"
    after = state.next_learning_rate(tx.binding, 1)
    assert tx.engine.optimizer.optimizer.param_groups[0]["lr"] == after
    hook = tx.engine.module.lm_head.weight.register_hook(lambda grad: grad * float("nan"))
    try:
        skipped = checkpoint.run_scheduled_window(tx.backend, tx.criterion, tx.binding, batch(1))
    finally:
        hook.remove()
    assert skipped.outcome == "overflow_skipped"
    assert tx.engine.optimizer.optimizer.param_groups[0]["lr"] == after
    empty = batch(1)
    empty.labels.fill_(-100)
    assert checkpoint.run_scheduled_window(tx.backend, tx.criterion, tx.binding, empty).outcome == "empty"
    assert tx.backend._counts == (2, 1, 2)
    assert tx.engine.optimizer.optimizer.param_groups[0]["lr"] == after


@pytest.mark.parametrize("field,value", [("epoch", True), ("epoch", 2), ("next_window", -1),
    ("next_window", 5), ("order", [0, 0, 2, 3]), ("row_order", [0, 1])])
def test_data_order_and_cursor_refuse_before_save(transaction, field, value):
    tx = transaction
    tx.progress[field] = value
    with pytest.raises(ValueError):
        save(tx)
    assert not tx.directory.exists() and not tx.calls


def test_consumed_window_position_is_not_engine_counter(transaction):
    tx = transaction
    progress = copy.deepcopy(tx.progress)
    progress["next_window"] = 3
    order = state.validate_progress(progress, tx.binding, (2, 1, 32), tx.rng.getstate())
    assert order.order == (3, 0, 2, 1)
    with pytest.raises(ValueError, match="consumed"):
        state.validate_progress(progress, tx.binding, (4, 0, 32), tx.rng.getstate())


def test_sealed_round_trip_restores_rng_order_and_scheduler(transaction):
    tx = transaction
    before = state.capture_rng(tx.rng, CPU)
    receipt = save(tx)
    assert state.capture_rng(tx.rng, CPU) == before
    assert (tx.directory.stat().st_mode & 0o777) == 0o700
    assert (tx.directory / checkpoint.SEAL).stat().st_nlink == 1
    expected = samples(tx.rng)
    random.seed(3)
    np.random.seed(4)
    torch.manual_seed(5)
    tx.rng.seed(6)
    result = restore(tx, receipt)
    assert (result.epoch, result.next_window) == (0, 0)
    assert result.data_order.order == tuple(tx.progress["order"])
    assert result.data_order.row_order == tuple(tx.progress["row_order"])
    assert samples(tx.rng) == expected
    assert tx.calls == ["save", "load"]
    assert tx.engine.optimizer.optimizer.param_groups[0]["lr"] == state.next_learning_rate(tx.binding, 0)


@pytest.mark.parametrize("fault", ["run", "rng", "progress", "counts", "lr", "shards", "format", "hash"])
def test_seal_mismatch_refuses_before_native_mutation(transaction, fault):
    tx = transaction
    receipt = save(tx)
    before = state.capture_rng(tx.rng, CPU)
    def change(payload):
        body = payload["state"]
        if fault == "run":
            body["run"]["provenance"]["lineage_sha256"] = "0" * 64
        elif fault == "rng":
            body["rng"]["torch_cpu"] = "AAAA"
        elif fault == "progress":
            body["progress"]["order"] = [0, 0, 2, 3]
        elif fault == "counts":
            body["counts"] = [1, 0, 1]
        elif fault == "lr":
            body["next_learning_rate"] = 0.001
        elif fault == "shards":
            payload["shards"]["extra"] = "0" * 64
        else:
            payload["format"] = "unknown"
    if fault == "hash":
        receipt = "0" * 64
    else:
        receipt = rewrite_seal(tx, change)
    with pytest.raises((ValueError, RuntimeError)):
        restore(tx, receipt)
    assert tx.calls == ["save"] and state.capture_rng(tx.rng, CPU) == before
    assert tx.backend._failed


def test_valid_but_unjoined_application_state_refuses_after_native_load(transaction):
    tx = transaction
    save(tx)
    before = state.capture_rng(tx.rng, CPU)
    receipt = rewrite_seal(tx, lambda p: p["state"]["progress"].update(next_window=1))
    with pytest.raises(ValueError, match="join"):
        restore(tx, receipt)
    assert tx.calls == ["save", "load"]
    assert state.capture_rng(tx.rng, CPU) == before
    assert tx.backend._failed


def test_save_does_not_clobber_existing_directory(transaction):
    tx = transaction
    tx.directory.mkdir()
    marker = tx.directory / "owned"
    marker.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        save(tx)
    assert marker.read_bytes() == b"preserve" and not tx.calls


@pytest.mark.parametrize("fault", ["save", "bad_saved_counts", "seal_link", "shard_limit", "state_limit"])
def test_failed_save_preserves_unpublished_outputs_and_rng(transaction, monkeypatch, fault):
    tx = transaction
    before = state.capture_rng(tx.rng, CPU)
    original = tx.engine.save_checkpoint
    def broken(*args, **kwargs):
        original(*args, **kwargs)
        if fault == "save":
            raise RuntimeError("save failed")
        path = tx.directory / checkpoint.NATIVE_TAG / checkpoint.MODEL_SHARD
        payload = torch.load(path, weights_only=True)
        payload["global_steps"] = 5
        torch.save(payload, path)
        return True
    options = {}
    if fault in ("save", "bad_saved_counts"):
        tx.engine.save_checkpoint = broken
    elif fault == "seal_link":
        def fail(*a, **k):
            raise OSError("link failed")
        monkeypatch.setattr(checkpoint.os, "link", fail)
    elif fault == "shard_limit":
        options["max_shard_bytes"] = 1
    else:
        options["max_state_bytes"] = 1
    with pytest.raises((ValueError, RuntimeError, OSError)):
        save(tx, **options)
    assert not (tx.directory / checkpoint.SEAL).exists()
    assert state.capture_rng(tx.rng, CPU) == before
    assert tx.backend._failed


def test_failed_restore_after_rng_application_rolls_back(transaction, monkeypatch):
    tx = transaction
    receipt = save(tx)
    samples(tx.rng)
    before = state.capture_rng(tx.rng, CPU)
    original = checkpoint.restore_rng
    calls = []
    def replace_after_apply(*args):
        original(*args)
        calls.append(1)
        if len(calls) == 1:
            seal = tx.directory / checkpoint.SEAL
            other = tx.directory / "same-bytes"
            other.write_bytes(seal.read_bytes())
            other.replace(seal)
    monkeypatch.setattr(checkpoint, "restore_rng", replace_after_apply)
    with pytest.raises((ValueError, RuntimeError)):
        restore(tx, receipt)
    assert state.capture_rng(tx.rng, CPU) == before and tx.backend._failed


def test_exhausted_schedule_refuses_before_forward(transaction, monkeypatch):
    tx = transaction
    tx.engine.global_steps = tx.engine.global_samples = 8
    tx.backend._counts = (8, 0, 8)
    monkeypatch.setattr(tx.backend, "run_window", lambda *a: pytest.fail("ran after schedule exhaustion"))
    with pytest.raises(ValueError, match="exhausted"):
        checkpoint.run_scheduled_window(tx.backend, tx.criterion, tx.binding, batch(1))
    assert tx.backend._failed


def test_numpy_absence_is_explicit_and_bound(monkeypatch):
    monkeypatch.setattr(state, "_numpy", lambda: None)
    rng = random.Random(81)
    captured = state.capture_rng(rng, CPU)
    assert captured["numpy"] is None and captured["runtime"]["numpy"] is None
    state.restore_rng(captured, rng, CPU)
    captured["numpy"] = {}
    with pytest.raises(ValueError, match="without NumPy"):
        state.validate_rng(captured, CPU)


@pytest.mark.parametrize("fault", ["missing", "hardlink", "symlink", "too_large", "duplicate", "nonfinite"])
def test_seal_custody_and_json_fail_closed(transaction, fault):
    tx = transaction
    receipt = save(tx)
    before = state.capture_rng(tx.rng, CPU)
    seal = tx.directory / checkpoint.SEAL
    options = {}
    if fault == "missing":
        seal.unlink()
    elif fault == "hardlink":
        os.link(seal, tx.directory / "alias")
    elif fault == "symlink":
        retained = tx.directory / "retained"
        seal.rename(retained)
        seal.symlink_to(retained)
    elif fault == "too_large":
        options["max_state_bytes"] = 1
    else:
        data = b'{"x":1,"x":2}' if fault == "duplicate" else b'{"x":NaN}'
        seal.write_bytes(data)
        receipt = hashlib.sha256(data).hexdigest()
    with pytest.raises((ValueError, OSError)):
        restore(tx, receipt, **options)
    assert tx.calls == ["save"] and tx.backend._failed
    assert state.capture_rng(tx.rng, CPU) == before


@pytest.mark.parametrize("fault", ["exception", "scheduler"])
def test_native_failure_restores_entry_rng_and_invalidates_backend(transaction, fault):
    tx = transaction
    receipt = save(tx)
    samples(tx.rng)
    before = state.capture_rng(tx.rng, CPU)
    original = tx.engine.load_checkpoint
    def partial(*args, **kwargs):
        result = original(*args, **kwargs)
        samples(tx.rng)
        if fault == "exception":
            raise RuntimeError("partial native failure")
        tx.engine.optimizer.optimizer.param_groups[0]["lr"] = 0.0
        return result
    tx.engine.load_checkpoint = partial
    with pytest.raises((RuntimeError, ValueError)):
        restore(tx, receipt)
    assert state.capture_rng(tx.rng, CPU) == before
    assert tx.backend._failed and tx.engine.checkpoint_engine is tx.base.original_reader
