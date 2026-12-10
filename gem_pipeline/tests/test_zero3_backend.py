"""CPU contracts with a transparent fake engine; real ZeRO probes are separate."""
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from main import SFTBatch, SFTGOLoss, TinyLanguageModel, cross_entropy_per_token
from private_5b_profile import DEEPSPEED_VERSION, load_profile
from zero3_backend import Zero3SFTBackend, _validate_config


def config():
    value = load_profile()["deepspeed"]
    value["bf16"]["enabled"] = False
    return value


def model():
    return TinyLanguageModel(vocab_size=17, d_model=16, num_heads=2, n_layers=1,
                             d_ff=32, seq_len=8, activation_checkpointing=True)


def test_optimizer_only_offload_is_explicit_and_preserves_config():
    value = config()
    value["zero_optimization"]["offload_param"] = {"device": "none", "pin_memory": False}
    before = copy.deepcopy(value)
    assert _validate_config(value) == before
    assert value == before
    value["zero_optimization"]["offload_param"]["pin_memory"] = True
    with pytest.raises(ValueError):
        _validate_config(value)
    value["zero_optimization"]["offload_param"]["pin_memory"] = False
    value["zero_optimization"]["offload_optimizer"]["device"] = "none"
    with pytest.raises(ValueError):
        _validate_config(value)


class FakeCPUAdam(torch.optim.AdamW):
    pass


class FakeZeroOptimizer:
    def __init__(self, network):
        self.optimizer = FakeCPUAdam(network.parameters(), lr=1e-4, weight_decay=0.01)
        self.master_weights_and_grads_dtype = torch.float32
        self.dtype = torch.float32
        self.overflow = False
        self.checks = 0
        self.network = network

    def check_overflow(self):
        self.checks += 1
        self.overflow = any(not bool(torch.isfinite(p.grad).all())
                            for p in self.network.parameters() if p.grad is not None)


class FakeEngine(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.module = network
        self.optimizer = FakeZeroOptimizer(network)
        self.device = torch.device("cpu")
        self.global_steps = self.skipped_steps = self.global_samples = 0
        self._unmanaged_backward_count = 0
        self.applied = False
        self.destroyed = 0
        self.masks = []

    def forward(self, ids, attention_mask=None):
        self.masks.append(None if attention_mask is None else attention_mask.clone())
        return self.module(ids, attention_mask=attention_mask)

    def backward(self, loss, *, scale_wrt_gas):
        assert scale_wrt_gas is False
        loss.backward()
        self._unmanaged_backward_count += 1

    def step(self):
        self.applied = not self.optimizer.overflow
        if self.applied:
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
            self.optimizer.optimizer.step()
        else:
            self.skipped_steps += 1
        self.optimizer.optimizer.zero_grad(set_to_none=True)
        self.global_steps += 1
        self.global_samples += self._unmanaged_backward_count
        self._unmanaged_backward_count = 0

    def zero_optimization_stage(self):
        return 3

    def managed_gradient_accumulation(self):
        return False

    def train_micro_batch_size_per_gpu(self):
        return 1

    def gradient_accumulation_steps(self):
        return 32

    def was_step_applied(self):
        return self.applied

    def destroy(self):
        self.destroyed += 1


def batch(rows=3):
    ids = torch.arange(rows * 7).reshape(rows, 7).remainder(16) + 1
    labels = ids.clone()
    labels[:, :2] = -100
    mask = torch.ones_like(ids, dtype=torch.bool)
    if rows > 1:
        mask[1, -2:] = False
    return SFTBatch(ids, labels, attention_mask=mask,
                    token_importance=mask.float(), doxastele_mask=labels.eq(-100),
                    difficulty=torch.linspace(0.0, 1.0, rows))


def test_zero3_window_applies_full_objective_and_forwards_attention_mask():
    network = model()
    reference = copy.deepcopy(network)
    engine = FakeEngine(network)
    backend = Zero3SFTBackend(engine, config())
    optimizer = FakeCPUAdam(reference.parameters(), lr=1e-4, weight_decay=0.01)
    item = batch()
    criterion = SFTGOLoss(alpha_diff=0.2)
    losses = torch.cat([cross_entropy_per_token(
        reference(item.input_ids[i:i+1], attention_mask=item.attention_mask[i:i+1])[:, :-1],
        item.labels[i:i+1, 1:]) for i in range(3)])
    expected, _ = criterion.from_token_losses(losses, item.labels[:, 1:],
        attention_mask=item.attention_mask[:, 1:], token_importance=item.token_importance[:, 1:],
        doxastele_mask=item.doxastele_mask[:, 1:], group_importance=item.difficulty)
    expected.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    optimizer.step()
    result = backend.run_window(item, criterion)
    torch.testing.assert_close(result.window.loss, expected, rtol=0, atol=0)
    for actual, wanted in zip(network.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, wanted, rtol=1e-6, atol=1e-8)
    assert (result.outcome, result.attempted_steps, result.applied_steps,
            result.skipped_steps, result.engine_samples) == ("applied", 1, 1, 0, 3)
    assert engine.optimizer.checks == 1
    assert len(engine.masks) == 6
    for index, seen in enumerate(engine.masks):
        assert torch.equal(seen, item.attention_mask[index % 3:index % 3 + 1])


@pytest.mark.parametrize("kind", ["zero_rows", "no_targets", "no_mask"])
def test_zero3_empty_window_never_steps_or_checks_stale_overflow(kind):
    engine = FakeEngine(model())
    backend = Zero3SFTBackend(engine, config())
    item = batch(0 if kind == "zero_rows" else 2)
    if kind == "no_targets":
        item.labels.fill_(-100)
    elif kind == "no_mask":
        item.attention_mask.fill_(False)
    engine.optimizer.overflow = True
    result = backend.run_window(item, SFTGOLoss())
    assert result.outcome == "empty" and result.window.loss is None
    assert result.attempted_steps == result.engine_samples == engine.optimizer.checks == 0
    assert not engine.masks


def test_zero3_overflow_skips_and_next_finite_window_applies():
    engine = FakeEngine(model())
    backend = Zero3SFTBackend(engine, config())
    before = copy.deepcopy(engine.module.state_dict())
    hook = engine.module.lm_head.weight.register_hook(lambda grad: grad * float("nan"))
    try:
        result = backend.run_window(batch(1), SFTGOLoss())
    finally:
        hook.remove()
    assert result.outcome == "overflow_skipped" and result.applied_steps == 0
    assert result.attempted_steps == result.skipped_steps == 1
    assert not engine.optimizer.optimizer.state
    for name, value in engine.module.state_dict().items():
        assert torch.equal(value, before[name])
    result = backend.run_window(batch(1), SFTGOLoss())
    assert result.outcome == "applied" and result.applied_steps == result.skipped_steps == 1
    assert result.attempted_steps == result.engine_samples == 2


@pytest.mark.parametrize("fault", ["forward", "backward", "overflow_check", "step", "outcome", "counter",
                                 "backward_count", "forward_counter", "overflow_unknown"])
def test_zero3_partial_failure_requires_reconstruction(monkeypatch, fault):
    engine = FakeEngine(model())
    backend = Zero3SFTBackend(engine, config())
    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")
    if fault in ("forward", "backward", "step"):
        original = getattr(engine, fault)
        def partial(*args, **kwargs):
            original(*args, **kwargs)
            fail()
        monkeypatch.setattr(engine, fault, partial)
    elif fault == "overflow_check":
        monkeypatch.setattr(engine.optimizer, "check_overflow", fail)
    elif fault == "outcome":
        monkeypatch.setattr(engine, "was_step_applied", lambda: None)
    elif fault == "backward_count":
        original = engine.backward
        def uncounted(loss, **kwargs):
            original(loss, **kwargs)
            engine._unmanaged_backward_count = 0
        monkeypatch.setattr(engine, "backward", uncounted)
    elif fault == "forward_counter":
        original = engine.forward
        def changed(*args, **kwargs):
            engine.global_samples += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(engine, "forward", changed)
    elif fault == "overflow_unknown":
        def unknown():
            engine.optimizer.overflow = None
        monkeypatch.setattr(engine.optimizer, "check_overflow", unknown)
    else:
        engine.global_samples = 1
    with pytest.raises(RuntimeError) as caught:
        backend.run_window(batch(1), SFTGOLoss())
    assert "invalidated" in caught.value.__notes__[-1]
    with pytest.raises(RuntimeError, match="reconstruct"):
        backend.run_window(batch(1), SFTGOLoss())
    backend.close()
    backend.close()
    assert engine.destroyed == 1


@pytest.mark.parametrize("fault", ["mode", "wide", "many_rows", "float_ids", "bad_id", "bad_label",
                                 "mask_shape", "mask_dtype", "label_shape", "sparse", "wrong_device"])
def test_zero3_invalid_batch_does_not_forward(monkeypatch, fault):
    engine = FakeEngine(model())
    backend = Zero3SFTBackend(engine, config())
    item = batch(33 if fault == "many_rows" else 2)
    if fault == "mode":
        engine.eval()
    elif fault == "wide":
        item.input_ids = torch.ones(2, 9, dtype=torch.long)
    elif fault == "float_ids":
        item.input_ids = item.input_ids.float()
    elif fault == "bad_id":
        item.input_ids[0, 0] = 17
    elif fault == "bad_label":
        item.labels[0, 2] = -1
    elif fault == "mask_shape":
        item.attention_mask = item.attention_mask[:, :2]
    elif fault == "mask_dtype":
        item.attention_mask = item.attention_mask.float()
    elif fault == "label_shape":
        item.labels = item.labels[:, :1]
    elif fault == "sparse":
        item.input_ids = item.input_ids.to_sparse()
    elif fault == "wrong_device":
        item.labels = item.labels.to("meta")
    with pytest.raises(ValueError):
        backend.run_window(item, SFTGOLoss())
    assert not engine.masks and engine.global_steps == 0


@pytest.mark.parametrize("key,value", [("train_micro_batch_size_per_gpu", True),
    ("train_batch_size", 1), ("managed_gradient_accumulation", True),
    ("gradient_accumulation_steps", 0), ("gradient_clipping", float("nan")),
    ("gradient_clipping", 0), ("scheduler", {}), ("fp16", {"enabled": True}),
    ("bf16", {"enabled": "true"}), ("bf16", {"bf16_optimizer_states": True})])
def test_zero3_config_rejects_unqualified_modes(key, value):
    raw = config()
    raw[key] = value
    with pytest.raises(ValueError):
        _validate_config(raw)


@pytest.mark.parametrize("key,value", [("stage", 2), ("stage", True), ("overlap_comm", True),
    ("stage3_gather_16bit_weights_on_model_save", True), ("offload_param", {"device": "nvme"}),
    ("offload_optimizer", {"device": "cpu", "ratio": 0.5}), ("zero_quantized_weights", True)])
def test_zero3_config_rejects_other_offload_modes(key, value):
    raw = config()
    raw["zero_optimization"][key] = value
    with pytest.raises(ValueError):
        _validate_config(raw)


@pytest.mark.parametrize("key,value", [("lr", 0), ("lr", float("inf")), ("eps", -1),
    ("weight_decay", True), ("weight_decay", -0.1), ("betas", [0.9, 1.0]),
    ("betas", [0.9]), ("torch_adam", True), ("fp32_optimizer_states", False), ("unknown", 1)])
def test_zero3_config_rejects_invalid_optimizer_before_allocation(key, value):
    raw = config()
    raw["optimizer"]["params"][key] = value
    with pytest.raises(ValueError):
        _validate_config(raw)


def fake_deepspeed(monkeypatch):
    import zero3_backend as backend_module
    events, engines = [], []
    @contextmanager
    def init(**kwargs):
        assert "dtype" not in kwargs
        events.append("enter")
        yield
        events.append("exit")
    def initialize(*, model, config, dist_init_required):
        assert dist_init_required is False and events[-1] == "exit"
        engine = FakeEngine(model)
        engines.append(engine)
        return engine, None, None, None
    comm = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 1, get_rank=lambda: 0)
    ds = SimpleNamespace(__version__=DEEPSPEED_VERSION, comm=comm, zero=SimpleNamespace(Init=init), initialize=initialize)
    modules = {"deepspeed": ds,
        "deepspeed.accelerator": SimpleNamespace(get_accelerator=lambda: SimpleNamespace(device_name=lambda: "cpu")),
        "deepspeed.runtime.config": SimpleNamespace(DeepSpeedConfig=lambda raw: events.append("config")),
        "deepspeed.ops.adam": SimpleNamespace(DeepSpeedCPUAdam=FakeCPUAdam),
        "deepspeed.runtime.zero.stage3": SimpleNamespace(DeepSpeedZeroOptimizer_Stage3=FakeZeroOptimizer)}
    original_import = backend_module.importlib.import_module
    monkeypatch.setattr(backend_module, "importlib", SimpleNamespace(import_module=
                        lambda name: modules[name] if name in modules else original_import(name)))
    def factory():
        assert events[-1] == "enter"
        events.append("factory")
        network = model()
        for param in network.parameters():
            param.ds_numel = param.numel()
            param.ds_tensor = param.detach()
        return network
    return ds, factory, events, engines


def test_zero3_factory_is_inside_library_context_and_config_is_detached(monkeypatch):
    _, factory, events, engines = fake_deepspeed(monkeypatch)
    raw = config()
    backend = Zero3SFTBackend.initialize(factory, config=raw,
                                        expected_parameters=sum(p.numel() for p in model().parameters()))
    assert events == ["config", "enter", "factory", "exit"]
    raw["gradient_accumulation_steps"] = 99
    assert backend.run_window(batch(1), SFTGOLoss()).outcome == "applied"
    backend.close()
    assert engines[0].destroyed == 1


@pytest.mark.parametrize("counts", [(True, 0, 0), (1, 2, 0), (-1, 0, 0)])
def test_zero3_attachment_refuses_invalid_engine_counters(counts):
    engine = FakeEngine(model())
    engine.global_steps, engine.skipped_steps, engine.global_samples = counts
    with pytest.raises(RuntimeError, match="counters"):
        Zero3SFTBackend(engine, config())


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_zero3_factory_invalid_count_does_not_import_backend(monkeypatch, count):
    _, factory, events, engines = fake_deepspeed(monkeypatch)
    with pytest.raises(ValueError, match="parameter count"):
        Zero3SFTBackend.initialize(factory, config=config(), expected_parameters=count)
    assert not events and not engines


@pytest.mark.parametrize("fault", ["version", "no_group", "world", "rank", "count", "checkpointing", "dtype"])
def test_zero3_factory_refuses_wrong_library_group_or_partition(monkeypatch, fault):
    ds, factory, events, engines = fake_deepspeed(monkeypatch)
    count = sum(p.numel() for p in model().parameters())
    if fault == "version":
        ds.__version__ = "0.0"
    elif fault == "no_group":
        ds.comm.is_initialized = lambda: False
    elif fault == "world":
        ds.comm.get_world_size = lambda: 2
    elif fault == "rank":
        ds.comm.get_rank = lambda: 1
    elif fault == "count":
        count += 1
    elif fault in ("checkpointing", "dtype"):
        original = factory
        def factory():
            network = original()
            if fault == "checkpointing":
                network.activation_checkpointing = False
            else:
                next(network.parameters()).ds_tensor = torch.zeros(1, dtype=torch.bfloat16)
            return network
    with pytest.raises((ValueError, RuntimeError)):
        Zero3SFTBackend.initialize(factory, config=config(), expected_parameters=count)
    assert not engines
    if fault in ("version", "no_group", "world", "rank"):
        assert not events


def test_zero3_post_initialize_failure_destroys_engine(monkeypatch):
    ds, factory, _, engines = fake_deepspeed(monkeypatch)
    original = ds.initialize
    def initialize(**kwargs):
        result = original(**kwargs)
        result[0].optimizer.dtype = torch.bfloat16
        return result
    ds.initialize = initialize
    with pytest.raises(RuntimeError, match="precision"):
        Zero3SFTBackend.initialize(factory, config=config(),
            expected_parameters=sum(p.numel() for p in model().parameters()))
    assert engines[0].destroyed == 1


@pytest.mark.parametrize("version", ["0.19.6", "0.19.6+cmodels.2", "0.19.7"])
def test_zero3_factory_refuses_unqualified_native_state_build(monkeypatch, version):
    ds, factory, events, engines = fake_deepspeed(monkeypatch)
    ds.__version__ = version
    with pytest.raises(RuntimeError, match="DeepSpeed"):
        Zero3SFTBackend.initialize(factory, config=config(),
            expected_parameters=sum(p.numel() for p in model().parameters()))
    assert not events and not engines
