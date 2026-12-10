import os, sys, torch
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import TinyLanguageModel, TrainingRunConfig

def _model():
    return TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4,
                             n_layers=2, n_kv_heads=2, seq_len=16)

def test_forward_shape():
    m = _model()
    ids = torch.randint(1, 64, (3, 12))
    out = m(ids)
    assert out.shape == (3, 12, 64)

def test_causality():
    m = _model().eval()
    ids = torch.randint(1, 64, (1, 10))
    with torch.no_grad():
        base = m(ids)
        ids2 = ids.clone(); ids2[0, 7] = (ids2[0, 7] % 60) + 1
        alt = m(ids2)
    assert torch.allclose(base[0, :7], alt[0, :7], atol=1e-5)
    assert not torch.allclose(base[0, 7], alt[0, 7], atol=1e-5)

def test_rope_is_positional():
    from main import _apply_rope, _rope_cache
    cos, sin = _rope_cache(4, 8, 10000.0, torch.device("cpu"), torch.float32)
    x = torch.ones(1, 1, 4, 8)  # identical vector at every position
    r = _apply_rope(x, cos, sin)
    # position 0 is the identity rotation; later positions rotate differently
    assert torch.allclose(r[0, 0, 0], x[0, 0, 0], atol=1e-5)      # pos 0 == input
    assert not torch.allclose(r[0, 0, 0], r[0, 0, 1], atol=1e-4)  # pos 0 != pos 1
    assert not torch.allclose(r[0, 0, 1], r[0, 0, 2], atol=1e-4)  # pos 1 != pos 2


def test_rope_cache_reuses_device_dtype_tensors():
    from main import _rope_cache
    if hasattr(_rope_cache, "cache_clear"):
        _rope_cache.cache_clear()

    cos1, sin1 = _rope_cache(8, 8, 10000.0, torch.device("cpu"), torch.float32)
    cos2, sin2 = _rope_cache(8, 8, 10000.0, torch.device("cpu"), torch.float32)

    assert cos1.data_ptr() == cos2.data_ptr()
    assert sin1.data_ptr() == sin2.data_ptr()
    assert cos1.dtype == torch.float32
    assert cos1.device.type == "cpu"


def test_config_has_decoder_fields():
    c = TrainingRunConfig(mode="scratch")
    for f in ("n_layers", "n_kv_heads", "seq_len", "rope_theta", "d_ff"):
        assert hasattr(c, f)


def test_model_canonicalizes_zero_shape_sentinels():
    model = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4,
        n_kv_heads=0, d_ff=0)

    assert model.n_kv_heads == 4
    assert model.d_ff == 128


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"d_model": 20, "num_heads": 4}, "head_dim"),
        ({"d_model": 32, "num_heads": 4, "n_kv_heads": 3}, "n_kv_heads"),
        ({"d_model": 32, "num_heads": 4, "n_kv_heads": False}, "boolean"),
        ({"d_model": 32, "num_heads": 4, "d_ff": False}, "boolean"),
        ({"d_model": 32, "num_heads": 4, "rope_theta": float("nan")}, "rope_theta"),
        ({"d_model": 32, "num_heads": 4, "moe_aux_coef": float("inf")}, "moe_aux_coef"),
        ({"d_model": 32, "num_heads": 4, "use_mla": True,
          "n_kv_heads": 2}, "n_kv_heads == num_heads"),
        ({"d_model": 32, "num_heads": 4, "use_moe": True,
          "num_experts": 1}, "num_experts >= 2"),
        ({"d_model": 32, "num_heads": 4, "use_moe": True,
          "num_experts": 2, "moe_top_k": 3}, "moe_top_k"),
        ({"d_model": 32, "num_heads": 4, "use_moe": False,
          "num_experts": 2}, "num_experts == 0"),
    ],
)
def test_model_rejects_invalid_semantic_config(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TinyLanguageModel(vocab_size=64, **kwargs)


def _checkpoint_model(enabled):
    return TinyLanguageModel(
        vocab_size=32, d_model=16, num_heads=4, n_kv_heads=2,
        n_layers=2, seq_len=8, d_ff=32, activation_checkpointing=enabled,
    )


@pytest.mark.parametrize("enabled", [0, 1, None, "false"])
def test_activation_checkpointing_rejects_nonboolean_setting(enabled):
    with pytest.raises(ValueError, match="activation_checkpointing.*boolean"):
        _checkpoint_model(enabled)


@pytest.mark.parametrize("extra", [
    {"use_moe": True, "num_experts": 2},
    {"use_mla": True},
])
def test_activation_checkpointing_rejects_noncanonical_blocks(extra):
    with pytest.raises(ValueError, match="activation_checkpointing.*dense Llama"):
        TinyLanguageModel(activation_checkpointing=True, **extra)


@pytest.mark.parametrize("enabled,training,grad_enabled,expected", [
    (False, True, True, 0), (True, False, True, 0),
    (True, True, False, 0), (True, True, True, 2),
])
def test_activation_checkpointing_only_dispatches_for_grad_training(
    monkeypatch, enabled, training, grad_enabled, expected,
):
    import torch.utils.checkpoint as checkpoint_api

    real_checkpoint = checkpoint_api.checkpoint
    calls = []

    def observed_checkpoint(function, *args, **kwargs):
        calls.append((function, kwargs.copy()))
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(checkpoint_api, "checkpoint", observed_checkpoint)
    model = _checkpoint_model(enabled).train(training)
    mask = torch.ones((1, 8), dtype=torch.bool)
    with torch.set_grad_enabled(grad_enabled):
        model(torch.ones((1, 8), dtype=torch.long), attention_mask=mask)
    assert len(calls) == expected
    for index, (function, kwargs) in enumerate(calls):
        assert function is model.blocks[index]
        assert kwargs["use_reentrant"] is False
        assert kwargs["preserve_rng_state"] is True
        assert kwargs["attention_mask"] is mask


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("freeze_embeddings", [False, True])
def test_activation_checkpointing_preserves_grouped_loss_gradients_and_updates(
    masked, bf16, freeze_embeddings,
):
    from main import SFTGOLoss

    baseline = _checkpoint_model(False)
    checkpointed = _checkpoint_model(True)
    checkpointed.load_state_dict(baseline.state_dict(), strict=True)
    assert checkpointed.state_dict().keys() == baseline.state_dict().keys()
    for model in (baseline, checkpointed):
        model.embed.weight.requires_grad_(not freeze_embeddings)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-3)
                  for model in (baseline, checkpointed)]
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [9, 8, 7, 6, 5, 4, 0, 0]])
    mask = ids.ne(0)
    labels = ids.clone()
    labels[:, :2] = -100
    labels[~mask] = -100
    belief_mask = torch.zeros_like(ids, dtype=torch.float32)
    belief_mask[:, 3:5] = 1
    difficulty = torch.tensor([0.2, 0.8])
    criterion = SFTGOLoss(alpha=0.5, num_groups=2, alpha_diff=0.2)
    for _ in range(2):
        results = []
        for model, optimizer in zip((baseline, checkpointed), optimizers):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                logits = model(ids, attention_mask=mask if masked else None)
                loss, _metrics = criterion(
                    logits, labels, attention_mask=mask,
                    doxastele_mask=belief_mask, group_importance=difficulty,
                )
            loss.backward()
            results.append((logits.detach(), loss.detach()))
        for actual, expected in zip(results[1], results[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for left, right in zip(baseline.parameters(), checkpointed.parameters()):
            if left.requires_grad:
                assert left.grad is not None and right.grad is not None
                torch.testing.assert_close(right.grad, left.grad, rtol=0, atol=0)
            else:
                assert left.grad is None and right.grad is None
        for optimizer in optimizers:
            optimizer.step()
        for left, right in zip(baseline.parameters(), checkpointed.parameters()):
            torch.testing.assert_close(right, left, rtol=0, atol=0)
            left_state = optimizers[0].state[left]
            right_state = optimizers[1].state[right]
            assert right_state.keys() == left_state.keys()
            for key in left_state:
                torch.testing.assert_close(right_state[key], left_state[key], rtol=0, atol=0)


def test_activation_checkpointing_reduces_saved_tensor_bytes():
    def saved_bytes(model):
        sizes = []

        def pack(tensor):
            sizes.append(tensor.numel() * tensor.element_size())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = model(torch.ones((2, 8), dtype=torch.long))
        assert result.requires_grad
        return sum(sizes)

    assert saved_bytes(_checkpoint_model(True)) < saved_bytes(_checkpoint_model(False))


def test_activation_checkpointing_preserves_rng_during_recomputation(monkeypatch):
    import copy
    import types
    from main import _LlamaBlock

    baseline = _checkpoint_model(False)

    def stochastic_forward(self, hidden, cos, sin, **kwargs):
        hidden = torch.nn.functional.dropout(hidden, p=0.25, training=self.training)
        return _LlamaBlock.forward(self, hidden, cos, sin, **kwargs)

    for block in baseline.blocks:
        monkeypatch.setattr(block, "forward", types.MethodType(stochastic_forward, block))
    checkpointed = copy.deepcopy(baseline)
    checkpointed.activation_checkpointing = True
    with torch.random.fork_rng(devices=[]):
        start = torch.get_rng_state()
        left = baseline(torch.ones((2, 8), dtype=torch.long))
        left.square().mean().backward()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(start)
        right = checkpointed(torch.ones((2, 8), dtype=torch.long))
        right.square().mean().backward()
        assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(right, left, rtol=0, atol=0)
    for expected, actual in zip(baseline.parameters(), checkpointed.parameters()):
        assert expected.grad is not None and actual.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


def test_activation_checkpointing_default_and_inference_compatibility():
    baseline = _model().eval()
    assert baseline.activation_checkpointing is False
    checkpointed = _model().eval()
    checkpointed.activation_checkpointing = True
    checkpointed.load_state_dict(baseline.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(checkpointed(ids), baseline(ids), rtol=0, atol=0)
        actual, _ = checkpointed._forward_with_kv_cache(ids)
        expected, _ = baseline._forward_with_kv_cache(ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
