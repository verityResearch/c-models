"""Tests for the Mixture-of-Experts (MoE) path in the from-scratch trainer.

Covers: routed-expert forward + load-balance aux loss, training convergence, the
dense path staying a no-op, and the arch=llama MoE GGUF export round-trip.
"""
import os
import sys
import tempfile

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gguf as gguf_lib
from tokenizer import ReasoningTokenizer
from main import TinyLanguageModel, TrainingRunConfig, _MoEFFN, _SwiGLU, \
    create_train_from_scratch_trainer
from export_gguf import export_model_to_gguf, config_from_state


def test_moe_ffn_shape_and_aux():
    ffn = _MoEFFN(d_model=32, d_ff=64, num_experts=4, top_k=2)
    x = torch.randn(2, 5, 32)
    y = ffn(x)
    assert y.shape == x.shape
    # aux is a differentiable scalar (grad flows via the router prob mass)
    assert ffn.aux_loss is not None and ffn.aux_loss.requires_grad
    assert float(ffn.aux_loss.detach()) > 0.0


def test_moe_ffn_forward_does_not_branch_on_tensor_bool(monkeypatch):
    def fail_tensor_bool(_self):
        raise AssertionError("tensor bool branch forces accelerator sync")

    monkeypatch.setattr(torch.Tensor, "__bool__", fail_tensor_bool)
    ffn = _MoEFFN(d_model=32, d_ff=64, num_experts=4, top_k=2)

    y = ffn(torch.randn(2, 5, 32))

    assert y.shape == (2, 5, 32)


def test_moe_ffn_requires_two_experts():
    try:
        _MoEFFN(d_model=8, d_ff=16, num_experts=1, top_k=1)
    except ValueError:
        return
    raise AssertionError("expected ValueError for num_experts < 2")


def test_model_enables_moe_blocks():
    m = TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
                          use_moe=True, num_experts=4, moe_top_k=2)
    assert m.use_moe and m.num_experts == 4
    assert all(b.is_moe and isinstance(b.ffn, _MoEFFN) for b in m.blocks)


def test_consume_moe_aux_accumulates_and_resets():
    m = TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
                          use_moe=True, num_experts=4, moe_top_k=2, moe_aux_coef=0.01)
    m.train()
    ids = torch.randint(1, 64, (2, 8))
    m(ids); m(ids)                       # two forwards accumulate
    aux = m.consume_moe_aux()
    assert float(aux.detach()) > 0.0
    assert float(m.consume_moe_aux().detach()) == 0.0   # reset after consume


@pytest.mark.parametrize("explicit_mask", [False, True])
def test_moe_aux_ignores_right_padding_without_changing_valid_logits(explicit_mask):
    torch.manual_seed(17)
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
        use_moe=True, num_experts=4, moe_top_k=2, moe_aux_coef=1.0,
    )
    m.train()
    ids = torch.tensor([[3, 4, 5, 2]])
    padded = F.pad(ids, (0, 4))
    mask = ids.ne(0) if explicit_mask else None
    padded_mask = padded.ne(0) if explicit_mask else None

    logits = m(ids, mask)
    aux = m.consume_moe_aux()
    padded_logits = m(padded, padded_mask)
    padded_aux = m.consume_moe_aux()

    assert torch.allclose(padded_logits[:, :ids.shape[1]], logits, atol=1e-6)
    assert torch.allclose(padded_aux, aux, atol=1e-6)


def test_moe_no_grad_and_inference_forwards_do_not_contaminate_aux():
    torch.manual_seed(23)
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
        use_moe=True, num_experts=4, moe_top_k=2,
    )
    m.train()
    ids = torch.tensor([[3, 4, 5, 2, 0, 0]])
    mask = ids.ne(0)

    with torch.no_grad():
        m(ids, mask)
    assert m._moe_aux_accum is None
    assert all(block.ffn.aux_loss is None for block in m.blocks)

    m(ids, mask)
    accumulated = m._moe_aux_accum
    assert accumulated is not None and accumulated.requires_grad
    with torch.inference_mode():
        m(ids, mask)
    assert m._moe_aux_accum is accumulated
    assert all(block.ffn.aux_loss is None for block in m.blocks)


def test_moe_masked_aux_remains_differentiable_for_router():
    torch.manual_seed(29)
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
        use_moe=True, num_experts=4, moe_top_k=1, moe_aux_coef=0.2,
    )
    m.train()
    ids = torch.tensor([[3, 4, 5, 2, 0, 0]])
    m(ids, ids.ne(0))
    aux = m.consume_moe_aux()

    assert aux.requires_grad and float(aux.detach()) > 0.0
    aux.backward()
    for block in m.blocks:
        grad = block.ffn.gate.weight.grad
        assert grad is not None and bool(grad.abs().sum() > 0)


@pytest.mark.parametrize("use_moe", [False, True])
def test_attention_mask_shape_validation_is_dense_moe_consistent(use_moe):
    kwargs = (
        {"use_moe": True, "num_experts": 4, "moe_top_k": 2}
        if use_moe else {}
    )
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=1, seq_len=16,
        **kwargs,
    )
    ids = torch.tensor([[3, 4, 5, 2], [6, 7, 2, 0]])
    same_numel_wrong_shape = torch.ones(1, ids.numel(), dtype=torch.bool)

    with pytest.raises(
        ValueError,
        match=r"attention_mask shape \(1, 8\) must match input_ids shape \(2, 4\)",
    ):
        m(ids, same_numel_wrong_shape)


@pytest.mark.parametrize("use_moe", [False, True])
def test_attention_mask_type_validation_is_dense_moe_consistent(use_moe):
    kwargs = (
        {"use_moe": True, "num_experts": 4, "moe_top_k": 2}
        if use_moe else {}
    )
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=1, seq_len=16,
        **kwargs,
    )
    ids = torch.tensor([[3, 4, 5, 2]])

    with pytest.raises(TypeError, match="attention_mask must be a torch.Tensor"):
        m(ids, [[1, 1, 1, 1]])


def test_dense_path_unaffected():
    d = TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16)
    assert not d.use_moe and isinstance(d.blocks[0].ffn, _SwiGLU)
    d.train(); d(torch.randint(1, 64, (2, 8)))
    assert float(d.consume_moe_aux()) == 0.0   # no-op for dense models


def test_moe_trains():
    torch.manual_seed(0)
    m = TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16,
                          use_moe=True, num_experts=4, moe_top_k=2)
    m.train()
    ids = torch.randint(1, 64, (2, 8))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    first = last = None
    for _ in range(25):
        opt.zero_grad()
        out = m(ids)
        loss = F.cross_entropy(out[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1))
        loss = loss + m.consume_moe_aux()
        loss.backward(); opt.step()
        val = float(loss.detach())
        if first is None:
            first = val
        last = val
    assert last < first   # grad flows through experts + router


def test_moe_gguf_export_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        m = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                              n_layers=2, n_kv_heads=2, seq_len=16,
                              use_moe=True, num_experts=4, moe_top_k=2)
        out = os.path.join(tmp, "moe.gguf")
        export_model_to_gguf(m, tok, out, target="llama.cpp")
        r = gguf_lib.GGUFReader(out)
        names = {t.name for t in r.tensors}
        for i in range(2):
            assert f"blk.{i}.ffn_gate_inp.weight" in names
            assert f"blk.{i}.ffn_gate_exps.weight" in names
            assert f"blk.{i}.ffn_up_exps.weight" in names
            assert f"blk.{i}.ffn_down_exps.weight" in names
            assert f"blk.{i}.ffn_gate.weight" not in names   # dense tensors must NOT appear
        # gate_exps ne = {n_embd, n_ff, n_expert} (llama.cpp Mixtral layout)
        ge = next(t for t in r.tensors if t.name == "blk.0.ffn_gate_exps.weight")
        assert [int(x) for x in ge.shape] == [32, 128, 4]
        meta = {f.name for f in r.fields.values()}
        assert "llama.expert_count" in meta and "llama.expert_used_count" in meta
        norm_field = r.fields["llama.expert_weights_norm"]
        assert bool(norm_field.parts[norm_field.data[0]].item()) is True


def test_config_from_state_detects_moe():
    m = TinyLanguageModel(vocab_size=48, d_model=32, num_heads=4, n_layers=2, seq_len=16,
                          use_moe=True, num_experts=4, moe_top_k=2)
    tok = type("Tok", (), {"vocab_size": 48})()
    cfg = config_from_state(m.state_dict(), tok, num_heads=4, n_kv_heads=0, seq_len=16, moe_top_k=2)
    assert cfg.use_moe and cfg.num_experts == 4 and cfg.d_ff == 128
    # a dense checkpoint stays dense
    d = TinyLanguageModel(vocab_size=48, d_model=32, num_heads=4, n_layers=2, seq_len=16)
    cfg_d = config_from_state(d.state_dict(), tok, num_heads=4, n_kv_heads=0, seq_len=16)
    assert not cfg_d.use_moe


def test_create_trainer_with_moe_config():
    cfg = TrainingRunConfig(mode="scratch", vocab_size=64, d_model=32, num_heads=4,
                            n_layers=2, seq_len=16, use_moe=True, num_experts=4, moe_top_k=2)
    trainer = create_train_from_scratch_trainer(cfg, with_reference=False)
    assert trainer.model.use_moe and trainer.model.num_experts == 4
