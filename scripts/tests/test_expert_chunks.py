"""CPU tests for the chunked experts forward in scripts/qexperts.py (no CUDA / bitsandbytes): C=4 equals C=1 for the output and the
input gradient, with and without ExpertLoRA, against a dense fake-experts module (as test_expert_lora.py), and the --expert-chunks
flag validation in train_gpu_teachers.py."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qexperts  # noqa: E402
sys.modules.pop("qexperts", None)  # test_train_gpu_teachers asserts the trainer does not import it by default
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.integrations.moe import grouped_mm_experts_forward, _default_apply_gate  # noqa: E402

E_, H, I, K, T, R = 8, 12, 6, 2, 23, 3


@pytest.fixture(autouse=True)
def _fp64_fallback(monkeypatch):
    from transformers.integrations import moe
    monkeypatch.setattr(moe, "_can_use_grouped_mm", lambda *a, **k: False)


class Dummy(nn.Module):
    num_experts, has_gate, has_bias, is_transposed, is_concatenated = E_, True, False, False, True
    act_fn = staticmethod(F.silu)
    _apply_gate = _default_apply_gate

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.gate_up_proj = nn.Parameter(torch.randn(E_, 2 * I, H, generator=g, dtype=torch.float64), requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(E_, H, I, generator=g, dtype=torch.float64), requires_grad=False)


def routing():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(T, H, generator=g, dtype=torch.float64, requires_grad=True)
    idx = torch.stack([torch.randperm(E_, generator=g)[:K] for _ in range(T)])
    wts = torch.softmax(torch.randn(T, K, generator=g, dtype=torch.float64), -1)
    return x, idx, wts


def lora():
    torch.manual_seed(7)  # A is drawn from the global RNG: both instances must match
    m = qexperts.ExpertLoRA(E_, H, I, R, alpha=6.0, device="cpu").double()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        m.elo_B_gu.copy_(torch.randn(m.elo_B_gu.shape, generator=g, dtype=torch.float64) * 0.1)
        m.elo_B_dn.copy_(torch.randn(m.elo_B_dn.shape, generator=g, dtype=torch.float64) * 0.1)
    return m


def chunked(ex, chunks, x, idx, wts, lo=None, ckpt=True):
    ce = E_ // chunks

    def weights(c):
        return ex.gate_up_proj[c * ce:(c + 1) * ce], ex.down_proj[c * ce:(c + 1) * ce]
    return qexperts.chunked_experts_forward(ex, weights, chunks, x, idx, wts, lora=lo, ckpt=ckpt)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def fwd_bwd(fn):
    x, idx, wts = routing()
    y = fn(x, idx, wts)
    (y * torch.linspace(0.5, 1.5, H, dtype=torch.float64)).sum().backward()
    return y.detach(), x.grad.detach()


@pytest.mark.parametrize("ckpt", [True, False])
def test_four_chunks_equal_one_chunk_output_and_input_gradient(ckpt):
    ex = Dummy()
    y1, g1 = fwd_bwd(lambda x, i, w: chunked(ex, 1, x, i, w, ckpt=ckpt))
    y4, g4 = fwd_bwd(lambda x, i, w: chunked(ex, 4, x, i, w, ckpt=ckpt))
    yr, gr = fwd_bwd(lambda x, i, w: grouped_mm_experts_forward(ex, x, i, w))
    assert rel(y1, yr) < 1e-9 and rel(g1, gr) < 1e-9       # C=1 is the plain transformers forward
    assert rel(y4, y1) < 0.01 and rel(g4, g1) < 0.01
    assert g4.abs().sum() > 0


def test_chunked_with_expert_lora_equals_unchunked_and_lora_gradients_match():
    ex = Dummy()
    lo1, lo4, lor = lora(), lora(), lora()
    y1, g1 = fwd_bwd(lambda x, i, w: chunked(ex, 1, x, i, w, lo=lo1))
    y4, g4 = fwd_bwd(lambda x, i, w: chunked(ex, 4, x, i, w, lo=lo4))

    def ref(x, i, w):
        with qexperts.lora_grouped_linear(ex, lor):
            return grouped_mm_experts_forward(ex, x, i, w)
    yr, _ = fwd_bwd(ref)
    assert rel(y1, yr) < 1e-9
    assert rel(y4, y1) < 0.01 and rel(g4, g1) < 0.01
    for n in ("elo_A_gu", "elo_B_gu", "elo_A_dn", "elo_B_dn"):   # every expert's A/B row gets the same gradient: consistent indexing
        a, b = getattr(lo1, n).grad, getattr(lo4, n).grad
        assert b.abs().sum() > 0 and rel(b, a) < 0.01, n
    assert rel(y1, fwd_bwd(lambda x, i, w: chunked(ex, 1, x, i, w))[0]) > 1e-3   # the LoRA actually changed the output


def test_chunk_count_must_divide_experts():
    ex, (x, idx, wts) = Dummy(), routing()
    with pytest.raises(ValueError):
        chunked(ex, 3, x, idx, wts)


def _trainer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_gpu_teachers_for_chunks", Path(__file__).resolve().parents[1] / "train_gpu_teachers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(tmp_path):
    import hashlib
    import json
    row = {"id": "r1", "domain": "strict_c", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(row) + "\n")
    return ["--domain", "strict_c", "--corpus", str(p), "--corpus-sha256", hashlib.sha256(p.read_bytes()).hexdigest(),
            "--base", str(tmp_path), "--base-repo", "x/y", "--base-revision", "a" * 40, "--governed-base-sha256", "b" * 64,
            "--track", "t1v1", "--output", str(tmp_path / "out")]


def test_expert_chunks_flag_refuses_below_one_and_needs_nf4(tmp_path):
    t = _trainer()
    base = _args(tmp_path)
    with pytest.raises(SystemExit) as err:
        t.main(base + ["--gpu-experts", "nf4", "--max-cpu-memory", "100GiB", "--expert-chunks", "0"])
    assert "--expert-chunks must be >= 1" in str(err.value)
    with pytest.raises(SystemExit) as err:
        t.main(base + ["--expert-chunks", "4"])
    assert "needs --gpu-experts nf4" in str(err.value)
    with pytest.raises(SystemExit) as err:           # N == 1 without nf4 is today's path: it gets past the flag checks
        t.main(base + ["--expert-chunks", "1", "--world-size", "2"])
    assert "multiple of --world-size" in str(err.value)


def test_install_picks_class_by_chunks(monkeypatch):
    seen = []

    class FakeQ(nn.Module):
        def __init__(self, mod, dev, **kw):
            super().__init__()
            seen.append((type(self).__name__, kw))
            self.layer_index = None
    monkeypatch.setattr(qexperts, "QuantExperts", type("QuantExperts", (FakeQ,), {}))
    monkeypatch.setattr(qexperts, "QuantExpertsChunked", type("QuantExpertsChunked", (FakeQ,), {}))

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros(1))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = Mlp()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer()])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    # install() probes a cuda sibling parameter with next(...); shadow the builtin in the module so the CPU-only test gets a device.
    monkeypatch.setattr(qexperts, "next", lambda it, *d: type("P", (), {"device": "cpu"})(), raising=False)
    assert qexperts.install(Model(), log=lambda *a: None, chunks=1) == 1
    assert qexperts.install(Model(), log=lambda *a: None, chunks=4) == 1
    assert seen == [("QuantExperts", {}), ("QuantExpertsChunked", {"chunks": 4})]
    with pytest.raises(ValueError):
        qexperts.install(Model(), log=lambda *a: None, chunks=0)


def test_two_optimizer_steps_no_nan_chunked():
    """Bug A regression: a second optimizer step must not NaN. Two fwd/bwd/step cycles on the dense-fallback chunked path
    (C=4), training a small upstream parameter whose gradient flows back through the chunked experts; grads stay finite."""
    import torch.nn.functional as F
    ex, (x0, idx, wts) = Dummy(), routing()
    lo = lora()
    cw = lambda c: (ex.gate_up_proj[c * (E_ // 4):(c + 1) * (E_ // 4)], ex.down_proj[c * (E_ // 4):(c + 1) * (E_ // 4)])
    up = nn.Parameter(torch.zeros(H, H, dtype=torch.float64))  # upstream trainable; grad reaches it through the experts
    opt = torch.optim.Adam([up] + list(lo.parameters()), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        x = x0 + x0 @ up
        from torch.utils.checkpoint import checkpoint as _ckpt
        y = _ckpt(lambda h: qexperts.chunked_experts_forward(ex, cw, 4, h, idx, wts, lora=lo, ckpt=True),
                  x, use_reentrant=False)  # outer checkpoint = the trainer's whole-layer recompute that triggered the NaN
        loss = y.float().pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss), "loss NaN"
        assert up.grad is not None and torch.isfinite(up.grad).all(), "upstream grad NaN through chunked experts"
        for p in lo.parameters():
            assert torch.isfinite(p.grad).all()
        opt.step()
    assert torch.isfinite(up).all()
