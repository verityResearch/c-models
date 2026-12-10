"""CPU tests for the per-expert LoRA in scripts/qexperts.py (no CUDA / bitsandbytes needed): B=0 equals the base path, finite-difference
gradients, and the grouped delta equals a dense (W + s*B@A) per-expert reference."""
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

E_, H, I, K, T, R = 5, 12, 6, 2, 17, 3


@pytest.fixture(autouse=True)
def _fp64_fallback(monkeypatch):
    """torch grouped_mm has no float64 kernel; the transformers fallback (same maths, differentiable) lets the checks run in double."""
    from transformers.integrations import moe
    monkeypatch.setattr(moe, "_can_use_grouped_mm", lambda *a, **k: False)


class Dummy(nn.Module):
    num_experts, has_gate, has_bias, is_transposed = E_, True, False, False
    act_fn = staticmethod(F.silu)
    _apply_gate = _default_apply_gate

    def __init__(self, dtype=torch.float64):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.gate_up_proj = nn.Parameter(torch.randn(E_, 2 * I, H, generator=g, dtype=dtype), requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(E_, H, I, generator=g, dtype=dtype), requires_grad=False)


def routing(dtype=torch.float64):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(T, H, generator=g, dtype=dtype)
    idx = torch.stack([torch.randperm(E_, generator=g)[:K] for _ in range(T)])
    wts = torch.softmax(torch.randn(T, K, generator=g, dtype=dtype), -1)
    return x, idx, wts


def lora(randomise_b=True):
    m = qexperts.ExpertLoRA(E_, H, I, R, alpha=6.0, device="cpu").double()
    if randomise_b:
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            m.elo_B_gu.copy_(torch.randn(m.elo_B_gu.shape, generator=g, dtype=torch.float64) * 0.1)
            m.elo_B_dn.copy_(torch.randn(m.elo_B_dn.shape, generator=g, dtype=torch.float64) * 0.1)
    return m


def run(ex, lo, x, idx, wts):
    with qexperts.lora_grouped_linear(ex, lo):
        return grouped_mm_experts_forward(ex, x, idx, wts)


def test_zero_b_equals_base():
    ex, (x, idx, wts) = Dummy(), routing()
    lo = lora(randomise_b=False)
    assert torch.equal(run(ex, lo, x, idx, wts), grouped_mm_experts_forward(ex, x, idx, wts))


def test_patch_is_restored():
    from transformers.integrations import moe
    before = moe._grouped_linear
    with qexperts.lora_grouped_linear(Dummy(), lora()):
        assert moe._grouped_linear is not before
    assert moe._grouped_linear is before


def test_grouped_equals_dense_reference():
    ex, (x, idx, wts) = Dummy(), routing()
    lo = lora()
    got = run(ex, lo, x, idx, wts)
    s = lo.scale
    out = torch.zeros_like(x)
    for t in range(T):
        for k in range(K):
            e = int(idx[t, k])
            wgu = ex.gate_up_proj[e] + s * lo.elo_B_gu[e] @ lo.elo_A_gu[e]
            wdn = ex.down_proj[e] + s * lo.elo_B_dn[e] @ lo.elo_A_dn[e]
            gate, up = (wgu @ x[t]).chunk(2)
            out[t] += wts[t, k] * (wdn @ (F.silu(gate) * up))
    assert torch.allclose(got, out, atol=1e-9, rtol=1e-9)


def test_finite_difference_gradients():
    ex, (x, idx, wts) = Dummy(), routing()
    lo = lora()
    probe = torch.randn(T, H, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    names = ["elo_A_gu", "elo_B_gu", "elo_A_dn", "elo_B_dn"]
    base = {n: getattr(lo, n).detach().clone() for n in names}

    loss = (run(ex, lo, x, idx, wts) * probe).sum()
    loss.backward()
    for n in names:
        analytic = getattr(lo, n).grad.clone()
        p = getattr(lo, n)
        flat = p.data.view(-1)
        for i in torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(5))[:6].tolist():
            old = float(flat[i])
            eps = 1e-6
            flat[i] = old + eps
            hi = float((run(ex, lo, x, idx, wts) * probe).sum())
            flat[i] = old - eps
            lo_ = float((run(ex, lo, x, idx, wts) * probe).sum())
            flat[i] = old
            assert abs((hi - lo_) / (2 * eps) - float(analytic.view(-1)[i])) < 1e-5 * max(1.0, abs(float(analytic.view(-1)[i]))), (n, i)
    assert base["elo_A_gu"].equal(lo.elo_A_gu.detach())


def test_b_gets_gradient_at_zero_and_a_does_not():
    ex, (x, idx, wts) = Dummy(), routing()
    lo = lora(randomise_b=False)
    run(ex, lo, x, idx, wts).sum().backward()
    assert lo.elo_B_gu.grad.abs().sum() > 0 and lo.elo_B_dn.grad.abs().sum() > 0
    assert lo.elo_A_gu.grad.abs().sum() == 0 and lo.elo_A_dn.grad.abs().sum() == 0


def test_param_names_avoid_peft_substring():
    assert not any("lora_" in n for n, _ in lora().named_parameters())


def test_parse_layers():
    f = qexperts.parse_layers("every:4")
    assert [i for i in range(40) if f(i)] == list(range(3, 40, 4))
    assert [i for i in range(40) if qexperts.parse_layers("every:4@23")(i)] == [23, 27, 31, 35, 39]
    assert qexperts.parse_layers("all")(7) and qexperts.parse_layers("1,5")(5) and not qexperts.parse_layers("1,5")(2)
    with pytest.raises(ValueError):
        qexperts.parse_layers("every:0")
