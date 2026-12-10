"""GPU test (skipped without CUDA/bitsandbytes/transformers and a Qwen3.5-MoE base snapshot in QX_BASE): QuantExperts against the bf16
reference on random weights. NF4 on gaussian weights gives a relative output error around 0.16 (agent's measurement); real weights are better."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("bitsandbytes")
pytest.importorskip("transformers")
if not torch.cuda.is_available() or not os.environ.get("QX_BASE"):
    pytest.skip("needs CUDA and QX_BASE=<Qwen3.5-MoE snapshot dir>", allow_module_level=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_quant_experts_close_to_bf16_reference():
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts
    import qexperts
    cfg = AutoConfig.from_pretrained(os.environ["QX_BASE"])
    tc = cfg.text_config if hasattr(cfg, "text_config") else cfg
    tc._experts_implementation = "eager"
    torch.manual_seed(0)
    ref = Qwen3_5MoeExperts(tc)
    with torch.no_grad():
        ref.gate_up_proj.normal_(0, 0.02)
        ref.down_proj.normal_(0, 0.02)
    ref = ref.to("cuda:0", torch.bfloat16)
    q = qexperts.QuantExperts(ref, "cuda:0")
    tokens, k = 512, tc.num_experts_per_tok
    x = torch.randn(tokens, tc.hidden_size, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.stack([torch.randperm(tc.num_experts, device="cuda:0")[:k] for _ in range(tokens)])
    wts = torch.softmax(torch.randn(tokens, k, device="cuda:0"), -1).to(torch.bfloat16)
    with torch.no_grad():
        y_ref = ref(x, idx, wts)
    y = q(x, idx, wts)
    y.sum().backward()
    rel = ((y - y_ref).float().norm() / y_ref.float().norm()).item()
    assert rel < 0.25 and x.grad is not None and torch.isfinite(x.grad).all()
