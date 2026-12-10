import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
from main import TinyLanguageModel, inject_lora_adapters, LoRALinear


def test_lora_targets_attention_projections_and_head():
    m = TinyLanguageModel(vocab_size=32, d_model=16, num_heads=4, n_layers=3)
    count = inject_lora_adapters(m, rank=2, alpha=4.0)
    # default targets q_proj + v_proj per block + lm_head
    assert count == 2 * m.n_layers + 1
    wrapped = {n for n, mod in m.named_modules() if isinstance(mod, LoRALinear)}
    assert any(n.endswith("q_proj") for n in wrapped)
    assert any(n.endswith("v_proj") for n in wrapped)
    assert "lm_head" in wrapped
    # untargeted projections stay plain Linear
    assert not any(n.endswith("k_proj") for n in wrapped)


def test_lora_freezes_base_and_leaves_adapters_trainable():
    m = TinyLanguageModel(vocab_size=32, d_model=16, num_heads=4, n_layers=2)
    inject_lora_adapters(m, rank=2)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
