# llama.cpp b10950 LoRA-reorder converter patch
> Status: current (verified 2026-10-02)

`convert_lora_to_gguf.py` in llama.cpp b10950 cannot convert LoRA adapters on
`qwen3_5_moe` linear-attention layers. `_reorder_v_heads` reshapes the tensor,
which fails on a rank-r factor. This patch applies the same head-reorder index
permutation to the matching factor instead: rows of `lora_b` for output-dim
reorders, and columns of `lora_a` for the input-dim `out_proj` reorder. The
plain-tensor path is unchanged.

Exactness: over all 90 linear-attention modules of the T1V1 strict-C step-10
adapter, `orig_reorder(B @ A)` equals the converted factors' product with max
abs diff 0.0 (float32). Pins: `docs/reference/catalog/teacher-retrain-pins-20261002.json`.

Reproduce (fails closed on any base or patched sha256 mismatch):

```bash
python3 scripts/vendor/llama_cpp_b10950_lora_reorder/apply.py --llama <llama.cpp-b10950> --out <dir>
```

## Expert LoRA adapter (spec 2026-10-10)

The patch also makes the converter emit a separate `expert-lora.gguf` next to
the attention adapter when the checkpoint has `expert_lora.safetensors`
(`scripts/qexperts.py` `save_expert_lora`; llama.cpp keeps one alpha per
adapter file). `expert_lora_gguf.py` (copied and pinned by `apply.py`, also a
standalone CLI) writes, per trained layer N, Q8_0 `blk.N.ffn_{gate,up,down}_exps.weight.lora_{a,b}`
(gate and up share `gate_up.lora_A`; their B halves are rows `0:I` / `I:2I`),
numpy layout `(E, P, in)` / `(E, out, P)`, with the trained rank R zero-padded to
`P = 32*ceil(R/32)` (Q8_0 needs `ne[0] % 32 == 0`) and
`adapter.lora.alpha = alpha_trained * P / R`, so `alpha/rank` is unchanged. It
fails closed on missing keys, shape / rank / layer mismatches against
`adapter_config.json`'s `expert_lora` block, and unexpected tensors. Tests:
`scripts/tests/test_expert_lora_gguf.py` (round-trip within Q8_0 tolerance,
padding exactness, fail-closed cases).
