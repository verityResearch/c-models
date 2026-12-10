"""GPU-resident NF4 experts for Qwen3.5/3.6-MoE (fused 3D expert tensors), for QLoRA on small GPUs.

bitsandbytes only quantizes nn.Linear, so the fused routed experts (the bulk of the 35B weights) stay bf16 and the
trainer parks them on the CPU (slow: ~56 s per 4k-token row on slate). This module stores each layer's
gate_up_proj / down_proj as NF4 on the layer's GPU and dequantizes them on access (frozen weights: no grad needed),
then reuses transformers' grouped_mm experts forward. ~0.56 B/param => 40 layers ~ 18 GB over two GPUs."""
import contextlib
import hashlib
import math
import re

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.integrations import moe as _moe
from transformers.integrations.moe import grouped_mm_experts_forward, _default_apply_gate


def parse_layers(spec: str):
    """'all' | 'every:N' (layer index % N == N-1: the full-attention layers of the 3:1 hybrid) | 'i,j,k' -> predicate on a layer index."""
    spec = spec.strip()
    if spec == "all":
        return lambda i: True
    if spec.startswith("every:"):
        body, _, start = spec[6:].partition("@")      # every:N@S: skip layers below S (hybrid serving hosts keep LoRA off CPU-offloaded experts)
        n, lo = int(body), int(start or 0)
        if n < 1 or lo < 0:
            raise ValueError("every:N[@S] needs N >= 1 and S >= 0")
        return lambda i: i >= lo and i % n == n - 1
    picked = {int(x) for x in spec.split(",") if x.strip()}
    if not picked:
        raise ValueError(f"empty expert-LoRA layer spec {spec!r}")
    return lambda i: i in picked


class ExpertLoRA(nn.Module):
    """Per-expert LoRA on the fused routed experts of one layer: A [E, r, in] (uniform +-1/sqrt(in), PEFT's kaiming a=sqrt5), B [E, out, r]
    (zero, so the layer starts as the base model); fp32 parameters. The delta is added on the expert-sorted token matrix as two grouped
    matmuls, so W + BA is never materialised. Parameter names avoid the substring 'lora_' so PEFT neither freezes nor saves them."""

    def __init__(self, num_experts: int, hidden: int, inter: int, r: int, alpha: float, device):
        super().__init__()
        self.r, self.alpha, self.scale = r, alpha, alpha / r

        def a(fan_in):
            bound = 1.0 / math.sqrt(fan_in)
            return nn.Parameter(torch.empty(num_experts, r, fan_in, device=device, dtype=torch.float32).uniform_(-bound, bound))

        def b(out):
            return nn.Parameter(torch.zeros(num_experts, out, r, device=device, dtype=torch.float32))
        self.elo_A_gu, self.elo_B_gu = a(hidden), b(2 * inter)
        self.elo_A_dn, self.elo_B_dn = a(inter), b(hidden)

    def delta(self, kind: str, x, offs, experts: slice = None):
        """experts: the contiguous expert range the (expert-sorted) x / offs cover (chunked path); None = all experts."""
        A, B = (self.elo_A_gu, self.elo_B_gu) if kind == "gu" else (self.elo_A_dn, self.elo_B_dn)
        if experts is not None:
            A, B = A[experts], B[experts]
        # grouped_mm requires 16-byte-aligned strides: a bf16 rank-r operand has row stride r*2 bytes, so r=4 bf16 = 8 bytes
        # fails regardless of contiguity. Keep A/B in fp32 (rank-4 fp32 = 16 bytes) and compute the delta in fp32; the caller
        # casts the result back to the base dtype. .contiguous() handles the chunked expert-slice view.
        xf = x.to(A.dtype)   # A/B are fp32 (rank-4 fp32 = 16-byte stride, OK for grouped_mm); match them, don't force float32
        h = _moe._grouped_mm(xf, A.transpose(-2, -1).contiguous(), offs)
        return _moe._grouped_mm(h, B.transpose(-2, -1).contiguous(), offs) * self.scale


@contextlib.contextmanager
def lora_grouped_linear(experts, lora: ExpertLoRA, expert_range: slice = None):
    """Within the block, transformers' _grouped_linear also adds the expert LoRA delta for experts' gate_up / down weights.
    expert_range: which experts of the LoRA `experts` holds (the chunked path passes one chunk's slice); None = all."""
    orig = _moe._grouped_linear

    def wrapped(input, weight, offs, bias=None, is_transposed=False):
        out = orig(input, weight, offs, bias=bias, is_transposed=is_transposed)
        if weight is experts.gate_up_proj:
            kind = "gu"
        elif weight is experts.down_proj:
            kind = "dn"
        else:
            return out
        return out + lora.delta(kind, input, offs, expert_range).to(out.dtype)
    _moe._grouped_linear = wrapped
    try:
        yield
    finally:
        _moe._grouped_linear = orig


class _ChunkView:
    """Duck-typed 'experts module' for one expert chunk, as grouped_mm_experts_forward expects. The dequantised weights are
    held for the chunk's forward only, so the `weight is view.gate_up_proj` identity check in lora_grouped_linear holds."""

    def __init__(self, parent, num_experts: int, gate_up_proj, down_proj):
        self.num_experts, self.gate_up_proj, self.down_proj = num_experts, gate_up_proj, down_proj
        for a in ("act_fn", "has_gate", "has_bias", "is_transposed", "is_concatenated"):
            setattr(self, a, getattr(parent, a))

    _apply_gate = _default_apply_gate


def chunked_experts_forward(experts, chunk_weights, chunks: int, hidden_states, top_k_index, top_k_weights, lora=None, ckpt=True):
    """agent's chunked design: run grouped_mm_experts_forward once per chunk of `experts.num_experts // chunks` consecutive experts.
    chunk_weights(c) -> (gate_up_proj, down_proj) of chunk c (dequantised on call, so with ckpt=True only one chunk's bf16 copy is live
    at a time and backward recomputes it). The ExpertLoRA delta is added inside each chunk's grouped matmuls with the chunk's slice
    of A / B.

    No EP sentinels: the grouped_mm kernel leaves sentinel-tail rows (>= offsets[-1]) UNINITIALISED in both its forward output and its
    backward d_input, and with most tokens remapped to the sentinel that NaN enters d_hidden_states through the kernel's own buffer
    before any output masking can catch it. Instead, for each chunk we COMPACT to the active (token, slot) pairs whose expert falls in
    the chunk, run the forward on just those rows (one expert per row, k=1, so offsets cover exactly the active rows and nothing is
    uninitialised), and index_add_ each pair's weighted output back onto its token. A token with several experts in one chunk appears
    as several pairs and index_add sums them, reconstructing the top_k sum across chunks."""
    E, ce = experts.num_experts, experts.num_experts // chunks
    if ce * chunks != E:
        raise ValueError(f"{E} experts do not split into {chunks} chunks")
    out = hidden_states.new_zeros(hidden_states.shape)
    for c in range(chunks):
        lo, sl = c * ce, slice(c * ce, (c + 1) * ce)
        in_chunk = (top_k_index >= lo) & (top_k_index < lo + ce)   # (T, k) bool
        if not bool(in_chunk.any()):
            continue
        tok, slot = in_chunk.nonzero(as_tuple=True)                # (P,) token and top-k-slot of each active pair
        local_idx = (top_k_index[tok, slot] - lo).unsqueeze(1)     # (P, 1) expert within the chunk, no sentinels
        pair_w = top_k_weights[tok, slot].unsqueeze(1)             # (P, 1) routing weight

        def run(h_full, li, ww, c=c, sl=sl, tok=tok):  # bound now: checkpoint recomputes run() in backward, after the loop moved on
            gu, dn = chunk_weights(c)
            view = _ChunkView(experts, ce, gu, dn)
            hc = h_full[tok]                                        # (P, hidden): the active pairs' hidden states
            if lora is None:
                return grouped_mm_experts_forward(view, hc, li, ww)
            with lora_grouped_linear(view, lora, sl):
                return grouped_mm_experts_forward(view, hc, li, ww)
        if ckpt and torch.is_grad_enabled():
            yc = checkpoint(run, hidden_states, local_idx, pair_w, use_reentrant=False)
        else:
            yc = run(hidden_states, local_idx, pair_w)
        out = out.index_add(0, tok, yc.to(out.dtype))
    return out


class QuantExperts(nn.Module):
    def __init__(self, src: nn.Module, device, blocksize: int = 64):
        super().__init__()
        import bitsandbytes.functional as bnbf
        self._bnbf = bnbf
        self.lora = None
        self.layer_index = None
        for a in ("num_experts", "hidden_dim", "intermediate_dim", "act_fn", "has_gate", "has_bias", "is_transposed", "is_concatenated"):
            setattr(self, a, getattr(src, a))
        self.config = src.config
        self._q = {}
        self._quantize(src, device, blocksize)
        self.dtype = torch.bfloat16
        self._cache = None

    @staticmethod
    def _src_weight(src, name):
        w = getattr(src, name).data
        if w.device.type == "meta":  # accelerate CPU offload: the real tensor lives in the hook's weights_map
            hook = getattr(src, "_hf_hook", None)
            wm = getattr(hook, "weights_map", None)
            if wm is None: raise RuntimeError(f"experts {name} is on meta and has no offload hook")
            w = wm[name]
        return w

    def _quantize(self, src, device, blocksize):
        for name in ("gate_up_proj", "down_proj"):
            w = self._src_weight(src, name).to(device, non_blocking=False)
            packed, state = self._bnbf.quantize_4bit(w, blocksize=blocksize, compress_statistics=True, quant_type="nf4")
            self.register_buffer(name + "_q", packed, persistent=False)
            self._q[name] = state
            del w

    def enable_lora(self, r: int, alpha: float):
        self.lora = ExpertLoRA(self.num_experts, self.hidden_dim, self.intermediate_dim, r, alpha, self.gate_up_proj_q.device)

    def _deq(self, name):
        packed = getattr(self, name + "_q")
        if self._q[name].absmax.device != packed.device:        # the quant state is a plain dict: model.to() does not move it
            raise RuntimeError(f"NF4 state for {name} is on {self._q[name].absmax.device}, packed weights on {packed.device}")
        return self._bnbf.dequantize_4bit(packed, self._q[name]).to(self.dtype)

    @property
    def gate_up_proj(self):
        return self._cache["gate_up_proj"] if self._cache is not None else self._deq("gate_up_proj")

    @property
    def down_proj(self):
        return self._cache["down_proj"] if self._cache is not None else self._deq("down_proj")

    _apply_gate = _default_apply_gate

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # Dequantize each weight once per call (the property would otherwise dequantize ~1 GB again on every access); the
        # autograd graph keeps the tensors it needs alive until backward, so dropping the cache afterwards frees nothing early.
        # The model may upcast the hidden state to fp32 (prepare_model_for_kbit_training): the experts compute in bf16.
        self._cache = {n: self._deq(n) for n in ("gate_up_proj", "down_proj")}
        try:
            if self.lora is None:
                out = grouped_mm_experts_forward(self, hidden_states.to(self.dtype), top_k_index, top_k_weights.to(self.dtype))
            else:
                with lora_grouped_linear(self, self.lora):
                    out = grouped_mm_experts_forward(self, hidden_states.to(self.dtype), top_k_index, top_k_weights.to(self.dtype))
        finally:
            self._cache = None
        return out.to(hidden_states.dtype)


class QuantExpertsChunked(QuantExperts):
    """QuantExperts whose experts are quantised in `chunks` expert-chunks and dequantised one chunk at a time in forward (the transient
    bf16 copy is 1/chunks of the layer), each chunk under torch.utils.checkpoint so backward recomputes rather than keeps it.
    Same NF4 blocks and maths as QuantExperts; the EP-sentinel routing drops tokens outside the chunk (agent's qexperts_chunked)."""

    def __init__(self, src: nn.Module, device, chunks: int = 4, blocksize: int = 64, ckpt: bool = True):
        if chunks < 1 or src.num_experts % chunks:
            raise ValueError(f"--expert-chunks {chunks} does not divide {src.num_experts} experts")
        self.chunks, self.ckpt = chunks, ckpt
        super().__init__(src, device, blocksize)

    def _quantize(self, src, device, blocksize):
        ce = self.num_experts // self.chunks
        for name in ("gate_up_proj", "down_proj"):
            w = self._src_weight(src, name)
            for c in range(self.chunks):
                part = w[c * ce:(c + 1) * ce].to(device, non_blocking=False)
                packed, state = self._bnbf.quantize_4bit(part, blocksize=blocksize, compress_statistics=True, quant_type="nf4")
                self.register_buffer(f"{name}_q{c}", packed, persistent=False)
                self._q[(name, c)] = state
                del part

    def _deq(self, name, c):
        packed = getattr(self, f"{name}_q{c}")
        state = self._q[(name, c)]
        if state.absmax.device != packed.device:
            raise RuntimeError(f"NF4 state for {name} chunk {c} is on {state.absmax.device}, packed weights on {packed.device}")
        return self._bnbf.dequantize_4bit(packed, state).to(self.dtype)

    @property
    def gate_up_proj_q(self):  # enable_lora reads the device here
        return self.gate_up_proj_q0

    @property
    def gate_up_proj(self):
        return torch.cat([self._deq("gate_up_proj", c) for c in range(self.chunks)])

    @property
    def down_proj(self):
        return torch.cat([self._deq("down_proj", c) for c in range(self.chunks)])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = chunked_experts_forward(self, lambda c: (self._deq("gate_up_proj", c), self._deq("down_proj", c)), self.chunks,
                                      hidden_states.to(self.dtype), top_k_index, top_k_weights.to(self.dtype), lora=self.lora, ckpt=self.ckpt)
        return out.to(hidden_states.dtype)


def install(model, log=print, lora=None, chunks=1):
    """Replace every fused experts module by a GPU NF4 copy on the same device as its decoder layer.
    lora = {"r", "alpha", "layers"} additionally gives the selected layers a trainable per-expert LoRA.
    chunks > 1 selects QuantExpertsChunked (one chunk of experts dequantised at a time); 1 = QuantExperts."""
    if chunks < 1:
        raise ValueError("chunks must be >= 1")
    n = 0
    want = parse_layers(lora["layers"]) if lora else None
    for name, mod in list(model.named_modules()):
        if type(mod).__name__ == "Qwen3_5MoeExperts" or (name.endswith(".mlp.experts") and hasattr(mod, "gate_up_proj")):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            sib = next(p for p in parent.parameters() if p.device.type == "cuda")
            q = QuantExperts(mod, sib.device) if chunks == 1 else QuantExpertsChunked(mod, sib.device, chunks=chunks)
            m = re.search(r"layers\.(\d+)\.", name)
            q.layer_index = int(m.group(1)) if m else None
            if want is not None and q.layer_index is not None and want(q.layer_index):
                q.enable_lora(int(lora["r"]), float(lora["alpha"]))
            setattr(parent, "experts", q)
            n += 1
            if n % 10 == 0:
                log(f"quantized experts: {n} layers (dev {sib.device})")
    # Layers now live whole on one GPU each; the hidden state and the shared kwargs (positions, masks) cross the
    # GPU boundary between layers, so move every tensor argument to the layer's device on entry.
    def to_dev(x, dev):
        if torch.is_tensor(x): return x.to(dev)
        if isinstance(x, (list, tuple)): return type(x)(to_dev(v, dev) for v in x)
        if isinstance(x, dict): return {k: to_dev(v, dev) for k, v in x.items()}
        return x
    def mk(dev):
        def pre(_m, args, kwargs): return to_dev(args, dev), to_dev(kwargs, dev)
        return pre
    layers = 0
    for name, mod in model.named_modules():
        if type(mod).__name__.endswith("DecoderLayer"):
            dev = next(p for p in mod.parameters() if p.device.type == "cuda").device
            mod.register_forward_pre_hook(mk(dev), with_kwargs=True); layers += 1
    log(f"layer pre-hooks: {layers}")
    torch.cuda.empty_cache()
    return n


def expert_lora_modules(model) -> dict:
    return {m.layer_index: m for m in model.modules() if isinstance(m, QuantExperts) and m.lora is not None}


def set_trainable(model) -> int:
    """PEFT freezes every non-adapter parameter; re-enable the expert LoRA. Returns the trainable parameter count."""
    n = 0
    for m in expert_lora_modules(model).values():
        for p in m.lora.parameters():
            p.requires_grad_(True)
            n += p.numel()
    return n


def expert_lora_tensors(model) -> dict:
    out = {}
    for idx, m in sorted(expert_lora_modules(model).items()):
        for proj, (a, b) in (("gate_up", (m.lora.elo_A_gu, m.lora.elo_B_gu)), ("down", (m.lora.elo_A_dn, m.lora.elo_B_dn))):
            out[f"layers.{idx}.experts.{proj}.lora_A"] = a.detach().float().cpu().contiguous()
            out[f"layers.{idx}.experts.{proj}.lora_B"] = b.detach().float().cpu().contiguous()
    return out


def save_expert_lora(model, path) -> str:
    """Write expert_lora.safetensors (agent spec 2026-10-10 key names); returns its sha256."""
    from safetensors.torch import save_file
    save_file(expert_lora_tensors(model), str(path))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
