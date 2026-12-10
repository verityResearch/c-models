#!/usr/bin/env python3
"""Emit a separate expert-LoRA adapter GGUF from a checkpoint's expert_lora.safetensors (spec 2026-10-10).

The attention adapter and the expert adapter are separate files because llama.cpp keeps one alpha per
adapter file. For every trained layer N the file holds Q8_0 lora_a / lora_b pairs for
blk.N.ffn_gate_exps.weight (A = gate_up.lora_A, B = gate_up.lora_B rows 0:I), blk.N.ffn_up_exps.weight
(the same A again, B rows I:2I) and blk.N.ffn_down_exps.weight (down.lora_A / lora_B), in the numpy layout
(E, r, in) for a and (E, out, r) for b (ggml ne [in, r, E] / [r, out, E]). Q8_0 needs ne[0] % 32 == 0 and
lora_b has ne[0] = rank, so the trained rank R is zero-padded to P = 32 * ceil(R / 32) (A: rows, B: columns)
and the file's adapter.lora.alpha is alpha_trained * P / R: llama.cpp scales by alpha / ne[0](b), so the
padded product is identical. Fails closed on missing keys, shape mismatch, rank / layers not matching
adapter_config.json's expert_lora block, or unexpected tensors.

    python3 expert_lora_gguf.py <checkpoint-dir> [--out <file>] [--arch qwen35moe]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import gguf
from gguf import GGMLQuantizationType as Q

SAFETENSORS_NAME = "expert_lora.safetensors"
OUT_NAME = "expert-lora.gguf"
PAD = 32


def padded_rank(r: int) -> int:
    return PAD * ((r + PAD - 1) // PAD)


def pad_a(a: np.ndarray, p: int) -> np.ndarray:
    e, r, n_in = a.shape
    out = np.zeros((e, p, n_in), dtype=np.float32)
    out[:, :r, :] = a
    return out


def pad_b(b: np.ndarray, p: int) -> np.ndarray:
    e, n_out, r = b.shape
    out = np.zeros((e, n_out, p), dtype=np.float32)
    out[:, :, :r] = b
    return out


def layer_tensors(layer: int, A_gu, B_gu, A_dn, B_dn):
    """Yield (gguf name, float32 array) for one layer in the spec's numpy layout (unpadded)."""
    inter = B_gu.shape[1] // 2
    yield f"blk.{layer}.ffn_gate_exps.weight.lora_a", A_gu
    yield f"blk.{layer}.ffn_gate_exps.weight.lora_b", B_gu[:, :inter, :]
    yield f"blk.{layer}.ffn_up_exps.weight.lora_a", A_gu
    yield f"blk.{layer}.ffn_up_exps.weight.lora_b", B_gu[:, inter:, :]
    yield f"blk.{layer}.ffn_down_exps.weight.lora_a", A_dn
    yield f"blk.{layer}.ffn_down_exps.weight.lora_b", B_dn


def load_checkpoint(ckpt: Path):
    """Return (tensors {key: float32 ndarray}, rank, alpha, sorted layers); fails closed on any inconsistency."""
    from safetensors.numpy import load_file
    cfg_path = ckpt / "adapter_config.json"
    st_path = ckpt / SAFETENSORS_NAME
    if not st_path.is_file():
        raise SystemExit(f"{st_path} missing")
    if not cfg_path.is_file():
        raise SystemExit(f"{cfg_path} missing")
    el = json.loads(cfg_path.read_text()).get("expert_lora")
    if not isinstance(el, dict) or not {"r", "alpha", "layers"} <= el.keys():
        raise SystemExit("adapter_config.json: expert_lora{r,alpha,layers} missing")
    rank, alpha = int(el["r"]), float(el["alpha"])
    if rank < 1 or not alpha > 0:
        raise SystemExit(f"adapter_config.json: bad expert_lora r={rank} alpha={alpha}")
    tensors = load_file(str(st_path))
    found = set()
    for key in tensors:
        parts = key.split(".")
        if len(parts) != 5 or parts[0] != "layers" or not parts[1].isdigit() or parts[2] != "experts" \
                or parts[3] not in ("gate_up", "down") or parts[4] not in ("lora_A", "lora_B"):
            raise SystemExit(f"{SAFETENSORS_NAME}: unexpected key {key!r}")
        found.add(int(parts[1]))
    layers = sorted(found)
    if not layers:
        raise SystemExit(f"{SAFETENSORS_NAME}: no layers")
    # expert_lora.layers is the trainer's spec ('all' | 'every:N' | 'i,j,k', see qexperts.parse_layers) or a list.
    # The total layer count is unknown here, so 'all'/'every:N' are checked for membership and gaps up to the
    # highest saved layer; explicit lists must match exactly.
    spec = el["layers"]
    if isinstance(spec, str) and (spec.strip() == "all" or spec.strip().startswith("every:")):
        expected = [i for i in range(max(layers) + 1) if _parse_layers(spec)(i)]
    elif isinstance(spec, str):
        expected = sorted({int(x) for x in spec.split(",") if x.strip()})
    else:
        expected = sorted(int(x) for x in spec)
    if layers != expected:
        raise SystemExit(f"layers in {SAFETENSORS_NAME} {layers} != adapter_config expert_lora.layers {spec!r}")
    dims = None
    for n in layers:
        got = {}
        for proj in ("gate_up", "down"):
            for ab in ("lora_A", "lora_B"):
                key = f"layers.{n}.experts.{proj}.{ab}"
                if key not in tensors:
                    raise SystemExit(f"{SAFETENSORS_NAME}: missing {key}")
                t = tensors[key]
                if t.ndim != 3:
                    raise SystemExit(f"{key}: expected 3-D, got shape {tuple(t.shape)}")
                got[(proj, ab)] = t.astype(np.float32)
        A_gu, B_gu, A_dn, B_dn = got[("gate_up", "lora_A")], got[("gate_up", "lora_B")], got[("down", "lora_A")], got[("down", "lora_B")]
        E, r, hidden = A_gu.shape
        inter = A_dn.shape[2]
        want = {"gate_up.lora_A": (E, rank, hidden), "gate_up.lora_B": (E, 2 * inter, rank),
                "down.lora_A": (E, rank, inter), "down.lora_B": (E, hidden, rank)}
        have = {"gate_up.lora_A": A_gu.shape, "gate_up.lora_B": B_gu.shape, "down.lora_A": A_dn.shape, "down.lora_B": B_dn.shape}
        bad = {k: (have[k], want[k]) for k in want if tuple(have[k]) != want[k]}
        if bad:
            raise SystemExit(f"layer {n}: shape mismatch (have, want) {bad} with r={rank}")
        if hidden % PAD or inter % PAD:
            raise SystemExit(f"layer {n}: hidden {hidden} / inter {inter} must be multiples of {PAD} for Q8_0")
        if dims is None:
            dims = (E, hidden, inter)
        elif dims != (E, hidden, inter):
            raise SystemExit(f"layer {n}: dims {(E, hidden, inter)} differ from {dims}")
        for key, t in got.items():
            if not np.isfinite(t).all():
                raise SystemExit(f"layer {n} {key}: non-finite values")
    return tensors, rank, alpha, layers


def _parse_layers(spec: str):
    spec = spec.strip()
    if spec == "all":
        return lambda i: True
    if spec.startswith("every:"):
        n = int(spec[6:])
        return lambda i: i % n == n - 1
    picked = {int(x) for x in spec.split(",") if x.strip()}
    return lambda i: i in picked


def convert(ckpt: Path, out: Path, arch: str = "qwen35moe") -> dict:
    """Write the Q8_0 expert adapter; returns {rank, padded_rank, alpha, alpha_gguf, layers, tensors, out}."""
    tensors, rank, alpha, layers = load_checkpoint(ckpt)
    p = padded_rank(rank)
    alpha_gguf = alpha * p / rank
    if out.exists():
        raise SystemExit(f"{out} exists")
    w = gguf.GGUFWriter(str(out), arch)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha_gguf))
    names = []
    for n in layers:
        g = lambda proj, ab: tensors[f"layers.{n}.experts.{proj}.{ab}"].astype(np.float32)
        for name, arr in layer_tensors(n, g("gate_up", "lora_A"), g("gate_up", "lora_B"), g("down", "lora_A"), g("down", "lora_B")):
            arr = pad_a(arr, p) if name.endswith(".lora_a") else pad_b(arr, p)
            w.add_tensor(name, gguf.quants.quantize(np.ascontiguousarray(arr), Q.Q8_0), raw_dtype=Q.Q8_0)
            names.append(name)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"rank": rank, "padded_rank": p, "alpha": alpha, "alpha_gguf": alpha_gguf, "layers": layers,
            "tensors": names, "out": str(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--arch", default="qwen35moe")
    a = ap.parse_args(argv)
    r = convert(a.checkpoint, a.out or a.checkpoint / OUT_NAME, a.arch)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
