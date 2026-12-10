"""expert_lora_gguf: expert_lora.safetensors -> separate Q8_0 expert-lora.gguf (rank padded to 32, alpha rescaled).

Needs gguf-py (vendored in a llama.cpp b10950 tree: GGUF_PY env var, or the localAgent runtime path) and
safetensors; skipped otherwise. The numeric padding-equivalence test only needs numpy."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "llama_cpp_b10950_lora_reorder"
sys.path.insert(0, str(VENDOR))
for cand in (os.environ.get("GGUF_PY"), "/home/user/.local/share/localAgent/runtime/llama.cpp-b10950/gguf-py"):
    if cand and Path(cand, "gguf", "quants.py").is_file():
        sys.path.insert(0, cand)
        break
gguf = pytest.importorskip("gguf")
pytest.importorskip("safetensors")
import expert_lora_gguf as elg  # noqa: E402

E, R, HID, INTER, LAYERS = 4, 4, 64, 32, [3, 7]
ALPHA = 8.0


def _tensors(seed=0):
    rng = np.random.default_rng(seed)
    t = {}
    for n in LAYERS:
        t[f"layers.{n}.experts.gate_up.lora_A"] = rng.normal(0, 0.05, (E, R, HID)).astype(np.float32)
        t[f"layers.{n}.experts.gate_up.lora_B"] = rng.normal(0, 0.05, (E, 2 * INTER, R)).astype(np.float32)
        t[f"layers.{n}.experts.down.lora_A"] = rng.normal(0, 0.05, (E, R, INTER)).astype(np.float32)
        t[f"layers.{n}.experts.down.lora_B"] = rng.normal(0, 0.05, (E, HID, R)).astype(np.float32)
    return t


def _ckpt(tmp_path, tensors=None, cfg=None):
    from safetensors.numpy import save_file
    d = tmp_path / "ckpt"
    d.mkdir()
    save_file(tensors or _tensors(), str(d / elg.SAFETENSORS_NAME))
    (d / "adapter_config.json").write_text(json.dumps(cfg or {"r": 16, "lora_alpha": 32,
                                                             "expert_lora": {"r": R, "alpha": ALPHA, "layers": "3,7"}}))
    return d


def _read(path):
    rd = gguf.GGUFReader(str(path))
    out = {}
    for t in rd.tensors:
        assert t.tensor_type == gguf.GGMLQuantizationType.Q8_0, t.name
        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        out[t.name] = np.asarray(deq, dtype=np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))
    return rd, out


def test_convert_roundtrip(tmp_path):
    src = _tensors()
    d = _ckpt(tmp_path, src)
    out = tmp_path / "expert-lora.gguf"
    r = elg.convert(d, out)
    P = 32
    assert r["padded_rank"] == P and r["alpha_gguf"] == pytest.approx(ALPHA * P / R) and r["layers"] == LAYERS
    rd, got = _read(out)
    assert rd.fields["general.architecture"].contents() == "qwen35moe"
    assert rd.fields["general.type"].contents() == "adapter"
    assert rd.fields["adapter.type"].contents() == "lora"
    alpha_gguf = float(rd.fields["adapter.lora.alpha"].contents())
    assert alpha_gguf / P == pytest.approx(ALPHA / R)
    expected = {}
    for n in LAYERS:
        g = lambda k: src[f"layers.{n}.experts.{k}"]
        for name, arr in elg.layer_tensors(n, g("gate_up.lora_A"), g("gate_up.lora_B"), g("down.lora_A"), g("down.lora_B")):
            expected[name] = arr
    assert set(got) == set(expected) and len(got) == 6 * len(LAYERS)
    for name, ref in expected.items():
        q = got[name]
        if name.endswith(".lora_a"):
            assert q.shape == (E, P, ref.shape[2]), name
            core, pad = q[:, :R, :], q[:, R:, :]
            n_in = ref.shape[2]
            tt = next(t for t in rd.tensors if t.name == name)
            assert tuple(int(x) for x in tt.shape) == (n_in, P, E)          # ggml ne [in, r, E]
        else:
            assert q.shape == (E, ref.shape[1], P), name
            core, pad = q[:, :, :R], q[:, :, R:]
            tt = next(t for t in rd.tensors if t.name == name)
            assert tuple(int(x) for x in tt.shape) == (P, ref.shape[1], E)  # ggml ne [r, out, E]
        assert np.all(pad == 0.0), name
        rel = np.linalg.norm(core - ref) / np.linalg.norm(ref)
        assert rel < 0.01, (name, rel)
    # gate and up share A; gate/up B are the two halves of gate_up B
    n = LAYERS[0]
    assert np.array_equal(got[f"blk.{n}.ffn_gate_exps.weight.lora_a"], got[f"blk.{n}.ffn_up_exps.weight.lora_a"])


def test_padding_is_numerically_identical():
    """Toy forward: scale * B A x with (A,B,r=4,alpha) == with the padded (P=32) factors and alpha_gguf."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(E, R, HID)); B = rng.normal(size=(E, 2 * INTER, R)); x = rng.normal(size=(E, HID))
    P = elg.padded_rank(R)
    Ap, Bp = elg.pad_a(A.astype(np.float32), P), elg.pad_b(B.astype(np.float32), P)
    assert Ap.shape == (E, P, HID) and Bp.shape == (E, 2 * INTER, P)
    ref = np.einsum("eor,eri,ei->eo", B, A, x) * (ALPHA / R)
    pad = np.einsum("eor,eri,ei->eo", Bp, Ap, x) * ((ALPHA * P / R) / P)   # llama.cpp: alpha / ne[0](b)
    np.testing.assert_allclose(pad, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mutate,msg", [
    (lambda t, c: t.pop("layers.7.experts.down.lora_B"), "missing"),
    (lambda t, c: t.__setitem__("layers.3.experts.gate_up.lora_B", t["layers.3.experts.gate_up.lora_B"][:, :-1, :]), "shape mismatch"),
    (lambda t, c: c["expert_lora"].__setitem__("r", 8), "shape mismatch"),
    (lambda t, c: c["expert_lora"].__setitem__("layers", "3"), "layers in"),
    (lambda t, c: t.__setitem__("layers.5.experts.gate_up.lora_A", t["layers.3.experts.gate_up.lora_A"]), "layers in"),
    (lambda t, c: t.__setitem__("layers.3.experts.foo.lora_A", t["layers.3.experts.gate_up.lora_A"]), "unexpected key"),
    (lambda t, c: c.pop("expert_lora"), "expert_lora"),
])
def test_fail_closed(tmp_path, mutate, msg):
    t = _tensors()
    c = {"r": 16, "lora_alpha": 32, "expert_lora": {"r": R, "alpha": ALPHA, "layers": [3, 7]}}
    mutate(t, c)
    d = _ckpt(tmp_path, t, c)
    with pytest.raises(SystemExit, match=msg):
        elg.convert(d, tmp_path / "x.gguf")


def test_missing_safetensors_and_existing_output(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(SystemExit, match="missing"):
        elg.convert(d, tmp_path / "x.gguf")
    d = _ckpt(tmp_path)
    out = tmp_path / "x.gguf"
    out.write_bytes(b"")
    with pytest.raises(SystemExit, match="exists"):
        elg.convert(d, out)
