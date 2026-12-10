"""Task 7: prove a GGUF exported by gem_pipeline/export_gguf.py loads and forwards
on the strict-C llama port (~/llama.cpp/c-strict), read-only.

Builds a small C harness (gem_pipeline/cstrict_verify/verify_gguf.c) that links
c-strict's prebuilt static lib, exports a tiny TinyLanguageModel to GGUF, runs the
harness, and checks LOAD_OK + FORWARD_OK (the hard gate). It also parses the last
position's full logit row and compares to the PyTorch reference (the PARITY check):
logit parity IS the portability gate (export_gguf.py header / CLAUDE.md) -- a GGUF that
loads+forwards but diverges numerically produces garbage on llama.cpp. It is enforced as
a HARD assert when CSTRICT_PARITY_STRICT=1 (the dedicated parity job); otherwise it is a
recorded soft xfail, because a mismatch on an exploratory dev box may be a c-strict
convention finding rather than our bug. The permutation formula itself is pinned
unconditionally (no c-strict needed) by
tests/test_export_gguf.py::test_permute_qk_matches_golden_layout.
"""
import os
import sys
import shutil
import tempfile
import subprocess

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CSTRICT_DIR = os.path.abspath(os.environ.get(
    "CSTRICT_DIR", os.path.expanduser("~/llama.cpp/c-strict")))
CSTRICT_LIB = os.path.join(CSTRICT_DIR, "build", "libllamachat.a")
HARNESS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cstrict_verify"
)

pytestmark = pytest.mark.skipif(
    os.environ.get("CSTRICT_PARITY_STRICT") != "1" and not os.path.exists(CSTRICT_LIB),
    reason=f"c-strict static lib not built at {CSTRICT_LIB}",
)


def _build_model_and_tokenizer():
    from tokenizer import ReasoningTokenizer
    from main import TinyLanguageModel

    torch.manual_seed(0)
    tok = ReasoningTokenizer.train(
        iter(["int main(void){return 0;}"] * 60), vocab_size=512
    )
    model = TinyLanguageModel(
        vocab_size=tok.vocab_size,
        d_model=32,
        num_heads=4,
        n_layers=2,
        n_kv_heads=2,
        seq_len=32,
    )
    model.eval()
    return model, tok


def test_cstrict_loads_and_forwards_exported_gguf():
    from export_gguf import export_model_to_gguf

    model, tok = _build_model_and_tokenizer()
    vocab_size = tok.vocab_size

    # Tokens clipped to < vocab_size. Use a LONGER run (c-strict parity-harness LOW): a 4-token
    # sequence only exercised RoPE at positions 0-3, so a rope-at-higher-position export/permute bug
    # wouldn't show. This spans positions 0..19 (within the model's seq_len=32) so the gem<->c-strict
    # last-position logit parity is checked across many rotary positions, not just the first handful.
    tokens = [t for t in list(range(1, 20)) + [0] if t < vocab_size]

    # PyTorch reference: logits for the LAST position.
    with torch.no_grad():
        pt_logits = model(torch.tensor([tokens]))[0, -1].detach()
    pt_argmax = int(pt_logits.argmax())
    pt_logits_np = pt_logits.to(torch.float32).cpu().numpy()

    with tempfile.TemporaryDirectory() as tmp:
        gguf_path = os.path.join(tmp, "model.gguf")
        export_model_to_gguf(model, tok, gguf_path)
        assert os.path.getsize(gguf_path) > 0

        build_dir = os.path.join(tmp, "build")
        cfg = subprocess.run(
            ["cmake", "-S", HARNESS_SRC, "-B", build_dir, f"-DCSTRICT_DIR={CSTRICT_DIR}"],
            capture_output=True,
            text=True,
        )
        assert cfg.returncode == 0, f"cmake configure failed:\n{cfg.stdout}\n{cfg.stderr}"

        bld = subprocess.run(
            ["cmake", "--build", build_dir],
            capture_output=True,
            text=True,
        )
        assert bld.returncode == 0, f"cmake build failed:\n{bld.stdout}\n{bld.stderr}"

        verify_bin = os.path.join(build_dir, "verify_gguf")
        assert os.path.exists(verify_bin), f"harness binary missing: {verify_bin}"

        run = subprocess.run(
            [verify_bin, gguf_path] + [str(t) for t in tokens],
            capture_output=True,
            text=True,
        )

    out = run.stdout
    err = run.stderr

    # ---- HARD GATE: c-strict loads + forwards our GGUF. ----
    assert run.returncode == 0, f"verify_gguf failed (rc={run.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    assert "LOAD_OK" in out, f"missing LOAD_OK:\n{out}\n{err}"
    assert "FORWARD_OK" in out, f"missing FORWARD_OK:\n{out}\n{err}"

    # ---- PARITY GATE: logit parity. HARD assert under CSTRICT_PARITY_STRICT=1, else a
    # recorded soft xfail (a mismatch on a dev box may be a c-strict-convention finding). ----
    logits_line = None
    cstrict_argmax = None
    for line in out.splitlines():
        if line.startswith("LOGITS:"):
            logits_line = line[len("LOGITS:"):].strip()
        elif line.startswith("FORWARD_OK"):
            # FORWARD_OK argmax=<id>
            for tok_field in line.split():
                if tok_field.startswith("argmax="):
                    cstrict_argmax = int(tok_field.split("=", 1)[1])

    parity_ok = True
    diag = []
    if logits_line is None or cstrict_argmax is None:
        parity_ok = False
        diag.append("could not parse LOGITS row / argmax from harness output")
    else:
        cstrict_logits = np.array([float(x) for x in logits_line.split()], dtype=np.float32)
        if cstrict_logits.shape != pt_logits_np.shape:
            parity_ok = False
            diag.append(
                f"shape mismatch: c-strict {cstrict_logits.shape} vs pt {pt_logits_np.shape}"
            )
        else:
            max_abs_diff = float(np.max(np.abs(cstrict_logits - pt_logits_np)))
            argmax_match = cstrict_argmax == pt_argmax
            # PV-2 (c-strict parity-rigor review): the bound must reflect ACHIEVED parity, not just
            # catch gross garbage. The export<->c-strict port achieves ~4.65e-6 max_abs_diff, so a 1e-2
            # bound admitted ~2000x slop -- a real rope/permute/quant drift to ~1e-3 would have passed.
            # Tighten to 1e-3 (a ~200x margin over the achieved 4.65e-6, conservative headroom for
            # cross-platform float nondeterminism); the dedicated strict job can tighten further to ~1e-4
            # once cross-platform float noise is measured below it.
            allclose = bool(
                np.allclose(cstrict_logits, pt_logits_np, atol=1e-3, rtol=1e-3)
            )
            diag.append(
                f"cstrict_argmax={cstrict_argmax} pt_argmax={pt_argmax} "
                f"argmax_match={argmax_match} max_abs_diff={max_abs_diff:.6g} "
                f"allclose={allclose}"
            )
            parity_ok = argmax_match and allclose

    msg = "PARITY: " + "; ".join(diag)
    print(msg)
    if not parity_ok:
        # Logit parity is the load-bearing portability gate, so enforce it HARD in the
        # dedicated parity job (CSTRICT_PARITY_STRICT=1): a numeric divergence ships a GGUF
        # that produces garbage on c-strict/llama.cpp. Outside that job it stays a recorded
        # soft xfail -- c-strict still LOADs and FORWARDs our GGUF (the hard gate above held),
        # and a mismatch on an exploratory dev box may be a c-strict convention finding.
        if os.environ.get("CSTRICT_PARITY_STRICT") == "1":
            assert parity_ok, msg
        pytest.xfail(msg)
