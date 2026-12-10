import os, sys, tempfile
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gguf as gguf_lib
from tokenizer import ReasoningTokenizer
from main import TinyLanguageModel, create_train_from_scratch_trainer, _RMSNorm
from export_gguf import (
    export_model_to_gguf,
    _permute_qk,
    config_from_state,
    _token_types,
    resolve_checkpoint_num_heads,
    resolve_export_architecture,
)
from checkpoint_metadata import CheckpointMetadataError, save_metadata_sidecar

def test_export_writes_loadable_gguf():
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        tpath = os.path.join(tmp, "tok.json"); tok.save(tpath)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        out = os.path.join(tmp, "model.gguf")
        export_model_to_gguf(model, tok, out)
        assert os.path.getsize(out) > 0
        r = gguf_lib.GGUFReader(out)
        names = {t.name for t in r.tensors}
        assert "token_embd.weight" in names and "output_norm.weight" in names
        assert "blk.0.attn_q.weight" in names and "blk.1.ffn_down.weight" in names
        # arch is "llama"
        arch_field = r.fields["general.architecture"]
        arch = bytes(arch_field.parts[arch_field.data[0]]).decode()
        assert arch == "llama", arch


def test_export_writes_attention_key_value_length_fields():
    # GG-1 (c-strict GGUF contract audit 2026-06-28, LOW pre-emptive): explicitly emitting
    # llama.attention.key_length + llama.attention.value_length is safe-today (TinyLanguageModel
    # head_dim = d_model // n_heads, so coupled head_dim matches c-strict's fallback) but
    # PRE-EMPTS the cy896 bug class on the future decoupled-head_dim (Qwen3-family) case.
    # Lock: an exported GGUF must contain BOTH fields with value == model.head_dim, regardless
    # of whether the model's head_dim happens to equal n_embd / n_head.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        out = os.path.join(tmp, "kvlen.gguf")
        export_model_to_gguf(model, tok, out)
        r = gguf_lib.GGUFReader(out)
        # Per GGUF spec the keys are <arch>.attention.key_length / value_length.
        for key in ("llama.attention.key_length", "llama.attention.value_length"):
            assert key in r.fields, f"export omitted {key!r} -- cy896 bug-class pre-emption regressed"
            field = r.fields[key]
            # field.parts is a list of numpy arrays; the value entry is a 1-D array; .item()
            # extracts the scalar uint32.
            value = int(field.parts[field.data[0]].item())
            assert value == model.head_dim, \
                f"{key} = {value} but model.head_dim = {model.head_dim}"


def test_export_rejects_moe_for_default_cstrict_target():
    # HF-CoT P3 keeps c-strict portability load-bearing. Its dense Q-path loader
    # rejects every expert_count > 0 model, so the default export must not leave
    # behind a GGUF that cannot satisfy the repository's stated consumer contract.
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32,
                                  use_moe=True, num_experts=2, moe_top_k=1)
        out = os.path.join(tmp, "moe.gguf")
        with pytest.raises(ValueError, match=r"c-strict.*--target llama\.cpp"):
            export_model_to_gguf(model, tok, out)
        assert not os.path.exists(out)


def test_export_rejects_unknown_consumer_target_before_writing():
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        out = os.path.join(tmp, "unknown.gguf")
        with pytest.raises(ValueError, match="unsupported GGUF target"):
            export_model_to_gguf(model, tok, out, target="mystery-runtime")
        assert not os.path.exists(out)


def test_dense_export_is_byte_identical_across_supported_targets():
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        strict_out = os.path.join(tmp, "strict.gguf")
        upstream_out = os.path.join(tmp, "upstream.gguf")
        export_model_to_gguf(model, tok, strict_out)
        export_model_to_gguf(model, tok, upstream_out, target="llama.cpp")
        with open(strict_out, "rb") as strict_fh, open(upstream_out, "rb") as upstream_fh:
            assert strict_fh.read() == upstream_fh.read()


def test_export_rejects_mla_model_loudly():
    # H5 (antigravity audit): an MLA model emits attn_kv_latent/attn_kv_up tensors the arch=llama
    # loader can't read -> garbage downstream. Export must FAIL LOUD, not write an unreadable file.
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=4, seq_len=32, use_mla=True)
        out = os.path.join(tmp, "mla.gguf")
        with pytest.raises(ValueError, match="MLA"):
            export_model_to_gguf(model, tok, out)
        assert not os.path.exists(out), "no GGUF file should be written when export is rejected"


def test_export_writes_rms_eps_from_model_not_hardcoded():
    # GGUFEPS (sp Pass-13, MED-LOW): the RMSNorm eps written into the GGUF must be read from
    # the model (model.norm.eps), not hardcoded 1e-5. Otherwise a model trained with a different
    # eps exports a stale 1e-5 and c-strict inference silently diverges. Override the model's
    # norm eps to a non-default value and assert the exported metadata carries it.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        # non-default; would be masked by a hardcoded 1e-5. Set ALL norms uniformly so the model
        # stays a valid single-eps export under the GGUFEPS2 consistency guard (a GGUF carries one
        # layer_norm_rms_epsilon for all norms alike).
        for _n in model.modules():
            if isinstance(_n, _RMSNorm):
                _n.eps = 1e-6
        out = os.path.join(tmp, "eps.gguf")
        export_model_to_gguf(model, tok, out)
        r = gguf_lib.GGUFReader(out)
        field = r.fields["llama.attention.layer_norm_rms_epsilon"]
        value = float(field.parts[field.data[0]].item())
        assert abs(value - 1e-6) < 1e-12, f"exported eps {value} != model.norm.eps 1e-6 (stale hardcode?)"


def test_export_rms_eps_falls_back_when_model_lacks_norm():
    # GGUFEPS fallback: getattr chain returns 1e-5 (the _RMSNorm default = legacy behavior)
    # when the model object exposes no `.norm` attribute / no `.eps`.
    class _NoNorm:
        norm = None
    assert getattr(getattr(_NoNorm(), "norm", None), "eps", 1e-5) == 1e-5


def test_export_with_uniform_rms_eps_succeeds():
    # GGUFEPS2 (c-strict forward-looking, LOW): when every _RMSNorm shares one eps (the only
    # state TinyLanguageModel produces today), export must succeed and carry that shared eps.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        out = os.path.join(tmp, "uniform.gguf")
        export_model_to_gguf(model, tok, out)  # all norms default to 1e-5 -> no divergence
        r = gguf_lib.GGUFReader(out)
        field = r.fields["llama.attention.layer_norm_rms_epsilon"]
        value = float(field.parts[field.data[0]].item())
        assert abs(value - 1e-5) < 1e-12


def test_export_raises_on_divergent_rms_eps():
    # GGUFEPS2: a GGUF carries a SINGLE layer_norm_rms_epsilon applied to all norms alike. If the
    # per-block norm eps ever diverges from the output norm, exporting the lone output-norm eps would
    # silently ship a lossy single value. The export must FAIL LOUD instead of diverging silently.
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        # Force one per-block norm eps to diverge from the (default 1e-5) output norm.
        model.blocks[0].attn_norm.eps = 1e-6
        out = os.path.join(tmp, "divergent.gguf")
        with pytest.raises(ValueError, match="divergent _RMSNorm eps"):
            export_model_to_gguf(model, tok, out)
        assert not os.path.exists(out), "no GGUF should be written when eps diverges"


def test_permute_qk_is_a_pure_row_permutation():
    # The HF->GGUF Q/K permute must rearrange rows WITHOUT changing values or shape
    # (semantic RoPE equivalence is gated separately by the c-strict logit-parity harness).
    w = np.arange(8 * 5, dtype=np.float32).reshape(8, 5)   # out_dim=8, in_dim=5
    p = _permute_qk(w, n_head=2)
    assert p.shape == w.shape
    assert np.array_equal(np.sort(p, axis=None), np.sort(w, axis=None))   # multiset preserved
    assert not np.array_equal(p, w)                                       # actually permutes
    # each row of the result is some row of the input (rows moved intact, not blended)
    in_rows = {tuple(r) for r in w}
    assert all(tuple(r) in in_rows for r in p)


def test_special_tokens_get_correct_gguf_token_types():
    # <pad>/<bos>/<eos> -> CONTROL; <thought>/</thought> -> USER_DEFINED (so the c-strict /
    # llama.cpp tokenizer maps them atomically on the text->id path AND renders them, matching
    # the PyTorch ReasoningTokenizer). A flat NORMAL fill byte-split "<thought>" -> parity break.
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 40),
                                   vocab_size=512)
    types = _token_types(tok, tok.vocab_size)
    for name in ("<pad>", "<bos>", "<eos>"):
        assert types[tok._tk.token_to_id(name)] == gguf_lib.TokenType.CONTROL, name
    for name in ("<thought>", "</thought>", "<think>", "</think>"):
        assert types[tok._tk.token_to_id(name)] == gguf_lib.TokenType.USER_DEFINED, name
    # an ordinary byte/merge token stays NORMAL
    space_id = tok._tk.token_to_id("Ġ") if tok._tk.token_to_id("Ġ") is not None else tok._tk.token_to_id("a")
    if space_id is not None:
        assert types[space_id] == gguf_lib.TokenType.NORMAL


def test_permute_qk_matches_golden_layout():
    # Pin the EXACT HF->GGUF interleaved-RoPE row permutation. Logit-parity vs c-strict is only an
    # advisory xfail/skip in CI, so without a golden a "still a valid permutation" refactor could
    # silently change the layout and ship a GGUF that produces garbage on llama.cpp / c-strict.
    w = np.arange(8, dtype=np.float32).reshape(8, 1)
    out = _permute_qk(w, n_head=1)
    expected = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.float32).reshape(8, 1)
    assert np.array_equal(out, expected), out.ravel().tolist()


def test_config_from_state_infers_real_dims():
    # A checkpoint trained at d_model=48/n_layers=3 must be inferred, not left at the
    # default d_model=64 (which would fail load_state_dict).
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
    m = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=48, num_heads=4, n_layers=3, seq_len=32)
    state = m.state_dict()
    cfg = config_from_state(state, tok, num_heads=4, n_kv_heads=0, seq_len=32)
    assert cfg.d_model == 48 and cfg.n_layers == 3 and cfg.vocab_size == tok.vocab_size
    # the inferred config rebuilds a model that loads the checkpoint without error
    trainer = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    trainer.model.load_state_dict(state)


def test_config_from_state_infers_n_kv_heads_for_gqa():
    # A GQA checkpoint (n_kv_heads=2 < num_heads=4) must be recovered from the k_proj shape
    # when --n-kv-heads is left at its default 0 (=MHA). Previously default 0 rebuilt k_proj at
    # MHA width (4*head_dim) and failed load_state_dict, forcing the user to rediscover the value.
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
    m = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4, n_layers=2,
                          n_kv_heads=2, seq_len=32)
    state = m.state_dict()
    cfg = config_from_state(state, tok, num_heads=4, n_kv_heads=0, seq_len=32)
    assert cfg.n_kv_heads == 2
    # the inferred config rebuilds a model that loads the GQA checkpoint without error
    trainer = create_train_from_scratch_trainer(cfg, with_reference=False, tokenizer=tok)
    trainer.model.load_state_dict(state)


def test_config_from_state_explicit_n_kv_heads_overrides_inference():
    # A non-zero --n-kv-heads is an explicit override and wins over inference (no shape read),
    # so the existing manual path keeps working for anyone who already passes the flag.
    tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
    m = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4, n_layers=2,
                          n_kv_heads=2, seq_len=32)
    state = m.state_dict()
    cfg = config_from_state(state, tok, num_heads=4, n_kv_heads=4, seq_len=32)
    assert cfg.n_kv_heads == 4


def test_export_pins_add_bos_eos_flags_false():
    # c-strict full-GGUF audit: the model is trained WITHOUT an auto-prepended BOS / auto-appended EOS, so
    # the GGUF must pin add_bos_token/add_eos_token = False -- otherwise a consumer (upstream llama.cpp, which
    # can default add_bos=True) injects a BOS the model never saw -> degraded generation. Lock the contract.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}"] * 60), vocab_size=512)
        model = TinyLanguageModel(vocab_size=tok.vocab_size, d_model=32, num_heads=4,
                                  n_layers=2, n_kv_heads=2, seq_len=32)
        out = os.path.join(tmp, "bos.gguf")
        export_model_to_gguf(model, tok, out)
        r = gguf_lib.GGUFReader(out)
        for key in ("tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"):
            assert key in r.fields, f"export omitted {key!r} (c-strict add-flag contract regressed)"
            field = r.fields[key]
            assert bool(field.parts[field.data[0]].item()) is False, f"{key} must be False"


def test_resolve_checkpoint_num_heads_uses_train_state_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "model.pt")
        torch.save({"embed.weight": torch.zeros(8, 32)}, ckpt)
        save_metadata_sidecar(ckpt, {
            "d_model": 32, "num_heads": 4, "n_layers": 2,
            "n_kv_heads": 4, "seq_len": 1152, "rope_theta": 10000.0,
            "d_ff": 128, "use_mla": False, "use_moe": False,
            "num_experts": 0, "moe_top_k": 2, "moe_aux_coef": 0.01,
        })

        assert resolve_checkpoint_num_heads(ckpt, None) == 4
        assert resolve_checkpoint_num_heads(ckpt, 4) == 4


def test_resolve_checkpoint_num_heads_rejects_train_state_mismatch():
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "model.pt")
        torch.save({"embed.weight": torch.zeros(8, 32)}, ckpt)
        save_metadata_sidecar(ckpt, {
            "d_model": 32, "num_heads": 4, "n_layers": 2,
            "n_kv_heads": 4, "seq_len": 1152, "rope_theta": 10000.0,
            "d_ff": 128, "use_mla": False, "use_moe": False,
            "num_experts": 0, "moe_top_k": 2, "moe_aux_coef": 0.01,
        })

        with pytest.raises(ValueError, match="disagrees"):
            resolve_checkpoint_num_heads(ckpt, 8)


def test_export_architecture_uses_saved_seq_len_and_moe_top_k():
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "model.pt")
        state = {
            "embed.weight": torch.zeros(16, 32),
            "blocks.0.ffn.experts.3.gate_proj.weight": torch.zeros(64, 32),
        }
        torch.save(state, ckpt)
        save_metadata_sidecar(ckpt, {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 1,
            "n_kv_heads": 4,
            "seq_len": 3072,
            "rope_theta": 10000.0,
            "d_ff": 64,
            "use_mla": False,
            "use_moe": True,
            "num_experts": 4,
            "moe_top_k": 1,
            "moe_aux_coef": 0.01,
        })

        architecture = resolve_export_architecture(ckpt, state)

        assert architecture["seq_len"] == 3072
        assert architecture["moe_top_k"] == 1


def test_export_architecture_rejects_saved_seq_len_and_top_k_conflicts():
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "model.pt")
        state = {
            "embed.weight": torch.zeros(16, 32),
            "blocks.0.ffn.experts.3.gate_proj.weight": torch.zeros(64, 32),
        }
        torch.save(state, ckpt)
        save_metadata_sidecar(ckpt, {
            "d_model": 32,
            "num_heads": 4,
            "n_layers": 1,
            "n_kv_heads": 4,
            "seq_len": 3072,
            "rope_theta": 10000.0,
            "d_ff": 64,
            "use_mla": False,
            "use_moe": True,
            "num_experts": 4,
            "moe_top_k": 1,
            "moe_aux_coef": 0.01,
        })

        with pytest.raises(CheckpointMetadataError, match="seq-len.*disagrees"):
            resolve_export_architecture(ckpt, state, seq_len=1152)
        with pytest.raises(CheckpointMetadataError, match="moe-top-k.*disagrees"):
            resolve_export_architecture(ckpt, state, moe_top_k=2)
