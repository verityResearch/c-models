"""Export a trained TinyLanguageModel + tokenizer to a GGUF (arch=llama).

The default target is the repository's strict-C port
(``~/llama.cpp/c-strict``).  Its current model loader is dense-only, so a MoE
model must name the upstream ``llama.cpp`` target explicitly; otherwise export
fails before creating a misleading, unloadable artifact.

Q/K projection weights are permuted to the GGUF/llama interleaved RoPE layout
(see _permute_qk). That exact permutation is pinned unconditionally by a golden-vector
unit test (tests/test_export_gguf.py::test_permute_qk_matches_golden_layout, no c-strict
needed), so a refactor that silently changes the layout fails in CI. End-to-end logit
parity against c-strict is the portability *gate*: it is a HARD assert when
CSTRICT_PARITY_STRICT=1 (the dedicated parity job, tests/test_cstrict_verify.py) and a
recorded soft xfail otherwise (exploratory dev box where c-strict is present)."""
import os, sys, json, argparse
from typing import Any, Mapping
import numpy as np
import torch
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import ReasoningTokenizer
from main import TinyLanguageModel, TrainingRunConfig, create_train_from_scratch_trainer, _RMSNorm
from checkpoint_metadata import (
    CheckpointMetadataError,
    load_checkpoint_run_config,
    resolve_checkpoint_architecture,
    snapshot_checkpoint_bundle,
    training_state_path,
    validate_checkpoint_tokenizer_bytes,
)


def _f32(t): return t.detach().to(torch.float32).cpu().numpy()


# Control specials are non-renderable framing tokens; the reasoning markers must tokenize
# atomically AND render verbatim on the text->id path (USER_DEFINED). A flat NORMAL fill made
# the c-strict/llama.cpp tokenizer byte-split "<thought>" instead of mapping it to its id,
# diverging from the PyTorch ReasoningTokenizer and breaking reasoning-encapsulation parity.
#
# VERIFIED end-to-end on the c-strict side (thread a845c3a2, 2026-06-28T05:07:06Z):
# - text->id: lc_vocab_collect_specials (vocab.c:997) collects USER_DEFINED as atomic specials,
#   so <thought> tokenizes atomically. Pinned: c-strict test_st_partition.c:168 ("USER_DEFINED is
#   applied even when parse_special is false").
# - id->text: lc_bpe_token_to_piece (vocab.c:1314-1322) with special=false (server detokenize
#   mode) suppresses CONTROL but falls through to copy-verbatim for USER_DEFINED, so <thought>
#   appears in generated output while <bos>/<eos>/<pad> are suppressed. Pinned: c-strict
#   test_vocab.c:769 ("USER_DEFINED: rendered verbatim even when special is false").
# Both halves of the reasoning-encapsulation contract are guarded by tests on both sides.
_CONTROL_SPECIALS = ("<pad>", "<bos>", "<eos>")
_RENDERABLE_SPECIALS = ("<thought>", "</thought>", "<think>", "</think>")


def _token_types(tok, n_tokens):
    """GGUF token types: controls, renderable reasoning aliases, then normal tokens.

    ``<think>`` is absent from legacy tokenizers and therefore skipped.  When a
    new tokenizer owns IDs 5/6, classifying both aliases as USER_DEFINED keeps
    Python and GGUF atomic tokenization/rendering aligned.

    Ids are resolved by
    name (not hardcoded) and out-of-range/missing tokens are skipped, so it is robust to vocab
    changes."""
    types = [gguf.TokenType.NORMAL] * n_tokens
    def _set(names, ttype):
        for name in names:
            tid = tok._tk.token_to_id(name)
            if tid is not None and 0 <= tid < n_tokens:
                types[tid] = ttype
    _set(_CONTROL_SPECIALS, gguf.TokenType.CONTROL)
    _set(_RENDERABLE_SPECIALS, gguf.TokenType.USER_DEFINED)
    return types

def _permute_qk(w, n_head):
    # w: numpy [out_dim, in_dim]; HF rotate-half -> GGUF/llama interleaved layout.
    out_dim, in_dim = w.shape
    return (w.reshape(n_head, 2, out_dim // n_head // 2, in_dim).swapaxes(1, 2).reshape(out_dim, in_dim))


_training_state_path = training_state_path


class _UnsetExportRunConfig:
    """Distinguish omitted metadata from a validated legacy bundle."""


_RUN_CONFIG_UNSET = _UnsetExportRunConfig()
_GGUF_TARGETS = ("c-strict", "llama.cpp")


def resolve_checkpoint_num_heads(checkpoint_path, requested_num_heads):
    """Resolve num_heads without silently overriding checkpoint metadata."""
    if requested_num_heads is not None and (
            isinstance(requested_num_heads, bool)
            or not isinstance(requested_num_heads, int)
            or requested_num_heads <= 0):
        raise ValueError(
            f"--num-heads must be a positive integer, got {requested_num_heads!r}")
    try:
        run_config = load_checkpoint_run_config(
            checkpoint_path, allow_unbound_legacy=True)
    except CheckpointMetadataError as exc:
        raise ValueError(str(exc)) from exc
    saved = None if run_config is None else run_config.get("num_heads")
    if saved is not None:
        if isinstance(saved, bool) or not isinstance(saved, int) or saved <= 0:
            raise ValueError(
                f"{_training_state_path(checkpoint_path)} has invalid "
                f"run_config.num_heads={saved!r}")
        if requested_num_heads is not None and int(requested_num_heads) != saved:
            raise ValueError(
                f"--num-heads={requested_num_heads} disagrees with "
                f"{_training_state_path(checkpoint_path)} "
                f"run_config.num_heads={saved}; refusing to export with a "
                "scrambled Q/K layout.")
        return saved
    if requested_num_heads is None:
        raise ValueError(
            f"--num-heads is required because no training-state sidecar was "
            f"found at {_training_state_path(checkpoint_path)}")
    return int(requested_num_heads)


def export_model_to_gguf(model, tok, out_path, *, target="c-strict"):
    if target not in _GGUF_TARGETS:
        raise ValueError(
            f"export_model_to_gguf: unsupported GGUF target {target!r}; "
            f"expected one of {', '.join(_GGUF_TARGETS)}")
    # MLA must stay off for GGUF export: an MLA block has no q/k/v_proj, so the writer below would
    # emit non-standard `attn_kv_latent`/`attn_kv_up` tensors instead of the `arch=llama` k/v that
    # llama.cpp / the c-strict loader expect. The file would "export" fine but load with missing KV
    # weights and produce garbage. Fail LOUD at export time rather than ship an unreadable GGUF
    # (CLAUDE.md: use_mla must stay off; it breaks the arch=llama portability guarantee).
    if any(hasattr(blk.attn, "kv_latent_proj") for blk in model.blocks):
        raise ValueError(
            "export_model_to_gguf: model uses MLA attention (use_mla=True) — its attn_kv_latent/"
            "attn_kv_up tensors are not readable by the arch=llama GGUF loader (llama.cpp / c-strict), "
            "so the export would load with missing KV weights and produce garbage. Re-train/convert "
            "with use_mla=False before exporting to GGUF.")
    if getattr(model, "use_moe", False) and target == "c-strict":
        raise ValueError(
            "export_model_to_gguf: c-strict's GGUF model loader is dense-FFN-only "
            "and rejects expert_count > 0. Rebuild with use_moe=False for "
            "c-strict, or pass --target llama.cpp to export the supported upstream "
            "routed-expert layout explicitly.")
    w = gguf.GGUFWriter(out_path, "llama")
    w.add_context_length(model.seq_len)
    w.add_embedding_length(model.d_model)
    w.add_block_count(model.n_layers)
    w.add_feed_forward_length(model.d_ff)
    w.add_head_count(model.num_heads)
    w.add_head_count_kv(model.n_kv_heads)
    w.add_rope_dimension_count(model.head_dim)
    # GG-1 (c-strict GGUF contract audit 2026-06-28, LOW pre-emptive): explicitly write
    # attention.key_length + attention.value_length. Safe-today (TinyLanguageModel hardcodes
    # head_dim = d_model // n_heads, so coupled-head_dim defaults match c-strict's
    # n_embd_head_k = n_embd/n_head fallback exactly), but the moment a decoupled-head_dim model
    # is added (e.g., Qwen3-family compat, where 128 != n_embd/n_head = 64), an export that
    # OMITS these keys produces a GGUF that c-strict/llama.cpp silently mis-loads -- defaulting
    # to n_embd/n_head -> garbage. This is the cy896 bug class c-strict already fixed on the
    # writer side. Emitting these unconditionally is harmless when coupled and correct when
    # decoupled (option (b) from c-strict's GGUF contract audit thread 8c336a09).
    w.add_key_length(model.head_dim)
    w.add_value_length(model.head_dim)
    w.add_rope_freq_base(model.rope_theta)
    # GGUFEPS (sp Pass-13, MED-LOW): read the RMSNorm eps from the model instead of hardcoding
    # 1e-5. Every other architectural param above is read from the model; eps was the lone
    # hardcode, so if _RMSNorm's eps ever changes the GGUF would carry a stale 1e-5 and c-strict
    # inference would silently diverge. The model's final norm (`model.norm`, an _RMSNorm) holds
    # the true eps in `.eps`; fall back to 1e-5 (the _RMSNorm default = current behavior) if the
    # model exposes no such attribute.
    #
    # GGUFEPS2 (c-strict forward-looking, LOW): the GGUF carries ONE layer_norm_rms_epsilon KV,
    # but the consumer applies it to every norm alike (attn_norm + ffn_norm + output_norm). Today
    # all _RMSNorm modules share 1e-5, so writing the output-norm eps is lossless. IF per-block norm
    # eps ever diverged from the output norm, this single-KV export would silently ship only the
    # output-norm eps and c-strict inference would diverge. Fail LOUD at export instead: assert every
    # _RMSNorm in the model shares one eps. Skip the assert when the model has no _RMSNorm modules.
    _rms_eps = {n.eps for n in model.modules() if isinstance(n, _RMSNorm)}
    if len(_rms_eps) > 1:
        raise ValueError(
            f"export_model_to_gguf: model has divergent _RMSNorm eps values {sorted(_rms_eps)}, but a "
            f"GGUF carries a single layer_norm_rms_epsilon applied to all norms alike. Exporting would "
            f"silently ship only the output-norm eps and diverge from the consumer. Unify the per-norm "
            f"eps (or extend the GGUF contract to per-norm eps) before exporting.")
    w.add_layer_norm_rms_eps(getattr(getattr(model, "norm", None), "eps", 1e-5))
    # MoE: arch=llama supports routed experts (Mixtral layout). expert_count > 0 switches
    # upstream llama.cpp onto the routed-experts forward path.
    #
    # GG-3 / HF-CoT P3: c-strict's dense Q-path rejects expert_count > 0 before
    # tensor placement. The guard above therefore permits this branch only when
    # the caller explicitly targets upstream llama.cpp, whose arch=llama routed-
    # expert layout consumes these fields.
    if getattr(model, "use_moe", False):
        w.add_expert_count(model.num_experts)
        w.add_expert_used_count(model.moe_top_k)
        # _MoEFFN renormalizes the selected top-k probabilities to sum to one.
        # Emit that semantic explicitly instead of relying on llama.cpp's
        # architecture-specific default; metadata-driven consumers must make
        # the same routing decision for logit parity.
        w.add_expert_weights_norm(True)

    vocab = json.loads(tok._tk.to_str())
    id_to_tok = {v: k for k, v in vocab["model"]["vocab"].items()}
    tokens = [id_to_tok[i] for i in range(len(id_to_tok))]
    raw_merges = vocab["model"]["merges"]
    merges = [" ".join(m) if isinstance(m, (list, tuple)) else m for m in raw_merges]
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens)
    w.add_token_merges(merges)
    w.add_token_types(_token_types(tok, len(tokens)))
    w.add_bos_token_id(tok.bos_id)
    w.add_eos_token_id(tok.eos_id)
    w.add_pad_token_id(tok.pad_id)
    # Pin the auto-add contract (c-strict full-GGUF audit): the model is trained on sequences WITHOUT an
    # auto-prepended BOS / auto-appended EOS (ReasoningTokenizer.encode defaults add_special=False). Set the
    # GGUF add_bos/add_eos flags explicitly to False so a consumer (e.g. upstream llama.cpp, which can default
    # add_bos=True) does NOT inject a BOS/EOS the model never saw -> degraded generation. Same "pin the
    # contract, don't rely on the matching default" discipline as the RMSNorm-eps fix.
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    w.add_tensor("token_embd.weight", _f32(model.embed.weight))
    w.add_tensor("output_norm.weight", _f32(model.norm.weight))
    w.add_tensor("output.weight", _f32(model.lm_head.weight))
    for i, blk in enumerate(model.blocks):
        w.add_tensor(f"blk.{i}.attn_norm.weight", _f32(blk.attn_norm.weight))
        w.add_tensor(f"blk.{i}.attn_q.weight", _permute_qk(_f32(blk.attn.q_proj.weight), model.num_heads))
        if hasattr(blk.attn, "kv_latent_proj"):
            w.add_tensor(f"blk.{i}.attn_kv_latent.weight", _f32(blk.attn.kv_latent_proj.weight))
            w.add_tensor(f"blk.{i}.attn_kv_up.weight", _f32(blk.attn.kv_up_proj.weight))
        else:
            w.add_tensor(f"blk.{i}.attn_k.weight", _permute_qk(_f32(blk.attn.k_proj.weight), model.n_kv_heads))
            w.add_tensor(f"blk.{i}.attn_v.weight", _f32(blk.attn.v_proj.weight))
        w.add_tensor(f"blk.{i}.attn_output.weight", _f32(blk.attn.o_proj.weight))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", _f32(blk.ffn_norm.weight))
        if getattr(blk, "is_moe", False):
            # Router + per-expert weights stacked into the GGUF Mixtral layout:
            # ffn_gate/up_exps = [n_expert, d_ff, d_model]; ffn_down_exps = [n_expert, d_model, d_ff].
            w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", _f32(blk.ffn.gate.weight))
            gate = np.stack([_f32(e.gate_proj.weight) for e in blk.ffn.experts], axis=0)
            up = np.stack([_f32(e.up_proj.weight) for e in blk.ffn.experts], axis=0)
            down = np.stack([_f32(e.down_proj.weight) for e in blk.ffn.experts], axis=0)
            w.add_tensor(f"blk.{i}.ffn_gate_exps.weight", gate)
            w.add_tensor(f"blk.{i}.ffn_up_exps.weight", up)
            w.add_tensor(f"blk.{i}.ffn_down_exps.weight", down)
        else:
            w.add_tensor(f"blk.{i}.ffn_gate.weight", _f32(blk.ffn.gate_proj.weight))
            w.add_tensor(f"blk.{i}.ffn_up.weight", _f32(blk.ffn.up_proj.weight))
            w.add_tensor(f"blk.{i}.ffn_down.weight", _f32(blk.ffn.down_proj.weight))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return out_path


def config_from_state(state, tok, num_heads, n_kv_heads, seq_len, moe_top_k=2,
                      rope_theta=10000.0, d_ff_override=None, use_mla=False,
                      moe_aux_coef=0.01):
    """Infer the architecture from the checkpoint's tensor shapes so export works on real
    (non-default d_model/n_layers/d_ff) weights -- not just the tiny config defaults. Only
    num_heads, seq_len, and MoE top-k are not inferable from shapes, so they
    come from the checkpoint sidecar (or explicit legacy-checkpoint CLI values);
    n_kv_heads is recovered from the k_proj shape when ``n_kv_heads <= 0`` (a non-zero
    --n-kv-heads still wins, as an explicit override). MoE is detected from the presence of
    expert tensors; num_experts + d_ff are read from the stacked expert weights."""
    d_model = state["embed.weight"].shape[1]
    block_ids = [int(k.split(".")[1]) for k in state if k.startswith("blocks.")]
    n_layers = (max(block_ids) + 1) if block_ids else 2
    # n_kv_heads is exactly k_proj.out_features // head_dim, so recover it from the checkpoint
    # rather than forcing a manual --n-kv-heads for GQA exports (default 0 would rebuild k_proj
    # at MHA width and fail load_state_dict). A non-zero CLI value is taken as an override.
    if n_kv_heads <= 0:
        head_dim = d_model // num_heads
        k_proj = state.get("blocks.0.attn.k_proj.weight")
        n_kv_heads = (k_proj.shape[0] // head_dim) if k_proj is not None else num_heads
    # MoE checkpoints store blocks.N.ffn.experts.E.gate_proj.weight + a router gate.
    use_moe = any(".ffn.experts." in k for k in state)
    if use_moe:
        expert_ids = [int(k.split(".ffn.experts.")[1].split(".")[0])
                      for k in state if ".ffn.experts." in k]
        num_experts = max(expert_ids) + 1
        d_ff = (state["blocks.0.ffn.experts.0.gate_proj.weight"].shape[0]
                if d_ff_override is None else d_ff_override)
        return TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=d_model,
                                 num_heads=num_heads, n_kv_heads=n_kv_heads, n_layers=n_layers,
                                 seq_len=seq_len, rope_theta=rope_theta, d_ff=d_ff,
                                 use_mla=use_mla, use_moe=True,
                                 num_experts=num_experts, moe_top_k=moe_top_k,
                                 moe_aux_coef=moe_aux_coef)
    d_ff = (state.get("blocks.0.ffn.gate_proj.weight").shape[0]
            if d_ff_override is None and "blocks.0.ffn.gate_proj.weight" in state
            else (d_ff_override or 0))
    return TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=d_model,
                             num_heads=num_heads, n_kv_heads=n_kv_heads, n_layers=n_layers,
                             seq_len=seq_len, rope_theta=rope_theta, d_ff=d_ff,
                             use_mla=use_mla, moe_aux_coef=moe_aux_coef)


def resolve_export_architecture(checkpoint_path, state, num_heads=None,
                                n_kv_heads=None, seq_len=None, rope_theta=None,
                                d_ff=None, use_mla=None, moe_top_k=None,
                                moe_aux_coef=None,
                                prevalidated_run_config: (
                                    Mapping[str, Any]
                                    | None
                                    | _UnsetExportRunConfig
                                ) = _RUN_CONFIG_UNSET):
    """Resolve shape-derived and sidecar-only fields before GGUF construction."""
    d_model = state["embed.weight"].shape[1]
    block_ids = [int(k.split(".")[1]) for k in state if k.startswith("blocks.")]
    n_layers = (max(block_ids) + 1) if block_ids else 2
    use_moe = any(".ffn.experts." in key for key in state)
    expert_ids = [
        int(key.split(".ffn.experts.")[1].split(".")[0])
        for key in state if ".ffn.experts." in key
    ]
    requested = {
        "d_model": d_model,
        "num_heads": num_heads,
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "seq_len": seq_len,
        "rope_theta": rope_theta,
        "d_ff": d_ff,
        "use_mla": use_mla,
        "use_moe": use_moe,
        "num_experts": (max(expert_ids) + 1) if expert_ids else 0,
        "moe_top_k": moe_top_k,
        "moe_aux_coef": moe_aux_coef,
    }
    if isinstance(prevalidated_run_config, _UnsetExportRunConfig):
        return resolve_checkpoint_architecture(
            checkpoint_path, requested, preloaded_state=state)
    return resolve_checkpoint_architecture(
        checkpoint_path,
        requested,
        prevalidated_run_config=prevalidated_run_config,
        preloaded_state=state,
    )


def main():
    ap = argparse.ArgumentParser(description="Export TinyLanguageModel -> GGUF (arch=llama)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--tokenizer",
        default="gem_pipeline/artifacts/tokenizer.think-v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--target",
        choices=_GGUF_TARGETS,
        default="c-strict",
        help="intended runtime consumer; c-strict (default) rejects MoE, while "
             "llama.cpp permits the upstream routed-expert GGUF layout")
    ap.add_argument("--num-heads", type=int, default=None)
    ap.add_argument("--n-kv-heads", type=int, default=0,
                    help="GQA key/value heads; 0 (default) infers it from the checkpoint's "
                         "k_proj shape. Pass a non-zero value only to override inference.")
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--moe-aux-coef", type=float, default=None)
    ap.add_argument("--moe-top-k", type=int, default=None,
                    help="Experts activated per token (only used for MoE checkpoints; "
                         "not inferable from tensor shapes).")
    args = ap.parse_args()
    try:
        with snapshot_checkpoint_bundle(
                args.checkpoint, tokenizer_path=args.tokenizer) as snapshot:
            if snapshot.tokenizer_sha256 is None:
                raise CheckpointMetadataError(
                    "checkpoint consumer bundle lost its tokenizer snapshot")
            tokenizer_bytes = snapshot.read_tokenizer_bytes()
            tok = ReasoningTokenizer.from_bytes(
                tokenizer_bytes,
                source=f"snapshot of {args.tokenizer}",
            )
            with snapshot.open_checkpoint() as checkpoint_handle:
                state = torch.load(
                    checkpoint_handle,
                    map_location="cpu",
                    weights_only=True,
                )
            architecture = resolve_export_architecture(
                snapshot.checkpoint_path,
                state,
                num_heads=args.num_heads,
                n_kv_heads=(None if args.n_kv_heads == 0 else args.n_kv_heads),
                seq_len=args.seq_len,
                rope_theta=args.rope_theta,
                moe_top_k=args.moe_top_k,
                moe_aux_coef=args.moe_aux_coef,
                prevalidated_run_config=snapshot.run_config,
            )
            validate_checkpoint_tokenizer_bytes(
                snapshot.checkpoint_path,
                tokenizer_bytes,
                run_config=snapshot.run_config,
                actual_tokenizer_sha256=snapshot.tokenizer_sha256,
            )
            num_heads = architecture["num_heads"]
            cfg = config_from_state(
                state,
                tok,
                num_heads,
                architecture["n_kv_heads"],
                architecture["seq_len"],
                moe_top_k=architecture["moe_top_k"],
                rope_theta=architecture["rope_theta"],
                d_ff_override=architecture["d_ff"],
                use_mla=architecture["use_mla"],
                moe_aux_coef=architecture["moe_aux_coef"],
            )
            trainer = create_train_from_scratch_trainer(cfg, tokenizer=tok)
            try:
                trainer.model.load_state_dict(state)
            except RuntimeError as e:
                raise SystemExit(
                    f"Checkpoint shape mismatch (inferred d_model={cfg.d_model}, "
                    f"n_layers={cfg.n_layers}, d_ff={cfg.d_ff}; "
                    f"num_heads={num_heads}). Pass --num-heads/--n-kv-heads "
                    f"to match the trained model. Underlying error: {e}")
            export_model_to_gguf(
                trainer.model, tok, args.out, target=args.target)
    except CheckpointMetadataError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Wrote GGUF -> {args.out}")


if __name__ == "__main__":
    main()
