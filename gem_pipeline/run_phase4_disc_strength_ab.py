"""Phase-4 axis-C two-arm A/B on discrimination_strength (Strategy 2) — track iter_3_c_corpus_diversity P5.

Owner's soundness-primary call: discrimination_strength is the verifier-bounded (gate-emitted) axis; it lives on
the EXISTING corpus (no gen). sp's formal P3 @robust PASSES (N_eff 2.42 corpus / ~3.0 per-batch). This script
RUNS the measurement: two arms (baseline alpha_diff=0 vs treatment alpha_diff>0), SAME seed (paired control),
in-memory SFT with worst-difficulty-group DRO on the robust make_difficulty_groups; eval = per-bucket held-out
next-token accuracy on the response span; compare via run_ab -> ab_delta_report (carrying `resolution`).

Gating: PHASE4_DIFFICULTY_HARDENED is set (unlocks alpha_diff>0); check_gradient_gate fires fail-closed FIRST
(refuses a no-gradient corpus). Smoke config by default; --full scales it.

Run from repo root:  python gem_pipeline/run_phase4_disc_strength_ab.py [--full]
"""
import argparse
import json
import os
import re
import sys
import tempfile
from types import MappingProxyType

import torch

sys.path.insert(0, os.path.abspath("gem_pipeline"))
from main import (create_train_from_scratch_trainer, TrainingRunConfig, make_difficulty_groups,  # noqa: E402
                  IGNORE_INDEX, SFTGOLoss)
from tokenizer import ReasoningTokenizer  # noqa: E402
from train_tokenizer import train_to_file  # noqa: E402
from phase4_ab_harness import run_ab  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
)
from strict_c_holdout_guard import (  # noqa: E402
    StrictCHoldoutCatalog,
    assert_strict_c_holdout_disjoint,
    load_canonical_strict_c_holdout_catalog,
)

CORPUS = "strict_c_pipeline/data/diversified/dataset.discrimination_strength.json"
_REASONING_DELIMITER_RE = re.compile(
    r"</?(?:thought|think)>", re.IGNORECASE)

# The trainer defaults to cuda-or-CPU (main.py) -- it does NOT auto-pick MPS. Force the accelerator here:
# MPS on Apple (spark M4), CUDA if present, else None (CPU default). Memory: spark needs torch 2.4.1 + forced MPS.
if torch.backends.mps.is_available():
    DEV = torch.device("mps")
elif torch.cuda.is_available():
    DEV = torch.device("cuda")
else:
    DEV = None  # CPU (trainer default)


def _corpus_samples(raw):
    """codex MED 3: normalize a loaded corpus to its sample list -- accept a bare array OR a versioned
    {schema_version, samples} (or {data}) verified-dataset wrapper, the shape p3_acceptance_check + the
    verified_dataset_io layer handle. Else the canonical A/B path iterates dict keys -> 0 rows."""
    return raw if isinstance(raw, list) else (raw.get("samples") or raw.get("data") or [])


def _extract(
    sample,
    *,
    holdout_catalog: StrictCHoldoutCatalog | None = None,
):
    """(instruction, response, difficulty.scalar) from a VERIFIED sample; None if malformed/unverified.

    codex HIGH 1 + MED 2: enforce the persisted verified-dataset contract so the runner can't train on rows the
    canonical converter/merge path rejects -- require `verification.success is True`, a finite difficulty scalar
    in [0,1] (bool rejected), and string instruction/code. Reasoning is normalized to a string (a non-str would
    otherwise Python-repr into the SFT target)."""
    if not isinstance(sample, dict):                         # codex MED 2: non-dict row -> clean None, no crash
        return None
    q = sample.get("quadruplet", sample)
    if not isinstance(q, dict):
        return None
    ver = sample.get("verification")
    if not (isinstance(ver, dict) and ver.get("success") is True):
        return None
    instr = q.get("instruction")
    code = q.get("code")
    if not isinstance(instr, str) or not isinstance(code, str):
        return None
    d = sample.get("difficulty")
    scalar = d.get("scalar") if isinstance(d, dict) else d
    if isinstance(scalar, bool) or not isinstance(scalar, (int, float)) or not (0.0 <= float(scalar) <= 1.0):
        return None
    try:
        reasoning = _resolve_reasoning(q)
    except (TypeError, ValueError):
        return None
    training_row = {
        "instruction": instr,
        "code": code,
    }
    testbench = q.get("testbench")
    if isinstance(testbench, str) and testbench.strip():
        training_row["testbench"] = testbench
    assert_strict_c_holdout_disjoint(
        [training_row],
        source="Phase-4 discrimination corpus",
        catalog=holdout_catalog,
    )
    return instr, f"<think>{reasoning}</think>\n{code}", float(scalar)


def _reasoning_to_text(r):
    """Flatten reasoning to a string -- NEVER Python-repr a list/dict into the SFT target (codex LOW-MED 3).
    Mirrors the canonical converter's reasoning_to_text intent without a cross-component import."""
    if r is None:
        return ""
    if isinstance(r, str):
        return r
    if isinstance(r, (list, tuple)):
        return " ".join(_reasoning_to_text(x) for x in r)
    if isinstance(r, dict):
        return " ".join(_reasoning_to_text(v) for v in r.values())
    return str(r)


def _resolve_reasoning(record):
    """Normalize all legacy aliases and reject ambiguous multi-key rows."""
    aliases = ("reasoning", "thought", "premise", "logic")
    present = [(key, record[key]) for key in aliases if key in record]
    if not present:
        return ""
    supported = (str, list, tuple, dict)
    bodies = []
    for key, value in present:
        if value is not None and not isinstance(value, supported):
            raise TypeError(
                f"reasoning alias {key!r} has invalid type "
                f"{type(value).__name__}")
        bodies.append(_REASONING_DELIMITER_RE.sub(
            "", _reasoning_to_text(value)).strip())
    if len(set(bodies)) != 1:
        raise ValueError("conflicting reasoning aliases")
    return bodies[0]


def _write_jsonl(rows, path):
    with open(path, "w") as f:
        for instr, resp, diff in rows:
            f.write(json.dumps({"instruction": instr, "response": resp, "difficulty": diff}) + "\n")


def _per_bucket_eval(trainer, holdout, seq_len, num_groups=4):
    """Per-bucket held-out next-token accuracy on the RESPONSE span. Buckets via the SAME robust
    make_difficulty_groups the DRO sorts on. Returns the per_bucket list ab_delta_report consumes."""
    diffs = torch.tensor([d for _, _, d in holdout], dtype=torch.float)
    groups = make_difficulty_groups(diffs, num_groups=num_groups).tolist()   # robust=True default
    dev = trainer.device
    correct = [0] * num_groups
    total = [0] * num_groups
    n = [0] * num_groups
    trainer.model.eval()
    with torch.no_grad():
        for (instr, resp, _), g in zip(holdout, groups):
            ids, mask = trainer.encode_text(f"{instr}\n{resp}", seq_len=seq_len)
            labels = trainer._response_only_labels(
                instr, ids, mask, [f"{instr}\n{resp}"])
            logits = trainer.model(ids.unsqueeze(0).to(dev),
                                   None if mask is None else mask.unsqueeze(0).to(dev))[0]
            pred = logits[:-1].argmax(-1).cpu()                              # logits[t] predicts ids[t+1]
            tgt = ids[1:]
            lab = labels[1:]
            valid = lab != IGNORE_INDEX
            if int(valid.sum()) == 0:
                continue
            correct[g] += int((pred[valid] == tgt[valid]).sum())
            total[g] += int(valid.sum())
            n[g] += 1
    out = []
    for b in range(num_groups):
        acc = (correct[b] / total[b]) if total[b] else 0.0
        out.append({"bucket_id": b, "accuracy": acc, "count": n[b], "auditable": n[b]})
    return out


def _resolve_model_architecture(args, defaults):
    """Resolve a bound resume source, or apply smoke/full defaults to a fresh run."""
    default_d_model, default_n_layers, default_seq_len = defaults
    if args.resume_from:
        if not os.path.isfile(args.resume_from):
            raise SystemExit(
                f"--resume-from checkpoint does not exist: {args.resume_from}")
        if not args.tokenizer_path:
            raise SystemExit(
                "--resume-from requires --tokenizer-path so the source token-ID "
                "mapping can be validated")
        try:
            with load_checkpoint_consumer_bundle(
                args.resume_from,
                args.tokenizer_path,
                {
                    "d_model": args.d_model,
                    "num_heads": args.num_heads,
                    "n_layers": args.n_layers,
                    "n_kv_heads": getattr(args, "n_kv_heads", None),
                    "seq_len": args.seq_len,
                    "rope_theta": getattr(args, "rope_theta", None),
                    "d_ff": getattr(args, "d_ff", None),
                    "use_mla": getattr(args, "use_mla", None),
                    "use_moe": args.use_moe,
                    "num_experts": args.num_experts,
                    "moe_top_k": args.moe_top_k,
                    "moe_aux_coef": getattr(args, "moe_aux_coef", None),
                },
            ) as bundle:
                architecture = dict(bundle.architecture)
        except CheckpointMetadataError as exc:
            raise SystemExit(str(exc)) from exc
        return architecture

    use_moe = False if args.use_moe is None else bool(args.use_moe)
    num_experts = 0 if args.num_experts is None else int(args.num_experts)
    moe_top_k = 2 if args.moe_top_k is None else int(args.moe_top_k)
    if use_moe and (num_experts < 2 or not 1 <= moe_top_k <= num_experts):
        raise SystemExit(
            "fresh --use-moe requires --num-experts >= 2 and "
            "1 <= --moe-top-k <= --num-experts")
    if not use_moe and num_experts != 0:
        raise SystemExit("--num-experts must be 0 unless --use-moe is set")
    fresh_d_model = default_d_model if args.d_model is None else args.d_model
    fresh_num_heads = 4 if args.num_heads is None else args.num_heads
    return {
        "d_model": fresh_d_model,
        "num_heads": fresh_num_heads,
        "n_layers": default_n_layers if args.n_layers is None else args.n_layers,
        "n_kv_heads": (
            fresh_num_heads if getattr(args, "n_kv_heads", None) in (None, 0)
            else args.n_kv_heads),
        "seq_len": default_seq_len if args.seq_len is None else args.seq_len,
        "rope_theta": (
            10000.0 if getattr(args, "rope_theta", None) is None
            else args.rope_theta),
        "d_ff": (
            4 * fresh_d_model if getattr(args, "d_ff", None) in (None, 0)
            else args.d_ff),
        "use_mla": (
            False if getattr(args, "use_mla", None) is None else args.use_mla),
        "use_moe": use_moe,
        "num_experts": num_experts,
        "moe_top_k": moe_top_k,
        "moe_aux_coef": (
            0.01 if getattr(args, "moe_aux_coef", None) is None
            else args.moe_aux_coef),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="full config (else fast smoke)")
    ap.add_argument("--alpha-diff", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override epoch count")
    ap.add_argument("--cap", type=int, default=None, help="override corpus cap (samples)")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="SFT batch size (run_synthetic_sft hardcoded 4 -> 4x steps; sp troubleshoot)")
    ap.add_argument("--d-model", type=int, default=None, help="override model width (full default 128)")
    ap.add_argument("--n-layers", type=int, default=None, help="override model depth (full default 2)")
    ap.add_argument("--n-kv-heads", type=int, default=None)
    ap.add_argument("--num-heads", type=int, default=None,
                    help="attention heads (fresh default 4; metadata-authoritative with --resume-from)")
    ap.add_argument("--seq-len", type=int, default=None,
                    help="context length override (smoke/full default when fresh; metadata-authoritative on resume)")
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    mla_group = ap.add_mutually_exclusive_group()
    mla_group.add_argument("--use-mla", dest="use_mla", action="store_true")
    mla_group.add_argument("--no-use-mla", dest="use_mla", action="store_false")
    ap.set_defaults(use_mla=None)
    moe_group = ap.add_mutually_exclusive_group()
    moe_group.add_argument("--use-moe", dest="use_moe", action="store_true")
    moe_group.add_argument("--no-use-moe", dest="use_moe", action="store_false")
    ap.set_defaults(use_moe=None)
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--moe-top-k", type=int, default=None)
    ap.add_argument("--moe-aux-coef", type=float, default=None)
    ap.add_argument("--tokenizer-path", default=None,
                    help="use this prebuilt tokenizer instead of building one on the corpus (REQUIRED with "
                         "--resume-from so the vocab matches the resumed checkpoint's embeddings)")
    ap.add_argument("--resume-from", default=None,
                    help="load this checkpoint into BOTH arms before training (in-chain Stage-B-DRO ablation: "
                         "both arms continue from a shared Stage A so only alpha_diff varies). Bound metadata "
                         "selects the architecture; any explicit architecture override must agree.")
    ap.add_argument("--corpus", default=CORPUS,
                    help="corpus path (codex MED-HIGH 2: axis-agnostic via flag, not source edit). "
                         "Default = the middle-grade discrimination_strength corpus.")
    ap.add_argument("--axis-label", default="discrimination_strength",
                    help="axis label printed into the run output (so logs can't mislabel which axis ran)")
    ap.add_argument("--report", default=None,
                    help="write the ab_delta_report + full run provenance (corpus sha256, git SHA, seed, "
                         "config, edges, row counts) to this JSON path (codex MED-HIGH 1: bind run identity to "
                         "the record so a canonical decision is reproducible)")
    ap.add_argument("--git-sha", default=None,
                    help="bind THIS git SHA in --report provenance. Pass $(git rev-parse HEAD) from the source "
                         "repo when running on a non-git host (e.g. spark, a file-ferry), where the in-run "
                         "`git rev-parse` falls back to None (sp audit @500a7c2).")
    a = ap.parse_args()

    # smoke vs full. seq_len MUST clear the response length (reasoning+code = 400-867 tokens on this corpus) or
    # the TARGET truncates and the SFT signal is a confound -- the full config uses 1152 (train_scaled default).
    # The smoke deliberately uses a tiny seq_len for fast pipeline validation only (truncation expected; its
    # numbers are NOT a clean measurement).
    cap = a.cap if a.cap is not None else (None if a.full else 1200)
    epochs = a.epochs if a.epochs is not None else (8 if a.full else 2)
    architecture_defaults = (
        (128, 2, 1152) if a.full else (64, 2, 128))
    shared_base_state = None
    resumed_tokenizer = None
    if a.resume_from:
        if not os.path.isfile(a.resume_from):
            raise SystemExit(
                f"--resume-from checkpoint does not exist: {a.resume_from}")
        if not a.tokenizer_path:
            raise SystemExit(
                "--resume-from requires --tokenizer-path so the source token-ID "
                "mapping can be validated")
        try:
            with load_checkpoint_consumer_bundle(
                a.resume_from,
                a.tokenizer_path,
                {
                    "d_model": a.d_model,
                    "num_heads": a.num_heads,
                    "n_layers": a.n_layers,
                    "n_kv_heads": a.n_kv_heads,
                    "seq_len": a.seq_len,
                    "rope_theta": a.rope_theta,
                    "d_ff": a.d_ff,
                    "use_mla": a.use_mla,
                    "use_moe": a.use_moe,
                    "num_experts": a.num_experts,
                    "moe_top_k": a.moe_top_k,
                    "moe_aux_coef": a.moe_aux_coef,
                },
            ) as bundle:
                model_architecture = dict(bundle.architecture)
                if bundle.snapshot.tokenizer_sha256 is None:
                    raise CheckpointMetadataError(
                        "Phase4 resume bundle lost its tokenizer snapshot")
                resumed_tokenizer = ReasoningTokenizer.from_bytes(
                    bundle.snapshot.read_tokenizer_bytes(),
                    source=f"snapshot of {a.tokenizer_path}",
                )
                # Both arms read this exact same in-memory mapping. MappingProxyType
                # prevents accidental key replacement; load_state_dict copies the
                # tensors into each arm before either optimizer can mutate a model.
                shared_base_state = MappingProxyType(dict(bundle.state))
        except CheckpointMetadataError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        model_architecture = _resolve_model_architecture(
            a, architecture_defaults)
    d_model = model_architecture["d_model"]
    n_layers = model_architecture["n_layers"]
    seq_len = model_architecture["seq_len"]
    holdout_frac = 0.12

    with open(a.corpus) as _cf:
        raw = json.load(_cf)
    # codex MED 3: accept both a bare array AND a versioned {schema_version, samples} verified-dataset wrapper
    # (same shape p3_acceptance_check + verified_dataset_io handle) -- else the canonical path iterates dict keys.
    samples = _corpus_samples(raw)
    holdout_catalog = load_canonical_strict_c_holdout_catalog()
    rows = [
        row
        for row in (
            _extract(sample, holdout_catalog=holdout_catalog)
            for sample in samples
        )
        if row
    ]
    # codex HIGH 1: the lint is _extract's contract (verification.success + finite [0,1] scalar + string fields).
    # Fail closed if it dropped any row -- a stale/malformed corpus must not silently train on a partial set.
    if not samples or len(rows) != len(samples):
        raise SystemExit(f"REFUSE: corpus {a.corpus} has {len(samples)} rows but only {len(rows)} pass the "
                         f"verified-dataset lint (verification.success + finite [0,1] scalar + string fields). "
                         f"Regenerate/repair the corpus before the A/B.")
    if cap:
        rows = rows[:cap]
    print(f"axis={a.axis_label} corpus={a.corpus} usable={len(rows)}/{len(samples)} | "
          f"config={'FULL' if a.full else 'SMOKE'} epochs={epochs} "
          f"d_model={d_model} num_heads={model_architecture['num_heads']} "
          f"seq_len={seq_len} use_moe={model_architecture['use_moe']}", flush=True)

    # deterministic split (paired arms share it)
    rng = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(len(rows), generator=rng).tolist()
    rows = [rows[i] for i in perm]
    n_hold = max(num_grp := 4, int(len(rows) * holdout_frac))
    holdout, train_rows = rows[:n_hold], rows[n_hold:]
    print(f"train={len(train_rows)} holdout={len(holdout)}", flush=True)

    tmp = tempfile.mkdtemp()
    train_jsonl = os.path.join(tmp, "train.jsonl")
    _write_jsonl(train_rows, train_jsonl)
    if resumed_tokenizer is not None:
        tok_path = a.tokenizer_path
        tok = resumed_tokenizer
        print(f"using immutable resumed tokenizer {tok_path}", flush=True)
    elif a.tokenizer_path:
        tok_path = a.tokenizer_path                          # shared tokenizer (vocab must match --resume-from ckpt)
        print(f"using prebuilt tokenizer {tok_path}", flush=True)
        tok = ReasoningTokenizer.load(tok_path)
    else:
        tok_path = os.path.join(tmp, "tok.json")
        train_to_file([train_jsonl], tok_path, vocab_size=4096)
        tok = ReasoningTokenizer.load(tok_path)

    os.environ["PHASE4_DIFFICULTY_HARDENED"] = "1"   # soundness path: signal passed sp's formal P3 @robust

    def train_fn(alpha_diff, seed):
        import time
        torch.manual_seed(seed)
        if DEV is not None and DEV.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        cfg = TrainingRunConfig(
            mode="scratch", vocab_size=tok.vocab_size, **model_architecture)
        trainer = create_train_from_scratch_trainer(cfg, tokenizer=tok, with_reference=False)
        if shared_base_state is not None:                      # both arms copy one immutable in-memory Stage-A base
            trainer.model.load_state_dict(shared_base_state)  # only alpha_diff (Stage-B DRO) varies
            print(f"[arm={'treatment' if alpha_diff > 0 else 'baseline'}] resumed shared base weights from {a.resume_from}", flush=True)
        if DEV is not None:                                   # FORCE the accelerator (trainer defaults CPU)
            trainer.device = DEV
            trainer.model = trainer.model.to(DEV)
        arm = "treatment" if alpha_diff > 0 else "baseline"
        print(f"[arm={arm} alpha_diff={alpha_diff} dev={trainer.device}] training {epochs} epochs "
              f"on {len(train_rows)} samples", flush=True)
        batches = []
        for i in range(0, len(train_rows), a.batch_size):
            chunk = train_rows[i:i + a.batch_size]
            texts = [f"{prompt}\n{response}" for prompt, response, _ in chunk]
            prompts = [prompt for prompt, _, _ in chunk]
            diffs = [diff for _, _, diff in chunk] if alpha_diff > 0 else None
            batches.append(trainer.make_sft_batch(
                texts, seq_len=seq_len, prompts=prompts, difficulties=diffs))
        criterion = SFTGOLoss(
            alpha=0.5,
            num_groups=4,
            alpha_diff=alpha_diff,
            sync_metrics=False,
        )
        optimizer = torch.optim.AdamW(trainer.trainable_parameters(), lr=2e-4)
        for ep in range(epochs):
            t0 = time.time()
            ep_loss_sum = None
            ep_n = 0
            for batch in batches:
                batch = trainer._move_sft_batch(batch)
                optimizer.zero_grad()
                logits = trainer.forward_logits(batch.input_ids, None)
                assert batch.attention_mask is not None
                assert batch.token_importance is not None
                assert batch.doxastele_mask is not None
                loss_t, _ = criterion(
                    logits[:, :-1, :],
                    batch.labels[:, 1:],
                    attention_mask=batch.attention_mask[:, 1:],
                    token_importance=batch.token_importance[:, 1:],
                    doxastele_mask=batch.doxastele_mask[:, 1:],
                    group_importance=batch.difficulty,
                )
                loss_t.backward()
                torch.nn.utils.clip_grad_norm_(trainer.trainable_parameters(), 1.0)
                optimizer.step()
                loss_for_log = loss_t.detach()
                ep_loss_sum = (
                    loss_for_log if ep_loss_sum is None
                    else ep_loss_sum + loss_for_log
                )
                ep_n += 1
            if ep_n == 0:
                loss = None
            else:
                assert ep_loss_sum is not None
                loss = float((ep_loss_sum / ep_n).cpu())
            print(f"  [{arm}] epoch {ep + 1}/{epochs}  loss={loss}  {time.time() - t0:.0f}s", flush=True)
            if DEV is not None and DEV.type == "mps":
                torch.mps.empty_cache()                       # MPS hang mitigation (free GPU mem per epoch)
        return trainer

    def eval_fn(trainer):
        return _per_bucket_eval(trainer, holdout, seq_len, num_groups=num_grp)

    difficulty_scalars = [d for _, _, d in train_rows]
    # The pre-flight MUST measure at the real DRO grouping: make_difficulty_groups(robust) clips to [p2,p98]
    # then equal-width-bins. Replicate those bin boundaries in scalar space so check_gradient_gate sees the
    # robust grouping (not the raw one, which refuses at 1.75) -- the edges-rule / single-source discipline.
    dsc = torch.tensor(difficulty_scalars, dtype=torch.float)
    lo, hi = float(torch.quantile(dsc, 0.02)), float(torch.quantile(dsc, 0.98))
    edges = [lo + (hi - lo) * q for q in (0.25, 0.5, 0.75)] if hi > lo else [0.25, 0.5, 0.75]
    print(f"robust grouping edges (p2={lo:.3f} p98={hi:.3f}): {[round(e,3) for e in edges]}", flush=True)
    report = run_ab(train_fn, eval_fn, alpha_diff=a.alpha_diff, seed=a.seed, allow_poc=False,
                    difficulty_scalars=difficulty_scalars, bucket_edges=edges,
                    min_bucket_count=a.batch_size)   # match the train step (train_scaled gate uses batch_size) -- sp review

    print("\n=== ab_delta_report ===", flush=True)
    print(f"verdict        : {report['verdict']}")
    print(f"resolution     : {report['resolution']} auditable buckets")
    print(f"easy_delta     : {report['easy_bucket_delta']:+.4f}   hard_delta: {report['hard_bucket_delta']:+.4f}")
    print(f"do_no_harm     : {report['do_no_harm_pass']}")
    for d in report["delta_per_bucket"]:
        print(f"  bucket {d['bucket_id']}: base={d['baseline_accuracy']} treat={d['treatment_accuracy']} "
              f"delta={d['delta_accuracy']:+.4f} n={d['baseline_count']}")

    if a.report:
        import hashlib
        import subprocess
        git_sha = a.git_sha                                          # explicit (for non-git hosts) takes precedence
        if git_sha is None:
            try:
                git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            except Exception:                                        # noqa: BLE001 (non-git host -> None)
                git_sha = None
        with open(a.corpus, "rb") as cf:
            corpus_sha = hashlib.sha256(cf.read()).hexdigest()
        provenance = {
            "ab_delta_report": report,
            "axis_label": a.axis_label, "corpus": a.corpus, "corpus_sha256": corpus_sha,
            "git_sha": git_sha, "seed": a.seed, "epochs": epochs, "cap": cap,
            "batch_size": a.batch_size, "seq_len": seq_len, "d_model": d_model,
            "num_heads": model_architecture["num_heads"], "n_layers": n_layers,
            "use_moe": model_architecture["use_moe"],
            "num_experts": model_architecture["num_experts"],
            "moe_top_k": model_architecture["moe_top_k"],
            "resume_from": a.resume_from,
            "device": str(DEV), "bucket_edges": edges, "rows_usable": len(rows),
            "train_rows": len(train_rows), "holdout_rows": len(holdout),
        }
        d = os.path.dirname(a.report) or "."
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".json.tmp")        # atomic write (codex batched --report item)
        with os.fdopen(fd, "w") as f:
            json.dump(provenance, f, indent=2)
        os.replace(tmp, a.report)
        print(f"\nreport+provenance -> {a.report} (corpus_sha256 {corpus_sha[:12]}…, git {(git_sha or '?')[:7]})",
              flush=True)
    return report


if __name__ == "__main__":
    main()
