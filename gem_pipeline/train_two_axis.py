"""Two-axis production SFT-GO chain (the canonical "Option B").

This is a THIN orchestrator. It does not reimplement training -- it sequences two
``train_scaled.run`` stages, each driving the difficulty axis where that axis is
*meaningful* (the load-bearing constraint from the two-axis decision):

  Stage A -- main single-function C, graded by ``discrimination_strength``
             (a genuinely GRADED prediction-difficulty curriculum on ordinary C).
             corpus: dataset.discrimination_strength.json (difficulty.scalar IS
             discrimination_strength).

  Stage B -- masked-composition C, graded by ``mutation_kill_rate``
             (producer-UNGAMEABLE soundness + multi-function composition reasoning).
             corpus: dataset.mutation_kill_rate.diverse[6k].json (difficulty.scalar
             IS kill_rate). WARM-STARTS from Stage A's weights, then trains a new run.

  Stage B-only -- after a judged Stage A durability probe, reuse the existing
             Stage A checkpoint + tokenizer and train only Stage B from that
             exact checkpoint.

Both corpora are already axis-stamped (``difficulty.scalar`` carries the right axis),
so ``train_scaled.run(..., alpha_diff>0)`` runs the correct axis's worst-difficulty-
group DRO automatically -- the orchestrator never needs to know which axis it is.

Decision of record: ``docs/roadmap/tracks/iter_3_c_corpus_diversity_20260629/DECISION-two-axis-canonical.md``.

Reuse / no-core-change contract (the four hard requirements):
  1. ``train_scaled.run`` does ALL training (axis-agnostic, per-batch-shuffled, GATED
     by ``_assert_corpus_gradient`` at the exact ``make_difficulty_groups`` DRO grouping).
  2. ONE shared tokenizer over BOTH corpora: this driver converts both corpora to JSONL,
     builds a single tokenizer over both JSONLs, then calls ``run`` per stage with
     ``prebuilt_jsonl=True`` + ``rebuild_tokenizer=False`` so neither stage re-converts or
     overwrites the shared tokenizer. Identical ``d_model/num_heads/n_layers/seq_len/vocab``
     across both stages (vocab = the shared tokenizer's).
  3. Checkpoint chaining uses the explicit weights-only warm-start contract: Stage A
     -> ckptA; Stage B writes a new ckptB with ``init_checkpoint_path=ckptA``. Resume
     is reserved for exact same-corpus continuation with optimizer/RNG restoration.
  4. ``alpha_diff>0`` is LOCKED unless the operator unlocks it. This orchestrator NEVER
     sets the unlock env -- the caller must export ``PHASE4_DIFFICULTY_HARDENED=1`` (or
     ``ALPHA_DIFF_EXPERIMENTAL=1``); if unset, ``run`` raises (correct). The ``--smoke``
     path sets it because the smoke IS the operator.

Run from the repo ROOT with a torch venv (e.g. strict_c_pipeline/.venv):
  PHASE4_DIFFICULTY_HARDENED=1 strict_c_pipeline/.venv/bin/python \
      gem_pipeline/train_two_axis.py --stage-a-only --alpha-diff 0.5 --epochs 12 --batch-size 16

Then, only if Stage A is judged durable:
  PHASE4_DIFFICULTY_HARDENED=1 strict_c_pipeline/.venv/bin/python \
      gem_pipeline/train_two_axis.py --stage-b-only --alpha-diff 0.5 --epochs 12 --batch-size 16

Two-stage smoke (full corpora, tiny model, one epoch each):
  strict_c_pipeline/.venv/bin/python gem_pipeline/train_two_axis.py --smoke
"""
import argparse
import os
import sys
import tempfile
import time
import importlib
import torch

sys.path.insert(0, os.path.abspath("gem_pipeline"))
sys.path.append(os.path.abspath("strict_c_pipeline"))

# Reuse train_scaled's run() verbatim -- the single training implementation (req 1).
from train_scaled import _training_state_path, run
from train_tokenizer import train_canonical_bundle
from tokenizer import ReasoningTokenizer
from main import _alpha_diff_curriculum_unlocked

# Production corpus defaults (the two-axis decision's named inputs).
DEFAULT_DISC_CORPUS = "strict_c_pipeline/data/diversified/dataset.discrimination_strength.json"
DEFAULT_KILL_CORPUS = "strict_c_pipeline/data/diversified/dataset.mutation_kill_rate.diverse.json"

# Production artifact defaults (all gitignored: *.jsonl / *.json / gem_pipeline/artifacts).
DEFAULT_DISC_JSONL = "gem_pipeline/artifacts/two_axis/disc_strength.jsonl"
DEFAULT_KILL_JSONL = "gem_pipeline/artifacts/two_axis/kill_rate.jsonl"
DEFAULT_TOKENIZER = "gem_pipeline/artifacts/two_axis/shared_tokenizer.json"
DEFAULT_CKPT_A = "gem_pipeline/checkpoints/two_axis_stageA_disc_strength.pt"
DEFAULT_CKPT_B = "gem_pipeline/checkpoints/two_axis_stageB_kill_rate.pt"


def _banner(text):
    """Prints a visually distinct stage banner so the chain is legible in logs."""
    bar = "=" * 78
    print(f"\n{bar}\n{text}\n{bar}", flush=True)


def _load_convert_to_jsonl():
    """Import converter entrypoint without a static unresolved-import warning."""
    try:
        return importlib.import_module("src.generation.converter").convert_to_jsonl
    except ModuleNotFoundError as exc:
        if exc.name not in {"src", "src.generation", "src.generation.converter"}:
            raise
    return importlib.import_module("generation.converter").convert_to_jsonl


def convert_both(disc_corpus, kill_corpus, disc_jsonl, kill_jsonl,
                 require_verification=True):
    """Convert both axis-stamped corpora to CoT-gated JSONL (req 2, conversion half).

    Done HERE (not inside ``run``) so the shared tokenizer can be built over both JSONLs
    before either stage trains; both ``run`` calls then pass ``prebuilt_jsonl=True``.

    Args:
        disc_corpus: path to the discrimination_strength JSON corpus (Stage A input).
        kill_corpus: path to the mutation_kill_rate JSON corpus (Stage B input).
        disc_jsonl: output JSONL path for Stage A.
        kill_jsonl: output JSONL path for Stage B.
        require_verification: fail-closed -- drop rows carrying NO verification marker.
            Both production corpora carry ``verification.success=True``, so this is the
            correct, strict default.
    """
    convert_to_jsonl = _load_convert_to_jsonl()
    for label, src, dst in (("Stage A (discrimination_strength)", disc_corpus, disc_jsonl),
                            ("Stage B (mutation_kill_rate)", kill_corpus, kill_jsonl)):
        print(f"[two-axis] converting {label}: {src} -> {dst} "
              f"(require_verification={require_verification})", flush=True)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        convert_to_jsonl(src, dst, require_verification=require_verification)


def build_shared_tokenizer(disc_jsonl, kill_jsonl, tokenizer_path, vocab_size=4096):
    """Build ONE BPE tokenizer over BOTH JSONLs (req 2, tokenizer half).

    A single shared vocabulary is what makes the two stages weight-compatible: Stage B
    warm-starts Stage A's embedding/lm_head, so both must index the same token ids. Returns
    the trained tokenizer's vocab_size (the model's vocab for BOTH stages).
    """
    os.makedirs(os.path.dirname(tokenizer_path) or ".", exist_ok=True)
    print(f"[two-axis] building SHARED tokenizer over BOTH corpora -> {tokenizer_path}\n"
          f"           sources = [{disc_jsonl}, {kill_jsonl}]  vocab_size={vocab_size}",
          flush=True)
    vocab = train_canonical_bundle(
        [disc_jsonl, kill_jsonl],
        tokenizer_path,
        vocab_size=vocab_size,
    )
    print(f"[two-axis] shared tokenizer vocab_size={vocab}", flush=True)
    return vocab


def _state_dicts_differ(path_a, path_b):
    """True iff any parameter tensor differs between two checkpoints.

    Used by the smoke to prove Stage B actually trained (ckptB must diverge from the
    Stage A weights it loaded). Compares on CPU, float-tolerant per tensor.
    """
    sa = torch.load(path_a, map_location="cpu", weights_only=True)
    sb = torch.load(path_b, map_location="cpu", weights_only=True)
    if sa.keys() != sb.keys():
        return True
    for key in sa:
        if not torch.equal(sa[key], sb[key]):
            return True
    return False


def _stage_b_artifact_paths(ckpt_b):
    state_path = _training_state_path(ckpt_b)
    return (ckpt_b, state_path, f"{state_path}.tmp")


def _existing_stage_b_artifacts(ckpt_b):
    return [path for path in _stage_b_artifact_paths(ckpt_b) if os.path.exists(path)]


def _refuse_stage_b_reseed_collision(ckpt_b, restart_stage_b=False):
    existing = _existing_stage_b_artifacts(ckpt_b)
    if existing and not restart_stage_b:
        raise SystemExit(
            "ERROR: Stage B checkpoint/state already exists; refusing to replace "
            f"{ckpt_b} and overwrite a resumable Stage B run. "
            f"Existing artifacts: {', '.join(existing)}. Pass --restart-stage-b "
            "only when intentionally discarding the current Stage B attempt."
        )


def _prepare_stage_b_output(ckpt_b, restart_stage_b=False):
    """Reserve a fresh Stage B output, discarding it only when requested."""
    _refuse_stage_b_reseed_collision(ckpt_b, restart_stage_b=restart_stage_b)
    removed = []
    if restart_stage_b:
        for path in _stage_b_artifact_paths(ckpt_b):
            try:
                os.remove(path)
                removed.append(path)
            except FileNotFoundError:
                pass
    if removed:
        print(f"[two-axis] removed stale Stage B artifacts: {', '.join(removed)}",
              flush=True)


def train_two_axis(disc_corpus, kill_corpus, ckpt_a, ckpt_b,
                   disc_jsonl=DEFAULT_DISC_JSONL, kill_jsonl=DEFAULT_KILL_JSONL,
                   tokenizer_path=DEFAULT_TOKENIZER, alpha_diff=0.5, epochs=12,
                   batch_size=16, seq_len=1152, d_model=256, num_heads=8, n_layers=2,
                   lr=3e-4, vocab_size=4096, seed=0, require_verification=True, prebuilt_jsonl=False,
                   stage_a_only=False, stage_b_only=False, restart_stage_b=False):
    """Sequence the two SFT-GO stages: shared tokenizer -> Stage A -> chain -> Stage B.

    Thin sequencer only -- ``train_scaled.run`` owns all training, the DRO, and the
    production gradient gate. Returns ``(ckpt_a, ckpt_b)``.

    Stage A trains the discrimination_strength DRO on the main-C corpus and writes
    ckpt_a. Stage B writes a fresh ckpt_b using ``init_checkpoint_path=ckpt_a``;
    this loads Stage A's weights while deliberately resetting optimizer, epoch, RNG,
    and corpus order for the mutation_kill_rate run. ckpt_a is left intact.

    The unlock for ``alpha_diff>0`` is the CALLER's responsibility (req 4): this function
    never sets ``PHASE4_DIFFICULTY_HARDENED`` / ``ALPHA_DIFF_EXPERIMENTAL``. If unset and
    ``alpha_diff>0``, the first ``run`` raises -- which is correct.
    """
    if stage_a_only and stage_b_only:
        raise ValueError("stage_a_only and stage_b_only are mutually exclusive")

    if not stage_a_only:
        _refuse_stage_b_reseed_collision(ckpt_b, restart_stage_b=restart_stage_b)

    if alpha_diff > 0.0 and not _alpha_diff_curriculum_unlocked():
        # Pre-flight HINT only -- we do NOT set the env (req 4). run() will raise next.
        print("[two-axis] NOTE: alpha_diff>0 is LOCKED. Export PHASE4_DIFFICULTY_HARDENED=1 "
              "(signals hardened) or ALPHA_DIFF_EXPERIMENTAL=1 (POC-acknowledged) to unlock. "
              "train_scaled.run will raise until then -- by design.", flush=True)

    if stage_b_only:
        if not os.path.exists(ckpt_a):
            raise FileNotFoundError(f"Stage B-only requires existing Stage A checkpoint: {ckpt_a}")
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Stage B-only requires existing shared tokenizer: {tokenizer_path}")
        if not prebuilt_jsonl:
            convert_both(disc_corpus, kill_corpus, disc_jsonl, kill_jsonl,
                         require_verification=require_verification)
        else:
            print(f"[two-axis] prebuilt JSONL: skipping convert; using ferried {disc_jsonl} + {kill_jsonl}", flush=True)
        print(f"[two-axis] Stage B-only: reusing existing shared tokenizer {tokenizer_path}", flush=True)
        _prepare_stage_b_output(ckpt_b, restart_stage_b=restart_stage_b)
        print(f"[two-axis] Stage B-only warm start source: {ckpt_a}", flush=True)
        _banner("STAGE B ONLY | corpus=mutation_kill_rate (masked-composition C) | "
                f"axis=mutation_kill_rate DRO (alpha_diff={alpha_diff})\n"
                f"  in : {kill_corpus}\n  jsonl: {kill_jsonl}\n"
                f"  out: {ckpt_b} (fresh run warm-started from judged Stage A weights)")
        run(kill_corpus, kill_jsonl, tokenizer_path, ckpt_b,
            epochs=epochs, batch_size=batch_size, seq_len=seq_len, d_model=d_model,
            num_heads=num_heads, n_layers=n_layers, lr=lr, rebuild_tokenizer=False,
            prebuilt_jsonl=True, resume=False, require_verification=require_verification,
            alpha_diff=alpha_diff, seed=seed,
            init_checkpoint_path=ckpt_a)
        print(f"[two-axis] Stage B complete -> {ckpt_b}", flush=True)
        return ckpt_a, ckpt_b

    # Step 1: convert both corpora, then build ONE tokenizer over both (req 2). prebuilt_jsonl skips ONLY the
    # convert (the converter pulls in src.verification.engine, which is heavy/absent on a training-only host like
    # spark) -- pre-convert on a full checkout, ferry the JSONLs, and the tokenizer still builds here (no engine).
    if not prebuilt_jsonl:
        convert_both(disc_corpus, kill_corpus, disc_jsonl, kill_jsonl,
                     require_verification=require_verification)
    else:
        print(f"[two-axis] prebuilt JSONL: skipping convert; using ferried {disc_jsonl} + {kill_jsonl}", flush=True)
    vocab = build_shared_tokenizer(disc_jsonl, kill_jsonl, tokenizer_path,
                                   vocab_size=vocab_size)

    shared_cfg = (f"d_model={d_model} num_heads={num_heads} n_layers={n_layers} "
                  f"seq_len={seq_len} vocab={vocab} (shared across BOTH stages)")
    print(f"[two-axis] shared model config: {shared_cfg}", flush=True)

    # Step 2: Stage A -- discrimination_strength DRO on main-C -> ckpt_a.
    _banner("STAGE A | corpus=discrimination_strength (main single-function C) | "
            f"axis=discrimination_strength DRO (alpha_diff={alpha_diff})\n"
            f"  in : {disc_corpus}\n  jsonl: {disc_jsonl}\n  out: {ckpt_a} (fresh, resume=False)")
    run(disc_corpus, disc_jsonl, tokenizer_path, ckpt_a,
        epochs=epochs, batch_size=batch_size, seq_len=seq_len, d_model=d_model,
        num_heads=num_heads, n_layers=n_layers, lr=lr, rebuild_tokenizer=False,
        prebuilt_jsonl=True, resume=False, require_verification=require_verification,
        alpha_diff=alpha_diff, seed=seed)
    print(f"[two-axis] Stage A complete -> {ckpt_a}", flush=True)

    # Owner call (d1196bf2): run Stage A ALONE first as the disc_strength-at-scale durability probe; chain
    # into Stage B only if A proves durable. --stage-a-only stops here -- ckpt_a is a complete, resumable
    # Stage A checkpoint (Stage B can later warm-start from it without restoring Stage A's optimizer).
    if stage_a_only:
        _banner(f"STAGE A ONLY (durability probe) DONE\n  Stage A (disc_strength) -> {ckpt_a}\n"
                f"  Stage B SKIPPED -- rerun with --stage-b-only to chain it once A is judged durable "
                f"(a plain rerun would hit the checkpoint-overwrite guard on the existing ckpt_a).")
        return ckpt_a, None

    # Step 3: reserve a fresh Stage B destination. The source stays separate so
    # exact-resume state can never be confused with a new-corpus warm start.
    _prepare_stage_b_output(ckpt_b, restart_stage_b=restart_stage_b)
    print(f"[two-axis] Stage B warm start source: {ckpt_a}; fresh output: {ckpt_b}",
          flush=True)

    # Step 4: Stage B -- mutation_kill_rate DRO on masked-composition C, fresh state.
    _banner("STAGE B | corpus=mutation_kill_rate (masked-composition C) | "
            f"axis=mutation_kill_rate DRO (alpha_diff={alpha_diff})\n"
            f"  in : {kill_corpus}\n  jsonl: {kill_jsonl}\n"
            f"  out: {ckpt_b} (fresh run warm-started from Stage A weights)")
    run(kill_corpus, kill_jsonl, tokenizer_path, ckpt_b,
        epochs=epochs, batch_size=batch_size, seq_len=seq_len, d_model=d_model,
        num_heads=num_heads, n_layers=n_layers, lr=lr, rebuild_tokenizer=False,
        prebuilt_jsonl=True, resume=False, require_verification=require_verification,
        alpha_diff=alpha_diff, seed=seed,
        init_checkpoint_path=ckpt_a)
    print(f"[two-axis] Stage B complete -> {ckpt_b}", flush=True)

    _banner(f"TWO-AXIS CHAIN DONE\n  Stage A (disc_strength) -> {ckpt_a}\n"
            f"  Stage B (kill_rate, warm-started from A) -> {ckpt_b}")
    return ckpt_a, ckpt_b


def run_smoke():
    """Two-stage smoke over the FULL corpora with a tiny model (the required validation).

    Exercises the REAL two-stage run once: shared tokenizer over both JSONLs, Stage A
    convert+gate+train+save, chain, Stage B warm-start+gate+train+save. Asserts the four
    checks: (a) shared tokenizer over both, (b) Stage A gate passes + ckptA saved,
    (c) Stage B loads ckptA weights with fresh state + gate passes + ckptB saved,
    (d) ckptB != ckptA.

    The smoke IS the operator, so it sets the alpha_diff unlock env here (the orchestrator
    itself never does -- req 4). Tiny: d_model 64 / n_layers 2 / seq_len 512 / epochs 1 /
    batch 16. All artifacts go to a tmp dir.
    """
    os.environ["PHASE4_DIFFICULTY_HARDENED"] = "1"  # smoke = operator: unlock alpha_diff>0
    tmp = tempfile.mkdtemp(prefix="two_axis_smoke_")
    print(f"[smoke] tmp artifact dir: {tmp}", flush=True)
    disc_jsonl = os.path.join(tmp, "disc_strength.jsonl")
    kill_jsonl = os.path.join(tmp, "kill_rate.jsonl")
    tok = os.path.join(tmp, "shared_tokenizer.json")
    ckpt_a = os.path.join(tmp, "stageA_disc_strength.pt")
    ckpt_b = os.path.join(tmp, "stageB_kill_rate.pt")

    t0 = time.time()
    train_two_axis(DEFAULT_DISC_CORPUS, DEFAULT_KILL_CORPUS, ckpt_a, ckpt_b,
                   disc_jsonl=disc_jsonl, kill_jsonl=kill_jsonl, tokenizer_path=tok,
                   alpha_diff=0.5, epochs=1, batch_size=16, seq_len=512, d_model=64,
                   num_heads=4, n_layers=2, seed=0)

    # ---- the four checks ----
    _banner("SMOKE CHECKS")
    ok = True

    # (a) shared tokenizer built over BOTH JSONLs.
    a_ok = os.path.exists(tok)
    vocab = ReasoningTokenizer.load(tok).vocab_size if a_ok else None
    print(f"[smoke] (a) shared tokenizer over BOTH JSONLs: {'PASS' if a_ok else 'FAIL'} "
          f"(path={tok} vocab={vocab})", flush=True)
    ok = ok and a_ok

    # (b) Stage A checkpoint saved (its gradient gate PASS is printed by run() above --
    #     'production gradient gate PASSED' for the disc_strength axis).
    b_ok = os.path.exists(ckpt_a)
    print(f"[smoke] (b) Stage A ckptA saved: {'PASS' if b_ok else 'FAIL'} (path={ckpt_a}) "
          f"-- see 'production gradient gate PASSED' under STAGE A (disc_strength axis)",
          flush=True)
    ok = ok and b_ok

    # (c) Stage B checkpoint saved (its warm-start message + gate PASS are printed by run()
    #     above -- 'warm-started model weights from <ckptA>' and 'production gradient gate
    #     PASSED' for the kill_rate axis, N_eff ~3.04 / bucket2 ~94).
    c_ok = os.path.exists(ckpt_b)
    print(f"[smoke] (c) Stage B ckptB saved: {'PASS' if c_ok else 'FAIL'} (path={ckpt_b}) "
          f"-- see 'warm-started model weights from {ckpt_a}' + 'production gradient gate PASSED' "
          f"under STAGE B (kill_rate axis)", flush=True)
    ok = ok and c_ok

    # (d) ckptB differs from ckptA -> Stage B actually trained (didn't just copy A).
    d_ok = b_ok and c_ok and _state_dicts_differ(ckpt_a, ckpt_b)
    print(f"[smoke] (d) ckptB != ckptA (Stage B trained): {'PASS' if d_ok else 'FAIL'}",
          flush=True)
    ok = ok and d_ok

    print(f"\n[smoke] RESULT: {'ALL CHECKS PASS' if ok else 'FAILURE'} "
          f"({time.time()-t0:.1f}s)", flush=True)
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description="Two-axis production SFT-GO chain (Option B): Stage A "
                    "discrimination_strength (main C) -> Stage B mutation_kill_rate "
                    "(masked composition, warm-starts from A). Thin sequencer over train_scaled.run.")
    ap.add_argument("--disc-corpus", default=DEFAULT_DISC_CORPUS,
                    help="Stage A corpus (difficulty.scalar = discrimination_strength).")
    ap.add_argument("--kill-corpus", default=DEFAULT_KILL_CORPUS,
                    help="Stage B corpus (difficulty.scalar = mutation_kill_rate). "
                         "Accepts the .diverse.json (1500) or .diverse6k.json (6000).")
    ap.add_argument("--disc-jsonl", default=DEFAULT_DISC_JSONL)
    ap.add_argument("--kill-jsonl", default=DEFAULT_KILL_JSONL)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                    help="Shared tokenizer path (built once over BOTH JSONLs).")
    ap.add_argument("--ckpt-a", default=DEFAULT_CKPT_A, help="Stage A output checkpoint.")
    ap.add_argument("--ckpt-b", default=DEFAULT_CKPT_B,
                    help="Stage B output checkpoint (fresh state, initialized from Stage A weights).")
    ap.add_argument("--alpha-diff", type=float, default=0.5,
                    help="Worst-difficulty-group DRO weight for BOTH stages (>0 required "
                         "for the two-axis chain). LOCKED unless the CALLER exports "
                         "PHASE4_DIFFICULTY_HARDENED=1 or ALPHA_DIFF_EXPERIMENTAL=1; this "
                         "orchestrator never sets it (train_scaled.run raises if unset).")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1152)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-unverified", action="store_true",
                    help="Admit corpus rows carrying NO verification marker (default "
                         "fail-closed). Both production corpora are marked, so leave off.")
    ap.add_argument("--smoke", action="store_true",
                    help="Run the two-stage validation smoke (full corpora, tiny model, "
                         "one epoch each, tmp artifacts) and exit. Sets the alpha_diff "
                         "unlock env itself (the smoke is the operator).")
    ap.add_argument("--prebuilt-jsonl", action="store_true",
                    help="Skip the convert step and use pre-converted --disc-jsonl/--kill-jsonl (pre-convert on "
                         "a full checkout + ferry them when running on a training-only host without the "
                         "src.verification.engine the converter imports). The tokenizer still builds here.")
    ap.add_argument("--stage-a-only", action="store_true",
                    help="Run ONLY Stage A (discrimination_strength) and stop -- the disc_strength-at-scale "
                         "durability probe (Owner call d1196bf2). ckpt_a is a complete resumable checkpoint; "
                         "rerun with --stage-b-only to chain Stage B once Stage A is judged durable.")
    ap.add_argument("--stage-b-only", action="store_true",
                    help="Run ONLY Stage B from an existing judged --ckpt-a and existing shared --tokenizer. "
                         "Warm-starts a fresh ckpt_b from ckpt_a so Stage A is not retrained.")
    ap.add_argument("--restart-stage-b", action="store_true",
                    help="Allow replacing --ckpt-b when an old Stage B checkpoint or train_state "
                         "sidecar already exists. This intentionally discards the current Stage B attempt.")
    a = ap.parse_args()

    if a.smoke:
        run_smoke()
        return

    train_two_axis(a.disc_corpus, a.kill_corpus, a.ckpt_a, a.ckpt_b,
                   disc_jsonl=a.disc_jsonl, kill_jsonl=a.kill_jsonl,
                   tokenizer_path=a.tokenizer, alpha_diff=a.alpha_diff, epochs=a.epochs,
                   batch_size=a.batch_size, seq_len=a.seq_len, d_model=a.d_model,
                   num_heads=a.num_heads, n_layers=a.n_layers, lr=a.lr,
                   vocab_size=a.vocab_size, seed=a.seed,
                   require_verification=not a.allow_unverified, prebuilt_jsonl=a.prebuilt_jsonl,
                   stage_a_only=a.stage_a_only, stage_b_only=a.stage_b_only,
                   restart_stage_b=a.restart_stage_b)


if __name__ == "__main__":
    main()
