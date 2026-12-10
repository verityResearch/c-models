"""Phase 4 PR 2 (lead lane) — two-arm A/B harness for difficulty-graded DRO.

Answers the axis-C question: does difficulty-graded DRO (alpha_diff > 0) lift the model on HARD samples
WITHOUT regressing EASY samples, vs an identical baseline (alpha_diff = 0)? Same data / seed / config —
only the loss weighting differs (the controlled variable).

Consumes agent's PR 1 (`phase4_strat.stratified_sample` + `per_bucket_summary`) for the per-bucket eval.
Design + the PR1<->PR2 contract: docs/roadmap/tracks/iter_3_c_curriculum_20260628/phase4_pr2_pr3_lead_design.md.

RUN-GATE (load-bearing, lead T08:45Z sequencing call): the build is substrate-independent, but the RUN is
gated on compute_difficulty hardening (agent MED #1). Running on POC string-heuristic difficulty signals
measures NOISE — a null result is unfalsifiable ("DRO doesn't help" vs "the signal is noise" are
indistinguishable). So the A/B fail-closes unless the producer marks difficulty hardened.

`run_ab` injects train_fn + eval_fn (the codebase's reward-injection pattern, cf. run_grpo's VerificationReward)
so the harness logic is unit-testable without real GPU training; the CLI wires the real trainer + evaluator.
"""
import argparse
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional

_MAX_TORCH_SEED = 2**64 - 1  # torch.manual_seed accepts integers in [0, 2**64-1]; reject oversized at the boundary
PHASE4_DEFAULT_MAX_NEW_TOKENS = 1024


def _jsonl_difficulty_scalars(jsonl_path: str) -> List[float]:
    scalars: List[float] = []
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get("difficulty") if isinstance(row, dict) else None
            if isinstance(value, dict):
                value = value.get("scalar")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                value = 0.0
            scalars.append(min(1.0, max(0.0, float(value))))
    return scalars


def _robust_bucket_edges(difficulty_scalars: List[float], num_buckets: int) -> List[float]:
    if num_buckets < 2:
        raise ValueError("num_buckets must be >= 2")
    import torch
    dsc = torch.tensor(difficulty_scalars, dtype=torch.float)
    if dsc.numel() == 0:
        return [i / num_buckets for i in range(1, num_buckets)]
    lo = float(torch.quantile(dsc, 0.02))
    hi = float(torch.quantile(dsc, 0.98))
    if hi <= lo:
        lo, hi = 0.0, 1.0
    return [lo + (hi - lo) * (i / num_buckets) for i in range(1, num_buckets)]


def ab_delta_report(baseline_per_bucket: List[Dict[str, Any]],
                    treatment_per_bucket: List[Dict[str, Any]],
                    easy_regression_tol: float = 0.01,
                    hard_gain_threshold: Optional[float] = None) -> Dict[str, Any]:
    """Compare two `per_bucket_summary` outputs (baseline alpha_diff=0 vs treatment alpha_diff>0).

    Returns per-bucket accuracy deltas + the DO-NO-HARM verdict (treatment must not regress the EASIEST
    non-empty bucket beyond `easy_regression_tol`) + an overall verdict. Pure function — no training/eval.

    ASYMMETRIC thresholds (sp 22nd MED #2): the easy-regression TOLERANCE (how much easy-bucket drop do-no-harm
    accepts) and the hard-GAIN threshold (how much hard-bucket lift counts as "helps") are DISTINCT concerns,
    so they are SEPARATE params -- an operator may tolerate ~0 easy regression while requiring a larger hard
    gain to call a win. `hard_gain_threshold` defaults to `easy_regression_tol` (back-compat / symmetric).

    verdict:
      "treatment_harms" — regressed the easy bucket beyond easy_regression_tol (reject regardless of hard gains)
      "treatment_helps" — lifted the hard bucket beyond hard_gain_threshold WITHOUT harming easy
      "null"            — no material hard-bucket change (and easy not harmed)
    """
    if hard_gain_threshold is None:
        hard_gain_threshold = easy_regression_tol
    for _n, _v in (("easy_regression_tol", easy_regression_tol), ("hard_gain_threshold", hard_gain_threshold)):
        # codex MED-HIGH (+ residual): accuracy deltas are bounded to [-1, 1], so a threshold must be in [0, 1].
        # inf / >1 easy_regression_tol -> easy_delta >= -tol always True -> masks ALL easy harm; negative or >1
        # hard_gain_threshold -> false "treatment_helps" / never-helps. Range-check, not just finite+non-neg.
        if (isinstance(_v, bool) or not isinstance(_v, (int, float)) or not math.isfinite(_v)
                or not (0.0 <= _v <= 1.0)):
            raise ValueError(f"{_n} must be finite in [0,1] (accuracy deltas are bounded to [-1,1]), got {_v!r}")
    for _arm, _buckets in (("baseline", baseline_per_bucket), ("treatment", treatment_per_bucket)):
        for _b in _buckets:
            _acc = _b.get("accuracy")
            # codex MED: per_bucket_summary can emit an IMPOSSIBLE accuracy (success>auditable -> >1, negative
            # success -> <0, zero-auditable mishandled -> NaN) from synthesized / injected eval_fn outputs. The
            # do-no-harm VERDICT must NOT be computed on an out-of-[0,1] accuracy -- fail closed here. (Root fix
            # is the count invariants in the producer per_bucket_summary -- agent's stratifier lane.)
            if (isinstance(_acc, bool) or not isinstance(_acc, (int, float)) or not math.isfinite(_acc)
                    or not (0.0 <= _acc <= 1.0)):
                raise ValueError(f"ab_delta_report: {_arm} bucket {_b.get('bucket_id')!r} has accuracy {_acc!r} "
                                 f"outside [0,1] -- per_bucket_summary count invariants violated upstream.")
    by_base = {b["bucket_id"]: b for b in baseline_per_bucket}
    by_treat = {b["bucket_id"]: b for b in treatment_per_bucket}
    # codex HIGH: a DUPLICATE bucket_id silently collapses in the dict (the verdict is then computed on a deduped
    # subset); MISMATCHED bucket sets mean the arms evaluated different buckets (missing ones default via .get
    # and still yield a normal-looking verdict). Reject both -- the A/B must compare the same, unique buckets.
    if len(by_base) != len(baseline_per_bucket) or len(by_treat) != len(treatment_per_bucket):
        raise ValueError("ab_delta_report: duplicate bucket_id in a per-bucket summary (malformed input)")
    if set(by_base) != set(by_treat):
        raise ValueError(f"ab_delta_report: baseline buckets {sorted(by_base)} != treatment buckets "
                         f"{sorted(by_treat)} -- both arms must evaluate the same buckets")
    ids = sorted(set(by_base) | set(by_treat))
    delta_per_bucket = []
    for bid in ids:
        ba, tr = by_base.get(bid, {}), by_treat.get(bid, {})
        delta_per_bucket.append({
            "bucket_id": bid,
            "delta_accuracy": tr.get("accuracy", 0.0) - ba.get("accuracy", 0.0),
            "baseline_accuracy": ba.get("accuracy"), "treatment_accuracy": tr.get("accuracy"),
            "baseline_count": ba.get("count"), "treatment_count": tr.get("count"),
            "baseline_truncated_count": ba.get("truncated_count"),
            "treatment_truncated_count": tr.get("truncated_count"),
            "baseline_truncated_failures": ba.get("truncated_failures"),
            "treatment_truncated_failures": tr.get("truncated_failures"),
        })
    def _auditable(b):
        # codex MED @18e7751: a bucket carries real accuracy SIGNAL only if it has AUDITABLE samples (the
        # per_bucket_summary accuracy contract is success_count / auditable). count>0 but auditable==0 (all
        # testbench-less) -> accuracy 0.0 by guard, NO pass/fail signal. Fall back to count for summaries that
        # predate the auditable key (back-compat).
        return b.get("auditable", b.get("count", 0)) or 0

    # easiest/hardest anchor on buckets with AUDITABLE signal ONLY -- else a zero-auditable easy/hard bucket
    # (accuracy 0.0 by guard) masks a real regression/lift in the next auditable bucket (codex MED). An empty
    # bucket likewise carries no signal.
    nonempty = [d for d in delta_per_bucket
                if _auditable(by_base.get(d["bucket_id"], {})) or _auditable(by_treat.get(d["bucket_id"], {}))]
    if not nonempty:
        # codex HIGH: every bucket is empty (e.g. n_per_bucket=0 erased the eval set, or an empty holdout) so
        # the do-no-harm verdict would default to a normal-looking "null" on ZERO evaluable samples. A verdict
        # is undefined without data -- fail closed instead of emitting a meaningless one (catches the zero-sample
        # A/B regardless of cause; the n_per_bucket>0 root check is agent's stratified_sample lane).
        raise ValueError("ab_delta_report: zero evaluable samples (every bucket empty across both arms) -- the "
                         "A/B verdict is undefined; check n_per_bucket (>0?) and the holdout.")
    easy_delta = nonempty[0]["delta_accuracy"]
    hard_delta = nonempty[-1]["delta_accuracy"]
    do_no_harm = easy_delta >= -easy_regression_tol
    if not do_no_harm:
        verdict = "treatment_harms"
    elif hard_delta > hard_gain_threshold:
        verdict = "treatment_helps"
    else:
        verdict = "null"
    return {"delta_per_bucket": delta_per_bucket, "easy_bucket_delta": easy_delta,
            "hard_bucket_delta": hard_delta, "do_no_harm_pass": do_no_harm, "verdict": verdict,
            # sp's falsifiability reframe (difficulty-hardening design thread): the verdict -- especially "null"
            # -- is only interpretable at a stated RESOLUTION. resolution = the distinct AUDITABLE difficulty
            # buckets the verdict was computed over; a "null" at low resolution may be "ran below DRO's actionable
            # floor", NOT "DRO doesn't help". No a-priori floor is pinned here (that's sp's variance/effective-N
            # measurement); the count is always surfaced so a null is never read as a clean negative without it.
            "resolution": len(nonempty),
            "easy_regression_tol": easy_regression_tol, "hard_gain_threshold": hard_gain_threshold}


def check_run_gate(allow_poc: bool = False) -> None:
    """Fail-closed unless difficulty is hardened (PHASE4_DIFFICULTY_HARDENED=1) or --allow-poc-signals.

    The A/B is only INTERPRETABLE on hardened signals; on POC signals it measures noise. Mirrors the
    alpha_diff fail-close doctrine (ef5af29). `--allow-poc-signals` is for harness-dev smoke runs that assert
    PLUMBING, not results.

    Per sp 22nd-pass T03:47Z carry-over (codex 03:31Z secondary): truthy parsing via
    main._env_truthy so PHASE4_DIFFICULTY_HARDENED=0 (or =false) CLOSES the gate
    rather than OPENING it via raw-string truthiness — `bool(os.environ.get(...))`
    evaluated the non-empty string '0' as True.
    """
    # Inline import to avoid circular at module-load time. main._env_truthy is the
    # canonical truthy-string parser; reuse keeps the two gates (training-side
    # _alpha_diff_curriculum_unlocked + harness-side here) parsing identically.
    # Diverging parsing rules would reintroduce a gate-coherence MED at the parsing
    # layer (same shape as the fragmentation lead closed at c0b86af, one layer down).
    from main import _env_truthy
    if not isinstance(allow_poc, bool):
        # codex MED: allow_poc gates the noise-measuring POC path -- a non-bool truthy value (a library caller,
        # not the store_true CLI) must NOT silently bypass the gate. Enforce the bool contract (strict-bool
        # lesson, same as the GRPO disc flag).
        raise TypeError(f"check_run_gate: allow_poc must be a bool, got {type(allow_poc).__name__}")
    if allow_poc or _env_truthy("PHASE4_DIFFICULTY_HARDENED"):
        return
    raise RuntimeError(
        "Phase 4 A/B is GATED: running on POC difficulty signals measures noise (a null result would be "
        "unfalsifiable -- 'DRO doesn't help' vs 'the signal is noise' are indistinguishable). Set "
        "PHASE4_DIFFICULTY_HARDENED=1 once compute_difficulty is hardened (agent MED #1), or pass "
        "--allow-poc-signals for a plumbing-only smoke run.")


def _preflight_trainer_alpha_diff_unlock(
        alpha_diff: float,
        *,
        allow_poc: bool = False) -> None:
    from main import _alpha_diff_curriculum_unlocked, _validate_alpha_diff

    _validate_alpha_diff(alpha_diff)
    if alpha_diff <= 0.0:
        return
    if _alpha_diff_curriculum_unlocked():
        return
    poc_note = (
        " --allow-poc-signals only bypasses the A/B harness POC-signal gate; "
        "it does not unlock train_scaled alpha_diff>0."
        if allow_poc else ""
    )
    raise RuntimeError(
        "PHASE4 A/B treatment alpha_diff>0 is locked by the real trainer. "
        "Set ALPHA_DIFF_EXPERIMENTAL=1 for measurement/smoke runs, or "
        "PHASE4_DIFFICULTY_HARDENED=1 once difficulty signals are hardened."
        f"{poc_note}"
    )


def check_difficulty_coverage(missing_count: int, total: int, max_missing_fraction: float = 0.5) -> float:
    """sp 22nd MED #3: wire the missing-difficulty SIGNAL (agent's stratified_sample.missing_difficulty_count)
    to a user-visible gate. Unstamped holdout samples all fall into bucket 0, so a holdout with MANY of them
    yields a valid-LOOKING but UNINTERPRETABLE A/B (the stratification is meaningless + the easy bucket is
    polluted). Returns the missing fraction; WARNS when any are missing; RAISES when the missing fraction
    exceeds `max_missing_fraction`. Same don't-measure-on-a-bad-signal doctrine as check_run_gate.
    """
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        # codex residual: total=True (bool) or a float total -> impossible fractions / "1/True" warning text.
        raise ValueError(f"check_difficulty_coverage: total must be a positive int, got {total!r}")
    if isinstance(missing_count, bool) or not isinstance(missing_count, int) or not (0 <= missing_count <= total):
        # codex LOW-MED: missing_count must be an int in [0, total]; a malformed count -> impossible fraction.
        raise ValueError(f"missing_count must be an int in [0, {total}], got {missing_count!r}")
    if (isinstance(max_missing_fraction, bool) or not isinstance(max_missing_fraction, (int, float))
            or not math.isfinite(max_missing_fraction) or not (0.0 <= max_missing_fraction <= 1.0)):
        # codex MED-HIGH: NaN -> `fraction > nan` is False -> the gate NEVER fires; inf or >1 -> a fraction in
        # [0,1] can't exceed it -> gate disabled -> a fully-unstamped holdout silently passes.
        raise ValueError(f"max_missing_fraction must be finite in [0,1], got {max_missing_fraction!r}")
    fraction = missing_count / total
    if fraction > max_missing_fraction:
        raise RuntimeError(
            f"Phase 4 A/B holdout coverage too low: {missing_count}/{total} ({fraction:.0%}) samples lack a "
            f"difficulty stamp (> {max_missing_fraction:.0%} threshold). They all fall into bucket 0, so the "
            f"stratified A/B is uninterpretable. Stamp the holdout (run compute_difficulty) before measuring.")
    if missing_count:
        import warnings
        warnings.warn(f"Phase 4 A/B: {missing_count}/{total} ({fraction:.0%}) holdout samples lack a difficulty "
                      f"stamp -> bucket 0 (below the {max_missing_fraction:.0%} fail threshold, but the easy "
                      f"bucket's count is inflated by unstamped samples).")
    return fraction


def check_gradient_gate(difficulty_scalars, bucket_edges, *, n_eff_floor: float = 2.0,
                        min_populated_buckets: int = 2, min_bucket_fraction: float = 0.10,
                        min_bucket_count: int = 32) -> Dict[str, Any]:
    """Fail-closed difficulty-GRADIENT pre-flight (sp's difficulty_gradient_gate, enforced).

    REFUSES (raises RuntimeError) a difficulty-DRO run on a DEGENERATE corpus -- one with no gradient for
    worst-group DRO to sort (the 60/60 constant-1.0 finding). Same fail-closed doctrine as check_run_gate /
    allow_poc: never warn-and-continue. On PASS returns sp's report dict (n_eff, populations, ...) for logging.
    This is agent's 70-second constant-1.0 probe made a PERMANENT run invariant -- track
    iter_3_c_corpus_diversity_20260629 P4. Pass the SAME bucket_edges the DRO curriculum stratifies on, and
    min_bucket_count = batch_size * grad_accum so every populated bucket survives a train step."""
    from difficulty_gradient_gate import difficulty_gradient_report
    rep = difficulty_gradient_report(difficulty_scalars, bucket_edges, n_eff_floor=n_eff_floor,
                                     min_populated_buckets=min_populated_buckets,
                                     min_bucket_fraction=min_bucket_fraction,
                                     min_bucket_count=min_bucket_count)
    if not rep["passed"]:
        raise RuntimeError("difficulty-gradient gate REFUSED the run (corpus has no difficulty gradient to "
                           "grade): " + " ".join(rep["reasons"]))
    return rep


def run_ab(train_fn: Callable[[float, int], Any], eval_fn: Callable[[Any], List[Dict[str, Any]]],
           alpha_diff: float, *, allow_poc: bool = False, easy_regression_tol: float = 0.01,
           hard_gain_threshold: Optional[float] = None, seed: int = 0,
           difficulty_scalars=None, bucket_edges=None, min_bucket_count: int = 32) -> Dict[str, Any]:
    """Two-arm A/B: train BASELINE (alpha_diff=0) + TREATMENT (alpha_diff>0) with `train_fn`, eval both with
    `eval_fn` -> per_bucket summaries, compare via `ab_delta_report`.

    `train_fn(alpha_diff, seed) -> model_or_ckpt`; `eval_fn(model_or_ckpt) -> per_bucket list`.
    CONTROL (codex HIGH @54d950a): BOTH arms receive the SAME `seed` so the only varying factor is alpha_diff
    -- the paired arms must share initialization + stochastic schedule, else a reported delta could be init
    noise rather than difficulty-DRO. train_fn is responsible for applying the seed before model creation
    (the CLI wires train_scaled.run(seed=...)). Injectable so the orchestration is unit-testable without
    real training; the RUN-GATE fires first.
    """
    check_run_gate(allow_poc=allow_poc)
    # codex MED-HIGH: both-or-neither -- the gate inputs go together. Passing exactly one is a wiring bug that
    # would SILENTLY skip the gradient gate, so reject it rather than train ungated.
    if (difficulty_scalars is None) != (bucket_edges is None):
        raise ValueError("run_ab: difficulty_scalars and bucket_edges must be supplied together (both or neither)")
    if difficulty_scalars is not None and bucket_edges is not None:
        # sp's difficulty-gradient gate (track iter_3_c_corpus_diversity_20260629 P4): refuse a degenerate-corpus
        # run BEFORE spending compute -- the permanent generalization of agent's 70s constant-1.0 probe. Skipped
        # only when the caller passes NEITHER scalars nor edges (back-compat / plumbing tests); a real difficulty
        # A/B supplies both and the gate fires fail-closed.
        check_gradient_gate(difficulty_scalars, bucket_edges, min_bucket_count=min_bucket_count)
    from main import _validate_alpha_diff
    _validate_alpha_diff(alpha_diff)  # codex MED-2: reject NaN/inf/negative (NaN<=0 / inf<=0 are both False)
    if alpha_diff <= 0.0:
        raise ValueError("run_ab needs a treatment alpha_diff > 0 (the baseline arm uses 0.0 internally).")
    # Per sp T07:20Z 43rd-pass Pass E gap: seed parameter was the sole remaining
    # boundary-validation gap on this function post 7a78723 + 3423dd9 (which
    # validated easy_regression_tol + hard_gain_threshold + missing_count +
    # total + max_missing_fraction + alpha_diff). Pass E paranoia parity:
    #   - seed=True / False would silently become 1 / 0 (bool ⊂ int gotcha)
    #   - seed=1.5 would TypeError downstream OR coerce silently
    #   - seed=-1 violates torch.manual_seed non-negative contract
    # LOW operational risk (torch.manual_seed validates internally) but
    # violates Pass E paranoia parity. Reject bool BEFORE int-check (bool ⊂ int).
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(
            f"run_ab: seed must be a non-negative int, got "
            f"{type(seed).__name__}({seed!r}). Per Pass E boundary-validation "
            f"discipline (sp 43rd-pass) + paired-arm reproducibility invariant: "
            f"seed must be a concrete int (not bool / float / None) so both arms "
            f"receive identical RNG state."
        )
    # codex LOW-MED: the full torch.manual_seed domain is [0, 2**64-1], not just "non-negative" -- an oversized
    # seed otherwise fails downstream with a raw torch "Overflow when unpacking long long" instead of here.
    if not 0 <= seed <= _MAX_TORCH_SEED:
        raise ValueError(
            f"run_ab: seed must be in [0, 2**64-1], got {seed}. "
            f"torch.manual_seed accepts integers in [0, 2**64-1]; enforce the full contract at this boundary."
        )
    baseline = eval_fn(train_fn(0.0, seed))            # SAME seed as treatment -> shared init + schedule
    treatment = eval_fn(train_fn(alpha_diff, seed))
    report = ab_delta_report(baseline, treatment, easy_regression_tol=easy_regression_tol,
                             hard_gain_threshold=hard_gain_threshold)
    report["baseline"] = baseline                      # codex MED: preserve absolute per-bucket metrics,
    report["treatment"] = treatment                    # not only the deltas (matches the design schema + PR 4)
    # Per sp T04:20Z 25th-pass Pass C MED #1: hard_gain_threshold was already
    # surfaced at the top-level (via ab_delta_report) but missing from the
    # `config` subkey — schema inconsistency. Operator reading config to
    # reproduce a run got easy_regression_tol but not the (possibly-overridden)
    # hard_gain_threshold. Reflect the actual call-time value (None falls back
    # to easy_regression_tol per ab_delta_report's contract; capture the
    # resolved value, not the raw arg, so the config is self-contained).
    resolved_hard_gain = (hard_gain_threshold if hard_gain_threshold is not None
                          else easy_regression_tol)
    report["config"] = {"alpha_diff": alpha_diff, "seed": seed,
                        "easy_regression_tol": easy_regression_tol,
                        "hard_gain_threshold": resolved_hard_gain}
    return report


def _empty_bucket_audit_result() -> Dict[str, Any]:
    return {
        "total": 0,
        "auditable": 0,
        "success_count": 0,
        "details": [],
        "truncated_count": 0,
        "truncated_failures": 0,
    }


def _audit_bucket_with_truncation(
    auditor,
    model_interface,
    samples,
    attach_truncation_diagnostics,
) -> Dict[str, Any]:
    if not samples:
        return _empty_bucket_audit_result()
    flag_start = len(getattr(model_interface, "truncation_flags", []))
    result = auditor.run_audit(samples)
    flags = getattr(model_interface, "truncation_flags", [])[flag_start:]
    return attach_truncation_diagnostics(result, flags)


def _cli_train_eval(args):
    """Wire the REAL trainer + stratified evaluator for a production A/B run. Heavy (two full training runs +
    per-bucket gate audits); the joint PR 4 integration test exercises this path on tiny mock training."""
    # Real-run wiring mirrors evaluate_model.main()'s proven auditor setup (TrainedModelInterface + sandboxed
    # VerificationEngine + ModelAuditor). NOTE: this path needs real training + the Docker verification sandbox
    # + a difficulty-stamped holdout; it is exercised end-to-end by the PR 4 joint integration test (tiny mock
    # training), NOT by unit tests here. The harness CORE (run_ab / ab_delta_report / check_run_gate) is
    # unit-tested in tests/test_phase4_ab_harness.py.
    from train_scaled import run as train_run, _load_c_converter  # noqa: E402
    # evaluate_model imported first: its sys.path setup makes `src` importable for the auditor/verifier below.
    from evaluate_model import (  # noqa: E402
        TrainedModelInterface,
        attach_truncation_diagnostics,
        load_eval_model,
    )
    from src.audit.auditor import ModelAuditor  # noqa: E402
    from src.verification.engine import VerificationEngine  # noqa: E402
    from verified_dataset_io import load_verified_dataset  # noqa: E402
    from phase4_strat import stratified_sample, per_bucket_summary  # noqa: E402

    if not args.prebuilt_jsonl:
        convert_to_jsonl = _load_c_converter()
        convert_to_jsonl(args.dataset, args.jsonl, require_verification=True)
        args.prebuilt_jsonl = True
    difficulty_scalars = _jsonl_difficulty_scalars(args.jsonl)
    bucket_edges = _robust_bucket_edges(difficulty_scalars, args.num_buckets)
    _preflight_trainer_alpha_diff_unlock(
        args.alpha_diff,
        allow_poc=args.allow_poc_signals,
    )

    def train_fn(alpha_diff, seed):
        out = f"{args.out_prefix}_{'treat' if alpha_diff > 0 else 'base'}.pt"
        # NOTE (codex T05:40Z): the A/B DELIBERATELY does NOT pass hard_bucket_metric_fn (PR 3's early-stop).
        # Paired arms must train the SAME #epochs for the control to hold -- per-arm hard-bucket early-stop
        # would stop the arms at DIFFERENT epochs, confounding the very comparison the A/B exists for. The
        # early-stop is for STANDALONE curriculum training (a caller injects the metric_fn), NOT the paired A/B.
        train_run(args.dataset, args.jsonl, args.tokenizer, out, epochs=args.epochs,
                  batch_size=args.batch_size, seq_len=args.seq_len, prebuilt_jsonl=args.prebuilt_jsonl,
                  alpha_diff=alpha_diff, seed=seed,
                  # Same seed + row order: only alpha_diff varies.
                  pre_shuffle_rows=True,
                  deterministic_algorithms=True)
        return out

    def eval_fn(checkpoint):
        trainer, tok = load_eval_model(checkpoint, args.tokenizer, seq_len=args.seq_len)
        model_interface = TrainedModelInterface(
            trainer.model,
            tok,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            reasoning_format=getattr(trainer, "reasoning_format", None),
        )
        auditor = ModelAuditor(
            model_interface,
            VerificationEngine(container_mode=True),
        )  # sandbox untrusted generated C
        buckets = stratified_sample(load_verified_dataset(args.holdout), n_per_bucket=args.n_per_bucket,
                                    num_buckets=args.num_buckets, seed=args.stratify_seed)
        bucketed = {
            b: _audit_bucket_with_truncation(
                auditor,
                model_interface,
                s,
                attach_truncation_diagnostics,
            )
            for b, s in buckets.items()
        }
        return per_bucket_summary(bucketed, num_buckets=args.num_buckets)

    # WIRE the coverage gate (codex/c-strict: the helper was DORMANT -- defined+tested but never CALLED in the
    # run path). Check the holdout's difficulty coverage ONCE before the A/B: a mostly-unstamped holdout makes
    # the stratified A/B uninterpretable. Done here (not per-arm in eval_fn) so it fires exactly once.
    _holdout = load_verified_dataset(args.holdout)
    _buckets = stratified_sample(_holdout, n_per_bucket=args.n_per_bucket, num_buckets=args.num_buckets,
                                 seed=args.stratify_seed)
    check_difficulty_coverage(_buckets.missing_difficulty_count, len(_holdout),
                              max_missing_fraction=args.max_missing_fraction)
    return run_ab(train_fn, eval_fn, args.alpha_diff, allow_poc=args.allow_poc_signals,
                  easy_regression_tol=args.easy_regression_tol, hard_gain_threshold=args.hard_gain_threshold,
                  seed=args.seed,  # TRAINING seed, NOT stratify
                  difficulty_scalars=difficulty_scalars, bucket_edges=bucket_edges,
                  min_bucket_count=args.batch_size)


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Phase 4 two-arm A/B harness (difficulty-graded DRO).")
    ap.add_argument("--dataset", default="strict_c_pipeline/data/verified/dataset.json")
    ap.add_argument("--jsonl", default="strict_c_pipeline/data/verified/dataset.jsonl")
    ap.add_argument("--holdout", required=True, help="Held-out eval set (difficulty-stamped) for stratification.")
    ap.add_argument(
        "--tokenizer",
        default="gem_pipeline/artifacts/tokenizer.think-v1.json")
    ap.add_argument("--out-prefix", default="gem_pipeline/checkpoints/phase4_ab")
    ap.add_argument("--alpha-diff", type=float, required=True, help="Treatment alpha_diff (>0).")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1152)
    ap.add_argument("--max-new-tokens", type=int, default=PHASE4_DEFAULT_MAX_NEW_TOKENS,
                    help="Generation budget shared by <thought> reasoning and code during per-bucket eval.")
    ap.add_argument("--prebuilt-jsonl", action="store_true")
    ap.add_argument("--num-buckets", type=int, default=4)
    ap.add_argument("--n-per-bucket", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0,
                    help="TRAINING paired-arm control seed (codex HIGH @54d950a): shared by BOTH arms so the "
                         "ONLY varying factor is alpha_diff. Controls model init + batch shuffle. Vary this to "
                         "probe training-trajectory sensitivity -- NOT the holdout subsample.")
    ap.add_argument("--stratify-seed", type=int, default=0,
                    help="EVAL-only seed: holdout per-bucket subsampling (--n-per-bucket). Kept SEPARATE from "
                         "--seed (sp 22nd / codex: the two were conflated -- changing the holdout subsample must "
                         "NOT perturb the training trajectory during seed-sensitive A/B work).")
    ap.add_argument("--easy-regression-tol", type=float, default=0.01)
    ap.add_argument("--hard-gain-threshold", type=float, default=None,
                    help="Min hard-bucket gain to call 'treatment_helps' (sp 22nd MED #2: SEPARATE from "
                         "--easy-regression-tol). Defaults to --easy-regression-tol (symmetric).")
    ap.add_argument("--max-missing-fraction", type=float, default=0.5,
                    help="FAIL the A/B if more than this fraction of the holdout lacks a difficulty stamp "
                         "(unstamped -> bucket 0 -> uninterpretable stratification). The coverage gate.")
    ap.add_argument("--allow-poc-signals", action="store_true",
                    help="Bypass the run-gate for a PLUMBING-only smoke run (results are NOT interpretable on "
                         "POC difficulty signals). The real trainer still requires ALPHA_DIFF_EXPERIMENTAL=1 "
                         "for alpha_diff>0 smoke/measurement runs, or PHASE4_DIFFICULTY_HARDENED=1 for "
                         "production.")
    ap.add_argument("--report", default=None, help="Write the JSON A/B report here (else stdout).")
    return ap


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    import json
    report = _cli_train_eval(args)
    out = json.dumps(report, indent=2)
    if args.report:
        with open(args.report, "w") as f:
            f.write(out)
    print(out)


if __name__ == "__main__":
    main()
