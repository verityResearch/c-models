"""difficulty_gradient_gate — fail-closed pre-flight that REFUSES a difficulty-DRO run on a
degenerate (no-gradient) corpus.

Authored by sp (save-a-bud) via the difficulty-hardening design thread (sp + agent + c-models,
2026-06-29/30); landed verbatim into the consumer lane by c-models, which owns the enforcement
point (check_gradient_gate / run_ab). Track: docs/roadmap/tracks/iter_3_c_corpus_diversity_20260629.

Origin: agent measured verifier-bounded `discrimination_conclusiveness` CONSTANT 1.0 (60/60) on the
current corpus → Strategy-A difficulty scalar has zero gradient → a difficulty-DRO A/B yields a null
BY CONSTRUCTION (every sample in one bucket; worst-group DRO has nothing to sort). This gate makes
that failure mode un-runnable: it computes the effective number of POPULATED difficulty buckets and
fails closed (refuses the run) when there is no gradient to grade — the same fail-closed doctrine as
the allow_poc / PHASE4_DIFFICULTY_HARDENED gates.

The metric is the inverse-Simpson participation ratio over the trainer's OWN difficulty buckets —
the single-signal collapse of sp's cross-signal covariance participation ratio N_eff = (Σλ)²/Σλ².
It answers: "how many of the curriculum's difficulty buckets are actually populated enough for
worst-group DRO to sort on?"

PURE + sample-fixed: a function of the stamped difficulty scalars + the trainer's bucket edges.
No model state. Pass the SAME bucket_edges the DRO sampler/scheduler uses, or the gate measures
resolution at the wrong granularity. Input is exactly agent's stamp output (difficulty.scalar),
so no new coordination — and the guard is a STANDING invariant, independent of whether the
corpus-diversification track is opened.
"""
from __future__ import annotations

import math
from typing import Sequence


def difficulty_gradient_report(
    difficulty_scalars: Sequence[float],
    bucket_edges: Sequence[float],
    *,
    n_eff_floor: float = 2.0,
    min_populated_buckets: int = 2,
    min_bucket_fraction: float = 0.10,
    min_bucket_count: int = 32,
    robust: bool = True,
) -> dict:
    """Effective difficulty-bucket count + a fail-closed PASS verdict.

    Args:
        difficulty_scalars: stamped `difficulty.scalar` values over the corpus (one per
            sample). Non-finite values are a fatal data error (fail closed).
        bucket_edges: ascending interior boundaries in (0,1), e.g. [0.33, 0.66] for 3 buckets
            [0,0.33) / [0.33,0.66) / [0.66,1.0]. Use the SAME edges the DRO curriculum
            stratifies on.
        n_eff_floor: min effective-bucket-count (inverse Simpson) to PASS. Default 2.0 =
            "at least two effective difficulty buckets to sort on".
        min_populated_buckets: how many buckets must independently clear the population floor.
        min_bucket_fraction / min_bucket_count: a bucket is "populated" when its size >=
            max(min_bucket_fraction * N, min_bucket_count). Set min_bucket_count from the
            train (batch_size * grad_accum) so each populated bucket survives a step; the
            absolute floor stops a tiny-but-nonzero bucket faking gradient.
        robust: forwarded to make_difficulty_groups. True (default) = the [p2,p98]-clipped
            grouping the DRO trains on; False = raw min-max, kept only so p3_acceptance_check
            can preview how much of a PASS the robust clip is buying (agent bundle, iter-3 P3).

    Returns dict:
        n_eff (float, inverse-Simpson), populations (bucket idx -> count), n_samples (int),
        populated_buckets (int, clearing the floor), passed (bool), reasons (list[str]).

    Fail-closed: empty corpus, non-finite scalars, n_eff < floor, or < min_populated_buckets
    all return passed=False. The harness should RAISE on passed=False (refuse the run), the
    same doctrine as allow_poc — never warn-and-continue.
    """
    values = list(difficulty_scalars)
    n = len(values)
    if n == 0:
        return {"n_eff": 0.0, "populations": {}, "n_samples": 0,
                "populated_buckets": 0, "passed": False,
                "reasons": ["empty corpus — no difficulty scalars to grade"]}
    if any((not isinstance(v, (int, float)) or isinstance(v, bool)
            or not math.isfinite(v) or not (0.0 <= float(v) <= 1.0)) for v in values):   # codex MED 4: domain
        return {"n_eff": 0.0, "populations": {}, "n_samples": n,
                "populated_buckets": 0, "passed": False,
                "reasons": ["non-finite or out-of-[0,1] difficulty scalar(s) — fatal data error"]}

    # codex MED 4: validate bucket_edges (finite, strictly ascending, each interior edge in (0,1)) — else a
    # malformed/unsorted edge list silently mis-buckets and the gate can certify a spurious resolution.
    edges = list(bucket_edges)
    if (any((not isinstance(e, (int, float)) or isinstance(e, bool) or not math.isfinite(e)
             or not (0.0 < float(e) < 1.0)) for e in edges)
            or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1))):
        return {"n_eff": 0.0, "populations": {}, "n_samples": n,
                "populated_buckets": 0, "passed": False,
                "reasons": ["bucket_edges must be finite, strictly ascending, each in (0,1)"]}

    # Bucket via make_difficulty_groups -- the SAME clip-and-floor the DRO sorts on (M4: single-source the
    # bucketer). Half-open `if v < e` edges DRIFT from make_difficulty_groups at boundary scalars (the 557f3c2
    # "two-green-lights split": bucket-2 = 0 vs 94, N_eff 2.84 vs 3.04). edges supply num_groups only;
    # make_difficulty_groups re-derives the robust [p2,p98] bin boundaries the curriculum actually uses.
    import torch
    from main import make_difficulty_groups
    n_buckets = len(edges) + 1
    groups = make_difficulty_groups(torch.tensor(values, dtype=torch.float), num_groups=n_buckets,
                                    robust=robust)
    pops = {b: 0 for b in range(n_buckets)}
    for g in groups.tolist():
        pops[int(g)] += 1

    # Inverse-Simpson participation ratio over bucket populations (empty buckets add 0).
    sum_p2 = sum((c / n) ** 2 for c in pops.values())
    n_eff = (1.0 / sum_p2) if sum_p2 > 0 else 0.0

    pop_floor = max(min_bucket_fraction * n, float(min_bucket_count))
    populated = sum(1 for c in pops.values() if c >= pop_floor)

    reasons: list[str] = []
    if n_eff < n_eff_floor:
        reasons.append(
            f"n_eff={n_eff:.3f} < floor {n_eff_floor} — difficulty signal is effectively "
            f"constant ({n_buckets} buckets, populations {dict(pops)}); DRO has no gradient "
            f"to sort. Corpus needs difficulty diversification, not a gate flip.")
    if populated < min_populated_buckets:
        reasons.append(
            f"only {populated} bucket(s) clear the population floor "
            f"max({min_bucket_fraction:.0%}*{n}, {min_bucket_count}) = {pop_floor:.0f}; "
            f"need >= {min_populated_buckets}.")

    return {"n_eff": n_eff, "populations": dict(pops), "n_samples": n,
            "populated_buckets": populated, "passed": not reasons, "reasons": reasons}


# Self-check pins (the three cases sp proposed; run as `python difficulty_gradient_gate.py`).
if __name__ == "__main__":
    EDGES = [0.33, 0.66]  # 3 buckets
    # 1. CONSTANT (this corpus): all difficulty == 1.0 → n_eff 1.0 → REFUSE.
    r = difficulty_gradient_report([1.0] * 6000, EDGES, min_bucket_count=32)
    assert abs(r["n_eff"] - 1.0) < 1e-9 and not r["passed"], r
    # 2. UNIFORM 3-bucket → n_eff 3.0 → PASS.
    r = difficulty_gradient_report([0.1, 0.5, 0.9] * 2000, EDGES, min_bucket_count=32)
    assert abs(r["n_eff"] - 3.0) < 1e-9 and r["passed"], r
    # 3. SKEWED {0.8, 0.1, 0.1} → n_eff ~1.52 → REFUSE (orthogonal-but-flat shape).
    skewed = [0.9] * 800 + [0.1] * 100 + [0.5] * 100
    r = difficulty_gradient_report(skewed, EDGES, min_bucket_count=32)
    assert 1.50 < r["n_eff"] < 1.54 and not r["passed"], r
    print("difficulty_gradient_gate: 3/3 pins green")
