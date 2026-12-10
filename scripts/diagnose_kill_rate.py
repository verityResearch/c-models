"""diagnose_kill_rate_distribution — sp's disambiguation diagnostic for the Strategy-2 STRONG-form
coarse-first cheap check (gate-fixed-mutant kill-rate). Delivered by sp 2026-06-29 (thread e06ac3d9).

Reads the RAW per-sample kill-rate distribution (independent of bucket edges) → tells you whether a
flat / low-N_eff make_difficulty_groups result is INTRINSIC (true-constant, no fix in mutant space →
gen-side scope change) or RESOLUTION-STARVED (gradient exists but too coarse → expand the mutant set /
add trap perturbations). Complements difficulty_gradient_report (bucket-level gradient at chosen edges);
this reads the signal's intrinsic resolution. Per sp's strong-form flag: the coarse-first cheap check
forks on TRAP behavior — feed it trap's per-sample kill-rates.

Decision tree:
  distinct == 1                       -> TRUE_CONSTANT       -> gen-side (no fix in mutant space)
  distinct <= 5                       -> RESOLUTION_STARVED  -> expand mutant set / trap perturbations
  distinct > 5 AND top_frac >= 80%    -> HEAVILY_CONCENTRATED -> check robust [p2,p98] grouping first
  distinct > 5 AND top_frac < 80%     -> SIGNAL_BEARING      -> run formal P3 (robust); build emit on PASS
"""
import collections
import math
from typing import List, Dict, Any


def diagnose_kill_rate_distribution(scalars: List[float], *, coarse_max_levels: int = 5) -> Dict[str, Any]:
    """Disambiguate a flat / low-N_eff make_difficulty_groups result on a mutation-kill-rate signal.

    Reads the RAW scalar distribution (not bucketed): true-constant (no intrinsic gradient → gen-side)
    vs resolution-starved (gradient at too few levels → expand mutants). Returns
    {verdict, distinct_levels, entropy_bits, top_levels, recommendation}.
    """
    if not scalars:
        return {"verdict": "EMPTY", "recommendation": "no scalars to read"}
    hist = collections.Counter(round(v, 6) for v in scalars)
    distinct = len(hist)
    n = len(scalars)
    probs = [c / n for c in hist.values()]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)   # Shannon bits
    top = sorted(hist.items(), key=lambda kv: -kv[1])[:5]
    top_frac = top[0][1] / n if top else 0

    if distinct == 1:
        verdict = "TRUE_CONSTANT"
        rec = ("gen-side scope change: every sample has identical kill-rate, so the mutant set cannot "
               "discriminate ANY sample from any other on this corpus. Adding more mutants won't help. "
               "Either the testbenches are all uniformly thorough (caught everything) or all uniformly "
               "weak (caught nothing). Read top_levels[0][0] to see which.")
    elif distinct <= coarse_max_levels:
        verdict = "RESOLUTION_STARVED"
        rec = (f"gradient EXISTS at {distinct} distinct levels but is too coarse for make_difficulty_groups' "
               f"4-bin partition. EXPAND the mutant set: add more trap perturbations, more MUTATOR variants, "
               f"or gate-side new operators. Re-run; expect more distinct levels.")
    elif top_frac >= 0.80:
        verdict = "HEAVILY_CONCENTRATED"
        rec = (f"{distinct} distinct levels but {top_frac*100:.0f}% pile at value {top[0][0]:.3f}. The tail "
               f"likely passes/fails the bucket count floor depending on cohort sizes. The robust [p2,p98] "
               f"grouping rescues some of these (disc_strength precedent: 83% in 0.0-0.1 -> robust N_eff 2.40). "
               f"Run difficulty_gradient_report at robust grouping before deciding gen-side vs mutant-expand.")
    else:
        verdict = "SIGNAL_BEARING"
        rec = (f"{distinct} distinct levels with entropy {entropy:.2f} bits — signal exists. Run "
               f"difficulty_gradient_report at the real make_difficulty_groups grouping (robust=True) to "
               f"confirm bucket-level N_eff_buckets >= 2. Build the emit on PASS.")

    return {
        "verdict": verdict,
        "n": n,
        "distinct_levels": distinct,
        "entropy_bits": round(entropy, 4),
        "top_levels": [(round(v, 4), c, round(c / n * 100, 2)) for v, c in top],
        "recommendation": rec,
    }
