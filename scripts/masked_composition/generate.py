"""Masked-composition generator for the (C) strong-axis corpus (iter_3, c-models gen-lead).

Builds verified-by-construction strict-C quads whose per-sample mutation kill_rate VARIES, so the
gate-fixed-mutant kill-rate axis carries a real difficulty gradient. The structure is the
SEED-BYPASS LADDER measured + specified in spec.md §9.3 (NOT a pure chain — pure chains saturate
to kill_rate 1.0; see archive/reports-stash/conductor__tracks__iter_3_c_corpus_diversity_20260629__measurements/2026-06-30-masked-mechanism-MEASURED.md):

  - K stages f1..fK (K in {2..5}), each an INDEPENDENTLY-defined externally-visible function.
  - The TESTBENCH writes the composition inline: assert(fK(seed, f(K-1)(seed, ... f1(seed) ...)) == exp)
    so all K names are call-sites in the testbench -> _trap_targets discovers all K (trap_attempts=K),
    and only fK is outermost-asserted -> the inner stages are MASKED.
  - SEED-BYPASS: every stage i>=2 takes `seed` directly in addition to `prev`. Trapping an inner
    stage leaves the seed-path alive, so the final still varies -> the inner trap is detected ONLY
    if the stages above it DISTINGUISH the perturbed carry from the real one.
  - The load-bearing distributional axis (spec §9.3 line 118-125): per stage, whether the stage
    DISTINGUISHES its `prev` (uses its real value -> a perturbation propagates -> inner trap KILLED)
    or IGNORES it (absorbs it -> inner trap SURVIVES). Spanning K x the distinguish/ignore pattern
    spans trap_kills in [1, K] -> kill_rate spans its levels.

Verified-by-construction: the Python oracle here mirrors the emitted C exactly (all values reduced
mod M -> bounded, no overflow, C `%`/`/` match Python on non-negatives), so the testbench's
expecteds are correct by construction and discriminate (>=2 distinct finals enforced).
"""
import argparse
import json

M = 251            # prime modulus; all stage outputs live in [0, M)
ABSORB = 256       # > M-1, so `prev / ABSORB == 0` for any prev in [0, M): an arithmetic "ignore"
SEED_POOL = list(range(1, 200))


def _params(idx, stage):
    """Deterministic (a, b) affine params for (idx, stage). a in [1, M-1] (a != 0 keeps the work real)."""
    h = (idx * 2654435761 + stage * 40503 + 12345) & 0x7FFFFFFF
    a = 1 + (h % (M - 1))
    b = (h // (M - 1)) % M
    return a, b


def _prim(v, a, b):
    """Affine primitive ((v mod M) * a + b) mod M — the per-stage 'real semantic work'. Mirrors C."""
    return (((v % M) * a) + b) % M


# ---- C emit (each stage an independent externally-visible fn) ---------------------------------- #
def _emit_f1(a, b):
    return ("int f1(int seed) {\n"
            "    return (((seed %% %d) * %d) + %d) %% %d;\n}\n" % (M, a, b, M))


def _emit_stage(i, a, b, distinguish):
    if distinguish:
        # DISTINGUISH: combine seed (bypass) with the real transformed prev -> prev's value matters.
        return ("int f%d(int seed, int prev) {\n"
                "    int y = (((prev %% %d) * %d) + %d) %% %d;\n"
                "    return ((seed %% %d) + y) %% %d;\n}\n" % (i, M, a, b, M, M, M))
    # IGNORE: do real work on seed, absorb prev (prev/ABSORB == 0) so prev's VALUE never reaches the
    # output -> a trap/mutation on the stage below survives. `prev` is still used -> no -Wunused (the
    # `(void)y` gotcha, spec §9.3 line 122).
    return ("int f%d(int seed, int prev) {\n"
            "    int y = (((seed %% %d) * %d) + %d) %% %d;\n"
            "    return y + (prev / %d);\n}\n" % (i, M, a, b, M, ABSORB))


def _stage_oracle(seed, prev, a, b, distinguish):
    if distinguish:
        return ((seed % M) + _prim(prev, a, b)) % M
    return _prim(seed, a, b) + (prev // ABSORB)        # prev//ABSORB == 0 for prev in [0, M)


def _carries(seed, k, params, pattern):
    """All stage carries c_1..c_K at `seed` (c_i = output of stage i). Mirrors the C exactly."""
    cs = [_prim(seed, *params[0])]
    for i in range(2, k + 1):
        cs.append(_stage_oracle(seed, cs[-1], *params[i - 1], pattern[i - 2]))
    return cs


def _compose_oracle(seed, k, params, pattern):
    return _carries(seed, k, params, pattern)[-1]


def _predict_trap_kills(k, params, pattern, seeds):
    """Exact oracle simulation of the per-target collapse-trap (mirrors --wrap once-global-static):
    trapping stage t forces c_t to its FIRST-seed value for all seeds; the stage is KILLED iff some
    asserted seed's recomputed final then mismatches its expected. Matches compute_mutation_kill_rate's
    trap_kills by construction (the C mirrors this oracle). Returns trap_kills in [1, k]."""
    exps = [_compose_oracle(s, k, params, pattern) for s in seeds]
    const_at = _carries(seeds[0], k, params, pattern)          # c_t at the first seed = the trap constant
    kills = 0
    for t in range(1, k + 1):
        const_t = const_at[t - 1]
        killed = False
        for si, s in enumerate(seeds):
            c = const_t                                        # stage t pinned to its first-seed output
            for i in range(t + 1, k + 1):                      # propagate up through real stages t+1..K
                c = _stage_oracle(s, c, *params[i - 1], pattern[i - 2])
            if c != exps[si]:
                killed = True
                break
        if killed:
            kills += 1
    return kills


def _nested_call(k, seed):
    call = "f1(%d)" % seed
    for i in range(2, k + 1):
        call = "f%d(%d, %s)" % (i, seed, call)
    return call


def _pick_seeds(k, params, pattern, want=5):
    """Pick seeds whose composed finals include >=2 distinct values (admission floor). Falls back to
    the first `want` distinct-by-final seeds; never raises."""
    seen, chosen = {}, []
    for s in SEED_POOL:
        e = _compose_oracle(s, k, params, pattern)
        if e not in seen.values() or len(chosen) < want:
            chosen.append(s)
            seen[s] = e
        if len(chosen) >= want and len(set(seen.values())) >= 2:
            break
    return chosen[:want]


def _testbench(k, seeds, exps):
    protos = "int f1(int seed);\n" + "".join(
        "int f%d(int seed, int prev);\n" % i for i in range(2, k + 1))
    body = "".join("    assert(%s == %d);\n" % (_nested_call(k, s), e) for s, e in zip(seeds, exps))
    return ("#include <assert.h>\n" + protos + "int main(void) {\n" + body + "    return 0;\n}\n")


def _instruction(k, pattern):
    return ("Implement a depth-%d strict-C composition: f1(seed) and f2..f%d(seed, prev), each "
            "reducing inputs modulo %d before arithmetic so nothing overflows. Stage i computes "
            "from the seed and the previous stage's output; the final result is f%d applied across "
            "the chain." % (k, k, M, k))


def _reasoning(k, pattern):
    uses = ", ".join("f%d %s prev" % (i + 2, "uses" if d else "absorbs") for i, d in enumerate(pattern))
    return ("A depth-%d composition pipeline of independently-defined functions f1..f%d. Each stage "
            "reduces its inputs into [0, %d) before any multiply/add (SEI CERT INT30-C/INT32-C), so no "
            "value, intermediate, or accumulation overflows; every result is bounded by %d. Each stage "
            "i>=2 reads the seed directly in addition to the prior carry (%s). Distinct seeds drive "
            "distinct final results, so the testbench discriminates against any constant-return stub "
            "(ISO C11 6.8.6.4)." % (k, k, M, M - 1, uses or "f2 uses prev"))


TARGET_RATIOS = (0.25, 0.5, 0.75, 1.0)    # trap_kills/K targets, cycled -> spans the kill_rate buckets


def generate_sample(idx):
    """One masked-composition quad. K varies in {2..5}; the distinguish/ignore PATTERN is SELECTED (over
    all 2^(K-1) patterns) to hit a cycling trap_kills/K target, so the corpus spans the kill_rate gradient
    evenly (a uniform-pattern draw skews to trap_kills=1 -> N_eff<2). Verified-by-construction; returns the
    strict-C quad fields (admit-compatible). `_meta` is a gen-side label, stripped before admit."""
    k = 2 + (idx % 4)                                  # K in {2,3,4,5}
    params = [_params(idx, st) for st in range(k)]     # one (a,b) per stage
    rho = TARGET_RATIOS[(idx // 4) % len(TARGET_RATIOS)]
    target = min(k, max(1, round(rho * k)))            # desired trap_kills for this sample
    candidates = []
    for bits in range(2 ** (k - 1)):                   # enumerate distinguish/ignore patterns for f2..fK
        pattern = [bool((bits >> j) & 1) for j in range(k - 1)]
        seeds = _pick_seeds(k, params, pattern)
        if len({_compose_oracle(s, k, params, pattern) for s in seeds}) < 2:
            continue                                   # must discriminate (admission floor)
        tk = _predict_trap_kills(k, params, pattern, seeds)
        candidates.append((abs(tk - target), -tk, pattern, seeds, tk))
    candidates.sort(key=lambda c: (c[0], c[1]))        # closest to target; tie -> more distinguishing
    _, _, pattern, seeds, tk = candidates[0]
    exps = [_compose_oracle(s, k, params, pattern) for s in seeds]
    code = _emit_f1(*params[0]) + "".join(
        _emit_stage(i, *params[i - 1], pattern[i - 2]) for i in range(2, k + 1))
    return {
        "instruction": _instruction(k, pattern),
        "reasoning": _reasoning(k, pattern),
        "code": code,
        "testbench": _testbench(k, seeds, exps),
        "topic": "masked_composition",
        "_meta": {"k": k, "pattern": pattern, "pred_trap_kills": tk, "target": target},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="strict_c_pipeline/data/diversified/masked_composition.probe.json")
    a = ap.parse_args()
    rows = [generate_sample(i) for i in range(a.start, a.start + a.count)]
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    ks = {}
    for r in rows:
        ks[r["_meta"]["k"]] = ks.get(r["_meta"]["k"], 0) + 1
    print("wrote %d samples -> %s | K dist: %s" % (len(rows), a.out, dict(sorted(ks.items()))))


if __name__ == "__main__":
    main()
