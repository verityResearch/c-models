"""DE-TEMPLATED masked-composition generator (iter_3 PRODUCTION-ARC step 1, c-models gen-lead).

Same masked SEED-BYPASS LADDER + structural contract (audit.py) + kill_rate-spread mechanism as
`generate.py`, but each stage's "work" operation is drawn from a DIVERSE op library instead of the
single affine `((x*a+b)%M)`. The de-templating target (PRODUCTION-ARC.md / 2026-06-30-strong-axis-AB-
VERDICT.md): the templated generator emits ONE affine op per stage -> the model hits a 0.89-0.92
baseline -> the kill_rate DRO produces a BROAD-not-graded lift. Diverse ops give the model less to
template, which should LOWER the baseline and open headroom for a graded curriculum.

This module changes ONLY the per-stage op; EVERY structural invariant of generate.py is preserved:
  - K stages f1..fK (K in {2..5}), each an INDEPENDENTLY-defined externally-visible function; the
    composition lives in the TESTBENCH (assert(fK(seed, f(K-1)(seed, ... f1(seed)...)) == exp)).
  - SEED-BYPASS: every stage i>=2 takes `seed` directly + `prev`. A distinguish stage combines
    seed with op(prev) (prev's value reaches the output -> inner trap detectable); an ignore stage
    does op(seed) + an absorb-of-prev term (prev/ABSORB == 0, still references prev -> no -Wunused)
    so the inner trap survives. f1 = op(seed).
  - The exact oracle trap-predictor (`_predict_trap_kills`) mirrors the emitted C, so pattern
    selection balances trap_kills/K and the per-sample kill_rate spans its levels.

Verified-by-construction: each op is an EXACT (C-emit, Python-oracle) pair. All inputs are reduced
mod M before arithmetic and every op result is in [0, M), so values stay bounded (no signed overflow,
no -Werror), C `%`/`/`/`<<`/`^` on the non-negative reduced values match Python exactly, and the
testbench expecteds (from the Python oracle) discriminate the emitted C by construction.

DIVERSITY: the op is varied PER STAGE (op[stage] = f(idx, stage)) AND across samples, so the corpus
genuinely de-templates -- distinct code shapes (affine / square / xor-add / conditional / digit-sum
loop / shift-mix), not one repeated affine.

Reuses the OP-AGNOSTIC helpers from generate.py (M, ABSORB, SEED_POOL, _params, _nested_call,
_testbench, TARGET_RATIOS) -- the validated structural scaffolding -- and swaps ONLY the op.
"""
import argparse
import json
import os
import sys

# Make `masked_composition.generate` importable whether run as a script (cwd=scripts/masked_composition)
# or imported as `masked_composition.generate_diverse` (cwd=repo root, scripts/ on path).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from masked_composition.generate import (  # noqa: E402  -- op-agnostic, validated scaffolding
    M, ABSORB, SEED_POOL, TARGET_RATIOS, _params, _nested_call, _testbench,
)


# ---- DIVERSE op library: each op is an EXACT (C-emit, Python-oracle) pair on [0, M). ----------- #
# emit(in_expr, out, a, b) -> a C BLOCK `{ int t = (in) % M; ...; out = ...; }` that assigns the op
# result (in [0, M)) to the caller-declared `int out;`. Temporaries are block-scoped so distinct ops
# never collide. oracle(x, a, b) -> int in [0, M), byte-identical to the emitted C for all inputs.
#
# Operator spacing (" + ", " * ") is deliberate: the gate's MUTATORS (off_by_one on `return ...;`,
# wrong_arithmetic_op on the first " + "/" * ") are applied to f1's body -- every op below yields a
# REAL, compiling mutation for both, so mutators_applied is a stable denominator across the corpus.

def _affine_emit(in_expr, out, a, b):
    return "{ int t = (%s) %% %d; %s = ((t * %d) + %d) %% %d; }" % (in_expr, M, out, a, b, M)


def _affine_oracle(x, a, b):
    t = x % M
    return ((t * a) + b) % M


def _square_emit(in_expr, out, a, b):
    return "{ int t = (%s) %% %d; %s = ((t * t) + %d) %% %d; }" % (in_expr, M, out, b, M)


def _square_oracle(x, a, b):
    t = x % M
    return ((t * t) + b) % M


def _xoradd_emit(in_expr, out, a, b):
    return "{ int t = (%s) %% %d; %s = (((t ^ %d) + %d) %% %d); }" % (in_expr, M, out, a, b, M)


def _xoradd_oracle(x, a, b):
    t = x % M
    return (((t ^ a) + b) % M)


def _cond_emit(in_expr, out, a, b):
    return ("{ int t = (%s) %% %d; %s = (t < %d) ? ((t + %d) %% %d) : ((t * 2) %% %d); }"
            % (in_expr, M, out, a, b, M, M))


def _cond_oracle(x, a, b):
    t = x % M
    return ((t + b) % M) if t < a else ((t * 2) % M)


def _digitsum_emit(in_expr, out, a, b):
    # A real `while` loop -> genuinely different code. `a` is unused by this op (no -Wunused: `a` is a
    # compile-time literal, only emitted where referenced).
    return ("{ int t = (%s) %% %d; int s = 0; while (t > 0) { s += t %% 10; t /= 10; } "
            "%s = (s + %d) %% %d; }" % (in_expr, M, out, b, M))


def _digitsum_oracle(x, a, b):
    t = x % M
    s = 0
    while t > 0:          # t in [0, 250]; mirrors C (t==0 -> loop body never runs -> s==0)
        s += t % 10
        t //= 10          # C `/=` on non-negative int == Python floor div
    return (s + b) % M


def _shift_emit(in_expr, out, a, b):
    return "{ int t = (%s) %% %d; %s = ((((t << 1) ^ %d) + %d) %% %d); }" % (in_expr, M, out, a, b, M)


def _shift_oracle(x, a, b):
    t = x % M
    return ((((t << 1) ^ a) + b) % M)


# (name, emit, oracle). >=5-6 distinct ops per the de-templating spec.
OPS = [
    ("affine",      _affine_emit,   _affine_oracle),
    ("square",      _square_emit,   _square_oracle),
    ("xor_add",     _xoradd_emit,   _xoradd_oracle),
    ("conditional", _cond_emit,     _cond_oracle),
    ("digit_sum",   _digitsum_emit, _digitsum_oracle),
    ("shift_mix",   _shift_emit,    _shift_oracle),
]


def _pick_op(idx, stage):
    """Deterministic per-(idx, stage) op selection. (idx + 2*stage) strides the library so ops vary
    WITHIN a sample (across stages) AND across the corpus (>=4 distinct ops appear)."""
    return OPS[(idx + 2 * stage) % len(OPS)]


# ---- C emit (each stage an independent externally-visible fn) ---------------------------------- #
def _emit_f1(op, a, b):
    return ("int f1(int seed) {\n    int r;\n    %s\n    return r;\n}\n"
            % op[1]("seed", "r", a, b))


def _emit_stage(i, op, a, b, distinguish):
    if distinguish:
        # DISTINGUISH: combine seed (bypass) with op(prev) -> prev's value reaches the output.
        return ("int f%d(int seed, int prev) {\n    int y;\n    %s\n"
                "    return ((seed %% %d) + y) %% %d;\n}\n"
                % (i, op[1]("prev", "y", a, b), M, M))
    # IGNORE: op on seed, absorb prev (prev/ABSORB == 0) so prev's VALUE never reaches the output ->
    # a trap/mutation on the stage below SURVIVES. `prev` is still referenced -> no -Wunused.
    return ("int f%d(int seed, int prev) {\n    int y;\n    %s\n"
            "    return y + (prev / %d);\n}\n"
            % (i, op[1]("seed", "y", a, b), ABSORB))


# ---- Oracle (mirrors the C exactly) ------------------------------------------------------------ #
def _stage_oracle(seed, prev, op, a, b, distinguish):
    if distinguish:
        return ((seed % M) + op[2](prev, a, b)) % M
    return op[2](seed, a, b) + (prev // ABSORB)      # prev//ABSORB == 0 for prev in [0, M)


def _carries(seed, k, ops, ab, pattern):
    """All stage carries c_1..c_K at `seed` (c_i = output of stage i). Mirrors the C exactly."""
    cs = [ops[0][2](seed, *ab[0])]                    # f1 = op(seed)
    for i in range(2, k + 1):
        cs.append(_stage_oracle(seed, cs[-1], ops[i - 1], *ab[i - 1], pattern[i - 2]))
    return cs


def _compose_oracle(seed, k, ops, ab, pattern):
    return _carries(seed, k, ops, ab, pattern)[-1]


def _predict_trap_kills(k, ops, ab, pattern, seeds):
    """Exact oracle simulation of the per-target collapse-trap (mirrors --wrap once-global-static):
    trapping stage t forces c_t to its FIRST-seed value for all seeds; the stage is KILLED iff some
    asserted seed's recomputed final then mismatches its expected. Matches compute_mutation_kill_rate's
    trap_kills by construction (the C mirrors this oracle). Returns trap_kills in [1, k]."""
    exps = [_compose_oracle(s, k, ops, ab, pattern) for s in seeds]
    const_at = _carries(seeds[0], k, ops, ab, pattern)        # c_t at the first seed = the trap constant
    kills = 0
    for t in range(1, k + 1):
        const_t = const_at[t - 1]
        killed = False
        for si, s in enumerate(seeds):
            c = const_t                                       # stage t pinned to its first-seed output
            for i in range(t + 1, k + 1):                     # propagate up through real stages t+1..K
                c = _stage_oracle(s, c, ops[i - 1], *ab[i - 1], pattern[i - 2])
            if c != exps[si]:
                killed = True
                break
        if killed:
            kills += 1
    return kills


def _pick_seeds(k, ops, ab, pattern, want=5):
    """Pick seeds whose composed finals include >=2 distinct values (admission floor). Falls back to
    the first `want` distinct-by-final seeds; never raises."""
    seen, chosen = {}, []
    for s in SEED_POOL:
        e = _compose_oracle(s, k, ops, ab, pattern)
        if e not in seen.values() or len(chosen) < want:
            chosen.append(s)
            seen[s] = e
        if len(chosen) >= want and len(set(seen.values())) >= 2:
            break
    return chosen[:want]


def _instruction(k, op_names):
    return ("Implement a depth-%d strict-C composition: f1(seed) and f2..f%d(seed, prev). Each stage "
            "reduces its inputs modulo %d before any arithmetic so nothing overflows, and applies a "
            "distinct bounded transform (%s). Stage i computes from the seed and the previous stage's "
            "output; the final result is f%d applied across the chain."
            % (k, k, M, ", ".join(op_names), k))


def _reasoning(k, ops, pattern):
    op_names = [o[0] for o in ops]
    uses = ", ".join("f%d %s prev" % (i + 2, "uses" if d else "absorbs") for i, d in enumerate(pattern))
    return ("A depth-%d composition of independently-defined functions f1..f%d, each applying a "
            "DIFFERENT bounded transform (%s) after reducing inputs into [0, %d) (SEI CERT "
            "INT30-C/INT32-C), so no value, intermediate, or accumulation overflows; every result is "
            "bounded by %d. Each stage i>=2 reads the seed directly in addition to the prior carry "
            "(%s). Distinct seeds drive distinct final results, so the testbench discriminates against "
            "any constant-return stub (ISO C11 6.8.6.4)."
            % (k, k, ", ".join(op_names), M, M - 1, uses or "f2 uses prev"))


def generate_sample(idx):
    """One DE-TEMPLATED masked-composition quad. K varies in {2..5}; the per-stage op is drawn from the
    diverse library; the distinguish/ignore PATTERN is SELECTED (over all 2^(K-1) patterns) to hit a
    cycling trap_kills/K target so the corpus spans the kill_rate gradient. Verified-by-construction;
    returns the strict-C quad fields (admit-compatible). `_meta` is a gen-side label, stripped before
    admit."""
    k = 2 + (idx % 4)                                  # K in {2,3,4,5}
    ops = [_pick_op(idx, st) for st in range(k)]       # one op per stage (diverse within the sample)
    ab = [_params(idx, st) for st in range(k)]         # one (a,b) per stage
    rho = TARGET_RATIOS[(idx // 4) % len(TARGET_RATIOS)]
    target = min(k, max(1, round(rho * k)))            # desired trap_kills for this sample
    candidates = []
    for bits in range(2 ** (k - 1)):                   # enumerate distinguish/ignore patterns for f2..fK
        pattern = [bool((bits >> j) & 1) for j in range(k - 1)]
        seeds = _pick_seeds(k, ops, ab, pattern)
        if len({_compose_oracle(s, k, ops, ab, pattern) for s in seeds}) < 2:
            continue                                   # must discriminate (admission floor)
        tk = _predict_trap_kills(k, ops, ab, pattern, seeds)
        candidates.append((abs(tk - target), -tk, pattern, seeds, tk))
    candidates.sort(key=lambda c: (c[0], c[1]))        # closest to target; tie -> more distinguishing
    _, _, pattern, seeds, tk = candidates[0]
    exps = [_compose_oracle(s, k, ops, ab, pattern) for s in seeds]
    code = _emit_f1(ops[0], *ab[0]) + "".join(
        _emit_stage(i, ops[i - 1], *ab[i - 1], pattern[i - 2]) for i in range(2, k + 1))
    op_names = [o[0] for o in ops]
    return {
        "instruction": _instruction(k, op_names),
        "reasoning": _reasoning(k, ops, pattern),
        "code": code,
        "testbench": _testbench(k, seeds, exps),
        "topic": "masked_composition",
        "_meta": {"k": k, "pattern": pattern, "ops": op_names, "pred_trap_kills": tk, "target": target},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out",
                    default="strict_c_pipeline/data/diversified/masked_composition_diverse.probe.json")
    a = ap.parse_args()
    rows = [generate_sample(i) for i in range(a.start, a.start + a.count)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    ks, op_freq = {}, {}
    for r in rows:
        ks[r["_meta"]["k"]] = ks.get(r["_meta"]["k"], 0) + 1
        for name in r["_meta"]["ops"]:
            op_freq[name] = op_freq.get(name, 0) + 1
    print("wrote %d samples -> %s | K dist: %s | op freq: %s"
          % (len(rows), a.out, dict(sorted(ks.items())), dict(sorted(op_freq.items()))))


if __name__ == "__main__":
    main()
