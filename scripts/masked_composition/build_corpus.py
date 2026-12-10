"""Build the (C) strong-axis corpus: generate masked-composition quads, STAMP the gate-fixed-mutant
kill_rate at gen time (deterministic -> gen-stamp == any later re-stamp, saving the gcc-bound re-stamp
pass per sp), and compute difficulty with mutation_kill_rate weighted 1.0 so difficulty.scalar == kill_rate.

Output shape matches the disc_strength corpus ({quadruplet, verification, difficulty}) so the axis-agnostic
run_phase4 A/B entry consumes it unchanged. gcc-bound (per sample: verify + K traps + 2 mutators).

Run from repo root:  python scripts/masked_composition/build_corpus.py --count 1500
"""
import argparse
import collections
import json
import math
import os
import sys
import tempfile
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (CWD-independent -- sp review)
sys.path.insert(0, os.path.join(_ROOT, "strict_c_pipeline"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from src.verification.engine import VerificationEngine, _forced_edge_overflow_check  # noqa: E402
from src.verification.mutation_kill_rate import compute_mutation_kill_rate  # noqa: E402
from masked_composition.generate import generate_sample  # noqa: E402
from masked_composition.audit import validate_masked_composition_sample  # noqa: E402
from compute_difficulty import compute_difficulty_from_structure, SIGNAL_DERIVERS  # noqa: E402

# Strong axis: weight mutation_kill_rate fully so difficulty.scalar == kill_rate (others -> 0).
WEIGHTS = {k: 0.0 for k in SIGNAL_DERIVERS}
WEIGHTS["mutation_kill_rate"] = 1.0


def build_one(idx, verifier, gen):
    """Generate + stamp + difficulty one sample. Returns the sample dict, or None if it doesn't verify
    or the kill_rate is inconclusive (those don't belong in a 'verified' corpus)."""
    q = gen(idx)
    # codex MED 4 / HIGH 1: PROVE the masked-intermediate shape structurally (trap_attempts==K is not proof,
    # since _trap_targets counts prototypes). Reject anything that isn't a real testbench-composed ladder.
    ok, _reason = validate_masked_composition_sample(q)
    if not ok:
        return None
    v = verifier.verify_c_code(q["code"], q["testbench"])
    if not v.get("success"):
        return None
    # codex#2 (2026-07-02): the data gate admit_c_quad additionally runs the F6 forced-edge overflow
    # audit on a passing sample and rejects a spec-overclaim (latent signed-overflow UB on a forced
    # domain boundary the sample's own bench never exercises). build_one stamped success=True on
    # verify_c_code + kill_rate alone, so an F6-catchable overflow could bypass into the "verified"
    # masked corpus. Mirror the gate: fail-closed on any F6 conviction (wrong_code / tier-b evidence /
    # a broken F6 layer) -- this corpus has no reasoning-narrowing spec-judge path, so evidence is not
    # separately adjudicated here; reject it.
    f6_verdict, _f6 = _forced_edge_overflow_check(
        q["code"], q.get("reasoning", ""), verifier=verifier, testbench=q["testbench"])
    if f6_verdict in ("wrong_code", "evidence", "infrastructure_error"):
        return None
    r = compute_mutation_kill_rate(verifier, q)
    if not r["conclusive"]:
        return None
    # codex MED 3: K is structurally known for the (C) corpus, so PARTIAL scoring is a FAILED measurement, not a
    # smaller clean denominator. Require every trap target scored (trap_attempts==K, no inconclusive) + no infra
    # errors. (mutator_compile_fails / no_ops are expected mutation outcomes, not failures -> persisted, not gated.)
    if r["trap_inconclusive"] != 0 or r["trap_attempts"] != q["_meta"]["k"] or r["errors"]:
        return None
    sample = {
        "quadruplet": {"instruction": q["instruction"], "reasoning": q["reasoning"],
                       "code": q["code"], "testbench": q["testbench"], "topic": q["topic"]},
        # success: True is the LOAD-BEARING persisted-verification contract (codex HIGH 1): without it the
        # converter + merge fail-closed and DROP every row. codex MED 2: persist the FULL measurement detail so
        # a later audit can tell a clean denominator from a partial one; keep verifier vs measurement errors
        # distinct (don't overload `errors`).
        "verification": {"success": True, "failure_kind": v.get("failure_kind"),
                         "errors": v.get("errors", []),                          # verify_c_code errors
                         "mutation_kill_rate": r["kill_rate"], "trap_kills": r["trap_kills"],
                         "trap_attempts": r["trap_attempts"], "trap_inconclusive": r["trap_inconclusive"],
                         "mutator_kills": r["mutator_kills"], "mutators_applied": r["mutators_applied"],
                         "mutator_compile_fails": r["mutator_compile_fails"],
                         "mutator_no_ops": r["mutator_no_ops"],
                         "mutator_exceptions": r.get("mutator_exceptions", 0),     # codex MED 2 (sp e64ca22 counter)
                         "mutation_kill_rate_errors": r["errors"], "conclusive": True},
    }
    sample["difficulty"] = compute_difficulty_from_structure(sample, signal_weights=WEIGHTS).to_dict()
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1500)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="strict_c_pipeline/data/diversified/dataset.mutation_kill_rate.json")
    ap.add_argument("--generator", choices=["templated", "diverse"], default="templated",
                    help="templated = generate.py (single affine op); diverse = generate_diverse.py (6 ops)")
    ap.add_argument("--min-yield", type=float, default=0.9,
                    help="fail closed if fewer than this fraction of requested samples are accepted")
    a = ap.parse_args()
    if a.generator == "diverse":
        from masked_composition.generate_diverse import generate_sample as gen   # 6-op de-templated
    else:
        gen = generate_sample                                                    # single-affine templated
    # container_mode=False explicitly forces host exec for these trusted generated fixtures (verified above) --
    # no need to mutate the global STRICT_C_SANDBOX env (sp MED-2: avoid a process-global side effect).
    verifier = VerificationEngine(container_mode=False)
    rows, skipped, t0 = [], 0, time.time()
    for i in range(a.start, a.start + a.count):
        s = build_one(i, verifier, gen)
        if s is None:
            skipped += 1
            continue
        rows.append(s)
        if len(rows) % 100 == 0:
            print("  %d built (%d skipped)  %.0fs" % (len(rows), skipped, time.time() - t0), flush=True)
    # codex MED-HIGH 1: never replace the canonical corpus with a degenerate ([] / tiny) array. A toolchain
    # regression or too-strict gate could skip every row; a yield floor fails closed BEFORE the replace.
    requested = a.count
    floor = max(1, math.ceil(requested * a.min_yield))      # ceil so the accepted fraction can't dip below min_yield (codex LOW-MED 3)
    if len(rows) < floor:
        print("REFUSE: built %d < yield floor %d (of %d requested, %d skipped) -- NOT writing %s"
              % (len(rows), floor, requested, skipped, a.out), flush=True)
        return 1
    # Atomic write (codex LOW-MED 5): gcc-bound + long-running, so an interrupt mid-write must not truncate the
    # canonical output. Sibling temp + os.replace (the repo's dataset-write contract); bare-array shape unchanged.
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(a.out), suffix=".json.tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(rows, f)
    os.replace(tmp, a.out)
    scalars = [s["difficulty"]["scalar"] for s in rows]
    hist = collections.Counter(round(x, 3) for x in scalars)
    print("wrote %d samples (%d skipped) -> %s  in %.0fs" % (len(rows), skipped, a.out, time.time() - t0))
    print("scalar (==kill_rate) levels:", dict(sorted(hist.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
