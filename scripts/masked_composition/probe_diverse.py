"""Coarse-first probe for the DE-TEMPLATED masked-composition generator (PRODUCTION-ARC step 1).

Mirrors probe_killrate.py (generate a small sample, run each through the REAL gate, check the
kill_rate distribution SPANS) but for generate_diverse.py, and adds the two checks the production arc
needs: N_eff at the robust make_difficulty_groups 4-bucket grouping >= 2.0, and code-op DIVERSITY
(>=4 distinct ops appear across the corpus).

Run from repo root with the torch-enabled venv:
    strict_c_pipeline/.venv/bin/python scripts/masked_composition/probe_diverse.py [--count N]

The gate (FAIL-CLOSED) passes ONLY if, on every sample:
  1. verify_c_code succeeds (the oracle mirrors the emitted C),
  2. the structural audit (validate_masked_composition_sample) passes,
  3. the kill_rate is conclusive with trap_attempts == K and trap_inconclusive == 0 (full per-target
     measurement), AND the corpus kill_rate distribution is SIGNAL_BEARING with robust-grouping
     N_eff >= 2.0,
  4. >= 4 distinct ops actually appear.
"""
import argparse
import collections
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath("strict_c_pipeline"))
sys.path.insert(0, os.path.abspath("scripts"))
from src.verification.engine import VerificationEngine  # noqa: E402
from src.verification.mutation_kill_rate import compute_mutation_kill_rate  # noqa: E402
from masked_composition.generate_diverse import generate_sample, OPS  # noqa: E402
from masked_composition.audit import validate_masked_composition_sample  # noqa: E402

try:
    from diagnose_kill_rate import diagnose_kill_rate_distribution  # noqa: E402
except Exception:                                                   # noqa: BLE001
    diagnose_kill_rate_distribution = None


def _load_make_difficulty_groups():
    """Import gem_pipeline.main.make_difficulty_groups by file path (it must be registered in
    sys.modules before exec so its @dataclass definitions resolve their __module__). Returns the
    real production grouping fn, or None if torch/gem are unavailable (the gate then fails closed)."""
    try:
        spec = importlib.util.spec_from_file_location(
            "gem_main_for_probe", os.path.abspath("gem_pipeline/main.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gem_main_for_probe"] = mod
        spec.loader.exec_module(mod)
        return mod.make_difficulty_groups
    except Exception as exc:                                        # noqa: BLE001
        print("WARN: could not load make_difficulty_groups: %r" % exc)
        return None


def _robust_neff(rates, make_difficulty_groups):
    """N_eff (inverse-Simpson participation ratio) at the robust make_difficulty_groups 4-bucket
    grouping -- the SAME grouping the SFT-GO DRO curriculum stratifies on (gem_pipeline.main), and
    the SAME inverse-Simpson formula difficulty_gradient_report uses. Returns (n_eff, populations)."""
    import torch
    groups = make_difficulty_groups(torch.tensor(rates, dtype=torch.float32),
                                    num_groups=4, robust=True).tolist()
    pops = collections.Counter(groups)
    n = len(groups)
    sum_p2 = sum((c / n) ** 2 for c in pops.values())
    n_eff = (1.0 / sum_p2) if sum_p2 > 0 else 0.0
    return n_eff, dict(sorted(pops.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    # container_mode=False forces host exec for trusted generated fixtures; no global STRICT_C_SANDBOX
    # mutation needed.
    verifier = VerificationEngine(container_mode=False)
    make_difficulty_groups = _load_make_difficulty_groups()

    rates, verify_fail, inconclusive, structural_fail, partial = [], 0, 0, 0, 0
    per_k = collections.defaultdict(list)
    op_freq = collections.Counter()
    for i in range(a.start, a.start + a.count):
        q = generate_sample(i)
        for name in q["_meta"]["ops"]:
            op_freq[name] += 1
        ok, reason = validate_masked_composition_sample(q)        # prove the masked shape
        if not ok:
            structural_fail += 1
            print("  idx %d STRUCTURAL FAIL: %s" % (i, reason))
            continue
        v = verifier.verify_c_code(q["code"], q["testbench"])
        if not v.get("success"):
            verify_fail += 1
            print("  idx %d K=%d VERIFY FAIL: %s" % (i, q["_meta"]["k"], v.get("failure_kind")))
            continue
        r = compute_mutation_kill_rate(verifier, q)
        if not r["conclusive"]:
            inconclusive += 1
            print("  idx %d INCONCLUSIVE: %s" % (i, r.get("errors")))
            continue
        if r["trap_inconclusive"] != 0 or r["trap_attempts"] != q["_meta"]["k"]:   # partial scoring
            partial += 1
            print("  idx %d PARTIAL: trap %d/%d trap_inconclusive=%d"
                  % (i, r["trap_kills"], r["trap_attempts"], r["trap_inconclusive"]))
            continue
        rates.append(r["kill_rate"])
        per_k[q["_meta"]["k"]].append(r["kill_rate"])
        print("  idx %d K=%d pat=%s ops=%s  kill_rate=%.3f  trap=%d/%d mut=%d/%d"
              % (i, q["_meta"]["k"], "".join("D" if d else "i" for d in q["_meta"]["pattern"]),
                 "+".join(o[:3] for o in q["_meta"]["ops"]),
                 r["kill_rate"], r["trap_kills"], r["trap_attempts"],
                 r["mutator_kills"], r["mutators_applied"]))

    print("\n=== summary ===")
    print("conclusive=%d  structural_fail=%d  verify_fail=%d  inconclusive=%d  partial=%d"
          % (len(rates), structural_fail, verify_fail, inconclusive, partial))

    distinct_ops = len(op_freq)
    print("op diversity: %d distinct ops | freq: %s" % (distinct_ops, dict(sorted(op_freq.items()))))

    verdict, n_eff, neff_pops = None, None, None
    if rates:
        hist = collections.Counter(round(x, 4) for x in rates)
        print("kill_rate levels:", dict(sorted(hist.items())))
        print("distinct_levels=%d  min=%.3f max=%.3f" % (len(hist), min(rates), max(rates)))
        for k in sorted(per_k):
            print("  K=%d: %s" % (k, sorted(round(x, 3) for x in per_k[k])))
        if diagnose_kill_rate_distribution:
            d = diagnose_kill_rate_distribution(rates)
            verdict = d["verdict"]
            print("\ndiagnose_kill_rate:", verdict)
            print("  ", d.get("recommendation", "")[:200])
        if make_difficulty_groups is not None:
            n_eff, neff_pops = _robust_neff(rates, make_difficulty_groups)
            print("robust make_difficulty_groups (4-bucket) N_eff=%.4f  populations=%s"
                  % (n_eff, neff_pops))

    # GATE (fail-closed): PASS only if zero structural/verify/inconclusive/partial failures, conclusive
    # rates exist, the diagnostic + grouping imported, SIGNAL_BEARING, N_eff >= 2.0, and >= 4 distinct ops.
    ok = (structural_fail == 0 and verify_fail == 0 and inconclusive == 0 and partial == 0
          and bool(rates) and diagnose_kill_rate_distribution is not None and verdict == "SIGNAL_BEARING"
          and make_difficulty_groups is not None and n_eff is not None and n_eff >= 2.0
          and distinct_ops >= 4)
    print("\nGATE: %s (structural_fail=%d verify_fail=%d inconclusive=%d partial=%d conclusive=%d "
          "verdict=%s n_eff=%s distinct_ops=%d)"
          % ("PASS" if ok else "REFUSE", structural_fail, verify_fail, inconclusive, partial,
             len(rates), verdict, ("%.3f" % n_eff) if n_eff is not None else None, distinct_ops))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
