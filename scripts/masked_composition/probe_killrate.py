"""Coarse-first probe for the masked-composition generator (c-models gen-lead).

Generate a small strided sample, run each through the REAL gate (verify_c_code + the per-target
compute_mutation_kill_rate), and check the kill_rate distribution SPANS via sp's diagnose_kill_rate.
This gates the full-corpus build: only build 6000 if the small sample is SIGNAL_BEARING.

Run from repo root:  python scripts/masked_composition/probe_killrate.py [--count N]
"""
import argparse
import collections
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (CWD-independent -- sp review)
sys.path.insert(0, os.path.join(_ROOT, "strict_c_pipeline"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
from src.verification.engine import VerificationEngine  # noqa: E402
from src.verification.mutation_kill_rate import compute_mutation_kill_rate  # noqa: E402
from masked_composition.generate import generate_sample  # noqa: E402
from masked_composition.audit import validate_masked_composition_sample  # noqa: E402

try:
    from diagnose_kill_rate import diagnose_kill_rate_distribution  # noqa: E402
except Exception:                                                   # noqa: BLE001
    diagnose_kill_rate_distribution = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    # container_mode=False forces host exec for trusted generated fixtures; no global STRICT_C_SANDBOX
    # mutation needed (sp MED-2).
    verifier = VerificationEngine(container_mode=False)

    rates, verify_fail, inconclusive, structural_fail, partial = [], 0, 0, 0, 0
    per_k = collections.defaultdict(list)
    for i in range(a.start, a.start + a.count):
        q = generate_sample(i)
        ok, reason = validate_masked_composition_sample(q)        # codex MED 4: prove the masked shape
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
            continue
        if r["trap_inconclusive"] != 0 or r["trap_attempts"] != q["_meta"]["k"]:   # codex MED 3: partial scoring
            partial += 1
            print("  idx %d PARTIAL: trap %d/%d trap_inconclusive=%d"
                  % (i, r["trap_kills"], r["trap_attempts"], r["trap_inconclusive"]))
            continue
        rates.append(r["kill_rate"])
        per_k[q["_meta"]["k"]].append(r["kill_rate"])
        print("  idx %d K=%d pat=%s  kill_rate=%.3f  trap=%d/%d mut=%d/%d"
              % (i, q["_meta"]["k"], "".join("D" if d else "i" for d in q["_meta"]["pattern"]),
                 r["kill_rate"], r["trap_kills"], r["trap_attempts"],
                 r["mutator_kills"], r["mutators_applied"]))

    print("\n=== summary ===")
    print("conclusive=%d  structural_fail=%d  verify_fail=%d  inconclusive=%d  partial=%d"
          % (len(rates), structural_fail, verify_fail, inconclusive, partial))
    if rates:
        hist = collections.Counter(round(x, 4) for x in rates)
        print("kill_rate levels:", dict(sorted(hist.items())))
        print("distinct_levels=%d  min=%.3f max=%.3f" % (len(hist), min(rates), max(rates)))
        for k in sorted(per_k):
            print("  K=%d: %s" % (k, sorted(round(x, 3) for x in per_k[k])))
        if diagnose_kill_rate_distribution:
            d = diagnose_kill_rate_distribution(rates)
            print("\ndiagnose_kill_rate:", d["verdict"])
            print("  ", d.get("recommendation", "")[:200])
    # GATE (codex MED 1 + audit-2 residual): this probe GATES the full-corpus build, so it must FAIL CLOSED.
    # Pass ONLY if: zero structural/verify/inconclusive/partial failures, conclusive rates exist, the diagnostic
    # actually imported (a missing diagnose must NOT pass), and its verdict is SIGNAL_BEARING.
    verdict = None
    if rates and diagnose_kill_rate_distribution is not None:
        verdict = diagnose_kill_rate_distribution(rates)["verdict"]
    ok = (structural_fail == 0 and verify_fail == 0 and inconclusive == 0 and partial == 0
          and bool(rates) and diagnose_kill_rate_distribution is not None and verdict == "SIGNAL_BEARING")
    print("\nGATE: %s (structural_fail=%d verify_fail=%d inconclusive=%d partial=%d conclusive=%d verdict=%s)"
          % ("PASS" if ok else "REFUSE", structural_fail, verify_fail, inconclusive, partial, len(rates), verdict))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
