#!/usr/bin/env python3
"""Gate-verify a single family module against the REAL admit_c_quad at every tier.

Run from the repo root:
    STRICT_C_SANDBOX=off python3 scripts/verify_family.py <family_name> [idx ...]

Imports ONLY the named module (not the whole registry), so it is safe to run
concurrently while other family modules are being edited. Prints per
(idx, complexity) ADMIT/REJECT with failure_kind + first errors, and a SUMMARY line
with the distinct-skeleton count. Exits 0 iff every (idx, tier) admits AND each tier
is a structurally-distinct skeleton (for complexity-tiered families).
"""
import importlib
import inspect
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath("strict_c_pipeline"))

from src.verification.engine import VerificationEngine, admit_c_quad  # noqa: E402
from token_budget import assert_within_budget  # noqa: E402


def load_family(name):
    """Load a named phase-1 or phase-2 family module without importing the registry."""
    module_names = (
        "topic_families." + name,
        "phase2_families_pkg." + name,
    )
    errors = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            errors.append(f"{module_name}: {exc}")
            continue
        try:
            return getattr(module, name)
        except AttributeError as exc:
            errors.append(f"{module_name}: {exc}")
    raise ModuleNotFoundError(
        f"family {name!r} not found in topic_families/ or phase2_families_pkg/: "
        + "; ".join(errors)
    )


def _skeleton(code):
    s = re.sub(r"f_\d+", "f", code or "")
    s = re.sub(r"-?\d+", "N", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    if len(sys.argv) < 2:
        print("usage: verify_family.py <family_name> [idx ...]", file=sys.stderr)
        return 2
    name = sys.argv[1]
    idxs = [int(x) for x in sys.argv[2:]] or [0, 1, 2, 777]
    fam = load_family(name)
    accepts_cx = "complexity" in inspect.signature(fam).parameters
    cxs = [0, 1, 2, 3] if accepts_cx else [0]

    v = VerificationEngine(container_mode=False, require_distinct_outputs=True)
    all_ok = True
    skel_by_tier = {}
    for cx in cxs:
        for idx in idxs:
            # Per sp T02:38Z 15th-pass CRITICAL #2: wrap in try/except so an
            # uncaught exception in fam(...) or admit_c_quad(...) (e.g.,
            # ZeroDivisionError on a bad idx, KeyError on missing field)
            # doesn't crash the whole verifier without diagnostic. CI gating
            # tools must REPORT failures (CRASH name=... idx=... cx=... exc=...),
            # not crash on them silently.
            try:
                q = fam(idx, cx) if accepts_cx else fam(idx)
                assert_within_budget(q, name)
                res = admit_c_quad(v, q, require_citation=True)
            except Exception as exc:
                print(f"CRASH name={name} idx={idx} cx={cx} "
                      f"exc={type(exc).__name__}: {exc}")
                all_ok = False
                continue
            admitted = bool(res.get("admitted"))
            all_ok = all_ok and admitted
            ver = res.get("verification") or {}
            if cx not in skel_by_tier:
                skel_by_tier[cx] = _skeleton(q.get("code", ""))
            if not admitted:
                print(f"REJECT name={name} idx={idx} cx={cx} "
                      f"kind={ver.get('failure_kind')} errs={ver.get('errors', [])[:2]}")
    distinct = len(set(skel_by_tier.values()))
    tiers_ok = (distinct == len(cxs))
    print(f"SUMMARY {name}: tiers={cxs} distinct_skeletons={distinct} "
          f"all_admit={all_ok} tiers_distinct={tiers_ok}")
    return 0 if (all_ok and tiers_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
