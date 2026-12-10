#!/usr/bin/env python3
"""Generator-certification: prove a family admits across its FULL generation idx range.

The generator-certified training path trusts the bulk output/ instead of admitting every
instance: that is sound ONLY if each family is proven to admit at EVERY (idx, complexity)
its generator can emit. So this sweeps a stratified sample of the per-topic idx range
(fam_idx = family_index*1e9 + idx, idx in [0, RANGE]) across all 4 complexity tiers and
runs the REAL admit_c_quad on each. A family is CERTIFIED only at 100% admit; anything
less is flagged (the union_find bug admitted at idx 0/1/2/777 but failed at idx 92004 --
exactly why a broad sweep is required).

Run from the repo root (content-addressed verifier container required):
  python3 scripts/certify_families.py --start 0 --end 126 \
      --exhaustive --range MAX_GENERATED_LOCAL_INDEX --out /tmp/cert

Add ``--exhaustive`` to verify every index in ``[0, --range]`` for every
complexity tier. Only that mode can emit the trust bit consumed by
``bulk_convert_certified.py``; sampled runs remain diagnostic only.

Writes one /tmp/cert/cert_<NNN>_<name>.json per family. Only a valid current
v4 exhaustive pass is resumable. Sampled, failed, incomplete, generator-stale,
and admission-policy-stale records are recomputed automatically.
"""
import argparse
import hashlib
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
GEM_DIR = os.path.join(REPO_ROOT, "gem_pipeline")
for import_root in (SCRIPT_DIR, GEM_DIR):
    if import_root not in sys.path:
        sys.path.insert(0, import_root)
from src_root_loader import activate_src_root  # noqa: E402

activate_src_root("strict_c_pipeline")

from all_families import ALL_FAMILIES  # noqa: E402
import family_certificate_policy as cert_policy  # noqa: E402
import generate_candidates as gc  # noqa: E402  (build_candidate uses ALL_FAMILIES too)
from src.verification.engine import admit_c_quad  # noqa: E402
from token_budget import assert_within_budget  # noqa: E402

# Keep the generator's family registry identical to the certified set.
gc.FAMILIES = ALL_FAMILIES


def stratified_idxs(n, rng):
    if n <= 1:
        return [0]
    step = max(1, rng // (n - 1))
    pts = sorted(set(list(range(0, rng + 1, step)) + [rng]))
    return pts


def _expected_complexities(fidx):
    fam = ALL_FAMILIES[fidx]
    import inspect
    return [0, 1, 2, 3] if "complexity" in inspect.signature(fam).parameters else [0]


def _is_current_exhaustive_pass(rec, fidx, name, rng, policy_sha256):
    """Return True only for a complete v4 trust record bound to local state."""
    if not isinstance(rec, dict) or rng < 0:
        return False
    complexities = _expected_complexities(fidx)
    expected_checked = (rng + 1) * len(complexities)
    checked = rec.get("checked")
    admitted = rec.get("admitted")
    if not (
        rec.get("cert_schema") == cert_policy.CERT_SCHEMA
        and rec.get("policy_schema") == cert_policy.POLICY_SCHEMA
        and rec.get("policy_sha256") == policy_sha256
        and rec.get("family_index") == fidx
        and rec.get("name") == name
        and rec.get("idx_range") == rng
        and rec.get("complexities") == complexities
        and rec.get("exhaustive") is True
        and rec.get("cert_type") == "exhaustive_pass"
        and rec.get("certified") is True
        and isinstance(checked, int)
        and not isinstance(checked, bool)
        and isinstance(admitted, int)
        and not isinstance(admitted, bool)
        and checked == admitted == expected_checked
        and isinstance(rec.get("samples"), int)
        and not isinstance(rec.get("samples"), bool)
        and rec["samples"] > 0
        and rec.get("failures") == []
        and cert_policy.valid_sha256(rec.get("domain_sha256"))
    ):
        return False
    try:
        current_domain = gc.candidate_domain_sha256(fidx, rng, complexities)
    except Exception:  # noqa: BLE001 - a broken generator makes the cert stale
        return False
    return current_domain == rec["domain_sha256"]


def certify_family(
    verifier,
    fidx,
    samples,
    rng,
    *,
    exhaustive=False,
    policy_sha256=None,
):
    # Another pipeline may have activated its own top-level ``src`` after this
    # module was imported.  Restore strict-C before cached engine functions make
    # any lazy ``src.verification.*`` imports.
    cert_policy.activate_strict_engine()
    fam = ALL_FAMILIES[fidx]
    name = fam.__name__
    cxs = _expected_complexities(fidx)
    if rng < 0:
        raise ValueError("rng must be non-negative")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if exhaustive:
        cert_policy.validate_exhaustive_environment(verifier)
    if policy_sha256 is None:
        policy_sha256 = cert_policy.current_policy_sha256(verifier)
    if not cert_policy.valid_sha256(policy_sha256):
        raise ValueError("policy_sha256 must be a lowercase SHA-256 digest")
    idxs = range(rng + 1) if exhaustive else stratified_idxs(samples, rng)
    checked = admitted = 0
    failures = []
    domain_hasher = hashlib.sha256()
    domain_complete = True
    for cx in cxs:
        for idx in idxs:
            checked += 1
            try:
                candidate = gc.build_candidate(idx, family_index=fidx, complexity=cx)
                if exhaustive:
                    gc.update_candidate_domain_digest(domain_hasher, candidate)
                # drop generator bookkeeping keys before the gate
                quad = {
                    k: v for k, v in candidate.items()
                    if k not in ("candidate", "verified", "generation_provenance")
                }
                assert_within_budget(quad, name)
                res = admit_c_quad(verifier, quad, require_citation=True)
                ok = bool(res.get("admitted"))
            except Exception as exc:  # noqa: BLE001
                ok = False
                domain_complete = False
                res = {"verification": {"failure_kind": f"exception:{type(exc).__name__}"}}
            if ok:
                admitted += 1
            elif len(failures) < 10:
                failures.append({"idx": idx, "cx": cx,
                                 "kind": (res.get("verification") or {}).get("failure_kind")})
    passed = admitted == checked
    return {"cert_schema": cert_policy.CERT_SCHEMA,
            "policy_schema": cert_policy.POLICY_SCHEMA,
            "policy_sha256": policy_sha256,
            "family_index": fidx, "name": name, "checked": checked,
            "admitted": admitted,
            "exhaustive": bool(exhaustive),
            "cert_type": (("exhaustive_pass" if exhaustive else "sampled_pass")
                          if passed else "failed"),
            "samples": samples, "idx_range": rng,
            "complexities": cxs,
            "domain_sha256": (
                domain_hasher.hexdigest()
                if exhaustive and domain_complete else None
            ),
            "certified": passed,
            "failures": failures}


def _require_current_policy(expected_sha256, verifier, context):
    current_sha256 = cert_policy.current_policy_sha256(verifier)
    if current_sha256 != expected_sha256:
        raise SystemExit(
            "ERROR: admission policy/toolchain changed " + context + "; "
            "refusing to reuse or publish a mixed-policy certificate"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=len(ALL_FAMILIES))
    ap.add_argument("--samples", type=int, default=200, help="idx points per complexity tier")
    ap.add_argument(
        "--range",
        type=int,
        default=100000,
        help=(
            "inclusive maximum per-family local index; must cover the largest "
            "generation_provenance.local_index in the bulk output"
        ),
    )
    ap.add_argument(
        "--exhaustive",
        action="store_true",
        help="verify every idx from 0 through --range; required for bulk-conversion trust",
    )
    ap.add_argument("--out", default="/tmp/cert")
    args = ap.parse_args()
    if args.start < 0 or args.end < args.start:
        ap.error("--start must be non-negative and --end must be >= --start")
    if args.samples <= 0:
        ap.error("--samples must be positive")
    if args.range < 0:
        ap.error("--range must be non-negative")
    os.makedirs(args.out, exist_ok=True)
    verifier = cert_policy.build_certification_verifier()
    if args.exhaustive:
        try:
            cert_policy.validate_exhaustive_environment(verifier)
        except RuntimeError as exc:
            ap.error(str(exc))
    policy_sha256 = cert_policy.current_policy_sha256(verifier)
    end = min(args.end, len(ALL_FAMILIES))
    for fidx in range(args.start, end):
        _require_current_policy(policy_sha256, verifier, "before family certification")
        name = ALL_FAMILIES[fidx].__name__
        path = os.path.join(args.out, f"cert_{fidx:03d}_{name}.json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as existing_file:
                    existing = json.load(existing_file)
            except (OSError, ValueError):
                existing = None
            if _is_current_exhaustive_pass(
                existing, fidx, name, args.range, policy_sha256
            ):
                _require_current_policy(
                    policy_sha256, verifier, "while checking a resumable certificate"
                )
                print(f"[{fidx:03d}] {name}: current exhaustive pass (skipped)", flush=True)
                continue
            print(f"[{fidx:03d}] {name}: recomputing stale/non-trusted certificate", flush=True)
        result = certify_family(
            verifier,
            fidx,
            args.samples,
            args.range,
            exhaustive=args.exhaustive,
            policy_sha256=policy_sha256,
        )
        _require_current_policy(policy_sha256, verifier, "during certification")
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(result, f)
            _require_current_policy(
                policy_sha256, verifier, "immediately before certificate publication"
            )
            os.replace(tmp, path)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        flag = (
            "CERTIFIED (exhaustive)"
            if result["certified"] and result["exhaustive"]
            else "SAMPLED PASS (not trusted)"
            if result["certified"]
            else f"FLAGGED ({result['admitted']}/{result['checked']})"
        )
        print(f"[{fidx:03d}] {name}: {flag}", flush=True)
    _require_current_policy(policy_sha256, verifier, "before certification exit")


if __name__ == "__main__":
    main()
