#!/usr/bin/env python3
"""File trace-v2 smart_contract rows and revoke the v1 summary-think rows they replace (D-20261002-133 + addendum 1).

    python3 scripts/cmsamples_trace_supersede.py --repo ~/cmSamples --key FPR [--dry-run]

Steps (all gated, in order):
  1. only trace dirs with a `recheck_bad.json` (scripts/verifiers/sc_trace_recheck.py: re-execution reproduces trace_steps AND
     answer, structural invariants hold) are filed; dirs without one are skipped (counted), ids listed in it are excluded.
  2. merge trace dirs -> one category per theme (`srctrace-<theme>`, `-sN` shard and `-trace[N]` suffix stripped), dedupe on
     (runtime, selector, prompt-before-SOURCE), write per-category train/eval + SHA256SUMS.
  3. english_train_to_dump.py --domain smart_contract, then cmsamples_catalog.py --incremental --quick-verify.
  4. for each v2 category present in the catalogue, revoke the v1 `srcexec-*` categories it replaces (V1_OF below) via
     cmsamples_unfile.py (payloads stay in git history; summary.json records count, reason, sample_ids).
  5. write catalog/supersede/srcexec-<v2>.map.jsonl (v1 category + revoked v1 sample_id -> v2 category) and commit.
Nothing is revoked unless that family's v2 rows are already in the catalogue. The autofile timer pushes the commit."""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.path.expanduser("~/cmqwen-families-new"))
MERGED = ROOT / "coop-sc-trace-merged"

# v2 category (after `srctrace-`) -> v1 `srcexec-` categories it replaces. Matched by theme; reviewed by hand.
V1_OF = {
    "arith": ["arith", "loops"], "bitwise-fold": ["bitwise"], "gcd-lcm": ["gcd-lcm-array", "gcd-inverse"],
    "int-sqrt": ["int-sqrt"], "pow-squaring": ["pow-squaring"], "modexp": ["modexp"], "factorial-mod": ["factorial-mod"],
    "collatz-steps": ["collatz-steps"], "fibonacci": ["fib-matrix"], "horner-eval": ["horner-poly"],
    "array-reduce": ["array-reduce"], "digit-sum": ["digits-base", "digital-root"],
    "running-checksum": ["running-checksum"], "kadane": ["kadane-maxsub"], "sieve-count": ["sieve-prime-count"],
    "euclid-coeffs": ["extended-euclid", "bezout-identity"],
    "erc20-balances": ["erc20-balances"], "staking-rewards": ["staking-rewards"], "vesting-schedule": ["vesting-schedule"],
    "voting-tally": ["voting-tally"], "escrow-deposit": ["escrow-deposit"], "counter-accumulator": ["counter-accumulator"],
    "state-machine-steps": ["state-machine-steps"], "ring-buffer": ["ring-buffer"], "heap-pq": ["heap-pq"],
    "bonding-curve": ["bonding-curve"], "amm-swap": ["amm-swap"], "lending-health": ["lending-health"],
    "merkle-proof": ["merkle-proof"], "hashing-chains": ["hashing-chains"], "linked-list": ["linked-list"],
    "fee-on-transfer": ["fee-on-transfer"],
    "allowance-spend": ["allowance-spend"], "payment-splitter": ["payment-splitter"], "auction-highbid": ["auction-highbid"],
    "dutch-auction-price": ["dutch-auction-price"], "timelock-queue": ["timelock-queue"], "rate-limiter": ["rate-limiter"],
    "snapshot-balances": ["snapshot-balances"], "streaming-payment": ["streaming-payment"],
    "multisig-threshold": ["multisig-threshold"], "nonce-replay": ["nonce-replay"], "role-hierarchy": ["role-hierarchy"],
    "registry-mapping": ["registry-mapping"], "pausable-guard": ["pausable-guard"], "enumerable-set": ["enumerable-set"],
    "stack-queue": ["stack-queue"], "bounded-array-push": ["bounded-array-push"],
    "muldiv": ["muldiv"],
}


def category_of(theme_dir: str) -> str:
    t = re.sub(r"-s\d+$", "", theme_dir)
    t = re.sub(r"-trace\d*$", "", t)
    return "srctrace-" + t


def diversity(by_cat):
    """Per-category diversity of the TRAIN rows: distinct call skeletons, distinct contracts, answer entropy, trivial share."""
    import math
    out = {}
    for cat, parts in sorted(by_cat.items()):
        rows = parts["train"]
        if not rows:
            continue
        skel = set()
        for r in rows:
            setup = re.findall(r"^\s+- (\S+) with args", r["prompt"], re.M)
            skel.add(tuple(setup) + ("=>" + r["oracle"]["call_sig"],))
        ans = collections.Counter(r["answer"] for r in rows)
        n = len(rows)
        ent = -sum(c / n * math.log2(c / n) for c in ans.values())
        zero, one = "0x" + "0" * 64, "0x" + "0" * 63 + "1"
        triv = sum(ans.get(k, 0) for k in (zero, one, "reverts", "succeeds")) / n
        out[cat] = {"train_rows": n, "skeletons": len(skel), "contracts": len({r["oracle"]["runtime_sha256"] for r in rows}),
                    "answer_entropy_bits": round(ent, 2), "trivial_answer_share": round(triv, 3),
                    "top_answer_share": round(ans.most_common(1)[0][1] / n, 3),
                    "below_gate": bool(len(skel) < 6 or ent < 3.0)}
    return out


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))[:200]}\n{(r.stdout + r.stderr)[-800:]}")
    return r.stdout


def collect():
    by_cat = collections.defaultdict(lambda: {"train": [], "eval": []})
    seen, stats = set(), {"dirs": 0, "rows": 0, "excluded_bad": 0, "dup": 0}
    for d in sorted(glob.glob(str(ROOT / "coop-sc-trace-*" / "*"))):
        d = Path(d)
        if not (d / "specs.jsonl").exists() or d.parent.name == "coop-sc-trace-merged":
            continue
        rb = d / "recheck_bad.json"
        if not rb.exists():   # unverified (e.g. a round still in flight): never filed, waits for the next batch
            stats["skipped_unchecked_dirs"] = stats.get("skipped_unchecked_dirs", 0) + 1
            continue
        bad = {b["id"] for b in json.loads(rb.read_text())}
        stats["dirs"] += 1
        cat = category_of(d.name)
        for sp in ("train", "eval"):
            f = d / f"{sp}.jsonl"
            if not f.exists():
                continue
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                stats["rows"] += 1
                if r["id"] in bad:
                    stats["excluded_bad"] += 1
                    continue
                ident = (r["oracle"]["runtime_sha256"], r["oracle"]["call_selector"], r["prompt"].split("SOURCE")[0])
                if ident in seen:
                    stats["dup"] += 1
                    continue
                seen.add(ident)
                r["family"] = cat
                by_cat[cat][sp].append(r)
    return by_cat, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    by_cat, stats = collect()
    for cat in by_cat:
        if re.search(r"-\d+$", cat):
            raise SystemExit(f"category {cat} ends in -N, dump builder would strip it")
    print(json.dumps({"collected": stats, "categories": len(by_cat),
                      "train": sum(len(v["train"]) for v in by_cat.values()), "eval": sum(len(v["eval"]) for v in by_cat.values())}))
    if a.dry_run:
        return 0

    import shutil
    shutil.rmtree(MERGED, ignore_errors=True)
    for cat, parts in by_cat.items():
        d = MERGED / cat
        d.mkdir(parents=True, exist_ok=True)
        for sp in ("train", "eval"):
            (d / f"{sp}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in parts[sp]))
        (d / "SHA256SUMS").write_text(run(["sha256sum", "train.jsonl", "eval.jsonl"], cwd=d))
    dump = Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp" / "trace-v2.dump"
    run([sys.executable, str(HERE / "english_train_to_dump.py"), "--root", str(MERGED), "--dirs", *sorted(by_cat),
         "--domain", "smart_contract", "--out", str(dump)])

    env = dict(os.environ)
    env.setdefault("CMSAMPLES_SIGN_HOMES", ":".join(sorted(glob.glob(os.path.expanduser("~/gnupg-sign-*")))))   # an explicit caller setting wins (e.g. only the unlocked default home)
    subprocess.run(["systemctl", "--user", "stop", "cmsamples-autofile.timer"], capture_output=True)
    try:
        out = run([sys.executable, str(HERE / "cmsamples_catalog.py"), "--repo", str(a.repo), "--key", a.key,
                   "--accepted-corpus", str(dump), "--incremental", "--quick-verify"], env=env)
        print("filed:", out.strip()[-300:])

        cat_path = a.repo / "catalog" / "catalog.jsonl"
        rows = [json.loads(l) for l in cat_path.read_text().splitlines()]
        have_v2 = collections.Counter(r["category"] for r in rows if r["domain"] == "smart_contract" and r["category"].startswith("srctrace-"))
        v1_cats = {r["category"][len("srcexec-"):] for r in rows if r["domain"] == "smart_contract" and r["category"].startswith("srcexec-")}
        v1_of = dict(V1_OF)
        for c in have_v2:     # a v2 theme named exactly like a still-filed v1 category replaces that category
            t = c[len("srctrace-"):]
            if t not in v1_of and t in v1_cats:
                v1_of[t] = [t]
        revoke_paths, maps = [], {}
        for r in rows:
            if r["domain"] != "smart_contract" or not r["category"].startswith("srcexec-"):
                continue
            v1 = r["category"][len("srcexec-"):]
            for v2, v1s in v1_of.items():
                if v1 in v1s and have_v2.get("srctrace-" + v2, 0) > 0:
                    revoke_paths.append(r["path"])
                    maps.setdefault(v2, []).append({"v1_category": r["category"], "v1_sample_id": r["sample_id"],
                                                    "v2_category": "srctrace-" + v2, "v2_rows": have_v2["srctrace-" + v2]})
        unmapped = sorted(c for c in have_v2 if c[len("srctrace-"):] not in maps)
        if unmapped:
            print(f"note: {len(unmapped)} v2 categories replaced no v1 rows this batch: {unmapped[:12]}{' ...' if len(unmapped) > 12 else ''}")
        print(f"revoking {len(revoke_paths)} v1 rows across {len(maps)} v2 families")
        if revoke_paths:
            pf = Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp" / "trace-v2.revoke.txt"
            pf.write_text("\n".join(revoke_paths) + "\n")
            reason = ("D-20261002-133 add.1: trace-v2 (EVM execution-trace think) replaces the v1 summary-think row; "
                      "family-level map in catalog/supersede/srcexec-<family>.map.jsonl; payload retained in git history")
            print("unfile:", run([sys.executable, str(HERE / "cmsamples_unfile.py"), "--repo", str(a.repo), "--key", a.key,
                                  "--paths", str(pf), "--reason", reason], env=env).strip())
        sd = a.repo / "catalog" / "supersede"
        sd.mkdir(parents=True, exist_ok=True)
        for v2, ms in maps.items():
            (sd / f"srcexec-{v2}.map.jsonl").write_text("".join(json.dumps(m, sort_keys=True) + "\n" for m in sorted(ms, key=lambda m: m["v1_sample_id"])))

        div = diversity(by_cat)
        (sd / "trace-v2-diversity.json").write_text(json.dumps(div, indent=1, sort_keys=True) + "\n")
        below = sorted(c for c, d in div.items() if d["below_gate"])
        print(f"diversity: {len(div)} categories, {len(below)} below gate (skeletons<6 or entropy<3 bits); "
              f"median skeletons {sorted(d['skeletons'] for d in div.values())[len(div)//2]}, "
              f"median entropy {sorted(d['answer_entropy_bits'] for d in div.values())[len(div)//2]} bits")
        n_v2 = sum(have_v2.values())
        run(["git", "add", "-A"], cwd=a.repo)
        msg = (f"file {n_v2} trace-v2 smart_contract rows ({len(have_v2)} families, EVM execution-trace thinks) and revoke "
               f"{len(revoke_paths)} v1 summary-think rows they replace (D-20261002-133 addendum 1)")
        run(["git", "commit", "-q", "-m", msg + "\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"], cwd=a.repo)
        print("committed:", run(["git", "rev-parse", "--short", "HEAD"], cwd=a.repo).strip(), msg)
    finally:
        subprocess.run(["systemctl", "--user", "start", "cmsamples-autofile.timer"], capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
