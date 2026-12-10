#!/usr/bin/env python3
"""Cross-corpus dedupe of a judge selection before any inference (D-20261002-59, "dedupe before inference, always").

Reads the strict-admitted inventory and a selection id list and checks every selected row against the cmSamples strict_c
samples already filed:
  * exact: same `domain_content_key` -> dropped (already owner-accepted; judging it again only spends tokens);
  * structure: same c-structure-v2 key as at least `--per-structure` filed samples -> dropped (the 5-per-structure quota
    counts what is already filed);
  * near-duplicate: 5-word shingle Jaccard >= 0.8 on the v2-normalised code against a filed sample -> kept but moved to the
    END of the queue (report-first, nothing silently lost).
Within the selection the exact key and the per-structure quota are enforced too. Writes the new selection plus a receipt
with counts, id lists and the input/output hashes.

    python3 scripts/dedupe_judge_selection.py --inventory inv.json --selection ids.json --cmsamples <checkout> --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_structure_dedupe as cs  # noqa: E402
from frontier_acceptance import domain_content_key  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def filed_candidates(cmsamples: Path):
    out = []
    for path in glob.glob(str(cmsamples / "samples" / "strict_c" / "*" / "*.asc")):
        m = re.search(r"\n\n(\{.*\})\n-----BEGIN PGP SIGNATURE", Path(path).read_text(), re.S)
        out.append(json.loads(m.group(1))["candidate"])
    return out


def shingles(candidate: dict) -> set:
    words = cs.normalize(candidate.get("code", ""), cs.KEY_VERSION).split(" ")
    return {" ".join(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def dedupe(rows, filed, per_structure=5, threshold=0.8):
    exact_filed = {domain_content_key({"domain": "strict_c", "candidate": c}) for c in filed}
    structure_filed = collections.Counter(cs.structure_key(c) for c in filed)
    index = collections.defaultdict(list)
    filed_sh = [shingles(c) for c in filed]
    for j, s in enumerate(filed_sh):
        for g in s:
            index[g].append(j)
    seen_exact, taken, keep, drop_exact, drop_structure, defer = set(), collections.Counter(), [], [], [], []
    for row in rows:
        key = domain_content_key(row)
        skey = cs.structure_key(row["candidate"])
        if key in exact_filed or key in seen_exact:
            drop_exact.append(row["id"])
            continue
        if structure_filed[skey] + taken[skey] >= per_structure:
            drop_structure.append(row["id"])
            continue
        seen_exact.add(key)
        taken[skey] += 1
        s = shingles(row["candidate"])
        votes = collections.Counter(j for g in list(s)[:40] for j in index.get(g, [])[:200])
        near = any(len(s & filed_sh[j]) / max(1, len(s | filed_sh[j])) >= threshold for j, _ in votes.most_common(5))
        (defer if near else keep).append(row["id"])
    return keep, defer, drop_exact, drop_structure


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--cmsamples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-structure", type=int, default=5)
    a = ap.parse_args(argv)
    inv = {r["id"]: r for r in json.loads(a.inventory.read_text())["rows"]}
    ids = json.loads(a.selection.read_text())
    rows = [inv[i] for i in ids if i in inv]
    filed = filed_candidates(a.cmsamples)
    keep, defer, drop_exact, drop_structure = dedupe(rows, filed, a.per_structure)
    out_ids = keep + defer
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "selection.json").write_text(json.dumps(out_ids))
    receipt = {"rule": "dedupe before inference (D-20261002-59)", "structure_key_version": cs.KEY_VERSION,
               "per_structure": a.per_structure, "filed_strict_c_samples": len(filed),
               "input_ids": len(ids), "input_found_in_inventory": len(rows), "kept_first": len(keep), "deferred_near_duplicates": len(defer),
               "dropped_exact": len(drop_exact), "dropped_structure_quota": len(drop_structure), "output_ids": len(out_ids),
               "input_sha256": sha(a.selection.read_bytes()), "output_sha256": sha((a.out / "selection.json").read_bytes()),
               "inventory_sha256": sha(a.inventory.read_bytes()),
               "dropped_exact_ids": drop_exact, "dropped_structure_ids": drop_structure, "deferred_ids": defer}
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in receipt.items() if not k.endswith("_ids")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
