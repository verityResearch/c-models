#!/usr/bin/env python3
"""Deterministic category-balanced subset of a think dataset (D-20261002-150, English recipe experiment B2).

    python3 scripts/think_subset.py --in DATASET/english/train.jsonl --out NEW_DATASET --per-category 48 [--categories a,b,c] [--seed 1]

Takes up to `per-category` rows per category (all of them when a category has fewer), in hash order sha256(seed|id), writes
NEW_DATASET/english/train.jsonl (dataset-row layout, sorted by id) and manifest.json (schema think-select/1, derived_from, parent
train sha256, policy, per-category counts, train sha256). Output is a strict subset of the input; the script aborts if not."""
import argparse, collections, hashlib, json, sys
from pathlib import Path


def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def subset(rows, per_category, categories=None, seed=1):
    by = collections.defaultdict(list)
    for r in rows:
        if categories is None or r["category"] in categories:
            by[r["category"]].append(r)
    out = []
    for c in sorted(by):
        out.extend(sorted(by[c], key=lambda r: sha(f"{seed}|{r['id']}"))[:per_category])
    ids = {r["id"] for r in out}
    assert len(ids) == len(out) and ids <= {r["id"] for r in rows}, "not a strict subset"
    return sorted(out, key=lambda r: r["id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-category", type=int, required=True); ap.add_argument("--categories", default=None)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    body = a.inp.read_bytes()
    rows = [json.loads(l) for l in body.decode().splitlines() if l.strip()]
    cats = set(a.categories.split(",")) if a.categories else None
    out = subset(rows, a.per_category, cats, a.seed)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in out)
    (a.out / "english").mkdir(parents=True, exist_ok=True)
    (a.out / "english" / "train.jsonl").write_text(text)
    cnt = collections.Counter(r["category"] for r in out)
    man = {"schema": "think-select/1", "derived_from": a.inp.parent.parent.name, "parent_train_sha256": hashlib.sha256(body).hexdigest(),
           "policy": {"per_category": a.per_category, "categories": sorted(cats) if cats else "all", "order": "sha256(seed|id)", "seed": a.seed, "note": a.note},
           "domains": {"english": {"rows": len(out), "train_sha256": hashlib.sha256(text.encode()).hexdigest()}}, "categories": dict(sorted(cnt.items()))}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"rows": len(out), "categories": len(cnt), "train_sha256": man["domains"]["english"]["train_sha256"]}))


if __name__ == "__main__":
    sys.exit(main())
