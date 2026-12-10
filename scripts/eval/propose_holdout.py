#!/usr/bin/env python3
"""DRY-RUN proposal for a fresh held-out slice over training categories that currently have no held-out rows (D-20261002-140 follow-up).
Reads a training JSONL and writes a manifest only; it never modifies the corpus. Rows are chosen deterministically (sha order) per category,
one row per distinct normalised user turn, and every training row sharing a held-out row's normalised prompt is listed as `drop_from_train` so
the eval stays contamination-free if the owner approves.

  propose_holdout.py TRAIN.jsonl --covered-cats cats.json --out manifest.json [--frac 0.03] [--min-rows 8] [--min-k 2] [--max-k 8]
plan per category with n rows: k = 0 if n < min_rows else clamp(round(frac*n), min_k, max_k)."""
import argparse, collections, hashlib, json, re


def norm(t): return re.sub(r"\s+", " ", t).strip().lower()


def user_turn(r):
    return next((m["content"] for m in reversed(r["messages"][:r["target_turn_indices"][0]]) if m["role"] == "user"), "")


_ANS = re.compile(r"^(?:Answer|Verdict|Final):\s*(\S.*)$", re.M)


def has_gold(r):
    """True when the row's final assistant turn carries an extractable gold: an `Answer|Verdict|Final:` line after </think>.
    A held-out row without one cannot become a scored eval/val row (agent, 2026-10-15: 149 of the first 370 picks)."""
    try:
        post = r["messages"][r["target_turn_indices"][-1]]["content"].split("</think>", 1)[-1]
    except (KeyError, IndexError):
        return False
    return bool(_ANS.search(post))


def propose(rows, covered, frac=0.03, min_rows=8, min_k=2, max_k=8, seed=1, require_gold=False):
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    prompts = collections.defaultdict(list)
    for r in rows:
        prompts[hashlib.sha256(norm(user_turn(r)).encode()).hexdigest()].append(r["id"])
    plan, picked, drop, skipped = {}, [], set(), {}
    for cat in sorted(by_cat):
        if cat in covered: continue
        rs = by_cat[cat]; n = len(rs)
        if n < min_rows: skipped[cat] = n; continue
        k = max(min_k, min(max_k, round(frac * n)))
        if require_gold:
            gold_rows = [r for r in rs if has_gold(r)]
            if len(gold_rows) < k: skipped[cat] = f"{len(gold_rows)} rows with an extractable gold of {n}"; continue
            rs = gold_rows
        order = sorted(rs, key=lambda r: hashlib.sha256(f"{seed}|{r['id']}".encode()).hexdigest())
        seen, take = set(), []
        for r in order:
            h = hashlib.sha256(norm(user_turn(r)).encode()).hexdigest()
            if h in seen: continue
            seen.add(h); take.append(r)
            if len(take) == k: break
        plan[cat] = {"train_rows": n, "hold_out": len(take), "ids": [r["id"] for r in take]}
        for r in take:
            picked.append(r["id"])
            drop.update(prompts[hashlib.sha256(norm(user_turn(r)).encode()).hexdigest()])
    return {"categories_total": len(by_cat), "categories_covered_already": len(covered & set(by_cat)), "categories_proposed": len(plan),
            "categories_skipped_too_small": skipped, "hold_out_rows": len(picked), "drop_from_train_rows": len(drop),
            "train_rows": len(rows), "train_fraction_removed": round(len(drop) / len(rows), 5), "plan": plan, "drop_from_train": sorted(drop)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("train"); ap.add_argument("--covered-cats", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--frac", type=float, default=0.03); ap.add_argument("--min-rows", type=int, default=8)
    ap.add_argument("--min-k", type=int, default=2); ap.add_argument("--max-k", type=int, default=8); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--require-gold", action="store_true", help="only pick rows whose target carries an Answer/Verdict/Final line (extractable gold)")
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.train) if l.strip()]
    m = propose(rows, set(json.load(open(a.covered_cats))), a.frac, a.min_rows, a.min_k, a.max_k, a.seed, a.require_gold)
    json.dump(m, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in m.items() if k not in ("plan", "drop_from_train", "categories_skipped_too_small")} | {"skipped_small": len(m["categories_skipped_too_small"])}))


if __name__ == "__main__":
    main()
