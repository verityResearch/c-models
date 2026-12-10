"""Deterministic split tools for think-* datasets (D-20261002-139 follow-up; no model, no network).

  holdout_split(rows, group_of, category_of, frac, seed)  -> (train, val)
      Holds out WHOLE groups (e.g. canonical form / contract id) so val shares no group with train; picks groups round-robin
      across categories so every category with >= 2 groups is represented in val when frac allows. Same input + seed -> same split.
  interleave_by_category(rows, category_of, seed)          -> rows
      Category round-robin order so `--limit N` of a scorer stays stratified (N rows = N distinct categories until exhausted).
  one_per_category(rows, category_of, seed)                -> rows   (a wide eval: first row of each category, interleaved)
CLI:  split_tools.py split IN.jsonl --group-key K --category-key C --frac 0.025 --seed 1 --train OUT --val OUT
      split_tools.py wide  IN.jsonl --category-key C --out OUT"""
import argparse, collections, hashlib, json, random, sys


def _rng(seed, salt=""):
    return random.Random(int(hashlib.sha256(f"{seed}|{salt}".encode()).hexdigest()[:16], 16))


def holdout_split(rows, group_of, category_of, frac=0.025, seed=1):
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(group_of(r), []).append(r)
    by_cat = collections.defaultdict(list)
    for g, rs in groups.items():
        by_cat[category_of(rs[0])].append(g)
    target = max(1, round(len(rows) * frac))
    rng = _rng(seed, "split")
    order = sorted(by_cat)
    for c in order:
        by_cat[c] = sorted(by_cat[c], key=lambda g: hashlib.sha256(f"{seed}|{g}".encode()).hexdigest())
    taken, held, n = set(), [], 0
    while n < target:
        progressed = False
        for c in order:
            pool = [g for g in by_cat[c] if g not in taken]
            if len(pool) < 2:      # never hold out a category's only group: train must keep every category
                continue
            g = pool[0]; taken.add(g); held.append(g); n += len(groups[g]); progressed = True
            if n >= target: break
        if not progressed: break
    val = [r for g in held for r in groups[g]]
    train = [r for g, rs in groups.items() if g not in taken for r in rs]
    return train, val


def interleave_by_category(rows, category_of, seed=1):
    by_cat = collections.OrderedDict()
    for r in rows:
        by_cat.setdefault(category_of(r), []).append(r)
    rng = _rng(seed, "interleave")
    cats = sorted(by_cat); rng.shuffle(cats)
    for c in cats: rng.shuffle(by_cat[c])
    out, i = [], 0
    while any(by_cat[c][i:i + 1] for c in cats):
        for c in cats:
            if i < len(by_cat[c]): out.append(by_cat[c][i])
        i += 1
    return out


def one_per_category(rows, category_of, seed=1):
    seen, first = set(), []
    for r in interleave_by_category(rows, category_of, seed):
        c = category_of(r)
        if c not in seen: seen.add(c); first.append(r)
    return first


def _load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def _dump(rows, p):
    open(p, "w").write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("inp"); s.add_argument("--group-key", required=True); s.add_argument("--category-key", required=True)
    s.add_argument("--frac", type=float, default=0.025); s.add_argument("--seed", type=int, default=1); s.add_argument("--train", required=True); s.add_argument("--val", required=True)
    w = sub.add_parser("wide"); w.add_argument("inp"); w.add_argument("--category-key", required=True); w.add_argument("--seed", type=int, default=1); w.add_argument("--out", required=True)
    a = ap.parse_args(argv); rows = _load(a.inp)
    if a.cmd == "split":
        tr, va = holdout_split(rows, lambda r: r[a.group_key], lambda r: r[a.category_key], a.frac, a.seed)
        _dump(tr, a.train); _dump(va, a.val)
        print(json.dumps({"train": len(tr), "val": len(va), "val_groups": len({r[a.group_key] for r in va}), "val_categories": len({r[a.category_key] for r in va}),
                          "train_categories": len({r[a.category_key] for r in tr})}))
    else:
        out = one_per_category(rows, lambda r: r[a.category_key], a.seed); _dump(out, a.out)
        print(json.dumps({"rows": len(out), "categories": len({r[a.category_key] for r in out})}))


if __name__ == "__main__":
    main()
