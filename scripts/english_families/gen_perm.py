#!/usr/bin/env python3
"""Swap/rotate tracking in a row of labelled slots. Usage: gen_perm.py OUTDIR [train=600] [eval=120]. Eval: disjoint item words, more slots and more operations."""
import json, os, random, sys, hashlib
TW = "amber basil cedar dune ember fjord garnet hazel iris jade kelp lilac mango nettle onyx pearl".split()
EW = "agate birch cobalt dahlia elder fennel ginger heron indigo juniper kestrel laurel maple nutmeg opal poppy".split()
def make(rng, words, nslots, nops):
    items = rng.sample(words, nslots); row = items[:]; ops = []; texts = []
    for _ in range(nops):
        t = rng.choice(["swap", "swap", "rotl", "rotr", "rev"])
        if t == "swap":
            i, j = rng.sample(range(nslots), 2); row[i], row[j] = row[j], row[i]; texts.append(f"swap positions {i + 1} and {j + 1}")
        elif t == "rotl": row = row[1:] + row[:1]; texts.append("rotate the whole row one place left (the first item goes to the end)")
        elif t == "rotr": row = row[-1:] + row[:-1]; texts.append("rotate the whole row one place right (the last item goes to the front)")
        else: row = row[::-1]; texts.append("reverse the whole row")
    if rng.random() < 0.5:
        k = rng.randrange(nslots); q = f"Which item is in position {k + 1} at the end?"; ans = row[k]
    else:
        it = rng.choice(items); q = f"In which position is {it} at the end? Answer with a number."; ans = str(row.index(it) + 1)
    prompt = ("A row has " + str(nslots) + " slots, positions numbered from 1 on the left, holding in order: " + ", ".join(items) + ". Apply, in order: " + "; ".join(texts) + ". " + q)
    # justification: replay
    r2 = items[:]; log = []
    for tx in texts:
        if tx.startswith("swap"):
            i, j = [int(s) - 1 for s in tx.replace("swap positions ", "").split(" and ")]; r2[i], r2[j] = r2[j], r2[i]
        elif "left" in tx: r2 = r2[1:] + r2[:1]
        elif "right" in tx: r2 = r2[-1:] + r2[:-1]
        else: r2 = r2[::-1]
        log.append(f"{len(log) + 1}. {tx}: {', '.join(r2)}")
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": "\n".join(log), "family": "permutation_tracking", "domain": "permutation_tracking"}
def build(seed, words, n, lo, hi, olo, ohi, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, words, rng.randint(lo, hi), rng.randint(olo, ohi))
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261610, TW, tn, 4, 6, 3, 6, seen)), ("eval.jsonl", build(20261611, EW, en, 6, 8, 6, 9, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
