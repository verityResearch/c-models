#!/usr/bin/env python3
"""Run-length encoding and decoding. Usage: gen_rle.py OUTDIR [train=600] [eval=120]. Eval: longer strings, 3-letter alphabet shuffles, multi-digit counts."""
import json, os, random, sys, hashlib
def enc(s):
    out = []; i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        out.append((s[i], j - i)); i = j
    return out
def make(rng, ev):
    t = rng.choice(["enc", "dec", "count"])
    letters = "abcxyz" if ev else "abcde"; maxrun = 12 if ev else 5
    runs = []
    for _ in range(rng.randint(4, 8) if ev else rng.randint(2, 5)):
        c = rng.choice([x for x in letters if not runs or x != runs[-1][0]]); runs.append((c, rng.randint(1, maxrun)))
    s = "".join(c * n for c, n in runs); e = "".join(f"{n}{c}" for c, n in runs)
    if t == "enc": prompt = f"Run-length encode the string {s} (write each run as its length followed by the letter, e.g. 3a for aaa)."; ans = e; just = "Runs: " + ", ".join(f"{c}x{n}" for c, n in runs) + f". Encoded: {e}."
    elif t == "dec": prompt = f"Decode the run-length string {e} (each run is a length followed by a letter). Give the decoded string."; ans = s; just = "Runs: " + ", ".join(f"{n}x{c}" for c, n in runs) + f". Decoded: {s}."
    else:
        c = rng.choice(sorted({c for c, _ in runs})); tot = sum(n for cc, n in runs if cc == c)
        prompt = f"The run-length string {e} encodes a word (each run is a length followed by a letter). How many times does the letter {c} appear in the decoded word? Answer with a number."; ans = str(tot)
        just = "Runs: " + ", ".join(f"{n}x{cc}" for cc, n in runs) + f". Runs of {c}: " + (" + ".join(str(n) for cc, n in runs if cc == c)) + f" = {tot}."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "run_length", "domain": "run_length"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261720, tn, False, seen)), ("eval.jsonl", build(20261721, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
