#!/usr/bin/env python3
"""Number base conversion with exact answers (manual digit algorithms in the trace). Usage: gen_baseconv.py OUTDIR [train=600] [eval=120]. Eval: bigger numbers and base 16/8/3 mixes."""
import json, os, random, sys, hashlib
D = "0123456789ABCDEF"
def to_base(n, b):
    if n == 0: return "0", ["0 = 0"]
    out = []; steps = []
    while n: out.append(D[n % b]); steps.append(f"{n} = {n // b} x {b} + {n % b}"); n //= b
    return "".join(reversed(out)), steps
def make(rng, ev):
    bases = [2, 8, 16, 3, 5] if ev else [2, 8, 16]; hi = 5000 if ev else 255
    t = rng.choice(["to", "from", "between"])
    if t == "to":
        b = rng.choice(bases); n = rng.randint(2, hi); s, st = to_base(n, b); prompt = f"Write the decimal number {n} in base {b}."; ans = s
        just = "Repeated division by " + str(b) + " (remainders read from last to first): " + "; ".join(st) + f". Result: {s}."
    elif t == "from":
        b = rng.choice(bases); n = rng.randint(2, hi); s, _ = to_base(n, b); prompt = f"What is the decimal value of {s} written in base {b}? Answer with a number."; ans = str(n)
        terms = [f"{D.index(c)}x{b}^{len(s) - 1 - i}" for i, c in enumerate(s)]; just = f"Positional value: {' + '.join(terms)} = {n}."
    else:
        b1, b2 = rng.sample(bases, 2); n = rng.randint(2, hi); s1, _ = to_base(n, b1); s2, st = to_base(n, b2)
        prompt = f"Convert {s1} from base {b1} to base {b2}."; ans = s2
        just = f"{s1} in base {b1} is {n} in decimal. Dividing {n} repeatedly by {b2}: " + "; ".join(st) + f". Result: {s2}."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "base_conversion", "domain": "base_conversion"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261800, tn, False, seen)), ("eval.jsonl", build(20261801, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
