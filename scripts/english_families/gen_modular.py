#!/usr/bin/env python3
"""gcd / lcm / remainder / modular inverse / power-mod with worked steps. Usage: gen_modular.py OUTDIR [train=600] [eval=120]. Eval: larger numbers and modular inverse / powers."""
import json, os, random, sys, hashlib
def euclid(a, b):
    st = []
    while b: st.append(f"{a} = {a // b} x {b} + {a % b}"); a, b = b, a % b
    return a, st
def make(rng, ev):
    t = rng.choice(["gcd", "lcm", "rem", "inv", "pow"] if ev else ["gcd", "lcm", "rem"]); hi = 900 if ev else 99
    if t in ("gcd", "lcm"):
        g = rng.randint(2, 12); a = g * rng.randint(2, hi // g); b = g * rng.randint(2, hi // g)
        if a == b: return None
        x, y = max(a, b), min(a, b); d, st = euclid(x, y)
        if t == "gcd": prompt = f"What is the greatest common divisor of {a} and {b}?"; ans = str(d); just = "Euclid: " + "; ".join(st) + f". The last non-zero remainder is {d}."
        else: l = a * b // d; prompt = f"What is the least common multiple of {a} and {b}?"; ans = str(l); just = "Euclid: " + "; ".join(st) + f". gcd = {d}; lcm = {a} x {b} / {d} = {l}."
    elif t == "rem":
        a = rng.randint(10, hi * 10); b = rng.randint(3, 40); prompt = f"What is the remainder when {a} is divided by {b}?"; ans = str(a % b); just = f"{a} = {a // b} x {b} + {a % b}."
    elif t == "inv":
        m = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]); a = rng.randint(2, m - 1); inv = next(x for x in range(1, m) if a * x % m == 1)
        prompt = f"Find the modular inverse of {a} modulo {m}, that is the number x between 1 and {m - 1} with {a}x leaving remainder 1 when divided by {m}."; ans = str(inv); just = f"{a} x {inv} = {a * inv} = {a * inv // m} x {m} + 1, so x = {inv}."
    else:
        b = rng.randint(2, 12); e = rng.randint(3, 20); m = rng.choice([7, 11, 13, 17, 19, 23]); steps = []; v = 1
        for i in range(1, e + 1): v = v * b % m; steps.append(f"{b}^{i} mod {m} = {v}")
        prompt = f"What is {b} raised to the power {e}, taken modulo {m}?"; ans = str(v); just = "Multiply step by step, reducing each time: " + "; ".join(steps) + f". Result: {v}."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "modular_arith", "domain": "modular_arith"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r and r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261820, tn, False, seen)), ("eval.jsonl", build(20261821, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
