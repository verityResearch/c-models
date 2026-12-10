#!/usr/bin/env python3
"""Roman numeral conversion and arithmetic. Usage: gen_roman.py OUTDIR [train=600] [eval=120]. Eval: larger numbers (up to 3999) and sums/differences."""
import json, os, random, sys, hashlib
PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
def to_roman(n):
    out = []; parts = []
    for v, s in PAIRS:
        while n >= v: n -= v; out.append(s); parts.append(f"{v}={s}")
    return "".join(out), parts
def make(rng, ev):
    t = rng.choice(["to", "from", "sum", "diff"] if ev else ["to", "from"]); hi = 3999 if ev else 399
    if t == "to":
        n = rng.randint(1, hi); r, parts = to_roman(n); prompt = f"Write {n} as a Roman numeral using standard subtractive notation."; ans = r
        just = f"Greedy from largest symbol: {' + '.join(parts)} = {n}. Result: {r}."
    elif t == "from":
        n = rng.randint(1, hi); r, parts = to_roman(n); prompt = f"What number does the Roman numeral {r} stand for? Answer with a number."; ans = str(n)
        just = f"{r} splits into {', '.join(parts)}; they add up to {n}."
    elif t == "sum":
        a = rng.randint(1, 1900); c = rng.randint(1, 1900); ra, _ = to_roman(a); rc, _ = to_roman(c); r, parts = to_roman(a + c)
        prompt = f"Add the Roman numerals {ra} and {rc}. Give the result as a Roman numeral in standard form."; ans = r
        just = f"{ra} = {a}, {rc} = {c}; {a} + {c} = {a + c} = {r}."
    else:
        a = rng.randint(200, 3999); c = rng.randint(1, a - 1); ra, _ = to_roman(a); rc, _ = to_roman(c); r, parts = to_roman(a - c)
        prompt = f"Subtract the Roman numeral {rc} from {ra}. Give the result as a Roman numeral in standard form."; ans = r
        just = f"{ra} = {a}, {rc} = {c}; {a} - {c} = {a - c} = {r}."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "roman_numerals", "domain": "roman_numerals"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261710, tn, False, seen)), ("eval.jsonl", build(20261711, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
