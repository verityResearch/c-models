#!/usr/bin/env python3
"""8-bit register operations with exact binary answers. Usage: gen_bitops.py OUTDIR [train=600] [eval=120]. Generator works on bit strings; eval uses rotates/arithmetic shifts and longer chains."""
import json, os, random, sys, hashlib
def b(v): return format(v & 255, "08b")
def make(rng, ev):
    v = rng.randrange(256); cur = [int(c) for c in b(v)]; steps = []; log = [f"start: {''.join(map(str, cur))}"]
    kinds = ["not", "and", "or", "xor", "shl", "shr"] + (["rotl", "rotr"] if ev else [])
    for _ in range(rng.randint(4, 6) if ev else rng.randint(2, 4)):
        k = rng.choice(kinds)
        if k == "not": cur = [1 - x for x in cur]; tx = "invert every bit"
        elif k in ("and", "or", "xor"):
            m = rng.randrange(256); mb = [int(c) for c in b(m)]
            cur = [(x & y) if k == "and" else (x | y) if k == "or" else (x ^ y) for x, y in zip(cur, mb)]; tx = f"{k.upper()} with {b(m)}"
        elif k in ("shl", "shr"):
            n = rng.randint(1, 3); cur = (cur[n:] + [0] * n) if k == "shl" else ([0] * n + cur[:8 - n]); tx = f"shift {'left' if k == 'shl' else 'right'} by {n} (zeros fill in, bits shifted out are lost)"
        elif k == "rotl": cur = cur[1:] + cur[:1]; tx = "rotate left by 1 (the leftmost bit wraps around to the right end)"
        else: cur = cur[-1:] + cur[:-1]; tx = "rotate right by 1 (the rightmost bit wraps around to the left end)"
        steps.append(tx); log.append(f"{len(steps)}. {tx}: {''.join(map(str, cur))}")
    prompt = f"An 8-bit register holds {b(v)}. Apply, in order: " + "; ".join(steps) + ". What does the register hold at the end? Answer with exactly 8 binary digits."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": "".join(map(str, cur)), "justification": "\n".join(log), "family": "bitops_8", "domain": "bitops_8"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261700, tn, False, seen)), ("eval.jsonl", build(20261701, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
