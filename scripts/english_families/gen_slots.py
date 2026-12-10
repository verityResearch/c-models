#!/usr/bin/env python3
"""Find the earliest common free slot / count overlaps among busy intervals. Usage: gen_slots.py OUTDIR [train=600] [eval=120]. Eval: more people, longer meetings."""
import json, os, random, sys, hashlib
def hm(m): return f"{m // 60:02d}:{m % 60:02d}"
def make(rng, ev):
    npeople = rng.randint(3, 4) if ev else rng.randint(2, 3); names = rng.sample("Ana Ben Cleo Dev Eli Fay Gus Hal".split(), npeople); busy = {}
    for nm in names:
        iv = []; t = 540
        for _ in range(rng.randint(2, 4)):
            s = t + rng.choice([0, 15, 30, 45, 60]); e = s + rng.choice([30, 45, 60, 90]); iv.append((s, e)); t = e
        busy[nm] = [x for x in iv if x[1] <= 1020]
    need = rng.choice([30, 45, 60, 90]) if ev else rng.choice([30, 45, 60])
    # earliest start in 15-minute grid within 09:00-17:00 where nobody is busy for [s, s+need)
    ans = None
    for s in range(540, 1020 - need + 1, 15):
        if all(not (s < e and b < s + need) for iv in busy.values() for b, e in iv): ans = s; break
    if ans is None: return None
    desc = " ".join(f"{nm} is busy " + ", ".join(f"{hm(b)}-{hm(e)}" for b, e in busy[nm]) + "." for nm in names)
    prompt = (f"{desc} A meeting of {need} minutes must be held between 09:00 and 17:00 and may only start on a quarter hour. "
              f"What is the earliest start time at which everyone is free for the whole meeting? Answer as HH:MM.")
    tried = []
    for s in range(540, ans + 1, 15):
        clash = [nm for nm in names if any(s < e and b < s + need for b, e in busy[nm])]
        tried.append(f"{hm(s)}: " + (f"{', '.join(clash)} busy" if clash else "free for everyone"))
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": hm(ans), "justification": "Try each quarter-hour start in order.\n" + "\n".join(tried), "family": "meeting_slots", "domain": "meeting_slots"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r and r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261920, tn, False, seen)), ("eval.jsonl", build(20261921, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
