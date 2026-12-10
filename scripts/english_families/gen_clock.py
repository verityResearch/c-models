#!/usr/bin/env python3
"""Weekday/clock arithmetic with exact answers. Usage: gen_clock.py OUTDIR [train=600] [eval=120]. Eval: longer durations, 'before' phrasing, 12-hour clock."""
import json, os, random, sys, hashlib
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
def fmt24(m): return f"{DAYS[(m // 1440) % 7]} {m % 1440 // 60:02d}:{m % 60:02d}"
def fmt12(m):
    h = m % 1440 // 60; mi = m % 60; ap = "am" if h < 12 else "pm"; h12 = h % 12 or 12
    return f"{DAYS[(m // 1440) % 7]} {h12}:{mi:02d} {ap}"
def make(rng, ev):
    day = rng.randrange(7); h = rng.randrange(24); mi = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    start = day * 1440 + h * 60 + mi
    dh = rng.randint(30, 400) if ev else rng.randint(1, 60); dm = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    back = ev and rng.random() < 0.5; delta = dh * 60 + dm
    end = (start - delta if back else start + delta) % 10080
    f = fmt12 if ev else fmt24
    prompt = (f"The clock reads {f(start)}. What day and time is it {dh} hours and {dm} minutes {'before that' if back else 'later'}? "
              f"Answer in the same format, for example '{f(0)}'.")
    just = (f"Start {f(start)} = {start} minutes into the week. {dh} h {dm} min = {delta} minutes. "
            f"{start} {'-' if back else '+'} {delta} = {start - delta if back else start + delta}; modulo 10080 minutes per week = {end}. "
            f"{end} minutes = day index {end // 1440} ({DAYS[end // 1440]}), {end % 1440} minutes into the day = {end % 1440 // 60:02d}:{end % 60:02d}. Result: {f(end)}.")
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": f(end), "justification": just, "family": "clock_arith", "domain": "clock_arith"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261600, tn, False, seen)), ("eval.jsonl", build(20261601, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
