#!/usr/bin/env python3
"""Calendar date arithmetic (leap years, month lengths, weekdays). Usage: gen_dates.py OUTDIR [train=600] [eval=120]. Generator uses a manual day-count algorithm; eval spans centuries and week-day questions."""
import json, os, random, sys, hashlib
MN = "January February March April May June July August September October November December".split(); WD = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
def leap(y): return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
def mlen(y, m): return [31, 29 if leap(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
def days_from_epoch(y, m, d):   # days since 0001-01-01 (day 0)
    n = 365 * (y - 1) + (y - 1) // 4 - (y - 1) // 100 + (y - 1) // 400
    for mm in range(1, m): n += mlen(y, mm)
    return n + d - 1
def from_days(n):
    y = 1
    while True:
        yl = 366 if leap(y) else 365
        if n < yl: break
        n -= yl; y += 1
    m = 1
    while n >= mlen(y, m): n -= mlen(y, m); m += 1
    return y, m, n + 1
def fmt(y, m, d): return f"{d} {MN[m - 1]} {y}"
def make(rng, ev):
    y = rng.randint(1700, 2400) if ev else rng.randint(1990, 2040); m = rng.randint(1, 12); d = rng.randint(1, mlen(y, m)); n0 = days_from_epoch(y, m, d)
    t = rng.choice(["add", "weekday", "between"] if ev else ["add", "between"])
    if t == "add":
        k = rng.randint(30, 1200) if ev else rng.randint(5, 400); y2, m2, d2 = from_days(n0 + k)
        prompt = f"What date is {k} days after {fmt(y, m, d)}? Answer in the form '{fmt(2000, 1, 1)}'."; ans = fmt(y2, m2, d2)
        just = f"{fmt(y, m, d)} is day number {n0} counted from 1 January year 1. Adding {k} gives day {n0 + k}, which is {ans}."
    elif t == "weekday":
        prompt = f"Which day of the week was {fmt(y, m, d)}, given that 1 January 2024 was a Monday? Answer with the weekday name."; ref = days_from_epoch(2024, 1, 1); ans = WD[(n0 - ref) % 7]
        just = f"{fmt(y, m, d)} is day {n0} and 1 January 2024 is day {ref}; the difference is {n0 - ref} days, and {n0 - ref} mod 7 = {(n0 - ref) % 7} places after Monday, which is {ans}."
    else:
        k = rng.randint(20, 2000); y2, m2, d2 = from_days(n0 + k)
        prompt = f"How many days are there from {fmt(y, m, d)} to {fmt(y2, m2, d2)}? Answer with a number."; ans = str(k)
        just = f"{fmt(y, m, d)} is day {n0}; {fmt(y2, m2, d2)} is day {n0 + k}; the difference is {k} days (leap days counted by the 4/100/400 rule)."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "date_arith", "domain": "date_arith"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261910, tn, False, seen)), ("eval.jsonl", build(20261911, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
