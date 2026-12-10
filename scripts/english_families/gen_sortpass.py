#!/usr/bin/env python3
"""State of a list after k passes of a named sorting algorithm. Usage: gen_sortpass.py OUTDIR [train=600] [eval=120]. Eval: longer lists, selection sort and descending order."""
import json, os, random, sys, hashlib
def bubble(a, k, desc):
    a = a[:]; log = []
    for p in range(k):
        for i in range(len(a) - 1):
            if (a[i] < a[i + 1]) if desc else (a[i] > a[i + 1]): a[i], a[i + 1] = a[i + 1], a[i]
        log.append(f"pass {p + 1}: {a}")
    return a, log
def insertion(a, k, desc):
    a = a[:]; log = []
    for i in range(1, k + 1):
        x = a[i]; j = i - 1
        while j >= 0 and ((a[j] < x) if desc else (a[j] > x)): a[j + 1] = a[j]; j -= 1
        a[j + 1] = x; log.append(f"insert {x}: {a}")
    return a, log
def selection(a, k, desc):
    a = a[:]; log = []
    for i in range(k):
        m = i
        for j in range(i + 1, len(a)):
            if (a[j] > a[m]) if desc else (a[j] < a[m]): m = j
        a[i], a[m] = a[m], a[i]; log.append(f"pass {i + 1} (swap positions {i + 1} and {m + 1}): {a}")
    return a, log
def make(rng, ev):
    algo = rng.choice(["bubble", "insertion", "selection"] if ev else ["bubble", "insertion"]); desc = ev and rng.random() < 0.5
    n = rng.randint(6, 9) if ev else rng.randint(4, 6); a = rng.sample(range(1, 60), n); k = rng.randint(1, n - 2 if algo != "insertion" else n - 2)
    f = {"bubble": bubble, "insertion": insertion, "selection": selection}[algo]; r, log = f(a, k, desc)
    desc_txt = "largest first (descending)" if desc else "smallest first (ascending)"
    name = {"bubble": "bubble sort (each pass compares neighbours left to right and swaps them if out of order)",
            "insertion": "insertion sort (the list is processed from the second item; each step inserts the next item into the already-sorted prefix)",
            "selection": "selection sort (each pass finds the extreme item in the unsorted part and swaps it into place)"}[algo]
    sing = "step" if algo == "insertion" else "pass"; unit_txt = sing if k == 1 else sing + ("s" if algo == "insertion" else "es")
    prompt = f"The list {a} is sorted {desc_txt} with {name}. What does the list look like after exactly {k} {unit_txt}? Answer in the same bracket format."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": str(r), "justification": "\n".join(f"{i + 1}. {l}" for i, l in enumerate(log)), "family": "sort_passes", "domain": "sort_passes"}
def build(seed, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, ev)
        if r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261810, tn, False, seen)), ("eval.jsonl", build(20261811, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
