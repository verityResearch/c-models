#!/usr/bin/env python3
"""Multi-account balance tracking with transfers, deposits and fees. Usage: gen_ledger.py OUTDIR [train=600] [eval=120]. Eval: more accounts/transactions and 'who ends with most' questions."""
import json, os, random, sys, hashlib
TN = "Asha Bruno Chen Dara Emil Fatou Goran Hana".split(); EN = "Ines Jonas Kavya Lars Mira Noor Omar Pia".split()
def make(rng, names, ev):
    k = rng.randint(4, 5) if ev else rng.randint(3, 4); who = rng.sample(names, k); bal = {w: rng.randint(2, 20) * 10 for w in who}; start = dict(bal); txs = []; log = []
    for _ in range(rng.randint(5, 8) if ev else rng.randint(3, 5)):
        t = rng.choice(["transfer", "transfer", "deposit", "fee"]); amt = rng.randint(1, 9) * 10
        if t == "transfer":
            a, b = rng.sample(who, 2)
            if bal[a] < amt: continue
            bal[a] -= amt; bal[b] += amt; tx = f"{a} sends {amt} to {b}"
        elif t == "deposit": a = rng.choice(who); bal[a] += amt; tx = f"{a} deposits {amt}"
        else:
            a = rng.choice(who)
            if bal[a] < amt: continue
            bal[a] -= amt; tx = f"{a} pays a fee of {amt}"
        txs.append(tx); log.append(f"{len(txs)}. {tx}: " + ", ".join(f"{w} {bal[w]}" for w in who))
    if len(txs) < (4 if ev else 2): return None
    if ev and rng.random() < 0.5:
        top = max(bal.values())
        if list(bal.values()).count(top) > 1: return None
        q = "Who holds the most money at the end? Answer with the name."; ans = [w for w in who if bal[w] == top][0]
    else:
        w = rng.choice(who); q = f"How much does {w} hold at the end? Answer with a number."; ans = str(bal[w])
    prompt = "Opening balances: " + ", ".join(f"{w} {start[w]}" for w in who) + ". Transactions in order: " + "; ".join(txs) + ". " + q
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": "\n".join(log), "family": "ledger_balances", "domain": "ledger_balances"}
def build(seed, names, n, ev, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, names, ev)
        if r and r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261900, TN, tn, False, seen)), ("eval.jsonl", build(20261901, EN, en, True, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
