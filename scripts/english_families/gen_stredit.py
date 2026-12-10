#!/usr/bin/env python3
"""Step-by-step word edits with exact results. Usage: gen_stredit.py OUTDIR [train=600] [eval=120]. Eval: disjoint start words and longer edit chains."""
import json, os, random, sys, hashlib
TW = "planet garden silver market window bridge candle forest rocket pillow button anchor basket lantern meadow ribbon".split()
EW = "harvest compass thunder pyramid journey blanket crystal village orchard shadow whisper capital dolphin mystery gallery lecture".split()
V = "aeiou"
def make(rng, words, nops):
    w = rng.choice(words); cur = w; texts = []; log = []
    for _ in range(nops):
        t = rng.choice(["reverse", "upper", "dropfirst", "droplast", "append", "replace", "novowel", "double"])
        if t == "reverse": cur2 = cur[::-1]; tx = "reverse the letters"
        elif t == "upper": cur2 = cur.upper(); tx = "convert to capital letters"
        elif t == "dropfirst" and len(cur) > 3: k = rng.randint(1, 2); cur2 = cur[k:]; tx = f"delete the first {k} letter{'s' if k > 1 else ''}"
        elif t == "droplast" and len(cur) > 3: k = rng.randint(1, 2); cur2 = cur[:-k]; tx = f"delete the last {k} letter{'s' if k > 1 else ''}"
        elif t == "append": s = "".join(rng.choice("xyzqk") for _ in range(2)); cur2 = cur + (s.upper() if cur.isupper() else s); tx = f"append '{s}' at the end" + (" (matching the current letter case)" if cur.isupper() else "")
        elif t == "replace" and any(c.lower() in V for c in cur): a = rng.choice([c for c in cur if c.lower() in V]); b = rng.choice("xyzqk"); b = b.upper() if a.isupper() else b; cur2 = cur.replace(a, b); tx = f"replace every '{a}' with '{b}'"
        elif t == "novowel" and any(c.lower() in V for c in cur): cur2 = "".join(c for c in cur if c.lower() not in V); tx = "remove all vowels (a, e, i, o, u)"
        elif t == "double": cur2 = cur + cur; tx = "write the word twice in a row"
        else: continue
        if len(cur2) < 2 or len(cur2) > 24: continue
        cur = cur2; texts.append(tx); log.append(f"{len(log) + 1}. {tx}: {cur}")
    if len(texts) < nops: return None
    prompt = f"Start with the word '{w}'. Apply, in order: " + "; ".join(texts) + ". What is the final string? Answer with the string only."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": cur, "justification": "\n".join(log), "family": "string_edit", "domain": "string_edit"}
def build(seed, words, n, lo, hi, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, words, rng.randint(lo, hi))
        if r and r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261620, TW, tn, 3, 5, seen)), ("eval.jsonl", build(20261621, EW, en, 5, 7, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
