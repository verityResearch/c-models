#!/usr/bin/env python3
"""Stack / queue / deque operation traces with exact answers. Usage: gen_stack_queue.py OUTDIR [train=600] [eval=120]
Items are made-up words so no two items collide; eval uses a disjoint word list and longer op sequences (wording-disjoint holdout)."""
import json, os, random, sys, hashlib
TRAIN_WORDS = "amber basil cedar dune ember fjord garnet hazel iris jade kelp lilac mango nettle onyx pearl quill russet sable tansy umber violet willow yarrow zinc".split()
EVAL_WORDS = "agate birch cobalt dahlia elder fennel ginger heron indigo juniper kestrel laurel maple nutmeg opal poppy quartz rowan spruce thistle ultramarine vervain walnut xenon yew zephyr".split()
KINDS = {"stack": ("stack", "top", "push", "pop"), "queue": ("queue", "front", "enqueue", "dequeue"), "deque": ("deque", "front", "push_back", "pop_front")}

def run(kind, ops):
    d = []; log = []; popped = []
    for op, x in ops:
        if op == "add": d.append(x); log.append(f"add {x}: {', '.join(d)}")
        else:
            if not d: return None
            v = d.pop() if kind == "stack" else d.pop(0); popped.append(v); log.append(f"remove -> {v}: {', '.join(d) if d else '(empty)'}")
    return d, popped, log

def make(rng, words, nmin, nmax):
    kind = rng.choice(list(KINDS)); name, end, addw, remw = KINDS[kind]
    items = rng.sample(words, 10); n = rng.randint(nmin, nmax); ops = []; depth = 0; ii = 0
    for _ in range(n):
        if depth == 0 or (rng.random() < 0.6 and ii < 9): ops.append(("add", items[ii])); ii += 1; depth += 1
        else: ops.append(("rem", None)); depth -= 1
    res = run(kind, ops)
    if res is None: return None
    d, popped, log = res
    q = rng.choice(["size", "next", "last_removed"] if popped else ["size", "next"])
    if q == "next" and not d: q = "size"
    steps = [f"{addw} {x}" if op == "add" else remw for op, x in ops]
    prompt = (f"Start with an empty {name}. Apply these operations in order: " + "; ".join(steps) + ". ")
    if q == "size": prompt += f"How many items are in the {name} at the end? Answer with a number."; ans = str(len(d))
    elif q == "next": prompt += f"Which item would the next {remw} return? Answer with the item name."; ans = d[-1] if kind == "stack" else d[0]
    else: prompt += f"Which item was removed by the last {remw}? Answer with the item name."; ans = popped[-1]
    just = "\n".join(f"{i + 1}. {l}" for i, l in enumerate(log)) + f"\nFinal contents (oldest to newest): {', '.join(d) if d else '(empty)'}."
    return {"id": hashlib.sha256(prompt.encode()).hexdigest()[:32], "prompt": prompt, "answer": ans, "justification": just, "family": "stack_queue_ops", "domain": "stack_queue_ops", "kind": kind, "question": q}

def build(seed, words, n, nmin, nmax, seen):
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        r = make(rng, words, nmin, nmax)
        if r and r["prompt"] not in seen: seen.add(r["prompt"]); rows.append(r)
    return rows

if __name__ == "__main__":
    out = sys.argv[1]; tn = int(sys.argv[2]) if len(sys.argv) > 2 else 600; en = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    os.makedirs(out, exist_ok=True); seen = set()
    for nm, rows in (("train.jsonl", build(20261500, TRAIN_WORDS, tn, 4, 8, seen)), ("eval.jsonl", build(20261501, EVAL_WORDS, en, 7, 11, seen))):
        open(os.path.join(out, nm), "w").write("".join(json.dumps(r) + "\n" for r in rows))
