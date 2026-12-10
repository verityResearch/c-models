#!/usr/bin/env python3
"""Write `Working:` text from the program's OWN run (D-20261002-95): runs each row's C under gdb (single-stepping, like
verify_c_working) and emits one `name = value` line per value a C variable held, grouped per variable in order of first
appearance (loop indices and the call arguments are skipped), arrays as their final state, then `Final: <return value>`.
Because every line is read from the run, the lines pass the per-line oracle's name and value rules by construction; the
answer is the C's own return value. Runs ONLY inside the trace image (it executes row C):

    python3 make_working.py <in tier root> <out tier root>
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_c_working as V

SKIP = {"i", "j", "k", "idx", "pos", "w", "r"}
MAX_VALUES = 12


def build(row: dict):
    user = row["messages"][1]["content"]
    fn, args = V.call_of(user)
    head = row["messages"][2]["content"].split("\n", 1)[0].strip()
    return working_from_run(row["code"], fn, args, head)[0]


def working_from_run(code: str, fn: str, args: str, head: str):
    """(Working text, return value) of `code` run as fn(args): every line is read from the program's own run."""
    ret, hist, arrays, events = V.run_traced(code, fn, args)
    # Uninitialised locals show stack garbage that differs between runs: keep only values every one of three runs agrees on.
    others = [V.run_traced(code, fn, args) for _ in range(2)]
    for name in list(hist):
        keep = set(hist[name])
        for _, h2, _, _ in others:
            keep &= set(h2.get(name, []))
        h = hist[name]
        cut = 0   # only a LEADING run of unstable or pointer-sized values is garbage; the rest stays contiguous
        while cut < len(h) and (h[cut] not in keep or abs(h[cut]) >= 32000):
            cut += 1
        hist[name] = h[cut:]
    firsts = {}
    clean = []
    for n, e in events:
        if isinstance(e, list):
            clean.append([n, e])
        else:
            i = firsts.get(n, 0)
            if i < len(hist.get(n, [])) and e == hist[n][i]:
                firsts[n] = i + 1
                clean.append([n, e])
    events = clean
    callargs = {x.strip() for x in args.split(",")}
    final_arrays, order = {}, []
    for name, ev in events:
        if isinstance(ev, list):
            final_arrays[name] = ev
        elif name not in order:
            order.append(name)
    lines = [head if head.startswith("Working:") else "Working: " + head]
    for name in order:
        if name in SKIP:
            continue
        vals = hist.get(name, [])[:MAX_VALUES]
        if len(vals) == 1 and str(vals[0]) in callargs and name in ("seed", "n"):
            lines.append(f"{name} = {vals[0]}")
            continue
        lines += [f"{name} = {v}" for v in vals]
    for name, arr in final_arrays.items():
        lines.append(f"{name} = [{', '.join(str(x) for x in arr)}]")
    lines += ["", f"Final: {ret}"]
    return "\n".join(lines), ret


def main(argv=None) -> int:
    root_in, root_out = argv[0], argv[1]
    done = bad = 0
    for p in sorted(glob.glob(os.path.join(root_in, "**/train.jsonl"), recursive=True)):
        out = os.path.join(root_out, os.path.relpath(p, root_in))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as fh:
            for line in open(p):
                r = json.loads(line)
                try:
                    r["messages"][2]["content"] = build(r)
                    done += 1
                except (V.Reject, Exception):
                    bad += 1
                    continue
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"written": done, "skipped": bad}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
