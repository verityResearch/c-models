#!/usr/bin/env python3
"""Make coop-accepted `canned_prose` samples trainable (D-20261002-115). Runs ONLY in the trace image (it executes row C).

For each accepted sample of a coop accepted-corpus dump whose flag is canned_prose, read the calls its own testbench asserts
(`assert(f_N(ARGS) == VALUE)`), run each call under gdb (make_working: the Working text is read from the program's OWN run, one
`name = value` line per value a C variable held, arrays as their final state, then `Final: <return value>`), require the real
return value to equal the testbench's expected value, and emit a direct teacher row in the shape of the v4c rows. The canned
evidence is not used at all. Gates that follow (outside this script): native Final check, per-line oracle, file_computed_rows.

    python3 coop_trace_rows.py <accepted.dump> <out rows.jsonl> [--per-sample 2] [--shard i/n] [--procs 8]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_working as M

SYSTEM = ('You are a teacher model. Trace your reasoning step by step, then give your final answer on a line that begins '
          'with "Final: ".  Follow the C code below for arg={arg}.')
ASSERT = re.compile(r"assert\(\s*(f_\d+)\(\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\)\s*==\s*(-?\d+)\s*\)")
HEAD = "Working: traced execution of {fn}({args}) from the program's own run."


def calls(testbench: str, k: int):
    seen, out = set(), []
    for fn, args, want in ASSERT.findall(testbench or ""):
        args = args.replace(" ", "")
        if (fn, args) not in seen:
            seen.add((fn, args)); out.append((fn, args, int(want)))
    return out[:k]


def one(job):
    sample_id, code, testbench, k = job
    rows = []
    for fn, args, want in calls(testbench, k):
        try:
            text, ret = M.working_from_run(code, fn, args, HEAD.format(fn=fn, args=args))
        except Exception:
            continue
        if ret != want:
            continue
        user = f"{code}\n\n\nWhat does {fn}({args}) return? Trace without running.\n"
        system = SYSTEM.format(arg=args)
        rid = hashlib.sha256(json.dumps([sample_id, fn, args], sort_keys=True).encode()).hexdigest()[:12]
        rows.append({"id": rid, "domain": "strict_c", "behavior": "direct", "kind": "teacher", "partition": "train",
                     "family": "coop_trace", "corpus_version": "T1V3", "complexity": 1, "source_sample": sample_id,
                     "code": code, "testbench": testbench, "arg": args, "answer": ret,
                     "system": system, "user": user, "assistant": text, "trace": text,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                  {"role": "assistant", "content": text}],
                     "target_turn_indices": [2]})
    return rows


def main(argv):
    src, dst = argv[0], argv[1]
    k = int(argv[argv.index("--per-sample") + 1]) if "--per-sample" in argv else 2
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 8
    shard = (0, 1)
    if "--shard" in argv:
        i, n = argv[argv.index("--shard") + 1].split("/"); shard = (int(i), int(n))
    jobs = []
    for line in open(src):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if (r.get("coop") or {}).get("flag") != "canned_prose":
            continue
        n = int(hashlib.sha256(r["id"].encode()).hexdigest(), 16) % shard[1]
        if n == shard[0]:
            jobs.append((r["id"], r["candidate"]["code"], r["candidate"].get("testbench", ""), k))
    done = bad = 0
    with Pool(procs) as pool, open(dst, "w") as fh:
        for rows in pool.imap_unordered(one, jobs, chunksize=4):
            if not rows:
                bad += 1
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n"); done += 1
    print(json.dumps({"samples": len(jobs), "rows": done, "samples_without_rows": bad}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
