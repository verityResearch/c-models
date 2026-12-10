#!/usr/bin/env python3
"""Build strict-C repair rows from (original, mutant) pairs (D-20261002-96). Runs ONLY in the trace image.

Input JSONL, one object per line: id, family, complexity, code (original C), testbench, mutant_code, mutation (text), and the
base row's `messages` (system, user with the original code and the call question, assistant: its Working header line).
For each pair: the mutant must compile under the strict flags and return a value different from the original; both programs
are run under gdb (make_working); the row is [system, user, assistant = draft from the MUTANT run, user = feedback, assistant =
correction from the ORIGINAL run]. The feedback names the first line where the two traces differ and is computed from them.

    python3 build_repair.py <pairs.jsonl> <out train.jsonl>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_working as M
import verify_c_working as V

FLAGS = ["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-c"]


def compiles(code: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/m.c", "w").write(code)
        return subprocess.run(["gcc", *FLAGS, f"{d}/m.c", "-o", f"{d}/m.o"], capture_output=True, timeout=60).returncode == 0


def feedback(good: str, bad: str):
    g, b = good.split("\n"), bad.split("\n")
    for n, (x, y) in enumerate(zip(g, b), 1):
        if x != y and "=" in x and "=" in y and x.split("=")[0].strip() == y.split("=")[0].strip():
            name = x.split("=")[0].strip()
            return (f"Your line {n} ({y.strip()}) is wrong: the program holds {x.strip()} there. Recompute from that line.")
    gf = [l for l in g if l.startswith("Final:")]
    bf = [l for l in b if l.startswith("Final:")]
    if gf and bf and gf[-1] != bf[-1] and [l for l in g if not l.startswith("Final:")] == [l for l in b if not l.startswith("Final:")]:
        # the mutation changes only what is returned: every traced line matches, so the first wrong line is the answer itself
        return f"Your answer ({bf[-1]}) is wrong: the program returns {gf[-1].split(':', 1)[1].strip()} for this call. Recompute the return value."
    return None


def one(pair: dict):
    user = pair["messages"][1]["content"]
    fn, args = V.call_of(user)
    head = pair["messages"][2]["content"].split("\n", 1)[0].strip()
    if not compiles(pair["mutant_code"]):
        return None, "mutant does not compile under the strict flags"
    good, rg = M.working_from_run(pair["code"], fn, args, head)
    bad, rb = M.working_from_run(pair["mutant_code"], fn, args, head)
    if rg == rb:
        return None, "mutant returns the same value"
    fb = feedback(good, bad)
    if fb is None:
        return None, "no comparable differing line"
    msgs = [pair["messages"][0], pair["messages"][1], {"role": "assistant", "content": bad},
            {"role": "user", "content": fb}, {"role": "assistant", "content": good}]
    row = {k: v for k, v in pair.items() if k not in ("messages", "mutant_code")}
    row.update(behavior="repair", messages=msgs, target_turn_indices=[4], mutant_code=pair["mutant_code"], original_code=pair["code"],
               mutant_return=rb, answer=str(rg))
    return row, None


def main(argv=None) -> int:
    src, dst = argv[0], argv[1]
    ok, why = 0, {}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w") as out:
        for line in open(src):
            pair = json.loads(line)
            try:
                row, reason = one(pair)
            except Exception as e:  # a pair that cannot be traced is dropped, with its reason
                row, reason = None, f"error: {str(e)[:60]}"
            if row is None:
                why[reason] = why.get(reason, 0) + 1
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            ok += 1
    print(json.dumps({"rows": ok, "dropped": why}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
