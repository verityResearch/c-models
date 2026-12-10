#!/usr/bin/env python3
"""Independent check of strict-C repair rows (D-20261002-98). Runs ONLY in the trace image (it executes row C).

Per row (5 turns, target [4]): the user turn holds the ORIGINAL code and the call; `mutant_code` must compile under the strict
flags; both programs are run under gdb (make_working) and the row must equal what those runs give: draft turn = mutant trace
and its real return value, feedback = the first differing `name = value` line of the two traces, target = original trace and
its real return value; the mutant returns a different value; the row's `answer` is the original's return. Any difference
rejects the row, with the reason.

    python3 verify_repair_rows.py <train.jsonl> [accepted-only out.jsonl [results.json]]
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_repair as B
import make_working as M
import verify_c_working as V


def check(row: dict) -> str | None:
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant", "user", "assistant"] or row.get("target_turn_indices") != [4]:
        return "layout"
    user = msgs[1]["content"]
    code, mutant = row.get("original_code"), row.get("mutant_code")
    if not code or code.strip() not in user:
        return "original code is not the prompt's code"
    if not mutant or mutant == code or not B.compiles(mutant):
        return "mutant missing, identical, or not strict-clean"
    fn, args = V.call_of(user)
    head = msgs[2]["content"].split("\n", 1)[0].strip()
    good, rg = M.working_from_run(code, fn, args, head)
    bad, rb = M.working_from_run(mutant, fn, args, head)
    if rg == rb:
        return "mutant returns the same value"
    if msgs[4]["content"].strip() != good.strip() or str(rg) != str(row.get("answer")):
        return "target is not the original program's run"
    if msgs[2]["content"].strip() != bad.strip():
        return "draft is not the mutant program's run"
    if msgs[3]["content"] != B.feedback(good, bad):
        return "feedback differs from the one recomputed from the two traces"
    return None


def main(argv=None) -> int:
    bad, ok, why = 0, 0, {}
    out = open(argv[1], "w") if len(argv) > 1 else None   # optional: accepted rows only
    results = {}   # row id -> "ok" or the reject reason; written to argv[2] when given (consumed by file_computed_rows)
    for line in open(argv[0]):
        row = json.loads(line)
        try:
            r = check(row)
        except Exception as e:
            r = f"error: {str(e)[:50]}"
        if r:
            bad += 1
            why[r] = why.get(r, 0) + 1
            print(json.dumps({"rejected_id": row.get("id"), "reason": r}))
            results[row.get("id") or ""] = r
        else:
            ok += 1
            results[row.get("id") or ""] = "ok"
            if out:
                out.write(line if line.endswith("\n") else line + "\n")
    if len(argv) > 2:
        open(argv[2], "w").write(json.dumps(results, indent=1, sort_keys=True))
    print(json.dumps({"accepted": ok, "rejected": bad, "reasons": why}))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
