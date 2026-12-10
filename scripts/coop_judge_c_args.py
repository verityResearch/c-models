#!/usr/bin/env python3
"""Print the COMPACT Workflow args for scripts/workflows/coop-judge-c.js from a coop_judge_c_prepare out dir (no LLM).

    python3 scripts/coop_judge_c_args.py <prep_dir> [--effort low] [--model sonnet]   -> one JSON line to paste as the Workflow args

Ids are rNNNN, so contiguous runs collapse to range strings ("0-110,116-277"); a 280-row plan is ~150 bytes instead of ~3 KB.
Rejected rows that never get an rNNNN id (claim checks, stage-1 false accepts, twins) are reported as a count, not listed."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def ranges(ids):
    nums = sorted({int(i[1:]) for i in ids if re.fullmatch(r"r\d{4,}", i)})
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("prep_dir", type=Path)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    plan = json.loads((a.prep_dir / "plan.json").read_text())
    det = [d["id"] if isinstance(d, dict) else d for d in plan.get("det_rejects", [])]
    rids = [i for i in det if re.fullmatch(r"r\d{4,}", i)]
    compact = {
        "count": plan.get("count"),
        "residual": ranges(plan.get("residual", [])),
        "groups": [ranges(g["ids"] if isinstance(g, dict) else g) for g in plan.get("groups", [])],
        "classes": [{"name": c["name"], "buckets": [ranges(b) for b in c["buckets"]]} for c in plan.get("classes", [])],
        "det_rejects": ranges(rids), "det_rejects_extra": len(det) - len(rids),
    }
    args = {"dir": str(a.prep_dir.resolve()), "plan": compact, "effort": a.effort}
    if a.model:
        args["model"] = a.model
    print(json.dumps(args, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
