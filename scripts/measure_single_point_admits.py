#!/usr/bin/env python3
"""Measure the single-point-testbench admission residual (Pass-1 #00 — deferred HIGH).

The base SFT path (main.py, require_distinct_outputs=False) can admit a param-ignoring constant impl
whose SINGLE-POINT testbench (e.g. `assert(f(5)==25)`) it happens to satisfy -- the collapse-trap that
would catch it is disabled on that trusted path. That is a DOCUMENTED non-iterating-teacher tradeoff
(engine.py:752-762). This script does NOT change admission; it MEASURES the residual so the tradeoff is
DATA-INFORMED, not assumed: of a verified dataset, how many admitted samples rest on a single-assert
(single-point) testbench (the class that could under-determine a constant impl).

A multi-assert testbench (>=2 distinct checks) is point-fit-resistant by construction; a single-assert one
is the at-risk class. Read-only -- a measurement to inform whether #00's fuller fix (enable the collapse
trap unconditionally / require >=2 asserts on the base path) is worth the yield cost.

Run from repo root:
  python3 scripts/measure_single_point_admits.py [dataset.json ...]
Default target: strict_c_pipeline/data/verified/dataset.json (gitignored/regenerated -- may be absent).
"""
import json
import os
import re
import sys

# F2 SSOT migration (codex T02:20Z triage): default target reads the verified
# dataset.json (v2 wrapper post-Phase-1d) — must route through SSOT or the
# pre-migration `isinstance(data, list)` check rejects a v2 dict as "not a
# JSON list" + the script silently reports 0 samples across the board for
# v2 corpora.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from verified_dataset_io import load_verified_dataset  # noqa: E402

_ASSERT = re.compile(r"\bassert\s*\(")


def assert_count(testbench):
    """Number of `assert(...)` checks in a testbench (the single-point heuristic: <2 == single-point)."""
    return len(_ASSERT.findall(testbench or ""))


def measure(path):
    """Return {total, single_point, multi_point, no_assert, single_point_fraction} for a dataset
    (legacy bare-array OR v2 wrapper via SSOT), or None if the path is missing / not a valid dataset
    shape. Preserves soft-fail posture (measurement tool; not an admission gate)."""
    if not os.path.exists(path):
        return None
    try:
        data = load_verified_dataset(path)
    except (json.JSONDecodeError, ValueError, OSError):
        return None
    if not isinstance(data, list):
        return None
    single = multi = no_tb = 0
    for item in data:
        quad = item.get("quadruplet", item) if isinstance(item, dict) else {}
        tb = quad.get("testbench", "") if isinstance(quad, dict) else ""
        n = assert_count(tb)
        if n == 0:
            no_tb += 1
        elif n < 2:
            single += 1
        else:
            multi += 1
    total = single + multi + no_tb
    return {"path": path, "total": total, "single_point": single, "multi_point": multi,
            "no_assert": no_tb,
            "single_point_fraction": round(single / total, 4) if total else 0.0}


def main(argv):
    paths = argv[1:] or ["strict_c_pipeline/data/verified/dataset.json"]
    found = False
    for p in paths:
        r = measure(p)
        if r is None:
            print(f"[skip] {p}: not found or not a JSON list")
            continue
        found = True
        print(f"{r['path']}: total={r['total']} "
              f"single_point={r['single_point']} ({r['single_point_fraction']:.1%}) "
              f"multi_point={r['multi_point']} no_assert={r['no_assert']}")
    if not found:
        print("No datasets found. Verified data is gitignored/regenerated -- pass a real dataset path.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
