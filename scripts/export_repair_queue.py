"""Collect judge repair feedback into a durable queue for later teacher/repair work (D-20261002-38).

The judge's `repair` verdicts already carry the feedback (reason plus the failed or uncertain semantic checks) in the
controller's job results. This reads one or more controller queue databases, keeps one entry per candidate, and writes
JSONL. It dispatches nothing and calls no model. Run the repair step later from this file.

    python3 scripts/export_repair_queue.py --queue state/queue.sqlite3 [--queue ...] --out repair-queue.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


def feedback(verdict: dict) -> dict:
    checks = verdict.get("semantic_checks") or {}
    return {"verdict": verdict.get("verdict"), "reason": verdict.get("reason"),
            "failed_checks": {name: c.get("evidence") for name, c in checks.items()
                              if isinstance(c, dict) and c.get("status") in ("fail", "uncertain")}}


def collect(queues):
    seen, out = {}, []
    for path in queues:
        with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True) as db:
            for run, inventory, result in db.execute(
                    "SELECT run, inventory, result FROM jobs WHERE result IS NOT NULL AND phase IN ('done','reviewed')"):
                records = {r["id"]: r for r in json.loads(inventory)["records"]}
                for outcome in json.loads(result).get("outcomes", []):
                    if outcome.get("status") != "judge_repair" or outcome["id"] not in records:
                        continue
                    record = records[outcome["id"]]
                    candidate_sha = hashlib.sha256(json.dumps(record["candidate"], sort_keys=True).encode()).hexdigest()
                    key = (record["domain"], candidate_sha)
                    if key in seen:
                        continue
                    seen[key] = True
                    out.append({"id": outcome["id"], "domain": record["domain"], "run": run,
                                "candidate_sha256": candidate_sha, "candidate": record["candidate"],
                                "feedback": feedback(outcome.get("verdict") or {}),
                                "state": "deferred", "repair_model": None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queue", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = collect(a.queue)
    a.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(json.dumps({"deferred_repairs": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
