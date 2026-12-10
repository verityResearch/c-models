#!/usr/bin/env python3
"""Refeed the Sonnet judges with the analyzer pool's new admissions (D-20261002-89).

One run: merge the pool results, build the admitted inventory from them, drop every row judged in an earlier refeed (the
`ids-*.json` files in --state), dedupe the new rows against cmSamples (dedupe_judge_selection), write a supervisor
directory for the new tag and start `judge-supervisor-<tag>` with the shared systemd unit template. Read-only on the pool; nothing
is removed. The accepted rows are filed by the autofile timer as before.

    python3 scripts/pool_refeed.py --tag pool3 [--min-new 300] [--workers 12]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

H = Path.home() / "c-models"
LOGS = H / ".logs"
POOL = LOGS / "analyzer-pool-20261006" / "pool"
STATE = LOGS / "strict-judge-20261006"
UNIT = Path.home() / ".config/systemd/user"


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--min-new", type=int, default=300, help="skip the refeed when fewer new rows than this survive")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--priority", action="store_true",
                    help="D-20261002-108: judge only the rows enqueued with `analyzer_pool.py enqueue` (pool/priority-keys.json); any count starts")
    a = ap.parse_args(argv)
    scripts = Path(__file__).resolve().parent
    merged, root = LOGS / f"analyzer-pool-20261006/merged-{a.tag}", STATE / f"root-{a.tag}"
    for d in (merged, root):
        shutil.rmtree(d, ignore_errors=True)
    run([sys.executable, str(scripts / "analyzer_pool.py"), "merge", "--pool", str(POOL), "--out", str(merged)])
    (root / "pool").mkdir(parents=True)
    (root / "admitted" / "pool").mkdir(parents=True)
    for f in (merged / "pool").iterdir():
        shutil.copy(f, root / "pool" / f.name)
    for f in (merged / "admitted" / "pool").glob("*"):
        shutil.copy(f, root / "admitted" / "pool" / f.name)
    inv = STATE / f"inventory-{a.tag}.json"
    run([sys.executable, str(scripts / "build_strict_admitted_inventory.py"), "--root", str(root), "--out", str(inv)])
    seen = set()
    for f in STATE.glob("ids-*.json"):
        seen |= set(json.loads(f.read_text()))
    for f in (STATE / "pool1-ids.json", STATE / "pool2-ids.json"):   # the two manual refeeds that came before this script
        if f.exists():
            seen |= set(json.loads(f.read_text()))
    rows = json.loads(inv.read_text())["rows"]
    pool1 = {r["id"] for r in json.loads((STATE / "inventory-pool1.json").read_text())["rows"]} if (STATE / "inventory-pool1.json").exists() else set()
    new = [r["id"] for r in rows if r["id"] not in seen and r["id"] not in pool1]
    if a.priority:
        keys = set(json.loads((POOL / "priority-keys.json").read_text()))
        by_id = {r["id"]: r.get("sample_key") for r in rows}
        new = [i for i in new if by_id.get(i) in keys]
        a.min_new = 1
    ids = STATE / f"candidate-{a.tag}.json"    # becomes ids-<tag>.json (the "already fed" list) only when the supervisor starts
    ids.write_text(json.dumps(new))
    out = STATE / f"dedupe-{a.tag}"
    summary = json.loads(run([sys.executable, str(scripts / "dedupe_judge_selection.py"), "--inventory", str(inv), "--selection", str(ids),
                              "--cmsamples", str(Path.home() / "cmSamples"), "--out", str(out)]))
    sel = json.loads((out / "selection.json").read_text())
    print(json.dumps({"tag": a.tag, "inventory_rows": len(rows), "new_rows": len(new), "selection": len(sel), "deferred": summary["deferred_near_duplicates"]}))
    if len(sel) < a.min_new or a.dry_run:
        print("below --min-new or dry run: not starting a supervisor")
        return 0
    ids.rename(STATE / f"ids-{a.tag}.json")
    D = LOGS / f"judge-supervisor-{a.tag}"
    D.mkdir(parents=True, exist_ok=True)
    base = json.loads((LOGS / "judge-supervisor-pool1/controller-base.json").read_text())
    base.update(name=f"frontier-sonnet-strict-{a.tag}-20261006", seed=f"strict-{a.tag}-20261006", index=str(inv), manifest=str(inv),
                manifest_sha256=hashlib.sha256(inv.read_bytes()).hexdigest(), dedupe_catalog=str(inv), selection_ids=str(D / "selection.json"))
    (D / "controller-base.json").write_text(json.dumps(base, indent=1))
    (D / "selection.json").write_text(json.dumps(sel))
    sup = json.loads((LOGS / "judge-supervisor-pool1/supervisor.json").read_text())
    sup.update(dir=str(D), controller_config=str(D / "controller-base.json"), selection_ids=str(D / "selection.json"),
               name=base["name"], workers=a.workers)
    (D / "supervisor.json").write_text(json.dumps(sup, indent=1))
    unit = (UNIT / "judge-supervisor-pool1.service").read_text().replace("judge-supervisor-pool1", f"judge-supervisor-{a.tag}")
    (UNIT / f"judge-supervisor-{a.tag}.service").write_text(unit)
    run(["systemctl", "--user", "daemon-reload"])
    run(["systemctl", "--user", "start", f"judge-supervisor-{a.tag}"])
    print(f"started judge-supervisor-{a.tag} with {a.workers} workers on {len(sel)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
