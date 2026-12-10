#!/usr/bin/env python3
"""Independent re-check for sc_behaviour rows (D-20261002-135): re-execute each stored spec through the oracle and require the
filed answer, think and receipt label to be reproduced exactly. Usage: sc_behaviour_recheck.py <outdir> [...]  (run with the evm venv)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generators"))
import sc_behaviour_harness as H

def main(dirs):
    bad = []
    n = 0
    for d in map(Path, dirs):
        specs = {}
        for l in (d / "specs_kept.jsonl").read_text().splitlines():
            r = json.loads(l); specs[r["id"]] = r["spec"]
        for split in ("train", "eval"):
            f = d / f"{split}.jsonl"
            for l in f.read_text().splitlines() if f.exists() else []:
                row = json.loads(l); n += 1
                try:
                    new, why = H.process(specs[row["id"]])
                except Exception as e:
                    new, why = None, f"{type(e).__name__}: {e}"
                if new is None or new["answer"] != row["answer"] or new["think"] != row["think"] or \
                   new["receipt"]["runtime_sha256"] != row["receipt"]["runtime_sha256"] or new["receipt"]["success"] != row["receipt"]["success"]:
                    bad.append({"dir": str(d), "id": row["id"], "why": why or "mismatch"})
    json.dump(bad, open(Path(dirs[0]) / "recheck_bad.json", "w"))
    print(json.dumps({"checked": n, "bad": len(bad)}))
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
