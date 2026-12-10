#!/usr/bin/env python3
"""Unfile defective cmSamples rows (D-20261002-125 addendum): remove the payload files, drop their catalogue lines, record the reason in
summary.json, re-sign the catalogue files.

    python3 scripts/cmsamples_unfile.py --repo ~/cmSamples --key FPR --paths FILE_WITH_ONE_REPO_RELATIVE_PATH_PER_LINE --reason TEXT

Used for rows whose clear-signed payload cannot be verified by gpg (a physical line > 19,995 characters) and are too long to train on."""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cmsamples_catalog import sign_catalog  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    paths = {p.strip() for p in a.paths.read_text().splitlines() if p.strip()}
    cat_path = a.repo / "catalog" / "catalog.jsonl"
    keep, gone = [], []
    for line in cat_path.read_text().splitlines():
        c = json.loads(line)
        (gone if c["path"] in paths else keep).append(c)
    if len(gone) != len(paths):
        raise SystemExit(f"{len(paths) - len(gone)} paths are not in the catalogue")
    for c in gone:
        (a.repo / c["path"]).unlink()
    cat_path.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in keep))
    summary_path = a.repo / "catalog" / "summary.json"
    summary = json.loads(summary_path.read_text())
    counts = collections.Counter((c["domain"], c["category"]) for c in keep)
    summary.update({"unique": len(keep), "training_eligible": sum(c["training_eligible"] for c in keep),
                    "by_domain": dict(collections.Counter(c["domain"] for c in keep)),
                    "categories": {f"{d}/{c}": n for (d, c), n in sorted(counts.items())}})
    summary.setdefault("unfiled_defective", []).append({"count": len(gone), "reason": a.reason,
                                                       "sample_ids": sorted(c["sample_id"] for c in gone)})
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    sign_catalog(a.repo, a.key)
    print(json.dumps({"unfiled": len(gone), "remaining": len(keep)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
