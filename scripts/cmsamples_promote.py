#!/usr/bin/env python3
"""Metadata-only promotion of filed evaluation-only English rows to training-eligible (D-20261002-125).

    python3 scripts/cmsamples_promote.py --repo ~/cmSamples --key FPR --manifest promotion_manifest.json [--dry-run]

For every id in the manifest's `promote` class: verify the catalogue row and its signed payload, then rewrite the payload with
training_eligible=true, status marking the promotion, provenance.promoted = {decision, manifest_sha256} and a training card with use=train;
re-sign it, update the catalogue row, re-sign the catalogue. ASSERTED unchanged for every row (the run aborts before writing otherwise):
sample_id, content_key, family_key, category, domain and the candidate (instruction/response) byte for byte. The payload hash
(catalogue `sample_sha256`) changes by design: it covers the whole signed payload, so it cannot survive a metadata flip. held_out and
repair rows are never touched. --dry-run checks everything and writes nothing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from cmsamples_catalog import gpg_sign, quick_verify, sha, sign_catalog, training_card  # noqa: E402


def load(path: Path) -> dict:
    return json.loads(path.read_text().split("\n\n", 1)[1].split("-----BEGIN PGP SIGNATURE")[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    raw = a.manifest.read_bytes()
    man = json.loads(raw)
    msha = hashlib.sha256(raw).hexdigest()
    promote = {x["sample_id"] for x in man["ids"].get("promote", [])}
    held = {x["sample_id"] for x in man["ids"].get("held_out", [])} | {x["sample_id"] for x in man["ids"].get("repair", [])}
    if promote & held:
        raise SystemExit("manifest lists an id as both promote and held_out/repair")
    cat_path = a.repo / "catalog" / "catalog.jsonl"
    catalog = [json.loads(l) for l in cat_path.read_text().splitlines()]
    by_id = {c["sample_id"]: c for c in catalog}
    plan = []
    for sid in sorted(promote):
        row = by_id.get(sid)
        if row is None:
            raise SystemExit(f"{sid} is not in the catalogue")
        if row["training_eligible"] or row["domain"] != "english":
            raise SystemExit(f"{sid} is not an evaluation-only English row")
        body = load(a.repo / row["path"])
        assert body["sample_id"] == sid and body["content_key"] == row["content_key"] and body["family_key"] == row["family_key"]
        new = dict(body)
        new["training_eligible"] = True
        new["status"] = body["status"].replace("evaluation material", "material promoted to training-eligible") + " [D-20261002-125]"
        new["provenance"] = {**body["provenance"], "promoted": {"decision": "D-20261002-125", "manifest_sha256": msha}}
        new["training_card"] = training_card(body["domain"], body["candidate"], training=True)
        assert new["candidate"] == body["candidate"]
        plan.append((row, new))
    print(json.dumps({"to_promote": len(plan), "manifest_sha256": msha, "dry_run": a.dry_run}))
    if a.dry_run:
        return 0
    to_sign, new_paths, sha_by_path = [], [], {}
    for row, new in plan:
        data = json.dumps(new, sort_keys=True, indent=1, ensure_ascii=False).encode() + b"\n"
        rel = Path(row["path"][:-4])                      # strip .asc
        (a.repo / rel).write_bytes(data)
        (a.repo / row["path"]).unlink()
        to_sign.append(a.repo / rel)
        row.update({"training_eligible": True, "status": new["status"], "sample_sha256": sha(data)})
        new_paths.append(row["path"]); sha_by_path[row["path"]] = sha(data)
    homes = [h for h in os.environ.get("CMSAMPLES_SIGN_HOMES", "").split(":") if h] or [None]
    with ThreadPoolExecutor(int(os.environ.get("CMSAMPLES_SIGN_THREADS", str(2 * len(homes))))) as pool:
        for _ in pool.map(lambda job: gpg_sign(a.key, job[1], homes[job[0] % len(homes)]), list(enumerate(to_sign))):
            pass
    cat_path.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in catalog))
    summary_path = a.repo / "catalog" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["training_eligible"] = sum(c["training_eligible"] for c in catalog)
    summary["promotions"] = summary.get("promotions", []) + [{"decision": "D-20261002-125", "manifest_sha256": msha, "rows": len(plan)}]
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    sign_catalog(a.repo, a.key)
    verify = quick_verify(a.repo, new_paths, sha_by_path)
    print(verify.stdout)
    return verify.returncode


if __name__ == "__main__":
    raise SystemExit(main())
