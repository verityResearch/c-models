#!/usr/bin/env python3
"""Promotion manifest for D-20261002-125: which filed evaluation-only English rows may become training-eligible.

    python3 scripts/promotion_manifest.py --repo ~/cmSamples --out DIR [--hold-out SET ...]

Classes (every filed English evaluation-material row lands in exactly one):
  promote   complete and valid: independent-solver label (filing gate), justification >= 80 characters, set not held out
  repair    label but no usable reasoning (justification < 80 characters): generate and independently check a derivation first
  held_out  sets the owner holds out ("Yes, hold those sets out"): never promoted, never trained on
Writes DIR/promotion_manifest.json ({classes, per_set, ids, sha256 of the id lists}) and prints its sha256. Reads the catalogue and the signed
payloads only; changes nothing. The re-sign step consumes this manifest and asserts every sample_sha256 is unchanged."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_HELD_OUT = ("english-mix-1-v2", "english-mix-2-v2", "english-utest-1")


def load(path: Path) -> dict:
    return json.loads(path.read_text().split("\n\n", 1)[1].split("-----BEGIN PGP SIGNATURE")[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hold-out", nargs="*", default=list(DEFAULT_HELD_OUT))
    ap.add_argument("--min-justification", type=int, default=80)
    a = ap.parse_args(argv)
    held = set(a.hold_out)
    ids = defaultdict(list)
    per_set = defaultdict(Counter)
    for line in (a.repo / "catalog" / "catalog.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["domain"] != "english" or r["training_eligible"] or "evaluation material" not in r["status"]:
            continue
        d = load(a.repo / r["path"])
        origin = (d.get("origins") or [{}])[0]
        raw = json.loads(origin.get("raw_json", "{}")) if origin else {}
        sset = raw.get("set") or (d.get("provenance", {}).get("id", "").split(":")[0])
        resp = d["candidate"]["response"]
        just = resp.split("Justification:", 1)[1].strip() if "Justification:" in resp else ""
        cls = "held_out" if sset in held else "promote" if len(just) >= a.min_justification else "repair"
        ids[cls].append({"sample_id": r["sample_id"], "sample_sha256": r["sample_sha256"], "set": sset})
        per_set[sset][cls] += 1
    a.out.mkdir(parents=True, exist_ok=True)
    for c in ids:
        ids[c].sort(key=lambda x: x["sample_id"])
    man = {"decision": "D-20261002-125", "held_out_sets": sorted(held), "min_justification": a.min_justification,
           "classes": {c: len(v) for c, v in ids.items()},
           "per_set": {s: dict(c) for s, c in sorted(per_set.items())},
           "id_list_sha256": {c: hashlib.sha256("\n".join(x["sample_id"] for x in v).encode()).hexdigest() for c, v in ids.items()},
           "ids": ids}
    body = json.dumps(man, sort_keys=True, indent=1)
    (a.out / "promotion_manifest.json").write_text(body)
    print(json.dumps({"classes": man["classes"], "manifest_sha256": hashlib.sha256(body.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
