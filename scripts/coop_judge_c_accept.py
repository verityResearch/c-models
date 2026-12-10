#!/usr/bin/env python3
"""Turn coop-judge-c STAGE-2 accepts into an accepted-corpus dump for cmSamples (strict_c; no LLM, no key use here).

    python3 scripts/coop_judge_c_accept.py --result wf.json --prep <coop_judge_c_prepare out dir> --out accepted.dump \\
        [--run-id ID] [--min-spot-agreement 0.85] [--training-eligible]

Consumes the workflow result {accept:[ids], historical:[...], reject:[...], spot_agreement}. Gates, all enforced here:
  * spot_agreement below --min-spot-agreement refuses the whole run;
  * only `accept` ids are filed; the judged text (prep rows.jsonl) must equal the inventory candidate field for field (no truncation);
  * the inventory record must carry the strict-C oracle admission (oracle.admitted true) — the oracle, not the judge, is why it is in;
  * the deterministic evidence-code mismatch re-check (coop_prepare.mismatch) must be clean (a fact a propagated bucket can miss);
  * default acceptance is `coop_judge` / historical_review / training_eligible False (same conservative tag as the English coop judge);
    --training-eligible marks them training_eligible True, which is a bigger, owner-gated claim — use only on an explicit owner go.
The dump is filed afterwards with `cmsamples_catalog.py --accepted-corpus accepted.dump --incremental --quick-verify` and the owner key."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coop_prepare  # noqa: E402
from cli_judge_receipt import digest  # noqa: E402

FIELDS = ("instruction", "code", "testbench", "evidence")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--prep", type=Path, required=True, help="coop_judge_c_prepare out dir (rows.jsonl, inventory.kept.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--min-spot-agreement", type=float, default=0.85)
    ap.add_argument("--training-eligible", action="store_true", help="file accepts training_eligible (owner-gated; default historical)")
    a = ap.parse_args(argv)

    result = json.loads(a.result.read_text())
    spot = result.get("spot_agreement")
    if spot is not None and spot < a.min_spot_agreement:
        raise SystemExit(f"spot-check agreement {spot:.2f} is below {a.min_spot_agreement}: run refused")
    judged = {}
    for line in (a.prep / "rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            judged[r["id"]] = r
    inv = {r["id"]: r for r in json.loads((a.prep / "inventory.kept.json").read_text())["rows"]}

    lines, skipped = [], {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    train = bool(a.training_eligible)
    for rid in result.get("accept", []):
        j = judged.get(rid)
        r = inv.get(j["orig"]) if j else None
        if not r:
            skip("row not in inventory"); continue
        cand = r["candidate"]
        if any(str(j.get(f, "")) != str(cand.get(f, "")) for f in FIELDS):
            skip("judged text differs from the inventory candidate (truncated?)"); continue
        if not (r.get("oracle") or {}).get("admitted"):
            skip("no strict-C oracle admission on the inventory record"); continue
        why = coop_prepare.mismatch(str(cand.get("code", "")), str(cand.get("evidence", "")))
        if why:
            skip(f"deterministic evidence-code mismatch: {why}"); continue
        sample = digest({"domain": "strict_c", "candidate": cand})
        lines.append(json.dumps({
            "accepted": True, "acceptance": "coop_judge_c",
            "acceptance_scope": "training_eligible" if train else "historical_review",
            "training_eligible": train, "independent_evaluation_eligible": False,
            "candidate": cand, "domain": "strict_c", "id": r["id"],
            "binding": digest({"acceptance": "coop_judge_c", "id": r["id"], "sample_sha256": sample, "training": train}),
            "sample_sha256": sample, "content_key": r.get("content_key"),
            "coop": {"run": a.run_id, "stage": "c-quality", "spot_agreement": None if spot is None else round(spot, 3),
                     "oracle_admitted": True, "mutation_discriminating": True},
            "task": {"domain": "strict_c", "historical_origins": [{
                "raw_json": json.dumps({"domain": "strict_c", "candidate": cand, "oracle_admitted": True}, sort_keys=True),
                "origin": {**(o0 := (r.get("origins") or [{}])[0]), "host": "maple"}}]}}, sort_keys=True))
    head = "coop-judge-c-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    a.out.write_text(f"{head} {a.run_id or 'coop-judge-c'}\n" + "\n".join(lines) + ("\n" if lines else ""))
    print(json.dumps({"written": len(lines), "accept_in": len(result.get("accept", [])),
                      "historical": len(result.get("historical", [])), "training_eligible": train, "skipped": skipped}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
