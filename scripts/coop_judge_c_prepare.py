#!/usr/bin/env python3
"""Strict-C cooperative-judge PREPARE: cross-corpus dedupe + fold in the stage-1 oracle verdicts + template grouping (no LLM).

Pipeline position: the pool's analyzer-ADMITTED quads -> this -> the coop-judge-c workflow (LLM stages 1b/2) -> coop_judge_c_accept.
Steps:
  1. Read the admitted inventory (rows with id + candidate{instruction, code, testbench, evidence} + provenance/oracle admission).
  2. Cross-corpus dedupe FIRST (standing rule) by frontier_acceptance.domain_content_key (strict_c exact-v1) against (a) each other
     and (b) an optional already-filed key set, so the judges never re-read a duplicate.
  3. Fold in scripts/coop_judge_c.py stage-1 output: any quad the oracle mutation probe marked `false_accept` becomes a DETERMINISTIC
     reject here (no LLM reads it); `not_admitted`/`infra` rows are dropped as not-judge-ready and reported.
  4. Delegate the surviving rows to coop_prepare.prepare() for canned-prose / evidence-code-mismatch classes and code-template
     buckets (its strict-C mismatch detectors already apply), carrying reasoning = candidate evidence.

    python3 scripts/coop_judge_c_prepare.py --inventory admitted_inv.json [--stage1 cjc_out.jsonl] [--filed-keys filed.json] <out dir>

out/: rows.jsonl (renumbered, FULL fields the judges read), plan.json (+ det_rejects now includes stage-1 false-accepts),
inventory.kept.json (deduped records with provenance, for the accept step), prepare.summary.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coop_prepare  # noqa: E402
from frontier_acceptance import domain_content_key  # noqa: E402
import coop_judge_c_claims  # noqa: E402


def _record_candidate(r):
    c = r.get("candidate") or {}
    return {"instruction": c.get("instruction", ""), "code": c.get("code", ""),
            "testbench": c.get("testbench", ""), "evidence": c.get("evidence", "")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventory", required=True, help="admitted inventory: {rows:[{id, candidate{...}, ...}]}")
    ap.add_argument("--stage1", default=None, help="coop_judge_c.py output jsonl (verdict pass/false_accept/not_admitted/infra)")
    ap.add_argument("--no-claims", action="store_true", help="skip the deterministic claim checks and the twin cap")
    ap.add_argument("--twin-cap", type=int, default=2, help="max structurally identical template twins sent to judging")
    ap.add_argument("--filed-keys", default=None, help="json list of already-filed strict_c content keys to dedupe against")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    inv = json.loads(Path(a.inventory).read_text())["rows"]

    stage1 = {}
    if a.stage1:
        for l in Path(a.stage1).read_text().splitlines():
            if l.strip():
                o = json.loads(l)
                stage1[o["id"]] = o.get("verdict")
    filed = set(json.loads(Path(a.filed_keys).read_text())) if a.filed_keys else set()

    seen, kept, stage1_rej, dropped_not_admitted, dup = {}, [], [], 0, 0
    claim_rej, twin_deferred, twin_count = [], [], {}
    for r in inv:
        cand = _record_candidate(r)
        v = stage1.get(r["id"])
        if v in ("not_admitted", "infra", None) and stage1:   # only keep oracle-confirmed-admitted rows once stage 1 has run
            dropped_not_admitted += 1 if v in ("not_admitted", "infra") else 0
            if v in ("not_admitted", "infra"):
                continue
        key = domain_content_key({"domain": "strict_c", "candidate": cand})
        if key in filed or key in seen:
            dup += 1
            continue
        seen[key] = r["id"]
        if v == "false_accept":
            stage1_rej.append(r["id"])          # deterministic reject: the oracle mutation probe found a non-discriminating testbench
            continue
        if not a.no_claims:
            why = coop_judge_c_claims.claim_defect(cand)      # reject-only, no LLM, no sandbox: provably inconsistent rows
            if why:
                claim_rej.append((r["id"], why))
                continue
            tk = coop_judge_c_claims.twin_key(cand)
            twin_count[tk] = twin_count.get(tk, 0) + 1
            if twin_count[tk] > a.twin_cap:                    # near-identical template twins add tokens, not information
                twin_deferred.append(r["id"])
                continue
        kept.append({**r, "candidate": cand, "content_key": key})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inventory.kept.json").write_text(json.dumps({"rows": kept}))
    rows = [{"id": r["id"], **r["candidate"]} for r in kept]
    summary = coop_prepare.prepare(rows, out)
    # merge the stage-1 oracle false-accepts into the plan's deterministic rejects so the workflow never sends them to a model
    plan = json.loads((out / "plan.json").read_text())
    plan.setdefault("det_rejects", []).extend({"id": i, "reason": "stage-1 oracle mutation probe: non-discriminating testbench"}
                                              for i in stage1_rej)
    plan["det_rejects"].extend({"id": i, "reason": "claim check: " + why} for i, why in claim_rej)
    (out / "plan.json").write_text(json.dumps(plan))
    (out / "deferred_twins.json").write_text(json.dumps(twin_deferred))
    summary.update({"deduped_out": dup, "stage1_false_accepts": len(stage1_rej),
                    "dropped_not_admitted": dropped_not_admitted, "claim_rejects": len(claim_rej),
                    "twin_deferred": len(twin_deferred), "kept_for_judging": len(kept)})
    (out / "prepare.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
