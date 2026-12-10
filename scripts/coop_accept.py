#!/usr/bin/env python3
"""Turn cooperative-judge ACCEPT verdicts into an accepted-corpus dump for cmSamples (D-20261002-112). No LLM, no key use.

    python3 scripts/coop_accept.py --result result.json --rows OUT/rows.jsonl --inventory inv.json --out accepted.dump \\
        [--run-id ID] [--min-spot-agreement 0.85]

The dump is filed afterwards with `cmsamples_catalog.py --accepted-corpus accepted.dump --incremental --quick-verify` and the
owner key (clear-sign), exactly like the other accepted dumps. Gates, all enforced here:
  * only verdict == accept rows; a spot-check agreement below --min-spot-agreement refuses the whole run;
  * the text the judges read (OUT/rows.jsonl) must equal the inventory candidate field for field (no truncation): else the row is skipped;
  * the inventory row must carry the analyzer admission (oracle verification true) and an unchanged source line (hash re-checked);
  * records are historical review, training_eligible False (same as the live judges' accepts); canned_prose-flagged rows say so.
"""
from __future__ import annotations

import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import coop_prepare  # noqa: E402
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cli_judge_receipt import digest  # noqa: E402

FIELDS = ("instruction", "code", "testbench", "evidence")


def _source_line(path, line):
    with Path(path).open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if number == line:
                return raw.rstrip(b"\r\n")
    raise ValueError("source line missing")


def expand_v2(result: dict, plan: dict) -> tuple:
    """coop-judges-lean2 returns per-bucket decisions and residual verdicts, no member ids: expand them with plan.json.
    Buckets of a class NAME are those of all classes[] entries with that name concatenated in file order. Returns
    (verdict list in the v1 shape, skipped counts). A bucket whose reported size or audited ids do not match the plan is skipped whole."""
    flat = {}
    for c in plan["classes"]:
        flat.setdefault(c["name"], []).extend(c["buckets"])
    out, skipped = [], {}
    for v in result.get("residual_verdicts") or []:
        out.append({"id": v["id"], "verdict": v["verdict"], "flag": v.get("flag"), "reason": v.get("reason"), "source": v.get("source", "judge")})
    for b in result.get("buckets") or []:
        members = (flat.get(b["class"]) or [None] * 0)
        members = members[b["bucket"]] if 0 <= b["bucket"] < len(members) else None
        audited = {a["id"]: a for a in b.get("audited") or []}
        if members is None or len(members) != b.get("size") or not set(b.get("audited_ids") or []) <= set(members):
            skipped["bucket does not match plan.json"] = skipped.get("bucket does not match plan.json", 0) + 1
            continue
        for a in audited.values():
            out.append({"id": a["id"], "verdict": a["verdict"], "flag": a.get("flag"), "reason": a.get("reason"), "source": "audit"})
        if b.get("propagated"):
            for m in members:
                if m not in audited:
                    out.append({"id": m, "verdict": b["decision"], "flag": b.get("flag"),
                                "reason": f"{b['class']} bucket {b['bucket']}: {b.get('reason')}", "source": "propagated"})
    return out, skipped


def wilson_lower(agree: int, n: int, z: float = 1.96) -> float:
    if not n:
        return 0.0
    p = agree / n
    return (p + z * z / (2 * n) - z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / (1 + z * z / n)


def gate_ok(result: dict, tolerate_spot_missing: float, pooled: tuple | None = None) -> bool:
    """The workflow gate passed, or its ONLY failure is spot checks that never came back (at most `tolerate_spot_missing` of the
    sample) while every residual, tail and bucket verdict is present and the Wilson bound of the spot agreement still holds."""
    gate, cov, sp = result.get("gate") or {}, result.get("coverage") or {}, result.get("spot") or {}
    if gate.get("pass") is True:
        return True
    if pooled is not None:       # D-20261002-119: small batches are gated on the pooled spot checks of the whole run
        agree, n = pooled
        reason = str(gate.get("reason", ""))
        only_bound = reason.startswith("spot agreement Wilson lower bound") and "coverage gap" not in reason
        sampled = sp.get("agree", 0) + sp.get("disagree", 0)
        return bool(only_bound and sampled and sp.get("agree", 0) / sampled >= 0.85 and wilson_lower(agree, n) >= 0.85)
    # a missing bucket/residual/tail verdict only means those rows get no verdict and are not filed, so a small gap is safe
    complete = all((cov.get(f"{k}_got") or 0) >= (cov.get(f"{k}_expected") or 0) * (1 - tolerate_spot_missing)
                   for k in ("residual", "tail", "buckets"))
    sampled = sp.get("sampled", 0)
    return bool(tolerate_spot_missing and complete and sampled and "spot ok" in str(gate.get("reason", ""))
                and sp.get("missing", 0) <= tolerate_spot_missing * sampled and sp.get("wilson_lower", 0) >= 0.85
                and "duplicate ids" in str(gate.get("reason", "")) and ", 0 duplicate" in str(gate.get("reason", "")))


def build(result: dict, rows_path: Path, inventory: Path, out: Path, run_id: str = "", min_spot: float = 0.85, plan: dict | None = None,
          tolerate_spot_missing: float = 0.0, pooled: tuple | None = None) -> dict:
    pre_skipped = {}
    if "buckets" in result:                     # lean2 shape
        if plan is None:
            raise SystemExit("a lean2 result needs --plan plan.json")
        if not gate_ok(result, tolerate_spot_missing, pooled):
            raise SystemExit(f"workflow gate did not pass: {(result.get('gate') or {}).get('reason')}: run refused")
        result = dict(result)
        result["verdicts"], pre_skipped = expand_v2(result, plan)
        sp = result.get("spot") or {}
        n = (sp.get("agree", 0) + sp.get("disagree", 0))
        result["spot"] = {"sampled": n, "disagree_rate": (sp.get("disagree", 0) / n) if n else 1.0}
    spot = result.get("spot") or {}
    if spot.get("sampled", 0) and (1 - spot.get("disagree_rate", 1)) < min_spot:
        raise SystemExit(f"spot-check agreement {1 - spot['disagree_rate']:.2f} is below {min_spot}: run refused")
    inv = {r["id"]: r for r in json.loads(inventory.read_text())["rows"]}
    judged = {}
    for line in rows_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            judged[r["id"]] = r
    lines, skipped = [], dict(pre_skipped)

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for v in result["verdicts"]:
        if v.get("verdict") != "accept":
            continue
        j = judged.get(v["id"])
        r = inv.get(j["orig"]) if j else None
        if not r:
            skip("row not in inventory"); continue
        if any(str(j.get(f, "")) != str(r["candidate"].get(f, "")) for f in FIELDS):
            skip("judged text differs from the filed candidate (truncated?)"); continue
        why = coop_prepare.mismatch(str(r["candidate"].get("code", "")), str(r["candidate"].get("evidence", "")))
        if why:                                  # mechanical fact the judges can miss inside a propagated bucket
            skip(f"deterministic mismatch: {why}"); continue
        adm = r.get("admission") or {}
        if adm.get("source") != "analyzer_admission_record" or not (r.get("oracle") or {}).get("verification_success"):
            skip("no analyzer admission / oracle success"); continue
        origin = r["origins"][0]
        try:
            raw = _source_line(origin["source_file"], origin["line"])
            if hashlib.sha256(raw).hexdigest() != origin["row_sha256"]:
                raise ValueError
        except (ValueError, OSError):
            skip("source line changed or missing"); continue
        sample = digest({"domain": r["domain"], "candidate": r["candidate"]})
        lines.append(json.dumps({
            "accepted": True, "acceptance": "coop_judge", "acceptance_scope": "historical_review", "training_eligible": False,
            "candidate": r["candidate"], "domain": r["domain"], "id": r["id"],
            "binding": digest({"acceptance": "coop_judge", "row_sha256": origin["row_sha256"], "candidate_sha256": sample}),
            "sample_sha256": sample,
            "coop": {"run": run_id, "flag": v.get("flag"), "reason": v.get("reason"), "source": v.get("source"),
                     "spot_agreement": None if not spot.get("sampled") else round(1 - spot["disagree_rate"], 3)},
            "task": {"domain": r["domain"], "historical_origins": [{
                "raw_json": raw.decode("utf-8"),
                "origin": {"host": "hp", "path": origin["source_file"], "line": origin["line"], "row_sha256": origin["row_sha256"]}}]}},
            sort_keys=True))
    head = "coop-judged-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    out.write_text(f"{head} {run_id or 'coop'}\n" + "\n".join(lines) + ("\n" if lines else ""))
    return {"written": len(lines), "skipped": skipped, "flagged_canned_prose": sum(1 for l in lines if '"flag": "canned_prose"' in l)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--min-spot-agreement", type=float, default=0.85)
    ap.add_argument("--plan", type=Path, help="plan.json of coop_prepare (required for a coop-judges-lean2 result)")
    ap.add_argument("--tolerate-spot-missing", type=float, default=0.0,
                    help="accept a run whose only gate failure is this share of spot checks that returned nothing (default 0)")
    ap.add_argument("--pooled-spot", metavar="AGREE,N", help="spot agreement counts pooled over all batches of the run (D-20261002-119): "
                    "a batch whose only gate failure is the per-batch Wilson bound passes when its own raw agreement is at least 0.85 and the pooled bound is")
    a = ap.parse_args(argv)
    pooled = tuple(int(x) for x in a.pooled_spot.split(",")) if a.pooled_spot else None
    plan = json.loads(a.plan.read_text()) if a.plan else None
    print(json.dumps(build(json.loads(a.result.read_text()), a.rows, a.inventory, a.out, a.run_id, a.min_spot_agreement, plan, a.tolerate_spot_missing, pooled)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
