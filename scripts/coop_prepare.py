#!/usr/bin/env python3
"""Deterministic triage for the lean cooperative judge workflow (D-20261002-110): no LLM, no tokens.

    python3 scripts/coop_prepare.py <rows.jsonl> <out dir>

Reads rows (fields id, code, evidence, instruction ...), sorts them so that rows of one template are adjacent, renumbers them
rNNNN (row rNNNN is line NNNN+1 of out/rows.jsonl) and writes out/plan.json:
  classes   rows sharing a recognisable defect (candidates, never verdicts): canned_family_prose (most evidence sentences are
            shared by >= MIN_CLASS rows), evidence_code_mismatch (signed-overflow/switch claims the code cannot support)
  groups    near-duplicate templates (normalised code shared by >= MIN_GROUP rows) that are in no class
  residual  everything else
The workflow audits a few members of each class/group with a judge and propagates the audited verdict, so most rows are never
read by a model.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

MIN_CLASS = 5
MIN_GROUP = 5
MAX_BUCKET = 40      # larger template buckets are split into consecutive chunks so each chunk gets its own audit and spot check


def norm_text(s: str) -> str:
    s = re.sub(r"\d+", "N", s.lower())
    s = re.sub(r"\b[a-z]+_n\b|\b[a-z]{1,4}_[a-z]*n[a-z]*\b", "ID", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_code(s: str) -> str:
    s = re.sub(r"\d+", "N", s)
    s = re.sub(r"\b([A-Za-z]+)_N\b", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def mismatch(code: str, evidence: str) -> str | None:
    ev = evidence.lower()
    unsigned_only = "unsigned" in code and not re.search(r"(?<!un)\bsigned\b", code) and not re.search(r"\bint\s+\w+\s*=", code)
    if unsigned_only and re.search(r"signed[- ]overflow|floored mod|int32-c|int30-c", ev) and "unsigned" not in ev:
        return "unsigned code, evidence reasons about signed overflow"
    helpers = re.findall(r"^static\s+(\w[\w\s\*]*?)\s+\w+\s*\(", code, re.M)     # D-20261002-119: helpers all unsigned, int only in the entry point
    if helpers and all(t.strip().startswith("unsigned") for t in helpers) and re.search(r"signed[- ]overflow|int32-c|int30-c", ev) and "unsigned" not in ev:
        return "unsigned helpers, evidence reasons about signed overflow"
    if "switch" in ev and "switch" not in code and not re.search(r"\bif\b", code):
        return "evidence claims switch/if control flow, code has neither"
    return None


def prepare(rows: list, out: Path) -> dict:
    keyed = [(norm_code(r.get("code", ""))[:400], i, r) for i, r in enumerate(rows)]
    keyed.sort(key=lambda t: (t[0], t[1]))
    ordered = [t[2] for t in keyed]
    out.mkdir(parents=True, exist_ok=True)
    renum = []
    with (out / "rows.jsonl").open("w") as fh:
        for n, r in enumerate(ordered):
            rid = f"r{n:04d}"
            renum.append((rid, r))
            fh.write(json.dumps({**r, "orig": r.get("id"), "id": rid}, ensure_ascii=False) + "\n")
    code_groups, mism = defaultdict(list), defaultdict(list)
    sent_count = defaultdict(int)         # sentence-level boilerplate: a normalised sentence shared by many rows
    row_sents = {}
    for rid, r in renum:
        sents = {norm_text(x) for x in re.split(r"(?<=[.;])\s+", str(r.get("evidence", ""))) if len(x) > 20}
        row_sents[rid] = sents
        for x in sents:
            sent_count[x] += 1
    canned_rows = []
    for rid, sents in row_sents.items():
        if sents and sum(1 for x in sents if sent_count[x] >= MIN_CLASS) / len(sents) >= 0.7:
            canned_rows.append(rid)
    for rid, r in renum:
        code_groups[norm_code(str(r.get("code", "")))[:400]].append(rid)
        why = mismatch(str(r.get("code", "")), str(r.get("evidence", "")))
        if why:
            mism[why].append(rid)
    code_key = {rid: norm_code(str(r.get("code", "")))[:80] for rid, r in renum}

    def buckets(ids):          # one bucket per code template: the audit samples every bucket, the verdict propagates per bucket
        b = defaultdict(list)
        for i in ids:
            b[code_key[i]].append(i)
        out = []
        for ids_ in b.values():
            out += [ids_[i:i + MAX_BUCKET] for i in range(0, len(ids_), MAX_BUCKET)]
        return out

    classes, used = [], set()
    # D-20261002-113: a mismatch is a mechanical fact (unsigned-only code with signed-overflow reasoning; a claimed switch/if flow
    # the code does not have). Judges disagreed with themselves on it (84 percent spot agreement), so it is decided here,
    # without an LLM: the rows are rejects (mismatched prose) and never reach a model.
    det = [{"id": i, "reason": why} for why, ids in mism.items() for i in ids]
    for why, ids in mism.items():
        used.update(ids)
    canned_ids = [i for i in canned_rows if i not in used]
    if canned_ids:
        classes.append({"name": "canned_family_prose", "reason": "70+ percent of the evidence sentences are shared by %d+ rows" % MIN_CLASS, "buckets": buckets(canned_ids)}); used.update(canned_ids)
    groups = []
    for ids in code_groups.values():
        rest = [i for i in ids if i not in used]
        if len(rest) >= MIN_GROUP:
            groups.append({"ids": rest}); used.update(rest)
    residual = [rid for rid, _ in renum if rid not in used]
    plan = {"count": len(renum), "classes": classes, "groups": groups, "residual": residual, "det_rejects": det}
    (out / "plan.json").write_text(json.dumps(plan))
    return {"det_rejects": len(det), "rows": len(renum), "class_rows": sum(len(b) for c in classes for b in c["buckets"]), "group_rows": sum(len(g["ids"]) for g in groups),
            "residual": len(residual), "classes": [(c["name"], sum(len(b) for b in c["buckets"]), len(c["buckets"])) for c in classes], "groups": len(groups)}


def rows_from_inventory(inventory: Path, select: Path | None = None) -> list:
    """Judge-input rows (FULL, untruncated candidate fields) from an analyzer-admitted inventory (D-20261002-112)."""
    inv = json.loads(inventory.read_text())["rows"]
    keep = set(json.loads(select.read_text())) if select else None
    out = []
    for r in inv:
        if keep is not None and r["id"] not in keep:
            continue
        c = r["candidate"]
        out.append({"id": r["id"], "instruction": c.get("instruction", ""), "code": c.get("code", ""),
                    "testbench": c.get("testbench", ""), "evidence": c.get("evidence", "")})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--inventory":      # coop_prepare.py --inventory inv.json [--select ids.json] out
        inv, sel, out = Path(sys.argv[2]), None, Path(sys.argv[-1])
        if "--select" in sys.argv:
            sel = Path(sys.argv[sys.argv.index("--select") + 1])
        rows = rows_from_inventory(inv, sel)
    else:
        rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
        out = Path(sys.argv[2])
    print(json.dumps(prepare(rows, out)))
