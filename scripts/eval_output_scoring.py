"""Judge-scored evaluation of model outputs on the frozen teacher eval set (D-20261002-18).

build:   outputs.jsonl ({sample_id, model_tag, output}) + eval-scorer.json -> tier-style inventory
         (domain teacher, kind eval_output). These are evaluation records, never filed to cmSamples.
collate: inventory + the controller queue db -> per-model verdicts and correct rates, with exact-match
         results on the exact_json cases reported alongside. Identical outputs share one judged row.

    python3 scripts/eval_output_scoring.py build --outputs o.jsonl --scorer eval-scorer.json --out inv.json
    python3 scripts/eval_output_scoring.py collate --inventory inv.json --queue queue.sqlite3 --out report.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cli_judge_receipt import digest  # noqa: E402
from frontier_acceptance import domain_content_key  # noqa: E402
import tier_judge_view as tier  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def candidate_from(case: dict, output: str) -> dict:
    return {"target_domain": case["target_domain"], "behavior": case["behavior"], "system": case["system"],
            "turns": case["turns"], "response": output}


def _row(case: dict, raw: bytes, line: int, source: Path, tag: str) -> dict | None:
    output = json.loads(raw)["output"]
    if not isinstance(output, str) or not output.strip():
        return None  # empty output is scored incorrect without spending a call
    candidate = candidate_from(case, output)
    return {"id": digest({"domain": "teacher", "candidate": candidate}), "domain": "teacher", "kind": "eval_output",
            "candidate": candidate, "tier": case["tier"], "split": "eval", "structure_id": None,
            "origins": [{"source_file": str(source), "line": line, "row_sha256": _sha(raw)}],
            "sample_id": case["sample_id"], "model_tag": tag}


def build(outputs: Path, scorer: Path, out: Path) -> dict:
    doc = json.loads(scorer.read_text())
    cases = {c["sample_id"]: c for c in doc["cases"]}
    seen, rows, empty = set(), [], []
    for line, raw in enumerate(outputs.read_bytes().splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        if set(item) != {"sample_id", "model_tag", "output"} or item["sample_id"] not in cases:
            raise ValueError(f"line {line}: unexpected output record")
        key = (item["sample_id"], item["model_tag"])
        if key in seen:
            raise ValueError(f"line {line}: duplicate {key}")
        seen.add(key)
        row = _row(cases[item["sample_id"]], raw, line, outputs, item["model_tag"])
        (empty if row is None else rows).append(row if row else key)
    tags = sorted({t for _, t in seen})
    if any(len({k for k in seen if k[1] == t}) != len(cases) for t in tags):
        raise ValueError("every model_tag must cover all eval cases")
    unique = list({r["id"]: r for r in rows}.values())
    inv = {"kind": "eval_output_inventory", "scorer_sha256": _sha(scorer.read_bytes()),
           "eval_cases_sha256": doc["eval_cases_sha256"], "model_tags": tags, "scored_rows": len(rows),
           "unique_judged_rows": len(unique), "empty_outputs": [list(e) for e in empty],
           "judge_calls_if_all_unique": 2 * -(-len(unique) // 4), "rows": rows}
    out.write_text(json.dumps(inv, indent=1, sort_keys=True))
    return inv


def verify_row(row: dict, scorer: Path | None = None) -> None:
    """Re-derive an eval_output row from its source line; the source file is the outputs jsonl."""
    origin = row["origins"][0]
    with Path(origin["source_file"]).open("rb") as stream:
        raw = stream.read().splitlines()[origin["line"] - 1]
    if _sha(raw) != origin["row_sha256"]:
        raise ValueError("eval output source row changed")
    item = json.loads(raw)
    if (item["sample_id"], item["model_tag"]) != (row["sample_id"], row["model_tag"]):
        raise ValueError("eval output identity differs from source")
    tier.validate("teacher", row["candidate"])
    if row["candidate"]["response"] != item["output"]:
        raise ValueError("eval output candidate differs from source")


def answer_candidates(response: str) -> list:
    """Parsed answers to compare with an expected JSON value, most specific first: the whole response, the text
    after the last `Final:` line (derivation before the answer, D-20261002-35), and the last JSON object in the
    text. The same extractor scores every model; the frozen eval cases are unchanged."""
    found = []

    def add(text):
        try:
            found.append(json.loads(text))
        except Exception:
            pass

    add(response)
    for line in reversed(response.splitlines()):
        if line.strip().startswith("Final:"):
            add(line.strip()[len("Final:"):].strip())
            break
    decoder, last = json.JSONDecoder(), None
    for i, ch in enumerate(response):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(response[i:])
            except ValueError:
                continue
            last = obj
    if last is not None:
        found.append(last)
    return found


def collate(inventory: Path, queue, scorer: Path, out: Path, carried: Path | None = None) -> dict:
    inv = json.loads(inventory.read_text())
    doc = json.loads(scorer.read_text())
    if _sha(scorer.read_bytes()) != inv["scorer_sha256"]:
        raise ValueError("scorer file differs from the one the inventory was built from")
    cases = {c["sample_id"]: c for c in doc["cases"]}
    verdict = {}
    for q in ([queue] if isinstance(queue, (str, Path)) else queue):  # several runs of the same judge model
        db = sqlite3.connect(f"file:{q}?mode=ro", uri=True)
        for (result,) in db.execute("SELECT result FROM jobs WHERE result IS NOT NULL"):
            for o in json.loads(result)["outcomes"]:
                verdict[o["id"]] = o["status"]
    # Rows whose output equals an authored reference that the acceptance run already judged and accepted.
    carry = set(json.loads(carried.read_text())) if carried else set()
    for i in carry:
        verdict.setdefault(i, "judge_accept")
    by_content = {r["id"]: verdict.get(r["id"]) for r in inv["rows"]}
    report = {"inventory_sha256": _sha(inventory.read_bytes()), "carried_from_acceptance_rows": len(carry), "per_model": {}}
    for tag in inv["model_tags"]:
        stats = collections.Counter()
        exact = collections.Counter()
        details = []
        rows = [r for r in inv["rows"] if r["model_tag"] == tag]
        empty = {sid for sid, t in inv["empty_outputs"] if t == tag}
        for r in rows:
            v = by_content[r["id"]]
            stats[v or "unjudged"] += 1
            case = cases[r["sample_id"]]
            if case["mode"] == "exact_json":
                ok = case["expected_json"] in answer_candidates(r["candidate"]["response"])
                exact["match" if ok else "mismatch"] += 1
            details.append({"sample_id": r["sample_id"], "tier": r["tier"], "behavior": r["candidate"]["behavior"], "status": v})
        total = len(rows) + len(empty)
        report["per_model"][tag] = {
            "cases": total, "empty_outputs": len(empty), "judge_statuses": dict(stats),
            "unjudged": stats.get("unjudged", 0),
            "correct_rate": (stats.get("judge_accept", 0) / total) if total else None,
            "exact_match_cases": dict(exact), "details": details}
    out.write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--outputs", type=Path, required=True)
    b.add_argument("--scorer", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collate")
    c.add_argument("--inventory", type=Path, required=True)
    c.add_argument("--queue", type=Path, required=True, action="append", help="repeatable: queue db of each run")
    c.add_argument("--scorer", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--carried", type=Path, help="JSON list of row ids carried over as accepted")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        inv = build(a.outputs, a.scorer, a.out)
        print(json.dumps({k: v for k, v in inv.items() if k != "rows"}))
    else:
        rep = collate(a.inventory, a.queue, a.scorer, a.out, a.carried)
        print(json.dumps({t: {k: v for k, v in m.items() if k != "details"} for t, m in rep["per_model"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
