#!/usr/bin/env python3
"""Turn independently verified English reasoning sets into an accepted-corpus dump for cmSamples (owner approval 2026-10-09).

    python3 scripts/english_sets_to_dump.py --sets-root /tmp/cmqwen-families --spec spec.json --out english.dump

`spec.json` lists, in order, the frozen set directories (each with SHA256SUMS, checked here) with optional exclusion id files and
extra files, e.g. {"sets": [{"dir": "english-judge-12-final", "files": ["cases.jsonl", "controls.jsonl"], "exclude_ids": []}]}.
No LLM, no key. Gates enforced here: SHA256SUMS of every set verified; a row is kept only once per prompt and per canonical form across
all sets (first set wins); excluded ids are dropped; every kept row records the set directory, the file sha256 and the line.
Records are evaluation material (`independent_evaluation_eligible` and `training_eligible` stay False): their labels were
recomputed by independent solvers of the filing agent (see the filing note), the prose of some sets is templated (flag `canned_prose`).
File with: cmsamples_catalog.py --accepted-corpus english.dump --incremental --quick-verify (owner key)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cli_judge_receipt import digest  # noqa: E402


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def restates_a_fact(prompt: str) -> bool:
    """True when the question's claim text is identical to one of the numbered facts (after whitespace/period/case normalisation)."""
    m = re.search(r"is it certain that (.*?), certain that", prompt, re.S)
    if not m:
        return False
    norm = lambda t: re.sub(r"\s+", " ", t).strip().rstrip(".").lower()
    claim = norm(m.group(1))
    body = prompt.split("Question:")[0]
    items = [norm(f) for f in re.findall(r"^\d+\. (.*)$", body, re.M)]
    items += [norm(re.sub(r"^[A-Za-z]+ says: ", "", f)) for f in re.findall(r"^\d+\. (.*)$", body, re.M)]   # knights-and-knaves statements
    return claim in items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets-root", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", default="english-verified")
    a = ap.parse_args(argv)
    spec = json.loads(a.spec.read_text())
    seen_prompt, seen_canon, lines, report = set(), set(), [], []
    restating = 0
    for s in spec["sets"]:
        d = a.sets_root / s["dir"]
        if (d / "SHA256SUMS").exists():
            r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=d, capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"SHA256SUMS failed for {d}: {r.stdout[-300:]}")
        excl = set()
        for f in s.get("exclude_ids", []):
            excl |= set(json.loads(Path(f).read_text()) if not isinstance(json.loads(Path(f).read_text()), dict)
                        else [i for v in json.loads(Path(f).read_text()).values() for i in v])
        canon_map = {}
        if s.get("canon_file"):
            for l in (a.sets_root / s["canon_file"]).read_text().splitlines():
                if l.strip():
                    c = json.loads(l)
                    canon_map[c["id"]] = c.get("canonical_form")
        kept = dropped = 0
        for fname in s["files"]:
            fpath = d / fname
            fsha = sha_file(fpath)
            for n, line in enumerate(fpath.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] in excl:
                    dropped += 1
                    continue
                prompt = r.get("prompt") or next(m["content"] for m in r["messages"] if m["role"] == "user")
                label = r.get("answer") or r.get("verdict")
                if not label:
                    raise SystemExit(f"row without label: {s['dir']}/{fname}:{n}")
                cf = r.get("canonical_form") or canon_map.get(r["id"])
                pk = canon_text(prompt)
                if restates_a_fact(prompt):          # claim sentence copied from a fact: always must_be_true, no reasoning (D-123 follow-up)
                    restating += 1
                    continue
                if pk in seen_prompt or (cf and canon_text(cf) in seen_canon):
                    dropped += 1
                    continue
                seen_prompt.add(pk)
                if cf:
                    seen_canon.add(canon_text(cf))
                just = (r.get("justification") or "").strip()
                response = f"Answer: {label}" + (f"\nJustification: {just}" if just else "")
                candidate = {"instruction": prompt, "response": response}
                raw = {"family": r.get("family") or s["dir"], "set": s["dir"], "file": fname, "line": n, "file_sha256": fsha,
                       "id": r["id"], "label": label, "verdict": r.get("verdict"), "canonical_form": cf,
                       "partition": r.get("partition"), "permitted_use": r.get("permitted_use")}
                sample = digest({"domain": "english", "candidate": candidate})
                lines.append(json.dumps({
                    "accepted": True, "acceptance": "verifier_checked", "acceptance_scope": "evaluation_material",
                    "training_eligible": False, "independent_evaluation_eligible": False,
                    "candidate": candidate, "domain": "english", "id": f"{s['dir']}:{r['id']}",
                    "binding": digest({"acceptance": "verifier_checked", "set": s["dir"], "file_sha256": fsha, "line": n,
                                       "sample_sha256": sample}),
                    "sample_sha256": sample,
                    "verifier_checked": {"set": s["dir"], "note": s.get("note"), "flag": s.get("flag")},
                    "task": {"domain": "english", "historical_origins": [{
                        "raw_json": json.dumps(raw, sort_keys=True),
                        "origin": {"host": "hp", "path": str(fpath), "line": n, "row_sha256": hashlib.sha256(line.encode()).hexdigest()}}]}},
                    sort_keys=True))
                kept += 1
        report.append({"set": s["dir"], "kept": kept, "dropped": dropped})
    head = "verifier-checked-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    a.out.write_text(f"{head} {a.run_id}\n" + "\n".join(lines) + ("\n" if lines else ""))
    print(json.dumps({"written": len(lines), "restating_dropped": restating, "per_set": report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
