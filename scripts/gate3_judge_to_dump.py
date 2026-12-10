#!/usr/bin/env python3
"""Turn mw-worker's gate-3 judge set (originals admitted by `admit_c_quad`, mutants rejected) into judge tier rows for cmSamples
(owner delegated to cmDev + agent, 2026-10-09; D-20261002-123).

    python3 scripts/gate3_judge_to_dump.py --work /tmp/judge-work --out judge.dump [--eval-groups 30]

Reads entries.jsonl (id, role original|mutant, mode, family, code, testbench, instruction, reasoning), results.jsonl (admitted,
failure_kind per id) and structure_keys.jsonl (structure key per original); SHA256SUMS is verified first. Each entry becomes one
`judge` row: task = the quad to judge, independent_solve = the gate layers the judge is expected to run, candidate_answer = the
submitted program, review = the verdict (`Verdict: admit.` or `Verdict: reject.` with the failure kind). Structure groups (an
original with its mutants) stay whole: the `--eval-groups` lowest structure keys in sorted order are filed use=evaluation_only
(split eval), every other group split train. Nothing here re-runs the gate: the verdicts are the frozen results, which the filing
agent re-checked on a 24-row sample before filing."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cli_judge_receipt import digest  # noqa: E402

SYSTEM = ("You are the strict-C admission judge. Decide whether the submitted C program may be admitted to a verified dataset: it must "
          "compile under -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer with ASan/UBSan, pass its testbench, and the testbench must "
          "reject a known-wrong variant. Answer with `Verdict: admit.` or `Verdict: reject.` followed by the failure kind.")
SOLVE = ("[independent_solve] Gate layers: (1) strict compile with the oracle flags, (2) sanitizer build, (3) testbench execution, "
         "(4) testbench adequacy against a known-wrong stub, (5) forced-edge overflow audit, (6) reasoning check.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-groups", type=int, default=30)
    a = ap.parse_args(argv)
    r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=a.work, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("SHA256SUMS failed: " + r.stdout[-300:])
    entries = [json.loads(l) for l in (a.work / "entries.jsonl").read_text().splitlines() if l.strip()]
    results = {json.loads(l)["id"]: json.loads(l) for l in (a.work / "results.jsonl").read_text().splitlines() if l.strip()}
    skeys = {json.loads(l)["id"]: json.loads(l)["structure_key"] for l in (a.work / "structure_keys.jsonl").read_text().splitlines() if l.strip()}
    originals = {e["id"]: e for e in entries if e.get("role") != "mutant"}
    group_of = {}
    for e in entries:
        oid = e["id"] if e.get("role") != "mutant" else e.get("original_id") or e["id"].rsplit("_", 1)[0]
        if oid not in originals:                     # mutant ids embed the original id as a prefix in this set
            cands = [o for o in originals if e["id"].startswith(o)]
            oid = max(cands, key=len) if cands else None
        if oid is None or oid not in skeys:
            raise SystemExit(f"no structure group for {e['id']}")
        group_of[e["id"]] = skeys[oid]
    eval_keys = set(sorted(set(skeys.values()))[:a.eval_groups])
    lines, n_eval = [], 0
    for i, e in enumerate(entries, 1):
        res = results[e["id"]]
        verdict = "admit" if res["admitted"] is True else "reject"
        kind = res.get("failure_kind") or ""
        review = f"Verdict: {verdict}." + (f" Failure kind: {kind}." if verdict == "reject" else " All gate layers passed.")
        task = (f"Judge this strict-C submission.\n\nInstruction:\n{e.get('instruction', '')}\n\nReasoning claimed:\n{e.get('reasoning', '')}\n\n"
                f"Testbench:\n```c\n{e['testbench'].rstrip()}\n```")
        candidate = {"system": SYSTEM, "task": task, "independent_solve": SOLVE,
                     "candidate_answer": f"Candidate program:\n```c\n{e['code'].rstrip()}\n```", "review": review, "verdict": verdict}
        split = "eval" if group_of[e["id"]] in eval_keys else "train"
        n_eval += split == "eval"
        raw = {"split": split, "structure_id": group_of[e["id"]], "role": e.get("role") or "original", "mode": e.get("mode"),
               "family": e.get("family"), "gate_failure_kind": kind, "source_id": e["id"], "gate": "admit_c_quad (slate, 2026-10-09)"}
        sample = digest({"domain": "judge", "candidate": candidate})
        line = json.dumps(raw, sort_keys=True)
        lines.append(json.dumps({
            "accepted": True, "acceptance": "gate_verified", "training_eligible": split == "train", "independent_evaluation_eligible": False,
            "candidate": candidate, "domain": "judge", "id": f"gate3:{e['id']}",
            "binding": digest({"acceptance": "gate_verified", "source_id": e["id"], "sample_sha256": sample}), "sample_sha256": sample,
            "structure_id": group_of[e["id"]],
            "task": {"domain": "judge", "historical_origins": [{"raw_json": line, "origin": {
                "host": "hp", "path": f"{a.work}/T1V1/strict-c-judge/{split}.jsonl", "line": i,
                "row_sha256": hashlib.sha256(line.encode()).hexdigest()}}]}}, sort_keys=True))
    head = "gate-verified-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    a.out.write_text(f"{head} gate3-judge\n" + "\n".join(lines) + "\n")
    print(json.dumps({"rows": len(lines), "eval_rows": n_eval, "groups": len(set(group_of.values())), "eval_groups": len(eval_keys)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
