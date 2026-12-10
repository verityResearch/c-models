#!/usr/bin/env python3
"""Turn frozen, independently gated English train bundles into an accepted-corpus dump for cmSamples (owner: "Yes, confirmed",
2026-10-09 AskUserQuestion: NEW generated English rows may be filed training-eligible, eval share evaluation-only; D-20261002-125).

    python3 scripts/english_train_to_dump.py --root /tmp/cmqwen-families --dirs train-a-1 train-b-2 ... --out english_train.dump [--note KEY=VALUE ...]

Each dir has SHA256SUMS (verified here), train.jsonl (-> training_eligible) and eval.jsonl (-> evaluation_only: wording-disjoint
holdout, never trained on). Rows are prompt/answer/justification (puzzle bundles) or instruction/response_with_derivation (derivation
bundles). A row is kept once per prompt across all dirs (first wins). No LLM, no key: the dirs must already have passed the filing agent's
independent solver gate."""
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


def canon(text: str) -> str:
    text = re.sub(r"Scenario frame: [^.]*\.\s*", "", text)   # a random scenario frame must not make the same question look new
    return re.sub(r"\s+", " ", text).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--note", nargs="*", default=[])
    ap.add_argument("--max-response-chars", type=int, default=0, help="skip rows whose response is longer (gpg cannot verify a physical line over 19,995 chars; rows that long cannot train anyway)")
    ap.add_argument("--domain", default="english", choices=("english", "smart_contract"),
                    help="smart_contract rows (think-rows with a `target`) are filed under that domain (D-20261002-129 addendum 4)")
    ap.add_argument("--family", default=None, help="override the family/category slug for every dir (default: dir name without train- and -N)")
    a = ap.parse_args(argv)
    notes = dict(n.split("=", 1) for n in a.note)
    seen, lines, report = set(), [], []
    for name in a.dirs:
        d = a.root / name
        r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=d, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"SHA256SUMS failed for {d}: {r.stdout[-300:]}")
        fam = a.family or re.sub(r"-\d+$", "", re.sub(r"^train-", "", name))
        counts = {"train": 0, "eval": 0, "dup": 0, "toolong": 0}
        for part in ("train", "eval"):
            fpath = d / f"{part}.jsonl"
            fsha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            for n, line in enumerate(fpath.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row.get("instruction") or row.get("prompt")
                if "response_with_derivation" in row:
                    response = row["response_with_derivation"]
                elif a.domain == "smart_contract":
                    response = row["target"]
                    if not response.startswith("<think>\n") or "\n</think>\nAnswer: " not in response or not row.get("think", "").strip():
                        raise SystemExit(f"smart_contract row without a real think block: {name}/{part}:{n}")
                else:
                    label = row.get("answer") or row.get("verdict")
                    just = (row.get("justification") or "").strip()
                    if not label or not just:
                        raise SystemExit(f"row without label/justification: {name}/{part}:{n}")
                    response = f"Answer: {label}\nJustification: {just}"
                if a.max_response_chars and len(response) > a.max_response_chars:
                    counts["toolong"] += 1
                    continue
                key = canon(prompt)
                if key in seen:
                    counts["dup"] += 1
                    continue
                seen.add(key)
                candidate = {"instruction": prompt, "response": response}
                raw = {"family": fam, "bundle": name, "split": part, "file": f"{part}.jsonl", "line": n, "file_sha256": fsha,
                       "id": row["id"], "label": row.get("answer"), "derivation_kind": row.get("derivation_kind"), **notes}
                sample = digest({"domain": a.domain, "candidate": candidate})
                train = part == "train"
                lines.append(json.dumps({
                    "accepted": True, "acceptance": "generated_verified", "acceptance_scope": "training_eligible" if train else "evaluation_material",
                    "training_eligible": train, "independent_evaluation_eligible": False,
                    "candidate": candidate, "domain": a.domain, "id": f"{name}:{part}:{row['id']}",
                    "binding": digest({"acceptance": "generated_verified", "bundle": name, "file_sha256": fsha, "line": n, "sample_sha256": sample}),
                    "sample_sha256": sample, "structure_id": fam,
                    "task": {"domain": a.domain, "historical_origins": [{
                        "raw_json": json.dumps(raw, sort_keys=True),
                        "origin": {"host": "hp", "path": str(fpath), "line": n,
                                   "row_sha256": hashlib.sha256(line.encode()).hexdigest()}}]}}, sort_keys=True))
                counts[part] += 1
        report.append({"bundle": name, **counts})
    head = "generated-verified-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    a.out.write_text(f"{head} {a.domain}-train\n" + "\n".join(lines) + ("\n" if lines else ""))
    print(json.dumps({"written": len(lines), "per_bundle": report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
