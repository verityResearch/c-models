#!/usr/bin/env python3
"""Content-level leakage check: training rows (cmSamples) vs a frozen eval set (D-20261002-10).

Training rows and eval cases are projected to the same fields and keyed identically:
  task           - the instruction/task text (English core-v1 normalization; C whitespace-normalized)
  pair (english) - normalized instruction + response
  code_exact / code_structure (strict_c) - code, exact and c-structure-v1 normalized
  record_sha256  - eval source.sha256 vs the sample's provenance.original_record_sha256
Any key in common is leakage. Cases that cannot be projected are listed, not skipped
silently. Exit 1 on any overlap or unprojectable case unless --allow-unprojectable.

    python3 scripts/cmsamples_eval_overlap.py --cmsamples <clone> --dataset <corpus.jsonl> \
        --eval <frozen eval jsonl> --domain english|strict_c --out <report.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_acceptance import _normalize_content, english_core_candidate  # noqa: E402
from c_structure_dedupe import normalize as c_normalize  # noqa: E402


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def text_key(domain: str, text: str) -> str:
    """Instruction/task identity: English core-v1 normalization (scenario envelope stripped), C whitespace-only."""
    if domain == "english":
        return _h("task", english_core_candidate({"instruction": text})["instruction"])
    if domain in ("teacher", "judge"):
        return _h("task", _normalize_content(text))
    return _h("task", _normalize_content(text, casefold=False))


def leak_keys(domain: str, instruction: str, answer: str) -> dict:
    """Keys computed identically for training rows and eval cases from the SAME projected fields."""
    keys = {"task": text_key(domain, instruction)}
    if domain in ("teacher", "judge"):
        keys["pair"] = _h("pair", _normalize_content(instruction), _normalize_content(answer))
    elif domain == "english":
        core = english_core_candidate({"instruction": instruction, "response": answer})
        keys["pair"] = _h("pair", core["instruction"], core["response"])
    else:
        keys["code_exact"] = _h("code", answer.strip())
        keys["code_structure"] = _h("structure", c_normalize(answer))
    return keys


def tier_projection(domain: str, cand: dict):
    """Tier candidate -> (task text, answer): last user turn + target turn; judge task + review."""
    import tier_judge_view
    answer = cand["review"] if domain == "judge" else (cand["response"] or json.dumps(cand.get("tool_calls"), sort_keys=True))
    # Full solve context: a generic follow-up turn alone ("recheck ...") is not the task identity.
    return tier_judge_view.solve_context(domain, cand), answer


def eval_projection(case: dict):
    """Frozen judge eval case: {task, candidate (str), expected, source{...}} -> (instruction, answer)."""
    if case.get("domain") in ("teacher", "judge") and isinstance(case.get("candidate"), dict):
        return tier_projection(case["domain"], case["candidate"])
    task, cand = case.get("task"), case.get("candidate")
    if isinstance(task, str) and isinstance(cand, str):
        return task, cand
    if isinstance(cand, dict):  # candidate-shaped object
        return cand.get("instruction"), cand.get("response") or cand.get("code")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="cmSamples-built corpus.jsonl (payload rows)")
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--domain", choices=("english", "strict_c", "teacher", "judge"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-unprojectable", action="store_true")
    a = ap.parse_args(argv)
    train = {}
    train_records = set()
    for line in a.dataset.read_text().splitlines():
        payload = json.loads(json.loads(line)["payload"])
        cand = payload["candidate"]
        if a.domain in ("teacher", "judge"):
            instruction, answer = tier_projection(a.domain, cand)
        else:
            instruction = cand["instruction"]
            answer = cand.get("response") if a.domain == "english" else cand.get("code")
        for kind, key in leak_keys(a.domain, instruction, answer or "").items():
            train.setdefault(kind, set()).add(key)
        rec = (payload.get("provenance") or {}).get("original_record_sha256")
        if rec:
            train_records.add(rec)
    overlaps, unprojectable, checked = [], [], 0
    for n, line in enumerate(a.eval.read_text().splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        proj = eval_projection(case)
        if not proj or not all(isinstance(x, str) and x.strip() for x in proj):
            unprojectable.append({"line": n, "id": case.get("id")})
            continue
        checked += 1
        hit = [kind for kind, key in leak_keys(a.domain, *proj).items() if key in train.get(kind, ())]
        if ((case.get("source") or {}).get("sha256")) in train_records:
            hit.append("record_sha256")
        if hit:
            overlaps.append({"line": n, "id": case.get("id"), "on": hit})
    report = {"domain": a.domain, "dataset_sha256": hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
              "eval_sha256": hashlib.sha256(a.eval.read_bytes()).hexdigest(), "train_rows": len(train.get("task", ())),
              "eval_checked": checked, "unprojectable": unprojectable, "overlaps": overlaps,
              "disjoint": not overlaps and (a.allow_unprojectable or not unprojectable)}
    a.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}))
    return 0 if report["disjoint"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
