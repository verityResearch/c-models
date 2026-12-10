#!/usr/bin/env python3
"""Validate and receipt-bind a Fable/Sonnet analyzer planning run."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REQUIRED = {"status", "scope", "pins", "evidence_missing", "commands_required_not_run", "arc"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_plan(result: str) -> dict:
    match = re.search(r"```json\s*(\{.*?\})\s*```", result, re.DOTALL)
    if not match:
        raise ValueError("leader output has no fenced JSON plan")
    plan = json.loads(match.group(1))
    if not isinstance(plan, dict) or not REQUIRED.issubset(plan):
        raise ValueError("plan is missing required evidence/arc fields")
    if plan.get("status") not in {"incomplete", "complete", "blocked"}:
        raise ValueError("invalid plan status")
    if not isinstance(plan["evidence_missing"], list) or not isinstance(plan["arc"], dict):
        raise ValueError("evidence_missing and arc must be structured collections")
    return plan


def validate(run: Path) -> dict:
    envelope = json.loads((run / "stdout.json").read_text())
    usage = envelope.get("modelUsage", {})
    models = set(usage)
    if not any(re.fullmatch(r"claude-fable-[0-9][a-z0-9-]*", m) for m in models):
        raise ValueError("no observed Fable leader backend")
    if not any(re.fullmatch(r"claude-sonnet-[0-9][a-z0-9-]*", m) for m in models):
        raise ValueError("no observed Sonnet worker backend")
    plan = extract_plan(envelope.get("result", ""))
    (run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    context = sorted((run / "context").rglob("*"))
    context_files = {str(p.relative_to(run / "context")): sha256(p)
                     for p in context if p.is_file()}
    receipt = {
        "status": "unreviewed_plan", "leader_model": sorted(m for m in models if "fable" in m),
        "worker_models": sorted(m for m in models if "sonnet" in m),
        "num_turns": envelope.get("num_turns"), "context_files": context_files,
        "plan_sha256": sha256(run / "plan.json"),
        "evidence_missing_count": len(plan["evidence_missing"]),
        "arc_phase_count": len(plan["arc"]),
        "no_closure_claims": True,
    }
    (run / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.run), indent=2))


if __name__ == "__main__":
    main()
