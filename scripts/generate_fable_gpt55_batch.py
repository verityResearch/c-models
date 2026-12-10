#!/usr/bin/env python3
"""Spend remaining shared pilot slots on quarantined teacher/judge diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import signal
from pathlib import Path
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone

import teacher_judge_workflow as shared
from fable_gpt55_transport import source_pins
from fable_token_audit import audit

ROOT = Path(__file__).resolve().parents[1]
C_TASK_CONTRACT = (
    "\nDevelopment task convention: in mathematical formulas in this specification, "
    "mod and % denote nonnegative mathematical residues for a positive modulus, including "
    "negative seed inputs. This defines the requested function behavior; C source % still "
    "has ISO C11 remainder semantics, so normalize as needed without signed overflow. "
    "Unless an explicit narrower precondition is stated above, support every representable "
    "int seed. Return implementation code without main and a separate self-contained "
    "testbench main that exercises boundaries; do not claim it was executed."
)


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def used_calls():
    if shared.BUDGET_PATH.is_symlink() or not shared.BUDGET_PATH.is_file():
        raise RuntimeError("Existing shared ledger required")
    with sqlite3.connect(shared.BUDGET_PATH.as_uri() + "?mode=ro", uri=True) as db:
        return db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]


def build_tasks(count):
    # Only pure candidate factories are called; discard their answers and C code.
    from all_families import ALL_FAMILIES
    sys.path.insert(0, str(ROOT / "english_meaning_pipeline/scripts"))
    from english_families import ENGLISH_FAMILIES
    registries = {"english": ENGLISH_FAMILIES, "strict_c": ALL_FAMILIES}
    result, seen, pins, skipped = [], set(), {}, []
    for domain, factories in registries.items():
        factories = [factory for factory in factories
                     if "complexity" in inspect.signature(factory).parameters]
        if not factories:
            raise RuntimeError("Empty family registry")
        made = 0
        for serial in range(count * 20):
            factory = factories[serial % len(factories)]
            complexity = 3
            index = 917000 + serial
            try:
                kwargs = {"complexity": complexity} if "complexity" in inspect.signature(factory).parameters else {}
                row = factory(index, **kwargs)
                instruction = row["instruction"]
                if domain == "strict_c":
                    instruction += C_TASK_CONTRACT
                shared._text(instruction)
            except Exception as error:
                skipped.append({"domain": domain, "family": factory.__name__, "error": type(error).__name__})
                continue
            fingerprint = hashlib.sha256(instruction.encode()).hexdigest()
            if (domain, fingerprint) in seen:
                continue
            seen.add((domain, fingerprint))
            path = Path(inspect.getsourcefile(factory)).resolve()
            pins[str(path.relative_to(ROOT))] = shared._digest(path)
            result.append({"request": {"id": f"{domain}-{fingerprint[:20]}", "domain": domain,
                                       "partition": "train", "instruction": instruction},
                           "family": factory.__name__, "complexity_requested": complexity,
                           "structural_group": f"{factory.__name__}:tier-{complexity if kwargs else 'unparameterized'}",
                           "factory_index": index})
            made += 1
            if made == count // 2:
                break
        if made != count // 2:
            raise RuntimeError("Not enough distinct instructions; do not pad duplicates")
    # Alternate domains, preventing the first domain from consuming the budget.
    half = count // 2
    alternating = [item for pair in zip(result[:half], result[half:]) for item in pair]
    return {"tasks": alternating, "factory_pins": pins, "skipped_factories": skipped,
            "difficulty_policy": "cloud_tier3_only; tiers1-2 reserved for local OSS; ungraded families excluded",
            "instruction_dedup": "exact within manifest only",
            "structural_independence": "not established; family/tier groups are descriptive"}


def collect(run_dir, entry):
    events = run_dir / "events.jsonl"
    if not events.exists():
        return None
    requests, candidate, verdict = {}, None, None
    for line in events.read_text().splitlines():
        event = json.loads(line)["event"]
        if event["event"] == "reserved":
            requests[event["slot"]] = event["request"]
        elif event["event"] == "response":
            request = requests[event["slot"]]
            if request["role"] == "teacher" and request["task"]["id"] == entry["request"]["id"]:
                candidate, verdict = event["result"], None
            elif request["phase"] == "review" and request["task"]["id"] == entry["request"]["id"]:
                verdict = event["result"]
            elif request["phase"] == "review-batch" and entry["request"]["id"] in event["result"]["cases"]:
                verdict = event["result"]["cases"][entry["request"]["id"]]
    if candidate is None:
        return None
    return {"task_id": entry["request"]["id"], "domain": entry["request"]["domain"],
            "structural_group": entry["structural_group"], "candidate": candidate,
            "candidate_sha256": hashlib.sha256(dump(candidate).encode()).hexdigest(),
            "judge": verdict, "verified": False, "training_eligible": False,
            "status": "quarantined", "run": str(run_dir)}


def groups(tasks):
    by_domain = {domain: [entry for entry in tasks if entry["request"]["domain"] == domain]
                 for domain in ("english", "strict_c")}
    for offset in range(0, max(map(len, by_domain.values()), default=0), 4):
        for domain in ("english", "strict_c"):
            group = by_domain[domain][offset:offset + 4]
            if group:
                yield group


def usage_totals(run_dir):
    result = {"teacher_input_tokens": 0, "teacher_output_tokens": 0,
              "teacher_cache_read_tokens": 0, "teacher_cost_usd": 0,
              "judge_cli_reported_tokens": 0, "measured_calls": 0,
              "unmeasured_calls": 0, "reserved_calls": 0}
    if not run_dir.exists():
        return result
    report = audit(run_dir)
    result.update(report["totals"])
    result["reserved_calls"] = report["reserved_attempts"]
    result["unmeasured_calls"] = report["unmeasured_attempts"]
    result["measured_calls"] = report["reserved_attempts"] - report["unmeasured_attempts"]
    result["teacher_cache_read_tokens"] = sum(
        model["cacheReadInputTokens"] for attempt in report["attempts"]
        for model in (attempt["usage"] or {}).get("model_usage", {}).values())
    return result


def exclude_generated(tasks, previous):
    if previous is None:
        return tasks, set()
    state = shared.read_json(previous / "status.json")
    if state["status"] not in ("task_manifest_complete", "budget_boundary"):
        raise ValueError("Prior run must be terminal before excluding its generated tasks")
    ids = set()
    with (previous / "samples.quarantine.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if not isinstance(row.get("task_id"), str):
                raise ValueError("Invalid previous task identity")
            ids.add(row["task_id"])
    previous_manifest = shared.read_json(previous / "manifest.json")
    def factory_key(entry):
        return (entry["request"]["domain"], entry["family"], entry["factory_index"], entry["complexity_requested"])
    used_factories = {factory_key(entry) for entry in previous_manifest["tasks"] if entry["request"]["id"] in ids}
    return [entry for entry in tasks if entry["request"]["id"] not in ids
            and factory_key(entry) not in used_factories], ids


def efficiency(state):
    count = state["judge_accepts"]
    usage = state["usage"]
    return {"denominator": "judge-accepted quarantined candidates, not verified samples",
            "accounting_complete": usage.get("reserved_calls", 0) > 0
                and usage.get("unmeasured_calls") == 0,
            "totals_are_lower_bounds": usage.get("unmeasured_calls", 1) > 0,
            "accounting_scope": "Observed reservations only; not shared-ledger reconciled",
            "teacher_input_tokens_per_accept": usage["teacher_input_tokens"] / count if count else None,
            "teacher_output_tokens_per_accept": usage["teacher_output_tokens"] / count if count else None,
            "judge_cli_reported_tokens_per_accept": usage["judge_cli_reported_tokens"] / count if count else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=500)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--exclude-run", type=Path)
    args = parser.parse_args()
    if not 2 <= args.tasks <= 500 or args.tasks % 2:
        raise ValueError("Task count must be even, 2..500")
    os.umask(0o077)
    output = args.output.absolute()
    output.mkdir(mode=0o700)
    manifest = build_tasks(args.tasks)
    manifest["tasks"], excluded = exclude_generated(manifest["tasks"], args.exclude_run)
    manifest["excluded_generated_task_ids"] = sorted(excluded)
    manifest["excluded_run"] = str(args.exclude_run) if args.exclude_run else None
    manifest["workflow_pins"] = source_pins()
    manifest["controller_sha256"] = shared._digest(Path(__file__))
    manifest["source_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    shared._write(output / "manifest.json", dump(manifest) + "\n")
    if not args.execute:
        print(dump({"status": "prepared", "tasks": len(manifest["tasks"]), "output": str(output)}), flush=True)
        return 0
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "completed_tasks": 0, "generated_candidates": 0, "judge_accepts": 0,
             "failed_tasks": 0, "verified": False, "output": str(output),
             "usage": usage_totals(output / "not-yet-created")}
    def record():
        state["calls_used"] = used_calls()
        state["efficiency"] = efficiency(state)
        temporary = output / ".status.json.tmp"
        temporary.write_text(dump(state) + "\n")
        temporary.replace(output / "status.json")
        print(dump(state), flush=True)
    record()
    def terminate(signum, frame):
        raise KeyboardInterrupt("Service terminated")
    signal.signal(signal.SIGTERM, terminate)
    try:
        for ordinal, queued in enumerate(groups(manifest["tasks"])):
            if shared.CALL_LIMIT - used_calls() < 3:
                state["status"] = "budget_boundary"
                break
            # Four teacher calls plus two grouped judge calls; retain repair headroom
            # where available, but the shared ledger remains the absolute ceiling.
            group = queued[:min(4, shared.CALL_LIMIT - used_calls() - 2)]
            if source_pins() != manifest["workflow_pins"] or shared._digest(Path(__file__)) != manifest["controller_sha256"]:
                raise RuntimeError("Workflow changed; stop instead of mixing revisions")
            if any(shared._digest(ROOT / path) != pin for path, pin in manifest["factory_pins"].items()):
                raise RuntimeError("Factory source drift")
            request = output / f"task-{ordinal:04d}.json"
            shared._write(request, dump([entry["request"] for entry in group]))
            run_dir = output / f"task-{ordinal:04d}"
            state.update(current_tasks=[entry["request"]["id"] for entry in group], current_domain=group[0]["request"]["domain"])
            record()
            with (output / f"task-{ordinal:04d}.log").open("xb") as log:
                process = subprocess.run(["node", str(ROOT / "scripts/run-fable-gpt55.mjs"),
                                          str(request), str(run_dir), "--execute"],
                                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            for entry in group:
                candidate = collect(run_dir, entry)
                if candidate is not None:
                    with (output / "samples.quarantine.jsonl").open("a") as handle:
                        handle.write(dump(candidate) + "\n")
                    state["generated_candidates"] += 1
                    state["judge_accepts"] += int((candidate["judge"] or {}).get("verdict") == "accept")
            for key, value in usage_totals(run_dir).items():
                state["usage"][key] += value
            if process.returncode:
                state["failed_tasks"] += 1
                # Stop on transport/model/budget uncertainty; no blind retries.
                state["status"] = "stopped_on_failure"
                record()
                return 1
            state["completed_tasks"] += len(group)
            record()
        else:
            state["status"] = "task_manifest_complete"
        record()
        return 0
    except BaseException:
        state["status"] = "interrupted_or_failed"
        record()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
