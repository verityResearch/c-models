"""Offline owner-side admission of an authenticated frontier final review."""
import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import teacher_judge_workflow as shared
from cli_judge_receipt import capture_observation, digest, read_evidence_bytes
from frontier_acceptance import already_committed, commit_records, prepare_records
from judge_review_consumer import candidate_binding


def load_evidence(run, call_name, policy_path, expected_policy_sha256):
    """Read a host-selected bundle; never import or execute its contents."""
    run = Path(run)
    if not call_name or Path(call_name).name != call_name or call_name in (".", ".."):
        raise ValueError("Call must be a direct run child")
    work = run / call_name
    if work.is_symlink() or not work.is_dir():
        raise ValueError("Regular call directory required")
    policy_raw = read_evidence_bytes(policy_path)
    if hashlib.sha256(policy_raw).hexdigest() != expected_policy_sha256:
        raise ValueError("Operator policy pin mismatch")
    policy = json.loads(policy_raw, object_pairs_hook=shared._object, parse_constant=shared._constant)
    request = shared.read_json(work / "request.json")
    result = shared.read_json(work / "result.json")
    observation = shared.read_json(work / "host-observation.review.json")
    envelope = shared.read_json(work / "host-receipt.review.json")
    transcripts = {name: read_evidence_bytes(work / filename) for name, filename in {
        "stdin": "stdin.txt", "stdout": "stdout.log", "stderr": "stderr.log",
        "command": "command.json", "schema": "schema.json", "final_message": "last-message.json"}.items()}
    expected = capture_observation(request=request, result=result,
        cli_sha256=policy["cli_sha256"], source_pins=policy["source_pins"],
        transcripts=transcripts, nonce=observation["nonce"])
    if digest(expected) != digest(observation):
        raise ValueError("Captured evidence differs from operator policy or transcripts")
    tasks = shared.read_json(run / "tasks.json")
    if not isinstance(tasks, list) or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Unique host task snapshot required")
    by_id = {t["id"]: t for t in tasks}
    if request["phase"] == "review":
        entries = [{"id": request["task"]["id"], "candidate": request["data"]["candidate"]}]
    elif request["phase"] == "review-batch":
        entries = request["data"]["requests"]
    else:
        raise ValueError("Only final reviews can be admitted")
    cases, reports = {}, {}
    for entry in entries:
        task, candidate = by_id[entry["id"]], entry["candidate"]
        binding = candidate_binding(task, candidate)
        cases[entry["id"]] = (task, candidate)
        reports[entry["id"]] = shared.read_json(run / ("domain-" + binding + ".json"))
    root = Path(__file__).resolve().parents[1]
    expected_model = "sonnet" if policy["key_id"].startswith("judge-sonnet-") else "gpt-5.5"
    if request.get("model") != expected_model:
        raise ValueError("Judge model and certified identity differ")
    key_id = policy["key_id"]
    return dict(record_path=root / f"docs/reference/{key_id}.public.json",
        signature_path=root / f"docs/reference/{key_id}.public.json.sig",
        expected_key_id=policy["key_id"], expected_public_key_sha256=policy["public_key_sha256"],
        expected_source_pins=policy["source_pins"], expected_cli_sha256=policy["cli_sha256"],
        envelope=envelope, observation=observation, request=request, result=result,
        cases=cases, domain_reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("call", nargs="?")
    parser.add_argument("--all-reviews", action="store_true")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--owner-key", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.call) == args.all_reviews:
        parser.error("Choose one call or --all-reviews")
    calls = [args.call] if args.call else accepted_review_calls(args.run)
    evidence_list = [load_evidence(args.run, name, args.policy, args.policy_sha256) for name in calls]
    # Authenticate the complete input set before admitting any new subset.
    for evidence in evidence_list:
        prepare_records(**evidence)
    os.umask(0o077)
    if args.database.is_symlink():
        raise ValueError("Acceptance database must not be a symlink")
    with closing(sqlite3.connect(args.database)) as db:
        db.execute("PRAGMA synchronous=FULL")
        results = []
        for name, evidence in zip(calls, evidence_list):
            if already_committed(database=db, **evidence):
                result = {"admitted": True, "already_committed": True}
            else:
                result = commit_records(database=db, owner_key_path=args.owner_key, **evidence)
            results.append({"call": name, **result})
        print(json.dumps(results))


def accepted_review_calls(run):
    """Select candidate accepts; load_evidence still authenticates all claims."""
    selected = []
    for work in sorted(Path(run).glob('call-*')):
        if work.is_symlink() or not work.is_dir():
            raise ValueError("Regular call directory required")
        request = shared.read_json(work / 'request.json')
        if request.get('role') != 'judge' or request.get('phase') not in ('review', 'review-batch'):
            continue
        result = shared.read_json(work / 'result.json')
        verdicts = result['cases'].values() if request['phase'] == 'review-batch' else [result]
        if any(row.get('verdict') == 'accept' for row in verdicts):
            selected.append(work.name)
    if not selected:
        raise ValueError("No accepted final reviews found")
    return selected


if __name__ == "__main__":
    main()
