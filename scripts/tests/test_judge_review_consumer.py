import copy
import json
import subprocess
from pathlib import Path
import sqlite3
from contextlib import closing

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cli_judge_receipt import capture_observation, sign_observation
from judge_review_consumer import consume_final_reviews
from judge_review_consumer import candidate_binding


def test_binding_matches_javascript_for_unicode():
    task = {"id": "one", "domain": "english", "instruction": "Does caf\u00e9 imply \U0001f600?",
            "tier": 3, "flags": [True, None]}
    candidate = {"instruction": task["instruction"], "response": "No.", "evidence": "\u2028"}
    result = subprocess.run(["node", "--input-type=module", "-e",
        "import {candidateBinding} from './scripts/fable-teacher-gpt55-judge.mjs';"
        "import {readFileSync} from 'node:fs';"
        "const [t,c]=JSON.parse(readFileSync(0,'utf8'));console.log(candidateBinding(t,c));"],
        input=json.dumps([task, candidate]), text=True, capture_output=True, check=True,
        cwd=Path(__file__).resolve().parents[2])
    assert candidate_binding(task, candidate) == result.stdout.strip()


@pytest.mark.parametrize("value", [1.0, 2**53, {"1": "numeric-key"}])
def test_binding_rejects_ambiguous_cross_language_values(value):
    with pytest.raises(ValueError):
        candidate_binding({"extra": value}, {})


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("fault", [None, "candidate", "missing_case", "result", "phase", "task",
                                   "domain_report", "validator_pin", "domain_rejection"])
def test_complete_review_binding_before_nonce_consumption(tmp_path, batch, fault):
    key = Ed25519PrivateKey.generate()
    task = {"id": "one", "domain": "english", "instruction": "Given P, does P follow?"}
    candidate = {"instruction": task["instruction"], "response": "Yes.", "evidence": "P is a premise."}
    request = {"role": "judge", "phase": "review-batch" if batch else "review", "task": task,
               "data": {"candidate": candidate}}
    verdict = {"verdict": "accept", "reason": "The answer restates a premise."}
    result = verdict
    cases = {"one": (copy.deepcopy(task), copy.deepcopy(candidate))}
    if batch:
        second_task = {"id": "two", "domain": "english", "instruction": "Given Q, does not Q follow?"}
        second_candidate = {"instruction": second_task["instruction"], "response": "Yes.",
                            "evidence": "The claim negates the supplied premise."}
        cases["two"] = (copy.deepcopy(second_task), copy.deepcopy(second_candidate))
        request["data"] = {"requests": [
            {"id": "one", "instruction": task["instruction"], "candidate": candidate},
            {"id": "two", "instruction": second_task["instruction"], "candidate": second_candidate}]}
        result = {"cases": {"two": {"verdict": "reject", "reason": "Q does not entail its negation."}, "one": verdict}}
    domain_reports = {}
    entries = request["data"]["requests"] if batch else [request["data"]]
    for entry, (name, (bound_task, bound_candidate)) in zip(entries, cases.items()):
        bound_task["validator_sha256"] = "d" * 64
        report = {"scope": "domain", "status": "pass", "validator_sha256": "d" * 64,
                  "binding": candidate_binding(bound_task, bound_candidate)}
        entry["validation"] = copy.deepcopy(report)
        domain_reports[name] = report
    if fault == "domain_rejection":
        domain_reports["one"]["status"] = "fail"
        entries[0]["validation"]["status"] = "fail"
    transcripts = {name: b"fixture" for name in ("stdin", "stdout", "command", "schema")}
    transcripts["stderr"] = b"model: gpt-5.5\nreasoning effort: low\n"
    transcripts["final_message"] = json.dumps(result).encode()
    observation = capture_observation(request=request, result=result, cli_sha256="a" * 64,
        source_pins={"fixture": "b" * 64}, transcripts=transcripts, nonce="c" * 64)
    envelope = sign_observation(observation, private_key=key, key_id="fixture")
    target = "two" if batch else "one"
    if fault == "candidate":
        cases[target][1]["response"] = "No."
    elif fault == "missing_case":
        del cases[target]
    elif fault == "task":
        cases[target][0]["id"] = "different"
    elif fault == "result":
        verdict["verdict"] = "reject"
    elif fault == "phase":
        request["phase"] = "independent-solve"
    elif fault == "domain_report":
        domain_reports[target]["status"] = "fail"
    elif fault == "validator_pin":
        cases[target][0]["validator_sha256"] = "e" * 64
    with closing(sqlite3.connect(tmp_path / "receipt.sqlite")) as db:
        kwargs = dict(envelope=envelope, observation=observation, request=request, result=result,
                      cases=cases, database=db, public_key=key.public_key(), key_id="fixture",
                      domain_reports=domain_reports)
        if fault:
            with pytest.raises(ValueError):
                consume_final_reviews(**kwargs)
            assert db.execute("SELECT name FROM sqlite_master WHERE name='cli_review_receipts'").fetchall() == []
        else:
            report = consume_final_reviews(**kwargs)
            assert report["verdicts"]["one"]["verdict"] == "accept"
            assert report["training_eligible"] is False
            if batch:
                assert report["verdicts"]["two"]["verdict"] == "reject"
                assert set(report["verdicts"]) == {"one", "two"}
            assert db.execute("SELECT count(*) FROM cli_review_receipts").fetchone()[0] == 1
            with pytest.raises(ValueError, match="Replayed"):
                consume_final_reviews(**kwargs)
