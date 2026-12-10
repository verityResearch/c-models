import hashlib
import json
import pytest
from cli_judge_receipt import capture_observation
from finalize_frontier_run import accepted_review_calls, load_evidence
from judge_review_consumer import candidate_binding


@pytest.fixture
def run_bundle(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    call = run / "call-one"
    call.mkdir()
    task = {"id": "one", "domain": "english", "partition": "train", "instruction": "Given P, does P follow?", "validator_sha256": "d"*64}
    candidate = {"instruction": task["instruction"], "response": "Yes.", "evidence": "P is given."}
    report = {"scope": "domain", "status": "pass", "binding": candidate_binding(task, candidate), "validator_sha256": "d"*64}
    request = {"role": "judge", "phase": "review", "domain_acceptance": True,
               "task": task, "data": {"candidate": candidate, "validation": report}}
    result = {"verdict": "accept", "reason": "fixture only"}
    transcripts = {name: b"fixture" for name in ("stdin", "stdout", "command", "schema")}
    transcripts.update(stderr=b"model: gpt-5.5\nreasoning effort: low\n", final_message=json.dumps(result).encode())
    policy = {"source_pins": {"fixture": "a"*64}, "cli_sha256": "b"*64,
              "key_id": "judge-cli-20260917-01", "public_key_sha256": "e"*64}
    observation = capture_observation(request=request, result=result, cli_sha256=policy["cli_sha256"],
        source_pins=policy["source_pins"], transcripts=transcripts, nonce="c"*64)
    for filename, value in {"request.json": request, "result.json": result,
                            "host-observation.review.json": observation, "host-receipt.review.json": {}}.items():
        (call/filename).write_text(json.dumps(value))
    for name, filename in {"stdin":"stdin.txt", "stdout":"stdout.log", "stderr":"stderr.log",
                           "command":"command.json", "schema":"schema.json", "final_message":"last-message.json"}.items():
        (call/filename).write_bytes(transcripts[name])
    (run/"tasks.json").write_text(json.dumps([task]))
    (run/("domain-"+report["binding"]+".json")).write_text(json.dumps(report))
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy))
    return run, call, policy_path, hashlib.sha256(policy_path.read_bytes()).hexdigest()


def test_discovers_accept_but_does_not_treat_discovery_as_authentication(run_bundle):
    run, call, policy, pin = run_bundle
    assert accepted_review_calls(run) == [call.name]
    (call/'host-receipt.review.json').unlink()
    with pytest.raises(ValueError, match='readable regular'):
        load_evidence(run, call.name, policy, pin)


def test_discovery_rejects_symlink_calls(run_bundle):
    run, call, policy, pin = run_bundle
    (run/'call-link').symlink_to(call, target_is_directory=True)
    with pytest.raises(ValueError, match='Regular call'):
        accepted_review_calls(run)


def test_loads_exact_handoff_without_claiming_admission(run_bundle):
    run, call, policy, pin = run_bundle
    evidence = load_evidence(run, call.name, policy, pin)
    assert set(evidence["cases"]) == {"one"}
    assert "admitted" not in evidence


@pytest.mark.parametrize("fault", ["policy", "transcript", "final_message", "task", "path"])
def test_rejects_changed_handoff(run_bundle, fault):
    run, call, policy, pin = run_bundle
    if fault == "policy":
        pin = "0"*64
    elif fault == "transcript":
        (call/"stdin.txt").write_bytes(b"changed")
    elif fault == "final_message":
        (call/"last-message.json").write_text('{"verdict":"reject"}')
    elif fault == "task":
        tasks = json.loads((run/"tasks.json").read_text())
        tasks[0]["partition"] = "eval"
        (run/"tasks.json").write_text(json.dumps(tasks))
    with pytest.raises((ValueError, FileNotFoundError)):
        load_evidence(run, "../call-one" if fault == "path" else call.name, policy, pin)
