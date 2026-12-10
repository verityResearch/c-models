"""Consume a complete signed final-review bundle, without granting admission."""
import hashlib
import json
from cli_judge_receipt import digest, verify_and_record, verify_observation
from fable_gpt55_transport import schema_for, validate_candidate, validate_output
from judge_owner_authority import load_certified_judge_key


def consume_owner_certified_reviews(*, record_path, signature_path,
                                    expected_public_key_sha256, key_id, domain_reports, **evidence):
    """Require owner certification before consuming signed host review evidence."""
    if not isinstance(domain_reports, dict):
        raise ValueError("Owner-certified reviews require domain reports")
    if evidence["request"].get("domain_acceptance") is not True:
        raise ValueError("Domain acceptance requires the semantic judge contract")
    public_key = load_certified_judge_key(record_path, signature_path,
        expected_key_id=key_id, expected_public_key_sha256=expected_public_key_sha256)
    return consume_final_reviews(public_key=public_key, key_id=key_id,
                                 domain_reports=domain_reports, **evidence)


def candidate_binding(task, candidate):
    """Match orchestration JSON for the supported task/candidate value contract."""
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str) or not key.isascii() or key.isdecimal():
                    raise ValueError("Unsupported binding object key")
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif type(value) is int:
            if abs(value) > 2**53 - 1:
                raise ValueError("Unsafe binding integer")
        elif value is not None and not isinstance(value, (str, bool)):
            raise ValueError("Unsupported binding value")
    check(task)
    check(candidate)
    raw = json.dumps({"task": task, "candidate": candidate}, sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def consume_final_reviews(*, envelope, observation, request, result, cases,
                          database, public_key, key_id, domain_reports=None):
    report = authenticate_final_reviews(envelope=envelope, observation=observation,
        request=request, result=result, cases=cases, public_key=public_key,
        key_id=key_id, domain_reports=domain_reports)
    verify_and_record(envelope, database=database, public_key=public_key,
                      expected_key_id=key_id, expected_observation=observation)
    return report


def authenticate_final_reviews(*, envelope, observation, request, result, cases,
                               public_key, key_id, domain_reports=None):
    """Bind every single/batched review to caller-held task/candidate snapshots.

    ``cases`` maps IDs to task/candidate pairs. Consume the entire signed batch
    once, not one nonce per candidate. This records host review evidence only;
    domain oracles, trusted key enrollment and corpus admission remain separate.
    """
    if request.get("role") != "judge" or request.get("phase") not in ("review", "review-batch"):
        raise ValueError("Final judge review required")
    if observation["request_sha256"] != digest(request) or observation["result_sha256"] != digest(result):
        raise ValueError("Review request/result binding mismatch")
    schema_for(request)  # Includes unique bounded batch-ID checks.
    validate_output(request, result)
    if request["phase"] == "review-batch":
        entries = request["data"]["requests"]
        verdicts = result["cases"]
    else:
        entries = [{"id": request["task"]["id"], "instruction": request["task"]["instruction"],
                    "candidate": request["data"]["candidate"],
                    "validation": request["data"].get("validation")}]
        verdicts = {request["task"]["id"]: result}
    if not isinstance(cases, dict) or set(cases) != {entry["id"] for entry in entries}:
        raise ValueError("Exact review case set required")
    if domain_reports is not None and (
            not isinstance(domain_reports, dict) or set(domain_reports) != set(cases)):
        raise ValueError("Exact domain report set required")
    for entry in entries:
        task, candidate = cases[entry["id"]]
        validate_candidate(task, candidate)
        if (task["id"] != entry["id"] or task["domain"] != request["task"]["domain"]
                or task["instruction"] != entry["instruction"]
                or digest(candidate) != digest(entry["candidate"])):
            raise ValueError("Reviewed candidate/task mismatch")
        if domain_reports is not None:
            report = domain_reports[entry["id"]]
            if (not isinstance(report, dict) or digest(report) != digest(entry.get("validation"))
                    or report.get("scope") != ("tier_shape" if task["domain"] in ("teacher", "judge") else "domain")
                    or report.get("binding") != candidate_binding(task, candidate)
                    or not isinstance(task.get("validator_sha256"), str)
                    or len(task["validator_sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in task["validator_sha256"])
                    or report.get("validator_sha256") != task["validator_sha256"]):
                raise ValueError("Signed domain evidence binding mismatch")
            if verdicts[entry["id"]]["verdict"] == "accept" and report.get("status") != "pass":
                raise ValueError("Judge cannot rescue a domain rejection")
    verify_observation(envelope, public_key=public_key, expected_key_id=key_id,
                       expected_observation=observation, used_nonces=set())
    return {"status": "host_review_authenticated", "training_eligible": False,
            "verdicts": {name: dict(verdict) for name, verdict in verdicts.items()}}
