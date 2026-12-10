import copy
import pytest
from fable_gpt55_transport import SEMANTIC_CHECKS, prompt_for, schema_for, validate_output


def request(batch=False):
    return {"role": "judge", "phase": "review-batch" if batch else "review",
            "domain_acceptance": True, "task": {"domain": "english", "instruction": "Is P determined?"},
            "data": {"requests": [{"id": "a", "instruction": "Is P determined?"}] } if batch else {}}


def verdict():
    return {"verdict": "accept", "reason": "Undetermined is the requested classification.",
            "semantic_checks": {name: {"status": "pass", "evidence": "Both P and not P satisfy the premises."}
                                for name in SEMANTIC_CHECKS}}


@pytest.mark.parametrize("batch", [False, True])
def test_short_valid_acceptance_allowed(batch):
    value = verdict()
    validate_output(request(batch), {"cases": {"a": value}} if batch else value)


@pytest.mark.parametrize("name", SEMANTIC_CHECKS)
@pytest.mark.parametrize("status", ["fail", "uncertain"])
def test_no_acceptance_over_unresolved_check(name, status):
    value = verdict()
    value["semantic_checks"][name]["status"] = status
    validate_output(request(), value)
    assert value["verdict"] == "uncertain"
    assert value["reason"] == f"inconsistent accept: {name}={status}"


def test_batch_downgrades_only_inconsistent_accepts():
    req = request(batch=True)
    req["data"]["requests"] = [
        {"id": name, "instruction": "Is P determined?"}
        for name in ("reject", "accept-clean", "accept-uncertain", "reject-2")]
    cases = {name: verdict() for name in ("reject", "accept-clean", "accept-uncertain", "reject-2")}
    cases["reject"]["verdict"] = cases["reject-2"]["verdict"] = "reject"
    cases["reject"]["reason"] = cases["reject-2"]["reason"] = "defect"
    cases["accept-uncertain"]["semantic_checks"]["task_sufficiency"]["status"] = "uncertain"
    validate_output(req, {"cases": cases})
    assert [cases[name]["verdict"] for name in ("reject", "accept-clean", "accept-uncertain", "reject-2")] == [
        "reject", "accept", "uncertain", "reject"]


def test_missing_checks_not_silently_deferred():
    value = verdict()
    del value["semantic_checks"]["semantic_consistency"]
    with pytest.raises(ValueError):
        validate_output(request(), value)


def test_single_judge_prompt_and_diagnostic_compatibility():
    r = request()
    prompt = prompt_for(r)
    assert "single domain-acceptance judge" in prompt
    assert "not the production semantic/adversarial verdict" not in prompt
    assert "Accept valid concise/equivalent answers" in prompt
    diagnostic = copy.deepcopy(r)
    del diagnostic["domain_acceptance"]
    assert schema_for(diagnostic)["required"] == ["verdict", "reason"]
    validate_output(diagnostic, {"verdict": "accept", "reason": "Valid."})


def test_capture_accepts_downgraded_result_against_raw_final_message():
    # D-20261002-02: the raw final message (with an inconsistent accept) stays bound;
    # the recorded result is its deterministic downgrade, and capture must accept that.
    from cli_judge_receipt import downgrade_inconsistent_accepts
    ok = {"status": "pass", "evidence": "e"}
    raw = {"cases": {
        "a": {"verdict": "accept", "reason": "r", "issues": [], "semantic_checks":
              {k: ok for k in ("task_sufficiency", "semantic_consistency", "explanation_validity",
                               "adversarial_counterexample", "domain_constraints")}},
        "b": {"verdict": "accept", "reason": "r", "issues": [], "semantic_checks":
              {**{k: ok for k in ("task_sufficiency", "semantic_consistency", "explanation_validity",
                                  "domain_constraints")},
               "adversarial_counterexample": {"status": "uncertain", "evidence": "e"}}}}}
    down = downgrade_inconsistent_accepts(raw)
    assert raw["cases"]["b"]["verdict"] == "accept"          # input untouched
    assert down["cases"]["a"]["verdict"] == "accept"
    assert down["cases"]["b"]["verdict"] == "uncertain"
    assert down["cases"]["b"]["reason"] == "inconsistent accept: adversarial_counterexample=uncertain"
    assert downgrade_inconsistent_accepts(down) == down        # idempotent
