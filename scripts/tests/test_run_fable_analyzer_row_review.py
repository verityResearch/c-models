import hashlib
import json
from pathlib import Path

import pytest
import run_fable_analyzer_row_review as workflow


def row():
    code = "int f(void) { return 1; }\n"
    active = "int f(void) { return 1; }\n"
    return {
        "row": "row1", "root": "f_1", "review_worker": "worker-1",
        "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "active_source_sha256": hashlib.sha256(active.encode()).hexdigest(),
        "instruction": "Return 1", "candidate_code": code, "testbench": "assert(f()==1);",
        "active_source": active, "root_blocker": "unsupported graph pointer kind",
        "active_functions": [{"function": "f_1", "gaps": ["f_1: unresolved graph alias join"]}],
    }


def payload():
    return {"schema": "fable-analyzer-row-review-input-v2",
            "workers": {name: (["f_1"] if name == "worker-1" else [])
                        for name in workflow.WORKER_NAMES},
            "analyzer_spec": "external object extent must be defined",
            "analyzer_plan": "historical local-profile diagnostics", "rows": [row()]}


def result_item(input_row=None, recommendation="analyzer_gap"):
    src = input_row or row()
    return {
        "row": src["row"], "root": src["root"],
        "review_worker": src["review_worker"],
        "candidate_code_sha256": src["candidate_code_sha256"],
        "active_source_sha256": src["active_source_sha256"],
        "recommendation": recommendation, "reason": "source observation",
        "counterexample": "input 1 differs" if recommendation == "candidate_sample_fault" else None,
        "named_contract": "external pointer valid" if recommendation == "contract_abstention" else None,
        "evidence": ([{"input_field": "instruction", "quote": "Return 1", "implication": "task result"},
                      {"input_field": "candidate_code", "quote": "return 1", "implication": "candidate result"}]
                     if recommendation == "candidate_sample_fault" else
                     [{"input_field": "analyzer_spec", "quote": "external object extent must be defined",
                       "implication": "named contract"}]
                     if recommendation == "contract_abstention" else
                     [{"input_field": "active_source", "quote": "int f(void)", "implication": "source"}]),
        "next_check": "reproduce exact task behavior",
    }


def test_command_pins_fable_51_high_read_only(tmp_path):
    cmd = workflow.command(Path("/claude"))
    for flag, value in (("--model", "claude-fable-5-1"), ("--effort", "max"), ("--max-turns", "24")):
        assert cmd[cmd.index(flag) + 1] == value
    assert cmd[cmd.index("--tools") + 1] == "Read,Glob,Grep,Task"
    assert cmd[cmd.index("--allowedTools") + 1] == "Read,Glob,Grep,Task"
    agents = json.loads(cmd[cmd.index("--agents") + 1])
    assert set(agents) == set(workflow.WORKER_NAMES)
    assert all(agent["model"] == "claude-fable-5-1" and agent["effort"] == "medium" for agent in agents.values())
    assert all("Task" not in agent["tools"] and "Bash" in agent["disallowedTools"] for agent in agents.values())
    assert json.loads(cmd[cmd.index("--mcp-config") + 1]) == {"mcpServers": {}}
    assert "--restricted" in cmd and "--no-session-persistence" in cmd
    assert "Task" not in cmd[cmd.index("--disallowedTools") + 1]
    assert "Bash" in cmd[cmd.index("--disallowedTools") + 1]
    assert "maximum effort" in workflow.prompt() and "parallel named workers" in workflow.prompt()


def test_input_hash_validation_and_duplicate_keys(tmp_path):
    value = payload()
    workflow.validate_input(value)
    value["rows"][0]["active_source"] += "tampered"
    with pytest.raises(ValueError, match="hash mismatch"):
        workflow.validate_input(value)
    path = tmp_path / "dup.json"
    path.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError, match="duplicate"):
        workflow.load_json(path)


def test_result_identity_is_bound_and_each_row_once():
    p = payload()
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()]}
    assert workflow.validate_result(value, p) is value
    value["rows"][0]["root"] = "f_other"
    with pytest.raises(ValueError, match="identity"):
        workflow.validate_result(value, p)
    value["rows"][0]["root"] = "f_1"
    value["rows"].append(result_item())
    with pytest.raises(ValueError, match="omitted or added"):
        workflow.validate_result(value, p)


@pytest.mark.parametrize("recommendation", ["candidate_sample_fault", "contract_abstention"])
def test_terminal_recommendations_require_specific_evidence(recommendation):
    p = payload()
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item(recommendation=recommendation)]}
    workflow.validate_result(value, p)
    if recommendation == "candidate_sample_fault":
        value["rows"][0]["counterexample"] = None
        match = "counterexample"
    else:
        value["rows"][0]["named_contract"] = None
        match = "named requirement"
    with pytest.raises(ValueError, match=match):
        workflow.validate_result(value, p)


@pytest.mark.parametrize("model", ["claude-sonnet-5-1", "claude-fable-5-0", "fable"])
def test_envelope_rejects_wrong_backend(model):
    envelope = {"type": "result", "subtype": "success", "is_error": False,
                "num_turns": 2, "modelUsage": {model: {}}, "structured_output": {"phase": "lead-review"}}
    with pytest.raises(ValueError, match="Fable 5.1"):
        workflow.validate_envelope(envelope)


def test_envelope_accepts_fable_51_and_rejects_turn_overrun():
    envelope = {"type": "result", "subtype": "success", "is_error": False,
                "num_turns": 24, "modelUsage": {"claude-fable-5-1": {"effort": "max"},
                                                  "claude-haiku-4-5-20251001": {}},
                "subagent_stats": {"spawned": 5, "completed": 5, "failed": 0,
                                   "spawned_by_subagents": 0, "max_depth": 1,
                                   "refused": {"depth_limit": 0, "concurrency_limit": 0, "budget": 0},
                                   "killed": {"parent": 0, "user": 0, "system": 0}}}
    assert workflow.validate_envelope(envelope)[:3] == ("claude-fable-5-1", 24, "max")
    assert "claude-haiku-4-5-20251001" in workflow.validate_envelope(envelope)[3]
    envelope["num_turns"] = 25
    with pytest.raises(ValueError, match="turn"):
        workflow.validate_envelope(envelope)
    envelope["num_turns"] = 24
    envelope["subagent_stats"]["completed"] = 4
    with pytest.raises(ValueError, match="completion count"):
        workflow.validate_envelope(envelope)



def test_envelope_rejects_missing_or_partial_worker_team():
    envelope = {"type": "result", "subtype": "success", "is_error": False,
                "num_turns": 24, "modelUsage": {"claude-fable-5-1": {"canonicalModel": "claude-fable-5-1"}},
                "subagent_stats": {"spawned": 5, "completed": 4, "failed": 0,
                                   "spawned_by_subagents": 0, "max_depth": 1,
                                   "refused": {}, "killed": {}}}
    with pytest.raises(ValueError, match="completion count"):
        workflow.validate_envelope(envelope)


def test_build_rows_requires_matching_pending_ledger_and_historic_input(tmp_path):
    ledger = {"rows": [{
        "row": "row1", "root": "f_1", "disposition": "pending",
        "source_snapshot": {"host": "maple", "path": "row.json",
            "active_source_sha256": hashlib.sha256(b"active").hexdigest(),
            "candidate_code_sha256": hashlib.sha256(b"code").hexdigest()}
    }]}
    snapshot = {"key": "row1", "code_sha256": ledger["rows"][0]["source_snapshot"]["candidate_code_sha256"],
                "active_source": "active", "active_source_sha256": ledger["rows"][0]["source_snapshot"]["active_source_sha256"],
                "roots": [{"function": "f_1", "blocker": "graph"}], "functions": []}
    candidate = {"code": "code", "instruction": "task", "testbench": "bench"}
    inventory = {"records": [{"key": "row1", "candidate": candidate, "origins": [], "observations": []}]}
    (tmp_path / "row.json").write_text(json.dumps(snapshot))
    lp, ip = tmp_path / "ledger.json", tmp_path / "inventory.json"
    lp.write_text(json.dumps(ledger)); ip.write_text(json.dumps(inventory))
    old_root, old_ledger, old_inventory = workflow.ROOT, workflow.LEDGER, workflow.INVENTORY
    try:
        workflow.ROOT = tmp_path
        assert workflow.build_rows(["f_1"], lp, ip)["rows"][0]["candidate_code"] == "code"
        candidate["code"] = "wrong"
        ip.write_text(json.dumps(inventory))
        with pytest.raises(ValueError, match="candidate source hash"):
            workflow.build_rows(["f_1"], lp, ip)
    finally:
        workflow.ROOT, workflow.LEDGER, workflow.INVENTORY = old_root, old_ledger, old_inventory



def test_result_rejects_nonliteral_source_quote():
    p = payload()
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()]}
    value["rows"][0]["evidence"][0]["quote"] = "not in the input"
    with pytest.raises(ValueError, match="not literal"):
        workflow.validate_result(value, p)


def test_model_catalog_requires_canonical_fable_51_high_effort(tmp_path, monkeypatch):
    catalog = {
        "models": [{"id": "claude-fable-5-1", "name": "Fable 5.1",
                    "thinking": {"type": "effort", "effort_options": [{"id": "medium"}, {"id": "high"}, {"id": "max"}]}}]
    }
    directory = tmp_path / "catalog"
    directory.mkdir()
    (directory / "model.json").write_text(json.dumps(catalog))
    monkeypatch.setattr(workflow, "MODEL_CATALOG_DIR", directory)
    receipt = workflow.model_catalog_receipt()
    assert receipt["model_id"] == "claude-fable-5-1"
    assert receipt["high_effort_supported"] is True
    assert receipt["medium_effort_supported"] is True
    assert receipt["max_effort_supported"] is True
    before = receipt
    catalog["last_refreshed"] = "changed by CLI"
    (directory / "model.json").write_text(json.dumps(catalog))
    after = workflow.model_catalog_receipt()
    assert before["sha256"] != after["sha256"]
    assert before["model_mapping_sha256"] == after["model_mapping_sha256"]
    assert workflow.same_model_mapping(before, after)
    catalog["models"][0]["thinking"]["effort_options"] = [{"id": "low"}]
    (directory / "model.json").write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="exactly one Fable 5.1"):
        workflow.model_catalog_receipt()


def test_result_accepts_exact_quote_from_serialized_row_context():
    p = payload()
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()]}
    value["rows"][0]["evidence"] = [
        {"input_field": "rows.json root_blocker", "quote": "unsupported graph pointer kind",
         "implication": "root blocker"},
        {"input_field": "rows.json active_functions", "quote": "f_1: unresolved graph alias join",
         "implication": "gap metadata"},
    ]
    assert workflow.validate_result(value, p) is value


def test_rejected_output_receipt_binds_stdout_and_preserves_no_closure(tmp_path):
    stdout = tmp_path / "stdout.json"
    stdout.write_text("{}")
    manifest = {"input_sha256": "a" * 64, "workflow_sha256": "b" * 64}
    receipt = workflow.record_rejection(tmp_path, manifest, stdout, "nonliteral evidence")
    assert receipt["status"] == "rejected_output"
    assert receipt["stdout_sha256"] == workflow.sha256_file(stdout)
    assert receipt["recommendations_are_not_closures"] is True
    with pytest.raises(FileExistsError):
        workflow.record_rejection(tmp_path, manifest, stdout, "second overwrite")


def test_result_enforces_concise_output_budget():
    p = payload()
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()]}
    value["rows"][0]["reason"] = "x" * (workflow.MAX_LENGTHS["reason"] + 1)
    with pytest.raises(ValueError, match="concise-output"):
        workflow.validate_result(value, p)
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()]}
    value["rows"][0]["evidence"] *= workflow.MAX_EVIDENCE + 1
    with pytest.raises(ValueError, match="one to four"):
        workflow.validate_result(value, p)


def test_result_rejects_unexpected_top_level_field():
    value = {"phase": "lead-review", "dropbox_updates_seen": [], "rows": [result_item()], "extra": True}
    with pytest.raises(ValueError, match="envelope"):
        workflow.validate_result(value, payload())


def test_result_acknowledges_exact_dropbox_snapshot():
    p = payload()
    value = {
        "phase": "lead-review", "rows": [result_item()],
        "dropbox_updates_seen": ["update-000001"],
    }
    assert workflow.validate_result(value, p, expected_dropbox_ids=["update-000001"]) is value
    with pytest.raises(ValueError, match="dropbox updates"):
        workflow.validate_result(value, p, expected_dropbox_ids=["update-000002"])


def test_schema_has_output_retry_safety_margin():
    properties = workflow.RESULT_SCHEMA["properties"]["rows"]["items"]["properties"]
    assert properties["reason"]["maxLength"] == workflow.MAX_LENGTHS["reason"]
    assert properties["next_check"]["maxLength"] == workflow.MAX_LENGTHS["next_check"]
    assert workflow.MAX_LENGTHS["reason"] > 1207
    assert workflow.MAX_LENGTHS["next_check"] > 518
