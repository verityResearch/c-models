import hashlib
import hashlib
import json
from pathlib import Path

import pytest
import run_opus_analyzer_closure as workflow


def envelope(model="claude-opus-5", turns=12, phase="phase1-enum"):
    return {"type": "result", "subtype": "success", "is_error": False,
        "num_turns": turns, "modelUsage": {model: {}}, "structured_output": {"phase": phase}}


def test_command_pins_opus_low_named_sub_and_no_mcp(tmp_path):
    cmd = workflow.command(Path("/fixture/claude"), tmp_path, "phase1-enum")
    for flag, value in [("--agent", "sub"), ("--model", "opus"), ("--effort", "low"),
                        ("--max-turns", "100"), ("--permission-prompts", "none")]:
        assert cmd[cmd.index(flag) + 1] == value
    assert "--restricted" in cmd and "--no-session-persistence" in cmd
    assert json.loads(cmd[cmd.index("--mcp-config") + 1]) == {"mcpServers": {}}
    assert "Agent" not in cmd[cmd.index("--tools") + 1]
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert "Bash(*)" in cmd[cmd.index("--allowedTools") + 1]


def test_row_triage_is_read_only_and_requires_bound_evidence(tmp_path):
    cmd = workflow.command(Path("/fixture/claude"), tmp_path, "row-triage")
    schema = json.loads(cmd[cmd.index("--json-schema") + 1])
    assert schema == workflow.ROW_TRIAGE_SCHEMA
    assert "active_source_sha256" in schema["properties"]["rows"]["items"]["required"]
    assert "Read-only" in workflow.prompt(tmp_path, "row-triage")
    assert "Do not claim any test was run" in workflow.prompt(tmp_path, "row-triage")
    assert "Bash" not in cmd[cmd.index("--tools") + 1]
    assert "Bash" not in cmd[cmd.index("--allowedTools") + 1]

def test_row_triage_preserves_exact_input_identity(tmp_path):
    code = "int f(void) { return 0; }"
    active = "int f(void) { return 0; }\n"
    item = {"row": "r1", "root": "f_1",
            "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "active_source_sha256": hashlib.sha256(active.encode()).hexdigest(),
            "instruction": "Return zero", "candidate_code": code,
            "testbench": "int main(void) { return f(); }", "active_source": active}
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": [item]}))
    result_item = {key: item[key] for key in (
        "row", "root", "candidate_code_sha256", "active_source_sha256")}
    result = {"rows": [{**result_item, "recommendation": "analyzer_gap", "reason": "x",
                        "counterexample": None, "next_check": "y"}]}
    assert workflow.validate_row_triage(result, path) is result
    result["rows"].append(result["rows"][0])
    with pytest.raises(ValueError, match="omitted or added"):
        workflow.validate_row_triage(result, path)


def test_row_triage_refuses_tampered_input_source_hash(tmp_path):
    item = {"row": "r1", "root": "f_1", "candidate_code_sha256": "c" * 64,
            "active_source_sha256": "a" * 64, "instruction": "x",
            "candidate_code": "int f(void);", "testbench": "int main(void);",
            "active_source": "int f(void);"}
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"rows": [item]}))
    with pytest.raises(ValueError, match="hash mismatch"):
        workflow.validate_row_input(path)


@pytest.mark.parametrize("model", ["claude-sonnet-5", "opus", "claude-opus"])
def test_receipt_rejects_wrong_backend(model):
    with pytest.raises(ValueError, match="Opus"):
        workflow.validate_envelope(envelope(model=model), "phase1-enum")


def test_receipt_rejects_turns_or_phase():
    with pytest.raises(ValueError, match="turn"):
        workflow.validate_envelope(envelope(turns=101), "phase1-enum")
    with pytest.raises(ValueError, match="phase"):
        workflow.validate_envelope(envelope(), "phase2-heap")


def test_prepare_copies_source_and_preserves_hashes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "analyzer.py").write_text("VALUE = 1\n")
    repo = tmp_path / "repo"
    for relative in [
        "docs/roadmap/tracks/analyzer_closure_20260918/spec.md",
        "docs/roadmap/tracks/analyzer_closure_20260918/plan.md",
        "docs/reports/2026-09-18-parent-analyzer-closure.md",
        "docs/operations/SONNET_CONTINUATION_HANDOFF.md",
    ]:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    repair = repo / "scripts/analyzer_repair"
    repair.mkdir(parents=True)
    (repair / "one.patch").write_text("patch")
    monkeypatch.setattr(workflow, "ROOT", repo)
    monkeypatch.setattr(workflow.subprocess, "check_output", lambda *a, **k: "deadbeef\n")
    output = tmp_path / "output"
    manifest = workflow.prepare(source, output, "phase1-enum")
    assert manifest["source_files"] == {"analyzer.py": workflow.digest(source / "analyzer.py")}
    (source / "analyzer.py").write_text("VALUE = 2\n")
    assert (output / "baseline/analyzer.py").read_text() == "VALUE = 1\n"
    assert (output / "working/analyzer.py").read_text() == "VALUE = 1\n"
    assert (output / "working/_workflow_context/spec.md").is_file()
    assert manifest["baseline_files"] == workflow.tree_manifest(output / "baseline")
    assert (output / "INCOMPLETE").exists()


def test_symlink_in_source_is_refused(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    target.write_text("x")
    (source / "link").symlink_to(target)
    with pytest.raises(ValueError, match="Symlink"):
        workflow.tree_manifest(source)
