import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import pytest

import teacher_judge_workflow as workflow


REQUEST = {"domain": "english", "instruction": "State whether P follows from P and Q."}
CANDIDATE = {"instruction": REQUEST["instruction"], "thought": "Conjunction elimination.", "response": "P follows."}
VERDICT = {"verdict": "pass", "reason": "Conjunction elimination is valid.", "issues": []}


@pytest.mark.parametrize("name", [
    "english-lexical-reference", "english-entailment-scope",
    "english-pragmatics-context", "english-meaning-text",
])
def test_semantics_skill_packet_contract(name):
    root = Path(__file__).resolve().parents[2] / "docs/reference/teacher_skills"
    path = root / name / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"---\nname: {name}\ndescription: ")
    version = {
        "english-meaning-text": "1.3.0",
        "english-entailment-scope": "1.5.0",
        "english-pragmatics-context": "1.2.0",
    }.get(name, "1.1.0")
    assert f'version: "{version}"' in text.split("---", 2)[1]
    assert len(text.encode()) < 6000
    for heading in ("## Use", "## Procedure", "## Original Examples", "## Failure Checks", "## Evidence"):
        assert heading in text
    for target in ("../README.md", "../SOURCES.md"):
        assert f"]({target})" in text
        assert (path.parent / target).is_file()


@pytest.mark.parametrize("name", [
    "strict-c-arithmetic", "strict-c-memory",
    "strict-c-interfaces", "strict-c-test-design",
])
def test_strict_c_skill_packet_contract(name):
    root = Path(__file__).resolve().parents[2] / "docs/reference/teacher_skills"
    path = root / name / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"---\nname: {name}\ndescription: ")
    version = "1.2.0" if name == "strict-c-test-design" else "1.1.0"
    assert f'version: "{version}"' in text.split("---", 2)[1]
    assert len(text.encode()) < 6000
    for heading in ("Use", "Procedure", "Original Examples", "Failure Checks", "Evidence"):
        assert f"## {heading}" in text
    for target in ("../README.md", "../C_SOURCES.md"):
        assert f"]({target})" in text
        assert (path.parent / target).is_file()
    assert f"({name}/SKILL.md)" in (root / "README.md").read_text()


def test_strict_c_teaching_examples_independent_arithmetic():
    """Trusted mathematical fixtures only; no compiler or admission claim."""
    for x, y in itertools.product(range(-100, 101), repeat=2):
        relational = int(x > y) - int(x < y)
        assert relational == (0 if x == y else (1 if x > y else -1))
    assert (-3) * 5 + (-2) == -17
    assert -17 // 5 != -3
    clamp_table = [((-10, 0), 0), ((-10, 3), 1), ((9, 5), 0)]
    for (a, b), expected in clamp_table:
        assert int(min(5, max(0, a)) != min(5, max(0, b))) == expected


@pytest.mark.parametrize("values,expected", [
    ([4, 2, 0, 9], 2), ([], 0), ([7], 1), ([-1, 8], 0), ([2, 0, 3], 1),
])
def test_strict_c_teaching_prefix_examples(values, expected):
    actual = next((i for i, value in enumerate(values) if value <= 0), len(values))
    assert actual == expected
    if values in ([4, 2, 0, 9], [2, 0, 3]):
        assert actual != sum(value > 0 for value in values)


def test_c_teaching_macro_grouping_contrast():
    """Trusted arithmetic only, not a macro expander or C execution."""
    assert 2 * 4 + 3 == 11
    assert 2 * (4 + 3) == 14
    assert 2 * 4 + 3 != 2 * (4 + 3)


def test_c_teaching_trace_equivalence_counterexample():
    """Trusted fixture simulation, not execution or verification of generated C."""
    before, after = [], []
    i = j = 2
    while i < 5:
        i += 1
        before.append(i)
    while j < 5:
        after.append(j)
        j += 1
    assert i == j == 5
    assert before == [3, 4, 5]
    assert after == [2, 3, 4]
    assert before != after


def test_c_teaching_sort_requires_multiplicity():
    from collections import Counter
    source = [3, 1, 3]
    valid, invalid = [1, 3, 3], [1, 2, 3]
    for result in (valid, invalid):
        assert all(a <= b for a, b in zip(result, result[1:]))
    assert Counter(valid) == Counter(source)
    assert Counter(invalid) != Counter(source)


def test_semantics_quantifier_scope_countermodel():
    """Exhaustive only for the explicitly declared two-by-two finite domain."""
    models = list(itertools.product((False, True), repeat=4))
    def each_reviewer_some_file(model):
        return (model[0] or model[1]) and (model[2] or model[3])
    def some_file_every_reviewer(model):
        return (model[0] and model[2]) or (model[1] and model[3])
    witness = (True, False, False, True)
    assert each_reviewer_some_file(witness)
    assert not some_file_every_reviewer(witness)
    assert all(not some_file_every_reviewer(m) or each_reviewer_some_file(m) for m in models)


def test_semantics_existential_and_scalar_counterexamples():
    glinters = set()
    devices = {"item-k"}
    assert glinters <= devices
    assert not (glinters & devices)
    panels = {"panel-a", "panel-b"}
    passed = panels.copy()
    assert bool(passed & panels)  # Existential some is compatible with all.
    assert panels <= passed
    assert not (panels - passed)
    assert 3 >= 2 and 3 != 2  # At-least-two is not exactly-two.

def test_teacher_skill_development_labels_are_grounded():
    """Validate trusted fixture labels, not arbitrary model output or admission."""
    path = Path(__file__).resolve().parents[2] / "docs/reference/teacher_skill_development_cases.json"
    packet = json.loads(path.read_text(encoding="utf-8"))
    assert packet["purpose"] == "teacher_skill_development_only"
    assert packet["training_eligible"] is False
    assert packet["protected_holdout"] is False
    cases = packet["cases"]
    assert len(cases) == len({case["id"] for case in cases}) == 8
    assert sum(case["expected_issue"] is None for case in cases) == 4
    for case in cases:
        if case["check"] == "self_contained_premises":
            # Exact excerpts are an authored-fixture invariant, not a prose judge.
            missing = any(premise not in case["instruction"] for premise in case["required_premises"])
            issue = "missing_premise" if missing else None
        else:
            assert case["check"] == "assertion_expectation"
            a, b, lo, hi = case["arguments"]
            assert lo <= hi
            expected = int(min(hi, max(lo, a)) != min(hi, max(lo, b)))
            issue = "incorrect_assertion" if expected != case["asserted_result"] else None
        assert issue == case["expected_issue"], case["id"]

@pytest.fixture(autouse=True)
def isolated_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "BUDGET_PATH", tmp_path / "budget.sqlite3")


@pytest.fixture
def fake_cloud_enabled(monkeypatch):
    monkeypatch.setattr(workflow, "CLOUD_CALLS_PAUSED", False)


@pytest.mark.parametrize("domain,fields", [
    ("strict_c", {"instruction", "reasoning", "code", "testbench"}),
    ("english", {"instruction", "thought", "response"}),
])
def test_teacher_contract(domain, fields):
    schema = workflow.teacher_schema(domain)
    assert set(schema["required"]) == fields
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("value", [
    {}, {**REQUEST, "domain": "combined"}, {**REQUEST, "instruction": " "},
    {**REQUEST, "instruction": 3}, {**REQUEST, "verified": True},
])
def test_bad_request(value):
    with pytest.raises(ValueError):
        workflow.validate_request(value)


@pytest.mark.parametrize("value", [
    {}, {**CANDIDATE, "instruction": "Changed task"},
    {**CANDIDATE, "verification": {"success": True}},
    {**CANDIDATE, "thought": []}, {**CANDIDATE, "response": ""},
])
def test_bad_candidate(value):
    with pytest.raises(ValueError):
        workflow.validate_candidate(REQUEST, value)


@pytest.mark.parametrize("value", [
    {}, {**VERDICT, "verdict": True}, {**VERDICT, "issues": "none"},
    {**VERDICT, "issues": ["Contradiction"]},
    {**VERDICT, "verdict": "reject"}, {**VERDICT, "verified": True},
    {**VERDICT, "reason": " "},
])
def test_bad_verdict(value):
    with pytest.raises(ValueError):
        workflow.validate_verdict(value)


def test_json_rejects_duplicates_constants_fences_and_symlinks(tmp_path):
    path = tmp_path / "input.json"
    for body in ('{"x":1,"x":2}', '{"x":NaN}', '```json\n{}\n```'):
        path.write_text(body)
        with pytest.raises(ValueError):
            workflow.read_json(path)
    path.write_text("{}")
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        workflow.read_json(link)


def test_command_roles_are_low_and_restricted(tmp_path):
    teacher = workflow.agent_command("teacher", "/bin/codex", tmp_path, "english")
    judge = workflow.agent_command("judge", "/bin/claude", tmp_path, "english")
    assert 'model_reasoning_effort="low"' in teacher
    assert teacher[teacher.index("--model") + 1] == "gpt-6-astra"
    assert teacher[teacher.index("--sandbox") + 1] == "read-only"
    for feature in workflow.CODEX_DISABLED_FEATURES:
        assert ["--disable", feature] in [teacher[i:i + 2] for i in range(len(teacher) - 1)]
    assert judge[judge.index("--model") + 1] == "fable"
    assert judge[judge.index("--effort") + 1] == "low"
    assert judge[judge.index("--tools") + 1] == ""
    assert "--safe-mode" in judge and "--json-schema" in judge
    assert not any("dangerously" in arg for arg in teacher + judge)


PREFLIGHT_FLAGS = {
    "teacher": (
        "--ignore-user-config", "--strict-config", "--ephemeral",
        "--output-schema", "--output-last-message", "--disable",
    ),
    "judge": (
        "--effort", "--safe-mode", "--tools", "--strict-mcp-config",
        "--json-schema", "--no-session-persistence",
    ),
}


@pytest.fixture
def preflight_cli(tmp_path, monkeypatch):
    binary = tmp_path / "fake-cli"
    binary.write_bytes(b"fixture, never executed")
    payload = {
        "teacher": "\n".join(PREFLIGHT_FLAGS["teacher"]),
        "judge": "\n".join(PREFLIGHT_FLAGS["judge"]),
        "features": "\n\n".join(
            f"{name} stable false" for name in workflow.CODEX_DISABLED_FEATURES
        ),
    }
    calls = []
    monkeypatch.setattr(workflow.shutil, "which", lambda executable: str(binary))

    def run(args, prompt, work, timeout):
        assert prompt == ""
        assert timeout == 30
        assert args[0] == str(binary)
        if args[1:] == ["features", "list"]:
            text = payload["features"]
        elif args[1:] == ["exec", "--help"]:
            text = payload["teacher"]
        else:
            assert args[1:] == ["--help"]
            text = payload["judge"]
        calls.append(args[1:])
        (work / "stdout.log").write_text(text, encoding="utf-8")

    monkeypatch.setattr(workflow, "_run_cli", run)
    yield binary, payload, calls
    assert workflow.CLOUD_CALLS_PAUSED is True
    assert not workflow.BUDGET_PATH.exists()


@pytest.mark.parametrize("role", ["teacher", "judge"])
def test_preflight_binds_binary_and_checks_capabilities(tmp_path, role, preflight_cli):
    binary, _, calls = preflight_cli
    result = workflow._preflight(role, "fake-cli", tmp_path)
    assert result == {
        "path": str(binary),
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    expected = [["exec", "--help"], ["features", "list"]] if role == "teacher" else [["--help"]]
    assert calls == expected


@pytest.mark.parametrize("role", ["teacher", "judge"])
def test_preflight_missing_cli_has_no_side_effects(tmp_path, monkeypatch, role):
    monkeypatch.setattr(workflow.shutil, "which", lambda executable: None)
    monkeypatch.setattr(workflow, "_run_cli", lambda *args: pytest.fail("CLI ran"))
    with pytest.raises(RuntimeError, match=f"{role} CLI not found"):
        workflow._preflight(role, "missing", tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role,missing", [
    (role, flag) for role, flags in PREFLIGHT_FLAGS.items() for flag in flags
])
def test_preflight_requires_each_capability(tmp_path, role, missing, preflight_cli):
    _, payload, calls = preflight_cli
    payload[role] = "\n".join(flag for flag in PREFLIGHT_FLAGS[role] if flag != missing)
    with pytest.raises(RuntimeError, match=f"{role} CLI lacks required capabilities"):
        workflow._preflight(role, "fake-cli", tmp_path)
    assert len(calls) == 1


def test_preflight_requires_all_teacher_tool_restrictions(tmp_path, preflight_cli):
    _, payload, calls = preflight_cli
    payload["features"] = "\n".join(workflow.CODEX_DISABLED_FEATURES[:-1])
    with pytest.raises(RuntimeError, match="teacher CLI lacks required tool restrictions"):
        workflow._preflight("teacher", "fake-cli", tmp_path)
    assert calls == [["exec", "--help"], ["features", "list"]]


@pytest.mark.parametrize("role", ["teacher", "judge"])
def test_preflight_rejects_binary_changed_by_cli(tmp_path, monkeypatch, role, preflight_cli):
    binary, _, _ = preflight_cli
    fake_run = workflow._run_cli

    def mutate(*args):
        fake_run(*args)
        binary.write_bytes(b"changed fixture")

    monkeypatch.setattr(workflow, "_run_cli", mutate)
    with pytest.raises(RuntimeError, match="CLI changed during preflight"):
        workflow._preflight(role, "fake-cli", tmp_path)


@pytest.mark.parametrize("role", ["teacher", "judge"])
@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
def test_preflight_propagates_cli_failure(tmp_path, monkeypatch, role, error_type, preflight_cli):
    failure = error_type("fixture CLI failure")

    def fail(*args):
        raise failure

    monkeypatch.setattr(workflow, "_run_cli", fail)
    with pytest.raises(error_type) as caught:
        workflow._preflight(role, "fake-cli", tmp_path)
    assert caught.value is failure


@pytest.mark.parametrize("envelope", [
    {"result": json.dumps(VERDICT)},
    {"type": "result", "subtype": "success", "is_error": True, "structured_output": VERDICT},
    {"type": "result", "subtype": "error_max_turns", "is_error": False, "structured_output": VERDICT},
])
def test_no_heuristic_judge_output(envelope):
    with pytest.raises(ValueError):
        workflow.judge_output(envelope)


def test_preview_does_not_launch_or_write(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "_preflight", lambda *a: pytest.fail("launched"))
    out = tmp_path / "run"
    result = workflow.run_workflow(REQUEST, out)
    assert result["status"] == "preview"
    assert result["effort"] == {"teacher": "low", "judge": "low"}
    assert not out.exists()


@pytest.mark.parametrize("judge_fails", [False, True])
def test_fake_workflow_retains_candidate_without_admission(tmp_path, monkeypatch, judge_fails, fake_cloud_enabled):
    monkeypatch.setattr(workflow, "_preflight", lambda role, executable, work: {"path": executable, "sha256": "a" * 64})
    calls = []

    def fake(command, prompt, work, timeout):
        calls.append((command, prompt, work))
        if command[0] == "codex":
            Path(command[command.index("--output-last-message") + 1]).write_text(json.dumps(CANDIDATE))
        elif judge_fails:
            raise RuntimeError("transport failure")
        else:
            (work / "stdout.log").write_text(json.dumps({"type": "result", "subtype": "success", "is_error": False, "structured_output": VERDICT}))

    monkeypatch.setattr(workflow, "_run_cli", fake)
    out = tmp_path / "run"
    if judge_fails:
        with pytest.raises(RuntimeError):
            workflow.run_workflow(REQUEST, out, execute=True)
        result = workflow.read_json(out / "failure.json")
        assert (out / "INCOMPLETE").exists()
    else:
        result = workflow.run_workflow(REQUEST, out, execute=True)
        assert result["status"] == "diagnostic_complete"
        assert result["judge"]["verdict"] == "pass"
        assert not (out / "INCOMPLETE").exists()
    assert workflow.read_json(out / "teacher/result.json") == CANDIDATE
    assert result["training_eligible"] is False
    assert result["verified"] is False
    assert result["scoring_authority"] is False
    assert len(calls) == 2
    assert REQUEST["instruction"] in calls[1][1]
    assert "gpt-6-astra" not in calls[1][1]
    with pytest.raises(FileExistsError):
        workflow.run_workflow(REQUEST, out, execute=True)


@pytest.mark.parametrize("seconds", [0, -1, 3601, True])
def test_invalid_deadline_refused_before_side_effects(tmp_path, seconds):
    with pytest.raises(ValueError):
        workflow.run_workflow(REQUEST, tmp_path / "run", timeout=seconds)
    assert not (tmp_path / "run").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group execution only")
def test_cli_timeout_and_error_are_failures(tmp_path):
    with pytest.raises(TimeoutError):
        workflow._run_cli([sys.executable, "-c", "import time; time.sleep(30)"], "", tmp_path, 0.15)
    assert (tmp_path / "stdout.log").exists()
    other = tmp_path / "nonzero"
    other.mkdir()
    with pytest.raises(RuntimeError):
        workflow._run_cli([sys.executable, "-c", "raise SystemExit(2)"], "", other, 2)


def test_reject_verdict_is_diagnostic_not_an_execution_failure():
    value = {"verdict": "reject", "reason": "Missing premise.", "issues": ["P is not given."]}
    assert workflow.judge_output({"type": "result", "subtype": "success", "is_error": False,
                                  "structured_output": value}) == value


def test_preflight_failure_never_calls_teacher(tmp_path, monkeypatch, fake_cloud_enabled):
    def preflight(role, executable, work):
        if role == "judge":
            raise RuntimeError("missing judge")
        return {"path": executable, "sha256": "a" * 64}
    monkeypatch.setattr(workflow, "_preflight", preflight)
    monkeypatch.setattr(workflow, "_run_cli", lambda *a: pytest.fail("model called"))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError):
        workflow.run_workflow(REQUEST, output, execute=True)
    assert (output / "INCOMPLETE").exists()
    assert workflow.read_json(output / "failure.json")["verified"] is False


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group execution only")
def test_oversized_cli_logs_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "MAX_BYTES", 1024)
    with pytest.raises(RuntimeError, match="log exceeds"):
        workflow._run_cli([sys.executable, "-c", "print('x' * 2048)"], "", tmp_path, 2)


def test_no_higher_effort_cli_override():
    with pytest.raises(SystemExit) as error:
        workflow.main(["--request", "example", "--output", "output", "--effort", "high"])
    assert error.value.code == 2


def test_strict_c_candidate_requires_exact_task():
    request = {"domain": "strict_c", "instruction": "Implement identity."}
    candidate = {"instruction": request["instruction"], "reasoning": "Return the input.",
                 "code": "int identity(int x) { return x; }", "testbench": "int main(void) { return 0; }"}
    workflow.validate_candidate(request, candidate)
    with pytest.raises(ValueError):
        workflow.validate_candidate(request, {**candidate, "oracle_passed": True})


def test_combined_budget_stops_at_1000_without_daily_reset(tmp_path, fake_cloud_enabled):
    assert workflow.CALL_LIMIT == 1000
    for index in range(workflow.CALL_LIMIT):
        assert workflow.reserve_call("teacher" if index % 2 == 0 else "judge", tmp_path / str(index)) == index + 1
    with pytest.raises(RuntimeError, match="exhausted"):
        workflow.reserve_call("teacher", tmp_path / "1001")


def test_budget_counts_failed_call_attempts(tmp_path, monkeypatch, fake_cloud_enabled):
    monkeypatch.setattr(workflow, "_preflight", lambda role, executable, work: {"path": executable, "sha256": "a" * 64})
    def fail(*args):
        raise RuntimeError("failure")
    monkeypatch.setattr(workflow, "_run_cli", fail)
    with pytest.raises(RuntimeError):
        workflow.run_workflow(REQUEST, tmp_path / "run", execute=True)
    assert workflow.reserve_call("teacher", tmp_path / "next") == 2


def test_budget_reservation_is_serialized(tmp_path, fake_cloud_enabled):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        numbers = list(pool.map(lambda i: workflow.reserve_call("teacher", tmp_path / str(i)), range(24)))
    assert sorted(numbers) == list(range(1, 25))


def test_cloud_hold_preview_is_explicit_and_side_effect_free(tmp_path):
    assert workflow.CLOUD_CALLS_PAUSED is True
    out = tmp_path / "preview"
    result = workflow.run_workflow(REQUEST, out)
    assert result["execution_paused"] is True
    assert "Swan and Maple" in result["pause_reason"]
    assert not out.exists() and not workflow.BUDGET_PATH.exists()


def test_cloud_hold_refuses_execution_before_preflight_and_writes(tmp_path, monkeypatch):
    assert workflow.CLOUD_CALLS_PAUSED is True
    monkeypatch.setattr(workflow, "_preflight", lambda *a: pytest.fail("CLI preflight ran"))
    monkeypatch.setattr(workflow, "_run_cli", lambda *a: pytest.fail("CLI ran"))
    out = tmp_path / "held"
    with pytest.raises(RuntimeError, match="Astra and Fable are on hold"):
        workflow.run_workflow(REQUEST, out, execute=True)
    assert not out.exists() and not workflow.BUDGET_PATH.exists()


@pytest.mark.parametrize("role", ["teacher", "judge"])
def test_cloud_hold_blocks_direct_reservation_without_creating_ledger(tmp_path, role):
    assert workflow.CLOUD_CALLS_PAUSED is True
    with pytest.raises(RuntimeError, match="on hold"):
        workflow.reserve_call(role, tmp_path / role)
    assert not workflow.BUDGET_PATH.exists()


def test_cloud_hold_preserves_existing_attempts(tmp_path, monkeypatch):
    assert workflow.CLOUD_CALLS_PAUSED is True
    with monkeypatch.context() as unlocked:
        unlocked.setattr(workflow, "CLOUD_CALLS_PAUSED", False)
        for i in range(4):
            workflow.reserve_call("teacher", tmp_path / str(i))
    before = workflow.BUDGET_PATH.read_bytes()
    with pytest.raises(RuntimeError, match="on hold"):
        workflow.reserve_call("judge", tmp_path / "next")
    assert workflow.BUDGET_PATH.read_bytes() == before


def test_cloud_hold_cli_reports_reason_without_execution(tmp_path, monkeypatch, capsys):
    assert workflow.CLOUD_CALLS_PAUSED is True
    request = tmp_path / "request.json"
    request.write_text(json.dumps(REQUEST))
    monkeypatch.setattr(workflow, "_preflight", lambda *a: pytest.fail("CLI preflight ran"))
    out = tmp_path / "held"
    assert workflow.main(["--request", str(request), "--output", str(out), "--execute"]) == 1
    assert "Astra and Fable are on hold" in capsys.readouterr().out
    assert not out.exists() and not workflow.BUDGET_PATH.exists()


def test_hold_between_roles_stops_judge_without_refunding_teacher(tmp_path, monkeypatch, fake_cloud_enabled):
    monkeypatch.setattr(workflow, "_preflight", lambda role, executable, work: {"path": executable, "sha256": "a" * 64})
    calls = []

    def fake(command, prompt, work, timeout):
        calls.append(command)
        assert command[0] == "codex"
        (work / "last-message.json").write_text(json.dumps(CANDIDATE))
        monkeypatch.setattr(workflow, "CLOUD_CALLS_PAUSED", True)

    monkeypatch.setattr(workflow, "_run_cli", fake)
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="on hold"):
        workflow.run_workflow(REQUEST, out, execute=True)
    assert len(calls) == 1
    assert (out / "teacher/result.json").exists()
    assert workflow.read_json(out / "failure.json")["teacher_call_number"] == 1
    monkeypatch.setattr(workflow, "CLOUD_CALLS_PAUSED", False)
    assert workflow.reserve_call("teacher", tmp_path / "next") == 2
