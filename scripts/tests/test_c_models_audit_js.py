import json
import os
import subprocess


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "c-models-audit.js")


def test_c_models_audit_script_parses_under_node():
    subprocess.run(["node", "--check", SCRIPT], cwd=REPO, check=True)


def test_c_models_audit_mock_mode_returns_summary_json():
    cp = subprocess.run(
        ["node", SCRIPT, "--mock", "--pretty", "--concurrency", "2"],
        cwd=REPO,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )

    result = json.loads(cp.stdout)
    assert result["ok"] is True
    assert result["raw_findings"] >= 1
    assert result["confirmed_count"] >= 1
    assert "report" in result


def test_c_models_audit_output_creates_parent_dir(tmp_path):
    output = tmp_path / "nested" / "audit.json"

    subprocess.run(
        ["node", SCRIPT, "--mock", "--output", str(output)],
        cwd=REPO,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )

    result = json.loads(output.read_text())
    assert result["ok"] is True


def test_c_models_audit_agents_are_read_only_and_timeout_bounded():
    source = open(SCRIPT, encoding="utf-8").read()

    assert "'--sandbox', 'read-only'" in source
    assert "CODEX_AUDIT_TIMEOUT_MS" in source
    assert "timed out for" in source
    assert "detached: true" in source
    assert "process.kill(-child.pid, signal)" in source
