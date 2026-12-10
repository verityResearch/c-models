from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "validation-methods-audit.js"


def test_validation_methods_audit_script_parses_under_node():
    subprocess.run(["node", "--check", str(SCRIPT)], cwd=REPO, check=True)


def test_validation_methods_audit_agents_are_read_only_and_timeout_bounded():
    source = SCRIPT.read_text(encoding="utf-8")

    assert "'--sandbox', 'read-only'" in source
    assert "CODEX_AUDIT_TIMEOUT_MS" in source
    assert "timed out for" in source
