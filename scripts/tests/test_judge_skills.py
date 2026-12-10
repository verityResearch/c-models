"""Offline packet checks; not judge calibration or execution permission."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKETS = ROOT / "docs/reference/judge_skills"

@pytest.mark.parametrize("name", [
    "validator-operations", "english-review", "strict-c-review",
])
def test_judge_packet_contract(name):
    text = (PACKETS / name / "SKILL.md").read_text()
    assert text.startswith(f"---\nname: {name}\ndescription: ")
    version = "1.1.0" if name == "validator-operations" else "1.0.0"
    assert f'version: "{version}"' in text.split("---", 2)[1]
    assert "## Procedure" in text
    assert "## Sources And Limits" in text
    assert len(text.encode()) < 5000
    assert f"{name}/SKILL.md" in (PACKETS / "README.md").read_text()

def test_judge_integration_keeps_authority_external():
    text = (PACKETS / "README.md").read_text()
    for boundary in ("read-only/no-shell", "tool calling remains unverified",
                     "false rejection and false acceptance", "not calibrated",
                     "actual rendered prompt hashes", "exact output schema"):
        assert boundary in text
