from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def test_spec_inversion_fails_closed_on_malformed_judge_output():
    source = (REPO / "scripts" / "audits" / "spec_inversion.py").read_text(
        encoding="utf-8")

    assert "if not isinstance(verdict, dict)" in source
    assert "malformed JSON output" in source
