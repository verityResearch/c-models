from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def test_agy_sample_gen_audit_does_not_skip_permissions():
    script = (REPO / "scripts" / "agy-sample-gen-audit.js").read_text(
        encoding="utf-8")

    assert "--dangerously-skip-permissions" not in script
