from pathlib import Path

import pytest
from teacher_resources import resource_paths, stage_resources

ROOT = Path(__file__).resolve().parents[2]

@pytest.mark.parametrize("domain", ["english", "strict_c"])
def test_pack_contains_skills_generators_and_verifier_without_corpora(domain, tmp_path):
    manifest = stage_resources(ROOT, domain, tmp_path / "pack")
    names = list(manifest["files"])
    assert any(name.endswith("/SKILL.md") for name in names)
    assert any(name.endswith("verification/engine.py") for name in names)
    assert any("generate_" in name for name in names)
    assert not any("holdout" in name or name.endswith(".jsonl") for name in names)
    assert manifest["scope"] == "source_reference_only"
    with pytest.raises(FileExistsError):
        stage_resources(ROOT, domain, tmp_path / "pack")

def test_unknown_domain_refused():
    with pytest.raises(KeyError):
        resource_paths(ROOT, "other")
