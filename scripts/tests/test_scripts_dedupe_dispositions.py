import json
from pathlib import Path


def test_dedupe_dispositions_bind_existing_paths():
    root = Path(__file__).parents[2]
    catalog = root / "docs/reference/catalog/SCRIPTS_DEDUPE_DISPOSITIONS.json"
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["groups"]
    for group in payload["groups"]:
        assert group["disposition"]
        for relative in group["paths"]:
            assert (root / relative).is_file(), relative
