import json
from pathlib import Path

from inventory_scripts_assets import build_inventory, render_markdown


def test_inventory_is_deterministic_and_classifies_assets(tmp_path: Path):
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    (scripts / "tests").mkdir(parents=True)
    (scripts / "tests" / "test_x.py").write_text("# test\n", encoding="utf-8")
    (scripts / "run.py").write_text("print('x')\n", encoding="utf-8")
    (scripts / "copy.py").write_text("print('x')\n", encoding="utf-8")
    first = build_inventory(repo, scripts)
    second = build_inventory(repo, scripts)
    assert first == second
    assert first["asset_count"] == 3
    assert first["durable_asset_count"] == 3
    assert first["counts_by_kind"]["test"] == 1
    assert first["counts_by_kind"]["python"] == 2
    assert first["exact_duplicate_groups"] == [["scripts/copy.py", "scripts/run.py"]]
    assert first["workflow_order"][0] == "core"


def test_inventory_records_symlinks_and_markdown(tmp_path: Path):
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "target.txt").write_text("data\n", encoding="utf-8")
    (scripts / "link.txt").symlink_to("target.txt")
    inventory = build_inventory(repo, scripts)
    link = next(item for item in inventory["assets"] if item["path"].endswith("link.txt"))
    assert link["kind"] == "symlink"
    assert link["target"] == "target.txt"
    markdown = render_markdown(inventory)
    assert "## Asset index" in markdown
    assert "scripts/link.txt" in markdown
    assert "| `core` | `scripts/link.txt` |" in markdown


def test_markdown_uses_workflow_category_order(tmp_path: Path):
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    (scripts / "tests").mkdir(parents=True)
    (scripts / "topic_families").mkdir()
    (scripts / "tests" / "test_x.py").write_text("x", encoding="utf-8")
    (scripts / "topic_families" / "generate_candidates.py").write_text("x", encoding="utf-8")
    markdown = render_markdown(build_inventory(repo, scripts))
    assert markdown.index("| `generation` |") < markdown.index("| `tests` |")
