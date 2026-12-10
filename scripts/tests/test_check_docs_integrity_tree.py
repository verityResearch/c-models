import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_docs_integrity as cdi

STATUS = "> Status: current (verified 2026-07-06)"


def make_tree(tmp_path):
    """Minimal curated tree: INDEX + one indexed doc, all links valid."""
    proj = tmp_path / "docs" / "project"
    proj.mkdir(parents=True)
    (proj / "INDEX.md").write_text(
        f"# Project Context\n{STATUS}\n\n- [Product](./product.md)\n"
    )
    (proj / "product.md").write_text(f"# Product\n{STATUS}\n\nbody\n")
    resume = tmp_path / "docs" / "operations" / "codex_resume"
    resume.mkdir(parents=True)
    (resume / "PIPELINE_STATE.json").write_text("{}\n", encoding="utf-8")
    return tmp_path


def test_clean_tree_passes(tmp_path):
    make_tree(tmp_path)
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0


def test_broken_link_fails(tmp_path):
    make_tree(tmp_path)
    doc = tmp_path / "docs/project/product.md"
    doc.write_text(f"# Product\n{STATUS}\n\n[gone](./nope.md)\n")
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 1


def test_missing_status_header_fails(tmp_path):
    make_tree(tmp_path)
    (tmp_path / "docs/project/product.md").write_text("# Product\n\nno status\n")
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 1


def test_unindexed_file_fails(tmp_path):
    make_tree(tmp_path)
    (tmp_path / "docs/project/orphan.md").write_text(f"# Orphan\n{STATUS}\n")
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 1


def test_dir_link_covers_children(tmp_path):
    make_tree(tmp_path)
    idx = tmp_path / "docs/project/INDEX.md"
    idx.write_text(idx.read_text() + "- [Monuments](./monuments/)\n")
    mon = tmp_path / "docs/project/monuments"
    mon.mkdir()
    (mon / "TENETS.md").write_text(f"# Tenets\n> Status: doctrine (verified 2026-07-06)\n")
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0


def test_root_relative_index_link_covers_curated_file(tmp_path):
    make_tree(tmp_path)
    idx = tmp_path / "docs/project/INDEX.md"
    idx.write_text(
        f"# Project Context\n{STATUS}\n\n"
        "- [Product](/docs/project/product.md)\n"
    )
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0


def test_stale_doc_warns_but_passes(tmp_path, capsys):
    make_tree(tmp_path)
    (tmp_path / "docs/project/product.md").write_text(
        "# Product\n> Status: current (verified 2026-01-01)\n"
    )
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0
    assert "WARN" in capsys.readouterr().out


def test_historical_never_stale(tmp_path, capsys):
    make_tree(tmp_path)
    (tmp_path / "docs/project/product.md").write_text(
        "# Product\n> Status: historical (verified 2026-01-01)\n"
    )
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0
    assert "WARN" not in capsys.readouterr().out


def test_file_url_links_skipped(tmp_path):
    make_tree(tmp_path)
    doc = tmp_path / "docs/project/product.md"
    doc.write_text(f"# Product\n{STATUS}\n\n[ide](file:///Users/user/x.py)\n")
    assert cdi.main(["--root", str(tmp_path), "--today", "2026-07-06"]) == 0
