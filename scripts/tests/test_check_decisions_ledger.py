import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_decisions_ledger as cdl


def test_parse_ids():
    text = "# Ledger\n## D-20260706-01 — first\nbody\n## D-20260706-02 — second\n"
    assert cdl.parse_ids(text) == ["D-20260706-01", "D-20260706-02"]


def test_parse_ids_ignores_malformed():
    text = "## D-2026-01 — bad id\n## D-20260706-01 — good\n"
    assert cdl.parse_ids(text) == ["D-20260706-01"]


def test_removed_lines_flags_deletions():
    diff = (
        "--- a/docs/project/DECISIONS.md\n"
        "+++ b/docs/project/DECISIONS.md\n"
        "@@ -10,1 +10,0 @@\n"
        "-  - Decision: something we now deny\n"
    )
    assert cdl.removed_lines(diff) == ["-  - Decision: something we now deny"]


def test_removed_lines_clean_on_pure_append():
    diff = (
        "--- a/docs/project/DECISIONS.md\n"
        "+++ b/docs/project/DECISIONS.md\n"
        "@@ -20,0 +21,2 @@\n"
        "+## D-20260707-01 — new\n"
        "+  - Decision: appended\n"
    )
    assert cdl.removed_lines(diff) == []


def test_duplicate_ids_detected():
    assert cdl.duplicate_ids(["D-20260706-01", "D-20260706-01"]) == ["D-20260706-01"]
    assert cdl.duplicate_ids(["D-20260706-01", "D-20260706-02"]) == []


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True,
        capture_output=True,
    ).stdout.strip()


def _repo_with_ledger(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    ledger = repo / "docs" / "project" / "DECISIONS.md"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        "# Decisions\n\n## D-20260712-01 — initial\n\n- Decision: keep.\n",
        encoding="utf-8",
    )
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    monkeypatch.chdir(repo)
    return repo, ledger


def test_cached_mode_checks_index_append_only(tmp_path, monkeypatch):
    repo, ledger = _repo_with_ledger(tmp_path, monkeypatch)
    ledger.write_text(
        ledger.read_text(encoding="utf-8")
        + "\n## D-20260712-02 — appended\n\n- Decision: add.\n",
        encoding="utf-8",
    )
    _git(repo, "add", str(ledger.relative_to(repo)))
    assert cdl.main(["--cached"]) == 0


def test_cached_mode_rejects_staged_rewrite(tmp_path, monkeypatch):
    repo, ledger = _repo_with_ledger(tmp_path, monkeypatch)
    ledger.write_text(
        ledger.read_text(encoding="utf-8").replace("Decision: keep", "Decision: rewrite"),
        encoding="utf-8",
    )
    _git(repo, "add", str(ledger.relative_to(repo)))
    assert cdl.main(["--cached"]) == 1


def test_require_base_fails_closed_when_revision_is_missing(
    tmp_path, monkeypatch,
):
    _repo_with_ledger(tmp_path, monkeypatch)
    assert cdl.main(["--base", "missing-revision", "--require-base"]) == 1


def test_base_mode_uses_exact_old_tip_on_divergent_history(
    tmp_path, monkeypatch,
):
    repo, ledger = _repo_with_ledger(tmp_path, monkeypatch)
    common = _git(repo, "rev-parse", "HEAD")
    ledger.write_text(
        ledger.read_text(encoding="utf-8")
        + "\n## D-20260712-02 — old tip only\n\n- Decision: preserve.\n",
        encoding="utf-8",
    )
    _git(repo, "add", str(ledger.relative_to(repo)))
    _git(repo, "commit", "-m", "old tip decision")
    old_tip = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "replacement", common)
    (repo / "replacement.txt").write_text("replacement\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "replacement history")
    new_tip = _git(repo, "rev-parse", "HEAD")

    assert cdl.main([
        "--base", old_tip, "--head", new_tip, "--require-base",
    ]) == 1
