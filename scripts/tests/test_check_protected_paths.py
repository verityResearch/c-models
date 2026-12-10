import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "scripts" / "check_protected_paths.py"


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True,
        capture_output=True,
    ).stdout.strip()


def _run(repo, *args):
    return subprocess.run(
        [sys.executable, str(CHECK), *args],
        cwd=repo,
        text=True,
        capture_output=True,
    )


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    ledger = repo / "docs" / "project" / "DECISIONS.md"
    protected = repo / "docs" / "project" / "monuments" / "TENETS.md"
    ledger.parent.mkdir(parents=True)
    protected.parent.mkdir(parents=True)
    ledger.write_text(
        "# Decisions\n\n## D-20260712-01 — initial\n\n- Decision: keep.\n",
        encoding="utf-8",
    )
    protected.write_text("fixed\n", encoding="utf-8")
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, ledger, protected


def test_cached_protected_change_requires_new_decision(tmp_path):
    repo, _ledger, protected = _init_repo(tmp_path)
    protected.write_text("changed\n", encoding="utf-8")
    _git(repo, "add", str(protected.relative_to(repo)))
    result = _run(repo, "--cached")
    assert result.returncode == 1
    assert "without an appended decision" in result.stdout


def test_cached_protected_change_accepts_appended_decision(tmp_path):
    repo, ledger, protected = _init_repo(tmp_path)
    protected.write_text("changed\n", encoding="utf-8")
    ledger.write_text(
        ledger.read_text(encoding="utf-8")
        + "\n## D-20260712-02 — monument update\n\n- Decision: update.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    result = _run(repo, "--cached")
    assert result.returncode == 0, result.stdout + result.stderr


def test_base_mode_fails_closed_on_unresolvable_base(tmp_path):
    repo, _ledger, _protected = _init_repo(tmp_path)
    result = _run(repo, "--base", "missing", "--require-base")
    assert result.returncode == 1
    assert "failed closed" in result.stdout


def test_base_mode_requires_decision_in_same_diff(tmp_path):
    repo, _ledger, protected = _init_repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    protected.write_text("changed\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "unapproved protected change")
    result = _run(repo, "--base", base, "--require-base")
    assert result.returncode == 1
    assert str(protected.relative_to(repo)) in result.stdout


def test_base_mode_uses_exact_old_tip_on_divergent_history(tmp_path):
    repo, _ledger, protected = _init_repo(tmp_path)
    common = _git(repo, "rev-parse", "HEAD")
    protected.write_text("old-tip-governance\n", encoding="utf-8")
    _git(repo, "add", str(protected.relative_to(repo)))
    _git(repo, "commit", "-m", "old tip protected state")
    old_tip = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "replacement", common)
    (repo / "replacement.txt").write_text("replacement\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "replacement history")
    new_tip = _git(repo, "rev-parse", "HEAD")

    result = _run(
        repo, "--base", old_tip, "--head", new_tip, "--require-base",
    )
    assert result.returncode == 1
    assert str(protected.relative_to(repo)) in result.stdout
