import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "scripts" / "check_staged_imports.py"


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True,
        capture_output=True,
    ).stdout.strip()


def _run(repo):
    return subprocess.run(
        [sys.executable, str(CHECK), "--root", str(repo)],
        cwd=repo,
        text=True,
        capture_output=True,
    )


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    importer = repo / "pkg" / "entry.py"
    importer.parent.mkdir()
    importer.write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, importer


def test_rejects_staged_import_of_untracked_repo_module(tmp_path):
    repo, importer = _init_repo(tmp_path)
    dependency = repo / "pkg" / "new_helper.py"
    dependency.write_text("VALUE = 2\n", encoding="utf-8")
    importer.write_text("from new_helper import VALUE\n", encoding="utf-8")
    _git(repo, "add", str(importer.relative_to(repo)))
    result = _run(repo)
    assert result.returncode == 1
    assert "pkg/new_helper.py" in result.stdout


def test_accepts_dependency_staged_with_importer(tmp_path):
    repo, importer = _init_repo(tmp_path)
    dependency = repo / "pkg" / "new_helper.py"
    dependency.write_text("VALUE = 2\n", encoding="utf-8")
    importer.write_text("from new_helper import VALUE\n", encoding="utf-8")
    _git(repo, "add", ".")
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_reads_importer_from_index_not_unstaged_worktree(tmp_path):
    repo, importer = _init_repo(tmp_path)
    dependency = repo / "pkg" / "new_helper.py"
    dependency.write_text("VALUE = 2\n", encoding="utf-8")
    importer.write_text("VALUE = 3\n", encoding="utf-8")
    _git(repo, "add", str(importer.relative_to(repo)))
    importer.write_text("from new_helper import VALUE\n", encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_rejects_literal_canonical_module_path(tmp_path):
    repo, importer = _init_repo(tmp_path)
    dependency = repo / "pkg" / "new_helper.py"
    dependency.write_text("VALUE = 2\n", encoding="utf-8")
    importer.write_text(
        "import os\nPATH = os.path.join('pkg', 'new_helper.py')\n",
        encoding="utf-8",
    )
    _git(repo, "add", str(importer.relative_to(repo)))
    result = _run(repo)
    assert result.returncode == 1
    assert "pkg/new_helper.py" in result.stdout
