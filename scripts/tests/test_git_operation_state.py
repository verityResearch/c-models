"""Operation-state checks must refuse stale metadata without modifying it."""

from pathlib import Path
import subprocess
import shutil

import pytest

from check_git_operation_state import check_operation_state
import check_git_operation_state as guard


@pytest.mark.parametrize("marker", [None, "CHERRY_PICK_HEAD", "sequencer"])
def test_real_git_metadata(tmp_path: Path, marker: str | None) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    if marker is not None:
        path = tmp_path / ".git" / marker
        if marker == "sequencer":
            path.mkdir()
        else:
            path.write_text("invalid-but-still-pending\n")
    assert check_operation_state(tmp_path) == ([] if marker is None else [marker])
    if marker is not None:
        assert (tmp_path / ".git" / marker).exists()


def test_non_repository_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="cannot resolve"):
        check_operation_state(tmp_path)


@pytest.mark.parametrize("error", [PermissionError("denied"),
                                  subprocess.TimeoutExpired("git", 10)])
def test_main_refuses_lookup_errors(monkeypatch, error: Exception) -> None:
    def fail(_root):
        raise error
    monkeypatch.setattr(guard, "check_operation_state", fail)
    assert guard.main() == 1


def test_linked_worktree_uses_its_own_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    linked = tmp_path / "linked"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Fixture",
         "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "--allow-empty", "-qm", "fixture"], check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(linked)],
        check=True, capture_output=True,
    )
    marker = Path(subprocess.check_output(
        ["git", "-C", str(linked), "rev-parse", "--git-path", "sequencer"],
        text=True,
    ).strip())
    marker.mkdir()
    assert check_operation_state(linked) == ["sequencer"]
    assert check_operation_state(repo) == []
    assert marker.is_dir()


def test_dangling_marker_is_not_silently_ignored(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    marker = tmp_path / ".git" / "CHERRY_PICK_HEAD"
    marker.symlink_to("missing-target")
    assert check_operation_state(tmp_path) == ["CHERRY_PICK_HEAD"]
    assert marker.is_symlink()


@pytest.mark.parametrize("hook", ["pre-commit", "pre-push"])
@pytest.mark.parametrize("marker", ["CHERRY_PICK_HEAD", "sequencer"])
def test_hook_refuses_before_downstream_checks(
    tmp_path: Path, hook: str, marker: str,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    scripts = Path(__file__).resolve().parents[1]
    (tmp_path / "scripts" / "hooks").mkdir(parents=True)
    shutil.copy2(scripts / "check_git_operation_state.py", tmp_path / "scripts")
    shutil.copy2(scripts / "hooks" / hook, tmp_path / "scripts" / "hooks")
    path = tmp_path / ".git" / marker
    if marker == "sequencer":
        path.mkdir()
    else:
        path.write_text("stale\n")
    before = subprocess.check_output(["git", "status", "--porcelain"], cwd=tmp_path)
    result = subprocess.run(
        ["bash", str(tmp_path / "scripts" / "hooks" / hook)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "Git operation guard: pending" in result.stderr
    assert marker in result.stderr
    assert "No such file" not in result.stderr
    assert path.exists()
    assert subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=tmp_path,
    ) == before
