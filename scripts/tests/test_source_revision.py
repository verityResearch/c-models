import subprocess

import pytest

import source_revision


def test_clean_source_revision_allows_untracked_nonproduction_files(monkeypatch):
    calls = []

    def fake_check_output(command, **kwargs):
        calls.append(command)
        if command[-1] == "--show-toplevel":
            return "/repo\n"
        if command[1:3] == ["ls-files", "--others"]:
            return b"docs/reports/note.md\0.claude/workflows/a.js\0"
        return "a" * 40 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "", ""),
    )
    assert source_revision.require_clean_source_revision(purpose="test") == "a" * 40
    assert calls


@pytest.mark.parametrize(
    "path",
    [
        "gem_pipeline/new.py",
        "strict_c_pipeline/new.json",
        "english_meaning_pipeline/new.py",
        "scripts/new.sh",
    ],
)
def test_clean_source_revision_rejects_untracked_production_files(
    monkeypatch, path,
):
    def fake_check_output(command, **kwargs):
        if command[-1] == "--show-toplevel":
            return "/repo\n"
        if command[1:3] == ["ls-files", "--others"]:
            return (path + "\0").encode()
        return "a" * 40 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "", ""),
    )
    with pytest.raises(RuntimeError, match="untracked production source"):
        source_revision.require_clean_source_revision(purpose="test")


def test_clean_source_revision_rejects_tracked_changes(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda command, **kwargs: "/repo\n",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, " M gem_pipeline/main.py\n", ""),
    )
    with pytest.raises(RuntimeError, match="clean tracked Git worktree"):
        source_revision.require_clean_source_revision(purpose="test")


def test_recheck_source_revision_rejects_head_change(monkeypatch):
    monkeypatch.setattr(
        source_revision,
        "require_clean_source_revision",
        lambda **_kwargs: "b" * 40,
    )
    with pytest.raises(RuntimeError, match="changed during the run"):
        source_revision.recheck_source_revision("a" * 40, purpose="test")
