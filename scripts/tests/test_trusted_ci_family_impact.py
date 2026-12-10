import subprocess
from pathlib import Path

import pytest

from trusted_ci_family_impact import (
    FamilyImpactError,
    classification_for_event,
    classify_range,
    family_matrix_required,
    main,
    parse_name_status_z,
)


def _record(status: bytes, *paths: bytes) -> bytes:
    return b"\0".join((status, *paths)) + b"\0"


@pytest.mark.parametrize(
    "payload",
    [
        _record(b"A", b"docs/new.md"),
        _record(b"M", b"docs/operations/runner.md"),
        _record(b"D", b"docs/old.md"),
        _record(b"M", b"AGENTS.md"),
        _record(b"M", b"CLAUDE.md"),
        _record(b"M", b"GEMINI.md"),
        _record(b"R100", b"docs/old.md", b"docs/new.md"),
        _record(b"C075", b"docs/source.md", b"docs/copy.md"),
        _record(b"M", b"docs/raw-\xff.md"),
    ],
)
def test_documentation_only_records_skip_the_family_matrix(payload: bytes):
    assert family_matrix_required(parse_name_status_z(payload)) is False


@pytest.mark.parametrize(
    "payload",
    [
        _record(b"A", b"scripts/new.py"),
        _record(b"M", b".github/workflows/ci.yml"),
        _record(b"D", b"strict_c_pipeline/old.py"),
        _record(b"R100", b"docs/old.md", b"scripts/new.py"),
        _record(b"R100", b"scripts/old.py", b"docs/new.md"),
        _record(b"C100", b"docs/source.md", b"AGENTS.local.md"),
        _record(b"M", b"raw-\xff.md"),
    ],
)
def test_any_non_documentation_path_requires_the_family_matrix(payload: bytes):
    assert family_matrix_required(parse_name_status_z(payload)) is True


@pytest.mark.parametrize(
    "payload, message",
    [
        (b"", "empty"),
        (b"M\0docs/a.md", "NUL"),
        (_record(b"Q", b"docs/a.md"), "status"),
        (_record(b"X", b"docs/a.md"), "status"),
        (_record(b"R100", b"docs/a.md"), "path"),
        (_record(b"R101", b"docs/a.md", b"docs/b.md"), "score"),
        (_record(b"M", b""), "path"),
    ],
)
def test_malformed_or_unknown_name_status_fails_closed(
    payload: bytes,
    message: str,
):
    with pytest.raises(FamilyImpactError, match=message):
        parse_name_status_z(payload)


def test_empty_change_sequence_cannot_claim_a_documentation_skip():
    with pytest.raises(FamilyImpactError, match="empty"):
        family_matrix_required(())


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    _git(repo, "config", "user.name", "CI Test")
    _git(repo, "config", "user.email", "ci@example.invalid")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "--quiet", "-m", "seed")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_real_git_ranges_distinguish_docs_from_code(tmp_path: Path):
    repo, base = _init_repo(tmp_path)
    (repo / "docs").mkdir()
    (repo / "docs" / "note.md").write_text("note\n", encoding="utf-8")
    _git(repo, "add", "docs/note.md")
    _git(repo, "commit", "--quiet", "-m", "docs")
    docs_head = _git(repo, "rev-parse", "HEAD")

    docs = classify_range(repo, base, docs_head)
    assert docs.required is False
    assert docs.reason == "documentation-only"

    (repo / "scripts").mkdir()
    (repo / "scripts" / "tool.py").write_text("pass\n", encoding="utf-8")
    _git(repo, "add", "scripts/tool.py")
    _git(repo, "commit", "--quiet", "-m", "code")
    code_head = _git(repo, "rev-parse", "HEAD")

    code = classify_range(repo, docs_head, code_head)
    assert code.required is True
    assert code.reason == "non-documentation-change"


def test_empty_and_unresolvable_git_ranges_fail_closed(tmp_path: Path):
    repo, head = _init_repo(tmp_path)
    with pytest.raises(FamilyImpactError, match="empty"):
        classify_range(repo, head, head)
    with pytest.raises(FamilyImpactError, match="git diff failed"):
        classify_range(repo, "0" * 40, head)


@pytest.mark.parametrize("event", ["workflow_dispatch", "schedule"])
def test_non_push_trusted_events_force_the_complete_matrix(event: str):
    classification = classification_for_event(event, Path("."))
    assert classification.required is True
    assert classification.reason == "event-forces-full"


def test_push_requires_both_exact_range_endpoints():
    with pytest.raises(FamilyImpactError, match="base and head"):
        classification_for_event("push", Path("."))
    with pytest.raises(FamilyImpactError, match="unsupported event"):
        classification_for_event("pull_request", Path("."))


def test_cli_appends_exact_github_outputs_for_forced_event(tmp_path: Path):
    output = tmp_path / "github-output"
    assert main([
        "--event", "schedule",
        "--repo", str(tmp_path),
        "--github-output", str(output),
    ]) == 0
    assert output.read_text(encoding="utf-8") == (
        "required=true\nreason=event-forces-full\n"
    )

def test_docs_tip_after_superseded_code_push_still_requires_full_matrix(tmp_path):
    repo, base = _init_repo(tmp_path)
    (repo / "code.py").write_text("pass\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "superseded code")
    middle = _git(repo, "rev-parse", "HEAD")
    (repo / "docs").mkdir()
    (repo / "docs/note.md").write_text("docs tip\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "docs tip")
    head = _git(repo, "rev-parse", "HEAD")
    # Even immediate-before must never authorize a docs-only family skip.
    assert classification_for_event("push", repo, middle, head).required is True
    assert classification_for_event("push", repo, base, head).required is True


def test_unchanged_valid_push_range_still_requires_full_coverage(tmp_path):
    repo, head = _init_repo(tmp_path)
    result = classification_for_event("push", repo, head, head)
    assert result.required is True
    assert result.reason == "coalesced-push-forces-full"
