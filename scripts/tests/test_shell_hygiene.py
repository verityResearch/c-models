import json
import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def test_repo_shell_helpers_enable_strict_mode():
    assert "set -euo pipefail" in (REPO / "scripts" / "pre-commit-savant.sh").read_text(
        encoding="utf-8")
    assert "set -eu\n" in (REPO / "scripts" / "setup-hooks.sh").read_text(
        encoding="utf-8")
    assert "set -euo pipefail" in (REPO / "scripts" / "worklog_watch.sh").read_text(
        encoding="utf-8")


def test_worklog_ack_clears_pending_only_after_atomic_fold():
    source = (REPO / "scripts" / "worklog_watch.sh").read_text(encoding="utf-8")

    assert 'tmp=$(mktemp "$DIR/.worklog_ack.XXXXXX")' in source
    assert '{ [ -f "$WORK" ] && cat "$WORK"; cat "$DIFF"; } > "$tmp"' in source
    assert 'mv "$tmp" "$WORK"\n      : > "$DIFF"' in source


def test_pre_push_hook_changes_remind_before_token_scan_continue():
    source = (REPO / ".githooks" / "pre-push").read_text(encoding="utf-8")

    hook_check = source.index(r"grep -q '^\.githooks/'")
    early_continue = source.index('[ -z "$plat" ] && continue')
    assert hook_check < early_continue


def test_diff_summary_hooks_retired_without_removing_protection():
    settings = json.loads((REPO / ".claude" / "settings.json").read_text(
        encoding="utf-8"))
    pre_tool_use = settings["hooks"]["PreToolUse"]
    assert len(pre_tool_use) == 1
    assert pre_tool_use[0]["matcher"] == "Edit|Write|MultiEdit|NotebookEdit"
    assert "protect_paths.py" in pre_tool_use[0]["hooks"][0]["command"]
    assert "Stop" not in settings["hooks"]
    assert not (REPO / "scripts/check-diff-summary.sh").exists()
    assert not (REPO / "scripts/hooks/check_diff_summary.py").exists()


def test_legacy_githooks_precommit_delegates_active_chain():
    source = (REPO / ".githooks" / "pre-commit").read_text(encoding="utf-8")

    assert "scripts/hooks/pre-commit" in source
    assert "FAILING CLOSED" in source
    assert "scripts/pre-commit-savant.sh" not in source


def test_legacy_githooks_precommit_fails_when_delegate_is_missing(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_root = tmp_path / "checkout"
    fake_bin.mkdir()
    fake_root.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        "if [ \"$1 $2\" = \"rev-parse --show-toplevel\" ]; then\n"
        "  printf '%s\\n' \"$FAKE_ROOT\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    env = os.environ.copy()
    env.update({"PATH": f"{fake_bin}:/usr/bin:/bin", "FAKE_ROOT": str(fake_root)})
    result = subprocess.run(
        ["/bin/sh", str(REPO / ".githooks" / "pre-commit")],
        cwd=fake_root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "missing or not executable" in result.stderr


def test_active_precommit_runs_cached_governance_guards():
    source = (REPO / "scripts" / "hooks" / "pre-commit").read_text(
        encoding="utf-8"
    )
    assert "scripts/check_staged_imports.py" in source
    assert "scripts/check_decisions_ledger.py --cached" in source
    assert "scripts/check_protected_paths.py --cached" in source


def test_setup_hooks_activates_scripts_hooks_chain():
    source = (REPO / "scripts" / "setup-hooks.sh").read_text(encoding="utf-8")
    platform_doc = (
        REPO / "docs" / "operations" / "PLATFORM_DIVERGENCE.md"
    ).read_text(encoding="utf-8")

    assert "git config core.hooksPath scripts/hooks" in source
    assert "`scripts/hooks/pre-push`" in platform_doc
    assert "core.hooksPath=scripts/hooks" in platform_doc


def _mainline_hook_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    git("init", "-b", "main")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.invalid")
    ledger = repo / "docs" / "operations" / "PLATFORM_DIVERGENCE.md"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        "| ID | Status |\n| --- | --- |\n| 1 | RESOLVED |\n",
        encoding="utf-8",
    )
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD").stdout.strip()
    git("update-ref", "refs/remotes/origin/main", base)

    (repo / "tracked.txt").write_text("base\nhead\n", encoding="utf-8")
    git("add", "tracked.txt")
    git("commit", "-m", "head")
    head = git("rev-parse", "HEAD").stdout.strip()
    return repo, base, head


def _run_mainline_hook(repo, updates):
    return subprocess.run(
        ["/bin/sh", str(REPO / ".githooks" / "pre-push"),
         "origin", "https://example.invalid/repo.git"],
        cwd=repo,
        input="".join(f"{' '.join(update)}\n" for update in updates),
        text=True,
        capture_output=True,
    )


def test_pre_push_allows_main_update_and_branch_deletion(tmp_path):
    repo, base, head = _mainline_hook_fixture(tmp_path)
    zero = "0" * 40

    result = _run_mainline_hook(repo, [
        ("refs/heads/main", head, "refs/heads/main", base),
        ("(delete)", zero, "refs/heads/retired", base),
    ])

    assert result.returncode == 0, result.stderr


def test_platform_gates_require_ledger_evidence_without_diff_summaries(tmp_path):
    repo, base, _ = _mainline_hook_fixture(tmp_path)
    ledger = repo / "docs/operations/PLATFORM_DIVERGENCE.md"
    (repo / "probe.py").write_text("import sys\nprint(sys.platform)\n")
    for suffix, expected in [
        ("\nChanged without reconciliation.\n", 1),
        ("\n## Platform divergence\n\nReviewed Linux/macOS behavior.\n", 0),
        ("\n## Platform divergence\n\n| 2 | OPEN |\n", 1),
    ]:
        ledger.write_text("| ID | Status |\n| --- | --- |\n| 1 | RESOLVED |\n" + suffix)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "fixture"],
                       check=True, capture_output=True)
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        hook = _run_mainline_hook(repo, [
            ("refs/heads/main", head, "refs/heads/main", base),
        ])
        ci = subprocess.run(
            [sys.executable, str(REPO / "scripts/check_platform_divergence_ci.py"),
             f"{base}..{head}"], cwd=repo, text=True, capture_output=True,
        )
        assert hook.returncode == expected, hook.stderr
        assert ci.returncode == expected, ci.stderr
        assert not (repo / "docs/reports/diff_summaries").exists()


def test_pre_push_rejects_new_and_updated_side_branches(tmp_path):
    repo, base, head = _mainline_hook_fixture(tmp_path)
    zero = "0" * 40

    for remote_sha in (zero, base):
        result = _run_mainline_hook(repo, [
            ("refs/heads/dev/progress", head,
             "refs/heads/dev/progress", remote_sha),
        ])
        assert result.returncode == 1
        assert "BLOCKED (mainline publication)" in result.stderr
        assert "refs/heads/main is the only publishable branch" in result.stderr


def test_pre_push_mixed_update_cannot_hide_side_branch(tmp_path):
    repo, base, head = _mainline_hook_fixture(tmp_path)

    result = _run_mainline_hook(repo, [
        ("refs/heads/main", head, "refs/heads/main", base),
        ("refs/heads/dev/progress", head,
         "refs/heads/dev/progress", base),
    ])

    assert result.returncode == 1
    assert result.stderr.count("BLOCKED (mainline publication)") == 1


def test_closed_maple_pr_branch_is_not_publishable(tmp_path):
    repo, base, head = _mainline_hook_fixture(tmp_path)
    ref = "refs/heads/review/maple-smoke-endpoints-86c4756f"
    for remote in ("0" * 40, base):
        result = _run_mainline_hook(repo, [(ref, head, ref, remote)])
        assert result.returncode == 1
        assert "BLOCKED (mainline publication)" in result.stderr
