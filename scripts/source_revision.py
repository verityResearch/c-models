"""Bind formal experiment artifacts to one clean tracked source revision."""

from __future__ import annotations

import re
import subprocess


_SOURCE_ROOTS = (
    "gem_pipeline/",
    "strict_c_pipeline/",
    "english_meaning_pipeline/",
    "scripts/",
)
_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")


def require_clean_source_revision(*, purpose: str) -> str:
    """Return HEAD when tracked files and untracked production source are clean.

    Untracked reports and tool-local workflow files do not change the committed
    runtime. Untracked files under a production root do, so they fail closed.
    """
    root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True).strip()
    tracked = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    if tracked.stdout:
        raise RuntimeError(f"{purpose} requires a clean tracked Git worktree")
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=root,
    ).decode("utf-8").split("\0")
    runtime_untracked = sorted(
        path for path in untracked
        if path and any(path.startswith(prefix) for prefix in _SOURCE_ROOTS)
    )
    if runtime_untracked:
        raise RuntimeError(
            f"{purpose} refuses untracked production source: "
            + ", ".join(runtime_untracked)
        )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if not _REVISION_RE.fullmatch(revision):
        raise RuntimeError(f"invalid Git source revision {revision!r}")
    return revision


def recheck_source_revision(
    expected_revision: str,
    *,
    purpose: str,
) -> None:
    """Fail if source cleanliness or HEAD changed during a formal run."""
    actual = require_clean_source_revision(purpose=purpose)
    if actual != expected_revision:
        raise RuntimeError(
            f"{purpose} source revision changed during the run: "
            f"expected {expected_revision}, got {actual}")
