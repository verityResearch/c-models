"""Refuse publication while cherry-pick/sequencer metadata is present.

This is an operation-state guard, not a detector of historical patch replay.
"""

from pathlib import Path
import subprocess
import sys


def check_operation_state(root: Path) -> list[str]:
    """Resolve worktree-aware Git paths; fail closed on Git lookup errors."""
    present = []
    for marker in ("CHERRY_PICK_HEAD", "sequencer"):
        result = subprocess.run(
            ["git", "rev-parse", "--git-path", marker],
            cwd=root, capture_output=True, text=True, check=False, timeout=10,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError("cannot resolve Git operation state")
        path = Path(result.stdout.strip())
        if not path.is_absolute():
            path = root / path
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        present.append(marker)
    return present


def main() -> int:
    """Check only; never automatically continue, abort, reset or quit."""
    try:
        markers = check_operation_state(Path.cwd())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Git operation guard: {exc}", file=sys.stderr)
        return 1
    if markers:
        print(
            "Git operation guard: pending " + ", ".join(markers)
            + "; inspect and preserve work before resolving. Cherry-pick is banned.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
