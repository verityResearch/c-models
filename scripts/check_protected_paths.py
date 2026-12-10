#!/usr/bin/env python3
"""Require an appended decision for every protected-governance path change."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys


LEDGER = "docs/project/DECISIONS.md"
PROTECTED_PREFIXES = ("archive/", "docs/project/monuments/")
PROTECTED_FILES = ("docs/project/DOXASTELE.json",)
ADDED_DECISION_RE = re.compile(r"^\+## D-\d{8}-\d{2} ", re.MULTILINE)


def _git(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(args, text=True, capture_output=True)
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{' '.join(args)} failed: {detail}")
    return result


def _revision_exists(revision: str) -> bool:
    return _git(
        ["git", "rev-parse", "--quiet", "--verify", f"{revision}^{{commit}}"],
        check=False,
    ).returncode == 0


def _is_protected(path: str) -> bool:
    return path in PROTECTED_FILES or path.startswith(PROTECTED_PREFIXES)


def _diff_inputs(args: argparse.Namespace) -> tuple[list[str], str]:
    if args.cached:
        names = _git([
            "git", "diff", "--cached", "--name-only", "--diff-filter=ACMRTD",
        ]).stdout.splitlines()
        ledger_diff = _git([
            "git", "diff", "--cached", "--unified=0", "--", LEDGER,
        ]).stdout
        return names, ledger_diff

    if args.base is None:
        raise RuntimeError("one of --cached or --base is required")
    if not _revision_exists(args.base) or not _revision_exists(args.head):
        raise RuntimeError(
            f"base/head unavailable: base={args.base!r}, head={args.head!r}")
    names = _git([
        "git", "diff", "--name-only", "--diff-filter=ACMRTD",
        args.base, args.head,
    ]).stdout.splitlines()
    ledger_diff = _git([
        "git", "diff", "--unified=0", args.base, args.head, "--", LEDGER,
    ]).stdout
    return names, ledger_diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cached", action="store_true")
    modes.add_argument("--base")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--require-base", action="store_true")
    args = parser.parse_args(argv)
    if args.require_base and args.base is None:
        print("ERROR --require-base requires --base")
        return 1
    try:
        changed, ledger_diff = _diff_inputs(args)
    except RuntimeError as exc:
        print(f"ERROR protected-path check failed closed: {exc}")
        return 1
    protected = sorted(path for path in changed if _is_protected(path))
    if not protected:
        print("protected-path governance ok (no protected changes)")
        return 0
    if not ADDED_DECISION_RE.search(ledger_diff):
        print("ERROR protected governance paths changed without an appended decision:")
        for path in protected:
            print(f"  {path}")
        print(f"Append a new ## D-YYYYMMDD-NN entry to {LEDGER} in the same change.")
        return 1
    print(
        f"protected-path governance ok ({len(protected)} protected paths, "
        "appended decision present)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
