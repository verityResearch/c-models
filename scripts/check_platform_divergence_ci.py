#!/usr/bin/env python3
"""Server-side platform-divergence backstop for GitHub Actions.

The pre-push hook remains the authoritative local gate, but CI must mirror the
artifact checks so a fresh clone or `--no-verify` push cannot bypass them.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


LEDGER = Path("docs/operations/PLATFORM_DIVERGENCE.md")
ZERO_SHA = re.compile(r"^0+$")
PLATFORM_TOKEN = re.compile(
    r"sys\.platform|platform\.(system|machine)|os\.name|[^A-Za-z]uname|"
    r"__APPLE__|__MACH__|__linux__|__clang__|__GNUC__|"
    r"ifdef[^A-Za-z]*(APPLE|DARWIN|LINUX)|[=!]= *[\"']?darwin|"
    r"_resolve_gcc|_verdict_toolchain|which\([\"']?(gcc|clang)",
    re.IGNORECASE,
)


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], text=True, stderr=subprocess.STDOUT)


def _is_platform_diff_line(line: str) -> bool:
    if not line.startswith(("+", "-")):
        return False
    if line.startswith(("+++", "---")):
        return False
    return bool(PLATFORM_TOKEN.search(line))


def _diff_text(range_spec: str, *paths: str) -> str:
    return _git("diff", range_spec, "--", *paths)


def _changed_names(range_spec: str) -> list[str]:
    out = _git("diff", "--name-only", range_spec)
    return [line for line in out.splitlines() if line]


def _platform_lines(range_spec: str) -> list[str]:
    pathspecs = [
        ".",
        ":(exclude).githooks/",
        ":(exclude)scripts/check-diff-summary.sh",
        ":(exclude).claude/workflows/",
        f":(exclude){LEDGER}",
        ":(exclude)CLAUDE.md",
        ":(exclude)docs/reports/",
        ":(exclude)*.md",
        ":(exclude)*.json",
    ]
    return [
        line for line in _diff_text(range_spec, *pathspecs).splitlines()
        if _is_platform_diff_line(line)
    ]


def _has_platform_reconciliation(range_spec: str) -> bool:
    text = _diff_text(range_spec, str(LEDGER))
    for line in text.splitlines():
        if line.startswith("+") and re.match(
                r"^\+#+[ \t]*platform[ -]divergence", line, re.I):
            return True
    return False


def _ledger_has_open_rows() -> bool:
    text = LEDGER.read_text(encoding="utf-8")
    return bool(re.search(r"\|[ \t]*OPEN[ \t]*\|", text))


def _range_from_env() -> str:
    base = os.environ.get("PLATFORM_DIVERGENCE_BASE", "").strip()
    head = os.environ.get("PLATFORM_DIVERGENCE_HEAD", "HEAD").strip()
    if not base or ZERO_SHA.fullmatch(base):
        base = "origin/main"
    return f"{base}..{head}"


def main() -> int:
    if _ledger_has_open_rows():
        print(
            "::error title=OPEN platform divergence::"
            f"{LEDGER} has OPEN ledger rows at this commit; resolve them "
            "before merging.",
            file=sys.stderr,
        )
        return 1

    range_spec = sys.argv[1] if len(sys.argv) > 1 else _range_from_env()
    try:
        changed = _changed_names(range_spec)
    except subprocess.CalledProcessError as exc:
        print(
            f"::error title=platform divergence range unresolved::"
            f"cannot inspect {range_spec}:\n{exc.output}",
            file=sys.stderr,
        )
        return 1

    platform_lines = _platform_lines(range_spec)
    if not platform_lines:
        return 0

    problems = []
    if not _has_platform_reconciliation(range_spec):
        problems.append(
            "Gate 1: no '## Platform divergence' section in an outgoing "
            "platform ledger")
    if str(LEDGER) not in changed:
        problems.append(f"Gate 2: {LEDGER} was not changed in this range")

    if problems:
        print(
            "::error title=platform divergence artifacts missing::"
            f"{range_spec} changes platform-conditional code without the "
            "required artifacts.",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        print("Offending lines:", file=sys.stderr)
        for line in platform_lines[:12]:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
