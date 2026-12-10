#!/usr/bin/env python3
"""Classify whether a trusted CI event requires the family-oracle matrix."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence


REPO = Path(__file__).resolve().parents[1]
DOCUMENTATION_PREFIX = b"docs/"
ROOT_GUIDES = frozenset({b"AGENTS.md", b"CLAUDE.md", b"GEMINI.md"})
SINGLE_PATH_STATUSES = frozenset({b"A", b"D", b"M", b"T"})
COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")


class FamilyImpactError(ValueError):
    """Raised when family impact cannot be classified safely."""


@dataclass(frozen=True)
class NameStatusChange:
    """One parsed record from Git's NUL-delimited name-status output."""

    status: str
    paths: tuple[bytes, ...]


@dataclass(frozen=True)
class FamilyImpactClassification:
    """The exact family-matrix requirement and its stable reason code."""

    required: bool
    reason: str


def _status_shape(raw: bytes) -> tuple[str, int]:
    if raw in SINGLE_PATH_STATUSES:
        return raw.decode("ascii"), 1
    if len(raw) >= 2 and raw[:1] in {b"C", b"R"}:
        score_raw = raw[1:]
        if not score_raw.isdigit():
            raise FamilyImpactError(
                f"rename/copy status has invalid score: {raw!r}"
            )
        score = int(score_raw)
        if len(score_raw) > 3 or score > 100:
            raise FamilyImpactError(
                f"rename/copy status score is outside 0..100: {raw!r}"
            )
        return raw.decode("ascii"), 2
    raise FamilyImpactError(f"unsupported or unknown name-status token: {raw!r}")


def parse_name_status_z(payload: bytes) -> tuple[NameStatusChange, ...]:
    """Parse ``git diff --name-status -z`` bytes without decoding paths."""

    if not payload:
        raise FamilyImpactError("name-status output is empty")
    if not payload.endswith(b"\0"):
        raise FamilyImpactError("name-status output is not NUL terminated")

    fields = payload[:-1].split(b"\0")
    changes: list[NameStatusChange] = []
    index = 0
    while index < len(fields):
        raw_status = fields[index]
        index += 1
        status, path_count = _status_shape(raw_status)
        if len(fields) - index < path_count:
            raise FamilyImpactError(
                f"status {status!r} does not have {path_count} path field(s)"
            )
        paths = tuple(fields[index:index + path_count])
        index += path_count
        if any(not path for path in paths):
            raise FamilyImpactError(f"status {status!r} contains an empty path")
        changes.append(NameStatusChange(status=status, paths=paths))

    if not changes:
        raise FamilyImpactError("name-status output contains no changes")
    return tuple(changes)


def _is_documentation_path(path: bytes) -> bool:
    return path.startswith(DOCUMENTATION_PREFIX) or path in ROOT_GUIDES


def family_matrix_required(changes: Sequence[NameStatusChange]) -> bool:
    """Require the family matrix unless every changed path is documentation."""

    if not changes:
        raise FamilyImpactError("change sequence is empty")
    return any(
        not _is_documentation_path(path)
        for change in changes
        for path in change.paths
    )


def _validate_commit_id(value: str, label: str) -> None:
    if not COMMIT_RE.fullmatch(value):
        raise FamilyImpactError(
            f"{label} must be an exact lowercase 40- or 64-hex commit ID"
        )


def classify_range(
    repo: Path,
    base: str,
    head: str,
    *,
    require_full: bool = False,
) -> FamilyImpactClassification:
    """Classify one exact existing-branch commit range through Git."""

    _validate_commit_id(base, "base")
    _validate_commit_id(head, "head")
    try:
        completed = subprocess.run(
            [
                "git",
                "diff",
                "--name-status",
                "-z",
                "--find-renames",
                "--find-copies",
                "--no-ext-diff",
                "--no-textconv",
                f"{base}..{head}",
                "--",
            ],
            cwd=repo,
            check=False,
            capture_output=True,
        )
    except OSError as exc:
        raise FamilyImpactError(f"cannot execute git diff: {exc}") from exc
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        detail = f": {stderr}" if stderr else ""
        raise FamilyImpactError(
            f"git diff failed with exit {completed.returncode}{detail}"
        )

    if require_full:
        # A net-zero/reverted range is still a valid full CI run, not a skip.
        return FamilyImpactClassification(required=True, reason="coalesced-push-forces-full")
    changes = parse_name_status_z(completed.stdout)
    required = family_matrix_required(changes)
    return FamilyImpactClassification(
        required=required,
        reason=(
            "non-documentation-change" if required else "documentation-only"
        ),
    )


def classification_for_event(
    event: str,
    repo: Path,
    base: str | None = None,
    head: str | None = None,
) -> FamilyImpactClassification:
    """Require full trusted execution; retain range validation for push events."""

    if event in {"workflow_dispatch", "schedule"}:
        return FamilyImpactClassification(
            required=True,
            reason="event-forces-full",
        )
    if event != "push":
        raise FamilyImpactError(f"unsupported event: {event!r}")
    if base is None or head is None:
        raise FamilyImpactError("push classification requires base and head")
    return classify_range(repo, base, head, require_full=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--github-output", type=Path)
    return parser


def _emit(
    classification: FamilyImpactClassification,
    github_output: Path | None,
) -> None:
    required = "true" if classification.required else "false"
    output = f"required={required}\nreason={classification.reason}\n"
    if github_output is None:
        sys.stdout.write(output)
        return
    try:
        with github_output.open("a", encoding="utf-8") as handle:
            handle.write(output)
    except OSError as exc:
        raise FamilyImpactError(
            f"cannot append GitHub output {github_output}: {exc}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        classification = classification_for_event(
            args.event,
            args.repo,
            args.base,
            args.head,
        )
        _emit(classification, args.github_output)
    except FamilyImpactError as exc:
        print(f"trusted family impact classification failed: {exc}", file=sys.stderr)
        return 1
    print(
        "Trusted family impact: "
        f"required={'true' if classification.required else 'false'}, "
        f"reason={classification.reason}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
