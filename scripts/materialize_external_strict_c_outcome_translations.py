#!/usr/bin/env python3
"""Materialize explicit Strict-C translations for the sealed outcome source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from external_strict_c_benchmark import publish_json_exclusive
from external_strict_c_outcome import (
    load_sealed_selection_artifacts,
    tracked_treatment_artifacts,
)
from external_strict_c_outcome_packet import (
    build_translation_document,
    translation_summary,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "docs/reports/external_strict_c_outcome_20260818/strict-c-translations-v3.json"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    return parser


def _require_clean_head(repo_root: Path) -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo_root, text=True
    )
    if status:
        raise ValueError("outcome translation requires a clean committed worktree")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    if len(revision) != 40:
        raise ValueError("outcome translation could not resolve the Git parent")
    return revision


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve(strict=True)
    output = Path(args.output).absolute()
    try:
        output.relative_to(repo_root)
    except ValueError as exc:
        raise SystemExit("translation output must remain inside the repository") from exc
    parent_revision = _require_clean_head(repo_root)
    if tracked_treatment_artifacts(repo_root):
        raise SystemExit("treatment artifacts already exist before outcome translation")
    source, seal, _evidence = load_sealed_selection_artifacts(repo_root)
    document = build_translation_document(source, seal)
    published = publish_json_exclusive(output, document)
    print(json.dumps({
        "event": "complete",
        "output": str(published),
        "translation_parent_revision": parent_revision,
        **translation_summary(document),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
