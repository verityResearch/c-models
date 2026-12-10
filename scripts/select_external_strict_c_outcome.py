#!/usr/bin/env python3
"""Select and seal the fresh HumanEval outcome source before treatment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from external_strict_c_benchmark import (
    read_json_file,
    read_training_corpus,
    snapshot_repo_file,
)
from external_strict_c_outcome import (
    build_selection_documents,
    publish_selection_artifacts,
    read_pinned_humaneval_archive,
    tracked_treatment_artifacts,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO_ROOT / "docs/reports/external_strict_c_outcome_20260818"
DEFAULT_EXTERNAL_V1 = (
    REPO_ROOT
    / "docs/reports/external_strict_c_benchmark_20260818/certificate.json"
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--external-v1", default=str(DEFAULT_EXTERNAL_V1))
    parser.add_argument(
        "--source-output", default=str(DEFAULT_ROOT / "humaneval-selected.json")
    )
    parser.add_argument(
        "--seal-output", default=str(DEFAULT_ROOT / "selection-seal.json")
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    return parser


def _clean_head(repo_root: Path) -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo_root, text=True
    )
    if status:
        raise ValueError("outcome selection requires a clean committed worktree")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    if len(revision) != 40:
        raise ValueError("outcome selection could not resolve the Git parent")
    return revision


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve(strict=True)
    source_output = Path(args.source_output).absolute()
    try:
        source_relative = source_output.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise SystemExit("source output must remain inside the repository") from exc
    parent_revision = _clean_head(repo_root)
    upstream_rows = read_pinned_humaneval_archive(args.archive)
    external_v1_path = Path(args.external_v1)
    external_v1_snapshot = snapshot_repo_file(external_v1_path, repo_root)
    external_v1 = read_json_file(external_v1_path)
    training = [read_training_corpus(path) for path in args.training_corpus]
    source, seal = build_selection_documents(
        upstream_rows,
        external_v1_certificate=external_v1,
        external_v1_snapshot=external_v1_snapshot,
        training_corpora=training,
        selection_parent_revision=parent_revision,
        source_relative_path=source_relative,
        tracked_treatment_artifacts=tracked_treatment_artifacts(repo_root),
    )
    source_path, seal_path = publish_selection_artifacts(
        source_output, args.seal_output, source, seal
    )
    print(json.dumps({
        "case_count": seal["case_count"],
        "eligible_count": seal["eligible_count"],
        "event": "complete",
        "selection_parent_revision": parent_revision,
        "seal_path": str(seal_path),
        "seal_sha256": hashlib.sha256(seal_path.read_bytes()).hexdigest(),
        "source_path": str(source_path),
        "source_sha256": seal["source"]["sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
