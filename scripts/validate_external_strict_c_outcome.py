#!/usr/bin/env python3
"""Replay the sealed HumanEval outcome selection from all bound inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from external_strict_c_outcome import load_external_strict_c_outcome_selection


REPO_ROOT = Path(__file__).resolve().parent.parent


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rows, evidence = load_external_strict_c_outcome_selection(
        args.archive,
        args.training_corpus,
        repo_root=args.repo_root,
    )
    print(json.dumps({
        "case_count": len(rows),
        "event": "complete",
        "evidence": evidence,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
