#!/usr/bin/env python3
"""CLI entrypoint for exploration-grade strict-C sample generation."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from explore.mixer import DiversityMixer  # noqa: E402
from explore.sources import (  # noqa: E402
    CompositionSource,
    LegacyFamilySource,
    MaskedCompositionDiverseSource,
)
from explore.writer import ExplorationWriter  # noqa: E402


DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    "composition": 0.65,
    "masked_composition_diverse": 0.25,
    "legacy_all_families": 0.10,
}


class _SetupValidationWriter:
    def accept(self, row: Dict[str, Any]) -> None:
        raise AssertionError("setup validation must not write accepted rows")

    def reject(self, reason: str, event: Dict[str, Any]) -> None:
        raise AssertionError("setup validation must not write rejects")


def _git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _parse_weights(raw: Optional[str]) -> Dict[str, float]:
    if raw is None:
        return dict(DEFAULT_SOURCE_WEIGHTS)

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--source-weights must be a JSON object")
    return {str(key): float(value) for key, value in parsed.items()}


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _finite_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate exploration-grade strict-C candidate samples.",
    )
    parser.add_argument("--out", default="output_explore")
    parser.add_argument("--count", type=_positive_int, default=1000)
    parser.add_argument("--per-file", type=_positive_int, default=1000)
    parser.add_argument("--max-attempts", type=_positive_int, default=10000)
    parser.add_argument("--max-code-skeleton", type=_positive_int, default=1)
    parser.add_argument("--max-instruction-template", type=_positive_int, default=2)
    parser.add_argument("--min-score", type=_finite_float, default=0.15)
    parser.add_argument("--source-weights")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        source_weights = _parse_weights(args.source_weights)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    try:
        sources = {
            "composition": CompositionSource(),
            "masked_composition_diverse": MaskedCompositionDiverseSource(),
            "legacy_all_families": LegacyFamilySource(),
        }
        DiversityMixer(
            sources=sources,
            source_weights=source_weights,
            writer=_SetupValidationWriter(),
            max_code_skeleton=args.max_code_skeleton,
            max_instruction_template=args.max_instruction_template,
            min_score=args.min_score,
        )
        writer = ExplorationWriter(args.out, per_file=args.per_file)
        mixer = DiversityMixer(
            sources=sources,
            source_weights=source_weights,
            writer=writer,
            max_code_skeleton=args.max_code_skeleton,
            max_instruction_template=args.max_instruction_template,
            min_score=args.min_score,
        )
    except ValueError as exc:
        parser.error(str(exc))

    result = mixer.run(count=args.count, max_attempts=args.max_attempts)
    manifest_path = writer.write_manifest(
        {
            "git_head": _git_head(),
            "args": vars(args),
            "source_weights": source_weights,
            "result": result,
        },
    )
    output: Dict[str, Any] = {
        "accepted": result["accepted"],
        "attempts": result["attempts"],
        "rejected": result["rejected"],
        "manifest": str(manifest_path),
    }
    print(json.dumps(output, sort_keys=True))
    return 0 if result["accepted"] >= args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
