#!/usr/bin/env python3
"""Deterministically select a balanced, training-disjoint Strict-C holdout."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
STRICT_C_ROOT = REPO_ROOT / "strict_c_pipeline"
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(STRICT_C_ROOT) not in sys.path:
    sys.path.insert(0, str(STRICT_C_ROOT))
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))

from src_root_loader import activate_src_root  # noqa: E402

activate_src_root(str(STRICT_C_ROOT))

from src.verification.mutation_kill_rate import _extract_entry_fn  # noqa: E402
from generate_candidates import code_skeleton  # noqa: E402
from mutation_library import (  # noqa: E402
    FamilyContext,
    OffByOneMutator,
    WrongArithmeticOpMutator,
)
try:
    from .build_holdout_v2_strict_c import _quad_fingerprint
    from .holdout_v2_builder_common import (
        publish_json_exclusive,
        read_regular_records,
    )
except ImportError:  # Direct script execution.
    from build_holdout_v2_strict_c import _quad_fingerprint  # type: ignore[no-redef]
    from holdout_v2_builder_common import (  # type: ignore[no-redef]
        publish_json_exclusive,
        read_regular_records,
    )


def _quad(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("quadruplet", row)
    if not isinstance(value, Mapping):
        raise ValueError("candidate quadruplet must be an object")
    return value


def _mutation_applicable(quad: Mapping[str, Any]) -> bool:
    code = quad.get("code")
    testbench = quad.get("testbench")
    if not isinstance(code, str) or not isinstance(testbench, str):
        return False
    context = FamilyContext(
        entry_fn=_extract_entry_fn(testbench), original_code=code)
    return all(mutator.mutate_code(context, code) != code for mutator in (
        OffByOneMutator(), WrongArithmeticOpMutator()))


def select_rows(
    candidates: Sequence[Mapping[str, Any]],
    training_rows: Sequence[Mapping[str, Any]],
    *,
    family_count: int = 10,
    cases_per_family: int = 10,
) -> list[dict[str, Any]]:
    if family_count < 1 or cases_per_family < 1:
        raise ValueError("family_count and cases_per_family must be positive")
    training_exact = {_quad_fingerprint(row) for row in training_rows}
    training_skeletons = {
        code_skeleton(str(_quad(row).get("code", ""))) for row in training_rows}
    eligible: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_exact: set[str] = set()
    for raw in candidates:
        row = dict(raw)
        quad = _quad(row)
        family = row.get("topic") or quad.get("topic")
        if not isinstance(family, str) or not family.strip():
            continue
        if len(eligible[family]) >= cases_per_family:
            continue
        try:
            fingerprint = _quad_fingerprint(row)
        except ValueError:
            continue
        if fingerprint in seen_exact or fingerprint in training_exact:
            continue
        if code_skeleton(str(quad.get("code", ""))) in training_skeletons:
            continue
        if not _mutation_applicable(quad):
            continue
        seen_exact.add(fingerprint)
        case_id = "c-" + hashlib.sha256(
            fingerprint.encode("ascii")).hexdigest()[:24]
        eligible[family].append({
            "case_id": case_id,
            "family": family,
            "quadruplet": {
                field: quad[field]
                for field in ("instruction", "reasoning", "code", "testbench")
                if field in quad
            },
        })
    selected_families = sorted(
        family for family, rows in eligible.items()
        if len(rows) >= cases_per_family)[:family_count]
    if len(selected_families) != family_count:
        raise ValueError(
            f"only {len(selected_families)} families have {cases_per_family} eligible cases")
    return [row for family in selected_families
            for row in eligible[family][:cases_per_family]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a deterministic Strict-C holdout-v2 dataset.")
    parser.add_argument("--candidate-root", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--families", type=int, default=10)
    parser.add_argument("--cases-per-family", type=int, default=10)
    args = parser.parse_args()

    candidate_paths = sorted(glob.glob(os.path.join(
        os.path.abspath(args.candidate_root), "*", "candidates_*.jsonl")))
    if not candidate_paths:
        raise SystemExit("candidate root contains no candidates_*.jsonl files")
    candidates = []
    for path in candidate_paths:
        rows, _digest = read_regular_records(path)
        candidates.extend(rows)
    training = []
    for path in args.training_corpus:
        rows, _digest = read_regular_records(path)
        training.extend(rows)
    selected = select_rows(
        candidates, training, family_count=args.families,
        cases_per_family=args.cases_per_family)
    output = publish_json_exclusive(args.output, selected)
    print(f"Strict-C holdout-v2 dataset saved to {output} ({len(selected)} rows)")


if __name__ == "__main__":
    main()
