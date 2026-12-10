#!/usr/bin/env python3
"""Select replay-bound D69 supplemental Strict-C transfer candidates.

This selector does not grant verifier authority. It deterministically regenerates
explicit registry coordinates, rejects every training-overlapping family,
quadruplet, or skeleton, and publishes rows that still require the dedicated
supplemental certificate and final fresh-process D69 replay.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
STRICT_C_ROOT = ROOT / "strict_c_pipeline"
GEM_ROOT = ROOT / "gem_pipeline"
for path in (str(ROOT), str(STRICT_C_ROOT), str(GEM_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import strict_c_family_authority as family_authority  # noqa: E402
from build_holdout_v2_strict_c import _quad_fingerprint  # noqa: E402
from generate_candidates import code_skeleton  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    publish_json_exclusive,
    read_regular_records,
)
from select_holdout_v2_strict_c import _mutation_applicable  # noqa: E402
import validity_breadth_matrix as matrix  # noqa: E402


MIN_ROWS = 32
MAX_ROWS = 500
MIN_FAMILIES = 4


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _coordinate(value: str) -> tuple[int, int]:
    parts = value.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "coordinate must be REGISTRY_INDEX:COMPLEXITY")
    try:
        registry_index, complexity = (int(part, 10) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "coordinate values must be decimal integers") from exc
    if registry_index < 0 or complexity not in range(4):
        raise argparse.ArgumentTypeError(
            "coordinate requires a nonnegative registry index and complexity 0..3")
    return registry_index, complexity


def _quad(row: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    value = row.get("quadruplet")
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} quadruplet is malformed")
    return value


def select_registry_rows(
    coordinates: Sequence[tuple[int, int]],
    training_corpora: Sequence[Sequence[Mapping[str, Any]]],
    *,
    cases_per_family: int = 8,
    sample_limit: int = 64,
    family_case_fn: Callable[
        [int, int, int], tuple[dict[str, Any], dict[str, Any]]
    ] = family_authority.supplemental_family_case,
    family_group_fn: Callable[[int], Mapping[str, Any]] =
        family_authority.family_group_descriptor,
    family_projection_fn: Callable[..., Any] =
        family_authority.validate_family_projection,
    mutation_applicable_fn: Callable[[Mapping[str, Any]], bool] =
        _mutation_applicable,
) -> list[dict[str, Any]]:
    """Regenerate and select one balanced set from explicit family coordinates."""
    cases_per_family = _positive_int(cases_per_family, "cases_per_family")
    sample_limit = _positive_int(sample_limit, "sample_limit")
    if not coordinates:
        raise ValueError("supplemental selection requires generator coordinates")
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("duplicate generator coordinate plan")
    if not training_corpora or any(not corpus for corpus in training_corpora):
        raise ValueError("supplemental selection requires nonempty training corpora")

    training_exact: set[str] = set()
    training_skeletons: set[str] = set()
    training_families: Counter[str] = Counter()
    for corpus_index, corpus in enumerate(training_corpora):
        for row_index, row in enumerate(corpus):
            label = f"training corpus {corpus_index}[{row_index}]"
            training_exact.add(_quad_fingerprint(row))
            training_skeletons.add(code_skeleton(str(
                row.get("quadruplet", row).get("code", ""))))
            training_families[matrix.canonical_family_key(
                matrix._extract_training_family(row, label))] += 1

    selected: list[dict[str, Any]] = []
    selected_family_keys: set[str] = set()
    selected_group_ids: set[str] = set()
    selected_group_counts: Counter[str] = Counter()
    seen_case_ids: set[str] = set()
    seen_exact: set[str] = set()
    for registry_index, complexity in coordinates:
        descriptor = dict(family_group_fn(registry_index))
        expected_descriptor_keys = {
            "schema", "group_id", "registry_namespace", "registry_index", "callable_module",
            "callable_name", "canonical_families",
        }
        if set(descriptor) != expected_descriptor_keys \
                or descriptor.get("schema") != family_authority.FAMILY_GROUP_SCHEMA \
                or descriptor.get("registry_index") != registry_index:
            raise ValueError("generator-family group descriptor is malformed")
        group_id = descriptor.get("group_id")
        if not isinstance(group_id, str) or len(group_id) != 64 \
                or any(char not in "0123456789abcdef" for char in group_id):
            raise ValueError("generator-family group identity is malformed")
        canonical_families = descriptor.get("canonical_families")
        if not isinstance(canonical_families, list) or not canonical_families \
                or any(not isinstance(item, str) or not item
                       for item in canonical_families):
            raise ValueError("generator-family topic catalog is malformed")
        if any(training_families.get(item, 0) for item in canonical_families):
            raise ValueError(
                "requested generator-family topic catalog is present in bound training")
        if group_id in selected_group_ids:
            raise ValueError(
                "supplemental selection requires distinct generator-family groups; "
                "complexity variants do not create group credit")
        group: list[dict[str, Any]] = []
        group_family_key: str | None = None
        group_family: str | None = None
        for sample_index in range(sample_limit):
            row, provenance = family_case_fn(
                registry_index, sample_index, complexity)
            label = (
                f"generator coordinate {registry_index}:{complexity}:"
                f"{sample_index}")
            quad = _quad(row, label)
            family = row.get("family")
            if not isinstance(family, str) or not family.strip():
                raise ValueError(f"{label} family is malformed")
            family_key = matrix.canonical_family_key(family)
            if family_key not in canonical_families:
                raise ValueError(
                    f"{label} family is outside the callable topic catalog")
            if provenance.get("registry_index") != registry_index \
                    or provenance.get("registry_namespace") != \
                    descriptor["registry_namespace"] \
                    or provenance.get("callable_module") != \
                    descriptor["callable_module"] \
                    or provenance.get("callable_name") != descriptor["callable_name"]:
                raise ValueError(f"{label} callable identity does not match group")
            if group_family_key is None:
                group_family_key = family_key
                group_family = family
            elif family_key != group_family_key:
                raise ValueError(
                    f"generator coordinate {registry_index}:{complexity} spans "
                    "multiple canonical families")
            if family_key in training_families:
                raise ValueError(
                    f"requested family {family!r} is present in bound training")
            family_projection_fn(
                case_id=row.get("case_id"),
                family=family,
                instruction=quad.get("instruction"),
                code=quad.get("code"),
                testbench=quad.get("testbench"),
                provenance=provenance,
                label=label,
            )
            exact = _quad_fingerprint(row)
            skeleton = code_skeleton(str(quad.get("code", "")))
            case_id = str(row.get("case_id"))
            if exact in training_exact or skeleton in training_skeletons:
                continue
            if exact in seen_exact or case_id in seen_case_ids:
                continue
            if not mutation_applicable_fn(quad):
                continue
            group.append(dict(row))
            seen_exact.add(exact)
            seen_case_ids.add(case_id)
            if len(group) == cases_per_family:
                break
        if group_family_key is None or group_family is None:
            raise ValueError(
                f"generator coordinate {registry_index}:{complexity} emitted no rows")
        if group_family_key in selected_family_keys:
            raise ValueError("coordinate plans resolve to a duplicate canonical family")
        if len(group) != cases_per_family:
            raise ValueError(
                f"family {group_family!r} supplies only {len(group)} of "
                f"{cases_per_family} eligible rows")
        selected_family_keys.add(group_family_key)
        selected_group_ids.add(group_id)
        selected_group_counts[group_id] += len(group)
        selected.extend(group)

    if len(selected_family_keys) < MIN_FAMILIES:
        raise ValueError("supplemental selection requires at least four families")
    if len(selected_group_ids) < MIN_FAMILIES:
        raise ValueError(
            "supplemental selection requires at least four distinct "
            "generator-family groups")
    if not MIN_ROWS <= len(selected) <= MAX_ROWS:
        raise ValueError(
            f"supplemental selection must contain {MIN_ROWS}..{MAX_ROWS} rows")
    counts = Counter(str(row["family"]) for row in selected)
    if max(counts.values()) > 2 * min(counts.values()):
        raise ValueError("supplemental family counts exceed the 2:1 balance bound")
    if max(selected_group_counts.values()) > 2 * min(selected_group_counts.values()):
        raise ValueError(
            "supplemental generator-family group counts exceed the 2:1 balance bound")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coordinate", action="append", type=_coordinate, required=True,
        help="Replay coordinate REGISTRY_INDEX:COMPLEXITY; repeat per family.")
    parser.add_argument("--training-corpus", action="append", type=Path, required=True)
    parser.add_argument("--cases-per-family", type=int, default=8)
    parser.add_argument("--sample-limit", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_before = family_authority.public_family_source_binding(
        family_authority.family_source_bindings())
    training = []
    training_digests = []
    for path in args.training_corpus:
        rows, digest = read_regular_records(path)
        training.append(rows)
        training_digests.append(digest)
    rows = select_registry_rows(
        args.coordinate,
        training,
        cases_per_family=args.cases_per_family,
        sample_limit=args.sample_limit,
    )
    source_after = family_authority.public_family_source_binding(
        family_authority.family_source_bindings())
    if source_after != source_before:
        raise ValueError("family source closure changed during supplemental selection")
    output = publish_json_exclusive(args.output, rows)
    print({
        "output": output,
        "rows": len(rows),
        "families": len({row["family"] for row in rows}),
        "training_corpora_sha256": training_digests,
        "family_source_binding": source_before,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
