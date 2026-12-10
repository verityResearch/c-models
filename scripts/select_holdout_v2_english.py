#!/usr/bin/env python3
"""Select a deterministic semantic-disjoint English holdout-v2 dataset."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from build_holdout_v2_english import (  # noqa: E402
    _keys,
    candidate_fingerprint,
    generator_authority,
    novelty_key,
)
from holdout_v2_builder_common import (  # noqa: E402
    canonical_sha256,
    publish_json_exclusive,
    read_regular_json,
    read_regular_records,
)
from english_diagnostic_exclusions import (  # noqa: E402
    SourceCoordinate,
    index_diagnostic_source_coordinates,
    promoted_source_coordinate,
    source_coordinate,
    source_coordinates_sha256,
    validate_diagnostic_pilot,
)
import generate_english_candidates as candidate_generator  # noqa: E402


REFERENCE_PROMOTION_SCHEMA = "english-holdout-natural-reference-v1"
REFERENCE_PROMOTION_POLICY = {
    "schema": REFERENCE_PROMOTION_SCHEMA,
    "source_contract": "exact_registered_family_replay",
    "requires_exact_rendered_triplet_match": True,
    "promotes": "family_raw_response",
    "removes_stale_fields": ["_check", "fingerprint", "verification", "verified"],
}
REFERENCE_PROMOTION_POLICY_SHA256 = canonical_sha256(REFERENCE_PROMOTION_POLICY)


def promote_oracle_reference(raw_value: Mapping[str, Any]) -> dict[str, Any]:
    """Replay one oracle family and promote its natural user-facing response."""
    row = dict(raw_value)
    generation = row.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError("reference promotion requires generation metadata")
    family_name = generation.get("family_name")
    family_index = generation.get("family_index")
    global_index = generation.get("global_index")
    complexity = generation.get("complexity")
    if not isinstance(family_name, str) or not family_name:
        raise ValueError("reference promotion family_name is invalid")
    for label, value in (("family_index", family_index),
                         ("global_index", global_index),
                         ("complexity", complexity)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"reference promotion {label} is invalid")
    families = candidate_generator._load_families()
    if family_index >= len(families) or families[family_index].__name__ != family_name:
        raise ValueError("reference promotion family registry identity drifted")
    family = families[family_index]
    family_raw = (
        family(global_index, complexity)
        if candidate_generator._family_accepts_complexity(family)
        else family(global_index))
    rendered = candidate_generator._FAMILY_CONTRACT.render_oracle_family_triplet(
        family_raw,
        family_name=family_name,
        global_index=global_index,
        complexity=complexity,
    )
    for field in ("instruction", "thought", "response"):
        if row.get(field) != rendered[field]:
            raise ValueError(f"reference promotion source {field} drifted")
    natural_response = family_raw.get("response")
    if not isinstance(natural_response, str) or not natural_response.strip():
        raise ValueError("reference promotion natural response is missing")
    if natural_response == rendered["response"]:
        raise ValueError("reference promotion did not produce a natural response")
    source_fingerprint = candidate_fingerprint(row)
    source_triplet_sha256 = canonical_sha256([
        row["instruction"], row["thought"], row["response"]])
    source_check_sha256 = canonical_sha256(row["_check"])
    for stale in REFERENCE_PROMOTION_POLICY["removes_stale_fields"]:
        row.pop(stale, None)
    promoted_generation = dict(generation)
    promoted_generation["structure_variant"] = (
        "natural-reference-" + source_check_sha256[:24])
    row["generation"] = promoted_generation
    row["response"] = natural_response
    row["reference_promotion"] = {
        "schema": REFERENCE_PROMOTION_SCHEMA,
        "policy_sha256": REFERENCE_PROMOTION_POLICY_SHA256,
        "source_candidate_fingerprint": source_fingerprint,
        "source_triplet_sha256": source_triplet_sha256,
        "source_check_sha256": source_check_sha256,
        "natural_response_sha256": hashlib.sha256(
            natural_response.encode("utf-8")).hexdigest(),
        "family_name": family_name,
        "family_index": family_index,
        "global_index": global_index,
        "complexity": complexity,
    }
    row["fingerprint"] = candidate_fingerprint(row)
    return row


def select_rows(
    candidates: Sequence[Mapping[str, Any]],
    training_corpora: Sequence[Sequence[Any]],
    generator_descriptor: Mapping[str, Any],
    *,
    count: int = 50,
    excluded_source_fingerprints: set[str] | None = None,
    excluded_source_coordinates: set[SourceCoordinate] | None = None,
) -> list[dict[str, Any]]:
    if not 50 <= count <= 500:
        raise ValueError("English holdout count must be in 50..500")
    generator, descriptor = generator_authority(dict(generator_descriptor))
    training_fingerprints: set[str] = set()
    training_semantics: set[str] = set()
    for index, rows in enumerate(training_corpora):
        fingerprints, semantics = _keys(rows, f"training corpus {index}")
        training_fingerprints.update(fingerprints)
        training_semantics.update(semantics)
    selected = []
    seen_fingerprints: set[str] = set()
    seen_semantics: set[str] = set()
    excluded = excluded_source_fingerprints or set()
    excluded_coordinates = excluded_source_coordinates or set()
    if excluded_coordinates:
        expected_coordinate_digest = source_coordinates_sha256(
            excluded_coordinates)
        if descriptor.get(
                "excluded_diagnostic_source_coordinates_sha256") != \
                expected_coordinate_digest:
            raise ValueError(
                "generator descriptor does not bind excluded source coordinates")
    for raw in candidates:
        row = dict(raw)
        promotion = row.get("reference_promotion")
        if isinstance(promotion, Mapping):
            source_fingerprint = promotion.get("source_candidate_fingerprint")
            if source_fingerprint in excluded:
                continue
        if (
            source_coordinate(row) in excluded_coordinates
            or promoted_source_coordinate(row) in excluded_coordinates
        ):
            continue
        fingerprint = candidate_fingerprint(row)
        semantic = novelty_key(row, dedup_mode="semantic")
        if (fingerprint in training_fingerprints
                or semantic in training_semantics
                or fingerprint in seen_fingerprints
                or semantic in seen_semantics):
            continue
        if not all(isinstance(row.get(field), str) and row[field].strip()
                   for field in ("instruction", "thought", "response")):
            continue
        row["case_id"] = "e-" + fingerprint[:24]
        row["generator_authority"] = generator
        row["generator_descriptor"] = dict(descriptor)
        selected.append(row)
        seen_fingerprints.add(fingerprint)
        seen_semantics.add(semantic)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} English cases are fully disjoint")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a semantic-disjoint English holdout-v2 dataset.")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument(
        "--exclude-pilot", action="append", required=True,
        help="Diagnostic pilot JSON whose source fingerprints must be excluded")
    parser.add_argument(
        "--diagnostic-source-corpus", action="append", required=True,
        help=("Candidate JSON/JSONL used to resolve every excluded pilot "
              "fingerprint to a stable generator coordinate"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()

    candidates, _candidate_digest = read_regular_records(args.candidates)
    promoted_candidates = [
        promote_oracle_reference(row)
        for row in candidates
        if isinstance(row, Mapping) and isinstance(row.get("_check"), Mapping)
    ]
    training = [read_regular_records(path)[0] for path in args.training_corpus]
    excluded_source_fingerprints: set[str] = set()
    excluded_pilot_sha256: list[str] = []
    for path in args.exclude_pilot:
        pilot, pilot_sha256 = read_regular_json(path)
        excluded_pilot_sha256.append(pilot_sha256)
        try:
            excluded_source_fingerprints.update(validate_diagnostic_pilot(
                pilot, f"excluded pilot {path}"))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if len(set(excluded_pilot_sha256)) != len(excluded_pilot_sha256):
        raise SystemExit("excluded pilot digests must be unique")
    diagnostic_source_corpora = []
    diagnostic_source_sha256 = []
    for path in args.diagnostic_source_corpus:
        rows, digest = read_regular_records(path)
        diagnostic_source_corpora.append(rows)
        diagnostic_source_sha256.append(digest)
    if len(set(diagnostic_source_sha256)) != len(diagnostic_source_sha256):
        raise SystemExit("diagnostic source corpus digests must be unique")
    try:
        coordinates_by_fingerprint = index_diagnostic_source_coordinates(
            diagnostic_source_corpora,
            excluded_source_fingerprints,
            candidate_fingerprint,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    excluded_source_coordinates = set(coordinates_by_fingerprint.values())
    _manifest, manifest_digest = read_regular_json(args.source_manifest)
    descriptor = {
        "schema_version": 1,
        "kind": "english_holdout_deterministic_generator",
        "model_name": "repository-family-generator",
        "source_manifest_sha256": manifest_digest,
        "reference_promotion_policy_sha256": REFERENCE_PROMOTION_POLICY_SHA256,
        "candidate_source_sha256": _candidate_digest,
        "excluded_diagnostic_pilots_sha256": excluded_pilot_sha256,
        "excluded_diagnostic_source_corpora_sha256": diagnostic_source_sha256,
        "excluded_diagnostic_source_coordinates_sha256": \
            source_coordinates_sha256(excluded_source_coordinates),
    }
    selected = select_rows(
        promoted_candidates, training, descriptor, count=args.count,
        excluded_source_fingerprints=excluded_source_fingerprints,
        excluded_source_coordinates=excluded_source_coordinates)
    output = publish_json_exclusive(args.output, selected)
    print(f"English holdout-v2 dataset saved to {output} ({len(selected)} rows)")


if __name__ == "__main__":
    main()
