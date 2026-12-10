#!/usr/bin/env python3
"""Build a replayable current-source English training-corpus lineage."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent

import english_generation_manifest as generation_manifest
from english_diagnostic_exclusions import (
    DiagnosticExclusionSet,
    canonical_sha256,
    load_diagnostic_exclusion_set,
    source_coordinate,
    source_coordinates_sha256,
)
from generate_english_candidates import (
    candidate_fingerprint,
    novelty_key,
    sample_skeleton,
    validate_candidate,
)
from holdout_v2_builder_common import (
    publish_json_exclusive,
    read_regular_json_binding,
    read_regular_records_binding,
)


LINEAGE_SCHEMA = "english-training-lineage-v1"
IMPLEMENTATION_SOURCES = (
    "scripts/admit_english_candidates.py",
    "scripts/english_diagnostic_exclusions.py",
    "scripts/english_generation_manifest.py",
    "scripts/english_training_lineage.py",
    "scripts/generate_english_candidates.py",
    "scripts/holdout_v2_builder_common.py",
    "scripts/verified_dataset_io.py",
)


def _sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _sample_payload(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    sample = value.get("sample", value)
    if not isinstance(sample, Mapping):
        raise ValueError(f"{label}.sample must be an object")
    return dict(sample)


def _implementation_bindings() -> list[dict[str, Any]]:
    bindings = []
    for relative in IMPLEMENTATION_SOURCES:
        path = REPO_ROOT / relative
        payload = path.read_bytes()
        bindings.append({
            "path": relative,
            "byte_length": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })
    return bindings


def _require_oracle_verification(
    sample: Mapping[str, Any],
    *,
    diagnostic_exclusions_sha256: str,
    label: str,
) -> Mapping[str, Any]:
    if sample.get("verified") is not True:
        raise ValueError(f"{label} is not verified")
    verification = sample.get("verification")
    if not isinstance(verification, Mapping):
        raise ValueError(f"{label} verification is missing")
    if verification.get("success") is not True:
        raise ValueError(f"{label} verification did not succeed")
    if verification.get("method") != "logic_oracle":
        raise ValueError(f"{label} was not admitted by logic_oracle")
    for section in ("layers", "checks"):
        evidence = verification.get(section)
        if not isinstance(evidence, Mapping):
            raise ValueError(f"{label} verification {section} is missing")
        for field in ("oracle", "sample_binding"):
            if section == "checks" and field == "oracle":
                field = "logic_oracle"
            if evidence.get(field) is not True:
                raise ValueError(
                    f"{label} verification {section}.{field} is not true"
                )
    checks = verification["checks"]
    if checks.get("thought_gate") is not True:
        raise ValueError(f"{label} thought gate is not true")
    source = verification.get("source")
    if not isinstance(source, Mapping):
        raise ValueError(f"{label} verification source is missing")
    if source.get("diagnostic_exclusions_sha256") != \
            diagnostic_exclusions_sha256:
        raise ValueError(f"{label} diagnostic exclusion binding is stale")
    return source


def _source_snapshot(
    path_text: str,
    expected_sha256: str,
    expected_size: int,
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    path = Path(path_text).resolve()
    rows, shard_binding = read_regular_records_binding(path)
    if shard_binding != {
        "sha256": expected_sha256,
        "byte_length": expected_size,
    }:
        raise ValueError(f"training source shard drifted: {path}")
    manifest_path = path.parent / generation_manifest.RUN_MANIFEST_FILENAME
    manifest_value, manifest_file_binding = read_regular_json_binding(
        manifest_path
    )
    manifest = generation_manifest.validate_generation_manifest(manifest_value)
    return rows, manifest, {
        "file_name": path.name,
        "sha256": expected_sha256,
        "byte_length": expected_size,
        "generation_manifest_sha256": manifest["manifest_sha256"],
        "generation_manifest_file": dict(manifest_file_binding),
    }


def build_training_lineage(
    rows: Sequence[Any],
    dataset_binding: Mapping[str, Any],
    exclusions: DiagnosticExclusionSet,
) -> dict[str, Any]:
    """Validate every admitted row and return its deterministic lineage manifest."""
    if not rows:
        raise ValueError("English training lineage requires at least one row")
    dataset_sha256 = _sha256(
        dataset_binding.get("sha256"), "training dataset SHA-256"
    )
    dataset_bytes = _positive_int(
        dataset_binding.get("byte_length"), "training dataset byte length"
    )
    if exclusions.binding_sha256 != canonical_sha256(exclusions.binding):
        raise ValueError("diagnostic exclusion binding digest mismatch")

    fingerprints: set[str] = set()
    semantic_keys: set[str] = set()
    coordinates = set()
    family_counts: Counter[str] = Counter()
    complexity_counts: Counter[int] = Counter()
    structure_counts: Counter[str] = Counter()
    source_lines: dict[tuple[str, str, int, str], set[int]] = {}
    source_cache: dict[
        tuple[str, str, int, str],
        tuple[list[Any], dict[str, Any], dict[str, Any]],
    ] = {}

    for index, raw in enumerate(rows):
        label = f"training row {index}"
        sample = _sample_payload(raw, label)
        source = _require_oracle_verification(
            sample,
            diagnostic_exclusions_sha256=exclusions.binding_sha256,
            label=label,
        )
        path_text = source.get("path")
        if not isinstance(path_text, str) or not path_text:
            raise ValueError(f"{label} source path is invalid")
        source_manifest = _sha256(
            source.get("generation_manifest_sha256"),
            f"{label} generation manifest SHA-256",
        )
        shard_sha256 = _sha256(
            source.get("shard_sha256"), f"{label} shard SHA-256"
        )
        shard_size = _positive_int(
            source.get("shard_size"), f"{label} shard size"
        )
        line = _positive_int(source.get("line"), f"{label} source line")
        source_key = (
            str(Path(path_text).resolve()),
            shard_sha256,
            shard_size,
            source_manifest,
        )
        if source_key not in source_cache:
            source_cache[source_key] = _source_snapshot(
                path_text, shard_sha256, shard_size
            )
        source_rows, manifest, _source_binding = source_cache[source_key]
        if manifest["manifest_sha256"] != source_manifest:
            raise ValueError(f"{label} generation manifest binding drifted")
        if line > len(source_rows):
            raise ValueError(f"{label} source line is out of range")
        candidate = _sample_payload(
            source_rows[line - 1], f"{label} source candidate"
        )
        expected_sample = {
            key: value
            for key, value in candidate.items()
            if key not in ("candidate", "verified")
        }
        actual_sample = {
            key: value
            for key, value in sample.items()
            if key not in ("verification", "verified")
        }
        if actual_sample != expected_sample:
            raise ValueError(f"{label} differs from its bound source candidate")
        lines = source_lines.setdefault(source_key, set())
        if line in lines:
            raise ValueError(f"{label} reuses a source line")
        lines.add(line)

        fingerprint = candidate_fingerprint(sample)
        if sample.get("fingerprint") != fingerprint:
            raise ValueError(f"{label} fingerprint is stale")
        if fingerprint in exclusions.source_fingerprints:
            raise ValueError(f"{label} overlaps a diagnostic fingerprint")
        if fingerprint in fingerprints:
            raise ValueError(f"{label} duplicates a training fingerprint")
        fingerprints.add(fingerprint)

        coordinate = source_coordinate(sample)
        if coordinate is None:
            raise ValueError(f"{label} has no stable source coordinate")
        if coordinate in exclusions.source_coordinates:
            raise ValueError(f"{label} overlaps a diagnostic source coordinate")
        if coordinate in coordinates:
            raise ValueError(f"{label} duplicates a source coordinate")
        coordinates.add(coordinate)

        try:
            semantic = novelty_key(sample, dedup_mode="semantic")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} is not semantically classifiable") from exc
        if semantic in semantic_keys:
            raise ValueError(f"{label} duplicates a semantic key")
        semantic_keys.add(semantic)
        structure = sample_skeleton(sample)
        structure_counts[structure] += 1
        valid, errors = validate_candidate(sample)
        if not valid:
            raise ValueError(
                f"{label} fails current oracle replay: {'; '.join(errors)}"
            )
        family_counts[coordinate[0]] += 1
        complexity_counts[coordinate[2]] += 1

    source_bindings = []
    for source_key in sorted(source_cache):
        _source_rows, _manifest, source_binding = source_cache[source_key]
        lines = source_lines[source_key]
        source_bindings.append({
            **source_binding,
            "selected_rows": len(lines),
            "selected_line_numbers_sha256": canonical_sha256(sorted(lines)),
        })

    body = {
        "schema": LINEAGE_SCHEMA,
        "dataset": {
            "sha256": dataset_sha256,
            "byte_length": dataset_bytes,
            "rows": len(rows),
        },
        "diagnostic_exclusions": dict(exclusions.binding),
        "diagnostic_exclusions_sha256": exclusions.binding_sha256,
        "source_shards": source_bindings,
        "sample_fingerprint_count": len(fingerprints),
        "sample_fingerprints_sha256": canonical_sha256(sorted(fingerprints)),
        "semantic_key_count": len(semantic_keys),
        "semantic_keys_sha256": canonical_sha256(sorted(semantic_keys)),
        "source_coordinate_count": len(coordinates),
        "source_coordinates_sha256": source_coordinates_sha256(coordinates),
        "family_counts": dict(sorted(family_counts.items())),
        "complexity_counts": {
            str(key): value for key, value in sorted(complexity_counts.items())
        },
        "structural_key_count": len(structure_counts),
        "structural_keys_sha256": canonical_sha256(sorted(structure_counts)),
        "structural_distribution_sha256": canonical_sha256(sorted(
            [key, count] for key, count in structure_counts.items()
        )),
        "structural_inverse_simpson_numerator": len(rows) ** 2,
        "structural_inverse_simpson_denominator": sum(
            count * count for count in structure_counts.values()
        ),
        "all_rows_oracle_verified": True,
        "all_rows_semantically_classifiable": True,
        "all_rows_diagnostic_disjoint": True,
        "implementation_sources": _implementation_bindings(),
    }
    return {**body, "manifest_sha256": canonical_sha256(body)}


def validate_training_lineage(
    value: Any,
    rows: Sequence[Any],
    dataset_binding: Mapping[str, Any],
    exclusions: DiagnosticExclusionSet,
) -> dict[str, Any]:
    """Rebuild and require exact equality with a supplied lineage manifest."""
    if not isinstance(value, Mapping):
        raise ValueError("English training lineage manifest must be an object")
    expected = build_training_lineage(rows, dataset_binding, exclusions)
    if dict(value) != expected:
        raise ValueError("English training lineage manifest does not replay")
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a protected-disjoint English training lineage."
    )
    parser.add_argument("--training-corpus", required=True)
    parser.add_argument("--exclude-pilot", action="append", required=True)
    parser.add_argument(
        "--diagnostic-source-corpus", action="append", required=True
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows, dataset_binding = read_regular_records_binding(args.training_corpus)
    exclusions = load_diagnostic_exclusion_set(
        args.exclude_pilot,
        args.diagnostic_source_corpus,
        candidate_fingerprint,
    )
    manifest = build_training_lineage(rows, dataset_binding, exclusions)
    output = publish_json_exclusive(args.output, manifest)
    print(
        f"English training lineage saved to {output} "
        f"({len(rows)} rows, {manifest['manifest_sha256']})"
    )


if __name__ == "__main__":
    main()
