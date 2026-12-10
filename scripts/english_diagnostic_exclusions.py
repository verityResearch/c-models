"""Validate English diagnostic pilots and their stable source coordinates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SUPPORTED_DIAGNOSTIC_PILOT_SCHEMAS = frozenset({
    "english-judge-diagnostic-pilot-v1",
    "english-judge-diagnostic-pilot-v2",
    "english-thought-judge-diagnostic-pilot-v1",
    "english-thought-judge-diagnostic-pilot-v2",
})

SourceCoordinate = tuple[str, int, int]


@dataclass(frozen=True)
class DiagnosticExclusionSet:
    """Immutable diagnostic exclusions plus their portable content binding."""

    source_fingerprints: frozenset[str]
    source_coordinates: frozenset[SourceCoordinate]
    binding: Mapping[str, Any]
    binding_sha256: str
    input_paths: tuple[Path, ...]


def canonical_sha256(value: Any) -> str:
    """Return the repository's canonical JSON SHA-256."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_sha256(value: Any, label: str) -> str:
    """Return a lowercase SHA-256 string or fail closed."""
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def validate_diagnostic_pilot(
    value: Any,
    label: str,
) -> set[str]:
    """Validate one diagnostic-only pilot and return its source fingerprints."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if value.get("schema") not in SUPPORTED_DIAGNOSTIC_PILOT_SCHEMAS:
        raise ValueError(f"{label} schema is invalid")
    if value.get("non_authoritative") is not True:
        raise ValueError(f"{label} is not diagnostic-only")
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{label} cases are invalid")
    if value.get("cases_sha256") != canonical_sha256(cases):
        raise ValueError(f"{label} cases digest mismatch")
    fingerprints: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"{label} case {index} must be an object")
        fingerprints.add(require_sha256(
            case.get("source_fingerprint"),
            f"{label} case {index} source fingerprint",
        ))
    return fingerprints


def source_coordinate(value: Any) -> SourceCoordinate | None:
    """Return a stable family/global-index/complexity coordinate when present."""
    if not isinstance(value, Mapping):
        return None
    generation = value.get("generation")
    if not isinstance(generation, Mapping):
        return None
    family_name = generation.get("family_name")
    global_index = generation.get("global_index")
    complexity = generation.get("complexity")
    if (
        not isinstance(family_name, str)
        or not family_name.strip()
        or isinstance(global_index, bool)
        or not isinstance(global_index, int)
        or global_index < 0
        or isinstance(complexity, bool)
        or not isinstance(complexity, int)
        or complexity < 0
    ):
        return None
    return family_name, global_index, complexity


def promoted_source_coordinate(value: Any) -> SourceCoordinate | None:
    """Return the source coordinate embedded by natural-reference promotion."""
    if not isinstance(value, Mapping):
        return None
    promotion = value.get("reference_promotion")
    if not isinstance(promotion, Mapping):
        return None
    return source_coordinate({"generation": promotion})


def canonical_source_coordinates(
    coordinates: Sequence[SourceCoordinate] | set[SourceCoordinate],
) -> list[dict[str, Any]]:
    """Serialize unique source coordinates in canonical order."""
    return [
        {
            "family_name": family_name,
            "global_index": global_index,
            "complexity": complexity,
        }
        for family_name, global_index, complexity in sorted(set(coordinates))
    ]


def source_coordinates_sha256(
    coordinates: Sequence[SourceCoordinate] | set[SourceCoordinate],
) -> str:
    """Digest a canonical set of stable source coordinates."""
    return canonical_sha256(canonical_source_coordinates(coordinates))


def index_diagnostic_source_coordinates(
    source_corpora: Sequence[Sequence[Any]],
    required_fingerprints: set[str],
    fingerprint_fn: Callable[[dict[str, Any]], str],
    *,
    label: str = "diagnostic source corpus",
) -> dict[str, SourceCoordinate]:
    """Resolve every pilot fingerprint to one unambiguous source coordinate."""
    if not required_fingerprints:
        raise ValueError("diagnostic pilots contain no source fingerprints")
    indexed: dict[str, SourceCoordinate] = {}
    for corpus_index, rows in enumerate(source_corpora):
        for row_index, raw in enumerate(rows):
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"{label} {corpus_index} row {row_index} must be an object")
            sample = raw.get("sample", raw)
            if not isinstance(sample, Mapping):
                raise ValueError(
                    f"{label} {corpus_index} row {row_index}.sample must be an object")
            fingerprint = require_sha256(
                fingerprint_fn(dict(sample)),
                f"{label} {corpus_index} row {row_index} fingerprint",
            )
            if fingerprint not in required_fingerprints:
                continue
            coordinate = source_coordinate(sample)
            if coordinate is None:
                raise ValueError(
                    f"{label} {corpus_index} row {row_index} has no stable coordinate")
            previous = indexed.get(fingerprint)
            if previous is not None and previous != coordinate:
                raise ValueError(
                    f"diagnostic source fingerprint {fingerprint} maps to "
                    "conflicting coordinates")
            indexed[fingerprint] = coordinate
    missing = sorted(required_fingerprints - set(indexed))
    if missing:
        preview = ", ".join(missing[:3])
        raise ValueError(
            f"diagnostic source coordinate coverage is incomplete: "
            f"{len(missing)} missing ({preview})")
    return indexed


def load_diagnostic_exclusion_set(
    pilot_paths: Sequence[str | Path],
    source_corpus_paths: Sequence[str | Path],
    fingerprint_fn: Callable[[dict[str, Any]], str],
) -> DiagnosticExclusionSet:
    """Snapshot and bind a complete pilot fingerprint/coordinate exclusion set."""
    # GEM file-path-loads this module without adding scripts/ to sys.path.  Keep
    # the scripts-only immutable-file helpers behind the training-side entry
    # point so shared pilot/coordinate validation retains that import boundary.
    from holdout_v2_builder_common import (
        read_regular_json_binding,
        read_regular_records_binding,
    )

    if not pilot_paths or not source_corpus_paths:
        raise ValueError(
            "diagnostic exclusions require both pilots and source corpora"
        )

    normalized_pilots = tuple(Path(path).resolve() for path in pilot_paths)
    normalized_sources = tuple(
        Path(path).resolve() for path in source_corpus_paths
    )
    if len(set(normalized_pilots)) != len(normalized_pilots):
        raise ValueError("diagnostic pilot paths must be unique")
    if len(set(normalized_sources)) != len(normalized_sources):
        raise ValueError("diagnostic source corpus paths must be unique")

    source_fingerprints: set[str] = set()
    pilot_bindings: list[dict[str, Any]] = []
    for path in normalized_pilots:
        pilot, file_binding = read_regular_json_binding(path)
        source_fingerprints.update(
            validate_diagnostic_pilot(pilot, f"diagnostic pilot {path}")
        )
        pilot_bindings.append(dict(file_binding))
    pilot_digests = [binding["sha256"] for binding in pilot_bindings]
    if len(set(pilot_digests)) != len(pilot_digests):
        raise ValueError("diagnostic pilot digests must be unique")

    source_corpora: list[list[Any]] = []
    source_bindings: list[dict[str, Any]] = []
    for path in normalized_sources:
        rows, file_binding = read_regular_records_binding(path)
        source_corpora.append(rows)
        source_bindings.append(dict(file_binding))
    source_digests = [binding["sha256"] for binding in source_bindings]
    if len(set(source_digests)) != len(source_digests):
        raise ValueError("diagnostic source corpus digests must be unique")

    coordinates_by_fingerprint = index_diagnostic_source_coordinates(
        source_corpora,
        source_fingerprints,
        fingerprint_fn,
    )
    coordinates = frozenset(coordinates_by_fingerprint.values())
    binding = {
        "schema": "english-diagnostic-exclusion-set-v1",
        "pilots": sorted(pilot_bindings, key=lambda item: item["sha256"]),
        "source_corpora": sorted(
            source_bindings, key=lambda item: item["sha256"]
        ),
        "source_fingerprint_count": len(source_fingerprints),
        "source_fingerprints_sha256": canonical_sha256(
            sorted(source_fingerprints)
        ),
        "source_coordinate_count": len(coordinates),
        "source_coordinates_sha256": source_coordinates_sha256(coordinates),
    }
    return DiagnosticExclusionSet(
        source_fingerprints=frozenset(source_fingerprints),
        source_coordinates=coordinates,
        binding=binding,
        binding_sha256=canonical_sha256(binding),
        input_paths=normalized_pilots + normalized_sources,
    )
