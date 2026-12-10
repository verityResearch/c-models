#!/usr/bin/env python3
"""Validate and emit the complete trusted-CI family-oracle partition."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / ".github" / "ci" / "trusted-scripts-family-shards.json"
DEFAULT_FAMILY_DIR = REPO / "scripts" / "tests"
FAMILY_PATTERN = "test_family_topic_*_gen_negatives.py"
FAMILY_NAME_RE = re.compile(r"test_family_topic_[0-9]+_gen_negatives\.py\Z")
EXPECTED_SHARDS = {
    "a": "maple-family",
    "b": "maple-family",
    "c": "maple-family",
    "d": "maple-family",
    "e": "maple-family",
    "f": "maple-family",
}
LEGACY_TWO_SHARDS = {"a", "b"}
HEX40_RE = re.compile(r"[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")


class FamilyShardError(ValueError):
    """Raised when the family shard manifest is incomplete or malformed."""


def _load_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FamilyShardError(f"cannot read family manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FamilyShardError("family manifest root must be an object")
    return payload


def _validate_file_name(raw: object, shard: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise FamilyShardError(f"shard {shard} contains a non-string file path")
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or path.parts != ("tests", path.name)
        or not FAMILY_NAME_RE.fullmatch(path.name)
    ):
        raise FamilyShardError(
            f"shard {shard} contains invalid family path {raw!r}"
        )
    return raw


def validate_family_shards(
    manifest_path: Path = DEFAULT_MANIFEST,
    tests_dir: Path = DEFAULT_FAMILY_DIR,
) -> dict[str, tuple[str, ...]]:
    """Return the validated shards or fail on any coverage drift."""

    payload = _load_object(manifest_path)
    expected_root = {
        "schema_version",
        "timing_source_commit",
        "timing_evidence_sha256",
        "shards",
    }
    if set(payload) != expected_root:
        raise FamilyShardError(
            "family manifest root keys must be exactly "
            f"{sorted(expected_root)}"
        )
    if payload["schema_version"] != 1:
        raise FamilyShardError("family manifest schema_version must be 1")
    if not isinstance(payload["timing_source_commit"], str) or not HEX40_RE.fullmatch(
        payload["timing_source_commit"]
    ):
        raise FamilyShardError("timing_source_commit must be a lowercase commit SHA")
    if not isinstance(payload["timing_evidence_sha256"], str) or not HEX64_RE.fullmatch(
        payload["timing_evidence_sha256"]
    ):
        raise FamilyShardError("timing_evidence_sha256 must be a lowercase SHA-256")

    raw_shards = payload["shards"]
    if not isinstance(raw_shards, dict):
        raise FamilyShardError("family manifest shards must be an object")
    if set(raw_shards) == LEGACY_TWO_SHARDS:
        raw_shards = _expand_legacy_two_shards(raw_shards)
    if set(raw_shards) != set(EXPECTED_SHARDS):
        raise FamilyShardError(
            "family manifest must contain exactly shards "
            + ", ".join(EXPECTED_SHARDS)
        )

    validated: dict[str, tuple[str, ...]] = {}
    assigned: list[str] = []
    for shard, expected_runner in EXPECTED_SHARDS.items():
        entry = raw_shards[shard]
        if not isinstance(entry, dict) or set(entry) != {
            "runner", "predicted_wall_seconds", "files",
        }:
            raise FamilyShardError(
                f"shard {shard} must contain runner, predicted_wall_seconds, and files"
            )
        if entry["runner"] != expected_runner:
            raise FamilyShardError(
                f"shard {shard} must be assigned to {expected_runner}"
            )
        predicted = entry["predicted_wall_seconds"]
        if (
            isinstance(predicted, bool)
            or not isinstance(predicted, (int, float))
            or not math.isfinite(predicted)
            or predicted <= 0
        ):
            raise FamilyShardError(
                f"shard {shard} predicted_wall_seconds must be finite and positive"
            )
        files = entry["files"]
        if not isinstance(files, list) or not files:
            raise FamilyShardError(f"shard {shard} must contain at least one file")
        normalized = tuple(_validate_file_name(raw, shard) for raw in files)
        validated[shard] = normalized
        assigned.extend(normalized)

    duplicates = sorted(
        path for path, count in Counter(assigned).items() if count > 1
    )
    if duplicates:
        raise FamilyShardError(
            "family files assigned more than once: " + ", ".join(duplicates)
        )
    if not tests_dir.is_dir():
        raise FamilyShardError(f"family tests directory is unavailable: {tests_dir}")
    discovered = {
        f"tests/{path.name}"
        for path in tests_dir.glob(FAMILY_PATTERN)
        if path.is_file()
    }
    assigned_set = set(assigned)
    unknown = sorted(assigned_set - discovered)
    if unknown:
        raise FamilyShardError("unknown family files: " + ", ".join(unknown))
    unassigned = sorted(discovered - assigned_set)
    if unassigned:
        raise FamilyShardError(
            "unassigned family files: " + ", ".join(unassigned)
        )
    return validated


def _expand_legacy_two_shards(raw_shards: dict[str, Any]) -> dict[str, Any]:
    """Split the retained two-half timing manifest across Maple's six runners."""

    files: list[str] = []
    predicted_total = 0.0
    for shard in ("a", "b"):
        entry = raw_shards[shard]
        if not isinstance(entry, dict) or set(entry) != {
            "runner", "predicted_wall_seconds", "files",
        }:
            raise FamilyShardError(
                f"legacy shard {shard} must contain runner, "
                "predicted_wall_seconds, and files"
            )
        if entry["runner"] != "maple-family":
            raise FamilyShardError(f"legacy shard {shard} must be assigned to maple-family")
        predicted = entry["predicted_wall_seconds"]
        if (
            isinstance(predicted, bool)
            or not isinstance(predicted, (int, float))
            or not math.isfinite(predicted)
            or predicted <= 0
        ):
            raise FamilyShardError(
                f"legacy shard {shard} predicted_wall_seconds must be finite and positive"
            )
        raw_files = entry["files"]
        if not isinstance(raw_files, list) or not raw_files:
            raise FamilyShardError(f"legacy shard {shard} must contain at least one file")
        files.extend(_validate_file_name(raw, shard) for raw in raw_files)
        predicted_total += float(predicted)

    expanded = {
        shard: {
            "runner": runner,
            "predicted_wall_seconds": round(predicted_total / len(EXPECTED_SHARDS), 2),
            "files": [],
        }
        for shard, runner in EXPECTED_SHARDS.items()
    }
    for index, file_path in enumerate(files):
        expanded[tuple(EXPECTED_SHARDS)[index % len(EXPECTED_SHARDS)]]["files"].append(
            file_path
        )
    return expanded


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tests-dir", type=Path, default=DEFAULT_FAMILY_DIR)
    parser.add_argument("--emit", choices=tuple(EXPECTED_SHARDS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        shards = validate_family_shards(args.manifest, args.tests_dir)
    except FamilyShardError as exc:
        print(f"trusted family shard validation failed: {exc}", file=sys.stderr)
        return 1
    if args.emit:
        print("\n".join(shards[args.emit]))
    else:
        counts = ", ".join(f"{name}={len(files)}" for name, files in shards.items())
        print(f"trusted family shard manifest ok ({counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
