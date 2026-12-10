#!/usr/bin/env python3
"""Join validated Strict-C and English artifacts into holdout-v2 authority."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parent.parent
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))

from holdout_v2 import load_holdout_v2  # noqa: E402
from english_diagnostic_exclusions import (  # noqa: E402
    index_diagnostic_source_coordinates,
    promoted_source_coordinate,
    source_coordinate,
    source_coordinates_sha256,
    validate_diagnostic_pilot,
)
from generate_english_candidates import candidate_fingerprint  # noqa: E402
try:
    from .holdout_v2_builder_common import (
        publish_json_exclusive,
        read_regular_json_binding,
        read_regular_records_binding,
    )
except ImportError:  # Direct script execution.
    from holdout_v2_builder_common import (  # type: ignore[no-redef]
        publish_json_exclusive,
        read_regular_json_binding,
        read_regular_records_binding,
    )


def _relative(root: Path, path: str | os.PathLike[str]) -> str:
    absolute = Path(os.path.abspath(path))
    try:
        relative = absolute.relative_to(root)
    except ValueError as exc:
        raise ValueError("holdout-v2 artifacts must be inside the repository") from exc
    if absolute.resolve(strict=False) != absolute:
        raise ValueError("holdout-v2 artifact paths must not traverse symlinks")
    return relative.as_posix()


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def build_manifest(
    repo_root: str | os.PathLike[str],
    *,
    strict_c_dataset: str | os.PathLike[str],
    strict_c_certificate: str | os.PathLike[str],
    english_dataset: str | os.PathLike[str],
    english_certificate: str | os.PathLike[str],
    strict_c_training_corpora: list[str | os.PathLike[str]],
    english_training_corpora: list[str | os.PathLike[str]],
    english_diagnostic_exclusions: list[str | os.PathLike[str]],
    english_diagnostic_source_corpora: list[
        str | os.PathLike[str]
    ] | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    c_rows, c_dataset_binding = read_regular_json_binding(strict_c_dataset)
    c_cert_raw, c_cert_binding = read_regular_json_binding(strict_c_certificate)
    e_rows, e_dataset_binding = read_regular_json_binding(english_dataset)
    e_cert_raw, e_cert_binding = read_regular_json_binding(english_certificate)
    c_training_bindings = []
    for path in strict_c_training_corpora:
        rows, binding = read_regular_records_binding(path)
        if not rows:
            raise ValueError("strict-C training corpora must be nonempty")
        binding["path"] = _relative(root, path)
        c_training_bindings.append(binding)
    e_training_bindings = []
    for path in english_training_corpora:
        rows, binding = read_regular_records_binding(path)
        if not rows:
            raise ValueError("English training corpora must be nonempty")
        binding["path"] = _relative(root, path)
        e_training_bindings.append(binding)
    e_diagnostic_bindings = []
    diagnostic_source_fingerprints: set[str] = set()
    for path in english_diagnostic_exclusions:
        pilot, binding = read_regular_json_binding(path)
        pilot_object = _object(pilot, "English diagnostic exclusion")
        diagnostic_source_fingerprints.update(validate_diagnostic_pilot(
            pilot_object, "English diagnostic exclusion"))
        binding["path"] = _relative(root, path)
        e_diagnostic_bindings.append(binding)
    e_diagnostic_source_bindings = []
    e_diagnostic_source_rows = []
    for path in english_diagnostic_source_corpora or []:
        rows, binding = read_regular_records_binding(path)
        if not rows:
            raise ValueError("English diagnostic source corpora must be nonempty")
        binding["path"] = _relative(root, path)
        e_diagnostic_source_rows.append(rows)
        e_diagnostic_source_bindings.append(binding)
    if not c_training_bindings or not e_training_bindings:
        raise ValueError("both holdout-v2 lanes require training corpora")
    if not e_diagnostic_bindings:
        raise ValueError("English holdout-v2 requires diagnostic exclusions")
    if not isinstance(c_rows, list) or not isinstance(e_rows, list):
        raise ValueError("holdout-v2 datasets must be JSON arrays")
    c_cert = _object(c_cert_raw, "strict-C certificate")
    e_cert = _object(e_cert_raw, "English certificate")
    if c_cert.get("dataset_sha256") != c_dataset_binding["sha256"]:
        raise ValueError("strict-C certificate does not bind its dataset")
    if e_cert.get("dataset_sha256") != e_dataset_binding["sha256"]:
        raise ValueError("English certificate does not bind its dataset")
    if c_cert.get("training_corpora_sha256") != [
            binding["sha256"] for binding in c_training_bindings]:
        raise ValueError("strict-C certificate does not bind its training corpora")
    if e_cert.get("training_corpora_sha256") != [
            binding["sha256"] for binding in e_training_bindings]:
        raise ValueError("English certificate does not bind its training corpora")
    if e_cert.get("diagnostic_exclusions_sha256") != [
            binding["sha256"] for binding in e_diagnostic_bindings]:
        raise ValueError("English certificate does not bind diagnostic exclusions")
    diagnostic_source_hashes = [
        binding["sha256"] for binding in e_diagnostic_source_bindings]
    if len(set(diagnostic_source_hashes)) != len(diagnostic_source_hashes):
        raise ValueError("English diagnostic source corpus digests must be unique")
    diagnostic_source_coordinates: set[tuple[str, int, int]] = set()
    if e_diagnostic_source_rows:
        coordinates_by_fingerprint = index_diagnostic_source_coordinates(
            e_diagnostic_source_rows,
            diagnostic_source_fingerprints,
            candidate_fingerprint,
        )
        diagnostic_source_coordinates = set(
            coordinates_by_fingerprint.values())
    coordinate_digest = (
        source_coordinates_sha256(diagnostic_source_coordinates)
        if diagnostic_source_coordinates else None)
    for index, row_value in enumerate(e_rows):
        row = _object(row_value, f"English dataset row {index}")
        descriptor_value = row.get("generator_descriptor")
        if not isinstance(descriptor_value, Mapping):
            if e_diagnostic_source_bindings:
                raise ValueError(
                    f"English dataset row {index} does not bind diagnostic sources")
            continue
        bound_sources = descriptor_value.get(
            "excluded_diagnostic_source_corpora_sha256")
        bound_coordinates = descriptor_value.get(
            "excluded_diagnostic_source_coordinates_sha256")
        binds_coordinates = bound_sources is not None or bound_coordinates is not None
        if binds_coordinates:
            if not e_diagnostic_source_bindings:
                raise ValueError(
                    f"English dataset row {index} diagnostic sources are missing")
            if bound_sources != diagnostic_source_hashes:
                raise ValueError(
                    f"English dataset row {index} diagnostic sources are unbound")
            if bound_coordinates != coordinate_digest:
                raise ValueError(
                    f"English dataset row {index} diagnostic coordinates are unbound")
            if (
                source_coordinate(row) in diagnostic_source_coordinates
                or promoted_source_coordinate(row) in diagnostic_source_coordinates
            ):
                raise ValueError(
                    f"English dataset row {index} overlaps a diagnostic source coordinate")
        elif e_diagnostic_source_bindings:
            raise ValueError(
                f"English dataset row {index} does not bind diagnostic sources")
    catalog = c_cert.get("mutation_catalog")
    if not isinstance(catalog, list):
        raise ValueError("strict-C certificate mutation catalog is missing")
    judge = e_cert.get("evaluation_judge_authority")
    if not isinstance(judge, str) or not judge:
        raise ValueError("English certificate judge authority is missing")
    c_dataset_binding.update({
        "path": _relative(root, strict_c_dataset),
        "row_count": len(c_rows),
    })
    c_cert_binding["path"] = _relative(root, strict_c_certificate)
    e_dataset_binding.update({
        "path": _relative(root, english_dataset),
        "row_count": len(e_rows),
    })
    e_cert_binding["path"] = _relative(root, english_certificate)
    english_lane = {
        "dataset": e_dataset_binding,
        "certificate": e_cert_binding,
        "evaluation_judge_authority": judge,
        "training_corpora": e_training_bindings,
        "diagnostic_exclusions": e_diagnostic_bindings,
    }
    if e_diagnostic_source_bindings:
        english_lane["diagnostic_source_corpora"] = e_diagnostic_source_bindings
    return {
        "schema_version": 2,
        "kind": "capability_holdout_v2",
        "strict_c": {
            "dataset": c_dataset_binding,
            "certificate": c_cert_binding,
            "admission_contract": "admit_c_quad_current",
            "mutation_catalog": catalog,
            "training_corpora": c_training_bindings,
        },
        "english": english_lane,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a holdout-v2 manifest.")
    parser.add_argument("--strict-c-dataset", required=True)
    parser.add_argument("--strict-c-certificate", required=True)
    parser.add_argument("--english-dataset", required=True)
    parser.add_argument("--english-certificate", required=True)
    parser.add_argument("--strict-c-training-corpus", action="append", required=True)
    parser.add_argument("--english-training-corpus", action="append", required=True)
    parser.add_argument("--english-diagnostic-exclusion", action="append", required=True)
    parser.add_argument(
        "--english-diagnostic-source-corpus", action="append", default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        REPO_ROOT,
        strict_c_dataset=args.strict_c_dataset,
        strict_c_certificate=args.strict_c_certificate,
        english_dataset=args.english_dataset,
        english_certificate=args.english_certificate,
        strict_c_training_corpora=args.strict_c_training_corpus,
        english_training_corpora=args.english_training_corpus,
        english_diagnostic_exclusions=args.english_diagnostic_exclusion,
        english_diagnostic_source_corpora=args.english_diagnostic_source_corpus,
    )
    output = publish_json_exclusive(args.output, manifest)
    try:
        with load_holdout_v2(output, repo_root=REPO_ROOT):
            pass
    except BaseException:
        os.unlink(output)
        raise
    print(f"Validated holdout-v2 manifest saved to {output}")


if __name__ == "__main__":
    main()
