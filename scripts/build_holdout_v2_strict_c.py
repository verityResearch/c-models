#!/usr/bin/env python3
"""Build a fail-closed Strict-C holdout-v2 mutation certificate."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence
import unicodedata


REPO_ROOT = Path(__file__).resolve().parent.parent
STRICT_C_ROOT = REPO_ROOT / "strict_c_pipeline"
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(STRICT_C_ROOT) not in sys.path:
    sys.path.insert(0, str(STRICT_C_ROOT))
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))

from src_root_loader import activate_src_root  # noqa: E402

activate_src_root(str(STRICT_C_ROOT))

from src.verification.engine import VerificationEngine, admit_c_quad  # noqa: E402
from src.verification.mutation_kill_rate import (  # noqa: E402
    compute_mutation_kill_rate,
)
from generate_candidates import code_skeleton  # noqa: E402
try:
    from .holdout_v2_builder_common import (
        STRICT_C_MUTATION_CATALOG,
        canonical_sha256,
        publish_json_exclusive,
        read_regular_json,
        read_regular_records,
    )
except ImportError:  # Direct script execution from the repository root.
    from holdout_v2_builder_common import (  # type: ignore[no-redef]
        STRICT_C_MUTATION_CATALOG,
        canonical_sha256,
        publish_json_exclusive,
        read_regular_json,
        read_regular_records,
    )


SCHEMA_VERSION = 2
MIN_ROWS = 100
MAX_ROWS = 500
MIN_FAMILIES = 10
SUPPLEMENTAL_SCHEMA_VERSION = 3
SUPPLEMENTAL_KIND = "validity_breadth_supplemental"
SUPPLEMENTAL_MIN_ROWS = 32
SUPPLEMENTAL_MAX_ROWS = 500
SUPPLEMENTAL_MIN_FAMILIES = 4
MUTATION_CATALOG = STRICT_C_MUTATION_CATALOG


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _canonical_family(value: Any, label: str) -> str:
    family = _text(value, label)
    return " ".join(unicodedata.normalize("NFKC", family).split()).casefold()


def _validate_rows(
    rows: Sequence[Any],
    *,
    minimum_rows: int = MIN_ROWS,
    maximum_rows: int = MAX_ROWS,
    minimum_families: int = MIN_FAMILIES,
    contract_label: str = "holdout",
) -> list[Mapping[str, Any]]:
    if not minimum_rows <= len(rows) <= maximum_rows:
        raise ValueError(
            f"strict-C {contract_label} must contain "
            f"{minimum_rows}..{maximum_rows} rows")
    validated: list[Mapping[str, Any]] = []
    identities: set[str] = set()
    families: Counter[str] = Counter()
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError(f"strict-C row {index} must be an object")
        case_id = _text(raw.get("case_id"), f"strict-C row {index}.case_id")
        if case_id in identities:
            raise ValueError(f"duplicate strict-C case_id: {case_id}")
        identities.add(case_id)
        family = _text(raw.get("family"), f"strict-C case {case_id}.family")
        quad = raw.get("quadruplet")
        if not isinstance(quad, dict):
            raise ValueError(f"strict-C case {case_id}.quadruplet must be an object")
        for field in ("instruction", "code", "testbench"):
            _text(quad.get(field), f"strict-C case {case_id}.{field}")
        families[_canonical_family(family, f"strict-C case {case_id}.family")] += 1
        validated.append(raw)
    if len(families) < minimum_families:
        raise ValueError(
            f"strict-C {contract_label} requires at least "
            f"{minimum_families} families")
    if max(families.values()) > 2 * min(families.values()):
        raise ValueError("strict-C holdout family counts exceed the 2:1 balance bound")
    return validated


def _quad_fingerprint(row: Mapping[str, Any]) -> str:
    quad = row.get("quadruplet", row)
    if not isinstance(quad, Mapping):
        raise ValueError("strict-C training row has no quadruplet")
    payload = {}
    for field in ("instruction", "code", "testbench"):
        payload[field] = _text(quad.get(field), f"strict-C training row.{field}")
    return canonical_sha256(payload)


def _training_family(row: Mapping[str, Any], label: str) -> str:
    quad = row.get("quadruplet")
    candidates = []
    for container in (row, quad if isinstance(quad, Mapping) else {}):
        for field in ("family", "topic"):
            value = container.get(field)
            if isinstance(value, str) and value.strip():
                candidates.append(_canonical_family(value, f"{label}.{field}"))
    labels = set(candidates)
    if not labels:
        raise ValueError(f"{label} lacks family/topic metadata")
    if len(labels) != 1:
        raise ValueError(f"{label} has conflicting family/topic metadata")
    return next(iter(labels))


def _validate_supplemental_groups(
    rows: Sequence[Mapping[str, Any]],
    training_corpora: Sequence[tuple[Sequence[Any], str]],
    group_validator: Callable[..., Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Recompute training absence and balance for replay-bound callable groups."""
    training_families: Counter[str] = Counter()
    for corpus_index, (training_rows, _digest) in enumerate(training_corpora):
        for row_index, raw in enumerate(training_rows):
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"strict-C training corpus {corpus_index} has a malformed row")
            training_families[_training_family(
                raw, f"strict-C training corpus {corpus_index}[{row_index}]")] += 1
    group_counts: Counter[str] = Counter()
    descriptors: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        provenance = row.get("family_provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError(
                f"strict-C supplemental row {index} lacks generator-family provenance")
        descriptor = dict(group_validator(
            provenance,
            training_families,
            label=f"strict-C supplemental row {index}",
        ))
        expected_keys = {
            "schema", "group_id", "registry_namespace", "registry_index",
            "callable_module",
            "callable_name", "canonical_families",
        }
        if set(descriptor) != expected_keys:
            raise ValueError("strict-C supplemental generator-family descriptor is malformed")
        group_id = descriptor.get("group_id")
        if not isinstance(group_id, str) or len(group_id) != 64:
            raise ValueError("strict-C supplemental generator-family id is malformed")
        prior = descriptors.setdefault(group_id, descriptor)
        if prior != descriptor:
            raise ValueError("strict-C supplemental generator-family id aliases descriptors")
        group_counts[group_id] += 1
    if len(group_counts) < SUPPLEMENTAL_MIN_FAMILIES:
        raise ValueError(
            "strict-C supplemental requires at least 4 generator-family groups")
    if max(group_counts.values()) > 2 * min(group_counts.values()):
        raise ValueError(
            "strict-C supplemental generator-family counts exceed the 2:1 balance bound")
    return [descriptors[group_id] for group_id in sorted(descriptors)]


def _certify_entry(
    row: Mapping[str, Any],
    verifier: Any,
    training_fingerprints: set[str],
    training_skeletons: set[str],
    admission_fn: Callable[..., Mapping[str, Any]],
    mutation_fn: Callable[..., Mapping[str, Any]],
    verifier_factory: Callable[[], Any] | None,
) -> dict[str, Any]:
    case_verifier = verifier_factory() if verifier_factory is not None else verifier
    case_id = str(row["case_id"])
    quad = row["quadruplet"]
    exact_fingerprint = _quad_fingerprint(row)
    skeleton = code_skeleton(str(quad["code"]))
    structural_fingerprint = canonical_sha256(skeleton)
    if exact_fingerprint in training_fingerprints:
        raise ValueError(f"strict-C case {case_id} overlaps bound training data")
    if skeleton in training_skeletons:
        raise ValueError(
            f"strict-C case {case_id} structurally overlaps bound training data")
    admission = dict(admission_fn(case_verifier, quad, require_citation=False))
    if admission.get("admitted") is not True:
        failure = admission.get("verification")
        raise ValueError(
            f"strict-C case {case_id} failed current admission: {failure!r}")
    mutation_measurement = dict(mutation_fn(case_verifier, quad))
    outcomes = mutation_measurement.get("mutation_outcomes")
    if not isinstance(outcomes, dict) or tuple(outcomes) != MUTATION_CATALOG:
        raise ValueError(f"strict-C case {case_id} lacks the exact mutation catalog")
    mutations = []
    for mutation_id in MUTATION_CATALOG:
        outcome = outcomes.get(mutation_id)
        if not isinstance(outcome, dict):
            raise ValueError(
                f"strict-C case {case_id} mutation {mutation_id} is malformed")
        failure_kind = _text(
            outcome.get("failure_kind"),
            f"strict-C case {case_id} mutation {mutation_id}.failure_kind")
        if outcome.get("conclusive") is not True or outcome.get("killed") is not True:
            raise ValueError(
                f"strict-C case {case_id} mutation {mutation_id} was not conclusively killed")
        mutations.append({
            "id": mutation_id,
            "killed": True,
            "failure_kind": failure_kind,
        })
    oracle_evidence = {
        "case_id": case_id,
        "testbench_byte_length": len(str(quad["testbench"]).encode("utf-8")),
        "testbench_sha256": hashlib.sha256(
            str(quad["testbench"]).encode("utf-8")).hexdigest(),
        "model_visible_fields": ["instruction"],
    }
    entry = {
        "case_id": case_id,
        "family": row["family"],
        "training_disjoint": True,
        "training_disjoint_evidence": {
            "exact_quadruplet_sha256": exact_fingerprint,
            "code_skeleton_sha256": structural_fingerprint,
        },
        "reference_admission": {
            "admitted": True,
            "contract": "admit_c_quad_current",
            "evidence": admission,
            "evidence_sha256": canonical_sha256(admission),
        },
        "oracle": {
            "kind": "hidden_deterministic",
            "evidence": oracle_evidence,
            "sha256": canonical_sha256(oracle_evidence),
        },
        "mutation_evidence": mutation_measurement,
        "mutation_evidence_sha256": canonical_sha256(mutation_measurement),
        "mutations": mutations,
    }
    if "family_provenance" in row:
        from strict_c_family_authority import (  # Lazy: canonical rows need no registry.
            canonical_sha256 as family_sha256,
            validate_family_provenance,
        )

        family_provenance_sha256 = family_sha256(row["family_provenance"])
        entry["family_provenance_sha256"] = family_provenance_sha256
        validate_family_provenance(
            row,
            entry,
            label=f"strict-C case {case_id}",
        )
    return entry


def _build_certificate(
    rows: Sequence[Any],
    dataset_sha256: str,
    verifier: Any,
    *,
    training_corpora: Sequence[tuple[Sequence[Any], str]],
    admission_fn: Callable[..., Mapping[str, Any]],
    mutation_fn: Callable[..., Mapping[str, Any]],
    workers: int,
    progress_fn: Callable[[int, int], None] | None,
    verifier_factory: Callable[[], Any] | None,
    schema_version: int,
    certificate_kind: str | None,
    minimum_rows: int,
    maximum_rows: int,
    minimum_families: int,
    contract_label: str,
    supplemental_group_validator: Callable[..., Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Certify exact rows; any admission or mutation uncertainty aborts all output."""
    if not isinstance(dataset_sha256, str) or len(dataset_sha256) != 64:
        raise ValueError("dataset_sha256 must be a SHA-256 digest")
    if not training_corpora:
        raise ValueError("strict-C holdout must bind at least one training corpus")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    training_hashes = []
    training_fingerprints: set[str] = set()
    training_skeletons: set[str] = set()
    for index, (training_rows, digest) in enumerate(training_corpora):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"strict-C training corpus {index} digest is invalid")
        training_hashes.append(digest)
        for training_row in training_rows:
            if not isinstance(training_row, dict):
                raise ValueError(f"strict-C training corpus {index} has a malformed row")
            training_fingerprints.add(_quad_fingerprint(training_row))
            training_quad = training_row.get("quadruplet", training_row)
            training_skeletons.add(code_skeleton(str(training_quad["code"])))
    if len(set(training_hashes)) != len(training_hashes):
        raise ValueError("strict-C training corpus digests must be unique")
    validated_rows = _validate_rows(
        rows,
        minimum_rows=minimum_rows,
        maximum_rows=maximum_rows,
        minimum_families=minimum_families,
        contract_label=contract_label,
    )
    supplemental_groups = None
    if supplemental_group_validator is not None:
        supplemental_groups = _validate_supplemental_groups(
            validated_rows, training_corpora, supplemental_group_validator)
    entries: list[dict[str, Any] | None] = [None] * len(validated_rows)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _certify_entry, row, verifier, training_fingerprints,
                training_skeletons, admission_fn, mutation_fn,
                verifier_factory): index
            for index, row in enumerate(validated_rows)
        }
        completed = 0
        for future in as_completed(futures):
            entries[futures[future]] = future.result()
            completed += 1
            if progress_fn is not None:
                progress_fn(completed, len(validated_rows))
    if any(entry is None for entry in entries):
        raise RuntimeError("strict-C certification lost an entry")
    certificate = {
        "schema_version": schema_version,
        "dataset_sha256": dataset_sha256,
        "mutation_catalog": list(MUTATION_CATALOG),
        "training_corpora_sha256": training_hashes,
        "entries": [entry for entry in entries if entry is not None],
    }
    if certificate_kind is not None:
        certificate["kind"] = certificate_kind
    if supplemental_groups is not None:
        from strict_c_family_authority import FAMILY_GROUP_SCHEMA

        certificate["generator_family_group_profile"] = FAMILY_GROUP_SCHEMA
        certificate["generator_family_groups"] = supplemental_groups
    return certificate


def build_certificate(
    rows: Sequence[Any],
    dataset_sha256: str,
    verifier: Any,
    *,
    training_corpora: Sequence[tuple[Sequence[Any], str]],
    admission_fn: Callable[..., Mapping[str, Any]] = admit_c_quad,
    mutation_fn: Callable[..., Mapping[str, Any]] = compute_mutation_kill_rate,
    workers: int = 1,
    progress_fn: Callable[[int, int], None] | None = None,
    verifier_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Certify the canonical 100..500-row Strict-C holdout contract."""
    return _build_certificate(
        rows,
        dataset_sha256,
        verifier,
        training_corpora=training_corpora,
        admission_fn=admission_fn,
        mutation_fn=mutation_fn,
        workers=workers,
        progress_fn=progress_fn,
        verifier_factory=verifier_factory,
        schema_version=SCHEMA_VERSION,
        certificate_kind=None,
        minimum_rows=MIN_ROWS,
        maximum_rows=MAX_ROWS,
        minimum_families=MIN_FAMILIES,
        contract_label="holdout",
        supplemental_group_validator=None,
    )


def build_supplemental_certificate(
    rows: Sequence[Any],
    dataset_sha256: str,
    verifier: Any,
    *,
    training_corpora: Sequence[tuple[Sequence[Any], str]],
    admission_fn: Callable[..., Mapping[str, Any]] = admit_c_quad,
    mutation_fn: Callable[..., Mapping[str, Any]] = compute_mutation_kill_rate,
    workers: int = 1,
    progress_fn: Callable[[int, int], None] | None = None,
    verifier_factory: Callable[[], Any] | None = None,
    family_group_validator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Certify the D69 32..500-row supplemental transfer contract."""
    if family_group_validator is None:
        from strict_c_family_authority import validate_training_absent_family_group

        family_group_validator = validate_training_absent_family_group
    return _build_certificate(
        rows,
        dataset_sha256,
        verifier,
        training_corpora=training_corpora,
        admission_fn=admission_fn,
        mutation_fn=mutation_fn,
        workers=workers,
        progress_fn=progress_fn,
        verifier_factory=verifier_factory,
        schema_version=SUPPLEMENTAL_SCHEMA_VERSION,
        certificate_kind=SUPPLEMENTAL_KIND,
        minimum_rows=SUPPLEMENTAL_MIN_ROWS,
        maximum_rows=SUPPLEMENTAL_MAX_ROWS,
        minimum_families=SUPPLEMENTAL_MIN_FAMILIES,
        contract_label="supplemental",
        supplemental_group_validator=family_group_validator,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a sandbox-authoritative Strict-C holdout or D69 supplemental "
            "certificate."))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--supplemental", action="store_true",
        help="Use the dedicated 32-row/four-family D69 supplemental contract.")
    parser.add_argument(
        "--workers", type=int, default=1,
        help=("Independent case workers. Default 1 preserves verifier deadline "
              "headroom on the authoritative lane."))
    args = parser.parse_args()

    rows, dataset_sha256 = read_regular_json(args.dataset)
    if not isinstance(rows, list):
        raise SystemExit("strict-C holdout dataset must be a JSON array")
    verifier = VerificationEngine(container_mode=True)
    mode, _host_cc = verifier._verdict_toolchain()
    if mode != "container":
        raise SystemExit(
            "Strict-C holdout-v2 certification requires the approved Docker sandbox")
    training = [read_regular_records(path) for path in args.training_corpus]
    certificate_builder = (
        build_supplemental_certificate if args.supplemental else build_certificate)
    certificate = certificate_builder(
        rows, dataset_sha256, verifier, training_corpora=training,
        workers=args.workers,
        verifier_factory=lambda: VerificationEngine(container_mode=True),
        progress_fn=lambda completed, total: print(
            f"certified {completed}/{total}", flush=True))
    output = publish_json_exclusive(args.output, certificate)
    print(f"Strict-C holdout-v2 certificate saved to {output}")


if __name__ == "__main__":
    main()
