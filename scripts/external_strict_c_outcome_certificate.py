"""Certificate contract for the source-bound Strict-C outcome packet."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import hashlib
import os
from pathlib import Path
import re
from typing import Any

from external_strict_c_benchmark import canonical_sha256
from external_strict_c_outcome import (
    EXPECTED_UPSTREAM,
    PACKET_ID,
    SEALED_EXTERNAL_V1_SNAPSHOT,
    SEALED_SELECTION_ARTIFACT_REVISION,
    SEALED_TRAINING_CORPORA,
)
from external_strict_c_outcome_packet import (
    EXPECTED_FAMILIES,
    SCHEMA_VERSION,
    SEALED_TRANSLATIONS_ARTIFACT_REVISION,
    SEALED_TRANSLATIONS_RELATIVE_PATH,
    SEALED_TRANSLATIONS_SHA256,
    materialize_cases,
    scan_external_v1_disjointness,
    scan_training_disjointness,
)
import python_source_closure


CERTIFICATE_KIND = "external_strict_c_outcome_certificate"
SOURCE_CLOSURE_PROFILE = "python-import-closure-v1"
SOURCE_ENTRY_PATHS = (
    "scripts/build_external_strict_c_outcome_certificate.py",
    "scripts/external_strict_c_outcome_certificate.py",
    "scripts/external_strict_c_outcome_packet.py",
    "scripts/external_strict_c_outcome_translations.py",
    "scripts/external_strict_c_outcome.py",
    "scripts/external_strict_c_benchmark.py",
    "scripts/python_source_closure.py",
    "strict_c_pipeline/src/verification/engine.py",
)
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def outcome_source_closure(
    repo_root: str | os.PathLike[str],
) -> dict[str, Any]:
    """Bind the complete local Python import closure used for certification."""
    root = Path(repo_root).resolve(strict=True)
    paths = python_source_closure.resolve_python_source_closure(
        root, SOURCE_ENTRY_PATHS
    )
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    return {
        "profile": SOURCE_CLOSURE_PROFILE,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
    }


def _validate_snapshot(
    value: Any,
    *,
    expected: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or value != expected:
        raise ValueError(f"{label} snapshot differs from the pin")
    return dict(value)


def _validate_source_closure(value: Any) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or set(value) != {"profile", "files", "aggregate_sha256"}
        or value.get("profile") != SOURCE_CLOSURE_PROFILE
    ):
        raise ValueError("outcome certificate source closure is invalid")
    files = value.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("outcome certificate source closure is empty")
    for path, digest in files.items():
        if (
            not isinstance(path, str)
            or not path
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or not isinstance(digest, str)
            or _SHA256_RE.fullmatch(digest) is None
        ):
            raise ValueError("outcome certificate source closure entry is invalid")
    if value.get("aggregate_sha256") != canonical_sha256(files):
        raise ValueError("outcome certificate source closure aggregate is invalid")
    return dict(value)


def _validate_verifier_descriptor(value: Any) -> dict[str, Any]:
    expected_keys = {
        "container_mode",
        "unsafe_host_verifier",
        "admission_contract",
        "negative_control_contract",
        "image_id",
        "gcc_version",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError("outcome verifier descriptor schema is invalid")
    image = value.get("image_id")
    gcc = value.get("gcc_version")
    if (
        value.get("container_mode") is not True
        or value.get("unsafe_host_verifier") is not False
        or value.get("admission_contract") != "admit_c_quad_current"
        or value.get("negative_control_contract")
        != "compiling_known_bad_semantic_rejection"
        or not isinstance(image, str)
        or not image.startswith("sha256:")
        or _SHA256_RE.fullmatch(image[7:]) is None
        or not isinstance(gcc, str)
        or "gcc" not in gcc.casefold()
        or "13." not in gcc
    ):
        raise ValueError("outcome verifier descriptor is not the GCC-13 Docker lane")
    return dict(value)


def _validate_admission(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("admitted") is not True:
        raise ValueError(f"{label} was not admitted")
    verification = value.get("verification")
    adequacy = value.get("adequacy")
    discrimination = value.get("discrimination")
    reasoning = value.get("reasoning")
    if not isinstance(verification, Mapping) or verification.get("success") is not True:
        raise ValueError(f"{label} lacks successful compiler evidence")
    if not isinstance(adequacy, Mapping) or adequacy.get("passed") is not True:
        raise ValueError(f"{label} lacks adequacy evidence")
    if (
        not isinstance(discrimination, Mapping)
        or discrimination.get("conclusive") is not True
        or discrimination.get("discriminates") is not True
    ):
        raise ValueError(f"{label} lacks conclusive discrimination")
    if not isinstance(reasoning, Mapping) or reasoning.get("passed") is not True:
        raise ValueError(f"{label} lacks reasoning evidence")
    canonical_sha256(value)
    return dict(value)


def _validate_negative(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} negative evidence is invalid")
    layers = value.get("layers")
    if (
        value.get("success") is not False
        or value.get("failure_kind") != "testbench_rejection"
        or value.get("execution_attempted") is not True
        or not isinstance(layers, Mapping)
        or layers.get("static_analysis") is not True
        or layers.get("compilation") is not True
        or layers.get("execution") is not False
    ):
        raise ValueError(f"{label} is not a compiling semantic rejection")
    canonical_sha256(value)
    return dict(value)


def _case_entry(
    case: Mapping[str, Any],
    admission: Mapping[str, Any],
    negative: Mapping[str, Any],
) -> dict[str, Any]:
    source_row = case["source_row"]
    vectors = case["source_vectors"]
    quadruplet = case["quadruplet"]
    return {
        "case_id": case["case_id"],
        "upstream_task_id": case["upstream_task_id"],
        "family": case["family"],
        "stratum": case["stratum"],
        "adapter": case["adapter"],
        "function": case["function"],
        "prototype": case["prototype"],
        "source_row_sha256": canonical_sha256(source_row),
        "source_test_sha256": hashlib.sha256(
            str(source_row["test"]).encode("utf-8")
        ).hexdigest(),
        "source_vectors_sha256": canonical_sha256(vectors),
        "source_vector_count": len(vectors),
        "quadruplet": dict(quadruplet),
        "quadruplet_sha256": canonical_sha256(quadruplet),
        "testbench_sha256": hashlib.sha256(
            str(quadruplet["testbench"]).encode("utf-8")
        ).hexdigest(),
        "known_bad_code_sha256": hashlib.sha256(
            str(case["known_bad_code"]).encode("utf-8")
        ).hexdigest(),
        "reference_admission": {
            "admitted": True,
            "contract": "admit_c_quad_current",
            "evidence": dict(admission),
            "evidence_sha256": canonical_sha256(admission),
        },
        "negative_control": {
            "success": False,
            "failure_kind": "testbench_rejection",
            "contract": "compiling_known_bad_semantic_rejection",
            "evidence": dict(negative),
            "evidence_sha256": canonical_sha256(negative),
        },
    }


def build_certificate(
    source_document: Any,
    selection_seal: Any,
    translations_document: Any,
    *,
    external_v1_certificate: Any,
    source_snapshot: Mapping[str, Any],
    selection_snapshot: Mapping[str, Any],
    translations_snapshot: Mapping[str, Any],
    external_v1_snapshot: Mapping[str, Any],
    training_corpora: Sequence[
        tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    source_closure: Mapping[str, Any],
    verifier_descriptor: Mapping[str, Any],
    certification_parent_revision: str,
    verifier: Any,
    admission_fn: Callable[..., Mapping[str, Any]],
    verification_fn: Callable[..., Mapping[str, Any]],
    progress_fn: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run complete immutable-Docker reference and negative certification."""
    if _REVISION_RE.fullmatch(certification_parent_revision) is None:
        raise ValueError("outcome certification parent revision is invalid")
    cases = materialize_cases(
        source_document, selection_seal, translations_document
    )
    _validate_snapshot(
        source_snapshot,
        expected=translations_document["source"],
        label="outcome source",
    )
    _validate_snapshot(
        selection_snapshot,
        expected=translations_document["selection_seal"],
        label="outcome selection seal",
    )
    _validate_snapshot(
        external_v1_snapshot,
        expected=SEALED_EXTERNAL_V1_SNAPSHOT,
        label="external-v1",
    )
    if (
        not isinstance(translations_snapshot, dict)
        or translations_snapshot.get("sha256")
        != SEALED_TRANSLATIONS_SHA256
        or translations_snapshot.get("byte_length") != 24793
        or translations_snapshot.get("path") != SEALED_TRANSLATIONS_RELATIVE_PATH
    ):
        raise ValueError("outcome translations snapshot differs from the pin")
    closure = _validate_source_closure(source_closure)
    verifier_bound = _validate_verifier_descriptor(verifier_descriptor)
    if not training_corpora:
        raise ValueError("outcome certification requires an exact training corpus")
    descriptors = [dict(descriptor) for _records, descriptor in training_corpora]
    if descriptors != list(SEALED_TRAINING_CORPORA):
        raise ValueError("outcome training descriptors differ from selection")
    for (records, descriptor), expected in zip(
        training_corpora, SEALED_TRAINING_CORPORA
    ):
        if descriptor.get("row_count") != len(records) or descriptor != expected:
            raise ValueError("outcome training corpus row binding is invalid")
    v1_scan = scan_external_v1_disjointness(cases, external_v1_certificate)
    training_scans = [
        scan_training_disjointness(cases, records)
        for records, _descriptor in training_corpora
    ]
    entries = []
    for index, case in enumerate(cases):
        admission = _validate_admission(
            admission_fn(verifier, case["quadruplet"], require_citation=False),
            label=str(case["case_id"]),
        )
        negative = _validate_negative(
            verification_fn(
                verifier, case["known_bad_code"], case["quadruplet"]["testbench"]
            ),
            label=str(case["case_id"]),
        )
        entries.append(_case_entry(case, admission, negative))
        if progress_fn is not None:
            progress_fn(index + 1, len(cases))
    certificate = {
        "schema_version": SCHEMA_VERSION,
        "kind": CERTIFICATE_KIND,
        "packet_id": PACKET_ID,
        "translation_policy": translations_document["translation_policy"],
        "diagnostic_only": True,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "complete_packet": True,
        "sealed_before_treatment": True,
        "selected_before_treatment": True,
        "model_outputs_used": False,
        "disjoint_from_external_v1": True,
        "disjoint_from_training": True,
        "selection_revision": SEALED_SELECTION_ARTIFACT_REVISION,
        "translation_revision": SEALED_TRANSLATIONS_ARTIFACT_REVISION,
        "certification_parent_revision": certification_parent_revision,
        "model_visible_fields": ["instruction"],
        "upstream": dict(EXPECTED_UPSTREAM),
        "source": dict(source_snapshot),
        "selection_seal": dict(selection_snapshot),
        "translations": dict(translations_snapshot),
        "external_v1": dict(external_v1_snapshot),
        "source_closure": closure,
        "verifier": verifier_bound,
        "case_count": len(cases),
        "family_counts": dict(sorted(Counter(
            str(case["family"]) for case in cases
        ).items())),
        "stratum_counts": dict(sorted(Counter(
            str(case["stratum"]) for case in cases
        ).items())),
        "training_corpora": descriptors,
        "external_v1_disjointness": v1_scan,
        "training_disjointness": training_scans,
        "entries": entries,
    }
    canonical_sha256(certificate)
    return certificate


def validate_certificate(
    certificate: Any,
    source_document: Any,
    selection_seal: Any,
    translations_document: Any,
    *,
    external_v1_certificate: Any,
    source_snapshot: Mapping[str, Any],
    selection_snapshot: Mapping[str, Any],
    translations_snapshot: Mapping[str, Any],
    external_v1_snapshot: Mapping[str, Any],
    training_corpora: Sequence[
        tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]
    ],
    source_closure: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently replay every non-oracle field and all stored verdicts."""
    expected_keys = {
        "schema_version",
        "kind",
        "packet_id",
        "translation_policy",
        "diagnostic_only",
        "capability_authority",
        "promotion_authority",
        "causal_process_credit",
        "complete_packet",
        "sealed_before_treatment",
        "selected_before_treatment",
        "model_outputs_used",
        "disjoint_from_external_v1",
        "disjoint_from_training",
        "selection_revision",
        "translation_revision",
        "certification_parent_revision",
        "model_visible_fields",
        "upstream",
        "source",
        "selection_seal",
        "translations",
        "external_v1",
        "source_closure",
        "verifier",
        "case_count",
        "family_counts",
        "stratum_counts",
        "training_corpora",
        "external_v1_disjointness",
        "training_disjointness",
        "entries",
    }
    if not isinstance(certificate, dict) or set(certificate) != expected_keys:
        raise ValueError("outcome certificate schema is invalid")
    cases = materialize_cases(
        source_document, selection_seal, translations_document
    )
    fixed = {
        "schema_version": SCHEMA_VERSION,
        "kind": CERTIFICATE_KIND,
        "packet_id": PACKET_ID,
        "translation_policy": translations_document["translation_policy"],
        "diagnostic_only": True,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "complete_packet": True,
        "sealed_before_treatment": True,
        "selected_before_treatment": True,
        "model_outputs_used": False,
        "disjoint_from_external_v1": True,
        "disjoint_from_training": True,
        "selection_revision": SEALED_SELECTION_ARTIFACT_REVISION,
        "translation_revision": SEALED_TRANSLATIONS_ARTIFACT_REVISION,
        "model_visible_fields": ["instruction"],
        "upstream": dict(EXPECTED_UPSTREAM),
        "source": dict(source_snapshot),
        "selection_seal": dict(selection_snapshot),
        "translations": dict(translations_snapshot),
        "external_v1": dict(external_v1_snapshot),
        "case_count": len(cases),
        "family_counts": dict(sorted(EXPECTED_FAMILIES.items())),
        "stratum_counts": {stratum: 2 for stratum in sorted(
            {str(case["stratum"]) for case in cases}
        )},
    }
    for key, expected in fixed.items():
        if certificate.get(key) != expected:
            raise ValueError(f"outcome certificate {key} differs from replay")
    revision = certificate.get("certification_parent_revision")
    if not isinstance(revision, str) or _REVISION_RE.fullmatch(revision) is None:
        raise ValueError("outcome certification parent revision is invalid")
    if certificate.get("source_closure") != _validate_source_closure(source_closure):
        raise ValueError("outcome certificate source closure differs from replay")
    _validate_verifier_descriptor(certificate.get("verifier"))
    descriptors = [dict(descriptor) for _records, descriptor in training_corpora]
    if (
        descriptors != list(SEALED_TRAINING_CORPORA)
        or certificate.get("training_corpora") != descriptors
    ):
        raise ValueError("outcome certificate training bindings differ from replay")
    v1_scan = scan_external_v1_disjointness(cases, external_v1_certificate)
    training_scans = [
        scan_training_disjointness(cases, records)
        for records, _descriptor in training_corpora
    ]
    if certificate.get("external_v1_disjointness") != v1_scan:
        raise ValueError("outcome certificate external-v1 scan differs from replay")
    if certificate.get("training_disjointness") != training_scans:
        raise ValueError("outcome certificate training scan differs from replay")
    entries = certificate.get("entries")
    if not isinstance(entries, list) or len(entries) != len(cases):
        raise ValueError("outcome certificate entries are incomplete")
    evaluator_rows = []
    for index, (case, entry) in enumerate(zip(cases, entries)):
        if not isinstance(entry, dict):
            raise ValueError(f"outcome certificate entry {index} is invalid")
        reference = entry.get("reference_admission")
        negative_control = entry.get("negative_control")
        if not isinstance(reference, dict) or not isinstance(negative_control, dict):
            raise ValueError(f"outcome certificate entry {index} lacks evidence")
        admission = _validate_admission(
            reference.get("evidence"), label=str(case["case_id"])
        )
        negative = _validate_negative(
            negative_control.get("evidence"), label=str(case["case_id"])
        )
        expected_entry = _case_entry(case, admission, negative)
        if entry != expected_entry:
            raise ValueError(f"outcome certificate entry {index} differs from replay")
        evaluator_rows.append({
            "case_id": case["case_id"],
            "upstream_task_id": case["upstream_task_id"],
            "family": case["family"],
            "stratum": case["stratum"],
            "function": case["function"],
            "quadruplet": dict(case["quadruplet"]),
        })
    return evaluator_rows, {
        "case_count": len(evaluator_rows),
        "complete_packet": True,
        "diagnostic_only": True,
        "selection_revision": SEALED_SELECTION_ARTIFACT_REVISION,
        "translation_revision": SEALED_TRANSLATIONS_ARTIFACT_REVISION,
        "certification_parent_revision": revision,
        "source_closure_sha256": source_closure["aggregate_sha256"],
        "verifier": dict(certificate["verifier"]),
        "external_v1_disjointness": v1_scan,
        "training_disjointness": training_scans,
    }
