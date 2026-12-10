"""Post-seal loader for the complete external Strict-C outcome certificate."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Sequence

from external_strict_c_benchmark import (
    canonical_sha256,
    read_json_file,
    read_training_corpus,
    snapshot_repo_file,
)
from external_strict_c_outcome import SEALED_EXTERNAL_V1_SNAPSHOT
from external_strict_c_outcome_certificate import (
    validate_certificate,
)
from external_strict_c_outcome_packet import (
    SEALED_TRANSLATIONS_RELATIVE_PATH,
    load_sealed_translation_artifacts,
)


CERTIFICATE_RELATIVE_PATH = (
    "docs/reports/external_strict_c_outcome_20260818/certificate.json"
)
CERTIFICATE_SHA256 = (
    "c9169833704b24f8edde0bd35b335383d32ede1e0cbd096b3d517e5275894bab"
)
CERTIFICATE_BYTE_LENGTH = 91716
CERTIFICATION_PARENT_REVISION = (
    "e650241ab75dd2d2a4a8f89ee9ff7305cf23987d"
)
CERTIFICATE_ARTIFACT_REVISION = (
    "788870bf91a81482a00091d9c7411e63e2258850"
)
SOURCE_CLOSURE_SHA256 = (
    "af68e651bd69c70b8af753a1bcf4d611661f0b1a89f149fdcc37b3883e292885"
)
TREATMENT_PREFIXES = (
    "gem_pipeline/data/reasoning_exit_interface_repair_20260818/",
    "docs/reports/reasoning_exit_interface_repair_20260818/treatment/",
    "docs/reports/reasoning_exit_interface_repair_20260818/checkpoints/",
)


def _attach_evaluation_interfaces(
    rows: Sequence[dict[str, Any]],
    translations: dict[str, Any],
) -> list[dict[str, Any]]:
    """Join each admitted row to its sealed exact prototype for evaluation."""
    cases = translations.get("cases")
    if not isinstance(cases, list) or len(cases) != len(rows):
        raise ValueError("outcome evaluation interfaces do not cover every row")
    by_case: dict[str, dict[str, Any]] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"outcome evaluation interface {index} is malformed")
        case_id = case.get("case_id")
        function = case.get("function")
        prototype = case.get("prototype")
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in by_case
            or not isinstance(function, str)
            or not function
            or not isinstance(prototype, str)
            or not prototype
        ):
            raise ValueError(f"outcome evaluation interface {index} is invalid")
        by_case[case_id] = case

    detached: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"outcome evaluation row {index} is malformed")
        case_id = row.get("case_id")
        case = by_case.get(case_id) if isinstance(case_id, str) else None
        if case is None or case_id in seen:
            raise ValueError(f"outcome evaluation row {index} interface is unbound")
        if row.get("function") != case["function"]:
            raise ValueError(f"outcome evaluation row {case_id} function drifted")
        joined = copy.deepcopy(row)
        joined["prototype"] = case["prototype"]
        detached.append(joined)
        seen.add(case_id)
    if seen != set(by_case):
        raise ValueError("outcome evaluation interface join is incomplete")
    return detached


def _validate_certificate_git_lineage(
    repo_root: Path,
    certificate: dict[str, Any],
) -> dict[str, Any]:
    try:
        parent = subprocess.check_output(
            ["git", "rev-parse", f"{CERTIFICATE_ARTIFACT_REVISION}^"],
            cwd=repo_root,
            text=True,
        ).strip()
        descendant = subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                CERTIFICATE_ARTIFACT_REVISION,
                "HEAD",
            ],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        changed = subprocess.check_output(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-status",
                "-r",
                CERTIFICATE_ARTIFACT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
        parent_paths = subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                CERTIFICATION_PARENT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
        certificate_bytes = subprocess.check_output(
            [
                "git",
                "show",
                f"{CERTIFICATE_ARTIFACT_REVISION}:{CERTIFICATE_RELATIVE_PATH}",
            ],
            cwd=repo_root,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("outcome certificate Git lineage is unavailable") from exc
    if parent != CERTIFICATION_PARENT_REVISION:
        raise ValueError("outcome certificate parent differs from the pin")
    if descendant.returncode != 0:
        raise ValueError("outcome certificate artifact revision is not in HEAD")
    if changed != [f"A\t{CERTIFICATE_RELATIVE_PATH}"]:
        raise ValueError("outcome certificate artifact commit is not isolated")
    if CERTIFICATE_RELATIVE_PATH in parent_paths or any(
        path.startswith(prefix)
        for path in parent_paths
        for prefix in TREATMENT_PREFIXES
    ):
        raise ValueError("outcome certification parent contains forbidden artifacts")
    if hashlib.sha256(certificate_bytes).hexdigest() != CERTIFICATE_SHA256:
        raise ValueError("outcome certificate Git bytes differ from the pin")
    closure = certificate.get("source_closure")
    files = closure.get("files") if isinstance(closure, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError("outcome certificate lacks a source closure")
    for relative, expected_digest in files.items():
        try:
            payload = subprocess.check_output(
                ["git", "show", f"{CERTIFICATION_PARENT_REVISION}:{relative}"],
                cwd=repo_root,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"outcome certification source is unavailable: {relative}"
            ) from exc
        if hashlib.sha256(payload).hexdigest() != expected_digest:
            raise ValueError(
                f"outcome certification source differs at parent: {relative}"
            )
    return {
        "artifact_revision": CERTIFICATE_ARTIFACT_REVISION,
        "parent_revision": CERTIFICATION_PARENT_REVISION,
        "isolated_addition": CERTIFICATE_RELATIVE_PATH,
        "source_files_replayed": len(files),
        "treatment_artifacts_at_parent": 0,
    }


def load_sealed_certificate_artifact(
    repo_root: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate exact certificate bytes, verdict shapes, and Git lineage."""
    root = Path(repo_root).resolve(strict=True)
    certificate_path = root / CERTIFICATE_RELATIVE_PATH
    snapshot = snapshot_repo_file(certificate_path, root)
    if snapshot != {
        "path": CERTIFICATE_RELATIVE_PATH,
        "byte_length": CERTIFICATE_BYTE_LENGTH,
        "sha256": CERTIFICATE_SHA256,
    }:
        raise ValueError("tracked outcome certificate differs from the byte pin")
    certificate = read_json_file(certificate_path)
    if not isinstance(certificate, dict):
        raise ValueError("tracked outcome certificate must be an object")
    fixed = {
        "complete_packet": True,
        "sealed_before_treatment": True,
        "selected_before_treatment": True,
        "model_outputs_used": False,
        "disjoint_from_external_v1": True,
        "disjoint_from_training": True,
        "diagnostic_only": True,
        "capability_authority": False,
        "promotion_authority": False,
        "causal_process_credit": False,
        "case_count": 16,
        "certification_parent_revision": CERTIFICATION_PARENT_REVISION,
        "model_visible_fields": ["instruction"],
    }
    for field, expected in fixed.items():
        if certificate.get(field) != expected:
            raise ValueError(f"tracked outcome certificate {field} differs from pin")
    closure = certificate.get("source_closure")
    if (
        not isinstance(closure, dict)
        or closure.get("aggregate_sha256") != SOURCE_CLOSURE_SHA256
    ):
        raise ValueError("tracked outcome certificate closure differs from pin")
    entries = certificate.get("entries")
    if not isinstance(entries, list) or len(entries) != 16:
        raise ValueError("tracked outcome certificate entries are incomplete")
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"tracked outcome certificate entry {index} is invalid")
        reference = entry.get("reference_admission")
        negative = entry.get("negative_control")
        if not isinstance(reference, dict) or not isinstance(negative, dict):
            raise ValueError(f"tracked outcome certificate entry {index} lacks evidence")
        reference_evidence = reference.get("evidence")
        negative_evidence = negative.get("evidence")
        if (
            reference.get("admitted") is not True
            or not isinstance(reference_evidence, dict)
            or reference_evidence.get("admitted") is not True
            or reference.get("evidence_sha256")
            != canonical_sha256(reference_evidence)
            or negative.get("success") is not False
            or negative.get("failure_kind") != "testbench_rejection"
            or not isinstance(negative_evidence, dict)
            or negative_evidence.get("success") is not False
            or negative_evidence.get("failure_kind") != "testbench_rejection"
            or negative.get("evidence_sha256")
            != canonical_sha256(negative_evidence)
        ):
            raise ValueError(
                f"tracked outcome certificate entry {index} evidence is invalid"
            )
    lineage = _validate_certificate_git_lineage(root, certificate)
    return certificate, {
        "certificate": snapshot,
        "git_lineage": lineage,
    }


def load_external_strict_c_outcome_packet(
    training_corpus_paths: Sequence[str | os.PathLike[str]],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fully replay the sealed packet from tracked and external bound inputs."""
    root = (
        Path(repo_root).resolve(strict=True)
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    certificate, release_evidence = load_sealed_certificate_artifact(root)
    source, selection_seal, translations, translation_evidence = (
        load_sealed_translation_artifacts(root)
    )
    source_snapshot = snapshot_repo_file(
        root / translations["source"]["path"], root
    )
    selection_snapshot = snapshot_repo_file(
        root / translations["selection_seal"]["path"], root
    )
    translations_snapshot = snapshot_repo_file(
        root / SEALED_TRANSLATIONS_RELATIVE_PATH, root
    )
    external_v1_path = root / SEALED_EXTERNAL_V1_SNAPSHOT["path"]
    external_v1_snapshot = snapshot_repo_file(external_v1_path, root)
    external_v1 = read_json_file(external_v1_path)
    training = [read_training_corpus(path) for path in training_corpus_paths]
    closure = copy.deepcopy(certificate["source_closure"])
    rows, replay = validate_certificate(
        certificate,
        source,
        selection_seal,
        translations,
        external_v1_certificate=external_v1,
        source_snapshot=source_snapshot,
        selection_snapshot=selection_snapshot,
        translations_snapshot=translations_snapshot,
        external_v1_snapshot=external_v1_snapshot,
        training_corpora=training,
        source_closure=closure,
    )
    evaluation_rows = _attach_evaluation_interfaces(rows, translations)
    return evaluation_rows, {
        **release_evidence,
        "translation_artifacts": translation_evidence,
        "full_certificate_replay": replay,
    }
