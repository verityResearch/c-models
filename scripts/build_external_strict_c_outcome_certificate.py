#!/usr/bin/env python3
"""Build the complete Docker-certified external Strict-C outcome packet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
STRICT_C_ROOT = REPO_ROOT / "strict_c_pipeline"
GEM_ROOT = REPO_ROOT / "gem_pipeline"
for path in (STRICT_C_ROOT, GEM_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src_root_loader import activate_src_root  # noqa: E402

activate_src_root(str(STRICT_C_ROOT))

from src.verification.engine import VerificationEngine, admit_c_quad  # noqa: E402
from external_strict_c_benchmark import (  # noqa: E402
    publish_json_exclusive,
    read_json_file,
    read_training_corpus,
    snapshot_repo_file,
)
from external_strict_c_outcome import (  # noqa: E402
    SEALED_EXTERNAL_V1_SNAPSHOT,
    tracked_treatment_artifacts,
)
from external_strict_c_outcome_certificate import (  # noqa: E402
    build_certificate,
    outcome_source_closure,
    validate_certificate,
)
from external_strict_c_outcome_packet import (  # noqa: E402
    SEALED_TRANSLATIONS_RELATIVE_PATH,
    load_sealed_translation_artifacts,
)


REPORT_ROOT = REPO_ROOT / "docs/reports/external_strict_c_outcome_20260818"
DEFAULT_OUTPUT = REPORT_ROOT / "certificate.json"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-corpus", action="append", required=True)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    return parser


def _clean_head(repo_root: Path) -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo_root, text=True
    )
    if status:
        raise ValueError("outcome certification requires a clean committed worktree")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    if len(revision) != 40:
        raise ValueError("outcome certification could not resolve the Git parent")
    return revision


def _verifier_descriptor(verifier: VerificationEngine) -> dict[str, object]:
    mode, _host_cc = verifier._verdict_toolchain()
    if mode != "container" or verifier.container_mode is not True:
        raise ValueError("outcome certification requires the Docker verdict lane")
    image_id = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            verifier.container_image,
            "--format={{.Id}}",
        ],
        text=True,
    ).strip()
    gcc_version = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            verifier.container_image,
            "gcc",
            "--version",
        ],
        text=True,
    ).splitlines()[0]
    return {
        "container_mode": True,
        "unsafe_host_verifier": False,
        "admission_contract": "admit_c_quad_current",
        "negative_control_contract": "compiling_known_bad_semantic_rejection",
        "image_id": image_id,
        "gcc_version": gcc_version,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve(strict=True)
    output = Path(args.output).absolute()
    try:
        output.relative_to(repo_root)
    except ValueError as exc:
        raise SystemExit("certificate output must remain inside the repository") from exc
    parent_revision = _clean_head(repo_root)
    if tracked_treatment_artifacts(repo_root):
        raise SystemExit("treatment artifacts already exist before certification")
    source, selection_seal, translations, _artifact_evidence = (
        load_sealed_translation_artifacts(repo_root)
    )
    source_snapshot = snapshot_repo_file(
        repo_root / translations["source"]["path"], repo_root
    )
    selection_snapshot = snapshot_repo_file(
        repo_root / translations["selection_seal"]["path"], repo_root
    )
    translations_snapshot = snapshot_repo_file(
        repo_root / SEALED_TRANSLATIONS_RELATIVE_PATH, repo_root
    )
    external_v1_path = repo_root / SEALED_EXTERNAL_V1_SNAPSHOT["path"]
    external_v1_snapshot = snapshot_repo_file(external_v1_path, repo_root)
    external_v1 = read_json_file(external_v1_path)
    training = [read_training_corpus(path) for path in args.training_corpus]
    closure = outcome_source_closure(repo_root)
    verifier = VerificationEngine(container_mode=True)
    descriptor = _verifier_descriptor(verifier)
    certificate = build_certificate(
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
        verifier_descriptor=descriptor,
        certification_parent_revision=parent_revision,
        verifier=verifier,
        admission_fn=admit_c_quad,
        verification_fn=lambda engine, code, testbench: engine.verify_c_code(
            code, testbench
        ),
        progress_fn=lambda completed, total: print(
            f"certified {completed}/{total}", flush=True
        ),
    )
    validate_certificate(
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
    published = publish_json_exclusive(output, certificate)
    print(json.dumps({
        "case_count": certificate["case_count"],
        "certificate_parent_revision": parent_revision,
        "event": "complete",
        "output": str(published),
        "source_closure_sha256": closure["aggregate_sha256"],
        "verifier": descriptor,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
