#!/usr/bin/env python3
"""Build the source-bound HumanEval-to-Strict-C diagnostic certificate."""

from __future__ import annotations

import argparse
from pathlib import Path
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
    build_certificate,
    publish_json_exclusive,
    read_json_file,
    read_training_corpus,
    snapshot_repo_file,
)


REPORT_ROOT = REPO_ROOT / "docs/reports/external_strict_c_benchmark_20260818"


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the fail-closed materializer CLI."""
    parser = argparse.ArgumentParser(
        description="Build the external Strict-C diagnostic certificate.")
    parser.add_argument(
        "--source",
        default=str(REPORT_ROOT / "humaneval-selected.json"),
    )
    parser.add_argument(
        "--translations",
        default=str(REPORT_ROOT / "strict-c-translations.json"),
    )
    parser.add_argument(
        "--license",
        default=str(REPORT_ROOT / "HUMANEVAL_LICENSE.md"),
    )
    parser.add_argument(
        "--training-corpus",
        action="append",
        required=True,
        help="Exact JSON/JSONL corpus used to establish contamination absence.",
    )
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    source_path = Path(args.source)
    translations_path = Path(args.translations)
    license_path = Path(args.license)
    source_snapshot = snapshot_repo_file(source_path, REPO_ROOT)
    translations_snapshot = snapshot_repo_file(translations_path, REPO_ROOT)
    license_snapshot = snapshot_repo_file(license_path, REPO_ROOT)
    source = read_json_file(source_path)
    translations = read_json_file(translations_path)
    if snapshot_repo_file(source_path, REPO_ROOT) != source_snapshot:
        raise SystemExit("external source changed during materializer preflight")
    if snapshot_repo_file(translations_path, REPO_ROOT) != translations_snapshot:
        raise SystemExit("external translations changed during materializer preflight")
    if snapshot_repo_file(license_path, REPO_ROOT) != license_snapshot:
        raise SystemExit("external license changed during materializer preflight")
    training = [read_training_corpus(path) for path in args.training_corpus]
    verifier = VerificationEngine(container_mode=True)
    mode, _host_cc = verifier._verdict_toolchain()
    if mode != "container":
        raise SystemExit(
            "external Strict-C certification requires the approved Docker sandbox")
    certificate = build_certificate(
        source,
        translations,
        verifier=verifier,
        training_corpora=training,
        source_snapshot=source_snapshot,
        translations_snapshot=translations_snapshot,
        license_snapshot=license_snapshot,
        admission_fn=admit_c_quad,
        verification_fn=lambda engine, code, testbench: engine.verify_c_code(
            code, testbench),
        progress_fn=lambda completed, total: print(
            f"certified {completed}/{total}", flush=True),
    )
    output = publish_json_exclusive(args.output, certificate)
    print(f"External Strict-C certificate saved to {output}")


if __name__ == "__main__":
    main()
