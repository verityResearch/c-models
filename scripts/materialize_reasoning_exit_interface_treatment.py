#!/usr/bin/env python3
"""Build or Docker-certify the sealed reasoning-exit treatment corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any


def _activate(repo_root: Path) -> None:
    for path in (
        repo_root / "scripts",
        repo_root / "strict_c_pipeline",
        repo_root / "gem_pipeline",
    ):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _direct_regular_bytes(path: Path, *, label: str) -> bytes:
    metadata = os.lstat(path)
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or path.resolve(strict=True) != path
    ):
        raise ValueError(f"{label} must be a direct singly linked regular file")
    before = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)
    payload = path.read_bytes()
    after_stat = os.lstat(path)
    after = (
        after_stat.st_dev,
        after_stat.st_ino,
        after_stat.st_size,
        after_stat.st_mtime_ns,
    )
    if before != after or len(payload) != metadata.st_size:
        raise ValueError(f"{label} changed while its bytes were held")
    return payload


def _canonical_json(path: Path, *, label: str, paired: Any, experiment: Any):
    payload = _direct_regular_bytes(path, label=label)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    document = experiment._loads_strict_json(text, source=label)
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain one JSON object")
    if paired.canonical_document_bytes(document) != payload:
        raise ValueError(f"{label} is not in canonical document byte form")
    return document, payload, _sha256(payload)


def _jsonl_rows(path: Path, *, label: str, experiment: Any):
    payload = _direct_regular_bytes(path, label=label)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    rows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        row = experiment._loads_strict_json(
            line, source=f"{label}:{line_number}"
        )
        if not isinstance(row, dict):
            raise ValueError(f"{label}:{line_number} must be an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{label} has no rows")
    return rows, payload, _sha256(payload)


def _publish_source(path: Path, payload: bytes) -> None:
    parent = path.parent
    parent_stat = os.lstat(parent)
    if (
        not stat.S_ISDIR(parent_stat.st_mode)
        or parent.resolve(strict=True) != parent
    ):
        raise ValueError("semantic-source parent must be a direct directory")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o400)
    identity: tuple[int, int] | None = None
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            held = os.fstat(handle.fileno())
            identity = (int(held.st_dev), int(held.st_ino))
        os.chmod(path, 0o400)
        directory_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        if identity is not None:
            try:
                current = os.lstat(path)
            except OSError:
                pass
            else:
                if (int(current.st_dev), int(current.st_ino)) == identity:
                    path.unlink()
        raise


def _require_clean_revision(repo_root: Path, source_path: Path) -> str:
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=repo_root,
        text=True,
    )
    if status:
        raise ValueError("treatment materialization requires a clean Git worktree")
    relative = str(source_path.relative_to(repo_root))
    held = _direct_regular_bytes(source_path, label="semantic source")
    committed = subprocess.check_output(
        ["git", "show", f"{revision}:{relative}"], cwd=repo_root
    )
    if committed != held:
        raise ValueError("semantic source is not byte-identical to the source revision")
    return revision


def build_source(repo_root: Path, *, tokenizer_path: Path, seq_len: int, output: Path):
    _activate(repo_root)
    import reasoning_exit_interface_data as paired
    import reasoning_exit_interface_source as source_builder
    from tokenizer import ReasoningTokenizer

    tokenizer_bytes = _direct_regular_bytes(tokenizer_path, label="tokenizer")
    tokenizer = ReasoningTokenizer.from_bytes(
        tokenizer_bytes, source=str(tokenizer_path)
    )
    source = source_builder.build_treatment_semantic_source(
        tokenizer=tokenizer, seq_len=seq_len
    )
    payload = paired.canonical_document_bytes(source)
    _publish_source(output, payload)
    return {
        "event": "semantic_source_published",
        "path": str(output),
        "row_count": source["row_count"],
        "semantic_source_sha256": _sha256(payload),
        "tokenizer_sha256": _sha256(tokenizer_bytes),
        "seq_len": seq_len,
    }


def materialize(
    repo_root: Path,
    *,
    source_path: Path,
    tokenizer_path: Path,
    seq_len: int,
    legacy_path: Path,
    base_training_path: Path,
    external_v1_path: Path,
    fresh_external_path: Path,
    output_dir: Path,
):
    _activate(repo_root)
    import reasoning_exit_interface_ab as experiment
    import reasoning_exit_interface_data as paired
    from src.verification.engine import VerificationEngine, admit_c_quad
    from tokenizer import ReasoningTokenizer

    source_revision = _require_clean_revision(repo_root, source_path)
    source, _source_bytes, source_sha = _canonical_json(
        source_path,
        label="semantic source",
        paired=paired,
        experiment=experiment,
    )
    tokenizer_bytes = _direct_regular_bytes(tokenizer_path, label="tokenizer")
    tokenizer = ReasoningTokenizer.from_bytes(
        tokenizer_bytes, source=str(tokenizer_path)
    )
    legacy_rows, _legacy_bytes, legacy_sha = _jsonl_rows(
        legacy_path, label="legacy exclusion", experiment=experiment
    )
    base_rows, _base_bytes, base_sha = _jsonl_rows(
        base_training_path, label="base training", experiment=experiment
    )
    external_v1, _v1_bytes, external_v1_sha = _canonical_json(
        external_v1_path,
        label="external v1 certificate",
        paired=paired,
        experiment=experiment,
    )
    fresh, _fresh_bytes, fresh_sha = _canonical_json(
        fresh_external_path,
        label="fresh external certificate",
        paired=paired,
        experiment=experiment,
    )

    verifier = VerificationEngine(container_mode=True)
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
    expected_total = int(source["row_count"]) * 2
    progress = {"done": 0}

    def admit_with_progress(
        active_verifier: Any,
        quad: dict[str, Any],
        *,
        require_citation: bool = False,
    ) -> dict[str, Any]:
        result = admit_c_quad(
            active_verifier, quad, require_citation=require_citation
        )
        progress["done"] += 1
        verification = result.get("verification") or {}
        print(json.dumps({
            "event": "admission",
            "completed": progress["done"],
            "total": expected_total,
            "admitted": result.get("admitted"),
            "failure_kind": verification.get("failure_kind"),
        }, sort_keys=True), flush=True)
        return result

    artifacts = paired.build_paired_data_artifacts(
        source,
        semantic_source_sha256=source_sha,
        source_revision=source_revision,
        source_closure=paired.paired_source_closure(repo_root),
        tokenizer=tokenizer,
        tokenizer_sha256=_sha256(tokenizer_bytes),
        seq_len=seq_len,
        verifier=verifier,
        verifier_descriptor={
            "container_mode": True,
            "unsafe_host_verifier": False,
            "admission_contract": "admit_c_quad_current",
            "image_id": image_id,
            "gcc_version": gcc_version,
        },
        legacy_rows=legacy_rows,
        legacy_sha256=legacy_sha,
        base_training_rows=base_rows,
        base_training_sha256=base_sha,
        external_v1_certificate=external_v1,
        external_v1_sha256=external_v1_sha,
        fresh_external_certificate=fresh,
        fresh_external_sha256=fresh_sha,
        admission_fn=admit_with_progress,
        repo_root=repo_root,
    )
    paths = paired.publish_paired_data_artifacts(
        artifacts,
        canonical_jsonl=output_dir / "canonical.jsonl",
        diverse_interface_jsonl=output_dir / "diverse-interface.jsonl",
        pair_manifest=output_dir / "pair-manifest.json",
        certificate=output_dir / "paired-data-certificate.json",
    )
    return {
        "event": "treatment_published",
        "source_revision": source_revision,
        "source_sha256": source_sha,
        "row_count": artifacts["certificate"]["outputs"]["row_count"],
        "admitted_renderings": progress["done"],
        "shifted_supervised_tokens": artifacts["certificate"]["outputs"][
            "shifted_supervised_tokens"
        ],
        "certificate_sha256": _sha256(artifacts["bytes"]["certificate"]),
        "verifier_image_id": image_id,
        "gcc_version": gcc_version,
        "paths": paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", default=Path(__file__).resolve().parents[1], type=Path
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    source_parser = subparsers.add_parser("build-source")
    source_parser.add_argument("--tokenizer", required=True, type=Path)
    source_parser.add_argument("--seq-len", type=int, default=1152)
    source_parser.add_argument("--output", required=True, type=Path)

    materialize_parser = subparsers.add_parser("materialize")
    materialize_parser.add_argument("--source", required=True, type=Path)
    materialize_parser.add_argument("--tokenizer", required=True, type=Path)
    materialize_parser.add_argument("--seq-len", type=int, default=1152)
    materialize_parser.add_argument("--legacy", required=True, type=Path)
    materialize_parser.add_argument("--base-training", required=True, type=Path)
    materialize_parser.add_argument("--external-v1", required=True, type=Path)
    materialize_parser.add_argument("--fresh-external", required=True, type=Path)
    materialize_parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve(strict=True)
    if args.seq_len < 128:
        parser.error("--seq-len must be at least 128")
    if args.command == "build-source":
        result = build_source(
            repo_root,
            tokenizer_path=args.tokenizer.resolve(strict=True),
            seq_len=args.seq_len,
            output=args.output.resolve(strict=False),
        )
    else:
        result = materialize(
            repo_root,
            source_path=args.source.resolve(strict=True),
            tokenizer_path=args.tokenizer.resolve(strict=True),
            seq_len=args.seq_len,
            legacy_path=args.legacy.resolve(strict=True),
            base_training_path=args.base_training.resolve(strict=True),
            external_v1_path=args.external_v1.resolve(strict=True),
            fresh_external_path=args.fresh_external.resolve(strict=True),
            output_dir=args.output_dir.resolve(strict=True),
        )
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
