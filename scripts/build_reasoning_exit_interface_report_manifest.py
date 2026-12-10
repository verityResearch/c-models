#!/usr/bin/env python3
"""Build and fully replay the reasoning-exit raw evidence manifest."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))

import reasoning_exit_interface_ab as contract  # noqa: E402
import reasoning_exit_interface_report as report  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    snapshot_regular_file,
)


_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")


def _file_binding(path: str | os.PathLike[str], *, label: str) -> dict[str, Any]:
    absolute = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    source_stat = os.lstat(absolute)
    if (
        not stat.S_ISREG(source_stat.st_mode)
        or source_stat.st_nlink != 1
        or absolute.resolve(strict=True) != absolute
    ):
        raise ValueError(f"{label} must be a direct singly linked regular file")
    try:
        with snapshot_regular_file(absolute, label=label) as snapshot:
            digest = snapshot.sha256
            snapshot.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} changed while it was hashed: {exc}") from exc
    return {
        "path": str(absolute),
        "byte_length": source_stat.st_size,
        "sha256": digest,
    }


def _read_json(
    path: str | os.PathLike[str],
    *,
    label: str,
    max_bytes: int,
) -> tuple[dict[str, Any], Any]:
    """Read and hash one direct JSON input through a single held descriptor."""
    absolute = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    source_stat = os.lstat(absolute)
    if (
        not stat.S_ISREG(source_stat.st_mode)
        or source_stat.st_nlink != 1
        or absolute.resolve(strict=True) != absolute
        or source_stat.st_size > max_bytes
    ):
        raise ValueError(f"{label} must be a bounded direct singly linked file")
    try:
        with snapshot_regular_file(absolute, label=label) as snapshot:
            with snapshot.open_binary() as handle:
                payload = handle.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise ValueError(f"{label} exceeds its byte bound")
            binding = {
                "path": str(absolute),
                "byte_length": source_stat.st_size,
                "sha256": snapshot.sha256,
            }
            document = report._loads(payload, label=label)
            snapshot.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} changed while it was read: {exc}") from exc
    return binding, document


def _parse_assignments(
    values: Sequence[str],
    *,
    expected: set[str],
    label: str,
) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for raw in values:
        key, separator, path = raw.partition("=")
        if not separator or key not in expected or not path or key in parsed:
            raise ValueError(f"{label} assignments must cover each expected key once")
        parsed[key] = Path(path).expanduser()
    if set(parsed) != expected:
        missing = sorted(expected - set(parsed))
        raise ValueError(f"{label} assignments are incomplete; missing {missing}")
    return parsed


def _arm_record(training_report: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    arms = training_report.get("arms")
    if not isinstance(arms, list):
        raise ValueError("training report lacks its arm array")
    matches = [
        record for record in arms
        if isinstance(record, dict) and record.get("arm") == arm
    ]
    if len(matches) != 1:
        raise ValueError(f"training report does not bind exactly one {arm} arm")
    return matches[0]


def assemble_manifest_document(
    *,
    definition: Mapping[str, Any],
    definition_binding: Mapping[str, Any],
    training_bindings: Mapping[int, Mapping[str, Any]],
    training_documents: Mapping[int, Mapping[str, Any]],
    evaluation_bindings: Mapping[tuple[str, str], Mapping[str, Any]],
    evaluation_documents: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble one manifest from already snapshotted raw artifacts."""
    expected_specs = report._expected_run_specs(definition)
    expected_evaluations = {
        (run_id, benchmark)
        for run_id, _seed, _arm, _position in expected_specs
        for benchmark in report.BENCHMARKS
    }
    if set(training_bindings) != {7, 11} or set(training_documents) != {7, 11}:
        raise ValueError("training evidence must contain exactly seeds 7 and 11")
    if (
        set(evaluation_bindings) != expected_evaluations
        or set(evaluation_documents) != expected_evaluations
    ):
        raise ValueError("evaluation evidence must cover all 27 run/packet joins")

    source_revisions: set[str] = set()
    runs: list[dict[str, Any]] = []
    for run_id, seed, arm, position in expected_specs:
        if run_id == "unchanged_base":
            checkpoint = dict(definition["base"]["checkpoint"])
            sidecar = dict(definition["base"]["sidecar"])
        else:
            training_document = training_documents[int(seed)]
            arm_evidence = _arm_record(training_document, arm)
            checkpoint = dict(_file_like_binding(
                arm_evidence,
                path_field="checkpoint",
                sha_field="checkpoint_sha256",
                label=f"{run_id} checkpoint",
            ))
            sidecar = dict(_file_like_binding(
                arm_evidence,
                path_field="sidecar",
                sha_field="sidecar_sha256",
                label=f"{run_id} sidecar",
            ))
        evaluations: dict[str, Mapping[str, Any]] = {}
        for benchmark in report.BENCHMARKS:
            key = (run_id, benchmark)
            evaluations[benchmark] = dict(evaluation_bindings[key])
            _descriptor, authority_key, _taxonomy, _detail = (
                report._expected_report_fields(benchmark))
            authority = evaluation_documents[key].get(authority_key)
            revision = authority.get("source_revision") if isinstance(authority, dict) else None
            dirty = authority.get("source_dirty") if isinstance(authority, dict) else None
            if (
                not isinstance(revision, str)
                or _REVISION_RE.fullmatch(revision) is None
                or dirty is not False
            ):
                raise ValueError(f"{run_id}.{benchmark} lacks a clean source revision")
            source_revisions.add(revision)
        runs.append({
            "run_id": run_id,
            "seed": seed,
            "arm": arm,
            "order_position": position,
            "checkpoint": checkpoint,
            "sidecar": sidecar,
            "evaluations": evaluations,
        })
    if len(source_revisions) != 1:
        raise ValueError("evaluation reports do not share one source revision")
    document = {
        "schema_version": report.SCHEMA_VERSION,
        "kind": report.MANIFEST_KIND,
        "status": report.REPORT_STATUS,
        "authority": {
            "diagnostic_only": True,
            "automatic_promotion": False,
            "capability_authority": False,
            "promotion_authority": False,
            "causal_process_credit": False,
        },
        "source": {"revision": next(iter(source_revisions)), "clean": True},
        "definition": dict(definition_binding),
        "definition_sha256": contract.definition_sha256(definition),
        "training_reports": {
            "7": dict(training_bindings[7]),
            "11": dict(training_bindings[11]),
        },
        "runs": runs,
    }
    return report.validate_manifest_document(
        document,
        definition,
        definition_file_sha256=str(definition_binding["sha256"]),
    )


def _file_like_binding(
    record: Mapping[str, Any],
    *,
    path_field: str,
    sha_field: str,
    label: str,
) -> Mapping[str, Any]:
    path = record.get(path_field)
    digest = record.get(sha_field)
    if not isinstance(path, str) or not isinstance(digest, str):
        raise ValueError(f"{label} is absent from its training report")
    binding = _file_binding(path, label=label)
    if binding["sha256"] != digest:
        raise ValueError(f"{label} differs from its training report digest")
    return binding


def build_manifest(
    definition_path: Path,
    training_paths: Mapping[str, Path],
    evaluation_paths: Mapping[str, Path],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    definition_binding = _file_binding(
        definition_path, label="experiment definition")
    definition_absolute = Path(definition_binding["path"])
    definition = contract.load_definition(definition_absolute, repo_root=repo_root)
    training_snapshots = {
        int(seed): _read_json(
            path,
            label=f"seed-{seed} training report",
            max_bytes=64 * 1024 * 1024,
        )
        for seed, path in training_paths.items()
    }
    training_bindings = {
        seed: binding for seed, (binding, _document) in training_snapshots.items()
    }
    training_documents = {
        seed: document for seed, (_binding_record, document) in training_snapshots.items()
    }
    evaluation_bindings: dict[tuple[str, str], Mapping[str, Any]] = {}
    evaluation_documents: dict[tuple[str, str], Mapping[str, Any]] = {}
    for compound, path in evaluation_paths.items():
        run_id, separator, benchmark = compound.partition(":")
        if not separator:
            raise ValueError("evaluation key must be RUN_ID:BENCHMARK")
        key = (run_id, benchmark)
        binding, document = _read_json(
            path,
            label=f"{run_id}.{benchmark} report",
            max_bytes=256 * 1024 * 1024,
        )
        evaluation_bindings[key] = binding
        if not isinstance(document, dict):
            raise ValueError(f"{run_id}.{benchmark} report must be an object")
        evaluation_documents[key] = document
    return assemble_manifest_document(
        definition=definition,
        definition_binding=definition_binding,
        training_bindings=training_bindings,
        training_documents=training_documents,
        evaluation_bindings=evaluation_bindings,
        evaluation_documents=evaluation_documents,
    )


def publish_manifest(
    output_path: Path,
    document: Mapping[str, Any],
    *,
    repo_root: Path,
    protected_repo_roots: Sequence[Path] = (),
) -> Path:
    output = Path(os.path.abspath(os.path.expanduser(os.fspath(output_path))))
    for protected_root in (repo_root, *protected_repo_roots):
        try:
            output.relative_to(protected_root)
        except ValueError:
            continue
        raise ValueError("raw report manifest output must be outside the Git checkout")
    parent = output.parent
    parent_stat = os.lstat(parent)
    if not stat.S_ISDIR(parent_stat.st_mode) or parent.resolve(strict=True) != parent:
        raise ValueError("raw report manifest parent must be a direct directory")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite raw report manifest: {output}")
    payload = (
        json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".stage", dir=parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o400)
        os.link(temporary, output)
        os.unlink(temporary)
        directory_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--definition", required=True)
    parser.add_argument(
        "--training-report", action="append", required=True,
        help="Repeat exactly as 7=PATH and 11=PATH.",
    )
    parser.add_argument(
        "--evaluation", action="append", required=True,
        help="Repeat 27 times as RUN_ID:BENCHMARK=PATH.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument(
        "--definition-repo-root",
        help=(
            "Exact clean Git worktree bound by the frozen definition; defaults "
            "to --repo-root."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = Path(args.repo_root).expanduser().resolve(strict=True)
    definition_root = (
        root
        if args.definition_repo_root is None
        else Path(args.definition_repo_root).expanduser().resolve(strict=True)
    )
    expected_runs = {
        "unchanged_base",
        "seed7-control", "seed7-exit", "seed7-interface", "seed7-joint",
        "seed11-joint", "seed11-interface", "seed11-exit", "seed11-control",
    }
    try:
        training = _parse_assignments(
            args.training_report,
            expected={"7", "11"},
            label="training report",
        )
        evaluation_keys = {
            f"{run_id}:{benchmark}"
            for run_id in expected_runs
            for benchmark in report.BENCHMARKS
        }
        evaluations = _parse_assignments(
            args.evaluation,
            expected=evaluation_keys,
            label="evaluation report",
        )
        document = build_manifest(
            Path(args.definition), training, evaluations, repo_root=definition_root)
        output = publish_manifest(
            Path(args.output),
            document,
            repo_root=root,
            protected_repo_roots=(definition_root,),
        )
        with report.load_reasoning_exit_interface_report(
                output,
                repo_root=root,
                definition_repo_root=definition_root,
        ) as replay:
            result = {
                "event": "complete",
                "manifest": str(output),
                "manifest_sha256": replay.manifest_sha256,
                "definition_sha256": replay.definition_sha256,
                "run_count": len(replay.summaries),
                "evaluation_report_count": sum(
                    len(value) for value in replay.summaries.values()),
                "automatic_promotion": replay.automatic_promotion,
                "promotion_authority": replay.promotion_authority,
            }
    except (FileExistsError, OSError, ValueError) as exc:
        raise SystemExit(f"reasoning-exit report manifest refused: {exc}") from exc
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
