#!/usr/bin/env python3
"""Build and deeply verify one out-of-tree reasoning-exit A/B precommit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parent.parent
GEM_ROOT = REPO_ROOT / "gem_pipeline"
if str(GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(GEM_ROOT))

import reasoning_exit_interface_ab as experiment  # noqa: E402
from checkpoint_metadata import (  # noqa: E402
    CheckpointMetadataError,
    load_checkpoint_consumer_bundle,
    snapshot_regular_file,
    training_state_path,
)
from tokenizer import ReasoningTokenizer  # noqa: E402


DEFAULT_EPOCHS = 12
DEFAULT_BATCH_SIZE = 4
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_BOUNDARY_MULTIPLIER = 4.0
DEFAULT_MAX_NEW_TOKENS = 1024


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _absolute_direct_path(value: str | os.PathLike[str], *, label: str) -> Path:
    path = Path(os.path.abspath(os.path.expanduser(os.fspath(value))))
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} could not be inspected at {path}: {exc}") from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or path.resolve(strict=True) != path
    ):
        raise ValueError(f"{label} must be a direct singly linked regular file")
    if metadata.st_size < 1:
        raise ValueError(f"{label} must not be empty")
    return path


def snapshot_binding(
    value: str | os.PathLike[str], *, label: str
) -> dict[str, Any]:
    """Capture one direct file as an absolute exact-byte binding."""
    path = _absolute_direct_path(value, label=label)
    before = os.lstat(path)
    before_identity = (
        int(before.st_dev),
        int(before.st_ino),
        int(before.st_mode),
        int(before.st_size),
        int(before.st_mtime_ns),
        int(before.st_ctime_ns),
        int(before.st_nlink),
    )
    try:
        with snapshot_regular_file(path, label=label) as held:
            after = os.lstat(path)
            after_identity = (
                int(after.st_dev),
                int(after.st_ino),
                int(after.st_mode),
                int(after.st_size),
                int(after.st_mtime_ns),
                int(after.st_ctime_ns),
                int(after.st_nlink),
            )
            held.assert_unchanged()
            if after_identity != before_identity:
                raise ValueError(f"{label} changed during binding capture")
            binding = {
                "path": os.fspath(path),
                "byte_length": int(after.st_size),
                "sha256": held.sha256,
            }
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} could not be bound: {exc}") from exc
    experiment.verify_file_binding(binding, label=label)
    return binding


def _held_paired_rows(
    binding: Mapping[str, Any], *, label: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with snapshot_regular_file(binding["path"], label=label) as held:
            if held.sha256 != binding["sha256"]:
                raise ValueError(f"{label} changed after binding capture")
            with held.open_text() as handle:
                for line_number, line in enumerate(handle, start=1):
                    if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                        raise ValueError(f"{label}:{line_number} exceeds the line bound")
                    if not line.strip():
                        continue
                    row = experiment._loads_strict_json(
                        line, source=f"{label}:{line_number}"
                    )
                    experiment._paired_row_identity(
                        row, label=f"{label}:{line_number}"
                    )
                    rows.append(row)
            held.assert_unchanged()
    except (CheckpointMetadataError, UnicodeDecodeError) as exc:
        raise ValueError(f"{label} could not be held as UTF-8 JSONL: {exc}") from exc
    if not rows:
        raise ValueError(f"{label} has no rows")
    return rows


def clean_source_revision(repo_root: Path) -> str:
    """Return a stable clean Git HEAD or refuse."""
    observations: list[tuple[str, str]] = []
    for _ in range(2):
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=repo_root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=repo_root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"source Git state could not be read: {exc}") from exc
        observations.append((revision, status))
    if observations[0] != observations[1]:
        raise ValueError("source Git state changed during definition construction")
    revision, status = observations[0]
    if experiment._REVISION_RE.fullmatch(revision) is None:
        raise ValueError("source Git HEAD is not one lowercase 40-hex revision")
    if status:
        raise ValueError("definition construction requires a clean Git worktree")
    return revision


def _base_bundle(
    checkpoint: Path,
    tokenizer_path: Path,
    *,
    bindings: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], ReasoningTokenizer]:
    try:
        with load_checkpoint_consumer_bundle(
            checkpoint,
            tokenizer_path,
            {},
            map_location="cpu",
        ) as bundle:
            snapshot = bundle.snapshot
            if snapshot.sidecar_payload is None or snapshot.run_config is None:
                raise ValueError("base checkpoint is not exact-byte-bound")
            expected = {
                "checkpoint": snapshot.checkpoint_sha256,
                "sidecar": snapshot.sidecar_sha256,
                "tokenizer": snapshot.tokenizer_sha256,
            }
            for field, actual in expected.items():
                if actual != bindings[field]["sha256"]:
                    raise ValueError(f"base {field} changed during bundle load")
            tokenizer = ReasoningTokenizer.from_bytes(
                snapshot.read_tokenizer_bytes(),
                source=os.fspath(tokenizer_path),
            )
            architecture = dict(bundle.architecture)
            snapshot.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"base checkpoint bundle is invalid: {exc}") from exc
    return architecture, tokenizer


def build_definition(
    *,
    repo_root: Path,
    source_revision: str,
    checkpoint: Path,
    tokenizer_path: Path,
    training_jsonl: Path,
    tokenizer_manifest: Path,
    canonical_jsonl: Path,
    diverse_jsonl: Path,
    semantic_source: Path,
    pair_manifest: Path,
    paired_data_certificate: Path,
    legacy_exclusion: Path,
    external_v1_certificate: Path,
    fresh_external_certificate: Path,
    protected_holdout_manifest: Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    boundary_multiplier: float = DEFAULT_BOUNDARY_MULTIPLIER,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Construct and deeply replay one exact experiment document in memory."""
    epochs = _positive_int(epochs, label="epochs")
    batch_size = _positive_int(batch_size, label="batch_size")
    max_new_tokens = _positive_int(max_new_tokens, label="max_new_tokens")
    sidecar = Path(training_state_path(checkpoint))
    input_paths = {
        "checkpoint": checkpoint,
        "sidecar": sidecar,
        "tokenizer": tokenizer_path,
        "training_jsonl": training_jsonl,
        "tokenizer_manifest": tokenizer_manifest,
        "canonical": canonical_jsonl,
        "diverse_interface": diverse_jsonl,
        "semantic_source": semantic_source,
        "pair_manifest": pair_manifest,
        "paired_data_certificate": paired_data_certificate,
        "legacy_exclusion": legacy_exclusion,
        "external_v1_certificate": external_v1_certificate,
        "fresh_external_certificate": fresh_external_certificate,
        "protected_holdout_manifest": protected_holdout_manifest,
    }
    bindings = {
        label: snapshot_binding(path, label=label)
        for label, path in input_paths.items()
    }
    architecture, tokenizer = _base_bundle(
        checkpoint,
        tokenizer_path,
        bindings=bindings,
    )
    canonical_rows = _held_paired_rows(bindings["canonical"], label="canonical")
    diverse_rows = _held_paired_rows(
        bindings["diverse_interface"], label="diverse_interface"
    )
    if len(canonical_rows) != len(diverse_rows):
        raise ValueError("paired corpora have different row counts")
    seq_len = int(architecture["seq_len"])
    canonical_tokens = experiment.shifted_supervised_token_count(
        canonical_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="canonical",
    )
    diverse_tokens = experiment.shifted_supervised_token_count(
        diverse_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="diverse_interface",
    )
    if canonical_tokens != diverse_tokens:
        raise ValueError("paired corpora have unequal supervised-token totals")
    row_count = len(canonical_rows)
    updates = epochs * ((row_count + batch_size - 1) // batch_size)

    definition = {
        "schema_version": 1,
        "kind": "reasoning_exit_interface_ab_definition",
        "status": "precommit",
        "authority": {
            "diagnostic_only": True,
            "promotion_authority": False,
            "causal_process_credit": False,
            "legacy_scale7000_role": "exclusion_only",
            "external_v1_role": "development_only",
        },
        "source": {"revision": source_revision, "clean": True},
        "base": {
            "checkpoint": bindings["checkpoint"],
            "sidecar": bindings["sidecar"],
            "tokenizer": bindings["tokenizer"],
            "training_jsonl": bindings["training_jsonl"],
            "tokenizer_manifest": bindings["tokenizer_manifest"],
            "metadata_mode": "exact_byte_bound",
            "reasoning_format": "think-v1",
            "architecture": architecture,
        },
        "datasets": {
            "canonical": {
                "jsonl": bindings["canonical"],
                "row_count": row_count,
                "shifted_supervised_tokens": canonical_tokens,
                "reasoning_format": "think-v1",
                "interface_profile": "canonical-seed-v1",
            },
            "diverse_interface": {
                "jsonl": bindings["diverse_interface"],
                "row_count": row_count,
                "shifted_supervised_tokens": diverse_tokens,
                "reasoning_format": "think-v1",
                "interface_profile": "strict-c-prototype-diversity-v1",
            },
            "semantic_source": bindings["semantic_source"],
            "pair_manifest": bindings["pair_manifest"],
            "paired_data_certificate": bindings["paired_data_certificate"],
            "legacy_exclusion": {
                **bindings["legacy_exclusion"],
                "row_count": 7000,
                "role": "exclusion_only",
            },
        },
        "experiment": {
            "seeds": [7, 11],
            "arm_orders": {
                "7": ["control", "exit", "interface", "joint"],
                "11": ["joint", "interface", "exit", "control"],
            },
            "arms": {
                "control": {
                    "dataset": "canonical",
                    "loss_profile": "ordinary-sft-v1",
                },
                "exit": {
                    "dataset": "canonical",
                    "loss_profile": "boundary-v1",
                },
                "interface": {
                    "dataset": "diverse_interface",
                    "loss_profile": "ordinary-sft-v1",
                },
                "joint": {
                    "dataset": "diverse_interface",
                    "loss_profile": "boundary-v1",
                },
            },
            "training": {
                "optimizer": "adamw-v1",
                "epochs": epochs,
                "batch_size": batch_size,
                "updates": updates,
                "learning_rate": float(learning_rate),
                "shifted_supervised_tokens_per_arm": canonical_tokens,
                "deterministic_algorithms": True,
                "all_arms_init_from_base": True,
            },
            "boundary_loss": {
                "profile": "boundary-v1",
                "multiplier": float(boundary_multiplier),
                "normalization": "sum_weighted_ce_over_sum_weights",
                "weighted_targets": [
                    "generated_close_delimiter",
                    "first_non_whitespace_answer_token",
                    "eos",
                ],
                "default_off": True,
            },
        },
        "evaluation": {
            "external_v1": {
                "certificate": bindings["external_v1_certificate"],
                "benchmark_id": "humaneval-strict-c-v1",
                "case_count": 16,
                "role": "development_only",
            },
            "fresh_external": {
                "certificate": bindings["fresh_external_certificate"],
                "role": "sealed_outcome",
                "selected_before_treatment": True,
                "disjoint_from_external_v1": True,
                "disjoint_from_training": True,
            },
            "protected_holdout": {
                "manifest": bindings["protected_holdout_manifest"],
                "role": "hard_nonregression",
            },
            "decoding": {
                "greedy": True,
                "temperature": None,
                "top_k": None,
                "max_new_tokens": max_new_tokens,
                "remaining_context_only": True,
            },
            "evaluator": {
                "reasoning_envelope": "fail_closed_single_envelope",
                "inject_close_delimiter": False,
                "compile_reasoning_body": False,
                "rewrite_prototype": False,
                "extract_later_code": False,
                "post_generation_repair": False,
                "sandbox_required": True,
                "unsafe_host_verifier": False,
            },
        },
    }
    validated = experiment.validate_definition_document(definition)
    experiment._verify_source_state(validated["source"], repo_root=repo_root)
    experiment._verify_artifacts(
        validated,
        root=repo_root,
        repo_root=repo_root,
    )
    experiment._verify_source_state(validated["source"], repo_root=repo_root)
    return validated


def definition_bytes(document: Mapping[str, Any]) -> bytes:
    validated = experiment.validate_definition_document(dict(document))
    return (
        json.dumps(
            validated,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def publish_definition(path: Path, payload: bytes) -> None:
    """Publish one immutable-looking 0400 file without overwriting anything."""
    output = Path(os.path.abspath(os.fspath(path)))
    parent = output.parent
    parent_stat = os.lstat(parent)
    if (
        not stat.S_ISDIR(parent_stat.st_mode)
        or parent.resolve(strict=True) != parent
    ):
        raise ValueError("definition parent must be a direct directory")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(output, flags, 0o400)
    identity: tuple[int, int] | None = None
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            held = os.fstat(handle.fileno())
            identity = (int(held.st_dev), int(held.st_ino))
        os.chmod(output, 0o400)
        directory_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        if identity is not None:
            try:
                current = os.lstat(output)
            except OSError:
                pass
            else:
                if (int(current.st_dev), int(current.st_ino)) == identity:
                    output.unlink()
        raise


def _output_path(value: str | os.PathLike[str], *, repo_root: Path) -> Path:
    output = Path(os.path.abspath(os.path.expanduser(os.fspath(value))))
    try:
        output.relative_to(repo_root)
    except ValueError:
        pass
    else:
        raise ValueError("experiment definition must be published outside the Git checkout")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite experiment definition: {output}")
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--training-jsonl", required=True)
    parser.add_argument("--tokenizer-manifest", required=True)
    parser.add_argument("--canonical", required=True)
    parser.add_argument("--diverse-interface", required=True)
    parser.add_argument("--semantic-source", required=True)
    parser.add_argument("--pair-manifest", required=True)
    parser.add_argument("--paired-data-certificate", required=True)
    parser.add_argument("--legacy-exclusion", required=True)
    parser.add_argument("--external-v1-certificate", required=True)
    parser.add_argument("--fresh-external-certificate", required=True)
    parser.add_argument("--protected-holdout-manifest", required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--boundary-multiplier", type=float, default=DEFAULT_BOUNDARY_MULTIPLIER
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        repo_root = Path(args.repo_root).expanduser().resolve(strict=True)
        output = _output_path(args.output, repo_root=repo_root)
        source_revision = clean_source_revision(repo_root)
        definition = build_definition(
            repo_root=repo_root,
            source_revision=source_revision,
            checkpoint=Path(args.checkpoint),
            tokenizer_path=Path(args.tokenizer),
            training_jsonl=Path(args.training_jsonl),
            tokenizer_manifest=Path(args.tokenizer_manifest),
            canonical_jsonl=Path(args.canonical),
            diverse_jsonl=Path(args.diverse_interface),
            semantic_source=Path(args.semantic_source),
            pair_manifest=Path(args.pair_manifest),
            paired_data_certificate=Path(args.paired_data_certificate),
            legacy_exclusion=Path(args.legacy_exclusion),
            external_v1_certificate=Path(args.external_v1_certificate),
            fresh_external_certificate=Path(args.fresh_external_certificate),
            protected_holdout_manifest=Path(args.protected_holdout_manifest),
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            boundary_multiplier=args.boundary_multiplier,
            max_new_tokens=args.max_new_tokens,
        )
        payload = definition_bytes(definition)
        publish_definition(output, payload)
        loaded = experiment.load_definition(output, repo_root=repo_root)
    except (FileExistsError, OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {
        "authority": "diagnostic_only",
        "definition": os.fspath(output),
        "definition_sha256": experiment.definition_sha256(loaded),
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "row_count": loaded["datasets"]["canonical"]["row_count"],
        "shifted_supervised_tokens_per_arm": loaded["experiment"]["training"][
            "shifted_supervised_tokens_per_arm"
        ],
        "source_revision": loaded["source"]["revision"],
        "updates_per_arm": loaded["experiment"]["training"]["updates"],
        "verified": True,
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
