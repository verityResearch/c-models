#!/usr/bin/env python3
"""Train one full protected-free English-judge QLoRA role."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import run_english_judge_qlora_fit_probe as fit  # noqa: E402


SCHEMA = "english-judge-qlora-training-v1"
RUN_CONFIG_SCHEMA = "english-judge-qlora-run-config-v1"
BALANCED_RUN_CONFIG_SCHEMA = "english-judge-qlora-run-config-v2"
CHECKPOINT_SCHEMA = "english-judge-qlora-checkpoint-v1"
COMPLETION_SCHEMA = "english-judge-qlora-completion-v1"
SEMANTIC_ROLE = fit.SEMANTIC_ROLE
THOUGHT_ROLE = fit.THOUGHT_ROLE
ROLES = fit.ROLES
AUTHORITY_FIELDS = (
    "training_run_authority",
    "historical_execution_authority",
    "judge_authority",
    "model_authority",
    "certificate_authority",
    "capability_authority",
    "promotion_authority",
)
QLORA_CONTRACT = {
    "quantization": "nf4",
    "double_quantization": True,
    "compute_dtype": "bfloat16",
    "target_modules": list(fit.TARGET_MODULES),
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "use_rslora": True,
}
_CHECKPOINT_NAME = re.compile(r"checkpoint-([1-9][0-9]*)\Z")
GROUP_BY_LENGTH = "group_by_length"
STRATUM_ROUND_ROBIN = "stratum_round_robin"
TRAIN_SAMPLING_STRATEGIES = (GROUP_BY_LENGTH, STRATUM_ROUND_ROBIN)
STRATUM_ORDER_SCHEMA = "english-judge-stratum-round-robin-v1"
EVALUATION_STRATEGY = "epoch"
TERMINAL_EVALUATION_SOURCE = "terminal_epoch_log_v1"


def _canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        return (json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n").encode("utf-8")
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require_sha256(value: Any, label: str) -> str:
    return fit._require_sha256(value, label)


def _file_binding(path: Path) -> dict[str, Any]:
    return fit._file_binding(path)


def _write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    data = _canonical_bytes(value, pretty=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_self_digested_json(
    path: Path, body: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = {**body, "manifest_sha256": fit.canonical_sha256(body)}
    _write_json_exclusive(path, manifest)
    return manifest


def _inventory(
    root: Path,
    *,
    excluded_relative_paths: frozenset[str] = frozenset(),
    require_immutable: bool,
) -> list[dict[str, Any]]:
    inventory = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        status = path.lstat()
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(f"artifact tree contains a symlink: {relative}")
        if stat.S_ISDIR(status.st_mode):
            continue
        if relative in excluded_relative_paths:
            continue
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise ValueError(
                f"artifact is not a singly-linked regular file: {relative}")
        if require_immutable and stat.S_IMODE(status.st_mode) != 0o444:
            raise ValueError(f"artifact must have mode 0444: {relative}")
        inventory.append({"path": relative, **_file_binding(path)})
    if not inventory:
        raise ValueError("artifact inventory is empty")
    return inventory


def _require_immutable_tree(root: Path, label: str) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"{label} must be a real directory")
    for path in [root, *root.rglob("*")]:
        status = path.lstat()
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(f"{label} contains a symlink: {path}")
        if stat.S_ISDIR(status.st_mode):
            if stat.S_IMODE(status.st_mode) != 0o555:
                raise ValueError(f"{label} directory must have mode 0555: {path}")
        elif (
            not stat.S_ISREG(status.st_mode)
            or status.st_nlink != 1
            or stat.S_IMODE(status.st_mode) != 0o444
        ):
            raise ValueError(
                f"{label} file must be singly linked with mode 0444: {path}")


def _finite_values(value: Any, label: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _finite_values(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_values(item, f"{label}[{index}]")


def validate_fit_probe_packet(
    fit_probe_dir: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    role: str,
    base_repository: str,
    base_revision: str,
    corpus_binding: Mapping[str, Any],
    eval_modulus: int,
    max_seq_length: int,
    corpus_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replay an immutable successful fit packet before full training."""
    _require_sha256(expected_manifest_sha256, "fit-probe manifest digest")
    supplied_root = Path(fit_probe_dir)
    if supplied_root.is_symlink():
        raise ValueError("fit-probe directory must not be a symlink")
    root = supplied_root.resolve()
    _require_immutable_tree(root, "fit-probe packet")
    manifest_path = root / "manifest.json"
    fit._require_immutable_file(manifest_path, "fit-probe manifest")
    manifest_value, manifest_file = fit.read_regular_json_binding(manifest_path)
    if not isinstance(manifest_value, Mapping):
        raise ValueError("fit-probe manifest must be an object")
    manifest = dict(manifest_value)
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    observed_digest = manifest.get("manifest_sha256")
    if observed_digest != fit.canonical_sha256(body):
        raise ValueError("fit-probe manifest self-digest mismatch")
    if observed_digest != expected_manifest_sha256:
        raise ValueError("fit-probe manifest digest is not the requested digest")
    if (
        manifest.get("schema") != fit.SCHEMA
        or manifest.get("mode") != "bounded_fit_probe"
        or manifest.get("role") != role
        or manifest.get("non_authoritative") is not True
    ):
        raise ValueError("fit-probe identity or mode is invalid")
    for key in AUTHORITY_FIELDS:
        if manifest.get(key) is not False:
            raise ValueError(f"fit-probe {key} must be false")
    for key in ("protected_fixture_consumed", "scored_failure_rows_consumed"):
        if manifest.get(key) is not False:
            raise ValueError(f"fit-probe {key} must be false")
    if manifest.get("source_corpus") != dict(corpus_binding):
        raise ValueError("fit-probe source corpus binding drifted")
    split = manifest.get("source_split")
    if (
        not isinstance(split, Mapping)
        or split.get("modulus") != eval_modulus
        or split.get("evaluation_residue") != 0
    ):
        raise ValueError("fit-probe source split drifted")
    base = manifest.get("base_model")
    if (
        not isinstance(base, Mapping)
        or base.get("repository") != base_repository
        or base.get("revision") != base_revision
    ):
        raise ValueError("fit-probe base model drifted")
    tokenizer = manifest.get("tokenizer")
    if (
        not isinstance(tokenizer, Mapping)
        or tokenizer.get("max_seq_length") != max_seq_length
        or tokenizer.get("assistant_prefix_masked") is not True
        or tokenizer.get("assistant_target_exact") is not True
        or tokenizer.get("truncation_allowed") is not False
    ):
        raise ValueError("fit-probe tokenizer contract drifted")
    if corpus_records is not None:
        expected_replay = tokenizer.get("saved_replay")
        if not isinstance(expected_replay, Mapping):
            raise ValueError(
                "fit-probe lacks required saved-tokenizer replay evidence")
        observed_replay = fit.replay_saved_tokenizer(
            root / "tokenizer", corpus_records, max_seq_length)
        if dict(expected_replay) != observed_replay:
            raise ValueError("fit-probe saved-tokenizer replay drifted")
    selection = manifest.get("selection")
    full_corpus = (
        selection.get("full_corpus")
        if isinstance(selection, Mapping) else None)
    if (
        not isinstance(full_corpus, Mapping)
        or full_corpus.get("records") != corpus_binding["corpus"]["records"]
        or not isinstance(full_corpus.get("sequence_tokens_max"), int)
        or full_corpus["sequence_tokens_max"] > max_seq_length
    ):
        raise ValueError("fit-probe full-corpus tokenization evidence drifted")
    qlora = manifest.get("qlora")
    if not isinstance(qlora, Mapping):
        raise ValueError("fit-probe QLoRA contract is missing")
    for key, expected in QLORA_CONTRACT.items():
        if qlora.get(key) != expected:
            raise ValueError(f"fit-probe QLoRA {key} drifted")
    training = manifest.get("training")
    if not isinstance(training, Mapping) or not isinstance(
            training.get("max_steps"), int) or training["max_steps"] < 1:
        raise ValueError("fit-probe training evidence is invalid")
    for key, loss_key in (
        ("train_metrics", "train_loss"),
        ("evaluation_metrics", "eval_loss"),
    ):
        metrics = training.get(key)
        if (
            not isinstance(metrics, Mapping)
            or not isinstance(metrics.get(loss_key), (int, float))
            or not math.isfinite(float(metrics[loss_key]))
        ):
            raise ValueError(f"fit-probe {key} lacks a finite {loss_key}")
    _finite_values(training, "fit-probe training evidence")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping) or runtime.get(
            "visible_gpu_count") != 1:
        raise ValueError("fit-probe visible-GPU contract drifted")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("fit-probe artifact binding is missing")
    observed_inventory = _inventory(
        root,
        excluded_relative_paths=frozenset({"manifest.json"}),
        require_immutable=True,
    )
    if observed_inventory != artifacts.get("files"):
        raise ValueError("fit-probe artifact inventory drifted")
    if artifacts.get("files_sha256") != fit.canonical_sha256(
            observed_inventory):
        raise ValueError("fit-probe artifact-list digest drifted")
    return {
        "schema": fit.SCHEMA,
        "path": str(root),
        "manifest_file": manifest_file,
        "manifest_sha256": observed_digest,
        "implementation": manifest.get("implementation"),
        "base_model": dict(base),
        "qlora": dict(qlora),
        "runtime": dict(runtime),
        "artifacts": dict(artifacts),
        "authority": False,
    }


def initialize_or_validate_work_directory(
    work_dir: str | os.PathLike[str],
    run_config: Mapping[str, Any],
    *,
    resume: bool,
) -> dict[str, Any]:
    """Create a private work root or replay its exact immutable run config."""
    supplied = Path(work_dir)
    if supplied.is_symlink():
        raise ValueError("work directory must not be a symlink")
    root = supplied.resolve()
    config_path = root / "run-config.json"
    expected_bytes = _canonical_bytes(run_config, pretty=True)
    if not resume:
        if os.path.lexists(root):
            raise FileExistsError(f"work directory already exists: {root}")
        root.mkdir(parents=True, mode=0o700)
        os.chmod(root, 0o700)
        (root / "trainer").mkdir(mode=0o700)
        _write_json_exclusive(config_path, run_config)
        os.chmod(config_path, 0o444)
    else:
        if not root.is_dir() or root.is_symlink():
            raise ValueError("resume work directory must be a real directory")
        if stat.S_IMODE(root.stat().st_mode) != 0o700:
            raise ValueError("resume work directory must have mode 0700")
        fit._require_immutable_file(config_path, "resume run config")
        if config_path.read_bytes() != expected_bytes:
            raise ValueError("resume run config drifted")
        trainer_dir = root / "trainer"
        if trainer_dir.is_symlink() or not trainer_dir.is_dir():
            raise ValueError("resume trainer directory must be a real directory")
    return _file_binding(config_path)


def _checkpoint_step(path: Path) -> int:
    match = _CHECKPOINT_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError("checkpoint directory name must be checkpoint-<step>")
    return int(match.group(1))


def seal_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    *,
    run_config_sha256: str,
    global_step: int,
) -> dict[str, Any]:
    """Seal one Trainer checkpoint with an exact immutable file inventory."""
    _require_sha256(run_config_sha256, "run-config digest")
    supplied = Path(checkpoint_dir)
    if supplied.is_symlink():
        raise ValueError("checkpoint directory must not be a symlink")
    root = supplied.resolve()
    if not root.is_dir():
        raise ValueError("checkpoint directory must exist")
    if _checkpoint_step(root) != global_step:
        raise ValueError("checkpoint name and global step disagree")
    manifest_path = root / "checkpoint-manifest.json"
    if os.path.lexists(manifest_path):
        raise FileExistsError("checkpoint manifest already exists")
    state_path = root / "trainer_state.json"
    state_value, _state_binding = fit.read_regular_json_binding(state_path)
    if not isinstance(state_value, Mapping) or state_value.get(
            "global_step") != global_step:
        raise ValueError("checkpoint trainer state has the wrong global step")
    files = _inventory(root, require_immutable=False)
    body = {
        "schema": CHECKPOINT_SCHEMA,
        "run_config_sha256": run_config_sha256,
        "global_step": global_step,
        "files": files,
        "files_sha256": fit.canonical_sha256(files),
        "historical_execution_authority": False,
        "training_run_authority": False,
        "model_authority": False,
    }
    manifest = _write_self_digested_json(manifest_path, body)
    for path in root.rglob("*"):
        if path.is_file():
            os.chmod(path, 0o444)
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return manifest


def validate_resume_checkpoint(
    trainer_dir: str | os.PathLike[str],
    checkpoint_dir: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    run_config_sha256: str,
) -> dict[str, Any]:
    """Replay one exact sealed direct-child checkpoint before Trainer load."""
    _require_sha256(expected_manifest_sha256, "checkpoint manifest digest")
    _require_sha256(run_config_sha256, "run-config digest")
    trainer = Path(trainer_dir).resolve()
    supplied = Path(checkpoint_dir)
    if supplied.is_symlink():
        raise ValueError("resume checkpoint must not be a symlink")
    checkpoint = supplied.resolve()
    if checkpoint.parent != trainer:
        raise ValueError("resume checkpoint must be a direct child of trainer")
    if not checkpoint.is_dir():
        raise ValueError("resume checkpoint directory does not exist")
    step = _checkpoint_step(checkpoint)
    manifest_path = checkpoint / "checkpoint-manifest.json"
    fit._require_immutable_file(manifest_path, "checkpoint manifest")
    manifest_value, manifest_file = fit.read_regular_json_binding(manifest_path)
    if not isinstance(manifest_value, Mapping):
        raise ValueError("checkpoint manifest must be an object")
    manifest = dict(manifest_value)
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != fit.canonical_sha256(body):
        raise ValueError("checkpoint manifest self-digest mismatch")
    if manifest.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("checkpoint manifest is not the requested digest")
    if (
        manifest.get("schema") != CHECKPOINT_SCHEMA
        or manifest.get("global_step") != step
        or manifest.get("run_config_sha256") != run_config_sha256
    ):
        raise ValueError("checkpoint identity drifted")
    for key in (
        "historical_execution_authority",
        "training_run_authority",
        "model_authority",
    ):
        if manifest.get(key) is not False:
            raise ValueError(f"checkpoint {key} must be false")
    observed_files = _inventory(
        checkpoint,
        excluded_relative_paths=frozenset({"checkpoint-manifest.json"}),
        require_immutable=True,
    )
    if observed_files != manifest.get("files"):
        raise ValueError("checkpoint inventory drifted")
    if manifest.get("files_sha256") != fit.canonical_sha256(observed_files):
        raise ValueError("checkpoint file-list digest drifted")
    state_value, _state_binding = fit.read_regular_json_binding(
        checkpoint / "trainer_state.json")
    if not isinstance(state_value, Mapping) or state_value.get(
            "global_step") != step:
        raise ValueError("checkpoint trainer state drifted")
    return {
        "path": str(checkpoint),
        "global_step": step,
        "manifest_file": manifest_file,
        "manifest_sha256": manifest["manifest_sha256"],
        "files_sha256": manifest["files_sha256"],
        "authority": False,
    }


def expected_optimizer_updates(
    training_records: int,
    gradient_accumulation_steps: int,
    epochs: int,
) -> int:
    """Return single-GPU batch-one updates with final partial accumulation."""
    if training_records < 1 or gradient_accumulation_steps < 1 or epochs < 1:
        raise ValueError("optimizer-update geometry must be positive")
    return math.ceil(training_records / gradient_accumulation_steps) * epochs


def stratum_round_robin_order(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    gradient_accumulation_steps: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a deterministic order balanced within every optimizer group."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("stratum-round-robin seed must be nonnegative")
    if (
        isinstance(gradient_accumulation_steps, bool)
        or not isinstance(gradient_accumulation_steps, int)
        or gradient_accumulation_steps < 1
    ):
        raise ValueError("gradient accumulation must be positive")
    grouped: dict[str, list[dict[str, Any]]] = {}
    identifiers: set[str] = set()
    for index, value in enumerate(records):
        record = dict(value)
        stratum = record.get("stratum")
        record_id = record.get("record_id")
        if not isinstance(stratum, str) or not stratum:
            raise ValueError(f"training record {index} stratum is invalid")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"training record {index} record ID is invalid")
        if record_id in identifiers:
            raise ValueError("training record IDs are not unique")
        identifiers.add(record_id)
        grouped.setdefault(stratum, []).append(record)
    strata = sorted(grouped)
    if len(strata) < 2:
        raise ValueError("stratum round robin requires at least two strata")
    counts = {len(grouped[stratum]) for stratum in strata}
    if len(counts) != 1:
        raise ValueError("stratum round robin requires equal stratum counts")
    records_per_stratum = counts.pop()
    if records_per_stratum < 1:
        raise ValueError("stratum round robin requires nonempty strata")
    if gradient_accumulation_steps % len(strata) != 0:
        raise ValueError(
            "gradient accumulation must be a multiple of the stratum count")

    for stratum in strata:
        grouped[stratum].sort(key=lambda record: (
            hashlib.sha256(
                f"{STRATUM_ORDER_SCHEMA}\0{seed}\0{stratum}\0"
                f"{record['record_id']}".encode("utf-8")
            ).hexdigest(),
            str(record["record_id"]),
        ))
    ordered = [
        grouped[stratum][offset]
        for offset in range(records_per_stratum)
        for stratum in strata
    ]
    optimizer_groups = [
        ordered[index:index + gradient_accumulation_steps]
        for index in range(0, len(ordered), gradient_accumulation_steps)
    ]
    expected_per_stratum = gradient_accumulation_steps // len(strata)
    for group in optimizer_groups:
        counts_by_stratum = {
            stratum: sum(record["stratum"] == stratum for record in group)
            for stratum in strata
        }
        if set(counts_by_stratum.values()) != {expected_per_stratum}:
            raise ValueError("optimizer group is not exactly stratum balanced")
    return ordered, {
        "schema": STRATUM_ORDER_SCHEMA,
        "strategy": STRATUM_ROUND_ROBIN,
        "seed": seed,
        "strata": strata,
        "records_per_stratum": records_per_stratum,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "optimizer_groups": len(optimizer_groups),
        "dataset_record_ids_sha256": fit.canonical_sha256([
            record["record_id"] for record in ordered
        ]),
        "optimizer_group_strata_sha256": fit.canonical_sha256([
            [record["stratum"] for record in group]
            for group in optimizer_groups
        ]),
    }


def _outside_repository(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).resolve()
    if resolved == REPO_ROOT or resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"{label} must remain outside the Git checkout")
    return resolved


def _run_config(
    args: argparse.Namespace,
    *,
    git_identity: Mapping[str, str],
    package_versions: Mapping[str, str],
    corpus_binding: Mapping[str, Any],
    fit_binding: Mapping[str, Any],
    base_binding: Mapping[str, Any],
    split_binding: Mapping[str, Any],
    tokenized: Sequence[Mapping[str, Any]],
    training_records: Sequence[Mapping[str, Any]],
    evaluation_records: Sequence[Mapping[str, Any]],
    sampling_binding: Mapping[str, Any] | None,
) -> dict[str, Any]:
    updates = expected_optimizer_updates(
        len(training_records), args.gradient_accumulation_steps, args.epochs)
    balanced = args.train_sampling_strategy == STRATUM_ROUND_ROBIN
    if balanced != (sampling_binding is not None):
        raise ValueError("training sampling binding posture is inconsistent")
    selection = {
        "training_record_ids_sha256": fit.canonical_sha256(sorted(
            record["record_id"] for record in training_records)),
        "evaluation_record_ids_sha256": fit.canonical_sha256(sorted(
            record["record_id"] for record in evaluation_records)),
        "training": fit.tokenization_summary(training_records),
        "evaluation": fit.tokenization_summary(evaluation_records),
        "full_corpus": fit.tokenization_summary(tokenized),
    }
    if sampling_binding is not None:
        selection["sampling"] = dict(sampling_binding)
    training = {
        "seed": args.seed,
        "epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "expected_optimizer_updates": updates,
        "learning_rate": args.learning_rate,
        "optimizer": "adamw_torch_fused",
        "scheduler": "constant",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "logging_steps": args.logging_steps,
        "train_sampling_strategy": args.train_sampling_strategy,
        "evaluation_strategy": EVALUATION_STRATEGY,
        "evaluation_metrics_source": TERMINAL_EVALUATION_SOURCE,
        "gradient_checkpointing": True,
        "gradient_checkpointing_use_reentrant": False,
        "bf16": True,
        "tf32": True,
        "auto_find_batch_size": False,
        "full_kernel_determinism": False,
    }
    if balanced:
        training["trainer_sampling_strategy"] = "sequential"
    return {
        "schema": (
            BALANCED_RUN_CONFIG_SCHEMA if balanced else RUN_CONFIG_SCHEMA),
        "implementation": {
            **dict(git_identity),
            "training_script": {
                "path": "scripts/run_english_judge_qlora_training.py",
                **_file_binding(Path(__file__).resolve()),
            },
            "fit_script": {
                "path": "scripts/run_english_judge_qlora_fit_probe.py",
                **_file_binding(Path(fit.__file__).resolve()),
            },
            "requirements": {
                "path": "scripts/requirements-english-judge-training.txt",
                **_file_binding(
                    SCRIPTS_ROOT / "requirements-english-judge-training.txt"),
            },
        },
        "role": args.role,
        "source_corpus": dict(corpus_binding),
        "fit_probe": dict(fit_binding),
        "base_model": dict(base_binding),
        "source_split": dict(split_binding),
        "selection": selection,
        "tokenizer": {
            "max_seq_length": args.max_seq_length,
            "assistant_prefix_masked": True,
            "assistant_target_exact": True,
            "assistant_boundary_policy": (
                "label_first_token_overlapping_target_v1"),
            "truncation_allowed": False,
        },
        "qlora": dict(QLORA_CONTRACT),
        "training": training,
        "runtime": {
            "packages": dict(package_versions),
            "visible_gpu_count_required": 1,
        },
        "work_dir": str(Path(args.work_dir).resolve()),
        "output_dir": str(Path(args.output_dir).resolve()),
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **{key: False for key in AUTHORITY_FIELDS},
    }


def prepare_training_selection(
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any] | None,
]:
    """Tokenize, split, and apply the configured dataset-order contract."""
    tokenized = fit.tokenize_records(
        tokenizer, records, args.max_seq_length)
    training_records, evaluation_records, split_binding = (
        fit.split_source_disjoint(tokenized, args.role, args.eval_modulus))
    sampling_binding = None
    if args.train_sampling_strategy == STRATUM_ROUND_ROBIN:
        training_records, sampling_binding = stratum_round_robin_order(
            training_records,
            seed=args.seed,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
    return (
        tokenized,
        training_records,
        evaluation_records,
        split_binding,
        sampling_binding,
    )


def validate_only_summary(
    args: argparse.Namespace,
    *,
    tokenized: Sequence[Mapping[str, Any]],
    training_records: Sequence[Mapping[str, Any]],
    evaluation_records: Sequence[Mapping[str, Any]],
    split_binding: Mapping[str, Any],
    sampling_binding: Mapping[str, Any] | None,
    fit_binding: Mapping[str, Any],
    base_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the exact protected-free preflight summary."""
    balanced = args.train_sampling_strategy == STRATUM_ROUND_ROBIN
    if balanced != (sampling_binding is not None):
        raise ValueError("validation sampling binding posture is inconsistent")
    selection = {
        "training_record_ids_sha256": fit.canonical_sha256(sorted(
            record["record_id"] for record in training_records)),
        "evaluation_record_ids_sha256": fit.canonical_sha256(sorted(
            record["record_id"] for record in evaluation_records)),
        "training": fit.tokenization_summary(training_records),
        "evaluation": fit.tokenization_summary(evaluation_records),
        "full_corpus": fit.tokenization_summary(tokenized),
    }
    if sampling_binding is not None:
        selection["sampling"] = dict(sampling_binding)
    return {
        "schema": (
            BALANCED_RUN_CONFIG_SCHEMA if balanced else RUN_CONFIG_SCHEMA),
        "role": args.role,
        "corpus_records": len(tokenized),
        "training_records": len(training_records),
        "evaluation_records": len(evaluation_records),
        "source_split": dict(split_binding),
        "selection": selection,
        "fit_probe_manifest_sha256": fit_binding["manifest_sha256"],
        "base_model": {
            key: base_binding[key]
            for key in ("repository", "revision", "files_sha256", "total_bytes")
        },
        "training": {
            "seed": args.seed,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": args.learning_rate,
            "train_sampling_strategy": args.train_sampling_strategy,
            "evaluation_strategy": EVALUATION_STRATEGY,
            "evaluation_metrics_source": TERMINAL_EVALUATION_SOURCE,
            "trainer_sampling_strategy": (
                "sequential" if balanced else "group_by_length"),
        },
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        "training_run_authority": False,
    }


def _checkpoint_callback(run_config_sha256: str) -> Any:
    from transformers import TrainerCallback

    class _SealCheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):  # noqa: ANN001
            output_dir = args.output_dir
            if not isinstance(output_dir, str) or not output_dir:
                raise ValueError("checkpoint callback needs a nonempty output_dir")
            checkpoint = Path(output_dir) / f"checkpoint-{state.global_step}"
            seal_checkpoint(
                checkpoint,
                run_config_sha256=run_config_sha256,
                global_step=int(state.global_step),
            )
            manifest = json.loads(
                (checkpoint / "checkpoint-manifest.json").read_text("utf-8"))
            print(
                f"sealed checkpoint {checkpoint} "
                f"({manifest['manifest_sha256']})",
                flush=True,
            )
            return control

    return _SealCheckpointCallback()


def _safe_trainer_state(state: Any) -> dict[str, Any]:
    return {
        "global_step": int(state.global_step),
        "epoch": fit._json_value(state.epoch),
        "max_steps": int(state.max_steps),
        "num_train_epochs": int(state.num_train_epochs),
        "log_history": fit._json_value(list(state.log_history)),
        "best_model_checkpoint": state.best_model_checkpoint,
        "best_metric": fit._json_value(state.best_metric),
        "total_flos": fit._json_value(state.total_flos),
    }


def _terminal_epoch_evaluation_metrics(
    state: Any, *, expected_global_step: int,
) -> dict[str, Any]:
    """Extract the one terminal epoch evaluation already run by Trainer."""
    history = list(state.log_history)
    if any(not isinstance(item, Mapping) for item in history):
        raise ValueError("trainer log history contains a non-object entry")
    terminal = [
        item for item in history
        if item.get("step") == expected_global_step and "eval_loss" in item
    ]
    if len(terminal) != 1:
        raise ValueError(
            "trainer must record exactly one terminal epoch evaluation")
    metrics = {
        key: fit._json_value(value)
        for key, value in terminal[0].items()
        if key != "step"
    }
    loss = metrics.get("eval_loss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) \
            or not math.isfinite(float(loss)):
        raise ValueError("terminal epoch evaluation lacks a finite eval_loss")
    return metrics


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run full one-role training and publish a non-authoritative packet."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if torch.cuda.device_count() != 1:
        raise ValueError(
            "full training requires exactly one visible CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("visible CUDA GPU does not support bfloat16")
    package_versions = fit.validate_package_versions()
    git_identity = fit._git_identity()
    records, corpus_binding = fit.load_bound_corpus(
        args.corpus_dir, args.role)
    fit_binding = validate_fit_probe_packet(
        args.fit_probe_dir,
        expected_manifest_sha256=args.fit_probe_manifest_sha256,
        role=args.role,
        base_repository=args.base_repository,
        base_revision=args.base_revision,
        corpus_binding=corpus_binding,
        eval_modulus=args.eval_modulus,
        max_seq_length=args.max_seq_length,
        corpus_records=records,
    )
    output = Path(args.output_dir).resolve()
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    snapshot, base_binding = fit.acquire_model_snapshot(
        args.base_repository,
        args.base_revision,
        Path(args.model_cache_dir).resolve(),
        local_files_only=args.local_files_only,
    )
    fit_base = fit_binding["base_model"]
    for key in ("repository", "revision", "files_sha256", "total_bytes"):
        if base_binding.get(key) != fit_base.get(key):
            raise ValueError(f"base snapshot {key} drifted from fit probe")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("base tokenizer has no chat template")
    original_pad_token_id = tokenizer.pad_token_id
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("base tokenizer has neither pad nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    (
        tokenized,
        training_records,
        evaluation_records,
        split_binding,
        sampling_binding,
    ) = prepare_training_selection(tokenizer, records, args)
    run_config = _run_config(
        args,
        git_identity=git_identity,
        package_versions=package_versions,
        corpus_binding=corpus_binding,
        fit_binding=fit_binding,
        base_binding=base_binding,
        split_binding=split_binding,
        tokenized=tokenized,
        training_records=training_records,
        evaluation_records=evaluation_records,
        sampling_binding=sampling_binding,
    )
    run_config_sha256 = fit.canonical_sha256(run_config)
    resume = args.resume_checkpoint is not None
    run_config_file = initialize_or_validate_work_directory(
        args.work_dir, run_config, resume=resume)
    trainer_dir = Path(args.work_dir).resolve() / "trainer"
    completion_path = Path(args.work_dir).resolve() / "completion.json"
    if os.path.lexists(completion_path):
        raise FileExistsError(
            "work directory already records a completed training run")
    resume_binding = None
    if resume:
        resume_binding = validate_resume_checkpoint(
            trainer_dir,
            args.resume_checkpoint,
            expected_manifest_sha256=(
                args.resume_checkpoint_manifest_sha256),
            run_config_sha256=run_config_sha256,
        )
    print(
        f"full training plan: role={args.role} "
        f"train={len(training_records)} eval={len(evaluation_records)} "
        f"updates={run_config['training']['expected_optimizer_updates']}",
        flush=True,
    )
    set_seed(args.seed)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        base_model_name_or_path=args.base_repository,
        revision=args.base_revision,
        r=QLORA_CONTRACT["rank"],
        lora_alpha=QLORA_CONTRACT["alpha"],
        lora_dropout=QLORA_CONTRACT["dropout"],
        target_modules=list(fit.TARGET_MODULES),
        bias="none",
        use_rslora=True,
    )
    model = get_peft_model(model, lora_config)
    active_config = model.peft_config["default"]
    active_config.base_model_name_or_path = args.base_repository
    active_config.revision = args.base_revision
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    if trainable_parameters < 1 or trainable_parameters >= total_parameters:
        raise ValueError("QLoRA trainable parameter boundary is invalid")
    training_args = TrainingArguments(
        output_dir=str(trainer_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=float(args.epochs),
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=0,
        optim="adamw_torch_fused",
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to="none",
        eval_strategy=EVALUATION_STRATEGY,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],
        average_tokens_across_devices=False,
        train_sampling_strategy=(
            "sequential"
            if args.train_sampling_strategy == STRATUM_ROUND_ROBIN
            else "group_by_length"
        ),
        auto_find_batch_size=False,
    )
    collator = lambda features: fit.collate_tokenized(  # noqa: E731
        features, int(tokenizer.pad_token_id))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=fit._RecordDataset(training_records),
        eval_dataset=fit._RecordDataset(evaluation_records),
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[_checkpoint_callback(run_config_sha256)],
    )
    try:
        train_result = trainer.train(
            resume_from_checkpoint=(
                str(args.resume_checkpoint) if resume else None))
        expected_updates = run_config["training"][
            "expected_optimizer_updates"]
        if int(trainer.state.global_step) != expected_updates:
            raise ValueError(
                "trainer global step does not match the run-config geometry")
        evaluation_metrics = _terminal_epoch_evaluation_metrics(
            trainer.state, expected_global_step=expected_updates)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(
            "CUDA OOM: full training failed closed; no output was published",
            file=sys.stderr,
            flush=True,
        )
        raise
    train_metrics = fit._json_value(train_result.metrics)
    evaluation_metrics = fit._json_value(evaluation_metrics)
    for label, metrics in (
        ("training", train_metrics),
        ("evaluation", evaluation_metrics),
    ):
        losses = [value for key, value in metrics.items()
                  if "loss" in key and isinstance(value, (int, float))]
        if not losses or not all(math.isfinite(float(value)) for value in losses):
            raise ValueError(f"{label} metrics lack a finite loss")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output.name}.", dir=output.parent))
    print(f"training output staging directory: {staging}", flush=True)
    try:
        adapter_dir = staging / "adapter"
        tokenizer_dir = staging / "tokenizer"
        evidence_dir = staging / "evidence"
        evidence_dir.mkdir()
        active_config.base_model_name_or_path = args.base_repository
        active_config.revision = args.base_revision
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        saved_tokenizer_replay = fit.save_snapshot_tokenizer(
            snapshot,
            tokenizer_dir,
            tokenizer=tokenizer,
            records=records,
            expected_tokenized=tokenized,
            max_seq_length=args.max_seq_length,
        )
        adapter_config_path = adapter_dir / "adapter_config.json"
        adapter_config = json.loads(adapter_config_path.read_text("utf-8"))
        if adapter_config.get("base_model_name_or_path") != args.base_repository:
            raise ValueError("saved adapter base repository drifted")
        if adapter_config.get("revision") != args.base_revision:
            raise ValueError("saved adapter base revision drifted")
        _write_json_exclusive(evidence_dir / "run-config.json", run_config)
        trainer_state = _safe_trainer_state(trainer.state)
        _write_json_exclusive(
            evidence_dir / "trainer-state.json", trainer_state)
        if resume_binding is not None:
            _write_json_exclusive(
                evidence_dir / "resume-checkpoint.json", resume_binding)
        artifacts = _inventory(staging, require_immutable=False)
        gpu = torch.cuda.get_device_properties(0)
        body = {
            "schema": SCHEMA,
            "non_authoritative": True,
            "role": args.role,
            "mode": "full_role_qlora_training",
            "implementation": run_config["implementation"],
            "run_config": {
                "sha256": run_config_sha256,
                "file": {
                    "path": "evidence/run-config.json",
                    **_file_binding(evidence_dir / "run-config.json"),
                },
                "work_file": run_config_file,
            },
            "source_corpus": corpus_binding,
            "fit_probe": fit_binding,
            "base_model": base_binding,
            "source_split": split_binding,
            "selection": run_config["selection"],
            "tokenizer": {
                **run_config["tokenizer"],
                "class": type(tokenizer).__name__,
                "chat_template_sha256": _sha256_bytes(
                    tokenizer.chat_template.encode("utf-8")),
                "original_pad_token_id": original_pad_token_id,
                "effective_pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "saved_replay": saved_tokenizer_replay,
            },
            "qlora": {
                **QLORA_CONTRACT,
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
            },
            "training": {
                **run_config["training"],
                "resumed": resume_binding is not None,
                "resume_checkpoint": resume_binding,
                "train_metrics": train_metrics,
                "evaluation_metrics": evaluation_metrics,
                "trainer_state": trainer_state,
            },
            "runtime": {
                "python": sys.version,
                "packages": package_versions,
                "cuda_runtime": torch.version.cuda,
                "visible_gpu_count": torch.cuda.device_count(),
                "gpu_name": gpu.name,
                "gpu_compute_capability": list(
                    torch.cuda.get_device_capability(0)),
                "gpu_total_memory": gpu.total_memory,
                "peak_allocated_memory": torch.cuda.max_memory_allocated(),
                "peak_reserved_memory": torch.cuda.max_memory_reserved(),
            },
            "artifacts": {
                "files": artifacts,
                "files_sha256": fit.canonical_sha256(artifacts),
                "adapter_config_sha256": _file_binding(
                    adapter_config_path)["sha256"],
            },
            "protected_fixture_consumed": False,
            "scored_failure_rows_consumed": False,
            **{key: False for key in AUTHORITY_FIELDS},
        }
        manifest = _write_self_digested_json(staging / "manifest.json", body)
        fit.publish_staging(staging, output)
        completion = {
            "schema": COMPLETION_SCHEMA,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "output_path": str(output),
            "output_manifest_sha256": manifest["manifest_sha256"],
            "training_run_authority": False,
            "model_authority": False,
        }
        try:
            completion["output_manifest_file"] = _file_binding(
                output / "manifest.json")
            _write_json_exclusive(completion_path, completion)
            os.chmod(completion_path, 0o444)
        except BaseException as error:
            print(
                f"warning: output published but work completion marker failed: "
                f"{error}",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"full training saved to {output} "
            f"({manifest['manifest_sha256']})",
            flush=True,
        )
        return manifest
    except BaseException:
        print(
            f"training publication failed; preserved staging at {staging}",
            file=sys.stderr,
            flush=True,
        )
        raise


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--model-cache-dir", required=True)
    parser.add_argument("--fit-probe-dir", required=True)
    parser.add_argument("--fit-probe-manifest-sha256", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-checkpoint-manifest-sha256")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--eval-modulus", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument(
        "--train-sampling-strategy",
        choices=TRAIN_SAMPLING_STRATEGIES,
        default=GROUP_BY_LENGTH,
    )
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.base_revision = fit._require_revision(args.base_revision)
        args.fit_probe_manifest_sha256 = _require_sha256(
            args.fit_probe_manifest_sha256, "fit-probe manifest digest")
    except ValueError as error:
        parser.error(str(error))
    if not args.base_repository or any(
            character.isspace() for character in args.base_repository):
        parser.error("base repository must be a nonempty repository ID")
    if not 256 <= args.max_seq_length <= 4096:
        parser.error("max sequence length must be in 256..4096")
    if not 2 <= args.eval_modulus <= 100:
        parser.error("evaluation modulus must be in 2..100")
    if not 1 <= args.epochs <= 3:
        parser.error("epochs must be in 1..3")
    if not 1 <= args.gradient_accumulation_steps <= 32:
        parser.error("gradient accumulation must be in 1..32")
    if not 0.0 < args.learning_rate <= 1e-2:
        parser.error("learning rate must be in (0, 0.01]")
    if not 1 <= args.save_steps <= 10000:
        parser.error("save steps must be in 1..10000")
    if not 1 <= args.logging_steps <= 1000:
        parser.error("logging steps must be in 1..1000")
    resume_values = (
        args.resume_checkpoint,
        args.resume_checkpoint_manifest_sha256,
    )
    if (resume_values[0] is None) != (resume_values[1] is None):
        parser.error(
            "resume checkpoint and manifest digest must be supplied together")
    if args.resume_checkpoint_manifest_sha256 is not None:
        try:
            args.resume_checkpoint_manifest_sha256 = _require_sha256(
                args.resume_checkpoint_manifest_sha256,
                "resume checkpoint manifest digest",
            )
        except ValueError as error:
            parser.error(str(error))
    try:
        work = _outside_repository(args.work_dir, "work directory")
        output = _outside_repository(args.output_dir, "output directory")
    except ValueError as error:
        parser.error(str(error))
    if (
        work == output
        or work.is_relative_to(output)
        or output.is_relative_to(work)
    ):
        parser.error("work and output directories must not contain each other")
    if os.path.lexists(Path(args.output_dir).resolve()):
        parser.error("output directory must not already exist")
    if args.resume_checkpoint is None and os.path.lexists(
            Path(args.work_dir).resolve()) and not args.validate_only:
        parser.error("work directory already exists; use an exact resume")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.validate_only:
        records, corpus_binding = fit.load_bound_corpus(
            args.corpus_dir, args.role)
        fit_binding = validate_fit_probe_packet(
            args.fit_probe_dir,
            expected_manifest_sha256=args.fit_probe_manifest_sha256,
            role=args.role,
            base_repository=args.base_repository,
            base_revision=args.base_revision,
            corpus_binding=corpus_binding,
            eval_modulus=args.eval_modulus,
            max_seq_length=args.max_seq_length,
            corpus_records=records,
        )
        snapshot, base_binding = fit.acquire_model_snapshot(
            args.base_repository,
            args.base_revision,
            Path(args.model_cache_dir).resolve(),
            local_files_only=args.local_files_only,
        )
        fit_base = fit_binding["base_model"]
        for key in ("repository", "revision", "files_sha256", "total_bytes"):
            if base_binding.get(key) != fit_base.get(key):
                raise ValueError(f"base snapshot {key} drifted from fit probe")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        if not isinstance(tokenizer.chat_template, str) \
                or not tokenizer.chat_template:
            raise ValueError("base tokenizer has no chat template")
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("base tokenizer has neither pad nor EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        selection = prepare_training_selection(tokenizer, records, args)
        print(json.dumps(validate_only_summary(
            args,
            tokenized=selection[0],
            training_records=selection[1],
            evaluation_records=selection[2],
            split_binding=selection[3],
            sampling_binding=selection[4],
            fit_binding=fit_binding,
            base_binding=base_binding,
        ), indent=2, sort_keys=True))
        return 0
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
