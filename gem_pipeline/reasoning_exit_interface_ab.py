"""Fail-closed precommit for the reasoning-exit/interface repair experiment.

The precommit is diagnostic evidence only.  It binds one fresh checkpoint,
paired training corpora, fixed factorial arms, and an evaluator that cannot
repair malformed generations.  Validation is intentionally separate from
training so treatment artifacts cannot retroactively change the experiment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Mapping


LEGACY_SCALE7000_CHECKPOINT_SHA256 = (
    "5f1c09c4c8170acd5df2c59714cc74c924332e8b851b93159542137b79e9aff2"
)
LEGACY_SCALE7000_CORPUS_SHA256 = (
    "05beafd60c042a53bccd6eb896f49be8077ba7429439dc3c0d66b3200d44a905"
)
EXTERNAL_V1_CERTIFICATE_SHA256 = (
    "4967461e5312f003ff9a30b6f42dd3050fc2b1f2064eb152569e9fbb02f0a34b"
)
PROTECTED_HOLDOUT_CERTIFICATE_SHA256 = (
    "58a37bede8f636cbc141bdfe5303fde7246f476a9a4f74653080ec7b4291ea26"
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_MAX_DEFINITION_BYTES = 1024 * 1024
_MAX_JSON_INTEGER_DIGITS = 4096

_TOP_LEVEL_KEYS = {
    "schema_version",
    "kind",
    "status",
    "authority",
    "source",
    "base",
    "datasets",
    "experiment",
    "evaluation",
}
_ARCHITECTURE_KEYS = {
    "d_model",
    "num_heads",
    "n_layers",
    "n_kv_heads",
    "seq_len",
    "rope_theta",
    "d_ff",
    "use_mla",
    "use_moe",
    "num_experts",
    "moe_top_k",
    "moe_aux_coef",
}
_ARM_TOPOLOGY = {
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
}
_ARM_ORDERS = {
    "7": ["control", "exit", "interface", "joint"],
    "11": ["joint", "interface", "exit", "control"],
}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _bounded_int(value: str) -> int:
    if len(value.lstrip("-")) > _MAX_JSON_INTEGER_DIGITS:
        raise ValueError("JSON integer exceeds bounded parser digit limit")
    return int(value)


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite JSON number {value!r}")
    return result


def _loads_strict_json(payload: str, *, source: str) -> Any:
    try:
        return json.loads(
            payload,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_bounded_int,
            parse_float=_finite_float,
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{source}: malformed JSON: {exc}") from exc


def _mapping(
    value: Any,
    *,
    label: str,
    keys: set[str],
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if set(value) != keys:
        raise ValueError(
            f"{label} keys must be exactly {sorted(keys)}; "
            f"got {sorted(value)}"
        )
    return value


def _exact(value: Any, expected: Any, *, label: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{label} must be exactly {expected!r}")


def _boolean(value: Any, *, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be boolean")
    return value


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return result


def _sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _binding(value: Any, *, label: str) -> dict[str, Any]:
    record = _mapping(
        value,
        label=label,
        keys={"path", "byte_length", "sha256"},
    )
    path = record["path"]
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"{label}.path must be a nonempty filesystem path")
    try:
        path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label}.path must be valid UTF-8") from exc
    _positive_int(record["byte_length"], label=f"{label}.byte_length")
    _sha256(record["sha256"], label=f"{label}.sha256")
    return record


def _validate_architecture(value: Any) -> dict[str, Any]:
    architecture = _mapping(
        value,
        label="base.architecture",
        keys=_ARCHITECTURE_KEYS,
    )
    for field in (
        "d_model",
        "num_heads",
        "n_layers",
        "n_kv_heads",
        "seq_len",
        "d_ff",
        "moe_top_k",
    ):
        _positive_int(architecture[field], label=f"base.architecture.{field}")
    _nonnegative_int(
        architecture["num_experts"],
        label="base.architecture.num_experts",
    )
    _positive_float(
        architecture["rope_theta"], label="base.architecture.rope_theta"
    )
    moe_aux = architecture["moe_aux_coef"]
    if (
        isinstance(moe_aux, bool)
        or not isinstance(moe_aux, (int, float))
        or not math.isfinite(float(moe_aux))
        or float(moe_aux) < 0
    ):
        raise ValueError("base.architecture.moe_aux_coef must be finite and >= 0")
    use_mla = _boolean(
        architecture["use_mla"], label="base.architecture.use_mla"
    )
    use_moe = _boolean(
        architecture["use_moe"], label="base.architecture.use_moe"
    )
    if architecture["d_model"] % architecture["num_heads"]:
        raise ValueError("base.architecture d_model must divide evenly by num_heads")
    if (architecture["d_model"] // architecture["num_heads"]) % 2:
        raise ValueError("base.architecture attention head dimension must be even")
    if architecture["num_heads"] % architecture["n_kv_heads"]:
        raise ValueError("base.architecture num_heads must divide by n_kv_heads")
    if use_mla and architecture["n_kv_heads"] != architecture["num_heads"]:
        raise ValueError("base.architecture MLA requires n_kv_heads == num_heads")
    if use_moe:
        if architecture["num_experts"] < 2:
            raise ValueError("base.architecture MoE requires at least two experts")
        if architecture["moe_top_k"] > architecture["num_experts"]:
            raise ValueError("base.architecture moe_top_k exceeds num_experts")
    elif architecture["num_experts"] != 0:
        raise ValueError("base.architecture num_experts must be zero without MoE")
    return architecture


def _validate_dataset(value: Any, *, label: str, profile: str) -> dict[str, Any]:
    dataset = _mapping(
        value,
        label=label,
        keys={
            "jsonl",
            "row_count",
            "shifted_supervised_tokens",
            "reasoning_format",
            "interface_profile",
        },
    )
    _binding(dataset["jsonl"], label=f"{label}.jsonl")
    _positive_int(dataset["row_count"], label=f"{label}.row_count")
    _positive_int(
        dataset["shifted_supervised_tokens"],
        label=f"{label}.shifted_supervised_tokens",
    )
    _exact(dataset["reasoning_format"], "think-v1", label=f"{label}.reasoning_format")
    _exact(dataset["interface_profile"], profile, label=f"{label}.interface_profile")
    return dataset


def validate_definition_document(document: Any) -> dict[str, Any]:
    """Validate and detach one exact experiment-definition document."""
    definition = copy.deepcopy(
        _mapping(document, label="definition", keys=_TOP_LEVEL_KEYS)
    )
    _exact(definition["schema_version"], 1, label="schema_version")
    _exact(
        definition["kind"],
        "reasoning_exit_interface_ab_definition",
        label="kind",
    )
    _exact(definition["status"], "precommit", label="status")

    authority = _mapping(
        definition["authority"],
        label="authority",
        keys={
            "diagnostic_only",
            "promotion_authority",
            "causal_process_credit",
            "legacy_scale7000_role",
            "external_v1_role",
        },
    )
    _exact(authority["diagnostic_only"], True, label="diagnostic_only")
    _exact(authority["promotion_authority"], False, label="promotion_authority")
    _exact(
        authority["causal_process_credit"], False, label="causal_process_credit"
    )
    _exact(
        authority["legacy_scale7000_role"],
        "exclusion_only",
        label="legacy_scale7000_role",
    )
    _exact(
        authority["external_v1_role"],
        "development_only",
        label="external_v1_role",
    )

    source = _mapping(
        definition["source"],
        label="source",
        keys={"revision", "clean"},
    )
    if not isinstance(source["revision"], str) or _REVISION_RE.fullmatch(
        source["revision"]
    ) is None:
        raise ValueError("source.revision must be a lowercase 40-hex Git revision")
    _exact(source["clean"], True, label="source.clean")

    base = _mapping(
        definition["base"],
        label="base",
        keys={
            "checkpoint",
            "sidecar",
            "tokenizer",
            "training_jsonl",
            "tokenizer_manifest",
            "metadata_mode",
            "reasoning_format",
            "architecture",
        },
    )
    for field in (
        "checkpoint",
        "sidecar",
        "tokenizer",
        "training_jsonl",
        "tokenizer_manifest",
    ):
        _binding(base[field], label=f"base.{field}")
    _exact(base["metadata_mode"], "exact_byte_bound", label="base.metadata_mode")
    _exact(base["reasoning_format"], "think-v1", label="base.reasoning_format")
    if base["checkpoint"]["sha256"] == LEGACY_SCALE7000_CHECKPOINT_SHA256:
        raise ValueError("legacy scale7000 checkpoint cannot be the experiment base")
    _validate_architecture(base["architecture"])

    datasets = _mapping(
        definition["datasets"],
        label="datasets",
        keys={
            "canonical",
            "diverse_interface",
            "semantic_source",
            "pair_manifest",
            "paired_data_certificate",
            "legacy_exclusion",
        },
    )
    canonical = _validate_dataset(
        datasets["canonical"],
        label="datasets.canonical",
        profile="canonical-seed-v1",
    )
    diverse = _validate_dataset(
        datasets["diverse_interface"],
        label="datasets.diverse_interface",
        profile="strict-c-prototype-diversity-v1",
    )
    if canonical["row_count"] != diverse["row_count"]:
        raise ValueError("paired datasets must have equal row counts")
    if (
        canonical["shifted_supervised_tokens"]
        != diverse["shifted_supervised_tokens"]
    ):
        raise ValueError("paired datasets must have equal supervised-token totals")
    if canonical["jsonl"]["sha256"] == diverse["jsonl"]["sha256"]:
        raise ValueError("paired dataset JSONL bindings must be distinct")
    _binding(datasets["semantic_source"], label="datasets.semantic_source")
    _binding(datasets["pair_manifest"], label="datasets.pair_manifest")
    _binding(
        datasets["paired_data_certificate"],
        label="datasets.paired_data_certificate",
    )
    legacy = _mapping(
        datasets["legacy_exclusion"],
        label="datasets.legacy_exclusion",
        keys={"path", "byte_length", "sha256", "row_count", "role"},
    )
    _binding(
        {key: legacy[key] for key in ("path", "byte_length", "sha256")},
        label="datasets.legacy_exclusion",
    )
    if legacy["sha256"] != LEGACY_SCALE7000_CORPUS_SHA256:
        raise ValueError("legacy_exclusion must bind the known scale7000 corpus")
    _exact(legacy["row_count"], 7000, label="datasets.legacy_exclusion.row_count")
    _exact(legacy["role"], "exclusion_only", label="datasets.legacy_exclusion.role")

    experiment = _mapping(
        definition["experiment"],
        label="experiment",
        keys={"seeds", "arm_orders", "arms", "training", "boundary_loss"},
    )
    _exact(experiment["seeds"], [7, 11], label="experiment.seeds")
    _exact(experiment["arm_orders"], _ARM_ORDERS, label="experiment.arm_orders")
    _exact(experiment["arms"], _ARM_TOPOLOGY, label="experiment arm topology")
    training = _mapping(
        experiment["training"],
        label="experiment.training",
        keys={
            "optimizer",
            "epochs",
            "batch_size",
            "updates",
            "learning_rate",
            "shifted_supervised_tokens_per_arm",
            "deterministic_algorithms",
            "all_arms_init_from_base",
        },
    )
    _exact(training["optimizer"], "adamw-v1", label="experiment.training.optimizer")
    for field in ("epochs", "batch_size", "updates"):
        _positive_int(training[field], label=f"experiment.training.{field}")
    _positive_float(training["learning_rate"], label="experiment.training.learning_rate")
    _exact(
        training["shifted_supervised_tokens_per_arm"],
        canonical["shifted_supervised_tokens"],
        label="experiment.training.shifted_supervised_tokens_per_arm",
    )
    _exact(
        training["deterministic_algorithms"],
        True,
        label="experiment.training.deterministic_algorithms",
    )
    _exact(
        training["all_arms_init_from_base"],
        True,
        label="all_arms_init_from_base",
    )
    boundary = _mapping(
        experiment["boundary_loss"],
        label="experiment.boundary_loss",
        keys={
            "profile",
            "multiplier",
            "normalization",
            "weighted_targets",
            "default_off",
        },
    )
    _exact(boundary["profile"], "boundary-v1", label="boundary_loss.profile")
    multiplier = _positive_float(boundary["multiplier"], label="boundary_loss.multiplier")
    if multiplier <= 1 or multiplier > 8:
        raise ValueError("boundary_loss.multiplier must be > 1 and <= 8")
    _exact(
        boundary["normalization"],
        "sum_weighted_ce_over_sum_weights",
        label="boundary_loss.normalization",
    )
    _exact(
        boundary["weighted_targets"],
        [
            "generated_close_delimiter",
            "first_non_whitespace_answer_token",
            "eos",
        ],
        label="boundary_loss.weighted_targets",
    )
    _exact(boundary["default_off"], True, label="boundary_loss.default_off")

    evaluation = _mapping(
        definition["evaluation"],
        label="evaluation",
        keys={
            "external_v1",
            "fresh_external",
            "protected_holdout",
            "decoding",
            "evaluator",
        },
    )
    external_v1 = _mapping(
        evaluation["external_v1"],
        label="evaluation.external_v1",
        keys={"certificate", "benchmark_id", "case_count", "role"},
    )
    _binding(external_v1["certificate"], label="evaluation.external_v1.certificate")
    if external_v1["certificate"]["sha256"] != EXTERNAL_V1_CERTIFICATE_SHA256:
        raise ValueError(
            "evaluation.external_v1 must bind the pinned development certificate"
        )
    _exact(
        external_v1["benchmark_id"],
        "humaneval-strict-c-v1",
        label="evaluation.external_v1.benchmark_id",
    )
    _exact(external_v1["case_count"], 16, label="evaluation.external_v1.case_count")
    _exact(external_v1["role"], "development_only", label="evaluation.external_v1.role")
    fresh = _mapping(
        evaluation["fresh_external"],
        label="evaluation.fresh_external",
        keys={
            "certificate",
            "role",
            "selected_before_treatment",
            "disjoint_from_external_v1",
            "disjoint_from_training",
        },
    )
    _binding(fresh["certificate"], label="evaluation.fresh_external.certificate")
    _exact(fresh["role"], "sealed_outcome", label="evaluation.fresh_external.role")
    for field in (
        "selected_before_treatment",
        "disjoint_from_external_v1",
        "disjoint_from_training",
    ):
        _exact(fresh[field], True, label=f"evaluation.fresh_external.{field}")
    holdout = _mapping(
        evaluation["protected_holdout"],
        label="evaluation.protected_holdout",
        keys={"manifest", "role"},
    )
    _binding(holdout["manifest"], label="evaluation.protected_holdout.manifest")
    if holdout["manifest"]["sha256"] != PROTECTED_HOLDOUT_CERTIFICATE_SHA256:
        raise ValueError(
            "evaluation.protected_holdout must bind the pinned Strict-C certificate"
        )
    _exact(holdout["role"], "hard_nonregression", label="evaluation.protected_holdout.role")
    decoding = _mapping(
        evaluation["decoding"],
        label="evaluation.decoding",
        keys={
            "greedy",
            "temperature",
            "top_k",
            "max_new_tokens",
            "remaining_context_only",
        },
    )
    _exact(decoding["greedy"], True, label="evaluation.decoding.greedy")
    _exact(decoding["temperature"], None, label="evaluation.decoding.temperature")
    _exact(decoding["top_k"], None, label="evaluation.decoding.top_k")
    _positive_int(decoding["max_new_tokens"], label="evaluation.decoding.max_new_tokens")
    _exact(
        decoding["remaining_context_only"],
        True,
        label="evaluation.decoding.remaining_context_only",
    )
    evaluator = _mapping(
        evaluation["evaluator"],
        label="evaluation.evaluator",
        keys={
            "reasoning_envelope",
            "inject_close_delimiter",
            "compile_reasoning_body",
            "rewrite_prototype",
            "extract_later_code",
            "post_generation_repair",
            "sandbox_required",
            "unsafe_host_verifier",
        },
    )
    _exact(
        evaluator["reasoning_envelope"],
        "fail_closed_single_envelope",
        label="evaluation.evaluator.reasoning_envelope",
    )
    for field in (
        "inject_close_delimiter",
        "compile_reasoning_body",
        "rewrite_prototype",
        "extract_later_code",
        "post_generation_repair",
        "unsafe_host_verifier",
    ):
        _exact(evaluator[field], False, label=f"evaluation.evaluator.{field}")
    _exact(
        evaluator["sandbox_required"],
        True,
        label="evaluation.evaluator.sandbox_required",
    )
    return definition


def definition_sha256(document: Any) -> str:
    """Return the canonical JSON digest of one valid definition."""
    validated = validate_definition_document(document)
    canonical = json.dumps(
        validated,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
        int(info.st_nlink),
    )


def _binding_path(binding: Mapping[str, Any], root: Path | None) -> Path:
    path = Path(str(binding["path"]))
    if not path.is_absolute() and root is not None:
        path = root / path
    return Path(os.path.abspath(os.fspath(path)))


def verify_file_binding(
    binding: Mapping[str, Any],
    *,
    label: str,
    root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Verify one direct, singly-linked regular file against exact bytes."""
    record = _binding(dict(binding), label=label)
    root_path = None if root is None else Path(root)
    path = _binding_path(record, root_path)
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} could not be inspected at {path}: {exc}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} must be a direct regular non-symlink file")
    if before.st_nlink != 1:
        raise ValueError(f"{label} must be singly linked")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{label} could not be opened directly at {path}: {exc}") from exc
    try:
        opened = os.fstat(descriptor)
        identity = _file_identity(opened)
        if identity != _file_identity(before) or not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"{label} changed before its descriptor opened")
        if opened.st_nlink != 1:
            raise ValueError(f"{label} must be singly linked")
        if opened.st_size != record["byte_length"]:
            raise ValueError(
                f"{label}.byte_length expected {record['byte_length']}, "
                f"got {opened.st_size}"
            )
        digest = hashlib.sha256()
        offset = 0
        while offset < opened.st_size:
            chunk = os.pread(
                descriptor, min(1024 * 1024, opened.st_size - offset), offset
            )
            if not chunk:
                raise ValueError(f"{label} ended before its held byte_length")
            digest.update(chunk)
            offset += len(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"{label}.sha256 does not match held bytes")
        after = os.lstat(path)
        if _file_identity(after) != identity or _file_identity(os.fstat(descriptor)) != identity:
            raise ValueError(f"{label} changed during verification")
        return {
            "path": os.fspath(path),
            "byte_length": int(opened.st_size),
            "sha256": digest.hexdigest(),
            "device": int(opened.st_dev),
            "inode": int(opened.st_ino),
        }
    finally:
        os.close(descriptor)


def _read_direct_bytes(path: Path, *, label: str, maximum: int) -> bytes:
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} could not be inspected at {path}: {exc}") from exc
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"{label} must be a direct singly-linked regular file")
    if before.st_size > maximum:
        raise ValueError(f"{label} exceeds {maximum} bytes")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        identity = _file_identity(opened)
        if identity != _file_identity(before):
            raise ValueError(f"{label} changed before its descriptor opened")
        chunks: list[bytes] = []
        offset = 0
        while offset < opened.st_size:
            chunk = os.pread(descriptor, opened.st_size - offset, offset)
            if not chunk:
                raise ValueError(f"{label} ended before its held byte length")
            chunks.append(chunk)
            offset += len(chunk)
        if (
            _file_identity(os.fstat(descriptor)) != identity
            or _file_identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"{label} changed while it was read")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _git_output(repo_root: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repo_root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"source Git state could not be read: {exc}") from exc
    return completed.stdout


def _verify_certificate_source_lineage(
    source: Mapping[str, Any],
    *,
    definition_revision: str,
    repo_root: Path,
) -> None:
    """Join an ancestor materialization tip to the clean definition tip.

    Paired artifacts are necessarily published in a commit after the clean tip
    that materialized them.  The definition binds the later publication tip;
    the certificate retains the earlier materialization tip and its exact
    generator closure.  Requiring ancestry plus Git-blob parity closes that
    two-commit join without pretending a commit can contain a certificate that
    recursively names its own hash.
    """
    certificate_revision = source.get("source_revision")
    if (
        not isinstance(certificate_revision, str)
        or _REVISION_RE.fullmatch(certificate_revision) is None
    ):
        raise ValueError(
            "paired-data certificate source_revision must be a lowercase "
            "40-hex Git revision"
        )
    if (
        not isinstance(definition_revision, str)
        or _REVISION_RE.fullmatch(definition_revision) is None
    ):
        raise ValueError("definition source revision is invalid")

    for label, revision in (
        ("paired-data certificate", certificate_revision),
        ("definition", definition_revision),
    ):
        resolved = subprocess.run(
            ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
            cwd=repo_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if resolved.returncode != 0:
            raise ValueError(
                f"{label} source revision cannot be resolved in repository "
                "history: "
                + resolved.stderr.decode("utf-8", errors="replace").strip()
            )
    ancestor = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            certificate_revision,
            definition_revision,
        ],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if ancestor.returncode == 1:
        raise ValueError(
            "paired-data certificate source revision is not an ancestor of "
            "the definition source revision"
        )
    if ancestor.returncode != 0:
        raise ValueError(
            "paired-data certificate source ancestry could not be verified: "
            + ancestor.stderr.decode("utf-8", errors="replace").strip()
        )

    closure = source.get("generator_closure")
    files = closure.get("files") if isinstance(closure, Mapping) else None
    if not isinstance(files, Mapping) or not files:
        raise ValueError("paired-data certificate generator closure is empty")
    for relative, expected_sha256 in files.items():
        if not isinstance(relative, str) or not isinstance(expected_sha256, str):
            raise ValueError("paired-data certificate generator closure is malformed")
        blob = subprocess.run(
            ["git", "show", f"{certificate_revision}:{relative}"],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if blob.returncode != 0:
            raise ValueError(
                "paired-data certificate source closure path is absent at its "
                f"source revision: {relative}"
            )
        if hashlib.sha256(blob.stdout).hexdigest() != expected_sha256:
            raise ValueError(
                "paired-data certificate source closure differs from Git at "
                f"its source revision: {relative}"
            )


def _verify_source_state(source: Mapping[str, Any], *, repo_root: Path) -> None:
    first_revision = _git_output(repo_root, "rev-parse", "--verify", "HEAD").strip()
    first_status = _git_output(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    second_revision = _git_output(repo_root, "rev-parse", "--verify", "HEAD").strip()
    second_status = _git_output(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if first_revision != second_revision or first_status != second_status:
        raise ValueError("source Git state changed during verification")
    if first_revision != source["revision"]:
        raise ValueError(
            f"source.revision names {source['revision']}, current HEAD is {first_revision}"
        )
    if first_status:
        raise ValueError("source.clean is true but the Git worktree is dirty")


def _canonical_row_sha256(row: Mapping[str, Any], *, label: str) -> str:
    try:
        payload = json.dumps(
            dict(row),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError(f"{label} must contain finite canonical JSON values") from exc
    return hashlib.sha256(payload).hexdigest()


def _paired_row_identity(row: Any, *, label: str) -> tuple[str, str]:
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be an object")
    for field in ("instruction", "response", "pair_id", "semantic_ir_sha256"):
        if field not in row:
            raise ValueError(f"{label} is missing {field}")
    pair_id = row["pair_id"]
    if (
        not isinstance(pair_id, str)
        or not pair_id
        or len(pair_id.encode("utf-8")) > 256
        or "\x00" in pair_id
    ):
        raise ValueError(f"{label}.pair_id must be a bounded nonempty string")
    semantic = _sha256(
        row["semantic_ir_sha256"], label=f"{label}.semantic_ir_sha256"
    )
    if not isinstance(row["instruction"], str) or not row["instruction"]:
        raise ValueError(f"{label}.instruction must be a nonempty string")
    if not isinstance(row["response"], str):
        raise ValueError(f"{label}.response must be a string")
    _canonical_row_sha256(row, label=label)
    return pair_id, semantic


def validate_pair_manifest_document(
    document: Any,
    *,
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
    canonical_jsonl_sha256: str,
    diverse_jsonl_sha256: str,
    shifted_supervised_tokens: int,
) -> dict[str, Any]:
    """Bind one ordered one-to-one rendering map to both corpus bytes."""
    manifest = copy.deepcopy(
        _mapping(
            document,
            label="pair manifest",
            keys={
                "schema_version",
                "kind",
                "canonical_jsonl_sha256",
                "diverse_interface_jsonl_sha256",
                "row_count",
                "shifted_supervised_tokens",
                "pairs",
            },
        )
    )
    _exact(manifest["schema_version"], 1, label="pair manifest schema_version")
    _exact(
        manifest["kind"],
        "reasoning_exit_interface_pair_manifest",
        label="pair manifest kind",
    )
    expected_canonical_sha = _sha256(
        canonical_jsonl_sha256, label="canonical_jsonl_sha256"
    )
    expected_diverse_sha = _sha256(
        diverse_jsonl_sha256, label="diverse_jsonl_sha256"
    )
    _exact(
        manifest["canonical_jsonl_sha256"],
        expected_canonical_sha,
        label="pair manifest canonical_jsonl_sha256",
    )
    _exact(
        manifest["diverse_interface_jsonl_sha256"],
        expected_diverse_sha,
        label="pair manifest diverse_interface_jsonl_sha256",
    )
    if not isinstance(canonical_rows, list) or not isinstance(diverse_rows, list):
        raise ValueError("paired corpus rows must be lists")
    if not canonical_rows or len(canonical_rows) != len(diverse_rows):
        raise ValueError("paired corpus rows must be nonempty and one-to-one")
    _exact(
        manifest["row_count"],
        len(canonical_rows),
        label="pair manifest row_count",
    )
    expected_tokens = _positive_int(
        shifted_supervised_tokens, label="shifted_supervised_tokens"
    )
    _exact(
        manifest["shifted_supervised_tokens"],
        expected_tokens,
        label="pair manifest shifted_supervised_tokens",
    )
    pairs = manifest["pairs"]
    if not isinstance(pairs, list) or len(pairs) != len(canonical_rows):
        raise ValueError("pair manifest pairs must match row_count")

    seen_pair_ids: set[str] = set()
    for index, (canonical, diverse, pair) in enumerate(
        zip(canonical_rows, diverse_rows, pairs)
    ):
        canonical_label = f"canonical_rows[{index}]"
        diverse_label = f"diverse_rows[{index}]"
        canonical_pair_id, canonical_semantic = _paired_row_identity(
            canonical, label=canonical_label
        )
        diverse_pair_id, diverse_semantic = _paired_row_identity(
            diverse, label=diverse_label
        )
        if canonical_pair_id in seen_pair_ids:
            raise ValueError(f"duplicate pair_id {canonical_pair_id!r}")
        seen_pair_ids.add(canonical_pair_id)
        if canonical_pair_id != diverse_pair_id:
            raise ValueError(f"pair[{index}] pair_id differs across renderings")
        if canonical_semantic != diverse_semantic:
            raise ValueError(
                f"pair[{index}] semantic_ir_sha256 differs across renderings"
            )
        pair_record = _mapping(
            pair,
            label=f"pair manifest pairs[{index}]",
            keys={
                "pair_id",
                "semantic_ir_sha256",
                "canonical_row_sha256",
                "diverse_interface_row_sha256",
            },
        )
        _exact(
            pair_record["pair_id"],
            canonical_pair_id,
            label=f"pair manifest pairs[{index}].pair_id",
        )
        _exact(
            pair_record["semantic_ir_sha256"],
            canonical_semantic,
            label=f"pair manifest pairs[{index}].semantic_ir_sha256",
        )
        canonical_row_sha = _canonical_row_sha256(
            canonical, label=canonical_label
        )
        diverse_row_sha = _canonical_row_sha256(diverse, label=diverse_label)
        if canonical_row_sha == diverse_row_sha:
            raise ValueError(f"pair[{index}] renderings must be distinct")
        _exact(
            pair_record["canonical_row_sha256"],
            canonical_row_sha,
            label=f"pair manifest pairs[{index}].canonical_row_sha256",
        )
        _exact(
            pair_record["diverse_interface_row_sha256"],
            diverse_row_sha,
            label=f"pair manifest pairs[{index}].diverse_interface_row_sha256",
        )
    return manifest


def _canonical_reasoning_parts(response: str) -> tuple[str, str]:
    try:
        if __package__:
            from .reasoning_envelope import validate_canonical_reasoning_response
        else:
            from reasoning_envelope import validate_canonical_reasoning_response
        return validate_canonical_reasoning_response(response)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


def shifted_supervised_token_count(
    rows: list[dict[str, Any]],
    *,
    tokenizer: Any,
    seq_len: int,
    label: str,
) -> int:
    """Reproduce response-only SFT label shifting without allocating tensors."""
    _positive_int(seq_len, label=f"{label}.seq_len")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} must contain at least one row")
    eos_id = getattr(tokenizer, "eos_id", None)
    if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
        raise ValueError(f"{label} tokenizer must expose a nonnegative eos_id")
    total = 0
    for index, row in enumerate(rows):
        row_label = f"{label}[{index}]"
        _paired_row_identity(row, label=row_label)
        instruction = row["instruction"]
        response = row["response"]
        _reasoning, answer = _canonical_reasoning_parts(response)
        if not answer.strip():
            raise ValueError(f"{row_label} must contain a nonempty answer")
        try:
            full_ids = list(tokenizer.encode(f"{instruction}\n{response}"))
            prompt_ids = list(tokenizer.encode(f"{instruction}\n"))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{row_label} could not be tokenized: {exc}") from exc
        for token_label, token_ids in (
            ("full", full_ids),
            ("prompt", prompt_ids),
        ):
            if any(
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                for token_id in token_ids
            ):
                raise ValueError(
                    f"{row_label} tokenizer returned invalid {token_label} token IDs"
                )
        if len(full_ids) > seq_len - 1:
            raise ValueError(
                f"{row_label} would truncate: {len(full_ids)} tokens plus EOS "
                f"exceeds seq_len={seq_len}"
            )
        shifted_count = len(full_ids) + 1 - max(len(prompt_ids), 1)
        if shifted_count < 1:
            raise ValueError(f"{row_label} has no shifted supervised targets")
        total += shifted_count
    return total


def _pipeline_contracts() -> tuple[Any, ...]:
    if __package__:
        from .checkpoint_metadata import (
            CheckpointMetadataError,
            load_checkpoint_consumer_bundle,
            snapshot_regular_file,
            training_state_path,
        )
        from .tokenizer import ReasoningTokenizer
        from .train_tokenizer import (
            validate_canonical_tokenizer_manifest,
            validate_training_jsonl_reasoning_format,
        )
    else:
        from checkpoint_metadata import (
            CheckpointMetadataError,
            load_checkpoint_consumer_bundle,
            snapshot_regular_file,
            training_state_path,
        )
        from tokenizer import ReasoningTokenizer
        from train_tokenizer import (
            validate_canonical_tokenizer_manifest,
            validate_training_jsonl_reasoning_format,
        )
    return (
        CheckpointMetadataError,
        load_checkpoint_consumer_bundle,
        snapshot_regular_file,
        training_state_path,
        ReasoningTokenizer,
        validate_canonical_tokenizer_manifest,
        validate_training_jsonl_reasoning_format,
    )


def _artifact_binding_records(
    document: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any]]]:
    base = document["base"]
    datasets = document["datasets"]
    evaluation = document["evaluation"]
    legacy = datasets["legacy_exclusion"]
    return [
        ("base.checkpoint", base["checkpoint"]),
        ("base.sidecar", base["sidecar"]),
        ("base.tokenizer", base["tokenizer"]),
        ("base.training_jsonl", base["training_jsonl"]),
        ("base.tokenizer_manifest", base["tokenizer_manifest"]),
        ("datasets.canonical.jsonl", datasets["canonical"]["jsonl"]),
        (
            "datasets.diverse_interface.jsonl",
            datasets["diverse_interface"]["jsonl"],
        ),
        ("datasets.semantic_source", datasets["semantic_source"]),
        ("datasets.pair_manifest", datasets["pair_manifest"]),
        (
            "datasets.paired_data_certificate",
            datasets["paired_data_certificate"],
        ),
        (
            "datasets.legacy_exclusion",
            {key: legacy[key] for key in ("path", "byte_length", "sha256")},
        ),
        (
            "evaluation.external_v1.certificate",
            evaluation["external_v1"]["certificate"],
        ),
        (
            "evaluation.fresh_external.certificate",
            evaluation["fresh_external"]["certificate"],
        ),
        (
            "evaluation.protected_holdout.manifest",
            evaluation["protected_holdout"]["manifest"],
        ),
    ]


def _verify_all_artifact_bindings(
    document: Mapping[str, Any], *, root: Path
) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    seen_paths: dict[str, str] = {}
    seen_inodes: dict[tuple[int, int], str] = {}
    for label, binding in _artifact_binding_records(document):
        result = verify_file_binding(binding, label=label, root=root)
        normalized_path = os.path.normcase(os.path.normpath(result["path"]))
        prior_path = seen_paths.get(normalized_path)
        if prior_path is not None:
            raise ValueError(
                f"artifact path alias: {label} and {prior_path} both name "
                f"{result['path']}"
            )
        seen_paths[normalized_path] = label
        inode = (result["device"], result["inode"])
        prior_inode = seen_inodes.get(inode)
        if prior_inode is not None:
            raise ValueError(
                f"artifact inode alias: {label} and {prior_inode} share bytes"
            )
        seen_inodes[inode] = label
        verified[label] = result
    return verified


def _read_bound_json(
    path: str,
    *,
    label: str,
    maximum: int = 16 * 1024 * 1024,
) -> Any:
    raw = _read_direct_bytes(Path(path), label=label, maximum=maximum)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    return _loads_strict_json(text, source=label)


def _verify_base_bundle(
    document: Mapping[str, Any],
    *,
    verified: Mapping[str, Mapping[str, Any]],
) -> tuple[Any, int, list[dict[str, Any]]]:
    (
        CheckpointMetadataError,
        load_checkpoint_consumer_bundle,
        snapshot_regular_file,
        training_state_path,
        ReasoningTokenizer,
        validate_canonical_tokenizer_manifest,
        validate_training_jsonl_reasoning_format,
    ) = _pipeline_contracts()
    base = document["base"]
    checkpoint_path = verified["base.checkpoint"]["path"]
    sidecar_path = verified["base.sidecar"]["path"]
    tokenizer_path = verified["base.tokenizer"]["path"]
    expected_sidecar = os.path.abspath(training_state_path(checkpoint_path))
    if os.path.abspath(sidecar_path) != expected_sidecar:
        raise ValueError(
            "base.sidecar must be the checkpoint's adjacent train-state path"
        )
    try:
        with load_checkpoint_consumer_bundle(
            checkpoint_path,
            tokenizer_path,
            base["architecture"],
            map_location="cpu",
        ) as bundle:
            snapshot = bundle.snapshot
            if snapshot.sidecar_payload is None or snapshot.run_config is None:
                raise ValueError("base checkpoint sidecar is not exact-byte-bound")
            if snapshot.checkpoint_sha256 != base["checkpoint"]["sha256"]:
                raise ValueError("base checkpoint digest changed during bundle load")
            if snapshot.sidecar_sha256 != base["sidecar"]["sha256"]:
                raise ValueError("base sidecar digest changed during bundle load")
            if snapshot.tokenizer_sha256 != base["tokenizer"]["sha256"]:
                raise ValueError("base tokenizer digest changed during bundle load")
            if dict(bundle.architecture) != base["architecture"]:
                raise ValueError("base architecture differs from bound checkpoint metadata")
            run_config = dict(snapshot.run_config)
            expected_run_config = {
                "jsonl_sha256": base["training_jsonl"]["sha256"],
                "tokenizer_sha256": base["tokenizer"]["sha256"],
                "tokenizer_manifest_sha256": base["tokenizer_manifest"]["sha256"],
                "reasoning_format": "think-v1",
            }
            for field, expected in expected_run_config.items():
                if run_config.get(field) != expected:
                    raise ValueError(
                        f"base run_config.{field} does not match the precommit binding"
                    )
            tokenizer_bytes = snapshot.read_tokenizer_bytes()
            tokenizer = ReasoningTokenizer.from_bytes(
                tokenizer_bytes,
                source=f"snapshot of {tokenizer_path}",
            )
            if not tokenizer.has_native_think_tokens:
                raise ValueError("base tokenizer lacks native think-v1 tokens")
            snapshot.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"base checkpoint bundle is invalid: {exc}") from exc

    manifest_path = verified["base.tokenizer_manifest"]["path"]
    manifest_bytes = _read_direct_bytes(
        Path(manifest_path),
        label="base.tokenizer_manifest",
        maximum=1024 * 1024,
    )
    validate_canonical_tokenizer_manifest(
        manifest_bytes,
        tokenizer=tokenizer,
        tokenizer_sha256=base["tokenizer"]["sha256"],
        required_source_sha256=base["training_jsonl"]["sha256"],
        source_label="base.tokenizer_manifest",
    )
    training_path = verified["base.training_jsonl"]["path"]
    training_rows: list[dict[str, Any]] = []
    try:
        with snapshot_regular_file(
            training_path, label="base.training_jsonl"
        ) as source:
            if source.sha256 != base["training_jsonl"]["sha256"]:
                raise ValueError("base.training_jsonl changed during snapshot")
            with source.open_text() as handle:
                validate_training_jsonl_reasoning_format(
                    handle,
                    "think-v1",
                    source_label="base.training_jsonl",
                )
            with source.open_text() as handle:
                for line_number, line in enumerate(handle, start=1):
                    if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                        raise ValueError(
                            "base.training_jsonl line exceeds the JSONL bound"
                        )
                    if not line.strip():
                        continue
                    row = _loads_strict_json(
                        line,
                        source=f"base.training_jsonl:{line_number}",
                    )
                    if not isinstance(row, dict):
                        raise ValueError(
                            "base.training_jsonl rows must be objects"
                        )
                    training_rows.append(row)
            source.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"base.training_jsonl is invalid: {exc}") from exc
    if not training_rows:
        raise ValueError("base.training_jsonl has no held training rows")
    return tokenizer, int(base["architecture"]["seq_len"]), training_rows


def _load_paired_jsonl(
    path: str,
    *,
    expected_sha256: str,
    expected_rows: int,
    label: str,
) -> list[dict[str, Any]]:
    (
        CheckpointMetadataError,
        _load_checkpoint_consumer_bundle,
        snapshot_regular_file,
        _training_state_path,
        _ReasoningTokenizer,
        _validate_canonical_tokenizer_manifest,
        validate_training_jsonl_reasoning_format,
    ) = _pipeline_contracts()
    try:
        with snapshot_regular_file(path, label=label) as source:
            if source.sha256 != expected_sha256:
                raise ValueError(f"{label} changed during snapshot")
            with source.open_text() as handle:
                row_count = validate_training_jsonl_reasoning_format(
                    handle,
                    "think-v1",
                    source_label=label,
                )
            if row_count != expected_rows:
                raise ValueError(
                    f"{label} row_count expected {expected_rows}, got {row_count}"
                )
            rows: list[dict[str, Any]] = []
            with source.open_text() as handle:
                for line_number, line in enumerate(handle, start=1):
                    if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                        raise ValueError(
                            f"{label}:{line_number} exceeds the JSONL line bound"
                        )
                    if not line.strip():
                        continue
                    row = _loads_strict_json(
                        line, source=f"{label}:{line_number}"
                    )
                    _paired_row_identity(row, label=f"{label}:{line_number}")
                    rows.append(row)
            source.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"{label} is invalid: {exc}") from exc
    if len(rows) != expected_rows:
        raise ValueError(f"{label} row parsing changed cardinality")
    return rows


def _verify_pair_artifacts(
    document: Mapping[str, Any],
    *,
    verified: Mapping[str, Mapping[str, Any]],
    tokenizer: Any,
    seq_len: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    datasets = document["datasets"]
    canonical_spec = datasets["canonical"]
    diverse_spec = datasets["diverse_interface"]
    canonical_rows = _load_paired_jsonl(
        verified["datasets.canonical.jsonl"]["path"],
        expected_sha256=canonical_spec["jsonl"]["sha256"],
        expected_rows=canonical_spec["row_count"],
        label="datasets.canonical.jsonl",
    )
    diverse_rows = _load_paired_jsonl(
        verified["datasets.diverse_interface.jsonl"]["path"],
        expected_sha256=diverse_spec["jsonl"]["sha256"],
        expected_rows=diverse_spec["row_count"],
        label="datasets.diverse_interface.jsonl",
    )
    canonical_tokens = shifted_supervised_token_count(
        canonical_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="datasets.canonical",
    )
    diverse_tokens = shifted_supervised_token_count(
        diverse_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="datasets.diverse_interface",
    )
    expected_tokens = canonical_spec["shifted_supervised_tokens"]
    if canonical_tokens != expected_tokens:
        raise ValueError(
            "datasets.canonical shifted_supervised_tokens differs from held bytes"
        )
    if diverse_tokens != diverse_spec["shifted_supervised_tokens"]:
        raise ValueError(
            "datasets.diverse_interface shifted_supervised_tokens differs from held bytes"
        )
    if canonical_tokens != diverse_tokens:
        raise ValueError("paired held corpora have unequal supervised-token totals")

    pair_manifest = _read_bound_json(
        verified["datasets.pair_manifest"]["path"],
        label="datasets.pair_manifest",
    )
    validate_pair_manifest_document(
        pair_manifest,
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=canonical_spec["jsonl"]["sha256"],
        diverse_jsonl_sha256=diverse_spec["jsonl"]["sha256"],
        shifted_supervised_tokens=canonical_tokens,
    )
    return canonical_rows, diverse_rows


def _verify_legacy_exclusion(
    document: Mapping[str, Any],
    *,
    verified: Mapping[str, Mapping[str, Any]],
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    (
        CheckpointMetadataError,
        _load_checkpoint_consumer_bundle,
        snapshot_regular_file,
        _training_state_path,
        _ReasoningTokenizer,
        _validate_canonical_tokenizer_manifest,
        _validate_training_jsonl_reasoning_format,
    ) = _pipeline_contracts()
    path = verified["datasets.legacy_exclusion"]["path"]
    expected_rows = document["datasets"]["legacy_exclusion"]["row_count"]
    paired_instructions = {
        row["instruction"] for row in [*canonical_rows, *diverse_rows]
    }
    paired_responses = {row["response"] for row in [*canonical_rows, *diverse_rows]}
    count = 0
    rows: list[dict[str, Any]] = []
    try:
        with snapshot_regular_file(
            path, label="datasets.legacy_exclusion"
        ) as source:
            if source.sha256 != LEGACY_SCALE7000_CORPUS_SHA256:
                raise ValueError("legacy exclusion corpus digest changed")
            with source.open_text() as handle:
                for line_number, line in enumerate(handle, start=1):
                    if len(line.encode("utf-8")) > 16 * 1024 * 1024:
                        raise ValueError(
                            "datasets.legacy_exclusion line exceeds the JSONL bound"
                        )
                    if not line.strip():
                        continue
                    row = _loads_strict_json(
                        line,
                        source=f"datasets.legacy_exclusion:{line_number}",
                    )
                    if not isinstance(row, dict):
                        raise ValueError(
                            "datasets.legacy_exclusion rows must be objects"
                        )
                    instruction = row.get("instruction")
                    response = row.get("response")
                    if instruction in paired_instructions:
                        raise ValueError(
                            "paired corpus instruction overlaps legacy exclusion"
                        )
                    if response in paired_responses:
                        raise ValueError(
                            "paired corpus response overlaps legacy exclusion"
                        )
                    rows.append(row)
                    count += 1
            source.assert_unchanged()
    except CheckpointMetadataError as exc:
        raise ValueError(f"datasets.legacy_exclusion is invalid: {exc}") from exc
    if count != expected_rows:
        raise ValueError(
            f"datasets.legacy_exclusion row_count expected {expected_rows}, got {count}"
        )
    return rows


def _verify_paired_data_certificate(
    document: Mapping[str, Any],
    *,
    verified: Mapping[str, Mapping[str, Any]],
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
    legacy_rows: list[dict[str, Any]],
    base_training_rows: list[dict[str, Any]],
    tokenizer: Any,
    seq_len: int,
    repo_root: Path,
) -> None:
    if __package__:
        from .reasoning_exit_interface_data import (
            validate_paired_data_certificate_document,
            validate_semantic_source_document,
        )
    else:
        from reasoning_exit_interface_data import (
            validate_paired_data_certificate_document,
            validate_semantic_source_document,
        )

    semantic_source = validate_semantic_source_document(_read_bound_json(
        verified["datasets.semantic_source"]["path"],
        label="datasets.semantic_source",
    ))
    pair_manifest = _read_bound_json(
        verified["datasets.pair_manifest"]["path"],
        label="datasets.pair_manifest",
    )
    certificate = _read_bound_json(
        verified["datasets.paired_data_certificate"]["path"],
        label="datasets.paired_data_certificate",
    )
    external_v1 = _read_bound_json(
        verified["evaluation.external_v1.certificate"]["path"],
        label="evaluation.external_v1.certificate",
    )
    fresh_external = _read_bound_json(
        verified["evaluation.fresh_external.certificate"]["path"],
        label="evaluation.fresh_external.certificate",
    )
    if (
        not isinstance(external_v1, dict)
        or external_v1.get("case_count")
        != document["evaluation"]["external_v1"]["case_count"]
    ):
        raise ValueError(
            "evaluation.external_v1 certificate case_count differs from definition"
        )
    certificate_source = certificate.get("source")
    if not isinstance(certificate_source, Mapping):
        raise ValueError("paired-data certificate lacks source lineage")
    certificate_revision = certificate_source.get("source_revision")
    if not isinstance(certificate_revision, str):
        raise ValueError("paired-data certificate lacks source_revision")
    validated_certificate = validate_paired_data_certificate_document(
        certificate,
        semantic_source=semantic_source,
        semantic_source_sha256=verified["datasets.semantic_source"]["sha256"],
        source_revision=certificate_revision,
        source_closure=certificate_source.get("generator_closure", {}),
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=verified["datasets.canonical.jsonl"]["sha256"],
        diverse_jsonl_sha256=verified[
            "datasets.diverse_interface.jsonl"
        ]["sha256"],
        pair_manifest=pair_manifest,
        pair_manifest_sha256=verified["datasets.pair_manifest"]["sha256"],
        shifted_supervised_tokens=document["datasets"]["canonical"][
            "shifted_supervised_tokens"
        ],
        tokenizer=tokenizer,
        tokenizer_sha256=verified["base.tokenizer"]["sha256"],
        seq_len=seq_len,
        legacy_rows=legacy_rows,
        legacy_sha256=verified["datasets.legacy_exclusion"]["sha256"],
        base_training_rows=base_training_rows,
        base_training_sha256=verified["base.training_jsonl"]["sha256"],
        external_v1_certificate=external_v1,
        external_v1_sha256=verified[
            "evaluation.external_v1.certificate"
        ]["sha256"],
        fresh_external_certificate=fresh_external,
        fresh_external_sha256=verified[
            "evaluation.fresh_external.certificate"
        ]["sha256"],
    )
    _verify_certificate_source_lineage(
        validated_certificate["source"],
        definition_revision=document["source"]["revision"],
        repo_root=repo_root,
    )


def _verify_bound_json_evidence(
    verified: Mapping[str, Mapping[str, Any]],
) -> None:
    for label in (
        "evaluation.external_v1.certificate",
        "evaluation.fresh_external.certificate",
        "evaluation.protected_holdout.manifest",
    ):
        payload = _read_bound_json(verified[label]["path"], label=label)
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must contain a JSON object")


def _verify_artifacts(
    document: Mapping[str, Any],
    *,
    root: Path,
    repo_root: Path | None = None,
) -> None:
    """Verify all live precommit artifacts and their cross-file relationships."""
    verified = _verify_all_artifact_bindings(document, root=root)
    tokenizer, seq_len, base_training_rows = _verify_base_bundle(
        document, verified=verified
    )
    canonical_rows, diverse_rows = _verify_pair_artifacts(
        document,
        verified=verified,
        tokenizer=tokenizer,
        seq_len=seq_len,
    )
    legacy_rows = _verify_legacy_exclusion(
        document,
        verified=verified,
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
    )
    _verify_bound_json_evidence(verified)
    _verify_paired_data_certificate(
        document,
        verified=verified,
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        legacy_rows=legacy_rows,
        base_training_rows=base_training_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        repo_root=(
            Path(__file__).resolve().parent.parent
            if repo_root is None
            else repo_root
        ),
    )
    # Recheck every path after semantic consumption so ordinary in-place drift
    # or replacement cannot survive only the first byte-binding pass.
    second = _verify_all_artifact_bindings(document, root=root)
    for label, first_record in verified.items():
        if second[label] != first_record:
            raise ValueError(f"{label} changed during artifact verification")


def load_definition(
    path: str | os.PathLike[str],
    *,
    verify_artifacts: bool = True,
    verify_source: bool = True,
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Load one bounded strict-JSON precommit and verify its live bindings."""
    definition_path = Path(os.path.abspath(os.fspath(path)))
    raw = _read_direct_bytes(
        definition_path,
        label="experiment definition",
        maximum=_MAX_DEFINITION_BYTES,
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("experiment definition is not valid UTF-8") from exc
    document = validate_definition_document(
        _loads_strict_json(text, source=os.fspath(definition_path))
    )
    source_root = (
        Path(__file__).resolve().parent.parent
        if repo_root is None
        else Path(os.path.abspath(os.fspath(repo_root)))
    )
    if verify_source:
        _verify_source_state(document["source"], repo_root=source_root)
    if verify_artifacts:
        _verify_artifacts(
            document,
            root=definition_path.parent,
            repo_root=source_root,
        )
    return document


def main(argv: list[str] | None = None) -> int:
    """Validate one complete precommit and emit a non-authoritative summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("definition", help="Path to the experiment definition JSON")
    parser.add_argument(
        "--repo-root",
        help="Git checkout whose exact clean revision the definition binds",
    )
    args = parser.parse_args(argv)
    try:
        definition = load_definition(
            args.definition,
            repo_root=args.repo_root,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report = {
        "authority": "diagnostic_only",
        "definition_sha256": definition_sha256(definition),
        "kind": definition["kind"],
        "source_revision": definition["source"]["revision"],
        "verified": True,
    }
    print(
        json.dumps(
            report,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
