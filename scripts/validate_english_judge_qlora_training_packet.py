#!/usr/bin/env python3
"""Independently replay one immutable English-judge QLoRA training packet.

This consumer deliberately does not import either QLoRA producer. It reopens
the source corpus, fit packet, base snapshot, committed implementation, saved
tokenizer, adapter tensors, and final evidence before reporting a packet valid.
Validation never grants judge, model, certificate, capability, or promotion
authority.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "english-judge-qlora-training-v1"
RUN_CONFIG_SCHEMA = "english-judge-qlora-run-config-v1"
BALANCED_RUN_CONFIG_SCHEMA = "english-judge-qlora-run-config-v2"
RUN_CONFIG_SCHEMAS = (RUN_CONFIG_SCHEMA, BALANCED_RUN_CONFIG_SCHEMA)
FIT_SCHEMA = "english-judge-qlora-fit-probe-v1"
TOKENIZER_REPLAY_SCHEMA = "english-judge-tokenizer-replay-v1"
CORPUS_SCHEMA = "english-judge-training-corpus-v1"
RECORD_SCHEMA = "english-judge-sft-record-v1"
SPLIT_SCHEMA = "english-judge-fit-probe-source-split-v1"
SEMANTIC_ROLE = "semantic_adversarial"
THOUGHT_ROLE = "thought"
ROLES = (SEMANTIC_ROLE, THOUGHT_ROLE)
AUTHORITY_FIELDS = (
    "training_run_authority",
    "historical_execution_authority",
    "judge_authority",
    "model_authority",
    "certificate_authority",
    "capability_authority",
    "promotion_authority",
)
TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
QLORA_CONTRACT = {
    "quantization": "nf4",
    "double_quantization": True,
    "compute_dtype": "bfloat16",
    "target_modules": list(TARGET_MODULES),
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "use_rslora": True,
}
GROUP_BY_LENGTH = "group_by_length"
STRATUM_ROUND_ROBIN = "stratum_round_robin"
STRATUM_ORDER_SCHEMA = "english-judge-stratum-round-robin-v1"
EVALUATION_STRATEGY = "epoch"
TERMINAL_EVALUATION_SOURCE = "terminal_epoch_log_v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_GIT_SHA = re.compile(r"[0-9a-f]{40}\Z")
_MARKER = re.compile(r"[0-9a-f]{16}\Z")


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON repeats key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"JSON contains non-finite number: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"JSON contains non-finite number: {value}")
    return result


def strict_loads(value: str | bytes) -> Any:
    """Decode strict JSON while rejecting duplicate keys and NaN/Infinity."""
    return json.loads(
        value,
        object_pairs_hook=_reject_pairs,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def canonical_bytes(value: Any, *, pretty: bool = False) -> bytes:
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


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _git_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _GIT_SHA.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_regular(path: Path, *, immutable: bool) -> bytes:
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"path is not a direct singly linked file: {path}")
        if immutable and stat.S_IMODE(before.st_mode) != 0o444:
            raise ValueError(f"file must have mode 0444: {path}")
        chunks: list[bytes] = []
        offset = 0
        while offset < before.st_size:
            chunk = os.pread(
                descriptor,
                min(8 * 1024 * 1024, before.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"file ended early: {path}")
            chunks.append(chunk)
            offset += len(chunk)
        if (
            _identity(os.fstat(descriptor)) != identity
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"file changed while held: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _hash_regular(path: Path, *, immutable: bool) -> dict[str, Any]:
    if path.resolve(strict=False) != path:
        raise ValueError(f"path traverses a symlink: {path}")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        identity = _identity(before)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"path is not a direct singly linked file: {path}")
        if immutable and stat.S_IMODE(before.st_mode) != 0o444:
            raise ValueError(f"file must have mode 0444: {path}")
        digest = hashlib.sha256()
        offset = 0
        while offset < before.st_size:
            chunk = os.pread(
                descriptor,
                min(8 * 1024 * 1024, before.st_size - offset),
                offset,
            )
            if not chunk:
                raise ValueError(f"file ended early: {path}")
            digest.update(chunk)
            offset += len(chunk)
        if (
            _identity(os.fstat(descriptor)) != identity
            or _identity(os.lstat(path)) != identity
        ):
            raise ValueError(f"file changed while held: {path}")
        return {"sha256": digest.hexdigest(), "byte_length": before.st_size}
    finally:
        os.close(descriptor)


def _root(path: str | os.PathLike[str], label: str) -> Path:
    supplied = Path(path)
    if supplied.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    root = supplied.resolve()
    if not root.is_dir():
        raise ValueError(f"{label} must be a directory")
    return root


def immutable_inventory(
    path: str | os.PathLike[str],
    *,
    excluded: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Hash an immutable, symlink-free tree and enforce 0555/0444 modes."""
    root = _root(path, "immutable artifact root")
    if stat.S_IMODE(root.stat().st_mode) != 0o555:
        raise ValueError(f"directory must have mode 0555: {root}")
    result = []
    for child in sorted(root.rglob("*")):
        relative = child.relative_to(root).as_posix()
        status = child.lstat()
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(f"immutable artifact tree contains a symlink: {relative}")
        if stat.S_ISDIR(status.st_mode):
            if stat.S_IMODE(status.st_mode) != 0o555:
                raise ValueError(f"directory must have mode 0555: {child}")
            continue
        if relative in excluded:
            continue
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise ValueError(
                f"artifact is not a singly linked regular file: {relative}")
        if stat.S_IMODE(status.st_mode) != 0o444:
            raise ValueError(f"artifact must have mode 0444: {relative}")
        result.append({"path": relative, **_hash_regular(
            child, immutable=True)})
    if not result:
        raise ValueError("immutable artifact inventory is empty")
    return result


def private_corpus_inventory(
    path: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Hash the publisher's private flat corpus root and immutable files."""
    root = _root(path, "private corpus root")
    if stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise ValueError(f"corpus root must have mode 0700: {root}")
    result = []
    for child in sorted(root.iterdir()):
        status = child.lstat()
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(
                f"corpus root contains a symlink: {child.name}")
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise ValueError(
                "corpus root must contain only singly linked regular files: "
                f"{child.name}")
        if stat.S_IMODE(status.st_mode) != 0o444:
            raise ValueError(f"corpus file must have mode 0444: {child.name}")
        result.append({"path": child.name, **_hash_regular(
            child, immutable=True)})
    if not result:
        raise ValueError("private corpus inventory is empty")
    return result


def _json_file(path: Path, label: str, *, pretty: bool | None = None) -> tuple[
        Mapping[str, Any], dict[str, Any]]:
    raw = _read_regular(path, immutable=True)
    value = strict_loads(raw)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    result = dict(value)
    if pretty is True and raw != canonical_bytes(result, pretty=True):
        raise ValueError(f"{label} is not canonical pretty JSON")
    if pretty is False and raw != canonical_bytes(result) + b"\n":
        raise ValueError(f"{label} is not canonical compact JSON")
    return result, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "byte_length": len(raw),
    }


def _self_digest(
    value: Mapping[str, Any], expected: str, label: str,
) -> None:
    expected = _sha256(expected, f"expected {label} digest")
    body = {key: item for key, item in value.items()
            if key != "manifest_sha256"}
    observed = value.get("manifest_sha256")
    if observed != canonical_sha256(body):
        raise ValueError(f"{label} self-digest mismatch")
    if observed != expected:
        raise ValueError(f"{label} is not the requested digest")


def _false(value: Mapping[str, Any], keys: Sequence[str], label: str) -> None:
    for key in keys:
        if value.get(key) is not False:
            raise ValueError(f"{label} {key} must be false")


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


def _record(value: Any, *, role: str, index: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"corpus record {index} must be an object")
    record = dict(value)
    required = {
        "schema", "record_id", "role", "layer", "source_fingerprint",
        "family_name", "mutation", "marker", "expected", "target_sha256",
        "messages",
    }
    if set(record) != required:
        raise ValueError(f"corpus record {index} keys are not exact")
    if record.get("schema") != RECORD_SCHEMA or record.get("role") != role:
        raise ValueError(f"corpus record {index} identity drifted")
    for key in ("record_id", "family_name", "mutation"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"corpus record {index} {key} is invalid")
    if (
        not isinstance(record.get("source_fingerprint"), str)
        or _SHA256.fullmatch(record["source_fingerprint"]) is None
    ):
        raise ValueError(f"corpus record {index} source fingerprint is invalid")
    if (
        not isinstance(record.get("marker"), str)
        or _MARKER.fullmatch(record["marker"]) is None
    ):
        raise ValueError(f"corpus record {index} marker is invalid")
    expected = record.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError(f"corpus record {index} expected value is invalid")
    if role == SEMANTIC_ROLE:
        if record.get("layer") not in ("semantic", "adversarial") \
                or not isinstance(expected.get("passed"), bool):
            raise ValueError(f"corpus record {index} semantic stratum is invalid")
    elif (
        record.get("layer") != "thought"
        or not isinstance(expected.get("derives"), bool)
        or not isinstance(expected.get("rule_used"), bool)
    ):
        raise ValueError(f"corpus record {index} thought stratum is invalid")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(f"corpus record {index} messages are invalid")
    for message_index, expected_role in enumerate(("system", "user", "assistant")):
        message = messages[message_index]
        if (
            not isinstance(message, Mapping)
            or set(message) != {"role", "content"}
            or message.get("role") != expected_role
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(
                f"corpus record {index} message {message_index} is invalid")
    target = canonical_bytes(expected).decode("utf-8")
    if messages[2]["content"] != target:
        raise ValueError(f"corpus record {index} assistant target drifted")
    if record.get("target_sha256") != hashlib.sha256(
            target.encode("utf-8")).hexdigest():
        raise ValueError(f"corpus record {index} target digest drifted")
    return record


def validate_corpus(
    corpus_dir: str | os.PathLike[str],
    *,
    role: str,
    expected_manifest_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently replay the exact immutable role corpus."""
    if role not in ROLES:
        raise ValueError("corpus role is invalid")
    root = _root(corpus_dir, "corpus root")
    initial_inventory = private_corpus_inventory(root)
    manifest, manifest_file = _json_file(
        root / "manifest.json", "corpus manifest", pretty=False)
    _self_digest(manifest, expected_manifest_sha256, "corpus manifest")
    if manifest.get("schema") != CORPUS_SCHEMA \
            or manifest.get("non_authoritative") is not True:
        raise ValueError("corpus manifest identity is invalid")
    _false(manifest, (
        "protected_fixture_consumed",
        "scored_failure_rows_consumed",
        "training_run_authority",
        "model_authority",
    ), "corpus manifest")
    corpora = manifest.get("corpora")
    expected_files = {"manifest.json"}
    if not isinstance(corpora, Mapping) or set(corpora) != set(ROLES):
        raise ValueError("corpus manifest role inventory is invalid")
    for corpus_role in ROLES:
        role_binding = corpora.get(corpus_role)
        if not isinstance(role_binding, Mapping):
            raise ValueError("corpus manifest role binding is invalid")
        role_file_name = role_binding.get("file_name")
        if not isinstance(role_file_name, str) \
                or Path(role_file_name).name != role_file_name:
            raise ValueError("corpus manifest file name is invalid")
        if role_file_name in expected_files:
            raise ValueError("corpus manifest file names are not unique")
        expected_files.add(role_file_name)
    if {item["path"] for item in initial_inventory} != expected_files:
        raise ValueError("corpus root file set drifted from the manifest")
    binding_value = corpora.get(role) if isinstance(corpora, Mapping) else None
    if not isinstance(binding_value, Mapping):
        raise ValueError("corpus role binding is missing")
    binding = dict(binding_value)
    file_name = binding.get("file_name")
    if not isinstance(file_name, str) or not file_name \
            or Path(file_name).name != file_name:
        raise ValueError("corpus role file name is invalid")
    corpus_path = root / file_name
    raw = _read_regular(corpus_path, immutable=True)
    observed_file = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "byte_length": len(raw),
    }
    if observed_file != {
        "sha256": binding.get("sha256"),
        "byte_length": binding.get("byte_length"),
    }:
        raise ValueError("corpus file binding drifted")
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("corpus JSONL must be nonempty and newline terminated")
    records: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    markers: set[str] = set()
    records_digest = hashlib.sha256()
    records_digest.update(b"[")
    for index, line in enumerate(raw.splitlines(keepends=True)):
        if not line.endswith(b"\n") or line == b"\n":
            raise ValueError(f"corpus record {index} is not canonical JSONL")
        value = strict_loads(line[:-1])
        record = _record(value, role=role, index=index)
        encoded = canonical_bytes(record)
        if line != encoded + b"\n":
            raise ValueError(f"corpus record {index} is not canonical JSON")
        if record["record_id"] in identifiers:
            raise ValueError("corpus record IDs are not unique")
        if record["marker"] in markers:
            raise ValueError("corpus markers are not unique")
        identifiers.add(record["record_id"])
        markers.add(record["marker"])
        if records:
            records_digest.update(b",")
        records_digest.update(encoded)
        records.append(record)
    records_digest.update(b"]")
    if (
        len(records) != binding.get("records")
        or records_digest.hexdigest() != binding.get("records_sha256")
    ):
        raise ValueError("corpus record binding drifted")
    sources = {record["source_fingerprint"] for record in records}
    if len(sources) != manifest.get("source_count"):
        raise ValueError("corpus source count drifted")
    if private_corpus_inventory(root) != initial_inventory:
        raise ValueError("corpus inventory changed during replay")
    return records, {
        "manifest": {
            **manifest_file,
            "manifest_sha256": manifest["manifest_sha256"],
        },
        "corpus": {
            **observed_file,
            "records": len(records),
            "records_sha256": records_digest.hexdigest(),
            "file_name": file_name,
        },
        "source_count": len(sources),
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
    }


def source_disjoint_split(
    records: Sequence[Mapping[str, Any]],
    *,
    role: str,
    modulus: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct the producer's source-level deterministic split."""
    if role not in ROLES or modulus < 2:
        raise ValueError("source split request is invalid")
    sources = sorted({str(record["source_fingerprint"]) for record in records})
    evaluation_sources = {
        source for source in sources
        if int(hashlib.sha256(
            f"{FIT_SCHEMA}\0source-split\0{role}\0{source}".encode("utf-8")
        ).hexdigest(), 16) % modulus == 0
    }
    training = [dict(record) for record in records
                if record["source_fingerprint"] not in evaluation_sources]
    evaluation = [dict(record) for record in records
                  if record["source_fingerprint"] in evaluation_sources]
    if not training or not evaluation:
        raise ValueError("source-disjoint split produced an empty arm")
    training_sources = {record["source_fingerprint"] for record in training}
    held_sources = {record["source_fingerprint"] for record in evaluation}
    if training_sources & held_sources:
        raise ValueError("source-disjoint split leaked a source")
    return training, evaluation, {
        "schema": SPLIT_SCHEMA,
        "modulus": modulus,
        "evaluation_residue": 0,
        "source_count": len(sources),
        "training_source_count": len(training_sources),
        "evaluation_source_count": len(held_sources),
        "training_sources_sha256": canonical_sha256(sorted(training_sources)),
        "evaluation_sources_sha256": canonical_sha256(sorted(held_sources)),
    }


def _stratum(record: Mapping[str, Any], role: str) -> str:
    expected = record["expected"]
    if role == SEMANTIC_ROLE:
        return f"{record['layer']}:passed={str(expected['passed']).lower()}"
    return (
        f"thought:derives={str(expected['derives']).lower()}:"
        f"rule_used={str(expected['rule_used']).lower()}"
    )


def _render_training_example(
    tokenizer: Any,
    record: Mapping[str, Any],
    max_seq_length: int,
) -> dict[str, Any]:
    messages = [dict(message) for message in record["messages"]]
    target = messages[2]["content"]
    sentinel = f"__C_MODELS_ASSISTANT_TARGET_{record['marker']}__"
    if any(sentinel in message["content"] for message in messages):
        raise ValueError("assistant sentinel collides with record content")
    placeholder = [*messages[:2], {"role": "assistant", "content": sentinel}]
    placeholder_text = tokenizer.apply_chat_template(
        placeholder, tokenize=False, add_generation_prompt=False)
    if not isinstance(placeholder_text, str) \
            or placeholder_text.count(sentinel) != 1:
        raise ValueError("saved tokenizer does not preserve assistant sentinel")
    prefix, suffix = placeholder_text.split(sentinel)
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    if full_text != prefix + target + suffix:
        raise ValueError("saved tokenizer transforms the assistant target")
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if not isinstance(token_ids, list) or not isinstance(offsets, list) \
            or len(token_ids) != len(offsets):
        raise ValueError("saved tokenizer returned invalid offsets")
    target_start = len(prefix)
    target_end = target_start + len(target)
    normalized: list[tuple[int, int]] = []
    for index, offset in enumerate(offsets):
        if (
            not isinstance(offset, (list, tuple))
            or len(offset) != 2
            or not all(isinstance(item, int) for item in offset)
        ):
            raise ValueError(f"saved tokenizer offset {index} is invalid")
        start, end = int(offset[0]), int(offset[1])
        if start < 0 or end < start or end > len(full_text):
            raise ValueError(f"saved tokenizer offset {index} is out of bounds")
        normalized.append((start, end))
    target_indexes = [
        index for index, (start, end) in enumerate(normalized)
        if start < target_end and end > target_start
    ]
    if not target_indexes or target_indexes != list(range(
            target_indexes[0], target_indexes[-1] + 1)):
        raise ValueError("assistant target token span is invalid")
    first_target = target_indexes[0]
    for index, (_start, end) in enumerate(normalized[:first_target]):
        if end > target_start:
            raise ValueError(f"masked token {index} overlaps assistant target")
    covered_until = target_start
    for start, end in (normalized[index] for index in target_indexes):
        if start > covered_until:
            raise ValueError("token offsets do not cover assistant target")
        covered_until = max(covered_until, end)
    if covered_until < target_end or len(token_ids) > max_seq_length:
        raise ValueError("assistant target is uncovered or sequence is too long")
    target_tokens = len(token_ids) - first_target
    if target_tokens < 1:
        raise ValueError("assistant target has no load-bearing tokens")
    return {
        "record_id": record["record_id"],
        "source_fingerprint": record["source_fingerprint"],
        "stratum": _stratum(record, str(record["role"])),
        "input_ids": token_ids,
        "labels": [-100] * first_target + token_ids[first_target:],
        "sequence_tokens": len(token_ids),
        "target_tokens": target_tokens,
        "assistant_boundary_token_overlaps_prefix": (
            normalized[first_target][0] < target_start),
    }


def _percentile(values: Sequence[int], numerator: int) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, (len(ordered) * numerator) // 100)]


def _selection_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize an empty selection")
    sequences = [int(record["sequence_tokens"]) for record in records]
    targets = [int(record["target_tokens"]) for record in records]
    return {
        "records": len(records),
        "sequence_tokens_min": min(sequences),
        "sequence_tokens_p50": _percentile(sequences, 50),
        "sequence_tokens_p95": _percentile(sequences, 95),
        "sequence_tokens_max": max(sequences),
        "target_tokens_min": min(targets),
        "target_tokens_p50": _percentile(targets, 50),
        "target_tokens_max": max(targets),
        "assistant_boundary_overlap_records": sum(bool(
            record["assistant_boundary_token_overlaps_prefix"])
            for record in records),
        "strata": dict(sorted(Counter(
            str(record["stratum"]) for record in records).items())),
    }


def _canonical_sequence_sha256(values: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    digest.update(b"[")
    for index, value in enumerate(values):
        if index:
            digest.update(b",")
        digest.update(canonical_bytes(value))
    digest.update(b"]")
    return digest.hexdigest()


def _decoded_projection_sha256(
    tokenizer: Any, tokenized: Sequence[Mapping[str, Any]],
) -> str:
    digest = hashlib.sha256()
    digest.update(b"[")
    for index, record in enumerate(tokenized):
        input_ids = record.get("input_ids")
        if not isinstance(input_ids, list) or not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in input_ids):
            raise ValueError("saved-tokenizer input IDs are invalid")
        decoded = tokenizer.decode(
            input_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, str):
            raise ValueError("saved tokenizer decode did not return text")
        if index:
            digest.update(b",")
        digest.update(canonical_bytes(decoded))
    digest.update(b"]")
    return digest.hexdigest()


def _tokenizer_replay_binding(
    tokenizer: Any, tokenized: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    chat_template = tokenizer.chat_template
    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError("saved tokenizer has no chat template")
    vocabulary = tokenizer.get_vocab()
    if (
        not isinstance(vocabulary, Mapping)
        or not vocabulary
        or not all(
            isinstance(token, str)
            and isinstance(index, int)
            and not isinstance(index, bool)
            and index >= 0
            for token, index in vocabulary.items()
        )
        or len(set(vocabulary.values())) != len(vocabulary)
    ):
        raise ValueError("saved tokenizer vocabulary mapping is invalid")
    special_ids = tokenizer.all_special_ids
    if not isinstance(special_ids, list) or not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in special_ids):
        raise ValueError("saved tokenizer special-token IDs are invalid")
    return {
        "schema": TOKENIZER_REPLAY_SCHEMA,
        "records": len(tokenized),
        "class": type(tokenizer).__name__,
        "vocabulary_entries": len(vocabulary),
        "vocabulary_sha256": canonical_sha256(sorted(vocabulary.items())),
        "tokenizer_length": len(tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "chat_template_sha256": hashlib.sha256(
            chat_template.encode("utf-8")).hexdigest(),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "all_special_ids": list(special_ids),
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "model_max_length": tokenizer.model_max_length,
        "training_projection_sha256": _canonical_sequence_sha256(tokenized),
        "decoded_projection_sha256": _decoded_projection_sha256(
            tokenizer, tokenized),
        "authority": False,
    }


def replay_saved_tokenizer(
    tokenizer_dir: str | os.PathLike[str],
    records: Sequence[Mapping[str, Any]],
    max_seq_length: int,
) -> dict[str, Any]:
    """Independently replay every saved-tokenizer training projection."""
    from transformers import AutoTokenizer

    root = _root(tokenizer_dir, "saved tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    tokenized = []
    for index, record in enumerate(records, start=1):
        tokenized.append(_render_training_example(
            tokenizer, record, max_seq_length))
        if index % 500 == 0 or index == len(records):
            print(
                f"independently replayed saved tokenizer "
                f"{index}/{len(records)} records",
                flush=True,
            )
    return _tokenizer_replay_binding(tokenizer, tokenized)


def stratum_round_robin_order(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    gradient_accumulation_steps: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently reconstruct the producer's balanced dataset order."""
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
        if {
            stratum: sum(record["stratum"] == stratum for record in group)
            for stratum in strata
        } != {stratum: expected_per_stratum for stratum in strata}:
            raise ValueError("optimizer group is not exactly stratum balanced")
    return ordered, {
        "schema": STRATUM_ORDER_SCHEMA,
        "strategy": STRATUM_ROUND_ROBIN,
        "seed": seed,
        "strata": strata,
        "records_per_stratum": records_per_stratum,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "optimizer_groups": len(optimizer_groups),
        "dataset_record_ids_sha256": canonical_sha256([
            record["record_id"] for record in ordered
        ]),
        "optimizer_group_strata_sha256": canonical_sha256([
            [record["stratum"] for record in group]
            for group in optimizer_groups
        ]),
    }


def replay_tokenizer_selection(
    tokenizer_dir: str | os.PathLike[str],
    records: Sequence[Mapping[str, Any]],
    *,
    role: str,
    max_seq_length: int,
    modulus: int,
    run_config_schema: str,
    seed: int,
    gradient_accumulation_steps: int,
    include_saved_replay: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Retokenize every record and reproduce the full source split."""
    from transformers import AutoTokenizer

    root = _root(tokenizer_dir, "saved tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("saved tokenizer has no chat template")
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("saved tokenizer lacks pad or EOS token")
    tokenized = []
    for index, record in enumerate(records, start=1):
        tokenized.append(_render_training_example(
            tokenizer, record, max_seq_length))
        if index % 500 == 0 or index == len(records):
            print(f"independently retokenized {index}/{len(records)} records",
                  flush=True)
    training, evaluation, split = source_disjoint_split(
        tokenized, role=role, modulus=modulus)
    sampling = None
    if run_config_schema == BALANCED_RUN_CONFIG_SCHEMA:
        training, sampling = stratum_round_robin_order(
            training,
            seed=seed,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
    elif run_config_schema != RUN_CONFIG_SCHEMA:
        raise ValueError("training run-config schema is unsupported")
    selection = {
        "training_record_ids_sha256": canonical_sha256(sorted(
            record["record_id"] for record in training)),
        "evaluation_record_ids_sha256": canonical_sha256(sorted(
            record["record_id"] for record in evaluation)),
        "training": _selection_summary(training),
        "evaluation": _selection_summary(evaluation),
        "full_corpus": _selection_summary(tokenized),
    }
    if sampling is not None:
        selection["sampling"] = sampling
    tokenizer_evidence = {
        "class": type(tokenizer).__name__,
        "chat_template_sha256": hashlib.sha256(
            tokenizer.chat_template.encode("utf-8")).hexdigest(),
        "effective_pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if include_saved_replay:
        tokenizer_evidence["saved_replay"] = _tokenizer_replay_binding(
            tokenizer, tokenized)
    return tokenizer_evidence, selection, split


def validate_adapter(
    adapter_dir: str | os.PathLike[str],
    *,
    base_repository: str,
    base_revision: str,
    expected_config_sha256: str,
    expected_trainable_parameters: int,
) -> dict[str, int]:
    """Open every saved LoRA tensor and require exact finite element count."""
    import torch
    from safetensors import safe_open

    root = _root(adapter_dir, "adapter root")
    config_path = root / "adapter_config.json"
    config_raw = _read_regular(config_path, immutable=False)
    config = strict_loads(config_raw)
    if not isinstance(config, Mapping):
        raise ValueError("adapter config must be an object")
    if hashlib.sha256(config_raw).hexdigest() != _sha256(
            expected_config_sha256, "adapter config digest"):
        raise ValueError("adapter config digest drifted")
    expected_config = {
        "base_model_name_or_path": base_repository,
        "revision": base_revision,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_rslora": True,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueError(f"adapter config {key} drifted")
    target_modules = config.get("target_modules")
    if not isinstance(target_modules, list) \
            or set(target_modules) != set(TARGET_MODULES):
        raise ValueError("adapter target modules drifted")
    weight_files = sorted(root.glob("*.safetensors"))
    if [path.name for path in weight_files] != ["adapter_model.safetensors"]:
        raise ValueError("adapter must contain one canonical safetensors file")
    weight_binding = _hash_regular(weight_files[0], immutable=False)
    tensor_count = 0
    tensor_elements = 0
    with safe_open(weight_files[0], framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if not keys:
            raise ValueError("adapter safetensors file is empty")
        for key in keys:
            if ".lora_A." not in key and ".lora_B." not in key:
                raise ValueError(f"adapter tensor is not a LoRA factor: {key}")
            tensor = handle.get_tensor(key)
            if not tensor.is_floating_point():
                raise ValueError(f"adapter tensor is not floating point: {key}")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"adapter tensor contains non-finite values: {key}")
            tensor_count += 1
            tensor_elements += tensor.numel()
    if _hash_regular(weight_files[0], immutable=False) != weight_binding:
        raise ValueError("adapter safetensors changed while being inspected")
    if tensor_elements != expected_trainable_parameters:
        raise ValueError("adapter tensor elements do not match trainable parameters")
    return {"tensor_count": tensor_count, "tensor_elements": tensor_elements}


def validate_fit_probe(
    fit_probe_dir: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    role: str,
    corpus_binding: Mapping[str, Any],
    base_repository: str,
    base_revision: str,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay the producer-independent fit packet and return its run binding."""
    root = _root(fit_probe_dir, "fit-probe root")
    inventory = immutable_inventory(
        root, excluded=frozenset({"manifest.json"}))
    manifest, manifest_file = _json_file(
        root / "manifest.json", "fit-probe manifest", pretty=True)
    _self_digest(manifest, expected_manifest_sha256, "fit-probe manifest")
    if (
        manifest.get("schema") != FIT_SCHEMA
        or manifest.get("mode") != "bounded_fit_probe"
        or manifest.get("non_authoritative") is not True
        or manifest.get("role") != role
    ):
        raise ValueError("fit-probe identity is invalid")
    _false(manifest, (*AUTHORITY_FIELDS, "protected_fixture_consumed",
                      "scored_failure_rows_consumed"), "fit-probe manifest")
    if manifest.get("source_corpus") != dict(corpus_binding):
        raise ValueError("fit-probe source corpus drifted")
    base = manifest.get("base_model")
    if not isinstance(base, Mapping) \
            or base.get("repository") != base_repository \
            or base.get("revision") != base_revision:
        raise ValueError("fit-probe base identity drifted")
    qlora = manifest.get("qlora")
    if not isinstance(qlora, Mapping):
        raise ValueError("fit-probe QLoRA contract is missing")
    for key, expected in QLORA_CONTRACT.items():
        if qlora.get(key) != expected:
            raise ValueError(f"fit-probe QLoRA {key} drifted")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) \
            or artifacts.get("files") != inventory \
            or artifacts.get("files_sha256") != canonical_sha256(inventory):
        raise ValueError("fit-probe artifact inventory drifted")
    training = manifest.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("fit-probe training evidence is missing")
    _finite_values(training, "fit-probe training evidence")
    for key, loss_key in (("train_metrics", "train_loss"),
                          ("evaluation_metrics", "eval_loss")):
        metrics = training.get(key)
        if not isinstance(metrics, Mapping) \
                or not isinstance(metrics.get(loss_key), (int, float)):
            raise ValueError(f"fit-probe {key} lacks {loss_key}")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping) or runtime.get("visible_gpu_count") != 1:
        raise ValueError("fit-probe runtime contract drifted")
    tokenizer = manifest.get("tokenizer")
    saved_replay = (
        tokenizer.get("saved_replay")
        if isinstance(tokenizer, Mapping) else None
    )
    if records is not None and saved_replay is not None:
        max_seq_length = tokenizer.get("max_seq_length")
        if not isinstance(saved_replay, Mapping) \
                or not isinstance(max_seq_length, int):
            raise ValueError("fit-probe saved-tokenizer evidence is invalid")
        observed_replay = replay_saved_tokenizer(
            root / "tokenizer", records, max_seq_length)
        if observed_replay != dict(saved_replay):
            raise ValueError("fit-probe saved-tokenizer replay drifted")
    return ({
        "schema": FIT_SCHEMA,
        "path": str(root),
        "manifest_file": manifest_file,
        "manifest_sha256": manifest["manifest_sha256"],
        "implementation": manifest.get("implementation"),
        "base_model": dict(base),
        "qlora": dict(qlora),
        "runtime": dict(runtime),
        "artifacts": dict(artifacts),
        "authority": False,
    }, manifest)


def _snapshot_inventory(root: Path) -> list[dict[str, Any]]:
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"base snapshot contains a non-file: {path}")
        result.append({
            "path": path.relative_to(root).as_posix(),
            **_hash_following_snapshot_link(path),
        })
    if not result:
        raise ValueError("base snapshot inventory is empty")
    return result


def _hash_following_snapshot_link(path: Path) -> dict[str, Any]:
    target = path.resolve()
    if not target.is_file():
        raise ValueError(f"base snapshot entry does not resolve to a file: {path}")
    digest = hashlib.sha256()
    byte_length = 0
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            byte_length += len(chunk)
    return {"sha256": digest.hexdigest(), "byte_length": byte_length}


def validate_base_snapshot(
    snapshot_dir: str | os.PathLike[str],
    *,
    expected_binding: Mapping[str, Any],
    base_repository: str,
    base_revision: str,
) -> dict[str, Any]:
    """Rehash the complete pinned base snapshot, following HF blob links."""
    root = _root(snapshot_dir, "base snapshot")
    if root.name != base_revision:
        raise ValueError("base snapshot directory is not the pinned revision")
    if expected_binding.get("repository") != base_repository \
            or expected_binding.get("revision") != base_revision:
        raise ValueError("base snapshot identity drifted")
    if (root / "consolidated.safetensors").exists():
        raise ValueError("base snapshot contains duplicate consolidated weights")
    inventory = _snapshot_inventory(root)
    shards = sorted(root.glob("model-*.safetensors"))
    if not shards or not (root / "model.safetensors.index.json").is_file():
        raise ValueError("base snapshot lacks indexed safetensor shards")
    if inventory != expected_binding.get("files") \
            or canonical_sha256(inventory) != expected_binding.get("files_sha256"):
        raise ValueError("base snapshot inventory drifted")
    if len(shards) != expected_binding.get("weight_shards") \
            or sum(item["byte_length"] for item in inventory) != \
            expected_binding.get("total_bytes"):
        raise ValueError("base snapshot size or shard count drifted")
    return {"files": len(inventory), "weight_shards": len(shards)}


def _git_output(repo: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            f"Git implementation replay failed: "
            f"{result.stderr.decode('utf-8', errors='replace').strip()}")
    return result.stdout


def validate_implementation(
    implementation: Mapping[str, Any],
    *,
    repo_root: str | os.PathLike[str],
    expected_commit: str,
    expected_tree: str,
) -> None:
    """Reopen exact implementation blobs from the named Git commit."""
    repo = _root(repo_root, "implementation repository")
    commit = _git_sha(expected_commit, "expected implementation commit")
    tree = _git_sha(expected_tree, "expected implementation tree")
    if implementation.get("commit") != commit \
            or implementation.get("tree") != tree:
        raise ValueError("implementation Git identity drifted")
    observed_tree = _git_output(repo, "rev-parse", f"{commit}^{{tree}}").decode(
        "ascii").strip()
    if observed_tree != tree:
        raise ValueError("implementation commit does not resolve to expected tree")
    for key in ("training_script", "fit_script", "requirements"):
        binding = implementation.get(key)
        if not isinstance(binding, Mapping):
            raise ValueError(f"implementation {key} binding is missing")
        relative = binding.get("path")
        if not isinstance(relative, str) or not relative \
                or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"implementation {key} path is invalid")
        payload = _git_output(repo, "show", f"{commit}:{relative}")
        observed = {
            "path": relative,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "byte_length": len(payload),
        }
        if dict(binding) != observed:
            raise ValueError(f"implementation {key} blob drifted")


def _training_config(
    value: Mapping[str, Any], training_records: int, run_config_schema: str,
) -> int:
    exact = {
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "optimizer": "adamw_torch_fused",
        "scheduler": "constant",
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_use_reentrant": False,
        "bf16": True,
        "tf32": True,
        "auto_find_batch_size": False,
        "full_kernel_determinism": False,
    }
    for key, expected in exact.items():
        if value.get(key) != expected:
            raise ValueError(f"training configuration {key} drifted")
    if run_config_schema == RUN_CONFIG_SCHEMA:
        sampling = {
            "train_sampling_strategy": GROUP_BY_LENGTH,
        }
        forbidden = "trainer_sampling_strategy"
    elif run_config_schema == BALANCED_RUN_CONFIG_SCHEMA:
        sampling = {
            "train_sampling_strategy": STRATUM_ROUND_ROBIN,
            "trainer_sampling_strategy": "sequential",
        }
        forbidden = None
    else:
        raise ValueError("training run-config schema is unsupported")
    for key, expected in sampling.items():
        if value.get(key) != expected:
            raise ValueError(f"training configuration {key} drifted")
    if forbidden is not None and forbidden in value:
        raise ValueError(f"training configuration {forbidden} is unexpected")
    evaluation_strategy = value.get("evaluation_strategy")
    evaluation_source = value.get("evaluation_metrics_source")
    if evaluation_strategy is None and evaluation_source is None:
        pass
    elif (
        evaluation_strategy != EVALUATION_STRATEGY
        or evaluation_source != TERMINAL_EVALUATION_SOURCE
    ):
        raise ValueError("training evaluation binding is invalid")
    integers = (
        "seed", "epochs", "gradient_accumulation_steps", "save_steps",
        "logging_steps", "expected_optimizer_updates",
    )
    if any(not isinstance(value.get(key), int) or value[key] < 1
           for key in integers):
        raise ValueError("training integer configuration is invalid")
    learning_rate = value.get("learning_rate")
    if not isinstance(learning_rate, (int, float)) \
            or not 0.0 < float(learning_rate) <= 1e-2:
        raise ValueError("training learning rate is invalid")
    expected_updates = math.ceil(
        training_records / int(value["gradient_accumulation_steps"])) * int(
            value["epochs"])
    if value.get("expected_optimizer_updates") != expected_updates:
        raise ValueError("training optimizer-update geometry drifted")
    return expected_updates


def _metrics(value: Any, loss_key: str, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) \
            or not isinstance(value.get(loss_key), (int, float)):
        raise ValueError(f"{label} lacks {loss_key}")
    _finite_values(value, label)
    return value


def _terminal_epoch_evaluation_metrics(
    trainer_state: Mapping[str, Any], *, expected_global_step: int,
) -> dict[str, Any]:
    """Independently reconstruct one terminal epoch-evaluation record."""
    history = trainer_state.get("log_history")
    if not isinstance(history, list) \
            or any(not isinstance(item, Mapping) for item in history):
        raise ValueError("trainer log history is invalid")
    terminal = [
        item for item in history
        if item.get("step") == expected_global_step and "eval_loss" in item
    ]
    if len(terminal) != 1:
        raise ValueError(
            "trainer must bind exactly one terminal epoch evaluation")
    metrics = {
        key: value for key, value in terminal[0].items() if key != "step"
    }
    _metrics(metrics, "eval_loss", "terminal epoch evaluation")
    return metrics


def _require_terminal_epoch_evaluation_metrics(
    published_metrics: Mapping[str, Any],
    trainer_state: Mapping[str, Any],
    *,
    expected_global_step: int,
) -> None:
    expected = _terminal_epoch_evaluation_metrics(
        trainer_state, expected_global_step=expected_global_step)
    if dict(published_metrics) != expected:
        raise ValueError("evaluation metrics drifted from terminal epoch history")


def validate_training_packet(
    packet_dir: str | os.PathLike[str],
    *,
    expected_manifest_sha256: str,
    corpus_dir: str | os.PathLike[str],
    expected_corpus_manifest_sha256: str,
    fit_probe_dir: str | os.PathLike[str],
    expected_fit_probe_manifest_sha256: str,
    base_snapshot_dir: str | os.PathLike[str],
    role: str,
    base_repository: str,
    base_revision: str,
    implementation_repo: str | os.PathLike[str],
    expected_implementation_commit: str,
    expected_implementation_tree: str,
) -> dict[str, Any]:
    """Replay all independent inputs and the complete immutable output packet."""
    if role not in ROLES:
        raise ValueError("expected role is invalid")
    _git_sha(base_revision, "base revision")
    root = _root(packet_dir, "training packet")
    artifacts = immutable_inventory(
        root, excluded=frozenset({"manifest.json"}))
    manifest, manifest_file = _json_file(
        root / "manifest.json", "training manifest", pretty=True)
    _self_digest(manifest, expected_manifest_sha256, "training manifest")
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("mode") != "full_role_qlora_training"
        or manifest.get("non_authoritative") is not True
        or manifest.get("role") != role
    ):
        raise ValueError("training manifest identity is invalid")
    _false(manifest, (*AUTHORITY_FIELDS, "protected_fixture_consumed",
                      "scored_failure_rows_consumed"), "training manifest")
    artifact_binding = manifest.get("artifacts")
    if not isinstance(artifact_binding, Mapping) \
            or artifact_binding.get("files") != artifacts \
            or artifact_binding.get("files_sha256") != canonical_sha256(artifacts):
        raise ValueError("training artifact inventory drifted")

    run_binding = manifest.get("run_config")
    if not isinstance(run_binding, Mapping):
        raise ValueError("training run-config binding is missing")
    run_config, run_file = _json_file(
        root / "evidence" / "run-config.json", "run config", pretty=True)
    run_config_schema = run_config.get("schema")
    if run_config_schema not in RUN_CONFIG_SCHEMAS \
            or run_config.get("role") != role \
            or run_binding.get("sha256") != canonical_sha256(run_config):
        raise ValueError("run-config identity or digest drifted")
    expected_run_file = run_binding.get("file")
    if not isinstance(expected_run_file, Mapping) \
            or dict(expected_run_file) != {
                "path": "evidence/run-config.json", **run_file}:
        raise ValueError("run-config output-file binding drifted")
    if run_binding.get("work_file") != run_file:
        raise ValueError("run-config work/output binding drifted")
    _false(run_config, (*AUTHORITY_FIELDS, "protected_fixture_consumed",
                        "scored_failure_rows_consumed"), "run config")

    implementation = run_config.get("implementation")
    if not isinstance(implementation, Mapping) \
            or manifest.get("implementation") != implementation:
        raise ValueError("training implementation binding drifted")
    validate_implementation(
        implementation,
        repo_root=implementation_repo,
        expected_commit=expected_implementation_commit,
        expected_tree=expected_implementation_tree,
    )
    configured_work = run_config.get("work_dir")
    configured_output = run_config.get("output_dir")
    if not isinstance(configured_work, str) \
            or not Path(configured_work).is_absolute() \
            or not isinstance(configured_output, str) \
            or not Path(configured_output).is_absolute() \
            or Path(configured_output).resolve() != root:
        raise ValueError("run-config work/output paths drifted")
    work_root = Path(configured_work).resolve()
    if work_root == root or work_root.is_relative_to(root) \
            or root.is_relative_to(work_root):
        raise ValueError("run-config work/output paths overlap")

    records, corpus_binding = validate_corpus(
        corpus_dir,
        role=role,
        expected_manifest_sha256=expected_corpus_manifest_sha256,
    )
    if manifest.get("source_corpus") != corpus_binding \
            or run_config.get("source_corpus") != corpus_binding:
        raise ValueError("training source-corpus binding drifted")
    fit_binding, fit_manifest = validate_fit_probe(
        fit_probe_dir,
        expected_manifest_sha256=expected_fit_probe_manifest_sha256,
        role=role,
        corpus_binding=corpus_binding,
        base_repository=base_repository,
        base_revision=base_revision,
        records=records,
    )
    if manifest.get("fit_probe") != fit_binding \
            or run_config.get("fit_probe") != fit_binding:
        raise ValueError("training fit-probe binding drifted")

    base_binding = manifest.get("base_model")
    if not isinstance(base_binding, Mapping) \
            or run_config.get("base_model") != base_binding:
        raise ValueError("training base-model binding drifted")
    base_result = validate_base_snapshot(
        base_snapshot_dir,
        expected_binding=base_binding,
        base_repository=base_repository,
        base_revision=base_revision,
    )

    source_split = manifest.get("source_split")
    if not isinstance(source_split, Mapping) \
            or run_config.get("source_split") != source_split:
        raise ValueError("training source-split binding drifted")
    modulus = source_split.get("modulus")
    if not isinstance(modulus, int) or modulus < 2:
        raise ValueError("training source-split modulus is invalid")
    run_tokenizer = run_config.get("tokenizer")
    if not isinstance(run_tokenizer, Mapping):
        raise ValueError("run-config tokenizer contract is missing")
    published_tokenizer = manifest.get("tokenizer")
    if not isinstance(published_tokenizer, Mapping):
        raise ValueError("training tokenizer evidence is missing")
    saved_replay_value = published_tokenizer.get("saved_replay")
    if saved_replay_value is not None and not isinstance(
            saved_replay_value, Mapping):
        raise ValueError("training saved-tokenizer evidence is invalid")
    max_seq_length = run_tokenizer.get("max_seq_length")
    if not isinstance(max_seq_length, int):
        raise ValueError("run-config maximum sequence length is invalid")
    training_config = run_config.get("training")
    if not isinstance(training_config, Mapping):
        raise ValueError("run-config training contract is missing")
    sampling_seed = training_config.get("seed")
    sampling_accumulation = training_config.get("gradient_accumulation_steps")
    if (
        isinstance(sampling_seed, bool)
        or not isinstance(sampling_seed, int)
        or sampling_seed < 0
        or isinstance(sampling_accumulation, bool)
        or not isinstance(sampling_accumulation, int)
        or sampling_accumulation < 1
    ):
        raise ValueError("run-config sampling geometry is invalid")
    tokenizer_evidence, selection, observed_split = replay_tokenizer_selection(
        root / "tokenizer",
        records,
        role=role,
        max_seq_length=max_seq_length,
        modulus=modulus,
        run_config_schema=str(run_config_schema),
        seed=sampling_seed,
        gradient_accumulation_steps=sampling_accumulation,
        include_saved_replay=saved_replay_value is not None,
    )
    if observed_split != source_split \
            or fit_manifest.get("source_split") != source_split:
        raise ValueError("independent source split drifted")
    if manifest.get("selection") != selection \
            or run_config.get("selection") != selection:
        raise ValueError("independent tokenizer selection drifted")
    training_count = selection["training"].get("records")
    evaluation_count = selection["evaluation"].get("records")
    if not isinstance(training_count, int) \
            or not isinstance(evaluation_count, int) \
            or training_count + evaluation_count != len(records) \
            or selection["full_corpus"].get("records") != len(records):
        raise ValueError("training selection record geometry drifted")
    tokenizer = published_tokenizer
    exact_tokenizer_contract = {
        "assistant_prefix_masked": True,
        "assistant_target_exact": True,
        "assistant_boundary_policy": "label_first_token_overlapping_target_v1",
        "truncation_allowed": False,
    }
    for key, expected in exact_tokenizer_contract.items():
        if run_tokenizer.get(key) != expected:
            raise ValueError(f"run-config tokenizer {key} drifted")
    for key, expected in run_tokenizer.items():
        if tokenizer.get(key) != expected:
            raise ValueError(f"training tokenizer {key} drifted")
    for key, expected in tokenizer_evidence.items():
        if tokenizer.get(key) != expected:
            raise ValueError(f"saved tokenizer {key} drifted")
    fit_tokenizer = fit_manifest.get("tokenizer")
    if not isinstance(fit_tokenizer, Mapping) \
            or tokenizer.get("original_pad_token_id") != \
            fit_tokenizer.get("original_pad_token_id"):
        raise ValueError("tokenizer original pad identity drifted from fit")

    expected_updates = _training_config(
        training_config, training_count, str(run_config_schema))
    training = manifest.get("training")
    if not isinstance(training, Mapping):
        raise ValueError("training result evidence is missing")
    for key, expected in training_config.items():
        if training.get(key) != expected:
            raise ValueError(f"training result {key} drifted")
    resumed = training.get("resumed")
    resume_checkpoint = training.get("resume_checkpoint")
    if not isinstance(resumed, bool) \
            or resumed != isinstance(resume_checkpoint, Mapping):
        raise ValueError("training resume evidence is inconsistent")
    if resumed and resume_checkpoint.get("authority") is not False:
        raise ValueError("training resume checkpoint must remain non-authoritative")
    _metrics(training.get("train_metrics"), "train_loss", "train metrics")
    evaluation_metrics = _metrics(
        training.get("evaluation_metrics"), "eval_loss", "evaluation metrics")
    trainer_state, trainer_state_file = _json_file(
        root / "evidence" / "trainer-state.json", "trainer state", pretty=True)
    if training.get("trainer_state") != trainer_state:
        raise ValueError("training trainer-state binding drifted")
    if trainer_state.get("global_step") != expected_updates \
            or trainer_state.get("max_steps") != expected_updates:
        raise ValueError("trainer state does not match optimizer-update geometry")
    if training_config.get("evaluation_metrics_source") is not None:
        _require_terminal_epoch_evaluation_metrics(
            evaluation_metrics,
            trainer_state,
            expected_global_step=expected_updates,
        )
    if not any(item.get("path") == "evidence/trainer-state.json"
               and item.get("sha256") == trainer_state_file["sha256"]
               and item.get("byte_length") == trainer_state_file["byte_length"]
               for item in artifacts):
        raise ValueError("trainer-state file is absent from artifact inventory")

    runtime = manifest.get("runtime")
    run_runtime = run_config.get("runtime")
    if not isinstance(runtime, Mapping) or not isinstance(run_runtime, Mapping) \
            or runtime.get("packages") != run_runtime.get("packages") \
            or run_runtime.get("visible_gpu_count_required") != 1 \
            or runtime.get("visible_gpu_count") != 1:
        raise ValueError("training runtime contract drifted")
    _finite_values(runtime, "training runtime")
    for key in ("gpu_total_memory", "peak_allocated_memory",
                "peak_reserved_memory"):
        if not isinstance(runtime.get(key), int) or runtime[key] < 1:
            raise ValueError(f"training runtime {key} is invalid")
    if runtime["peak_allocated_memory"] > runtime["gpu_total_memory"] \
            or runtime["peak_reserved_memory"] > runtime["gpu_total_memory"]:
        raise ValueError("training runtime memory evidence is impossible")

    qlora = manifest.get("qlora")
    run_qlora = run_config.get("qlora")
    if not isinstance(qlora, Mapping) or not isinstance(run_qlora, Mapping):
        raise ValueError("training QLoRA evidence is missing")
    for key, expected in QLORA_CONTRACT.items():
        if qlora.get(key) != expected or run_qlora.get(key) != expected:
            raise ValueError(f"training QLoRA {key} drifted")
    trainable = qlora.get("trainable_parameters")
    total = qlora.get("total_parameters")
    if not isinstance(trainable, int) or not isinstance(total, int) \
            or not 0 < trainable < total:
        raise ValueError("training QLoRA parameter boundary is invalid")
    adapter_result = validate_adapter(
        root / "adapter",
        base_repository=base_repository,
        base_revision=base_revision,
        expected_config_sha256=_sha256(
            artifact_binding.get("adapter_config_sha256"),
            "training adapter-config digest",
        ),
        expected_trainable_parameters=trainable,
    )
    return {
        "schema": SCHEMA,
        "packet_path": str(root),
        "manifest_file": manifest_file,
        "manifest_sha256": manifest["manifest_sha256"],
        "role": role,
        "training_records": selection["training"]["records"],
        "evaluation_records": selection["evaluation"]["records"],
        "optimizer_updates": expected_updates,
        "adapter": adapter_result,
        "base_snapshot": base_result,
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
        **{key: False for key in AUTHORITY_FIELDS},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--expected-corpus-manifest-sha256", required=True)
    parser.add_argument("--fit-probe-dir", required=True)
    parser.add_argument("--expected-fit-probe-manifest-sha256", required=True)
    parser.add_argument("--base-snapshot-dir", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--implementation-repo", default=str(REPO_ROOT))
    parser.add_argument("--expected-implementation-commit", required=True)
    parser.add_argument("--expected-implementation-tree", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = validate_training_packet(
        args.packet_dir,
        expected_manifest_sha256=args.expected_manifest_sha256,
        corpus_dir=args.corpus_dir,
        expected_corpus_manifest_sha256=(
            args.expected_corpus_manifest_sha256),
        fit_probe_dir=args.fit_probe_dir,
        expected_fit_probe_manifest_sha256=(
            args.expected_fit_probe_manifest_sha256),
        base_snapshot_dir=args.base_snapshot_dir,
        role=args.role,
        base_repository=args.base_repository,
        base_revision=args.base_revision,
        implementation_repo=args.implementation_repo,
        expected_implementation_commit=args.expected_implementation_commit,
        expected_implementation_tree=args.expected_implementation_tree,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
