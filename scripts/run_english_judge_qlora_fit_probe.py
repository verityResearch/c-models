#!/usr/bin/env python3
"""Run a bounded, non-authoritative QLoRA fit probe for one judge role."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from holdout_v2_builder_common import (  # noqa: E402
    canonical_sha256,
    read_regular_json_binding,
    read_regular_records_binding,
)


SCHEMA = "english-judge-qlora-fit-probe-v1"
TOKENIZER_REPLAY_SCHEMA = "english-judge-tokenizer-replay-v1"
CORPUS_SCHEMA = "english-judge-training-corpus-v1"
RECORD_SCHEMA = "english-judge-sft-record-v1"
SEMANTIC_ROLE = "semantic_adversarial"
THOUGHT_ROLE = "thought"
ROLES = (SEMANTIC_ROLE, THOUGHT_ROLE)
CORPUS_KEYS = {
    SEMANTIC_ROLE: "semantic_adversarial",
    THOUGHT_ROLE: "thought",
}
REQUIRED_PACKAGE_VERSIONS = {
    "accelerate": "1.14.0",
    "bitsandbytes": "0.50.1",
    "huggingface-hub": "1.27.0",
    "peft": "0.20.0",
    "safetensors": "0.8.0",
    "tokenizers": "0.22.2",
    "torch": "2.13.0+cu130",
    "transformers": "5.15.0",
}
TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
MODEL_ALLOW_PATTERNS = (
    "LICENSE*",
    "README.md",
    "*.json",
    "*.jinja",
    "*.model",
    "*.txt",
    "model-*.safetensors",
)
MODEL_IGNORE_PATTERNS = (
    "consolidated.safetensors",
    "*.bin",
    "*.gguf",
    "*.pt",
    "*.pth",
)
TOKENIZER_SNAPSHOT_FILE_NAMES = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "spiece.model",
    "tekken.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
SNAPSHOT_INDEX_NAME = "model.safetensors.index.json"
MAX_SNAPSHOT_INDEX_BYTES = 8 * 1024 * 1024
MAX_SNAPSHOT_WEIGHT_ENTRIES = 100_000
MAX_SNAPSHOT_SHARDS = 1024
_SNAPSHOT_SHARD = re.compile(r"model-[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors\Z")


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
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _require_revision(value: str) -> str:
    if _REVISION.fullmatch(value) is None:
        raise ValueError("base revision must be an exact lowercase Git SHA")
    return value


def _require_immutable_file(path: Path, label: str) -> None:
    status = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
        raise ValueError(f"{label} must be a singly-linked regular file")
    if stat.S_IMODE(status.st_mode) != 0o444:
        raise ValueError(f"{label} must have mode 0444")


def _validate_messages(record: Mapping[str, Any], label: str) -> None:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(f"{label} messages must contain exactly three entries")
    if [message.get("role") if isinstance(message, Mapping) else None
            for message in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"{label} message roles are invalid")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise ValueError(f"{label} message {index} keys are invalid")
        if not isinstance(message["content"], str) or not message["content"]:
            raise ValueError(f"{label} message {index} content is invalid")
    expected = record.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError(f"{label} expected target must be an object")
    target = _canonical_bytes(expected).decode("utf-8")
    if messages[2]["content"] != target:
        raise ValueError(f"{label} assistant target is not canonical")
    if record.get("target_sha256") != _sha256_bytes(target.encode("utf-8")):
        raise ValueError(f"{label} target digest drifted")


def _validate_record(record: Any, role: str, label: str) -> dict[str, Any]:
    if not isinstance(record, Mapping) or set(record) != {
        "schema",
        "record_id",
        "role",
        "layer",
        "source_fingerprint",
        "family_name",
        "mutation",
        "marker",
        "expected",
        "target_sha256",
        "messages",
    }:
        raise ValueError(f"{label} keys are invalid")
    row = dict(record)
    if row["schema"] != RECORD_SCHEMA or row["role"] != role:
        raise ValueError(f"{label} schema or role is invalid")
    for key in ("record_id", "family_name", "mutation"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"{label} {key} is invalid")
    _require_sha256(row["source_fingerprint"], f"{label} source fingerprint")
    marker = row["marker"]
    if (
        not isinstance(marker, str)
        or len(marker) != 16
        or any(character not in "0123456789abcdef" for character in marker)
    ):
        raise ValueError(f"{label} marker is invalid")
    expected = row["expected"]
    if role == SEMANTIC_ROLE:
        if row["layer"] not in {"semantic", "adversarial"}:
            raise ValueError(f"{label} semantic layer is invalid")
        if not isinstance(expected, Mapping) or type(expected.get("passed")) is not bool:
            raise ValueError(f"{label} semantic target is invalid")
    else:
        if row["layer"] != "thought":
            raise ValueError(f"{label} thought layer is invalid")
        if (
            not isinstance(expected, Mapping)
            or type(expected.get("derives")) is not bool
            or type(expected.get("rule_used")) is not bool
        ):
            raise ValueError(f"{label} thought target is invalid")
    _validate_messages(row, label)
    return row


def load_bound_corpus(
    corpus_dir: str | os.PathLike[str], role: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one immutable role corpus and replay its manifest binding."""
    if role not in ROLES:
        raise ValueError(f"unsupported role: {role}")
    supplied_root = Path(corpus_dir)
    if supplied_root.is_symlink():
        raise ValueError("corpus directory must not be a symlink")
    root = supplied_root.resolve()
    if not root.is_dir():
        raise ValueError("corpus directory must be a real directory")
    manifest_path = root / "manifest.json"
    _require_immutable_file(manifest_path, "corpus manifest")
    manifest_value, manifest_file_binding = read_regular_json_binding(
        manifest_path)
    if not isinstance(manifest_value, Mapping):
        raise ValueError("corpus manifest must be an object")
    manifest = dict(manifest_value)
    if manifest.get("schema") != CORPUS_SCHEMA:
        raise ValueError("corpus manifest schema is invalid")
    body = {key: value for key, value in manifest.items()
            if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != canonical_sha256(body):
        raise ValueError("corpus manifest self-digest mismatch")
    if manifest.get("non_authoritative") is not True:
        raise ValueError("corpus must remain non-authoritative")
    for key in (
        "protected_fixture_consumed",
        "scored_failure_rows_consumed",
        "training_run_authority",
        "model_authority",
    ):
        if manifest.get(key) is not False:
            raise ValueError(f"corpus manifest {key} must be false")
    corpora = manifest.get("corpora")
    corpus_key = CORPUS_KEYS[role]
    if not isinstance(corpora, Mapping) or not isinstance(
            corpora.get(corpus_key), Mapping):
        raise ValueError("role corpus binding is missing")
    binding = dict(corpora[corpus_key])
    file_name = binding.get("file_name")
    if not isinstance(file_name, str) or Path(file_name).name != file_name:
        raise ValueError("role corpus file name is invalid")
    corpus_path = root / file_name
    _require_immutable_file(corpus_path, "role corpus")
    raw_records, file_binding = read_regular_records_binding(corpus_path)
    if file_binding != {
        "sha256": _require_sha256(binding.get("sha256"), "role corpus digest"),
        "byte_length": binding.get("byte_length"),
    }:
        raise ValueError("role corpus file binding drifted")
    if binding.get("records") != len(raw_records):
        raise ValueError("role corpus record count drifted")
    if binding.get("records_sha256") != canonical_sha256(raw_records):
        raise ValueError("role corpus record-list digest drifted")
    records = [
        _validate_record(record, role, f"role record {index}")
        for index, record in enumerate(raw_records)
    ]
    record_ids = [record["record_id"] for record in records]
    markers = [record["marker"] for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("role corpus record IDs are not unique")
    if len(markers) != len(set(markers)):
        raise ValueError("role corpus markers are not unique")
    return records, {
        "manifest": {
            **manifest_file_binding,
            "manifest_sha256": manifest["manifest_sha256"],
        },
        "corpus": {
            **file_binding,
            "records": len(records),
            "records_sha256": binding["records_sha256"],
            "file_name": file_name,
        },
        "source_count": manifest.get("source_count"),
        "protected_fixture_consumed": False,
        "scored_failure_rows_consumed": False,
    }


def record_stratum(record: Mapping[str, Any], role: str) -> str:
    expected = record["expected"]
    if role == SEMANTIC_ROLE:
        return f"{record['layer']}:passed={str(expected['passed']).lower()}"
    return (
        f"thought:derives={str(expected['derives']).lower()}:"
        f"rule_used={str(expected['rule_used']).lower()}"
    )


def split_source_disjoint(
    records: Sequence[Mapping[str, Any]],
    role: str,
    modulus: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split all records from one source into the same deterministic arm."""
    if modulus < 2:
        raise ValueError("evaluation modulus must be at least two")
    sources = sorted({str(record["source_fingerprint"]) for record in records})
    evaluation_sources = {
        source for source in sources
        if int(hashlib.sha256(
            f"{SCHEMA}\0source-split\0{role}\0{source}".encode("utf-8")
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
        "schema": "english-judge-fit-probe-source-split-v1",
        "modulus": modulus,
        "evaluation_residue": 0,
        "source_count": len(sources),
        "training_source_count": len(training_sources),
        "evaluation_source_count": len(held_sources),
        "training_sources_sha256": canonical_sha256(sorted(training_sources)),
        "evaluation_sources_sha256": canonical_sha256(sorted(held_sources)),
    }


def render_training_example(
    tokenizer: Any,
    record: Mapping[str, Any],
    max_seq_length: int,
) -> dict[str, Any]:
    """Render one exact chat and mask every token before assistant content."""
    messages = [dict(message) for message in record["messages"]]
    target = messages[2]["content"]
    sentinel = f"__C_MODELS_ASSISTANT_TARGET_{record['marker']}__"
    if any(sentinel in message["content"] for message in messages):
        raise ValueError("assistant sentinel collides with record content")
    placeholder = [*messages[:2], {"role": "assistant", "content": sentinel}]
    placeholder_text = tokenizer.apply_chat_template(
        placeholder, tokenize=False, add_generation_prompt=False)
    if not isinstance(placeholder_text, str) or placeholder_text.count(sentinel) != 1:
        raise ValueError("chat template does not preserve assistant sentinel")
    prefix, suffix = placeholder_text.split(sentinel)
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    if full_text != prefix + target + suffix:
        raise ValueError("chat template transforms the assistant target")
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    full_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if (
        not isinstance(full_ids, list)
        or not isinstance(offsets, list)
        or len(offsets) != len(full_ids)
    ):
        raise ValueError("tokenizer did not return aligned token offsets")
    target_start = len(prefix)
    target_end = target_start + len(target)
    normalized_offsets = []
    for index, offset in enumerate(offsets):
        if (
            not isinstance(offset, (list, tuple))
            or len(offset) != 2
            or not all(isinstance(value, int) for value in offset)
        ):
            raise ValueError(f"token offset {index} is invalid")
        start, end = offset
        if start < 0 or end < start or end > len(full_text):
            raise ValueError(f"token offset {index} is out of bounds")
        normalized_offsets.append((start, end))
    target_token_indexes = [
        index for index, (start, end) in enumerate(normalized_offsets)
        if start < target_end and end > target_start
    ]
    if not target_token_indexes:
        raise ValueError("assistant target has no overlapping tokens")
    first_target_token = target_token_indexes[0]
    if target_token_indexes != list(range(
            first_target_token, target_token_indexes[-1] + 1)):
        raise ValueError("assistant target token span is not contiguous")
    for index, (_start, end) in enumerate(
            normalized_offsets[:first_target_token]):
        if end > target_start:
            raise ValueError(
                f"masked token {index} overlaps the assistant target")
    covered_until = target_start
    for start, end in (
            normalized_offsets[index] for index in target_token_indexes):
        if start > covered_until:
            raise ValueError("assistant target is not fully covered by token offsets")
        covered_until = max(covered_until, end)
    if covered_until < target_end:
        raise ValueError("assistant target is not fully covered by token offsets")
    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"record {record['record_id']} needs {len(full_ids)} tokens, "
            f"above max {max_seq_length}")
    labels = [-100] * first_target_token + full_ids[first_target_token:]
    target_tokens = sum(label != -100 for label in labels)
    if target_tokens < 1:
        raise ValueError("assistant target produced no load-bearing tokens")
    first_start, _first_end = normalized_offsets[first_target_token]
    return {
        "record_id": record["record_id"],
        "source_fingerprint": record["source_fingerprint"],
        "stratum": record_stratum(record, str(record["role"])),
        "input_ids": full_ids,
        "labels": labels,
        "sequence_tokens": len(full_ids),
        "target_tokens": target_tokens,
        "assistant_boundary_token_overlaps_prefix": first_start < target_start,
    }


def tokenize_records(
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    max_seq_length: int,
) -> list[dict[str, Any]]:
    tokenized = []
    total = len(records)
    for index, record in enumerate(records, start=1):
        tokenized.append(render_training_example(
            tokenizer, record, max_seq_length))
        if index % 500 == 0 or index == total:
            print(f"tokenized {index}/{total} role records", flush=True)
    return tokenized


def select_longest_per_stratum(
    records: Sequence[Mapping[str, Any]], count: int,
) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("records per stratum must be positive")
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["stratum"])].append(record)
    selected = []
    for stratum in sorted(grouped):
        choices = sorted(
            grouped[stratum],
            key=lambda record: (
                -int(record["sequence_tokens"]), str(record["record_id"])),
        )
        if len(choices) < count:
            raise ValueError(f"stratum {stratum} has only {len(choices)} records")
        selected.extend(dict(record) for record in choices[:count])
    return selected


def collate_tokenized(
    features: Sequence[Mapping[str, Any]], pad_token_id: int,
) -> dict[str, Any]:
    import torch

    if not features:
        raise ValueError("cannot collate an empty batch")
    width = max(len(feature["input_ids"]) for feature in features)
    input_ids = []
    attention_masks = []
    labels = []
    for feature in features:
        active = len(feature["input_ids"])
        padding = width - active
        input_ids.append(list(feature["input_ids"]) + [pad_token_id] * padding)
        attention_masks.append([1] * active + [0] * padding)
        labels.append(list(feature["labels"]) + [-100] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class _RecordDataset:
    def __init__(self, records: Sequence[Mapping[str, Any]]):
        self._records = [dict(record) for record in records]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self._records[index]
        return {
            "input_ids": record["input_ids"],
            "labels": record["labels"],
        }


def _percentile(values: Sequence[int], numerator: int, denominator: int) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, (len(ordered) * numerator) // denominator)
    return ordered[index]


def tokenization_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sequences = [int(record["sequence_tokens"]) for record in records]
    targets = [int(record["target_tokens"]) for record in records]
    return {
        "records": len(records),
        "sequence_tokens_min": min(sequences),
        "sequence_tokens_p50": _percentile(sequences, 50, 100),
        "sequence_tokens_p95": _percentile(sequences, 95, 100),
        "sequence_tokens_max": max(sequences),
        "target_tokens_min": min(targets),
        "target_tokens_p50": _percentile(targets, 50, 100),
        "target_tokens_max": max(targets),
        "assistant_boundary_overlap_records": sum(
            bool(record["assistant_boundary_token_overlaps_prefix"])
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
        digest.update(_canonical_bytes(value))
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
            raise ValueError("tokenized input IDs are invalid")
        decoded = tokenizer.decode(
            input_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, str):
            raise ValueError("tokenizer decode did not return text")
        if index:
            digest.update(b",")
        digest.update(_canonical_bytes(decoded))
    digest.update(b"]")
    return digest.hexdigest()


def tokenizer_replay_binding(
    tokenizer: Any, tokenized: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind exact saved-tokenizer behavior without exposing source rows."""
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
    """Reload a tokenizer artifact and replay every training projection."""
    from transformers import AutoTokenizer

    root = Path(tokenizer_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("saved tokenizer must be a real directory")
    tokenizer = AutoTokenizer.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    tokenized = tokenize_records(tokenizer, records, max_seq_length)
    return tokenizer_replay_binding(tokenizer, tokenized)


def save_snapshot_tokenizer(
    snapshot_dir: str | os.PathLike[str],
    tokenizer_dir: str | os.PathLike[str],
    *,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    expected_tokenized: Sequence[Mapping[str, Any]],
    max_seq_length: int,
) -> dict[str, Any]:
    """Mirror authenticated tokenizer files and prove exact reload parity."""
    snapshot = Path(snapshot_dir)
    output = Path(tokenizer_dir)
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("tokenizer snapshot must be a real directory")
    if os.path.lexists(output):
        raise FileExistsError("saved tokenizer directory already exists")
    if len(records) != len(expected_tokenized):
        raise ValueError("tokenizer replay record count drifted")
    output.mkdir(mode=0o700)
    copied = []
    for file_name in TOKENIZER_SNAPSHOT_FILE_NAMES:
        source = snapshot / file_name
        if not source.is_file():
            continue
        destination = output / file_name
        shutil.copyfile(source, destination, follow_symlinks=True)
        copied.append(file_name)
    if "tokenizer_config.json" not in copied:
        raise ValueError("base snapshot lacks tokenizer_config.json")
    vocabulary_names = {
        str(value) for value in tokenizer.vocab_files_names.values()
        if isinstance(value, str) and Path(value).name == value
    }
    if not vocabulary_names.intersection(copied):
        raise ValueError("base snapshot lacks a recognized tokenizer vocabulary")
    expected = tokenizer_replay_binding(tokenizer, expected_tokenized)
    observed = replay_saved_tokenizer(output, records, max_seq_length)
    if observed != expected:
        raise ValueError(
            "saved tokenizer is not exactly equivalent to the held tokenizer")
    return observed


def _file_binding(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    byte_length = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            byte_length += len(chunk)
    return {"sha256": digest.hexdigest(), "byte_length": byte_length}


def file_inventory(root: Path) -> list[dict[str, Any]]:
    inventory = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"artifact inventory contains a non-file: {path}")
        relative = path.relative_to(root).as_posix()
        print(f"hashing {relative}", flush=True)
        inventory.append({"path": relative, **_file_binding(path)})
    if not inventory:
        raise ValueError("artifact inventory is empty")
    return inventory


def _git_identity() -> dict[str, str]:
    status = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
        check=True, capture_output=True, text=True)
    if status.stdout:
        raise ValueError("tracked repository state must be clean for a fit probe")
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD^{commit}"],
        check=True, capture_output=True, text=True).stdout.strip()
    tree = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD^{tree}"],
        check=True, capture_output=True, text=True).stdout.strip()
    return {"commit": commit, "tree": tree}


def validate_package_versions() -> dict[str, str]:
    observed = {}
    for package, expected in REQUIRED_PACKAGE_VERSIONS.items():
        value = importlib.metadata.version(package)
        if value != expected:
            raise ValueError(
                f"package {package} is {value}, expected exact {expected}")
        observed[package] = value
    return observed


def _snapshot_regular_file(snapshot: Path, name: str) -> Path:
    """Permit direct files or ordinary same-repository Hub blob links only."""
    try:
        resolved = (snapshot / name).resolve(strict=True)
        blob_dir = snapshot.parent.parent / "blobs"
        if resolved.parent != snapshot and not (
            snapshot.parent.name == "snapshots" and resolved.parent == blob_dir
        ):
            raise ValueError("checkpoint index file escapes snapshot/Hub blobs")
        if not stat.S_ISREG(resolved.stat(follow_symlinks=False).st_mode):
            raise ValueError("checkpoint index requires regular files")
        return resolved
    except (OSError, RuntimeError) as error:
        raise ValueError("checkpoint index file is unavailable") from error


def _index_file_identity(status: os.stat_result) -> tuple[int, ...]:
    return (status.st_dev, status.st_ino, status.st_mode, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


def _snapshot_index_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("checkpoint index repeats a JSON key")
        value[key] = item
    return value


def _snapshot_index_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("checkpoint index contains a non-finite number")
    return value


def _read_snapshot_index(snapshot: Path) -> dict[str, Any]:
    resolved = _snapshot_regular_file(snapshot, SNAPSHOT_INDEX_NAME)
    try:
        descriptor = os.open(
            resolved, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or not (
                    0 < before.st_size <= MAX_SNAPSHOT_INDEX_BYTES):
                raise ValueError("checkpoint index is not a bounded regular file")
            raw = handle.read(MAX_SNAPSHOT_INDEX_BYTES + 1)
            after = os.fstat(handle.fileno())
        if (len(raw) != before.st_size
                or _index_file_identity(before) != _index_file_identity(after)
                or _snapshot_regular_file(snapshot, SNAPSHOT_INDEX_NAME) != resolved
                or _index_file_identity(resolved.stat(follow_symlinks=False))
                != _index_file_identity(before)):
            raise ValueError("checkpoint index changed during its bounded read")
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_snapshot_index_object,
            parse_float=_snapshot_index_float, parse_constant=_snapshot_index_float,
        )
    except (OSError, UnicodeError, RecursionError, json.JSONDecodeError) as error:
        raise ValueError("checkpoint index cannot be read as strict JSON") from error
    if not isinstance(value, dict):
        raise ValueError("checkpoint index must be a JSON object")
    return value


def validate_snapshot_weight_index(snapshot: Path) -> None:
    """Preflight indexed safetensors; the local cache must stay trusted after return.

    This rejects malicious index content, not concurrent cache-owner mutation
    during later third-party model loading. It grants no weight/model authority.
    """
    try:
        root = snapshot.resolve(strict=True)
        names = {path.name for path in root.iterdir()}
    except (OSError, RuntimeError) as error:
        raise ValueError("checkpoint index snapshot is unavailable") from error
    if {name for name in names if name.endswith(".index.json")} != {SNAPSHOT_INDEX_NAME}:
        raise ValueError("checkpoint index must be the sole safetensors index")
    if any(name.endswith((".bin", ".pt", ".pth")) for name in names):
        raise ValueError("checkpoint index snapshot contains alternate weight formats")
    index = _read_snapshot_index(root)
    if "metadata" in index and not isinstance(index["metadata"], dict):
        raise ValueError("checkpoint index metadata must be an object")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not (
            0 < len(weight_map) <= MAX_SNAPSHOT_WEIGHT_ENTRIES):
        raise ValueError("checkpoint index needs a bounded nonempty weight_map")
    shards: set[str] = set()
    for tensor, name in weight_map.items():
        if (not tensor or not isinstance(name, str) or len(name) > 255
                or _SNAPSHOT_SHARD.fullmatch(name) is None):
            raise ValueError("checkpoint index contains an unsafe shard entry")
        shards.add(name)
    if len(shards) > MAX_SNAPSHOT_SHARDS:
        raise ValueError("checkpoint index references too many shards")
    if shards != {name for name in names if name.endswith(".safetensors")}:
        raise ValueError("checkpoint index shard set is missing or unbound")
    for name in sorted(shards):
        _snapshot_regular_file(root, name)


def acquire_model_snapshot(
    repository: str,
    revision: str,
    cache_dir: Path,
    *,
    local_files_only: bool,
) -> tuple[Path, dict[str, Any]]:
    from huggingface_hub import HfApi, snapshot_download

    if not local_files_only:
        info = HfApi().model_info(repository, revision=revision)
        if info.sha != revision:
            raise ValueError("Hugging Face resolved a different base revision")
        license_name = getattr(info.card_data, "license", None)
        gated = bool(info.gated)
        private = bool(info.private)
    else:
        license_name = None
        gated = False
        private = False
    snapshot = Path(snapshot_download(
        repo_id=repository,
        revision=revision,
        cache_dir=str(cache_dir),
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
        ignore_patterns=list(MODEL_IGNORE_PATTERNS),
        local_files_only=local_files_only,
    ))
    if snapshot.name != revision:
        raise ValueError("model cache snapshot is not the requested revision")
    validate_snapshot_weight_index(snapshot)
    weight_files = sorted(snapshot.glob("model-*.safetensors"))
    inventory = file_inventory(snapshot)
    return snapshot, {
        "repository": repository,
        "revision": revision,
        "license": license_name,
        "gated": gated,
        "private": private,
        "allow_patterns": list(MODEL_ALLOW_PATTERNS),
        "ignore_patterns": list(MODEL_IGNORE_PATTERNS),
        "files": inventory,
        "files_sha256": canonical_sha256(inventory),
        "weight_shards": len(weight_files),
        "total_bytes": sum(item["byte_length"] for item in inventory),
    }


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("training metric is not finite")
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "item"):
        return _json_value(value.item())
    raise ValueError(f"training metric has unsupported type: {type(value).__name__}")


def _write_manifest(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    manifest = {**body, "manifest_sha256": canonical_sha256(body)}
    data = _canonical_bytes(manifest, pretty=True)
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
    return manifest


def publish_staging(staging: Path, output: Path) -> None:
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    for path in staging.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"fit-probe output contains a symlink: {path}")
        status = path.stat(follow_symlinks=False)
        if path.is_file() and (
            not stat.S_ISREG(status.st_mode) or status.st_nlink != 1
        ):
            raise ValueError(
                f"fit-probe output file is not singly linked: {path}")
    for path in staging.rglob("*"):
        if path.is_file():
            os.chmod(path, 0o444)
    for path in sorted(
            (item for item in staging.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts), reverse=True):
        os.chmod(path, 0o555)
    os.chmod(staging, 0o555)
    os.rename(staging, output)
    directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def run_fit_probe(args: argparse.Namespace) -> dict[str, Any]:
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
            "fit probe requires exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("visible CUDA GPU does not support bfloat16")
    package_versions = validate_package_versions()
    git_identity = _git_identity()
    records, corpus_binding = load_bound_corpus(args.corpus_dir, args.role)
    output = Path(args.output_dir).resolve()
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output.name}.", dir=output.parent))
    print(f"fit-probe staging directory: {staging}", flush=True)
    try:
        snapshot, base_binding = acquire_model_snapshot(
            args.base_repository,
            args.base_revision,
            Path(args.model_cache_dir).resolve(),
            local_files_only=args.local_files_only,
        )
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
        tokenized = tokenize_records(tokenizer, records, args.max_seq_length)
        training, evaluation, split_binding = split_source_disjoint(
            tokenized, args.role, args.eval_modulus)
        training_probe = select_longest_per_stratum(
            training, args.records_per_stratum)
        evaluation_probe = select_longest_per_stratum(
            evaluation, args.records_per_stratum)
        print(
            f"selected {len(training_probe)} train and "
            f"{len(evaluation_probe)} evaluation records",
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
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(TARGET_MODULES),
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
            output_dir=str(staging / "trainer"),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_steps=args.max_steps,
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
            logging_steps=1,
            logging_first_step=True,
            report_to="none",
            eval_strategy="no",
            save_strategy="no",
            seed=args.seed,
            data_seed=args.seed,
            full_determinism=False,
            dataloader_num_workers=0,
            remove_unused_columns=False,
            label_names=["labels"],
            average_tokens_across_devices=False,
        )
        collator = lambda features: collate_tokenized(  # noqa: E731
            features, int(tokenizer.pad_token_id))
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=_RecordDataset(training_probe),
            eval_dataset=_RecordDataset(evaluation_probe),
            data_collator=collator,
            processing_class=tokenizer,
        )
        train_result = trainer.train()
        evaluation_metrics = trainer.evaluate()
        train_metrics = _json_value(train_result.metrics)
        evaluation_metrics = _json_value(evaluation_metrics)
        for label, metrics in (
            ("training", train_metrics),
            ("evaluation", evaluation_metrics),
        ):
            loss_values = [value for key, value in metrics.items()
                           if "loss" in key and isinstance(value, (int, float))]
            if not loss_values or not all(math.isfinite(float(value))
                                          for value in loss_values):
                raise ValueError(f"{label} metrics lack a finite loss")
        adapter_dir = staging / "adapter"
        tokenizer_dir = staging / "tokenizer"
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        saved_tokenizer_replay = save_snapshot_tokenizer(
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
        artifacts = file_inventory(staging)
        gpu = torch.cuda.get_device_properties(0)
        body = {
            "schema": SCHEMA,
            "non_authoritative": True,
            "role": args.role,
            "mode": "bounded_fit_probe",
            "implementation": {
                **git_identity,
                "script": {
                    "path": "scripts/run_english_judge_qlora_fit_probe.py",
                    **_file_binding(Path(__file__).resolve()),
                },
                "requirements": {
                    "path": "scripts/requirements-english-judge-fit-probe.txt",
                    **_file_binding(
                        SCRIPTS_ROOT / "requirements-english-judge-fit-probe.txt"),
                },
            },
            "source_corpus": corpus_binding,
            "source_split": split_binding,
            "selection": {
                "policy": "longest_per_role_stratum_v1",
                "records_per_stratum": args.records_per_stratum,
                "training_record_ids_sha256": canonical_sha256(sorted(
                    record["record_id"] for record in training_probe)),
                "evaluation_record_ids_sha256": canonical_sha256(sorted(
                    record["record_id"] for record in evaluation_probe)),
                "training": tokenization_summary(training_probe),
                "evaluation": tokenization_summary(evaluation_probe),
                "full_corpus": tokenization_summary(tokenized),
            },
            "base_model": base_binding,
            "tokenizer": {
                "class": type(tokenizer).__name__,
                "chat_template_sha256": _sha256_bytes(
                    tokenizer.chat_template.encode("utf-8")),
                "original_pad_token_id": original_pad_token_id,
                "effective_pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "max_seq_length": args.max_seq_length,
                "saved_replay": saved_tokenizer_replay,
                "assistant_prefix_masked": True,
                "assistant_target_exact": True,
                "assistant_boundary_policy": (
                    "label_first_token_overlapping_target_v1"),
                "offset_mapping_required": True,
                "truncation_allowed": False,
            },
            "qlora": {
                "quantization": "nf4",
                "double_quantization": True,
                "compute_dtype": "bfloat16",
                "target_modules": list(TARGET_MODULES),
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "use_rslora": True,
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
            },
            "training": {
                "seed": args.seed,
                "max_steps": args.max_steps,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "learning_rate": args.learning_rate,
                "optimizer": "adamw_torch_fused",
                "gradient_checkpointing": True,
                "gradient_checkpointing_use_reentrant": False,
                "bf16": True,
                "tf32": True,
                "full_kernel_determinism": False,
                "train_metrics": train_metrics,
                "evaluation_metrics": evaluation_metrics,
            },
            "runtime": {
                "python": sys.version,
                "packages": package_versions,
                "cuda_runtime": torch.version.cuda,
                "visible_gpu_count": torch.cuda.device_count(),
                "gpu_name": gpu.name,
                "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
                "gpu_total_memory": gpu.total_memory,
                "peak_allocated_memory": torch.cuda.max_memory_allocated(),
                "peak_reserved_memory": torch.cuda.max_memory_reserved(),
            },
            "artifacts": {
                "files": artifacts,
                "files_sha256": canonical_sha256(artifacts),
                "adapter_config_sha256": _file_binding(
                    adapter_config_path)["sha256"],
            },
            "protected_fixture_consumed": False,
            "scored_failure_rows_consumed": False,
            "training_run_authority": False,
            "historical_execution_authority": False,
            "judge_authority": False,
            "model_authority": False,
            "certificate_authority": False,
            "capability_authority": False,
            "promotion_authority": False,
        }
        manifest = _write_manifest(staging / "manifest.json", body)
        publish_staging(staging, output)
        print(
            f"fit probe saved to {output} "
            f"({manifest['manifest_sha256']})",
            flush=True,
        )
        return manifest
    except BaseException:
        print(f"fit probe failed; preserved staging at {staging}", file=sys.stderr)
        raise


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--model-cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--eval-modulus", type=int, default=20)
    parser.add_argument("--records-per-stratum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate corpus and arguments without acquiring a model or GPU",
    )
    args = parser.parse_args(argv)
    args.base_revision = _require_revision(args.base_revision)
    if not args.base_repository or any(
            character.isspace() for character in args.base_repository):
        parser.error("base repository must be a nonempty repository ID")
    if not 256 <= args.max_seq_length <= 4096:
        parser.error("max sequence length must be in 256..4096")
    if not 2 <= args.eval_modulus <= 100:
        parser.error("evaluation modulus must be in 2..100")
    if not 1 <= args.records_per_stratum <= 32:
        parser.error("records per stratum must be in 1..32")
    if not 1 <= args.max_steps <= 16:
        parser.error("fit-probe max steps must be in 1..16")
    if not 1 <= args.gradient_accumulation_steps <= 32:
        parser.error("gradient accumulation must be in 1..32")
    if not 0.0 < args.learning_rate <= 1e-2:
        parser.error("learning rate must be in (0, 0.01]")
    if not 1 <= args.lora_rank <= 128:
        parser.error("LoRA rank must be in 1..128")
    if args.lora_alpha < 1 or args.lora_alpha > 512:
        parser.error("LoRA alpha must be in 1..512")
    if not 0.0 <= args.lora_dropout < 1.0:
        parser.error("LoRA dropout must be in [0, 1)")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    output = Path(args.output_dir).resolve()
    if os.path.lexists(output):
        parser.error(f"output directory already exists: {output}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.validate_only:
        records, binding = load_bound_corpus(args.corpus_dir, args.role)
        print(json.dumps({
            "role": args.role,
            "records": len(records),
            "binding": binding,
            "validated": True,
        }, sort_keys=True))
        return 0
    run_fit_probe(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
