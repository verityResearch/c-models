#!/usr/bin/env python3
"""Content-bound run manifests for deterministic English candidate generation.

The active output directory is a resumable generation run.  Its manifest binds
every input that can change the mapping from a global candidate index to a
candidate. External duplicate-root paths and foreign manifests are outside the
contract, but the portable novelty-key set and maximum complexity derived from
those roots are bound. An external root is never itself evidence that an
active run can be resumed or consumed as a manifest-bound dataset.

Family registry positions are run-local.  Family names are the durable identity
used in the manifest and topic schedule; list order records the registry order
for the specific run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import secrets
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import fcntl


RUN_MANIFEST_SCHEMA = "english-generation-run-v2"
EXTERNAL_DUPE_STATE_SCHEMA = "english-external-dupe-state-v1"
AUTO_COMPLEXITY_STATE_SCHEMA = "english-auto-complexity-state-v1"
RUN_MANIFEST_FILENAME = ".english_generation_run.json"
RUN_LOCK_FILENAME = ".english_generation_run.lock"
AUTO_COMPLEXITY_STATE_FILENAME = ".english_auto_complexity_state.json"
ARTIFACT_MANIFEST_SHA_FIELD = "generation_manifest_sha256"
CANDIDATE_FILE_PREFIX = "english_candidates_"
CANDIDATE_FILE_SUFFIX = ".jsonl"
MAX_RUN_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_AUTO_COMPLEXITY_STATE_BYTES = 16 * 1024 * 1024
MAX_CANDIDATE_ROW_BYTES = 1 * 1024 * 1024
MAX_CANDIDATE_SHARD_BYTES = 512 * 1024 * 1024
MAX_CANDIDATES_PER_SHARD = 100_000
MAX_ATTEMPTS_PER_SHARD = 5_000_000
MAX_AUTO_REPLAY_ATTEMPTS = 20_000_000
MAX_AUTO_RESUME_SHARDS = 100_000
MAX_OUTPUT_DIRECTORY_ENTRIES = (MAX_AUTO_RESUME_SHARDS * 3) + 100
MAX_NOVELTY_WINDOW = 1_000_000
MAX_PROPOSAL_STRUCTURES = 100_000
MAX_STRUCTURAL_KEY_BYTES = 16 * 1024
CORE_GENERATOR_SOURCE_PATHS = (
    "scripts/generate_english_candidates.py",
    "scripts/english_generation_manifest.py",
    "english_meaning_pipeline/scripts/english_families.py",
    "english_meaning_pipeline/scripts/family_contract.py",
    "english_meaning_pipeline/scripts/logic_oracle.py",
    "english_meaning_pipeline/scripts/finite_monadic_logic.py",
    "english_meaning_pipeline/scripts/finite_set_relation.py",
    "english_meaning_pipeline/scripts/finite_relational_logic.py",
    "english_meaning_pipeline/src/generation/topic_tree.py",
    "english_meaning_pipeline/src/verification/thought_gate.py",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MODULE_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)
_MANIFEST_KEYS = {
    "schema",
    "candidate_format",
    "structural_key_version",
    "dedup_mode",
    "source",
    "family_balance",
    "generator_sources",
    "families",
    "topic_balanced_schedule",
    "selected_template_topics",
    "require_citation",
    "complexity_policy",
    "target_unique_skeletons",
    "external_dupe_state",
    "per_file",
    "effective_attempt_stride",
    "manifest_sha256",
}
_FAMILY_KEYS = {"family_name", "module", "source_sha256"}
_GENERATOR_SOURCE_KEYS = {"path", "sha256"}
_SCHEDULE_KEYS = {"topic", "family_names"}
_COMPLEXITY_POLICY_KEYS = {
    "requested_starting_tier",
    "auto_complexity",
    "max_tier",
    "novelty_window",
    "novelty_threshold",
}
_EXTERNAL_DUPE_STATE_KEYS = {
    "schema",
    "unique_structures",
    "max_complexity",
    "structural_keys_sha256",
}
_AUTO_STATE_KEYS = {
    "schema",
    "generation_manifest_sha256",
    "committed",
    "pending",
    "state_sha256",
}
_AUTO_COMMITTED_KEYS = {
    "shard_count",
    "candidate_chain_sha256",
    "scheduler",
}
_AUTO_PENDING_KEYS = {
    "file_index",
    "staging_name",
    "shard",
    "terminal_marker",
    "candidate_chain_sha256",
    "scheduler",
}
_AUTO_SHARD_KEYS = {"name", "sha256", "size", "line_count"}
_AUTO_MARKER_KEYS = {"name", "sha256", "payload"}
_AUTO_SCHEDULER_KEYS = {
    "complexity",
    "novelty_window",
    "attempts_committed",
    "proposal_counts",
    "active_samples",
    "active_structures",
    "active_distribution_sha256",
    "seen_structures",
    "seen_structural_keys_sha256",
}
_AUTO_PROPOSAL_KEYS = {"structural_key", "count"}


class GenerationManifestError(ValueError):
    """A generation manifest is absent, malformed, or incompatible."""


_LEASE_TOKEN = object()


@dataclass
class _GenerationRunLease:
    directory: Path
    descriptor: int
    directory_descriptor: int
    parent_directory: Path
    parent_descriptor: int
    directory_device: int
    directory_inode: int
    parent_device: int
    parent_inode: int
    inner_lock_descriptor: int
    _active: bool = True
    _token: Any = None

    def __post_init__(self) -> None:
        if self._token is not _LEASE_TOKEN:
            raise GenerationManifestError(
                "generation run leases can only be created by generation_run_lock"
            )


@dataclass
class _LeasedStagingFile:
    lease: _GenerationRunLease
    destination_name: str
    name: str
    descriptor: int
    device: int
    inode: int
    _active: bool = True


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise GenerationManifestError(
            f"generation manifest is not canonical JSON: {exc}"
        ) from exc
    return encoded.encode("utf-8")


def _without_manifest_sha(manifest: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    return body


def canonical_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Hash the canonical manifest body, excluding its self-hash field."""
    if not isinstance(manifest, Mapping):
        raise GenerationManifestError("generation manifest must be a JSON object")
    return hashlib.sha256(
        _canonical_json_bytes(_without_manifest_sha(manifest))
    ).hexdigest()


def canonical_value_sha256(value: Any) -> str:
    """Hash an arbitrary JSON value using this module's canonical encoding."""
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _without_state_sha(state: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(state)
    body.pop("state_sha256", None)
    return body


def canonical_auto_complexity_state_sha256(state: Mapping[str, Any]) -> str:
    """Hash an auto-complexity state body, excluding its self-hash."""
    if not isinstance(state, Mapping):
        raise GenerationManifestError(
            "auto-complexity state must be a JSON object"
        )
    return canonical_value_sha256(_without_state_sha(state))


def initial_candidate_chain_sha256(manifest_sha256: str) -> str:
    """Return the content-chain root for a run with no committed shards."""
    if not isinstance(manifest_sha256, str) or _SHA256_RE.fullmatch(
        manifest_sha256
    ) is None:
        raise GenerationManifestError(
            "generation manifest SHA must be a lowercase SHA-256 digest"
        )
    return canonical_value_sha256(
        {
            "schema": "english-candidate-chain-v1",
            "generation_manifest_sha256": manifest_sha256,
        }
    )


def advance_candidate_chain_sha256(
    previous_sha256: str,
    *,
    file_index: int,
    shard: Mapping[str, Any],
    terminal_marker: Mapping[str, Any] | None,
) -> str:
    """Extend the exact-byte shard chain by one canonical commit record."""
    if not isinstance(previous_sha256, str) or _SHA256_RE.fullmatch(
        previous_sha256
    ) is None:
        raise GenerationManifestError(
            "previous candidate-chain SHA must be a lowercase SHA-256 digest"
        )
    index = _require_integer(file_index, "file_index", minimum=1)
    validated_shard = _validate_auto_shard(shard, index)
    validated_marker = _validate_auto_marker(
        terminal_marker, validated_shard, manifest_sha256=None
    )
    return canonical_value_sha256(
        {
            "previous_sha256": previous_sha256,
            "file_index": index,
            "shard": validated_shard,
            "terminal_marker": validated_marker,
        }
    )


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], location: str
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise GenerationManifestError(
            f"{location} has the wrong fields ({', '.join(details)})"
        )


def _require_nonempty_text(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GenerationManifestError(f"{location} must be non-empty text")
    return value


def _require_bounded_text(
    value: Any, location: str, *, maximum_bytes: int
) -> str:
    text = _require_nonempty_text(value, location)
    if len(text.encode("utf-8")) > maximum_bytes:
        raise GenerationManifestError(
            f"{location} exceeds the {maximum_bytes}-byte limit"
        )
    return text


def _validate_family_records(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise GenerationManifestError("families must be a JSON array")
    records: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for index, raw in enumerate(value):
        location = f"families[{index}]"
        if not isinstance(raw, dict):
            raise GenerationManifestError(f"{location} must be a JSON object")
        _require_exact_keys(raw, _FAMILY_KEYS, location)
        family_name = _require_nonempty_text(
            raw["family_name"], f"{location}.family_name"
        )
        module = _require_nonempty_text(raw["module"], f"{location}.module")
        source_sha256 = raw["source_sha256"]
        if _IDENTIFIER_RE.fullmatch(family_name) is None:
            raise GenerationManifestError(
                f"{location}.family_name is not a Python identifier"
            )
        if _MODULE_RE.fullmatch(module) is None:
            raise GenerationManifestError(
                f"{location}.module is not a dotted Python module name"
            )
        if not isinstance(source_sha256, str) or _SHA256_RE.fullmatch(
            source_sha256
        ) is None:
            raise GenerationManifestError(
                f"{location}.source_sha256 must be a lowercase SHA-256 digest"
            )
        if family_name in seen_names:
            raise GenerationManifestError(
                f"family_name {family_name!r} is not unique in this run"
            )
        seen_names.add(family_name)
        records.append(
            {
                "family_name": family_name,
                "module": module,
                "source_sha256": source_sha256,
            }
        )
    return records


def _validate_repo_relative_path(value: Any, location: str) -> str:
    path = _require_nonempty_text(value, location)
    parsed = PurePosixPath(path)
    if (
        path != parsed.as_posix()
        or parsed.is_absolute()
        or any(part in {"", ".", ".."} for part in parsed.parts)
        or "\\" in path
    ):
        raise GenerationManifestError(
            f"{location} must be a canonical repo-relative POSIX path"
        )
    return path


def _validate_generator_sources(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise GenerationManifestError("generator_sources must be a JSON array")
    records: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for index, raw in enumerate(value):
        location = f"generator_sources[{index}]"
        if not isinstance(raw, dict):
            raise GenerationManifestError(f"{location} must be a JSON object")
        _require_exact_keys(raw, _GENERATOR_SOURCE_KEYS, location)
        path = _validate_repo_relative_path(raw["path"], f"{location}.path")
        digest = raw["sha256"]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise GenerationManifestError(
                f"{location}.sha256 must be a lowercase SHA-256 digest"
            )
        if path in seen_paths:
            raise GenerationManifestError(
                f"generator source path {path!r} occurs more than once"
            )
        seen_paths.add(path)
        records.append({"path": path, "sha256": digest})
    if not records:
        raise GenerationManifestError("generator_sources must not be empty")
    paths = tuple(record["path"] for record in records)
    if paths != CORE_GENERATOR_SOURCE_PATHS:
        raise GenerationManifestError(
            "generator_sources must contain the exact canonical source paths "
            f"in order (expected={list(CORE_GENERATOR_SOURCE_PATHS)}, "
            f"actual={list(paths)})"
        )
    return records


def _require_integer(
    value: Any, location: str, *, minimum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GenerationManifestError(f"{location} must be an integer")
    if minimum is not None and value < minimum:
        raise GenerationManifestError(f"{location} must be at least {minimum}")
    return value


def _validate_complexity_policy(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GenerationManifestError("complexity_policy must be a JSON object")
    _require_exact_keys(value, _COMPLEXITY_POLICY_KEYS, "complexity_policy")
    starting_tier = _require_integer(
        value["requested_starting_tier"],
        "complexity_policy.requested_starting_tier",
        minimum=0,
    )
    auto_complexity = value["auto_complexity"]
    if not isinstance(auto_complexity, bool):
        raise GenerationManifestError(
            "complexity_policy.auto_complexity must be a JSON boolean"
        )
    max_tier = _require_integer(
        value["max_tier"], "complexity_policy.max_tier", minimum=0
    )
    novelty_window = _require_integer(
        value["novelty_window"],
        "complexity_policy.novelty_window",
        minimum=1,
    )
    if novelty_window > MAX_NOVELTY_WINDOW:
        raise GenerationManifestError(
            "complexity_policy.novelty_window exceeds the hard limit of "
            f"{MAX_NOVELTY_WINDOW}"
        )
    novelty_threshold = value["novelty_threshold"]
    if (
        isinstance(novelty_threshold, bool)
        or not isinstance(novelty_threshold, float)
        or not math.isfinite(novelty_threshold)
    ):
        raise GenerationManifestError(
            "complexity_policy.novelty_threshold must be a finite number"
        )
    return {
        "requested_starting_tier": starting_tier,
        "auto_complexity": auto_complexity,
        "max_tier": max_tier,
        "novelty_window": novelty_window,
        "novelty_threshold": novelty_threshold,
    }


def _validate_external_dupe_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GenerationManifestError("external_dupe_state must be a JSON object")
    _require_exact_keys(value, _EXTERNAL_DUPE_STATE_KEYS, "external_dupe_state")
    if value["schema"] != EXTERNAL_DUPE_STATE_SCHEMA:
        raise GenerationManifestError(
            f"external_dupe_state.schema must be {EXTERNAL_DUPE_STATE_SCHEMA!r}"
        )
    unique_structures = _require_integer(
        value["unique_structures"],
        "external_dupe_state.unique_structures",
        minimum=0,
    )
    max_complexity = _require_integer(
        value["max_complexity"],
        "external_dupe_state.max_complexity",
        minimum=0,
    )
    digest = value["structural_keys_sha256"]
    if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
        raise GenerationManifestError(
            "external_dupe_state.structural_keys_sha256 must be a lowercase "
            "SHA-256 digest"
        )
    if unique_structures == 0:
        empty_digest = hashlib.sha256(_canonical_json_bytes([])).hexdigest()
        if digest != empty_digest or max_complexity != 0:
            raise GenerationManifestError(
                "empty external_dupe_state must use the canonical empty digest "
                "and max_complexity 0"
            )
    return {
        "schema": EXTERNAL_DUPE_STATE_SCHEMA,
        "unique_structures": unique_structures,
        "max_complexity": max_complexity,
        "structural_keys_sha256": digest,
    }


def _require_sha256(value: Any, location: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise GenerationManifestError(
            f"{location} must be a lowercase SHA-256 digest"
        )
    return value


def _validate_auto_scheduler(
    value: Any, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GenerationManifestError(
            "auto-complexity scheduler state must be a JSON object"
        )
    _require_exact_keys(value, _AUTO_SCHEDULER_KEYS, "auto scheduler")
    complexity = _require_integer(
        value["complexity"], "auto scheduler.complexity", minimum=0
    )
    window = value["novelty_window"]
    if not isinstance(window, list):
        raise GenerationManifestError(
            "auto scheduler.novelty_window must be a JSON array"
        )
    window_limit = int(manifest["complexity_policy"]["novelty_window"])
    if len(window) > window_limit:
        raise GenerationManifestError(
            "auto scheduler.novelty_window exceeds the manifest-bound window"
        )
    normalized_window: list[int] = []
    for position, outcome in enumerate(window):
        if isinstance(outcome, bool) or not isinstance(outcome, int) or outcome not in {0, 1}:
            raise GenerationManifestError(
                "auto scheduler.novelty_window entries must be integer 0 or 1 "
                f"(index {position})"
            )
        normalized_window.append(outcome)

    proposals = value["proposal_counts"]
    if not isinstance(proposals, list):
        raise GenerationManifestError(
            "auto scheduler.proposal_counts must be a JSON array"
        )
    if len(proposals) > MAX_PROPOSAL_STRUCTURES:
        raise GenerationManifestError(
            "auto scheduler.proposal_counts exceeds the structural-key limit "
            f"of {MAX_PROPOSAL_STRUCTURES}"
        )
    normalized_proposals: list[dict[str, Any]] = []
    previous_key: str | None = None
    proposal_samples = 0
    for position, raw in enumerate(proposals):
        location = f"auto scheduler.proposal_counts[{position}]"
        if not isinstance(raw, dict):
            raise GenerationManifestError(f"{location} must be a JSON object")
        _require_exact_keys(raw, _AUTO_PROPOSAL_KEYS, location)
        key = _require_bounded_text(
            raw["structural_key"],
            f"{location}.structural_key",
            maximum_bytes=MAX_STRUCTURAL_KEY_BYTES,
        )
        count = _require_integer(raw["count"], f"{location}.count", minimum=1)
        if previous_key is not None and key <= previous_key:
            raise GenerationManifestError(
                "auto scheduler.proposal_counts must be strictly sorted by "
                "structural_key"
            )
        previous_key = key
        proposal_samples += count
        normalized_proposals.append({"structural_key": key, "count": count})

    attempts = _require_integer(
        value["attempts_committed"],
        "auto scheduler.attempts_committed",
        minimum=0,
    )
    if attempts != proposal_samples:
        raise GenerationManifestError(
            "auto scheduler.attempts_committed must equal the proposal-count sum"
        )
    if attempts > MAX_AUTO_REPLAY_ATTEMPTS:
        raise GenerationManifestError(
            "auto scheduler.attempts_committed exceeds the deterministic replay "
            f"ceiling of {MAX_AUTO_REPLAY_ATTEMPTS}"
        )
    active_samples = _require_integer(
        value["active_samples"], "auto scheduler.active_samples", minimum=0
    )
    active_structures = _require_integer(
        value["active_structures"],
        "auto scheduler.active_structures",
        minimum=0,
    )
    seen_structures = _require_integer(
        value["seen_structures"], "auto scheduler.seen_structures", minimum=0
    )
    if active_structures > active_samples:
        raise GenerationManifestError(
            "auto scheduler.active_structures exceeds active_samples"
        )
    if seen_structures < active_structures:
        raise GenerationManifestError(
            "auto scheduler.seen_structures is below active_structures"
        )
    if attempts < active_samples:
        raise GenerationManifestError(
            "auto scheduler.attempts_committed is below active_samples"
        )
    active_digest = _require_sha256(
        value["active_distribution_sha256"],
        "auto scheduler.active_distribution_sha256",
    )
    seen_digest = _require_sha256(
        value["seen_structural_keys_sha256"],
        "auto scheduler.seen_structural_keys_sha256",
    )
    return {
        "complexity": complexity,
        "novelty_window": normalized_window,
        "attempts_committed": attempts,
        "proposal_counts": normalized_proposals,
        "active_samples": active_samples,
        "active_structures": active_structures,
        "active_distribution_sha256": active_digest,
        "seen_structures": seen_structures,
        "seen_structural_keys_sha256": seen_digest,
    }


def _validate_auto_shard(value: Any, file_index: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise GenerationManifestError("auto pending shard must be a JSON object")
    raw = dict(value)
    _require_exact_keys(raw, _AUTO_SHARD_KEYS, "auto pending shard")
    expected_name = f"{CANDIDATE_FILE_PREFIX}{file_index:04d}{CANDIDATE_FILE_SUFFIX}"
    if raw["name"] != expected_name:
        raise GenerationManifestError(
            f"auto pending shard name must be {expected_name!r}"
        )
    digest = _require_sha256(raw["sha256"], "auto pending shard.sha256")
    size = _require_integer(raw["size"], "auto pending shard.size", minimum=0)
    line_count = _require_integer(
        raw["line_count"], "auto pending shard.line_count", minimum=0
    )
    return {
        "name": expected_name,
        "sha256": digest,
        "size": size,
        "line_count": line_count,
    }


def _validate_auto_marker(
    value: Any,
    shard: Mapping[str, Any],
    *,
    manifest_sha256: str | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise GenerationManifestError(
            "auto pending terminal_marker must be null or a JSON object"
        )
    raw = dict(value)
    _require_exact_keys(raw, _AUTO_MARKER_KEYS, "auto pending terminal_marker")
    payload = raw["payload"]
    if not isinstance(payload, dict):
        raise GenerationManifestError(
            "auto pending terminal_marker.payload must be a JSON object"
        )
    kind = payload.get("kind")
    suffix_by_kind = {
        "target_unique_skeletons_stop": ".target_stop.json",
        "structural_saturation": ".structural_saturation.json",
    }
    suffix = suffix_by_kind.get(kind)
    if suffix is None:
        raise GenerationManifestError(
            "auto pending terminal marker has an unsupported kind"
        )
    expected_name = str(shard["name"]) + suffix
    if raw["name"] != expected_name:
        raise GenerationManifestError(
            f"auto pending terminal marker name must be {expected_name!r}"
        )
    if payload.get("line_count") != shard["line_count"]:
        raise GenerationManifestError(
            "auto pending terminal marker line_count differs from its shard"
        )
    if manifest_sha256 is not None and payload.get(
        ARTIFACT_MANIFEST_SHA_FIELD
    ) != manifest_sha256:
        raise GenerationManifestError(
            "auto pending terminal marker binds another generation manifest"
        )
    digest = _require_sha256(
        raw["sha256"], "auto pending terminal_marker.sha256"
    )
    expected_digest = hashlib.sha256(
        _canonical_json_bytes(payload) + b"\n"
    ).hexdigest()
    if digest != expected_digest:
        raise GenerationManifestError(
            "auto pending terminal marker SHA does not match its canonical payload"
        )
    return {
        "name": expected_name,
        "sha256": digest,
        "payload": json.loads(_canonical_json_bytes(payload).decode("utf-8")),
    }


def _validate_auto_committed(
    value: Any, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GenerationManifestError(
            "auto-complexity committed state must be a JSON object"
        )
    _require_exact_keys(value, _AUTO_COMMITTED_KEYS, "auto committed state")
    shard_count = _require_integer(
        value["shard_count"], "auto committed state.shard_count", minimum=0
    )
    if shard_count > MAX_AUTO_RESUME_SHARDS:
        raise GenerationManifestError(
            "auto committed shard_count exceeds the resume ceiling of "
            f"{MAX_AUTO_RESUME_SHARDS}"
        )
    chain = _require_sha256(
        value["candidate_chain_sha256"],
        "auto committed state.candidate_chain_sha256",
    )
    scheduler = _validate_auto_scheduler(value["scheduler"], manifest)
    if shard_count == 0:
        expected = initial_candidate_chain_sha256(manifest["manifest_sha256"])
        if chain != expected:
            raise GenerationManifestError(
                "empty auto-complexity state has the wrong candidate-chain root"
            )
        if scheduler["active_samples"] != 0 or scheduler["active_structures"] != 0:
            raise GenerationManifestError(
                "empty auto-complexity state cannot contain active samples"
            )
    return {
        "shard_count": shard_count,
        "candidate_chain_sha256": chain,
        "scheduler": scheduler,
    }


def _validate_auto_pending(
    value: Any,
    committed: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise GenerationManifestError(
            "auto-complexity pending state must be null or a JSON object"
        )
    _require_exact_keys(value, _AUTO_PENDING_KEYS, "auto pending state")
    file_index = _require_integer(
        value["file_index"], "auto pending state.file_index", minimum=1
    )
    if file_index != int(committed["shard_count"]) + 1:
        raise GenerationManifestError(
            "auto pending state must target the next contiguous shard"
        )
    shard = _validate_auto_shard(value["shard"], file_index)
    staging_name = value["staging_name"]
    expected_prefix = f".{shard['name']}.stage-"
    if (
        not isinstance(staging_name, str)
        or not staging_name.startswith(expected_prefix)
        or not staging_name.endswith(".tmp")
        or re.fullmatch(
            re.escape(expected_prefix) + r"[0-9a-f]{32}\.tmp",
            staging_name,
        )
        is None
    ):
        raise GenerationManifestError(
            "auto pending staging_name is not a canonical unique staging name"
        )
    if shard["line_count"] > int(manifest["per_file"]):
        raise GenerationManifestError(
            "auto pending shard line_count exceeds manifest per_file"
        )
    maximum_shard_bytes = min(
        MAX_CANDIDATE_SHARD_BYTES,
        int(manifest["per_file"]) * MAX_CANDIDATE_ROW_BYTES,
    )
    if shard["size"] > maximum_shard_bytes:
        raise GenerationManifestError(
            "auto pending shard size exceeds the bounded shard limit"
        )
    marker = _validate_auto_marker(
        value["terminal_marker"],
        shard,
        manifest_sha256=manifest["manifest_sha256"],
    )
    if shard["line_count"] < int(manifest["per_file"]) and marker is None:
        raise GenerationManifestError(
            "a short auto pending shard requires a terminal marker"
        )
    if shard["line_count"] == int(manifest["per_file"]) and marker is not None:
        raise GenerationManifestError(
            "a full auto pending shard cannot have a terminal marker"
        )
    scheduler = _validate_auto_scheduler(value["scheduler"], manifest)
    previous_scheduler = committed["scheduler"]
    if scheduler["active_samples"] != (
        int(previous_scheduler["active_samples"]) + shard["line_count"]
    ):
        raise GenerationManifestError(
            "auto pending scheduler active_samples does not match its shard"
        )
    attempt_delta = scheduler["attempts_committed"] - int(
        previous_scheduler["attempts_committed"]
    )
    if attempt_delta < shard["line_count"] or attempt_delta > int(
        manifest["effective_attempt_stride"]
    ):
        raise GenerationManifestError(
            "auto pending scheduler attempt delta is outside the shard bounds"
        )
    expected_chain = advance_candidate_chain_sha256(
        str(committed["candidate_chain_sha256"]),
        file_index=file_index,
        shard=shard,
        terminal_marker=marker,
    )
    chain = _require_sha256(
        value["candidate_chain_sha256"],
        "auto pending state.candidate_chain_sha256",
    )
    if chain != expected_chain:
        raise GenerationManifestError(
            "auto pending candidate-chain SHA does not match its artifact record"
        )
    return {
        "file_index": file_index,
        "staging_name": staging_name,
        "shard": shard,
        "terminal_marker": marker,
        "candidate_chain_sha256": chain,
        "scheduler": scheduler,
    }


def _validate_text_list(value: Any, location: str) -> list[str]:
    if not isinstance(value, list):
        raise GenerationManifestError(f"{location} must be a JSON array")
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(_require_nonempty_text(item, f"{location}[{index}]"))
    if len(set(result)) != len(result):
        raise GenerationManifestError(f"{location} must not contain duplicates")
    return result


def _validate_schedule(
    value: Any, family_names: Sequence[str]
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise GenerationManifestError(
            "topic_balanced_schedule must be a JSON array"
        )
    schedule: list[dict[str, Any]] = []
    seen_topics: set[str] = set()
    scheduled_names: list[str] = []
    known_names = set(family_names)
    for index, raw in enumerate(value):
        location = f"topic_balanced_schedule[{index}]"
        if not isinstance(raw, dict):
            raise GenerationManifestError(f"{location} must be a JSON object")
        _require_exact_keys(raw, _SCHEDULE_KEYS, location)
        topic = _require_nonempty_text(raw["topic"], f"{location}.topic")
        if topic in seen_topics:
            raise GenerationManifestError(
                f"topic {topic!r} occurs more than once in the schedule"
            )
        names = _validate_text_list(
            raw["family_names"], f"{location}.family_names"
        )
        if not names:
            raise GenerationManifestError(
                f"{location}.family_names must not be empty"
            )
        unknown = sorted(set(names) - known_names)
        if unknown:
            raise GenerationManifestError(
                f"{location} references unknown family names: {unknown}"
            )
        seen_topics.add(topic)
        scheduled_names.extend(names)
        schedule.append({"topic": topic, "family_names": names})
    if len(scheduled_names) != len(set(scheduled_names)):
        raise GenerationManifestError(
            "each family must occur exactly once in topic_balanced_schedule"
        )
    if set(scheduled_names) != known_names:
        missing = sorted(known_names - set(scheduled_names))
        extra = sorted(set(scheduled_names) - known_names)
        raise GenerationManifestError(
            "topic_balanced_schedule must cover the exact family registry "
            f"(missing={missing}, extra={extra})"
        )
    return schedule


def validate_generation_manifest(manifest: Any) -> dict[str, Any]:
    """Validate the exact current schema and its canonical self-hash."""
    if not isinstance(manifest, dict):
        raise GenerationManifestError("generation manifest must be a JSON object")
    _require_exact_keys(manifest, _MANIFEST_KEYS, "generation manifest")
    if manifest["schema"] != RUN_MANIFEST_SCHEMA:
        raise GenerationManifestError(
            f"generation manifest schema must be {RUN_MANIFEST_SCHEMA!r}"
        )
    _require_nonempty_text(manifest["candidate_format"], "candidate_format")
    _require_nonempty_text(
        manifest["structural_key_version"], "structural_key_version"
    )
    if manifest["dedup_mode"] not in {"structural", "semantic"}:
        raise GenerationManifestError(
            "dedup_mode must be 'structural' or 'semantic'"
        )
    source = manifest["source"]
    if source not in {"families", "template"}:
        raise GenerationManifestError("source must be 'families' or 'template'")
    family_balance = manifest["family_balance"]
    if family_balance not in {"topic", "registry"}:
        raise GenerationManifestError(
            "family_balance must be 'topic' or 'registry'"
        )
    _validate_generator_sources(manifest["generator_sources"])
    families = _validate_family_records(manifest["families"])
    schedule = _validate_schedule(
        manifest["topic_balanced_schedule"],
        [record["family_name"] for record in families],
    )
    template_topics = _validate_text_list(
        manifest["selected_template_topics"], "selected_template_topics"
    )
    if source == "families":
        if not families:
            raise GenerationManifestError(
                "families source requires a non-empty ordered family registry"
            )
        if not schedule:
            raise GenerationManifestError(
                "families source requires its complete topic-balanced schedule"
            )
        if template_topics:
            raise GenerationManifestError(
                "families source must use an empty selected_template_topics list"
            )
    else:
        if families or schedule:
            raise GenerationManifestError(
                "template source must not bind an unused family registry or schedule"
            )
        if not template_topics:
            raise GenerationManifestError(
                "template source requires its ordered selected template topics"
            )
    if not isinstance(manifest["require_citation"], bool):
        raise GenerationManifestError("require_citation must be a JSON boolean")
    complexity_policy = _validate_complexity_policy(
        manifest["complexity_policy"]
    )
    normalized_policy = build_complexity_policy(
        source=source,
        requested_starting_tier=complexity_policy["requested_starting_tier"],
        auto_complexity=complexity_policy["auto_complexity"],
        max_tier=complexity_policy["max_tier"],
        novelty_window=complexity_policy["novelty_window"],
        novelty_threshold=complexity_policy["novelty_threshold"],
    )
    if complexity_policy != normalized_policy:
        raise GenerationManifestError(
            f"complexity_policy is not normalized for source {source!r}"
        )
    _require_integer(
        manifest["target_unique_skeletons"],
        "target_unique_skeletons",
        minimum=0,
    )
    _validate_external_dupe_state(manifest["external_dupe_state"])
    for field in ("per_file", "effective_attempt_stride"):
        value = manifest[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise GenerationManifestError(f"{field} must be a positive integer")
    if manifest["per_file"] > MAX_CANDIDATES_PER_SHARD:
        raise GenerationManifestError(
            f"per_file exceeds the hard limit of {MAX_CANDIDATES_PER_SHARD}"
        )
    if manifest["effective_attempt_stride"] > MAX_ATTEMPTS_PER_SHARD:
        raise GenerationManifestError(
            "effective_attempt_stride exceeds the hard limit of "
            f"{MAX_ATTEMPTS_PER_SHARD}"
        )
    if manifest["effective_attempt_stride"] < manifest["per_file"]:
        raise GenerationManifestError(
            "effective_attempt_stride must be at least per_file"
        )
    recorded_sha = manifest["manifest_sha256"]
    if not isinstance(recorded_sha, str) or _SHA256_RE.fullmatch(
        recorded_sha
    ) is None:
        raise GenerationManifestError(
            "manifest_sha256 must be a lowercase SHA-256 digest"
        )
    computed_sha = canonical_manifest_sha256(manifest)
    if recorded_sha != computed_sha:
        raise GenerationManifestError(
            "manifest_sha256 does not match the canonical manifest body "
            f"(recorded={recorded_sha}, computed={computed_sha})"
        )
    # Round-trip through canonical JSON to return plain, detached containers.
    return json.loads(_canonical_json_bytes(manifest).decode("utf-8"))


def _source_file_for_family(family: Any, module_name: str) -> Path:
    source_file = inspect.getsourcefile(family)
    if source_file is None:
        module = sys.modules.get(module_name)
        candidate = getattr(module, "__file__", None) if module is not None else None
        if isinstance(candidate, str) and candidate.endswith((".pyc", ".pyo")):
            try:
                candidate = importlib.util.source_from_cache(candidate)
            except ValueError:
                candidate = None
        source_file = candidate
    if not isinstance(source_file, str) or not source_file:
        raise GenerationManifestError(
            f"cannot locate source for family {getattr(family, '__name__', family)!r}"
        )
    path = Path(source_file)
    if not path.is_file():
        raise GenerationManifestError(
            f"family source is not a readable file: {path}"
        )
    return path


def describe_family_sources(families: Sequence[Any]) -> list[dict[str, str]]:
    """Describe an ordered registry using names, modules, and exact source bytes."""
    records: list[dict[str, str]] = []
    for position, family in enumerate(families):
        if not inspect.isfunction(family):
            raise GenerationManifestError(
                f"family registry entry {position} must be a Python function"
            )
        family_name = getattr(family, "__name__", None)
        module_name = getattr(family, "__module__", None)
        if not isinstance(family_name, str) or _IDENTIFIER_RE.fullmatch(
            family_name
        ) is None:
            raise GenerationManifestError(
                f"family registry entry {position} has no stable function name"
            )
        if not isinstance(module_name, str) or _MODULE_RE.fullmatch(
            module_name
        ) is None:
            raise GenerationManifestError(
                f"family {family_name!r} has no stable module name"
            )
        if getattr(family, "__qualname__", None) != family_name:
            raise GenerationManifestError(
                f"family {family_name!r} must be a top-level function, not "
                f"{getattr(family, '__qualname__', None)!r}"
            )
        module = sys.modules.get(module_name)
        if module is None or getattr(module, family_name, None) is not family:
            raise GenerationManifestError(
                f"family {family_name!r} must be the canonical attribute of "
                f"module {module_name!r}"
            )
        if family.__closure__ is not None:
            raise GenerationManifestError(
                f"family {family_name!r} must not close over runtime state"
            )
        parameters = list(inspect.signature(family).parameters.values())
        canonical_signature = (
            len(parameters) == 2
            and parameters[0].name == "idx"
            and parameters[0].kind
            in {inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD}
            and parameters[0].default is inspect.Parameter.empty
            and parameters[1].name == "complexity"
            and parameters[1].kind
            in {inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD}
            and parameters[1].default == 0
            and family.__defaults__ == (0,)
            and family.__kwdefaults__ is None
        )
        if not canonical_signature:
            raise GenerationManifestError(
                f"family {family_name!r} must have canonical signature "
                "(idx, complexity=0)"
            )
        source_path = _source_file_for_family(family, module_name)
        try:
            source_bytes = source_path.read_bytes()
        except OSError as exc:
            raise GenerationManifestError(
                f"cannot read source for family {family_name!r}: {exc}"
            ) from exc
        records.append(
            {
                "family_name": family_name,
                "module": module_name,
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            }
        )
    # Reuse schema validation for names, modules, digests, and uniqueness.
    return _validate_family_records(records)


def describe_generator_sources(
    repo_root: Path | str,
    relative_paths: Sequence[str] = CORE_GENERATOR_SOURCE_PATHS,
) -> list[dict[str, str]]:
    """Hash the exact bytes of an ordered, repo-relative generator source set."""
    root = Path(repo_root)
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot resolve generator repository root {root}: {exc}"
        ) from exc
    if not resolved_root.is_dir():
        raise GenerationManifestError(
            f"generator repository root is not a directory: {resolved_root}"
        )
    records: list[dict[str, str]] = []
    for index, raw_path in enumerate(relative_paths):
        relative = _validate_repo_relative_path(
            raw_path, f"generator source path {index}"
        )
        candidate = resolved_root / relative
        try:
            resolved_candidate = candidate.resolve(strict=True)
        except OSError as exc:
            raise GenerationManifestError(
                f"cannot resolve generator source {relative!r}: {exc}"
            ) from exc
        if not resolved_candidate.is_relative_to(resolved_root):
            raise GenerationManifestError(
                f"generator source escapes repository root: {relative!r}"
            )
        if not resolved_candidate.is_file():
            raise GenerationManifestError(
                f"generator source is not a file: {relative!r}"
            )
        try:
            source_bytes = resolved_candidate.read_bytes()
        except OSError as exc:
            raise GenerationManifestError(
                f"cannot read generator source {relative!r}: {exc}"
            ) from exc
        records.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
            }
        )
    return _validate_generator_sources(records)


def describe_topic_balanced_schedule(
    topic_order: Sequence[str],
    groups: Mapping[str, Sequence[int | str]],
    family_records: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Translate run-local family positions into a name-authoritative schedule."""
    names = [str(record.get("family_name", "")) for record in family_records]
    schedule: list[dict[str, Any]] = []
    for topic in topic_order:
        if topic not in groups:
            raise GenerationManifestError(
                f"topic schedule has no family group for {topic!r}"
            )
        family_names: list[str] = []
        for identity in groups[topic]:
            if isinstance(identity, bool):
                raise GenerationManifestError(
                    f"invalid family identity {identity!r} for topic {topic!r}"
                )
            if isinstance(identity, int):
                if identity < 0 or identity >= len(names):
                    raise GenerationManifestError(
                        f"family position {identity} for topic {topic!r} is out of range"
                    )
                family_names.append(names[identity])
            elif isinstance(identity, str):
                family_names.append(identity)
            else:
                raise GenerationManifestError(
                    f"invalid family identity {identity!r} for topic {topic!r}"
                )
        schedule.append({"topic": topic, "family_names": family_names})
    return _validate_schedule(schedule, names)


def build_complexity_policy(
    *,
    source: str,
    requested_starting_tier: int,
    auto_complexity: bool,
    max_tier: int,
    novelty_window: int,
    novelty_threshold: float,
) -> dict[str, Any]:
    """Normalize the complexity knobs to the values the generator will use."""
    if source not in {"families", "template"}:
        raise GenerationManifestError("source must be 'families' or 'template'")
    starting = _require_integer(
        requested_starting_tier, "requested_starting_tier"
    )
    maximum = _require_integer(max_tier, "max_tier")
    window = _require_integer(novelty_window, "novelty_window")
    if not isinstance(auto_complexity, bool):
        raise GenerationManifestError("auto_complexity must be a boolean")
    starting = max(0, starting)
    maximum = max(0, maximum)
    window = max(1, window)
    # Formal families currently expose tiers 0..3.  Template generation has no
    # finite upper clamp and therefore preserves any non-negative tier.
    if source == "families":
        starting = min(starting, 3)
        maximum = min(maximum, 3)
    policy = {
        "requested_starting_tier": starting,
        "auto_complexity": auto_complexity,
        "max_tier": maximum,
        "novelty_window": window,
        "novelty_threshold": novelty_threshold,
    }
    return _validate_complexity_policy(policy)


def build_external_dupe_state(
    novelty_keys: Sequence[str], *, max_complexity: int = 0
) -> dict[str, Any]:
    """Summarize external v2 novelty inputs without paths or row contents.

    The v1 field names are retained on the wire for compatibility, while the
    enclosing generation manifest binds how these keys were derived.
    """
    normalized: list[str] = []
    for index, key in enumerate(novelty_keys):
        normalized.append(
            _require_nonempty_text(key, f"external novelty key {index}")
        )
    unique_keys = sorted(set(normalized))
    maximum = _require_integer(
        max_complexity, "external max_complexity", minimum=0
    )
    if not unique_keys:
        maximum = 0
    state = {
        "schema": EXTERNAL_DUPE_STATE_SCHEMA,
        "unique_structures": len(unique_keys),
        "max_complexity": maximum,
        "structural_keys_sha256": hashlib.sha256(
            _canonical_json_bytes(unique_keys)
        ).hexdigest(),
    }
    return _validate_external_dupe_state(state)


def build_generation_manifest(
    *,
    candidate_format: str,
    structural_key_version: str,
    dedup_mode: str,
    source: str,
    family_balance: str,
    generator_sources: Sequence[Mapping[str, str]],
    families: Sequence[Mapping[str, str]],
    topic_balanced_schedule: Sequence[Mapping[str, Any]],
    selected_template_topics: Sequence[str],
    require_citation: bool,
    complexity_policy: Mapping[str, Any],
    target_unique_skeletons: int,
    external_dupe_state: Mapping[str, Any],
    per_file: int,
    effective_attempt_stride: int,
) -> dict[str, Any]:
    """Build and validate one canonical generation-run manifest."""
    manifest: dict[str, Any] = {
        "schema": RUN_MANIFEST_SCHEMA,
        "candidate_format": candidate_format,
        "structural_key_version": structural_key_version,
        "dedup_mode": dedup_mode,
        "source": source,
        "family_balance": family_balance,
        "generator_sources": [dict(record) for record in generator_sources],
        "families": [dict(record) for record in families],
        "topic_balanced_schedule": [
            dict(record) for record in topic_balanced_schedule
        ],
        "selected_template_topics": list(selected_template_topics),
        "require_citation": require_citation,
        "complexity_policy": dict(complexity_policy),
        "target_unique_skeletons": target_unique_skeletons,
        "external_dupe_state": dict(external_dupe_state),
        "per_file": per_file,
        "effective_attempt_stride": effective_attempt_stride,
    }
    manifest["manifest_sha256"] = canonical_manifest_sha256(manifest)
    return validate_generation_manifest(manifest)


def validate_auto_complexity_state(
    state: Any, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate a content-addressed scheduler checkpoint against its run."""
    validated_manifest = validate_generation_manifest(dict(manifest))
    if not validated_manifest["complexity_policy"]["auto_complexity"]:
        raise GenerationManifestError(
            "auto-complexity state requires a manifest with auto_complexity enabled"
        )
    if not isinstance(state, dict):
        raise GenerationManifestError(
            "auto-complexity state must be a JSON object"
        )
    _require_exact_keys(state, _AUTO_STATE_KEYS, "auto-complexity state")
    if state["schema"] != AUTO_COMPLEXITY_STATE_SCHEMA:
        raise GenerationManifestError(
            f"auto-complexity state schema must be {AUTO_COMPLEXITY_STATE_SCHEMA!r}"
        )
    manifest_sha = _require_sha256(
        state["generation_manifest_sha256"],
        "auto-complexity state.generation_manifest_sha256",
    )
    if manifest_sha != validated_manifest["manifest_sha256"]:
        raise GenerationManifestError(
            "auto-complexity state binds another generation manifest"
        )
    committed = _validate_auto_committed(state["committed"], validated_manifest)
    pending = _validate_auto_pending(
        state["pending"], committed, validated_manifest
    )
    recorded = _require_sha256(
        state["state_sha256"], "auto-complexity state.state_sha256"
    )
    computed = canonical_auto_complexity_state_sha256(state)
    if recorded != computed:
        raise GenerationManifestError(
            "auto-complexity state_sha256 does not match the canonical state "
            f"body (recorded={recorded}, computed={computed})"
        )
    normalized = {
        "schema": AUTO_COMPLEXITY_STATE_SCHEMA,
        "generation_manifest_sha256": manifest_sha,
        "committed": committed,
        "pending": pending,
        "state_sha256": recorded,
    }
    return json.loads(_canonical_json_bytes(normalized).decode("utf-8"))


def build_initial_auto_complexity_state(
    manifest: Mapping[str, Any], scheduler: Mapping[str, Any]
) -> dict[str, Any]:
    """Create the durable state for an auto run before its first shard."""
    validated_manifest = validate_generation_manifest(dict(manifest))
    state: dict[str, Any] = {
        "schema": AUTO_COMPLEXITY_STATE_SCHEMA,
        "generation_manifest_sha256": validated_manifest["manifest_sha256"],
        "committed": {
            "shard_count": 0,
            "candidate_chain_sha256": initial_candidate_chain_sha256(
                validated_manifest["manifest_sha256"]
            ),
            "scheduler": dict(scheduler),
        },
        "pending": None,
    }
    state["state_sha256"] = canonical_auto_complexity_state_sha256(state)
    return validate_auto_complexity_state(state, validated_manifest)


def prepare_auto_complexity_pending_state(
    state: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    file_index: int,
    staging_name: str,
    shard: Mapping[str, Any],
    terminal_marker: Mapping[str, Any] | None,
    scheduler: Mapping[str, Any],
) -> dict[str, Any]:
    """Record the complete next commit while retaining the prior checkpoint."""
    validated_manifest = validate_generation_manifest(dict(manifest))
    current = validate_auto_complexity_state(dict(state), validated_manifest)
    if current["pending"] is not None:
        raise GenerationManifestError(
            "cannot prepare a second auto-complexity transaction while one is pending"
        )
    normalized_shard = _validate_auto_shard(shard, file_index)
    normalized_marker = _validate_auto_marker(
        terminal_marker,
        normalized_shard,
        manifest_sha256=validated_manifest["manifest_sha256"],
    )
    chain = advance_candidate_chain_sha256(
        current["committed"]["candidate_chain_sha256"],
        file_index=file_index,
        shard=normalized_shard,
        terminal_marker=normalized_marker,
    )
    prepared = dict(current)
    prepared["pending"] = {
        "file_index": file_index,
        "staging_name": staging_name,
        "shard": normalized_shard,
        "terminal_marker": normalized_marker,
        "candidate_chain_sha256": chain,
        "scheduler": dict(scheduler),
    }
    prepared["state_sha256"] = canonical_auto_complexity_state_sha256(prepared)
    return validate_auto_complexity_state(prepared, validated_manifest)


def commit_auto_complexity_pending_state(
    state: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Promote one already-materialized pending artifact transaction."""
    validated_manifest = validate_generation_manifest(dict(manifest))
    current = validate_auto_complexity_state(dict(state), validated_manifest)
    pending = current["pending"]
    if pending is None:
        raise GenerationManifestError(
            "auto-complexity state has no pending transaction to commit"
        )
    committed = {
        "shard_count": pending["file_index"],
        "candidate_chain_sha256": pending["candidate_chain_sha256"],
        "scheduler": pending["scheduler"],
    }
    result = dict(current)
    result["committed"] = committed
    result["pending"] = None
    result["state_sha256"] = canonical_auto_complexity_state_sha256(result)
    return validate_auto_complexity_state(result, validated_manifest)


def generation_manifest_path(output_dir: Path | str) -> Path:
    return Path(output_dir) / RUN_MANIFEST_FILENAME


def auto_complexity_state_path(output_dir: Path | str) -> Path:
    return Path(output_dir) / AUTO_COMPLEXITY_STATE_FILENAME


def generation_run_lock_path(output_dir: Path | str) -> Path:
    return Path(output_dir) / RUN_LOCK_FILENAME


@contextmanager
def generation_run_lock(
    output_dir: Path | str, *, blocking: bool = True
):
    """Serialize a run across output-directory replacement and hold its inode."""
    requested = Path(output_dir).absolute()
    if not requested.name or requested.name in {".", ".."}:
        raise GenerationManifestError(
            "generation output must name a real non-root directory entry"
        )
    requested.parent.mkdir(parents=True, exist_ok=True)
    parent = requested.parent.resolve(strict=True)
    directory = parent / requested.name
    try:
        directory.mkdir(exist_ok=True)
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot create generation output directory {directory}: {exc}"
        ) from exc
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    parent_descriptor = -1
    directory_descriptor = -1
    descriptor = -1
    inner_lock_descriptor = -1
    operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    anchor_digest = hashlib.sha256(str(directory).encode("utf-8")).hexdigest()[:16]
    anchor_name = f".english-generation-{anchor_digest}.lock"
    try:
        parent_descriptor = os.open(parent, flags | nofollow)
        parent_info = os.fstat(parent_descriptor)
        descriptor = os.open(
            anchor_name,
            os.O_CREAT | os.O_RDWR | nofollow | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=parent_descriptor,
        )
        anchor_info = os.fstat(descriptor)
        if not stat.S_ISREG(anchor_info.st_mode) or anchor_info.st_nlink != 1:
            raise GenerationManifestError(
                f"generation parent lock must be a non-hardlinked regular file: "
                f"{parent / anchor_name}"
            )
        try:
            fcntl.flock(descriptor, operation)
        except BlockingIOError as exc:
            raise GenerationManifestError(
                f"another generator already holds the run lock for {directory}"
            ) from exc
        directory_descriptor = os.open(
            directory.name,
            flags | nofollow,
            dir_fd=parent_descriptor,
        )
        directory_info = os.fstat(directory_descriptor)
        if not stat.S_ISDIR(directory_info.st_mode):
            raise GenerationManifestError(
                f"generation output is not a directory: {directory}"
            )
        inner_lock_descriptor = os.open(
            RUN_LOCK_FILENAME,
            os.O_CREAT | os.O_RDWR | nofollow | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=directory_descriptor,
        )
        inner_info = os.fstat(inner_lock_descriptor)
        if not stat.S_ISREG(inner_info.st_mode) or inner_info.st_nlink != 1:
            raise GenerationManifestError(
                "generation run lock must be a non-hardlinked regular file"
            )
        fcntl.flock(inner_lock_descriptor, operation)
        lease = _GenerationRunLease(
            directory=directory,
            descriptor=descriptor,
            directory_descriptor=directory_descriptor,
            parent_directory=parent,
            parent_descriptor=parent_descriptor,
            directory_device=directory_info.st_dev,
            directory_inode=directory_info.st_ino,
            parent_device=parent_info.st_dev,
            parent_inode=parent_info.st_ino,
            inner_lock_descriptor=inner_lock_descriptor,
            _token=_LEASE_TOKEN,
        )
        _require_generation_run_lease(directory, lease)
        yield lease
    except FileExistsError as exc:
        raise GenerationManifestError(
            f"generation output path is not a real directory: {directory}"
        ) from exc
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot establish generation run lease for {directory}: {exc}"
        ) from exc
    finally:
        if "lease" in locals():
            lease._active = False
        for held in (inner_lock_descriptor, descriptor):
            if held >= 0:
                try:
                    fcntl.flock(held, fcntl.LOCK_UN)
                except OSError:
                    pass
                os.close(held)
        if directory_descriptor >= 0:
            os.close(directory_descriptor)
        if parent_descriptor >= 0:
            os.close(parent_descriptor)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise GenerationManifestError(
                f"generation manifest contains duplicate JSON key {key!r}"
            )
        value[key] = item
    return value


def _reject_nonfinite_json(token: str) -> None:
    raise GenerationManifestError(
        f"generation manifest contains non-finite JSON number {token}"
    )


def read_generation_manifest(
    output_dir: Path | str, *, lease: Any = None
) -> dict[str, Any]:
    """Read a required, manifest-bound candidate root."""
    path = generation_manifest_path(output_dir)
    if lease is None:
        with generation_run_lock(output_dir) as acquired:
            return read_generation_manifest(output_dir, lease=acquired)
    if not leased_entry_exists(output_dir, lease, RUN_MANIFEST_FILENAME):
        raise GenerationManifestError(
            f"candidate root has no {RUN_MANIFEST_FILENAME}: {path.parent}"
        )
    try:
        raw = leased_read_bytes(
            output_dir,
            lease,
            RUN_MANIFEST_FILENAME,
            maximum_bytes=MAX_RUN_MANIFEST_BYTES,
            description="generation manifest",
        ).decode("utf-8")
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except GenerationManifestError:
        raise
    except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise GenerationManifestError(
            f"malformed generation manifest {path}: {exc}"
        ) from exc
    return validate_generation_manifest(payload)


def write_generation_manifest_atomic(
    output_dir: Path | str, manifest: Mapping[str, Any], *, lease: Any = None
) -> Path:
    """Durably replace the run manifest using a same-directory atomic rename."""
    validated = validate_generation_manifest(dict(manifest))
    if lease is None:
        with generation_run_lock(output_dir) as acquired:
            return write_generation_manifest_atomic(
                output_dir, validated, lease=acquired
            )
    return leased_write_bytes_atomic(
        output_dir,
        lease,
        RUN_MANIFEST_FILENAME,
        _canonical_json_bytes(validated) + b"\n",
        maximum_bytes=MAX_RUN_MANIFEST_BYTES,
        description="generation manifest",
    )


def read_auto_complexity_state(
    output_dir: Path | str, manifest: Mapping[str, Any], *, lease: Any = None
) -> dict[str, Any]:
    """Read the required non-aliased auto-complexity scheduler checkpoint."""
    path = auto_complexity_state_path(output_dir)
    if lease is None:
        with generation_run_lock(output_dir) as acquired:
            return read_auto_complexity_state(
                output_dir, manifest, lease=acquired
            )
    if not leased_entry_exists(
        output_dir, lease, AUTO_COMPLEXITY_STATE_FILENAME
    ):
        raise GenerationManifestError(
            f"active auto-complexity run has no {AUTO_COMPLEXITY_STATE_FILENAME}: "
            f"{path.parent}"
        )
    try:
        raw = leased_read_bytes(
            output_dir,
            lease,
            AUTO_COMPLEXITY_STATE_FILENAME,
            maximum_bytes=MAX_AUTO_COMPLEXITY_STATE_BYTES,
            description="auto-complexity state",
        ).decode("utf-8")
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except GenerationManifestError:
        raise
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise GenerationManifestError(
            f"malformed auto-complexity state {path}: {exc}"
        ) from exc
    return validate_auto_complexity_state(payload, manifest)


def _require_generation_run_lease(
    directory: Path, lease: Any
) -> _GenerationRunLease:
    if (
        not isinstance(lease, _GenerationRunLease)
        or not lease._active
        or lease._token is not _LEASE_TOKEN
    ):
        raise GenerationManifestError(
            "a live, path-matched generation_run_lock lease is required"
        )
    requested = Path(directory).absolute()
    canonical = requested.parent.resolve(strict=True) / requested.name
    if canonical != lease.directory:
        raise GenerationManifestError(
            "a live, path-matched generation_run_lock lease is required"
        )
    try:
        parent_fd_info = os.fstat(lease.parent_descriptor)
        directory_fd_info = os.fstat(lease.directory_descriptor)
        parent_path_info = os.stat(lease.parent_directory, follow_symlinks=False)
        directory_path_info = os.stat(
            lease.directory.name,
            dir_fd=lease.parent_descriptor,
            follow_symlinks=False,
        )
    except OSError as exc:
        raise GenerationManifestError(
            f"generation output directory changed during the lease: {exc}"
        ) from exc
    parent_identity = (lease.parent_device, lease.parent_inode)
    directory_identity = (lease.directory_device, lease.directory_inode)
    if (
        not stat.S_ISDIR(parent_fd_info.st_mode)
        or not stat.S_ISDIR(parent_path_info.st_mode)
        or (parent_fd_info.st_dev, parent_fd_info.st_ino) != parent_identity
        or (parent_path_info.st_dev, parent_path_info.st_ino) != parent_identity
        or not stat.S_ISDIR(directory_fd_info.st_mode)
        or not stat.S_ISDIR(directory_path_info.st_mode)
        or (directory_fd_info.st_dev, directory_fd_info.st_ino) != directory_identity
        or (directory_path_info.st_dev, directory_path_info.st_ino) != directory_identity
    ):
        raise GenerationManifestError(
            "generation output directory was replaced during the active lease"
        )
    return lease


def require_generation_run_lease(
    output_dir: Path | str, lease: Any
) -> _GenerationRunLease:
    """Public inode-stable lease assertion for generator-side mutations."""
    return _require_generation_run_lease(Path(output_dir), lease)


def _require_leaf_name(name: str, description: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise GenerationManifestError(
            f"{description} must be a single safe directory-entry name"
        )
    return name


def leased_list_names(output_dir: Path | str, lease: Any) -> list[str]:
    held = _require_generation_run_lease(Path(output_dir), lease)
    try:
        names: list[str] = []
        with os.scandir(held.directory_descriptor) as entries:
            for entry in entries:
                names.append(entry.name)
                if len(names) > MAX_OUTPUT_DIRECTORY_ENTRIES:
                    raise GenerationManifestError(
                        "generation output exceeds the directory-entry ceiling "
                        f"of {MAX_OUTPUT_DIRECTORY_ENTRIES}"
                    )
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot list generation output directory: {exc}"
        ) from exc
    _require_generation_run_lease(Path(output_dir), held)
    return sorted(names)


def leased_entry_exists(
    output_dir: Path | str, lease: Any, name: str
) -> bool:
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, "generation artifact name")
    try:
        os.stat(
            leaf,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot inspect generation artifact {leaf}: {exc}"
        ) from exc
    _require_generation_run_lease(Path(output_dir), held)
    return True


def leased_read_bytes(
    output_dir: Path | str,
    lease: Any,
    name: str,
    *,
    maximum_bytes: int,
    description: str,
) -> bytes:
    """Read one bounded regular file via openat without a pathname TOCTOU."""
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, description)
    descriptor = -1
    try:
        descriptor = os.open(
            leaf,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
            dir_fd=held.directory_descriptor,
        )
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise GenerationManifestError(
                f"{description} must be a non-hardlinked regular file: {leaf}"
            )
        if before.st_size > maximum_bytes:
            raise GenerationManifestError(
                f"{description} exceeds the {maximum_bytes}-byte limit: {leaf}"
            )
        chunks: list[bytes] = []
        remaining = maximum_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b"".join(chunks)
        if len(payload) > maximum_bytes:
            raise GenerationManifestError(
                f"{description} exceeds the {maximum_bytes}-byte limit: {leaf}"
            )
        after = os.fstat(descriptor)
        if (
            (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
            or len(payload) != before.st_size
        ):
            raise GenerationManifestError(
                f"{description} changed while it was read: {leaf}"
            )
    except FileNotFoundError as exc:
        raise GenerationManifestError(f"missing {description}: {leaf}") from exc
    except GenerationManifestError:
        raise
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot read {description} {leaf}: {exc}"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    _require_generation_run_lease(Path(output_dir), held)
    return payload


@contextmanager
def leased_open_binary_reader(
    output_dir: Path | str,
    lease: Any,
    name: str,
    *,
    maximum_bytes: int,
    description: str,
):
    """Yield a bounded descriptor-backed reader and verify it stayed stable."""
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, description)
    descriptor = -1
    handle = None
    before = None
    try:
        descriptor = os.open(
            leaf,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
            dir_fd=held.directory_descriptor,
        )
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise GenerationManifestError(
                f"{description} must be a non-hardlinked regular file: {leaf}"
            )
        if before.st_size > maximum_bytes:
            raise GenerationManifestError(
                f"{description} exceeds the {maximum_bytes}-byte limit: {leaf}"
            )
        handle = os.fdopen(descriptor, "rb", closefd=False)
        yield handle
        after = os.fstat(descriptor)
        if (
            (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise GenerationManifestError(
                f"{description} changed while it was streamed: {leaf}"
            )
        _require_generation_run_lease(Path(output_dir), held)
    except FileNotFoundError as exc:
        raise GenerationManifestError(f"missing {description}: {leaf}") from exc
    finally:
        if handle is not None:
            handle.close()
        if descriptor >= 0:
            os.close(descriptor)


def leased_regular_stat(
    output_dir: Path | str, lease: Any, name: str, *, description: str
) -> os.stat_result:
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, description)
    try:
        info = os.stat(
            leaf,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot stat {description} {leaf}: {exc}"
        ) from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise GenerationManifestError(
            f"{description} must be a non-hardlinked regular file: {leaf}"
        )
    return info


def leased_unlink(
    output_dir: Path | str,
    lease: Any,
    name: str,
    *,
    missing_ok: bool,
) -> None:
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, "generation artifact name")
    try:
        os.unlink(leaf, dir_fd=held.directory_descriptor)
        os.fsync(held.directory_descriptor)
    except FileNotFoundError:
        if not missing_ok:
            raise GenerationManifestError(f"missing generation artifact: {leaf}")
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot remove generation artifact {leaf}: {exc}"
        ) from exc
    _require_generation_run_lease(Path(output_dir), held)


def _leased_destination_is_replaceable(
    held: _GenerationRunLease, name: str, description: str
) -> None:
    try:
        info = os.stat(
            name,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise GenerationManifestError(
            f"existing {description} must be a non-hardlinked regular file: {name}"
        )


def leased_write_bytes_atomic(
    output_dir: Path | str,
    lease: Any,
    name: str,
    payload: bytes,
    *,
    maximum_bytes: int,
    description: str,
) -> Path:
    """Durably replace one artifact through a stable output-directory FD."""
    held = _require_generation_run_lease(Path(output_dir), lease)
    leaf = _require_leaf_name(name, description)
    if len(payload) > maximum_bytes:
        raise GenerationManifestError(
            f"{description} exceeds the {maximum_bytes}-byte limit"
        )
    _leased_destination_is_replaceable(held, leaf, description)
    temporary = f".{leaf}.atomic-{secrets.token_hex(16)}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=held.directory_descriptor,
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise GenerationManifestError(
                f"temporary {description} is not a private regular file"
            )
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short write")
            view = view[written:]
        os.fsync(descriptor)
        _require_generation_run_lease(Path(output_dir), held)
        os.replace(
            temporary,
            leaf,
            src_dir_fd=held.directory_descriptor,
            dst_dir_fd=held.directory_descriptor,
        )
        temporary = ""
        destination = os.stat(
            leaf,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
        if (destination.st_dev, destination.st_ino) != (info.st_dev, info.st_ino):
            raise GenerationManifestError(
                f"{description} replacement did not publish the staged inode"
            )
        os.fsync(held.directory_descriptor)
        _require_generation_run_lease(Path(output_dir), held)
    except GenerationManifestError:
        raise
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot atomically write {description} {leaf}: {exc}"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary:
            try:
                os.unlink(temporary, dir_fd=held.directory_descriptor)
            except FileNotFoundError:
                pass
    return Path(output_dir) / leaf


def create_leased_staging_file(
    output_dir: Path | str,
    lease: Any,
    destination_name: str,
) -> _LeasedStagingFile:
    held = _require_generation_run_lease(Path(output_dir), lease)
    destination = _require_leaf_name(destination_name, "candidate shard name")
    _leased_destination_is_replaceable(held, destination, "candidate shard")
    for _ in range(32):
        name = f".{destination}.stage-{secrets.token_hex(16)}.tmp"
        try:
            descriptor = os.open(
                name,
                os.O_RDWR
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=held.directory_descriptor,
            )
        except FileExistsError:
            continue
        except OSError as exc:
            raise GenerationManifestError(
                f"cannot create private candidate staging file: {exc}"
            ) from exc
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            os.close(descriptor)
            try:
                os.unlink(name, dir_fd=held.directory_descriptor)
            except FileNotFoundError:
                pass
            raise GenerationManifestError(
                "candidate staging descriptor is not a private regular file"
            )
        return _LeasedStagingFile(
            lease=held,
            destination_name=destination,
            name=name,
            descriptor=descriptor,
            device=info.st_dev,
            inode=info.st_ino,
        )
    raise GenerationManifestError("cannot allocate a unique candidate staging file")


def open_leased_staging_file(
    output_dir: Path | str,
    lease: Any,
    destination_name: str,
    staging_name: str,
) -> _LeasedStagingFile:
    held = _require_generation_run_lease(Path(output_dir), lease)
    destination = _require_leaf_name(destination_name, "candidate shard name")
    staging_leaf = _require_leaf_name(staging_name, "candidate staging name")
    expected_prefix = f".{destination}.stage-"
    if re.fullmatch(
        re.escape(expected_prefix) + r"[0-9a-f]{32}\.tmp", staging_leaf
    ) is None:
        raise GenerationManifestError("candidate staging name is not canonical")
    try:
        descriptor = os.open(
            staging_leaf,
            os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
            dir_fd=held.directory_descriptor,
        )
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot reopen durable candidate staging file {staging_leaf}: {exc}"
        ) from exc
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(descriptor)
        raise GenerationManifestError(
            "durable candidate staging file is not a private regular file"
        )
    return _LeasedStagingFile(
        lease=held,
        destination_name=destination,
        name=staging_leaf,
        descriptor=descriptor,
        device=info.st_dev,
        inode=info.st_ino,
    )


def leased_staging_sha256(
    output_dir: Path | str,
    staging: Any,
    *,
    maximum_bytes: int,
) -> tuple[str, int]:
    info = validate_leased_staging_file(
        output_dir, staging, maximum_bytes=maximum_bytes
    )
    digest = hashlib.sha256()
    offset = 0
    while offset < info.st_size:
        chunk = os.pread(staging.descriptor, min(1024 * 1024, info.st_size - offset), offset)
        if not chunk:
            raise GenerationManifestError("candidate staging file ended during hashing")
        digest.update(chunk)
        offset += len(chunk)
    after = validate_leased_staging_file(
        output_dir, staging, maximum_bytes=maximum_bytes
    )
    if after.st_size != info.st_size:
        raise GenerationManifestError("candidate staging file changed during hashing")
    return digest.hexdigest(), info.st_size


def validate_leased_staging_file(
    output_dir: Path | str,
    staging: Any,
    *,
    maximum_bytes: int,
) -> os.stat_result:
    if not isinstance(staging, _LeasedStagingFile) or not staging._active:
        raise GenerationManifestError("a live leased candidate staging file is required")
    held = _require_generation_run_lease(Path(output_dir), staging.lease)
    info = os.fstat(staging.descriptor)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or (info.st_dev, info.st_ino) != (staging.device, staging.inode)
        or info.st_size > maximum_bytes
    ):
        raise GenerationManifestError(
            "candidate staging file changed identity, link count, or exceeded its byte limit"
        )
    path_info = os.stat(
        staging.name,
        dir_fd=held.directory_descriptor,
        follow_symlinks=False,
    )
    if (path_info.st_dev, path_info.st_ino) != (staging.device, staging.inode):
        raise GenerationManifestError("candidate staging directory entry was replaced")
    return info


def publish_leased_staging_file(
    output_dir: Path | str,
    staging: Any,
    *,
    maximum_bytes: int = MAX_CANDIDATE_SHARD_BYTES,
) -> Path:
    info = validate_leased_staging_file(
        output_dir,
        staging,
        maximum_bytes=maximum_bytes,
    )
    held = staging.lease
    os.fsync(staging.descriptor)
    _require_generation_run_lease(Path(output_dir), held)
    try:
        os.link(
            staging.name,
            staging.destination_name,
            src_dir_fd=held.directory_descriptor,
            dst_dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
    except OSError as exc:
        try:
            existing = os.stat(
                staging.destination_name,
                dir_fd=held.directory_descriptor,
                follow_symlinks=False,
            )
        except OSError:
            existing = None
        if (
            existing is None
            or not stat.S_ISREG(existing.st_mode)
            or (existing.st_dev, existing.st_ino)
            != (info.st_dev, info.st_ino)
            or existing.st_nlink != 2
        ):
            if isinstance(exc, FileExistsError):
                raise GenerationManifestError(
                    "candidate shard destination already exists; refusing to "
                    f"overwrite {staging.destination_name}"
                ) from exc
            raise GenerationManifestError(
                f"cannot publish candidate shard {staging.destination_name}: "
                f"{exc}"
            ) from exc
    try:
        destination = os.stat(
            staging.destination_name,
            dir_fd=held.directory_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(destination.st_mode)
            or (destination.st_dev, destination.st_ino)
            != (info.st_dev, info.st_ino)
            or destination.st_nlink != 2
        ):
            raise GenerationManifestError(
                "published candidate shard has another inode or link count"
            )
        os.fsync(held.directory_descriptor)
        os.unlink(staging.name, dir_fd=held.directory_descriptor)
        staging.name = ""
        published = os.fstat(staging.descriptor)
        if (
            not stat.S_ISREG(published.st_mode)
            or (published.st_dev, published.st_ino)
            != (info.st_dev, info.st_ino)
            or published.st_nlink != 1
        ):
            raise GenerationManifestError(
                "published candidate shard did not become a private inode"
            )
        destination_descriptor = os.open(
            staging.destination_name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=held.directory_descriptor,
        )
        try:
            reopened = os.fstat(destination_descriptor)
            if (
                not stat.S_ISREG(reopened.st_mode)
                or (reopened.st_dev, reopened.st_ino)
                != (info.st_dev, info.st_ino)
                or reopened.st_nlink != 1
            ):
                raise GenerationManifestError(
                    "published candidate destination changed after unlink"
                )
        finally:
            os.close(destination_descriptor)
        os.fsync(held.directory_descriptor)
    except GenerationManifestError:
        raise
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot finalize candidate shard {staging.destination_name}: {exc}"
        ) from exc
    _require_generation_run_lease(Path(output_dir), held)
    return Path(output_dir) / staging.destination_name


def repair_interrupted_candidate_publications(
    output_dir: Path | str, lease: Any
) -> int:
    """Drop leftover staging links from an interrupted link-and-unlink publish."""
    held = _require_generation_run_lease(Path(output_dir), lease)
    repaired = 0
    pattern = re.compile(
        r"^\.(english_candidates_[0-9]{4,}\.jsonl)"
        r"\.stage-[0-9a-f]{32}\.tmp$"
    )
    for staging_name in leased_list_names(output_dir, held):
        match = pattern.fullmatch(staging_name)
        if match is None:
            continue
        destination_name = match.group(1)
        try:
            staging_info = os.stat(
                staging_name,
                dir_fd=held.directory_descriptor,
                follow_symlinks=False,
            )
            destination_info = os.stat(
                destination_name,
                dir_fd=held.directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise GenerationManifestError(
                "cannot inspect interrupted candidate publication: "
                f"{staging_name}: {exc}"
            ) from exc
        if (
            stat.S_ISREG(staging_info.st_mode)
            and stat.S_ISREG(destination_info.st_mode)
            and (staging_info.st_dev, staging_info.st_ino)
            == (destination_info.st_dev, destination_info.st_ino)
            and staging_info.st_nlink == 2
            and destination_info.st_nlink == 2
        ):
            try:
                os.fsync(held.directory_descriptor)
                os.unlink(staging_name, dir_fd=held.directory_descriptor)
                destination_descriptor = os.open(
                    destination_name,
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=held.directory_descriptor,
                )
                try:
                    repaired_info = os.fstat(destination_descriptor)
                    if (
                        not stat.S_ISREG(repaired_info.st_mode)
                        or (repaired_info.st_dev, repaired_info.st_ino)
                        != (destination_info.st_dev, destination_info.st_ino)
                        or repaired_info.st_nlink != 1
                    ):
                        raise GenerationManifestError(
                            "repaired candidate destination changed identity"
                        )
                finally:
                    os.close(destination_descriptor)
            except GenerationManifestError:
                raise
            except OSError as exc:
                raise GenerationManifestError(
                    "cannot finish interrupted candidate publication: "
                    f"{staging_name}: {exc}"
                ) from exc
            repaired += 1
    if repaired:
        os.fsync(held.directory_descriptor)
    _require_generation_run_lease(Path(output_dir), held)
    return repaired


def close_leased_staging_file(staging: Any, *, remove: bool) -> None:
    if not isinstance(staging, _LeasedStagingFile) or not staging._active:
        return
    staging._active = False
    try:
        os.close(staging.descriptor)
    finally:
        if remove and staging.name:
            try:
                os.unlink(
                    staging.name,
                    dir_fd=staging.lease.directory_descriptor,
                )
            except FileNotFoundError:
                pass


def write_auto_complexity_state_atomic(
    output_dir: Path | str,
    state: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    lease: Any,
) -> Path:
    """Durably replace scheduler state under the path-matched generation lock."""
    directory = Path(output_dir)
    _require_generation_run_lease(directory, lease)
    validated = validate_auto_complexity_state(dict(state), manifest)
    return leased_write_bytes_atomic(
        directory,
        lease,
        AUTO_COMPLEXITY_STATE_FILENAME,
        _canonical_json_bytes(validated) + b"\n",
        maximum_bytes=MAX_AUTO_COMPLEXITY_STATE_BYTES,
        description="auto-complexity state",
    )


def has_active_candidate_output(
    output_dir: Path | str, *, lease: Any = None
) -> bool:
    """Whether this root contains any active candidate shard, including empty ones."""
    if lease is not None:
        return any(
            name.startswith(CANDIDATE_FILE_PREFIX)
            and name.endswith(CANDIDATE_FILE_SUFFIX)
            for name in leased_list_names(output_dir, lease)
        )
    directory = Path(output_dir)
    if not directory.is_dir():
        return False
    try:
        paths = directory.iterdir()
        return any(
            path.name.startswith(CANDIDATE_FILE_PREFIX)
            and path.name.endswith(CANDIDATE_FILE_SUFFIX)
            for path in paths
        )
    except OSError as exc:
        raise GenerationManifestError(
            f"cannot inspect generation output directory {directory}: {exc}"
        ) from exc


def _changed_top_level_fields(
    actual: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    return sorted(
        key
        for key in set(actual) | set(expected)
        if actual.get(key) != expected.get(key)
    )


def ensure_generation_manifest(
    output_dir: Path | str,
    expected_manifest: Mapping[str, Any],
    *,
    lease: Any = None,
) -> dict[str, Any]:
    """Initialize a fresh root or fail closed before resuming active output.

    An otherwise data-empty directory may replace a stale or malformed
    manifest.  A valid manifest with different inputs is never silently
    replaced, even before the first shard, because another generator may have
    initialized that run.  Once any active candidate shard exists, absence,
    corruption, or drift is terminal.  Callers must not apply this resume check
    to external duplicate roots; only their derived novelty state is bound.
    """
    expected = validate_generation_manifest(dict(expected_manifest))
    directory = Path(output_dir)
    if directory.exists() and not directory.is_dir():
        raise GenerationManifestError(
            f"generation output exists but is not a directory: {directory}"
        )
    if lease is not None:
        held = _require_generation_run_lease(directory, lease)
        return _ensure_generation_manifest_locked(directory, expected, held)
    with generation_run_lock(directory) as held:
        return _ensure_generation_manifest_locked(directory, expected, held)


def _ensure_generation_manifest_locked(
    directory: Path,
    expected: Mapping[str, Any],
    lease: _GenerationRunLease,
) -> dict[str, Any]:
    _require_generation_run_lease(directory, lease)
    active = has_active_candidate_output(directory, lease=lease)
    try:
        actual = read_generation_manifest(directory, lease=lease)
    except GenerationManifestError as exc:
        if active:
            raise GenerationManifestError(
                f"refusing to resume active candidate output {directory}: {exc}"
            ) from exc
        write_generation_manifest_atomic(directory, expected, lease=lease)
        return expected
    if actual != expected:
        changed = _changed_top_level_fields(actual, expected)
        state = "active candidate output" if active else "initialized run"
        raise GenerationManifestError(
            f"refusing to replace {state} {directory}: generation manifest "
            f"mismatch in {', '.join(changed) or '<unknown>'}"
        )
    return actual


def bind_artifact_to_generation_manifest(
    payload: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind a target/saturation marker payload to an exact generation run."""
    validated = validate_generation_manifest(dict(manifest))
    result = dict(payload)
    existing = result.get(ARTIFACT_MANIFEST_SHA_FIELD)
    expected = validated["manifest_sha256"]
    if existing is not None and existing != expected:
        raise GenerationManifestError(
            f"artifact already binds a different generation manifest: {existing}"
        )
    result[ARTIFACT_MANIFEST_SHA_FIELD] = expected
    return result


def artifact_matches_generation_manifest(
    payload: Any, manifest: Mapping[str, Any]
) -> bool:
    """Return whether a marker is bound to this exact, valid run manifest."""
    if not isinstance(payload, Mapping):
        return False
    try:
        expected = validate_generation_manifest(dict(manifest))["manifest_sha256"]
    except GenerationManifestError:
        return False
    return payload.get(ARTIFACT_MANIFEST_SHA_FIELD) == expected
