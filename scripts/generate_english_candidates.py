#!/usr/bin/env python3
"""Deterministic, offline generator for English reasoning candidate samples.

The API-backed English pipeline is still the verifier/admission path. This script
only creates raw candidates that match the pipeline sample contract:
``instruction``, ``thought``, ``response``, and ``topic``. Each row is checked by
the existing deterministic thought gate before it is written.

Usage:
  python3 scripts/generate_english_candidates.py --target-unique-skeletons 200
  python3 scripts/generate_english_candidates.py --source template --per-file 100

By default, the CLI emits oracle-backed family candidates from
``english_meaning_pipeline/scripts/english_topics``. The older topic/lens
template source remains available as ``--source template`` for compatibility and
stress runs.

Output files are JSONL:
  english_meaning_pipeline/data/candidates/english_candidates_0001.jsonl

CLI runs structurally deduplicate against active and ``--dupe-root`` corpora.
Because the current deterministic family registry has finite formal capacity,
``--per-file`` is an upper bound: exhaustion finalizes an explicit short (or
empty) shard plus a ``.structural_saturation.json`` telemetry marker and stops.
It never fills the request with lexical reskins or an unverified prose fallback.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
import stat
import sys
import tempfile
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from . import english_generation_manifest as _GENERATION_MANIFEST
except ImportError:  # Direct ``python scripts/generate_english_candidates.py``.
    import english_generation_manifest as _GENERATION_MANIFEST


REPO_ROOT = Path(__file__).resolve().parents[1]
ENGLISH_ROOT = REPO_ROOT / "english_meaning_pipeline"


def _load_english_module(alias: str, relative_path: str):
    """Load an English helper without binding the co-resident top-level ``src``."""
    path = ENGLISH_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {alias} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_TOPIC_TREE = _load_english_module(
    "_cmodels_english_topic_tree",
    "src/generation/topic_tree.py",
)
_THOUGHT_GATE = _load_english_module(
    "_cmodels_english_thought_gate",
    "src/verification/thought_gate.py",
)
_FAMILY_CONTRACT = _load_english_module(
    "_cmodels_english_family_contract",
    "scripts/family_contract.py",
)
get_all_topics = _TOPIC_TREE.get_all_topics
verify_thought = _THOUGHT_GATE.verify_thought

# --source families support (merged from the retired english_meaning_pipeline/scripts/ generator):
# the family registry (english_families.ENGLISH_FAMILIES) + logic_oracle live under the english pipeline's
# scripts dir. Import them LAZILY so the default template path (and its tests) never require them on PATH.
_ENGLISH_SCRIPTS = str(ENGLISH_ROOT / "scripts")
_FAMILIES = None
_FAMILY_TOPIC_GROUPS = None
_FAMILY_CACHE_GUARD = None
_LOGIC_ORACLE = None


_VALIDATED_ADMISSION_TOKEN = object()


@dataclass(frozen=True)
class _CandidateRowSnapshot:
    """One immutable parsed view of bytes read from a candidate shard."""

    line_number: int
    canonical_json: str
    fingerprint: str
    structural_key: str


@dataclass(frozen=True)
class _CandidateShardSnapshot:
    """Exact shard bytes and derived rows captured through one leased read."""

    index: int
    path: Path
    sha256: str
    size: int
    rows: Tuple[_CandidateRowSnapshot, ...]


@dataclass(frozen=True)
class _ValidatedCandidateRow:
    """Private proof that one immutable row passed the admission replay."""

    line_number: int
    canonical_json: str
    fingerprint: str
    structural_key: str
    validation_valid: bool
    validation_errors: Tuple[str, ...]
    root_nonce: Any
    token: Any


@dataclass(frozen=True)
class _ValidatedCandidateShard:
    """A shard whose exact snapshotted rows passed complete root replay."""

    index: int
    path: Path
    sha256: str
    size: int
    rows: Tuple[_ValidatedCandidateRow, ...]
    root_nonce: Any
    token: Any


@dataclass(frozen=True)
class _ValidatedGenerationRoot:
    """Lease-bound immutable admission transaction result."""

    output_dir: Path
    manifest_json: str
    shards: Tuple[_ValidatedCandidateShard, ...]
    lease: Any
    nonce: Any
    token: Any


def _reset_generation_runtime_for_run() -> None:
    """Reload source-backed generator state once per independent run."""
    global _TOPIC_TREE, _THOUGHT_GATE, _FAMILY_CONTRACT
    global get_all_topics, verify_thought
    global _FAMILIES, _FAMILY_TOPIC_GROUPS, _FAMILY_CACHE_GUARD
    global _LOGIC_ORACLE

    for name in tuple(sys.modules):
        if (
            name in {
                "english_families",
                "logic_oracle",
                "finite_monadic_logic",
                "finite_set_relation",
                "finite_relational_logic",
                "family_contract",
            }
            or name == "english_topics"
            or name.startswith("english_topics.")
        ):
            sys.modules.pop(name, None)
    _FAMILIES = None
    _FAMILY_TOPIC_GROUPS = None
    _FAMILY_CACHE_GUARD = None
    _LOGIC_ORACLE = None
    _TOPIC_TREE = _load_english_module(
        "_cmodels_english_topic_tree",
        "src/generation/topic_tree.py",
    )
    _THOUGHT_GATE = _load_english_module(
        "_cmodels_english_thought_gate",
        "src/verification/thought_gate.py",
    )
    _FAMILY_CONTRACT = _load_english_module(
        "_cmodels_english_family_contract",
        "scripts/family_contract.py",
    )
    get_all_topics = _TOPIC_TREE.get_all_topics
    verify_thought = _THOUGHT_GATE.verify_thought


def _activate_english_scripts(*, fresh_registry: bool = False) -> None:
    """Make this checkout authoritative for co-resident top-level helpers."""
    while _ENGLISH_SCRIPTS in sys.path:
        sys.path.remove(_ENGLISH_SCRIPTS)
    sys.path.insert(0, _ENGLISH_SCRIPTS)
    scripts_root = (ENGLISH_ROOT / "scripts").resolve()
    protected = (
        "english_families",
        "logic_oracle",
        "finite_monadic_logic",
        "finite_set_relation",
        "finite_relational_logic",
    )
    for name, module in list(sys.modules.items()):
        if not (
            name in protected
            or name == "english_topics"
            or name.startswith("english_topics.")
        ):
            continue
        module_file = getattr(module, "__file__", None)
        canonical = False
        if isinstance(module_file, str):
            try:
                canonical = Path(module_file).resolve().is_relative_to(
                    scripts_root
                )
            except OSError:
                canonical = False
        if fresh_registry and (
            name == "english_families"
            or name == "english_topics"
            or name.startswith("english_topics.")
        ):
            canonical = False
        if not canonical:
            sys.modules.pop(name, None)


def _assert_canonical_english_module(module: Any, relative_path: str) -> None:
    expected = (ENGLISH_ROOT / "scripts" / relative_path).resolve()
    module_file = getattr(module, "__file__", None)
    try:
        actual = Path(module_file).resolve() if isinstance(module_file, str) else None
    except OSError:
        actual = None
    if actual != expected:
        raise ImportError(
            f"English helper resolved outside this checkout: expected "
            f"{expected}, got {actual}"
        )


def _family_cache_guard(families: Sequence[Any]) -> Tuple[Tuple[Any, ...], ...]:
    """Seal cheap identities whose replacement requires full registry trust."""
    return tuple(
        (
            family,
            getattr(family, "__code__", None),
            getattr(family, "__name__", None),
            getattr(family, "__module__", None),
        )
        for family in families
    )


def _family_cache_guard_matches(
    families: Sequence[Any], guard: Any
) -> bool:
    if (
        not isinstance(families, (list, tuple))
        or not isinstance(guard, tuple)
        or len(families) != len(guard)
    ):
        return False
    return all(
        isinstance(sealed, tuple)
        and len(sealed) == 4
        and family is sealed[0]
        and getattr(family, "__code__", None) is sealed[1]
        and getattr(family, "__name__", None) == sealed[2]
        and getattr(family, "__module__", None) == sealed[3]
        for family, sealed in zip(families, guard)
    )


def _load_families():
    """Return the locally sealed, oracle-trusted English family registry."""
    global _FAMILIES, _FAMILY_TOPIC_GROUPS, _FAMILY_CACHE_GUARD
    if _FAMILIES is None:
        _activate_english_scripts(fresh_registry=True)
        module = importlib.import_module("english_families")
        _assert_canonical_english_module(module, "english_families.py")
        _FAMILIES = list(module.ENGLISH_FAMILIES)
    if _family_cache_guard_matches(_FAMILIES, _FAMILY_CACHE_GUARD):
        return _FAMILIES
    oracle = _load_logic_oracle()
    trusted = tuple(oracle.trusted_registered_families())
    cached = tuple(_FAMILIES) if isinstance(_FAMILIES, (list, tuple)) else ()
    if cached != trusted:
        _FAMILIES = list(trusted)
        _FAMILY_TOPIC_GROUPS = None
    _FAMILY_CACHE_GUARD = _family_cache_guard(_FAMILIES)
    return _FAMILIES


def _family_topic_groups():
    """Return stable ``(topic_order, topic -> family_indices)`` for balancing."""
    global _FAMILY_TOPIC_GROUPS
    if _FAMILY_TOPIC_GROUPS is not None:
        return _FAMILY_TOPIC_GROUPS
    groups: Dict[str, List[int]] = {}
    order: List[str] = []
    for idx, family in enumerate(_load_families()):
        try:
            probe = family(idx, 0) if _family_accepts_complexity(family) else family(idx)
            topic = str(probe.get("topic", "")).strip()
        except Exception:
            topic = ""
        if not topic:
            topic = "<missing-topic>"
        if topic not in groups:
            groups[topic] = []
            order.append(topic)
        groups[topic].append(idx)
    _FAMILY_TOPIC_GROUPS = (order, groups)
    return _FAMILY_TOPIC_GROUPS


def _load_logic_oracle():
    """Return the logic_oracle module (cached, best-effort); used to re-derive a triplet's _check."""
    global _LOGIC_ORACLE
    if _LOGIC_ORACLE is None:
        _activate_english_scripts()
        module = importlib.import_module("logic_oracle")
        _assert_canonical_english_module(module, "logic_oracle.py")
        _LOGIC_ORACLE = module
    return _LOGIC_ORACLE


FILE_PREFIX = "english_candidates_"
FILE_SUFFIX = ".jsonl"
TARGET_STOP_MARKER_SUFFIX = ".target_stop.json"
STRUCTURAL_SATURATION_MARKER_SUFFIX = ".structural_saturation.json"
FORMAT_VERSION = "english-candidates-v2"
DEFAULT_OUTPUT_DIR = ENGLISH_ROOT / "data" / "candidates"
SKELETON_HASH_LEN = 16
STRUCTURAL_KEY_VERSION = "english-structural-v1"


REASONING_MODES: Sequence[Tuple[str, str]] = (
    (
        "sufficient_condition",
        "State the sufficient condition, then use modus ponens to derive the "
        "bounded conclusion.",
    ),
    (
        "necessary_condition",
        "Separate necessary from sufficient conditions and use the "
        "contrapositive to test the claim.",
    ),
    (
        "quantifier_scope",
        "Translate the claim into first-order logic and resolve the "
        "quantifier scope.",
    ),
    (
        "counterexample",
        "Construct a formal counterexample that refutes the universal claim.",
    ),
    (
        "biconditional_split",
        "Split a biconditional into both directions and check each side.",
    ),
    (
        "syllogism",
        "Use a syllogism to connect the category rule to the case at hand.",
    ),
)


def target_stop_marker(path: Path) -> Path:
    return path.with_name(path.name + TARGET_STOP_MARKER_SUFFIX)


def _target_stop_payload(
    *,
    line_count: int,
    target_unique_skeletons: int,
    generation_manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    return _GENERATION_MANIFEST.bind_artifact_to_generation_manifest(
        {
            "schema_version": 1,
            "kind": "target_unique_skeletons_stop",
            "line_count": int(line_count),
            "target_unique_skeletons": int(target_unique_skeletons),
        },
        generation_manifest,
    )


def _canonical_json_line(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            dict(payload),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )


def _write_durable_bytes_atomic(
    path: Path, payload: bytes, *, run_lease: Any = None
) -> None:
    """Atomically publish exact bytes and fsync both file and parent directory."""
    if run_lease is not None:
        _GENERATION_MANIFEST.leased_write_bytes_atomic(
            path.parent,
            run_lease,
            path.name,
            payload,
            maximum_bytes=max(
                _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES,
                len(payload),
            ),
            description="generation artifact",
        )
        return
    descriptor = -1
    temp_name: Optional[str] = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        temp_name = None
        directory_fd = os.open(
            path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError as exc:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"cannot atomically write generation artifact {path}: {exc}"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def _publish_auto_candidate_shard(
    staging: Any, destination: Path, *, run_lease: Any
) -> None:
    """Publish an already-fsynced shard and durably commit its directory entry."""
    if staging.destination_name != destination.name:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "candidate staging destination differs from requested shard"
        )
    _GENERATION_MANIFEST.publish_leased_staging_file(
        destination.parent,
        staging,
        maximum_bytes=_GENERATION_MANIFEST.MAX_CANDIDATE_SHARD_BYTES,
    )


def write_target_stop_marker(
        path: Path,
        *,
        line_count: int,
        target_unique_skeletons: int,
        generation_manifest: Mapping[str, Any],
        _run_lease: Any = None) -> None:
    payload = _target_stop_payload(
        line_count=line_count,
        target_unique_skeletons=target_unique_skeletons,
        generation_manifest=generation_manifest,
    )
    _write_durable_bytes_atomic(
        target_stop_marker(path),
        _canonical_json_line(payload),
        run_lease=_run_lease,
    )


def remove_target_stop_marker(path: Path, *, _run_lease: Any = None) -> None:
    if _run_lease is not None:
        _GENERATION_MANIFEST.leased_unlink(
            path.parent,
            _run_lease,
            target_stop_marker(path).name,
            missing_ok=True,
        )
        return
    try:
        target_stop_marker(path).unlink()
    except FileNotFoundError:
        pass


def structural_saturation_marker(path: Path) -> Path:
    return path.with_name(path.name + STRUCTURAL_SATURATION_MARKER_SUFFIX)


def _structural_saturation_payload(
    *,
    line_count: int,
    stats: Mapping[str, Any],
    generation_manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    return _GENERATION_MANIFEST.bind_artifact_to_generation_manifest(
        {
            "schema_version": 1,
            "kind": "structural_saturation",
            "structural_key_version": STRUCTURAL_KEY_VERSION,
            "line_count": int(line_count),
            "attempts": int(stats.get("attempts", 0)),
            "reason": stats.get("saturation_reason"),
            "unique_structures": int(stats.get("unique_structures", 0)),
            "structural_n_eff": float(stats.get("structural_n_eff", 0.0)),
            "proposal_samples": int(stats.get("proposal_samples", 0)),
            "proposal_structures": int(stats.get("proposal_structures", 0)),
            "proposal_structural_n_eff": float(
                stats.get("proposal_structural_n_eff", 0.0)
            ),
        },
        generation_manifest,
    )


def write_structural_saturation_marker(
    path: Path,
    *,
    line_count: int,
    stats: Mapping[str, Any],
    generation_manifest: Mapping[str, Any],
    _run_lease: Any = None,
) -> None:
    """Persist an explicit, machine-readable controlled-saturation result."""
    payload = _structural_saturation_payload(
        line_count=line_count,
        stats=stats,
        generation_manifest=generation_manifest,
    )
    _write_durable_bytes_atomic(
        structural_saturation_marker(path),
        _canonical_json_line(payload),
        run_lease=_run_lease,
    )


def remove_structural_saturation_marker(
    path: Path, *, _run_lease: Any = None
) -> None:
    if _run_lease is not None:
        _GENERATION_MANIFEST.leased_unlink(
            path.parent,
            _run_lease,
            structural_saturation_marker(path).name,
            missing_ok=True,
        )
        return
    try:
        structural_saturation_marker(path).unlink()
    except FileNotFoundError:
        pass


def has_structural_saturation_marker(
    path: Path,
    line_count: int,
    generation_manifest: Optional[Mapping[str, Any]] = None,
    _run_lease: Any = None,
) -> bool:
    return read_structural_saturation_marker(
        path, line_count, generation_manifest, _run_lease=_run_lease
    ) is not None


def read_structural_saturation_marker(
    path: Path,
    line_count: int,
    generation_manifest: Optional[Mapping[str, Any]] = None,
    _run_lease: Any = None,
) -> Optional[Dict[str, Any]]:
    manifest = (
        _GENERATION_MANIFEST.read_generation_manifest(
            path.parent, lease=_run_lease
        )
        if generation_manifest is None
        else _GENERATION_MANIFEST.validate_generation_manifest(
            dict(generation_manifest)
        )
    )
    try:
        encoded = (
            _GENERATION_MANIFEST.leased_read_bytes(
                path.parent,
                _run_lease,
                structural_saturation_marker(path).name,
                maximum_bytes=_GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES,
                description="structural-saturation marker",
            )
            if _run_lease is not None
            else structural_saturation_marker(path).read_bytes()
        )
        if len(encoded) > _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES:
            return None
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_GENERATION_MANIFEST._reject_duplicate_keys,
            parse_constant=_GENERATION_MANIFEST._reject_nonfinite_json,
        )
    except (OSError, ValueError, TypeError):
        return None
    expected_keys = {
        "schema_version",
        "kind",
        "structural_key_version",
        "line_count",
        "attempts",
        "reason",
        "unique_structures",
        "structural_n_eff",
        "proposal_samples",
        "proposal_structures",
        "proposal_structural_n_eff",
        _GENERATION_MANIFEST.ARTIFACT_MANIFEST_SHA_FIELD,
    }
    integer_fields = (
        "line_count",
        "attempts",
        "unique_structures",
        "proposal_samples",
        "proposal_structures",
    )
    integers_valid = all(
        isinstance(payload.get(field), int)
        and not isinstance(payload.get(field), bool)
        and payload[field] >= 0
        for field in integer_fields
    ) if isinstance(payload, dict) else False
    numeric_fields = ("structural_n_eff", "proposal_structural_n_eff")
    numerics_valid = all(
        isinstance(payload.get(field), (int, float))
        and not isinstance(payload.get(field), bool)
        and float(payload[field]) >= 0.0
        and float(payload[field]) < float("inf")
        for field in numeric_fields
    ) if isinstance(payload, dict) else False
    reason = payload.get("reason") if isinstance(payload, dict) else None
    attempts = payload.get("attempts") if isinstance(payload, dict) else None
    attempt_limit = int(manifest["effective_attempt_stride"])
    valid = (
        isinstance(payload, dict)
        and set(payload) == expected_keys
        and payload.get("schema_version") == 1
        and payload.get("kind") == "structural_saturation"
        and payload.get("structural_key_version") == STRUCTURAL_KEY_VERSION
        and payload.get("line_count") == int(line_count)
        and 0 <= int(line_count) < int(manifest["per_file"])
        and integers_valid
        and numerics_valid
        and reason in {
            "max_candidate_attempts",
            "zero_novelty_window_exhausted",
        }
        and attempts <= attempt_limit
        and (reason != "max_candidate_attempts" or attempts == attempt_limit)
        and payload["proposal_structures"] <= payload["proposal_samples"]
        and (
            (
                payload["unique_structures"] == 0
                and float(payload["structural_n_eff"]) == 0.0
            )
            or (
                payload["unique_structures"] > 0
                and 1.0 <= float(payload["structural_n_eff"])
                <= payload["unique_structures"]
            )
        )
        and (
            (
                payload["proposal_structures"] == 0
                and float(payload["proposal_structural_n_eff"]) == 0.0
            )
            or (
                payload["proposal_structures"] > 0
                and 1.0 <= float(payload["proposal_structural_n_eff"])
                <= payload["proposal_structures"]
            )
        )
        and _GENERATION_MANIFEST.artifact_matches_generation_manifest(
            payload, manifest
        )
    )
    return payload if valid else None


def latest_structural_saturation(
    output_dir: Path,
    generation_manifest: Optional[Mapping[str, Any]] = None,
    _run_lease: Any = None,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Return a valid terminal marker for the trailing shard, if present."""
    indexed = list(iter_candidate_files(output_dir, _run_lease=_run_lease))
    if not indexed:
        return None
    _, path = indexed[-1]
    try:
        line_count = _bounded_candidate_line_count(
            path, int((generation_manifest or {}).get("per_file", 100_000)),
            _run_lease=_run_lease,
        )
    except (OSError, _GENERATION_MANIFEST.GenerationManifestError):
        return None
    payload = read_structural_saturation_marker(
        path, line_count, generation_manifest, _run_lease=_run_lease
    )
    return (path, payload) if payload is not None else None


def has_target_stop_marker(
    path: Path,
    line_count: int,
    generation_manifest: Optional[Mapping[str, Any]] = None,
    _run_lease: Any = None,
) -> bool:
    manifest = (
        _GENERATION_MANIFEST.read_generation_manifest(
            path.parent, lease=_run_lease
        )
        if generation_manifest is None
        else _GENERATION_MANIFEST.validate_generation_manifest(
            dict(generation_manifest)
        )
    )
    try:
        encoded = (
            _GENERATION_MANIFEST.leased_read_bytes(
                path.parent,
                _run_lease,
                target_stop_marker(path).name,
                maximum_bytes=_GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES,
                description="target-stop marker",
            )
            if _run_lease is not None
            else target_stop_marker(path).read_bytes()
        )
        if len(encoded) > _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES:
            return False
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_GENERATION_MANIFEST._reject_duplicate_keys,
            parse_constant=_GENERATION_MANIFEST._reject_nonfinite_json,
        )
    except (OSError, ValueError, TypeError):
        return False
    target = manifest["target_unique_skeletons"]
    return (
        isinstance(payload, dict)
        and set(payload) == {
            "schema_version",
            "kind",
            "line_count",
            "target_unique_skeletons",
            _GENERATION_MANIFEST.ARTIFACT_MANIFEST_SHA_FIELD,
        }
        and payload.get("schema_version") == 1
        and payload.get("kind") == "target_unique_skeletons_stop"
        and payload.get("line_count") == int(line_count)
        and isinstance(payload.get("line_count"), int)
        and not isinstance(payload.get("line_count"), bool)
        and 0 <= payload["line_count"] < int(manifest["per_file"])
        and isinstance(payload.get("target_unique_skeletons"), int)
        and not isinstance(payload.get("target_unique_skeletons"), bool)
        and target > 0
        and payload["target_unique_skeletons"] == target
        and _GENERATION_MANIFEST.artifact_matches_generation_manifest(
            payload, manifest
        )
    )

LENSES: Sequence[str] = (
    "definition",
    "evidence",
    "boundary case",
    "failure mode",
    "stakeholder impact",
    "implementation constraint",
    "semantic distinction",
    "verification criterion",
)

CONTEXTS: Sequence[str] = (
    "a design review",
    "a postmortem",
    "a requirements discussion",
    "a teaching example",
    "a verifier checklist",
    "a research note",
    "a troubleshooting report",
    "an architecture decision record",
)

COMPLEXITY_CLAUSES: Sequence[Tuple[str, str]] = (
    (
        "Add a second-order check by asking whether a stakeholder could "
        "satisfy the wording while violating the intended verification "
        "criterion.",
        "Also test whether the same surface wording still preserves the "
        "verification criterion; if it does not, weaken the conclusion "
        "rather than accepting it.",
    ),
    (
        "Add an adversarial counterexample pass: identify a plausible case "
        "where the stated condition looks present but one hidden dependency "
        "fails.",
        "The adversarial pass should name the hidden dependency and explain "
        "whether it defeats the conclusion or only narrows it.",
    ),
    (
        "Add a quantifier audit: distinguish the universal claim, the "
        "existential exception, and the single case being judged.",
        "The quantifier audit prevents the answer from treating one example "
        "as proof of every example in the topic family.",
    ),
    (
        "Add a rubric check with two independent criteria, then accept the "
        "answer only if both criteria support the same conclusion.",
        "The rubric check should separate semantic adequacy from practical "
        "applicability before giving the final answer.",
    ),
)

def split_topic(topic: str) -> Tuple[str, str]:
    """Return ``(category, subtopic)`` for a topic-tree entry."""
    if ":" not in topic:
        return "General Reasoning", topic.strip()
    category, subtopic = topic.split(":", 1)
    return category.strip(), subtopic.strip()


def stable_choice(items: Sequence[str], seed: int) -> str:
    """Pick a deterministic item without relying on process-randomized hash()."""
    return items[seed % len(items)]


def candidate_fingerprint(sample: Dict[str, Any]) -> str:
    """Fingerprint the training-relevant English fields."""
    payload = {
        "instruction": sample.get("instruction", ""),
        "thought": sample.get("thought", ""),
        "response": sample.get("response", ""),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def skeleton_id(skeleton: str) -> str:
    """Short stable identifier for a structural skeleton."""
    return hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:SKELETON_HASH_LEN]


def complexity_steps(depth: int) -> List[Tuple[str, str]]:
    """Return the structural clauses enabled by a complexity tier."""
    if depth <= 0:
        return []
    steps: List[Tuple[str, str]] = []
    for level in range(depth):
        if level < len(COMPLEXITY_CLAUSES):
            steps.append(COMPLEXITY_CLAUSES[level])
        else:
            extra = level + 1
            steps.append((
                f"Add recursive audit pass {extra}: restate the answer's "
                "strongest assumption and test whether the prior checks still "
                "hold when that assumption is weakened.",
                f"Recursive audit pass {extra} should report whether weakening "
                "the strongest assumption preserves, narrows, or defeats the "
                "answer.",
            ))
    return steps


def _canonical_json(value: Any) -> str:
    """Return the stable serialization used by structural fingerprints."""
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


CompiledBooleanNode = Tuple[Any, ...]
CanonicalBooleanNode = Tuple[Any, ...]


def _compile_bool_node(node: ast.AST) -> CompiledBooleanNode:
    """Compile a validated Boolean AST once, before alpha-renaming variants.

    The previous canonicalizer re-walked the Python AST and JSON-serialized
    every child for every variable permutation. Six variables therefore meant
    720 complete AST walks. This immutable form flattens associative operators
    once; later variants only substitute labels and sort compact child keys.
    """
    if isinstance(node, ast.Expression):
        return _compile_bool_node(node.body)
    if isinstance(node, ast.Name):
        return ("var", node.id)
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return ("const", node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ("not", _compile_bool_node(node.operand))
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        op = "and" if isinstance(node.op, ast.And) else "or"
        values: List[CompiledBooleanNode] = []
        for value in node.values:
            compiled = _compile_bool_node(value)
            # and/or are associative as well as commutative. Flatten only the
            # same operator; this is structural normalization, not a general
            # logical-equivalence solver.
            if compiled[0] == op:
                values.extend(compiled[1])
            else:
                values.append(compiled)
        return (op, tuple(values))
    raise ValueError(
        "unsupported expression in structural fingerprint: "
        f"{ast.dump(node)}"
    )


def _canonicalize_compiled_bool_node(
    node: CompiledBooleanNode,
    variables: Mapping[str, str],
    encoded_labels: Mapping[str, str],
) -> Tuple[str, CanonicalBooleanNode]:
    """Return the exact legacy JSON order key plus immutable canonical node.

    Comparing natural tuples is subtly wrong: compact JSON orders a longer
    list before its exact prefix because `,` sorts before `]`. Building the
    exact compact JSON key preserves every existing structural fingerprint
    while avoiding `json.dumps` over a fresh nested list at every AST node.
    """
    kind = node[0]
    if kind == "var":
        name = node[1]
        label = variables[name]
        return (
            f'["var",{encoded_labels[name]}]',
            ("var", label),
        )
    if kind == "const":
        return (
            '["const",true]' if node[1] else '["const",false]',
            node,
        )
    if kind == "not":
        child_key, child = _canonicalize_compiled_bool_node(
            node[1], variables, encoded_labels
        )
        return f'["not",{child_key}]', ("not", child)
    if kind in ("and", "or"):
        children = [
            _canonicalize_compiled_bool_node(
                child, variables, encoded_labels
            )
            for child in node[1]
        ]
        children.sort(key=lambda item: item[0])
        key = f'["{kind}",[' + ",".join(
            item[0] for item in children
        ) + "]]"
        return key, (kind, tuple(item[1] for item in children))
    raise ValueError(
        f"unsupported compiled Boolean node: {kind!r}"
    )


def _materialize_canonical_bool_node(node: CanonicalBooleanNode) -> Any:
    """Convert the winning immutable variant to the historical list shape."""
    kind = node[0]
    if kind in ("var", "const"):
        return [kind, node[1]]
    if kind == "not":
        return ["not", _materialize_canonical_bool_node(node[1])]
    if kind in ("and", "or"):
        return [
            kind,
            [
                _materialize_canonical_bool_node(child)
                for child in node[1]
            ],
        ]
    raise ValueError(
        f"unsupported canonical Boolean node: {kind!r}"
    )


ParsedBooleanExpression = Tuple[ast.Expression, CompiledBooleanNode]


def _parse_bool_expr(expr: Any) -> ParsedBooleanExpression:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"logic expression must be non-empty text: {expr!r}")
    oracle = _load_logic_oracle()
    max_chars = oracle.MAX_BOOLEAN_EXPRESSION_CHARS
    max_nodes = oracle.MAX_BOOLEAN_AST_NODES
    max_depth = oracle.MAX_BOOLEAN_AST_DEPTH
    if len(expr) > max_chars:
        raise ValueError(
            f"logic expression exceeds {max_chars} characters"
        )
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("logic expression is not valid Boolean syntax") from exc
    node_count = 0
    stack = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(
                f"logic expression AST depth exceeds {max_depth}"
            )
        node_count += 1
        if node_count > max_nodes:
            raise ValueError(
                f"logic expression AST nodes exceed {max_nodes}"
            )
        stack.extend(
            (child, depth + 1) for child in ast.iter_child_nodes(node)
        )
    # Compile while validating so alpha-renaming can reuse the immutable form;
    # returning only the AST forced an immediate second traversal downstream.
    return tree, _compile_bool_node(tree)


def _compiled_bool_variants(
        expressions: Sequence[Any],
        *,
        fixed_variables: Optional[Mapping[str, str]] = None,
        additional_variables: Iterable[str] = (),
        parsed_expressions: Optional[
            Sequence[ParsedBooleanExpression]
        ] = None,
) -> Iterable[
    Tuple[
        List[Tuple[str, CanonicalBooleanNode]],
        Dict[str, str],
    ]
]:
    """Yield compiled alpha-normalized forms and exact legacy order keys.

    Enumerating the tiny propositional variable sets makes the result invariant
    to both source labels and entailment-premise order. The generator's formal
    records use at most a handful of variables; the explicit limit prevents a
    malformed sidecar from turning fingerprinting into factorial work.
    """
    parsed = (
        [_parse_bool_expr(expr) for expr in expressions]
        if parsed_expressions is None
        else list(parsed_expressions)
    )
    if len(parsed) != len(expressions):
        raise ValueError(
            "parsed Boolean expressions must match the expression count"
        )
    trees = [item[0] for item in parsed]
    compiled = [item[1] for item in parsed]
    names = {
        node.id
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
    }
    names.update(additional_variables)
    fixed = dict(fixed_variables or {})
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError("logic variable names must be non-empty text")
    if not set(fixed).issubset(names):
        names.update(fixed)
    free_names = sorted(names.difference(fixed))
    max_variables = _load_logic_oracle().MAX_BOOLEAN_VARIABLES
    if len(names) > max_variables:
        raise ValueError(
            f"structural fingerprint supports at most "
            f"{max_variables} variables, got {len(names)}"
        )
    labels = [f"v{index}" for index in range(len(free_names))]
    for assigned in permutations(labels, len(free_names)):
        variable_map = dict(fixed)
        variable_map.update(zip(free_names, assigned))
        encoded_labels = {
            name: _canonical_json(label)
            for name, label in variable_map.items()
        }
        yield (
            [
                _canonicalize_compiled_bool_node(
                    node, variable_map, encoded_labels
                )
                for node in compiled
            ],
            variable_map,
        )


def canonical_check_structure(check: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the oracle structure with names alpha-normalized.

    Only fields that affect the deterministic oracle verdict participate.
    Integrity metadata such as ``sample_sha256`` is deliberately excluded:
    changing prose or a scenario frame must not manufacture a new structure.
    """
    if not isinstance(check, Mapping):
        raise ValueError("_check must be an object for structural fingerprinting")
    kind = check.get("kind")
    if kind in {
        "boolean_eval",
        "tautology",
        "entailment",
        "syllogism",
        "nested_quantifier",
        "modal_axiom",
    }:
        _load_logic_oracle().validate_record_shape(check)
    payload: Dict[str, Any] = {"kind": kind}

    if kind == "boolean_eval":
        env = check.get("env")
        if not isinstance(env, Mapping):
            raise ValueError("boolean_eval _check env must be an object")
        if not all(isinstance(name, str) and name for name in env):
            raise ValueError("boolean_eval env keys must be variable names")
        best = None
        for expressions, variable_map in _compiled_bool_variants(
                [check.get("expr")], additional_variables=env):
            expr_key, expr_node = expressions[0]
            assigned_variables = sorted(
                variable_map[name] for name in env
            )
            candidate_key = (
                '{"assigned_variables":'
                + _canonical_json(assigned_variables)
                + ',"expr":'
                + expr_key
                + "}"
            )
            if best is None or candidate_key < best[0]:
                best = (
                    candidate_key,
                    expr_node,
                    assigned_variables,
                )
        if best is None:  # pragma: no cover - zero variables has one permutation
            raise ValueError("boolean_eval has no structural variants")
        payload.update({
            "expr": _materialize_canonical_bool_node(best[1]),
            "assigned_variables": best[2],
        })
        # Assignment truth values are instance constants, not reasoning
        # structure. The generic claim field below remains part of the
        # supervision/output class.
    elif kind == "tautology":
        best = min(
            (
                expressions[0]
                for expressions, _ in _compiled_bool_variants(
                    [check.get("expr")]
                )
            ),
            key=lambda item: item[0],
        )
        payload["expr"] = _materialize_canonical_bool_node(best[1])
    elif kind == "entailment":
        premises = check.get("premises")
        if not isinstance(premises, list):
            raise ValueError("entailment _check premises must be a list")
        best = None
        for expressions, _ in _compiled_bool_variants(
                [*premises, check.get("conclusion")]):
            premise_nodes = sorted(
                expressions[:-1], key=lambda item: item[0]
            )
            conclusion_key, conclusion_node = expressions[-1]
            candidate_key = (
                '{"conclusion":'
                + conclusion_key
                + ',"premises":['
                + ",".join(item[0] for item in premise_nodes)
                + "]}"
            )
            if best is None or candidate_key < best[0]:
                best = (
                    candidate_key,
                    tuple(item[1] for item in premise_nodes),
                    conclusion_node,
                )
        if best is None:  # pragma: no cover - zero variables has one permutation
            raise ValueError("entailment has no structural variants")
        payload.update({
            "premises": [
                _materialize_canonical_bool_node(node)
                for node in best[1]
            ],
            "conclusion": _materialize_canonical_bool_node(best[2]),
        })
    elif kind == "syllogism":
        payload["mood"] = check["mood"]
        payload["figure"] = check["figure"]
    elif kind == "nested_quantifier":
        payload["outer_q"] = check.get("outer_q")
        payload["inner_q"] = check.get("inner_q")
        outer_var = check.get("outer_var")
        inner_var = check.get("inner_var")
        if (not isinstance(outer_var, str) or not outer_var
                or not isinstance(inner_var, str) or not inner_var
                or outer_var == inner_var):
            raise ValueError(
                "nested_quantifier requires distinct non-empty bound variables"
            )
        other_vars = check.get("other_vars", [])
        if (len(set(other_vars)) != len(other_vars)
                or outer_var in other_vars or inner_var in other_vars):
            raise ValueError(
                "nested_quantifier bound and other_vars names must not alias"
            )
        parsed_body = _parse_bool_expr(check.get("body"))
        body_tree = parsed_body[0]
        body_names = {
            node.id for node in ast.walk(body_tree) if isinstance(node, ast.Name)
        }
        declared_names = {outer_var, inner_var, *other_vars}
        if not body_names.issubset(declared_names):
            undeclared = sorted(body_names.difference(declared_names))
            raise ValueError(
                "nested_quantifier body contains undeclared variables: "
                f"{undeclared}"
            )
        best = None
        for expressions, variable_map in _compiled_bool_variants(
                [check.get("body")],
                fixed_variables={outer_var: "b0", inner_var: "b1"},
                additional_variables=other_vars,
                parsed_expressions=[parsed_body]):
            body_key, body_node = expressions[0]
            normalized_other_vars = sorted(
                variable_map[name] for name in other_vars
            )
            candidate_key = (
                '{"body":'
                + body_key
                + ',"other_vars":'
                + _canonical_json(normalized_other_vars)
                + "}"
            )
            if best is None or candidate_key < best[0]:
                best = (
                    candidate_key,
                    body_node,
                    normalized_other_vars,
                )
        if best is None:  # pragma: no cover - bound vars give one permutation
            raise ValueError("nested_quantifier has no structural variants")
        payload.update({
            "body": _materialize_canonical_bool_node(best[1]),
            "other_vars": best[2],
        })
    elif kind == "modal_axiom":
        formal_fields = set(check).difference({
            "response_sha256", "sample_sha256", "sample_contract",
        })
        expected_fields = {"kind", "axiom", "system", "claim"}
        if formal_fields != expected_fields:
            raise ValueError(
                "modal_axiom _check fields are malformed; "
                f"missing={sorted(expected_fields - formal_fields)}, "
                f"extra={sorted(formal_fields - expected_fields)}"
            )
        _load_logic_oracle().modal_axiom_valid(
            check.get("axiom"), check.get("system"))
        payload["axiom"] = check.get("axiom")
        payload["system"] = check.get("system")
    elif kind == "probability":
        # Validate through the exact same bounded schema used for admission,
        # then retain only reasoning structure. Counts, rational components,
        # outcomes, and the proposed numeric result are instance constants;
        # operation, field types, and list arity determine the learned task.
        _load_logic_oracle().probability_record_values(check)
        operation = check.get("operation")
        payload["operation"] = operation
        payload["result_type"] = "rational"
        if operation == "conditional_counts":
            payload["input_shape"] = {
                "joint_count": "integer",
                "condition_count": "integer",
            }
        elif operation == "bayes_posterior":
            payload["input_shape"] = {
                "prior": "rational",
                "likelihood_given_hypothesis": "rational",
                "likelihood_given_not_hypothesis": "rational",
            }
        elif operation == "total_probability":
            arity = len(check["partition_probabilities"])
            payload["input_shape"] = {
                "partition_probabilities": ["rational", arity],
                "event_given_partition": ["rational", arity],
            }
        elif operation == "finite_expected_value":
            arity = len(check["outcomes"])
            payload["input_shape"] = {
                "outcomes": ["integer", arity],
                "probabilities": ["rational", arity],
            }
        else:  # pragma: no cover - validator above owns this invariant
            raise ValueError(
                f"unknown probability operation for structure: {operation!r}"
            )
    elif kind == "finite_monadic_entailment":
        payload = _load_logic_oracle().canonical_finite_monadic_structure(
            check
        )
    elif kind == "finite_set_relation_identity":
        payload = _load_logic_oracle().canonical_finite_set_relation_structure(
            check
        )
    elif kind == "finite_relational_entailment":
        payload = _load_logic_oracle().canonical_finite_relational_structure(
            check
        )
    else:
        raise ValueError(f"unknown _check kind for structural fingerprint: {kind!r}")

    claim = check.get("claim")
    if not isinstance(claim, bool):
        raise ValueError("_check claim must be a bool for structural fingerprinting")
    payload["claim"] = claim
    return payload


def _generation_structure(sample: Mapping[str, Any]) -> Dict[str, Any]:
    """Return stable template/family metadata for a row without ``_check``."""
    generation = sample.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError(
            "candidate without _check needs generation metadata for its "
            "structural fingerprint"
        )
    source = sample.get("source")
    tier = int(generation.get("complexity", 0) or 0)
    if generation.get("mode") is not None or generation.get("lens") is not None:
        mode = generation.get("mode")
        lens = generation.get("lens")
        if not isinstance(mode, str) or not isinstance(lens, str):
            raise ValueError("template metadata requires text mode and lens")
        return {
            "kind": "template_generation",
            "source": source,
            "mode": mode,
            "lens": lens,
            "tier": tier,
        }

    family_name = generation.get("family_name")
    structure_variant = generation.get("structure_variant")
    if (not isinstance(family_name, str) or not family_name
            or not isinstance(structure_variant, str) or not structure_variant):
        raise ValueError(
            "non-oracle family candidate needs stable family_name and "
            "structure_variant metadata"
        )
    return {
        "kind": "family_generation",
        "source": source,
        "family_name": family_name,
        "structure_variant": structure_variant,
        "tier": tier,
    }


def sample_skeleton(sample: Dict[str, Any]) -> str:
    """Return a deterministic structural key, never a prose-surface hash."""
    if "_check" in sample:
        check = sample["_check"]
        if not isinstance(check, Mapping):
            raise ValueError("present _check must be an object")
        structure = canonical_check_structure(check)
    else:
        structure = _generation_structure(sample)
    return _canonical_json({
        "schema": STRUCTURAL_KEY_VERSION,
        "structure": structure,
    })


SEMANTIC_KEY_VERSION = "english-semantic-v1"
_SEMANTIC_DEDUP = False


def set_dedup_mode(mode: str) -> None:
    """Select the novelty-gate granularity. 'structural' (default) keeps the historical form-only key
    (one accept per abstract reasoning FORM -- best for measuring form COVERAGE). 'semantic' widens the
    key to the instance level so the same form over a different domain/lens/scenario is a distinct
    training sample -- unlocking the near-endless English space -- while global_index/case_id stay
    excluded so trivial rewordings of one instantiation still collapse (never a prose-surface hash)."""
    global _SEMANTIC_DEDUP
    if mode not in ("structural", "semantic"):
        raise ValueError(f"unknown dedup mode: {mode!r}")
    _SEMANTIC_DEDUP = (mode == "semantic")


def novelty_key(
    sample: Dict[str, Any],
    *,
    dedup_mode: Optional[str] = None,
    structural_key: Optional[str] = None,
) -> str:
    """Key the generation novelty gate dedups on. Structural (== sample_skeleton) by default so every
    existing caller/contract is byte-identical; semantic instantiation key when semantic mode is set."""
    semantic = _SEMANTIC_DEDUP
    if dedup_mode is not None:
        if dedup_mode not in ("structural", "semantic"):
            raise ValueError(f"unknown dedup mode: {dedup_mode!r}")
        semantic = dedup_mode == "semantic"
    form = (
        structural_key
        if structural_key is not None
        else sample_skeleton(sample)
    )
    if not semantic:
        return form
    generation = sample.get("generation")
    generation = generation if isinstance(generation, Mapping) else {}
    return _canonical_json({
        "schema": SEMANTIC_KEY_VERSION,
        "form": form,
        "topic": sample.get("topic"),
        "mode": generation.get("mode"),
        "lens": generation.get("lens"),
        "context": generation.get("context"),
        "context_frame": generation.get("context_frame"),
        "complexity": generation.get("complexity", 0),
    })


def build_candidate(index: int, topics: Optional[Sequence[str]] = None,
                    complexity: int = 0) -> Dict[str, Any]:
    """Build one raw English candidate.

    ``index`` is globally monotonic across files. Topic, reasoning mode, context,
    and lens all derive from it, making resume behavior deterministic and avoiding
    duplicate rows when ``--per-file`` is unchanged.
    """
    available_topics = list(topics or get_all_topics())
    if not available_topics:
        raise ValueError("No English topics are available")

    topic = available_topics[index % len(available_topics)]
    category, subtopic = split_topic(topic)
    mode_name, mode_instruction = REASONING_MODES[
        (index // len(available_topics)) % len(REASONING_MODES)
    ]
    lens = stable_choice(LENSES, index // max(1, len(available_topics) // 2))
    context = stable_choice(CONTEXTS, index + complexity)
    depth = max(0, complexity)
    case_id = f"E{index:08d}"

    instruction = (
        f"In {context}, analyze {subtopic} within {category}. Focus on the "
        f"{lens}, make the conclusion explicit, and include one limitation "
        f"that would change the answer. Case id: {case_id}."
    )

    thought = (
        f"1. In first-order logic, define P as the relevant facts for "
        f"{subtopic} and Q as the answer required by the {lens}.\n"
        f"2. The task asks for a bounded conclusion in {category}, so the "
        f"derivation must not treat every instance as identical.\n"
        f"3. {mode_instruction} For this case, P is accepted only when the "
        f"stated facts, context, and limitation are all present.\n"
        f"4. By modus ponens, if P implies Q and P is established for "
        f"{case_id}, then Q follows for this case; by the contrapositive, "
        f"if the limitation removes P then Q is not licensed.\n"
        f"5. Therefore the response should answer the topic directly, name "
        f"the governing condition, and mark the boundary where the conclusion "
        f"would no longer follow."
    )
    for step_number, (thought_clause, _) in enumerate(
            complexity_steps(depth), start=6):
        thought += f"\n{step_number}. Complexity tier {step_number - 5}: "
        thought += thought_clause

    response = (
        f"For {case_id}, the answer is that {subtopic} should be evaluated as "
        f"a conditional claim rather than a slogan. In {category}, the relevant "
        f"{lens} supports the conclusion only when the stated facts are present "
        f"and when the context is {context}. The practical result is a narrow "
        f"answer: accept the conclusion for the described case, but do not "
        f"generalize it to cases where the key condition is absent. A limitation "
        f"that would change the answer is missing evidence about the context or "
        f"about whether the named condition actually holds."
    )
    for tier, (_, response_clause) in enumerate(complexity_steps(depth), start=1):
        response += f" Complexity tier {tier}: {response_clause}"

    candidate: Dict[str, Any] = {
        "topic": topic,
        "instruction": instruction,
        "thought": thought,
        "response": response,
        "candidate": True,
        "verified": False,
        "source": "deterministic_english_candidate_generator",
        "generation": {
            "format": FORMAT_VERSION,
            "global_index": index,
            "mode": mode_name,
            "lens": lens,
            "context": context,
            "complexity": depth,
        },
    }
    candidate["generation"]["skeleton_id"] = skeleton_id(
        sample_skeleton(candidate))
    candidate["fingerprint"] = candidate_fingerprint(candidate)
    return candidate


def _family_accepts_complexity(family) -> bool:
    try:
        import inspect
        return "complexity" in inspect.signature(family).parameters
    except (TypeError, ValueError):
        return False


def _canonical_family_complexity(complexity: int) -> int:
    """Return the only replayable tier for a registered four-tier family."""
    if isinstance(complexity, bool) or not isinstance(complexity, int):
        raise ValueError("family complexity must be an integer")
    return max(0, min(complexity, 3))


def build_family_candidate(index: int, complexity: int = 0,
                           family_index: Optional[int] = None,
                           family_balance: str = "registry") -> Dict[str, Any]:
    """Build one candidate from the english_families registry (the --source families path).

    Merged from the retired family-based generator: each family is a DETERMINISTIC provable-truth
    triplet {instruction, thought, response, topic} (+ an oracle-checkable ``_check``). Normalized to the
    same candidate shape (generation metadata + fingerprint + skeleton_id) as the template path so the
    shared validation / dedup / skeleton machinery works unchanged.
    """
    families = _load_families()
    if not families:
        raise ValueError("english_families.ENGLISH_FAMILIES is empty")
    fam_idx = index % len(families) if family_index is None else family_index
    if fam_idx < 0 or fam_idx >= len(families):
        raise ValueError(f"family_index {fam_idx} out of range")
    family = families[fam_idx]
    # Registered families implement exactly four canonical tiers.  Binding a
    # raw value above three would authenticate an alias because family renderers
    # clamp those values internally.  Store and replay only the canonical tier.
    depth = _canonical_family_complexity(complexity)
    oracle = _load_logic_oracle()
    oracle_bound_family = (
        getattr(family, "__cmodels_oracle_bound__", True) is not False
    )
    bound_family_sample = (
        oracle.build_bound_family_sample(family.__name__, index, depth)
        if oracle_bound_family
        else None
    )
    if bound_family_sample is None:
        # Semantic-only families have no formal record to bind.  Retain their
        # historical generator/renderer path and keep them out of verified-v2
        # admission.
        raw = (
            family(index, depth)
            if _family_accepts_complexity(family)
            else family(index)
        )
    else:
        raw = bound_family_sample
    if oracle_bound_family and bound_family_sample is None:
        raise ValueError(
            f"oracle family {family.__name__} returned no machine-checkable "
            "_check"
        )
    candidate: Dict[str, Any] = {
        "topic": raw.get("topic", ""),
        "instruction": raw.get("instruction", ""),
        "thought": raw.get("thought", ""),
        "response": raw.get("response", ""),
        "candidate": True,
        "verified": False,
        "source": "english_family_candidate_generator",
        "generation": {
            "format": FORMAT_VERSION,
            "global_index": index,
            "family_index": fam_idx,
            "family_name": family.__name__,
            "family_balance": family_balance,
            "complexity": depth,
        },
    }
    if "_check" in raw:
        candidate["_check"] = raw["_check"]
    else:
        structure_variant = raw.get("_structure_variant")
        if not isinstance(structure_variant, str) or not structure_variant:
            raise ValueError(
                f"non-oracle family {family.__name__} must provide a stable "
                "_structure_variant"
            )
        candidate["generation"]["structure_variant"] = structure_variant
    if "_check" in candidate:
        if bound_family_sample is None:
            # Defensive compatibility for a nondeterministic family that
            # omitted its check during the trusted probe but emitted one on a
            # second call.  The full standalone binding replay remains the
            # authority for this anomalous path.
            rendered = _FAMILY_CONTRACT.render_oracle_family_triplet(
                raw,
                family_name=family.__name__,
                global_index=index,
                complexity=depth,
            )
            for field in ("instruction", "thought", "response"):
                candidate[field] = rendered[field]
            candidate["generation"]["context_frame"] = rendered[
                "context_frame"
            ]
        else:
            candidate["generation"]["context_frame"] = raw[
                "context_frame"
            ]
    else:
        # Non-oracle families retain their historical response suffix and are
        # never admitted through the deterministic sample contract.
        add_context_variant(candidate, index)
    if (
        bound_family_sample is None
        and isinstance(candidate.get("_check"), dict)
    ):
        candidate["_check"] = _load_logic_oracle().bind_family_sample(
            candidate["_check"],
            candidate["instruction"],
            candidate["thought"],
            candidate["response"],
            family_name=family.__name__,
            global_index=index,
            complexity=depth,
        )
    candidate["generation"]["skeleton_id"] = skeleton_id(sample_skeleton(candidate))
    candidate["fingerprint"] = candidate_fingerprint(candidate)
    return candidate


def build_balanced_family_candidate(index: int, complexity: int = 0) -> Dict[str, Any]:
    """Build a family candidate while round-robining broad topic buckets first."""
    topic_order, groups = _family_topic_groups()
    if not topic_order:
        return build_family_candidate(index, complexity=complexity)
    topic = topic_order[index % len(topic_order)]
    family_indices = groups[topic]
    cycle = index // len(topic_order)
    fam_idx = family_indices[cycle % len(family_indices)]
    candidate = build_family_candidate(
        index,
        complexity=complexity,
        family_index=fam_idx,
        family_balance="topic",
    )
    generation = candidate.get("generation", {})
    if isinstance(generation, dict):
        generation["family_topic_bucket"] = topic
    return candidate


def add_context_variant(
    candidate: Dict[str, Any],
    index: int,
    *,
    include_response_suffix: bool = True,
) -> None:
    """Attach deterministic lexical variety without changing the logic oracle."""
    frame = _FAMILY_CONTRACT.scenario_frame(index)
    candidate["instruction"] = (
        f"Scenario frame: {frame}. " + candidate["instruction"]
    )
    if include_response_suffix:
        candidate["response"] = (
            candidate["response"]
            + f" This conclusion is stated for the {frame} scenario frame."
        )
    generation = candidate.get("generation", {})
    if isinstance(generation, dict):
        generation["context_frame"] = frame


def _build(index: int, topics: Optional[Sequence[str]], complexity: int,
           source: str = "template", family_balance: str = "topic") -> Dict[str, Any]:
    """Dispatch to the template or family builder for the global ``index``."""
    if source == "families":
        if family_balance == "topic":
            return build_balanced_family_candidate(index, complexity=complexity)
        return build_family_candidate(index, complexity=complexity)
    return build_candidate(index, topics=topics, complexity=complexity)


def validate_candidate(sample: Dict[str, Any],
                       require_citation: bool = True) -> Tuple[bool, List[str]]:
    """Run cheap, local validation before a candidate is persisted."""
    errors: List[str] = []
    for key in ("topic", "instruction", "thought", "response"):
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            errors.append(f"missing or empty {key}")
    # The 20-word floor is a TEMPLATE heuristic to reject degenerate template output. Family-sourced
    # candidates carry a machine-checkable `_check` (logic_oracle-proven) as their quality proof and are
    # legitimately terse (a truth-table answer), so the word floor does not apply to them.
    if "_check" not in sample and len(str(sample.get("response", "")).split()) < 20:
        errors.append("response is too short to be useful")
    gate = verify_thought(sample.get("thought", ""),
                          require_citation=require_citation)
    if not gate["passed"]:
        errors.extend(gate["errors"])
    # Provable-truth gate (merged from the family generator): when a candidate carries a machine-checkable
    # `_check`, re-derive the stated conclusion with logic_oracle and require agreement — the English analog
    # of the compiler oracle. Only family-sourced candidates carry `_check`; template rows skip this.
    check_present = "_check" in sample
    check = sample.get("_check")
    if check_present:
        if not isinstance(check, dict):
            errors.append(
                "present _check must be a JSON object; null, strings, and "
                "lists cannot fall back to non-oracle validation"
            )
            return not errors, errors
        generation = sample.get("generation")
        candidate_format = generation.get("format") if isinstance(generation, dict) else None
        if candidate_format != FORMAT_VERSION:
            errors.append(
                f"_check candidate format must be {FORMAT_VERSION}, "
                f"got {candidate_format!r}")
        contract = check.get("sample_contract")
        if not isinstance(contract, dict):
            errors.append("_check sample_contract must be a JSON object")
        elif not isinstance(generation, dict):
            errors.append(
                "oracle candidate generation metadata must be a JSON object"
            )
        else:
            for coordinate in (
                "family_name", "global_index", "complexity"
            ):
                generation_value = generation.get(coordinate)
                contract_value = contract.get(coordinate)
                if (
                    type(generation_value) is not type(contract_value)
                    or generation_value != contract_value
                ):
                    errors.append(
                        "generation metadata does not match sample_contract "
                        f"coordinate {coordinate}: "
                        f"generation={generation_value!r}, "
                        f"contract={contract_value!r}"
                    )
        try:
            oracle = _load_logic_oracle()
            if not oracle.check_sample_binding(
                    check,
                    sample.get("instruction"),
                    sample.get("thought"),
                    sample.get("response")):
                errors.append(
                    "semantic triplet does not match the sample bound to _check")
            elif not oracle.check_record(check):
                errors.append(f"logic oracle DISAGREES with stated answer: {check}")
        except Exception as exc:  # malformed _check / oracle import issue -> reject, never silently pass
            errors.append(f"malformed _check or oracle error: {type(exc).__name__}: {exc}")
    return not errors, errors


def _validate_candidate_after_exact_family_replay(
    sample: Dict[str, Any],
    *,
    require_citation: bool,
) -> Tuple[bool, List[str]]:
    """Validate a row already proved equal to a successful ``_build`` result.

    ``build_family_candidate`` cannot return an oracle row until
    ``bind_family_sample`` has exact-replayed its semantic triplet.  The
    scheduler compares every persisted byte-derived row with that result, so
    repeating ``check_sample_binding`` here would prove the same fact twice.
    Shape, thought, contract-coordinate, and formal-record checks remain
    independent and fail closed.  The public :func:`validate_candidate` keeps
    its complete standalone binding replay.
    """
    errors: List[str] = []
    for key in ("topic", "instruction", "thought", "response"):
        if not isinstance(sample.get(key), str) or not sample[key].strip():
            errors.append(f"missing or empty {key}")
    if "_check" not in sample and len(
        str(sample.get("response", "")).split()
    ) < 20:
        errors.append("response is too short to be useful")
    gate = verify_thought(
        sample.get("thought", ""), require_citation=require_citation
    )
    if not gate["passed"]:
        errors.extend(gate["errors"])

    if "_check" not in sample:
        return not errors, errors
    check = sample.get("_check")
    if not isinstance(check, dict):
        errors.append(
            "present _check must be a JSON object; null, strings, and "
            "lists cannot fall back to non-oracle validation"
        )
        return not errors, errors
    generation = sample.get("generation")
    candidate_format = (
        generation.get("format") if isinstance(generation, dict) else None
    )
    if candidate_format != FORMAT_VERSION:
        errors.append(
            f"_check candidate format must be {FORMAT_VERSION}, "
            f"got {candidate_format!r}"
        )
    contract = check.get("sample_contract")
    if not isinstance(contract, dict):
        errors.append("_check sample_contract must be a JSON object")
    elif not isinstance(generation, dict):
        errors.append(
            "oracle candidate generation metadata must be a JSON object"
        )
    else:
        for coordinate in ("family_name", "global_index", "complexity"):
            generation_value = generation.get(coordinate)
            contract_value = contract.get(coordinate)
            if (
                type(generation_value) is not type(contract_value)
                or generation_value != contract_value
            ):
                errors.append(
                    "generation metadata does not match sample_contract "
                    f"coordinate {coordinate}: "
                    f"generation={generation_value!r}, "
                    f"contract={contract_value!r}"
                )
    try:
        if not _load_logic_oracle().check_record(check):
            errors.append(
                f"logic oracle DISAGREES with stated answer: {check}"
            )
    except Exception as exc:
        errors.append(
            f"malformed _check or oracle error: {type(exc).__name__}: {exc}"
        )
    return not errors, errors


def make_skeleton_tracker(complexity: int = 0,
                          max_complexity: int = 3,
                          window_size: int = 2000,
                          threshold: float = 0.02,
                          seen: Optional[Iterable[str]] = None,
                          counts: Optional[Mapping[str, int]] = None,
                          structural_counts: Optional[
                              Mapping[str, int]
                          ] = None,
                          dedup_mode: str = "structural",
                          enabled: bool = False) -> Dict[str, Any]:
    """Create novelty-gate state plus independent structural telemetry."""
    bounded_window_size = max(1, window_size)
    novelty_counts: Counter[str] = Counter()
    if counts:
        novelty_counts.update({
            key: int(count)
            for key, count in counts.items()
            if int(count) > 0
        })
    form_counts: Counter[str] = Counter()
    source_form_counts = (
        structural_counts if structural_counts is not None else counts
    )
    if source_form_counts:
        form_counts.update({
            key: int(count)
            for key, count in source_form_counts.items()
            if int(count) > 0
        })
    seen_structures = set(seen or ())
    seen_structures.update(novelty_counts)
    return {
        "complexity": max(0, complexity),
        "max_complexity": max(0, max_complexity),
        "window": deque(maxlen=bounded_window_size),
        "window_size": bounded_window_size,
        "threshold": threshold,
        # ``seen`` may include external duplicate roots. ``counts`` is the
        # active novelty distribution used by exact replay. Structural form
        # telemetry is deliberately independent in semantic mode.
        "seen": seen_structures,
        "counts": novelty_counts,
        "proposal_counts": Counter(),
        "structural_counts": form_counts,
        "proposal_structural_counts": Counter(),
        "dedup_mode": dedup_mode,
        "enabled": enabled,
    }


def _zero_novelty_window_exhausted(tracker: Mapping[str, Any]) -> bool:
    """Return whether a structural confirmation window proves exhaustion.

    A semantic run may legitimately begin with an arbitrarily long prefix
    covered by an external duplicate root.  Its window therefore cannot prove
    that later instantiations are exhausted; only the explicit attempt bound
    may stop that mode.
    """
    window = tracker["window"]
    return (
        tracker.get("dedup_mode", "structural") == "structural"
        and len(window) >= int(tracker["window_size"])
        and not any(window)
    )


def inverse_simpson(counts: Mapping[str, int]) -> float:
    """Effective structure count ``N_eff = N^2 / sum(n_i^2)``."""
    positive = [int(count) for count in counts.values() if int(count) > 0]
    total = sum(positive)
    if total <= 0:
        return 0.0
    return (total * total) / sum(count * count for count in positive)


def _count_records(counts: Mapping[str, int]) -> List[Dict[str, Any]]:
    return [
        {"structural_key": str(key), "count": int(count)}
        for key, count in sorted(counts.items())
        if int(count) > 0
    ]


def _distribution_digest(counts: Mapping[str, int]) -> str:
    return _GENERATION_MANIFEST.canonical_value_sha256(
        [[str(key), int(count)] for key, count in sorted(counts.items()) if int(count) > 0]
    )


def _structural_keys_digest(keys: Iterable[str]) -> str:
    return _GENERATION_MANIFEST.canonical_value_sha256(sorted(set(keys)))


def auto_complexity_scheduler_snapshot(
    tracker: Mapping[str, Any],
) -> Dict[str, Any]:
    """Serialize every mutable cross-shard scheduler field canonically."""
    counts = Counter(tracker["counts"])
    proposals = Counter(tracker["proposal_counts"])
    seen = set(tracker["seen"])
    return {
        "complexity": int(tracker["complexity"]),
        "novelty_window": [int(value) for value in tracker["window"]],
        "attempts_committed": sum(int(count) for count in proposals.values()),
        "proposal_counts": _count_records(proposals),
        "active_samples": sum(int(count) for count in counts.values()),
        "active_structures": len(counts),
        "active_distribution_sha256": _distribution_digest(counts),
        "seen_structures": len(seen),
        "seen_structural_keys_sha256": _structural_keys_digest(seen),
    }


def _regular_artifact_bytes(
    path: Path,
    description: str,
    *,
    maximum_bytes: int,
    _run_lease: Any = None,
) -> bytes:
    if _run_lease is not None:
        return _GENERATION_MANIFEST.leased_read_bytes(
            path.parent,
            _run_lease,
            path.name,
            maximum_bytes=maximum_bytes,
            description=description,
        )
    try:
        info = path.lstat()
    except OSError as exc:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"cannot stat {description} {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"{description} must be a non-hardlinked regular file: {path}"
        )
    try:
        if info.st_size > maximum_bytes:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"{description} exceeds the {maximum_bytes}-byte limit: {path}"
            )
        return path.read_bytes()
    except OSError as exc:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"cannot read {description} {path}: {exc}"
        ) from exc


def _auto_shard_record(
    path: Path, per_file: int, *, _run_lease: Any = None
) -> Dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    line_count = 0
    with _open_bounded_candidate_reader(
        path, per_file, _run_lease=_run_lease
    ) as handle:
        for line_count, line in _iter_bounded_candidate_lines(handle, path, per_file):
            digest.update(line)
            size += len(line)
    return {
        "name": path.name,
        "sha256": digest.hexdigest(),
        "size": size,
        "line_count": line_count,
    }


def _auto_terminal_marker_record(
    path: Path, *, _run_lease: Any = None
) -> Optional[Dict[str, Any]]:
    candidates = (target_stop_marker(path), structural_saturation_marker(path))
    existing = [
        marker
        for marker in candidates
        if (
            _GENERATION_MANIFEST.leased_entry_exists(
                path.parent, _run_lease, marker.name
            )
            if _run_lease is not None
            else marker.exists() or marker.is_symlink()
        )
    ]
    if len(existing) > 1:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"candidate shard has conflicting terminal markers: {path}"
        )
    if not existing:
        return None
    marker = existing[0]
    encoded = _regular_artifact_bytes(
        marker,
        "auto-complexity terminal marker",
        maximum_bytes=_GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES,
        _run_lease=_run_lease,
    )
    try:
        payload = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_GENERATION_MANIFEST._reject_duplicate_keys,
            parse_constant=_GENERATION_MANIFEST._reject_nonfinite_json,
        )
    except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"malformed auto-complexity terminal marker {marker}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"auto-complexity terminal marker must be a JSON object: {marker}"
        )
    canonical = _canonical_json_line(payload)
    if encoded != canonical:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"auto-complexity terminal marker is not canonical: {marker}"
        )
    return {
        "name": marker.name,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "payload": payload,
    }


def _auto_candidate_chain(
    paths: Sequence[Tuple[int, Path]],
    generation_manifest: Mapping[str, Any],
    *,
    _run_lease: Any = None,
) -> str:
    chain = _GENERATION_MANIFEST.initial_candidate_chain_sha256(
        str(generation_manifest["manifest_sha256"])
    )
    for file_index, path in paths:
        chain = _GENERATION_MANIFEST.advance_candidate_chain_sha256(
            chain,
            file_index=file_index,
            shard=_auto_shard_record(
                path,
                int(generation_manifest["per_file"]),
                _run_lease=_run_lease,
            ),
            terminal_marker=_auto_terminal_marker_record(
                path, _run_lease=_run_lease
            ),
        )
    return chain


def _observed_auto_attempts(
    paths: Sequence[Tuple[int, Path]],
    generation_manifest: Mapping[str, Any],
    *,
    _run_lease: Any = None,
) -> int:
    """Recover exact committed proposal count from global indices and markers."""
    total = 0
    stride = int(generation_manifest["effective_attempt_stride"])
    for file_index, path in paths:
        marker = _auto_terminal_marker_record(path, _run_lease=_run_lease)
        if marker is not None and marker["payload"].get("kind") == "structural_saturation":
            total += int(marker["payload"]["attempts"])
            continue
        last_global_index: Optional[int] = None
        with _open_bounded_candidate_reader(
            path,
            int(generation_manifest["per_file"]),
            _run_lease=_run_lease,
        ) as handle:
            for _, encoded in _iter_bounded_candidate_lines(
                handle, path, int(generation_manifest["per_file"])
            ):
                row = json.loads(encoded.decode("utf-8"))
                last_global_index = int(row["generation"]["global_index"])
        if last_global_index is None:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"empty auto-complexity shard lacks saturation telemetry: {path}"
            )
        total += last_global_index - ((file_index - 1) * stride) + 1
    return total


def _reconcile_auto_complexity_state(
    output_dir: Path,
    generation_manifest: Mapping[str, Any],
    *,
    run_lease: Any,
    external_seen: Iterable[str],
    external_max_complexity: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Finish a two-phase shard commit using exact, independently replayed bytes."""
    _GENERATION_MANIFEST.require_generation_run_lease(output_dir, run_lease)
    paths = list(iter_candidate_files(output_dir, _run_lease=run_lease))
    if not _GENERATION_MANIFEST.leased_entry_exists(
        output_dir,
        run_lease,
        _GENERATION_MANIFEST.AUTO_COMPLEXITY_STATE_FILENAME,
    ):
        if paths:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "active auto-complexity output is missing its transactional state"
            )
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity state is not initialized"
        )
    state = _GENERATION_MANIFEST.read_auto_complexity_state(
        output_dir, generation_manifest, lease=run_lease
    )
    committed_count = int(state["committed"]["shard_count"])
    if len(paths) < committed_count or len(paths) > committed_count + int(
        state["pending"] is not None
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity state rollback or shard-count mismatch "
            f"(state={committed_count}, observed={len(paths)})"
        )
    committed_paths = paths[:committed_count]
    committed_chain = _auto_candidate_chain(
        committed_paths, generation_manifest, _run_lease=run_lease
    )
    if committed_chain != state["committed"]["candidate_chain_sha256"]:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity committed candidate chain disagrees with output"
        )
    committed_replay = _replay_generation_tracker(
        output_dir,
        generation_manifest,
        external_seen=external_seen,
        external_max_complexity=external_max_complexity,
        paths=committed_paths,
        run_lease=run_lease,
    )
    committed_scheduler = auto_complexity_scheduler_snapshot(committed_replay)
    reconciled_tracker = committed_replay
    if committed_scheduler != state["committed"]["scheduler"]:
        changed = sorted(
            field for field in committed_scheduler
            if committed_scheduler.get(field) != state["committed"]["scheduler"].get(field)
        )
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity committed scheduler differs from deterministic "
            f"proposal replay ({', '.join(changed) or '<unknown>'})"
        )

    pending = state["pending"]
    recovered_commits = 0
    if pending is None:
        if len(paths) != committed_count:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity state is behind an uncommitted shard"
            )
    else:
        file_index = int(pending["file_index"])
        path = output_dir / pending["shard"]["name"]
        if file_index != pending["file_index"]:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending state names another shard index"
            )
        needs_publish = len(paths) == committed_count
        artifact_path = (
            output_dir / pending["staging_name"] if needs_publish else path
        )
        if not needs_publish and paths[-1] != (file_index, path):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending state names another materialized shard"
            )
        artifact_record = _auto_shard_record(
            artifact_path,
            int(generation_manifest["per_file"]),
            _run_lease=run_lease,
        )
        artifact_record["name"] = path.name
        if artifact_record != pending["shard"]:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending shard or durable temp differs from its "
                "prepared bytes"
            )
        expected_marker = pending["terminal_marker"]
        actual_marker = _auto_terminal_marker_record(
            path, _run_lease=run_lease
        )
        if needs_publish and actual_marker is not None:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending marker exists without its shard"
            )
        if expected_marker is None:
            if actual_marker is not None:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    "auto-complexity shard has an unexpected terminal marker"
                )
        replay_paths = [*committed_paths, (file_index, artifact_path)]
        marker_overrides = (
            {artifact_path.name: expected_marker}
            if expected_marker is not None and actual_marker is None
            else None
        )
        pending_replay = _replay_generation_tracker(
            output_dir,
            generation_manifest,
            external_seen=external_seen,
            external_max_complexity=external_max_complexity,
            paths=replay_paths,
            terminal_marker_overrides=marker_overrides,
            run_lease=run_lease,
        )
        replayed_pending_scheduler = auto_complexity_scheduler_snapshot(
            pending_replay
        )
        reconciled_tracker = pending_replay
        if replayed_pending_scheduler != pending["scheduler"]:
            changed = sorted(
                field for field in replayed_pending_scheduler
                if replayed_pending_scheduler.get(field) != pending["scheduler"].get(field)
            )
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending scheduler differs from deterministic "
                f"proposal replay ({', '.join(changed) or '<unknown>'})"
            )
        if needs_publish:
            staging = _GENERATION_MANIFEST.open_leased_staging_file(
                output_dir,
                run_lease,
                path.name,
                pending["staging_name"],
            )
            try:
                _publish_auto_candidate_shard(
                    staging, path, run_lease=run_lease
                )
            finally:
                _GENERATION_MANIFEST.close_leased_staging_file(
                    staging, remove=False
                )
            paths = [*committed_paths, (file_index, path)]
        if expected_marker is not None and actual_marker is None:
            marker_path = output_dir / expected_marker["name"]
            _write_durable_bytes_atomic(
                marker_path,
                _canonical_json_line(expected_marker["payload"]),
                run_lease=run_lease,
            )
            actual_marker = _auto_terminal_marker_record(
                path, _run_lease=run_lease
            )
        if actual_marker != expected_marker:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity terminal marker differs from prepared state"
            )
        if _auto_candidate_chain(
            paths, generation_manifest, _run_lease=run_lease
        ) != pending[
            "candidate_chain_sha256"
        ]:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity pending candidate chain disagrees with output"
            )
        state = _GENERATION_MANIFEST.commit_auto_complexity_pending_state(
            state, generation_manifest
        )
        _GENERATION_MANIFEST.write_auto_complexity_state_atomic(
            output_dir,
            state,
            generation_manifest,
            lease=run_lease,
        )
        recovered_commits = 1

    final_paths = list(iter_candidate_files(output_dir, _run_lease=run_lease))
    if len(final_paths) != int(state["committed"]["shard_count"]):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity state did not reconcile to the observed shard count"
        )
    if _auto_candidate_chain(
        final_paths, generation_manifest, _run_lease=run_lease
    ) != state[
        "committed"
    ]["candidate_chain_sha256"]:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity state did not reconcile to the observed candidate chain"
        )
    if _observed_auto_attempts(
        final_paths, generation_manifest, _run_lease=run_lease
    ) != state[
        "committed"
    ]["scheduler"]["attempts_committed"]:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "auto-complexity proposal count disagrees with reconstructed attempts"
        )
    return state, reconciled_tracker, recovered_commits


def _iter_candidate_rows_for_replay(
    path: Path,
    per_file: int,
    *,
    run_lease: Any,
    candidate_snapshots: Optional[
        Mapping[Path, _CandidateShardSnapshot]
    ],
) -> Iterable[Tuple[Dict[str, Any], Optional[_CandidateRowSnapshot]]]:
    if candidate_snapshots is None:
        for row in _iter_bounded_candidate_rows(
            path, per_file, _run_lease=run_lease
        ):
            yield row, None
        return
    shard = candidate_snapshots.get(path)
    if shard is None or shard.path != path:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"candidate replay has no immutable snapshot for {path}"
        )
    for row_snapshot in shard.rows:
        yield _materialize_candidate_row_snapshot(row_snapshot), row_snapshot


def _replay_generation_tracker(
    output_dir: Path,
    generation_manifest: Mapping[str, Any],
    *,
    external_seen: Iterable[str],
    external_max_complexity: int,
    paths: Optional[Sequence[Tuple[int, Path]]] = None,
    terminal_marker_overrides: Optional[
        Mapping[str, Mapping[str, Any]]
    ] = None,
    run_lease: Any = None,
    candidate_snapshots: Optional[
        Mapping[Path, _CandidateShardSnapshot]
    ] = None,
    admission_attestations: Optional[
        Dict[Path, List[_ValidatedCandidateRow]]
    ] = None,
    admission_root_nonce: Any = None,
) -> Dict[str, Any]:
    """Independently derive every scheduler transition from committed attempts."""
    if admission_attestations is not None and (
        candidate_snapshots is None or admission_root_nonce is None
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "admission attestations require immutable snapshots and a root nonce"
        )
    policy = generation_manifest["complexity_policy"]
    complexity = int(policy["requested_starting_tier"])
    if policy["auto_complexity"]:
        complexity = max(complexity, int(external_max_complexity))
    if generation_manifest["source"] == "families":
        complexity = _canonical_family_complexity(complexity)
    tracker = make_skeleton_tracker(
        complexity=complexity,
        max_complexity=int(policy["max_tier"]),
        window_size=int(policy["novelty_window"]),
        threshold=float(policy["novelty_threshold"]),
        seen=external_seen,
        counts=None,
        dedup_mode=str(generation_manifest["dedup_mode"]),
        enabled=bool(policy["auto_complexity"]),
    )
    replay_topics = (
        generation_manifest["selected_template_topics"]
        if generation_manifest["source"] == "template"
        else None
    )
    stride = int(generation_manifest["effective_attempt_stride"])
    target = int(generation_manifest["target_unique_skeletons"])

    replay_paths = (
        list(iter_candidate_files(output_dir, _run_lease=run_lease))
        if paths is None
        else list(paths)
    )
    if len(replay_paths) > _GENERATION_MANIFEST.MAX_AUTO_RESUME_SHARDS:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "deterministic scheduler replay exceeds the shard-count ceiling"
        )
    replay_work = 0
    per_file = int(generation_manifest["per_file"])
    for file_index, path in replay_paths:
        base = (file_index - 1) * stride
        row_count = 0
        last_global_index: Optional[int] = None
        for row, _row_snapshot in _iter_candidate_rows_for_replay(
            path,
            per_file,
            run_lease=run_lease,
            candidate_snapshots=candidate_snapshots,
        ):
            row_count += 1
            generation = row.get("generation")
            if not isinstance(generation, dict):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate generation metadata is missing during replay: {path}"
                )
            candidate_index = generation.get("global_index")
            if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate global_index is invalid during replay: {path}"
                )
            last_global_index = candidate_index
        marker = _auto_terminal_marker_record(path, _run_lease=run_lease)
        if marker is None and terminal_marker_overrides is not None:
            override = terminal_marker_overrides.get(path.name)
            if override is not None:
                marker = dict(override)
        marker_payload = marker["payload"] if marker is not None else None
        if (
            marker_payload is not None
            and marker_payload.get("kind") == "structural_saturation"
        ):
            attempt_count = int(marker_payload["attempts"])
        elif last_global_index is not None:
            attempt_count = last_global_index - base + 1
        else:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"cannot reconstruct attempts for empty candidate shard {path}"
            )
        if attempt_count < row_count or attempt_count > stride:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard attempt count is outside its bound: {path}"
            )

        replay_work += attempt_count
        if replay_work > _GENERATION_MANIFEST.MAX_AUTO_REPLAY_ATTEMPTS:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "deterministic scheduler replay exceeds the hard work "
                f"ceiling of {_GENERATION_MANIFEST.MAX_AUTO_REPLAY_ATTEMPTS} attempts"
            )
        accepted_position = 0
        recorded_rows = iter(
            _iter_candidate_rows_for_replay(
                path,
                per_file,
                run_lease=run_lease,
                candidate_snapshots=candidate_snapshots,
            )
        )
        recorded_item = next(recorded_rows, None)
        local_fingerprints: set[str] = set()
        stopped_for_novelty = False
        stopped_for_target = False
        processed_attempts = 0
        for offset in range(attempt_count):
            candidate_index = base + offset
            sample = _build(
                candidate_index,
                replay_topics,
                int(tracker["complexity"]),
                str(generation_manifest["source"]),
                family_balance=str(generation_manifest["family_balance"]),
            )
            structure = sample_skeleton(sample)
            skeleton = novelty_key(
                sample,
                dedup_mode=str(generation_manifest["dedup_mode"]),
                structural_key=structure,
            )
            tracker["proposal_counts"][skeleton] += 1
            tracker["proposal_structural_counts"][structure] += 1
            fingerprint = str(sample["fingerprint"])
            accepted = False
            if fingerprint in local_fingerprints:
                pass
            elif skeleton in tracker["seen"]:
                tracker["window"].append(0)
                if len(tracker["window"]) >= tracker["window_size"]:
                    rate = sum(tracker["window"]) / len(tracker["window"])
                    if (
                        tracker["enabled"]
                        and rate < tracker["threshold"]
                        and tracker["complexity"] < tracker["max_complexity"]
                    ):
                        tracker["complexity"] += 1
                        tracker["window"].clear()
                    elif _zero_novelty_window_exhausted(tracker):
                        stopped_for_novelty = True
            else:
                accepted = True
                local_fingerprints.add(fingerprint)
                tracker["seen"].add(skeleton)
                tracker["counts"][skeleton] += 1
                tracker["structural_counts"][structure] += 1
                tracker["window"].append(1)
                if len(tracker["window"]) >= tracker["window_size"]:
                    rate = sum(tracker["window"]) / len(tracker["window"])
                    if (
                        tracker["enabled"]
                        and rate < tracker["threshold"]
                        and tracker["complexity"] < tracker["max_complexity"]
                    ):
                        tracker["complexity"] += 1
                        tracker["window"].clear()

            if accepted:
                if recorded_item is None:
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        "scheduler replay admits an attempt omitted from shard "
                        f"{path} at global_index {candidate_index}"
                    )
                recorded_row, recorded_snapshot = recorded_item
                recorded_index = recorded_row["generation"]["global_index"]
                if recorded_index != candidate_index:
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        "scheduler replay acceptance differs from candidate shard "
                        f"{path} at global_index {candidate_index}"
                    )
                if _canonical_json(recorded_row) != _canonical_json(sample):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        "candidate row differs from deterministic replay at "
                        f"derived complexity in {path} at global_index "
                        f"{candidate_index}"
                    )
                if admission_attestations is not None:
                    if recorded_snapshot is None:
                        raise _GENERATION_MANIFEST.GenerationManifestError(
                            "admission replay lost its immutable row snapshot"
                        )
                    valid, errors = (
                        _validate_candidate_after_exact_family_replay(
                            recorded_row,
                            # Admission applies its own requested citation
                            # policy to the immutable row.  This transaction
                            # attests the shared relaxed floor plus oracle
                            # shape/coordinate/formal-record checks.
                            require_citation=False,
                        )
                    )
                    admission_attestations.setdefault(path, []).append(
                        _ValidatedCandidateRow(
                            line_number=recorded_snapshot.line_number,
                            canonical_json=recorded_snapshot.canonical_json,
                            fingerprint=recorded_snapshot.fingerprint,
                            structural_key=recorded_snapshot.structural_key,
                            validation_valid=valid,
                            validation_errors=tuple(errors),
                            root_nonce=admission_root_nonce,
                            token=_VALIDATED_ADMISSION_TOKEN,
                        )
                    )
                accepted_position += 1
                recorded_item = next(recorded_rows, None)
                if target > 0 and len(tracker["seen"]) >= target:
                    stopped_for_target = True
            processed_attempts += 1
            if stopped_for_novelty or stopped_for_target:
                break

        if (
            processed_attempts != attempt_count
            or accepted_position != row_count
            or recorded_item is not None
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"scheduler replay attempt boundary differs from shard {path}"
            )
        kind = marker_payload.get("kind") if marker_payload is not None else None
        reason = marker_payload.get("reason") if marker_payload is not None else None
        if kind == "target_unique_skeletons_stop":
            expected_payload = _target_stop_payload(
                line_count=row_count,
                target_unique_skeletons=target,
                generation_manifest=generation_manifest,
            )
            if not stopped_for_target or marker_payload != expected_payload:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"target-stop marker disagrees with scheduler replay: {path}"
                )
        if kind == "structural_saturation":
            if (
                reason == "zero_novelty_window_exhausted"
                and not stopped_for_novelty
            ):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"novelty saturation marker disagrees with scheduler replay: {path}"
                )
            if reason == "max_candidate_attempts" and (
                stopped_for_novelty or attempt_count != stride
            ):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"attempt-limit marker disagrees with scheduler replay: {path}"
                )
            replay_stats = {
                "attempts": attempt_count,
                "saturation_reason": (
                    "zero_novelty_window_exhausted"
                    if stopped_for_novelty
                    else "max_candidate_attempts"
                ),
                "unique_structures": len(tracker["structural_counts"]),
                "structural_n_eff": inverse_simpson(
                    tracker["structural_counts"]
                ),
                "proposal_samples": sum(
                    tracker["proposal_structural_counts"].values()
                ),
                "proposal_structures": len(
                    tracker["proposal_structural_counts"]
                ),
                "proposal_structural_n_eff": inverse_simpson(
                    tracker["proposal_structural_counts"]
                ),
            }
            expected_payload = _structural_saturation_payload(
                line_count=row_count,
                stats=replay_stats,
                generation_manifest=generation_manifest,
            )
            if marker_payload != expected_payload:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"structural-saturation telemetry differs from deterministic "
                    f"replay: {path}"
                )
        elif stopped_for_novelty:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"scheduler replay reaches unmarked structural saturation: {path}"
            )
    return tracker


def _accumulate_skeleton_file(
    path: Path,
    counts: Counter[str],
    max_complexity: int,
    *,
    dedup_mode: str = "structural",
    per_file: int = _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD,
    _run_lease: Any = None,
) -> int:
    """Add one candidate file to a distribution, failing closed with location."""
    try:
        rows = _iter_bounded_candidate_rows(
            path, per_file, _run_lease=_run_lease
        )
        for line_number, row in enumerate(rows, start=1):
            generation = row.get("generation")
            candidate_format = (
                generation.get("format") if isinstance(generation, dict) else None
            )
            if candidate_format != FORMAT_VERSION:
                raise ValueError(
                    f"{path}:{line_number}: candidate format must be "
                    f"{FORMAT_VERSION}, "
                    f"got {candidate_format!r}; legacy duplicate roots "
                    "cannot be classified under the current key"
                )
            if "_check" in row:
                check = row["_check"]
                if not isinstance(check, dict):
                    raise ValueError(
                        f"{path}:{line_number}: present _check must be a "
                        "JSON object"
                    )
                oracle = _load_logic_oracle()
                try:
                    sample_bound = oracle.check_sample_binding(
                        check,
                        row.get("instruction"),
                        row.get("thought"),
                        row.get("response"),
                    )
                except Exception as exc:
                    raise ValueError(
                        f"{path}:{line_number}: malformed sample binding: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                if type(sample_bound) is not bool:
                    raise ValueError(f"{path}:{line_number}: oracle result contract: binding must be boolean")
                if not sample_bound:
                    raise ValueError(
                        f"{path}:{line_number}: semantic triplet does not "
                        "match the sample bound to _check"
                    )
                try:
                    oracle_ok = oracle.check_record(check)
                except Exception as exc:
                    raise ValueError(
                        f"{path}:{line_number}: malformed _check or oracle "
                        f"error: {type(exc).__name__}: {exc}"
                    ) from exc
                if type(oracle_ok) is not bool:
                    raise ValueError(f"{path}:{line_number}: oracle result contract: verdict must be boolean")
                if not oracle_ok:
                    raise ValueError(
                        f"{path}:{line_number}: logic oracle disagrees with "
                        "the bound _check claim"
                    )
            counts[novelty_key(row, dedup_mode=dedup_mode)] += 1
            max_complexity = max(
                max_complexity,
                int(generation.get("complexity", 0) or 0),
            )
    except (_GENERATION_MANIFEST.GenerationManifestError, ValueError, TypeError) as exc:
        raise ValueError(
            f"cannot classify novelty state at {path}: {exc}"
        ) from exc
    return max_complexity


def load_skeleton_distribution(
    output_dir: Path,
    *,
    dedup_mode: str = "structural",
    per_file: int = _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD,
        _run_lease: Any = None) -> Tuple[Counter[str], int]:
    """Recover novelty-key frequencies and max complexity from existing files."""
    counts: Counter[str] = Counter()
    max_complexity = 0
    for _, path in iter_candidate_files(output_dir, _run_lease=_run_lease):
        max_complexity = _accumulate_skeleton_file(
            path,
            counts,
            max_complexity,
            dedup_mode=dedup_mode,
            per_file=per_file,
            _run_lease=_run_lease,
        )
    return counts, max_complexity


def load_skeleton_state(output_dir: Path) -> Tuple[set[str], int]:
    """Recover unique structural keys and max complexity from existing files."""
    counts, max_complexity = load_skeleton_distribution(output_dir)
    return set(counts), max_complexity


def iter_candidate_files_recursive(root: Path) -> Iterable[Path]:
    """Yield English candidate JSONL files below ``root`` in stable order."""
    if root.is_file():
        if root.name.startswith(FILE_PREFIX) and root.name.endswith(FILE_SUFFIX):
            yield root
        return
    if not root.is_dir():
        return
    for path in sorted(root.rglob(f"{FILE_PREFIX}*{FILE_SUFFIX}")):
        if path.is_file():
            yield path


def load_corpus_skeleton_distribution(
        roots: Sequence[Path]) -> Tuple[Counter[str], int]:
    """Recover structural frequencies across unique files below corpus roots."""
    counts: Counter[str] = Counter()
    max_complexity = 0
    seen_paths: set[Path] = set()
    for root in roots:
        for path in iter_candidate_files_recursive(root):
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            max_complexity = _accumulate_skeleton_file(
                path, counts, max_complexity)
    return counts, max_complexity


def load_corpus_skeleton_state(
        roots: Sequence[Path]) -> Tuple[set[str], int]:
    """Recover unique structural keys and max complexity from corpus roots."""
    counts, max_complexity = load_corpus_skeleton_distribution(roots)
    return set(counts), max_complexity


def load_external_skeleton_snapshot(
    roots: Sequence[Path],
    active_output_dir: Path,
    *,
    dedup_mode: str = "structural",
    _run_lease: Any = None,
) -> Tuple[set[str], int]:
    """Load one immutable-in-memory external dedupe snapshot."""
    counts: Counter[str] = Counter()
    max_complexity = 0
    seen_inodes: set[Tuple[int, int]] = set()
    active_inodes: set[Tuple[int, int]] = set()
    for _, path in iter_candidate_files(
        active_output_dir, _run_lease=_run_lease
    ):
        try:
            info = (
                _GENERATION_MANIFEST.leased_regular_stat(
                    active_output_dir,
                    _run_lease,
                    path.name,
                    description="active candidate shard",
                )
                if _run_lease is not None
                else path.stat(follow_symlinks=False)
            )
        except OSError as exc:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"cannot stat active candidate shard {path}: {exc}"
            ) from exc
        active_inodes.add((info.st_dev, info.st_ino))
    for root in roots:
        if not root.exists():
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"requested external duplicate root disappeared: {root}"
            )
        if root.is_symlink():
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"external duplicate root must not be a symlink: {root}"
            )
        matches = list(iter_candidate_files_recursive(root))
        if not matches:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"requested external duplicate root has no candidate shards: {root}"
            )
        root_inodes: set[Tuple[int, int]] = set()
        for path in matches:
            try:
                before = path.stat(follow_symlinks=False)
            except OSError as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"cannot stat external duplicate shard {path}: {exc}"
                ) from exc
            inode = (before.st_dev, before.st_ino)
            root_inodes.add(inode)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    "external duplicate shard must be a non-hardlinked regular "
                    f"file: {path}"
                )
            if inode in active_inodes:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"external duplicate shard aliases active output: {path}"
                )
            if inode in seen_inodes:
                continue
            seen_inodes.add(inode)
            try:
                max_complexity = _accumulate_skeleton_file(
                    path,
                    counts,
                    max_complexity,
                    dedup_mode=dedup_mode,
                )
            except (RuntimeError, ValueError) as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"cannot classify external duplicate shard {path}: {exc}"
                ) from exc
            try:
                after = path.stat(follow_symlinks=False)
            except OSError as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"external duplicate shard disappeared during snapshot: {path}"
                ) from exc
            if (
                (after.st_dev, after.st_ino) != inode
                or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns
            ):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"external duplicate shard changed during snapshot: {path}"
                )
        after_inodes: set[Tuple[int, int]] = set()
        if not root.exists():
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"requested external duplicate root disappeared: {root}"
            )
        for path in iter_candidate_files_recursive(root):
            try:
                info = path.stat(follow_symlinks=False)
            except OSError as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"cannot restat external duplicate shard {path}: {exc}"
                ) from exc
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    "external duplicate shard must remain a non-hardlinked "
                    f"regular file: {path}"
                )
            after_inodes.add((info.st_dev, info.st_ino))
        if after_inodes != root_inodes:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"external duplicate root changed during snapshot: {root}"
            )
    return set(counts), max_complexity


def record_skeleton(sample: Dict[str, Any],
                    tracker: Dict[str, Any],
                    stats: Dict[str, Any]) -> None:
    """Update skeleton state and auto-bump complexity when novelty saturates."""
    structure = sample_skeleton(sample)
    skeleton = novelty_key(
        sample,
        dedup_mode=str(tracker["dedup_mode"]),
        structural_key=structure,
    )
    sample["generation"]["skeleton_id"] = skeleton_id(structure)
    is_new = skeleton not in tracker["seen"]
    if is_new:
        tracker["seen"].add(skeleton)
        stats["new_skeletons"] += 1
    tracker["counts"][skeleton] += 1
    tracker["structural_counts"][structure] += 1
    tracker["window"].append(1 if is_new else 0)

    if len(tracker["window"]) < tracker["window_size"]:
        return
    rate = sum(tracker["window"]) / len(tracker["window"])
    if (tracker["enabled"]
            and rate < tracker["threshold"]
            and tracker["complexity"] < tracker["max_complexity"]):
        tracker["complexity"] += 1
        tracker["window"].clear()
        print(
            f"auto-complexity: new-skeleton rate {rate:.4f} < "
            f"{tracker['threshold']} -> complexity {tracker['complexity']} "
            f"({len(tracker['seen'])} distinct skeletons so far)"
        )


def iter_candidate_files(
    output_dir: Path, *, _run_lease: Any = None
) -> Iterable[Tuple[int, Path]]:
    """Yield existing candidate files in ascending file-index order."""
    if _run_lease is None and not output_dir.is_dir():
        return
    indexed: List[Tuple[int, Path]] = []
    names = (
        _GENERATION_MANIFEST.leased_list_names(output_dir, _run_lease)
        if _run_lease is not None
        else [path.name for path in output_dir.iterdir()]
    )
    for name in names:
        if not (name.startswith(FILE_PREFIX) and name.endswith(FILE_SUFFIX)):
            continue
        try:
            idx = int(name[len(FILE_PREFIX):-len(FILE_SUFFIX)])
        except ValueError:
            continue
        indexed.append((idx, output_dir / name))
    for item in sorted(indexed):
        yield item


def _candidate_shard_byte_limit(per_file: int) -> int:
    if per_file <= 0 or per_file > _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "candidate shard row bound is outside the manifest limits"
        )
    return min(
        per_file * _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES,
        _GENERATION_MANIFEST.MAX_CANDIDATE_SHARD_BYTES,
    )


@contextmanager
def _open_bounded_candidate_reader(
    path: Path, per_file: int, *, _run_lease: Any = None
):
    maximum = _candidate_shard_byte_limit(per_file)
    if _run_lease is not None:
        with _GENERATION_MANIFEST.leased_open_binary_reader(
            path.parent,
            _run_lease,
            path.name,
            maximum_bytes=maximum,
            description="candidate shard",
        ) as handle:
            yield handle
        return
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    handle = None
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > maximum
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard is aliased or exceeds {maximum} bytes: {path}"
            )
        handle = os.fdopen(descriptor, "rb", closefd=False)
        yield handle
    finally:
        if handle is not None:
            handle.close()
        os.close(descriptor)


def _iter_bounded_candidate_lines(
    handle: Any, path: Path, per_file: int
) -> Iterable[Tuple[int, bytes]]:
    for line_number in range(1, per_file + 2):
        line = handle.readline(_GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES + 1)
        if not line:
            return
        if len(line) > _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate row exceeds the byte limit: {path}:{line_number}"
            )
        if line_number > per_file:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard exceeds the row limit {per_file}: {path}"
            )
        yield line_number, line


def _bounded_candidate_line_count(
    path: Path, per_file: int, *, _run_lease: Any = None
) -> int:
    count = 0
    with _open_bounded_candidate_reader(
        path, per_file, _run_lease=_run_lease
    ) as handle:
        for count, _ in _iter_bounded_candidate_lines(handle, path, per_file):
            pass
    return count


def _iter_bounded_candidate_rows(
    path: Path,
    per_file: int,
    *,
    _run_lease: Any = None,
) -> Iterable[Dict[str, Any]]:
    with _open_bounded_candidate_reader(
        path, per_file, _run_lease=_run_lease
    ) as handle:
        for line_number, encoded in _iter_bounded_candidate_lines(
            handle, path, per_file
        ):
            if not encoded.endswith(b"\n"):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate row is missing its final newline: {path}:{line_number}"
                )
            try:
                row = json.loads(
                    encoded.decode("utf-8"),
                    object_pairs_hook=_GENERATION_MANIFEST._reject_duplicate_keys,
                    parse_constant=_GENERATION_MANIFEST._reject_nonfinite_json,
                )
            except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"malformed candidate row at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate row must be an object: {path}:{line_number}"
                )
            yield row


def _iter_candidate_snapshot_lines(
    snapshot: _CandidateShardSnapshot,
    path: Path,
    per_file: int,
) -> Iterable[Tuple[int, bytes]]:
    """Materialize at most one canonical snapshot row at a time."""
    for expected_line, row in enumerate(snapshot.rows, 1):
        if row.line_number != expected_line:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate snapshot row order is invalid: "
                f"{path}:{expected_line}"
            )
        if expected_line > per_file:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard exceeds the row limit {per_file}: {path}"
            )
        encoded = (row.canonical_json + "\n").encode("utf-8")
        if len(encoded) > _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate snapshot row exceeds the byte limit: "
                f"{path}:{expected_line}"
            )
        yield expected_line, encoded


@contextmanager
def _candidate_topology_lines(
    path: Path,
    per_file: int,
    *,
    run_lease: Any,
    snapshot: Optional[_CandidateShardSnapshot],
):
    if snapshot is not None:
        yield iter(_iter_candidate_snapshot_lines(snapshot, path, per_file))
        return
    with _open_bounded_candidate_reader(
        path, per_file, _run_lease=run_lease
    ) as handle:
        yield iter(_iter_bounded_candidate_lines(handle, path, per_file))


def _snapshot_candidate_shard(
    index: int,
    path: Path,
    per_file: int,
    *,
    _run_lease: Any,
) -> _CandidateShardSnapshot:
    """Stream, hash, parse, and classify one leased candidate shard."""
    rows: List[_CandidateRowSnapshot] = []
    digest = hashlib.sha256()
    size = 0
    with _open_bounded_candidate_reader(
        path, per_file, _run_lease=_run_lease
    ) as handle:
        for line_number, encoded in _iter_bounded_candidate_lines(
            handle, path, per_file
        ):
            digest.update(encoded)
            size += len(encoded)
            if not encoded.endswith(b"\n"):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate row is missing its final newline: "
                    f"{path}:{line_number}"
                )
            try:
                row = json.loads(
                    encoded.decode("utf-8"),
                    object_pairs_hook=(
                        _GENERATION_MANIFEST._reject_duplicate_keys
                    ),
                    parse_constant=(
                        _GENERATION_MANIFEST._reject_nonfinite_json
                    ),
                )
            except (
                UnicodeError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"malformed candidate row at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"candidate row must be an object: {path}:{line_number}"
                )
            try:
                fingerprint = candidate_fingerprint(row)
                structural_key = sample_skeleton(row)
            except (KeyError, TypeError, ValueError) as exc:
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    f"cannot classify candidate row at {path}:{line_number}: "
                    f"{exc}"
                ) from exc
            rows.append(
                _CandidateRowSnapshot(
                    line_number=line_number,
                    canonical_json=_canonical_json(row),
                    fingerprint=fingerprint,
                    structural_key=structural_key,
                )
            )
    return _CandidateShardSnapshot(
        index=index,
        path=path,
        sha256=digest.hexdigest(),
        size=size,
        rows=tuple(rows),
    )


def _materialize_candidate_row_snapshot(
    snapshot: _CandidateRowSnapshot,
) -> Dict[str, Any]:
    row = json.loads(snapshot.canonical_json)
    if not isinstance(row, dict):  # Defensive: snapshots are module-created.
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "candidate snapshot no longer materializes an object"
        )
    return row


def _require_validated_generation_root_identity(
    validated: Any,
    *,
    _run_lease: Any,
) -> _ValidatedGenerationRoot:
    if (
        not isinstance(validated, _ValidatedGenerationRoot)
        or validated.token is not _VALIDATED_ADMISSION_TOKEN
        or validated.lease is not _run_lease
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "a live, lease-bound validated generation root is required"
        )
    _GENERATION_MANIFEST.require_generation_run_lease(
        validated.output_dir, _run_lease
    )
    return validated


def _require_validated_generation_root(
    validated: Any,
    *,
    _run_lease: Any,
) -> _ValidatedGenerationRoot:
    validated = _require_validated_generation_root_identity(
        validated, _run_lease=_run_lease
    )
    for shard in validated.shards:
        if (
            not isinstance(shard, _ValidatedCandidateShard)
            or shard.token is not _VALIDATED_ADMISSION_TOKEN
            or shard.root_nonce is not validated.nonce
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "validated candidate shard is not bound to its root transaction"
            )
        for row in shard.rows:
            if (
                not isinstance(row, _ValidatedCandidateRow)
                or row.token is not _VALIDATED_ADMISSION_TOKEN
                or row.root_nonce is not validated.nonce
            ):
                raise _GENERATION_MANIFEST.GenerationManifestError(
                    "validated candidate row is not bound to its root transaction"
                )
    return validated


def _validated_generation_manifest(
    validated: Any,
    *,
    _run_lease: Any,
) -> Dict[str, Any]:
    root = _require_validated_generation_root(
        validated, _run_lease=_run_lease
    )
    payload = json.loads(root.manifest_json)
    return _GENERATION_MANIFEST.validate_generation_manifest(payload)


def _materialize_validated_candidate_row(
    validated: Any,
    row: Any,
    *,
    _run_lease: Any,
) -> Dict[str, Any]:
    # `_validated_sources` performs the complete root walk once before any
    # row escapes. Per-row consumption must remain O(1), while still proving
    # that the same root token and live lease authorize this row.
    root = _require_validated_generation_root_identity(
        validated, _run_lease=_run_lease
    )
    if (
        not isinstance(row, _ValidatedCandidateRow)
        or row.token is not _VALIDATED_ADMISSION_TOKEN
        or row.root_nonce is not root.nonce
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "validated candidate row belongs to another root transaction"
        )
    materialized = json.loads(row.canonical_json)
    if not isinstance(materialized, dict):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "validated candidate row no longer materializes an object"
        )
    return materialized


def get_next_index(output_dir: Path, *, _run_lease: Any = None) -> int:
    """Determine the next output file index."""
    max_idx = 0
    for idx, _ in iter_candidate_files(output_dir, _run_lease=_run_lease):
        max_idx = max(max_idx, idx)
    return max_idx + 1


def candidate_line_counts(
    output_dir: Path,
    *,
    per_file: int = _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD,
    _run_lease: Any = None,
) -> List[int]:
    """Line counts of candidate JSONL files, ordered by file index."""
    counts: List[int] = []
    for _, path in iter_candidate_files(output_dir, _run_lease=_run_lease):
        try:
            count = _bounded_candidate_line_count(
                path, per_file, _run_lease=_run_lease
            )
        except (OSError, _GENERATION_MANIFEST.GenerationManifestError):
            continue
        counts.append(count)
    return counts


def infer_per_file(counts: Sequence[int]) -> Tuple[Optional[int], bool]:
    """Infer established ``--per-file`` from markerless line counts."""
    if not counts:
        return None, True
    established = max(counts)
    short = [count for count in counts if count < established]
    return established, len(short) <= 1


def effective_attempt_stride(
        per_file: int,
        max_candidate_attempts: int = 0) -> int:
    """Return the global-index stride owned by each output file."""
    if max_candidate_attempts <= 0:
        max_candidate_attempts = max(per_file * 100, per_file + 100)
    if per_file > _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"per_file exceeds {_GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD}"
        )
    if max_candidate_attempts > _GENERATION_MANIFEST.MAX_ATTEMPTS_PER_SHARD:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "max_candidate_attempts exceeds the hard per-shard work ceiling of "
            f"{_GENERATION_MANIFEST.MAX_ATTEMPTS_PER_SHARD}"
        )
    return max(per_file, max_candidate_attempts)


def build_generation_run_manifest(
    *,
    source: str,
    family_balance: str,
    dedup_mode: str,
    topics: Optional[Sequence[str]],
    require_citation: bool,
    per_file: int,
    max_candidate_attempts: int,
    complexity_policy: Mapping[str, Any],
    target_unique_skeletons: int,
    external_dupe_state: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the exact run contract before any active-root mutation."""
    if per_file <= 0:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "per_file must be positive"
        )
    if 0 < max_candidate_attempts < per_file:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "explicit max_candidate_attempts must be at least per_file"
        )
    if source == "families":
        families = _load_families()
        family_records = _GENERATION_MANIFEST.describe_family_sources(families)
        topic_order, groups = _family_topic_groups()
        topic_schedule = _GENERATION_MANIFEST.describe_topic_balanced_schedule(
            topic_order, groups, family_records
        )
        selected_topics: Sequence[str] = ()
    else:
        family_records = []
        topic_schedule = []
        selected_topics = list(topics or get_all_topics())
    return _GENERATION_MANIFEST.build_generation_manifest(
        candidate_format=FORMAT_VERSION,
        structural_key_version=STRUCTURAL_KEY_VERSION,
        dedup_mode=dedup_mode,
        source=source,
        family_balance=family_balance,
        generator_sources=_GENERATION_MANIFEST.describe_generator_sources(
            REPO_ROOT
        ),
        families=family_records,
        topic_balanced_schedule=topic_schedule,
        selected_template_topics=selected_topics,
        require_citation=require_citation,
        complexity_policy=complexity_policy,
        target_unique_skeletons=target_unique_skeletons,
        external_dupe_state=external_dupe_state,
        per_file=per_file,
        effective_attempt_stride=effective_attempt_stride(
            per_file, max_candidate_attempts
        ),
    )


def _direct_write_generation_manifest(
    *,
    source: str,
    family_balance: str,
    topics: Optional[Sequence[str]],
    require_citation: bool,
    per_file: int,
    max_candidate_attempts: int,
    complexity: int,
    skeleton_tracker: Optional[Mapping[str, Any]],
    target_unique_skeletons: int,
) -> Dict[str, Any]:
    """Construct the static contract available to a fresh direct writer call."""
    if skeleton_tracker is None:
        starting_tier = complexity
        auto_complexity = False
        max_tier = complexity
        # Direct writers still enforce the same structural-dedupe transition
        # as scheduler replay.  Their implicit fixed-tier tracker uses the
        # complete shard attempt budget as its exhaustion window so one sparse
        # duplicate cannot falsely terminate an otherwise productive sweep.
        novelty_window = effective_attempt_stride(
            per_file, max_candidate_attempts
        )
        novelty_threshold = 0.0
        external_keys: Sequence[str] = ()
        external_max_complexity = 0
    else:
        starting_tier = int(skeleton_tracker.get("complexity", complexity))
        auto_complexity = bool(skeleton_tracker.get("enabled", False))
        max_tier = int(skeleton_tracker.get("max_complexity", starting_tier))
        novelty_window = int(skeleton_tracker.get("window_size", 1))
        novelty_threshold = float(skeleton_tracker.get("threshold", 0.0))
        external_keys = sorted(set(skeleton_tracker.get("seen", ())))
        external_max_complexity = starting_tier if external_keys else 0
    policy = _GENERATION_MANIFEST.build_complexity_policy(
        source=source,
        requested_starting_tier=starting_tier,
        auto_complexity=auto_complexity,
        max_tier=max_tier,
        novelty_window=novelty_window,
        novelty_threshold=novelty_threshold,
    )
    return build_generation_run_manifest(
        source=source,
        family_balance=family_balance,
        dedup_mode="structural",
        topics=topics,
        require_citation=require_citation,
        per_file=per_file,
        max_candidate_attempts=max_candidate_attempts,
        complexity_policy=policy,
        target_unique_skeletons=max(0, target_unique_skeletons),
        external_dupe_state=_GENERATION_MANIFEST.build_external_dupe_state(
            external_keys, max_complexity=external_max_complexity
        ),
    )


def validate_candidate_shard_topology(
    output_dir: Path,
    per_file: int,
    generation_manifest: Mapping[str, Any],
    *,
    allow_incomplete_terminal: bool = False,
    _run_lease: Any = None,
    _candidate_snapshots: Optional[
        Mapping[Path, _CandidateShardSnapshot]
    ] = None,
    _exact_replay: bool = True,
) -> None:
    """Reject gaps, aliases, and nonterminal short shards before resume."""
    if not _exact_replay and _candidate_snapshots is None:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "topology may skip exact replay only for immutable shard snapshots"
        )
    if _run_lease is None and not output_dir.is_dir():
        return
    candidates: List[Tuple[int, Path]] = []
    names = (
        _GENERATION_MANIFEST.leased_list_names(output_dir, _run_lease)
        if _run_lease is not None
        else [path.name for path in output_dir.iterdir()]
    )
    for name in names:
        path = output_dir / name
        if not (
            name.startswith(FILE_PREFIX) and name.endswith(FILE_SUFFIX)
        ):
            continue
        middle = name[len(FILE_PREFIX):-len(FILE_SUFFIX)]
        if not middle.isdigit():
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"non-canonical candidate shard name: {path}"
            )
        index = int(middle)
        if index <= 0 or name != f"{FILE_PREFIX}{index:04d}{FILE_SUFFIX}":
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"non-canonical candidate shard name: {path}"
            )
        shard_stat = (
            _GENERATION_MANIFEST.leased_regular_stat(
                output_dir,
                _run_lease,
                name,
                description="candidate shard",
            )
            if _run_lease is not None
            else path.lstat()
        )
        if not stat.S_ISREG(shard_stat.st_mode) or shard_stat.st_nlink != 1:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard must be a non-hardlinked regular file: {path}"
            )
        candidates.append((index, path))
    candidates.sort()
    indices = [index for index, _ in candidates]
    if indices and indices != list(range(1, indices[-1] + 1)):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"candidate shard indices must be contiguous from 1, got {indices}"
        )
    for position, (_, path) in enumerate(candidates):
        terminal = position == len(candidates) - 1
        target_path = target_stop_marker(path)
        saturation_path = structural_saturation_marker(path)
        marker_exists = {
            marker_path.name: (
                _GENERATION_MANIFEST.leased_entry_exists(
                    output_dir, _run_lease, marker_path.name
                )
                if _run_lease is not None
                else marker_path.exists()
            )
            for marker_path in (target_path, saturation_path)
        }
        for marker_path in (target_path, saturation_path):
            if marker_exists[marker_path.name]:
                marker_stat = (
                    _GENERATION_MANIFEST.leased_regular_stat(
                        output_dir,
                        _run_lease,
                        marker_path.name,
                        description="terminal marker",
                    )
                    if _run_lease is not None
                    else marker_path.lstat()
                )
                if (
                    not stat.S_ISREG(marker_stat.st_mode)
                    or marker_stat.st_nlink != 1
                ):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        "terminal marker must be a non-hardlinked regular file: "
                        f"{marker_path}"
                    )
        marker_count = sum(int(exists) for exists in marker_exists.values())
        line_count = 0
        base = (candidates[position][0] - 1) * int(
            generation_manifest["effective_attempt_stride"]
        )
        previous_global_index: Optional[int] = None
        malformed_terminal_tail = False
        snapshot = (
            _candidate_snapshots.get(path)
            if _candidate_snapshots is not None else None
        )
        if _candidate_snapshots is not None and (
            snapshot is None
            or snapshot.path != path
            or snapshot.index != candidates[position][0]
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate snapshot does not match topology path: {path}"
            )
        with _candidate_topology_lines(
            path,
            per_file,
            run_lease=_run_lease,
            snapshot=snapshot,
        ) as line_iterator:
            current = next(line_iterator, None)
            while current is not None:
                next_item = next(line_iterator, None)
                line_number, encoded = current
                line_count = line_number
                is_last = next_item is None
                if not encoded.strip():
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"candidate shard contains a blank line: {path}:{line_number}"
                    )
                final_newline = encoded.endswith(b"\n")
                if not final_newline:
                    if (
                        allow_incomplete_terminal
                        and terminal
                        and marker_count == 0
                        and is_last
                    ):
                        malformed_terminal_tail = True
                    else:
                        raise _GENERATION_MANIFEST.GenerationManifestError(
                            f"candidate row is missing its final newline: "
                            f"{path}:{line_number}"
                        )
                try:
                    line = encoded.decode("utf-8")
                    row = json.loads(
                        line,
                        object_pairs_hook=_GENERATION_MANIFEST._reject_duplicate_keys,
                        parse_constant=_GENERATION_MANIFEST._reject_nonfinite_json,
                    )
                except (UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    if (
                        allow_incomplete_terminal
                        and terminal
                        and marker_count == 0
                        and is_last
                    ):
                        malformed_terminal_tail = True
                        current = next_item
                        continue
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"malformed candidate row at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"candidate row must be a JSON object: {path}:{line_number}"
                    )
                generation = row.get("generation")
                if (
                    not isinstance(generation, dict)
                    or generation.get("format") != FORMAT_VERSION
                ):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"candidate row has the wrong format: {path}:{line_number}"
                    )
                global_index = generation.get("global_index")
                if (
                    isinstance(global_index, bool)
                    or not isinstance(global_index, int)
                    or global_index < base
                    or global_index >= base + int(
                        generation_manifest["effective_attempt_stride"]
                    )
                    or (
                        previous_global_index is not None
                        and global_index <= previous_global_index
                    )
                ):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"candidate global_index is outside its shard or not "
                        f"strictly increasing: {path}:{line_number}"
                    )
                previous_global_index = global_index
                row_complexity = generation.get("complexity")
                if isinstance(row_complexity, bool) or not isinstance(
                    row_complexity, int
                ):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        f"candidate complexity must be an integer: "
                        f"{path}:{line_number}"
                    )
                if not generation_manifest["complexity_policy"]["auto_complexity"]:
                    expected_tier = generation_manifest["complexity_policy"][
                        "requested_starting_tier"
                    ]
                    if row_complexity != expected_tier:
                        raise _GENERATION_MANIFEST.GenerationManifestError(
                            f"candidate complexity differs from the bound run tier: "
                            f"{path}:{line_number}"
                        )
                if _exact_replay:
                    replay_topics = (
                        generation_manifest["selected_template_topics"]
                        if generation_manifest["source"] == "template"
                        else None
                    )
                    try:
                        replayed = _build(
                            global_index,
                            replay_topics,
                            row_complexity,
                            generation_manifest["source"],
                            family_balance=generation_manifest["family_balance"],
                        )
                    except Exception as exc:
                        raise _GENERATION_MANIFEST.GenerationManifestError(
                            f"candidate replay failed at {path}:{line_number}: "
                            f"{exc}"
                        ) from exc
                    if _canonical_json(row) != _canonical_json(replayed):
                        raise _GENERATION_MANIFEST.GenerationManifestError(
                            f"candidate row differs from deterministic replay: "
                            f"{path}:{line_number}"
                        )
                current = next_item
        if marker_count > 1:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard has conflicting terminal markers: {path}"
            )
        if marker_exists[target_path.name] and not has_target_stop_marker(
            path,
            line_count,
            generation_manifest,
            _run_lease=_run_lease,
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"target-stop marker is malformed or bound to another run: "
                f"{target_path}"
            )
        if marker_exists[
            saturation_path.name
        ] and not has_structural_saturation_marker(
            path,
            line_count,
            generation_manifest,
            _run_lease=_run_lease,
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "structural-saturation marker is malformed or bound to another "
                f"run: {saturation_path}"
            )
        if line_count > per_file:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"candidate shard {path} has {line_count} rows, above per_file "
                f"{per_file}"
            )
        if not terminal and (line_count != per_file or marker_count):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"nonterminal candidate shard must have exactly {per_file} rows "
                f"and no terminal marker: {path}"
            )
        if (
            terminal
            and line_count < per_file
            and marker_count == 0
            and not allow_incomplete_terminal
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"short terminal candidate shard has no bound stop marker: {path}"
            )
        if malformed_terminal_tail and marker_count:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"malformed terminal shard cannot carry a stop marker: {path}"
            )
        if terminal and line_count == per_file and marker_count:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"full terminal candidate shard has an unexpected stop marker: {path}"
            )


def write_resume_markers(
        output_dir: Path,
        per_file: int,
        max_candidate_attempts: int = 0,
        *,
        _run_lease: Any = None) -> None:
    if _run_lease is not None:
        _GENERATION_MANIFEST.require_generation_run_lease(
            output_dir, _run_lease
        )
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    marker_values = (
        (output_dir / ".per_file", str(per_file)),
        (
            output_dir / ".attempt_stride",
            str(effective_attempt_stride(per_file, max_candidate_attempts)),
        ),
        (output_dir / ".format", FORMAT_VERSION),
    )
    if _run_lease is not None:
        for path, value in marker_values:
            _GENERATION_MANIFEST.leased_write_bytes_atomic(
                output_dir,
                _run_lease,
                path.name,
                value.encode("utf-8"),
                maximum_bytes=128,
                description="resume marker",
            )
        return
    for path, value in marker_values:
        descriptor = -1
        temp_path: Optional[str] = None
        try:
            descriptor, temp_path = tempfile.mkstemp(
                dir=output_dir,
                prefix=f".{path.name}.",
                suffix=".tmp",
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                descriptor = -1
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            temp_path = None
        except OSError as exc:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"cannot atomically write resume marker {path}: {exc}"
            ) from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
    try:
        directory_descriptor = os.open(
            output_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
    except OSError as exc:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"cannot open output directory for resume-marker sync: {exc}"
        ) from exc
    try:
        try:
            os.fsync(directory_descriptor)
        except OSError as exc:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                f"cannot sync resume markers in {output_dir}: {exc}"
            ) from exc
    finally:
        os.close(directory_descriptor)


def enforce_per_file_consistency(
        output_dir: Path,
        per_file: int,
        max_candidate_attempts: int = 0,
        *,
        _run_lease: Any = None) -> None:
    """Fail closed if a resume would duplicate global candidate indices."""
    if per_file <= 0:
        sys.exit("ERROR: --per-file must be positive")
    attempt_stride = effective_attempt_stride(per_file, max_candidate_attempts)
    if _run_lease is not None:
        names = set(
            _GENERATION_MANIFEST.leased_list_names(output_dir, _run_lease)
        )
        has_files = any(
            name.startswith(FILE_PREFIX) and name.endswith(FILE_SUFFIX)
            for name in names
        )

        def read_marker(name: str) -> Optional[str]:
            if name not in names:
                return None
            try:
                return _GENERATION_MANIFEST.leased_read_bytes(
                    output_dir,
                    _run_lease,
                    name,
                    maximum_bytes=128,
                    description="resume marker",
                ).decode("utf-8").strip()
            except (UnicodeError, _GENERATION_MANIFEST.GenerationManifestError):
                return ""

        stored_format = read_marker(".format")
        if stored_format is None and has_files:
            sys.exit(
                f"ERROR: {output_dir} has candidate files but no .format marker. "
                "Their response-binding schema cannot be proven; use a fresh output "
                "directory instead of resuming blindly."
            )
        if stored_format not in {None, FORMAT_VERSION} and has_files:
            sys.exit(
                f"ERROR: {output_dir} uses candidate format "
                f"{stored_format or '<unreadable>'}, but this generator writes "
                f"{FORMAT_VERSION}. Use a fresh output directory instead of mixing "
                "bound and unbound candidate rows."
            )
        stored_per_file_text = read_marker(".per_file")
        try:
            stored_per_file = (
                int(stored_per_file_text)
                if stored_per_file_text is not None
                else None
            )
        except ValueError:
            stored_per_file = None
        if ".per_file" in names and stored_per_file is None and has_files:
            sys.exit(
                f"ERROR: {output_dir} has an unreadable .per_file marker and "
                "candidate files; refusing to resume blindly."
            )
        if stored_per_file is not None and stored_per_file != per_file and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with --per-file "
                f"{stored_per_file}, but this run uses {per_file}. Resuming would "
                "duplicate global candidate indices."
            )
        if ".per_file" not in names and has_files:
            counts = candidate_line_counts(
                output_dir,
                per_file=per_file,
                _run_lease=_run_lease,
            )
            established, ok = infer_per_file(counts)
            if not ok or (established is not None and established != per_file):
                sys.exit(
                    f"ERROR: {output_dir} has candidate files without a matching "
                    ".per_file marker."
                )
        stored_stride_text = read_marker(".attempt_stride")
        try:
            stored_stride = (
                int(stored_stride_text) if stored_stride_text is not None else None
            )
        except ValueError:
            stored_stride = None
        if ".attempt_stride" in names and stored_stride is None and has_files:
            sys.exit(
                f"ERROR: {output_dir} has an unreadable .attempt_stride marker "
                "and candidate files; refusing to resume blindly."
            )
        if stored_stride is not None and stored_stride != attempt_stride and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with attempt stride "
                f"{stored_stride}, but this run would use {attempt_stride}. "
                "Resuming would skip or duplicate global candidate IDs."
            )
        if ".attempt_stride" not in names and has_files:
            sys.exit(
                f"ERROR: {output_dir} has candidate files but no .attempt_stride "
                "marker. Existing rows may have consumed skipped candidate attempts."
            )
        write_resume_markers(
            output_dir,
            per_file,
            max_candidate_attempts,
            _run_lease=_run_lease,
        )
        return
    if output_dir.exists() and not output_dir.is_dir():
        sys.exit(f"ERROR: {output_dir} exists but is not a directory")
    if not output_dir.exists():
        write_resume_markers(output_dir, per_file, max_candidate_attempts)
        return

    marker = output_dir / ".per_file"
    stride_marker = output_dir / ".attempt_stride"
    format_marker = output_dir / ".format"
    has_files = any(True for _ in iter_candidate_files(output_dir))
    if format_marker.exists():
        try:
            stored_format = format_marker.read_text(encoding="utf-8").strip()
        except OSError:
            stored_format = ""
        if stored_format != FORMAT_VERSION and has_files:
            sys.exit(
                f"ERROR: {output_dir} uses candidate format "
                f"{stored_format or '<unreadable>'}, but this generator writes "
                f"{FORMAT_VERSION}. Use a fresh output directory instead of "
                "mixing bound and unbound candidate rows."
            )
    elif has_files:
        sys.exit(
            f"ERROR: {output_dir} has candidate files but no .format marker. "
            "Their response-binding schema cannot be proven; use a fresh output "
            "directory instead of resuming blindly."
        )
    if marker.exists():
        stored: Optional[int]
        try:
            stored = int(marker.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            stored = None
        if stored is None and has_files:
            sys.exit(
                f"ERROR: {output_dir} has an unreadable .per_file marker and "
                "candidate files; refusing to resume blindly."
            )
        if stored is not None and stored != per_file and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with --per-file {stored}, "
                f"but this run uses {per_file}. Resuming would duplicate global "
                "candidate indices."
            )
    elif has_files:
        counts = candidate_line_counts(output_dir)
        established, ok = infer_per_file(counts)
        if not ok:
            sys.exit(
                f"ERROR: {output_dir} has inconsistent candidate line counts "
                f"({sorted(set(counts))}) and no .per_file marker."
            )
        if established is not None and established != per_file:
            sys.exit(
                f"ERROR: {output_dir} has candidate files but no .per_file "
                f"marker; existing files indicate --per-file {established}, "
                f"not {per_file}."
            )

    if stride_marker.exists():
        stored_stride: Optional[int]
        try:
            stored_stride = int(stride_marker.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            stored_stride = None
        if stored_stride is None and has_files:
            sys.exit(
                f"ERROR: {output_dir} has an unreadable .attempt_stride marker "
                "and candidate files; refusing to resume blindly."
            )
        if stored_stride is not None and stored_stride != attempt_stride and has_files:
            sys.exit(
                f"ERROR: {output_dir} was generated with attempt stride "
                f"{stored_stride}, but this run would use {attempt_stride}. "
                "Resuming would skip or duplicate global candidate IDs."
            )
    elif has_files:
        sys.exit(
            f"ERROR: {output_dir} has candidate files but no .attempt_stride "
            "marker. Existing rows may have consumed skipped candidate attempts, "
            "so the original global-index stride cannot be proven."
        )

    write_resume_markers(output_dir, per_file, max_candidate_attempts)


def clean_incomplete_files(
    output_dir: Path,
    per_file: int,
    generation_manifest: Optional[Mapping[str, Any]] = None,
    *,
    _run_lease: Any = None,
) -> None:
    """Remove stray temp files and an incomplete trailing JSONL file."""
    if _run_lease is not None:
        names = _GENERATION_MANIFEST.leased_list_names(
            output_dir, _run_lease
        )
        for name in names:
            if (
                name.startswith(f".{FILE_PREFIX}")
                and ".stage-" in name
                and name.endswith(".tmp")
            ) or (
                name.startswith(FILE_PREFIX)
                and name.endswith(FILE_SUFFIX + ".tmp")
            ):
                _GENERATION_MANIFEST.leased_unlink(
                    output_dir,
                    _run_lease,
                    name,
                    missing_ok=True,
                )
        indexed = list(
            iter_candidate_files(output_dir, _run_lease=_run_lease)
        )
        if not indexed:
            return
        _, last_path = indexed[-1]
        complete = False
        try:
            count = 0
            last_line = b""
            with _open_bounded_candidate_reader(
                last_path, per_file, _run_lease=_run_lease
            ) as handle:
                for count, last_line in _iter_bounded_candidate_lines(
                    handle, last_path, per_file
                ):
                    pass
            controlled_short = count < per_file and (
                has_target_stop_marker(
                    last_path,
                    count,
                    generation_manifest,
                    _run_lease=_run_lease,
                )
                or has_structural_saturation_marker(
                    last_path,
                    count,
                    generation_manifest,
                    _run_lease=_run_lease,
                )
            )
            complete = (
                count == per_file or controlled_short
            ) and (count == 0 or last_line.endswith(b"\n"))
            if complete and last_line.strip():
                json.loads(last_line.decode("utf-8"))
        except (
            OSError,
            UnicodeError,
            ValueError,
            _GENERATION_MANIFEST.GenerationManifestError,
        ):
            complete = False
        if not complete:
            _GENERATION_MANIFEST.leased_unlink(
                output_dir,
                _run_lease,
                last_path.name,
                missing_ok=True,
            )
            remove_target_stop_marker(last_path, _run_lease=_run_lease)
            remove_structural_saturation_marker(
                last_path, _run_lease=_run_lease
            )
            print(
                f"resume: removed incomplete {last_path}; it will be regenerated"
            )
        return
    if not output_dir.is_dir():
        return

    for path in output_dir.iterdir():
        if path.name.startswith(FILE_PREFIX) and path.name.endswith(
                FILE_SUFFIX + ".tmp"):
            try:
                path.unlink()
            except OSError:
                pass

    indexed = list(iter_candidate_files(output_dir))
    if not indexed:
        return

    _, last_path = indexed[-1]
    complete = False
    try:
        count = 0
        last_line = ""
        with last_path.open(encoding="utf-8") as fh:
            for line in fh:
                count += 1
                last_line = line
        controlled_short_file = count < per_file and (
            has_target_stop_marker(last_path, count, generation_manifest)
            or has_structural_saturation_marker(
                last_path, count, generation_manifest
            )
        )
        complete = (
            count == per_file
            or controlled_short_file
        ) and (count == 0 or last_line.endswith("\n"))
        if complete and last_line.strip():
            json.loads(last_line)
    except (OSError, ValueError):
        complete = False

    if not complete:
        try:
            last_path.unlink()
            remove_target_stop_marker(last_path)
            remove_structural_saturation_marker(last_path)
            print(f"resume: removed incomplete {last_path}; it will be regenerated")
        except OSError:
            pass


def output_size_mib(output_dir: Path, *, _run_lease: Any = None) -> float:
    """Return current output directory size in MiB."""
    if _run_lease is not None:
        total = 0
        for name in _GENERATION_MANIFEST.leased_list_names(
            output_dir, _run_lease
        ):
            try:
                info = _GENERATION_MANIFEST.leased_regular_stat(
                    output_dir,
                    _run_lease,
                    name,
                    description="generation output artifact",
                )
            except _GENERATION_MANIFEST.GenerationManifestError:
                continue
            total += info.st_size
        return total / (1024 * 1024)
    if not output_dir.is_dir():
        return 0.0
    total = 0
    for root, _, files in os.walk(output_dir):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total / (1024 * 1024)


def estimate_candidates_file_mib(file_index: int, per_file: int,
                                 topics: Optional[Sequence[str]],
                                 complexity: int, source: str = "template",
                                 family_balance: str = "topic",
                                 max_candidate_attempts: int = 0) -> float:
    """Estimate one JSONL output file size without materializing it."""
    if per_file <= 0:
        return 0.0
    if max_candidate_attempts <= 0:
        max_candidate_attempts = max(per_file * 100, per_file + 100)
    base = (file_index - 1) * effective_attempt_stride(
        per_file,
        max_candidate_attempts,
    )
    offsets = sorted({0, per_file // 2, per_file - 1})
    sizes = []
    for offset in offsets:
        sample = _build(base + offset, topics, complexity, source,
                        family_balance=family_balance)
        sizes.append(len(json.dumps(sample, ensure_ascii=True).encode("utf-8")) + 1)
    return (sum(sizes) / len(sizes) * per_file) / (1024 * 1024)


def validate_explicit_dupe_roots(
    roots: Sequence[Path],
    *,
    active_output_dir: Optional[Path] = None,
) -> List[Path]:
    """Require each operator-supplied duplicate root to be real and useful."""
    validated: List[Path] = []
    active_resolved = (
        active_output_dir.resolve()
        if active_output_dir is not None else None
    )
    for root in roots:
        if not root.exists():
            raise SystemExit(
                f"ERROR: --dupe-root {root} does not exist; refusing to "
                "silently generate without the requested duplicate corpus."
            )
        resolved = root.resolve()
        if active_resolved is not None and (
            resolved == active_resolved
            or resolved.is_relative_to(active_resolved)
            or active_resolved.is_relative_to(resolved)
        ):
            raise SystemExit(
                f"ERROR: --dupe-root {root} overlaps active output "
                f"{active_output_dir}; external dedupe state must exclude "
                "active candidate shards."
            )
        matches = list(iter_candidate_files_recursive(root))
        if not matches:
            detail = (
                "is not named like an English candidate JSONL file"
                if root.is_file()
                else "contains no English candidate JSONL files"
            )
            raise SystemExit(f"ERROR: --dupe-root {root} {detail}.")
        validated.append(root)
    return validated


def select_topics(topic_index: int, topic_filter: Optional[str]) -> List[str]:
    """Select all topics, a single topic, or a filtered subset."""
    topics = get_all_topics()
    if topic_filter:
        needle = topic_filter.casefold()
        topics = [topic for topic in topics if needle in topic.casefold()]
    if topic_index >= 0:
        if topic_index >= len(topics):
            raise SystemExit(
                f"ERROR: --topic-index {topic_index} is out of range for "
                f"{len(topics)} selected topic(s)."
            )
        topics = [topics[topic_index]]
    if not topics:
        raise SystemExit("ERROR: no topics selected")
    return topics


def validate_generation_root_for_admission_snapshot(
    output_dir: Path,
    *,
    external_dupe_roots: Sequence[Path] = (),
    _run_lease: Any,
) -> _ValidatedGenerationRoot:
    """Validate one root and return its exact immutable admission snapshot.

    Admission must not turn an arbitrary collection of individually plausible
    rows into current v2 verified data.  This gate rebinds the root to current
    generator bytes and policy, snapshots and hashes every canonical shard from
    one leased read, and reconstructs the proposal scheduler and terminal marker
    over those exact bytes.  The caller must consume the returned rows under the
    same live lease; it must never reopen the mutable path as admission input.
    """
    _GENERATION_MANIFEST.require_generation_run_lease(
        output_dir, _run_lease
    )
    _reset_generation_runtime_for_run()
    manifest = _GENERATION_MANIFEST.read_generation_manifest(
        output_dir, lease=_run_lease
    )
    set_dedup_mode(str(manifest["dedup_mode"]))
    per_file = int(manifest["per_file"])

    external_seen, external_max_complexity = load_external_skeleton_snapshot(
        external_dupe_roots,
        output_dir,
        dedup_mode=str(manifest["dedup_mode"]),
        _run_lease=_run_lease,
    )
    external_state = _GENERATION_MANIFEST.build_external_dupe_state(
        sorted(external_seen), max_complexity=external_max_complexity
    )
    if external_state != manifest["external_dupe_state"]:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "admission duplicate roots do not reproduce the manifest-bound "
            "external novelty state"
        )

    selected_topics = (
        manifest["selected_template_topics"]
        if manifest["source"] == "template"
        else None
    )
    current_manifest = build_generation_run_manifest(
        source=str(manifest["source"]),
        family_balance=str(manifest["family_balance"]),
        dedup_mode=str(manifest["dedup_mode"]),
        topics=selected_topics,
        require_citation=bool(manifest["require_citation"]),
        per_file=per_file,
        # The manifest deliberately binds the effective stride rather than the
        # spelling (default versus explicit) of this option.
        max_candidate_attempts=int(manifest["effective_attempt_stride"]),
        complexity_policy=manifest["complexity_policy"],
        target_unique_skeletons=int(manifest["target_unique_skeletons"]),
        external_dupe_state=external_state,
    )
    if current_manifest != manifest:
        changed = sorted(
            key for key in current_manifest
            if current_manifest.get(key) != manifest.get(key)
        )
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "candidate root no longer matches current generator sources or "
            f"policy ({', '.join(changed) or '<unknown>'})"
        )

    paths = list(iter_candidate_files(output_dir, _run_lease=_run_lease))
    snapshots = tuple(
        _snapshot_candidate_shard(
            index,
            path,
            per_file,
            _run_lease=_run_lease,
        )
        for index, path in paths
    )
    snapshot_map = {snapshot.path: snapshot for snapshot in snapshots}
    validate_candidate_shard_topology(
        output_dir,
        per_file,
        manifest,
        _run_lease=_run_lease,
        _candidate_snapshots=snapshot_map,
        # Scheduler replay below is the sole deterministic replay authority;
        # topology still validates every layout/metadata/marker invariant.
        _exact_replay=False,
    )
    root_nonce = object()
    admission_attestations: Dict[
        Path, List[_ValidatedCandidateRow]
    ] = {}
    tracker = _replay_generation_tracker(
        output_dir,
        manifest,
        external_seen=external_seen,
        external_max_complexity=external_max_complexity,
        paths=paths,
        run_lease=_run_lease,
        candidate_snapshots=snapshot_map,
        admission_attestations=admission_attestations,
        admission_root_nonce=root_nonce,
    )

    if manifest["complexity_policy"]["auto_complexity"]:
        state = _GENERATION_MANIFEST.read_auto_complexity_state(
            output_dir, manifest, lease=_run_lease
        )
        if state["pending"] is not None:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "candidate root has an uncommitted auto-complexity shard; "
                "resume generation before admission"
            )
        committed = state["committed"]
        if int(committed["shard_count"]) != len(paths):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity state shard count differs from candidate root"
            )
        if committed["scheduler"] != auto_complexity_scheduler_snapshot(
            tracker
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity state differs from deterministic admission replay"
            )
        if committed["candidate_chain_sha256"] != _auto_candidate_chain(
            paths, manifest, _run_lease=_run_lease
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity candidate chain differs during admission"
            )
        if int(committed["scheduler"]["attempts_committed"]) != (
            _observed_auto_attempts(
                paths, manifest, _run_lease=_run_lease
            )
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity proposal count differs during admission"
            )

    validated_shards: List[_ValidatedCandidateShard] = []
    for snapshot in snapshots:
        rows = tuple(admission_attestations.get(snapshot.path, ()))
        if len(rows) != len(snapshot.rows):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "admission replay did not attest every immutable candidate row: "
                f"{snapshot.path}"
            )
        validated_shards.append(
            _ValidatedCandidateShard(
                index=snapshot.index,
                path=snapshot.path,
                sha256=snapshot.sha256,
                size=snapshot.size,
                rows=rows,
                root_nonce=root_nonce,
                token=_VALIDATED_ADMISSION_TOKEN,
            )
        )
    return _ValidatedGenerationRoot(
        output_dir=output_dir,
        manifest_json=_canonical_json(manifest),
        shards=tuple(validated_shards),
        lease=_run_lease,
        nonce=root_nonce,
        token=_VALIDATED_ADMISSION_TOKEN,
    )


def validate_generation_root_for_admission(
    output_dir: Path,
    *,
    external_dupe_roots: Sequence[Path] = (),
    _run_lease: Any,
) -> Tuple[Dict[str, Any], List[Tuple[int, Path]]]:
    """Compatibility wrapper returning the validated manifest and paths."""
    validated = validate_generation_root_for_admission_snapshot(
        output_dir,
        external_dupe_roots=external_dupe_roots,
        _run_lease=_run_lease,
    )
    manifest = _validated_generation_manifest(
        validated, _run_lease=_run_lease
    )
    return manifest, [
        (shard.index, shard.path) for shard in validated.shards
    ]


def write_candidates_file(output_dir: Path, file_index: int, per_file: int,
                          topics: Optional[Sequence[str]] = None,
                          complexity: int = 0,
                          require_citation: bool = True,
                          skeleton_tracker: Optional[Dict[str, Any]] = None,
                          target_unique_skeletons: int = 0,
                          source: str = "template",
                          family_balance: str = "topic",
                          max_candidate_attempts: int = 0,
                          generation_manifest: Optional[Mapping[str, Any]] = None,
                          _run_lease: Any = None,
                          _continuous_run: bool = False,
                          _runtime_prepared: bool = False,
                          _auto_state_holder: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Write one candidate JSONL file atomically and under a bound run."""
    if per_file <= 0:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "per_file must be positive"
        )
    if 0 < max_candidate_attempts < per_file:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "explicit max_candidate_attempts must be at least per_file"
        )
    if target_unique_skeletons > 0 and skeleton_tracker is None:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "target_unique_skeletons requires a skeleton_tracker"
        )
    if (
        not _continuous_run
        and skeleton_tracker is not None
        and bool(skeleton_tracker.get("enabled", False))
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "direct auto-complexity trackers require the transactional "
            "continuous-run state path; use the generator CLI instead"
        )
    if max_candidate_attempts <= 0:
        max_candidate_attempts = max(per_file * 100, per_file + 100)
    if _run_lease is None:
        with _GENERATION_MANIFEST.generation_run_lock(
            output_dir, blocking=False
        ) as lease:
            _reset_generation_runtime_for_run()
            return write_candidates_file(
                output_dir,
                file_index,
                per_file,
                topics=topics,
                complexity=complexity,
                require_citation=require_citation,
                skeleton_tracker=skeleton_tracker,
                target_unique_skeletons=target_unique_skeletons,
                source=source,
                family_balance=family_balance,
                max_candidate_attempts=max_candidate_attempts,
                generation_manifest=generation_manifest,
                _run_lease=lease,
                _continuous_run=_continuous_run,
                _runtime_prepared=True,
                _auto_state_holder=_auto_state_holder,
            )
    if not _continuous_run and not _runtime_prepared:
        _reset_generation_runtime_for_run()
    _GENERATION_MANIFEST.require_generation_run_lease(output_dir, _run_lease)
    if not _continuous_run:
        _GENERATION_MANIFEST.repair_interrupted_candidate_publications(
            output_dir, _run_lease
        )
    active_output = _GENERATION_MANIFEST.has_active_candidate_output(
        output_dir, lease=_run_lease
    )
    manifest_was_supplied = generation_manifest is not None
    if skeleton_tracker is not None and not _continuous_run:
        window = skeleton_tracker.get("window")
        proposal_counts = skeleton_tracker.get("proposal_counts", {})
        active_counts = skeleton_tracker.get("counts", {})
        if (
            window is None
            or len(window) != 0
            or bool(proposal_counts)
            or bool(active_counts)
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "direct skeleton_tracker must have empty window, proposal, "
                "and active-count state"
            )
    if active_output and not _continuous_run and skeleton_tracker is not None:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "direct resume with a mutable skeleton_tracker is unsupported; "
            "use the manifest-bound CLI run"
        )
    if (
        manifest_was_supplied
        and not _continuous_run
        and skeleton_tracker is not None
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "direct writes with an explicit generation_manifest cannot accept "
            "a mutable skeleton_tracker"
        )
    if generation_manifest is None:
        if active_output:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "direct candidate resume requires the original explicit "
                "generation_manifest"
            )
        generation_manifest = _direct_write_generation_manifest(
            source=source,
            family_balance=family_balance,
            topics=topics,
            require_citation=require_citation,
            per_file=per_file,
            max_candidate_attempts=max_candidate_attempts,
            complexity=complexity,
            skeleton_tracker=skeleton_tracker,
            target_unique_skeletons=target_unique_skeletons,
        )
    validated_manifest = _GENERATION_MANIFEST.validate_generation_manifest(
        dict(generation_manifest)
    )
    set_dedup_mode(str(validated_manifest["dedup_mode"]))
    if not _continuous_run and skeleton_tracker is None:
        actual_direct_manifest = _direct_write_generation_manifest(
            source=source,
            family_balance=family_balance,
            topics=topics,
            require_citation=require_citation,
            per_file=per_file,
            max_candidate_attempts=max_candidate_attempts,
            complexity=complexity,
            skeleton_tracker=None,
            target_unique_skeletons=target_unique_skeletons,
        )
        if actual_direct_manifest != validated_manifest:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "direct writer runtime inputs do not match the explicit "
                "generation_manifest"
            )
    current_manifest = build_generation_run_manifest(
        source=source,
        family_balance=family_balance,
        dedup_mode=str(validated_manifest["dedup_mode"]),
        topics=topics,
        require_citation=require_citation,
        per_file=per_file,
        max_candidate_attempts=max_candidate_attempts,
        complexity_policy=validated_manifest["complexity_policy"],
        target_unique_skeletons=max(0, target_unique_skeletons),
        external_dupe_state=validated_manifest["external_dupe_state"],
    )
    if current_manifest != validated_manifest:
        changed = sorted(
            key for key in current_manifest
            if current_manifest.get(key) != validated_manifest.get(key)
        )
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "writer inputs or current generator sources do not match the "
            f"generation manifest ({', '.join(changed)})"
        )
    _GENERATION_MANIFEST.ensure_generation_manifest(
        output_dir, validated_manifest, lease=_run_lease
    )
    if (
        active_output
        and validated_manifest["complexity_policy"]["auto_complexity"]
        and not _continuous_run
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "exact resume with auto_complexity is unsupported because the "
            "duplicate-attempt window is not persisted"
        )
    if (
        _continuous_run
        and validated_manifest["complexity_policy"]["auto_complexity"]
        and (
            skeleton_tracker is None
            or _auto_state_holder is None
            or "state" not in _auto_state_holder
        )
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "continuous auto-complexity writes require transactional scheduler state"
        )
    if active_output and not _continuous_run:
        validate_candidate_shard_topology(
            output_dir,
            per_file,
            validated_manifest,
            allow_incomplete_terminal=True,
            _run_lease=_run_lease,
        )
        clean_incomplete_files(
            output_dir,
            per_file,
            validated_manifest,
            _run_lease=_run_lease,
        )
        validate_candidate_shard_topology(
            output_dir,
            per_file,
            validated_manifest,
            _run_lease=_run_lease,
        )
        if latest_structural_saturation(
            output_dir,
            validated_manifest,
            _run_lease=_run_lease,
        ) is not None:
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "cannot append after a terminal structural-saturation shard"
            )
    # Public callers use this helper directly as well as through main; enforce
    # the legacy markers only after the run manifest has admitted the root.
    enforce_per_file_consistency(
        output_dir,
        per_file,
        max_candidate_attempts,
        _run_lease=_run_lease,
    )
    if source == "families":
        complexity = _canonical_family_complexity(complexity)
        if skeleton_tracker is not None:
            skeleton_tracker["complexity"] = _canonical_family_complexity(
                skeleton_tracker["complexity"]
            )
            skeleton_tracker["max_complexity"] = _canonical_family_complexity(
                skeleton_tracker["max_complexity"]
            )
    if skeleton_tracker is None:
        existing_paths = list(
            iter_candidate_files(output_dir, _run_lease=_run_lease)
        )
        if existing_paths:
            # Direct resume has no caller-owned mutable tracker. Reconstruct
            # every accepted/rejected transition so the next writer and the
            # admission replay begin from the identical structural window.
            skeleton_tracker = _replay_generation_tracker(
                output_dir,
                validated_manifest,
                external_seen=(),
                external_max_complexity=0,
                paths=existing_paths,
                run_lease=_run_lease,
            )
        else:
            policy = validated_manifest["complexity_policy"]
            skeleton_tracker = make_skeleton_tracker(
                complexity=int(policy["requested_starting_tier"]),
                max_complexity=int(policy["max_tier"]),
                window_size=int(policy["novelty_window"]),
                threshold=float(policy["novelty_threshold"]),
                dedup_mode=str(validated_manifest["dedup_mode"]),
                enabled=bool(policy["auto_complexity"]),
            )
    next_index = get_next_index(output_dir, _run_lease=_run_lease)
    if file_index != next_index:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"file_index must be the next contiguous shard {next_index}, got "
            f"{file_index}"
        )
    path = output_dir / f"{FILE_PREFIX}{file_index:04d}{FILE_SUFFIX}"
    if _GENERATION_MANIFEST.leased_entry_exists(
        output_dir, _run_lease, path.name
    ):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            f"refusing to overwrite existing candidate shard {path}"
        )
    staging = _GENERATION_MANIFEST.create_leased_staging_file(
        output_dir, _run_lease, path.name
    )
    base = (file_index - 1) * effective_attempt_stride(
        per_file,
        max_candidate_attempts,
    )
    start_complexity = (
        skeleton_tracker["complexity"] if skeleton_tracker is not None
        else max(0, complexity)
    )
    stats = {
        "written": 0,
        "rejected": 0,
        "duplicates": 0,
        "duplicate_existing": 0,
        "new_skeletons": 0,
        "complexity_start": start_complexity,
        "complexity_end": start_complexity,
        "structural_n_eff_start": (
            inverse_simpson(skeleton_tracker["structural_counts"])
            if skeleton_tracker is not None else 0.0
        ),
        "structural_n_eff": 0.0,
        "structural_samples": 0,
        "unique_structures": 0,
        "proposal_structural_n_eff": 0.0,
        "proposal_samples": 0,
        "proposal_structures": 0,
        "attempts": 0,
        "structural_saturated": False,
        "saturation_reason": None,
    }
    seen: set[str] = set()
    local_structure_counts: Counter[str] = Counter()
    local_proposal_counts: Counter[str] = Counter()
    attempts = 0
    target_stop = False
    structural_saturated = False
    generation_complete = False
    try:
        with os.fdopen(
            os.dup(staging.descriptor), "w", encoding="utf-8"
        ) as fh:
            offset = 0
            while stats["written"] < per_file:
                if attempts >= max_candidate_attempts:
                    if skeleton_tracker is None:
                        raise RuntimeError(
                            f"stopped after {attempts} candidate attempts while "
                            f"writing {path}: wrote {stats['written']}/{per_file}; "
                            f"duplicates={stats['duplicates']} "
                            f"rejected={stats['rejected']}"
                        )
                    structural_saturated = True
                    stats["saturation_reason"] = "max_candidate_attempts"
                    break
                attempts += 1
                cx = (
                    skeleton_tracker["complexity"]
                    if skeleton_tracker is not None
                    else complexity
                )
                sample = _build(
                    base + offset,
                    topics,
                    cx,
                    source,
                    family_balance=family_balance,
                )
                offset += 1
                ok, errors = validate_candidate(
                    sample, require_citation=require_citation
                )
                if not ok:
                    stats["rejected"] += 1
                    raise RuntimeError(
                        f"candidate {base + offset} failed local validation: "
                        + "; ".join(errors)
                    )
                structure = sample_skeleton(sample)
                skeleton = novelty_key(
                    sample,
                    dedup_mode=str(validated_manifest["dedup_mode"]),
                    structural_key=structure,
                )
                novelty_proposal_distribution = (
                    skeleton_tracker["proposal_counts"]
                    if skeleton_tracker is not None
                    else local_proposal_counts
                )
                novelty_proposal_distribution[skeleton] += 1
                structural_proposal_distribution = (
                    skeleton_tracker["proposal_structural_counts"]
                    if skeleton_tracker is not None
                    else local_proposal_counts
                )
                if structural_proposal_distribution is not (
                    novelty_proposal_distribution
                ):
                    structural_proposal_distribution[structure] += 1
                fingerprint = sample["fingerprint"]
                if fingerprint in seen:
                    stats["duplicates"] += 1
                    continue
                if skeleton_tracker is not None:
                    if skeleton in skeleton_tracker["seen"]:
                        stats["duplicate_existing"] += 1
                        skeleton_tracker["window"].append(0)
                        if len(skeleton_tracker["window"]) >= skeleton_tracker["window_size"]:
                            rate = (
                                sum(skeleton_tracker["window"])
                                / len(skeleton_tracker["window"])
                            )
                            if (
                                skeleton_tracker["enabled"]
                                and rate < skeleton_tracker["threshold"]
                                and skeleton_tracker["complexity"]
                                < skeleton_tracker["max_complexity"]
                            ):
                                skeleton_tracker["complexity"] += 1
                                skeleton_tracker["window"].clear()
                                print(
                                    f"auto-complexity: new-skeleton rate {rate:.4f} < "
                                    f"{skeleton_tracker['threshold']} -> complexity "
                                    f"{skeleton_tracker['complexity']} "
                                    f"({len(skeleton_tracker['seen'])} distinct skeletons so far)"
                                )
                            # A low but non-zero novelty rate is not structural
                            # exhaustion.  In the real family schedule the old
                            # threshold-only branch stopped just 55 proposals
                            # before another structure.  Only a complete window
                            # with zero novel keys may become a terminal result;
                            # the rate threshold remains an auto-tier selector.
                            elif _zero_novelty_window_exhausted(
                                skeleton_tracker
                            ):
                                structural_saturated = True
                                stats["saturation_reason"] = (
                                    "zero_novelty_window_exhausted"
                                )
                                break
                        continue
                seen.add(fingerprint)
                if skeleton_tracker is not None:
                    record_skeleton(sample, skeleton_tracker, stats)
                else:
                    local_structure_counts[structure] += 1
                encoded_row = json.dumps(
                    sample, ensure_ascii=True, sort_keys=True
                ) + "\n"
                if len(encoded_row.encode("utf-8")) > (
                    _GENERATION_MANIFEST.MAX_CANDIDATE_ROW_BYTES
                ):
                    raise _GENERATION_MANIFEST.GenerationManifestError(
                        "generated candidate row exceeds the hard byte limit"
                    )
                fh.write(encoded_row)
                stats["written"] += 1
                if (
                    target_unique_skeletons > 0
                    and skeleton_tracker is not None
                    and len(skeleton_tracker["seen"])
                    >= target_unique_skeletons
                ):
                    target_stop = stats["written"] < per_file
                    break
            fh.flush()
            os.fsync(fh.fileno())
        _GENERATION_MANIFEST.validate_leased_staging_file(
            output_dir,
            staging,
            maximum_bytes=_candidate_shard_byte_limit(per_file),
        )
        generation_complete = True
    finally:
        if not generation_complete:
            _GENERATION_MANIFEST.close_leased_staging_file(
                staging, remove=True
            )

    if skeleton_tracker is not None:
        stats["complexity_end"] = skeleton_tracker["complexity"]
        distribution = skeleton_tracker["structural_counts"]
    else:
        distribution = local_structure_counts
    stats["structural_n_eff"] = inverse_simpson(distribution)
    stats["structural_samples"] = sum(distribution.values())
    stats["unique_structures"] = len(distribution)
    proposal_distribution = (
        skeleton_tracker["proposal_structural_counts"]
        if skeleton_tracker is not None else local_proposal_counts
    )
    stats["proposal_structural_n_eff"] = inverse_simpson(proposal_distribution)
    stats["proposal_samples"] = sum(proposal_distribution.values())
    stats["proposal_structures"] = len(proposal_distribution)
    stats["attempts"] = attempts
    stats["structural_saturated"] = structural_saturated
    terminal_payload: Optional[Dict[str, Any]] = None
    terminal_path: Optional[Path] = None
    if target_stop:
        terminal_payload = _target_stop_payload(
            line_count=stats["written"],
            target_unique_skeletons=target_unique_skeletons,
            generation_manifest=validated_manifest,
        )
        terminal_path = target_stop_marker(path)
    elif structural_saturated:
        terminal_payload = _structural_saturation_payload(
            line_count=stats["written"],
            stats=stats,
            generation_manifest=validated_manifest,
        )
        terminal_path = structural_saturation_marker(path)

    if (
        _continuous_run
        and validated_manifest["complexity_policy"]["auto_complexity"]
    ):
        assert skeleton_tracker is not None
        assert _auto_state_holder is not None
        shard_sha256, shard_size = _GENERATION_MANIFEST.leased_staging_sha256(
            output_dir,
            staging,
            maximum_bytes=_candidate_shard_byte_limit(per_file),
        )
        shard_record = {
            "name": path.name,
            "sha256": shard_sha256,
            "size": shard_size,
            "line_count": stats["written"],
        }
        marker_record: Optional[Dict[str, Any]] = None
        if terminal_payload is not None and terminal_path is not None:
            marker_bytes = _canonical_json_line(terminal_payload)
            marker_record = {
                "name": terminal_path.name,
                "sha256": hashlib.sha256(marker_bytes).hexdigest(),
                "payload": terminal_payload,
            }
        pending_state = _GENERATION_MANIFEST.prepare_auto_complexity_pending_state(
            _auto_state_holder["state"],
            validated_manifest,
            file_index=file_index,
            staging_name=staging.name,
            shard=shard_record,
            terminal_marker=marker_record,
            scheduler=auto_complexity_scheduler_snapshot(skeleton_tracker),
        )
        try:
            _GENERATION_MANIFEST.write_auto_complexity_state_atomic(
                output_dir,
                pending_state,
                validated_manifest,
                lease=_run_lease,
            )
        except BaseException:
            _GENERATION_MANIFEST.close_leased_staging_file(
                staging, remove=True
            )
            raise
        try:
            _publish_auto_candidate_shard(
                staging, path, run_lease=_run_lease
            )
            if terminal_payload is not None and terminal_path is not None:
                _write_durable_bytes_atomic(
                    terminal_path,
                    _canonical_json_line(terminal_payload),
                    run_lease=_run_lease,
                )
            committed_state = (
                _GENERATION_MANIFEST.commit_auto_complexity_pending_state(
                    pending_state, validated_manifest
                )
            )
            _GENERATION_MANIFEST.write_auto_complexity_state_atomic(
                output_dir,
                committed_state,
                validated_manifest,
                lease=_run_lease,
            )
            _auto_state_holder["state"] = committed_state
        finally:
            _GENERATION_MANIFEST.close_leased_staging_file(
                staging, remove=False
            )
    else:
        try:
            _publish_auto_candidate_shard(
                staging, path, run_lease=_run_lease
            )
            if target_stop:
                write_target_stop_marker(
                    path,
                    line_count=stats["written"],
                    target_unique_skeletons=target_unique_skeletons,
                    generation_manifest=validated_manifest,
                    _run_lease=_run_lease,
                )
                remove_structural_saturation_marker(
                    path, _run_lease=_run_lease
                )
            elif structural_saturated:
                remove_target_stop_marker(path, _run_lease=_run_lease)
                write_structural_saturation_marker(
                    path,
                    line_count=stats["written"],
                    stats=stats,
                    generation_manifest=validated_manifest,
                    _run_lease=_run_lease,
                )
            else:
                remove_target_stop_marker(path, _run_lease=_run_lease)
                remove_structural_saturation_marker(
                    path, _run_lease=_run_lease
                )
        finally:
            _GENERATION_MANIFEST.close_leased_staging_file(
                staging, remove=True
            )
    return path, stats


def _run_generation(args: argparse.Namespace, run_lease: Any) -> int:
    """Execute one fully locked, manifest-bound CLI generation run."""
    _reset_generation_runtime_for_run()
    output_dir = Path(args.out)
    per_file = args.per_file
    if per_file <= 0:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "--per-file must be positive"
        )
    if 0 < args.max_candidate_attempts < per_file:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "explicit --max-candidate-attempts must be at least --per-file"
        )
    if per_file > _GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "--per-file exceeds the hard row ceiling of "
            f"{_GENERATION_MANIFEST.MAX_CANDIDATES_PER_SHARD}"
        )
    attempt_stride = effective_attempt_stride(
        per_file, args.max_candidate_attempts
    )
    if attempt_stride > _GENERATION_MANIFEST.MAX_ATTEMPTS_PER_SHARD:
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "effective --max-candidate-attempts exceeds the hard per-shard "
            f"ceiling of {_GENERATION_MANIFEST.MAX_ATTEMPTS_PER_SHARD}"
        )
    if not (1 <= args.complexity_window <= _GENERATION_MANIFEST.MAX_NOVELTY_WINDOW):
        raise _GENERATION_MANIFEST.GenerationManifestError(
            "--complexity-window must be between 1 and "
            f"{_GENERATION_MANIFEST.MAX_NOVELTY_WINDOW}"
        )
    source = args.source
    target_unique_skeletons = max(0, args.target_unique_skeletons)
    require_citation = not args.allow_markerless_thought
    if source == "families":
        if args.topic_index >= 0 or args.topic_filter:
            print(
                "note: --topic-index/--topic-filter are ignored for --source "
                "families (families carry their own topic)."
            )
        topics = None
        print(
            "english-candidates source=families "
            f"({len(_load_families())} families registered)"
        )
    else:
        topics = select_topics(args.topic_index, args.topic_filter or None)

    _GENERATION_MANIFEST.repair_interrupted_candidate_publications(
        output_dir, run_lease
    )
    explicit_dupe_roots = validate_explicit_dupe_roots(
        [Path(path) for path in args.dupe_root],
        active_output_dir=output_dir,
    )
    # Snapshot external state exactly once.  Generation consumes this same
    # in-memory set; it never rescans paths after the manifest is admitted.
    external_seen, external_max_complexity = load_external_skeleton_snapshot(
        explicit_dupe_roots,
        output_dir,
        dedup_mode=args.dedup,
        _run_lease=run_lease,
    )
    external_dupe_state = _GENERATION_MANIFEST.build_external_dupe_state(
        sorted(external_seen), max_complexity=external_max_complexity
    )
    complexity_policy = _GENERATION_MANIFEST.build_complexity_policy(
        source=source,
        requested_starting_tier=args.complexity,
        auto_complexity=args.auto_complexity,
        max_tier=args.max_complexity,
        novelty_window=args.complexity_window,
        novelty_threshold=args.complexity_threshold,
    )
    generation_manifest = build_generation_run_manifest(
        source=source,
        family_balance=args.family_balance,
        dedup_mode=args.dedup,
        topics=topics,
        require_citation=require_citation,
        per_file=per_file,
        max_candidate_attempts=args.max_candidate_attempts,
        complexity_policy=complexity_policy,
        target_unique_skeletons=target_unique_skeletons,
        external_dupe_state=external_dupe_state,
    )
    _GENERATION_MANIFEST.ensure_generation_manifest(
        output_dir, generation_manifest, lease=run_lease
    )
    validate_candidate_shard_topology(
        output_dir,
        per_file,
        generation_manifest,
        allow_incomplete_terminal=True,
        _run_lease=run_lease,
    )
    auto_state: Optional[Dict[str, Any]] = None
    replayed_auto_tracker: Optional[Dict[str, Any]] = None
    recovered_auto_commits = 0
    if complexity_policy["auto_complexity"] and (
        _GENERATION_MANIFEST.leased_entry_exists(
            output_dir,
            run_lease,
            _GENERATION_MANIFEST.AUTO_COMPLEXITY_STATE_FILENAME,
        )
        or _GENERATION_MANIFEST.has_active_candidate_output(
            output_dir, lease=run_lease
        )
    ):
        (
            auto_state,
            replayed_auto_tracker,
            recovered_auto_commits,
        ) = _reconcile_auto_complexity_state(
            output_dir,
            generation_manifest,
            run_lease=run_lease,
            external_seen=external_seen,
            external_max_complexity=external_max_complexity,
        )
    enforce_per_file_consistency(
        output_dir,
        per_file,
        args.max_candidate_attempts,
        _run_lease=run_lease,
    )
    clean_incomplete_files(
        output_dir,
        per_file,
        generation_manifest,
        _run_lease=run_lease,
    )
    validate_candidate_shard_topology(
        output_dir,
        per_file,
        generation_manifest,
        _run_lease=run_lease,
    )
    static_replayed_tracker: Optional[Dict[str, Any]] = None
    if not complexity_policy["auto_complexity"]:
        static_replayed_tracker = _replay_generation_tracker(
            output_dir,
            generation_manifest,
            external_seen=external_seen,
            external_max_complexity=external_max_complexity,
            run_lease=run_lease,
        )

    active_novelty_counts, active_max_complexity = load_skeleton_distribution(
        output_dir,
        dedup_mode=args.dedup,
        per_file=per_file,
        _run_lease=run_lease,
    )
    active_structural_counts = (
        active_novelty_counts
        if args.dedup == "structural"
        else load_skeleton_distribution(
            output_dir,
            dedup_mode="structural",
            per_file=per_file,
            _run_lease=run_lease,
        )[0]
    )
    seen_novelty_keys = set(active_novelty_counts)
    seen_novelty_keys.update(external_seen)
    max_seen_complexity = max(
        active_max_complexity, external_max_complexity
    )
    complexity = complexity_policy["requested_starting_tier"]
    if complexity_policy["auto_complexity"]:
        complexity = max(complexity, max_seen_complexity)
        if source == "families":
            complexity = _canonical_family_complexity(complexity)
    if complexity_policy["auto_complexity"] and auto_state is not None:
        if replayed_auto_tracker is None:  # pragma: no cover - guarded above
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity resume did not reconstruct scheduler state"
            )
        tracker = replayed_auto_tracker
        replayed_scheduler = auto_complexity_scheduler_snapshot(tracker)
        persisted_scheduler = auto_state["committed"]["scheduler"]
        if replayed_scheduler != persisted_scheduler:
            changed = sorted(
                field for field in replayed_scheduler
                if replayed_scheduler.get(field) != persisted_scheduler.get(field)
            )
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity scheduler state differs from deterministic "
                f"proposal replay ({', '.join(changed) or '<unknown>'})"
            )
        if (
            Counter(tracker["counts"]) != active_novelty_counts
            or Counter(tracker["structural_counts"])
            != active_structural_counts
            or set(tracker["seen"]) != seen_novelty_keys
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "auto-complexity replay disagrees with reconstructed active output"
            )
    elif static_replayed_tracker is not None:
        tracker = static_replayed_tracker
        if (
            Counter(tracker["counts"]) != active_novelty_counts
            or Counter(tracker["structural_counts"])
            != active_structural_counts
            or set(tracker["seen"]) != seen_novelty_keys
        ):
            raise _GENERATION_MANIFEST.GenerationManifestError(
                "static scheduler replay disagrees with reconstructed output"
            )
    else:
        tracker = make_skeleton_tracker(
            complexity=complexity,
            max_complexity=complexity_policy["max_tier"],
            window_size=complexity_policy["novelty_window"],
            threshold=complexity_policy["novelty_threshold"],
            seen=seen_novelty_keys,
            counts=active_novelty_counts,
            structural_counts=active_structural_counts,
            dedup_mode=args.dedup,
            enabled=complexity_policy["auto_complexity"],
        )
        if complexity_policy["auto_complexity"]:
            auto_state = _GENERATION_MANIFEST.build_initial_auto_complexity_state(
                generation_manifest,
                auto_complexity_scheduler_snapshot(tracker),
            )
            _GENERATION_MANIFEST.write_auto_complexity_state_atomic(
                output_dir,
                auto_state,
                generation_manifest,
                lease=run_lease,
            )
    auto_state_holder = (
        {"state": auto_state}
        if complexity_policy["auto_complexity"] and auto_state is not None
        else None
    )
    target_kind = (
        "skeletons" if args.dedup == "structural" else "semantic keys"
    )

    if (
        target_unique_skeletons > 0
        and len(seen_novelty_keys) >= target_unique_skeletons
    ):
        print(
            f"stopped: target unique {target_kind} reached "
            f"({len(seen_novelty_keys)}/{target_unique_skeletons})"
        )
        return 0
    prior_saturation = latest_structural_saturation(
        output_dir, generation_manifest, _run_lease=run_lease
    )
    if prior_saturation is not None:
        saturated_path, saturation = prior_saturation
        print(
            "stopped: existing structural saturation result is terminal "
            f"({saturated_path}; wrote {saturation['line_count']}/{per_file}; "
            f"reason={saturation.get('reason')}; proposal_structures="
            f"{saturation.get('proposal_structures')}; proposal_n_eff="
            f"{float(saturation.get('proposal_structural_n_eff', 0.0)):.4f}). "
            "Remove its .structural_saturation.json marker only when you "
            "intentionally want to retry after expanding the structural source."
        )
        return 0
    start_index = get_next_index(output_dir, _run_lease=run_lease)
    if start_index > 1:
        print(
            f"resume: continuing from index {start_index} "
            f"({start_index - 1} complete file(s) already in {output_dir})"
        )
    seen_label = (
        "seen_structures"
        if args.dedup == "structural"
        else "seen_semantic_keys"
    )
    print(
        f"english-candidates: source={source} "
        f"topics={len(topics) if topics else 'n/a'} per_file={per_file} "
        f"complexity={tracker['complexity']} "
        f"auto_complexity={complexity_policy['auto_complexity']} "
        f"{seen_label}={len(tracker['seen'])} "
        f"active_structures={len(tracker['structural_counts'])} "
        f"structural_n_eff="
        f"{inverse_simpson(tracker['structural_counts']):.4f} "
        f"target_unique_skeletons={target_unique_skeletons or 'unlimited'} "
        f"require_citation={require_citation}"
    )

    current_mib = output_size_mib(output_dir, _run_lease=run_lease)
    file_count = recovered_auto_commits
    file_index = start_index
    if args.max_files > 0 and file_count >= args.max_files:
        print(
            "resume: recovered the pending shard commit; "
            "the requested --max-files boundary is complete"
        )
        return 0
    try:
        while True:
            if (
                target_unique_skeletons > 0
                and len(tracker["seen"]) >= target_unique_skeletons
            ):
                print(
                    f"stopped: target unique {target_kind} reached "
                    f"({len(tracker['seen'])}/{target_unique_skeletons})"
                )
                break
            if args.max_mib > 0 and current_mib >= args.max_mib:
                print(
                    f"stopped: {output_dir} reached {current_mib:.1f} MiB "
                    f"(limit {args.max_mib:.1f} MiB)"
                )
                break
            if args.max_mib > 0:
                next_mib = estimate_candidates_file_mib(
                    file_index,
                    per_file,
                    topics,
                    tracker["complexity"],
                    source,
                    args.family_balance,
                    max_candidate_attempts=args.max_candidate_attempts,
                )
                have_output = file_count > 0 or start_index > 1
                if current_mib + next_mib > args.max_mib and have_output:
                    print(
                        f"stopped: next file estimated at {next_mib:.1f} MiB "
                        f"would put {output_dir} at "
                        f"{current_mib + next_mib:.1f} MiB "
                        f"(limit {args.max_mib:.1f} MiB)"
                    )
                    break
                if current_mib + next_mib > args.max_mib and not have_output:
                    print(
                        f"warning: --max-mib {args.max_mib:.1f} is smaller "
                        f"than one file (~{next_mib:.1f} MiB); writing one "
                        "file anyway."
                    )
            path, stats = write_candidates_file(
                output_dir,
                file_index,
                per_file,
                topics=topics,
                complexity=tracker["complexity"],
                require_citation=require_citation,
                skeleton_tracker=tracker,
                target_unique_skeletons=target_unique_skeletons,
                source=source,
                family_balance=args.family_balance,
                max_candidate_attempts=args.max_candidate_attempts,
                generation_manifest=generation_manifest,
                _run_lease=run_lease,
                _continuous_run=True,
                _auto_state_holder=auto_state_holder,
            )
            file_count += 1
            try:
                current_mib += (
                    _GENERATION_MANIFEST.leased_regular_stat(
                        output_dir,
                        run_lease,
                        path.name,
                        description="candidate shard",
                    ).st_size
                    / (1024 * 1024)
                )
            except (OSError, _GENERATION_MANIFEST.GenerationManifestError):
                current_mib = output_size_mib(
                    output_dir, _run_lease=run_lease
                )
            new_label = (
                "new_skeletons"
                if args.dedup == "structural"
                else "new_semantic_keys"
            )
            print(
                f"wrote {path} ({stats['written']} candidates; "
                f"{new_label}={stats['new_skeletons']} "
                f"{seen_label}={len(tracker['seen'])} "
                f"active_structures={stats['unique_structures']} "
                f"structural_n_eff={stats['structural_n_eff']:.4f} "
                f"proposal_structures={stats['proposal_structures']} "
                f"proposal_n_eff={stats['proposal_structural_n_eff']:.4f} "
                f"attempts={stats['attempts']} "
                f"complexity={stats['complexity_start']}"
                f"->{stats['complexity_end']} "
                f"rejected={stats['rejected']} duplicates={stats['duplicates']} "
                f"duplicate_existing={stats['duplicate_existing']})"
            )
            if stats["structural_saturated"]:
                print(
                    "stopped: structural novelty saturated explicitly "
                    f"({stats['saturation_reason']}; wrote "
                    f"{stats['written']}/{per_file}; proposal_structures="
                    f"{stats['proposal_structures']}; proposal_n_eff="
                    f"{stats['proposal_structural_n_eff']:.4f}); "
                    f"telemetry={structural_saturation_marker(path)}"
                )
                break
            if (
                target_unique_skeletons > 0
                and len(tracker["seen"]) >= target_unique_skeletons
            ):
                print(
                    f"stopped: target unique {target_kind} reached "
                    f"({len(tracker['seen'])}/{target_unique_skeletons})"
                )
                break
            if args.max_files > 0 and file_count >= args.max_files:
                break
            time.sleep(args.sleep)
            file_index += 1
    except KeyboardInterrupt:
        print(f"\nstopped after {file_count} file(s)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate offline English reasoning candidates as JSONL."
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--per-file",
        type=int,
        default=1000,
        help="Maximum structurally unique candidates per file (default: 1000); "
             "a finite source may stop with an explicit saturation marker.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Max files to generate; 0=unlimited (default: 0)",
    )
    parser.add_argument(
        "--max-mib",
        type=float,
        default=0.0,
        help="Safety cap: stop once output reaches this many MiB; 0=unlimited.",
    )
    parser.add_argument(
        "--target-unique-skeletons",
        "--target-skeletons",
        dest="target_unique_skeletons",
        type=int,
        default=0,
        help="Stop once this many unique novelty keys exist (structural forms "
             "by default, semantic instantiations with --dedup semantic); "
             "0=unlimited.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Sleep between files in seconds (default: 0.2)",
    )
    parser.add_argument(
        "--complexity",
        type=int,
        default=0,
        help="Starting complexity tier (default: 0)",
    )
    parser.add_argument(
        "--auto-complexity",
        action="store_true",
        help="Escalate complexity when the new-skeleton rate drops.",
    )
    parser.add_argument(
        "--max-complexity",
        type=int,
        default=21,
        help="Maximum complexity auto-complexity can reach (default: 21).",
    )
    parser.add_argument(
        "--complexity-window",
        type=int,
        default=2000,
        help="Sliding window, in candidates, for new-skeleton rate.",
    )
    parser.add_argument(
        "--complexity-threshold",
        type=float,
        default=0.02,
        help="Auto-escalate when the window's new-skeleton fraction is lower.",
    )
    parser.add_argument(
        "--topic-index",
        type=int,
        default=-1,
        help="Generate from one selected topic index; -1 uses all topics.",
    )
    parser.add_argument(
        "--topic-filter",
        default="",
        help="Only use topics containing this case-insensitive substring.",
    )
    parser.add_argument(
        "--allow-markerless-thought",
        action="store_true",
        help="Do not require a formal-logic marker in generated thought traces.",
    )
    parser.add_argument(
        "--source",
        choices=("template", "families"),
        default="families",
        help="Candidate source: 'families' (default, the english_families registry: deterministic "
             "provable-truth triplets whose _check is re-derived by logic_oracle) or 'template' "
             "(the legacy wide reasoning-mode/lens templates). --topic-index/--topic-filter apply "
             "to template only.",
    )
    parser.add_argument(
        "--dedup",
        choices=("structural", "semantic"),
        default="structural",
        help="Novelty-gate granularity. 'structural' (default) dedups on the abstract logical FORM "
             "(one sample per reasoning pattern -- historical behavior, best for form COVERAGE). "
             "'semantic' dedups on form + instantiation (topic/mode/lens/context/tier), so the same "
             "form over a different domain is a distinct training sample -- unlocks near-endless "
             "training volume while still collapsing prose-only rewordings.",
    )
    parser.add_argument(
        "--family-balance",
        choices=("topic", "registry"),
        default="topic",
        help="For --source families, choose broad topic-balanced scheduling "
             "(default) or raw registry-order scheduling.",
    )
    parser.add_argument(
        "--dupe-root",
        action="append",
        default=[],
        help="Additional file or directory of existing English candidates whose "
             "bound novelty keys must not be regenerated. Repeatable; the active "
             "output directory is always included.",
    )
    parser.add_argument(
        "--max-candidate-attempts",
        type=int,
        default=0,
        help="Maximum candidate attempts per output file before failing closed "
             "into a controlled structural-saturation result when corpus "
             "duplicates exhaust the search space. 0 = per-file*100 with a "
             "small floor; an explicit value must be at least --per-file.",
    )
    args = parser.parse_args(argv)
    set_dedup_mode(args.dedup)
    output_dir = Path(args.out)
    try:
        with _GENERATION_MANIFEST.generation_run_lock(
            output_dir, blocking=False
        ) as lease:
            return _run_generation(args, lease)
    except _GENERATION_MANIFEST.GenerationManifestError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
