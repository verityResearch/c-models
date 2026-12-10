#!/usr/bin/env python3
"""Build and classify a fail-closed English-judge development screen.

The precommit follows protected-free output-contract prechecks and precedes the
full development run.  It freezes either one shared candidate or an exact
role-distinct deployment pair, the runtime, protected-free development inputs,
current protected inputs, exact request semantics, and immutable all-cases pass
floors.  Classification independently replays both persisted runner reports
and may permit a role-specific protected evaluation.  It never grants judge,
calibration, certificate, scoring, or training authority.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent
PROTECTED_REPORT_ROOT = (
    REPO_ROOT / "docs/reports/capability_holdout_v2_20260808")
CANONICAL_PROTECTED_NATURAL = PROTECTED_REPORT_ROOT / "english.natural-v7.json"
CANONICAL_PROTECTED_THOUGHT = PROTECTED_REPORT_ROOT / "english.thought-pilot-v3.json"
CANONICAL_DIAGNOSTIC_PILOTS = tuple(
    PROTECTED_REPORT_ROOT / f"english.natural-response-pilot-v{version}.json"
    for version in range(3, 7)
) + tuple(
    PROTECTED_REPORT_ROOT / f"english.thought-pilot-v{version}.json"
    for version in range(1, 4)
)
FROZEN_DEVELOPMENT_INPUT_DIGESTS = {
    "source_candidates":
        "d7d4bfc74eae24b0e7ec9445ae2fda31da845899b0d1236fff72a5b056b71e68",
    "source_generation_manifest":
        "8576e2b0cc1070c5b622d454a4dfc250c064503f17d6ec6a0d4bcf0b24ef802c",
    "semantic_pilot":
        "2f11a33c7475cb5641625c626b0f8a0925ff6eecd3f35bf7aa429dd569f3c237",
    "thought_pilot":
        "fc74fa00d22f0387e49bbbce5f2cf11b0f7f67d3b7fcfaf6112c47f49f693b50",
}
FROZEN_DIAGNOSTIC_SOURCE_DIGESTS = frozenset({
    "f63281cf8de56c4e9145563b32951e7c4b90cf16e13f1d1dc9459a473d403771",
    "99d93df135db22444d523ff696ce02bd1f45469d5dcf71a4b33d13110c840cc2",
    "99102e190424c3673c1270d81090afd4b281e55af09be4823686511ae855ceba",
})
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from build_holdout_v2_judge_pilot import build_pilot  # noqa: E402
from build_holdout_v2_thought_pilot import build_thought_pilot  # noqa: E402
from english_diagnostic_exclusions import (  # noqa: E402
    canonical_sha256,
    index_diagnostic_source_coordinates,
    promoted_source_coordinate,
    source_coordinate,
    source_coordinates_sha256,
    validate_diagnostic_pilot,
)
import english_generation_manifest  # noqa: E402
import generate_english_candidates as candidate_generator  # noqa: E402
from generate_english_candidates import candidate_fingerprint  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    read_regular_json,
    read_regular_records,
)
from judge_output_contract_precheck import (  # noqa: E402
    require_passing_precheck,
)
import replay_holdout_v2_semantic_adversarial_report as semantic_replayer  # noqa: E402
import replay_holdout_v2_thought_report as thought_replayer  # noqa: E402
from run_holdout_v2_semantic_adversarial_pilot import (  # noqa: E402
    DEFAULT_REQUEST_SEMANTICS as SEMANTIC_REQUEST_SEMANTICS,
)
from run_holdout_v2_thought_pilot import (  # noqa: E402
    DEFAULT_REQUEST_SEMANTICS as THOUGHT_REQUEST_SEMANTICS,
)


LEGACY_PRECOMMIT_SCHEMA = "english-judge-development-screen-precommit-v1"
PRECOMMIT_SCHEMA = "english-judge-development-screen-precommit-v2"
PAIR_PRECOMMIT_SCHEMA_V3 = "english-judge-development-screen-precommit-v3"
PAIR_PRECOMMIT_SCHEMA = "english-judge-development-screen-precommit-v4"
PAIR_PRECOMMIT_SCHEMAS = frozenset({
    PAIR_PRECOMMIT_SCHEMA_V3,
    PAIR_PRECOMMIT_SCHEMA,
})
PRECOMMIT_SCHEMAS = frozenset({
    LEGACY_PRECOMMIT_SCHEMA,
    PRECOMMIT_SCHEMA,
    *PAIR_PRECOMMIT_SCHEMAS,
})
CLASSIFICATION_SCHEMA = "english-judge-development-screen-classification-v1"
PASS_PROFILE = "exact-all-cases-v1"
SEMANTIC_PAIR_COUNT = 24
SEMANTIC_CASE_COUNT = 48
THOUGHT_CASE_COUNT = 72
SOURCE_COUNT = 24
ROLES = ("semantic_adversarial", "thought")
BINDING_LABEL_RE = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
ROUTER_START_PORT_RE = re.compile(
    r"startPort: +(0|[1-9][0-9]*)(?: +#.*)? *\Z")
COMMON_REPORT_BINDINGS = (
    "model_artifact",
    "runtime_executable",
    "model_launcher",
    "router_executable",
    "router_config",
)
PAIR_COMMON_REPORT_BINDINGS = (
    "semantic_model_artifact",
    "thought_model_artifact",
    "runtime_executable",
    "semantic_model_launcher",
    "thought_model_launcher",
    "router_executable",
    "semantic_router_config",
    "thought_router_config",
)
DEVELOPMENT_INPUT_KEYS = frozenset({
    "semantic_runner_source",
    "thought_runner_source",
    "semantic_pilot",
    "thought_pilot",
    "source_candidates",
    "source_generation_manifest",
    "protected_natural",
    "protected_thought",
})
PRECOMMIT_INPUT_KEYS = frozenset({
    *COMMON_REPORT_BINDINGS,
    *DEVELOPMENT_INPUT_KEYS,
})
PAIR_PRECOMMIT_INPUT_KEYS = frozenset({
    *PAIR_COMMON_REPORT_BINDINGS,
    *DEVELOPMENT_INPUT_KEYS,
})
REPORT_BINDING_KEYS = frozenset({
    *COMMON_REPORT_BINDINGS,
    "runner_source_snapshot",
    "screening_precommit",
})
PAIR_REPORT_BINDING_KEYS = frozenset({
    *REPORT_BINDING_KEYS,
    *PAIR_COMMON_REPORT_BINDINGS,
})
FORMAT_PRECHECK_LABELS = {
    "semantic_adversarial": "format_precheck_semantic",
    "thought": "format_precheck_thought",
}
FORMAT_PRECHECK_BINDING_KEYS = frozenset(FORMAT_PRECHECK_LABELS.values())
DEVELOPMENT_EVIDENCE_KEYS = frozenset({
    "candidate_row_count",
    "candidate_fingerprint_count",
    "generation_manifest_sha256",
    "semantic_pair_count",
    "semantic_case_count",
    "semantic_family_count",
    "semantic_cases_sha256",
    "semantic_object_sha256",
    "thought_source_count",
    "thought_case_count",
    "thought_family_count",
    "thought_cases_sha256",
    "thought_object_sha256",
    "selected_source_fingerprint_count",
    "selected_source_fingerprints_sha256",
    "selected_source_coordinate_count",
    "selected_source_coordinates_sha256",
    "diagnostic_source_fingerprint_count",
    "diagnostic_source_fingerprints_sha256",
    "diagnostic_source_coordinate_count",
    "diagnostic_source_coordinates_sha256",
    "protected_natural_source_fingerprint_count",
    "protected_natural_source_fingerprints_sha256",
    "protected_natural_source_coordinate_count",
    "protected_natural_source_coordinates_sha256",
    "fingerprint_overlap_count",
    "coordinate_overlap_count",
    "semantic_rebuild_exact",
    "thought_rebuild_exact",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_text(value: Any, label: str) -> str:
    timestamp = _text(value, label)
    try:
        parsed = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"{label} must be canonical UTC seconds") from exc
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != timestamp:
        raise ValueError(f"{label} must be canonical UTC seconds")
    return timestamp


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _sha256(value: Any, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return digest


def _git_sha(value: Any, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 40 or any(
            character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a full lowercase Git SHA")
    return digest


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev), int(value.st_ino), int(value.st_mode),
        int(value.st_nlink), int(value.st_size), int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _snapshot_regular(
    value: str | os.PathLike[str],
    *,
    require_read_only: bool = False,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    path = Path(os.path.abspath(value))
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError(f"input must be a singly-linked regular file: {path}")
        if require_read_only and stat.S_IMODE(before.st_mode) != 0o444:
            raise ValueError(f"model artifact must have mode 0444: {path}")
        digest = hashlib.sha256()
        while True:
            block = os.read(descriptor, 8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
        after = os.fstat(descriptor)
        path_stat = os.lstat(path)
        if _identity(before) != _identity(after) \
                or _identity(before) != _identity(path_stat):
            raise ValueError(f"input changed while being snapshotted: {path}")
        return ({
            "path": str(path),
            "bytes": int(before.st_size),
            "sha256": digest.hexdigest(),
        }, _identity(before))
    finally:
        os.close(descriptor)


def _validate_binding(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) \
            or set(value) != {"path", "bytes", "sha256"}:
        raise ValueError(f"{label} binding is malformed")
    path = _text(value.get("path"), f"{label} path")
    if not Path(path).is_absolute():
        raise ValueError(f"{label} path must be absolute")
    byte_count = value.get("bytes")
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) \
            or byte_count < 0:
        raise ValueError(f"{label} byte count is invalid")
    return {
        "path": path,
        "bytes": byte_count,
        "sha256": _sha256(value.get("sha256"), f"{label} digest"),
    }


def _read_bound_utf8(
    binding: Mapping[str, Any],
    label: str,
    *,
    max_bytes: int = 64 * 1024,
) -> str:
    """Read a small bound file once while holding its exact identity."""
    validated = _validate_binding(binding, label)
    path = Path(validated["path"])
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError(f"{label} must be a singly-linked regular file")
        if before.st_size != validated["bytes"] or before.st_size > max_bytes:
            raise ValueError(f"{label} byte count is invalid")
        body = bytearray()
        while True:
            block = os.read(descriptor, min(64 * 1024, max_bytes + 1))
            if not block:
                break
            body.extend(block)
            if len(body) > max_bytes:
                raise ValueError(f"{label} exceeds its size limit")
        after = os.fstat(descriptor)
        path_stat = os.lstat(path)
        if _identity(before) != _identity(after) \
                or _identity(before) != _identity(path_stat):
            raise ValueError(f"{label} changed while being read")
        if hashlib.sha256(body).hexdigest() != validated["sha256"]:
            raise ValueError(f"{label} digest changed")
        try:
            return bytes(body).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{label} is not UTF-8") from exc
    finally:
        os.close(descriptor)


def _validate_binding_label(value: Any, label: str) -> str:
    name = _text(value, label)
    if BINDING_LABEL_RE.fullmatch(name) is None:
        raise ValueError(f"{label} is not a canonical binding label")
    return name


def _validate_named_bindings(
    value: Any,
    label: str,
    *,
    reserved: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    bindings: dict[str, dict[str, Any]] = {}
    for raw_name, raw_binding in value.items():
        name = _validate_binding_label(raw_name, f"{label} label")
        if name in reserved:
            raise ValueError(f"{label} uses reserved label: {name}")
        bindings[name] = _validate_binding(
            raw_binding, f"{label} {name}")
    return dict(sorted(bindings.items()))


def _local_endpoint(value: Any, label: str) -> tuple[str, int]:
    endpoint = _text(value, label)
    if endpoint != endpoint.strip() or endpoint.endswith("/"):
        raise ValueError(f"{label} must be a canonical URL without trailing slash")
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{label} has an invalid port") from exc
    if parsed.scheme != "http" \
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} \
            or port is None \
            or not 1 <= port <= 65535 \
            or parsed.username is not None \
            or parsed.password is not None \
            or parsed.path \
            or parsed.query \
            or parsed.fragment:
        raise ValueError(f"{label} must be an explicit loopback HTTP endpoint")
    canonical_host = f"[{parsed.hostname}]" \
        if parsed.hostname == "::1" else parsed.hostname
    if endpoint != f"http://{canonical_host}:{port}":
        raise ValueError(f"{label} is not canonical")
    return endpoint, port


def _validate_role_endpoints(value: Any) -> dict[str, str]:
    expected = {"semantic_adversarial", "thought"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("precommit role endpoints are not exact")
    return {
        role: _local_endpoint(value.get(role), f"{role} endpoint")[0]
        for role in sorted(expected)
    }


def _router_start_port(binding: Mapping[str, Any], label: str) -> int:
    text = _read_bound_utf8(binding, label)
    candidates = [
        line for line in text.splitlines()
        if line.startswith("startPort")
    ]
    if len(candidates) != 1:
        raise ValueError(f"{label} must declare exactly one top-level startPort")
    match = ROUTER_START_PORT_RE.fullmatch(candidates[0])
    if match is None:
        raise ValueError(f"{label} startPort is not canonical")
    port = int(match.group(1))
    if not 1024 <= port <= 65535:
        raise ValueError(f"{label} startPort is outside the unprivileged range")
    return port


def _role_router_start_ports(
    bindings: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    if set(bindings) != set(ROLES):
        raise ValueError("role router-config bindings are not exact")
    return {
        role: _router_start_port(
            bindings[role], f"{role} router config")
        for role in sorted(ROLES)
    }


def _validate_role_upstream_ports(
    value: Any,
    role_endpoints: Mapping[str, str],
) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != set(ROLES):
        raise ValueError("role upstream ports are not exact")
    ports: dict[str, int] = {}
    for role in sorted(ROLES):
        port = value.get(role)
        if isinstance(port, bool) or not isinstance(port, int) \
                or not 1024 <= port <= 65535:
            raise ValueError(f"{role} upstream port is invalid")
        ports[role] = port
    endpoint_ports = [
        _local_endpoint(endpoint, f"{role} endpoint")[1]
        for role, endpoint in role_endpoints.items()
    ]
    all_ports = [*ports.values(), *endpoint_ports]
    if len(set(all_ports)) != len(all_ports):
        raise ValueError("role-pair endpoint and upstream ports must be distinct")
    return ports


def _validate_preload_checks(
    value: Any,
    role_endpoints: Mapping[str, str],
) -> dict[str, Any]:
    expected = {
        "initial_check_at_utc", "final_check_at_utc", "process_markers",
        "loopback_ports", "candidate_process_count", "open_port_count",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("precommit preload checks are not exact")
    initial = _utc_text(
        value.get("initial_check_at_utc"), "initial preload check time")
    final = _utc_text(
        value.get("final_check_at_utc"), "final preload check time")
    if final < initial:
        raise ValueError("final preload check predates the initial check")
    raw_markers = value.get("process_markers")
    if not isinstance(raw_markers, list) or not raw_markers:
        raise ValueError("preload process markers are missing")
    markers = [
        _text(marker, f"preload process marker {index}")
        for index, marker in enumerate(raw_markers)
    ]
    if any(marker != marker.strip() for marker in markers) \
            or markers != sorted(set(markers)):
        raise ValueError("preload process markers are not canonical and unique")
    raw_ports = value.get("loopback_ports")
    if not isinstance(raw_ports, list) or not raw_ports:
        raise ValueError("preload loopback ports are missing")
    ports = []
    for index, port in enumerate(raw_ports):
        if isinstance(port, bool) or not isinstance(port, int) \
                or not 1 <= port <= 65535:
            raise ValueError(f"preload loopback port {index} is invalid")
        ports.append(port)
    if ports != sorted(set(ports)):
        raise ValueError("preload loopback ports are not canonical and unique")
    endpoint_ports = {
        _local_endpoint(endpoint, f"{role} endpoint")[1]
        for role, endpoint in role_endpoints.items()
    }
    if not endpoint_ports <= set(ports):
        raise ValueError("preload checks omit a role endpoint port")
    if value.get("candidate_process_count") != 0 \
            or value.get("open_port_count") != 0:
        raise ValueError("preload checks observed a running candidate")
    return {
        "initial_check_at_utc": initial,
        "final_check_at_utc": final,
        "process_markers": markers,
        "loopback_ports": ports,
        "candidate_process_count": 0,
        "open_port_count": 0,
    }


def _snapshot_inputs(
    paths: Mapping[str, str | os.PathLike[str]],
    *,
    expected_keys: frozenset[str] = PRECOMMIT_INPUT_KEYS,
    model_labels: frozenset[str] = frozenset({"model_artifact"}),
) -> dict[str, dict[str, Any]]:
    if set(paths) != expected_keys:
        raise ValueError("precommit input labels are not exact")
    manifest: dict[str, dict[str, Any]] = {}
    identities: dict[tuple[int, ...], str] = {}
    for label, path in sorted(paths.items()):
        binding, identity = _snapshot_regular(
            path, require_read_only=label in model_labels)
        previous = identities.get(identity)
        if previous is not None:
            raise ValueError(
                f"precommit inputs alias one file: {previous}, {label}")
        identities[identity] = label
        manifest[label] = binding
    return manifest


def _snapshot_named_paths(
    paths: Mapping[str, str | os.PathLike[str]],
    *,
    reserved: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    identities: dict[tuple[int, ...], str] = {}
    for raw_label, path in sorted(paths.items()):
        label = _validate_binding_label(raw_label, "binding label")
        if label in reserved:
            raise ValueError(f"deployment binding uses reserved label: {label}")
        binding, identity = _snapshot_regular(path)
        previous = identities.get(identity)
        if previous is not None:
            raise ValueError(
                f"deployment bindings alias one file: {previous}, {label}")
        identities[identity] = label
        manifest[label] = binding
    return manifest


def _verify_bound_files(
    bindings: Mapping[str, Mapping[str, Any]],
    *,
    model_label: str = "model_artifact",
    model_labels: frozenset[str] = frozenset(),
    allowed_aliases: frozenset[frozenset[str]] = frozenset(),
) -> None:
    read_only_labels = model_labels | {model_label}
    identities: dict[tuple[int, ...], list[str]] = {}
    for label, raw in sorted(bindings.items()):
        expected = _validate_binding(raw, label)
        actual, identity = _snapshot_regular(
            expected["path"], require_read_only=label in read_only_labels)
        if actual != expected:
            raise ValueError(f"bound input changed: {label}")
        previous = identities.setdefault(identity, [])
        for earlier in previous:
            if frozenset({earlier, label}) not in allowed_aliases:
                raise ValueError(
                    f"bound inputs alias one file: {earlier}, {label}")
        previous.append(label)


def _load_json_list(paths: Sequence[Path]) -> list[Any]:
    values = []
    for path in paths:
        value, _ = read_regular_json(path)
        values.append(value)
    return values


def _load_record_sets(paths: Sequence[Path]) -> list[list[Any]]:
    return [read_regular_records(path)[0] for path in paths]


def _natural_source_sets(
    rows: Sequence[Any],
) -> tuple[set[str], set[tuple[str, int, int]]]:
    fingerprints: set[str] = set()
    coordinates: set[tuple[str, int, int]] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"protected natural row {index} must be an object")
        row = dict(raw)
        fingerprint = _sha256(
            row.get("fingerprint"), f"protected natural row {index} fingerprint")
        if candidate_fingerprint(row) != fingerprint:
            raise ValueError(
                f"protected natural row {index} fingerprint does not replay")
        fingerprints.add(fingerprint)
        promotion = row.get("reference_promotion")
        if not isinstance(promotion, Mapping):
            raise ValueError(
                f"protected natural row {index} promotion is missing")
        fingerprints.add(_sha256(
            promotion.get("source_candidate_fingerprint"),
            f"protected natural row {index} source fingerprint",
        ))
        for coordinate in (source_coordinate(row), promoted_source_coordinate(row)):
            if coordinate is None:
                raise ValueError(
                    f"protected natural row {index} coordinate is missing")
            coordinates.add(coordinate)
    if len(rows) != 50 or len(fingerprints) != 100 \
            or len(coordinates) != 50:
        raise ValueError(
            "protected natural input must contain 50 unique promoted rows, "
            "100 unique source fingerprints, and 50 unique coordinates")
    return fingerprints, coordinates


def _validate_generation_provenance(
    candidates: Sequence[Any],
    semantic_pilot: Mapping[str, Any],
    generation_manifest: Any,
) -> dict[str, Any]:
    manifest = english_generation_manifest.validate_generation_manifest(
        generation_manifest)
    if manifest.get("source") != "families":
        raise ValueError("development candidates must use the family generator")
    current_sources = english_generation_manifest.describe_generator_sources(
        REPO_ROOT)
    if manifest.get("generator_sources") != current_sources:
        raise ValueError("generation manifest source closure is stale")
    current_families = english_generation_manifest.describe_family_sources(
        candidate_generator._load_families())
    if manifest.get("families") != current_families:
        raise ValueError("generation manifest family closure is stale")

    selected = validate_diagnostic_pilot(
        semantic_pilot, "semantic development pilot")
    indexed: dict[str, Mapping[str, Any]] = {}
    family_records = manifest["families"]
    for index, raw in enumerate(candidates):
        if not isinstance(raw, Mapping):
            raise ValueError(f"development candidate {index} must be an object")
        row = dict(raw)
        fingerprint = candidate_fingerprint(row)
        if row.get("fingerprint") != fingerprint:
            raise ValueError(
                f"development candidate {index} fingerprint does not replay")
        if fingerprint in indexed:
            raise ValueError("development candidates repeat a fingerprint")
        generation = row.get("generation")
        if not isinstance(generation, Mapping):
            raise ValueError(
                f"development candidate {index} generation is missing")
        family_index = generation.get("family_index")
        global_index = generation.get("global_index")
        complexity = generation.get("complexity")
        if (
            isinstance(family_index, bool)
            or not isinstance(family_index, int)
            or family_index < 0
            or family_index >= len(family_records)
            or isinstance(global_index, bool)
            or not isinstance(global_index, int)
            or global_index < 0
            or isinstance(complexity, bool)
            or not isinstance(complexity, int)
            or complexity < 0
            or complexity > 3
            or generation.get("format") != manifest["candidate_format"]
            or generation.get("family_balance") != manifest["family_balance"]
            or generation.get("family_name")
            != family_records[family_index]["family_name"]
        ):
            raise ValueError(
                f"development candidate {index} generation metadata drifted")
        indexed[fingerprint] = row
    if set(indexed) & selected != selected:
        raise ValueError("development pilot sources are missing from candidates")
    return {
        "candidate_row_count": len(candidates),
        "candidate_fingerprint_count": len(indexed),
        "generation_manifest_sha256": manifest["manifest_sha256"],
    }


def rebuild_development_evidence(
    *,
    candidates: Sequence[Any],
    semantic_pilot: Mapping[str, Any],
    thought_pilot: Mapping[str, Any],
    generation_manifest: Any,
    protected_natural: Sequence[Any],
    diagnostic_pilots: Sequence[Any],
    diagnostic_source_corpora: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    """Rebuild both pilots and prove protected source disjointness."""
    generation_evidence = _validate_generation_provenance(
        candidates, semantic_pilot, generation_manifest)
    diagnostic_fingerprints: set[str] = set()
    for index, pilot in enumerate(diagnostic_pilots):
        diagnostic_fingerprints.update(validate_diagnostic_pilot(
            pilot, f"diagnostic pilot {index}"))
    diagnostic_coordinates_by_fingerprint = index_diagnostic_source_coordinates(
        diagnostic_source_corpora,
        diagnostic_fingerprints,
        candidate_fingerprint,
    )
    diagnostic_coordinates = set(
        diagnostic_coordinates_by_fingerprint.values())

    rebuilt_semantic = build_pilot(
        candidates,
        protected_natural,
        pair_count=SEMANTIC_PAIR_COUNT,
        valid_response_source="family_natural_response",
        excluded_source_fingerprints=diagnostic_fingerprints,
    )
    if rebuilt_semantic != dict(semantic_pilot):
        raise ValueError(
            "semantic development pilot does not rebuild from bound sources")
    rebuilt_thought = build_thought_pilot(candidates, rebuilt_semantic)
    if rebuilt_thought != dict(thought_pilot):
        raise ValueError(
            "thought development pilot does not rebuild from bound sources")
    if (
        rebuilt_semantic.get("pair_count") != SEMANTIC_PAIR_COUNT
        or rebuilt_semantic.get("case_count") != SEMANTIC_CASE_COUNT
        or rebuilt_semantic.get("family_count") != SOURCE_COUNT
        or rebuilt_thought.get("source_count") != SOURCE_COUNT
        or rebuilt_thought.get("case_count") != THOUGHT_CASE_COUNT
        or rebuilt_thought.get("family_count") != SOURCE_COUNT
    ):
        raise ValueError("development pilot geometry is not exact")

    selected_fingerprints = validate_diagnostic_pilot(
        rebuilt_semantic, "semantic development pilot")
    selected_coordinates_by_fingerprint = index_diagnostic_source_coordinates(
        [candidates],
        selected_fingerprints,
        candidate_fingerprint,
        label="development source candidates",
    )
    selected_coordinates = set(selected_coordinates_by_fingerprint.values())
    natural_fingerprints, natural_coordinates = _natural_source_sets(
        protected_natural)
    fingerprint_overlap = selected_fingerprints & (
        diagnostic_fingerprints | natural_fingerprints)
    coordinate_overlap = selected_coordinates & (
        diagnostic_coordinates | natural_coordinates)
    if fingerprint_overlap or coordinate_overlap:
        raise ValueError("development inputs overlap a protected source surface")

    return {
        **generation_evidence,
        "semantic_pair_count": SEMANTIC_PAIR_COUNT,
        "semantic_case_count": SEMANTIC_CASE_COUNT,
        "semantic_family_count": SOURCE_COUNT,
        "semantic_cases_sha256": rebuilt_semantic["cases_sha256"],
        "semantic_object_sha256": canonical_sha256(rebuilt_semantic),
        "thought_source_count": SOURCE_COUNT,
        "thought_case_count": THOUGHT_CASE_COUNT,
        "thought_family_count": SOURCE_COUNT,
        "thought_cases_sha256": rebuilt_thought["cases_sha256"],
        "thought_object_sha256": canonical_sha256(rebuilt_thought),
        "selected_source_fingerprint_count": len(selected_fingerprints),
        "selected_source_fingerprints_sha256": canonical_sha256(
            sorted(selected_fingerprints)),
        "selected_source_coordinate_count": len(selected_coordinates),
        "selected_source_coordinates_sha256": source_coordinates_sha256(
            selected_coordinates),
        "diagnostic_source_fingerprint_count": len(diagnostic_fingerprints),
        "diagnostic_source_fingerprints_sha256": canonical_sha256(
            sorted(diagnostic_fingerprints)),
        "diagnostic_source_coordinate_count": len(diagnostic_coordinates),
        "diagnostic_source_coordinates_sha256": source_coordinates_sha256(
            diagnostic_coordinates),
        "protected_natural_source_fingerprint_count": len(natural_fingerprints),
        "protected_natural_source_fingerprints_sha256": canonical_sha256(
            sorted(natural_fingerprints)),
        "protected_natural_source_coordinate_count": len(natural_coordinates),
        "protected_natural_source_coordinates_sha256": source_coordinates_sha256(
            natural_coordinates),
        "fingerprint_overlap_count": 0,
        "coordinate_overlap_count": 0,
        "semantic_rebuild_exact": True,
        "thought_rebuild_exact": True,
    }


def _precommit_binding_manifest(
    precommit: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], frozenset[frozenset[str]]]:
    bindings = {
        **{
            f"inputs.{label}": binding
            for label, binding in precommit["inputs"].items()
        },
        **{
            f"deployment_extra.{label}": binding
            for label, binding in precommit[
                "deployment_extra_bindings"].items()
        },
        **{
            f"diagnostic_pilot.{index}": binding
            for index, binding in enumerate(
                precommit["diagnostic_pilot_bindings"])
        },
        **{
            f"diagnostic_source.{index}": binding
            for index, binding in enumerate(
                precommit["diagnostic_source_corpus_bindings"])
        },
    }
    protected = precommit["inputs"]["protected_thought"]
    matches = [
        f"diagnostic_pilot.{index}"
        for index, binding in enumerate(
            precommit["diagnostic_pilot_bindings"])
        if binding == protected
    ]
    if len(matches) != 1:
        raise ValueError(
            "protected thought must occur exactly once as a diagnostic pilot")
    aliases = frozenset({
        frozenset({"inputs.protected_thought", matches[0]}),
    })
    return bindings, aliases


def rebuild_bound_development_evidence(
    precommit: Mapping[str, Any],
) -> dict[str, Any]:
    """Reopen all evidence sources and recompute the frozen development proof."""
    inputs = precommit["inputs"]
    semantic_pilot, _ = read_regular_json(inputs["semantic_pilot"]["path"])
    thought_pilot, _ = read_regular_json(inputs["thought_pilot"]["path"])
    generation_manifest, _ = read_regular_json(
        inputs["source_generation_manifest"]["path"])
    candidates, _ = read_regular_records(inputs["source_candidates"]["path"])
    protected_natural, _ = read_regular_records(
        inputs["protected_natural"]["path"])
    if not isinstance(semantic_pilot, Mapping) \
            or not isinstance(thought_pilot, Mapping):
        raise ValueError("development pilots must be JSON objects")
    diagnostic_pilots = _load_json_list([
        Path(binding["path"])
        for binding in precommit["diagnostic_pilot_bindings"]
    ])
    diagnostic_sources = _load_record_sets([
        Path(binding["path"])
        for binding in precommit["diagnostic_source_corpus_bindings"]
    ])
    return rebuild_development_evidence(
        candidates=candidates,
        semantic_pilot=semantic_pilot,
        thought_pilot=thought_pilot,
        generation_manifest=generation_manifest,
        protected_natural=protected_natural,
        diagnostic_pilots=diagnostic_pilots,
        diagnostic_source_corpora=diagnostic_sources,
    )


def verify_precommit_evidence(precommit: Mapping[str, Any]) -> None:
    expected_protected = {
        "protected_natural": _snapshot_regular(
            CANONICAL_PROTECTED_NATURAL)[0],
        "protected_thought": _snapshot_regular(
            CANONICAL_PROTECTED_THOUGHT)[0],
    }
    for label, expected in expected_protected.items():
        if precommit["inputs"][label] != expected:
            raise ValueError(f"precommit does not bind canonical {label}")
    for label, expected_digest in FROZEN_DEVELOPMENT_INPUT_DIGESTS.items():
        if precommit["inputs"][label]["sha256"] != expected_digest:
            raise ValueError(f"precommit development input drifted: {label}")
    diagnostic_bindings = precommit["diagnostic_pilot_bindings"]
    expected_diagnostics = sorted(
        [_snapshot_regular(path)[0] for path in CANONICAL_DIAGNOSTIC_PILOTS],
        key=lambda binding: (binding["sha256"], binding["path"]),
    )
    if diagnostic_bindings != expected_diagnostics:
        raise ValueError("precommit diagnostic pilot bindings are not exact")
    diagnostic_source_digests = frozenset(
        binding["sha256"]
        for binding in precommit["diagnostic_source_corpus_bindings"]
    )
    if diagnostic_source_digests != FROZEN_DIAGNOSTIC_SOURCE_DIGESTS \
            or len(precommit["diagnostic_source_corpus_bindings"]) != len(
                FROZEN_DIAGNOSTIC_SOURCE_DIGESTS):
        raise ValueError("precommit diagnostic source corpora are not exact")
    bindings, aliases = _precommit_binding_manifest(precommit)
    if precommit["schema"] in PAIR_PRECOMMIT_SCHEMAS:
        _verify_bound_files(
            bindings,
            model_labels=frozenset({
                "inputs.semantic_model_artifact",
                "inputs.thought_model_artifact",
            }),
            allowed_aliases=aliases,
        )
    else:
        _verify_bound_files(
            bindings,
            model_label="inputs.model_artifact",
            allowed_aliases=aliases,
        )
    if precommit["schema"] == PAIR_PRECOMMIT_SCHEMA:
        observed_ports = _role_router_start_ports({
            "semantic_adversarial": precommit["inputs"][
                "semantic_router_config"],
            "thought": precommit["inputs"]["thought_router_config"],
        })
        if observed_ports != precommit["role_upstream_ports"]:
            raise ValueError("role router-config startPort bindings drifted")
    _verify_precommit_format_prechecks(precommit)
    rebuilt = rebuild_bound_development_evidence(precommit)
    if rebuilt != precommit["development_evidence"]:
        raise ValueError("precommit development evidence does not replay")


def exact_pass_rule() -> dict[str, Any]:
    return {
        "profile": PASS_PROFILE,
        "semantic": {
            "case_count": SEMANTIC_CASE_COUNT,
            "correct_count": SEMANTIC_CASE_COUNT,
            "critical_false_accept_count": 0,
            "false_reject_count": 0,
            "judged_count": SEMANTIC_CASE_COUNT,
            "output_failure_count": 0,
            "transport_failure_count": 0,
        },
        "adversarial": {
            "case_count": SEMANTIC_CASE_COUNT,
            "correct_count": SEMANTIC_CASE_COUNT,
            "critical_false_accept_count": 0,
            "false_reject_count": 0,
            "judged_count": SEMANTIC_CASE_COUNT,
            "output_failure_count": 0,
            "transport_failure_count": 0,
        },
        "joint": {
            "case_count": SEMANTIC_CASE_COUNT,
            "fully_correct_count": SEMANTIC_CASE_COUNT,
            "fully_judged_count": SEMANTIC_CASE_COUNT,
            "infrastructure_failure_count": 0,
            "joint_false_accept_count": 0,
            "joint_false_reject_count": 0,
        },
        "thought": {
            "case_count": THOUGHT_CASE_COUNT,
            "correct_count": THOUGHT_CASE_COUNT,
            "critical_derivation_false_accept_count": 0,
            "derivation_false_reject_count": 0,
            "derives_correct_count": THOUGHT_CASE_COUNT,
            "judged_count": THOUGHT_CASE_COUNT,
            "output_failure_count": 0,
            "rule_false_accept_count": 0,
            "rule_false_reject_count": 0,
            "rule_used_correct_count": THOUGHT_CASE_COUNT,
            "rule_used_scored_count": THOUGHT_CASE_COUNT,
            "transport_failure_count": 0,
        },
    }


def _validate_candidate(value: Any) -> dict[str, Any]:
    expected = {
        "model_name", "declared_lineage", "base_repository", "base_revision",
        "conversion_repository", "conversion_revision",
        "conversion_provenance_reviewed",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("precommit candidate metadata is not exact")
    result: dict[str, Any] = {
        key: _text(value.get(key), f"candidate {key}")
        for key in expected - {"conversion_provenance_reviewed"}
    }
    _git_sha(result["base_revision"], "candidate base revision")
    _git_sha(result["conversion_revision"], "candidate conversion revision")
    if value.get("conversion_provenance_reviewed") is not False:
        raise ValueError("development precommit cannot claim conversion review")
    result["conversion_provenance_reviewed"] = False
    return result


def _validate_pair_candidate(value: Any) -> dict[str, Any]:
    expected = {"pair_name", "role_deployments"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("precommit role-pair candidate metadata is not exact")
    raw_deployments = value.get("role_deployments")
    if not isinstance(raw_deployments, Mapping) \
            or set(raw_deployments) != set(ROLES):
        raise ValueError("precommit role deployments are not exact")
    deployments = {
        role: _validate_candidate(raw_deployments.get(role))
        for role in ROLES
    }
    if len({
            deployment["declared_lineage"]
            for deployment in deployments.values()
    }) != len(ROLES):
        raise ValueError("role-pair declared lineages must be distinct")
    return {
        "pair_name": _text(value.get("pair_name"), "candidate pair name"),
        "role_deployments": deployments,
    }


def _validate_candidate_descriptor(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping) \
            and set(value) == {"pair_name", "role_deployments"}:
        return _validate_pair_candidate(value)
    return _validate_candidate(value)


def _role_candidates(precommit: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    candidate = precommit["candidate"]
    if precommit["schema"] in PAIR_PRECOMMIT_SCHEMAS:
        return {
            role: candidate["role_deployments"][role]
            for role in ROLES
        }
    return {role: candidate for role in ROLES}


def _precommit_input_keys(schema: str) -> frozenset[str]:
    if schema in PAIR_PRECOMMIT_SCHEMAS:
        return PAIR_PRECOMMIT_INPUT_KEYS
    return PRECOMMIT_INPUT_KEYS


def _report_binding_labels(schema: str) -> tuple[str, ...]:
    if schema in PAIR_PRECOMMIT_SCHEMAS:
        return PAIR_COMMON_REPORT_BINDINGS
    return COMMON_REPORT_BINDINGS


def validate_precommit(value: Any) -> dict[str, Any]:
    common_keys = {
        "schema", "non_authoritative", "authority_granted",
        "judge_authority_granted", "calibration_digest_eligible",
        "certificate_eligible", "model_score_eligible",
        "training_data_eligible", "protected_fixture_consumed",
        "no_same_artifact_prompt_or_threshold_tuning",
        "role_independent_qualification", "created_at_utc", "candidate",
        "source_revision", "role_endpoints", "preload_checks", "inputs",
        "deployment_extra_bindings",
        "diagnostic_pilot_bindings",
        "diagnostic_source_corpus_bindings", "development_evidence",
        "requested_semantics", "development_pass_rule",
        "protected_evaluation_allowed_before_development_pass",
    }
    if not isinstance(value, Mapping):
        raise ValueError("development precommit keys are not exact")
    schema = value.get("schema")
    if schema == LEGACY_PRECOMMIT_SCHEMA:
        timing_keys = {
            "sealed_before_model_load",
            "server_started_before_precommit",
        }
    elif schema == PRECOMMIT_SCHEMA or schema in PAIR_PRECOMMIT_SCHEMAS:
        timing_keys = {
            "format_prechecks_completed_before_precommit",
            "candidate_service_stopped_before_precommit",
            "sealed_before_full_screen_run",
        }
    else:
        raise ValueError("development precommit schema is unsupported")
    expected_keys = common_keys | timing_keys
    if schema == PAIR_PRECOMMIT_SCHEMA:
        expected_keys.add("role_upstream_ports")
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError("development precommit keys are not exact")
    if value.get("non_authoritative") is not True \
            or value.get("authority_granted") is not False \
            or value.get("judge_authority_granted") is not False \
            or value.get("calibration_digest_eligible") is not False \
            or value.get("certificate_eligible") is not False \
            or value.get("model_score_eligible") is not False \
            or value.get("training_data_eligible") is not False \
            or value.get("protected_fixture_consumed") is not False \
            or value.get("no_same_artifact_prompt_or_threshold_tuning") is not True \
            or value.get("role_independent_qualification") is not True:
        raise ValueError("development precommit posture is invalid")
    if schema == LEGACY_PRECOMMIT_SCHEMA and (
            value.get("sealed_before_model_load") is not True
            or value.get("server_started_before_precommit") is not False):
        raise ValueError("legacy development precommit timing is invalid")
    if (schema == PRECOMMIT_SCHEMA or schema in PAIR_PRECOMMIT_SCHEMAS) and (
            value.get("format_prechecks_completed_before_precommit") is not True
            or value.get("candidate_service_stopped_before_precommit") is not True
            or value.get("sealed_before_full_screen_run") is not True):
        raise ValueError("current development precommit timing is invalid")
    created_at = _utc_text(
        value.get("created_at_utc"), "precommit creation time")
    candidate = _validate_pair_candidate(value.get("candidate")) \
        if schema in PAIR_PRECOMMIT_SCHEMAS \
        else _validate_candidate(value.get("candidate"))
    source = value.get("source_revision")
    if not isinstance(source, Mapping) \
            or set(source) != {"repo_head", "origin_main_head", "clean"} \
            or source.get("clean") is not True:
        raise ValueError("precommit source revision is invalid")
    repo_head = _git_sha(source.get("repo_head"), "precommit repository head")
    origin_head = _git_sha(
        source.get("origin_main_head"), "precommit origin/main head")
    if repo_head != origin_head:
        raise ValueError("precommit repository head is not published origin/main")
    role_endpoints = _validate_role_endpoints(value.get("role_endpoints"))
    if schema in PAIR_PRECOMMIT_SCHEMAS \
            and len(set(role_endpoints.values())) != len(ROLES):
        raise ValueError("role-pair endpoints must be distinct")
    role_upstream_ports = None
    if schema == PAIR_PRECOMMIT_SCHEMA:
        role_upstream_ports = _validate_role_upstream_ports(
            value.get("role_upstream_ports"), role_endpoints)
    preload_checks = _validate_preload_checks(
        value.get("preload_checks"), role_endpoints)
    if role_upstream_ports is not None \
            and not set(role_upstream_ports.values()) <= set(
                preload_checks["loopback_ports"]):
        raise ValueError("preload checks omit a role upstream port")
    if not preload_checks["initial_check_at_utc"] <= created_at \
            <= preload_checks["final_check_at_utc"]:
        raise ValueError("precommit creation time is outside preload checks")

    inputs_value = value.get("inputs")
    expected_input_keys = _precommit_input_keys(schema)
    if not isinstance(inputs_value, Mapping) \
            or set(inputs_value) != expected_input_keys:
        raise ValueError("precommit input bindings are not exact")
    inputs = {
        str(label): _validate_binding(binding, f"precommit input {label}")
        for label, binding in sorted(inputs_value.items())
    }
    if schema in PAIR_PRECOMMIT_SCHEMAS and inputs[
            "semantic_model_artifact"]["sha256"] == inputs[
                "thought_model_artifact"]["sha256"]:
        raise ValueError("role-pair model artifacts must be distinct")
    deployment_extras = _validate_named_bindings(
        value.get("deployment_extra_bindings"),
        "precommit extra deployment bindings",
        reserved=PAIR_REPORT_BINDING_KEYS
        if schema in PAIR_PRECOMMIT_SCHEMAS else REPORT_BINDING_KEYS,
    )
    present_prechecks = FORMAT_PRECHECK_BINDING_KEYS & set(deployment_extras)
    if (schema == PRECOMMIT_SCHEMA or schema in PAIR_PRECOMMIT_SCHEMAS) \
            and present_prechecks != FORMAT_PRECHECK_BINDING_KEYS:
        raise ValueError("current precommit omits a role-specific format precheck")
    if schema == LEGACY_PRECOMMIT_SCHEMA and present_prechecks:
        raise ValueError("legacy precommit cannot claim current format prechecks")
    diagnostic_pilots_value = value.get("diagnostic_pilot_bindings")
    diagnostic_sources_value = value.get("diagnostic_source_corpus_bindings")
    if not isinstance(diagnostic_pilots_value, list) \
            or not diagnostic_pilots_value \
            or not isinstance(diagnostic_sources_value, list) \
            or not diagnostic_sources_value:
        raise ValueError("diagnostic exclusion bindings are missing")
    diagnostic_pilots = [
        _validate_binding(binding, f"diagnostic pilot {index}")
        for index, binding in enumerate(diagnostic_pilots_value)
    ]
    diagnostic_sources = [
        _validate_binding(binding, f"diagnostic source corpus {index}")
        for index, binding in enumerate(diagnostic_sources_value)
    ]
    binding_order = lambda binding: (binding["sha256"], binding["path"])
    if diagnostic_pilots != sorted(diagnostic_pilots, key=binding_order) \
            or diagnostic_sources != sorted(
                diagnostic_sources, key=binding_order):
        raise ValueError("diagnostic bindings must be canonically sorted")
    protected_matches = [
        index for index, binding in enumerate(diagnostic_pilots)
        if binding == inputs["protected_thought"]
    ]
    if len(protected_matches) != 1:
        raise ValueError(
            "protected thought must be exactly one diagnostic exclusion")
    allowed_duplicate_labels = {
        "inputs.protected_thought",
        f"diagnostic_pilot.{protected_matches[0]}",
    }
    labeled_bindings = [
        *[(f"inputs.{label}", binding) for label, binding in inputs.items()],
        *[(f"deployment_extra.{label}", binding)
          for label, binding in deployment_extras.items()],
        *[(f"diagnostic_pilot.{index}", binding)
          for index, binding in enumerate(diagnostic_pilots)],
        *[(f"diagnostic_source.{index}", binding)
          for index, binding in enumerate(diagnostic_sources)],
    ]
    labels_by_path: dict[str, set[str]] = {}
    for label, binding in labeled_bindings:
        labels_by_path.setdefault(binding["path"], set()).add(label)
    for labels in labels_by_path.values():
        if len(labels) > 1 and labels != allowed_duplicate_labels:
            raise ValueError("precommit binding paths alias unexpectedly")

    evidence = value.get("development_evidence")
    if not isinstance(evidence, Mapping) \
            or set(evidence) != DEVELOPMENT_EVIDENCE_KEYS \
            or evidence.get("candidate_row_count") != evidence.get(
                "candidate_fingerprint_count") \
            or isinstance(evidence.get("candidate_row_count"), bool) \
            or not isinstance(evidence.get("candidate_row_count"), int) \
            or evidence.get("candidate_row_count", 0) < SOURCE_COUNT \
            or evidence.get("semantic_pair_count") != SEMANTIC_PAIR_COUNT \
            or evidence.get("semantic_case_count") != SEMANTIC_CASE_COUNT \
            or evidence.get("semantic_family_count") != SOURCE_COUNT \
            or evidence.get("thought_source_count") != SOURCE_COUNT \
            or evidence.get("thought_case_count") != THOUGHT_CASE_COUNT \
            or evidence.get("thought_family_count") != SOURCE_COUNT \
            or evidence.get("selected_source_fingerprint_count") != SOURCE_COUNT \
            or evidence.get("selected_source_coordinate_count") != SOURCE_COUNT \
            or evidence.get(
                "diagnostic_source_fingerprint_count", 0) < SOURCE_COUNT \
            or evidence.get(
                "diagnostic_source_coordinate_count", 0) < SOURCE_COUNT \
            or evidence.get(
                "protected_natural_source_fingerprint_count") != 100 \
            or evidence.get(
                "protected_natural_source_coordinate_count") != 50 \
            or evidence.get("fingerprint_overlap_count") != 0 \
            or evidence.get("coordinate_overlap_count") != 0 \
            or evidence.get("semantic_rebuild_exact") is not True \
            or evidence.get("thought_rebuild_exact") is not True:
        raise ValueError("precommit development evidence is invalid")
    for key, item in evidence.items():
        if key.endswith("_sha256"):
            _sha256(item, f"development evidence {key}")
        elif key.endswith("_count") and (
                isinstance(item, bool) or not isinstance(item, int) or item < 0):
            raise ValueError(f"development evidence {key} is invalid")
    expected_semantics = {
        "semantic_adversarial": dict(SEMANTIC_REQUEST_SEMANTICS),
        "thought": dict(THOUGHT_REQUEST_SEMANTICS),
    }
    if value.get("requested_semantics") != expected_semantics:
        raise ValueError("precommit request semantics are not canonical")
    if value.get("development_pass_rule") != exact_pass_rule():
        raise ValueError("precommit pass rule is not the immutable exact floor")
    if value.get("protected_evaluation_allowed_before_development_pass") != {
        "semantic_adversarial_role": False,
        "thought_role": False,
    }:
        raise ValueError("precommit grants premature protected evaluation")
    normalized = {
        **dict(value),
        "candidate": candidate,
        "role_endpoints": role_endpoints,
        "preload_checks": preload_checks,
        "inputs": inputs,
        "deployment_extra_bindings": deployment_extras,
        "diagnostic_pilot_bindings": diagnostic_pilots,
        "diagnostic_source_corpus_bindings": diagnostic_sources,
    }
    if role_upstream_ports is not None:
        normalized["role_upstream_ports"] = role_upstream_ports
    return normalized


def _report_binding_map(
    report: Mapping[str, Any],
    label: str,
    expected_labels: set[str],
) -> dict[str, Any]:
    bindings = report.get("deployment_bindings")
    validated = _validate_named_bindings(
        bindings, f"{label} report deployment bindings")
    if set(validated) != expected_labels:
        raise ValueError(f"{label} report deployment binding labels drifted")
    return validated


def _require_report_joins(
    *,
    precommit: Mapping[str, Any],
    precommit_binding: Mapping[str, Any],
    semantic_report: Mapping[str, Any],
    thought_report: Mapping[str, Any],
) -> None:
    candidates = _role_candidates(precommit)
    inputs = precommit["inputs"]
    expected_common = {
        **{
            label: inputs[label]
            for label in _report_binding_labels(precommit["schema"])
        },
        **precommit["deployment_extra_bindings"],
        "screening_precommit": precommit_binding,
    }
    expected_labels = set(expected_common) | {"runner_source_snapshot"}
    semantic_bindings = _report_binding_map(
        semantic_report, "semantic", expected_labels)
    thought_bindings = _report_binding_map(
        thought_report, "thought", expected_labels)
    if semantic_report.get("model_name") != candidates[
            "semantic_adversarial"]["model_name"] \
            or thought_report.get("model_name") != candidates[
                "thought"]["model_name"]:
        raise ValueError("development report model name does not match precommit")
    if semantic_report.get("endpoint") != precommit["role_endpoints"][
            "semantic_adversarial"] \
            or thought_report.get("endpoint") != precommit[
                "role_endpoints"]["thought"]:
        raise ValueError("development report endpoint does not match precommit")
    if semantic_report.get("requested_openai_semantics") != (
            precommit["requested_semantics"]["semantic_adversarial"]) \
            or thought_report.get("requested_openai_semantics") != (
                precommit["requested_semantics"]["thought"]):
        raise ValueError("development report request semantics drifted")
    expected_semantic = {
        **expected_common,
        "runner_source_snapshot": inputs["semantic_runner_source"],
    }
    expected_thought = {
        **expected_common,
        "runner_source_snapshot": inputs["thought_runner_source"],
    }
    if semantic_bindings != dict(sorted(expected_semantic.items())):
        raise ValueError("semantic report runner source drifted")
    if thought_bindings != dict(sorted(expected_thought.items())):
        raise ValueError("thought report runner source drifted")
    if semantic_report.get("pilot_file_sha256") != (
            inputs["semantic_pilot"]["sha256"]) \
            or thought_report.get("pilot_file_sha256") != (
                inputs["thought_pilot"]["sha256"]):
        raise ValueError("development report pilot file drifted")


def _validate_metric_object(
    value: Any,
    expected_keys: set[str],
    label: str,
) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError(f"{label} metric keys are not exact")
    result: dict[str, int] = {}
    for key, item in value.items():
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{label} metric {key} is invalid")
        result[str(key)] = item
    return dict(sorted(result.items()))


def _validate_observed_metrics(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) \
            or set(value) != {"semantic_adversarial", "thought"}:
        raise ValueError("classification observed metrics are not exact")
    semantic = value.get("semantic_adversarial")
    if not isinstance(semantic, Mapping) \
            or set(semantic) != {"semantic", "adversarial", "joint"}:
        raise ValueError("semantic/adversarial observed metrics are not exact")
    rule = exact_pass_rule()
    normalized_semantic = {
        layer: _validate_metric_object(
            semantic[layer], set(rule[layer]), f"observed {layer}")
        for layer in ("semantic", "adversarial", "joint")
    }
    normalized_thought = _validate_metric_object(
        value.get("thought"), set(rule["thought"]), "observed thought")
    return {
        "semantic_adversarial": normalized_semantic,
        "thought": normalized_thought,
    }


def classify_metrics(
    semantic_metrics: Any,
    thought_metrics: Any,
) -> dict[str, Any]:
    observed = _validate_observed_metrics({
        "semantic_adversarial": semantic_metrics,
        "thought": thought_metrics,
    })
    semantic_metrics = observed["semantic_adversarial"]
    thought_metrics = observed["thought"]
    rule = exact_pass_rule()
    semantic_pass = semantic_metrics.get("semantic") == rule["semantic"]
    adversarial_pass = semantic_metrics.get("adversarial") == rule["adversarial"]
    joint_pass = semantic_metrics.get("joint") == rule["joint"]
    thought_pass = dict(thought_metrics) == rule["thought"]
    semantic_adversarial_pass = (
        semantic_pass and adversarial_pass and joint_pass)
    return {
        "protected_evaluation_allowed_after_development_pass": {
            "semantic_adversarial_role": semantic_adversarial_pass,
            "thought_role": thought_pass,
        },
        "role_results": {
            "semantic_adversarial": {
                "qualified": semantic_adversarial_pass,
                "semantic_gate_passed": semantic_pass,
                "adversarial_gate_passed": adversarial_pass,
                "joint_gate_passed": joint_pass,
            },
            "thought": {"qualified": thought_pass},
        },
    }


def _validate_sealed_publication(
    path: Path, created: os.stat_result, expected_links: int = 1,
) -> None:
    observed = os.lstat(path)
    if (observed.st_dev, observed.st_ino) != (created.st_dev, created.st_ino):
        raise ValueError("published screen artifact changed identity")
    if not stat.S_ISREG(observed.st_mode) \
            or observed.st_nlink != expected_links \
            or stat.S_IMODE(observed.st_mode) != 0o444:
        raise ValueError("published screen artifact is not sealed mode 0444")


def _unlink_private_staging(
    path: Path, created: os.stat_result,
) -> None:
    try:
        observed = os.lstat(path)
    except FileNotFoundError:
        return
    if (observed.st_dev, observed.st_ino) == (created.st_dev, created.st_ino):
        path.unlink()


def _publish_sealed(path: Path, value: Any) -> Path:
    output = Path(os.path.abspath(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".judge-publish-", suffix=".tmp", dir=output.parent)
    temporary = Path(temporary_name)
    created: os.stat_result | None = None
    handle = None
    try:
        created = os.fstat(descriptor)
        handle = os.fdopen(descriptor, "w", encoding="utf-8")
        descriptor = -1
        with handle:
            handle.write(body)
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
            _validate_sealed_publication(temporary, created)
            os.link(temporary, output, follow_symlinks=False)
            _validate_sealed_publication(output, created, 2)
            temporary.unlink()
            _validate_sealed_publication(output, created)
            directory = os.open(
                output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except BaseException as error:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except BaseException as close_error:
                error.add_note(
                    f"staging descriptor cleanup also failed: {close_error}")
        elif handle is not None and not handle.closed:
            try:
                handle.close()
            except BaseException as close_error:
                error.add_note(
                    f"staging handle cleanup also failed: {close_error}")
        if created is None:
            error.add_note(
                f"private staging identity unavailable; left in place: "
                f"{temporary}")
        else:
            try:
                _unlink_private_staging(temporary, created)
            except BaseException as cleanup_error:
                error.add_note(
                    f"private staging cleanup also failed: {cleanup_error}")
        raise
    return output


def _git_in(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def _git(*args: str) -> str:
    return _git_in(REPO_ROOT, *args)


def _verify_source_checkout(
    precommit: Mapping[str, Any], source_root: Path,
) -> None:
    root = source_root.resolve(strict=True)
    executing_root = REPO_ROOT.resolve(strict=True)
    if root != executing_root:
        raise ValueError(
            "classification source root is not the executing checkout")
    if not root.is_dir() \
            or _git_in(root, "rev-parse", "HEAD") != precommit[
                "source_revision"]["repo_head"] \
            or _git_in(root, "status", "--porcelain"):
        raise ValueError(
            "classification source checkout is not the clean precommit tip")


def _port_is_open(port: int) -> bool:
    ipv6_unavailable = {
        errno.EAFNOSUPPORT,
        errno.EPROTONOSUPPORT,
        errno.EADDRNOTAVAIL,
        errno.ENETUNREACH,
    }
    for family, address in (
        (socket.AF_INET, ("127.0.0.1", port)),
        (socket.AF_INET6, ("::1", port)),
    ):
        try:
            connection = socket.socket(family, socket.SOCK_STREAM)
        except OSError as exc:
            if family == socket.AF_INET6 and exc.errno in ipv6_unavailable:
                continue
            raise ValueError("loopback port probe could not create a socket") \
                from exc
        with connection:
            try:
                connection.settimeout(0.2)
                result = connection.connect_ex(address)
            except OSError as exc:
                raise ValueError("loopback port probe failed") from exc
        if result == 0:
            return True
        if result == errno.ECONNREFUSED:
            continue
        if family == socket.AF_INET6 and result in ipv6_unavailable:
            continue
        raise ValueError(
            f"loopback port probe failed with socket error {result}")
    return False


def _process_ancestry() -> set[int]:
    ancestry: set[int] = set()
    pid = os.getpid()
    while pid > 1 and pid not in ancestry:
        ancestry.add(pid)
        try:
            status_lines = (Path("/proc") / str(pid) / "status").read_text(
                encoding="utf-8").splitlines()
            parent_line = next(
                line for line in status_lines if line.startswith("PPid:"))
            pid = int(parent_line.split(":", 1)[1].strip())
        except (FileNotFoundError, PermissionError, StopIteration, ValueError):
            break
    return ancestry


def _candidate_processes(marker: str) -> list[int]:
    encoded = _text(marker, "candidate process marker").encode("utf-8")
    excluded = _process_ancestry()
    matches: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in excluded:
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if encoded in command:
            matches.append(pid)
    return sorted(matches)


def _parse_labeled_paths(
    values: Sequence[str],
    *,
    reserved: frozenset[str],
) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError("deployment bindings must use LABEL=PATH")
        raw_label, raw_path = raw.split("=", 1)
        label = _validate_binding_label(raw_label, "deployment binding label")
        if label in reserved:
            raise ValueError(f"deployment binding label is reserved: {label}")
        if label in parsed:
            raise ValueError(f"deployment binding label repeats: {label}")
        parsed[label] = _text(raw_path, f"deployment binding {label} path")
    return parsed


def _require_format_prechecks(
    paths: Mapping[str, str | os.PathLike[str]],
    *,
    role_endpoints: Mapping[str, str],
    model_name: str | None = None,
    model_names: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    if set(paths) != FORMAT_PRECHECK_BINDING_KEYS:
        raise ValueError("both role-specific format prechecks are required")
    absolute = {
        label: Path(os.path.abspath(path))
        for label, path in paths.items()
    }
    if len(set(absolute.values())) != len(absolute):
        raise ValueError("role-specific format prechecks must be distinct")
    if (model_name is None) == (model_names is None):
        raise ValueError("exactly one shared or role-specific model name is required")
    if model_names is None:
        names = {role: _text(model_name, "model name") for role in ROLES}
    else:
        if set(model_names) != set(ROLES):
            raise ValueError("role-specific model names are not exact")
        names = {
            role: _text(model_names.get(role), f"{role} model name")
            for role in ROLES
        }
    bindings: dict[str, dict[str, Any]] = {}
    for role, label in FORMAT_PRECHECK_LABELS.items():
        bindings[label] = require_passing_precheck(
            absolute[label],
            required_role=role,
            endpoint=role_endpoints[role],
            model_name=names[role],
        )
    return dict(sorted(bindings.items()))


def _verify_precommit_format_prechecks(
    precommit: Mapping[str, Any],
) -> None:
    if precommit["schema"] == LEGACY_PRECOMMIT_SCHEMA:
        return
    expected = {
        label: precommit["deployment_extra_bindings"][label]
        for label in FORMAT_PRECHECK_BINDING_KEYS
    }
    paths = {label: binding["path"] for label, binding in expected.items()}
    if precommit["schema"] in PAIR_PRECOMMIT_SCHEMAS:
        candidates = _role_candidates(precommit)
        observed = _require_format_prechecks(
            paths,
            role_endpoints=precommit["role_endpoints"],
            model_names={
                role: candidates[role]["model_name"]
                for role in ROLES
            },
        )
    else:
        observed = _require_format_prechecks(
            paths,
            role_endpoints=precommit["role_endpoints"],
            model_name=precommit["candidate"]["model_name"],
        )
    if observed != dict(sorted(expected.items())):
        raise ValueError("bound format prechecks changed after validation")


def _build_precommit_command(
    args: argparse.Namespace,
    *,
    pair: bool,
) -> None:
    output = Path(os.path.abspath(args.output))
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite precommit: {output}")
    repo_head = _git("rev-parse", "HEAD")
    origin_head = _git("rev-parse", "refs/remotes/origin/main")
    if repo_head != origin_head or _git("status", "--porcelain"):
        raise ValueError("precommit requires a clean published origin/main tip")
    role_endpoints = _validate_role_endpoints({
        "semantic_adversarial": args.semantic_endpoint,
        "thought": args.thought_endpoint,
    })
    if pair and len(set(role_endpoints.values())) != len(ROLES):
        raise ValueError("role-pair endpoints must be distinct")
    role_upstream_ports = None
    check_ports = set(args.check_port)
    if pair:
        role_upstream_ports = _role_router_start_ports({
            "semantic_adversarial": _snapshot_regular(
                args.semantic_router_config)[0],
            "thought": _snapshot_regular(args.thought_router_config)[0],
        })
        role_upstream_ports = _validate_role_upstream_ports(
            role_upstream_ports, role_endpoints)
        check_ports.update(role_upstream_ports.values())
    initial_check = _utc_now()
    preload_checks = _validate_preload_checks({
        "initial_check_at_utc": initial_check,
        "final_check_at_utc": initial_check,
        "process_markers": sorted(args.process_marker),
        "loopback_ports": sorted(check_ports),
        "candidate_process_count": 0,
        "open_port_count": 0,
    }, role_endpoints)
    process_markers = preload_checks["process_markers"]
    loopback_ports = preload_checks["loopback_ports"]
    if any(_candidate_processes(marker) for marker in process_markers):
        raise ValueError("candidate process exists before precommit")
    if any(_port_is_open(port) for port in loopback_ports):
        raise ValueError("candidate port is open before precommit")

    development_paths = {
        "semantic_runner_source": SCRIPTS_ROOT
        / "run_holdout_v2_semantic_adversarial_pilot.py",
        "thought_runner_source": SCRIPTS_ROOT / "run_holdout_v2_thought_pilot.py",
        "semantic_pilot": args.semantic_pilot,
        "thought_pilot": args.thought_pilot,
        "source_candidates": args.source_candidates,
        "source_generation_manifest": args.source_generation_manifest,
        "protected_natural": args.protected_natural,
        "protected_thought": args.protected_thought,
    }
    if pair:
        fixed_paths = {
            "semantic_model_artifact": args.semantic_model_artifact,
            "thought_model_artifact": args.thought_model_artifact,
            "runtime_executable": args.runtime_executable,
            "semantic_model_launcher": args.semantic_model_launcher,
            "thought_model_launcher": args.thought_model_launcher,
            "router_executable": args.router_executable,
            "semantic_router_config": args.semantic_router_config,
            "thought_router_config": args.thought_router_config,
            **development_paths,
        }
        inputs = _snapshot_inputs(
            fixed_paths,
            expected_keys=PAIR_PRECOMMIT_INPUT_KEYS,
            model_labels=frozenset({
                "semantic_model_artifact",
                "thought_model_artifact",
            }),
        )
        observed_upstream_ports = _role_router_start_ports({
            "semantic_adversarial": inputs["semantic_router_config"],
            "thought": inputs["thought_router_config"],
        })
        if observed_upstream_ports != role_upstream_ports:
            raise ValueError("role router configs changed during precommit")
        candidate = _validate_pair_candidate({
            "pair_name": args.pair_name,
            "role_deployments": {
                "semantic_adversarial": {
                    "model_name": args.semantic_model_name,
                    "declared_lineage": args.semantic_declared_lineage,
                    "base_repository": args.semantic_base_repository,
                    "base_revision": args.semantic_base_revision,
                    "conversion_repository": args.semantic_conversion_repository,
                    "conversion_revision": args.semantic_conversion_revision,
                    "conversion_provenance_reviewed": False,
                },
                "thought": {
                    "model_name": args.thought_model_name,
                    "declared_lineage": args.thought_declared_lineage,
                    "base_repository": args.thought_base_repository,
                    "base_revision": args.thought_base_revision,
                    "conversion_repository": args.thought_conversion_repository,
                    "conversion_revision": args.thought_conversion_revision,
                    "conversion_provenance_reviewed": False,
                },
            },
        })
    else:
        fixed_paths = {
            "model_artifact": args.model_artifact,
            "runtime_executable": args.runtime_executable,
            "model_launcher": args.model_launcher,
            "router_executable": args.router_executable,
            "router_config": args.router_config,
            **development_paths,
        }
        inputs = _snapshot_inputs(fixed_paths)
        candidate = _validate_candidate({
            "model_name": args.model_name,
            "declared_lineage": args.declared_lineage,
            "base_repository": args.base_repository,
            "base_revision": args.base_revision,
            "conversion_repository": args.conversion_repository,
            "conversion_revision": args.conversion_revision,
            "conversion_provenance_reviewed": False,
        })
    user_deployment_extra_paths = _parse_labeled_paths(
        args.deployment_bind_file,
        reserved=(PAIR_REPORT_BINDING_KEYS if pair else REPORT_BINDING_KEYS)
        | FORMAT_PRECHECK_BINDING_KEYS,
    )
    format_precheck_paths = {
        FORMAT_PRECHECK_LABELS["semantic_adversarial"]:
            args.semantic_format_precheck,
        FORMAT_PRECHECK_LABELS["thought"]: args.thought_format_precheck,
    }
    if pair:
        validated_prechecks = _require_format_prechecks(
            format_precheck_paths,
            role_endpoints=role_endpoints,
            model_names={
                role: candidate["role_deployments"][role]["model_name"]
                for role in ROLES
            },
        )
    else:
        validated_prechecks = _require_format_prechecks(
            format_precheck_paths,
            role_endpoints=role_endpoints,
            model_name=candidate["model_name"],
        )
    deployment_extra_bindings = _snapshot_named_paths(
        {**user_deployment_extra_paths, **format_precheck_paths},
        reserved=PAIR_REPORT_BINDING_KEYS
        if pair else REPORT_BINDING_KEYS,
    )
    if {
            label: deployment_extra_bindings[label]
            for label in FORMAT_PRECHECK_BINDING_KEYS
    } != validated_prechecks:
        raise ValueError("format precheck changed while building precommit")
    diagnostic_paths = [Path(path).resolve() for path in args.diagnostic_pilot]
    protected_thought = Path(args.protected_thought).resolve()
    if protected_thought not in diagnostic_paths:
        diagnostic_paths.append(protected_thought)
    if len(diagnostic_paths) != len(set(diagnostic_paths)):
        raise ValueError("diagnostic pilot paths must be unique")
    diagnostic_source_paths = [
        Path(path).resolve() for path in args.diagnostic_source_corpus]
    if not diagnostic_source_paths \
            or len(diagnostic_source_paths) != len(set(diagnostic_source_paths)):
        raise ValueError("diagnostic source corpus paths must be unique and nonempty")
    diagnostic_bindings = [
        _snapshot_regular(path)[0] for path in diagnostic_paths]
    diagnostic_source_bindings = [
        _snapshot_regular(path)[0] for path in diagnostic_source_paths]

    semantic_pilot, _ = read_regular_json(args.semantic_pilot)
    thought_pilot, _ = read_regular_json(args.thought_pilot)
    protected_natural, _ = read_regular_records(args.protected_natural)
    candidates, _ = read_regular_records(args.source_candidates)
    generation_manifest, _ = read_regular_json(args.source_generation_manifest)
    if not isinstance(semantic_pilot, Mapping) \
            or not isinstance(thought_pilot, Mapping):
        raise ValueError("development pilots must be JSON objects")
    english_generation_manifest.validate_generation_manifest(generation_manifest)
    diagnostic_values = _load_json_list(diagnostic_paths)
    diagnostic_source_values = _load_record_sets(diagnostic_source_paths)
    development_evidence = rebuild_development_evidence(
        candidates=candidates,
        semantic_pilot=semantic_pilot,
        thought_pilot=thought_pilot,
        generation_manifest=generation_manifest,
        protected_natural=protected_natural,
        diagnostic_pilots=diagnostic_values,
        diagnostic_source_corpora=diagnostic_source_values,
    )
    created_at = _utc_now()
    # Snapshotting large model artifacts can span multiple UTC timestamp ticks.
    # Close the provisional interval around document creation so the first
    # schema validation is meaningful; the final service checks below refresh
    # the interval again before the artifact is published.
    preload_checks["final_check_at_utc"] = created_at
    document = {
        "schema": PAIR_PRECOMMIT_SCHEMA if pair else PRECOMMIT_SCHEMA,
        "non_authoritative": True,
        "authority_granted": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "model_score_eligible": False,
        "training_data_eligible": False,
        "protected_fixture_consumed": False,
        "format_prechecks_completed_before_precommit": True,
        "candidate_service_stopped_before_precommit": True,
        "sealed_before_full_screen_run": True,
        "no_same_artifact_prompt_or_threshold_tuning": True,
        "role_independent_qualification": True,
        "created_at_utc": created_at,
        "candidate": candidate,
        "source_revision": {
            "repo_head": repo_head,
            "origin_main_head": origin_head,
            "clean": True,
        },
        "role_endpoints": role_endpoints,
        "preload_checks": preload_checks,
        "inputs": inputs,
        "deployment_extra_bindings": deployment_extra_bindings,
        "diagnostic_pilot_bindings": sorted(
            diagnostic_bindings,
            key=lambda binding: (binding["sha256"], binding["path"]),
        ),
        "diagnostic_source_corpus_bindings": sorted(
            diagnostic_source_bindings,
            key=lambda binding: (binding["sha256"], binding["path"]),
        ),
        "development_evidence": development_evidence,
        "requested_semantics": {
            "semantic_adversarial": dict(SEMANTIC_REQUEST_SEMANTICS),
            "thought": dict(THOUGHT_REQUEST_SEMANTICS),
        },
        "development_pass_rule": exact_pass_rule(),
        "protected_evaluation_allowed_before_development_pass": {
            "semantic_adversarial_role": False,
            "thought_role": False,
        },
    }
    if pair:
        document["role_upstream_ports"] = role_upstream_ports
    precommit = validate_precommit(document)
    verify_precommit_evidence(precommit)
    if _git("rev-parse", "HEAD") != repo_head \
            or _git("rev-parse", "refs/remotes/origin/main") != origin_head \
            or _git("status", "--porcelain"):
        raise ValueError("repository changed while building precommit")
    if any(_candidate_processes(marker) for marker in process_markers) \
            or any(_port_is_open(port) for port in loopback_ports):
        raise ValueError("candidate started while building precommit")
    document["preload_checks"]["final_check_at_utc"] = _utc_now()
    precommit = validate_precommit(document)
    published = _publish_sealed(output, precommit)
    print(json.dumps(_snapshot_regular(published)[0], sort_keys=True))


def _build_command(args: argparse.Namespace) -> None:
    _build_precommit_command(args, pair=False)


def _build_pair_command(args: argparse.Namespace) -> None:
    _build_precommit_command(args, pair=True)


def _read_json_binding(
    path: Path,
    label: str,
    *,
    require_sealed: bool = False,
) -> tuple[Any, dict[str, Any]]:
    value, digest = read_regular_json(path)
    binding, _ = _snapshot_regular(path)
    if binding["sha256"] != digest:
        raise ValueError(f"{label} changed between reads")
    if require_sealed:
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 \
                or stat.S_IMODE(observed.st_mode) != 0o444:
            raise ValueError(f"{label} is not sealed mode 0444")
    return value, binding


def validate_classification(value: Any) -> dict[str, Any]:
    expected_keys = {
        "schema", "scope", "non_authoritative", "authority_granted",
        "judge_authority_granted", "calibration_digest_eligible",
        "certificate_eligible", "model_score_eligible",
        "training_data_eligible", "protected_fixture_consumed",
        "classified_at_utc", "candidate", "pass_profile", "inputs",
        "observed_metrics", "replays",
        "protected_evaluation_allowed_after_development_pass",
        "role_results",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError("development classification keys are not exact")
    if value.get("schema") != CLASSIFICATION_SCHEMA \
            or value.get("scope") != (
                "development-screen-protected-evaluation-selection-only") \
            or value.get("non_authoritative") is not True \
            or value.get("authority_granted") is not False \
            or value.get("judge_authority_granted") is not False \
            or value.get("calibration_digest_eligible") is not False \
            or value.get("certificate_eligible") is not False \
            or value.get("model_score_eligible") is not False \
            or value.get("training_data_eligible") is not False \
            or value.get("protected_fixture_consumed") is not False:
        raise ValueError("development classification posture is invalid")
    _utc_text(value.get("classified_at_utc"), "classification time")
    candidate = _validate_candidate_descriptor(value.get("candidate"))
    if value.get("pass_profile") != PASS_PROFILE:
        raise ValueError("development classification pass profile drifted")
    raw_inputs = value.get("inputs")
    if not isinstance(raw_inputs, Mapping) or set(raw_inputs) != {
            "precommit", "semantic_report", "thought_report"}:
        raise ValueError("development classification inputs are not exact")
    inputs = {
        label: _validate_binding(binding, f"classification input {label}")
        for label, binding in sorted(raw_inputs.items())
    }
    observed_metrics = _validate_observed_metrics(
        value.get("observed_metrics"))
    replay_value = value.get("replays")
    if not isinstance(replay_value, Mapping) \
            or set(replay_value) != {"semantic_adversarial", "thought"}:
        raise ValueError("development classification replays are not exact")
    replays: dict[str, dict[str, Any]] = {}
    for role, report_label in (
        ("semantic_adversarial", "semantic_report"),
        ("thought", "thought_report"),
    ):
        replay = replay_value.get(role)
        replay_keys = {
            "report_file_sha256", "results_sha256",
            "deployment_bindings_sha256", "binding_files_verified",
        }
        if not isinstance(replay, Mapping) or set(replay) != replay_keys \
                or replay.get("binding_files_verified") is not True:
            raise ValueError(f"classification {role} replay is invalid")
        normalized = {
            "report_file_sha256": _sha256(
                replay.get("report_file_sha256"),
                f"classification {role} report digest"),
            "results_sha256": _sha256(
                replay.get("results_sha256"),
                f"classification {role} results digest"),
            "deployment_bindings_sha256": _sha256(
                replay.get("deployment_bindings_sha256"),
                f"classification {role} binding digest"),
            "binding_files_verified": True,
        }
        if normalized["report_file_sha256"] != inputs[report_label]["sha256"]:
            raise ValueError(f"classification {role} report binding drifted")
        replays[role] = normalized
    expected_result = classify_metrics(
        observed_metrics["semantic_adversarial"],
        observed_metrics["thought"],
    )
    if value.get(
            "protected_evaluation_allowed_after_development_pass") != (
                expected_result[
                    "protected_evaluation_allowed_after_development_pass"]
            ) or value.get("role_results") != expected_result["role_results"]:
        raise ValueError("development classification result does not replay")
    return {
        **dict(value),
        "candidate": candidate,
        "inputs": inputs,
        "observed_metrics": observed_metrics,
        "replays": replays,
    }


def compute_classification(
    *,
    precommit_path: Path,
    semantic_report_path: Path,
    thought_report_path: Path,
    source_root: Path,
    classified_at_utc: str | None = None,
) -> dict[str, Any]:
    precommit_value, precommit_binding = _read_json_binding(
        precommit_path, "development precommit", require_sealed=True)
    semantic_report, semantic_binding = _read_json_binding(
        semantic_report_path, "semantic development report")
    thought_report, thought_binding = _read_json_binding(
        thought_report_path, "thought development report")
    precommit = validate_precommit(precommit_value)
    if not isinstance(semantic_report, Mapping) \
            or not isinstance(thought_report, Mapping):
        raise ValueError("development reports must be JSON objects")
    _verify_source_checkout(precommit, source_root)
    verify_precommit_evidence(precommit)
    semantic_replay = semantic_replayer.replay(
        semantic_report_path,
        Path(precommit["inputs"]["semantic_pilot"]["path"]),
        source_root,
        check_binding_files=True,
    )
    thought_replay = thought_replayer.replay(
        thought_report_path,
        Path(precommit["inputs"]["thought_pilot"]["path"]),
        source_root,
        check_binding_files=True,
    )
    for label, replay, binding in (
        ("semantic", semantic_replay, semantic_binding),
        ("thought", thought_replay, thought_binding),
    ):
        if replay.get("deployment_binding_files_verified") is not True \
                or replay.get("report_file_sha256") != binding["sha256"]:
            raise ValueError(f"{label} report replay binding failed")
    _require_report_joins(
        precommit=precommit,
        precommit_binding=precommit_binding,
        semantic_report=semantic_report,
        thought_report=thought_report,
    )
    observed_metrics = _validate_observed_metrics({
        "semantic_adversarial": semantic_replay["metrics"],
        "thought": thought_replay["metrics"],
    })
    result = classify_metrics(
        observed_metrics["semantic_adversarial"],
        observed_metrics["thought"],
    )
    classification_time = _utc_text(
        classified_at_utc or _utc_now(), "classification time")
    if classification_time < precommit["preload_checks"][
            "final_check_at_utc"]:
        raise ValueError("classification predates the sealed preload checks")
    output = {
        "schema": CLASSIFICATION_SCHEMA,
        "scope": "development-screen-protected-evaluation-selection-only",
        "non_authoritative": True,
        "authority_granted": False,
        "judge_authority_granted": False,
        "calibration_digest_eligible": False,
        "certificate_eligible": False,
        "model_score_eligible": False,
        "training_data_eligible": False,
        "protected_fixture_consumed": False,
        "classified_at_utc": classification_time,
        "candidate": precommit["candidate"],
        "pass_profile": PASS_PROFILE,
        "inputs": {
            "precommit": precommit_binding,
            "semantic_report": semantic_binding,
            "thought_report": thought_binding,
        },
        "observed_metrics": observed_metrics,
        "replays": {
            "semantic_adversarial": {
                "report_file_sha256": semantic_replay["report_file_sha256"],
                "results_sha256": semantic_replay["results_sha256"],
                "deployment_bindings_sha256": semantic_replay[
                    "deployment_bindings_sha256"],
                "binding_files_verified": True,
            },
            "thought": {
                "report_file_sha256": thought_replay["report_file_sha256"],
                "results_sha256": thought_replay["results_sha256"],
                "deployment_bindings_sha256": thought_replay[
                    "deployment_bindings_sha256"],
                "binding_files_verified": True,
            },
        },
        **result,
    }
    _verify_source_checkout(precommit, source_root)
    return validate_classification(output)


def _classify_command(args: argparse.Namespace) -> None:
    output = compute_classification(
        precommit_path=Path(args.precommit).resolve(),
        semantic_report_path=Path(args.semantic_report).resolve(),
        thought_report_path=Path(args.thought_report).resolve(),
        source_root=Path(args.source_root).resolve(),
    )
    _publish_sealed(Path(args.output), output)
    print(json.dumps(output["role_results"], sort_keys=True))


def _validate_command(args: argparse.Namespace) -> None:
    artifact_path = Path(args.artifact).resolve()
    value, binding = _read_json_binding(
        artifact_path, "development screen artifact", require_sealed=True)
    if not isinstance(value, Mapping):
        raise ValueError("development screen artifact must be an object")
    schema = value.get("schema")
    if schema in PRECOMMIT_SCHEMAS:
        precommit = validate_precommit(value)
        verify_precommit_evidence(precommit)
    elif schema == CLASSIFICATION_SCHEMA:
        classification = validate_classification(value)
        inputs = classification["inputs"]
        replayed = compute_classification(
            precommit_path=Path(inputs["precommit"]["path"]),
            semantic_report_path=Path(inputs["semantic_report"]["path"]),
            thought_report_path=Path(inputs["thought_report"]["path"]),
            source_root=Path(args.source_root).resolve(),
            classified_at_utc=classification["classified_at_utc"],
        )
        if replayed != classification:
            raise ValueError("development classification artifact is stale")
    else:
        raise ValueError("development screen artifact schema is unsupported")
    print(json.dumps({
        "schema": schema,
        "sha256": binding["sha256"],
        "valid": True,
    }, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="seal a pre-load candidate precommit")
    build.add_argument("--model-name", required=True)
    build.add_argument("--semantic-endpoint", required=True)
    build.add_argument("--thought-endpoint", required=True)
    build.add_argument(
        "--semantic-format-precheck", required=True,
        help="sealed passing semantic/adversarial output-contract precheck",
    )
    build.add_argument(
        "--thought-format-precheck", required=True,
        help="sealed passing thought output-contract precheck",
    )
    build.add_argument("--declared-lineage", required=True)
    build.add_argument("--base-repository", required=True)
    build.add_argument("--base-revision", required=True)
    build.add_argument("--conversion-repository", required=True)
    build.add_argument("--conversion-revision", required=True)
    build.add_argument("--model-artifact", required=True)
    build.add_argument("--runtime-executable", required=True)
    build.add_argument("--model-launcher", required=True)
    build.add_argument("--router-executable", required=True)
    build.add_argument("--router-config", required=True)
    build.add_argument(
        "--deployment-bind-file", action="append", default=[],
        metavar="LABEL=PATH",
        help="additional serving file that both role reports must bind exactly",
    )
    build.add_argument("--semantic-pilot", required=True)
    build.add_argument("--thought-pilot", required=True)
    build.add_argument("--source-candidates", required=True)
    build.add_argument("--source-generation-manifest", required=True)
    build.add_argument("--protected-natural", required=True)
    build.add_argument("--protected-thought", required=True)
    build.add_argument("--diagnostic-pilot", action="append", default=[])
    build.add_argument(
        "--diagnostic-source-corpus", action="append", required=True)
    build.add_argument("--process-marker", action="append", required=True)
    build.add_argument("--check-port", type=int, action="append", required=True)
    build.add_argument("--output", required=True)
    build.set_defaults(handler=_build_command)

    build_pair = commands.add_parser(
        "build-pair", help="seal a pre-load role-distinct candidate precommit")
    build_pair.add_argument("--pair-name", required=True)
    build_pair.add_argument("--semantic-model-name", required=True)
    build_pair.add_argument("--thought-model-name", required=True)
    build_pair.add_argument("--semantic-endpoint", required=True)
    build_pair.add_argument("--thought-endpoint", required=True)
    build_pair.add_argument(
        "--semantic-format-precheck", required=True,
        help="sealed passing semantic/adversarial output-contract precheck",
    )
    build_pair.add_argument(
        "--thought-format-precheck", required=True,
        help="sealed passing thought output-contract precheck",
    )
    for role in ("semantic", "thought"):
        build_pair.add_argument(f"--{role}-declared-lineage", required=True)
        build_pair.add_argument(f"--{role}-base-repository", required=True)
        build_pair.add_argument(f"--{role}-base-revision", required=True)
        build_pair.add_argument(
            f"--{role}-conversion-repository", required=True)
        build_pair.add_argument(
            f"--{role}-conversion-revision", required=True)
        build_pair.add_argument(f"--{role}-model-artifact", required=True)
        build_pair.add_argument(f"--{role}-model-launcher", required=True)
        build_pair.add_argument(f"--{role}-router-config", required=True)
    build_pair.add_argument("--runtime-executable", required=True)
    build_pair.add_argument("--router-executable", required=True)
    build_pair.add_argument(
        "--deployment-bind-file", action="append", default=[],
        metavar="LABEL=PATH",
        help="additional serving file that both role reports must bind exactly",
    )
    build_pair.add_argument("--semantic-pilot", required=True)
    build_pair.add_argument("--thought-pilot", required=True)
    build_pair.add_argument("--source-candidates", required=True)
    build_pair.add_argument("--source-generation-manifest", required=True)
    build_pair.add_argument("--protected-natural", required=True)
    build_pair.add_argument("--protected-thought", required=True)
    build_pair.add_argument("--diagnostic-pilot", action="append", default=[])
    build_pair.add_argument(
        "--diagnostic-source-corpus", action="append", required=True)
    build_pair.add_argument(
        "--process-marker", action="append", required=True)
    build_pair.add_argument(
        "--check-port", type=int, action="append", required=True)
    build_pair.add_argument("--output", required=True)
    build_pair.set_defaults(handler=_build_pair_command)

    classify = commands.add_parser(
        "classify", help="replay reports and apply the immutable role floors")
    classify.add_argument("--precommit", required=True)
    classify.add_argument("--semantic-report", required=True)
    classify.add_argument("--thought-report", required=True)
    classify.add_argument("--source-root", default=str(REPO_ROOT))
    classify.add_argument("--output", required=True)
    classify.set_defaults(handler=_classify_command)

    validate = commands.add_parser(
        "validate", help="replay a sealed precommit or classification")
    validate.add_argument("--artifact", required=True)
    validate.add_argument("--source-root", default=str(REPO_ROOT))
    validate.set_defaults(handler=_validate_command)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
