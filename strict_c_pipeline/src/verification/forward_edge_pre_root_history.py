"""Lossless compact representation of pre-root branch-step evidence.

The live I3H capture repeats object identity and held-window bytes on every
transition.  This module replaces those repetitions with canonical object and
site tables while preserving the exact v1 row sequence.  It performs no live
decode and grants no verifier, confinement, or rollout authority.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from collections.abc import Iterable
from typing import Any


SCHEMA = "forward-edge-pre-root-history-site-graph-v1"
BACKEND = "lossless-site-indexed-pre-root-history-v1"
COVERAGE_SCHEMA = "forward-edge-pre-root-history-coverage-graph-v2"
COVERAGE_BACKEND = "observed-multi-capture-pre-root-coverage-v1"
SOURCE_SCHEMA = "forward-edge-pre-root-history-capture-v1"
MAX_OBJECTS = 64
MAX_COVERAGE_CAPTURES = 16
MAX_SITES = 100_000
MAX_TRANSITIONS = 1_000_000
MAX_PATH_BYTES = 4_096
MAX_WINDOW_BYTES = 64
MAX_COMPACT_BYTES = 64 * 1024 * 1024
MAX_SOURCE_CAPTURE_BYTES = 256 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CAPTURE_KEYS = {
    "backend",
    "block_start_sites_bound",
    "branch_transitions_decoded",
    "branch_transitions_observed",
    "confinement_complete",
    "counted_cycle_count",
    "counted_cycle_site_count",
    "counted_cycle_transition_count",
    "counted_iteration_count",
    "counted_loop_count",
    "counted_loop_site_count",
    "gap_free_history",
    "live_collector_provenance_bound",
    "non_authoritative",
    "normalized_rows",
    "normalized_sequence_sha256",
    "raw_transcript_sha256",
    "register_restore_candidate_count",
    "rollout_authority",
    "row_count",
    "schema",
    "ssp_activation_count",
    "ssp_history_observed",
    "syscall_stop_count",
    "transform_aware_rsp_history_bound",
    "verifier_authority",
}
_ROW_KEYS = {
    "after",
    "before",
    "held_window_hex",
    "held_window_sha256",
    "ordinal",
    "r13_changed",
    "repeat_count",
    "rsp_relation",
    "ssp_relation",
    "stop_class",
    "trap_code",
}
_BEFORE_KEYS = {
    "file_offset",
    "object_index",
    "object_path",
    "object_sha256",
    "virtual_address",
}
_AFTER_KEYS = _BEFORE_KEYS - {"file_offset"}
_STOP_CLASSES = {
    "branch",
    "counted_cycle",
    "counted_loop",
    "root",
    "syscall",
}
_TRANSITION_COLUMNS = (
    "source_site_id",
    "target_site_id",
    "repeat_count",
    "stop_class",
    "trap_code",
    "r13_changed",
    "rsp_relation",
    "ssp_relation",
)


class PreRootHistoryError(ValueError):
    """Pre-root history cannot be represented by the exact compact contract."""


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise PreRootHistoryError(f"{label} must be lowercase SHA-256")
    return value


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        raise PreRootHistoryError(
            f"{label} must be {'positive ' if positive else ''}uint64"
        )
    return value


def _canonical_bytes(
    value: object,
    *,
    deadline_monotonic: float | None = None,
) -> bytes:
    if deadline_monotonic is None:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        if len(encoded) > MAX_COMPACT_BYTES:
            raise PreRootHistoryError(
                "compact pre-root history exceeds byte capacity"
            )
        return encoded

    buffer = io.BytesIO()
    encoded_size = 0
    next_deadline_check = 1024 * 1024
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    for piece in encoder.iterencode(value):
        encoded = piece.encode("ascii")
        encoded_size += len(encoded)
        if encoded_size > MAX_COMPACT_BYTES:
            raise PreRootHistoryError(
                "compact pre-root history exceeds byte capacity"
            )
        buffer.write(encoded)
        if encoded_size >= next_deadline_check:
            _check_deadline(deadline_monotonic, "during canonical encoding")
            next_deadline_check = encoded_size + 1024 * 1024
    _check_deadline(deadline_monotonic, "after canonical encoding")
    encoded = buffer.getvalue()
    buffer.close()
    _check_deadline(deadline_monotonic, "after canonical join")
    return encoded


def _canonical_sha256(
    value: object,
    *,
    maximum_bytes: int,
    deadline_monotonic: float | None = None,
) -> str:
    """Hash canonical JSON incrementally under an explicit byte ceiling."""
    digest = hashlib.sha256()
    encoded_size = 0
    if type(value) is list:
        digest.update(b"[")
        encoded_size = 1
        for index, item in enumerate(value):
            if index % 256 == 0:
                _check_deadline(deadline_monotonic, "during canonical hashing")
            encoded = json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("ascii")
            encoded_size += len(encoded) + (1 if index else 0)
            if encoded_size >= maximum_bytes:
                raise PreRootHistoryError("pre-root history exceeds byte capacity")
            if index:
                digest.update(b",")
            digest.update(encoded)
        digest.update(b"]")
        _check_deadline(deadline_monotonic, "after canonical hashing")
        return digest.hexdigest()
    next_deadline_check = 1024 * 1024
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("ascii")
        encoded_size += len(encoded)
        if encoded_size > maximum_bytes:
            raise PreRootHistoryError("pre-root history exceeds byte capacity")
        digest.update(encoded)
        if encoded_size >= next_deadline_check:
            _check_deadline(deadline_monotonic, "during canonical hashing")
            next_deadline_check = encoded_size + 1024 * 1024
    _check_deadline(deadline_monotonic, "after canonical hashing")
    return digest.hexdigest()


def _site_graph_digest(
    payload: dict[str, object],
    *,
    deadline_monotonic: float | None = None,
) -> str:
    digest = hashlib.sha256(b"c-models-pre-root-history-site-graph-v1\0")
    digest.update(_canonical_bytes(
        payload,
        deadline_monotonic=deadline_monotonic,
    ))
    _check_deadline(deadline_monotonic, "after site graph hashing")
    return digest.hexdigest()


def _coverage_graph_digest(
    payload: dict[str, object],
    *,
    deadline_monotonic: float | None = None,
) -> str:
    digest = hashlib.sha256(b"c-models-pre-root-history-coverage-graph-v2\0")
    digest.update(_canonical_bytes(
        payload,
        deadline_monotonic=deadline_monotonic,
    ))
    _check_deadline(deadline_monotonic, "after coverage graph hashing")
    return digest.hexdigest()


def _check_deadline(deadline_monotonic: float | None, label: str) -> None:
    if deadline_monotonic is None:
        return
    if (
        type(deadline_monotonic) not in {int, float}
        or not math.isfinite(float(deadline_monotonic))
    ):
        raise PreRootHistoryError("coverage deadline is malformed")
    if time.monotonic() >= float(deadline_monotonic):
        raise PreRootHistoryError(f"coverage deadline expired {label}")


def _coverage_transition_shape(
    transition: list[object],
    locations: list[tuple[int, int]],
) -> tuple[object, ...]:
    """Return one validated transition as a hashable object-relative shape."""
    return (
        locations[transition[0]],
        locations[transition[1]],
        transition[2],
        transition[3],
        transition[4],
        transition[5],
        tuple(transition[6]),
        tuple(transition[7]),
    )


def _path(value: object) -> str:
    if (
        type(value) is not str
        or not value.startswith("/")
        or "\0" in value
        or "\n" in value
        or "\r" in value
        or len(value.encode("utf-8")) > MAX_PATH_BYTES
    ):
        raise PreRootHistoryError("history object path must be bounded absolute text")
    return value


def _encode_relation(value: object, label: str) -> list[object]:
    if type(value) is not dict or type(value.get("kind")) is not str:
        raise PreRootHistoryError(f"{label} is malformed")
    kind = value["kind"]
    if kind == "observed_fixed" and set(value) == {"delta", "kind"}:
        delta = value["delta"]
        if type(delta) is not int or not -(1 << 63) <= delta < (1 << 63):
            raise PreRootHistoryError(f"{label} fixed delta must fit int64")
        return ["f", delta]
    if kind in {"activated", "unavailable", "unresolved"} and set(value) == {
        "kind"
    }:
        return [{"activated": "a", "unavailable": "u", "unresolved": "x"}[kind]]
    if kind == "observed_register_restore" and set(value) == {
        "kind",
        "source_register",
    } and value["source_register"] == "r13":
        return ["r13"]
    if kind == "observed_register_align_down" and set(value) == {
        "alignment",
        "kind",
        "post_add",
        "source_register",
    } and value["source_register"] == "r13":
        alignment = value["alignment"]
        post_add = value["post_add"]
        if (
            type(alignment) is not int
            or alignment <= 0
            or alignment > _UINT64_MAX
            or alignment & (alignment - 1)
            or type(post_add) is not int
            or not -(1 << 63) <= post_add < (1 << 63)
        ):
            raise PreRootHistoryError(f"{label} alignment transform is malformed")
        return ["r13&", alignment, post_add]
    raise PreRootHistoryError(f"{label} kind or fields are unsupported")


def _decode_relation(value: object, label: str) -> dict[str, object]:
    if type(value) is not list or not value or type(value[0]) is not str:
        raise PreRootHistoryError(f"compact {label} is malformed")
    code = value[0]
    if code == "f" and len(value) == 2:
        delta = value[1]
        if type(delta) is not int or not -(1 << 63) <= delta < (1 << 63):
            raise PreRootHistoryError(f"compact {label} delta must fit int64")
        return {"delta": delta, "kind": "observed_fixed"}
    if len(value) == 1 and code in {"a", "u", "x", "r13"}:
        if code == "r13":
            return {
                "kind": "observed_register_restore",
                "source_register": "r13",
            }
        return {
            "kind": {"a": "activated", "u": "unavailable", "x": "unresolved"}[
                code
            ]
        }
    if code == "r13&" and len(value) == 3:
        alignment, post_add = value[1:]
        if (
            type(alignment) is not int
            or alignment <= 0
            or alignment > _UINT64_MAX
            or alignment & (alignment - 1)
            or type(post_add) is not int
            or not -(1 << 63) <= post_add < (1 << 63)
        ):
            raise PreRootHistoryError(f"compact {label} transform is malformed")
        return {
            "alignment": alignment,
            "kind": "observed_register_align_down",
            "post_add": post_add,
            "source_register": "r13",
        }
    raise PreRootHistoryError(f"compact {label} code is unsupported")


def _location(value: object, keys: set[str], label: str) -> tuple[int, int, str, str]:
    if type(value) is not dict or set(value) != keys:
        raise PreRootHistoryError(f"{label} location is malformed")
    object_index = value["object_index"]
    if type(object_index) is not int or not 0 <= object_index < MAX_OBJECTS:
        raise PreRootHistoryError(f"{label} object index exceeds capacity")
    virtual_address = _uint64(value["virtual_address"], f"{label} virtual address")
    path = _path(value["object_path"])
    digest = _digest(value["object_sha256"], f"{label} object digest")
    return object_index, virtual_address, path, digest


def _validate_capture_metadata(metadata: dict[str, object], row_count: int) -> None:
    if metadata.get("schema") != SOURCE_SCHEMA:
        raise PreRootHistoryError("source pre-root history schema is unsupported")
    if metadata.get("backend") != "linux-ptrace-pre-root-singleblock-x86_64-v1":
        raise PreRootHistoryError("source pre-root history backend is unsupported")
    if type(metadata.get("row_count")) is not int or metadata["row_count"] != row_count:
        raise PreRootHistoryError("source pre-root history row count is stale")
    for key in ("normalized_sequence_sha256", "raw_transcript_sha256"):
        _digest(metadata.get(key), f"source {key}")
    fixed = {
        "block_start_sites_bound": True,
        "branch_transitions_decoded": False,
        "branch_transitions_observed": True,
        "confinement_complete": False,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "rollout_authority": False,
        "ssp_history_observed": True,
        "transform_aware_rsp_history_bound": False,
        "verifier_authority": False,
    }
    if any(
        type(metadata.get(key)) is not bool or metadata[key] is not value
        for key, value in fixed.items()
    ):
        raise PreRootHistoryError("source pre-root history authority flags are stale")


def _validate_capture_summary(
    metadata: dict[str, object],
    rows: list[dict[str, Any]],
    *,
    deadline_monotonic: float | None = None,
) -> None:
    counted_cycle_sites: set[tuple[int, int]] = set()
    counted_loop_sites: set[tuple[int, int]] = set()
    summary = {
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "counted_iteration_count": 0,
        "counted_loop_count": 0,
        "counted_loop_site_count": 0,
        "register_restore_candidate_count": 0,
        "ssp_activation_count": 0,
        "syscall_stop_count": 0,
    }
    for ordinal, row in enumerate(rows):
        if ordinal % 4096 == 0:
            _check_deadline(deadline_monotonic, "during capture summary")
        stop_class = row["stop_class"]
        source = (
            row["before"]["object_index"],
            row["before"]["virtual_address"],
        )
        if stop_class == "counted_cycle":
            summary["counted_cycle_count"] += 1
            summary["counted_cycle_transition_count"] += row["repeat_count"]
            counted_cycle_sites.add(source)
        elif stop_class == "counted_loop":
            summary["counted_loop_count"] += 1
            summary["counted_iteration_count"] += row["repeat_count"]
            counted_loop_sites.add(source)
        elif stop_class == "syscall":
            summary["syscall_stop_count"] += 1
        summary["register_restore_candidate_count"] += int(
            row["rsp_relation"]["kind"]
            in {"observed_register_align_down", "observed_register_restore"}
        )
        summary["ssp_activation_count"] += int(
            row["ssp_relation"] == {"kind": "activated"}
        )
    summary["counted_cycle_site_count"] = len(counted_cycle_sites)
    summary["counted_loop_site_count"] = len(counted_loop_sites)
    _check_deadline(deadline_monotonic, "after capture summary")
    _validate_capture_summary_values(metadata, summary)


def _validate_capture_summary_values(
    metadata: dict[str, object],
    summary: dict[str, int],
) -> None:
    if any(value > _UINT64_MAX for value in summary.values()) or any(
        type(metadata.get(key)) is not int or metadata[key] != value
        for key, value in summary.items()
    ):
        raise PreRootHistoryError("source pre-root history summary is stale")


def compact_pre_root_history_capture(
    capture: object,
    *,
    deadline_monotonic: float | None = None,
) -> dict[str, object]:
    """Validate and losslessly site-index one exact I3H v1 capture."""
    _check_deadline(deadline_monotonic, "before capture compaction")
    if type(capture) is not dict or set(capture) != _CAPTURE_KEYS:
        raise PreRootHistoryError("source pre-root history fields are malformed")
    rows = capture.get("normalized_rows")
    if type(rows) is not list or not 0 < len(rows) <= MAX_TRANSITIONS:
        raise PreRootHistoryError("source pre-root history rows exceed capacity")
    metadata = {key: value for key, value in capture.items() if key != "normalized_rows"}
    _validate_capture_metadata(metadata, len(rows))

    objects: dict[int, tuple[str, str]] = {}
    sites: dict[tuple[int, int], tuple[int, str, str]] = {}
    parsed: list[tuple[tuple[int, int], tuple[int, int], list[object], list[object], dict[str, Any]]] = []
    previous_target: tuple[int, int] | None = None
    for ordinal, row in enumerate(rows):
        if ordinal % 256 == 0:
            _check_deadline(deadline_monotonic, "during capture compaction")
        if type(row) is not dict or set(row) != _ROW_KEYS or row.get("ordinal") != ordinal:
            raise PreRootHistoryError("source pre-root history row is malformed")
        source = _location(row["before"], _BEFORE_KEYS, "source")
        target = _location(row["after"], _AFTER_KEYS, "target")
        source_key = source[:2]
        target_key = target[:2]
        if previous_target is not None and source_key != previous_target:
            raise PreRootHistoryError("source pre-root history chain is discontinuous")
        previous_target = target_key
        for object_index, _address, path, digest in (source, target):
            identity = (path, digest)
            if object_index in objects and objects[object_index] != identity:
                raise PreRootHistoryError("source object identity changes within history")
            objects[object_index] = identity
        file_offset = _uint64(row["before"]["file_offset"], "source file offset")
        window_hex = row["held_window_hex"]
        if type(window_hex) is not str:
            raise PreRootHistoryError("source held window must be lowercase hex")
        try:
            window = bytes.fromhex(window_hex)
        except ValueError as exc:
            raise PreRootHistoryError("source held window must be lowercase hex") from exc
        if window.hex() != window_hex or not 0 < len(window) <= MAX_WINDOW_BYTES:
            raise PreRootHistoryError("source held window violates capacity")
        window_digest = _digest(row["held_window_sha256"], "source held window")
        if hashlib.sha256(window).hexdigest() != window_digest:
            raise PreRootHistoryError("source held window digest is stale")
        site = (file_offset, window_hex, window_digest)
        if source_key in sites and sites[source_key] != site:
            raise PreRootHistoryError("source site bytes change within history")
        sites[source_key] = site
        repeat_count = _uint64(row["repeat_count"], "history repeat count", positive=True)
        stop_class = row["stop_class"]
        trap_code = row["trap_code"]
        if (
            type(stop_class) is not str
            or stop_class not in _STOP_CLASSES
            or type(trap_code) is not int
            or not 0 <= trap_code <= 6
            or type(row["r13_changed"]) is not bool
            or ((stop_class in {"counted_cycle", "counted_loop"}) != (repeat_count > 1))
            or ((stop_class == "syscall") != (trap_code == 0))
            or (stop_class == "root") != (ordinal == len(rows) - 1)
            or (stop_class == "root" and trap_code != 4)
            or (
                stop_class not in {"counted_cycle", "counted_loop", "root"}
                and trap_code == 4
            )
            or (stop_class == "counted_loop" and trap_code not in {2, 4})
            or (stop_class == "counted_cycle" and trap_code != 2)
        ):
            raise PreRootHistoryError("source transition class is malformed")
        parsed.append((
            source_key,
            target_key,
            _encode_relation(row["rsp_relation"], "RSP relation"),
            _encode_relation(row["ssp_relation"], "SSP relation"),
            row,
        ))
    if previous_target != parsed[-1][0]:
        raise PreRootHistoryError("terminal pre-root history row is not root-stable")
    if set(objects) != set(range(len(objects))):
        raise PreRootHistoryError("source object indexes are not contiguous")
    if len(sites) > MAX_SITES or any(target not in sites for _, target, *_ in parsed):
        raise PreRootHistoryError("source history site graph is not closed")
    _validate_capture_summary(
        metadata,
        rows,
        deadline_monotonic=deadline_monotonic,
    )
    source_rows_sha256 = _canonical_sha256(
        rows,
        maximum_bytes=MAX_SOURCE_CAPTURE_BYTES,
        deadline_monotonic=deadline_monotonic,
    )
    if source_rows_sha256 != metadata["normalized_sequence_sha256"]:
        raise PreRootHistoryError("source normalized sequence digest is stale")

    ordered_sites = sorted(sites)
    site_ids = {site: site_id for site_id, site in enumerate(ordered_sites)}
    payload: dict[str, object] = {
        "backend": BACKEND,
        "capture_metadata": metadata,
        "objects": [
            [object_index, *objects[object_index]]
            for object_index in range(len(objects))
        ],
        "schema": SCHEMA,
        "sites": [
            [site_id, object_index, virtual_address, *sites[site]]
            for site_id, site in enumerate(ordered_sites)
            for object_index, virtual_address in (site,)
        ],
        "transition_columns": list(_TRANSITION_COLUMNS),
        "transitions": [],
    }
    transitions = payload["transitions"]
    assert isinstance(transitions, list)
    for ordinal, (source, target, rsp_relation, ssp_relation, row) in enumerate(
        parsed
    ):
        if ordinal % 4096 == 0:
            _check_deadline(deadline_monotonic, "during compact graph assembly")
        transitions.append([
            site_ids[source],
            site_ids[target],
            row["repeat_count"],
            row["stop_class"],
            row["trap_code"],
            row["r13_changed"],
            rsp_relation,
            ssp_relation,
        ])
    payload["site_graph_sha256"] = _site_graph_digest(
        payload,
        deadline_monotonic=deadline_monotonic,
    )
    _canonical_bytes(payload, deadline_monotonic=deadline_monotonic)
    _check_deadline(deadline_monotonic, "after capture compaction")
    return payload


def build_pre_root_history_coverage_graph(
    sources: Iterable[tuple[object, str]],
    *,
    deadline_monotonic: float | None = None,
) -> dict[str, object]:
    """Union exact observed routes from authenticated compact history graphs.

    The result is a planning graph, not a synthetic execution transcript.  It
    therefore cannot be expanded as one history and grants no authority.  Each
    source row pairs one validated v1 graph with the externally pinned SHA-256
    of the complete JSON carrier from which that graph was built.  ``sources``
    is consumed once so callers can release large captures while loading.
    """
    try:
        iterator = iter(sources)
    except TypeError as exc:
        raise PreRootHistoryError("coverage sources are not iterable") from exc
    object_rows: object | None = None
    sites: dict[tuple[int, int], tuple[object, ...]] = {}
    transition_rows: set[tuple[object, ...]] = set()
    transition_key_bytes = 0
    source_captures: list[list[object]] = []
    for source_index, source in enumerate(iterator):
        _check_deadline(deadline_monotonic, "before source validation")
        if source_index >= MAX_COVERAGE_CAPTURES:
            raise PreRootHistoryError("coverage graph has more than sixteen sources")
        if type(source) is not tuple or len(source) != 2:
            raise PreRootHistoryError("coverage source row is malformed")
        source_graph, external_capture_sha256 = source
        external_capture_sha256 = _digest(
            external_capture_sha256, "coverage source carrier"
        )
        if type(source_graph) is not dict or source_graph.get("schema") != SCHEMA:
            raise PreRootHistoryError("coverage source is not one exact v1 graph")
        try:
            graph = json.loads(_canonical_bytes(
                source_graph,
                deadline_monotonic=deadline_monotonic,
            ))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
            raise PreRootHistoryError("coverage source snapshot failed") from exc
        _expand_or_validate_pre_root_history_site_graph(
            graph,
            materialize_rows=False,
            deadline_monotonic=deadline_monotonic,
        )
        current_objects = graph.get("objects")
        if object_rows is None:
            object_rows = current_objects
        elif current_objects != object_rows:
            raise PreRootHistoryError("coverage capture object identities differ")
        graph_sites = graph["sites"]
        graph_transitions = graph["transitions"]
        metadata = graph["capture_metadata"]
        if (
            not isinstance(graph_sites, list)
            or not isinstance(graph_transitions, list)
            or not isinstance(metadata, dict)
        ):  # pragma: no cover - compactor postcondition
            raise PreRootHistoryError("coverage compactor output is malformed")
        locations: list[tuple[int, int]] = []
        for site_index, row in enumerate(graph_sites):
            if site_index % 4096 == 0:
                _check_deadline(deadline_monotonic, "during site union")
            if not isinstance(row, list):  # pragma: no cover - compactor postcondition
                raise PreRootHistoryError("coverage compactor site is malformed")
            location = (row[1], row[2])
            held = tuple(row[3:])
            previous = sites.get(location)
            if previous is not None and previous != held:
                raise PreRootHistoryError(
                    "coverage capture held site bytes differ"
                )
            sites[location] = held
            locations.append(location)
        if len(sites) > MAX_SITES:
            raise PreRootHistoryError("coverage site table exceeds capacity")
        for transition_index, transition in enumerate(graph_transitions):
            if transition_index % 4096 == 0:
                _check_deadline(deadline_monotonic, "during route union")
            if not isinstance(transition, list):  # pragma: no cover
                raise PreRootHistoryError("coverage compactor transition is malformed")
            shape = _coverage_transition_shape(transition, locations)
            if shape not in transition_rows:
                encoded_size = len(json.dumps(
                    shape,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                ).encode("ascii"))
                if (
                    len(transition_rows) >= MAX_TRANSITIONS
                    or transition_key_bytes + encoded_size > MAX_COMPACT_BYTES
                ):
                    raise PreRootHistoryError(
                        "coverage transition table exceeds capacity"
                    )
                transition_rows.add(shape)
                transition_key_bytes += encoded_size
        source_captures.append([
            external_capture_sha256,
            graph["site_graph_sha256"],
            metadata["normalized_sequence_sha256"],
            metadata["raw_transcript_sha256"],
            metadata["row_count"],
        ])
        _check_deadline(deadline_monotonic, "after source validation")
        # Drop the yielded graph and its private snapshot before requesting the
        # next source from a lazy loader.
        del graph
        del graph_sites
        del graph_transitions
        del metadata
        del source
        del source_graph
        del locations
        del current_objects

    _check_deadline(deadline_monotonic, "before coverage finalization")
    source_captures.sort()
    if not 2 <= len(source_captures) <= MAX_COVERAGE_CAPTURES:
        raise PreRootHistoryError(
            "coverage graph requires two to sixteen exact sources"
        )
    if (
        len({row[0] for row in source_captures}) != len(source_captures)
        or len({row[1] for row in source_captures}) != len(source_captures)
    ):
        raise PreRootHistoryError("coverage captures are not distinct")
    ordered_locations = sorted(sites)
    _check_deadline(deadline_monotonic, "after coverage site sorting")
    site_ids: dict[tuple[int, int], int] = {}
    site_rows: list[list[object]] = []
    for site_id, location in enumerate(ordered_locations):
        if site_id % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage site assembly")
        site_ids[location] = site_id
        site_rows.append([site_id, *location, *sites[location]])
    transitions = []

    sort_key_count = 0

    def canonical_shape_key(shape: tuple[object, ...]) -> bytes:
        nonlocal sort_key_count
        if sort_key_count % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage route sorting")
        sort_key_count += 1
        return json.dumps(
            shape,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    ordered_shapes = list(transition_rows)
    transition_rows.clear()
    ordered_shapes.sort(key=canonical_shape_key)
    _check_deadline(deadline_monotonic, "after coverage route sorting")
    for shape_index, shape in enumerate(ordered_shapes):
        if shape_index % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage route assembly")
        source, target, repeat_count, stop_class, trap_code, r13_changed, rsp, ssp = shape
        transitions.append([
            site_ids[source], site_ids[target], repeat_count, stop_class,
            trap_code, r13_changed, list(rsp), list(ssp),
        ])
    del ordered_shapes
    if not transitions or len(transitions) > MAX_TRANSITIONS:
        raise PreRootHistoryError("coverage transition table exceeds capacity")
    payload: dict[str, object] = {
        "backend": COVERAGE_BACKEND,
        "confinement_complete": False,
        "gap_free_history": False,
        "non_authoritative": True,
        "objects": object_rows,
        "rollout_authority": False,
        "schema": COVERAGE_SCHEMA,
        "sites": site_rows,
        "source_captures": source_captures,
        "transition_columns": list(_TRANSITION_COLUMNS),
        "transitions": transitions,
        "verifier_authority": False,
    }
    payload["site_graph_sha256"] = _coverage_graph_digest(
        payload,
        deadline_monotonic=deadline_monotonic,
    )
    validate_pre_root_history_site_graph(
        payload,
        deadline_monotonic=deadline_monotonic,
    )
    return payload


def _validate_pre_root_history_coverage_graph(
    site_graph: object,
    *,
    deadline_monotonic: float | None = None,
) -> None:
    _check_deadline(deadline_monotonic, "before coverage graph validation")
    keys = {
        "backend",
        "confinement_complete",
        "gap_free_history",
        "non_authoritative",
        "objects",
        "rollout_authority",
        "schema",
        "site_graph_sha256",
        "sites",
        "source_captures",
        "transition_columns",
        "transitions",
        "verifier_authority",
    }
    if type(site_graph) is not dict or set(site_graph) != keys:
        raise PreRootHistoryError("coverage graph fields are malformed")
    if (
        site_graph["schema"] != COVERAGE_SCHEMA
        or site_graph["backend"] != COVERAGE_BACKEND
        or site_graph["transition_columns"] != list(_TRANSITION_COLUMNS)
        or site_graph["confinement_complete"] is not False
        or site_graph["gap_free_history"] is not False
        or site_graph["non_authoritative"] is not True
        or site_graph["rollout_authority"] is not False
        or site_graph["verifier_authority"] is not False
    ):
        raise PreRootHistoryError("coverage graph contract is unsupported")
    supplied_digest = _digest(site_graph["site_graph_sha256"], "coverage graph")
    unsigned = {
        key: value
        for key, value in site_graph.items()
        if key != "site_graph_sha256"
    }
    if supplied_digest != _coverage_graph_digest(
        unsigned,
        deadline_monotonic=deadline_monotonic,
    ):
        raise PreRootHistoryError("coverage graph digest is stale")

    sources = site_graph["source_captures"]
    if (
        type(sources) is not list
        or not 2 <= len(sources) <= MAX_COVERAGE_CAPTURES
        or sources != sorted(sources)
    ):
        raise PreRootHistoryError("coverage graph sources are noncanonical")
    external_sources: set[str] = set()
    graph_sources: set[str] = set()
    for source_index, row in enumerate(sources):
        if source_index % 16 == 0:
            _check_deadline(deadline_monotonic, "during coverage sources")
        if (
            type(row) is not list
            or len(row) != 5
            or type(row[4]) is not int
            or not 1 <= row[4] <= MAX_TRANSITIONS
        ):
            raise PreRootHistoryError("coverage graph source row is malformed")
        external_digest = _digest(row[0], "coverage source carrier")
        graph_digest = _digest(row[1], "coverage source graph")
        _digest(row[2], "coverage source sequence")
        _digest(row[3], "coverage source transcript")
        if external_digest in external_sources or graph_digest in graph_sources:
            raise PreRootHistoryError("coverage graph source is duplicated")
        external_sources.add(external_digest)
        graph_sources.add(graph_digest)

    object_rows = site_graph["objects"]
    site_rows = site_graph["sites"]
    transitions = site_graph["transitions"]
    if (
        type(object_rows) is not list
        or not 0 < len(object_rows) <= MAX_OBJECTS
        or type(site_rows) is not list
        or not 0 < len(site_rows) <= MAX_SITES
        or type(transitions) is not list
        or not 0 < len(transitions) <= MAX_TRANSITIONS
    ):
        raise PreRootHistoryError("coverage graph tables exceed capacity")
    objects: list[tuple[str, str]] = []
    for object_index, row in enumerate(object_rows):
        if type(row) is not list or len(row) != 3 or row[0] != object_index:
            raise PreRootHistoryError("coverage object table is noncanonical")
        objects.append((_path(row[1]), _digest(row[2], "coverage object")))

    locations: list[tuple[int, int]] = []
    for site_id, row in enumerate(site_rows):
        if site_id % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage sites")
        if type(row) is not list or len(row) != 6 or row[0] != site_id:
            raise PreRootHistoryError("coverage site table is noncanonical")
        object_index, virtual_address, file_offset, window_hex, window_digest = row[1:]
        if type(object_index) is not int or not 0 <= object_index < len(objects):
            raise PreRootHistoryError("coverage site object index is invalid")
        location = (
            object_index,
            _uint64(virtual_address, "coverage site virtual address"),
        )
        _uint64(file_offset, "coverage site file offset")
        if type(window_hex) is not str:
            raise PreRootHistoryError("coverage site window must be lowercase hex")
        try:
            window = bytes.fromhex(window_hex)
        except ValueError as exc:
            raise PreRootHistoryError(
                "coverage site window must be lowercase hex"
            ) from exc
        if window.hex() != window_hex or not 0 < len(window) <= MAX_WINDOW_BYTES:
            raise PreRootHistoryError("coverage site window violates capacity")
        if hashlib.sha256(window).hexdigest() != _digest(
            window_digest, "coverage site window"
        ):
            raise PreRootHistoryError("coverage site window digest is stale")
        if locations and location <= locations[-1]:
            raise PreRootHistoryError("coverage site locations are noncanonical")
        locations.append(location)

    referenced: set[int] = set()
    previous_encoded: bytes | None = None
    root_count = 0
    for transition_index, transition in enumerate(transitions):
        if transition_index % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage transitions")
        if type(transition) is not list or len(transition) != len(_TRANSITION_COLUMNS):
            raise PreRootHistoryError("coverage transition row is malformed")
        source_id, target_id, repeat_count, stop_class, trap_code, r13_changed, rsp, ssp = transition
        if (
            type(source_id) is not int
            or type(target_id) is not int
            or not 0 <= source_id < len(locations)
            or not 0 <= target_id < len(locations)
        ):
            raise PreRootHistoryError("coverage transition site is invalid")
        repeat_count = _uint64(
            repeat_count, "coverage transition repeat count", positive=True
        )
        if (
            type(stop_class) is not str
            or stop_class not in _STOP_CLASSES
            or type(trap_code) is not int
            or not 0 <= trap_code <= 6
            or type(r13_changed) is not bool
            or ((stop_class in {"counted_cycle", "counted_loop"}) != (repeat_count > 1))
            or ((stop_class == "syscall") != (trap_code == 0))
            or (stop_class == "root" and (trap_code != 4 or source_id != target_id))
            or (
                stop_class not in {"counted_cycle", "counted_loop", "root"}
                and trap_code == 4
            )
            or (stop_class == "counted_loop" and trap_code not in {2, 4})
            or (stop_class == "counted_cycle" and trap_code != 2)
        ):
            raise PreRootHistoryError("coverage transition class is malformed")
        _decode_relation(rsp, "coverage RSP relation")
        _decode_relation(ssp, "coverage SSP relation")
        encoded = json.dumps(
            [locations[source_id], locations[target_id], *transition[2:]],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        if previous_encoded is not None and encoded <= previous_encoded:
            raise PreRootHistoryError("coverage transitions are noncanonical")
        previous_encoded = encoded
        referenced.update((source_id, target_id))
        root_count += int(stop_class == "root")
    if referenced != set(range(len(locations))) or root_count != 1:
        raise PreRootHistoryError("coverage graph is not closed at one root")
    _check_deadline(deadline_monotonic, "after coverage graph validation")


def validate_pre_root_history_coverage(
    coverage_graph: object,
    capture: object,
    *,
    deadline_monotonic: float | None = None,
) -> dict[str, int]:
    """Require every route in one new capture to exist in an observed union."""
    _validate_pre_root_history_coverage_graph(
        coverage_graph,
        deadline_monotonic=deadline_monotonic,
    )
    live_graph = compact_pre_root_history_capture(
        capture,
        deadline_monotonic=deadline_monotonic,
    )
    if not isinstance(coverage_graph, dict):  # pragma: no cover - validator postcondition
        raise PreRootHistoryError("coverage graph type changed during validation")
    if live_graph["objects"] != coverage_graph["objects"]:
        raise PreRootHistoryError("covered history object identities differ")

    def site_table(graph: dict[str, object]) -> tuple[
        list[tuple[int, int]], dict[tuple[int, int], tuple[object, ...]]
    ]:
        rows = graph["sites"]
        if not isinstance(rows, list):  # pragma: no cover - validator postcondition
            raise PreRootHistoryError("covered history site table is malformed")
        locations: list[tuple[int, int]] = []
        held: dict[tuple[int, int], tuple[object, ...]] = {}
        for row_index, row in enumerate(rows):
            if row_index % 4096 == 0:
                _check_deadline(deadline_monotonic, "during coverage site binding")
            if not isinstance(row, list):  # pragma: no cover
                raise PreRootHistoryError("covered history site row is malformed")
            location = (row[1], row[2])
            locations.append(location)
            held[location] = tuple(row[3:])
        return locations, held

    coverage_locations, coverage_held = site_table(coverage_graph)
    live_locations, live_held = site_table(live_graph)
    for site_index, (location, held) in enumerate(live_held.items()):
        if site_index % 4096 == 0:
            _check_deadline(deadline_monotonic, "during held-site membership")
        if coverage_held.get(location) != held:
            raise PreRootHistoryError("covered history held site bytes differ")

    coverage_transitions = coverage_graph["transitions"]
    live_transitions = live_graph["transitions"]
    if not isinstance(coverage_transitions, list) or not isinstance(
        live_transitions, list
    ):  # pragma: no cover - validator and compactor postconditions
        raise PreRootHistoryError("covered history transition table is malformed")

    allowed: set[tuple[object, ...]] = set()
    for ordinal, transition in enumerate(coverage_transitions):
        if ordinal % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage index")
        if isinstance(transition, list):  # validator has pinned exact rows
            allowed.add(_coverage_transition_shape(
                transition,
                coverage_locations,
            ))
    observed: set[tuple[object, ...]] = set()
    for ordinal, transition in enumerate(live_transitions):
        if ordinal % 4096 == 0:
            _check_deadline(deadline_monotonic, "during coverage membership")
        if not isinstance(transition, list):  # pragma: no cover
            raise PreRootHistoryError("covered history transition row is malformed")
        shape = _coverage_transition_shape(transition, live_locations)
        if shape not in allowed:
            raise PreRootHistoryError(
                f"covered history route {ordinal} was not previously observed"
            )
        observed.add(shape)
    _check_deadline(deadline_monotonic, "after coverage membership")
    return {
        "covered_route_count": len(live_transitions),
        "covered_unique_shape_count": len(observed),
        "coverage_unique_shape_count": len(allowed),
    }


def _expand_or_validate_pre_root_history_site_graph(
    site_graph: object,
    *,
    materialize_rows: bool,
    deadline_monotonic: float | None = None,
) -> dict[str, object] | None:
    """Validate compact tables, optionally retaining reconstructed source rows."""
    _check_deadline(deadline_monotonic, "before compact graph validation")
    keys = {
        "backend",
        "capture_metadata",
        "objects",
        "schema",
        "site_graph_sha256",
        "sites",
        "transition_columns",
        "transitions",
    }
    if type(site_graph) is not dict or set(site_graph) != keys:
        raise PreRootHistoryError("compact pre-root history fields are malformed")
    if site_graph["schema"] != SCHEMA or site_graph["backend"] != BACKEND:
        raise PreRootHistoryError("compact pre-root history contract is unsupported")
    if site_graph["transition_columns"] != list(_TRANSITION_COLUMNS):
        raise PreRootHistoryError("compact transition columns are reordered")
    object_rows = site_graph["objects"]
    site_rows = site_graph["sites"]
    transitions = site_graph["transitions"]
    metadata = site_graph["capture_metadata"]
    if (
        type(object_rows) is not list
        or not 0 < len(object_rows) <= MAX_OBJECTS
        or type(site_rows) is not list
        or not 0 < len(site_rows) <= MAX_SITES
        or type(transitions) is not list
        or not 0 < len(transitions) <= MAX_TRANSITIONS
        or type(metadata) is not dict
        or set(metadata) != _CAPTURE_KEYS - {"normalized_rows"}
    ):
        raise PreRootHistoryError("compact pre-root history tables exceed capacity")
    supplied_digest = _digest(site_graph["site_graph_sha256"], "site graph")
    unsigned = {
        key: value
        for key, value in site_graph.items()
        if key != "site_graph_sha256"
    }
    if supplied_digest != _site_graph_digest(
        unsigned,
        deadline_monotonic=deadline_monotonic,
    ):
        raise PreRootHistoryError("compact pre-root history digest is stale")
    _validate_capture_metadata(metadata, len(transitions))
    objects: list[tuple[str, str]] = []
    for object_index, row in enumerate(object_rows):
        if object_index % 16 == 0:
            _check_deadline(deadline_monotonic, "during compact objects")
        if type(row) is not list or len(row) != 3 or row[0] != object_index:
            raise PreRootHistoryError("compact object table is noncanonical")
        objects.append((_path(row[1]), _digest(row[2], "compact object")))
    sites: list[dict[str, object]] = []
    locations: list[tuple[int, int]] = []
    for site_id, row in enumerate(site_rows):
        if site_id % 4096 == 0:
            _check_deadline(deadline_monotonic, "during compact sites")
        if type(row) is not list or len(row) != 6 or row[0] != site_id:
            raise PreRootHistoryError("compact site table is noncanonical")
        object_index, virtual_address, file_offset, window_hex, window_digest = row[1:]
        if type(object_index) is not int or not 0 <= object_index < len(objects):
            raise PreRootHistoryError("compact site object index is invalid")
        virtual_address = _uint64(virtual_address, "compact site virtual address")
        file_offset = _uint64(file_offset, "compact site file offset")
        if type(window_hex) is not str:
            raise PreRootHistoryError("compact site window must be lowercase hex")
        try:
            window = bytes.fromhex(window_hex)
        except ValueError as exc:
            raise PreRootHistoryError("compact site window must be lowercase hex") from exc
        if window.hex() != window_hex or not 0 < len(window) <= MAX_WINDOW_BYTES:
            raise PreRootHistoryError("compact site window violates capacity")
        window_digest = _digest(window_digest, "compact site window")
        if hashlib.sha256(window).hexdigest() != window_digest:
            raise PreRootHistoryError("compact site window digest is stale")
        location = (object_index, virtual_address)
        if locations and location <= locations[-1]:
            raise PreRootHistoryError("compact site locations are noncanonical")
        locations.append(location)
        sites.append({
            "file_offset": file_offset,
            "held_window_hex": window_hex,
            "held_window_sha256": window_digest,
        })
    rows: list[dict[str, object]] = []
    sequence_digest = hashlib.sha256()
    sequence_digest.update(b"[")
    sequence_size = 1
    counted_cycle_sites: set[tuple[int, int]] = set()
    counted_loop_sites: set[tuple[int, int]] = set()
    summary = {
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "counted_iteration_count": 0,
        "counted_loop_count": 0,
        "counted_loop_site_count": 0,
        "register_restore_candidate_count": 0,
        "ssp_activation_count": 0,
        "syscall_stop_count": 0,
    }
    previous_target: int | None = None
    for ordinal, transition in enumerate(transitions):
        if ordinal % 4096 == 0:
            _check_deadline(deadline_monotonic, "during compact transitions")
        if type(transition) is not list or len(transition) != len(_TRANSITION_COLUMNS):
            raise PreRootHistoryError("compact transition row is malformed")
        source_id, target_id, repeat_count, stop_class, trap_code, r13_changed, rsp, ssp = transition
        if (
            type(source_id) is not int
            or type(target_id) is not int
            or not 0 <= source_id < len(sites)
            or not 0 <= target_id < len(sites)
            or (previous_target is not None and source_id != previous_target)
        ):
            raise PreRootHistoryError("compact transition chain is discontinuous")
        previous_target = target_id
        repeat_count = _uint64(repeat_count, "compact repeat count", positive=True)
        if (
            type(stop_class) is not str
            or stop_class not in _STOP_CLASSES
            or type(trap_code) is not int
            or not 0 <= trap_code <= 6
            or type(r13_changed) is not bool
            or ((stop_class in {"counted_cycle", "counted_loop"}) != (repeat_count > 1))
            or ((stop_class == "syscall") != (trap_code == 0))
            or (stop_class == "root") != (ordinal == len(transitions) - 1)
            or (stop_class == "root" and trap_code != 4)
            or (
                stop_class not in {"counted_cycle", "counted_loop", "root"}
                and trap_code == 4
            )
            or (stop_class == "counted_loop" and trap_code not in {2, 4})
            or (stop_class == "counted_cycle" and trap_code != 2)
        ):
            raise PreRootHistoryError("compact transition class is malformed")
        source_object, source_va = locations[source_id]
        target_object, target_va = locations[target_id]
        source_path, source_digest = objects[source_object]
        target_path, target_digest = objects[target_object]
        site = sites[source_id]
        decoded_rsp = _decode_relation(rsp, "RSP relation")
        decoded_ssp = _decode_relation(ssp, "SSP relation")
        expanded_row = {
            "after": {
                "object_index": target_object,
                "object_path": target_path,
                "object_sha256": target_digest,
                "virtual_address": target_va,
            },
            "before": {
                "file_offset": site["file_offset"],
                "object_index": source_object,
                "object_path": source_path,
                "object_sha256": source_digest,
                "virtual_address": source_va,
            },
            "held_window_hex": site["held_window_hex"],
            "held_window_sha256": site["held_window_sha256"],
            "ordinal": ordinal,
            "r13_changed": r13_changed,
            "repeat_count": repeat_count,
            "rsp_relation": decoded_rsp,
            "ssp_relation": decoded_ssp,
            "stop_class": stop_class,
            "trap_code": trap_code,
        }
        encoded_row = json.dumps(
            expanded_row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        sequence_size += len(encoded_row) + (1 if ordinal else 0)
        if sequence_size >= MAX_SOURCE_CAPTURE_BYTES:
            raise PreRootHistoryError("pre-root history exceeds byte capacity")
        if ordinal:
            sequence_digest.update(b",")
        sequence_digest.update(encoded_row)
        if materialize_rows:
            rows.append(expanded_row)

        source_location = (source_object, source_va)
        if stop_class == "counted_cycle":
            summary["counted_cycle_count"] += 1
            summary["counted_cycle_transition_count"] += repeat_count
            counted_cycle_sites.add(source_location)
        elif stop_class == "counted_loop":
            summary["counted_loop_count"] += 1
            summary["counted_iteration_count"] += repeat_count
            counted_loop_sites.add(source_location)
        elif stop_class == "syscall":
            summary["syscall_stop_count"] += 1
        if decoded_rsp["kind"] in {
            "observed_register_align_down",
            "observed_register_restore",
        }:
            summary["register_restore_candidate_count"] += 1
        if decoded_ssp == {"kind": "activated"}:
            summary["ssp_activation_count"] += 1
    if previous_target != transitions[-1][0]:
        raise PreRootHistoryError("compact terminal transition is not root-stable")
    summary["counted_cycle_site_count"] = len(counted_cycle_sites)
    summary["counted_loop_site_count"] = len(counted_loop_sites)
    _validate_capture_summary_values(metadata, summary)
    sequence_digest.update(b"]")
    if sequence_digest.hexdigest() != metadata["normalized_sequence_sha256"]:
        raise PreRootHistoryError("expanded normalized sequence digest is stale")
    _check_deadline(deadline_monotonic, "after compact graph validation")
    if not materialize_rows:
        return None
    return {**metadata, "normalized_rows": rows}


def validate_pre_root_history_site_graph(
    site_graph: object,
    *,
    deadline_monotonic: float | None = None,
) -> None:
    """Validate compact evidence without retaining the expanded row table."""
    if type(site_graph) is dict and site_graph.get("schema") == COVERAGE_SCHEMA:
        _validate_pre_root_history_coverage_graph(
            site_graph,
            deadline_monotonic=deadline_monotonic,
        )
        return
    _expand_or_validate_pre_root_history_site_graph(
        site_graph,
        materialize_rows=False,
        deadline_monotonic=deadline_monotonic,
    )


def expand_pre_root_history_site_graph(site_graph: object) -> dict[str, object]:
    """Validate one compact graph and reconstruct the byte-exact v1 capture."""
    if type(site_graph) is dict and site_graph.get("schema") == COVERAGE_SCHEMA:
        _validate_pre_root_history_coverage_graph(site_graph)
        raise PreRootHistoryError(
            "coverage graph is not one expandable execution history"
        )
    expanded = _expand_or_validate_pre_root_history_site_graph(
        site_graph,
        materialize_rows=True,
    )
    if expanded is None:  # pragma: no cover - exact internal contract
        raise PreRootHistoryError("expanded pre-root history is unavailable")
    return expanded
