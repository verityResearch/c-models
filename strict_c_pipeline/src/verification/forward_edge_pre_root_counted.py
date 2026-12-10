"""Bind compact pre-root counted-loop evolution to held and live evidence.

The history collector compresses several repeated branch blocks into one row.
This module authenticates the boundary register values used by that
compression, independently replays the three supported loop contracts, and
binds every occurrence to one held-byte path shape.  The result remains
diagnostic: it cannot mint collector, confinement, verifier, or rollout
authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import NoReturn

from .forward_edge_live_decoder import ObjectRelativeLocation
from .forward_edge_pre_root_history import (
    MAX_COMPACT_BYTES,
    MAX_SOURCE_CAPTURE_BYTES,
    MAX_TRANSITIONS,
    PreRootHistoryError,
    validate_pre_root_history_site_graph,
)
from .forward_edge_pre_root_path import (
    MAX_PATHS,
    PreRootPathBinding,
    PreRootPathError,
)


REGISTRY_SCHEMA = "forward-edge-pre-root-counted-capture-registry-v1"
REGISTRY_BACKEND = "held-counted-loop-capture-registry-x86_64-v1"
CAPTURE_SCHEMA = "forward-edge-pre-root-counted-evolution-capture-v1"
CAPTURE_BACKEND = "linux-ptrace-pre-root-counted-boundaries-x86_64-v1"
BINDING_SCHEMA = "forward-edge-pre-root-counted-evolution-binding-v1"
BINDING_BACKEND = "held-loop-live-boundary-replay-x86_64-v1"
COVERAGE_BINDING_SCHEMA = "forward-edge-pre-root-counted-evolution-binding-v2"
COVERAGE_BINDING_BACKEND = "held-loop-coverage-boundary-replay-x86_64-v2"
MAX_EVIDENCE_CARRIER_BYTES = 384 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_REGISTRY_TOKEN = object()
_BINDING_TOKEN = object()

_REGISTER_NAMES = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
_STATE_KEYS = frozenset((*_REGISTER_NAMES, "ssp", "ssp_available"))

_LOOP_SPECS = {
    "byte_store_step2": bytes.fromhex(
        "4088384883c002408878ff4c39c075f0"
    ),
    "sanitizer_batch": bytes.fromhex(
        "4d01d44d39dc0f837c0100004c89a4dd"
        "40feffff4883c3014883fb3075e2"
    ),
    "sanitizer_item": bytes.fromhex(
        "4883c3084c39c30f842b0100004c8b2b488b4a08"
    ),
}


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PreRootPathError(f"pre-root counted deadline expired {stage}")


def _is_digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_bytes(value: object, label: str) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise PreRootPathError(f"{label} is not canonical JSON") from exc
    if len(encoded) > MAX_COMPACT_BYTES:
        raise PreRootPathError(f"{label} exceeds hard byte capacity")
    return encoded


def _canonical_digest_bounded(
    value: object,
    label: str,
    *,
    maximum_bytes: int,
    deadline_monotonic: float | None,
) -> str:
    digest = hashlib.sha256()
    size = 0
    encoder = json.JSONEncoder(
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    try:
        for index, piece in enumerate(encoder.iterencode(value)):
            if index % 4096 == 0:
                _check_deadline(deadline_monotonic, f"during {label}")
            encoded = piece.encode("ascii")
            size += len(encoded)
            if size > maximum_bytes:
                raise PreRootPathError(f"{label} exceeds hard byte capacity")
            digest.update(encoded)
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise PreRootPathError(f"{label} is not canonical JSON") from exc
    return digest.hexdigest()


def _snapshot_site_graph(site_graph: object) -> dict[str, object]:
    try:
        snapshot = json.loads(_canonical_bytes(site_graph, "counted site graph"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("counted site graph snapshot failed") from exc
    try:
        validate_pre_root_history_site_graph(snapshot)
    except PreRootHistoryError as exc:
        raise PreRootPathError("counted site graph is invalid") from exc
    return snapshot


def _relation_key(value: object) -> tuple[object, ...] | None:
    if (
        type(value) is dict
        and set(value) == {"delta", "kind"}
        and value.get("kind") == "observed_fixed"
        and type(value.get("delta")) is int
    ):
        return ("f", value["delta"])
    return None


def _loop_kind(window: bytes) -> str | None:
    matches = [
        name for name, expected in _LOOP_SPECS.items()
        if len(window) >= len(expected) and window[:len(expected)] == expected
    ]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True, order=True, slots=True)
class PreRootCountedRoute:
    """One exact counted aggregate selected for boundary-value replay."""

    path_id: int
    source_site_id: int
    target_site_id: int
    source_location: ObjectRelativeLocation
    source_file_offset: int
    target_location: ObjectRelativeLocation
    stop_class: str
    trap_code: int
    r13_changed: bool
    rsp_relation: tuple[object, ...]
    ssp_relation: tuple[object, ...]
    loop_kind: str
    loop_bytes_sha256: str
    path_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.path_id) is not int
            or not 0 <= self.path_id < MAX_PATHS
            or type(self.source_site_id) is not int
            or not 0 <= self.source_site_id < MAX_PATHS
            or type(self.target_site_id) is not int
            or not 0 <= self.target_site_id < MAX_PATHS
            or type(self.source_location) is not ObjectRelativeLocation
            or type(self.target_location) is not ObjectRelativeLocation
            or type(self.source_file_offset) is not int
            or not 0 <= self.source_file_offset <= _UINT64_MAX
            or self.stop_class not in {"counted_cycle", "counted_loop"}
            or type(self.trap_code) is not int
            or not 0 <= self.trap_code <= 6
            or type(self.r13_changed) is not bool
            or type(self.rsp_relation) is not tuple
            or type(self.ssp_relation) is not tuple
            or self.loop_kind not in _LOOP_SPECS
            or not _is_digest(self.loop_bytes_sha256)
            or not _is_digest(self.path_sha256)
        ):
            raise ValueError("pre-root counted route is malformed")

    def history_shape(self) -> tuple[object, ...]:
        return (
            self.source_location.object_index,
            self.source_location.virtual_address,
            self.source_file_offset,
            self.target_location.object_index,
            self.target_location.virtual_address,
            self.stop_class,
            self.trap_code,
            self.rsp_relation,
            self.ssp_relation,
            self.r13_changed,
        )

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "loop_bytes_sha256": self.loop_bytes_sha256,
            "loop_kind": self.loop_kind,
            "path_id": self.path_id,
            "path_sha256": self.path_sha256,
            "r13_changed": self.r13_changed,
            "rsp_relation": list(self.rsp_relation),
            "source_file_offset": self.source_file_offset,
            "source_location": self.source_location.canonical_payload(),
            "source_site_id": self.source_site_id,
            "ssp_relation": list(self.ssp_relation),
            "stop_class": self.stop_class,
            "target_location": self.target_location.canonical_payload(),
            "target_site_id": self.target_site_id,
            "trap_code": self.trap_code,
        }


@dataclass(frozen=True, slots=True, init=False)
class PreRootCountedCaptureRegistry:
    """Builder-minted held-byte plan for every counted path shape."""

    site_graph_sha256: str
    path_binding_sha256: str
    object_identities: tuple[tuple[int, str, str], ...]
    routes: tuple[PreRootCountedRoute, ...]
    exact_boundary_register_capture_planned: bool
    runtime_counted_values_observed: bool
    non_authoritative: bool
    registry_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        site_graph_sha256: str,
        path_binding_sha256: str,
        object_identities: tuple[tuple[int, str, str], ...],
        routes: tuple[PreRootCountedRoute, ...],
    ) -> None:
        if token is not _REGISTRY_TOKEN:
            raise TypeError("pre-root counted registry is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "object_identities": object_identities,
            "routes": routes,
            "exact_boundary_register_capture_planned": True,
            "runtime_counted_values_observed": False,
            "non_authoritative": True,
            "registry_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "registry_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if (
            self._provenance is not _REGISTRY_TOKEN
            or not _is_digest(self.site_graph_sha256)
            or not _is_digest(self.path_binding_sha256)
            or type(self.object_identities) is not tuple
            or not self.object_identities
            or any(
                type(row) is not tuple
                or len(row) != 3
                or row[0] != index
                or type(row[1]) is not str
                or not row[1]
                or not _is_digest(row[2])
                for index, row in enumerate(self.object_identities)
            )
            or type(self.routes) is not tuple
            or not self.routes
            or len(self.routes) > MAX_PATHS
            or any(type(route) is not PreRootCountedRoute for route in self.routes)
            or self.routes != tuple(sorted(self.routes))
            or len({route.path_id for route in self.routes}) != len(self.routes)
            or len({route.history_shape() for route in self.routes})
            != len(self.routes)
            or self.exact_boundary_register_capture_planned is not True
            or self.runtime_counted_values_observed is not False
            or self.non_authoritative is not True
        ):
            raise PreRootPathError("pre-root counted registry is stale")
        return {
            "backend": REGISTRY_BACKEND,
            "flags": {
                "exact_boundary_register_capture_planned": True,
                "non_authoritative": True,
                "runtime_counted_values_observed": False,
            },
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "routes": [route.canonical_payload() for route in self.routes],
            "schema": REGISTRY_SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(), "pre-root counted registry"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.registry_sha256
        ):
            raise PreRootPathError("pre-root counted registry digest is stale")
        payload["registry_sha256"] = self.registry_sha256
        return payload

    def digest(self) -> str:
        self.canonical_payload()
        return self.registry_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootCountedCaptureRegistry cannot be serialized")


@dataclass(frozen=True, slots=True, init=False)
class PreRootCountedEvolutionBinding:
    """Pure boundary-state and control-algebra binding for counted paths."""

    site_graph_sha256: str
    path_binding_sha256: str
    registry_sha256: str
    evidence_carrier_sha256: str
    history_normalized_sequence_sha256: str
    history_raw_transcript_sha256: str
    counted_rows_sha256: str
    route_observations_sha256: str
    counted_path_ids: tuple[int, ...]
    history_row_count: int
    counted_occurrence_count: int
    counted_iteration_count: int
    registry_coverage_complete: bool
    runtime_counted_values_observed: bool
    exact_boundary_registers_bound: bool
    counted_evolution_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    binding_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        registry: PreRootCountedCaptureRegistry,
        evidence_carrier_sha256: str,
        history_normalized_sequence_sha256: str,
        history_raw_transcript_sha256: str,
        counted_rows_sha256: str,
        route_observations_sha256: str,
        history_row_count: int,
        counted_occurrence_count: int,
        counted_iteration_count: int,
        observed_path_ids: tuple[int, ...] | None = None,
        registry_coverage_complete: bool = True,
    ) -> None:
        if token is not _BINDING_TOKEN:
            raise TypeError("pre-root counted binding is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": registry.site_graph_sha256,
            "path_binding_sha256": registry.path_binding_sha256,
            "registry_sha256": registry.registry_sha256,
            "evidence_carrier_sha256": evidence_carrier_sha256,
            "history_normalized_sequence_sha256": (
                history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": history_raw_transcript_sha256,
            "counted_rows_sha256": counted_rows_sha256,
            "route_observations_sha256": route_observations_sha256,
            "counted_path_ids": (
                tuple(route.path_id for route in registry.routes)
                if observed_path_ids is None
                else observed_path_ids
            ),
            "history_row_count": history_row_count,
            "counted_occurrence_count": counted_occurrence_count,
            "counted_iteration_count": counted_iteration_count,
            "registry_coverage_complete": registry_coverage_complete,
            "runtime_counted_values_observed": True,
            "exact_boundary_registers_bound": True,
            "counted_evolution_bound": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "binding_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "binding_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        digests = (
            self.site_graph_sha256,
            self.path_binding_sha256,
            self.registry_sha256,
            self.evidence_carrier_sha256,
            self.history_normalized_sequence_sha256,
            self.history_raw_transcript_sha256,
            self.counted_rows_sha256,
            self.route_observations_sha256,
        )
        flags = {
            "confinement_complete": self.confinement_complete,
            "counted_evolution_bound": self.counted_evolution_bound,
            "exact_boundary_registers_bound": self.exact_boundary_registers_bound,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "rollout_authority": self.rollout_authority,
            "runtime_counted_values_observed": self.runtime_counted_values_observed,
            "verifier_authority": self.verifier_authority,
        }
        if self.registry_coverage_complete is not True:
            flags["registry_coverage_complete"] = self.registry_coverage_complete
        if (
            self._provenance is not _BINDING_TOKEN
            or any(not _is_digest(value) for value in digests)
            or type(self.history_row_count) is not int
            or not 1 <= self.history_row_count <= MAX_TRANSITIONS
            or type(self.counted_occurrence_count) is not int
            or not 1 <= self.counted_occurrence_count <= self.history_row_count
            or type(self.counted_iteration_count) is not int
            or self.counted_iteration_count < self.counted_occurrence_count * 2
            or type(self.counted_path_ids) is not tuple
            or not self.counted_path_ids
            or self.counted_path_ids != tuple(sorted(set(self.counted_path_ids)))
            or type(self.registry_coverage_complete) is not bool
            or any(type(value) is not bool for value in flags.values())
            or any(
                flags[name] is not True
                for name in (
                    "counted_evolution_bound",
                    "exact_boundary_registers_bound",
                    "non_authoritative",
                    "runtime_counted_values_observed",
                )
            )
            or any(
                flags[name] is not False
                for name in set(flags)
                - {
                    "counted_evolution_bound",
                    "exact_boundary_registers_bound",
                    "non_authoritative",
                    "runtime_counted_values_observed",
                }
            )
        ):
            raise PreRootPathError("pre-root counted binding is stale")
        return {
            "backend": (
                BINDING_BACKEND
                if self.registry_coverage_complete
                else COVERAGE_BINDING_BACKEND
            ),
            "counted_path_ids": list(self.counted_path_ids),
            "counts": {
                "counted_iteration_count": self.counted_iteration_count,
                "counted_occurrence_count": self.counted_occurrence_count,
                "counted_path_count": len(self.counted_path_ids),
                "history_row_count": self.history_row_count,
            },
            "counted_rows_sha256": self.counted_rows_sha256,
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "flags": flags,
            "history_normalized_sequence_sha256": (
                self.history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": self.history_raw_transcript_sha256,
            "path_binding_sha256": self.path_binding_sha256,
            "registry_sha256": self.registry_sha256,
            "route_observations_sha256": self.route_observations_sha256,
            "schema": (
                BINDING_SCHEMA
                if self.registry_coverage_complete
                else COVERAGE_BINDING_SCHEMA
            ),
            "site_graph_sha256": self.site_graph_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(), "pre-root counted binding"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.binding_sha256
        ):
            raise PreRootPathError("pre-root counted binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootCountedEvolutionBinding cannot be serialized")


def build_pre_root_counted_capture_registry(
    site_graph: object,
    path_binding: PreRootPathBinding,
    *,
    held_object_bytes: tuple[bytes, ...],
) -> PreRootCountedCaptureRegistry:
    """Plan boundary capture for every held-byte counted path shape."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("pre-root counted path binding has the wrong exact type")
    if (
        type(held_object_bytes) is not tuple
        or not held_object_bytes
        or any(type(raw) is not bytes for raw in held_object_bytes)
    ):
        raise TypeError("pre-root counted held objects have wrong exact type")
    path_binding.canonical_payload()
    graph = _snapshot_site_graph(site_graph)
    if graph.get("site_graph_sha256") != path_binding.site_graph_sha256:
        raise PreRootPathError("pre-root counted path binding graph differs")
    objects = graph.get("objects")
    sites = graph.get("sites")
    transitions = graph.get("transitions")
    if (
        type(objects) is not list
        or len(objects) != len(held_object_bytes)
        or type(sites) is not list
        or type(transitions) is not list
        or len(transitions) != len(path_binding.transition_path_ids)
    ):
        raise PreRootPathError("pre-root counted graph tables are unavailable")
    for index, (row, raw) in enumerate(zip(objects, held_object_bytes, strict=True)):
        if (
            type(row) is not list
            or len(row) != 3
            or row[0] != index
            or hashlib.sha256(raw).hexdigest() != row[2]
        ):
            raise PreRootPathError("pre-root counted held object identity differs")
    representatives: list[list[object] | None] = [None] * len(path_binding.paths)
    for transition, path_id in zip(
        transitions, path_binding.transition_path_ids, strict=True
    ):
        if representatives[path_id] is None:
            if type(transition) is not list or len(transition) != 8:
                raise PreRootPathError("pre-root counted transition is malformed")
            representatives[path_id] = transition
    routes: list[PreRootCountedRoute] = []
    for path_id, (path, transition) in enumerate(
        zip(path_binding.paths, representatives, strict=True)
    ):
        if path.stop_class not in {"counted_cycle", "counted_loop"}:
            continue
        if transition is None:
            raise PreRootPathError("pre-root counted representative vanished")
        source_id, target_id = transition[:2]
        if (
            type(source_id) is not int
            or type(target_id) is not int
            or not 0 <= source_id < len(sites)
            or not 0 <= target_id < len(sites)
        ):
            raise PreRootPathError("pre-root counted site ids are malformed")
        source = sites[source_id]
        target = sites[target_id]
        if (
            type(source) is not list
            or len(source) != 6
            or type(target) is not list
            or len(target) != 6
            or type(source[1]) is not int
            or type(source[2]) is not int
            or type(source[3]) is not int
            or type(target[1]) is not int
            or type(target[2]) is not int
        ):
            raise PreRootPathError("pre-root counted site rows are malformed")
        object_index = source[1]
        file_offset = source[3]
        raw = held_object_bytes[object_index]
        maximum = max(len(value) for value in _LOOP_SPECS.values())
        held_window = raw[file_offset:file_offset + maximum]
        kind = _loop_kind(held_window)
        if kind is None:
            raise PreRootPathError("pre-root counted loop bytes are unsupported")
        expected = _LOOP_SPECS[kind]
        routes.append(PreRootCountedRoute(
            path_id,
            source_id,
            target_id,
            ObjectRelativeLocation(source[1], source[2]),
            file_offset,
            ObjectRelativeLocation(target[1], target[2]),
            path.stop_class,
            path.trap_code,
            path.r13_changed,
            path.rsp_relation,
            path.ssp_relation,
            kind,
            hashlib.sha256(expected).hexdigest(),
            path.path_sha256,
        ))
    routes.sort()
    if not routes:
        raise PreRootPathError("pre-root history contains no counted routes")
    registry = PreRootCountedCaptureRegistry(
        _REGISTRY_TOKEN,
        site_graph_sha256=path_binding.site_graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        object_identities=tuple(
            (index, row[1], row[2]) for index, row in enumerate(objects)
        ),
        routes=tuple(routes),
    )
    registry.canonical_payload()
    return registry


def _history_shape(row: object) -> tuple[object, ...] | None:
    if type(row) is not dict or row.get("stop_class") not in {
        "counted_cycle", "counted_loop"
    }:
        return None
    before = row.get("before")
    after = row.get("after")
    if type(before) is not dict or type(after) is not dict:
        raise PreRootPathError("pre-root counted history location is malformed")
    return (
        before.get("object_index"),
        before.get("virtual_address"),
        before.get("file_offset"),
        after.get("object_index"),
        after.get("virtual_address"),
        row.get("stop_class"),
        row.get("trap_code"),
        _relation_key(row.get("rsp_relation")),
        _relation_key(row.get("ssp_relation")),
        row.get("r13_changed"),
    )


def _validate_state(value: object, label: str) -> dict[str, object]:
    if (
        type(value) is not dict
        or set(value) != _STATE_KEYS
        or any(
            type(value.get(name)) is not int
            or not 0 <= value[name] <= _UINT64_MAX
            for name in (*_REGISTER_NAMES, "ssp")
        )
        or type(value.get("ssp_available")) is not bool
        or (value["ssp_available"] is False and value["ssp"] != 0)
    ):
        raise PreRootPathError(f"pre-root counted {label} state is malformed")
    return value


def _require_unchanged(
    before: dict[str, object],
    after: dict[str, object],
    names: tuple[str, ...],
) -> None:
    if any(after[name] != before[name] for name in names):
        raise PreRootPathError("pre-root counted invariant register changed")


def _validate_control_evolution(
    row: dict[str, object], history_row: dict[str, object]
) -> None:
    before = _validate_state(row.get("before"), "before")
    after = _validate_state(row.get("after"), "after")
    repeat = row["repeat_count"]
    assert type(repeat) is int
    source = history_row["before"]
    target = history_row["after"]
    assert type(source) is dict and type(target) is dict
    if (
        before["rsp"] != after["rsp"]
        or before["ssp_available"] is not after["ssp_available"]
        or before["ssp"] != after["ssp"]
        or history_row.get("rsp_relation")
        != {"delta": 0, "kind": "observed_fixed"}
        or history_row.get("ssp_relation")
        != {"delta": 0, "kind": "observed_fixed"}
        or history_row.get("r13_changed")
        is not (before["r13"] != after["r13"])
    ):
        raise PreRootPathError("pre-root counted stack or R13 boundary differs")
    same_object = source.get("object_index") == target.get("object_index")
    delta = target.get("virtual_address", -1) - source.get("virtual_address", 0)
    kind = row["loop_kind"]
    if kind == "byte_store_step2":
        difference = before["r8"] - before["rax"]
        if (
            not same_object
            or delta != 16
            or history_row.get("trap_code") != 4
            or difference <= 0
            or difference % 2
            or difference // 2 != repeat
            or after["rax"] != before["r8"]
        ):
            raise PreRootPathError("pre-root counted step2 algebra differs")
        _require_unchanged(
            before,
            after,
            tuple(name for name in _REGISTER_NAMES if name != "rax"),
        )
        return
    if kind == "sanitizer_batch":
        r10 = before["r10"]
        difference = before["r11"] - before["r12"]
        if r10 == 0 or difference <= 0 or before["rbx"] >= 48:
            raise PreRootPathError("pre-root counted batch inputs differ")
        range_iterations = difference // r10 + (difference % r10 != 0)
        batch_iterations = 48 - before["rbx"]
        expected_repeat = min(range_iterations, batch_iterations)
        range_exit = range_iterations <= batch_iterations
        expected_rbx = (
            before["rbx"] + expected_repeat - 1 if range_exit else 48
        )
        expected_delta = 0x188 if range_exit else 30
        if (
            not same_object
            or delta != expected_delta
            or history_row.get("trap_code") != 4
            or expected_repeat != repeat
            or expected_repeat <= 1
            or after["rbx"] != expected_rbx
            or after["r12"] != before["r12"] + expected_repeat * r10
        ):
            raise PreRootPathError("pre-root counted batch algebra differs")
        _require_unchanged(
            before,
            after,
            ("r8", "r9", "r10", "r11", "r13", "r14", "r15", "rbp", "rsp"),
        )
        return
    if kind == "sanitizer_item":
        difference = before["r8"] - before["rbx"]
        minimum_rbx = before["rbx"] + repeat * 8
        if (
            not same_object
            or history_row.get("trap_code") != 2
            or difference <= 0
            or difference % 8
            or difference // 8 <= 2
            or repeat > difference // 8 - 1
            or after["rbx"] < minimum_rbx
            or after["rbx"] > before["r8"]
            or (after["rbx"] - before["rbx"]) % 8
            or (delta == 0 and after["rbx"] != minimum_rbx)
        ):
            raise PreRootPathError("pre-root counted item algebra differs")
        _require_unchanged(
            before,
            after,
            ("r8", "r9", "r10", "r11", "r12", "r14", "r15", "rbp", "rsp"),
        )
        return
    raise PreRootPathError("pre-root counted loop kind is unsupported")


def _r13_chain(capture: object, row_count: int) -> tuple[int, list[int]]:
    if type(capture) is not dict:
        raise PreRootPathError("pre-root counted R13 capture is absent")
    initial = capture.get("initial_r13")
    values = capture.get("after_r13_values")
    if (
        type(initial) is not int
        or not 0 <= initial <= _UINT64_MAX
        or type(values) is not list
        or len(values) != row_count
        or any(type(value) is not int or not 0 <= value <= _UINT64_MAX for value in values)
        or hashlib.sha256(
            _canonical_bytes([initial, *values], "pre-root counted R13 chain")
        ).hexdigest() != capture.get("r13_chain_sha256")
    ):
        raise PreRootPathError("pre-root counted R13 chain is stale")
    return initial, values


def validate_pre_root_counted_evolution_capture(
    capture: object,
    *,
    history_capture: object,
    r13_capture: object,
    evidence_carrier: object,
    evidence_carrier_sha256: str | None,
    deadline_monotonic: float | None = None,
) -> dict[str, object]:
    """Validate exact counted boundary rows without minting authority."""
    _check_deadline(deadline_monotonic, "before capture validation")
    try:
        snapshot = json.loads(_canonical_bytes(capture, "pre-root counted capture"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("pre-root counted capture snapshot failed") from exc
    carrier_sha256 = _canonical_digest_bounded(
        evidence_carrier,
        "pre-root counted evidence carrier",
        maximum_bytes=MAX_EVIDENCE_CARRIER_BYTES,
        deadline_monotonic=deadline_monotonic,
    )
    if (
        type(evidence_carrier) is not dict
        or evidence_carrier.get("pre_root_history_capture") != history_capture
        or evidence_carrier.get("pre_root_r13_evolution_capture") != r13_capture
        or evidence_carrier.get("pre_root_counted_evolution_capture") != capture
        or (
            evidence_carrier_sha256 is not None
            and (
                not _is_digest(evidence_carrier_sha256)
                or evidence_carrier_sha256 != carrier_sha256
            )
        )
    ):
        raise PreRootPathError("pre-root counted evidence carrier differs")
    expected_keys = {
        "backend", "confinement_complete", "counted_evolution_bound",
        "counted_iteration_count", "counted_occurrence_count",
        "counted_rows", "counted_rows_sha256", "exact_boundary_registers_bound",
        "gap_free_history", "history_normalized_sequence_sha256",
        "history_raw_transcript_sha256", "history_row_count",
        "live_collector_provenance_bound", "non_authoritative",
        "rollout_authority", "runtime_counted_values_observed", "schema",
        "verifier_authority",
    }
    if (
        type(snapshot) is not dict
        or set(snapshot) != expected_keys
        or snapshot.get("schema") != CAPTURE_SCHEMA
        or snapshot.get("backend") != CAPTURE_BACKEND
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "counted_evolution_bound": False,
                "exact_boundary_registers_bound": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_counted_values_observed": True,
                "verifier_authority": False,
            }.items()
        )
        or type(snapshot.get("history_row_count")) is not int
        or not 1 <= snapshot["history_row_count"] <= MAX_TRANSITIONS
        or not _is_digest(snapshot.get("history_normalized_sequence_sha256"))
        or not _is_digest(snapshot.get("history_raw_transcript_sha256"))
        or not _is_digest(snapshot.get("counted_rows_sha256"))
    ):
        raise PreRootPathError("pre-root counted capture contract is stale")
    if (
        type(history_capture) is not dict
        or history_capture.get("row_count") != snapshot["history_row_count"]
        or history_capture.get("normalized_sequence_sha256")
        != snapshot["history_normalized_sequence_sha256"]
        or history_capture.get("raw_transcript_sha256")
        != snapshot["history_raw_transcript_sha256"]
        or type(history_capture.get("normalized_rows")) is not list
        or len(history_capture["normalized_rows"]) != snapshot["history_row_count"]
    ):
        raise PreRootPathError("pre-root counted history binding is stale")
    rows = snapshot.get("counted_rows")
    if (
        type(rows) is not list
        or not rows
        or len(rows) > snapshot["history_row_count"]
        or hashlib.sha256(
            _canonical_bytes(rows, "pre-root counted rows")
        ).hexdigest() != snapshot["counted_rows_sha256"]
    ):
        raise PreRootPathError("pre-root counted row table is malformed")
    history_rows = history_capture["normalized_rows"]
    expected_ordinals = [
        index for index, row in enumerate(history_rows)
        if type(row) is dict and row.get("stop_class") in {
            "counted_cycle", "counted_loop"
        }
    ]
    if len(rows) != len(expected_ordinals):
        raise PreRootPathError("pre-root counted row coverage differs")
    initial_r13, after_r13_values = _r13_chain(
        r13_capture, snapshot["history_row_count"]
    )
    iteration_count = 0
    for index, row in enumerate(rows):
        if index % 256 == 0:
            _check_deadline(deadline_monotonic, "during counted replay")
        if (
            type(row) is not dict
            or set(row) != {
                "after", "before", "loop_kind", "ordinal", "repeat_count"
            }
            or type(row.get("ordinal")) is not int
            or row["ordinal"] != expected_ordinals[index]
            or type(row.get("repeat_count")) is not int
            or row["repeat_count"] <= 1
            or row.get("loop_kind") not in _LOOP_SPECS
        ):
            raise PreRootPathError("pre-root counted row order or shape differs")
        ordinal = row["ordinal"]
        history_row = history_rows[ordinal]
        assert type(history_row) is dict
        before = _validate_state(row["before"], "before")
        after = _validate_state(row["after"], "after")
        chain_before = initial_r13 if ordinal == 0 else after_r13_values[ordinal - 1]
        if (
            history_row.get("repeat_count") != row["repeat_count"]
            or before["r13"] != chain_before
            or after["r13"] != after_r13_values[ordinal]
        ):
            raise PreRootPathError("pre-root counted history or R13 row differs")
        _validate_control_evolution(row, history_row)
        iteration_count += row["repeat_count"]
    if (
        snapshot.get("counted_occurrence_count") != len(rows)
        or snapshot.get("counted_iteration_count") != iteration_count
    ):
        raise PreRootPathError("pre-root counted capture counts are stale")
    history_digest = _canonical_digest_bounded(
        history_rows,
        "pre-root counted normalized history",
        maximum_bytes=MAX_SOURCE_CAPTURE_BYTES,
        deadline_monotonic=deadline_monotonic,
    )
    if history_digest != snapshot["history_normalized_sequence_sha256"]:
        raise PreRootPathError("pre-root counted normalized history digest is stale")
    return {
        "carrier_sha256": carrier_sha256,
        "counted_rows_sha256": snapshot["counted_rows_sha256"],
        "history_row_count": snapshot["history_row_count"],
        "iteration_count": iteration_count,
        "occurrence_count": len(rows),
        "rows": rows,
        "snapshot": snapshot,
    }


def bind_pre_root_counted_evolution(
    path_binding: PreRootPathBinding,
    registry: PreRootCountedCaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    r13_capture: object,
    evidence_carrier: object,
    evidence_carrier_sha256: str,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> PreRootCountedEvolutionBinding:
    """Bind every counted occurrence to exact state and one held route."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("pre-root counted path binding has the wrong exact type")
    if type(registry) is not PreRootCountedCaptureRegistry:
        raise TypeError("pre-root counted registry has the wrong exact type")
    if not _is_digest(evidence_carrier_sha256):
        raise ValueError("pre-root counted binding requires an external carrier digest")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("pre-root counted coverage selector must be exact bool")
    path_binding.canonical_payload()
    registry.canonical_payload()
    if (
        registry.path_binding_sha256 != path_binding.binding_sha256
        or registry.site_graph_sha256 != path_binding.site_graph_sha256
        or tuple(route.path_id for route in registry.routes)
        != tuple(
            path_id for path_id, path in enumerate(path_binding.paths)
            if path.stop_class in {"counted_cycle", "counted_loop"}
        )
        or any(
            path_binding.paths[route.path_id].path_sha256 != route.path_sha256
            for route in registry.routes
        )
    ):
        raise PreRootPathError("pre-root counted registry cross-binding differs")
    validated = validate_pre_root_counted_evolution_capture(
        capture,
        history_capture=history_capture,
        r13_capture=r13_capture,
        evidence_carrier=evidence_carrier,
        evidence_carrier_sha256=evidence_carrier_sha256,
        deadline_monotonic=deadline_monotonic,
    )
    assert type(history_capture) is dict
    history_rows = history_capture["normalized_rows"]
    route_by_shape = {
        route.history_shape(): route_id
        for route_id, route in enumerate(registry.routes)
    }
    if len(route_by_shape) != len(registry.routes):
        raise PreRootPathError("pre-root counted route shape is ambiguous")
    observations: list[list[int]] = []
    observed_route_ids: set[int] = set()
    for row in validated["rows"]:
        assert type(row) is dict and type(row["ordinal"]) is int
        ordinal = row["ordinal"]
        route_id = route_by_shape.get(_history_shape(history_rows[ordinal]))
        if route_id is None or registry.routes[route_id].loop_kind != row["loop_kind"]:
            raise PreRootPathError("pre-root counted history route state differs")
        observations.append([ordinal, route_id])
        observed_route_ids.add(route_id)
    if (
        require_complete_registry_coverage
        and observed_route_ids != set(range(len(registry.routes)))
    ):
        raise PreRootPathError("pre-root counted route coverage is stale")
    observations_sha256 = hashlib.sha256(
        _canonical_bytes(observations, "pre-root counted route observations")
    ).hexdigest()
    snapshot = validated["snapshot"]
    assert type(snapshot) is dict
    binding = PreRootCountedEvolutionBinding(
        _BINDING_TOKEN,
        registry=registry,
        evidence_carrier_sha256=validated["carrier_sha256"],
        history_normalized_sequence_sha256=snapshot[
            "history_normalized_sequence_sha256"
        ],
        history_raw_transcript_sha256=snapshot["history_raw_transcript_sha256"],
        counted_rows_sha256=validated["counted_rows_sha256"],
        route_observations_sha256=observations_sha256,
        history_row_count=validated["history_row_count"],
        counted_occurrence_count=validated["occurrence_count"],
        counted_iteration_count=validated["iteration_count"],
        observed_path_ids=tuple(
            registry.routes[route_id].path_id
            for route_id in sorted(observed_route_ids)
        ),
        registry_coverage_complete=require_complete_registry_coverage,
    )
    binding.canonical_payload()
    return binding
