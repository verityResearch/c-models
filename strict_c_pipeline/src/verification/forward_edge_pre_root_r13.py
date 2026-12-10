"""Bind exact pre-root R13 evolution to held path and history evidence.

The I3H history records whether R13 changed across each parent-owned stop, but
that Boolean alone does not authenticate either value.  This module plans the
exact changing routes and independently replays a compact value chain emitted
from the already parsed live register transcript.  It remains diagnostic and
cannot mint collector, confinement, verifier, or rollout authority.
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


REGISTRY_SCHEMA = "forward-edge-pre-root-r13-capture-registry-v1"
REGISTRY_BACKEND = "held-path-r13-capture-registry-x86_64-v1"
CAPTURE_SCHEMA = "forward-edge-pre-root-r13-evolution-capture-v1"
CAPTURE_BACKEND = "linux-ptrace-pre-root-r13-chain-x86_64-v1"
BINDING_SCHEMA = "forward-edge-pre-root-r13-evolution-binding-v1"
BINDING_BACKEND = "held-path-live-r13-replay-x86_64-v1"
COVERAGE_BINDING_SCHEMA = "forward-edge-pre-root-r13-evolution-binding-v2"
COVERAGE_BINDING_BACKEND = "held-path-coverage-r13-replay-x86_64-v2"
MAX_EVIDENCE_CARRIER_BYTES = 384 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1
_REGISTRY_TOKEN = object()
_BINDING_TOKEN = object()


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PreRootPathError(f"pre-root R13 deadline expired {stage}")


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
    encoded_size = 0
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
            encoded_size += len(encoded)
            if encoded_size > maximum_bytes:
                raise PreRootPathError(f"{label} exceeds hard byte capacity")
            digest.update(encoded)
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise PreRootPathError(f"{label} is not canonical JSON") from exc
    return digest.hexdigest()


def _snapshot_site_graph(site_graph: object) -> dict[str, object]:
    try:
        snapshot = json.loads(_canonical_bytes(site_graph, "pre-root R13 graph"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("pre-root R13 graph snapshot failed") from exc
    try:
        validate_pre_root_history_site_graph(snapshot)
    except PreRootHistoryError as exc:
        raise PreRootPathError("pre-root R13 graph is invalid") from exc
    return snapshot


def _relation_key(value: object) -> tuple[object, ...] | None:
    if type(value) is not dict:
        return None
    if (
        set(value) == {"delta", "kind"}
        and value.get("kind") == "observed_fixed"
        and type(value.get("delta")) is int
    ):
        return ("f", value["delta"])
    if value == {"kind": "observed_register_restore", "source_register": "r13"}:
        return ("r13",)
    if (
        set(value) == {"alignment", "kind", "post_add", "source_register"}
        and value.get("kind") == "observed_register_align_down"
        and value.get("source_register") == "r13"
        and type(value.get("alignment")) is int
        and type(value.get("post_add")) is int
    ):
        return ("r13&", value["alignment"], value["post_add"])
    if value == {"kind": "activated"}:
        return ("a",)
    if value == {"kind": "unavailable"}:
        return ("u",)
    if value == {"kind": "unresolved"}:
        return ("x",)
    return None


@dataclass(frozen=True, order=True, slots=True)
class PreRootR13Route:
    """One exact changing-R13 path shape selected for live replay."""

    path_id: int
    source_site_id: int
    target_site_id: int
    source_location: ObjectRelativeLocation
    source_file_offset: int
    target_location: ObjectRelativeLocation
    stop_class: str
    trap_code: int
    rsp_relation: tuple[object, ...]
    ssp_relation: tuple[object, ...]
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
            or self.stop_class not in {
                "branch", "counted_cycle", "counted_loop", "root", "syscall"
            }
            or type(self.trap_code) is not int
            or not 0 <= self.trap_code <= 6
            or type(self.rsp_relation) is not tuple
            or not self.rsp_relation
            or type(self.ssp_relation) is not tuple
            or not self.ssp_relation
            or not _is_digest(self.path_sha256)
        ):
            raise ValueError("pre-root R13 route is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "path_id": self.path_id,
            "path_sha256": self.path_sha256,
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
            True,
        )


@dataclass(frozen=True, slots=True, init=False)
class PreRootR13CaptureRegistry:
    """Builder-minted plan for every changing-R13 path shape."""

    site_graph_sha256: str
    path_binding_sha256: str
    object_identities: tuple[tuple[int, str, str], ...]
    routes: tuple[PreRootR13Route, ...]
    exact_r13_chain_capture_planned: bool
    runtime_r13_values_observed: bool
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
        routes: tuple[PreRootR13Route, ...],
    ) -> None:
        if token is not _REGISTRY_TOKEN:
            raise TypeError("pre-root R13 registry is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "object_identities": object_identities,
            "routes": routes,
            "exact_r13_chain_capture_planned": True,
            "runtime_r13_values_observed": False,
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
        if self._provenance is not _REGISTRY_TOKEN:
            raise PreRootPathError("pre-root R13 registry provenance is stale")
        if (
            not _is_digest(self.site_graph_sha256)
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
            or any(type(route) is not PreRootR13Route for route in self.routes)
            or self.routes != tuple(sorted(self.routes))
            or len({route.path_id for route in self.routes}) != len(self.routes)
            or len({route.history_shape() for route in self.routes})
            != len(self.routes)
            or self.exact_r13_chain_capture_planned is not True
            or self.runtime_r13_values_observed is not False
            or self.non_authoritative is not True
        ):
            raise PreRootPathError("pre-root R13 registry is stale")
        return {
            "backend": REGISTRY_BACKEND,
            "flags": {
                "exact_r13_chain_capture_planned": True,
                "non_authoritative": True,
                "runtime_r13_values_observed": False,
            },
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "routes": [route.canonical_payload() for route in self.routes],
            "schema": REGISTRY_SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(), "pre-root R13 registry"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.registry_sha256
        ):
            raise PreRootPathError("pre-root R13 registry digest is stale")
        payload["registry_sha256"] = self.registry_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload(), "pre-root R13 registry")

    def digest(self) -> str:
        self.canonical_payload()
        return self.registry_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootR13CaptureRegistry cannot be serialized as authority")


@dataclass(frozen=True, slots=True, init=False)
class PreRootR13EvolutionBinding:
    """Pure exact-value binding for every observed changing-R13 route."""

    site_graph_sha256: str
    path_binding_sha256: str
    registry_sha256: str
    evidence_carrier_sha256: str
    history_normalized_sequence_sha256: str
    history_raw_transcript_sha256: str
    r13_chain_sha256: str
    route_observations_sha256: str
    history_row_count: int
    r13_path_ids: tuple[int, ...]
    route_occurrence_count: int
    r13_occurrence_count: int
    registry_coverage_complete: bool
    runtime_r13_values_observed: bool
    r13_history_bound: bool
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
        registry: PreRootR13CaptureRegistry,
        evidence_carrier_sha256: str,
        history_normalized_sequence_sha256: str,
        history_raw_transcript_sha256: str,
        r13_chain_sha256: str,
        route_observations_sha256: str,
        history_row_count: int,
        route_occurrence_count: int,
        r13_occurrence_count: int,
        observed_path_ids: tuple[int, ...] | None = None,
        registry_coverage_complete: bool = True,
    ) -> None:
        if token is not _BINDING_TOKEN:
            raise TypeError("pre-root R13 binding is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": registry.site_graph_sha256,
            "path_binding_sha256": registry.path_binding_sha256,
            "registry_sha256": registry.registry_sha256,
            "evidence_carrier_sha256": evidence_carrier_sha256,
            "history_normalized_sequence_sha256": (
                history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": history_raw_transcript_sha256,
            "r13_chain_sha256": r13_chain_sha256,
            "route_observations_sha256": route_observations_sha256,
            "history_row_count": history_row_count,
            "r13_path_ids": (
                tuple(route.path_id for route in registry.routes)
                if observed_path_ids is None
                else observed_path_ids
            ),
            "route_occurrence_count": route_occurrence_count,
            "r13_occurrence_count": r13_occurrence_count,
            "registry_coverage_complete": registry_coverage_complete,
            "runtime_r13_values_observed": True,
            "r13_history_bound": True,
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
        if self._provenance is not _BINDING_TOKEN:
            raise PreRootPathError("pre-root R13 binding provenance is stale")
        digests = (
            self.site_graph_sha256,
            self.path_binding_sha256,
            self.registry_sha256,
            self.evidence_carrier_sha256,
            self.history_normalized_sequence_sha256,
            self.history_raw_transcript_sha256,
            self.r13_chain_sha256,
            self.route_observations_sha256,
        )
        flags = {
            "confinement_complete": self.confinement_complete,
            "gap_free_history": self.gap_free_history,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "non_authoritative": self.non_authoritative,
            "r13_history_bound": self.r13_history_bound,
            "rollout_authority": self.rollout_authority,
            "runtime_r13_values_observed": self.runtime_r13_values_observed,
            "verifier_authority": self.verifier_authority,
        }
        if self.registry_coverage_complete is not True:
            flags["registry_coverage_complete"] = self.registry_coverage_complete
        if (
            any(not _is_digest(value) for value in digests)
            or type(self.history_row_count) is not int
            or not 1 <= self.history_row_count <= MAX_TRANSITIONS
            or type(self.r13_occurrence_count) is not int
            or not 1 <= self.r13_occurrence_count <= self.history_row_count
            or type(self.route_occurrence_count) is not int
            or not len(self.r13_path_ids)
            <= self.route_occurrence_count
            <= self.r13_occurrence_count
            or self.r13_occurrence_count != self.route_occurrence_count
            or type(self.r13_path_ids) is not tuple
            or not self.r13_path_ids
            or self.r13_path_ids != tuple(sorted(set(self.r13_path_ids)))
            or any(
                type(path_id) is not int or not 0 <= path_id < MAX_PATHS
                for path_id in self.r13_path_ids
            )
            or type(self.registry_coverage_complete) is not bool
            or any(type(value) is not bool for value in flags.values())
            or any(
                flags[name] is not True
                for name in (
                    "non_authoritative",
                    "r13_history_bound",
                    "runtime_r13_values_observed",
                )
            )
            or any(
                flags[name] is not False
                for name in set(flags)
                - {
                    "non_authoritative",
                    "r13_history_bound",
                    "runtime_r13_values_observed",
                }
            )
        ):
            raise PreRootPathError("pre-root R13 binding is stale")
        return {
            "backend": (
                BINDING_BACKEND
                if self.registry_coverage_complete
                else COVERAGE_BINDING_BACKEND
            ),
            "counts": {
                "history_row_count": self.history_row_count,
                "r13_occurrence_count": self.r13_occurrence_count,
                "r13_path_count": len(self.r13_path_ids),
                "route_occurrence_count": self.route_occurrence_count,
            },
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "flags": flags,
            "history_normalized_sequence_sha256": (
                self.history_normalized_sequence_sha256
            ),
            "history_raw_transcript_sha256": self.history_raw_transcript_sha256,
            "path_binding_sha256": self.path_binding_sha256,
            "r13_chain_sha256": self.r13_chain_sha256,
            "r13_path_ids": list(self.r13_path_ids),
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
            self._unsigned_canonical_payload(), "pre-root R13 binding"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.binding_sha256
        ):
            raise PreRootPathError("pre-root R13 binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.canonical_payload(), "pre-root R13 binding")

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootR13EvolutionBinding cannot be serialized as authority")


def build_pre_root_r13_capture_registry(
    site_graph: object,
    path_binding: PreRootPathBinding,
) -> PreRootR13CaptureRegistry:
    """Plan exact-value capture for every path whose R13 value changes."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("pre-root R13 path binding has the wrong exact type")
    path_binding.canonical_payload()
    graph = _snapshot_site_graph(site_graph)
    if graph.get("site_graph_sha256") != path_binding.site_graph_sha256:
        raise PreRootPathError("pre-root R13 path binding graph differs")
    objects = graph.get("objects")
    sites = graph.get("sites")
    transitions = graph.get("transitions")
    if (
        type(objects) is not list
        or type(sites) is not list
        or type(transitions) is not list
        or len(transitions) != len(path_binding.transition_path_ids)
    ):
        raise PreRootPathError("pre-root R13 graph tables are unavailable")
    representatives: list[list[object] | None] = [None] * len(path_binding.paths)
    for transition, path_id in zip(
        transitions, path_binding.transition_path_ids, strict=True
    ):
        if representatives[path_id] is None:
            if type(transition) is not list or len(transition) != 8:
                raise PreRootPathError("pre-root R13 transition is malformed")
            representatives[path_id] = transition
    routes: list[PreRootR13Route] = []
    for path_id, (path, transition) in enumerate(
        zip(path_binding.paths, representatives, strict=True)
    ):
        if not path.r13_changed:
            continue
        if transition is None:  # pragma: no cover - path coverage is validated
            raise PreRootPathError("pre-root R13 path representative vanished")
        source_id, target_id = transition[:2]
        if (
            type(source_id) is not int
            or type(target_id) is not int
            or not 0 <= source_id < len(sites)
            or not 0 <= target_id < len(sites)
        ):
            raise PreRootPathError("pre-root R13 site ids are malformed")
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
            raise PreRootPathError("pre-root R13 site rows are malformed")
        routes.append(PreRootR13Route(
            path_id,
            source_id,
            target_id,
            ObjectRelativeLocation(source[1], source[2]),
            source[3],
            ObjectRelativeLocation(target[1], target[2]),
            path.stop_class,
            path.trap_code,
            path.rsp_relation,
            path.ssp_relation,
            path.path_sha256,
        ))
    routes.sort()
    if not routes:
        raise PreRootPathError("pre-root history contains no changing-R13 routes")
    object_identities = tuple(
        (index, row[1], row[2])
        for index, row in enumerate(objects)
        if type(row) is list
        and len(row) == 3
        and row[0] == index
        and type(row[1]) is str
        and type(row[2]) is str
    )
    if len(object_identities) != len(objects):
        raise PreRootPathError("pre-root R13 object identities are malformed")
    registry = PreRootR13CaptureRegistry(
        _REGISTRY_TOKEN,
        site_graph_sha256=path_binding.site_graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        object_identities=object_identities,
        routes=tuple(routes),
    )
    registry.canonical_payload()
    return registry


def _route_shapes(
    registry: PreRootR13CaptureRegistry,
) -> dict[tuple[object, ...], int]:
    result: dict[tuple[object, ...], int] = {}
    for route_id, route in enumerate(registry.routes):
        shape = route.history_shape()
        if shape in result:
            raise PreRootPathError("pre-root R13 route shape is ambiguous")
        result[shape] = route_id
    return result


def _r13_history_shape(row: object) -> tuple[object, ...] | None:
    if type(row) is not dict or row.get("r13_changed") is not True:
        return None
    before = row.get("before")
    after = row.get("after")
    if type(before) is not dict or type(after) is not dict:
        raise PreRootPathError("pre-root R13 history location is malformed")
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
        True,
    )


def r13_route_id_for_history_row(
    registry: PreRootR13CaptureRegistry,
    row: object,
) -> int | None:
    """Map one normalized history row to its independently planned route."""
    if type(registry) is not PreRootR13CaptureRegistry:
        raise TypeError("pre-root R13 registry has the wrong exact type")
    shape = _r13_history_shape(row)
    if shape is None:
        return None
    route_id = _route_shapes(registry).get(shape)
    if route_id is None:
        raise PreRootPathError("pre-root R13 history route state differs")
    return route_id


def validate_pre_root_r13_evolution_capture(
    capture: object,
    *,
    history_capture: object,
    evidence_carrier: object,
    evidence_carrier_sha256: str | None,
    deadline_monotonic: float | None = None,
) -> dict[str, object]:
    """Validate one exact R13 value chain without minting authority."""
    deadline = deadline_monotonic
    _check_deadline(deadline, "before capture validation")
    try:
        snapshot = json.loads(_canonical_bytes(capture, "pre-root R13 capture"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("pre-root R13 capture snapshot failed") from exc
    carrier_sha256 = _canonical_digest_bounded(
        evidence_carrier,
        "pre-root R13 evidence carrier",
        maximum_bytes=MAX_EVIDENCE_CARRIER_BYTES,
        deadline_monotonic=deadline,
    )
    if (
        type(evidence_carrier) is not dict
        or evidence_carrier.get("pre_root_history_capture") != history_capture
        or evidence_carrier.get("pre_root_r13_evolution_capture") != capture
        or (
            evidence_carrier_sha256 is not None
            and (
                not _is_digest(evidence_carrier_sha256)
                or evidence_carrier_sha256 != carrier_sha256
            )
        )
    ):
        raise PreRootPathError("pre-root R13 evidence carrier differs")
    expected_keys = {
        "after_r13_values",
        "backend",
        "confinement_complete",
        "gap_free_history",
        "history_normalized_sequence_sha256",
        "history_raw_transcript_sha256",
        "history_row_count",
        "initial_r13",
        "live_collector_provenance_bound",
        "non_authoritative",
        "r13_chain_sha256",
        "r13_changed_ordinals",
        "r13_changed_ordinals_sha256",
        "r13_history_bound",
        "r13_occurrence_count",
        "rollout_authority",
        "runtime_r13_values_observed",
        "schema",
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
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "r13_history_bound": False,
                "rollout_authority": False,
                "runtime_r13_values_observed": True,
                "verifier_authority": False,
            }.items()
        )
        or type(snapshot.get("history_row_count")) is not int
        or not 1 <= snapshot["history_row_count"] <= MAX_TRANSITIONS
        or type(snapshot.get("initial_r13")) is not int
        or not 0 <= snapshot["initial_r13"] <= _UINT64_MAX
        or not _is_digest(snapshot.get("history_normalized_sequence_sha256"))
        or not _is_digest(snapshot.get("history_raw_transcript_sha256"))
        or not _is_digest(snapshot.get("r13_chain_sha256"))
        or not _is_digest(snapshot.get("r13_changed_ordinals_sha256"))
    ):
        raise PreRootPathError("pre-root R13 capture contract is stale")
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
        raise PreRootPathError("pre-root R13 history binding is stale")
    values = snapshot.get("after_r13_values")
    changed_ordinals = snapshot.get("r13_changed_ordinals")
    if (
        type(values) is not list
        or len(values) != snapshot["history_row_count"]
        or any(type(value) is not int or not 0 <= value <= _UINT64_MAX for value in values)
        or type(changed_ordinals) is not list
        or not changed_ordinals
        or len(changed_ordinals) > snapshot["history_row_count"]
        or any(
            type(ordinal) is not int
            or not 0 <= ordinal < snapshot["history_row_count"]
            for ordinal in changed_ordinals
        )
        or changed_ordinals != sorted(set(changed_ordinals))
    ):
        raise PreRootPathError("pre-root R13 value tables are malformed")
    chain = [snapshot["initial_r13"], *values]
    chain_sha256 = hashlib.sha256(
        _canonical_bytes(chain, "pre-root R13 value chain")
    ).hexdigest()
    changed_ordinals_sha256 = hashlib.sha256(
        _canonical_bytes(
            changed_ordinals, "pre-root R13 changing ordinals"
        )
    ).hexdigest()
    if (
        chain_sha256 != snapshot["r13_chain_sha256"]
        or changed_ordinals_sha256 != snapshot["r13_changed_ordinals_sha256"]
    ):
        raise PreRootPathError("pre-root R13 value digest is stale")
    expected_changed_ordinals: list[int] = []
    history_rows = history_capture["normalized_rows"]
    history_digest = hashlib.sha256()
    history_digest.update(b"[")
    history_size = 1
    for ordinal, row in enumerate(history_rows):
        if ordinal % 256 == 0:
            _check_deadline(deadline, "during history replay")
        try:
            encoded = json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise PreRootPathError("pre-root R13 history is not canonical") from exc
        history_size += len(encoded) + (1 if ordinal else 0)
        if history_size + 1 > MAX_SOURCE_CAPTURE_BYTES:
            raise PreRootPathError("pre-root R13 history exceeds source capacity")
        if ordinal:
            history_digest.update(b",")
        history_digest.update(encoded)
        if type(row) is not dict or type(row.get("r13_changed")) is not bool:
            raise PreRootPathError("pre-root R13 history row is malformed")
        changed = chain[ordinal] != chain[ordinal + 1]
        if row["r13_changed"] is not changed:
            raise PreRootPathError("pre-root R13 change flag differs from values")
        if not changed:
            continue
        expected_changed_ordinals.append(ordinal)
    history_digest.update(b"]")
    if history_digest.hexdigest() != snapshot["history_normalized_sequence_sha256"]:
        raise PreRootPathError("pre-root R13 normalized history digest is stale")
    if changed_ordinals != expected_changed_ordinals:
        raise PreRootPathError("pre-root R13 changing ordinals differ")
    if (
        snapshot.get("r13_occurrence_count") != len(changed_ordinals)
    ):
        raise PreRootPathError("pre-root R13 capture counts are stale")
    _check_deadline(deadline, "after capture validation")
    return {
        "carrier_sha256": carrier_sha256,
        "chain_sha256": chain_sha256,
        "changed_ordinals": changed_ordinals,
        "changed_ordinals_sha256": changed_ordinals_sha256,
        "history_row_count": len(history_rows),
        "occurrence_count": len(changed_ordinals),
        "snapshot": snapshot,
    }


def bind_pre_root_r13_evolution(
    path_binding: PreRootPathBinding,
    registry: PreRootR13CaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    evidence_carrier: object,
    evidence_carrier_sha256: str,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> PreRootR13EvolutionBinding:
    """Bind every changing-R13 occurrence to exact values and one path route."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("pre-root R13 path binding has the wrong exact type")
    if type(registry) is not PreRootR13CaptureRegistry:
        raise TypeError("pre-root R13 registry has the wrong exact type")
    if not _is_digest(evidence_carrier_sha256):
        raise ValueError("pre-root R13 binding requires an external carrier digest")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("pre-root R13 coverage selector must be exact bool")
    path_binding.canonical_payload()
    registry.canonical_payload()
    if (
        registry.path_binding_sha256 != path_binding.binding_sha256
        or registry.site_graph_sha256 != path_binding.site_graph_sha256
        or tuple(route.path_id for route in registry.routes)
        != tuple(
            path_id
            for path_id, path in enumerate(path_binding.paths)
            if path.r13_changed
        )
        or any(
            path_binding.paths[route.path_id].path_sha256 != route.path_sha256
            for route in registry.routes
        )
    ):
        raise PreRootPathError("pre-root R13 registry cross-binding differs")
    validated = validate_pre_root_r13_evolution_capture(
        capture,
        history_capture=history_capture,
        evidence_carrier=evidence_carrier,
        evidence_carrier_sha256=evidence_carrier_sha256,
        deadline_monotonic=deadline_monotonic,
    )
    snapshot = validated["snapshot"]
    assert type(snapshot) is dict
    if type(history_capture) is not dict or type(
        history_capture.get("normalized_rows")
    ) is not list:
        raise PreRootPathError("pre-root R13 history rows are unavailable")
    history_rows = history_capture["normalized_rows"]
    observations: list[list[int]] = []
    observed_route_ids: set[int] = set()
    route_by_shape = _route_shapes(registry)
    for ordinal in validated["changed_ordinals"]:
        _check_deadline(deadline_monotonic, "during route replay")
        shape = _r13_history_shape(history_rows[ordinal])
        route_id = route_by_shape.get(shape) if shape is not None else None
        if route_id is None:
            raise PreRootPathError("pre-root R13 history route state differs")
        observations.append([ordinal, route_id])
        observed_route_ids.add(route_id)
    if (
        require_complete_registry_coverage
        and observed_route_ids != set(range(len(registry.routes)))
    ):
        raise PreRootPathError("pre-root R13 route coverage is stale")
    observations_sha256 = hashlib.sha256(
        _canonical_bytes(observations, "pre-root R13 route observations")
    ).hexdigest()
    binding = PreRootR13EvolutionBinding(
        _BINDING_TOKEN,
        registry=registry,
        evidence_carrier_sha256=validated["carrier_sha256"],
        history_normalized_sequence_sha256=snapshot[
            "history_normalized_sequence_sha256"
        ],
        history_raw_transcript_sha256=snapshot["history_raw_transcript_sha256"],
        r13_chain_sha256=validated["chain_sha256"],
        route_observations_sha256=observations_sha256,
        history_row_count=validated["history_row_count"],
        route_occurrence_count=validated["occurrence_count"],
        r13_occurrence_count=validated["occurrence_count"],
        observed_path_ids=tuple(
            registry.routes[route_id].path_id
            for route_id in sorted(observed_route_ids)
        ),
        registry_coverage_complete=require_complete_registry_coverage,
    )
    binding.canonical_payload()
    return binding
