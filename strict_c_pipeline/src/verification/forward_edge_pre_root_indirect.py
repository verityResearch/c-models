"""Bind pre-root indirect CALL/JMP targets to exact operand evidence.

The compact history records the destination of each branch-step stop, but that
destination must not authenticate itself.  This module builds a held-byte
registry for every unresolved indirect CALL/JMP path, decodes the exact x86-64
``FF /2`` or ``FF /4`` operand, and independently replays runtime register or
memory values captured at the stop.  The result remains diagnostic and cannot
mint collector, confinement, verifier, or rollout authority.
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
)
from .forward_edge_pre_root_r13 import (
    validate_pre_root_r13_evolution_capture,
)
from .forward_edge_pre_root_path import (
    MAX_HELD_OBJECT_BYTES,
    MAX_PATHS,
    PreRootPathBinding,
    PreRootPathError,
    _bind_site_windows,
    _bound_path_rows,
    _canonical_bytes,
    _canonical_digest_bounded,
    _instruction_index,
    _runtime_location_address,
    _snapshot_bound_history_rows,
    _snapshot_site_graph,
    _valid_relation,
)
from .forward_edge_tool_runner import ImmutableObjectDecodeResult


REGISTRY_SCHEMA = "forward-edge-pre-root-indirect-target-registry-v1"
REGISTRY_BACKEND = "held-indirect-operand-capture-registry-x86_64-v1"
CAPTURE_SCHEMA = "forward-edge-pre-root-indirect-target-capture-v1"
CAPTURE_BACKEND = "linux-ptrace-post-branch-indirect-operand-x86_64-v1"
BINDING_SCHEMA = "forward-edge-pre-root-indirect-target-binding-v1"
BINDING_BACKEND = "held-operand-live-target-replay-x86_64-v1"
COVERAGE_BINDING_SCHEMA = "forward-edge-pre-root-indirect-target-binding-v2"
COVERAGE_BINDING_BACKEND = "held-operand-coverage-target-replay-x86_64-v2"
MAX_EVIDENCE_CARRIER_BYTES = 384 * 1024 * 1024
MAX_INDIRECT_SITES = 4_096
MAX_INDIRECT_ROUTES = 16_384
_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_REGISTRY_TOKEN = object()
_BINDING_TOKEN = object()

REGISTER_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PreRootPathError(f"pre-root indirect deadline expired {stage}")


def _is_digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _signed_displacement(raw: bytes) -> int:
    return int.from_bytes(raw, "little", signed=True)


@dataclass(frozen=True, order=True, slots=True)
class ExactIndirectOperand:
    """One raw-byte-decoded x86-64 near indirect control operand."""

    terminator: str
    operand_kind: str
    register_index: int | None
    base_register_index: int | None
    index_register_index: int | None
    scale: int
    displacement: int
    rip_relative: bool
    instruction_size: int

    def __post_init__(self) -> None:
        if self.terminator not in {"call_indirect", "jump_indirect"}:
            raise ValueError("indirect operand terminator is unsupported")
        if self.operand_kind not in {"register", "memory"}:
            raise ValueError("indirect operand kind is unsupported")
        for value, label in (
            (self.register_index, "register"),
            (self.base_register_index, "base register"),
            (self.index_register_index, "index register"),
        ):
            if value is not None and (
                type(value) is not int or not 0 <= value < len(REGISTER_NAMES)
            ):
                raise ValueError(f"indirect operand {label} is malformed")
        if (
            type(self.scale) is not int
            or self.scale not in {1, 2, 4, 8}
            or type(self.displacement) is not int
            or not _INT64_MIN <= self.displacement <= _INT64_MAX
            or type(self.rip_relative) is not bool
            or type(self.instruction_size) is not int
            or not 2 <= self.instruction_size <= 15
        ):
            raise ValueError("indirect operand arithmetic is malformed")
        if self.operand_kind == "register":
            if (
                self.register_index is None
                or self.base_register_index is not None
                or self.index_register_index is not None
                or self.scale != 1
                or self.displacement != 0
                or self.rip_relative
            ):
                raise ValueError("register indirect operand carries memory state")
        elif (
            self.register_index is not None
            or (self.rip_relative and self.base_register_index is not None)
            or (self.rip_relative and self.index_register_index is not None)
        ):
            raise ValueError("memory indirect operand carries conflicting state")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "base_register_index": self.base_register_index,
            "displacement": self.displacement,
            "index_register_index": self.index_register_index,
            "instruction_size": self.instruction_size,
            "operand_kind": self.operand_kind,
            "register_index": self.register_index,
            "rip_relative": self.rip_relative,
            "scale": self.scale,
            "terminator": self.terminator,
        }


def decode_exact_indirect_operand(raw_bytes: bytes) -> ExactIndirectOperand:
    """Decode only exact 64-bit near ``FF /2`` and ``FF /4`` operands."""
    if type(raw_bytes) is not bytes or not 2 <= len(raw_bytes) <= 15:
        raise PreRootPathError("indirect instruction bytes are malformed")
    cursor = 0
    notrack = False
    if raw_bytes[cursor] == 0x3E:
        notrack = True
        cursor += 1
    rex = 0
    if cursor < len(raw_bytes) and 0x40 <= raw_bytes[cursor] <= 0x4F:
        rex = raw_bytes[cursor]
        cursor += 1
    if cursor + 2 > len(raw_bytes) or raw_bytes[cursor] != 0xFF:
        raise PreRootPathError("indirect instruction is not exact FF control")
    modrm = raw_bytes[cursor + 1]
    cursor += 2
    extension = (modrm >> 3) & 7
    if extension not in {2, 4}:
        raise PreRootPathError("indirect instruction has wrong FF extension")
    terminator = "call_indirect" if extension == 2 else "jump_indirect"
    mode = modrm >> 6
    rm = modrm & 7
    rex_b = rex & 1
    rex_x = (rex >> 1) & 1
    if mode == 3:
        if cursor != len(raw_bytes):
            raise PreRootPathError("register indirect instruction has trailing bytes")
        return ExactIndirectOperand(
            terminator, "register", rm + 8 * rex_b, None, None,
            1, 0, False, len(raw_bytes),
        )
    if notrack:
        raise PreRootPathError("NOTRACK memory indirect form is outside contract")

    base: int | None = None
    index: int | None = None
    scale = 1
    rip_relative = False
    displacement_size = 0
    if rm == 4:
        if cursor >= len(raw_bytes):
            raise PreRootPathError("indirect SIB byte is absent")
        sib = raw_bytes[cursor]
        cursor += 1
        scale = 1 << (sib >> 6)
        raw_index = (sib >> 3) & 7
        raw_base = sib & 7
        if raw_index != 4 or rex_x:
            index = raw_index + 8 * rex_x
        if mode == 0 and raw_base == 5:
            displacement_size = 4
        else:
            base = raw_base + 8 * rex_b
    elif mode == 0 and rm == 5:
        rip_relative = True
        displacement_size = 4
    else:
        base = rm + 8 * rex_b
    if mode == 1:
        displacement_size = 1
    elif mode == 2:
        displacement_size = 4
    if cursor + displacement_size != len(raw_bytes):
        raise PreRootPathError("indirect displacement or instruction size differs")
    displacement = (
        _signed_displacement(raw_bytes[cursor:]) if displacement_size else 0
    )
    return ExactIndirectOperand(
        terminator, "memory", None, base, index, scale, displacement,
        rip_relative, len(raw_bytes),
    )


@dataclass(frozen=True, order=True, slots=True)
class PreRootIndirectSite:
    """One held terminal instruction and its exact operand decoder result."""

    location: ObjectRelativeLocation
    file_offset: int
    raw_bytes: bytes
    operand: ExactIndirectOperand
    raw_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.location) is not ObjectRelativeLocation
            or type(self.file_offset) is not int
            or not 0 <= self.file_offset <= _UINT64_MAX
            or type(self.raw_bytes) is not bytes
            or not 2 <= len(self.raw_bytes) <= 15
            or type(self.operand) is not ExactIndirectOperand
            or self.operand != decode_exact_indirect_operand(self.raw_bytes)
            or not _is_digest(self.raw_sha256)
            or hashlib.sha256(self.raw_bytes).hexdigest() != self.raw_sha256
        ):
            raise ValueError("pre-root indirect site is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "file_offset": self.file_offset,
            "location": self.location.canonical_payload(),
            "operand": self.operand.canonical_payload(),
            "raw_bytes": self.raw_bytes.hex(),
            "raw_sha256": self.raw_sha256,
        }


@dataclass(frozen=True, order=True, slots=True)
class PreRootIndirectRoute:
    """One unresolved indirect path mapped to one held terminal site."""

    path_id: int
    source_site_id: int
    target_site_id: int
    source_location: ObjectRelativeLocation
    source_file_offset: int
    target_location: ObjectRelativeLocation
    target_file_offset: int
    stop_class: str
    trap_code: int
    r13_changed: bool
    rsp_relation: tuple[object, ...]
    ssp_relation: tuple[object, ...]
    indirect_site_id: int
    path_sha256: str

    def __post_init__(self) -> None:
        if (
            any(
                type(value) is not int or not 0 <= value < MAX_PATHS
                for value in (self.path_id, self.source_site_id, self.target_site_id)
            )
            or type(self.source_location) is not ObjectRelativeLocation
            or type(self.target_location) is not ObjectRelativeLocation
            or type(self.source_file_offset) is not int
            or not 0 <= self.source_file_offset <= _UINT64_MAX
            or type(self.target_file_offset) is not int
            or not 0 <= self.target_file_offset <= _UINT64_MAX
            or self.stop_class != "branch"
            or type(self.trap_code) is not int
            or not 0 <= self.trap_code <= 6
            or type(self.r13_changed) is not bool
            or not _valid_relation(self.rsp_relation)
            or not _valid_relation(self.ssp_relation)
            or type(self.indirect_site_id) is not int
            or not 0 <= self.indirect_site_id < MAX_INDIRECT_SITES
            or not _is_digest(self.path_sha256)
        ):
            raise ValueError("pre-root indirect route is malformed")

    def canonical_payload(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "indirect_site_id": self.indirect_site_id,
            "path_id": self.path_id,
            "path_sha256": self.path_sha256,
            "source_file_offset": self.source_file_offset,
            "source_location": self.source_location.canonical_payload(),
            "source_site_id": self.source_site_id,
            "r13_changed": self.r13_changed,
            "rsp_relation": list(self.rsp_relation),
            "ssp_relation": list(self.ssp_relation),
            "stop_class": self.stop_class,
            "target_file_offset": self.target_file_offset,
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
            self.r13_changed,
            self.rsp_relation,
            self.ssp_relation,
        )

@dataclass(frozen=True, slots=True, init=False)
class PreRootIndirectCaptureRegistry:
    """Builder-minted held-byte plan for all indirect target occurrences."""

    site_graph_sha256: str
    path_binding_sha256: str
    object_identities: tuple[tuple[int, str, str], ...]
    sites: tuple[PreRootIndirectSite, ...]
    routes: tuple[PreRootIndirectRoute, ...]
    exact_operand_capture_planned: bool
    runtime_operand_values_observed: bool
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
        sites: tuple[PreRootIndirectSite, ...],
        routes: tuple[PreRootIndirectRoute, ...],
    ) -> None:
        if token is not _REGISTRY_TOKEN:
            raise TypeError("pre-root indirect registry is builder-minted")
        values: dict[str, object] = {
            "site_graph_sha256": site_graph_sha256,
            "path_binding_sha256": path_binding_sha256,
            "object_identities": object_identities,
            "sites": sites,
            "routes": routes,
            "exact_operand_capture_planned": True,
            "runtime_operand_values_observed": False,
            "non_authoritative": True,
            "registry_sha256": "",
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "registry_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _REGISTRY_TOKEN:
            raise PreRootPathError("pre-root indirect registry provenance is stale")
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
            or type(self.sites) is not tuple
            or not 0 < len(self.sites) <= MAX_INDIRECT_SITES
            or any(type(item) is not PreRootIndirectSite for item in self.sites)
            or self.sites != tuple(sorted(set(self.sites)))
            or type(self.routes) is not tuple
            or not 0 < len(self.routes) <= MAX_INDIRECT_ROUTES
            or any(type(item) is not PreRootIndirectRoute for item in self.routes)
            or tuple(route.path_id for route in self.routes)
            != tuple(sorted(set(route.path_id for route in self.routes)))
            or any(route.indirect_site_id >= len(self.sites) for route in self.routes)
            or self.exact_operand_capture_planned is not True
            or self.runtime_operand_values_observed is not False
            or self.non_authoritative is not True
        ):
            raise PreRootPathError("pre-root indirect registry is stale")
        for item in self.sites:
            item.__post_init__()
        for item in self.routes:
            item.__post_init__()
        # A source/target edge must select exactly one operand site in the C
        # collector; the path digest still distinguishes all route shapes.
        edge_sites: dict[tuple[int, int, int, int], int] = {}
        for route in self.routes:
            key = (
                route.source_location.object_index, route.source_file_offset,
                route.target_location.object_index, route.target_file_offset,
            )
            previous = edge_sites.setdefault(key, route.indirect_site_id)
            if previous != route.indirect_site_id:
                raise PreRootPathError(
                    "pre-root indirect edge has ambiguous terminal sites"
                )
        return {
            "backend": REGISTRY_BACKEND,
            "exact_operand_capture_planned": True,
            "non_authoritative": True,
            "object_identities": [list(row) for row in self.object_identities],
            "path_binding_sha256": self.path_binding_sha256,
            "routes": [item.canonical_payload() for item in self.routes],
            "runtime_operand_values_observed": False,
            "schema": REGISTRY_SCHEMA,
            "site_graph_sha256": self.site_graph_sha256,
            "sites": [item.canonical_payload() for item in self.sites],
        }

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(), "pre-root indirect registry"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.registry_sha256
        ):
            raise PreRootPathError("pre-root indirect registry digest is stale")
        payload["registry_sha256"] = self.registry_sha256
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self.canonical_payload(), "pre-root indirect registry"
        )

    def digest(self) -> str:
        self.canonical_payload()
        return self.registry_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootIndirectCaptureRegistry cannot be serialized")


def _site_file_offset(
    location: ObjectRelativeLocation,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
) -> int:
    result = decoded_objects[location.object_index]
    matches = [
        segment.file_offset + location.virtual_address - segment.virtual_address
        for segment in result.manifest.executable_segments
        if segment.virtual_address <= location.virtual_address < segment.file_end_rip
    ]
    if len(matches) != 1:
        raise PreRootPathError("indirect location lacks one file-backed mapping")
    return matches[0]


def build_pre_root_indirect_capture_registry(
    site_graph: object,
    decoded_objects: tuple[ImmutableObjectDecodeResult, ...],
    *,
    held_object_bytes: tuple[bytes, ...],
    path_binding: PreRootPathBinding,
    deadline_monotonic: float | None = None,
) -> PreRootIndirectCaptureRegistry:
    """Build exact operand plans for every unresolved indirect path shape."""
    deadline = deadline_monotonic
    _check_deadline(deadline, "before registry build")
    if type(path_binding) is not PreRootPathBinding:
        raise ValueError("indirect registry path binding has wrong exact type")
    path_binding.canonical_payload()
    graph = _snapshot_site_graph(site_graph)
    objects = graph.get("objects")
    sites = graph.get("sites")
    if type(objects) is not list or type(sites) is not list:
        raise PreRootPathError("indirect registry site graph is incomplete")
    if (
        type(held_object_bytes) is not tuple
        or len(held_object_bytes) != len(objects)
        or any(
            type(raw) is not bytes or len(raw) > MAX_HELD_OBJECT_BYTES
            for raw in held_object_bytes
        )
    ):
        raise PreRootPathError("indirect registry held bytes are malformed")
    instructions, result_digests, segments = _instruction_index(
        objects, decoded_objects, deadline
    )
    locations = _bind_site_windows(
        sites, instructions, segments, deadline, held_object_bytes
    )
    if (
        graph["site_graph_sha256"] != path_binding.site_graph_sha256
        or result_digests != path_binding.decoded_object_result_sha256s
    ):
        raise PreRootPathError("indirect registry path inputs differ")
    object_identities = tuple(
        (index, row[1], row[2]) for index, row in enumerate(objects)
    )
    site_rows: list[PreRootIndirectSite] = []
    site_id_by_key: dict[tuple[ObjectRelativeLocation, bytes], int] = {}
    routes: list[PreRootIndirectRoute] = []
    for path_id, path in enumerate(path_binding.paths):
        if "indirect_target_authority" not in path.unresolved_reasons:
            continue
        _check_deadline(deadline, "during registry build")
        if path.terminator not in {"call_indirect", "jump_indirect"}:
            raise PreRootPathError("indirect unresolved path has wrong terminator")
        source = locations[path.source_site_id]
        target = locations[path.target_site_id]
        rows = _bound_path_rows(path, source, instructions)
        if not rows:
            raise PreRootPathError("indirect path lacks terminal instruction")
        terminal_location, terminal = rows[-1]
        if terminal.terminator != path.terminator:
            raise PreRootPathError("indirect terminal differs from path")
        operand = decode_exact_indirect_operand(terminal.raw_bytes)
        if operand.terminator != path.terminator:
            raise PreRootPathError("indirect operand differs from decoder")
        if 4 in {
            operand.register_index,
            operand.base_register_index,
            operand.index_register_index,
        }:
            raise PreRootPathError(
                "post-branch capture does not support an RSP indirect operand"
            )
        terminal_file_offset = _site_file_offset(terminal_location, decoded_objects)
        held = held_object_bytes[terminal_location.object_index]
        if (
            terminal_file_offset > len(held)
            or len(terminal.raw_bytes) > len(held) - terminal_file_offset
            or held[
                terminal_file_offset:terminal_file_offset + len(terminal.raw_bytes)
            ] != terminal.raw_bytes
        ):
            raise PreRootPathError("indirect terminal differs from held bytes")
        site_key = (terminal_location, terminal.raw_bytes)
        site_id = site_id_by_key.get(site_key)
        if site_id is None:
            site_id = len(site_rows)
            if site_id >= MAX_INDIRECT_SITES:
                raise PreRootPathError("indirect site registry exceeds capacity")
            site_id_by_key[site_key] = site_id
            site_rows.append(PreRootIndirectSite(
                terminal_location,
                terminal_file_offset,
                terminal.raw_bytes,
                operand,
                hashlib.sha256(terminal.raw_bytes).hexdigest(),
            ))
        routes.append(PreRootIndirectRoute(
            path_id,
            path.source_site_id,
            path.target_site_id,
            source,
            _site_file_offset(source, decoded_objects),
            target,
            _site_file_offset(target, decoded_objects),
            path.stop_class,
            path.trap_code,
            path.r13_changed,
            path.rsp_relation,
            path.ssp_relation,
            site_id,
            path.path_sha256,
        ))
    if not routes:
        raise PreRootPathError("indirect registry has no unresolved routes")
    ordered_sites = tuple(sorted(site_rows))
    old_to_new = {
        site_id_by_key[(site.location, site.raw_bytes)]: index
        for index, site in enumerate(ordered_sites)
    }
    ordered_routes = tuple(sorted(
        PreRootIndirectRoute(
            route.path_id,
            route.source_site_id,
            route.target_site_id,
            route.source_location,
            route.source_file_offset,
            route.target_location,
            route.target_file_offset,
            route.stop_class,
            route.trap_code,
            route.r13_changed,
            route.rsp_relation,
            route.ssp_relation,
            old_to_new[route.indirect_site_id],
            route.path_sha256,
        )
        for route in routes
    ))
    registry = PreRootIndirectCaptureRegistry(
        _REGISTRY_TOKEN,
        site_graph_sha256=path_binding.site_graph_sha256,
        path_binding_sha256=path_binding.binding_sha256,
        object_identities=object_identities,
        sites=ordered_sites,
        routes=ordered_routes,
    )
    registry.canonical_payload()
    _check_deadline(deadline, "after registry build")
    return registry


def indirect_route_occurrences(
    path_binding: PreRootPathBinding,
    registry: PreRootIndirectCaptureRegistry,
    *,
    history_row_count: int,
) -> tuple[tuple[int, int], ...]:
    """Select indirect occurrences by exact bound path identity."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("indirect occurrence path binding has wrong exact type")
    if type(registry) is not PreRootIndirectCaptureRegistry:
        raise TypeError("indirect occurrence registry has wrong exact type")
    path_binding.canonical_payload()
    registry.canonical_payload()
    if (
        registry.path_binding_sha256 != path_binding.binding_sha256
        or type(history_row_count) is not int
        or not 1 <= history_row_count <= MAX_TRANSITIONS
        or len(path_binding.transition_path_ids) != history_row_count
    ):
        raise PreRootPathError("indirect occurrence path binding differs")
    route_by_path = {
        route.path_id: route_id
        for route_id, route in enumerate(registry.routes)
    }
    occurrences = tuple(
        (ordinal, route_by_path[path_id])
        for ordinal, path_id in enumerate(path_binding.transition_path_ids)
        if path_id in route_by_path
    )
    if not occurrences or {route_id for _ordinal, route_id in occurrences} != set(
        range(len(registry.routes))
    ):
        raise PreRootPathError("indirect occurrence coverage is stale")
    return occurrences


def _normalized_history_shape(row: object) -> tuple[object, ...] | None:
    if type(row) is not dict:
        return None
    before = row.get("before")
    after = row.get("after")
    rsp = row.get("rsp_relation")
    ssp = row.get("ssp_relation")
    if (
        type(before) is not dict
        or type(after) is not dict
        or type(rsp) is not dict
        or type(ssp) is not dict
    ):
        return None

    def relation(value: dict[str, object]) -> tuple[object, ...] | None:
        kind = value.get("kind")
        if kind == "observed_fixed" and set(value) == {"delta", "kind"}:
            return ("f", value.get("delta"))
        if kind == "observed_register_restore" and set(value) == {
            "kind", "source_register",
        }:
            return ("r13",) if value.get("source_register") == "r13" else None
        if kind == "observed_register_align_down" and set(value) == {
            "alignment", "kind", "post_add", "source_register",
        }:
            return (
                "r13&", value.get("alignment"), value.get("post_add")
            ) if value.get("source_register") == "r13" else None
        if kind == "activated" and set(value) == {"kind"}:
            return ("a",)
        if kind == "unavailable" and set(value) == {"kind"}:
            return ("u",)
        if kind == "unresolved" and set(value) == {"kind"}:
            return ("x",)
        return None

    rsp_relation = relation(rsp)
    ssp_relation = relation(ssp)
    values = (
        before.get("object_index"), before.get("virtual_address"),
        before.get("file_offset"), after.get("object_index"),
        after.get("virtual_address"), row.get("stop_class"),
        row.get("trap_code"), row.get("r13_changed"),
        rsp_relation, ssp_relation,
    )
    return values if rsp_relation is not None and ssp_relation is not None else None


def indirect_route_id_for_history_row(
    registry: PreRootIndirectCaptureRegistry,
    row: object,
) -> int | None:
    """Map one separately captured normalized row to an exact held route."""
    return indirect_route_ids_for_history_rows(registry, [row])[0]


def indirect_route_ids_for_history_rows(
    registry: PreRootIndirectCaptureRegistry,
    rows: list[object],
) -> tuple[int | None, ...]:
    """Map a bounded live history with one registry validation and lookup."""
    if type(registry) is not PreRootIndirectCaptureRegistry:
        raise TypeError("pre-root indirect registry has wrong exact type")
    if type(rows) is not list or not 1 <= len(rows) <= MAX_TRANSITIONS:
        raise PreRootPathError("pre-root indirect history rows are malformed")
    registry.canonical_payload()
    mapping = {
        route.history_shape(): index for index, route in enumerate(registry.routes)
    }
    if len(mapping) != len(registry.routes):
        raise PreRootPathError("pre-root indirect route shapes are duplicated")
    route_edges = {
        (
            route.source_location.object_index,
            route.source_location.virtual_address,
            route.source_file_offset,
            route.target_location.object_index,
            route.target_location.virtual_address,
        )
        for route in registry.routes
    }
    route_ids: list[int | None] = []
    for row in rows:
        shape = _normalized_history_shape(row)
        route_id = mapping.get(shape)
        edge = shape[:5] if shape is not None else None
        if edge in route_edges and route_id is None:
            raise PreRootPathError(
                "pre-root indirect history route state differs"
            )
        route_ids.append(route_id)
    return tuple(route_ids)


def indirect_route_occurrences_for_history(
    path_binding: PreRootPathBinding,
    registry: PreRootIndirectCaptureRegistry,
    rows: list[object],
    *,
    require_complete_registry_coverage: bool = True,
) -> tuple[tuple[int, int], ...]:
    """Select live indirect occurrences without borrowing historical ordinals."""
    if type(path_binding) is not PreRootPathBinding:
        raise TypeError("indirect occurrence path binding has wrong exact type")
    if type(registry) is not PreRootIndirectCaptureRegistry:
        raise TypeError("indirect occurrence registry has wrong exact type")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("indirect occurrence coverage selector must be exact bool")
    path_binding.canonical_payload()
    registry.canonical_payload()
    if (
        registry.path_binding_sha256 != path_binding.binding_sha256
        or registry.site_graph_sha256 != path_binding.site_graph_sha256
    ):
        raise PreRootPathError("indirect occurrence path binding differs")
    route_ids = indirect_route_ids_for_history_rows(registry, rows)
    occurrences = tuple(
        (ordinal, route_id)
        for ordinal, route_id in enumerate(route_ids)
        if route_id is not None
    )
    if not occurrences or (
        require_complete_registry_coverage
        and {route_id for _ordinal, route_id in occurrences}
        != set(range(len(registry.routes)))
    ):
        raise PreRootPathError("indirect occurrence coverage is stale")
    return occurrences


def _snapshot_decoder_load_biases(
    evidence: object,
    *,
    expected_digest: str,
    expected_policy_sha256: str,
    object_count: int,
) -> tuple[tuple[tuple[int, int], ...], str, str]:
    try:
        encoded = _canonical_bytes(evidence, "indirect decoder seal")
        snapshot = json.loads(encoded)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("indirect decoder seal snapshot failed") from exc
    keys = {
        "backend", "confinement_complete", "gap_free_history",
        "live_collector_provenance_bound", "load_biases",
        "load_biases_bound", "non_authoritative", "policy_sha256",
        "rollout_authority", "runtime_object_seal_bound",
        "runtime_object_seal_sha256", "runtime_spans", "schema_version",
        "snapshot_pid", "snapshot_sha256", "snapshot_start_time_ticks",
        "verifier_authority",
    }
    if (
        not _is_digest(expected_digest)
        or hashlib.sha256(encoded).hexdigest() != expected_digest
        or type(snapshot) is not dict
        or set(snapshot) != keys
        or snapshot.get("backend")
        != "runtime-object-bound-live-decoder-x86_64-v1"
        or snapshot.get("schema_version") != 1
        or not _is_digest(expected_policy_sha256)
        or snapshot.get("policy_sha256") != expected_policy_sha256
        or not _is_digest(snapshot.get("runtime_object_seal_sha256"))
        or not _is_digest(snapshot.get("snapshot_sha256"))
        or type(snapshot.get("snapshot_pid")) is not int
        or snapshot["snapshot_pid"] <= 0
        or type(snapshot.get("snapshot_start_time_ticks")) is not int
        or snapshot["snapshot_start_time_ticks"] <= 0
        or type(snapshot.get("runtime_spans")) is not list
        or not snapshot["runtime_spans"]
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "live_collector_provenance_bound": False,
                "load_biases_bound": True,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_object_seal_bound": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("indirect decoder seal is stale")
    rows = snapshot.get("load_biases")
    if type(rows) is not list or len(rows) != object_count:
        raise PreRootPathError("indirect decoder load biases are incomplete")
    biases: list[tuple[int, int]] = []
    for index, row in enumerate(rows):
        if (
            type(row) is not list
            or len(row) != 2
            or row[0] != index
            or type(row[1]) is not int
            or not 0 <= row[1] <= _UINT64_MAX
        ):
            raise PreRootPathError("indirect decoder load bias is malformed")
        biases.append((index, row[1]))
    return (
        tuple(biases),
        snapshot["runtime_object_seal_sha256"],
        hashlib.sha256(_canonical_bytes(rows, "indirect load biases")).hexdigest(),
    )


def _checked_add(value: int, delta: int, label: str) -> int:
    result = value + delta
    if not 0 < result <= _UINT64_MAX:
        raise PreRootPathError(f"{label} overflows uint64")
    return result


def _operand_target(
    operand: ExactIndirectOperand,
    registers: dict[str, int],
    *,
    terminal_rip: int,
    memory_available: bool,
    memory_address: int,
    memory_word: int,
) -> tuple[int, int]:
    values = tuple(registers[name] for name in REGISTER_NAMES)
    def register_value(index: int) -> int:
        if index == 4:
            raise PreRootPathError("RSP indirect operand is outside contract")
        return values[index]

    if operand.operand_kind == "register":
        assert operand.register_index is not None
        if memory_available or memory_address != 0 or memory_word != 0:
            raise PreRootPathError("register target invented memory evidence")
        return register_value(operand.register_index), 0
    if not memory_available:
        raise PreRootPathError("memory target omitted operand word")
    if operand.rip_relative:
        address = _checked_add(
            terminal_rip, operand.instruction_size, "indirect RIP fallthrough"
        )
    elif operand.base_register_index is None:
        address = 0
    else:
        address = register_value(operand.base_register_index)
    if operand.index_register_index is not None:
        index_value = register_value(operand.index_register_index)
        scaled = index_value * operand.scale
        if scaled > _UINT64_MAX:
            raise PreRootPathError("indirect index multiplication overflows")
        address = _checked_add(address, scaled, "indirect indexed address")
    address = _checked_add(address, operand.displacement, "indirect address")
    if memory_address != address:
        raise PreRootPathError("indirect memory address differs")
    return memory_word, address


@dataclass(frozen=True, slots=True, init=False)
class PreRootIndirectTargetBinding:
    """Pure binding of exact indirect operands to all observed destinations."""

    site_graph_sha256: str
    path_binding_sha256: str
    registry_sha256: str
    capture_site_graph_sha256: str
    capture_path_binding_sha256: str
    capture_registry_sha256: str
    evidence_carrier_sha256: str
    decoder_policy_sha256: str
    decoder_seal_sha256: str
    runtime_object_seal_sha256: str
    load_biases_sha256: str
    history_normalized_sequence_sha256: str
    history_raw_transcript_sha256: str
    history_row_count: int
    normalized_observations_sha256: str
    indirect_path_ids: tuple[int, ...]
    indirect_site_ids: tuple[int, ...]
    route_occurrence_count: int
    memory_operand_occurrence_count: int
    register_operand_occurrence_count: int
    registry_coverage_complete: bool
    runtime_operand_values_observed: bool
    exact_operand_values_bound: bool
    indirect_target_history_bound: bool
    live_collector_provenance_bound: bool
    gap_free_history: bool
    confinement_complete: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    binding_sha256: str
    _provenance: object = field(repr=False, compare=False)

    def __init__(self, token: object, **values: object) -> None:
        if token is not _BINDING_TOKEN:
            raise TypeError("pre-root indirect binding is builder-minted")
        registry_coverage_complete = values.pop(
            "registry_coverage_complete", True
        )
        fixed = {
            **values,
            "registry_coverage_complete": registry_coverage_complete,
            "runtime_operand_values_observed": True,
            "exact_operand_values_bound": True,
            "indirect_target_history_bound": True,
            "live_collector_provenance_bound": False,
            "gap_free_history": False,
            "confinement_complete": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "binding_sha256": "",
            "_provenance": token,
        }
        for name, value in fixed.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "binding_sha256",
            hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest(),
        )

    def _unsigned_canonical_payload(self) -> dict[str, object]:
        if self._provenance is not _BINDING_TOKEN:
            raise PreRootPathError("pre-root indirect binding provenance is stale")
        digest_names = (
            "site_graph_sha256", "path_binding_sha256", "registry_sha256",
            "capture_site_graph_sha256", "capture_path_binding_sha256",
            "capture_registry_sha256",
            "evidence_carrier_sha256", "decoder_policy_sha256",
            "decoder_seal_sha256", "runtime_object_seal_sha256",
            "load_biases_sha256", "history_normalized_sequence_sha256",
            "history_raw_transcript_sha256", "normalized_observations_sha256",
        )
        if any(not _is_digest(getattr(self, name)) for name in digest_names):
            raise PreRootPathError("pre-root indirect binding digest is stale")
        if (
            type(self.history_row_count) is not int
            or not 1 <= self.history_row_count <= MAX_TRANSITIONS
            or type(self.indirect_path_ids) is not tuple
            or not self.indirect_path_ids
            or self.indirect_path_ids != tuple(sorted(set(self.indirect_path_ids)))
            or type(self.indirect_site_ids) is not tuple
            or not self.indirect_site_ids
            or self.indirect_site_ids != tuple(sorted(set(self.indirect_site_ids)))
            or type(self.route_occurrence_count) is not int
            or self.route_occurrence_count < 1
            or any(
                type(getattr(self, name)) is not int or getattr(self, name) < 0
                for name in (
                    "memory_operand_occurrence_count",
                    "register_operand_occurrence_count",
                )
            )
            or self.memory_operand_occurrence_count
            + self.register_operand_occurrence_count
            != self.route_occurrence_count
            or type(self.registry_coverage_complete) is not bool
            or any(
                getattr(self, name) is not expected
                for name, expected in {
                    "runtime_operand_values_observed": True,
                    "exact_operand_values_bound": True,
                    "indirect_target_history_bound": True,
                    "live_collector_provenance_bound": False,
                    "gap_free_history": False,
                    "confinement_complete": False,
                    "verifier_authority": False,
                    "rollout_authority": False,
                    "non_authoritative": True,
                }.items()
            )
        ):
            raise PreRootPathError("pre-root indirect binding state is stale")
        payload = {
            "backend": (
                BINDING_BACKEND
                if self.registry_coverage_complete
                else COVERAGE_BINDING_BACKEND
            ),
            "capture_path_binding_sha256": self.capture_path_binding_sha256,
            "capture_registry_sha256": self.capture_registry_sha256,
            "capture_site_graph_sha256": self.capture_site_graph_sha256,
            "confinement_complete": False,
            "decoder_policy_sha256": self.decoder_policy_sha256,
            "decoder_seal_sha256": self.decoder_seal_sha256,
            "evidence_carrier_sha256": self.evidence_carrier_sha256,
            "exact_operand_values_bound": True,
            "gap_free_history": False,
            "history_normalized_sequence_sha256": self.history_normalized_sequence_sha256,
            "history_raw_transcript_sha256": self.history_raw_transcript_sha256,
            "history_row_count": self.history_row_count,
            "indirect_path_ids": list(self.indirect_path_ids),
            "indirect_site_ids": list(self.indirect_site_ids),
            "indirect_target_history_bound": True,
            "live_collector_provenance_bound": False,
            "load_biases_sha256": self.load_biases_sha256,
            "memory_operand_occurrence_count": self.memory_operand_occurrence_count,
            "non_authoritative": True,
            "normalized_observations_sha256": self.normalized_observations_sha256,
            "path_binding_sha256": self.path_binding_sha256,
            "register_operand_occurrence_count": self.register_operand_occurrence_count,
            "registry_sha256": self.registry_sha256,
            "rollout_authority": False,
            "route_occurrence_count": self.route_occurrence_count,
            "runtime_object_seal_sha256": self.runtime_object_seal_sha256,
            "runtime_operand_values_observed": True,
            "schema": (
                BINDING_SCHEMA
                if self.registry_coverage_complete
                else COVERAGE_BINDING_SCHEMA
            ),
            "site_graph_sha256": self.site_graph_sha256,
            "verifier_authority": False,
        }
        if not self.registry_coverage_complete:
            payload["registry_coverage_complete"] = False
        return payload

    def _unsigned_canonical_bytes(self) -> bytes:
        return _canonical_bytes(
            self._unsigned_canonical_payload(), "pre-root indirect binding"
        )

    def canonical_payload(self) -> dict[str, object]:
        payload = self._unsigned_canonical_payload()
        if hashlib.sha256(self._unsigned_canonical_bytes()).hexdigest() != (
            self.binding_sha256
        ):
            raise PreRootPathError("pre-root indirect binding digest is stale")
        payload["binding_sha256"] = self.binding_sha256
        return payload

    def digest(self) -> str:
        self.canonical_payload()
        return self.binding_sha256

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("PreRootIndirectTargetBinding cannot be serialized")


def bind_pre_root_indirect_targets(
    path_binding: PreRootPathBinding,
    registry: PreRootIndirectCaptureRegistry,
    capture: object,
    *,
    history_capture: object,
    r13_capture: object,
    decoder_seal_evidence: object,
    decoder_seal_sha256: str,
    decoder_policy_sha256: str,
    evidence_carrier: object,
    evidence_carrier_sha256: str,
    require_complete_registry_coverage: bool = True,
    deadline_monotonic: float | None = None,
) -> PreRootIndirectTargetBinding:
    """Replay every captured indirect operand against its history target."""
    deadline = deadline_monotonic
    _check_deadline(deadline, "before target binding")
    if type(path_binding) is not PreRootPathBinding:
        raise ValueError("indirect target path binding has wrong exact type")
    if type(registry) is not PreRootIndirectCaptureRegistry:
        raise ValueError("indirect target registry has wrong exact type")
    if type(require_complete_registry_coverage) is not bool:
        raise ValueError("indirect target coverage selector must be exact bool")
    path_binding.canonical_payload()
    registry.canonical_payload()
    if (
        registry.path_binding_sha256 != path_binding.binding_sha256
        or registry.site_graph_sha256 != path_binding.site_graph_sha256
        or not _is_digest(evidence_carrier_sha256)
    ):
        raise PreRootPathError("indirect target registry cross-binding differs")
    carrier_sha256 = _canonical_digest_bounded(
        evidence_carrier,
        "indirect target evidence carrier",
        maximum_bytes=MAX_EVIDENCE_CARRIER_BYTES,
        deadline_monotonic=deadline,
    )
    if (
        carrier_sha256 != evidence_carrier_sha256
        or type(evidence_carrier) is not dict
        or evidence_carrier.get("pre_root_history_capture") != history_capture
        or evidence_carrier.get("pre_root_r13_evolution_capture") != r13_capture
        or evidence_carrier.get("pre_root_indirect_target_capture") != capture
    ):
        raise PreRootPathError("indirect target evidence carrier differs")
    decoder_source = evidence_carrier.get("trace")
    if type(decoder_source) is not dict:
        decoder_source = evidence_carrier
    if (
        type(decoder_source) is not dict
        or decoder_source.get("decoder_seal_evidence") != decoder_seal_evidence
        or decoder_source.get("decoder_seal_sha256") != decoder_seal_sha256
        or decoder_source.get("decoder_policy_sha256") != decoder_policy_sha256
    ):
        raise PreRootPathError("indirect target decoder carrier differs")
    try:
        snapshot = json.loads(_canonical_bytes(capture, "indirect target capture"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:  # pragma: no cover
        raise PreRootPathError("indirect target capture snapshot failed") from exc
    expected_keys = {
        "backend", "confinement_complete", "decoder_seal_sha256",
        "gap_free_history", "history_normalized_sequence_sha256",
        "history_raw_transcript_sha256", "history_row_count",
        "indirect_target_history_bound", "live_collector_provenance_bound",
        "load_biases", "load_biases_sha256", "memory_operand_occurrence_count",
        "non_authoritative", "normalized_observations",
        "normalized_observations_sha256", "path_binding_sha256",
        "register_operand_occurrence_count", "registry_sha256",
        "rollout_authority", "route_occurrence_count",
        "runtime_object_seal_sha256", "runtime_operand_values_observed",
        "schema", "site_graph_sha256", "verifier_authority",
    }
    if (
        type(snapshot) is not dict
        or set(snapshot) != expected_keys
        or snapshot.get("schema") != CAPTURE_SCHEMA
        or snapshot.get("backend") != CAPTURE_BACKEND
        or not _is_digest(snapshot.get("site_graph_sha256"))
        or not _is_digest(snapshot.get("path_binding_sha256"))
        or not _is_digest(snapshot.get("registry_sha256"))
        or snapshot.get("decoder_seal_sha256") != decoder_seal_sha256
        or any(
            snapshot.get(name) is not expected
            for name, expected in {
                "confinement_complete": False,
                "gap_free_history": False,
                "indirect_target_history_bound": False,
                "live_collector_provenance_bound": False,
                "non_authoritative": True,
                "rollout_authority": False,
                "runtime_operand_values_observed": True,
                "verifier_authority": False,
            }.items()
        )
    ):
        raise PreRootPathError("indirect target capture contract is stale")
    if (
        type(history_capture) is not dict
        or history_capture.get("normalized_sequence_sha256")
        != snapshot.get("history_normalized_sequence_sha256")
        or history_capture.get("raw_transcript_sha256")
        != snapshot.get("history_raw_transcript_sha256")
        or history_capture.get("row_count") != snapshot.get("history_row_count")
    ):
        raise PreRootPathError("indirect target history carrier differs")
    r13_validated = validate_pre_root_r13_evolution_capture(
        r13_capture,
        history_capture=history_capture,
        evidence_carrier=evidence_carrier,
        evidence_carrier_sha256=evidence_carrier_sha256,
        deadline_monotonic=deadline,
    )
    r13_snapshot = r13_validated["snapshot"]
    if type(r13_snapshot) is not dict or type(
        r13_snapshot.get("after_r13_values")
    ) is not list:
        raise PreRootPathError("indirect target R13 carrier is incomplete")
    after_r13_values = r13_snapshot["after_r13_values"]
    load_biases, runtime_seal_sha256, load_biases_sha256 = (
        _snapshot_decoder_load_biases(
            decoder_seal_evidence,
            expected_digest=decoder_seal_sha256,
            expected_policy_sha256=decoder_policy_sha256,
            object_count=len(registry.object_identities),
        )
    )
    if (
        snapshot.get("load_biases") != [list(row) for row in load_biases]
        or snapshot.get("load_biases_sha256") != load_biases_sha256
        or snapshot.get("runtime_object_seal_sha256") != runtime_seal_sha256
    ):
        raise PreRootPathError("indirect target runtime object state differs")
    observations = snapshot.get("normalized_observations")
    if type(observations) is not list or not observations:
        raise PreRootPathError("indirect target observation table is empty")
    observations_sha256 = hashlib.sha256(
        _canonical_bytes(observations, "indirect target observations")
    ).hexdigest()
    if observations_sha256 != snapshot.get("normalized_observations_sha256"):
        raise PreRootPathError("indirect target observation digest is stale")
    history_rows_source = (
        history_capture.get("normalized_rows")
        if type(history_capture) is dict
        else None
    )
    if (
        type(history_rows_source) is not list
        or len(history_rows_source) != snapshot["history_row_count"]
    ):
        raise PreRootPathError("indirect target history rows are malformed")
    expected_occurrences = indirect_route_occurrences_for_history(
        path_binding,
        registry,
        history_rows_source,
        require_complete_registry_coverage=(
            require_complete_registry_coverage
        ),
    )
    expected_ordinals = {ordinal for ordinal, _route_id in expected_occurrences}
    history_rows = _snapshot_bound_history_rows(
        history_capture,
        expected_digest=snapshot["history_normalized_sequence_sha256"],
        expected_row_count=snapshot["history_row_count"],
        observed_ordinals=expected_ordinals,
        deadline_monotonic=deadline,
    )
    observation_keys = {
        "memory_address", "memory_available", "memory_word", "ordinal",
        "post_rip", "registers", "route_id", "runtime_terminal_rip",
        "site_id",
    }
    seen_ordinals: set[int] = set()
    seen_routes: set[int] = set()
    seen_sites: set[int] = set()
    memory_count = 0
    register_count = 0
    previous_ordinal = -1
    route_by_ordinal = dict(expected_occurrences)
    for index, observation in enumerate(observations):
        if index % 256 == 0:
            _check_deadline(deadline, "during target replay")
        if (
            type(observation) is not dict
            or set(observation) != observation_keys
            or type(observation.get("ordinal")) is not int
            or observation["ordinal"] not in expected_ordinals
            or not previous_ordinal < observation["ordinal"] < snapshot["history_row_count"]
            or type(observation.get("route_id")) is not int
            or not 0 <= observation["route_id"] < MAX_INDIRECT_ROUTES
            or type(observation.get("site_id")) is not int
            or not 0 <= observation["site_id"] < MAX_INDIRECT_SITES
            or type(observation.get("memory_available")) is not bool
            or any(
                type(observation.get(name)) is not int
                or not 0 <= observation[name] <= _UINT64_MAX
                for name in (
                    "memory_address", "memory_word", "post_rip",
                    "runtime_terminal_rip",
                )
            )
            or type(observation.get("registers")) is not dict
            or set(observation["registers"]) != set(REGISTER_NAMES)
            or any(
                type(value) is not int or not 0 <= value <= _UINT64_MAX
                for value in observation["registers"].values()
            )
        ):
            raise PreRootPathError("indirect target observation is malformed")
        ordinal = observation["ordinal"]
        route_id = route_by_ordinal[ordinal]
        route = registry.routes[route_id]
        site = registry.sites[route.indirect_site_id]
        history_row = history_rows[ordinal]
        before = history_row.get("before") if type(history_row) is dict else None
        after = history_row.get("after") if type(history_row) is dict else None
        if (
            type(before) is not dict
            or type(after) is not dict
            or history_row.get("ordinal") != ordinal
            or (
                before.get("object_index"), before.get("virtual_address")
            ) != (
                route.source_location.object_index,
                route.source_location.virtual_address,
            )
            or (
                after.get("object_index"), after.get("virtual_address")
            ) != (
                route.target_location.object_index,
                route.target_location.virtual_address,
            )
            or observation["registers"]["r13"] != after_r13_values[ordinal]
        ):
            raise PreRootPathError("indirect target observation route differs")
        terminal_rip = _runtime_location_address(
            load_biases, site.location, "indirect terminal"
        )
        target_rip = _runtime_location_address(
            load_biases, route.target_location, "indirect target"
        )
        if (
            observation["runtime_terminal_rip"] != terminal_rip
            or observation["post_rip"] != target_rip
        ):
            raise PreRootPathError("indirect target runtime location differs")
        value, _address = _operand_target(
            site.operand,
            observation["registers"],
            terminal_rip=terminal_rip,
            memory_available=observation["memory_available"],
            memory_address=observation["memory_address"],
            memory_word=observation["memory_word"],
        )
        if value != target_rip:
            raise PreRootPathError("indirect operand value differs from target")
        memory_count += int(site.operand.operand_kind == "memory")
        register_count += int(site.operand.operand_kind == "register")
        seen_ordinals.add(ordinal)
        seen_routes.add(route_id)
        seen_sites.add(route.indirect_site_id)
        previous_ordinal = ordinal
    if (
        seen_ordinals != expected_ordinals
        or (
            require_complete_registry_coverage
            and seen_routes != set(range(len(registry.routes)))
        )
        or (
            require_complete_registry_coverage
            and seen_sites != set(range(len(registry.sites)))
        )
        or len(observations) != snapshot.get("route_occurrence_count")
        or memory_count != snapshot.get("memory_operand_occurrence_count")
        or register_count != snapshot.get("register_operand_occurrence_count")
    ):
        raise PreRootPathError(
            "indirect target capture coverage is stale: "
            f"observations={len(observations)}/"
            f"{snapshot.get('route_occurrence_count')} "
            f"ordinals={len(seen_ordinals)}/{len(expected_ordinals)} "
            f"routes={len(seen_routes)}/{len(registry.routes)} "
            f"sites={len(seen_sites)}/{len(registry.sites)} "
            f"memory={memory_count}/"
            f"{snapshot.get('memory_operand_occurrence_count')} "
            f"register={register_count}/"
            f"{snapshot.get('register_operand_occurrence_count')} "
            f"missing_routes="
            f"{sorted(set(range(len(registry.routes))) - seen_routes)[:8]} "
            f"missing_sites="
            f"{sorted(set(range(len(registry.sites))) - seen_sites)[:8]}"
        )
    binding = PreRootIndirectTargetBinding(
        _BINDING_TOKEN,
        site_graph_sha256=registry.site_graph_sha256,
        path_binding_sha256=registry.path_binding_sha256,
        registry_sha256=registry.registry_sha256,
        capture_site_graph_sha256=snapshot["site_graph_sha256"],
        capture_path_binding_sha256=snapshot["path_binding_sha256"],
        capture_registry_sha256=snapshot["registry_sha256"],
        evidence_carrier_sha256=carrier_sha256,
        decoder_policy_sha256=decoder_policy_sha256,
        decoder_seal_sha256=decoder_seal_sha256,
        runtime_object_seal_sha256=runtime_seal_sha256,
        load_biases_sha256=load_biases_sha256,
        history_normalized_sequence_sha256=snapshot[
            "history_normalized_sequence_sha256"
        ],
        history_raw_transcript_sha256=snapshot["history_raw_transcript_sha256"],
        history_row_count=snapshot["history_row_count"],
        normalized_observations_sha256=observations_sha256,
        indirect_path_ids=tuple(
            registry.routes[route_id].path_id
            for route_id in sorted(seen_routes)
        ),
        indirect_site_ids=tuple(sorted(seen_sites)),
        route_occurrence_count=len(observations),
        memory_operand_occurrence_count=memory_count,
        register_operand_occurrence_count=register_count,
        registry_coverage_complete=require_complete_registry_coverage,
    )
    binding.canonical_payload()
    _check_deadline(deadline, "after target binding")
    return binding
